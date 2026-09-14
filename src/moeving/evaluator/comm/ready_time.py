"""Arrival-pattern-aware A2A cost models.

This module models phase completion, not physical link occupancy.  The endpoint
rates are effective service rates calibrated for one backend/fabric and the
source-sharing term is deliberately conservative.  ``Nvlink*`` names are kept
as compatibility wrappers for the historical GPU evaluator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol

from moeving.evaluator.cost import (
    CoreCostModel,
    CostBreakdown,
    Float2D,
    PlatformEstimate,
)
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork

Float1D = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EndpointRates:
    """Effective endpoint prices for one traffic concurrency regime."""

    tx_bytes_per_ns: float
    rx_bytes_per_ns: float
    active_startup_ns: float = 0.0
    zero_startup_ns: float = 0.0

    def __post_init__(self) -> None:
        if self.tx_bytes_per_ns <= 0 or self.rx_bytes_per_ns <= 0:
            raise ValueError("endpoint service rates must be > 0")
        if self.active_startup_ns < 0 or self.zero_startup_ns < 0:
            raise ValueError("phase startup prices must be >= 0")


@dataclass(frozen=True, slots=True)
class PhaseCompletion:
    """Absolute completion times and the three component bounds."""

    done_ns_r: Float1D
    tx_done_ns_r: Float1D
    source_share_done_ns_r: Float1D
    rx_done_ns_r: Float1D
    regime: str
    critical_rx_suffix_r: tuple[Mapping[str, object] | None, ...]
    details: Mapping[str, object] = field(default_factory=dict)


class A2APhaseModel(Protocol):
    name: str

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
    ) -> PhaseCompletion: ...


def _validate_phase_inputs(
    release_ns_r: Sequence[float],
    rows_sr: Sequence[Sequence[int]],
    row_bytes: int,
) -> tuple[Float1D, tuple[tuple[int, ...], ...]]:
    release = tuple(float(value) for value in release_ns_r)
    rows = tuple(tuple(int(value) for value in row) for row in rows_sr)
    endpoints = len(release)
    if endpoints == 0:
        raise ValueError("phase requires at least one endpoint")
    if len(rows) != endpoints or any(len(row) != endpoints for row in rows):
        raise ValueError("rows_sr must be square and match release_ns_r")
    if any(value < 0 for row in rows for value in row):
        raise ValueError("rows_sr must contain non-negative values")
    if row_bytes <= 0:
        raise ValueError("row_bytes must be > 0")
    return release, rows


def traffic_regime(rows_sr: Sequence[Sequence[int]]) -> str:
    """Classify a directed traffic matrix into a small calibrated regime."""

    edges = [
        (src, dst)
        for src, row in enumerate(rows_sr)
        for dst, value in enumerate(row)
        if src != dst and value > 0
    ]
    if not edges:
        return "zero"
    if len(edges) == 1:
        return "single_edge"
    sources = {src for src, _ in edges}
    destinations = {dst for _, dst in edges}
    if len(sources) == 1:
        return "single_source"
    if len(destinations) == 1:
        return "single_destination"
    return "multi"


@dataclass(frozen=True, slots=True)
class PapAwareA2ACompletion:
    """Arrival-Pattern-Aware endpoint model with a late-source RX suffix.

    ``source_sharing`` adds the conservative simultaneous-finish
    approximation ``u_s + total_outbound_s / B_tx`` to every destination fed
    by source ``s``.  It is not claimed to be a physical causality bound.

    PAP describes *when ranks enter the collective*.  The mechanism is not
    specific to NVLink: callers bind it to a fabric/backend through effective
    endpoint rates and startup prices.
    """

    rates_by_regime: Mapping[str, EndpointRates]
    source_sharing: bool = True
    name: str = "pap_aware_a2a"

    def __post_init__(self) -> None:
        if not self.rates_by_regime:
            raise ValueError("rates_by_regime must be non-empty")
        if "multi" not in self.rates_by_regime and "default" not in self.rates_by_regime:
            raise ValueError("rates_by_regime needs a 'multi' or 'default' fallback")

    def _rates(self, regime: str) -> EndpointRates:
        if regime in self.rates_by_regime:
            return self.rates_by_regime[regime]
        if "default" in self.rates_by_regime:
            return self.rates_by_regime["default"]
        return self.rates_by_regime["multi"]

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
    ) -> PhaseCompletion:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        endpoints = len(release)
        regime = traffic_regime(rows)
        rates = self._rates(regime)
        bytes_sr = tuple(
            tuple(0.0 if src == dst else float(value * row_bytes) for dst, value in enumerate(row))
            for src, row in enumerate(rows)
        )
        total_bytes = sum(sum(row) for row in bytes_sr)
        qout = tuple(sum(row) for row in bytes_sr)
        startup = rates.zero_startup_ns if total_bytes == 0 else rates.active_startup_ns

        tx_done = tuple(
            release[rank] + qout[rank] / rates.tx_bytes_per_ns
            for rank in range(endpoints)
        )
        source_done: list[float] = []
        rx_done: list[float] = []
        critical_suffix: list[Mapping[str, object] | None] = []
        for dst in range(endpoints):
            incoming = [
                (release[src], bytes_sr[src][dst], src)
                for src in range(endpoints)
                if bytes_sr[src][dst] > 0
            ]
            if not incoming:
                source_done.append(release[dst])
                rx_done.append(release[dst])
                critical_suffix.append(None)
                continue

            if self.source_sharing:
                source_done.append(
                    max(
                        release[src] + qout[src] / rates.tx_bytes_per_ns
                        for _, _, src in incoming
                    )
                )
            else:
                source_done.append(release[dst])

            incoming.sort(key=lambda item: (item[0], item[2]))
            suffix_bytes = sum(value for _, value, _ in incoming)
            best = release[dst]
            best_info: Mapping[str, object] | None = None
            for ready, value, src in incoming:
                candidate = ready + suffix_bytes / rates.rx_bytes_per_ns
                if candidate > best:
                    best = candidate
                    best_info = {
                        "source": src,
                        "release_ns": ready,
                        "suffix_bytes": suffix_bytes,
                    }
                suffix_bytes -= value
            rx_done.append(best)
            critical_suffix.append(best_info)

        done = tuple(
            startup
            + max(
                release[rank],
                tx_done[rank],
                source_done[rank],
                rx_done[rank],
            )
            for rank in range(endpoints)
        )
        return PhaseCompletion(
            done_ns_r=done,
            tx_done_ns_r=tx_done,
            source_share_done_ns_r=tuple(source_done),
            rx_done_ns_r=tuple(rx_done),
            regime=regime,
            critical_rx_suffix_r=tuple(critical_suffix),
            details={
                "total_remote_bytes": total_bytes,
                "outbound_bytes_r": qout,
                "tx_bytes_per_ns": rates.tx_bytes_per_ns,
                "rx_bytes_per_ns": rates.rx_bytes_per_ns,
                "startup_ns": startup,
                "source_sharing": self.source_sharing,
            },
        )


@dataclass(frozen=True, slots=True)
class NvlinkEndpointPhaseModel(PapAwareA2ACompletion):
    """Compatibility name for the historical NVLink evaluator."""

    name: str = "nvlink_endpoint_suffix_v1"


@dataclass(frozen=True, slots=True)
class ScalarA2APhaseModel:
    """V0/V1 barrier-like scalar traffic baseline."""

    aggregate_bytes_per_ns: float
    active_startup_ns: float = 0.0
    zero_startup_ns: float = 0.0
    name: str = "scalar_total_bytes_v0"

    def __post_init__(self) -> None:
        if self.aggregate_bytes_per_ns <= 0:
            raise ValueError("aggregate_bytes_per_ns must be > 0")
        if self.active_startup_ns < 0 or self.zero_startup_ns < 0:
            raise ValueError("phase startup prices must be >= 0")

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
    ) -> PhaseCompletion:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        total_bytes = float(
            sum(
                value * row_bytes
                for src, row in enumerate(rows)
                for dst, value in enumerate(row)
                if src != dst
            )
        )
        startup = self.zero_startup_ns if total_bytes == 0 else self.active_startup_ns
        base = max(release)
        completion = base + startup + total_bytes / self.aggregate_bytes_per_ns
        done = tuple(completion for _ in release)
        return PhaseCompletion(
            done_ns_r=done,
            tx_done_ns_r=done,
            source_share_done_ns_r=done,
            rx_done_ns_r=done,
            regime="zero" if total_bytes == 0 else "scalar",
            critical_rx_suffix_r=tuple(None for _ in release),
            details={
                "total_remote_bytes": total_bytes,
                "aggregate_bytes_per_ns": self.aggregate_bytes_per_ns,
                "startup_ns": startup,
            },
        )


@dataclass(frozen=True, slots=True)
class LocalStageEstimate:
    pack_ns_lr: Float2D
    prep_ns_lr: Float2D
    local_combine_ns_lr: Float2D
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReadyTimeLayerTransition:
    """One rank-ready layer transition on an absolute shared time axis.

    M3 consumes only this narrow value type.  It deliberately does not expose
    a particular Core model or A2A completion formula, so the provisional V3
    adapter can later be replaced without changing the global composer.
    """

    ready_in_ns_r: Float1D
    ready_out_ns_r: Float1D
    local_done_ns_r: Float1D
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.ready_in_ns_r or len(self.ready_in_ns_r) != len(
            self.ready_out_ns_r
        ):
            raise ValueError("ready vectors must be non-empty and equal length")
        if len(self.local_done_ns_r) != len(self.ready_in_ns_r):
            raise ValueError("local_done_ns_r must match the ready vectors")
        if any(
            not isfinite(value)
            for row in (
                self.ready_in_ns_r,
                self.ready_out_ns_r,
                self.local_done_ns_r,
            )
            for value in row
        ):
            raise ValueError("ready transition values must be finite")

    @property
    def frontier_ns(self) -> float:
        return max(self.ready_out_ns_r)

    @property
    def frontier_delta_ns(self) -> float:
        return self.frontier_ns - max(self.ready_in_ns_r)


class LocalStageCostModel(Protocol):
    name: str

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> LocalStageEstimate: ...


@dataclass(frozen=True, slots=True)
class LinearRowLocalStageCost:
    """Low-dimensional P/H/L service curves shared by all ablation arms."""

    pack_base_ns: float = 0.0
    pack_ns_per_row: float = 0.0
    prep_base_ns: float = 0.0
    prep_ns_per_row: float = 0.0
    prep_ns_per_assignment: float = 0.0
    local_combine_base_ns: float = 0.0
    local_combine_ns_per_row: float = 0.0
    name: str = "linear_local_rows_v1"

    def __post_init__(self) -> None:
        prices = (
            self.pack_base_ns,
            self.pack_ns_per_row,
            self.prep_base_ns,
            self.prep_ns_per_row,
            self.prep_ns_per_assignment,
            self.local_combine_base_ns,
            self.local_combine_ns_per_row,
        )
        if any(value < 0 for value in prices):
            raise ValueError("local-stage prices must be >= 0")

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> LocalStageEstimate:
        del model
        pack: list[tuple[float, ...]] = []
        prep: list[tuple[float, ...]] = []
        local: list[tuple[float, ...]] = []
        for layer in range(work.num_layers):
            assignments = tuple(sum(row) for row in work.assignments_lre[layer])
            dispatch_out = tuple(sum(row) for row in work.dispatch_rows_lsd[layer])
            dispatch_in = tuple(
                sum(work.dispatch_rows_lsd[layer][src][dst] for src in range(work.num_endpoints))
                for dst in range(work.num_endpoints)
            )
            combine_in = tuple(
                sum(work.combine_rows_lsd[layer][src][dst] for src in range(work.num_endpoints))
                for dst in range(work.num_endpoints)
            )
            pack.append(
                tuple(self.pack_base_ns + self.pack_ns_per_row * rows for rows in dispatch_out)
            )
            prep.append(
                tuple(
                    self.prep_base_ns
                    + self.prep_ns_per_row * dispatch_in[rank]
                    + self.prep_ns_per_assignment * assignments[rank]
                    for rank in range(work.num_endpoints)
                )
            )
            local.append(
                tuple(
                    self.local_combine_base_ns + self.local_combine_ns_per_row * rows
                    for rows in combine_in
                )
            )
        return LocalStageEstimate(
            pack_ns_lr=tuple(pack),
            prep_ns_lr=tuple(prep),
            local_combine_ns_lr=tuple(local),
            details={
                "prices_ns": {
                    "pack_base": self.pack_base_ns,
                    "pack_per_row": self.pack_ns_per_row,
                    "prep_base": self.prep_base_ns,
                    "prep_per_row": self.prep_ns_per_row,
                    "prep_per_assignment": self.prep_ns_per_assignment,
                    "local_combine_base": self.local_combine_base_ns,
                    "local_combine_per_row": self.local_combine_ns_per_row,
                }
            },
        )


@dataclass(frozen=True, slots=True)
class ReadyTimeNvlinkCostModel:
    """Compose P -> Dispatch -> H -> Core -> Combine -> L as ready times."""

    platform_id: str
    profile_id: str
    core: CoreCostModel
    dispatch: A2APhaseModel
    combine: A2APhaseModel
    local: LocalStageCostModel = field(default_factory=LinearRowLocalStageCost)
    phase_release_contract: str = "rank_ready"
    schedule_contract: str = "async"

    def __post_init__(self) -> None:
        if not self.platform_id or not self.profile_id:
            raise ValueError("platform_id and profile_id must be non-empty")
        if self.phase_release_contract not in {"rank_ready", "aligned"}:
            raise ValueError("phase_release_contract must be rank_ready or aligned")
        if self.schedule_contract not in {"async", "settled"}:
            raise ValueError("schedule_contract must be async or settled")

    def _phase_release(self, values: Float1D) -> Float1D:
        if self.phase_release_contract == "rank_ready":
            return values
        frontier = max(values)
        return tuple(frontier for _ in values)

    def _schedule(self, values: Float1D) -> Float1D:
        if self.schedule_contract == "async":
            return values
        frontier = max(values)
        return tuple(frontier for _ in values)

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> PlatformEstimate:
        """Estimate from the historical all-zero step origin."""

        return self.estimate_from_ready(
            model,
            work,
            tuple(0.0 for _ in range(work.num_endpoints)),
        )

    def estimate_from_ready(
        self,
        model: MoEModelSpec,
        work: MappedStepWork,
        initial_ready_ns_r: Sequence[float],
    ) -> PlatformEstimate:
        """Estimate from an explicit per-rank ready-time vector.

        The result remains on the caller's absolute time axis.  In particular,
        ``cost_ns`` is ``max(final_ready)`` rather than an elapsed-time delta.
        """

        if work.num_layers != model.num_layers or work.num_experts != model.num_experts:
            raise ValueError("work descriptor shape does not match model")
        ready = tuple(float(value) for value in initial_ready_ns_r)
        if len(ready) != work.num_endpoints:
            raise ValueError("initial_ready_ns_r needs one value per endpoint")
        if any(not isfinite(value) for value in ready):
            raise ValueError("initial_ready_ns_r values must be finite")
        core = self.core.estimate(model, work)
        local = self.local.estimate(model, work)
        if len(core.core_ns_lr) != work.num_layers:
            raise ValueError("core estimate layer count does not match work")

        ready_in_l: list[Float1D] = []
        pack_done_l: list[Float1D] = []
        dispatch_release_l: list[Float1D] = []
        dispatch_done_l: list[Float1D] = []
        prep_done_l: list[Float1D] = []
        core_done_l: list[Float1D] = []
        combine_release_l: list[Float1D] = []
        combine_done_l: list[Float1D] = []
        local_done_l: list[Float1D] = []
        ready_out_l: list[Float1D] = []
        dispatch_details_l: list[Mapping[str, object]] = []
        combine_details_l: list[Mapping[str, object]] = []
        endpoint_residence_l: list[Float1D] = []
        layer_total: list[float] = []
        critical_endpoint: list[int] = []
        core_critical_endpoint: list[int] = []
        fabric_critical_endpoint: list[int] = []

        for layer in range(work.num_layers):
            ready_in_l.append(ready)
            pack_done = tuple(
                ready[rank] + local.pack_ns_lr[layer][rank]
                for rank in range(work.num_endpoints)
            )
            dispatch_release = self._phase_release(pack_done)
            dispatch_completion = self.dispatch.complete(
                dispatch_release,
                work.dispatch_rows_lsd[layer],
                model.dispatch_row_bytes,
            )
            prep_done = tuple(
                dispatch_completion.done_ns_r[rank] + local.prep_ns_lr[layer][rank]
                for rank in range(work.num_endpoints)
            )
            core_done = tuple(
                prep_done[rank] + core.core_ns_lr[layer][rank]
                for rank in range(work.num_endpoints)
            )
            combine_release = self._phase_release(core_done)
            combine_completion = self.combine.complete(
                combine_release,
                work.combine_rows_lsd[layer],
                model.combine_row_bytes,
            )
            local_done = tuple(
                combine_completion.done_ns_r[rank] + local.local_combine_ns_lr[layer][rank]
                for rank in range(work.num_endpoints)
            )
            ready_out = self._schedule(local_done)

            pack_done_l.append(pack_done)
            dispatch_release_l.append(dispatch_release)
            dispatch_done_l.append(dispatch_completion.done_ns_r)
            prep_done_l.append(prep_done)
            core_done_l.append(core_done)
            combine_release_l.append(combine_release)
            combine_done_l.append(combine_completion.done_ns_r)
            local_done_l.append(local_done)
            ready_out_l.append(ready_out)
            dispatch_details_l.append(
                {
                    "regime": dispatch_completion.regime,
                    "tx_done_ns_r": dispatch_completion.tx_done_ns_r,
                    "source_share_done_ns_r": dispatch_completion.source_share_done_ns_r,
                    "rx_done_ns_r": dispatch_completion.rx_done_ns_r,
                    "critical_rx_suffix_r": dispatch_completion.critical_rx_suffix_r,
                    **dict(dispatch_completion.details),
                }
            )
            combine_details_l.append(
                {
                    "regime": combine_completion.regime,
                    "tx_done_ns_r": combine_completion.tx_done_ns_r,
                    "source_share_done_ns_r": combine_completion.source_share_done_ns_r,
                    "rx_done_ns_r": combine_completion.rx_done_ns_r,
                    "critical_rx_suffix_r": combine_completion.critical_rx_suffix_r,
                    **dict(combine_completion.details),
                }
            )
            residence = tuple(
                dispatch_completion.done_ns_r[rank] - dispatch_release[rank]
                + combine_completion.done_ns_r[rank] - combine_release[rank]
                for rank in range(work.num_endpoints)
            )
            endpoint_residence_l.append(residence)
            layer_total.append(max(ready_out) - max(ready))
            critical_endpoint.append(max(range(work.num_endpoints), key=ready_out.__getitem__))
            core_critical_endpoint.append(
                max(range(work.num_endpoints), key=core.core_ns_lr[layer].__getitem__)
            )
            fabric_critical_endpoint.append(
                max(range(work.num_endpoints), key=residence.__getitem__)
            )
            ready = ready_out

        total_ns = max(ready)
        breakdown = CostBreakdown(
            total_ns=total_ns,
            layer_total_ns=tuple(layer_total),
            core_ns_lr=core.core_ns_lr,
            shared_comm_ns_l=tuple(0.0 for _ in range(work.num_layers)),
            endpoint_ns_lr=tuple(endpoint_residence_l),
            critical_endpoint_l=tuple(critical_endpoint),
            core_critical_endpoint_l=tuple(core_critical_endpoint),
            fabric_critical_endpoint_l=tuple(fabric_critical_endpoint),
            composer="ready_time_nvlink_v1",
            core_demand_ns=sum(sum(row) for row in core.core_ns_lr),
            fabric_demand_ns=sum(sum(row) for row in endpoint_residence_l),
        )
        timeline = {
            "schedule_contract": self.schedule_contract,
            "phase_release_contract": self.phase_release_contract,
            "ready_in_ns_lr": tuple(ready_in_l),
            "pack_done_ns_lr": tuple(pack_done_l),
            "dispatch_release_ns_lr": tuple(dispatch_release_l),
            "dispatch_done_ns_lr": tuple(dispatch_done_l),
            "prep_done_ns_lr": tuple(prep_done_l),
            "core_done_ns_lr": tuple(core_done_l),
            "combine_release_ns_lr": tuple(combine_release_l),
            "combine_done_ns_lr": tuple(combine_done_l),
            # Keep the pre-schedule frontier.  In the settled contract
            # ``ready_out`` is broadcast to every rank, so it cannot identify
            # the actual layer-tail straggler or tied critical ranks.
            "local_done_ns_lr": tuple(local_done_l),
            "ready_out_ns_lr": tuple(ready_out_l),
            "dispatch_details_l": tuple(dispatch_details_l),
            "combine_details_l": tuple(combine_details_l),
        }
        return PlatformEstimate(
            platform_id=self.platform_id,
            cost_ns=total_ns,
            breakdown=breakdown,
            provenance=(
                f"core:{self.core.name}:{core.estimate_kind}",
                f"dispatch:{self.dispatch.name}",
                f"combine:{self.combine.name}",
                f"local:{self.local.name}",
                f"phase_release:{self.phase_release_contract}",
                f"schedule:{self.schedule_contract}",
                f"profile:{self.profile_id}",
            ),
            adapter_details={
                "core": dict(core.details),
                "local": dict(local.details),
                "timeline": timeline,
            },
        )

    def transition_layer(
        self,
        model: MoEModelSpec,
        work: MappedStepWork,
        ready_in_ns_r: Sequence[float],
    ) -> ReadyTimeLayerTransition:
        """Run one exact layer transition from an arbitrary ready vector."""

        if model.num_layers != 1 or work.num_layers != 1:
            raise ValueError("transition_layer requires a one-layer model and work")
        estimate = self.estimate_from_ready(model, work, ready_in_ns_r)
        timeline = estimate.adapter_details["timeline"]
        ready_in = tuple(timeline["ready_in_ns_lr"][0])
        ready_out = tuple(timeline["ready_out_ns_lr"][0])
        local_done = tuple(timeline["local_done_ns_lr"][0])
        return ReadyTimeLayerTransition(
            ready_in_ns_r=ready_in,
            ready_out_ns_r=ready_out,
            local_done_ns_r=local_done,
            details={
                "platform_id": estimate.platform_id,
                "profile_id": self.profile_id,
                "schedule_contract": self.schedule_contract,
                "phase_release_contract": self.phase_release_contract,
                "mapping_id": work.mapping_id,
            },
        )
