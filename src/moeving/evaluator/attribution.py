"""Typed max-plus witnesses for the frozen V3 ready-time evaluator.

The scalar V3 score remains the optimization objective.  A witness merely
records which release/TX/source-share/RX-suffix bounds are active at the
current mapping so an optimizer can decide which discrete moves are worth an
exact rescore.  It is deliberately set-valued at ties.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import isclose

from moeving.evaluator.cost import PlatformEstimate
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork


class V3Phase(str, Enum):
    DISPATCH = "dispatch"
    COMBINE = "combine"


class V3PhaseBranch(str, Enum):
    RELEASE = "release"
    TX = "tx"
    SOURCE_SHARE = "source_share"
    RX_SUFFIX = "rx_suffix"


@dataclass(frozen=True, slots=True)
class V3SuffixMember:
    source_rank: int
    destination_rank: int
    release_ns: float
    rows: int
    bytes: int


@dataclass(frozen=True, slots=True)
class V3CriticalRxSuffix:
    pivot_source_rank: int
    members: tuple[V3SuffixMember, ...]
    suffix_bytes: int
    bound_ns: float


@dataclass(frozen=True, slots=True)
class V3BranchBound:
    branch: V3PhaseBranch
    bound_ns: float
    slack_ns: float
    predecessor_ranks: tuple[int, ...]
    tied_suffixes: tuple[V3CriticalRxSuffix, ...] = ()


@dataclass(frozen=True, slots=True)
class V3EndpointBranchWitness:
    rank: int
    release_ns: float
    startup_ns: float
    done_ns: float
    branch_frontier_ns: float
    active_branches: tuple[V3PhaseBranch, ...]
    canonical_branch: V3PhaseBranch
    bounds: tuple[V3BranchBound, ...]
    runner_up_slack_ns: float

    def bound(self, branch: V3PhaseBranch) -> V3BranchBound:
        return next(row for row in self.bounds if row.branch is branch)


@dataclass(frozen=True, slots=True)
class V3RankFrontier:
    frontier_ns: float
    critical_ranks: tuple[int, ...]
    canonical_rank: int
    slack_ns_r: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class V3PhaseWitness:
    phase: V3Phase
    regime: str
    endpoint_r: tuple[V3EndpointBranchWitness, ...]
    done_frontier: V3RankFrontier


@dataclass(frozen=True, slots=True)
class V3LayerWitness:
    layer: int
    dispatch: V3PhaseWitness
    combine: V3PhaseWitness
    core_service_ns_r: tuple[float, ...]
    core_service_frontier: V3RankFrontier
    core_done_ns_r: tuple[float, ...]
    core_done_frontier: V3RankFrontier
    local_done_ns_r: tuple[float, ...]
    layer_frontier: V3RankFrontier


@dataclass(frozen=True, slots=True)
class V3BranchWitness:
    platform_id: str
    cost_ns: float
    phase_release_contract: str
    schedule_contract: str
    layers: tuple[V3LayerWitness, ...]


@dataclass(frozen=True, slots=True)
class V3LayerEvaluation:
    """One exact scalar evaluation and its non-rescored branch witness."""

    score_ns: float
    witness: V3LayerWitness


_ABS_TOL_NS = 1e-6
_REL_TOL = 1e-12


def _close(left: float, right: float) -> bool:
    return isclose(left, right, rel_tol=_REL_TOL, abs_tol=_ABS_TOL_NS)


def _frontier(values: Sequence[float]) -> V3RankFrontier:
    frozen = tuple(float(value) for value in values)
    if not frozen:
        raise ValueError("a V3 frontier must contain at least one rank")
    value = max(frozen)
    critical = tuple(rank for rank, candidate in enumerate(frozen) if _close(candidate, value))
    return V3RankFrontier(
        frontier_ns=value,
        critical_ranks=critical,
        canonical_rank=critical[0],
        slack_ns_r=tuple(max(0.0, value - candidate) for candidate in frozen),
    )


def _matrix(value: object, *, name: str) -> tuple[tuple[float, ...], ...]:
    try:
        return tuple(tuple(float(item) for item in row) for row in value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"V3 timeline field {name!r} is not a matrix") from exc


def _details(value: object, *, name: str) -> tuple[Mapping[str, object], ...]:
    try:
        rows = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"V3 timeline field {name!r} is not a sequence") from exc
    if not all(isinstance(row, Mapping) for row in rows):
        raise ValueError(f"V3 timeline field {name!r} contains non-mappings")
    return rows  # type: ignore[return-value]


def _float_row(details: Mapping[str, object], key: str, endpoints: int) -> tuple[float, ...]:
    try:
        row = tuple(float(value) for value in details[key])  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"V3 phase details omit numeric field {key!r}") from exc
    if len(row) != endpoints:
        raise ValueError(f"V3 phase field {key!r} has the wrong endpoint count")
    return row


def _phase_witness(
    *,
    phase: V3Phase,
    release_ns_r: tuple[float, ...],
    done_ns_r: tuple[float, ...],
    rows_sr: Sequence[Sequence[int]],
    row_bytes: int,
    details: Mapping[str, object],
) -> V3PhaseWitness:
    endpoints = len(release_ns_r)
    if len(done_ns_r) != endpoints:
        raise ValueError("V3 phase release/done endpoint counts differ")
    rows = tuple(tuple(int(value) for value in row) for row in rows_sr)
    if len(rows) != endpoints or any(len(row) != endpoints for row in rows):
        raise ValueError("V3 witness traffic matrix shape differs from the timeline")

    tx_done = _float_row(details, "tx_done_ns_r", endpoints)
    source_done = _float_row(details, "source_share_done_ns_r", endpoints)
    rx_done = _float_row(details, "rx_done_ns_r", endpoints)
    try:
        startup = float(details["startup_ns"])
        tx_rate = float(details["tx_bytes_per_ns"])
        rx_rate = float(details["rx_bytes_per_ns"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("V3 endpoint phase details omit startup/TX/RX rates") from exc
    if row_bytes <= 0 or tx_rate <= 0 or rx_rate <= 0:
        raise ValueError("V3 phase bytes and service rates must be positive")
    source_sharing = bool(details.get("source_sharing", True))
    bytes_sr = tuple(
        tuple(0 if src == dst else int(value) * row_bytes for dst, value in enumerate(row))
        for src, row in enumerate(rows)
    )
    qout = tuple(sum(row) for row in bytes_sr)

    endpoint_rows: list[V3EndpointBranchWitness] = []
    for dst in range(endpoints):
        incoming = [
            (release_ns_r[src], src, bytes_sr[src][dst], rows[src][dst])
            for src in range(endpoints)
            if bytes_sr[src][dst] > 0
        ]
        incoming.sort(key=lambda row: (row[0], row[1]))

        if incoming and source_sharing:
            source_candidates = tuple(
                (release_ns_r[src] + qout[src] / tx_rate, src)
                for _, src, _, _ in incoming
            )
            source_predecessors = tuple(
                src for value, src in source_candidates if _close(value, source_done[dst])
            )
        else:
            source_predecessors = (dst,)

        suffix_rows: list[V3CriticalRxSuffix] = []
        suffix_bytes = sum(value for _, _, value, _ in incoming)
        for position, (ready, src, _, _) in enumerate(incoming):
            candidate = ready + suffix_bytes / rx_rate
            if _close(candidate, rx_done[dst]):
                members = tuple(
                    V3SuffixMember(
                        source_rank=member_src,
                        destination_rank=dst,
                        release_ns=member_ready,
                        rows=member_rows,
                        bytes=member_bytes,
                    )
                    for member_ready, member_src, member_bytes, member_rows in incoming[position:]
                )
                suffix_rows.append(
                    V3CriticalRxSuffix(
                        pivot_source_rank=src,
                        members=members,
                        suffix_bytes=int(suffix_bytes),
                        bound_ns=candidate,
                    )
                )
            suffix_bytes -= incoming[position][2]

        branch_values = (
            (V3PhaseBranch.RELEASE, release_ns_r[dst], (dst,), ()),
            (V3PhaseBranch.TX, tx_done[dst], (dst,), ()),
            (
                V3PhaseBranch.SOURCE_SHARE,
                source_done[dst],
                source_predecessors,
                (),
            ),
            (
                V3PhaseBranch.RX_SUFFIX,
                rx_done[dst],
                tuple(row.pivot_source_rank for row in suffix_rows),
                tuple(suffix_rows),
            ),
        )
        frontier = done_ns_r[dst] - startup
        if not _close(frontier, max(value for _, value, _, _ in branch_values)):
            raise ValueError("V3 phase branch reconstruction does not close to phase completion")
        bounds = tuple(
            V3BranchBound(
                branch=kind,
                bound_ns=value,
                slack_ns=max(0.0, frontier - value),
                predecessor_ranks=tuple(predecessors),
                tied_suffixes=tuple(suffixes),
            )
            for kind, value, predecessors, suffixes in branch_values
        )
        active = tuple(bound.branch for bound in bounds if _close(bound.bound_ns, frontier))
        positive_slacks = tuple(bound.slack_ns for bound in bounds if bound.slack_ns > _ABS_TOL_NS)
        endpoint_rows.append(
            V3EndpointBranchWitness(
                rank=dst,
                release_ns=release_ns_r[dst],
                startup_ns=startup,
                done_ns=done_ns_r[dst],
                branch_frontier_ns=frontier,
                active_branches=active,
                canonical_branch=active[0],
                bounds=bounds,
                runner_up_slack_ns=min(positive_slacks, default=0.0),
            )
        )

    return V3PhaseWitness(
        phase=phase,
        regime=str(details.get("regime", "unknown")),
        endpoint_r=tuple(endpoint_rows),
        done_frontier=_frontier(done_ns_r),
    )


def extract_v3_branch_witness(
    *,
    estimate: PlatformEstimate,
    model: MoEModelSpec,
    work: MappedStepWork,
) -> V3BranchWitness:
    """Reconstruct the frozen V3 active-branch DAG without rescoring work."""

    if estimate.breakdown.composer != "ready_time_nvlink_v1":
        raise ValueError("V3 branch witness requires the ready-time V3 composer")
    raw_timeline = estimate.adapter_details.get("timeline")
    if not isinstance(raw_timeline, Mapping):
        raise ValueError("V3 estimate does not contain a timeline")
    phase_release = str(raw_timeline.get("phase_release_contract", ""))
    schedule = str(raw_timeline.get("schedule_contract", ""))
    if phase_release != "rank_ready" or schedule != "settled":
        raise ValueError("V3 branch witness requires rank_ready + settled")

    ready_in = _matrix(raw_timeline.get("ready_in_ns_lr"), name="ready_in_ns_lr")
    dispatch_release = _matrix(
        raw_timeline.get("dispatch_release_ns_lr"), name="dispatch_release_ns_lr"
    )
    dispatch_done = _matrix(
        raw_timeline.get("dispatch_done_ns_lr"), name="dispatch_done_ns_lr"
    )
    core_done = _matrix(raw_timeline.get("core_done_ns_lr"), name="core_done_ns_lr")
    combine_release = _matrix(
        raw_timeline.get("combine_release_ns_lr"), name="combine_release_ns_lr"
    )
    combine_done = _matrix(
        raw_timeline.get("combine_done_ns_lr"), name="combine_done_ns_lr"
    )
    local_done = _matrix(raw_timeline.get("local_done_ns_lr"), name="local_done_ns_lr")
    ready_out = _matrix(raw_timeline.get("ready_out_ns_lr"), name="ready_out_ns_lr")
    dispatch_details = _details(
        raw_timeline.get("dispatch_details_l"), name="dispatch_details_l"
    )
    combine_details = _details(
        raw_timeline.get("combine_details_l"), name="combine_details_l"
    )

    layers = work.num_layers
    matrices = (
        ready_in,
        dispatch_release,
        dispatch_done,
        core_done,
        combine_release,
        combine_done,
        local_done,
        ready_out,
    )
    if any(len(matrix) != layers for matrix in matrices):
        raise ValueError("V3 timeline layer count differs from the work descriptor")
    if len(dispatch_details) != layers or len(combine_details) != layers:
        raise ValueError("V3 phase details layer count differs from work")
    if len(estimate.breakdown.core_ns_lr) != layers:
        raise ValueError("V3 Core breakdown layer count differs from work")

    layer_rows: list[V3LayerWitness] = []
    for layer in range(layers):
        dispatch = _phase_witness(
            phase=V3Phase.DISPATCH,
            release_ns_r=dispatch_release[layer],
            done_ns_r=dispatch_done[layer],
            rows_sr=work.dispatch_rows_lsd[layer],
            row_bytes=model.dispatch_row_bytes,
            details=dispatch_details[layer],
        )
        combine = _phase_witness(
            phase=V3Phase.COMBINE,
            release_ns_r=combine_release[layer],
            done_ns_r=combine_done[layer],
            rows_sr=work.combine_rows_lsd[layer],
            row_bytes=model.combine_row_bytes,
            details=combine_details[layer],
        )
        service = tuple(float(value) for value in estimate.breakdown.core_ns_lr[layer])
        layer_frontier = _frontier(local_done[layer])
        if not all(_close(value, layer_frontier.frontier_ns) for value in ready_out[layer]):
            raise ValueError("settled ready_out does not equal the pre-settle layer frontier")
        layer_rows.append(
            V3LayerWitness(
                layer=layer,
                dispatch=dispatch,
                combine=combine,
                core_service_ns_r=service,
                core_service_frontier=_frontier(service),
                core_done_ns_r=core_done[layer],
                core_done_frontier=_frontier(core_done[layer]),
                local_done_ns_r=local_done[layer],
                layer_frontier=layer_frontier,
            )
        )

    if not _close(max(ready_out[-1]), estimate.cost_ns):
        raise ValueError("V3 witness final frontier does not close to the scalar score")
    return V3BranchWitness(
        platform_id=estimate.platform_id,
        cost_ns=estimate.cost_ns,
        phase_release_contract=phase_release,
        schedule_contract=schedule,
        layers=tuple(layer_rows),
    )


__all__ = [
    "V3BranchBound",
    "V3BranchWitness",
    "V3CriticalRxSuffix",
    "V3EndpointBranchWitness",
    "V3LayerWitness",
    "V3LayerEvaluation",
    "V3Phase",
    "V3PhaseBranch",
    "V3PhaseWitness",
    "V3RankFrontier",
    "V3SuffixMember",
    "extract_v3_branch_witness",
]
