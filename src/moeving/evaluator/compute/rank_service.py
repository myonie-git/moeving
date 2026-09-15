"""Rank-local device Core service models for Serving execution modes.

The production GPU backend consumes one rank's complete expert-token
histogram and evaluates the config-aware FUSED018 Wave formula.  The
historical per-expert V11 sum remains available as an explicit legacy control;
both share this interface, so changing Core service does not change A2A or
PacketSim semantics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Protocol

from moeving.evaluator.compute.fused_wave import card_profile_path
from moeving.evaluator.cost import CoreEstimate
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork


@dataclass(frozen=True, slots=True)
class DeviceCoreServiceResult:
    """Service time for one rank's complete expert-token histogram."""

    service_ns: float
    expert_tokens_e: tuple[int, ...]
    expert_service_ns_e: tuple[float, ...] | None
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.service_ns < 0:
            raise ValueError("device Core service must be >= 0")
        if (
            self.expert_service_ns_e is not None
            and len(self.expert_tokens_e) != len(self.expert_service_ns_e)
        ):
            raise ValueError("expert token and service vectors must have equal length")
        if any(tokens < 0 for tokens in self.expert_tokens_e):
            raise ValueError("expert token histogram must be non-negative")
        if self.expert_service_ns_e is not None and any(
            service < 0 for service in self.expert_service_ns_e
        ):
            raise ValueError("per-expert service must be non-negative")


@dataclass(frozen=True, slots=True)
class MappedStepCoreServiceResult:
    """Exact rank-local Core services for one already-lowered mapped Step."""

    core_service_ns_lr: tuple[tuple[float, ...], ...]
    layer_critical_ns_l: tuple[float, ...]
    critical_ns_total: float
    selector_config_exact_all: bool | None
    extrapolated_any: bool | None
    approximate_rank_layer_count: int | None
    wave_identified_all: bool | None
    wave_unidentified_rank_layer_count: int | None


class DeviceCoreService(Protocol):
    """Estimate one rank-local Core from the full expert histogram."""

    name: str

    def estimate(
        self,
        expert_token_histogram: Sequence[int],
        *,
        received_rows: int | None = None,
        resident_slots: int | None = None,
    ) -> DeviceCoreServiceResult: ...


@lru_cache(maxsize=4_096)
def _predict_vllm018_wave_cached(
    card: str,
    shape: str,
    histogram: tuple[int, ...],
    dtype: str,
    received_rows: int | None,
    resident_slots: int | None,
    allow_extrapolation: bool,
    profile: str | None = None,
):
    from moeving.evaluator.compute.fused_wave import (
        predict_fused_vllm018_wave_rank,
    )

    return predict_fused_vllm018_wave_rank(
        card,
        shape,
        histogram,
        dtype=dtype,
        received_rows=received_rows,
        resident_slots=resident_slots,
        allow_extrapolation=allow_extrapolation,
        **({"profile": profile} if profile is not None else {}),
    )


@dataclass(frozen=True, slots=True)
class Vllm018FusedRankService:
    """Rank-level grouped/fused Wave Core calibrated on vLLM 0.18.

    The service selects the measured Triton configuration and counts discrete
    W13/W2 CTA waves for the complete ragged histogram.  It never falls back
    to the old Smooth pooled-bandwidth approximation.  A grouped kernel has no
    physically valid decomposition into independent per-expert times, so
    ``expert_service_ns_e`` is intentionally ``None``.
    """

    card: str
    shape: str
    dtype: str = "bf16"
    allow_extrapolation: bool = False
    name: str = "fused018_wave_rank"
    profile: str | None = None
    accepts_exact_work_context: ClassVar[bool] = True

    def __post_init__(self) -> None:
        card = str(self.card).strip().lower()
        shape = str(self.shape).strip().lower()
        dtype = str(self.dtype).strip().lower()
        object.__setattr__(self, "card", card)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)
        if self.profile is None:
            object.__setattr__(self, "profile", str(card_profile_path(card)))
        else:
            object.__setattr__(self, "profile", str(Path(self.profile).resolve()))
        # Validate the platform/shape binding at construction time without
        # charging a kernel launch: an all-zero rank is defined as zero work.
        prediction = _predict_vllm018_wave_cached(
            card,
            shape,
            (0,),
            dtype,
            0,
            1,
            bool(self.allow_extrapolation),
            self.profile,
        )
        object.__setattr__(self, "card", prediction.card)
        object.__setattr__(self, "shape", prediction.shape)

    def estimate(
        self,
        expert_token_histogram: Sequence[int],
        *,
        received_rows: int | None = None,
        resident_slots: int | None = None,
    ) -> DeviceCoreServiceResult:
        raw_histogram = tuple(expert_token_histogram)
        if not raw_histogram:
            raise ValueError("expert token histogram must be non-empty")
        try:
            histogram = tuple(int(tokens) for tokens in raw_histogram)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("expert token histogram must contain integer counts") from exc
        if any(
            isinstance(tokens, bool) or tokens != normalized
            for tokens, normalized in zip(raw_histogram, histogram, strict=True)
        ):
            raise ValueError("expert token histogram must contain integer counts")
        if any(tokens < 0 for tokens in histogram):
            raise ValueError("expert token histogram must be non-negative")

        prediction = _predict_vllm018_wave_cached(
            self.card,
            self.shape,
            histogram,
            self.dtype,
            received_rows,
            resident_slots,
            bool(self.allow_extrapolation),
            self.profile,
        )
        return DeviceCoreServiceResult(
            service_ns=prediction.service_ns,
            expert_tokens_e=histogram,
            expert_service_ns_e=None,
            details={
                "aggregation": "fused018_wave_rank_histogram",
                "runtime": "vllm_0_18_fused_experts",
                "formula_id": prediction.formula_id,
                "estimate_kind": "calibrated_fused018_wave",
                "card": prediction.card,
                "shape": prediction.shape,
                "dtype": prediction.dtype,
                "active_experts": prediction.k_experts,
                "total_assignments": prediction.sum_tokens,
                "received_rows": prediction.rows,
                "resident_slots": prediction.resident_slots,
                "rows_contract": "exact_incoming_dispatch_rows",
                "selector_experts_contract": "exact_resident_slots",
                "selector_k_bucket": prediction.k_bucket,
                "block_m": prediction.block_m,
                "config": dict(prediction.config),
                "requested_config": dict(prediction.requested_config),
                "selector_config_exact": prediction.selector_config_exact,
                "smooth_fallback_used": False,
                "block_n": prediction.block_n,
                "tiles": prediction.tiles,
                "ctas_w13": prediction.ctas_w13,
                "ctas_w2": prediction.ctas_w2,
                "capacity_ctas": prediction.capacity_ctas,
                "waves_w13": prediction.waves_w13,
                "waves_w2": prediction.waves_w2,
                "wave_identified_w13": prediction.wave_identified_w13,
                "wave_identified_w2": prediction.wave_identified_w2,
                "wave_identified": prediction.wave_identified,
                "wave_ns": prediction.wave_ns,
                "gemm_floor_ns": prediction.gemm_floor_ns,
                "overhead_ns": prediction.overhead_ns,
                "extrapolated": prediction.extrapolated,
                "grouped_fused_concurrency_modeled": True,
                "per_expert_service_decomposition_available": False,
                "external_hbm_charge_allowed": False,
                "profile_schema": prediction.profile_schema,
                "profile_path": prediction.profile_path,
                "profile_sha256": prediction.profile_sha256,
                "source_files_sha256": dict(prediction.source_files_sha256),
                "runtime_stack": prediction.runtime_stack,
            },
        )




def estimate_mapped_rank_core(
    core: DeviceCoreService,
    work: MappedStepWork,
    *,
    layer: int,
    rank: int,
) -> DeviceCoreServiceResult:
    """Evaluate one rank with the exact work already produced by lowering."""

    received_rows = sum(
        work.dispatch_rows_lsd[layer][source][rank]
        for source in range(work.num_endpoints)
    )
    resident_slots = (
        None
        if work.resident_slots_lr is None
        else work.resident_slots_lr[layer][rank]
    )
    histogram = work.assignments_lre[layer][rank]
    if not getattr(core, "accepts_exact_work_context", False):
        # Preserve the historical one-argument service seam for lightweight
        # analytical/test cores.  FUSED018 declares the marker above and can
        # therefore never fall back to an inferred context.
        return core.estimate(histogram)
    return core.estimate(
        histogram,
        received_rows=received_rows,
        resident_slots=resident_slots,
    )


def estimate_mapped_step_core(
    core: DeviceCoreService,
    work: MappedStepWork,
) -> MappedStepCoreServiceResult:
    """Score a full mapped Step using its exact rows, slots, and histograms."""

    results_lr = tuple(
        tuple(
            estimate_mapped_rank_core(core, work, layer=layer, rank=rank)
            for rank in range(work.num_endpoints)
        )
        for layer in range(work.num_layers)
    )
    services_lr = tuple(
        tuple(float(result.service_ns) for result in layer_results)
        for layer_results in results_lr
    )
    critical_l = tuple(max(layer_services) for layer_services in services_lr)
    details = tuple(
        result.details for layer_results in results_lr for result in layer_results
    )
    selector_available = bool(details) and all(
        "selector_config_exact" in detail for detail in details
    )
    if selector_available:
        approximate = tuple(
            not bool(detail["selector_config_exact"])
            or bool(detail.get("extrapolated", False))
            for detail in details
        )
        selector_exact_all: bool | None = all(
            bool(detail["selector_config_exact"]) for detail in details
        )
        extrapolated_any: bool | None = any(
            bool(detail.get("extrapolated", False)) for detail in details
        )
        approximate_count: int | None = sum(approximate)
    else:
        selector_exact_all = None
        extrapolated_any = None
        approximate_count = None
    wave_identity_available = bool(details) and all(
        "wave_identified" in detail for detail in details
    )
    if wave_identity_available:
        wave_identified_all: bool | None = all(
            bool(detail["wave_identified"]) for detail in details
        )
        wave_unidentified_count: int | None = sum(
            not bool(detail["wave_identified"]) for detail in details
        )
    else:
        wave_identified_all = None
        wave_unidentified_count = None
    return MappedStepCoreServiceResult(
        core_service_ns_lr=services_lr,
        layer_critical_ns_l=critical_l,
        critical_ns_total=sum(critical_l),
        selector_config_exact_all=selector_exact_all,
        extrapolated_any=extrapolated_any,
        approximate_rank_layer_count=approximate_count,
        wave_identified_all=wave_identified_all,
        wave_unidentified_rank_layer_count=wave_unidentified_count,
    )


def estimate_histogram_search_proxy(
    core: DeviceCoreService,
    expert_token_histogram: Sequence[int],
) -> DeviceCoreServiceResult:
    """Compatibility proxy for histogram-only candidate generators.

    Final PAP execution must call :func:`estimate_mapped_rank_core`.  A few
    search heuristics expose only a histogram callback and cannot reconstruct
    unique Dispatch rows or physical slots.  Keep their old random-routing
    approximation explicit and labelled instead of silently mixing it into
    measured simulator timing.
    """

    histogram = tuple(int(value) for value in expert_token_histogram)
    if isinstance(core, Vllm018FusedRankService):
        active_experts = sum(value > 0 for value in histogram)
        assignments = sum(histogram)
        received_rows = math.ceil(assignments / 1.5) if assignments else 0
        result = core.estimate(
            histogram,
            received_rows=received_rows,
            resident_slots=max(1, active_experts),
        )
        return DeviceCoreServiceResult(
            service_ns=result.service_ns,
            expert_tokens_e=result.expert_tokens_e,
            expert_service_ns_e=result.expert_service_ns_e,
            details={
                **result.details,
                "input_contract": "search_only_histogram_proxy",
                "not_valid_for_final_pap_timing": True,
            },
        )
    return core.estimate(histogram)


__all__ = [
    "DeviceCoreService",
    "DeviceCoreServiceResult",
    "estimate_histogram_search_proxy",
    "estimate_mapped_rank_core",
    "estimate_mapped_step_core",
    "MappedStepCoreServiceResult",
    "Vllm018FusedRankService",
]


# ---------------------------------------------------------------------------
# Step-level compute model over one card profile (shape resolved per model)
# ---------------------------------------------------------------------------


def intermediate_size(model: MoEModelSpec, layer: int) -> int:
    """SwiGLU intermediate size of ``layer`` (the ``w13`` operator's half width)."""

    from moeving.evaluator.model import GemmOperator

    program = model.program_for_layer(layer)
    w13 = next(
        (op for op in program.operators if isinstance(op, GemmOperator) and op.name == "w13"),
        None,
    )
    if w13 is None or w13.in_features != model.hidden_size or w13.out_features % 2:
        raise ValueError("FUSED018 requires a homogeneous SwiGLU w13 operator")
    return w13.out_features // 2


def _validate_bf16(model: MoEModelSpec) -> None:
    if model.activation_dtype_bytes != 2 or model.weight_dtype_bytes != 2:
        raise ValueError("FUSED018 profiles are calibrated only for BF16")


class FusedWaveRankCore:
    """Compute model ``G`` of one calibrated card, bound to a compact profile.

    The core resolves the calibrated expert shape of a served model by its
    ``(hidden, inter, top_k)`` signature, so any model with a calibrated
    geometry works without a name mapping.  It serves both the frozen
    step-level contract (``estimate``) and the incremental pricer's per-rank
    query (``rank_time_ns`` / ``layer_key``).
    """

    def __init__(self, *, card: str, profile_path: str | Path, allow_extrapolation: bool = False) -> None:
        from moeving.evaluator.compute.fused_wave import load_wave_profile, wave_profile_sha256

        self.card = str(card).strip().lower()
        self.profile_path = Path(profile_path).resolve()
        self.allow_extrapolation = bool(allow_extrapolation)
        self.blob = load_wave_profile(self.profile_path)
        if self.card not in self.blob["cards"]:
            raise ValueError(f"card {card!r} is not in profile {self.profile_path}")
        self.card_profile = self.blob["cards"][self.card]
        self.profile_sha256 = wave_profile_sha256(self.profile_path)
        self.signatures: dict[tuple[int, int, int], str] = {}
        for shape, payload in self.card_profile["shapes"].items():
            signature = (int(payload["hidden"]), int(payload["inter"]), int(payload.get("topk", 8)))
            if signature in self.signatures:
                raise ValueError(f"ambiguous FUSED018 shape signature {signature}")
            self.signatures[signature] = str(shape)
        self.name = f"fused018-wave-{self.card}"
        self._services: dict[str, Vllm018FusedRankService] = {}

    # -- shape binding ------------------------------------------------------
    def shape_for(self, model: MoEModelSpec, layer: int = 0) -> str:
        signature = (int(model.hidden_size), intermediate_size(model, layer), int(model.top_k))
        try:
            return self.signatures[signature]
        except KeyError as exc:
            raise ValueError(
                f"no FUSED018 calibration for expert shape {signature} (hidden, inter, top_k) "
                f"on card {self.card!r}"
            ) from exc

    def service_for(self, model: MoEModelSpec, layer: int = 0) -> Vllm018FusedRankService:
        shape = self.shape_for(model, layer)
        service = self._services.get(shape)
        if service is None:
            service = Vllm018FusedRankService(
                card=self.card,
                shape=shape,
                allow_extrapolation=self.allow_extrapolation,
                profile=str(self.profile_path),
            )
            self._services[shape] = service
        return service

    # -- RankCoreQuery (incremental pricer) ---------------------------------
    def layer_key(self, model: MoEModelSpec, layer: int) -> object:
        return (self.card, self.shape_for(model, layer), str(self.profile_path))

    def rank_time_ns(
        self,
        model: MoEModelSpec,
        layer: int,
        counts: Sequence[int],
        received_rows: int,
        resident_slots: int,
    ) -> float:
        _validate_bf16(model)
        histogram = tuple(int(c) for c in counts) or (0,)
        result = self.service_for(model, layer).estimate(
            histogram, received_rows=int(received_rows), resident_slots=int(resident_slots)
        )
        return float(result.service_ns)

    # -- CoreCostModel (frozen step contract) --------------------------------
    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> CoreEstimate:
        _validate_bf16(model)
        rows: list[tuple[float, ...]] = []
        tiles_total = 0
        for layer in range(work.num_layers):
            service = self.service_for(model, layer)
            values: list[float] = []
            for rank in range(work.num_endpoints):
                result = estimate_mapped_rank_core(service, work, layer=layer, rank=rank)
                values.append(float(result.service_ns))
                tiles_total += int(result.details.get("tiles", 0))
            rows.append(tuple(values))
        return CoreEstimate(
            core_ns_lr=tuple(rows),
            details={
                "card": self.card,
                "profile_path": str(self.profile_path),
                "profile_sha256": self.profile_sha256,
                "tiles_total": tiles_total,
                "selector_contract": "exact_resident_slots",
                "rows_contract": "exact_incoming_dispatch_rows",
                "aggregation": "one fused rank kernel per layer/rank",
            },
            estimate_kind="calibrated_fused018_wave",
        )
