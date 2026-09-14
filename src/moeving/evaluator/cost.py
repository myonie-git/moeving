"""Platform-cost ports and critical-path composition for mapping evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork

Float2D = tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class CoreEstimate:
    core_ns_lr: Float2D
    details: Mapping[str, object] = field(default_factory=dict)
    estimate_kind: str = "analytical"


@dataclass(frozen=True, slots=True)
class FabricEstimate:
    shared_ns_l: tuple[float, ...]
    endpoint_ns_lr: Float2D
    details: Mapping[str, object] = field(default_factory=dict)
    estimate_kind: str = "analytical"


class CoreCostModel(Protocol):
    name: str

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> CoreEstimate: ...


class FabricCostModel(Protocol):
    name: str

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> FabricEstimate: ...


class PlatformEstimator(Protocol):
    """Minimal seam shared by proxy and ready-time platform estimators."""

    platform_id: str
    profile_id: str

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> PlatformEstimate: ...


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    total_ns: float
    layer_total_ns: tuple[float, ...]
    core_ns_lr: Float2D
    shared_comm_ns_l: tuple[float, ...]
    endpoint_ns_lr: Float2D
    critical_endpoint_l: tuple[int | None, ...]
    core_critical_endpoint_l: tuple[int, ...]
    fabric_critical_endpoint_l: tuple[int, ...]
    composer: str
    core_demand_ns: float
    fabric_demand_ns: float


class ScheduleComposer(Protocol):
    name: str

    def compose(
        self,
        core: CoreEstimate,
        fabric: FabricEstimate,
    ) -> CostBreakdown: ...


def _validate_estimate_shapes(core: CoreEstimate, fabric: FabricEstimate) -> None:
    layers = len(core.core_ns_lr)
    if layers == 0 or any(not row for row in core.core_ns_lr):
        raise ValueError("core estimate must be a non-empty [layer, endpoint] array")
    endpoints = len(core.core_ns_lr[0])
    if any(len(row) != endpoints for row in core.core_ns_lr):
        raise ValueError("core estimate must be rectangular")
    if len(fabric.shared_ns_l) != layers or len(fabric.endpoint_ns_lr) != layers:
        raise ValueError("core and fabric estimates have different layer counts")
    if any(len(row) != endpoints for row in fabric.endpoint_ns_lr):
        raise ValueError("core and fabric estimates have different endpoint counts")


def _finish_breakdown(
    *,
    core: CoreEstimate,
    fabric: FabricEstimate,
    layer_total: list[float],
    critical_endpoint: list[int | None],
    core_critical_endpoint: list[int],
    fabric_critical_endpoint: list[int],
    composer: str,
) -> CostBreakdown:
    return CostBreakdown(
        total_ns=sum(layer_total),
        layer_total_ns=tuple(layer_total),
        core_ns_lr=core.core_ns_lr,
        shared_comm_ns_l=fabric.shared_ns_l,
        endpoint_ns_lr=fabric.endpoint_ns_lr,
        critical_endpoint_l=tuple(critical_endpoint),
        core_critical_endpoint_l=tuple(core_critical_endpoint),
        fabric_critical_endpoint_l=tuple(fabric_critical_endpoint),
        composer=composer,
        core_demand_ns=sum(sum(row) for row in core.core_ns_lr),
        fabric_demand_ns=sum(fabric.shared_ns_l)
        + sum(sum(max(value, 0.0) for value in row) for row in fabric.endpoint_ns_lr),
    )


@dataclass(frozen=True, slots=True)
class ScalarAdditiveComposer:
    """M0/M1: independently expose max Core and max endpoint pressure."""

    name: str = "scalar_additive"

    def compose(
        self,
        core: CoreEstimate,
        fabric: FabricEstimate,
    ) -> CostBreakdown:
        _validate_estimate_shapes(core, fabric)
        layer_total: list[float] = []
        critical_endpoint: list[int | None] = []
        core_critical_endpoint: list[int] = []
        fabric_critical_endpoint: list[int] = []
        for layer, core_row in enumerate(core.core_ns_lr):
            endpoint_row = fabric.endpoint_ns_lr[layer]
            core_rank = max(range(len(core_row)), key=core_row.__getitem__)
            fabric_rank = max(
                range(len(endpoint_row)), key=endpoint_row.__getitem__
            )
            layer_total.append(
                fabric.shared_ns_l[layer] + max(core_row) + max(endpoint_row)
            )
            critical_endpoint.append(None)
            core_critical_endpoint.append(core_rank)
            fabric_critical_endpoint.append(fabric_rank)
        return _finish_breakdown(
            core=core,
            fabric=fabric,
            layer_total=layer_total,
            critical_endpoint=critical_endpoint,
            core_critical_endpoint=core_critical_endpoint,
            fabric_critical_endpoint=fabric_critical_endpoint,
            composer=self.name,
        )


@dataclass(frozen=True, slots=True)
class LayerwiseCriticalRankComposer:
    """M2/M3: combine Core and aggregate endpoint pressure on one rank.

    This is a deliberately compact joint-pressure proxy.  The fabric adapter
    currently merges Dispatch and Combine pressure before composition, so the
    result is not a phase-accurate A2A critical-path simulation.
    """

    name: str = "layerwise_joint_pressure_proxy"

    def compose(
        self,
        core: CoreEstimate,
        fabric: FabricEstimate,
    ) -> CostBreakdown:
        _validate_estimate_shapes(core, fabric)
        layer_total: list[float] = []
        critical_endpoint: list[int | None] = []
        core_critical_endpoint: list[int] = []
        fabric_critical_endpoint: list[int] = []
        for layer, core_row in enumerate(core.core_ns_lr):
            endpoint_row = fabric.endpoint_ns_lr[layer]
            joint = tuple(c + e for c, e in zip(core_row, endpoint_row, strict=True))
            rank = max(range(len(joint)), key=joint.__getitem__)
            core_rank = max(range(len(core_row)), key=core_row.__getitem__)
            fabric_rank = max(
                range(len(endpoint_row)), key=endpoint_row.__getitem__
            )
            # Endpoint offsets describe which rank is most exposed to the
            # shared fabric service.  Negative offsets may model useful
            # compute/communication anti-alignment, but they cannot make a
            # layer cheaper than the physical fabric service itself.
            layer_total.append(
                fabric.shared_ns_l[layer] + max(joint[rank], 0.0)
            )
            critical_endpoint.append(rank)
            core_critical_endpoint.append(core_rank)
            fabric_critical_endpoint.append(fabric_rank)
        return _finish_breakdown(
            core=core,
            fabric=fabric,
            layer_total=layer_total,
            critical_endpoint=critical_endpoint,
            core_critical_endpoint=core_critical_endpoint,
            fabric_critical_endpoint=fabric_critical_endpoint,
            composer=self.name,
        )


@dataclass(frozen=True, slots=True)
class PlatformEstimate:
    platform_id: str
    cost_ns: float
    breakdown: CostBreakdown
    provenance: tuple[str, ...]
    adapter_details: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class PlatformCostModel:
    """Bind compute, fabric, and schedule semantics behind one adapter seam."""

    platform_id: str
    core: CoreCostModel
    fabric: FabricCostModel
    composer: ScheduleComposer
    profile_id: str

    def __post_init__(self) -> None:
        if not self.platform_id or not self.profile_id:
            raise ValueError("platform_id and profile_id must be non-empty")

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> PlatformEstimate:
        core_estimate = self.core.estimate(model, work)
        fabric_estimate = self.fabric.estimate(model, work)
        breakdown = self.composer.compose(core_estimate, fabric_estimate)
        return PlatformEstimate(
            platform_id=self.platform_id,
            cost_ns=breakdown.total_ns,
            breakdown=breakdown,
            provenance=(
                f"core:{self.core.name}:{core_estimate.estimate_kind}",
                f"fabric:{self.fabric.name}:{fabric_estimate.estimate_kind}",
                f"composer:{self.composer.name}",
                f"profile:{self.profile_id}",
            ),
            adapter_details={
                "core": dict(core_estimate.details),
                "fabric": dict(fabric_estimate.details),
            },
        )
