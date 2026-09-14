"""Platform-neutral resource-graph adapters for Exact/Fast WPF."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from moeving.evaluator.comm.ready_time import (
    PhaseCompletion,
    _validate_phase_inputs,
    traffic_regime,
)
from moeving.evaluator.comm.wpf import (
    ResourceKey,
    WholePathFlow,
    WholePathFluidSolution,
    solve_exact_wpf,
    solve_fast_wpf,
)


def _solve_resource_flows(
    flows: Sequence[WholePathFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
    fixed_iterations: int | None,
) -> tuple[WholePathFluidSolution, str]:
    if fixed_iterations is None:
        return (
            solve_exact_wpf(flows, capacity_bytes_per_ns),
            "exact_release_completion_calendar",
        )
    return (
        solve_fast_wpf(
            flows,
            capacity_bytes_per_ns,
            iterations=fixed_iterations,
        ),
        "fixed_iteration_interval_overlap",
    )


def _completion_from_resource_flows(
    *,
    release: tuple[float, ...],
    rows: tuple[tuple[int, ...], ...],
    flows: Sequence[WholePathFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
    fixed_iterations: int | None,
    completion_contract: str,
    model_name: str,
    platform_name: str,
    phase: str,
    layer: int,
    receiver_gate_eta: float,
    active_startup_ns: float,
    path_latency_ns_sd: tuple[tuple[float, ...], ...] | None,
    extra_details: Mapping[str, object] | None = None,
) -> PhaseCompletion:
    solution, evaluation_path = _solve_resource_flows(
        flows,
        capacity_bytes_per_ns,
        fixed_iterations,
    )
    tx_done = list(release)
    rx_done = list(release)
    latest_incoming: list[WholePathFlow | None] = [None] * len(release)
    by_id = {flow.flow_id: flow for flow in flows}
    for flow_id, finish in solution.flow_done_ns_by_id.items():
        flow = by_id[flow_id]
        tx_done[flow.src] = max(tx_done[flow.src], finish)
        if finish >= rx_done[flow.dst]:
            rx_done[flow.dst] = finish
            latest_incoming[flow.dst] = flow
    if completion_contract == "collective_full":
        done = tuple(
            max(release[rank], tx_done[rank], rx_done[rank]) for rank in range(len(release))
        )
    else:
        done = tuple(max(release[rank], rx_done[rank]) for rank in range(len(release)))
    details: dict[str, object] = {
        "model": model_name,
        "operator": "whole_path_preemptive_equal_share_fluid",
        "platform": platform_name,
        "evaluation_path": evaluation_path,
        "event_queue": fixed_iterations is None,
        "message_regime_switch": False,
        "phase": phase,
        "layer": layer,
        "flow_count": len(flows),
        "flow_done_ns_by_id": dict(solution.flow_done_ns_by_id),
        "flow_release_ns_by_id": {flow.flow_id: flow.release_ns for flow in flows},
        "flow_src_dst_by_id": {flow.flow_id: {"src": flow.src, "dst": flow.dst} for flow in flows},
        "path_resources_by_flow": {
            flow.flow_id: tuple(map(repr, flow.path_resources)) for flow in flows
        },
        "bottleneck_resource_by_id": {
            flow_id: repr(resource)
            for flow_id, resource in solution.bottleneck_resource_by_id.items()
        },
        "average_users_by_flow_resource": {
            flow_id: {repr(resource): value for resource, value in resources.items()}
            for flow_id, resources in solution.average_users_by_flow_resource.items()
        },
        "receiver_gate_eta": receiver_gate_eta,
        "active_startup_ns": active_startup_ns,
        "path_latency_ns_sd": path_latency_ns_sd,
        "fixed_iterations": solution.fixed_iterations,
        "iteration_max_relative_change": solution.iteration_max_relative_change,
        "resource_capacity_bytes_per_ns": {
            repr(resource): value for resource, value in capacity_bytes_per_ns.items()
        },
        "network_state_carried_across_phases": False,
    }
    if extra_details is not None:
        details.update(extra_details)
    return PhaseCompletion(
        done_ns_r=done,
        tx_done_ns_r=tuple(tx_done),
        source_share_done_ns_r=tuple(tx_done),
        rx_done_ns_r=tuple(rx_done),
        regime=traffic_regime(rows),
        critical_rx_suffix_r=tuple(
            None
            if flow is None
            else {
                "source": flow.src,
                "flow_id": flow.flow_id,
                "finish_ns": solution.flow_done_ns_by_id[flow.flow_id],
            }
            for flow in latest_incoming
        ),
        details=details,
    )


@dataclass(frozen=True, slots=True)
class ResourceGraphWholePathEqualShareA2ACompletion:
    """Lower an A2A matrix into a caller-supplied resource graph.

    ``fixed_iterations=None`` selects the Exact-WPF release/completion
    calendar.  A positive integer selects the corresponding Fast-WPF screen.
    The same adapter is used for a Mesh link graph and for an NVLink endpoint
    graph; only ``path_resources_sd`` and capacities differ.
    """

    path_resources_sd: tuple[tuple[tuple[ResourceKey, ...], ...], ...]
    capacity_bytes_per_ns: Mapping[ResourceKey, float]
    active_startup_ns: float = 0.0
    path_latency_ns_sd: tuple[tuple[float, ...], ...] | None = None
    receiver_gate_eta: float = 0.0
    fixed_iterations: int | None = None
    completion_contract: str = "collective_full"
    platform_name: str = "resource_graph"

    def __post_init__(self) -> None:
        endpoints = len(self.path_resources_sd)
        if endpoints == 0 or any(len(row) != endpoints for row in self.path_resources_sd):
            raise ValueError("path_resources_sd must be a non-empty square matrix")
        for src, row in enumerate(self.path_resources_sd):
            for dst, path in enumerate(row):
                if src != dst and not path:
                    raise ValueError("every remote endpoint pair needs a resource path")
                if len(set(path)) != len(path):
                    raise ValueError("a resource path must not repeat a resource")
        if self.active_startup_ns < 0 or not math.isfinite(self.active_startup_ns):
            raise ValueError("active_startup_ns must be finite and >= 0")
        if self.path_latency_ns_sd is not None:
            if len(self.path_latency_ns_sd) != endpoints or any(
                len(row) != endpoints for row in self.path_latency_ns_sd
            ):
                raise ValueError("path_latency_ns_sd must match the resource graph")
            if any(
                value < 0 or not math.isfinite(value)
                for row in self.path_latency_ns_sd
                for value in row
            ):
                raise ValueError("path latency must be finite and >= 0")
        if not 0.0 <= self.receiver_gate_eta <= 1.0:
            raise ValueError("receiver_gate_eta must be in [0, 1]")
        if self.fixed_iterations is not None and self.fixed_iterations <= 0:
            raise ValueError("fixed_iterations must be > 0 or None")
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
        capacity = dict(self.capacity_bytes_per_ns)
        if any(value <= 0 or not math.isfinite(float(value)) for value in capacity.values()):
            raise ValueError("resource capacities must be finite and > 0")
        missing = {
            resource
            for row in self.path_resources_sd
            for path in row
            for resource in path
            if resource not in capacity
        }
        if missing:
            raise ValueError(f"missing resource capacities: {missing!r}")

    @property
    def name(self) -> str:
        if self.fixed_iterations is None:
            return f"exact_wpf_{self.platform_name}_v1"
        return f"fast_wpf_{self.platform_name}_k{self.fixed_iterations}_v1"

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: str = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        if len(release) != len(self.path_resources_sd):
            raise ValueError("resource graph endpoint count does not match phase")
        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be dispatch or combine")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        has_remote = any(
            rows[src][dst] > 0 for src in range(len(rows)) for dst in range(len(rows)) if src != dst
        )
        startup = self.active_startup_ns if has_remote else 0.0
        flows: list[WholePathFlow] = []
        for src, row in enumerate(rows):
            for dst, row_count in enumerate(row):
                if src == dst or row_count == 0:
                    continue
                source_ready = release[src]
                flow_release = (
                    source_ready
                    + self.receiver_gate_eta * max(0.0, release[dst] - source_ready)
                    + startup
                    + (
                        0.0
                        if self.path_latency_ns_sd is None
                        else self.path_latency_ns_sd[src][dst]
                    )
                )
                flows.append(
                    WholePathFlow(
                        flow_id=f"l{layer}-{phase}-s{src}-d{dst}",
                        src=src,
                        dst=dst,
                        payload_bytes=float(row_count * row_bytes),
                        release_ns=flow_release,
                        path_resources=self.path_resources_sd[src][dst],
                    )
                )
        return _completion_from_resource_flows(
            release=release,
            rows=rows,
            flows=flows,
            capacity_bytes_per_ns=self.capacity_bytes_per_ns,
            fixed_iterations=self.fixed_iterations,
            completion_contract=self.completion_contract,
            model_name=self.name,
            platform_name=self.platform_name,
            phase=phase,
            layer=layer,
            receiver_gate_eta=self.receiver_gate_eta,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_sd=self.path_latency_ns_sd,
        )


@dataclass(frozen=True, slots=True)
class StripedResourceGraphWholePathEqualShareA2ACompletion:
    """Lower each logical endpoint flow onto parallel weighted paths.

    A remote ``src -> dst`` cell contains one or more resource paths.  The
    logical payload is split by ``stripe_weights_sd`` (equally by default),
    and all stripes share the same release time.  Logical transmit/receive
    completion is the latest stripe completion, so the adapter models
    striping rather than incorrectly serializing parallel switch paths.
    """

    stripe_path_resources_sd: tuple[tuple[tuple[tuple[ResourceKey, ...], ...], ...], ...]
    capacity_bytes_per_ns: Mapping[ResourceKey, float]
    stripe_weights_sd: tuple[tuple[tuple[float, ...], ...], ...] | None = None
    active_startup_ns: float = 0.0
    path_latency_ns_sd: tuple[tuple[float, ...], ...] | None = None
    receiver_gate_eta: float = 0.0
    fixed_iterations: int | None = None
    completion_contract: str = "collective_full"
    platform_name: str = "striped_resource_graph"

    def __post_init__(self) -> None:
        endpoints = len(self.stripe_path_resources_sd)
        if endpoints == 0 or any(len(row) != endpoints for row in self.stripe_path_resources_sd):
            raise ValueError("stripe_path_resources_sd must be a non-empty square matrix")
        for src, row in enumerate(self.stripe_path_resources_sd):
            for dst, paths in enumerate(row):
                if src == dst and paths:
                    raise ValueError("local endpoint pairs must not have stripe paths")
                if src != dst and not paths:
                    raise ValueError("every remote endpoint pair needs a stripe path")
                for path in paths:
                    if not path:
                        raise ValueError("every stripe path must contain a resource")
                    if len(set(path)) != len(path):
                        raise ValueError("a stripe path must not repeat a resource")
        if self.stripe_weights_sd is not None:
            if len(self.stripe_weights_sd) != endpoints or any(
                len(row) != endpoints for row in self.stripe_weights_sd
            ):
                raise ValueError("stripe_weights_sd must match the resource graph")
            for src, row in enumerate(self.stripe_weights_sd):
                for dst, weights in enumerate(row):
                    paths = self.stripe_path_resources_sd[src][dst]
                    if len(weights) != len(paths):
                        raise ValueError("stripe weights must match the stripe paths")
                    if any(weight <= 0 or not math.isfinite(weight) for weight in weights):
                        raise ValueError("stripe weights must be finite and > 0")
                    if paths and not math.isclose(sum(weights), 1.0, abs_tol=1e-12):
                        raise ValueError("stripe weights for a remote pair must sum to 1")
        if self.active_startup_ns < 0 or not math.isfinite(self.active_startup_ns):
            raise ValueError("active_startup_ns must be finite and >= 0")
        if self.path_latency_ns_sd is not None:
            if len(self.path_latency_ns_sd) != endpoints or any(
                len(row) != endpoints for row in self.path_latency_ns_sd
            ):
                raise ValueError("path_latency_ns_sd must match the resource graph")
            if any(
                value < 0 or not math.isfinite(value)
                for row in self.path_latency_ns_sd
                for value in row
            ):
                raise ValueError("path latency must be finite and >= 0")
        if not 0.0 <= self.receiver_gate_eta <= 1.0:
            raise ValueError("receiver_gate_eta must be in [0, 1]")
        if self.fixed_iterations is not None and self.fixed_iterations <= 0:
            raise ValueError("fixed_iterations must be > 0 or None")
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
        capacity = dict(self.capacity_bytes_per_ns)
        if any(value <= 0 or not math.isfinite(float(value)) for value in capacity.values()):
            raise ValueError("resource capacities must be finite and > 0")
        missing = {
            resource
            for row in self.stripe_path_resources_sd
            for paths in row
            for path in paths
            for resource in path
            if resource not in capacity
        }
        if missing:
            raise ValueError(f"missing resource capacities: {missing!r}")

    @property
    def name(self) -> str:
        if self.fixed_iterations is None:
            return f"exact_wpf_{self.platform_name}_striped_v1"
        return f"fast_wpf_{self.platform_name}_striped_k{self.fixed_iterations}_v1"

    def _weights(self, src: int, dst: int) -> tuple[float, ...]:
        paths = self.stripe_path_resources_sd[src][dst]
        if self.stripe_weights_sd is not None:
            return self.stripe_weights_sd[src][dst]
        return tuple(1.0 / len(paths) for _ in paths)

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: str = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        if len(release) != len(self.stripe_path_resources_sd):
            raise ValueError("resource graph endpoint count does not match phase")
        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be dispatch or combine")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        has_remote = any(
            rows[src][dst] > 0 for src in range(len(rows)) for dst in range(len(rows)) if src != dst
        )
        startup = self.active_startup_ns if has_remote else 0.0
        flows: list[WholePathFlow] = []
        logical_flow_count = 0
        stripe_weights_by_pair: dict[str, tuple[float, ...]] = {}
        for src, row in enumerate(rows):
            for dst, row_count in enumerate(row):
                if src == dst or row_count == 0:
                    continue
                logical_flow_count += 1
                source_ready = release[src]
                flow_release = (
                    source_ready
                    + self.receiver_gate_eta * max(0.0, release[dst] - source_ready)
                    + startup
                    + (
                        0.0
                        if self.path_latency_ns_sd is None
                        else self.path_latency_ns_sd[src][dst]
                    )
                )
                weights = self._weights(src, dst)
                stripe_weights_by_pair[f"s{src}-d{dst}"] = weights
                for stripe, (path, weight) in enumerate(
                    zip(
                        self.stripe_path_resources_sd[src][dst],
                        weights,
                        strict=True,
                    )
                ):
                    flows.append(
                        WholePathFlow(
                            flow_id=(f"l{layer}-{phase}-s{src}-d{dst}-p{stripe}"),
                            src=src,
                            dst=dst,
                            payload_bytes=float(row_count * row_bytes * weight),
                            release_ns=flow_release,
                            path_resources=path,
                        )
                    )
        return _completion_from_resource_flows(
            release=release,
            rows=rows,
            flows=flows,
            capacity_bytes_per_ns=self.capacity_bytes_per_ns,
            fixed_iterations=self.fixed_iterations,
            completion_contract=self.completion_contract,
            model_name=self.name,
            platform_name=self.platform_name,
            phase=phase,
            layer=layer,
            receiver_gate_eta=self.receiver_gate_eta,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_sd=self.path_latency_ns_sd,
            extra_details={
                "lowering": "weighted_parallel_path_striping",
                "logical_flow_count": logical_flow_count,
                "stripe_flow_count": len(flows),
                "stripe_weights_by_pair": stripe_weights_by_pair,
                "total_remote_bytes": sum(flow.payload_bytes for flow in flows),
                "flow_resource_incidence_count": sum(len(flow.path_resources) for flow in flows),
            },
        )


__all__ = [
    "ResourceGraphWholePathEqualShareA2ACompletion",
    "StripedResourceGraphWholePathEqualShareA2ACompletion",
]
