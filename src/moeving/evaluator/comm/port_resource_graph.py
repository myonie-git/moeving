"""A2A adapter for physical-input-aware port-fluid resources."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from moeving.evaluator.comm.fast_kj import _positive_budget, solve_fast_wpf_kj
from moeving.evaluator.comm.port_fluid import (
    PortFluidFlow,
    PortFluidPolicy,
    PortResourceUse,
    solve_exact_port_fluid,
    solve_fast_grouped_wpf,
)
from moeving.evaluator.comm.ready_time import (
    PhaseCompletion,
    _validate_phase_inputs,
    traffic_regime,
)
from moeving.evaluator.comm.wpf import ResourceKey


@dataclass(frozen=True, slots=True)
class ResourceGraphPortFluidA2ACompletion:
    """Lower an A2A traffic matrix onto port-labelled path resources.

    None/None iteration/sample budgets preserve the Exact default. A positive
    ``fixed_iterations`` alone keeps legacy grouped Fast; also supplying
    ``samples_per_flow`` opts into sampled-rate KJ. Both Fast variants use
    port_equal_share, never progressive residual redistribution.
    """

    path_uses_sd: tuple[tuple[tuple[PortResourceUse, ...], ...], ...]
    capacity_bytes_per_ns: Mapping[ResourceKey, float]
    active_startup_ns: float = 0.0
    path_latency_ns_sd: tuple[tuple[float, ...], ...] | None = None
    receiver_gate_eta: float = 0.0
    policy: PortFluidPolicy = "port_progressive"
    fixed_iterations: int | None = None
    completion_contract: str = "collective_full"
    platform_name: str = "resource_graph"
    samples_per_flow: int | None = None

    def __post_init__(self) -> None:
        endpoints = len(self.path_uses_sd)
        if endpoints == 0 or any(len(row) != endpoints for row in self.path_uses_sd):
            raise ValueError("path_uses_sd must be a non-empty square matrix")
        for src, row in enumerate(self.path_uses_sd):
            for dst, path in enumerate(row):
                if src == dst and path:
                    raise ValueError("local endpoint pairs must not use resources")
                if src != dst and not path:
                    raise ValueError("every remote endpoint pair needs a resource path")
        if self.active_startup_ns < 0 or not math.isfinite(self.active_startup_ns):
            raise ValueError("active_startup_ns must be finite and >= 0")
        if not 0.0 <= self.receiver_gate_eta <= 1.0:
            raise ValueError("receiver_gate_eta must be in [0, 1]")
        if self.policy not in ("port_equal_share", "port_progressive"):
            raise ValueError("unsupported port-fluid policy")
        if self.fixed_iterations is not None and self.fixed_iterations <= 0:
            raise ValueError("fixed_iterations must be > 0 or None")
        if self.samples_per_flow is not None:
            _positive_budget(self.samples_per_flow, "samples_per_flow")
            if self.fixed_iterations is None:
                raise ValueError("KJ requires fixed_iterations as well as samples_per_flow")
            _positive_budget(self.fixed_iterations, "fixed_iterations")
        if self.fixed_iterations is not None and self.policy != "port_equal_share":
            raise ValueError(
                "fixed-iteration WPF currently approximates port_equal_share only"
            )
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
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
        capacity = dict(self.capacity_bytes_per_ns)
        if any(value <= 0 or not math.isfinite(float(value)) for value in capacity.values()):
            raise ValueError("resource capacities must be finite and > 0")
        missing = {
            use.resource
            for row in self.path_uses_sd
            for path in row
            for use in path
            if use.resource not in capacity
        }
        if missing:
            raise ValueError(f"missing resource capacities: {missing!r}")

    @property
    def name(self) -> str:
        if self.samples_per_flow is not None:
            return (
                f"fast_wpf_kj_{self.platform_name}_"
                f"k{self.fixed_iterations}_j{self.samples_per_flow}_v1"
            )
        if self.fixed_iterations is not None:
            return (
                f"grouped_fast_wpf_{self.platform_name}_"
                f"k{self.fixed_iterations}_v1"
            )
        return f"exact_{self.policy}_{self.platform_name}_v1"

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
        if len(release) != len(self.path_uses_sd):
            raise ValueError("resource graph endpoint count does not match phase")
        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be dispatch or combine")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        has_remote = any(
            rows[src][dst] > 0 for src in range(len(rows)) for dst in range(len(rows)) if src != dst
        )
        startup = self.active_startup_ns if has_remote else 0.0
        flows: list[PortFluidFlow] = []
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
                    PortFluidFlow(
                        flow_id=f"l{layer}-{phase}-s{src}-d{dst}",
                        src=src,
                        dst=dst,
                        payload_bytes=float(row_count * row_bytes),
                        release_ns=flow_release,
                        path_uses=self.path_uses_sd[src][dst],
                    )
                )

        if self.fixed_iterations is None:
            solution = solve_exact_port_fluid(
                flows,
                self.capacity_bytes_per_ns,
                policy=self.policy,
            )
            evaluation_path = "exact_release_completion_calendar"
        elif self.samples_per_flow is None:
            solution = solve_fast_grouped_wpf(
                flows,
                self.capacity_bytes_per_ns,
                iterations=self.fixed_iterations,
            )
            evaluation_path = "fixed_iteration_grouped_interval_overlap"
        else:
            solution = solve_fast_wpf_kj(
                flows,
                self.capacity_bytes_per_ns,
                iterations=self.fixed_iterations,
                samples=self.samples_per_flow,
            )
            evaluation_path = "fixed_iteration_sampled_bottleneck_rate"
        tx_done = list(release)
        rx_done = list(release)
        latest_incoming: list[PortFluidFlow | None] = [None] * len(release)
        by_id = {flow.flow_id: flow for flow in flows}
        for flow_id, finish in solution.flow_done_ns_by_id.items():
            flow = by_id[flow_id]
            tx_done[flow.src] = max(tx_done[flow.src], finish)
            if finish >= rx_done[flow.dst]:
                rx_done[flow.dst] = finish
                latest_incoming[flow.dst] = flow
        if self.completion_contract == "collective_full":
            done = tuple(
                max(release[rank], tx_done[rank], rx_done[rank]) for rank in range(len(release))
            )
        else:
            done = tuple(max(release[rank], rx_done[rank]) for rank in range(len(release)))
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
            details={
                "model": self.name,
                "operator": "physical_input_port_progressive_fluid",
                "platform": self.platform_name,
                "evaluation_path": evaluation_path,
                "event_queue": self.fixed_iterations is None,
                "message_regime_switch": False,
                "phase": phase,
                "layer": layer,
                "flow_count": len(flows),
                "flow_done_ns_by_id": dict(solution.flow_done_ns_by_id),
                "flow_release_ns_by_id": {flow.flow_id: flow.release_ns for flow in flows},
                "flow_src_dst_by_id": {
                    flow.flow_id: {"src": flow.src, "dst": flow.dst} for flow in flows
                },
                "path_uses_by_flow": {
                    flow.flow_id: tuple(
                        {
                            "resource": repr(use.resource),
                            "share_group": repr(use.share_group),
                        }
                        for use in flow.path_uses
                    )
                    for flow in flows
                },
                "bottleneck_resource_by_id": {
                    flow_id: repr(resource)
                    for flow_id, resource in solution.bottleneck_resource_by_id.items()
                },
                "port_fluid_policy": self.policy,
                "fixed_iterations": solution.fixed_iterations,
                "samples_per_flow": solution.samples_per_flow,
                "effective_bandwidth_bytes_per_ns_by_id": (
                    None
                    if solution.effective_bandwidth_bytes_per_ns_by_id is None
                    else dict(solution.effective_bandwidth_bytes_per_ns_by_id)
                ),
                "bottleneck_sample_counts_by_flow_resource": {
                    flow_id: {repr(resource): count for resource, count in counts.items()}
                    for flow_id, counts in (
                        solution.bottleneck_sample_counts_by_flow_resource or {}
                    ).items()
                },
                "bottleneck_resource_semantics": (
                    "most_frequent_final_round_sample; ties by resource repr"
                    if self.samples_per_flow is not None
                    else "legacy_solver_witness"
                ),
                "iteration_max_relative_change": (
                    solution.iteration_max_relative_change
                ),
                "average_contention_by_flow_resource": {
                    flow_id: {
                        repr(resource): value
                        for resource, value in resources.items()
                    }
                    for flow_id, resources in (
                        solution.average_contention_by_flow_resource or {}
                    ).items()
                },
                "physical_input_vote_identity": True,
                "residual_capacity_redistribution": self.policy == "port_progressive",
                "finite_credit_modeled": False,
                "hol_blocking_modeled": False,
                "per_hop_backlog_modeled": False,
                "receiver_gate_eta": self.receiver_gate_eta,
                "active_startup_ns": self.active_startup_ns,
                "path_latency_ns_sd": self.path_latency_ns_sd,
                "resource_capacity_bytes_per_ns": {
                    repr(resource): value for resource, value in self.capacity_bytes_per_ns.items()
                },
                "event_count": solution.event_count,
                "interval_count": solution.interval_count,
                "network_state_carried_across_phases": False,
            },
        )


__all__ = ["ResourceGraphPortFluidA2ACompletion"]
