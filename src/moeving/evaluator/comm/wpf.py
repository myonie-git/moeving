"""Whole-path equal-share fluid communication operators.

The module contains two solvers for one mathematical contract:

* :func:`solve_exact_wpf` advances every release/completion event and is the
  mechanism reference for whole-path equal sharing.
* :func:`solve_fast_wpf` performs a fixed number of interval-overlap updates.
  Its cost is ``O(K L log L)`` for ``L`` routed flow-resource incidences.

Both solvers are phase agnostic.  The A2A adapters below lower Dispatch or
Combine traffic into tagged flows.  They deliberately model neither hop FIFO
ordering nor PacketSim's causal store-and-forward pipeline.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:  # mesh types are only needed by the optional wafer-scale adapters
    from moeving.evaluator.mesh import Link, Mesh2D, RouteFunction, TileId
from moeving.evaluator.comm.ready_time import (
    PhaseCompletion,
    _validate_phase_inputs,
    traffic_regime,
)

ResourceKey: TypeAlias = tuple[object, ...]
CompletionContract: TypeAlias = Literal["collective_full", "inbound_ready"]


def _tile_key(tile: TileId) -> tuple[int, int, int]:
    return (tile.die_id, tile.row, tile.col)


def _link_key(link: Link) -> ResourceKey:
    return ("link", *_tile_key(link.a), *_tile_key(link.b))


def _route_name(mesh: Mesh2D, route_fn: RouteFunction | None) -> str:
    route = route_fn if route_fn is not None else mesh.routing
    return getattr(route, "name", type(route).__name__)


def _path(
    mesh: Mesh2D,
    route_fn: RouteFunction | None,
    source: TileId,
    destination: TileId,
) -> tuple[Link, ...]:
    if route_fn is None:
        return tuple(mesh.path(source, destination))
    return tuple(route_fn(source, destination))


@dataclass(frozen=True, slots=True)
class WholePathFlow:
    """One destination-coalesced flow and its simultaneous resource path."""

    flow_id: str
    src: int
    dst: int
    payload_bytes: float
    release_ns: float
    path_resources: tuple[ResourceKey, ...]

    def __post_init__(self) -> None:
        if not self.flow_id:
            raise ValueError("flow_id must be non-empty")
        if self.src < 0 or self.dst < 0 or self.src == self.dst:
            raise ValueError("a WPF flow requires distinct non-negative endpoints")
        if self.payload_bytes <= 0 or not math.isfinite(self.payload_bytes):
            raise ValueError("payload_bytes must be finite and > 0")
        if self.release_ns < 0 or not math.isfinite(self.release_ns):
            raise ValueError("release_ns must be finite and >= 0")
        if not self.path_resources:
            raise ValueError("path_resources must be non-empty")
        if len(set(self.path_resources)) != len(self.path_resources):
            raise ValueError("a flow path must not contain a resource twice")


@dataclass(frozen=True, slots=True)
class WholePathFluidSolution:
    """Per-flow completion plus solver diagnostics."""

    flow_done_ns_by_id: Mapping[str, float]
    flow_duration_ns_by_id: Mapping[str, float]
    bottleneck_resource_by_id: Mapping[str, ResourceKey]
    average_users_by_flow_resource: Mapping[str, Mapping[ResourceKey, float]]
    event_count: int
    fixed_iterations: int | None
    iteration_max_relative_change: tuple[float, ...]
    interval_count: int


def _validate_solver_inputs(
    flows: Sequence[WholePathFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
) -> tuple[tuple[WholePathFlow, ...], dict[ResourceKey, float]]:
    frozen = tuple(flows)
    identifiers = [flow.flow_id for flow in frozen]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("flow_id values must be unique")
    capacity = {resource: float(value) for resource, value in capacity_bytes_per_ns.items()}
    if any(value <= 0 or not math.isfinite(value) for value in capacity.values()):
        raise ValueError("resource capacities must be finite and > 0")
    missing = {
        resource
        for flow in frozen
        for resource in flow.path_resources
        if resource not in capacity
    }
    if missing:
        raise ValueError(f"missing capacities for resources: {sorted(missing, key=repr)!r}")
    return frozen, capacity


def solve_exact_wpf(
    flows: Sequence[WholePathFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
) -> WholePathFluidSolution:
    """Advance the exact release/completion calendar for WPF equal sharing."""

    frozen, capacity = _validate_solver_inputs(flows, capacity_bytes_per_ns)
    if not frozen:
        return WholePathFluidSolution({}, {}, {}, {}, 0, None, (), 0)

    by_id = {flow.flow_id: flow for flow in frozen}
    pending = sorted(frozen, key=lambda flow: (flow.release_ns, flow.flow_id))
    pending_index = 0
    remaining = {flow.flow_id: flow.payload_bytes for flow in frozen}
    active: set[str] = set()
    done: dict[str, float] = {}
    bottleneck: dict[str, ResourceKey] = {}
    weighted_users: dict[str, dict[ResourceKey, float]] = {
        flow.flow_id: {resource: 0.0 for resource in flow.path_resources}
        for flow in frozen
    }
    active_duration = {flow.flow_id: 0.0 for flow in frozen}
    event_count = 0
    interval_count = 0
    time_ns = pending[0].release_ns
    tolerance = 1e-10

    while len(done) != len(frozen):
        released_now = False
        while pending_index < len(pending) and pending[pending_index].release_ns <= time_ns + tolerance:
            active.add(pending[pending_index].flow_id)
            pending_index += 1
            released_now = True
        if released_now:
            event_count += 1
        if not active:
            if pending_index >= len(pending):
                raise RuntimeError("WPF calendar stalled with unfinished flows")
            time_ns = pending[pending_index].release_ns
            continue

        users: dict[ResourceKey, int] = defaultdict(int)
        for flow_id in active:
            for resource in by_id[flow_id].path_resources:
                users[resource] += 1

        rate: dict[str, float] = {}
        interval_bottleneck: dict[str, ResourceKey] = {}
        for flow_id in active:
            flow = by_id[flow_id]
            winner = min(
                flow.path_resources,
                key=lambda resource: capacity[resource] / users[resource],
            )
            interval_bottleneck[flow_id] = winner
            rate[flow_id] = capacity[winner] / users[winner]

        next_release_delta = math.inf
        if pending_index < len(pending):
            next_release_delta = max(0.0, pending[pending_index].release_ns - time_ns)
        next_finish_delta = min(remaining[flow_id] / rate[flow_id] for flow_id in active)
        delta = min(next_release_delta, next_finish_delta)
        if delta < -tolerance or not math.isfinite(delta):
            raise RuntimeError("WPF calendar produced an invalid event delta")
        delta = max(0.0, delta)
        if delta <= tolerance and next_release_delta <= tolerance:
            time_ns = pending[pending_index].release_ns
            continue

        interval_count += 1
        for flow_id in active:
            remaining[flow_id] = max(0.0, remaining[flow_id] - rate[flow_id] * delta)
            active_duration[flow_id] += delta
            bottleneck[flow_id] = interval_bottleneck[flow_id]
            for resource in by_id[flow_id].path_resources:
                weighted_users[flow_id][resource] += users[resource] * delta
        time_ns += delta

        completed = [
            flow_id
            for flow_id in active
            if remaining[flow_id]
            <= tolerance * max(1.0, by_id[flow_id].payload_bytes)
        ]
        if completed:
            event_count += 1
            for flow_id in completed:
                remaining[flow_id] = 0.0
                done[flow_id] = time_ns
                active.remove(flow_id)

    average_users = {
        flow_id: {
            resource: weighted / active_duration[flow_id]
            for resource, weighted in resources.items()
        }
        for flow_id, resources in weighted_users.items()
    }
    return WholePathFluidSolution(
        flow_done_ns_by_id=dict(sorted(done.items())),
        flow_duration_ns_by_id={
            flow.flow_id: done[flow.flow_id] - flow.release_ns for flow in frozen
        },
        bottleneck_resource_by_id=dict(sorted(bottleneck.items())),
        average_users_by_flow_resource=average_users,
        event_count=event_count,
        fixed_iterations=None,
        iteration_max_relative_change=(),
        interval_count=interval_count,
    )


@dataclass(frozen=True, slots=True)
class _OccupancyPrefix:
    times: tuple[float, ...]
    area_at_time: tuple[float, ...]
    users_after_time: tuple[int, ...]

    @classmethod
    def from_intervals(cls, intervals: Sequence[tuple[float, float]]) -> _OccupancyPrefix:
        deltas: dict[float, int] = defaultdict(int)
        for start, finish in intervals:
            deltas[start] += 1
            deltas[finish] -= 1
        times = tuple(sorted(deltas))
        area_values: list[float] = []
        users_values: list[int] = []
        area = 0.0
        users = 0
        previous = times[0]
        for time_ns in times:
            area += users * (time_ns - previous)
            users += deltas[time_ns]
            area_values.append(area)
            users_values.append(users)
            previous = time_ns
        return cls(times, tuple(area_values), tuple(users_values))

    def area(self, time_ns: float) -> float:
        index = bisect_right(self.times, time_ns) - 1
        if index < 0:
            return 0.0
        return self.area_at_time[index] + self.users_after_time[index] * (
            time_ns - self.times[index]
        )


def solve_fast_wpf(
    flows: Sequence[WholePathFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
    *,
    iterations: int = 3,
) -> WholePathFluidSolution:
    """Approximate WPF with exactly ``iterations`` interval-overlap updates."""

    if iterations <= 0:
        raise ValueError("iterations must be > 0")
    frozen, capacity = _validate_solver_inputs(flows, capacity_bytes_per_ns)
    if not frozen:
        return WholePathFluidSolution({}, {}, {}, {}, 0, iterations, tuple(0.0 for _ in range(iterations)), 0)

    duration = {
        flow.flow_id: flow.payload_bytes
        / min(capacity[resource] for resource in flow.path_resources)
        for flow in frozen
    }
    iteration_change: list[float] = []
    final_average_users: dict[str, dict[ResourceKey, float]] = {}
    final_bottleneck: dict[str, ResourceKey] = {}
    for _round in range(iterations):
        completion = {
            flow.flow_id: flow.release_ns + duration[flow.flow_id] for flow in frozen
        }
        intervals_by_resource: dict[ResourceKey, list[tuple[float, float]]] = defaultdict(list)
        for flow in frozen:
            interval = (flow.release_ns, completion[flow.flow_id])
            for resource in flow.path_resources:
                intervals_by_resource[resource].append(interval)
        prefix = {
            resource: _OccupancyPrefix.from_intervals(intervals)
            for resource, intervals in intervals_by_resource.items()
        }

        next_duration: dict[str, float] = {}
        round_average_users: dict[str, dict[ResourceKey, float]] = {}
        round_bottleneck: dict[str, ResourceKey] = {}
        for flow in frozen:
            previous_duration = duration[flow.flow_id]
            averages: dict[ResourceKey, float] = {}
            for resource in flow.path_resources:
                occupancy_area = prefix[resource].area(completion[flow.flow_id]) - prefix[
                    resource
                ].area(flow.release_ns)
                averages[resource] = max(1.0, occupancy_area / previous_duration)
            winner = min(
                flow.path_resources,
                key=lambda resource: capacity[resource] / averages[resource],
            )
            effective_rate = capacity[winner] / averages[winner]
            next_duration[flow.flow_id] = flow.payload_bytes / effective_rate
            round_average_users[flow.flow_id] = averages
            round_bottleneck[flow.flow_id] = winner
        iteration_change.append(
            max(
                abs(next_duration[flow.flow_id] - duration[flow.flow_id])
                / max(duration[flow.flow_id], 1e-12)
                for flow in frozen
            )
        )
        duration = next_duration
        final_average_users = round_average_users
        final_bottleneck = round_bottleneck

    done = {
        flow.flow_id: flow.release_ns + duration[flow.flow_id] for flow in frozen
    }
    return WholePathFluidSolution(
        flow_done_ns_by_id=dict(sorted(done.items())),
        flow_duration_ns_by_id=dict(sorted(duration.items())),
        bottleneck_resource_by_id=dict(sorted(final_bottleneck.items())),
        average_users_by_flow_resource=final_average_users,
        event_count=0,
        fixed_iterations=iterations,
        iteration_max_relative_change=tuple(iteration_change),
        interval_count=sum(len(flow.path_resources) for flow in frozen),
    )


def _validate_phase_model(
    mesh: Mesh2D,
    endpoint_tiles_r: Sequence[TileId],
    *,
    active_startup_ns: float,
    path_latency_ns_per_hop: float,
    injection_bytes_per_ns: float | None,
    ejection_bytes_per_ns: float | None,
    receiver_gate_eta: float,
    completion_contract: CompletionContract,
) -> None:
    if len(set(endpoint_tiles_r)) != len(endpoint_tiles_r):
        raise ValueError("endpoint_tiles_r must contain unique tiles")
    mesh_tiles = set(mesh.tiles())
    if any(tile not in mesh_tiles for tile in endpoint_tiles_r):
        raise ValueError("every endpoint tile must belong to mesh")
    if active_startup_ns < 0 or path_latency_ns_per_hop < 0:
        raise ValueError("startup and path latency must be >= 0")
    if injection_bytes_per_ns is not None and injection_bytes_per_ns <= 0:
        raise ValueError("injection_bytes_per_ns must be > 0 when set")
    if ejection_bytes_per_ns is not None and ejection_bytes_per_ns <= 0:
        raise ValueError("ejection_bytes_per_ns must be > 0 when set")
    if not 0.0 <= receiver_gate_eta <= 1.0:
        raise ValueError("receiver_gate_eta must be in [0, 1]")
    if completion_contract not in ("collective_full", "inbound_ready"):
        raise ValueError("unsupported completion_contract")


def _lower_mesh_phase(
    *,
    mesh: Mesh2D,
    endpoint_tiles_r: tuple[TileId, ...],
    release_ns_r: Sequence[float],
    rows_sr: Sequence[Sequence[int]],
    row_bytes: int,
    route_fn: RouteFunction | None,
    active_startup_ns: float,
    path_latency_ns_per_hop: float,
    injection_bytes_per_ns: float | None,
    ejection_bytes_per_ns: float | None,
    receiver_gate_eta: float,
    phase: str,
    layer: int,
) -> tuple[
    tuple[float, ...],
    tuple[tuple[int, ...], ...],
    tuple[WholePathFlow, ...],
    dict[ResourceKey, float],
]:
    release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
    if len(endpoint_tiles_r) != len(release):
        raise ValueError("endpoint_tiles_r must match phase endpoint count")
    if phase not in ("dispatch", "combine"):
        raise ValueError("phase must be 'dispatch' or 'combine'")
    if layer < 0:
        raise ValueError("layer must be >= 0")

    has_remote = any(
        rows[src][dst] > 0
        for src in range(len(rows))
        for dst in range(len(rows))
        if src != dst
    )
    startup = active_startup_ns if has_remote else 0.0
    flows: list[WholePathFlow] = []
    capacity: dict[ResourceKey, float] = {}
    for src, row in enumerate(rows):
        for dst, row_count in enumerate(row):
            if src == dst or row_count == 0:
                continue
            source_tile = endpoint_tiles_r[src]
            destination_tile = endpoint_tiles_r[dst]
            link_path = _path(mesh, route_fn, source_tile, destination_tile)
            resources: list[ResourceKey] = []
            if injection_bytes_per_ns is not None:
                resource = ("injection", *_tile_key(source_tile))
                resources.append(resource)
                capacity[resource] = injection_bytes_per_ns
            for link in link_path:
                resource = _link_key(link)
                resources.append(resource)
                capacity[resource] = float(link.bw_gbps)
            if ejection_bytes_per_ns is not None:
                resource = ("ejection", *_tile_key(destination_tile))
                resources.append(resource)
                capacity[resource] = ejection_bytes_per_ns
            source_ready = release[src]
            destination_ready_gap = max(0.0, release[dst] - source_ready)
            flow_release = (
                source_ready
                + receiver_gate_eta * destination_ready_gap
                + startup
                + path_latency_ns_per_hop * len(link_path)
            )
            flows.append(
                WholePathFlow(
                    flow_id=f"l{layer}-{phase}-s{src}-d{dst}",
                    src=src,
                    dst=dst,
                    payload_bytes=float(row_count * row_bytes),
                    release_ns=flow_release,
                    path_resources=tuple(resources),
                )
            )
    return release, rows, tuple(flows), capacity


def _completion_from_solution(
    *,
    release: tuple[float, ...],
    rows: tuple[tuple[int, ...], ...],
    flows: tuple[WholePathFlow, ...],
    capacity: Mapping[ResourceKey, float],
    solution: WholePathFluidSolution,
    model_name: str,
    evaluation_path: str,
    event_queue: bool,
    phase: str,
    layer: int,
    completion_contract: CompletionContract,
    mesh: Mesh2D,
    route_fn: RouteFunction | None,
    active_startup_ns: float,
    path_latency_ns_per_hop: float,
    injection_bytes_per_ns: float | None,
    ejection_bytes_per_ns: float | None,
    receiver_gate_eta: float,
) -> PhaseCompletion:
    endpoints = len(release)
    tx_done = list(release)
    rx_done = list(release)
    latest_incoming: list[WholePathFlow | None] = [None] * endpoints
    by_id = {flow.flow_id: flow for flow in flows}
    for flow_id, finish in solution.flow_done_ns_by_id.items():
        flow = by_id[flow_id]
        tx_done[flow.src] = max(tx_done[flow.src], finish)
        if finish >= rx_done[flow.dst]:
            rx_done[flow.dst] = finish
            latest_incoming[flow.dst] = flow
    if completion_contract == "collective_full":
        done = tuple(
            max(release[rank], tx_done[rank], rx_done[rank]) for rank in range(endpoints)
        )
    else:
        done = tuple(max(release[rank], rx_done[rank]) for rank in range(endpoints))
    critical = tuple(
        None
        if flow is None
        else {
            "source": flow.src,
            "flow_id": flow.flow_id,
            "finish_ns": solution.flow_done_ns_by_id[flow.flow_id],
            "model": model_name,
        }
        for flow in latest_incoming
    )
    return PhaseCompletion(
        done_ns_r=done,
        tx_done_ns_r=tuple(tx_done),
        source_share_done_ns_r=tuple(tx_done),
        rx_done_ns_r=tuple(rx_done),
        regime=traffic_regime(rows),
        critical_rx_suffix_r=critical,
        details={
            "model": model_name,
            "operator": "whole_path_preemptive_equal_share_fluid",
            "evaluation_path": evaluation_path,
            "event_queue": event_queue,
            "message_regime_switch": False,
            "phase": phase,
            "layer": layer,
            "completion_contract": completion_contract,
            "flow_count": len(flows),
            "flow_done_ns_by_id": dict(solution.flow_done_ns_by_id),
            "flow_release_ns_by_id": {flow.flow_id: flow.release_ns for flow in flows},
            "flow_src_dst_by_id": {
                flow.flow_id: {"src": flow.src, "dst": flow.dst} for flow in flows
            },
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
            "resource_capacity_bytes_per_ns": {
                repr(resource): value for resource, value in capacity.items()
            },
            "total_remote_bytes": sum(flow.payload_bytes for flow in flows),
            "flow_resource_incidence_count": sum(len(flow.path_resources) for flow in flows),
            "phase_makespan_ns": max(done),
            "active_startup_ns": active_startup_ns,
            "path_latency_ns_per_hop": path_latency_ns_per_hop,
            "receiver_gate_eta": receiver_gate_eta,
            "injection_bytes_per_ns": injection_bytes_per_ns,
            "ejection_bytes_per_ns": ejection_bytes_per_ns,
            "route_function": _route_name(mesh, route_fn),
            "event_count": solution.event_count,
            "interval_count": solution.interval_count,
            "fixed_iterations": solution.fixed_iterations,
            "iteration_max_relative_change": solution.iteration_max_relative_change,
            "network_state_carried_across_phases": False,
        },
    )


@dataclass(frozen=True, slots=True)
class ExactWholePathEqualShareA2ACompletion:
    """Exact event reference for the WPF whole-path fluid contract."""

    mesh: Mesh2D
    endpoint_tiles_r: tuple[TileId, ...]
    active_startup_ns: float = 0.0
    path_latency_ns_per_hop: float = 0.0
    injection_bytes_per_ns: float | None = None
    ejection_bytes_per_ns: float | None = None
    receiver_gate_eta: float = 0.0
    completion_contract: CompletionContract = "collective_full"
    route_fn: RouteFunction | None = None
    name: str = "exact_wpf_a2a_v1"

    def __post_init__(self) -> None:
        _validate_phase_model(
            self.mesh,
            self.endpoint_tiles_r,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_per_hop=self.path_latency_ns_per_hop,
            injection_bytes_per_ns=self.injection_bytes_per_ns,
            ejection_bytes_per_ns=self.ejection_bytes_per_ns,
            receiver_gate_eta=self.receiver_gate_eta,
            completion_contract=self.completion_contract,
        )

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: str = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        release, rows, flows, capacity = _lower_mesh_phase(
            mesh=self.mesh,
            endpoint_tiles_r=self.endpoint_tiles_r,
            release_ns_r=release_ns_r,
            rows_sr=rows_sr,
            row_bytes=row_bytes,
            route_fn=self.route_fn,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_per_hop=self.path_latency_ns_per_hop,
            injection_bytes_per_ns=self.injection_bytes_per_ns,
            ejection_bytes_per_ns=self.ejection_bytes_per_ns,
            receiver_gate_eta=self.receiver_gate_eta,
            phase=phase,
            layer=layer,
        )
        solution = solve_exact_wpf(flows, capacity)
        return _completion_from_solution(
            release=release,
            rows=rows,
            flows=flows,
            capacity=capacity,
            solution=solution,
            model_name=self.name,
            evaluation_path="exact_release_completion_calendar",
            event_queue=True,
            phase=phase,
            layer=layer,
            completion_contract=self.completion_contract,
            mesh=self.mesh,
            route_fn=self.route_fn,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_per_hop=self.path_latency_ns_per_hop,
            injection_bytes_per_ns=self.injection_bytes_per_ns,
            ejection_bytes_per_ns=self.ejection_bytes_per_ns,
            receiver_gate_eta=self.receiver_gate_eta,
        )


@dataclass(frozen=True, slots=True)
class FastWholePathEqualShareA2ACompletion:
    """Fixed-iteration, near-linear approximation of Exact-WPF."""

    mesh: Mesh2D
    endpoint_tiles_r: tuple[TileId, ...]
    fixed_iterations: int = 3
    active_startup_ns: float = 0.0
    path_latency_ns_per_hop: float = 0.0
    injection_bytes_per_ns: float | None = None
    ejection_bytes_per_ns: float | None = None
    receiver_gate_eta: float = 0.0
    completion_contract: CompletionContract = "collective_full"
    route_fn: RouteFunction | None = None

    def __post_init__(self) -> None:
        if self.fixed_iterations <= 0:
            raise ValueError("fixed_iterations must be > 0")
        _validate_phase_model(
            self.mesh,
            self.endpoint_tiles_r,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_per_hop=self.path_latency_ns_per_hop,
            injection_bytes_per_ns=self.injection_bytes_per_ns,
            ejection_bytes_per_ns=self.ejection_bytes_per_ns,
            receiver_gate_eta=self.receiver_gate_eta,
            completion_contract=self.completion_contract,
        )

    @property
    def name(self) -> str:
        return f"fast_wpf_a2a_k{self.fixed_iterations}_v1"

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: str = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        release, rows, flows, capacity = _lower_mesh_phase(
            mesh=self.mesh,
            endpoint_tiles_r=self.endpoint_tiles_r,
            release_ns_r=release_ns_r,
            rows_sr=rows_sr,
            row_bytes=row_bytes,
            route_fn=self.route_fn,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_per_hop=self.path_latency_ns_per_hop,
            injection_bytes_per_ns=self.injection_bytes_per_ns,
            ejection_bytes_per_ns=self.ejection_bytes_per_ns,
            receiver_gate_eta=self.receiver_gate_eta,
            phase=phase,
            layer=layer,
        )
        solution = solve_fast_wpf(flows, capacity, iterations=self.fixed_iterations)
        return _completion_from_solution(
            release=release,
            rows=rows,
            flows=flows,
            capacity=capacity,
            solution=solution,
            model_name=self.name,
            evaluation_path="fixed_iteration_interval_overlap",
            event_queue=False,
            phase=phase,
            layer=layer,
            completion_contract=self.completion_contract,
            mesh=self.mesh,
            route_fn=self.route_fn,
            active_startup_ns=self.active_startup_ns,
            path_latency_ns_per_hop=self.path_latency_ns_per_hop,
            injection_bytes_per_ns=self.injection_bytes_per_ns,
            ejection_bytes_per_ns=self.ejection_bytes_per_ns,
            receiver_gate_eta=self.receiver_gate_eta,
        )


__all__ = [
    "ExactWholePathEqualShareA2ACompletion",
    "FastWholePathEqualShareA2ACompletion",
    "ResourceKey",
    "WholePathFlow",
    "WholePathFluidSolution",
    "solve_exact_wpf",
    "solve_fast_wpf",
]
