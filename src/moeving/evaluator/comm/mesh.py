"""Topology-aware WaferScale A2A phase completion operators.

``CausalMaxPlusA2ACompletion`` is the threshold-free reference operator shared
by Dispatch and Combine.  It lowers either phase to tagged rank-pair flows and
evaluates the same max-plus causal recurrence for every message size through
``CausalChunkNetwork``.

``TopologyResourceSuffixA2ACompletion`` remains the cheaper independent-resource
screen.  It can assign a shared resource's delay to the wrong flow even when
the final resource makespan is accurate, so its per-rank vector is diagnostic
only.  There is no small/large-message threshold in the reference operator;
using the fast screen is an optimizer implementation choice, not a change in
the timing formula.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import count as counter
from typing import Literal

from moeving.evaluator.comm.ready_time import (
    PhaseCompletion,
    _validate_phase_inputs,
    traffic_regime,
)
from moeving.evaluator.mesh.causal_chunk import CausalChunkConfig, CausalChunkNetwork, CausalFlow
from moeving.evaluator.mesh.link import Link, TileId
from moeving.evaluator.mesh.mesh2d import Mesh2D
from moeving.evaluator.mesh.routing import RouteFunction

CompletionContract = Literal["collective_full", "inbound_ready"]
PhaseKind = Literal["dispatch", "combine"]
ResourceScheduler = Literal[
    "whole_flow_fifo",
    "flow_rr_chunks",
    "source_rr_chunks",
]
_ResourceKey = tuple[object, ...]


def _tile_key(tile: TileId) -> tuple[int, int, int]:
    return (tile.die_id, tile.row, tile.col)


def _link_key(link: Link) -> tuple[object, ...]:
    return ("link", *_tile_key(link.a), *_tile_key(link.b))


def _route_name(mesh: Mesh2D, route_fn: RouteFunction | None) -> str:
    if route_fn is not None:
        return getattr(route_fn, "name", type(route_fn).__name__)
    return getattr(mesh.routing, "name", type(mesh.routing).__name__)


def _path(
    mesh: Mesh2D,
    route_fn: RouteFunction | None,
    src: TileId,
    dst: TileId,
) -> tuple[Link, ...]:
    return tuple(mesh.path(src, dst) if route_fn is None else route_fn(src, dst))


@dataclass(frozen=True, slots=True)
class _Flow:
    flow_id: str
    src: int
    dst: int
    payload_bytes: int
    release_ns: float
    stages: tuple[tuple[_ResourceKey, float], ...]
    # Propagation delay after each stage.  The final entry is always zero.
    latency_after_ns: tuple[float, ...]


@dataclass(slots=True)
class _EnvelopeMaxPlusFlow:
    """One threshold-free rank-pair envelope in the analytical calendar."""

    flow_id: str
    src: int
    dst: int
    payload_bytes: int
    path: tuple[Link, ...]
    physical_key: tuple[object, ...]
    hop_index: int = 0


@dataclass(frozen=True, slots=True)
class _StaticResourceEnvelopeFlow:
    """One rank-pair envelope used by the formula-only resource screen."""

    flow_id: str
    src: int
    dst: int
    payload_bytes: int
    path: tuple[Link, ...]
    physical_key: tuple[object, ...]
    free_arrival_ns_h: tuple[float, ...]
    service_ns_h: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ResourceTailState:
    """Absolute availability clocks carried between communication phases.

    Resource identifiers are physical tuples rather than ``Link`` objects so
    the same state type can later hold NVLink endpoint/channel resources.  A
    phase call returns a new immutable snapshot; callers decide whether the
    platform contract carries it into the next phase or starts fresh.
    """

    available_ns_by_resource: tuple[tuple[_ResourceKey, float], ...] = ()

    def __post_init__(self) -> None:
        keys = [key for key, _value in self.available_ns_by_resource]
        if len(keys) != len(set(keys)):
            raise ValueError("resource state contains duplicate keys")
        if any(value < 0 or not math.isfinite(value) for _, value in self.available_ns_by_resource):
            raise ValueError("resource availability must be finite and >= 0")

    def as_dict(self) -> dict[_ResourceKey, float]:
        return dict(self.available_ns_by_resource)

    @classmethod
    def from_dict(cls, values: dict[_ResourceKey, float]) -> ResourceTailState:
        return cls(tuple(sorted(values.items(), key=lambda item: repr(item[0]))))


@dataclass(frozen=True, slots=True)
class StaticResourceMaxPlusA2ACompletion:
    """Formula-only Dispatch/Combine latency predictor.

    This operator deliberately does **not** run a packet event queue and does
    not propagate a mutable envelope from hop to hop.  It first computes the
    no-contention arrival of every flow at every directed link.  Each link is
    then evaluated once with a static FIFO max-plus prefix, and a flow's final
    completion is the maximum congested-link completion plus its remaining
    no-contention path suffix::

        a0[f,h] = ceil(u[src]) + serial[f] + sum(j<h, service[f,j])
        c[f,h]  = max(a0[f,h], c[prev(e),h]) + service[f,h]
        Fhat[f] = max(h, c[f,h] + sum(j>h, service[f,j]))

    ``prev(e)`` is the previous flow in the *static* order induced by
    ``a0`` on directed link ``e``.  This is one threshold-free formula for
    both Dispatch and Combine; the phase only changes ``(u, rows)``.

    The approximation intentionally omits causal reordering after upstream
    queueing.  Comparing it with PacketSim or the chunk/FIFO event model is
    therefore a real formula-versus-event accuracy experiment, not an
    implementation-equivalence test.
    """

    mesh: Mesh2D
    endpoint_tiles_r: tuple[TileId, ...]
    flit_bytes: int = 64
    router_pipeline_ns: float | None = None
    active_startup_ns: float = 0.0
    completion_contract: CompletionContract = "collective_full"
    name: str = "static_resource_max_plus_a2a_v1"
    route_fn: RouteFunction | None = None

    def __post_init__(self) -> None:
        if self.flit_bytes <= 0:
            raise ValueError("flit_bytes must be > 0")
        if self.router_pipeline_ns is not None and self.router_pipeline_ns < 0:
            raise ValueError("router_pipeline_ns must be >= 0")
        if self.active_startup_ns < 0:
            raise ValueError("active_startup_ns must be >= 0")
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
        if len(set(self.endpoint_tiles_r)) != len(self.endpoint_tiles_r):
            raise ValueError("endpoint_tiles_r must contain unique tiles")
        mesh_tiles = set(self.mesh.tiles())
        if any(tile not in mesh_tiles for tile in self.endpoint_tiles_r):
            raise ValueError("every endpoint tile must belong to mesh")

    def _pipeline_ns(self) -> float:
        if self.router_pipeline_ns is not None:
            return self.router_pipeline_ns
        return self.mesh.router_latency_cycles * self.mesh.ns_per_cycle

    def _service_ns(self, link: Link, payload_bytes: int) -> float:
        rounded_bytes = math.ceil(payload_bytes / self.flit_bytes) * self.flit_bytes
        return rounded_bytes / link.bw_gbps + self._pipeline_ns()

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: PhaseKind = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        completion, _state = self.complete_with_state(
            release_ns_r,
            rows_sr,
            row_bytes,
            state=ResourceTailState(),
            phase=phase,
            layer=layer,
        )
        return completion

    def complete_with_state(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        state: ResourceTailState,
        phase: PhaseKind = "dispatch",
        layer: int = 0,
    ) -> tuple[PhaseCompletion, ResourceTailState]:
        """Evaluate one phase and carry absolute resource tails forward.

        The within-phase resource order remains the formula's static
        no-contention-arrival order.  Carrying ``state`` does not turn this
        path into an event simulator; it only prevents every phase from
        pretending that all directed links became idle at time zero.
        """
        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be 'dispatch' or 'combine'")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        endpoints = len(release)
        if len(self.endpoint_tiles_r) != endpoints:
            raise ValueError("endpoint_tiles_r must match phase endpoint count")

        has_remote = any(
            rows[src][dst] > 0 for src in range(endpoints) for dst in range(endpoints) if src != dst
        )
        startup_ns = self.active_startup_ns if has_remote else 0.0
        entered = tuple(value + startup_ns for value in release)
        if not has_remote:
            return (
                PhaseCompletion(
                    done_ns_r=release,
                    tx_done_ns_r=release,
                    source_share_done_ns_r=release,
                    rx_done_ns_r=release,
                    regime="zero",
                    critical_rx_suffix_r=tuple(None for _ in release),
                    details={
                        "model": self.name,
                        "operator": "static_resource_suffix_max_plus",
                        "evaluation_path": "formula_only_static_resource_scan",
                        "message_regime_switch": False,
                        "event_queue": False,
                        "flow_count": 0,
                        "phase": phase,
                        "layer": layer,
                        "phase_makespan_ns": max(release),
                        "resource_state_carried": True,
                        "resource_count_in": len(state.available_ns_by_resource),
                        "resource_count_out": len(state.available_ns_by_resource),
                        "route_function": _route_name(self.mesh, self.route_fn),
                    },
                ),
                state,
            )

        flows: list[_StaticResourceEnvelopeFlow] = []
        entries_by_link: dict[Link, list[tuple[float, tuple[object, ...], str, int]]] = defaultdict(
            list
        )
        total_remote_bytes = 0
        total_hops = 0
        for src, row in enumerate(rows):
            for dst, row_count in enumerate(row):
                if src == dst or row_count == 0:
                    continue
                payload_bytes = row_count * row_bytes
                source_tile = self.endpoint_tiles_r[src]
                destination_tile = self.endpoint_tiles_r[dst]
                path = _path(self.mesh, self.route_fn, source_tile, destination_tile)
                flow_id = f"l{layer}-{phase}-s{src}-d{dst}"
                physical_key = (
                    _tile_key(source_tile),
                    _tile_key(destination_tile),
                    payload_bytes,
                    layer,
                    phase,
                )
                service = tuple(self._service_ns(link, payload_bytes) for link in path)
                arrival = (
                    float(math.ceil(entered[src]))
                    + self.mesh.serialization_ns_per_byte * payload_bytes
                )
                arrivals: list[float] = []
                for hop, link in enumerate(path):
                    arrivals.append(arrival)
                    entries_by_link[link].append((arrival, physical_key, flow_id, hop))
                    arrival += service[hop]
                flows.append(
                    _StaticResourceEnvelopeFlow(
                        flow_id=flow_id,
                        src=src,
                        dst=dst,
                        payload_bytes=payload_bytes,
                        path=path,
                        physical_key=physical_key,
                        free_arrival_ns_h=tuple(arrivals),
                        service_ns_h=service,
                    )
                )
                total_remote_bytes += payload_bytes
                total_hops += len(path)

        completion_by_flow_hop: dict[tuple[str, int], float] = {}
        queue_delay_ns_total = 0.0
        queue_delay_ns_max = 0.0
        link_service_count = 0
        flow_by_id = {flow.flow_id: flow for flow in flows}
        available_ns_by_resource = state.as_dict()
        for link, entries in entries_by_link.items():
            resource = _link_key(link)
            cursor = available_ns_by_resource.get(resource, 0.0)
            for arrival, _physical_key, flow_id, hop in sorted(entries):
                flow = flow_by_id[flow_id]
                start = max(arrival, cursor)
                queue_delay = start - arrival
                finish = start + flow.service_ns_h[hop]
                completion_by_flow_hop[(flow_id, hop)] = finish
                cursor = finish
                queue_delay_ns_total += queue_delay
                queue_delay_ns_max = max(queue_delay_ns_max, queue_delay)
                link_service_count += 1
            available_ns_by_resource[resource] = cursor

        next_state = ResourceTailState.from_dict(available_ns_by_resource)

        flow_done: dict[str, float] = {}
        flow_src_dst: dict[str, tuple[int, int]] = {}
        for flow in flows:
            downstream = 0.0
            candidates: list[float] = []
            for hop in range(len(flow.path) - 1, -1, -1):
                candidates.append(completion_by_flow_hop[(flow.flow_id, hop)] + downstream)
                downstream += flow.service_ns_h[hop]
            # A zero-hop remote flow is not expected for unique endpoint tiles,
            # but retain a well-defined fallback for completeness.
            flow_done[flow.flow_id] = max(candidates, default=float(math.ceil(entered[flow.src])))
            flow_src_dst[flow.flow_id] = (flow.src, flow.dst)

        tx_done = list(entered)
        rx_done = list(entered)
        for flow_id, completion_ns in flow_done.items():
            src, dst = flow_src_dst[flow_id]
            tx_done[src] = max(tx_done[src], completion_ns)
            rx_done[dst] = max(rx_done[dst], completion_ns)
        if self.completion_contract == "collective_full":
            done = tuple(
                max(entered[rank], tx_done[rank], rx_done[rank]) for rank in range(endpoints)
            )
        else:
            done = tuple(max(entered[rank], rx_done[rank]) for rank in range(endpoints))

        critical_incoming: list[dict[str, object] | None] = []
        for dst in range(endpoints):
            incoming = [
                flow_id for flow_id, (_src, flow_dst) in flow_src_dst.items() if flow_dst == dst
            ]
            if not incoming:
                critical_incoming.append(None)
                continue
            winner = max(incoming, key=flow_done.__getitem__)
            src, _ = flow_src_dst[winner]
            critical_incoming.append(
                {
                    "source": src,
                    "finish_ns": flow_done[winner],
                    "flow_id": winner,
                    "model": "static_resource_suffix_max_plus",
                }
            )

        return (
            PhaseCompletion(
                done_ns_r=done,
                tx_done_ns_r=tuple(tx_done),
                source_share_done_ns_r=tuple(tx_done),
                rx_done_ns_r=tuple(rx_done),
                regime=traffic_regime(rows),
                critical_rx_suffix_r=tuple(critical_incoming),
                details={
                    "model": self.name,
                    "operator": (
                        "a0_fh=u_f+sum_prev_s; c_fh=max(a0_fh,c_prev_e)+s_fh; "
                        "Fhat_f=max_h(c_fh+suffix_fh)"
                    ),
                    "evaluation_path": "formula_only_static_resource_scan",
                    "reference_contract": "packetsim_directed_link_fifo",
                    "message_regime_switch": False,
                    "event_queue": False,
                    "phase": phase,
                    "layer": layer,
                    "completion_contract": self.completion_contract,
                    "flow_count": len(flows),
                    "flow_done_ns_by_id": dict(sorted(flow_done.items())),
                    "flow_src_dst_by_id": {
                        flow_id: {"src": src, "dst": dst}
                        for flow_id, (src, dst) in sorted(flow_src_dst.items())
                    },
                    "total_remote_bytes": total_remote_bytes,
                    "total_hops": total_hops,
                    "link_service_count": link_service_count,
                    "queue_delay_ns_total": queue_delay_ns_total,
                    "queue_delay_ns_max": queue_delay_ns_max,
                    "phase_makespan_ns": max(done),
                    "active_startup_ns": startup_ns,
                    "flit_bytes": self.flit_bytes,
                    "router_pipeline_ns": self._pipeline_ns(),
                    "resource_state_carried": True,
                    "resource_count_in": len(state.available_ns_by_resource),
                    "resource_count_out": len(next_state.available_ns_by_resource),
                    "route_function": _route_name(self.mesh, self.route_fn),
                },
            ),
            next_state,
        )


@dataclass(frozen=True, slots=True)
class EnvelopeFifoMaxPlusA2ACompletion:
    """Event-calendar parity model for PacketSim envelopes.

    The operator is independent from :class:`PacketSim`. It implements the
    same published execution contract with a separate analytical calendar:
    one destination-coalesced rank-pair envelope, deterministic routing,
    causal hop release, and one FIFO tail per directed link. For envelope
    ``f`` at hop ``h`` on link ``e``::

        start[f,h]  = max(arrival[f,h], tail[e])
        finish[f,h] = start[f,h] + ceil(q[f] / F) * F / B[e] + delta[e]
        arrival[f,h+1] = finish[f,h]

    This is one max-plus recurrence for every payload size. ``phase`` changes
    only diagnostic identity; Dispatch and Combine provide different release
    vectors and traffic matrices to the same operator. No small/large-message
    threshold appears in either the formula or implementation.

    This model predicts the envelope-level WaferScale PacketSim contract. It
    uses a per-hop event heap, so equality with PacketSim is an implementation
    parity check rather than analytical-formula accuracy evidence.  Use
    :class:`StaticResourceMaxPlusA2ACompletion` for formula-versus-event
    validation.  Neither model is a flit/router RTL model or hardware evidence.
    """

    mesh: Mesh2D
    endpoint_tiles_r: tuple[TileId, ...]
    flit_bytes: int = 64
    router_pipeline_ns: float | None = None
    active_startup_ns: float = 0.0
    completion_contract: CompletionContract = "collective_full"
    name: str = "envelope_fifo_max_plus_a2a_v1"
    route_fn: RouteFunction | None = None

    def __post_init__(self) -> None:
        if self.flit_bytes <= 0:
            raise ValueError("flit_bytes must be > 0")
        if self.router_pipeline_ns is not None and self.router_pipeline_ns < 0:
            raise ValueError("router_pipeline_ns must be >= 0")
        if self.active_startup_ns < 0:
            raise ValueError("active_startup_ns must be >= 0")
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
        if len(set(self.endpoint_tiles_r)) != len(self.endpoint_tiles_r):
            raise ValueError("endpoint_tiles_r must contain unique tiles")
        mesh_tiles = set(self.mesh.tiles())
        if any(tile not in mesh_tiles for tile in self.endpoint_tiles_r):
            raise ValueError("every endpoint tile must belong to mesh")

    def _service_ns(self, link: Link, payload_bytes: int) -> float:
        if link.bw_gbps <= 0:
            return 0.0
        rounded_bytes = math.ceil(payload_bytes / self.flit_bytes) * self.flit_bytes
        pipeline_ns = self.router_pipeline_ns
        if pipeline_ns is None:
            pipeline_ns = self.mesh.router_latency_cycles * self.mesh.ns_per_cycle
        return rounded_bytes / link.bw_gbps + pipeline_ns

    def _startup_ns(self, rows_sr: Sequence[Sequence[int]]) -> float:
        return (
            self.active_startup_ns
            if any(
                rows_sr[src][dst] > 0
                for src in range(len(rows_sr))
                for dst in range(len(rows_sr))
                if src != dst
            )
            else 0.0
        )

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: PhaseKind = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        """Predict one isolated Dispatch or Combine phase.

        A fresh directed-link calendar is intentional here. The method is for
        communication-operator validation and isolated phase scoring. A full
        no-barrier Step needs a caller-owned calendar shared across phases.
        """

        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be 'dispatch' or 'combine'")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        endpoints = len(release)
        if len(self.endpoint_tiles_r) != endpoints:
            raise ValueError("endpoint_tiles_r must match phase endpoint count")

        startup_ns = self._startup_ns(rows)
        entered = tuple(value + startup_ns for value in release)
        flows: dict[str, _EnvelopeMaxPlusFlow] = {}
        flow_src_dst: dict[str, tuple[int, int]] = {}
        flow_done: dict[str, float] = {}
        events: list[
            tuple[
                float,
                tuple[object, ...],
                tuple[object, ...],
                int,
                int,
                str,
            ]
        ] = []
        sequence = counter()
        total_remote_bytes = 0
        total_hops = 0

        def push(flow: _EnvelopeMaxPlusFlow, arrival_ns: float) -> None:
            link = flow.path[flow.hop_index]
            heapq.heappush(
                events,
                (
                    float(arrival_ns),
                    _link_key(link),
                    flow.physical_key,
                    flow.hop_index,
                    next(sequence),
                    flow.flow_id,
                ),
            )

        for src, row in enumerate(rows):
            for dst, row_count in enumerate(row):
                if src == dst or row_count == 0:
                    continue
                payload_bytes = row_count * row_bytes
                source_tile = self.endpoint_tiles_r[src]
                destination_tile = self.endpoint_tiles_r[dst]
                path = _path(self.mesh, self.route_fn, source_tile, destination_tile)
                flow_id = f"l{layer}-{phase}-s{src}-d{dst}"
                flow = _EnvelopeMaxPlusFlow(
                    flow_id=flow_id,
                    src=src,
                    dst=dst,
                    payload_bytes=payload_bytes,
                    path=path,
                    physical_key=(
                        _tile_key(source_tile),
                        _tile_key(destination_tile),
                        payload_bytes,
                        layer,
                        phase,
                    ),
                )
                flows[flow_id] = flow
                flow_src_dst[flow_id] = (src, dst)
                total_remote_bytes += payload_bytes
                total_hops += len(path)
                if not path:
                    flow_done[flow_id] = float(math.ceil(entered[src]))
                    continue
                first_arrival = (
                    float(math.ceil(entered[src]))
                    + self.mesh.serialization_ns_per_byte * payload_bytes
                )
                push(flow, first_arrival)

        link_tail_ns: dict[Link, float] = {}
        queue_delay_ns_total = 0.0
        queue_delay_ns_max = 0.0
        link_service_count = 0
        while events:
            arrival_ns, _link, _flow_key, _hop, _seq, flow_id = heapq.heappop(events)
            flow = flows[flow_id]
            link = flow.path[flow.hop_index]
            start_ns = max(arrival_ns, link_tail_ns.get(link, 0.0))
            queue_delay_ns = start_ns - arrival_ns
            finish_ns = start_ns + self._service_ns(link, flow.payload_bytes)
            link_tail_ns[link] = finish_ns
            queue_delay_ns_total += queue_delay_ns
            queue_delay_ns_max = max(queue_delay_ns_max, queue_delay_ns)
            link_service_count += 1
            flow.hop_index += 1
            if flow.hop_index == len(flow.path):
                # PacketSim's public PAP boundary exposes integer timestamps.
                flow_done[flow_id] = float(int(finish_ns))
            else:
                push(flow, finish_ns)

        tx_done = list(entered)
        rx_done = list(entered)
        for flow_id, completion_ns in flow_done.items():
            src, dst = flow_src_dst[flow_id]
            tx_done[src] = max(tx_done[src], completion_ns)
            rx_done[dst] = max(rx_done[dst], completion_ns)
        if self.completion_contract == "collective_full":
            done = tuple(
                max(entered[rank], tx_done[rank], rx_done[rank]) for rank in range(endpoints)
            )
        else:
            done = tuple(max(entered[rank], rx_done[rank]) for rank in range(endpoints))

        critical_incoming: list[dict[str, object] | None] = []
        for dst in range(endpoints):
            incoming = [
                flow_id for flow_id, (_, flow_dst) in flow_src_dst.items() if flow_dst == dst
            ]
            if not incoming:
                critical_incoming.append(None)
                continue
            winner = max(incoming, key=flow_done.__getitem__)
            src, _ = flow_src_dst[winner]
            critical_incoming.append(
                {
                    "source": src,
                    "finish_ns": flow_done[winner],
                    "flow_id": winner,
                    "model": "envelope_fifo_max_plus",
                }
            )

        return PhaseCompletion(
            done_ns_r=done,
            tx_done_ns_r=tuple(tx_done),
            source_share_done_ns_r=tuple(tx_done),
            rx_done_ns_r=tuple(rx_done),
            regime=traffic_regime(rows),
            critical_rx_suffix_r=tuple(critical_incoming),
            details={
                "model": self.name,
                "operator": "F_fh=max(A_fh,L_e)+ceil(q_f/F)*F/B_e+delta_e",
                "evaluation_path": "independent_envelope_max_plus_calendar",
                "reference_contract": "packetsim_directed_link_fifo",
                "message_regime_switch": False,
                "phase": phase,
                "layer": layer,
                "completion_contract": self.completion_contract,
                "flow_count": len(flow_done),
                "flow_done_ns_by_id": dict(sorted(flow_done.items())),
                "flow_src_dst_by_id": {
                    flow_id: {"src": src, "dst": dst}
                    for flow_id, (src, dst) in sorted(flow_src_dst.items())
                },
                "total_remote_bytes": total_remote_bytes,
                "total_hops": total_hops,
                "link_service_count": link_service_count,
                "queue_delay_ns_total": queue_delay_ns_total,
                "queue_delay_ns_max": queue_delay_ns_max,
                "phase_makespan_ns": max(done),
                "active_startup_ns": startup_ns,
                "flit_bytes": self.flit_bytes,
                "router_pipeline_ns": (
                    self.router_pipeline_ns
                    if self.router_pipeline_ns is not None
                    else self.mesh.router_latency_cycles * self.mesh.ns_per_cycle
                ),
                "route_function": _route_name(self.mesh, self.route_fn),
            },
        )


@dataclass(frozen=True, slots=True)
class CausalMaxPlusA2ACompletion:
    """One causal max-plus phase operator for Dispatch and Combine.

    For every chunk service event ``v``, the underlying calendar implements
    ``E[v] = max(E[p] for p in predecessors(v)) + service(v)``.  Predecessors
    encode release, previous-hop arrival, FIFO/HOL order, output arbitration,
    source-flow round-robin, and downstream credit.  The same recurrence is
    used for every payload size; ``phase`` is a ledger label only.

    A fresh network is created for a standalone phase call.  Full no-barrier
    PAP execution must continue to use one caller-owned ``CausalChunkNetwork``
    across phases and layers so that network state is not reset.
    """

    mesh: Mesh2D
    endpoint_tiles_r: tuple[TileId, ...]
    config: CausalChunkConfig
    active_startup_ns: float = 0.0
    completion_contract: CompletionContract = "collective_full"
    name: str = "causal_max_plus_a2a_v1"
    route_fn: RouteFunction | None = None

    def __post_init__(self) -> None:
        if self.active_startup_ns < 0:
            raise ValueError("active_startup_ns must be >= 0")
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
        if len(set(self.endpoint_tiles_r)) != len(self.endpoint_tiles_r):
            raise ValueError("endpoint_tiles_r must contain unique tiles")
        mesh_tiles = set(self.mesh.tiles())
        if any(tile not in mesh_tiles for tile in self.endpoint_tiles_r):
            raise ValueError("every endpoint tile must belong to mesh")

    def phase_entry_ns_r(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
    ) -> tuple[float, ...]:
        """Apply startup once when the phase contains any remote work."""

        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        startup_ns = self.startup_ns_for_rows(rows)
        return tuple(value + startup_ns for value in release)

    def startup_ns_for_rows(self, rows_sr: Sequence[Sequence[int]]) -> float:
        """Return zero for a no-op matrix, otherwise the active startup."""

        rows = tuple(tuple(int(value) for value in row) for row in rows_sr)
        endpoints = len(self.endpoint_tiles_r)
        if len(rows) != endpoints or any(len(row) != endpoints for row in rows):
            raise ValueError("rows_sr must be square and match endpoint count")
        if any(value < 0 for row in rows for value in row):
            raise ValueError("rows_sr must contain non-negative values")
        has_remote_flow = any(
            count > 0 for src, row in enumerate(rows) for dst, count in enumerate(row) if src != dst
        )
        return self.active_startup_ns if has_remote_flow else 0.0

    def append_rank_flows(
        self,
        network: CausalChunkNetwork,
        *,
        source_rank: int,
        release_ns: float,
        rows_d: Sequence[int],
        row_bytes: int,
        phase: PhaseKind,
        layer: int,
        flow_id_prefix: str = "",
    ) -> tuple[CausalFlow, ...]:
        """Append one rank's phase flows to a caller-owned global calendar.

        ``release_ns`` is the already computed phase-entry time, including any
        configured startup.  The numeric program-order key is independent of
        the diagnostic phase spelling and prevents ``flow_id`` text from
        becoming a hidden arbitration policy.
        """

        if network.mesh is not self.mesh:
            raise ValueError("caller-owned network must use the operator mesh")
        if network.config != self.config:
            raise ValueError("caller-owned network must use the operator config")
        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be 'dispatch' or 'combine'")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        endpoints = len(self.endpoint_tiles_r)
        if source_rank < 0 or source_rank >= endpoints:
            raise ValueError("source_rank is outside the endpoint range")
        row = tuple(int(value) for value in rows_d)
        if len(row) != endpoints:
            raise ValueError("rows_d must match phase endpoint count")
        if any(value < 0 for value in row):
            raise ValueError("rows_d must contain non-negative values")
        if row_bytes <= 0:
            raise ValueError("row_bytes must be > 0")

        phase_order = 0 if phase == "dispatch" else 1
        prefix = f"{flow_id_prefix}-" if flow_id_prefix else ""
        flows = []
        for destination_rank, count in enumerate(row):
            if destination_rank == source_rank or count == 0:
                continue
            flow = CausalFlow(
                flow_id=(f"{prefix}l{layer}-{phase}-s{source_rank}-d{destination_rank}"),
                src=self.endpoint_tiles_r[source_rank],
                dst=self.endpoint_tiles_r[destination_rank],
                payload_bytes=count * row_bytes,
                release_ns=float(release_ns),
                metadata={
                    "layer": layer,
                    "phase": phase,
                    "source": source_rank,
                    "destination": destination_rank,
                    "source_rank": source_rank,
                    "destination_rank": destination_rank,
                },
                scheduler_key=(
                    "pap-program-order-v1",
                    f"{layer:08d}",
                    str(phase_order),
                    f"{source_rank:08d}",
                    f"{destination_rank:08d}",
                ),
            )
            network.submit_flow(flow)
            flows.append(flow)
        return tuple(flows)

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: PhaseKind = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        """Complete one directed traffic phase without a regime switch."""

        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be 'dispatch' or 'combine'")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        if len(self.endpoint_tiles_r) != len(release):
            raise ValueError("endpoint_tiles_r must match phase endpoint count")

        entered = self.phase_entry_ns_r(release, rows, row_bytes)
        network = CausalChunkNetwork(
            self.mesh,
            self.config,
            route_fn=self.route_fn,
        )
        flow_src_dst: dict[str, tuple[int, int]] = {}
        total_remote_bytes = 0
        for src, row in enumerate(rows):
            flows = self.append_rank_flows(
                network,
                source_rank=src,
                release_ns=entered[src],
                rows_d=row,
                row_bytes=row_bytes,
                phase=phase,
                layer=layer,
            )
            for flow in flows:
                metadata = flow.metadata
                assert isinstance(metadata, dict)
                dst = int(metadata["destination"])
                flow_src_dst[flow.flow_id] = (src, dst)
                total_remote_bytes += flow.payload_bytes

        result = network.run_until_idle()
        flow_done = dict(result.completion_ns_by_flow_id)
        tx_done = list(entered)
        rx_done = list(entered)
        for flow_id, completion_ns in flow_done.items():
            src, dst = flow_src_dst[flow_id]
            tx_done[src] = max(tx_done[src], completion_ns)
            rx_done[dst] = max(rx_done[dst], completion_ns)

        if self.completion_contract == "collective_full":
            done = tuple(
                max(entered[rank], tx_done[rank], rx_done[rank]) for rank in range(len(release))
            )
        else:
            done = tuple(max(entered[rank], rx_done[rank]) for rank in range(len(release)))

        critical_incoming: list[dict[str, object] | None] = []
        for dst in range(len(release)):
            incoming = [
                flow_id for flow_id, (_, flow_dst) in flow_src_dst.items() if flow_dst == dst
            ]
            if not incoming:
                critical_incoming.append(None)
                continue
            flow_id = max(incoming, key=flow_done.__getitem__)
            src, _ = flow_src_dst[flow_id]
            critical_incoming.append(
                {
                    "source": src,
                    "finish_ns": flow_done[flow_id],
                    "flow_id": flow_id,
                    "model": "causal_max_plus_flow_completion",
                }
            )

        return PhaseCompletion(
            done_ns_r=done,
            tx_done_ns_r=tuple(tx_done),
            source_share_done_ns_r=tuple(tx_done),
            rx_done_ns_r=tuple(rx_done),
            regime=traffic_regime(rows),
            critical_rx_suffix_r=tuple(critical_incoming),
            details={
                "model": self.name,
                "operator": "E_v=max_predecessor_E+service_v",
                "evaluation_path": "causal_max_plus",
                "message_regime_switch": False,
                "phase": phase,
                "layer": layer,
                "completion_contract": self.completion_contract,
                "flow_count": len(flow_src_dst),
                "flow_done_ns_by_id": dict(sorted(flow_done.items())),
                "flow_src_dst_by_id": {
                    flow_id: {"src": src, "dst": dst}
                    for flow_id, (src, dst) in sorted(flow_src_dst.items())
                },
                "total_remote_bytes": total_remote_bytes,
                "phase_makespan_ns": max(done),
                "zero_phase_startup_ns": (0.0 if not flow_src_dst else self.active_startup_ns),
                "chunk_bytes": self.config.chunk_bytes,
                "ledger": asdict(result.ledger),
                "route_function": _route_name(self.mesh, self.route_fn),
            },
        )


def _resource_rr_chunk_completions(
    entries: Sequence[tuple[float, float, _Flow, float]],
    resource: _ResourceKey,
    chunk_bytes: int,
) -> tuple[dict[str, float], float]:
    """Approximate one resource with non-preemptive chunk RR across flows.

    The resource remains independent from upstream resources; this is not the
    causal reference.  It fixes the most damaging whole-flow artifact: a
    mouse that is ready beside an elephant gets service at the next chunk
    boundary instead of waiting for the elephant's complete payload.
    """

    pending = []
    tails: dict[str, float] = {}
    for ready, service, flow, tail in entries:
        chunks = (flow.payload_bytes + chunk_bytes - 1) // chunk_bytes
        if resource[0] == "input_vc_credit":
            quantum_count = max(1, chunks - 1)
            quantums = deque(service / quantum_count for _ in range(quantum_count))
        else:
            rate = flow.payload_bytes / service
            remaining = flow.payload_bytes
            quantums = deque()
            while remaining:
                payload = min(chunk_bytes, remaining)
                quantums.append(payload / rate)
                remaining -= payload
        pending.append((ready, flow.flow_id, quantums))
        tails[flow.flow_id] = tail
    pending.sort(key=lambda item: (item[0], item[1]))

    active: deque[tuple[str, deque[float]]] = deque()
    completion: dict[str, float] = {}
    cursor = 0
    time_ns = 0.0
    while cursor < len(pending) or active:
        if not active:
            time_ns = max(time_ns, pending[cursor][0])
        while cursor < len(pending) and pending[cursor][0] <= time_ns + 1e-12:
            _, flow_id, quantums = pending[cursor]
            active.append((flow_id, quantums))
            cursor += 1

        flow_id, quantums = active.popleft()
        time_ns += quantums.popleft()

        # Flows that became ready during this non-preemptive chunk join before
        # the just-served flow is returned to the RR tail.
        while cursor < len(pending) and pending[cursor][0] <= time_ns + 1e-12:
            _, new_flow_id, new_quantums = pending[cursor]
            active.append((new_flow_id, new_quantums))
            cursor += 1
        if quantums:
            active.append((flow_id, quantums))
        else:
            completion[flow_id] = time_ns + tails[flow_id]
    return completion, time_ns


@dataclass(frozen=True, slots=True)
class TopologyResourceSuffixA2ACompletion:
    """Fast deterministic-path makespan proxy for one Dispatch/Combine phase.

    ``chunk_bytes`` affects only the first-chunk arrival and final-chunk tail;
    the full payload still contributes to every traversed resource's service
    demand.  Optional injection/ejection resources can represent endpoint
    limits.  They should be omitted when the reference network exposes only
    independent physical first/final links and merely checks an HBM guard.

    ``done_ns_r`` is diagnostic only: the independent-resource whole-flow FIFO
    does not preserve the chunk-level winner that owns each destination's last
    completion.  Use the global causal PAP execution mode when a per-rank
    completion vector will release Core, Combine, or the next layer.

    ``flow_rr_chunks`` and ``source_rr_chunks`` are diagnostic schedulers used
    to test whether chunk interleaving alone explains a residual.  Neither
    restores causal downstream credit/HOL feedback, so they are not substitutes
    for the global Causal network calendar.
    """

    mesh: Mesh2D
    endpoint_tiles_r: tuple[TileId, ...]
    chunk_bytes: int
    buffer_bytes_per_input_vc: int | None = None
    active_startup_ns: float = 0.0
    injection_bytes_per_ns: float | None = None
    ejection_bytes_per_ns: float | None = None
    completion_contract: CompletionContract = "collective_full"
    resource_scheduler: ResourceScheduler = "whole_flow_fifo"
    name: str = "waferscale_resource_suffix_v0"
    route_fn: RouteFunction | None = None

    def __post_init__(self) -> None:
        if self.chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be > 0")
        if (
            self.buffer_bytes_per_input_vc is not None
            and self.buffer_bytes_per_input_vc < self.chunk_bytes
        ):
            raise ValueError("buffer must hold at least one full chunk")
        if self.active_startup_ns < 0:
            raise ValueError("active_startup_ns must be >= 0")
        for name, value in (
            ("injection_bytes_per_ns", self.injection_bytes_per_ns),
            ("ejection_bytes_per_ns", self.ejection_bytes_per_ns),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0 or None")
        if self.completion_contract not in ("collective_full", "inbound_ready"):
            raise ValueError("unsupported completion_contract")
        if self.resource_scheduler not in (
            "whole_flow_fifo",
            "flow_rr_chunks",
            "source_rr_chunks",
        ):
            raise ValueError("unsupported resource_scheduler")
        if len(set(self.endpoint_tiles_r)) != len(self.endpoint_tiles_r):
            raise ValueError("endpoint_tiles_r must contain unique tiles")
        mesh_tiles = set(self.mesh.tiles())
        if any(tile not in mesh_tiles for tile in self.endpoint_tiles_r):
            raise ValueError("every endpoint tile must belong to mesh")

    @property
    def hop_latency_ns(self) -> float:
        return self.mesh.router_latency_cycles * self.mesh.ns_per_cycle

    def _lower_flows(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
    ) -> tuple[tuple[float, ...], tuple[tuple[int, ...], ...], tuple[_Flow, ...]]:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        if len(self.endpoint_tiles_r) != len(release):
            raise ValueError("endpoint_tiles_r must match phase endpoint count")
        flows: list[_Flow] = []
        for src, row in enumerate(rows):
            for dst, count in enumerate(row):
                if src == dst or count == 0:
                    continue
                payload = count * row_bytes
                path = _path(
                    self.mesh,
                    self.route_fn,
                    self.endpoint_tiles_r[src],
                    self.endpoint_tiles_r[dst],
                )
                stages: list[tuple[_ResourceKey, float]] = []
                if self.injection_bytes_per_ns is not None:
                    stages.append(
                        (
                            ("injection", *_tile_key(self.endpoint_tiles_r[src])),
                            self.injection_bytes_per_ns,
                        )
                    )
                stages.extend((_link_key(link), link.bw_gbps) for link in path)
                if self.ejection_bytes_per_ns is not None:
                    stages.append(
                        (
                            ("ejection", *_tile_key(self.endpoint_tiles_r[dst])),
                            self.ejection_bytes_per_ns,
                        )
                    )
                if not stages:
                    raise ValueError("remote flow has no modeled contention resource")

                latency_after = [0.0] * len(stages)
                physical_positions = [
                    index for index, (key, _) in enumerate(stages) if key[0] == "link"
                ]
                for left, right in zip(physical_positions, physical_positions[1:], strict=False):
                    # The router pipeline lies between consecutive physical links.
                    latency_after[left] = self.hop_latency_ns
                    assert right > left
                flows.append(
                    _Flow(
                        flow_id=f"s{src}-d{dst}",
                        src=src,
                        dst=dst,
                        payload_bytes=payload,
                        release_ns=release[src] + self.active_startup_ns,
                        stages=tuple(stages),
                        latency_after_ns=tuple(latency_after),
                    )
                )
        return release, rows, tuple(flows)

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
    ) -> PhaseCompletion:
        release, rows, flows = self._lower_flows(release_ns_r, rows_sr, row_bytes)
        endpoints = len(release)
        if not flows:
            return PhaseCompletion(
                done_ns_r=release,
                tx_done_ns_r=release,
                source_share_done_ns_r=release,
                rx_done_ns_r=release,
                regime="zero",
                critical_rx_suffix_r=tuple(None for _ in release),
                details={
                    "model": self.name,
                    "completion_contract": self.completion_contract,
                    "resource_scheduler": self.resource_scheduler,
                    "flow_count": 0,
                    "flow_done_ns_by_id": {},
                    "flow_src_dst_by_id": {},
                    "phase_makespan_ns": max(release),
                },
            )

        arrivals: dict[_ResourceKey, list[tuple[float, float, _Flow, float]]] = defaultdict(list)
        resource_rates: dict[_ResourceKey, float] = {}
        credit_floor_by_flow: dict[str, float] = {}
        for flow in flows:
            first_chunk = min(flow.payload_bytes, self.chunk_bytes)
            tail_chunk = flow.payload_bytes % self.chunk_bytes or min(
                flow.payload_bytes, self.chunk_bytes
            )
            prefix = 0.0
            per_stage_tail = [0.0] * len(flow.stages)
            suffix = 0.0
            for index in range(len(flow.stages) - 1, -1, -1):
                per_stage_tail[index] = suffix
                if index:
                    _, rate = flow.stages[index]
                    suffix += tail_chunk / rate
                    suffix += flow.latency_after_ns[index - 1]
            for index, (resource, rate) in enumerate(flow.stages):
                previous = resource_rates.setdefault(resource, rate)
                if abs(previous - rate) > 1e-12:
                    raise ValueError("one resource cannot have multiple service rates")
                arrivals[resource].append(
                    (
                        flow.release_ns + prefix,
                        flow.payload_bytes / rate,
                        flow,
                        per_stage_tail[index],
                    )
                )
                prefix += first_chunk / rate
                prefix += flow.latency_after_ns[index]

            physical = [
                (index, key, rate)
                for index, (key, rate) in enumerate(flow.stages)
                if key[0] == "link"
            ]
            if physical:
                first_path = sum(first_chunk / rate for _, _, rate in physical)
                first_path += sum(
                    flow.latency_after_ns[left]
                    for (left, _, _), _ in zip(physical, physical[1:], strict=False)
                )
                single_link_service = max(first_chunk / rate for _, _, rate in physical)
                pacing = single_link_service
                if self.buffer_bytes_per_input_vc is not None and len(physical) > 1:
                    credit_window = max(1, self.buffer_bytes_per_input_vc // self.chunk_bytes)
                    pacing = max(
                        pacing,
                        max(
                            (
                                first_chunk / left_rate
                                + flow.latency_after_ns[left_index]
                                + first_chunk / right_rate
                            )
                            / credit_window
                            for (left_index, _, left_rate), (_, _, right_rate) in zip(
                                physical, physical[1:], strict=False
                            )
                        ),
                    )
                chunks = (flow.payload_bytes + self.chunk_bytes - 1) // self.chunk_bytes
                credit_floor_by_flow[flow.flow_id] = (
                    flow.release_ns + first_path + max(0, chunks - 1) * pacing
                )
                if self.buffer_bytes_per_input_vc is not None and len(physical) > 1:
                    credit_window = max(1, self.buffer_bytes_per_input_vc // self.chunk_bytes)
                    elapsed_to_pair = 0.0
                    for (
                        (left_index, left_key, left_rate),
                        (right_index, _, right_rate),
                    ) in zip(physical, physical[1:], strict=False):
                        elapsed_to_pair += first_chunk / left_rate
                        elapsed_to_pair += flow.latency_after_ns[left_index]
                        arrivals[("input_vc_service", left_key)].append(
                            (
                                flow.release_ns + elapsed_to_pair,
                                flow.payload_bytes / right_rate,
                                flow,
                                per_stage_tail[right_index],
                            )
                        )
                        if chunks > 1:
                            cycle = (
                                first_chunk / left_rate
                                + flow.latency_after_ns[left_index]
                                + first_chunk / right_rate
                            ) / credit_window
                            # Causal V0B has one FIFO/VC per physical input port.
                            # Flows that arrived on the same input therefore share
                            # this credit-cycle constraint even if they request
                            # different next outputs (head-of-line coupling).
                            credit_resource = ("input_vc_credit", left_key)
                            arrivals[credit_resource].append(
                                (
                                    flow.release_ns + elapsed_to_pair,
                                    (chunks - 1) * cycle,
                                    flow,
                                    first_path - elapsed_to_pair,
                                )
                            )

        # Independent resources using no-congestion first-chunk arrivals.
        # ``whole_flow_fifo`` is the historical suffix approximation.
        # ``flow_rr_chunks`` retains flow identity at chunk boundaries but is
        # still not causal across resources.
        resource_done: dict[_ResourceKey, float] = {}
        flow_candidates: dict[str, list[float]] = defaultdict(list)
        resource_load_ns: dict[_ResourceKey, float] = {}
        for resource, entries in arrivals.items():
            load = sum(entry[1] for entry in entries)
            source_scheduled = all(flow.stages[0][0] == resource for _, _, flow, _ in entries)
            use_chunk_rr = self.resource_scheduler == "flow_rr_chunks" or (
                self.resource_scheduler == "source_rr_chunks" and source_scheduled
            )
            if not use_chunk_rr:
                ordered = sorted(entries, key=lambda item: (item[0], item[2].flow_id))
                cursor = 0.0
                for ready, service, flow, tail in ordered:
                    cursor = max(cursor, ready) + service
                    flow_candidates[flow.flow_id].append(cursor + tail)
                resource_done[resource] = cursor
            else:
                completions, cursor = _resource_rr_chunk_completions(
                    entries, resource, self.chunk_bytes
                )
                for flow_id, completion in completions.items():
                    flow_candidates[flow_id].append(completion)
                resource_done[resource] = cursor
            resource_load_ns[resource] = load

        flow_done = {
            flow.flow_id: max(
                max(flow_candidates[flow.flow_id]),
                credit_floor_by_flow.get(flow.flow_id, flow.release_ns),
            )
            for flow in flows
        }
        entered = tuple(value + self.active_startup_ns for value in release)
        tx_done = list(entered)
        rx_done = list(entered)
        for flow in flows:
            done = flow_done[flow.flow_id]
            tx_done[flow.src] = max(tx_done[flow.src], done)
            rx_done[flow.dst] = max(rx_done[flow.dst], done)
        if self.completion_contract == "collective_full":
            done = tuple(
                max(entered[rank], tx_done[rank], rx_done[rank]) for rank in range(endpoints)
            )
        else:
            done = tuple(max(entered[rank], rx_done[rank]) for rank in range(endpoints))

        critical_suffix = []
        for dst in range(endpoints):
            incoming = [flow for flow in flows if flow.dst == dst]
            if not incoming:
                critical_suffix.append(None)
                continue
            critical = max(incoming, key=lambda flow: flow_done[flow.flow_id])
            critical_suffix.append(
                {
                    "source": critical.src,
                    "finish_ns": flow_done[critical.flow_id],
                    "model": "topology_resource_fifo_from_suffix",
                }
            )

        critical_resource = max(resource_done, key=resource_done.__getitem__)
        return PhaseCompletion(
            done_ns_r=done,
            tx_done_ns_r=tuple(tx_done),
            source_share_done_ns_r=tuple(tx_done),
            rx_done_ns_r=tuple(rx_done),
            regime=traffic_regime(rows),
            critical_rx_suffix_r=tuple(critical_suffix),
            details={
                "model": self.name,
                "completion_contract": self.completion_contract,
                "resource_scheduler": self.resource_scheduler,
                "flow_count": len(flows),
                # Keep flow identity for evaluator audits.  These values are
                # diagnostic predictions from this fast whole-flow proxy; the
                # causal chunk calendar remains authoritative.
                "flow_done_ns_by_id": dict(sorted(flow_done.items())),
                "flow_src_dst_by_id": {
                    flow.flow_id: {"src": flow.src, "dst": flow.dst}
                    for flow in sorted(flows, key=lambda item: item.flow_id)
                },
                "total_remote_bytes": sum(flow.payload_bytes for flow in flows),
                "phase_makespan_ns": max(done),
                "critical_resource": critical_resource,
                "critical_resource_done_ns": resource_done[critical_resource],
                "max_resource_load_ns": max(resource_load_ns.values()),
                "resource_count": len(resource_done),
                "chunk_bytes": self.chunk_bytes,
                "buffer_bytes_per_input_vc": self.buffer_bytes_per_input_vc,
                "credit_cycle_constraints": (self.buffer_bytes_per_input_vc is not None),
                "hop_latency_ns": self.hop_latency_ns,
            },
        )


__all__ = [
    "CausalMaxPlusA2ACompletion",
    "CompletionContract",
    "EnvelopeFifoMaxPlusA2ACompletion",
    "PhaseKind",
    "ResourceTailState",
    "ResourceScheduler",
    "StaticResourceMaxPlusA2ACompletion",
    "TopologyResourceSuffixA2ACompletion",
]
