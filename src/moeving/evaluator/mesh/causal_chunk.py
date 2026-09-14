"""Causal chunk-level store-and-forward network for PAP A2A.

This backend is intentionally separate from the historical PacketSim.  It is
an event-driven, per-hop network model: a chunk may request only the next
directed link after it has causally arrived at that router.  Router inputs can
use the historical single-VC FIFO or output-queued VOQs; V0B additionally makes
each configured queue finite.  Independent first-hop and final-hop links may run concurrently when
their aggregate provisioned rates fit within the endpoint's available HBM read
and write bandwidth, respectively.  Explicit one-channel injection/ejection
remain available as architecture controls.

The model is deliberately small: a caller-supplied deterministic route
function, fixed chunks, chunk-granular non-preemption, and one endpoint per
modeled die in the PAP adapter.  ``Mesh2D.serialization_ns_per_byte`` (the canonical ``ser0``
overlay) is *not* applied here: link ``bytes / bandwidth`` is already the wire
service, so charging the overlay again would double count serialization.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from moeving.evaluator.mesh.link import Link, TileId
from moeving.evaluator.mesh.mesh2d import Mesh2D
from moeving.evaluator.mesh.routing import RouteFunction

# Current ASPLOS PAP endpoint is A100-equivalent.  ``*_bw_gbps`` follows the
# repository convention: bytes/ns, numerically equal to GB/s.
_PS_PER_NS = 1_000
DEFAULT_ENDPOINT_HBM_WRITE_BW_GBPS = 1_600.0
DEFAULT_ENDPOINT_HBM_READ_BW_GBPS = 1_600.0
_InputQueueMode = Literal["single_vc", "per_output_voq"]
_ArbitrationPolicy = Literal["round_robin", "strict_input_port_rr"]
_InputQueueKey = tuple[int, int | None]
_WaitKind = Literal[
    "input_fifo",
    "link_busy",
    "output_arb",
    "credit",
    "injection",
    "ejection",
]


def _tile_key(tile: TileId) -> tuple[int, int, int]:
    return (tile.die_id, tile.row, tile.col)


def _link_key(link: Link) -> tuple[int, int, int, int, int, int]:
    return (*_tile_key(link.a), *_tile_key(link.b))


_EVENT_PRIORITY = {
    "link_done": 0,
    "arrival": 1,
    "final_arrival": 1,
    "release": 2,
}


@dataclass(frozen=True, slots=True)
class CausalChunkConfig:
    """Configuration for the opt-in causal chunk network."""

    chunk_bytes: int
    flit_bytes: int = 1
    buffer_bytes_per_input_vc: int | None = None
    input_queue_mode: _InputQueueMode = "single_vc"
    injection_channels_per_endpoint: int | None = None
    ejection_channels_per_endpoint: int | None = None
    endpoint_hbm_read_bw_gbps: float | None = None
    endpoint_hbm_write_bw_gbps: float | None = None
    arbitration: _ArbitrationPolicy = "round_robin"
    # Optional physical-hop propagation/pipeline latency.  ``None`` preserves
    # the historical behavior: the topology router latency is charged only
    # between consecutive links.  A numeric value replaces that legacy delay
    # and is charged after *every* physical link, including the final hop.
    # It delays arrival without extending link occupancy, so steady-state
    # bytes/ns remains governed solely by the link bandwidth.
    pipelined_hop_latency_ns: float | None = None
    # Per-service debug trace (``link_service_events``).  Pure telemetry: no
    # timing, ledger, or completion value depends on it.  Campaign drivers
    # disable it to avoid holding millions of event objects per run.
    record_link_service_events: bool = True

    def __post_init__(self) -> None:
        if self.chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be > 0")
        if self.flit_bytes <= 0:
            raise ValueError("flit_bytes must be > 0")
        if self.input_queue_mode not in ("single_vc", "per_output_voq"):
            raise ValueError(
                "input_queue_mode must be 'single_vc' or 'per_output_voq'"
            )
        full_chunk_wire_bytes = (
            math.ceil(self.chunk_bytes / self.flit_bytes) * self.flit_bytes
        )
        if (
            self.buffer_bytes_per_input_vc is not None
            and self.buffer_bytes_per_input_vc < full_chunk_wire_bytes
        ):
            raise ValueError("buffer capacity must hold one flit-rounded full chunk")
        for name, value in (
            ("injection_channels_per_endpoint", self.injection_channels_per_endpoint),
            ("ejection_channels_per_endpoint", self.ejection_channels_per_endpoint),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0 or None")
        for name, value in (
            ("endpoint_hbm_read_bw_gbps", self.endpoint_hbm_read_bw_gbps),
            ("endpoint_hbm_write_bw_gbps", self.endpoint_hbm_write_bw_gbps),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and > 0")
        if self.pipelined_hop_latency_ns is not None and (
            not math.isfinite(self.pipelined_hop_latency_ns)
            or self.pipelined_hop_latency_ns < 0
        ):
            raise ValueError("pipelined_hop_latency_ns must be finite and >= 0")

    @classmethod
    def v0a(
        cls,
        *,
        chunk_bytes: int,
        flit_bytes: int = 1,
        input_queue_mode: _InputQueueMode = "single_vc",
        arbitration: _ArbitrationPolicy = "round_robin",
        pipelined_hop_latency_ns: float | None = None,
        record_link_service_events: bool = True,
    ) -> CausalChunkConfig:
        """Causal chunks with unbounded buffers and endpoint resources."""
        return cls(
            chunk_bytes=chunk_bytes,
            flit_bytes=flit_bytes,
            input_queue_mode=input_queue_mode,
            arbitration=arbitration,
            pipelined_hop_latency_ns=pipelined_hop_latency_ns,
            record_link_service_events=record_link_service_events,
        )

    @classmethod
    def v0b(
        cls,
        *,
        chunk_bytes: int,
        buffer_bytes_per_input_vc: int,
        flit_bytes: int = 1,
        input_queue_mode: _InputQueueMode = "single_vc",
        arbitration: _ArbitrationPolicy = "round_robin",
        injection_channels_per_endpoint: int | None = None,
        ejection_channels_per_endpoint: int | None = None,
        endpoint_hbm_read_bw_gbps: float = DEFAULT_ENDPOINT_HBM_READ_BW_GBPS,
        endpoint_hbm_write_bw_gbps: float = DEFAULT_ENDPOINT_HBM_WRITE_BW_GBPS,
        pipelined_hop_latency_ns: float | None = None,
        record_link_service_events: bool = True,
    ) -> CausalChunkConfig:
        """Finite FIFOs with configurable endpoint injection and ejection.

        ``None`` channels select HBM-provisioned parallel first/final links;
        ``1`` retains the explicit shared-channel architecture control.
        """
        return cls(
            chunk_bytes=chunk_bytes,
            flit_bytes=flit_bytes,
            buffer_bytes_per_input_vc=buffer_bytes_per_input_vc,
            input_queue_mode=input_queue_mode,
            arbitration=arbitration,
            injection_channels_per_endpoint=injection_channels_per_endpoint,
            ejection_channels_per_endpoint=ejection_channels_per_endpoint,
            endpoint_hbm_read_bw_gbps=endpoint_hbm_read_bw_gbps,
            endpoint_hbm_write_bw_gbps=endpoint_hbm_write_bw_gbps,
            pipelined_hop_latency_ns=pipelined_hop_latency_ns,
            record_link_service_events=record_link_service_events,
        )


@dataclass(frozen=True, slots=True)
class CausalFlow:
    flow_id: str
    src: TileId
    dst: TileId
    payload_bytes: int
    release_ns: float
    metadata: object | None = None
    # Stable semantic tie-break used only when physical keys and release time
    # are identical.  Keeping it separate from ``flow_id`` prevents diagnostic
    # labels such as "dispatch"/"combine" from silently becoming priorities.
    scheduler_key: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.flow_id:
            raise ValueError("flow_id must be non-empty")
        if self.payload_bytes <= 0:
            raise ValueError("payload_bytes must be > 0")
        if not math.isfinite(self.release_ns) or self.release_ns < 0:
            raise ValueError("release_ns must be finite and >= 0")
        if any(not isinstance(value, str) for value in self.scheduler_key):
            raise TypeError("scheduler_key must contain only strings")


@dataclass(frozen=True, slots=True)
class CausalFlowCompletion:
    flow_id: str
    completion_ns: float
    metadata: object | None = None


@dataclass(frozen=True, slots=True)
class LinkServiceEvent:
    flow_id: str
    chunk_index: int
    hop_index: int
    link: Link
    start_ns: float
    finish_ns: float
    payload_bytes: int
    wire_bytes: int


@dataclass(frozen=True, slots=True)
class CausalNetworkLedger:
    logical_flow_count: int = 0
    chunk_count: int = 0
    link_service_count: int = 0
    payload_bytes: int = 0
    bytes_traversed: int = 0
    wire_bytes: int = 0
    input_fifo_stall_ns: float = 0.0
    link_busy_stall_ns: float = 0.0
    output_arb_stall_ns: float = 0.0
    credit_stall_ns: float = 0.0
    injection_stall_ns: float = 0.0
    ejection_stall_ns: float = 0.0


@dataclass(frozen=True, slots=True)
class CausalChunkResult:
    completion_ns_by_flow_id: Mapping[str, float]
    completions: tuple[CausalFlowCompletion, ...]
    ledger: CausalNetworkLedger
    link_service_events: tuple[LinkServiceEvent, ...]
    serialization_overlay_applied: bool = False
    # ``False`` means the empty tuple above is unavailable telemetry, not a
    # measurement proving that no link service occurred.  The ledger remains
    # populated in either mode.
    link_service_events_recorded: bool = True


@dataclass(slots=True)
class _MutableLedger:
    logical_flow_count: int = 0
    chunk_count: int = 0
    link_service_count: int = 0
    payload_bytes: int = 0
    bytes_traversed: int = 0
    wire_bytes: int = 0
    input_fifo_stall_ps: int = 0
    link_busy_stall_ps: int = 0
    output_arb_stall_ps: int = 0
    credit_stall_ps: int = 0
    injection_stall_ps: int = 0
    ejection_stall_ps: int = 0

    def add_wait(self, kind: _WaitKind, duration_ps: int) -> None:
        if duration_ps < 0:
            raise RuntimeError("causal wait interval moved backwards")
        field_name = f"{kind}_stall_ps"
        setattr(self, field_name, getattr(self, field_name) + duration_ps)

    def freeze(self) -> CausalNetworkLedger:
        return CausalNetworkLedger(
            logical_flow_count=self.logical_flow_count,
            chunk_count=self.chunk_count,
            link_service_count=self.link_service_count,
            payload_bytes=self.payload_bytes,
            bytes_traversed=self.bytes_traversed,
            wire_bytes=self.wire_bytes,
            input_fifo_stall_ns=self.input_fifo_stall_ps / _PS_PER_NS,
            link_busy_stall_ns=self.link_busy_stall_ps / _PS_PER_NS,
            output_arb_stall_ns=self.output_arb_stall_ps / _PS_PER_NS,
            credit_stall_ns=self.credit_stall_ps / _PS_PER_NS,
            injection_stall_ns=self.injection_stall_ps / _PS_PER_NS,
            ejection_stall_ns=self.ejection_stall_ps / _PS_PER_NS,
        )


@dataclass(slots=True)
class _FlowState:
    flow: CausalFlow
    path: tuple[Link, ...]
    chunks_remaining: int
    # Precomputed at submission (pure functions of immutable flow fields —
    # value-identical to the historical per-use recomputation):
    # ``path_ids`` mirrors ``path`` as dense directed-link ids;
    # ``sort_key`` is ``(*physical_key, *scheduler_key, flow_id)``;
    # ``source_port_key`` is the historical ``(0, *_tile_key(src))`` NIC port.
    path_ids: tuple[int, ...] = ()
    sort_key: tuple[object, ...] = ()
    source_port_key: tuple[int, ...] = ()
    completed_chunks: int = 0


@dataclass(slots=True)
class _Chunk:
    flow_id: str
    chunk_index: int
    payload_bytes: int
    wire_bytes: int
    hop_index: int
    ready_ps: int
    # Direct owner reference so hot paths avoid the ``_flows[flow_id]``
    # string-dict lookup; always set at creation in ``_release_flow``.
    flow_state: _FlowState | None = None
    ingress_id: int | None = None
    wait_kind: _WaitKind | None = None
    wait_since_ps: int | None = None
    arbitration_lost_link_id: int | None = None
    # A loser mark is live only while its output's arbitration epoch is
    # unchanged; a ``link_done`` on that output bumps the epoch, which
    # invalidates every mark for it in O(1) (equivalent to the historical
    # full-queue clearing sweep).
    arbitration_lost_epoch: int = 0

    @property
    def key(self) -> tuple[str, int]:
        return (self.flow_id, self.chunk_index)


@dataclass(frozen=True, slots=True)
class _Event:
    kind: Literal["release", "arrival", "final_arrival", "link_done"]
    chunk: _Chunk | None = field(compare=False, default=None)
    flow_id: str = field(compare=False, default="")
    link_id: int | None = field(compare=False, default=None)
    previous_input_queue_key: _InputQueueKey | None = field(
        compare=False,
        default=None,
    )
    acquired_ejection: bool = field(compare=False, default=False)


class CausalChunkNetwork:
    """Incremental globally causal chunk network.

    ``run_until_next_flow_completion`` returns before re-arbitrating freed
    resources.  A PAP callback can therefore submit Core-dependent flows at
    the same timestamp, and those releases join the same arbitration batch.
    """

    def __init__(
        self,
        mesh: Mesh2D,
        config: CausalChunkConfig,
        *,
        route_fn: RouteFunction | None = None,
    ):
        if config.arbitration not in ("round_robin", "strict_input_port_rr"):
            raise ValueError(
                "causal chunk arbitration must be 'round_robin' or "
                "'strict_input_port_rr'"
            )
        for name, value in (
            ("injection", config.injection_channels_per_endpoint),
            ("ejection", config.ejection_channels_per_endpoint),
        ):
            if value not in (None, 1):
                raise ValueError(f"causal chunk V0 supports one {name} channel only")

        max_outbound_bw = max(
            (
                sum(
                    mesh.link(tile, neighbour).bw_gbps
                    for neighbour in mesh.neighbours(tile)
                )
                for tile in mesh.tiles()
            ),
            default=0.0,
        )
        max_inbound_bw = max(
            (
                sum(
                    mesh.link(neighbour, tile).bw_gbps
                    for neighbour in mesh.neighbours(tile)
                )
                for tile in mesh.tiles()
            ),
            default=0.0,
        )
        hbm_read_bw = config.endpoint_hbm_read_bw_gbps
        if (
            config.injection_channels_per_endpoint is None
            and hbm_read_bw is not None
            and max_outbound_bw > hbm_read_bw + 1e-9
        ):
            raise ValueError(
                "parallel endpoint injection requires aggregate outgoing link bandwidth "
                f"<= available HBM read bandwidth, got {max_outbound_bw:g} > "
                f"{hbm_read_bw:g} bytes/ns"
            )
        hbm_write_bw = config.endpoint_hbm_write_bw_gbps
        if (
            config.ejection_channels_per_endpoint is None
            and hbm_write_bw is not None
            and max_inbound_bw > hbm_write_bw + 1e-9
        ):
            raise ValueError(
                "parallel endpoint ejection requires aggregate incoming link bandwidth "
                f"<= available HBM write bandwidth, got {max_inbound_bw:g} > "
                f"{hbm_write_bw:g} bytes/ns"
            )

        self.mesh = mesh
        self.config = config
        self._route_fn = route_fn
        self._max_endpoint_outbound_link_bw_gbps = max_outbound_bw
        self._max_endpoint_inbound_link_bw_gbps = max_inbound_bw
        self._now_ps = 0
        self._events: list[tuple[int, int, tuple[object, ...], _Event]] = []
        self._flows: dict[str, _FlowState] = {}
        self._outstanding: set[str] = set()

        # Dense integer ids for every directed physical link, assigned in
        # ``_link_key`` lexicographic order so that sorting ids reproduces the
        # historical ``sorted(..., key=_link_key)`` output order exactly.
        # XY/XY-gateway paths consist solely of adjacent-tile links, so this
        # enumeration is complete (an unknown link would raise a loud
        # KeyError at flow submission).
        links = sorted(
            {
                mesh.link(tile, neighbour)
                for tile in mesh.tiles()
                for neighbour in mesh.neighbours(tile)
            },
            key=_link_key,
        )
        self._link_by_id: tuple[Link, ...] = tuple(links)
        self._id_by_link: dict[Link, int] = {
            link: index for index, link in enumerate(links)
        }
        self._bw_by_id: tuple[float, ...] = tuple(link.bw_gbps for link in links)
        # Historical physical input-port RR key ``(1, *_link_key(link))``.
        self._input_port_key_by_id: tuple[tuple[int, ...], ...] = tuple(
            (1, *_link_key(link)) for link in links
        )
        self._router_latency_ps_value = round(
            mesh.router_latency_cycles * mesh.ns_per_cycle * _PS_PER_NS
        )
        self._pipelined_hop_latency_ps_value = (
            None
            if config.pipelined_hop_latency_ns is None
            else round(config.pipelined_hop_latency_ns * _PS_PER_NS)
        )
        full_chunk_wire_bytes = (
            math.ceil(config.chunk_bytes / config.flit_bytes) * config.flit_bytes
        )
        # Explicit latency uses a separate physical in-flight window instead
        # of pretending that propagation consumes router FIFO bytes.  One
        # chunk covers the active serializer and the rounded BDP slots cover
        # already-serialized chunks still propagating.  Arrived chunks remain
        # subject to the exact configured FIFO capacity below.  ``None`` uses
        # the historical launch-time FIFO reservation byte-for-byte.
        self._pipeline_capacity_by_id: tuple[int | None, ...] = tuple(
            (
                None
                if config.pipelined_hop_latency_ns is None
                else full_chunk_wire_bytes
                + math.ceil(
                    (
                        bandwidth_bytes_per_ns
                        * config.pipelined_hop_latency_ns
                    )
                    / full_chunk_wire_bytes
                )
                * full_chunk_wire_bytes
            )
            for bandwidth_bytes_per_ns in self._bw_by_id
        )

        # Source scheduling is flow-aware.  Routed queue identity is either
        # ``(physical ingress, None)`` for the historical single VC or
        # ``(physical ingress, next output)`` for output VOQs.  Physical input
        # ownership remains separate so VOQs cannot multiply crossbar width.
        self._source_queues: dict[TileId, dict[str, deque[_Chunk]]] = defaultdict(dict)
        self._input_queues: dict[_InputQueueKey, deque[_Chunk]] = defaultdict(deque)
        self._busy_input_ports: set[int] = set()
        self._busy_links: set[int] = set()
        # Per-output arbitration epoch (see ``_Chunk.arbitration_lost_epoch``).
        self._arb_epoch: list[int] = [0] * len(links)
        self._busy_injection: set[TileId] = set()
        self._busy_ejection: set[TileId] = set()
        self._buffer_occupancy: dict[_InputQueueKey, int] = defaultdict(int)
        self._inflight_occupancy: dict[int, int] = defaultdict(int)
        self._arrival_wait_queues: dict[_InputQueueKey, deque[_Chunk]] = defaultdict(
            deque
        )

        # Output RR is keyed only by the physical input port.  Source RR is a
        # separate NIC policy over physical flow keys.
        self._rr_last_input_by_output: dict[int, tuple[int, ...]] = {}
        self._rr_last_output_by_input: dict[int, int] = {}
        self._rr_last_flow_by_source: dict[TileId, tuple[object, ...]] = {}
        self._rr_last_input_by_ejection: dict[TileId, tuple[int, ...]] = {}

        self._completion_ns_by_flow_id: dict[str, float] = {}
        self._completions: list[CausalFlowCompletion] = []
        self._link_service_events: list[LinkServiceEvent] = []
        self._ledger = _MutableLedger()
        self._needs_arbitration = False

    @property
    def now_ns(self) -> float:
        return self._now_ps / _PS_PER_NS

    @property
    def is_idle(self) -> bool:
        return not self._outstanding and not self._events

    @property
    def serialization_overlay_applied(self) -> bool:
        """The canonical ``ser0`` overlay is intentionally not charged."""
        return False

    @property
    def route_function_name(self) -> str:
        """Stable diagnostic identity of the route lowering input."""

        if self._route_fn is not None:
            return getattr(self._route_fn, "name", type(self._route_fn).__name__)
        return getattr(self.mesh.routing, "name", type(self.mesh.routing).__name__)

    @property
    def max_endpoint_inbound_link_bw_gbps(self) -> float:
        """Largest sum of directed physical-link rates entering one tile."""
        return self._max_endpoint_inbound_link_bw_gbps

    @property
    def max_endpoint_outbound_link_bw_gbps(self) -> float:
        """Largest sum of directed physical-link rates leaving one tile."""
        return self._max_endpoint_outbound_link_bw_gbps

    @property
    def endpoint_hbm_egress_guard_passed(self) -> bool | None:
        """Whether parallel injection is covered by an explicit HBM provision."""
        hbm_read_bw = self.config.endpoint_hbm_read_bw_gbps
        if self.config.injection_channels_per_endpoint is not None or hbm_read_bw is None:
            return None
        return self._max_endpoint_outbound_link_bw_gbps <= hbm_read_bw + 1e-9

    @property
    def endpoint_hbm_ingress_guard_passed(self) -> bool | None:
        """Whether parallel ejection is covered by an explicit HBM provision."""
        hbm_write_bw = self.config.endpoint_hbm_write_bw_gbps
        if self.config.ejection_channels_per_endpoint is not None or hbm_write_bw is None:
            return None
        return self._max_endpoint_inbound_link_bw_gbps <= hbm_write_bw + 1e-9

    @property
    def completion_ns_by_flow_id(self) -> Mapping[str, float]:
        return dict(self._completion_ns_by_flow_id)

    @property
    def completions(self) -> tuple[CausalFlowCompletion, ...]:
        return tuple(self._completions)

    @property
    def ledger(self) -> CausalNetworkLedger:
        return self._ledger.freeze()

    @property
    def link_service_events(self) -> tuple[LinkServiceEvent, ...]:
        return tuple(self._link_service_events)

    def advance_idle_to(self, time_ns: float) -> None:
        if not self.is_idle:
            raise RuntimeError("cannot advance a non-idle causal network")
        time_ps = round(float(time_ns) * _PS_PER_NS)
        if time_ps < self._now_ps:
            raise ValueError("network clock cannot move backwards")
        self._now_ps = time_ps
        self._needs_arbitration = False

    def _flow_key(self, flow_id: str) -> tuple[object, ...]:
        # ``flow_id`` is only a final disambiguator for physically duplicate
        # flows; ordinary PAP has one flow per src/dst/phase.  The tuple is
        # precomputed at submission (``_FlowState.sort_key``).
        return self._flows[flow_id].sort_key

    def _chunk_key(self, chunk: _Chunk) -> tuple[object, ...]:
        return (*chunk.flow_state.sort_key, chunk.chunk_index, chunk.hop_index)

    def _push(self, time_ps: int, event: _Event) -> None:
        key = (
            self._chunk_key(event.chunk)
            if event.chunk is not None
            else self._flow_key(event.flow_id)
        )
        heapq.heappush(
            self._events, (time_ps, _EVENT_PRIORITY[event.kind], key, event)
        )

    def submit_flow(self, flow: CausalFlow) -> None:
        if flow.flow_id in self._flows:
            raise ValueError(f"duplicate flow_id {flow.flow_id!r}")
        release_ps = round(flow.release_ns * _PS_PER_NS)
        if release_ps < self._now_ps:
            raise ValueError("flow release cannot precede the network clock")
        path = tuple(
            self.mesh.path(flow.src, flow.dst)
            if self._route_fn is None
            else self._route_fn(flow.src, flow.dst)
        )
        unknown = tuple(link for link in path if link not in self._id_by_link)
        if unknown:
            raise ValueError(
                "causal chunk network currently requires routes over physical "
                "adjacent mesh links; the supplied route function returned "
                f"{len(unknown)} synthetic or unknown resource(s)"
            )
        chunks = math.ceil(flow.payload_bytes / self.config.chunk_bytes)
        self._flows[flow.flow_id] = _FlowState(
            flow,
            path,
            chunks,
            path_ids=tuple(self._id_by_link[link] for link in path),
            sort_key=(
                _tile_key(flow.src),
                _tile_key(flow.dst),
                release_ps,
                flow.payload_bytes,
                *(flow.scheduler_key or ("legacy-flow-id",)),
                flow.flow_id,
            ),
            source_port_key=(0, *_tile_key(flow.src)),
        )
        self._outstanding.add(flow.flow_id)
        self._ledger.logical_flow_count += 1
        self._ledger.chunk_count += chunks
        self._ledger.payload_bytes += flow.payload_bytes
        self._push(release_ps, _Event("release", flow_id=flow.flow_id))
        self._needs_arbitration = True

    def _release_flow(self, flow_id: str, time_ps: int) -> list[CausalFlowCompletion]:
        state = self._flows[flow_id]
        flow = state.flow
        if not state.path:
            return [self._finish_flow(flow_id, time_ps)]
        queue: deque[_Chunk] = deque()
        remaining = flow.payload_bytes
        for index in range(state.chunks_remaining):
            payload = min(self.config.chunk_bytes, remaining)
            remaining -= payload
            wire = math.ceil(payload / self.config.flit_bytes) * self.config.flit_bytes
            chunk = _Chunk(flow_id, index, payload, wire, 0, time_ps, flow_state=state)
            queue.append(chunk)
            if index:
                # Non-head label, applied once at enqueue (see
                # ``_refresh_wait_states``): equals the historical sweep's
                # first labeling at the same timestamp.
                self._set_wait(chunk, "input_fifo")
        self._source_queues[flow.src][flow_id] = queue
        self._needs_arbitration = True
        return []

    def _finish_flow(self, flow_id: str, time_ps: int) -> CausalFlowCompletion:
        state = self._flows[flow_id]
        completion = CausalFlowCompletion(
            flow_id=flow_id,
            completion_ns=time_ps / _PS_PER_NS,
            metadata=state.flow.metadata,
        )
        self._outstanding.remove(flow_id)
        self._completion_ns_by_flow_id[flow_id] = completion.completion_ns
        self._completions.append(completion)
        return completion

    def _finish_chunk(
        self,
        chunk: _Chunk,
        time_ps: int,
    ) -> list[CausalFlowCompletion]:
        self._clear_wait(chunk)
        state = self._flows[chunk.flow_id]
        state.completed_chunks += 1
        if state.completed_chunks == state.chunks_remaining:
            return [self._finish_flow(chunk.flow_id, time_ps)]
        return []

    def _set_wait(self, chunk: _Chunk, kind: _WaitKind | None) -> None:
        if chunk.wait_kind == kind:
            return
        if chunk.wait_kind is not None:
            assert chunk.wait_since_ps is not None
            self._ledger.add_wait(
                chunk.wait_kind,
                self._now_ps - chunk.wait_since_ps,
            )
        chunk.wait_kind = kind
        chunk.wait_since_ps = self._now_ps if kind is not None else None

    def _clear_wait(self, chunk: _Chunk) -> None:
        self._set_wait(chunk, None)
        chunk.arbitration_lost_link_id = None

    def _router_latency_ps(self) -> int:
        return self._router_latency_ps_value

    @staticmethod
    def _rr_pick(
        candidates: list[_Chunk],
        key_fn: Callable[[_Chunk], tuple[object, ...]],
        last_key: tuple[object, ...] | None,
    ) -> _Chunk:
        ordered = sorted(candidates, key=key_fn)
        if last_key is None:
            return ordered[0]
        for candidate in ordered:
            if key_fn(candidate) > last_key:
                return candidate
        return ordered[0]

    def _input_rr_pick(
        self,
        output_id: int,
        candidates: list[_Chunk],
    ) -> _Chunk:
        contenders = self._input_arbitration_contenders(candidates)
        ports = [self._physical_input_port(chunk) for chunk in contenders]
        if len(set(ports)) != len(ports):
            raise RuntimeError(
                "output arbitration received more than one head from one physical input"
            )
        last = self._rr_last_input_by_output.get(output_id)
        chosen = self._rr_pick(contenders, self._physical_input_port, last)
        self._rr_last_input_by_output[output_id] = self._physical_input_port(chosen)
        return chosen

    def _input_arbitration_contenders(
        self,
        candidates: list[_Chunk],
    ) -> list[_Chunk]:
        """Apply the configured ready-time policy before physical-input RR."""

        if self.config.arbitration == "strict_input_port_rr":
            return candidates
        oldest = min(chunk.ready_ps for chunk in candidates)
        return [chunk for chunk in candidates if chunk.ready_ps == oldest]

    def _physical_input_port(self, chunk: _Chunk) -> tuple[int, ...]:
        if chunk.ingress_id is None:
            return chunk.flow_state.source_port_key
        return self._input_port_key_by_id[chunk.ingress_id]

    def _flow_rr_key(self, chunk: _Chunk) -> tuple[object, ...]:
        return chunk.flow_state.sort_key

    def _source_heads(self, source: TileId) -> list[_Chunk]:
        return [
            queue[0]
            for queue in self._source_queues.get(source, {}).values()
            if queue and queue[0].ready_ps <= self._now_ps
        ]

    def _selected_source_heads(self) -> dict[TileId, _Chunk]:
        selected: dict[TileId, _Chunk] = {}
        for source in sorted(tuple(self._source_queues), key=_tile_key):
            heads = self._source_heads(source)
            if not heads:
                continue
            if (
                self.config.injection_channels_per_endpoint is not None
                and source in self._busy_injection
            ):
                continue
            # The NIC scheduler is work-conserving across active flows: a
            # flow blocked before first-hop launch cannot prevent a different
            # destination flow from using the idle injection channel.
            heads = [
                chunk
                for chunk in heads
                if (next_id := self._next_link_id(chunk)) not in self._busy_links
                and self._has_credit(chunk, next_id)
                and self._ejection_available(chunk)
            ]
            if not heads:
                continue
            selected[source] = self._rr_pick(
                heads,
                self._flow_rr_key,
                self._rr_last_flow_by_source.get(source),
            )
        return selected

    def _next_link_id(self, chunk: _Chunk) -> int:
        return chunk.flow_state.path_ids[chunk.hop_index]

    def _input_queue_key(
        self,
        ingress_id: int,
        next_output_id: int,
    ) -> _InputQueueKey:
        """Return the configured router queue behind one physical input."""

        if self.config.input_queue_mode == "single_vc":
            return (ingress_id, None)
        return (ingress_id, next_output_id)

    def _current_input_queue_key(self, chunk: _Chunk) -> _InputQueueKey:
        if chunk.ingress_id is None:
            raise RuntimeError("source chunk has no routed input queue")
        return self._input_queue_key(chunk.ingress_id, self._next_link_id(chunk))

    def _downstream_input_queue_key(
        self,
        chunk: _Chunk,
        output_id: int,
    ) -> _InputQueueKey:
        if self._is_final_hop(chunk):
            raise RuntimeError("final hop has no downstream router input queue")
        next_output_id = chunk.flow_state.path_ids[chunk.hop_index + 1]
        return self._input_queue_key(output_id, next_output_id)

    def _is_final_hop(self, chunk: _Chunk) -> bool:
        return chunk.hop_index + 1 == len(chunk.flow_state.path_ids)

    def _has_credit(self, chunk: _Chunk, output_id: int) -> bool:
        if self._is_final_hop(chunk):
            return True
        pipeline_capacity = self._pipeline_capacity_by_id[output_id]
        if pipeline_capacity is not None:
            return (
                self._inflight_occupancy.get(output_id, 0) + chunk.wire_bytes
                <= pipeline_capacity
            )
        capacity = self.config.buffer_bytes_per_input_vc
        if capacity is None:
            return True
        queue_key = self._downstream_input_queue_key(chunk, output_id)
        return (
            self._buffer_occupancy.get(queue_key, 0) + chunk.wire_bytes <= capacity
        )

    def _ejection_available(self, chunk: _Chunk) -> bool:
        if self.config.ejection_channels_per_endpoint is None:
            return True
        return (
            not self._is_final_hop(chunk)
            or chunk.flow_state.flow.dst not in self._busy_ejection
        )

    def _input_heads(self) -> list[_Chunk]:
        return [
            queue[0]
            for queue_key, queue in self._input_queues.items()
            if queue
            and queue_key[0] not in self._busy_input_ports
            and queue[0].ready_ps <= self._now_ps
        ]

    def _candidates_by_output(
        self,
        selected_sources: Mapping[TileId, _Chunk],
    ) -> dict[int, list[_Chunk]]:
        candidates: dict[int, list[_Chunk]] = defaultdict(list)
        for chunk in self._input_heads():
            candidates[self._next_link_id(chunk)].append(chunk)
        for chunk in selected_sources.values():
            candidates[self._next_link_id(chunk)].append(chunk)
        return candidates

    def _remove_scheduled_chunk(self, chunk: _Chunk) -> _InputQueueKey | None:
        """Remove a source head or lock a routed FIFO head for service."""
        if chunk.ingress_id is None:
            source = chunk.flow_state.flow.src
            flows = self._source_queues[source]
            queue = flows[chunk.flow_id]
            if queue[0] is not chunk:
                raise RuntimeError("source scheduler attempted a non-head chunk")
            queue.popleft()
            if not queue:
                del flows[chunk.flow_id]
            if not flows:
                del self._source_queues[source]
            return None

        ingress_id = chunk.ingress_id
        queue_key = self._current_input_queue_key(chunk)
        queue = self._input_queues[queue_key]
        if queue[0] is not chunk:
            raise RuntimeError("router attempted to bypass an input-queue head")
        if ingress_id in self._busy_input_ports:
            raise RuntimeError("one physical input attempted to drive two outputs")
        self._busy_input_ports.add(ingress_id)
        # Keep the head in place until service completes.  Its occupied credit
        # and its input port are both released atomically at link_done.
        return queue_key

    def _start_link(self, output_id: int, chunk: _Chunk) -> None:
        previous_input_queue_key = self._remove_scheduled_chunk(chunk)
        self._clear_wait(chunk)
        self._busy_links.add(output_id)
        state = chunk.flow_state
        if chunk.hop_index == 0:
            source = state.flow.src
            self._rr_last_flow_by_source[source] = self._flow_rr_key(chunk)
            if self.config.injection_channels_per_endpoint is not None:
                if source in self._busy_injection:
                    raise RuntimeError("single injection channel was double allocated")
                self._busy_injection.add(source)

        acquired_ejection = False
        if self._is_final_hop(chunk) and self.config.ejection_channels_per_endpoint is not None:
            dst = state.flow.dst
            if dst in self._busy_ejection:
                raise RuntimeError("single ejection channel was double allocated")
            self._busy_ejection.add(dst)
            self._rr_last_input_by_ejection[dst] = self._physical_input_port(chunk)
            acquired_ejection = True

        # Historical mode reserves downstream FIFO credit at launch.  Explicit
        # pipelined-latency mode instead reserves a separate in-flight slot;
        # the exact router FIFO is acquired only when the chunk arrives.
        # A final hop writes into the provisioned endpoint sink (or an explicit
        # shared-channel control), so it creates neither resource.
        if not self._is_final_hop(chunk) and self.config.buffer_bytes_per_input_vc is not None:
            if self._pipelined_hop_latency_ps_value is None:
                queue_key = self._downstream_input_queue_key(chunk, output_id)
                self._buffer_occupancy[queue_key] += chunk.wire_bytes
            else:
                self._inflight_occupancy[output_id] += chunk.wire_bytes

        service_ps = max(
            1,
            math.ceil(chunk.wire_bytes / self._bw_by_id[output_id] * _PS_PER_NS),
        )
        finish_ps = self._now_ps + service_ps
        self._push(
            finish_ps,
            _Event(
                "link_done",
                chunk=chunk,
                link_id=output_id,
                previous_input_queue_key=previous_input_queue_key,
                acquired_ejection=acquired_ejection,
            ),
        )
        self._ledger.link_service_count += 1
        self._ledger.bytes_traversed += chunk.payload_bytes
        self._ledger.wire_bytes += chunk.wire_bytes
        if self.config.record_link_service_events:
            self._link_service_events.append(
                LinkServiceEvent(
                    flow_id=chunk.flow_id,
                    chunk_index=chunk.chunk_index,
                    hop_index=chunk.hop_index,
                    link=self._link_by_id[output_id],
                    start_ns=self.now_ns,
                    finish_ns=finish_ps / _PS_PER_NS,
                    payload_bytes=chunk.payload_bytes,
                    wire_bytes=chunk.wire_bytes,
                )
            )

    def _mark_output_losers(
        self,
        output_id: int,
        eligible: list[_Chunk],
        chosen: _Chunk,
    ) -> None:
        for loser in eligible:
            if loser is chosen:
                continue
            loser.arbitration_lost_link_id = output_id
            loser.arbitration_lost_epoch = self._arb_epoch[output_id]
            self._set_wait(loser, "output_arb")

    def _single_ejection_winners(
        self,
        candidates_by_output: Mapping[int, list[_Chunk]],
    ) -> set[int] | None:
        """Choose one physical input per destination without link-order bias."""
        if self.config.ejection_channels_per_endpoint is None:
            return None

        candidates_by_destination: dict[TileId, list[_Chunk]] = defaultdict(list)
        for output_id, candidates in candidates_by_output.items():
            if output_id in self._busy_links:
                continue
            for chunk in candidates:
                if not self._is_final_hop(chunk) or not self._has_credit(chunk, output_id):
                    continue
                destination = chunk.flow_state.flow.dst
                if destination not in self._busy_ejection:
                    candidates_by_destination[destination].append(chunk)

        winners: set[int] = set()
        for destination, candidates in candidates_by_destination.items():
            if self.config.arbitration == "strict_input_port_rr":
                contenders = candidates
            else:
                oldest = min(chunk.ready_ps for chunk in candidates)
                contenders = [
                    chunk for chunk in candidates if chunk.ready_ps == oldest
                ]
            chosen = self._rr_pick(
                contenders,
                self._physical_input_port,
                self._rr_last_input_by_ejection.get(destination),
            )
            winners.add(id(chosen))
        return winners

    def _schedule_single_vc_links_once(self) -> tuple[bool, dict[TileId, _Chunk]]:
        selected_sources = self._selected_source_heads()
        candidates_by_output = self._candidates_by_output(selected_sources)
        ejection_winners = self._single_ejection_winners(candidates_by_output)
        progressed = False
        # Ids are assigned in ``_link_key`` order, so the plain integer sort
        # reproduces the historical ``sorted(..., key=_link_key)`` order.
        for output_id in sorted(candidates_by_output):
            if output_id in self._busy_links:
                continue
            candidates = candidates_by_output[output_id]
            eligible = [
                chunk
                for chunk in candidates
                if self._has_credit(chunk, output_id)
                and self._ejection_available(chunk)
                and (
                    ejection_winners is None
                    or not self._is_final_hop(chunk)
                    or id(chunk) in ejection_winners
                )
            ]
            if not eligible:
                continue
            chosen = self._input_rr_pick(output_id, eligible)
            self._mark_output_losers(output_id, eligible, chosen)
            self._start_link(output_id, chosen)
            progressed = True
        return progressed, selected_sources

    @staticmethod
    def _rr_output_pick(outputs: list[int], last_output: int | None) -> int:
        ordered = sorted(outputs)
        if last_output is None:
            return ordered[0]
        for output_id in ordered:
            if output_id > last_output:
                return output_id
        return ordered[0]

    def _schedule_per_output_voq_links_once(
        self,
    ) -> tuple[bool, dict[TileId, _Chunk]]:
        """Run one work-conserving output-grant/input-accept matching round."""

        selected_sources = self._selected_source_heads()
        candidates_by_output = self._candidates_by_output(selected_sources)
        ejection_winners = self._single_ejection_winners(candidates_by_output)

        grants: dict[int, _Chunk] = {}
        eligible_by_output: dict[int, list[_Chunk]] = {}
        for output_id in sorted(candidates_by_output):
            if output_id in self._busy_links:
                continue
            eligible = [
                chunk
                for chunk in candidates_by_output[output_id]
                if (chunk.ingress_id is None or chunk.ingress_id not in self._busy_input_ports)
                and self._has_credit(chunk, output_id)
                and self._ejection_available(chunk)
                and (
                    ejection_winners is None
                    or not self._is_final_hop(chunk)
                    or id(chunk) in ejection_winners
                )
            ]
            if not eligible:
                continue
            eligible_by_output[output_id] = eligible
            contenders = self._input_arbitration_contenders(eligible)
            grants[output_id] = self._rr_pick(
                contenders,
                self._physical_input_port,
                self._rr_last_input_by_output.get(output_id),
            )

        accepted_outputs: set[int] = {
            output_id
            for output_id, chunk in grants.items()
            if chunk.ingress_id is None
        }
        grants_by_input: dict[int, list[int]] = defaultdict(list)
        for output_id, chunk in grants.items():
            if chunk.ingress_id is not None:
                grants_by_input[chunk.ingress_id].append(output_id)
        for ingress_id in sorted(grants_by_input):
            accepted_outputs.add(
                self._rr_output_pick(
                    grants_by_input[ingress_id],
                    self._rr_last_output_by_input.get(ingress_id),
                )
            )

        for output_id in sorted(accepted_outputs):
            chosen = grants[output_id]
            self._rr_last_input_by_output[output_id] = self._physical_input_port(chosen)
            if chosen.ingress_id is not None:
                self._rr_last_output_by_input[chosen.ingress_id] = output_id
            self._mark_output_losers(
                output_id,
                eligible_by_output[output_id],
                chosen,
            )
            self._start_link(output_id, chosen)

        return bool(accepted_outputs), selected_sources

    def _schedule_links_once(self) -> tuple[bool, dict[TileId, _Chunk]]:
        if self.config.input_queue_mode == "single_vc":
            return self._schedule_single_vc_links_once()
        return self._schedule_per_output_voq_links_once()

    def _wait_reason(
        self,
        chunk: _Chunk,
        selected_sources: Mapping[TileId, _Chunk],
        *,
        is_fifo_head: bool,
    ) -> _WaitKind | None:
        if chunk.ready_ps > self._now_ps:
            return None
        if not is_fifo_head:
            return "input_fifo"
        output_id = self._next_link_id(chunk)
        if (
            chunk.arbitration_lost_link_id == output_id
            and chunk.arbitration_lost_epoch == self._arb_epoch[output_id]
            and output_id in self._busy_links
        ):
            return "output_arb"
        if output_id in self._busy_links:
            return "link_busy"
        if not self._has_credit(chunk, output_id):
            return "credit"
        if not self._ejection_available(chunk):
            return "ejection"
        if chunk.ingress_id is None:
            source = chunk.flow_state.flow.src
            if (
                source in self._busy_injection
                or selected_sources.get(source) is not chunk
            ):
                return "injection"
        return None

    def _refresh_wait_states(
        self, selected_sources: Mapping[TileId, _Chunk],
    ) -> None:
        # Only queue heads can change label between arbitration points: every
        # queued chunk is ready (source chunks at release, routed chunks at
        # arrival), so a non-head chunk's ``_wait_reason`` is the constant
        # ``"input_fifo"``.  That label is applied ONCE at enqueue time
        # (``_release_flow`` / the arrival handler), which makes the historical
        # full-queue sweep a no-op for every non-head chunk.  Head relabeling
        # below is byte-identical to the historical sweep, including the
        # in-service routed head (port busy -> ``is_fifo_head=False`` ->
        # ``"input_fifo"``).  ``selected_sources`` is the final no-progress
        # ``_schedule_links_once`` scan's result: that pass mutates nothing,
        # so the value equals a fresh ``_selected_source_heads()`` here.
        for flow_queues in self._source_queues.values():
            for queue in flow_queues.values():
                head = queue[0]
                self._set_wait(
                    head,
                    self._wait_reason(head, selected_sources, is_fifo_head=True),
                )
        for queue_key, queue in self._input_queues.items():
            head = queue[0]
            self._set_wait(
                head,
                self._wait_reason(
                    head,
                    selected_sources,
                    is_fifo_head=queue_key[0] not in self._busy_input_ports,
                ),
            )

    def _arbitrate_fixed_point(self) -> bool:
        any_progress = False
        # A start only makes a resource busier, but V0A has unbounded source
        # injection and can start multiple independent outputs at one time.
        while True:
            progressed, selected_sources = self._schedule_links_once()
            if not progressed:
                break
            any_progress = True
        self._refresh_wait_states(selected_sources)
        self._needs_arbitration = False
        return any_progress

    def _handle_link_done(
        self,
        event: _Event,
        time_ps: int,
    ) -> list[CausalFlowCompletion]:
        assert event.chunk is not None and event.link_id is not None
        chunk = event.chunk
        output_id = event.link_id
        self._busy_links.remove(output_id)
        # A fresh service epoch begins on this output.  Previous losers may
        # compete again and will be re-marked only if they lose again.  The
        # epoch bump invalidates every outstanding loser mark for this output
        # in O(1) (equivalent to the historical full-queue clearing sweep).
        self._arb_epoch[output_id] += 1

        state = chunk.flow_state
        if chunk.hop_index == 0 and self.config.injection_channels_per_endpoint is not None:
            self._busy_injection.remove(state.flow.src)
        if event.acquired_ejection:
            self._busy_ejection.remove(state.flow.dst)

        if event.previous_input_queue_key is not None:
            queue_key = event.previous_input_queue_key
            ingress_id = queue_key[0]
            queue = self._input_queues[queue_key]
            if not queue or queue[0] is not chunk:
                raise RuntimeError("input-queue head changed during link service")
            queue.popleft()
            self._busy_input_ports.remove(ingress_id)
            self._buffer_occupancy[queue_key] -= chunk.wire_bytes
            if self._buffer_occupancy[queue_key] == 0:
                del self._buffer_occupancy[queue_key]
            if not queue:
                del self._input_queues[queue_key]
            if self._pipelined_hop_latency_ps_value is not None:
                self._promote_arrivals(queue_key, time_ps)

        self._needs_arbitration = True
        if self._is_final_hop(chunk):
            hop_latency_ps = self._pipelined_hop_latency_ps_value
            if hop_latency_ps is None or hop_latency_ps == 0:
                return self._finish_chunk(chunk, time_ps)
            chunk.ready_ps = time_ps + hop_latency_ps
            self._push(chunk.ready_ps, _Event("final_arrival", chunk=chunk))
            return []

        chunk.hop_index += 1
        chunk.ingress_id = output_id
        hop_latency_ps = self._pipelined_hop_latency_ps_value
        chunk.ready_ps = time_ps + (
            self._router_latency_ps_value
            if hop_latency_ps is None
            else hop_latency_ps
        )
        self._push(chunk.ready_ps, _Event("arrival", chunk=chunk, link_id=output_id))
        return []

    def _promote_arrivals(
        self,
        queue_key: _InputQueueKey,
        time_ps: int,
    ) -> None:
        """Move propagated chunks into the finite router FIFO in FIFO order."""

        capacity = self.config.buffer_bytes_per_input_vc
        if capacity is None:
            return
        waiting = self._arrival_wait_queues.get(queue_key)
        if not waiting:
            return
        ingress_id = queue_key[0]
        queue = self._input_queues[queue_key]
        while waiting and (
            self._buffer_occupancy.get(queue_key, 0) + waiting[0].wire_bytes
            <= capacity
        ):
            chunk = waiting.popleft()
            self._inflight_occupancy[ingress_id] -= chunk.wire_bytes
            if self._inflight_occupancy[ingress_id] == 0:
                del self._inflight_occupancy[ingress_id]
            self._buffer_occupancy[queue_key] += chunk.wire_bytes
            chunk.ready_ps = time_ps
            chunk.ingress_id = ingress_id
            queue.append(chunk)
            self._clear_wait(chunk)
            if len(queue) > 1:
                self._set_wait(chunk, "input_fifo")
            self._needs_arbitration = True
        if not waiting:
            del self._arrival_wait_queues[queue_key]

    def _process_time(self, time_ps: int) -> list[CausalFlowCompletion]:
        self._now_ps = time_ps
        completions: list[CausalFlowCompletion] = []
        # Drain every causal fact at this timestamp before arbitration.  A
        # zero-cycle router may enqueue another same-time arrival while this
        # loop is running.
        while self._events and self._events[0][0] == time_ps:
            # Heap pops are nondecreasing on the full (time, priority, key)
            # tuple, so this same-timestamp batch already emerges in the
            # historical processing order — no re-sort is needed.
            same_time: list[_Event] = []
            while self._events and self._events[0][0] == time_ps:
                _time, _priority, _key, event = heapq.heappop(self._events)
                same_time.append(event)
            for event in same_time:
                if event.kind == "release":
                    completions.extend(self._release_flow(event.flow_id, time_ps))
                elif event.kind == "arrival":
                    assert event.chunk is not None and event.link_id is not None
                    if (
                        self._pipelined_hop_latency_ps_value is None
                        or self.config.buffer_bytes_per_input_vc is None
                    ):
                        event.chunk.ready_ps = time_ps
                        event.chunk.ingress_id = event.link_id
                        queue_key = self._current_input_queue_key(event.chunk)
                        queue = self._input_queues[queue_key]
                        queue.append(event.chunk)
                        if len(queue) > 1:
                            # Non-head label, applied once at enqueue (see
                            # ``_refresh_wait_states``).  Routed chunks arrive
                            # already labeled ``"input_fifo"`` (set while in
                            # service at the previous port), so this is a no-op
                            # continuation exactly like the historical sweep.
                            self._set_wait(event.chunk, "input_fifo")
                        self._needs_arbitration = True
                    else:
                        event.chunk.ingress_id = event.link_id
                        queue_key = self._current_input_queue_key(event.chunk)
                        self._arrival_wait_queues[queue_key].append(event.chunk)
                        self._set_wait(event.chunk, "credit")
                        self._promote_arrivals(queue_key, time_ps)
                elif event.kind == "final_arrival":
                    assert event.chunk is not None
                    completions.extend(self._finish_chunk(event.chunk, time_ps))
                elif event.kind == "link_done":
                    completions.extend(self._handle_link_done(event, time_ps))
        return completions

    def _deadlock_detail(self) -> str:
        pending_sources = sum(
            len(queue)
            for flows in self._source_queues.values()
            for queue in flows.values()
        )
        pending_inputs = sum(len(queue) for queue in self._input_queues.values())
        pending_arrivals = sum(
            len(queue) for queue in self._arrival_wait_queues.values()
        )
        return (
            "causal network made no progress: "
            f"outstanding_flows={len(self._outstanding)}, "
            f"source_chunks={pending_sources}, input_chunks={pending_inputs}, "
            f"arrival_chunks={pending_arrivals}, "
            f"busy_links={len(self._busy_links)}, "
            f"occupied_buffers={len(self._buffer_occupancy)}, "
            f"occupied_pipelines={len(self._inflight_occupancy)}"
        )

    def run_until_next_flow_completion(self) -> tuple[CausalFlowCompletion, ...]:
        while True:
            # Callback-submitted flows at the just-returned timestamp must be
            # materialized before the freed resources arbitrate again.
            if self._events and self._events[0][0] == self._now_ps:
                completions = self._process_time(self._now_ps)
                if completions:
                    return tuple(
                        sorted(completions, key=lambda item: self._flow_key(item.flow_id))
                    )
                continue
            if self._needs_arbitration:
                self._arbitrate_fixed_point()
            if not self._events:
                if self._outstanding:
                    raise RuntimeError(self._deadlock_detail())
                return ()
            next_time = self._events[0][0]
            if next_time < self._now_ps:
                raise RuntimeError("causal event heap moved backwards")
            completions = self._process_time(next_time)
            if completions:
                return tuple(
                    sorted(completions, key=lambda item: self._flow_key(item.flow_id))
                )

    def run_until_idle(self) -> CausalChunkResult:
        while not self.is_idle:
            self.run_until_next_flow_completion()
        # Close no wait interval here: an idle network cannot retain a pending
        # chunk; any such state would have triggered the no-progress error.
        return CausalChunkResult(
            completion_ns_by_flow_id=self.completion_ns_by_flow_id,
            completions=self.completions,
            ledger=self.ledger,
            link_service_events=self.link_service_events,
            serialization_overlay_applied=self.serialization_overlay_applied,
            link_service_events_recorded=self.config.record_link_service_events,
        )


__all__ = [
    "DEFAULT_ENDPOINT_HBM_READ_BW_GBPS",
    "DEFAULT_ENDPOINT_HBM_WRITE_BW_GBPS",
    "CausalChunkConfig",
    "CausalChunkNetwork",
    "CausalChunkResult",
    "CausalFlow",
    "CausalFlowCompletion",
    "CausalNetworkLedger",
    "LinkServiceEvent",
]
