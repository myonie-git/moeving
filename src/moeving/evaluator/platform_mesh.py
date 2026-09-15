"""Wafer-scale mesh binding: the M1 kernel's objective on a 2-D XY mesh.

The mesh is a grid of one-tile dies joined by 160 B/ns directed links with a
30 ns hop latency; a rank is one tile, ranks are ordered by the reference
endpoint map of the wafer (``profiles/mesh/*.json``).  Dispatch and Combine
are priced by the port-aware whole-path fluid model (``port_equal_share``):
every hop of a flow's XY route is a resource, and the previous directed link
is the physical input that arbitrates the next one.  ``fixed_iterations=3``
prices with the three-round grouped fast solver (K3), ``None`` with the exact
event calendar.  On the mesh K3 is within 0.4 % of the exact solver, so the
optimizer accepts on K3 directly (``M1K3m`` in the research notes).

The expert-compute model is the fused wave profile of the A100 card, which is
also the core the calibrated wafer-scale simulator uses.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from moeving.evaluator.comm.port_fluid import PortResourceUse
from moeving.evaluator.comm.port_resource_graph import ResourceGraphPortFluidA2ACompletion
from moeving.evaluator.compute.fused_wave import wave_profile_sha256
from moeving.evaluator.compute.rank_service import Vllm018FusedRankService
from moeving.evaluator.mesh import (
    BalancedXYRouting,
    Mesh2D,
    TileId,
    TopologyConfig,
    YXRouting,
    bind_routing,
)
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.platform_pcie import (
    PcieEstimator,
    PcieProfile,
    ServiceRankCore,
    _check_row_bytes,
)

PROFILE_ROOT = Path(__file__).with_name("profiles")
MESH_PROFILE_DIR = PROFILE_ROOT / "mesh"
DEFAULT_MESH_CORE_PROFILE = MESH_PROFILE_DIR / "wafer_core_a100_2310.json"

LINK_BYTES_PER_NS = 160.0
STARTUP_NS = 100.0
HOP_NS = 30.0
FLIT_BYTES = 64
MESH_SHAPES = {8: (2, 4), 16: (4, 4)}
ENDPOINT_MAPS = {
    (2, 4): MESH_PROFILE_DIR / "pap_2x4_8rank_reference_endpoint_map.json",
    (4, 4): MESH_PROFILE_DIR / "pap_4x4_16rank_reference_endpoint_map.json",
}


def build_mesh(rows: int, cols: int, *, routing: str = "xy_gateway") -> Mesh2D:
    """One-tile-per-die mesh with the calibrated wafer link parameters."""

    return Mesh2D(
        TopologyConfig(
            rows=rows,
            cols=cols,
            die_rows=rows,
            die_cols=cols,
            intra_die_bw_gbps=LINK_BYTES_PER_NS,
            inter_die_bw_gbps=LINK_BYTES_PER_NS,
            router_latency_cycles=int(HOP_NS),
            ns_per_cycle=1.0,
            serialization_ns_per_byte=0.0,
            buffer_bytes_per_port=16 * 1024,
            flit_bytes=FLIT_BYTES,
            routing=routing,
        )
    )


def reference_endpoints(mesh: Mesh2D) -> tuple[TileId, ...]:
    """Rank -> tile, in the wafer's reference chiplet order."""

    path = ENDPOINT_MAPS[(mesh.rows, mesh.cols)]
    payload = json.loads(path.read_text(encoding="utf-8"))
    endpoints = tuple(mesh.tile_at(int(row), int(col)) for _die, row, col in payload["tiles"])
    if len(endpoints) != mesh.num_tiles() or len(set(endpoints)) != len(endpoints):
        raise ValueError(f"invalid reference endpoint map: {path}")
    return endpoints


def route_function(mesh: Mesh2D, route: str):
    if route in ("xy", "xy_gateway"):
        return None
    if route == "yx":
        return bind_routing(mesh, YXRouting())
    if route == "balanced_xy_yx":
        return bind_routing(mesh, BalancedXYRouting())
    raise ValueError(f"unsupported mesh route {route!r}")


def link_paths(route: str, world: int):
    """``(paths[s][d], capacity[link], latency_ns[s][d])`` over directed links."""

    shape = MESH_SHAPES.get(world)
    if shape is None:
        raise ValueError(f"mesh supports {sorted(MESH_SHAPES)} ranks, got {world}")
    mesh = build_mesh(*shape)
    endpoints = reference_endpoints(mesh)
    route_fn = route_function(mesh, route)
    paths, latency, capacity = [], [], {}
    for source in endpoints:
        path_row, latency_row = [], []
        for destination in endpoints:
            if source == destination:
                path = ()
            else:
                path = tuple(mesh.path(source, destination) if route_fn is None else route_fn(source, destination))
                for link in path:
                    capacity[link] = float(link.bw_gbps)
            path_row.append(path)
            latency_row.append(float(len(path)) * HOP_NS)
        paths.append(tuple(path_row))
        latency.append(tuple(latency_row))
    return tuple(paths), capacity, tuple(latency)


def mesh_port_graph(route: str = "xy", world: int = 16):
    """Port-aware resource graph: links plus the input crossbars that feed them."""

    paths, capacity, latency = link_paths(route, world)
    path_uses = []
    port_capacity = dict(capacity)
    for src, row in enumerate(paths):
        use_row = []
        for path in row:
            uses = []
            for hop, link in enumerate(path):
                # The source NIC is one physical input to its first output; a
                # routed hop is arbitrated by the previous directed link.
                input_group = ("source_input", src) if hop == 0 else ("physical_input", path[hop - 1])
                uses.append(PortResourceUse(link, input_group))
                if hop > 0:
                    input_resource = ("input_crossbar", path[hop - 1])
                    port_capacity[input_resource] = float(path[hop - 1].bw_gbps)
                    uses.append(PortResourceUse(input_resource, ("requested_output", link)))
            use_row.append(tuple(uses))
        path_uses.append(tuple(use_row))
    return tuple(path_uses), port_capacity, latency


def mesh_graph_fingerprint(paths, capacity, latency) -> str:
    return hashlib.sha256(repr((paths, sorted(capacity.items(), key=repr), latency)).encode()).hexdigest()


def build_mesh_wpf(*, fixed_iterations: int | None, route: str = "xy", world: int = 16) -> ResourceGraphPortFluidA2ACompletion:
    paths, capacity, latency = mesh_port_graph(route, world)
    return ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=paths,
        capacity_bytes_per_ns=capacity,
        active_startup_ns=STARTUP_NS,
        path_latency_ns_sd=latency,
        receiver_gate_eta=0.0,
        policy="port_equal_share",
        fixed_iterations=fixed_iterations,
        platform_name="mesh",
    )


@dataclass(frozen=True)
class MeshBindingSpec:
    """Everything that identifies one wafer-scale binding (goes into provenance)."""

    card: str = "a100"
    shape: str = "qwen235b"
    core_profile: str | None = None  # None -> packaged wafer core profile
    route: str = "xy"
    solver: str = "k3"  # "k3" | "exact"
    fixed_iterations: int = 3
    screen_with_k3: bool = True
    dtype: str = "bf16"
    world: int = 16  # 16 = 4x4 (default), 8 = 2x4
    node_by_rank: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.solver not in ("k3", "exact"):
            raise ValueError("solver must be k3 or exact")
        if self.world not in MESH_SHAPES:
            raise ValueError(f"world must be one of {sorted(MESH_SHAPES)}")
        if not self.node_by_rank:
            object.__setattr__(self, "node_by_rank", tuple(range(self.world)))
        if len(self.node_by_rank) != self.world:
            raise ValueError("node_by_rank must have one entry per rank")

    @property
    def mesh_shape(self) -> tuple[int, int]:
        return MESH_SHAPES[self.world]

    @property
    def core_profile_path(self) -> Path:
        return (DEFAULT_MESH_CORE_PROFILE if self.core_profile is None else Path(self.core_profile)).resolve()


def _k3_twin(reference: ResourceGraphPortFluidA2ACompletion):
    """Compiled three-round solver when numba is available, else the Python one."""

    try:
        from moeving.evaluator.comm.numba_k3 import NumbaGroupedK3A2ACompletion
    except ImportError:  # numba not installed
        return reference
    return NumbaGroupedK3A2ACompletion(reference)


def build_mesh_profile(spec: MeshBindingSpec, model: MoEModelSpec) -> PcieProfile:
    """Bind the wafer-scale evaluator stack for one model shape."""

    _check_row_bytes(model)
    service = Vllm018FusedRankService(card=spec.card, shape=spec.shape, dtype=spec.dtype, profile=str(spec.core_profile_path))
    k3_ref = build_mesh_wpf(fixed_iterations=spec.fixed_iterations, route=spec.route, world=spec.world)
    exact_ref = build_mesh_wpf(fixed_iterations=None, route=spec.route, world=spec.world)
    k3_fast = _k3_twin(k3_ref)
    if spec.solver == "k3":
        dispatch = combine = k3_fast
        screen = None
    else:
        dispatch = combine = exact_ref
        screen = (k3_fast, k3_fast) if spec.screen_with_k3 else None
    rows, cols = spec.mesh_shape
    estimator = PcieEstimator(
        platform_id=f"mesh{rows}x{cols}_{spec.route}_portaware",
        profile_id=f"mesh-{spec.route}-{spec.solver}-settled-fused018-wave",
        dispatch=dispatch,
        combine=combine,
        core=ServiceRankCore(service),
        reference_models={"k3": k3_ref, "exact": exact_ref},
        screen_phase_models=screen,
        witness_model=k3_fast,
    )
    paths, capacity, latency = mesh_port_graph(spec.route, spec.world)
    provenance = {
        "binding": "mesh_portaware_wpf_v1",
        "world": spec.world,
        "mesh": f"{rows}x{cols}",
        "spec": {**spec.__dict__, "node_by_rank": list(spec.node_by_rank)},
        "core_profile": {
            "path": str(spec.core_profile_path),
            "sha256": wave_profile_sha256(spec.core_profile_path),
            "card": service.card,
            "shape": service.shape,
        },
        "graph": {
            "route": spec.route,
            "resources": len(capacity),
            "capacity_values": sorted({float(v) for v in capacity.values()}),
            "startup_ns": STARTUP_NS,
            "hop_ns": HOP_NS,
            "latency_ns_max": float(np.max(np.asarray(latency))),
            "fingerprint": mesh_graph_fingerprint(paths, capacity, latency),
        },
        "phase_models": {
            "bound": getattr(dispatch, "name", type(dispatch).__name__),
            "screen": None if screen is None else screen[0].name,
            "reference_k3": k3_ref.name,
            "reference_exact": exact_ref.name,
        },
    }
    return PcieProfile(
        scorer_id=f"MESH-PORTAWARE-WPF-{spec.solver.upper()}-FUSED018-WAVE",
        spec=spec,
        estimator=estimator,
        provenance=provenance,
    )


def rank_link_rates(paths, capacity) -> tuple[float, float]:
    """Optimistic per-rank tx/rx rates: distinct first/last-hop links x link rate."""

    first: dict[int, set] = {}
    last: dict[int, set] = {}
    for src, row in enumerate(paths):
        for dst, path in enumerate(row):
            if src == dst or not path:
                continue
            links = [use.resource for use in path if not isinstance(use.resource, tuple)]
            first.setdefault(src, set()).add(links[0])
            last.setdefault(dst, set()).add(links[-1])
    rate = max(float(v) for v in capacity.values())
    return max(len(v) for v in first.values()) * rate, max(len(v) for v in last.values()) * rate


__all__ = [
    "DEFAULT_MESH_CORE_PROFILE",
    "HOP_NS",
    "LINK_BYTES_PER_NS",
    "MESH_SHAPES",
    "STARTUP_NS",
    "MeshBindingSpec",
    "build_mesh",
    "build_mesh_profile",
    "build_mesh_wpf",
    "link_paths",
    "mesh_graph_fingerprint",
    "mesh_port_graph",
    "rank_link_rates",
    "reference_endpoints",
    "route_function",
]
