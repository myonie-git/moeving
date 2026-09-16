"""Declarative resource-graph platforms (kind ``resource_graph_wpf``).

The whole-path fluid solvers only need a resource graph: which resources every
source/destination pair crosses, in which physical-input group each resource
is arbitrated, the capacity of each resource, and the per-pair path latency.
The packaged PCIe and mesh bindings build that graph in code; this module
reads it from JSON (``moeving-resource-graph-v1``) so that a new topology is a
data file, not a code branch.  ``graph_spec_from_model`` serialises any built
graph into the same format, which is how the built-in bindings are exported
and how the parity tests pin the JSON path to the code path.

Schema::

    {
      "schema": "moeving-resource-graph-v1",
      "name": "my_box",
      "world": 8,
      "policy": "port_equal_share",
      "startup_ns": 0.0,
      "resources": {"gpu_tx/0": {"class": "gpu_tx", "capacity_bytes_per_ns": 25.0,
                                 "ports": [{"kind": "tx", "rank": 0}]}, ...},
      "paths": [[[{"resource": "gpu_tx/0", "group": "source_input/0"}, ...], ...], ...],
      "latency_ns": [[0.0, 30.0, ...], ...],          # optional (default 0)
      "node_by_rank": [0, 0, 0, 0, 1, 1, 1, 1],       # optional metadata
      "classes": {"gpu_tx": {"capacity_bytes_per_ns": 25.0}}   # optional defaults
    }

A resource whose ``capacity_bytes_per_ns`` is ``null`` inherits its class
default; a class without a default is *unknown* and must be fitted by the
calibration package before the graph can be bound.  ``ports`` marks the
resources that are a rank's own transmit/receive ports (a mesh link is the tx
port of the rank on its source tile and the rx port of the rank on its
destination tile); the optimizer's floor uses them as per-rank rate bounds.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # numba is optional (``pip install "moeving[fast]"``); the reference model is the fallback
    from moeving.evaluator.comm.numba_k3 import NumbaGroupedK3A2ACompletion

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - exercised by the base-install smoke
    NumbaGroupedK3A2ACompletion = None  # type: ignore[assignment]
    HAS_NUMBA = False
from moeving.evaluator.comm.port_fluid import PortResourceUse
from moeving.evaluator.comm.port_resource_graph import ResourceGraphPortFluidA2ACompletion
from moeving.evaluator.compute.fused_wave import card_profile_path, wave_profile_sha256
from moeving.evaluator.compute.rank_service import Vllm018FusedRankService
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.platform_pcie import (
    PcieEstimator,
    PcieProfile,
    ServiceRankCore,
    _check_row_bytes,
)

GRAPH_SCHEMA = "moeving-resource-graph-v1"


# ----------------------------------------------------------------- key naming
def _key_id(key: object) -> str:
    """Stable string id of a resource key or share group of a built graph."""

    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "/".join(_key_id(part) for part in key)
    return repr(key)


def _key_class(key: object) -> str:
    if isinstance(key, tuple) and key:
        return str(key[0])
    if isinstance(key, str):
        return key.split("/", 1)[0]
    return type(key).__name__.lower()


def graph_spec_from_model(
    model: ResourceGraphPortFluidA2ACompletion,
    *,
    name: str = "exported",
    node_by_rank: Sequence[int] | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Serialise a built resource graph (any binding) into the JSON schema."""

    world = len(model.path_uses_sd)
    resources: dict[str, dict[str, Any]] = {}
    for key, capacity in model.capacity_bytes_per_ns.items():
        resources[_key_id(key)] = {"class": _key_class(key), "capacity_bytes_per_ns": float(capacity)}
    # Ports: the first resource of a path is its source's tx port; the last
    # resource of the same class is the destination's rx port (arbitration
    # resources listed after the last link are not ports).
    port_class = {_key_class(row[dst][0].resource) for src, row in enumerate(model.path_uses_sd) for dst in range(world) if src != dst and row[dst]}
    first_class = next(iter(port_class)) if len(port_class) == 1 else None
    ports: dict[str, list[dict[str, Any]]] = {}
    for src, row in enumerate(model.path_uses_sd):
        for dst, path in enumerate(row):
            if src == dst or not path:
                continue
            tx = {"kind": "tx", "rank": src}
            if tx not in ports.setdefault(_key_id(path[0].resource), []):
                ports[_key_id(path[0].resource)].append(tx)
            candidates = [use for use in path if first_class is None or _key_class(use.resource) == first_class] or list(path)
            rx = {"kind": "rx", "rank": dst}
            if rx not in ports.setdefault(_key_id(candidates[-1].resource), []):
                ports[_key_id(candidates[-1].resource)].append(rx)
    for rid, entries in ports.items():
        resources[rid]["ports"] = sorted(entries, key=lambda e: (e["kind"], e["rank"]))
    paths = []
    for row in model.path_uses_sd:
        out_row = []
        for path in row:
            out_row.append([{"resource": _key_id(use.resource), "group": _key_id(use.share_group)} for use in path])
        paths.append(out_row)
    spec: dict[str, Any] = {
        "schema": GRAPH_SCHEMA,
        "name": name,
        "world": world,
        "policy": model.policy,
        "startup_ns": float(model.active_startup_ns),
        "resources": dict(sorted(resources.items())),
        "paths": paths,
    }
    if description:
        spec["description"] = description
    if model.path_latency_ns_sd is not None:
        spec["latency_ns"] = [[float(v) for v in row] for row in model.path_latency_ns_sd]
    if node_by_rank is not None:
        spec["node_by_rank"] = [int(v) for v in node_by_rank]
    return spec


# --------------------------------------------------------------- validation
def resolve_capacities(spec: Mapping[str, Any]) -> tuple[dict[str, float], list[str]]:
    """``(capacity by resource id, unknown classes)`` after applying class defaults."""

    classes = spec.get("classes", {}) or {}
    capacity: dict[str, float] = {}
    unknown: set[str] = set()
    for rid, res in spec["resources"].items():
        value = res.get("capacity_bytes_per_ns")
        if value is None:
            value = (classes.get(res.get("class", ""), {}) or {}).get("capacity_bytes_per_ns")
        if value is None:
            unknown.add(str(res.get("class", rid)))
            continue
        capacity[str(rid)] = float(value)
    return capacity, sorted(unknown)


def validate_graph_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    if spec.get("schema") != GRAPH_SCHEMA:
        raise ValueError(f"unsupported resource graph schema {spec.get('schema')!r}")
    world = int(spec["world"])
    paths = spec["paths"]
    if len(paths) != world or any(len(row) != world for row in paths):
        raise ValueError("paths must be a world x world matrix")
    resources = spec["resources"]
    for src, row in enumerate(paths):
        for dst, path in enumerate(row):
            if src == dst and path:
                raise ValueError(f"path {src}->{dst} must be empty on the diagonal")
            if src != dst and not path:
                raise ValueError(f"path {src}->{dst} is empty")
            for use in path:
                if use["resource"] not in resources:
                    raise ValueError(f"path {src}->{dst} uses unknown resource {use['resource']!r}")
                if not use.get("group"):
                    raise ValueError(f"path {src}->{dst} has a resource use without a group")
    for rid, res in resources.items():
        for port in res.get("ports", []) or []:
            if port.get("kind") not in ("tx", "rx") or not 0 <= int(port.get("rank", -1)) < world:
                raise ValueError(f"resource {rid!r} has an invalid port entry {port!r}")
    latency = spec.get("latency_ns")
    if latency is not None and (len(latency) != world or any(len(row) != world for row in latency)):
        raise ValueError("latency_ns must be a world x world matrix")
    if float(spec.get("startup_ns", 0.0)) < 0:
        raise ValueError("startup_ns must be >= 0")
    if spec.get("policy", "port_equal_share") not in ("port_equal_share", "port_progressive"):
        raise ValueError("policy must be port_equal_share or port_progressive")
    node_by_rank = spec.get("node_by_rank")
    if node_by_rank is not None and len(node_by_rank) != world:
        raise ValueError("node_by_rank needs one entry per rank")
    return dict(spec)


def load_graph_spec(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return validate_graph_spec(source)
    return validate_graph_spec(json.loads(Path(source).read_text(encoding="utf-8")))


def graph_fingerprint(spec: Mapping[str, Any]) -> str:
    payload = json.dumps({k: v for k, v in spec.items() if k not in ("name", "description")}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# -------------------------------------------------------------------- build
def build_graph_wpf(
    spec: Mapping[str, Any],
    *,
    fixed_iterations: int | None,
    capacity_override: Mapping[str, float] | None = None,
    platform_name: str | None = None,
) -> ResourceGraphPortFluidA2ACompletion:
    """The whole-path fluid operator of a graph spec (K rounds when ``fixed_iterations``)."""

    spec = validate_graph_spec(spec)
    capacity, unknown = resolve_capacities(spec)
    if capacity_override:
        capacity.update({str(k): float(v) for k, v in capacity_override.items()})
        unknown = [c for c in unknown if not all(rid in capacity for rid, r in spec["resources"].items() if r.get("class") == c)]
    if unknown:
        raise ValueError(f"resource classes without capacity: {unknown}; fit them first (moeving-calibrate topology fit)")
    paths = tuple(
        tuple(tuple(PortResourceUse(str(use["resource"]), str(use["group"])) for use in path) for path in row)
        for row in spec["paths"]
    )
    latency = spec.get("latency_ns")
    return ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=paths,
        capacity_bytes_per_ns=capacity,
        active_startup_ns=float(spec.get("startup_ns", 0.0)),
        path_latency_ns_sd=None if latency is None else tuple(tuple(float(v) for v in row) for row in latency),
        receiver_gate_eta=0.0,
        policy=str(spec.get("policy", "port_equal_share")),
        fixed_iterations=fixed_iterations,
        platform_name=platform_name or str(spec.get("name", "resource_graph")),
    )


def rank_rate_bounds(spec: Mapping[str, Any]) -> tuple[float, float]:
    """Optimistic per-rank tx/rx rates (the optimizer's floor constants).

    A rank's tx bound is the total capacity of its tx ports (``ports`` of the
    resources); its rx bound that of its rx ports.  A rank without port
    annotations falls back to the cut of the first (tx) / last (rx) resources
    of its paths, which every one of its flows crosses.  The maximum over
    ranks is returned, as the floor takes one rate per direction.
    """

    capacity, unknown = resolve_capacities(spec)
    if unknown:
        raise ValueError(f"resource classes without capacity: {unknown}")
    world = int(spec["world"])
    tx_ports: dict[int, set[str]] = {}
    rx_ports: dict[int, set[str]] = {}
    for rid, res in spec["resources"].items():
        for port in res.get("ports", []) or []:
            (tx_ports if port["kind"] == "tx" else rx_ports).setdefault(int(port["rank"]), set()).add(str(rid))
    first: dict[int, set[str]] = {}
    last: dict[int, set[str]] = {}
    for src, row in enumerate(spec["paths"]):
        for dst, path in enumerate(row):
            if src == dst or not path:
                continue
            first.setdefault(src, set()).add(str(path[0]["resource"]))
            last.setdefault(dst, set()).add(str(path[-1]["resource"]))
    tx = max(sum(capacity[r] for r in tx_ports.get(rank, first.get(rank, set()))) for rank in range(world))
    rx = max(sum(capacity[r] for r in rx_ports.get(rank, last.get(rank, set()))) for rank in range(world))
    return tx, rx


# ------------------------------------------------------------------ binding
@dataclass(frozen=True)
class GraphBindingSpec:
    """Everything that identifies one declarative-graph binding."""

    graph: str | Path | Mapping[str, Any]
    card: str = "a100"
    shape: str = "qwen235b"
    core_profile: str | None = None  # None -> packaged card profile of ``card``
    solver: str = "k3"  # "k3" | "exact"
    fixed_iterations: int = 3
    screen_with_k3: bool = True
    dtype: str = "bf16"
    exact_backend: str = "python"
    spec_dict: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.solver not in ("k3", "exact"):
            raise ValueError("solver must be k3 or exact")
        if self.exact_backend not in ("python", "numba"):
            raise ValueError("exact_backend must be python or numba")
        if self.fixed_iterations <= 0:
            raise ValueError("fixed_iterations must be > 0")
        object.__setattr__(self, "spec_dict", load_graph_spec(self.graph))

    @property
    def world(self) -> int:
        return int(self.spec_dict["world"])

    @property
    def node_by_rank(self) -> tuple[int, ...]:
        nodes = self.spec_dict.get("node_by_rank")
        return tuple(int(v) for v in nodes) if nodes else tuple(range(self.world))

    @property
    def core_profile_path(self) -> Path:
        return (card_profile_path(self.card) if self.core_profile is None else Path(self.core_profile)).resolve()

    @property
    def graph_path(self) -> str | None:
        return None if isinstance(self.graph, Mapping) else str(Path(self.graph).resolve())


def build_graph_profile(spec: GraphBindingSpec, model: MoEModelSpec) -> PcieProfile:
    """Bind the evaluator stack for one model shape on a declarative graph."""

    _check_row_bytes(model)
    service = Vllm018FusedRankService(card=spec.card, shape=spec.shape, dtype=spec.dtype, profile=str(spec.core_profile_path))
    graph = spec.spec_dict
    k3_ref = build_graph_wpf(graph, fixed_iterations=spec.fixed_iterations)
    exact_ref = build_graph_wpf(graph, fixed_iterations=None)
    k3_fast = NumbaGroupedK3A2ACompletion(k3_ref) if HAS_NUMBA else k3_ref
    if spec.solver == "k3":
        dispatch = combine = k3_fast
        screen = None
    else:
        if spec.exact_backend == "numba":
            if not HAS_NUMBA:
                raise ImportError("exact_backend='numba' needs numba: pip install \"moeving[fast]\"")
            from moeving.evaluator.comm.numba_exact import NumbaExactPortFluidA2ACompletion

            dispatch = combine = NumbaExactPortFluidA2ACompletion(exact_ref)
        else:
            dispatch = combine = exact_ref
        screen = (k3_fast, k3_fast) if spec.screen_with_k3 else None
    name = str(graph.get("name", "graph"))
    estimator = PcieEstimator(
        platform_id=f"{spec.card}_graph{spec.world}_{name}",
        profile_id=f"graph-{name}-{spec.solver}-settled-fused018-wave",
        dispatch=dispatch,
        combine=combine,
        core=ServiceRankCore(service),
        reference_models={"k3": k3_ref, "exact": exact_ref},
        screen_phase_models=screen,
        witness_model=k3_fast if HAS_NUMBA else None,
    )
    provenance = {
        "binding": "resource_graph_wpf_v1",
        "spec": {k: v for k, v in spec.__dict__.items() if k not in ("spec_dict", "graph")},
        "graph": {"name": name, "path": spec.graph_path, "fingerprint": graph_fingerprint(graph), "world": spec.world, "resources": len(graph["resources"])},
        "core_profile": {"path": str(spec.core_profile_path), "sha256": wave_profile_sha256(spec.core_profile_path), "card": service.card, "shape": service.shape},
        "phase_models": {
            "bound": getattr(dispatch, "name", type(dispatch).__name__),
            "screen": None if screen is None else screen[0].name,
            "reference_k3": k3_ref.name,
            "reference_exact": exact_ref.name,
        },
    }
    return PcieProfile(scorer_id=f"GRAPH-WPF-{spec.solver.upper()}-FUSED018-WAVE", spec=spec, estimator=estimator, provenance=provenance)


__all__ = [
    "GRAPH_SCHEMA",
    "GraphBindingSpec",
    "build_graph_profile",
    "build_graph_wpf",
    "graph_fingerprint",
    "graph_spec_from_model",
    "load_graph_spec",
    "rank_rate_bounds",
    "resolve_capacities",
    "validate_graph_spec",
]
