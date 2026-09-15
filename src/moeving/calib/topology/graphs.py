"""Declarative resource-graph families.

Each builder returns a ``moeving-resource-graph-v1`` mapping (see
:mod:`moeving.evaluator.platform_graph`).  Capacities may be left ``None`` so
the calibration fitter determines them from measured phases; the class table
(``classes``) carries the defaults and the fitted values.

Families:

* :func:`host_staging_graph` -- GPU port -> host staging path -> GPU port.
  Without domains every rank shares one copy path (the graph the packaged RTX
  3090 host rate was fitted on); with ``node_by_rank`` each domain has a
  write path, a read path and pairwise inter-domain paths (the packaged
  ``pcie_numa_wpf`` binding).
* :func:`endpoint_graph` -- per-rank tx/rx ports over a non-blocking fabric
  (optionally one shared fabric resource): the flat NVLink/NVSwitch picture.
* :func:`mesh2d_graph` -- a rows x cols mesh of one-tile dies with XY (or YX /
  balanced) routing, per-hop latency and port-aware input crossbars (the
  packaged wafer-scale binding).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from moeving.evaluator.mesh import (
    BalancedXYRouting,
    Mesh2D,
    TopologyConfig,
    YXRouting,
    bind_routing,
)
from moeving.evaluator.platform_graph import GRAPH_SCHEMA, validate_graph_spec
from moeving.evaluator.platform_mesh import ENDPOINT_MAPS, FLIT_BYTES

Use = dict[str, str]


def _spec(name: str, world: int, resources: dict[str, dict[str, Any]], paths: list[list[list[Use]]], **extra: Any) -> dict[str, Any]:
    spec = {"schema": GRAPH_SCHEMA, "name": name, "world": world, "policy": "port_equal_share", "startup_ns": 0.0, "resources": resources, "paths": paths}
    spec.update({k: v for k, v in extra.items() if v is not None})
    return validate_graph_spec(spec) if not _has_unknown(spec) else spec


def _has_unknown(spec: Mapping[str, Any]) -> bool:
    classes = spec.get("classes", {}) or {}
    for res in spec["resources"].values():
        if res.get("capacity_bytes_per_ns") is None and (classes.get(res.get("class", ""), {}) or {}).get("capacity_bytes_per_ns") is None:
            return True
    return False


def _classes(**caps: float | None) -> dict[str, dict[str, Any]]:
    return {name: {"capacity_bytes_per_ns": value} for name, value in caps.items()}


# ------------------------------------------------------------ host staging
def host_staging_graph(
    world: int,
    *,
    node_by_rank: Sequence[int] | None = None,
    endpoint_bytes_per_ns: float | None = 25.0,
    host_bytes_per_ns: float | None = None,
    name: str = "host_staging",
) -> dict[str, Any]:
    """PCIe hosts where cross-GPU traffic is staged through host memory.

    ``node_by_rank`` groups ranks into host domains (NUMA nodes or PCIe switch
    groups).  ``None`` means one shared copy path for every rank, which is the
    four-GPU calibration graph of the shipped RTX 3090 rate.
    """

    if world < 2:
        raise ValueError("world must be >= 2")
    resources: dict[str, dict[str, Any]] = {}
    paths: list[list[list[Use]]] = []
    if node_by_rank is None:
        shared = "host_shm/shared_copy_path"
        resources[shared] = {"class": "host_shm", "capacity_bytes_per_ns": None}
        for src in range(world):
            tx = f"pcie/gpu_tx/{src}"
            resources[tx] = {"class": "pcie", "capacity_bytes_per_ns": None, "ports": [{"kind": "tx", "rank": src}]}
            row: list[list[Use]] = []
            for dst in range(world):
                if src == dst:
                    row.append([])
                    continue
                rx = f"pcie/gpu_rx/{dst}"
                resources[rx] = {"class": "pcie", "capacity_bytes_per_ns": None, "ports": [{"kind": "rx", "rank": dst}]}
                row.append(
                    [
                        {"resource": tx, "group": f"source_input/{src}"},
                        {"resource": shared, "group": f"host_input/{src}"},
                        {"resource": rx, "group": f"host_input/{src}"},
                    ]
                )
            paths.append(row)
        nodes = None
    else:
        nodes = [int(v) for v in node_by_rank]
        if len(nodes) != world:
            raise ValueError("node_by_rank needs one entry per rank")
        for src in range(world):
            tx = f"pcie/gpu_tx/{src}"
            resources[tx] = {"class": "pcie", "capacity_bytes_per_ns": None, "ports": [{"kind": "tx", "rank": src}]}
            row = []
            for dst in range(world):
                if src == dst:
                    row.append([])
                    continue
                rx = f"pcie/gpu_rx/{dst}"
                resources[rx] = {"class": "pcie", "capacity_bytes_per_ns": None, "ports": [{"kind": "rx", "rank": dst}]}
                s_node, d_node = nodes[src], nodes[dst]
                write = f"host_shm/write/{s_node}"
                read = f"host_shm/read/{d_node}"
                resources[write] = {"class": "host_shm", "capacity_bytes_per_ns": None}
                resources[read] = {"class": "host_shm", "capacity_bytes_per_ns": None}
                uses: list[Use] = [
                    {"resource": tx, "group": f"source_input/{src}"},
                    {"resource": write, "group": f"gpu_input/{src}"},
                ]
                if s_node != d_node:
                    inter = f"host_shm/inter_numa/{s_node}/{d_node}"
                    resources[inter] = {"class": "host_shm", "capacity_bytes_per_ns": None}
                    uses.append({"resource": inter, "group": f"source_numa_input/{s_node}"})
                uses.append({"resource": read, "group": f"source_numa_input/{s_node}"})
                uses.append({"resource": rx, "group": f"host_input/{s_node}"})
                row.append(uses)
            paths.append(row)
    return _spec(
        name,
        world,
        dict(sorted(resources.items())),
        paths,
        classes=_classes(pcie=endpoint_bytes_per_ns, host_shm=host_bytes_per_ns),
        node_by_rank=nodes,
        description="GPU port -> host staging path -> GPU port" + ("" if nodes is None else f" over {len(set(nodes))} host domains"),
    )


# ------------------------------------------------------------------ endpoint
def endpoint_graph(
    world: int,
    *,
    tx_bytes_per_ns: float | None = None,
    rx_bytes_per_ns: float | None = None,
    fabric_bytes_per_ns: float | None = None,
    with_fabric: bool = False,
    startup_ns: float = 0.0,
    name: str = "endpoint",
) -> dict[str, Any]:
    """Per-rank tx/rx ports; optionally one shared fabric resource (NVSwitch-like)."""

    if world < 2:
        raise ValueError("world must be >= 2")
    resources: dict[str, dict[str, Any]] = {}
    if with_fabric:
        resources["fabric/shared"] = {"class": "fabric", "capacity_bytes_per_ns": None}
    paths: list[list[list[Use]]] = []
    for src in range(world):
        tx = f"endpoint_tx/{src}"
        resources[tx] = {"class": "endpoint_tx", "capacity_bytes_per_ns": None, "ports": [{"kind": "tx", "rank": src}]}
        row: list[list[Use]] = []
        for dst in range(world):
            if src == dst:
                row.append([])
                continue
            rx = f"endpoint_rx/{dst}"
            resources[rx] = {"class": "endpoint_rx", "capacity_bytes_per_ns": None, "ports": [{"kind": "rx", "rank": dst}]}
            uses = [{"resource": tx, "group": f"source_input/{src}"}]
            if with_fabric:
                uses.append({"resource": "fabric/shared", "group": f"source_input/{src}"})
            uses.append({"resource": rx, "group": f"source_input/{src}"})
            row.append(uses)
        paths.append(row)
    classes = _classes(endpoint_tx=tx_bytes_per_ns, endpoint_rx=rx_bytes_per_ns)
    if with_fabric:
        classes.update(_classes(fabric=fabric_bytes_per_ns))
    spec = _spec(name, world, dict(sorted(resources.items())), paths, classes=classes, description="per-rank tx/rx ports" + (" over one shared fabric" if with_fabric else ""))
    spec["startup_ns"] = float(startup_ns)
    return spec


# --------------------------------------------------------------------- mesh
def _endpoints(mesh: Mesh2D, endpoint_map: str | Path | Sequence[Sequence[int]] | None):
    if endpoint_map is None:
        key = (mesh.rows, mesh.cols)
        if key in ENDPOINT_MAPS:
            payload = json.loads(Path(ENDPOINT_MAPS[key]).read_text(encoding="utf-8"))
            return tuple(mesh.tile_at(int(r), int(c)) for _die, r, c in payload["tiles"])
        return tuple(mesh.tile_at(r, c) for r in range(mesh.rows) for c in range(mesh.cols))
    if isinstance(endpoint_map, (str, Path)):
        payload = json.loads(Path(endpoint_map).read_text(encoding="utf-8"))
        return tuple(mesh.tile_at(int(r), int(c)) for _die, r, c in payload["tiles"])
    return tuple(mesh.tile_at(int(r), int(c)) for r, c in endpoint_map)


def _link_id(link) -> str:
    return f"link/{link.a.row},{link.a.col}->{link.b.row},{link.b.col}"


def mesh2d_graph(
    rows: int,
    cols: int,
    *,
    link_bytes_per_ns: float | None = 160.0,
    hop_ns: float = 30.0,
    startup_ns: float = 100.0,
    route: str = "xy",
    endpoint_map: str | Path | Sequence[Sequence[int]] | None = None,
    port_aware: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    """A rows x cols mesh of one-tile dies; ranks sit on the tiles of ``endpoint_map``.

    With ``port_aware`` every routed hop also votes on the input crossbar of
    the link it arrived on (the packaged wafer-scale graph); without it the
    graph is links only.  Link capacity ``None`` leaves the ``link`` class to
    be fitted.
    """

    if rows < 1 or cols < 1 or rows * cols < 2:
        raise ValueError("mesh needs at least two tiles")
    bw = float(link_bytes_per_ns) if link_bytes_per_ns is not None else 1.0
    mesh = Mesh2D(
        TopologyConfig(
            rows=rows,
            cols=cols,
            die_rows=rows,
            die_cols=cols,
            intra_die_bw_gbps=bw,
            inter_die_bw_gbps=bw,
            router_latency_cycles=int(hop_ns),
            ns_per_cycle=1.0,
            serialization_ns_per_byte=0.0,
            buffer_bytes_per_port=16 * 1024,
            flit_bytes=FLIT_BYTES,
            routing="xy_gateway" if route in ("xy", "xy_gateway") else route,
        )
    )
    route_fn = None
    if route == "yx":
        route_fn = bind_routing(mesh, YXRouting())
    elif route == "balanced_xy_yx":
        route_fn = bind_routing(mesh, BalancedXYRouting())
    elif route not in ("xy", "xy_gateway"):
        raise ValueError(f"unsupported mesh route {route!r}")
    endpoints = _endpoints(mesh, endpoint_map)
    world = len(endpoints)
    resources: dict[str, dict[str, Any]] = {}
    paths: list[list[list[Use]]] = []
    latency: list[list[float]] = []
    for source in endpoints:
        row: list[list[Use]] = []
        lat_row: list[float] = []
        for destination in endpoints:
            if source == destination:
                row.append([])
                lat_row.append(0.0)
                continue
            path = tuple(mesh.path(source, destination) if route_fn is None else route_fn(source, destination))
            uses: list[Use] = []
            for hop, link in enumerate(path):
                lid = _link_id(link)
                entry = resources.setdefault(lid, {"class": "link", "capacity_bytes_per_ns": None, "ports": []})
                for kind, tile in (("tx", link.a), ("rx", link.b)):
                    if tile in endpoints:
                        port = {"kind": kind, "rank": endpoints.index(tile)}
                        if port not in entry["ports"]:
                            entry["ports"].append(port)
                group = f"source_input/{endpoints.index(source)}" if hop == 0 else f"physical_input/{_link_id(path[hop - 1])}"
                uses.append({"resource": lid, "group": group})
                if port_aware and hop > 0:
                    xbar = f"input_crossbar/{_link_id(path[hop - 1])}"
                    resources[xbar] = {"class": "input_crossbar", "capacity_bytes_per_ns": None}
                    uses.append({"resource": xbar, "group": f"requested_output/{lid}"})
            row.append(uses)
            lat_row.append(float(len(path)) * float(hop_ns))
        paths.append(row)
        latency.append(lat_row)
    spec = _spec(
        name or f"mesh_{rows}x{cols}_{route}",
        world,
        dict(sorted(resources.items())),
        paths,
        classes=_classes(link=link_bytes_per_ns, input_crossbar=link_bytes_per_ns),
        latency_ns=latency,
        description=f"{rows}x{cols} mesh, {route} routing, {hop_ns} ns per hop" + (", port-aware" if port_aware else ""),
    )
    spec["startup_ns"] = float(startup_ns)
    spec["mesh"] = {"rows": rows, "cols": cols, "route": route, "hop_ns": hop_ns, "endpoints": [[t.row, t.col] for t in endpoints]}
    return spec


FAMILIES = {"host_staging": host_staging_graph, "endpoint": endpoint_graph, "mesh2d": mesh2d_graph}

__all__ = ["FAMILIES", "endpoint_graph", "host_staging_graph", "mesh2d_graph"]
