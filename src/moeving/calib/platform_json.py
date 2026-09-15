"""Write evaluator platform specifications (``profiles/platforms/*.json`` schema).

A platform JSON is the only thing the evaluator needs to load a calibrated
platform: ``Platform.load(path)``.  The calibration commands build the
specification dictionary and hand it to :func:`write_platform_spec`, which
validates the keys every kind requires, stamps the schema id and provenance,
and writes the file.

Path fields (``card_profile``, ``fabric_calibration`` entries) may be absolute,
relative to the evaluator's packaged ``profiles`` directory, or relative to the
directory of the platform JSON itself; the evaluator tries them in that order.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PLATFORM_SCHEMA = "moeving-platform-v1"

_REQUIRED: dict[str, tuple[str, ...]] = {
    "nvlink_endpoint": ("card", "card_profile", "fabric"),
    "pcie_numa_wpf": (
        "card",
        "card_profile",
        "node_by_rank",
        "host_bytes_per_ns",
        "endpoint_bytes_per_ns",
        "solver",
        "fixed_iterations",
    ),
    "mesh_portaware_wpf": ("card", "card_profile", "route", "solver", "fixed_iterations"),
    "resource_graph_wpf": ("card", "card_profile", "graph", "solver", "fixed_iterations"),
}

_FABRIC_KEYS = (
    "multi_endpoint_bytes_per_ns",
    "single_destination_rx_bytes_per_ns",
    "aggregate_bytes_per_ns",
    "multi_startup_ns",
    "single_destination_startup_ns",
    "scalar_startup_ns",
)

DEFAULT_CONTRACT = {"phase_release": "rank_ready", "schedule": "settled"}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_platform_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated copy of ``spec`` (raises ``ValueError`` on problems)."""

    out = dict(spec)
    kind = out.get("kind")
    if kind not in _REQUIRED:
        raise ValueError(f"unknown platform kind {kind!r}; expected one of {sorted(_REQUIRED)}")
    for key in ("name", "world_size"):
        if key not in out:
            raise ValueError(f"platform spec needs {key!r}")
    world = int(out["world_size"])
    if world < 2:
        raise ValueError("world_size must be >= 2")
    out["world_size"] = world
    missing = [key for key in _REQUIRED[kind] if key not in out]
    if missing:
        raise ValueError(f"{kind} platform spec is missing {missing}")
    if kind == "nvlink_endpoint":
        fabric = out["fabric"]
        absent = [key for key in _FABRIC_KEYS if key not in fabric]
        if absent:
            raise ValueError(f"fabric block is missing {absent}")
        for key in _FABRIC_KEYS:
            value = float(fabric[key])
            if key.endswith("bytes_per_ns") and value <= 0.0:
                raise ValueError(f"fabric.{key} must be > 0")
            if value < 0.0:
                raise ValueError(f"fabric.{key} must be >= 0")
    if kind == "pcie_numa_wpf":
        node_by_rank = [int(v) for v in out["node_by_rank"]]
        if len(node_by_rank) != world:
            raise ValueError("node_by_rank needs one entry per rank")
        out["node_by_rank"] = node_by_rank
        out.setdefault("topology", "numa")
        for key in ("host_bytes_per_ns", "endpoint_bytes_per_ns"):
            if float(out[key]) <= 0.0:
                raise ValueError(f"{key} must be > 0")
    if kind in ("pcie_numa_wpf", "mesh_portaware_wpf", "resource_graph_wpf"):
        if out["solver"] not in ("k3", "exact"):
            raise ValueError("solver must be k3 or exact")
        out.setdefault("report_solver", out["solver"])
        if int(out["fixed_iterations"]) <= 0:
            raise ValueError("fixed_iterations must be > 0")
    out.setdefault("contract", dict(DEFAULT_CONTRACT))
    out["schema"] = PLATFORM_SCHEMA
    return out


def write_platform_spec(
    path: str | Path,
    spec: Mapping[str, Any],
    *,
    generator: str,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Validate ``spec``, add provenance and write it as JSON; returns the path."""

    out = validate_platform_spec(spec)
    stamp = {"generator": generator, "created_utc": utc_now()}
    if provenance:
        stamp.update(dict(provenance))
    out["provenance"] = {**stamp, **dict(out.get("provenance", {}))}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target


__all__ = [
    "DEFAULT_CONTRACT",
    "PLATFORM_SCHEMA",
    "sha256_file",
    "utc_now",
    "validate_platform_spec",
    "write_platform_spec",
]
