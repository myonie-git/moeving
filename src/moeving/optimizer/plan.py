"""The optimizer's result: a placement, its replicas and their assignment table."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Plan:
    """What the runtime installs.

    ``owners[layer, expert]`` is the primary rank of every expert (equal
    capacity).  When a replica phase ran, ``hosts[layer, expert, rank]`` marks
    every rank holding a copy and ``routes[layer]`` (one flat ``int64`` array
    of ``tokens * top_k`` entries per layer) is the token-assignment table: the
    rank that serves each assignment, in ``trace.routes_lxk[layer].ravel()``
    order.  ``predicted_ns`` is the evaluator's step latency of the plan and
    ``start_ns`` that of the placement the search started from.
    """

    owners: np.ndarray
    hosts: np.ndarray | None = None
    routes: list[np.ndarray] | None = None
    predicted_ns: float = float("nan")
    start_ns: float = float("nan")
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    layer_reports: list[dict[str, Any]] = field(default_factory=list)
    replica_reports: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return int(self.owners.shape[0])

    @property
    def improvement(self) -> float:
        """Fractional latency reduction relative to the starting placement."""

        if not (self.start_ns > 0):
            return float("nan")
        return 1.0 - self.predicted_ns / self.start_ns

    @property
    def extra_copies(self) -> int:
        if self.hosts is None:
            return 0
        return int(self.hosts.sum() - self.owners.size)

    def save(self, path: str | Path) -> None:
        """Persist the plan as an ``.npz`` (owners, hosts, routes, numbers)."""

        payload: dict[str, Any] = {"owners": self.owners, "predicted_ns": self.predicted_ns, "start_ns": self.start_ns}
        if self.hosts is not None:
            payload["hosts"] = self.hosts
        if self.routes is not None:
            for layer, table in enumerate(self.routes):
                payload[f"routes_{layer}"] = table
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        with np.load(path) as blob:
            owners = blob["owners"]
            hosts = blob["hosts"] if "hosts" in blob else None
            routes = None
            if "routes_0" in blob:
                routes = [blob[f"routes_{layer}"] for layer in range(owners.shape[0])]
            return cls(owners=owners, hosts=hosts, routes=routes, predicted_ns=float(blob["predicted_ns"]), start_ns=float(blob["start_ns"]))


__all__ = ["Plan"]
