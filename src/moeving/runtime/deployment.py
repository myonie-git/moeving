"""What is in service on a cluster: owners, resident copies and routing fractions.

A :class:`Deployment` is the runtime's unit of installation.  ``owners[l, e]``
is the primary rank of every expert, ``hosts[l, e, w]`` marks every rank that
holds a copy, and ``fractions[l, e, home, dst]`` says how a token homed on
``home`` splits expert ``e``'s load across the resident copies.  A zero-replica
deployment is exactly the equal-capacity placement the optimizer emits; it
converts to and from vLLM's ``physical_to_logical`` map.

The migration ledger prices an install the way the serving engine pays for
it: a blocking rearrangement where every new resident copy is copied from an
already resident source, endpoints transfer in parallel, and the install lasts
as long as the busiest endpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Deployment:
    owners: np.ndarray  # [L, E]
    hosts: np.ndarray  # [L, E, W]
    fractions: np.ndarray  # [L, E, W(home), W(destination)]
    max_slots_per_rank: int

    def __post_init__(self) -> None:
        o = np.array(self.owners, dtype=np.int64, copy=True)
        h = np.array(self.hosts, dtype=bool, copy=True)
        f = np.array(self.fractions, dtype=np.float64, copy=True)
        if o.ndim != 2 or h.ndim != 3 or h.shape[:2] != o.shape:
            raise ValueError("deployment owners/hosts shape mismatch")
        L, E, W = h.shape
        if o.min() < 0 or o.max() >= W or f.shape != (L, E, W, W):
            raise ValueError("deployment destination shape/range mismatch")
        if not h[np.arange(L)[:, None], np.arange(E)[None, :], o].all():
            raise ValueError("every primary owner must host its expert")
        if np.any(h.sum(axis=1) > self.max_slots_per_rank):
            raise ValueError("resident slot capacity exceeded")
        if not np.isfinite(f).all() or (f < 0).any() or not np.allclose(f.sum(axis=-1), 1.0, atol=1e-12):
            raise ValueError("routing fractions must be finite normalized probabilities")
        if np.any(f * (~h[:, :, None, :])):
            raise ValueError("routing fraction assigned to a nonresident expert")
        for a in (o, h, f):
            a.flags.writeable = False
        object.__setattr__(self, "owners", o)
        object.__setattr__(self, "hosts", h)
        object.__setattr__(self, "fractions", f)

    # -- geometry -------------------------------------------------------------
    @property
    def num_layers(self) -> int:
        return int(self.owners.shape[0])

    @property
    def num_experts(self) -> int:
        return int(self.owners.shape[1])

    @property
    def world_size(self) -> int:
        return int(self.hosts.shape[2])

    @property
    def replica_count(self) -> int:
        """Resident copies beyond the primary owners."""

        return int(self.hosts.sum()) - self.num_layers * self.num_experts

    @property
    def zero_replica(self) -> bool:
        return self.replica_count == 0

    @property
    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for a in (self.owners, self.hosts, self.fractions):
            digest.update(np.ascontiguousarray(a).tobytes())
        digest.update(str(self.max_slots_per_rank).encode())
        return digest.hexdigest()

    # -- constructors ----------------------------------------------------------
    @classmethod
    def single_copy(cls, owners: np.ndarray, world_size: int, extra_slots: int = 0) -> Deployment:
        """One resident copy per expert, at its owner; ``extra_slots`` spare slots per rank."""

        o = np.asarray(owners, dtype=np.int64)
        L, E = o.shape
        W = int(world_size)
        if E % W:
            raise ValueError("equal-capacity deployments need num_experts divisible by world_size")
        hosts = np.zeros((L, E, W), dtype=bool)
        hosts[np.arange(L)[:, None], np.arange(E)[None, :], o] = True
        fractions = np.broadcast_to(hosts[:, :, None, :], (L, E, W, W)).astype(np.float64)
        return cls(o, hosts, fractions, E // W + int(extra_slots))

    @classmethod
    def with_hosts(cls, owners: np.ndarray, hosts: np.ndarray, max_slots_per_rank: int) -> Deployment:
        """Owners plus resident copies; load splits equally across the copies."""

        h = np.asarray(hosts, dtype=bool)
        L, E, W = h.shape
        fractions = np.broadcast_to(h[:, :, None, :], (L, E, W, W)).astype(np.float64)
        fractions = fractions / fractions.sum(axis=-1, keepdims=True)
        return cls(owners, h, fractions, int(max_slots_per_rank))

    @classmethod
    def block(cls, num_layers: int, num_experts: int, world_size: int, extra_slots: int = 0) -> Deployment:
        """The default contiguous-block placement (expert ``e`` on rank ``e // (E/W)``)."""

        owners = np.tile(np.arange(num_experts) // (num_experts // world_size), (num_layers, 1))
        return cls.single_copy(owners, world_size, extra_slots)

    def replace_layers(self, other: Deployment, layers: Sequence[int]) -> Deployment:
        """``self`` with the listed layers taken from ``other`` (layer-atomic switch)."""

        if other.hosts.shape != self.hosts.shape:
            raise ValueError("deployment geometry mismatch")
        idx = np.asarray(sorted(set(int(l) for l in layers)), dtype=np.int64)
        owners = np.array(self.owners, copy=True)
        hosts = np.array(self.hosts, copy=True)
        fractions = np.array(self.fractions, copy=True)
        if idx.size:
            owners[idx] = other.owners[idx]
            hosts[idx] = other.hosts[idx]
            fractions[idx] = other.fractions[idx]
        return Deployment(owners, hosts, fractions, max(self.max_slots_per_rank, other.max_slots_per_rank))

    # -- vLLM physical map ------------------------------------------------------
    def physical_map(self) -> np.ndarray:
        """``physical_to_logical[L, P]`` for vLLM (zero replicas, equal capacity).

        Physical slot ``p = rank * cap + j`` holds the ``j``-th (ascending id)
        logical expert owned by ``rank``; every layer is a permutation.
        """

        if not self.zero_replica:
            raise ValueError("vLLM installs need a zero-replica deployment")
        L, E, W = self.hosts.shape
        cap = E // W
        out = np.empty((L, E), dtype=np.int64)
        for l in range(L):
            for r in range(W):
                mine = np.flatnonzero(self.owners[l] == r)
                if mine.size != cap:
                    raise ValueError(f"layer {l}: rank {r} owns {mine.size} experts, capacity is {cap}")
                out[l, r * cap : (r + 1) * cap] = mine
        return out

    @classmethod
    def from_physical_map(cls, physical_to_logical: np.ndarray, world_size: int, extra_slots: int = 0) -> Deployment:
        """Inverse of :meth:`physical_map` (vLLM's map -> owners)."""

        p2l = np.asarray(physical_to_logical, dtype=np.int64)
        L, P = p2l.shape
        W = int(world_size)
        if P % W:
            raise ValueError("physical slots must divide evenly across ranks")
        cap = P // W
        owners = np.empty((L, P), dtype=np.int64)
        for l in range(L):
            if sorted(p2l[l].tolist()) != list(range(P)):
                raise ValueError(f"layer {l}: physical map is not a permutation (replicas are not supported)")
            owners[l, p2l[l]] = np.arange(P) // cap
        return cls.single_copy(owners, W, extra_slots)

    # -- persistence ---------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, owners=self.owners, hosts=self.hosts, fractions=self.fractions, max_slots_per_rank=self.max_slots_per_rank)
        return target

    @classmethod
    def load(cls, path: str | Path) -> Deployment:
        with np.load(path) as z:
            return cls(z["owners"], z["hosts"], z["fractions"], int(z["max_slots_per_rank"]))


# ----------------------------------------------------------------- migration
def expert_bytes_by_layer(model) -> np.ndarray:
    """Weight bytes of one expert per layer, from the model spec's expert programs."""

    out = []
    for layer in range(int(model.num_layers)):
        program = model.program_for_layer(layer)
        total = 0
        for op in program.operators:
            in_f = getattr(op, "in_features", None)
            out_f = getattr(op, "out_features", None)
            if in_f is not None and out_f is not None:
                total += int(in_f) * int(out_f) * int(model.weight_dtype_bytes)
        if total <= 0:
            raise ValueError(f"layer {layer}: no GEMM operators in the expert program")
        out.append(total)
    return np.asarray(out, dtype=np.int64)


def migration_ledger(
    old: Deployment,
    new: Deployment,
    expert_bytes: np.ndarray | Sequence[int],
    *,
    bw_bytes_per_ns: float = 50.0,
    startup_ns: float = 0.0,
) -> dict[str, Any]:
    """Blocking install with parallel endpoints; no free creation or dual buffer.

    Each new resident copy chooses an already resident source (the least
    loaded one).  An expert that stays resident moves zero bytes even if it
    becomes the primary owner; remove-only changes transfer zero bytes.  The
    install lasts ``busiest endpoint bytes / bw + startup``.
    """

    if old.hosts.shape != new.hosts.shape:
        raise ValueError("old/new deployment geometry mismatch")
    if not math.isfinite(bw_bytes_per_ns) or bw_bytes_per_ns <= 0 or not math.isfinite(startup_ns) or startup_ns < 0:
        raise ValueError("invalid migration timing parameters")
    eb = np.asarray(expert_bytes, dtype=np.int64)
    if eb.shape != (old.num_layers,) or (eb <= 0).any():
        raise ValueError("one positive expert byte size per layer required")
    W = old.world_size
    traffic = np.zeros((W, W), dtype=np.int64)
    transfers = []
    per_layer_bytes = np.zeros(old.num_layers, dtype=np.int64)
    for l, e, dst in np.argwhere(new.hosts & ~old.hosts):
        sources = np.flatnonzero(old.hosts[l, e])
        src = min(sources, key=lambda s: (int(traffic[s].sum()), int(s)))
        n = int(eb[l])
        traffic[src, dst] += n
        per_layer_bytes[l] += n
        transfers.append({"layer": int(l), "expert": int(e), "src": int(src), "dst": int(dst), "bytes": n})
    total = int(traffic.sum())
    endpoint = int(max(traffic.sum(axis=0).max(initial=0), traffic.sum(axis=1).max(initial=0)))
    duration = (endpoint / bw_bytes_per_ns + startup_ns) if total else 0.0
    return {
        "bytes": total,
        "duration_ns": float(duration),
        "endpoint_bottleneck_bytes": endpoint,
        "traffic_bytes": traffic.tolist(),
        "bytes_by_layer": per_layer_bytes.tolist(),
        "layers_changed": int((per_layer_bytes > 0).sum()),
        "new_residents": len(transfers),
        "removed_residents": int((old.hosts & ~new.hosts).sum()),
        "staging_buffer_bytes_per_rank": int(eb.max()) if total else 0,
        "bw_bytes_per_ns": float(bw_bytes_per_ns),
        "startup_ns": float(startup_ns),
        "model": "blocking install, parallel endpoint bottleneck, existing source retained",
        "transfers": transfers,
    }


def moved_experts(old: Deployment, new: Deployment) -> int:
    """Experts whose primary owner changes (the token-balance baseline's move count)."""

    return int((old.owners != new.owners).sum())


def jsonable(ledger: dict[str, Any]) -> str:
    return json.dumps(ledger, sort_keys=True)


__all__ = ["Deployment", "expert_bytes_by_layer", "jsonable", "migration_ledger", "moved_experts"]
