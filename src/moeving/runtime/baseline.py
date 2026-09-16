"""The token-balance baseline: equal-capacity LPT (vLLM's EPLB at zero replicas)."""

from __future__ import annotations

import numpy as np


def lpt_owners(counts_le: np.ndarray, world_size: int) -> np.ndarray:
    """Heaviest expert first onto the least-loaded rank that still has a free slot.

    Identical to vLLM's EPLB policy with zero redundant experts: the same
    per-layer maximum load on every window it was checked against.
    """

    counts = np.asarray(counts_le, dtype=np.float64)
    L, E = counts.shape
    W = int(world_size)
    if E % W:
        raise ValueError("equal-capacity LPT needs num_experts divisible by world_size")
    cap = E // W
    owners = np.empty((L, E), dtype=np.int64)
    for l in range(L):
        load = np.zeros(W)
        left = np.full(W, cap)
        for e in np.argsort(-counts[l], kind="stable"):
            r = int(np.argmin(np.where(left > 0, load, np.inf)))
            owners[l, e] = r
            load[r] += counts[l][e]
            left[r] -= 1
    return owners


__all__ = ["lpt_owners"]
