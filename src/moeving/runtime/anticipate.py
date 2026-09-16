"""Semantic-level anticipation: the expected expert load of the requests arriving now.

Requests carry a label on arrival (language, task) and each label has a
stable expert-load fingerprint.  The tracker learns fingerprints from
completed requests and sums, over the admissions of the last ``horizon``
steps, each admitted request's fingerprint scaled by its expected length.
The controller blends that arriving mix with the served window before it
searches, so the candidate is provisioned for the mix about to be served
(the campaign used weight 0.4 on the arriving mix over 424 steps).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np


class ArrivalMixTracker:
    def __init__(self, num_layers: int, num_experts: int, *, horizon_steps: int = 424, fingerprints: Mapping[str, np.ndarray] | None = None) -> None:
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")
        self.L, self.E = int(num_layers), int(num_experts)
        self.horizon = int(horizon_steps)
        self._sum: dict[str, np.ndarray] = {}
        self._tokens: dict[str, float] = {}
        self._global_sum = np.zeros((self.L, self.E), dtype=np.float64)
        self._global_tokens = 0.0
        self._admissions: deque[tuple[int, str, float]] = deque()
        for label, fp in (fingerprints or {}).items():
            fp = np.asarray(fp, dtype=np.float64)
            if fp.shape != (self.L, self.E):
                raise ValueError(f"fingerprint {label!r} must have shape [layers, experts]")
            self._sum[label] = fp.copy()
            self._tokens[label] = 1.0

    # -- learning -------------------------------------------------------------
    def learn(self, label: str, counts_le: np.ndarray, tokens: int) -> None:
        """A completed request: its per-expert counts over ``tokens`` decode tokens."""

        counts = np.asarray(counts_le, dtype=np.float64)
        if counts.shape != (self.L, self.E) or tokens <= 0:
            raise ValueError("counts must have shape [layers, experts] and tokens > 0")
        self._sum[label] = self._sum.get(label, np.zeros((self.L, self.E))) + counts
        self._tokens[label] = self._tokens.get(label, 0.0) + float(tokens)
        self._global_sum += counts
        self._global_tokens += float(tokens)

    def fingerprint(self, label: str) -> np.ndarray | None:
        """Expected per-token expert counts ``[L, E]`` of a label (global when unknown)."""

        if label in self._sum and self._tokens.get(label, 0.0) > 0:
            return self._sum[label] / self._tokens[label]
        if self._global_tokens > 0:
            return self._global_sum / self._global_tokens
        return None

    # -- arrivals --------------------------------------------------------------
    def admit(self, step: int, label: str, expected_tokens: float) -> None:
        self._admissions.append((int(step), str(label), float(expected_tokens)))
        self._trim(int(step))

    def _trim(self, step: int) -> None:
        while self._admissions and self._admissions[0][0] < step - self.horizon:
            self._admissions.popleft()

    def arriving_counts(self, step: int) -> np.ndarray | None:
        """Expected expert counts of the requests admitted in the last ``horizon`` steps."""

        self._trim(int(step))
        total = np.zeros((self.L, self.E), dtype=np.float64)
        seen = False
        for _s, label, tokens in self._admissions:
            fp = self.fingerprint(label)
            if fp is None:
                continue
            total += fp * tokens
            seen = True
        return total if seen else None


def blend_distributions(served: np.ndarray, arriving: np.ndarray, weight: float) -> np.ndarray:
    """``(1 - weight) * served + weight * arriving`` per layer (both distributions)."""

    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    return (1.0 - weight) * np.asarray(served, dtype=np.float64) + weight * np.asarray(arriving, dtype=np.float64)


def token_weights(routes_lxk: np.ndarray, served: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Importance weight per token so the window's expert mix matches ``target``.

    A token's weight is the mean over its (layer, expert) assignments of
    ``target / served``; experts the window never served get weight 1.
    """

    routes = np.asarray(routes_lxk, dtype=np.int64)
    ratio = np.divide(np.asarray(target, dtype=np.float64), np.asarray(served, dtype=np.float64), out=np.ones_like(np.asarray(target, dtype=np.float64)), where=np.asarray(served) > 0)
    L = routes.shape[0]
    per_assignment = np.stack([ratio[l][routes[l]] for l in range(L)])  # [L, X, K]
    weights = per_assignment.mean(axis=(0, 2))
    return np.clip(weights, 1e-9, None)


def resample_tokens(routes_lxk: np.ndarray, home_x: np.ndarray, weights: np.ndarray, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample whole tokens (with replacement) proportionally to ``weights``."""

    routes = np.asarray(routes_lxk)
    homes = np.asarray(home_x)
    n = routes.shape[1]
    p = np.asarray(weights, dtype=np.float64)
    p = p / p.sum()
    ids = np.sort(np.random.default_rng(seed).choice(n, n, replace=True, p=p))
    return np.ascontiguousarray(routes[:, ids]), np.ascontiguousarray(homes[ids])


__all__ = ["ArrivalMixTracker", "blend_distributions", "resample_tokens", "token_weights"]
