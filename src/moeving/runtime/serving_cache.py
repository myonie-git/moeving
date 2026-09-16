"""Cached step pricing for the replay: the frozen scorer, one layer at a time.

The replay prices every served step of every cluster on the frozen scorer.
Under the settled schedule the step cost is a sum of independent layer
advances, and a layer advance depends only on the per-rank core inputs
(positive counts, received rows, resident slots) and the traffic matrix.
Both are memoised here, so repeated layer patterns (the common case within a
window) are priced once.  ``score`` equals
:func:`moeving.runtime.controller.score_deployment` on every packaged
platform (checked by the unit tests).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np

from moeving.evaluator.incremental import _resolve_rank_core, _validate_zero_local
from moeving.runtime.deployment import Deployment
from moeving.runtime.dynamic_routing_fast import lower_dynamic


class CachedStepScorer:
    """Price routed steps of a model on a platform with per-rank and per-layer caches."""

    def __init__(self, platform, model, *, core_cache_limit: int = 1_000_000, layer_cache_limit: int = 250_000) -> None:
        self.platform = platform
        self.model = model
        self.spec = platform.model_spec(model)
        self.profile = platform.scorer(model)
        est = self.profile.estimator
        if getattr(est, "phase_release_contract", None) != "rank_ready" or getattr(est, "schedule_contract", None) != "settled":
            raise ValueError("cached pricing needs the rank_ready/settled estimator contract")
        _validate_zero_local(est.local)
        self.rank_core = _resolve_rank_core(est.core)
        # Reporting tier of the profile: the bound solver's own phase model when
        # the profile names one (PCIe/mesh), else the estimator's phase models.
        reference = getattr(est, "reference_models", None) or {}
        solver = getattr(getattr(self.profile, "spec", None), "solver", None)
        if reference and solver in reference:
            self._reference = reference[solver]
            self._dispatch = self._combine = None
        else:
            self._reference = None
            self._dispatch, self._combine = est.dispatch, est.combine
        self.L, self.E, self.K = self.spec.num_layers, self.spec.num_experts, self.spec.top_k
        self.W = int(getattr(platform, "world_size", 0)) or None
        self.layer_keys = [self.rank_core.layer_key(self.spec, l) for l in range(self.L)]
        self.core_cache: OrderedDict[tuple, float] = OrderedDict()
        self.layer_cache: OrderedDict[tuple, float] = OrderedDict()
        self.core_limit, self.layer_limit = int(core_cache_limit), int(layer_cache_limit)
        self.core_hits = self.core_misses = self.layer_hits = self.layer_misses = 0

    # ------------------------------------------------------------ lowering
    def check(self, routes_lxk: np.ndarray, home_x: np.ndarray, deployment: Deployment) -> tuple[np.ndarray, np.ndarray]:
        routes = np.asarray(routes_lxk)
        homes = np.asarray(home_x, dtype=np.int64)
        if routes.ndim != 3 or routes.shape[0] != self.L or routes.shape[2] != self.K or routes.shape[1] != len(homes) or not len(homes):
            raise ValueError("routes must be [layers, tokens, top_k] with one home per token")
        if not np.issubdtype(routes.dtype, np.integer) or routes.min() < 0 or routes.max() >= self.E:
            raise ValueError("invalid routed expert ids")
        if deployment.owners.shape != (self.L, self.E):
            raise ValueError("deployment/model geometry mismatch")
        if homes.min() < 0 or homes.max() >= deployment.world_size:
            raise ValueError("invalid token homes")
        if self.W is not None and deployment.world_size != self.W:
            raise ValueError("deployment world size does not match the platform")
        return routes, homes

    def lower(self, routes_lxk: np.ndarray, home_x: np.ndarray, deployment: Deployment, *, want_dest: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """``(counts[L, E, W], traffic[L, W, W], dest[L, X, K] or None)`` of a step."""

        routes, homes = self.check(routes_lxk, home_x, deployment)
        return lower_dynamic(routes, homes, deployment.owners, deployment.hosts, want_dest=want_dest)

    @staticmethod
    def resident_slots(deployment: Deployment) -> np.ndarray:
        """Per-rank resident slots ``[L, W]`` as the evaluator prices them."""

        slots = deployment.hosts.sum(axis=1).astype(np.int64)
        if deployment.zero_replica:
            slots = np.maximum(slots, deployment.num_experts // deployment.world_size)
        return slots

    # ------------------------------------------------------------- pricing
    def _core(self, layer: int, counts_e: np.ndarray, rows: int, slots: int) -> float:
        positive = tuple(int(x) for x in counts_e[counts_e > 0])
        key = (self.layer_keys[layer], tuple(sorted(positive)), int(rows), int(slots))
        value = self.core_cache.get(key)
        if value is None:
            self.core_misses += 1
            value = float(self.rank_core.rank_time_ns(self.spec, layer, positive, int(rows), int(slots)))
            self.core_cache[key] = value
            if len(self.core_cache) > self.core_limit:
                self.core_cache.popitem(last=False)
        else:
            self.core_hits += 1
        return value

    def _complete(self, phase: str, layer: int, release: Sequence[float], rows: np.ndarray):
        if self._reference is not None:
            return self._reference.complete(release, rows, self.spec.dispatch_row_bytes, phase=phase, layer=layer)
        if phase == "dispatch":
            return self._dispatch.complete(release, rows, self.spec.dispatch_row_bytes)
        return self._combine.complete(release, rows, self.spec.combine_row_bytes)

    def price_layers(self, counts_lew: np.ndarray, traffic_lww: np.ndarray, slots_lw: np.ndarray) -> np.ndarray:
        """Per-layer advances (ns) of lowered work."""

        counts = np.asarray(counts_lew, dtype=np.int64)
        traffic = np.ascontiguousarray(traffic_lww, dtype=np.int64)
        slots = np.asarray(slots_lw, dtype=np.int64)
        L, _, W = counts.shape
        if L != self.L or traffic.shape != (L, W, W) or slots.shape != (L, W):
            raise ValueError("lowered work geometry mismatch")
        zero = tuple(0.0 for _ in range(W))
        values = np.empty(L, dtype=np.float64)
        for l in range(L):
            rows = traffic[l].sum(axis=0)
            core = tuple(self._core(l, counts[l, :, w], int(rows[w]), int(slots[l, w])) for w in range(W))
            key = (self.layer_keys[l], traffic[l].tobytes(), core)
            value = self.layer_cache.get(key)
            if value is None:
                self.layer_misses += 1
                dispatch = self._complete("dispatch", l, zero, traffic[l])
                ready = tuple(float(dispatch.done_ns_r[w]) + core[w] for w in range(W))
                combine = self._complete("combine", l, ready, traffic[l].T)
                value = float(max(combine.done_ns_r))
                self.layer_cache[key] = value
                if len(self.layer_cache) > self.layer_limit:
                    self.layer_cache.popitem(last=False)
            else:
                self.layer_hits += 1
            values[l] = value
        return values

    def price(self, counts_lew: np.ndarray, traffic_lww: np.ndarray, slots_lw: np.ndarray) -> float:
        return float(self.price_layers(counts_lew, traffic_lww, slots_lw).sum())

    def score_layers(self, routes_lxk: np.ndarray, home_x: np.ndarray, deployment: Deployment) -> np.ndarray:
        counts, traffic, _ = self.lower(routes_lxk, home_x, deployment)
        return self.price_layers(counts, traffic, self.resident_slots(deployment))

    def score(self, routes_lxk: np.ndarray, home_x: np.ndarray, deployment: Deployment) -> float:
        """Step latency (ns) of a deployment on a routed step; equals ``score_deployment``."""

        return float(self.score_layers(routes_lxk, home_x, deployment).sum())

    __call__ = score

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "core_hits": self.core_hits,
            "core_misses": self.core_misses,
            "layer_hits": self.layer_hits,
            "layer_misses": self.layer_misses,
            "core_cache_size": len(self.core_cache),
            "layer_cache_size": len(self.layer_cache),
        }


def rank_loads(probabilities_nle: np.ndarray, deployments: Sequence[Deployment], homes_n: np.ndarray, top_k: int) -> np.ndarray:
    """Admission proxy ``[N, C, L, W]``: expected per-rank assignment loads of
    requests with per-layer expert probabilities under each cluster's deployment."""

    p = np.asarray(probabilities_nle, dtype=np.float64)
    h = np.asarray(homes_n, dtype=np.int64)
    if not deployments:
        raise ValueError("at least one deployment is required")
    L, E, W = deployments[0].hosts.shape
    if p.ndim != 3 or p.shape[1:] != (L, E) or h.shape != (len(p),):
        raise ValueError("prediction input shape mismatch")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(-1), 1.0, atol=1e-5):
        raise ValueError("invalid normalized probability input")
    if len(h) and (h.min() < 0 or h.max() >= W):
        raise ValueError("invalid prediction home")
    out = np.zeros((len(p), len(deployments), L, W), dtype=np.float64)
    for c, d in enumerate(deployments):
        for home in range(W):
            sel = np.flatnonzero(h == home)
            if len(sel):
                out[sel, c] = np.einsum("nle,lew->nlw", p[sel], d.fractions[:, :, home, :]) * top_k
    return out


__all__ = ["CachedStepScorer", "rank_loads"]
