"""Compiled twins of the per-step routing and its lowering to per-rank work.

The replay prices tens of thousands of steps, so the routing table of
:func:`moeving.runtime.dynamic_routing.route_step` and the counts/traffic it
implies are computed in one numba pass here.  Every function has a NumPy
fallback with the same result, so the package works without numba (slowly).

Lowering vocabulary (the evaluator's work descriptor):

* ``counts[L, E, W]``  assignments of expert ``e`` served on rank ``w``;
* ``traffic[L, W, W]`` rows sent from home ``h`` to rank ``w`` (one row per
  token that has at least one assignment on ``w``, the local diagonal
  included);
* ``dest[L, X, K]``    the rank serving every assignment.
"""

from __future__ import annotations

import numpy as np

from moeving.runtime.dynamic_routing import route_step

try:  # pragma: no cover - exercised through the public functions
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def wrap(fn):
            return fn

        return wrap


@njit(cache=True)
def _lower_dynamic(routes, homes, owners, hosts, want_dest):
    L, N, K = routes.shape
    E = owners.shape[1]
    W = hosts.shape[2]
    counts = np.zeros((L, E, W), dtype=np.int64)
    traffic = np.zeros((L, W, W), dtype=np.int64)
    dest = np.zeros((L, N, K), dtype=np.int16)
    copies = np.zeros(E, dtype=np.int64)
    etot = np.zeros(E, dtype=np.int64)
    load = np.zeros(W, dtype=np.int64)
    mask = np.zeros(N, dtype=np.int64)
    keys = np.zeros(E, dtype=np.int64)
    for l in range(L):
        for e in range(E):
            c = 0
            for w in range(W):
                c += hosts[l, e, w]
            copies[e] = c
            etot[e] = 0
        for w in range(W):
            load[w] = 0
        for t in range(N):
            mask[t] = 0
        # pass 1: single-copy experts are pinned to their owner
        for t in range(N):
            for k in range(K):
                e = routes[l, t, k]
                etot[e] += 1
                if copies[e] == 1:
                    d = owners[l, e]
                    counts[l, e, d] += 1
                    load[d] += 1
                    mask[t] |= 1 << d
                    dest[l, t, k] = d
        # pass 2: replicated experts, heaviest first (ties by expert id)
        for e in range(E):
            keys[e] = etot[e] * E + (E - 1 - e)
        order = np.argsort(-keys)
        for oi in range(E):
            e = order[oi]
            if copies[e] <= 1 or etot[e] == 0:
                continue
            for t in range(N):
                h = homes[t]
                for k in range(K):
                    if routes[l, t, k] != e:
                        continue
                    best = -1
                    bestload = 0
                    for w in range(W):
                        if not hosts[l, e, w]:
                            continue
                        lw = load[w]
                        if best < 0 or lw < bestload or (lw == bestload and w == h and best != h):
                            best = w
                            bestload = lw
                    counts[l, e, best] += 1
                    load[best] += 1
                    mask[t] |= 1 << best
                    dest[l, t, k] = best
        for t in range(N):
            h = homes[t]
            m = mask[t]
            for w in range(W):
                if m & (1 << w):
                    traffic[l, h, w] += 1
    return counts, traffic, dest


@njit(cache=True)
def _lower_dest(routes, homes, dest, num_experts, world_size):
    L, N, K = routes.shape
    counts = np.zeros((L, num_experts, world_size), dtype=np.int64)
    traffic = np.zeros((L, world_size, world_size), dtype=np.int64)
    mask = np.zeros(N, dtype=np.int64)
    for l in range(L):
        for t in range(N):
            mask[t] = 0
        for t in range(N):
            for k in range(K):
                d = dest[l, t, k]
                counts[l, routes[l, t, k], d] += 1
                mask[t] |= 1 << d
        for t in range(N):
            h = homes[t]
            m = mask[t]
            for w in range(world_size):
                if m & (1 << w):
                    traffic[l, h, w] += 1
    return counts, traffic


@njit(cache=True)
def _dest_from_fractions(routes, homes, owners, hosts, fractions):
    L, N, K = routes.shape
    E = owners.shape[1]
    W = hosts.shape[2]
    dest = np.zeros((L, N, K), dtype=np.int16)
    totals = np.zeros((E, W), dtype=np.int64)
    seen = np.zeros((E, W), dtype=np.int64)
    copies = np.zeros(E, dtype=np.int64)
    for l in range(L):
        for e in range(E):
            c = 0
            for w in range(W):
                c += hosts[l, e, w]
                totals[e, w] = 0
                seen[e, w] = 0
            copies[e] = c
        for t in range(N):
            h = homes[t]
            for k in range(K):
                totals[routes[l, t, k], h] += 1
        for t in range(N):
            h = homes[t]
            for k in range(K):
                e = routes[l, t, k]
                dst = owners[l, e]
                if copies[e] > 1:
                    q = (seen[e, h] + 0.5) / totals[e, h]
                    cdf = 0.0
                    for w in range(W):
                        cdf += fractions[l, e, h, w]
                        if q < cdf or w == W - 1:
                            dst = w
                            break
                seen[e, h] += 1
                dest[l, t, k] = dst
    return dest


def _prepare(routes_lxk, home_x, owners_le, hosts_lew):
    routes = np.ascontiguousarray(routes_lxk, dtype=np.int64)
    homes = np.ascontiguousarray(home_x, dtype=np.int64)
    owners = np.ascontiguousarray(owners_le, dtype=np.int64)
    hosts = np.ascontiguousarray(hosts_lew, dtype=np.bool_)
    if routes.ndim != 3 or homes.shape != (routes.shape[1],):
        raise ValueError("routes must be [layers, tokens, top_k] with one home per token")
    if owners.shape != hosts.shape[:2] or routes.shape[0] != owners.shape[0]:
        raise ValueError("owners/hosts geometry does not match the routes")
    if hosts.shape[2] > 62:
        raise ValueError("the compiled lowering supports at most 62 ranks")
    return routes, homes, owners, hosts


def lower_dest(routes_lxk, home_x, dest_lxk, num_experts: int, world_size: int) -> tuple[np.ndarray, np.ndarray]:
    """``(counts[L, E, W], traffic[L, W, W])`` implied by an explicit destination table."""

    routes = np.ascontiguousarray(routes_lxk, dtype=np.int64)
    homes = np.ascontiguousarray(home_x, dtype=np.int64)
    dest = np.ascontiguousarray(dest_lxk, dtype=np.int64)
    if dest.shape != routes.shape:
        raise ValueError("dest must have the routes' shape")
    if HAS_NUMBA:
        return _lower_dest(routes, homes, dest, int(num_experts), int(world_size))
    L, X, K = routes.shape
    counts = np.zeros((L, num_experts, world_size), dtype=np.int64)
    traffic = np.zeros((L, world_size, world_size), dtype=np.int64)
    for l in range(L):
        np.add.at(counts[l], (routes[l].reshape(-1), dest[l].reshape(-1)), 1)
        hit = np.zeros((X, world_size), dtype=bool)
        hit[np.repeat(np.arange(X), K), dest[l].reshape(-1)] = True
        np.add.at(traffic[l], (np.repeat(homes, world_size)[hit.reshape(-1)], np.tile(np.arange(world_size), X)[hit.reshape(-1)]), 1)
    return counts, traffic


def route_step_fast(routes_lxk, home_x, owners_le, hosts_lew) -> np.ndarray:
    """Compiled :func:`route_step` (bit-identical to the NumPy reference)."""

    routes, homes, owners, hosts = _prepare(routes_lxk, home_x, owners_le, hosts_lew)
    if not HAS_NUMBA:
        return route_step(routes, homes, owners, hosts)
    return _lower_dynamic(routes, homes, owners, hosts, True)[2]


def lower_dynamic(routes_lxk, home_x, owners_le, hosts_lew, *, want_dest: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Route one step and lower it: ``(counts, traffic, dest or None)``.

    Single-copy experts go to their owner; replicated experts are routed by
    the runtime's per-step rule (heaviest first, least-loaded copy, home on
    ties).  The counts and traffic are exactly what the evaluator's placement
    state produces for the same deployment.
    """

    routes, homes, owners, hosts = _prepare(routes_lxk, home_x, owners_le, hosts_lew)
    if HAS_NUMBA:
        counts, traffic, dest = _lower_dynamic(routes, homes, owners, hosts, bool(want_dest))
        return counts, traffic, (dest if want_dest else None)
    dest = route_step(routes, homes, owners, hosts)
    counts, traffic = lower_dest(routes, homes, dest, owners.shape[1], hosts.shape[2])
    return counts, traffic, (dest if want_dest else None)


def dest_from_fractions(routes_lxk, home_x, owners_le, hosts_lew, fractions_lehw) -> np.ndarray:
    """Destinations under a static split table (tokens of one ``(layer, expert,
    home)`` group are assigned in arrival order by the cumulative fractions)."""

    routes, homes, owners, hosts = _prepare(routes_lxk, home_x, owners_le, hosts_lew)
    fractions = np.ascontiguousarray(fractions_lehw, dtype=np.float64)
    L, E, W = hosts.shape
    if fractions.shape != (L, E, W, W):
        raise ValueError("fractions must have shape [layers, experts, home, destination]")
    if HAS_NUMBA:
        return _dest_from_fractions(routes, homes, owners, hosts, fractions)
    X, K = routes.shape[1], routes.shape[2]
    dest = np.zeros((L, X, K), dtype=np.int16)
    copies = hosts.sum(axis=2)
    for l in range(L):
        flat = routes[l].reshape(-1)
        home_flat = np.repeat(homes, K)
        totals = np.zeros((E, W), dtype=np.int64)
        np.add.at(totals, (flat, home_flat), 1)
        seen = np.zeros((E, W), dtype=np.int64)
        out = owners[l][flat].astype(np.int16)
        for i in range(flat.size):
            e, h = int(flat[i]), int(home_flat[i])
            if copies[l, e] > 1:
                q = (seen[e, h] + 0.5) / totals[e, h]
                cdf = np.cumsum(fractions[l, e, h])
                cdf[-1] = max(cdf[-1], q + 1.0)
                out[i] = int(np.searchsorted(cdf, q, side="right"))
            seen[e, h] += 1
        dest[l] = out.reshape(X, K)
    return dest


__all__ = ["HAS_NUMBA", "dest_from_fractions", "lower_dest", "lower_dynamic", "route_step_fast"]
