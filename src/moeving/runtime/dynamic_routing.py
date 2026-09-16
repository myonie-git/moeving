"""Per-step routing of replicated experts (the runtime's token-assignment table).

A deployment with replicas needs, at every step, a destination rank for each
(token, expert) assignment.  Tokens of single-copy experts go to the owner.
Replicated experts are handled heaviest first; each of their tokens goes to
the least-loaded resident copy, preferring the token's home rank on ties.
The same table drives the simulation and the hardware replay, so both apply
one assignment.  This is the NumPy reference; :mod:`moeving.runtime` binds a
compiled twin when numba is installed (bit-identical, see the unit tests).
"""

from __future__ import annotations

import numpy as np


def route_step(routes_lxk: np.ndarray, home_x: np.ndarray, owners_le: np.ndarray, hosts_lew: np.ndarray) -> np.ndarray:
    """``dest[L, X, K]``: the rank serving every assignment of the step."""

    routes = np.asarray(routes_lxk, dtype=np.int64)
    homes = np.asarray(home_x, dtype=np.int64)
    owners = np.asarray(owners_le, dtype=np.int64)
    hosts = np.asarray(hosts_lew, dtype=bool)
    L, X, K = routes.shape
    E, W = hosts.shape[1], hosts.shape[2]
    dest = np.empty((L, X, K), dtype=np.int16)
    copies = hosts.sum(axis=2)  # [L, E]
    for l in range(L):
        load = np.zeros(W, dtype=np.int64)
        flat = routes[l].reshape(-1)
        counts = np.bincount(flat, minlength=E)
        single = copies[l] == 1
        # single-copy experts first: every assignment goes to the owner
        dst_flat = owners[l][flat].astype(np.int16)
        single_mask = single[flat]
        load += np.bincount(dst_flat[single_mask].astype(np.int64), minlength=W)
        # replicated experts, heaviest first; each assignment to the least-loaded host
        replicated = np.flatnonzero(~single)
        for e in replicated[np.argsort(-counts[replicated], kind="stable")]:
            residents = np.flatnonzero(hosts[l, e])
            positions = np.flatnonzero(flat == e)
            for pos in positions:
                home = homes[pos // K]
                best = residents[0]
                best_load = load[best]
                for r in residents[1:]:
                    if load[r] < best_load or (load[r] == best_load and r == home and best != home):
                        best, best_load = r, load[r]
                dst_flat[pos] = best
                load[best] += 1
        dest[l] = dst_flat.reshape(X, K)
    return dest


def fractions_from_dest(routes_lxk: np.ndarray, home_x: np.ndarray, dest_lxk: np.ndarray, hosts_lew: np.ndarray) -> np.ndarray:
    """Static routing fractions ``[L, E, home, dst]`` implied by a destination table."""

    routes = np.asarray(routes_lxk, dtype=np.int64)
    homes = np.asarray(home_x, dtype=np.int64)
    dest = np.asarray(dest_lxk, dtype=np.int64)
    hosts = np.asarray(hosts_lew, dtype=bool)
    L, E, W = hosts.shape
    X, K = routes.shape[1], routes.shape[2]
    counts = np.zeros((L, E, W, W), dtype=np.float64)
    home_lxk = np.broadcast_to(homes[None, :, None], (L, X, K))
    np.add.at(counts, (np.repeat(np.arange(L), X * K), routes.reshape(-1), home_lxk.reshape(-1), dest.reshape(-1)), 1.0)
    totals = counts.sum(axis=-1, keepdims=True)
    fractions = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    # homes without observed traffic route equally to the resident copies
    equal = hosts[:, :, None, :].astype(np.float64)
    equal = equal / equal.sum(axis=-1, keepdims=True)
    unseen = totals[..., 0] == 0
    fractions[unseen] = np.broadcast_to(equal, fractions.shape)[unseen]
    return fractions


__all__ = ["fractions_from_dest", "route_step"]
