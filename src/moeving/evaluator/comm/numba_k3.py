"""Numba lowering of the grouped Fast-WPF K3 phase model.

The PCIe binding prices Dispatch/Combine with the resource-graph port-fluid
model (``ResourceGraphPortFluidA2ACompletion``).  Its pure-Python grouped K3
solver costs ~4-5 ms per phase on an 8-rank NUMA graph, which is two orders
of magnitude too slow for the candidate loop of the M1 kernel (two phase
evaluations per candidate swap).  This module re-implements *the same*
algorithm on flat arrays with numba:

* identical flow enumeration and flow release lowering
  (``release[src] + eta*max(0, release[dst]-release[src]) + startup + latency``),
* identical grouped occupancy prefix (integral of ``active groups *
  active flows in the flow's own group`` over the flow lifetime),
* identical Jacobi update, tie-break (capacity/contention, then ``repr``
  order of the resource key) and fixed iteration budget,
* identical rank aggregation (``max(release, tx_done, rx_done)`` under the
  ``collective_full`` contract, ``>=`` latest-incoming rule for the RX witness).

Floating-point operations are issued in the same order as the reference so the
two agree to the last bit on the same inputs; ``tests`` compare them on random
and real traffic matrices.  The class is built *from* a reference model so the
resource graph, capacities and share groups can never drift apart.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numba import njit

from moeving.evaluator.comm.port_resource_graph import (
    ResourceGraphPortFluidA2ACompletion,
)
from moeving.evaluator.comm.ready_time import PhaseCompletion

__all__ = ["NumbaGroupedK3A2ACompletion"]


@njit(cache=True)
def _bisect_right(times: np.ndarray, count: int, value: float) -> int:
    lo = 0
    hi = count
    while lo < hi:
        mid = (lo + hi) // 2
        if value < times[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


@njit(cache=True)
def _k3_solve(
    n_flows: int,
    f_q: np.ndarray,
    f_rel: np.ndarray,
    f_plen: np.ndarray,
    f_res: np.ndarray,
    f_grp: np.ndarray,
    cap: np.ndarray,
    n_groups: np.ndarray,
    iterations: int,
    duration: np.ndarray,
    change: np.ndarray,
    bottleneck: np.ndarray,
) -> None:
    """Grouped Fast-WPF fixed-iteration solve on flat arrays (in place)."""

    n_res = cap.shape[0]
    p_max = f_res.shape[1]
    # Incidence lists per resource.
    inc_count = np.zeros(n_res, dtype=np.int64)
    for f in range(n_flows):
        for p in range(f_plen[f]):
            inc_count[f_res[f, p]] += 1
    inc_max = 0
    for k in range(n_res):
        if inc_count[k] > inc_max:
            inc_max = inc_count[k]
    inc_flow = np.empty((n_res, max(inc_max, 1)), dtype=np.int64)
    inc_grp = np.empty((n_res, max(inc_max, 1)), dtype=np.int64)
    inc_fill = np.zeros(n_res, dtype=np.int64)
    for f in range(n_flows):
        for p in range(f_plen[f]):
            k = f_res[f, p]
            inc_flow[k, inc_fill[k]] = f
            inc_grp[k, inc_fill[k]] = f_grp[f, p]
            inc_fill[k] += 1

    g_max = 0
    for k in range(n_res):
        if n_groups[k] > g_max:
            g_max = n_groups[k]
    ev_cap = 2 * max(inc_max, 1)
    ev_time = np.empty(ev_cap, dtype=np.float64)
    ev_grp = np.empty(ev_cap, dtype=np.int64)
    ev_delta = np.empty(ev_cap, dtype=np.int64)
    u_time = np.empty(ev_cap, dtype=np.float64)
    area_rows = np.empty((ev_cap, max(g_max, 1)), dtype=np.float64)
    cont_rows = np.empty((ev_cap, max(g_max, 1)), dtype=np.float64)
    counts = np.zeros(max(g_max, 1), dtype=np.int64)
    area = np.zeros(max(g_max, 1), dtype=np.float64)
    # Average contention of every (flow, path position).
    averages = np.empty((max(n_flows, 1), p_max), dtype=np.float64)
    completion = np.empty(max(n_flows, 1), dtype=np.float64)
    next_duration = np.empty(max(n_flows, 1), dtype=np.float64)

    # Initialisation: no contention, worst path resource.
    for f in range(n_flows):
        c_min = cap[f_res[f, 0]]
        for p in range(1, f_plen[f]):
            c = cap[f_res[f, p]]
            if c < c_min:
                c_min = c
        duration[f] = f_q[f] / c_min

    for it in range(iterations):
        for f in range(n_flows):
            completion[f] = f_rel[f] + duration[f]
        for k in range(n_res):
            n_k = inc_count[k]
            if n_k == 0:
                continue
            g_k = n_groups[k]
            # Events: (time, group, +1/-1).
            for i in range(n_k):
                f = inc_flow[k, i]
                ev_time[2 * i] = f_rel[f]
                ev_grp[2 * i] = inc_grp[k, i]
                ev_delta[2 * i] = 1
                ev_time[2 * i + 1] = completion[f]
                ev_grp[2 * i + 1] = inc_grp[k, i]
                ev_delta[2 * i + 1] = -1
            n_ev = 2 * n_k
            order = np.argsort(ev_time[:n_ev], kind="mergesort")
            for g in range(g_k):
                counts[g] = 0
                area[g] = 0.0
            active_groups = 0
            n_unique = 0
            previous = ev_time[order[0]]
            j = 0
            while j < n_ev:
                t = ev_time[order[j]]
                delta_ns = t - previous
                for g in range(g_k):
                    area[g] += float(active_groups * counts[g]) * delta_ns
                while j < n_ev and ev_time[order[j]] == t:
                    e = order[j]
                    counts[ev_grp[e]] += ev_delta[e]
                    j += 1
                active_groups = 0
                for g in range(g_k):
                    if counts[g] > 0:
                        active_groups += 1
                u_time[n_unique] = t
                for g in range(g_k):
                    area_rows[n_unique, g] = area[g]
                    cont_rows[n_unique, g] = float(active_groups * counts[g])
                n_unique += 1
                previous = t
            # Queries for every incident flow on this resource.
            for i in range(n_k):
                f = inc_flow[k, i]
                g = inc_grp[k, i]
                # area(completion) - area(release)
                idx = _bisect_right(u_time, n_unique, completion[f]) - 1
                if idx < 0:
                    a_done = 0.0
                else:
                    a_done = area_rows[idx, g] + cont_rows[idx, g] * (
                        completion[f] - u_time[idx]
                    )
                idx = _bisect_right(u_time, n_unique, f_rel[f]) - 1
                if idx < 0:
                    a_rel = 0.0
                else:
                    a_rel = area_rows[idx, g] + cont_rows[idx, g] * (f_rel[f] - u_time[idx])
                contention_area = a_done - a_rel
                value = contention_area / duration[f]
                if value < 1.0:
                    value = 1.0
                # locate path position of resource k for flow f
                for p in range(f_plen[f]):
                    if f_res[f, p] == k:
                        averages[f, p] = value
                        break
        # Jacobi update with the reference tie-break (rate, then repr order
        # of the resource key == resource index here).
        max_change = 0.0
        for f in range(n_flows):
            best_p = 0
            best_rate = cap[f_res[f, 0]] / averages[f, 0]
            best_idx = f_res[f, 0]
            for p in range(1, f_plen[f]):
                rate = cap[f_res[f, p]] / averages[f, p]
                idx_k = f_res[f, p]
                if rate < best_rate or (rate == best_rate and idx_k < best_idx):
                    best_rate = rate
                    best_idx = idx_k
                    best_p = p
            k = f_res[f, best_p]
            next_duration[f] = f_q[f] * averages[f, best_p] / cap[k]
            bottleneck[f] = k
            denom = duration[f]
            if denom < 1e-12:
                denom = 1e-12
            rel = abs(next_duration[f] - duration[f]) / denom
            if rel > max_change:
                max_change = rel
        change[it] = max_change
        for f in range(n_flows):
            duration[f] = next_duration[f]


@njit(cache=True)
def _aggregate(
    n_flows: int,
    order: np.ndarray,
    f_src: np.ndarray,
    f_dst: np.ndarray,
    f_rel: np.ndarray,
    duration: np.ndarray,
    release: np.ndarray,
    collective_full: bool,
    tx_done: np.ndarray,
    rx_done: np.ndarray,
    latest: np.ndarray,
    done: np.ndarray,
) -> None:
    world = release.shape[0]
    for r in range(world):
        tx_done[r] = release[r]
        rx_done[r] = release[r]
        latest[r] = -1
    for i in range(n_flows):
        f = order[i]
        finish = f_rel[f] + duration[f]
        s = f_src[f]
        d = f_dst[f]
        if finish > tx_done[s]:
            tx_done[s] = finish
        if finish >= rx_done[d]:
            rx_done[d] = finish
            latest[d] = f
    for r in range(world):
        value = release[r]
        if collective_full and tx_done[r] > value:
            value = tx_done[r]
        if rx_done[r] > value:
            value = rx_done[r]
        done[r] = value


def _regime(rows: np.ndarray) -> str:
    remote = rows > 0
    np.fill_diagonal(remote, False)
    edges = int(remote.sum())
    if edges == 0:
        return "zero"
    if edges == 1:
        return "single_edge"
    if int(remote.any(axis=1).sum()) == 1:
        return "single_source"
    if int(remote.any(axis=0).sum()) == 1:
        return "single_destination"
    return "multi"


class NumbaGroupedK3A2ACompletion:
    """Drop-in fast twin of a grouped-K3 ``ResourceGraphPortFluidA2ACompletion``.

    Construct it from the reference model so the graph is shared.  ``complete``
    has the same signature and returns the same ``PhaseCompletion`` fields the
    optimizer kernel consumes (``done_ns_r``, ``tx_done_ns_r``,
    ``source_share_done_ns_r``, ``rx_done_ns_r``, ``regime``,
    ``critical_rx_suffix_r``).  ``details`` is kept minimal unless
    ``emit_details`` is set (parity tests).
    """

    def __init__(
        self,
        reference: ResourceGraphPortFluidA2ACompletion,
        *,
        emit_details: bool = False,
    ) -> None:
        if reference.fixed_iterations is None or reference.samples_per_flow is not None:
            raise ValueError("NumbaGroupedK3A2ACompletion requires a grouped fixed-K reference")
        if reference.policy != "port_equal_share":
            raise ValueError("grouped K3 approximates port_equal_share only")
        self.reference = reference
        self.emit_details = bool(emit_details)
        self.iterations = int(reference.fixed_iterations)
        self.eta = float(reference.receiver_gate_eta)
        self.startup = float(reference.active_startup_ns)
        self.collective_full = reference.completion_contract == "collective_full"
        world = len(reference.path_uses_sd)
        self.world = world
        # Resource index = position in repr order (the reference tie-break).
        resources = sorted(reference.capacity_bytes_per_ns, key=repr)
        self._resource_keys = resources
        r_index = {key: i for i, key in enumerate(resources)}
        self.capacity = np.array(
            [float(reference.capacity_bytes_per_ns[key]) for key in resources], dtype=np.float64
        )
        group_index: dict[tuple[int, object], int] = {}
        n_groups = np.zeros(len(resources), dtype=np.int64)
        p_max = max(
            (len(path) for row in reference.path_uses_sd for path in row), default=1
        )
        p_max = max(p_max, 1)
        self.path_len = np.zeros((world, world), dtype=np.int64)
        self.path_res = np.full((world, world, p_max), -1, dtype=np.int64)
        self.path_grp = np.full((world, world, p_max), -1, dtype=np.int64)
        for src, row in enumerate(reference.path_uses_sd):
            for dst, path in enumerate(row):
                self.path_len[src, dst] = len(path)
                for p, use in enumerate(path):
                    k = r_index[use.resource]
                    gkey = (k, use.share_group)
                    if gkey not in group_index:
                        group_index[gkey] = int(n_groups[k])
                        n_groups[k] += 1
                    self.path_res[src, dst, p] = k
                    self.path_grp[src, dst, p] = group_index[gkey]
        self.n_groups = n_groups
        if reference.path_latency_ns_sd is None:
            self.latency = np.zeros((world, world), dtype=np.float64)
        else:
            self.latency = np.array(reference.path_latency_ns_sd, dtype=np.float64)
        # Flow id order used by the reference for the RX witness (sorted ids).
        pairs = [(s, d) for s in range(world) for d in range(world) if s != d]
        ordered = sorted(pairs, key=lambda sd: f"s{sd[0]}-d{sd[1]}")
        self._pair_rank = np.zeros((world, world), dtype=np.int64)
        for rank, (s, d) in enumerate(ordered):
            self._pair_rank[s, d] = rank
        self.name = f"numba_{reference.name}"
        self._warm()

    # ------------------------------------------------------------------ api
    def _warm(self) -> None:
        rows = np.ones((self.world, self.world), dtype=np.int64)
        self.complete(np.zeros(self.world), rows, 1)

    def _solve(self, release_ns_r, rows_sr, row_bytes: int):
        release = np.asarray(release_ns_r, dtype=np.float64)
        rows = np.ascontiguousarray(np.asarray(rows_sr, dtype=np.int64))
        world = self.world
        if release.shape != (world,) or rows.shape != (world, world):
            raise ValueError("phase inputs do not match the resource graph")
        if row_bytes <= 0:
            raise ValueError("row_bytes must be > 0")
        remote = rows.copy()
        np.fill_diagonal(remote, 0)
        src_idx, dst_idx = np.nonzero(remote)
        n_flows = int(src_idx.shape[0])
        startup = self.startup if n_flows else 0.0
        f_src = src_idx.astype(np.int64)
        f_dst = dst_idx.astype(np.int64)
        f_q = remote[f_src, f_dst].astype(np.float64) * float(row_bytes)
        rel_src = release[f_src]
        f_rel = (
            rel_src
            + self.eta * np.maximum(0.0, release[f_dst] - rel_src)
            + startup
            + self.latency[f_src, f_dst]
        )
        f_plen = self.path_len[f_src, f_dst]
        f_res = self.path_res[f_src, f_dst]
        f_grp = self.path_grp[f_src, f_dst]
        duration = np.empty(max(n_flows, 1), dtype=np.float64)
        change = np.zeros(self.iterations, dtype=np.float64)
        bottleneck = np.full(max(n_flows, 1), -1, dtype=np.int64)
        if n_flows:
            _k3_solve(
                n_flows,
                f_q,
                f_rel,
                f_plen,
                f_res,
                f_grp,
                self.capacity,
                self.n_groups,
                self.iterations,
                duration,
                change,
                bottleneck,
            )
        order = np.argsort(self._pair_rank[f_src, f_dst], kind="stable")
        tx_done = np.empty(world)
        rx_done = np.empty(world)
        latest = np.empty(world, dtype=np.int64)
        done = np.empty(world)
        _aggregate(
            n_flows,
            order,
            f_src,
            f_dst,
            f_rel,
            duration,
            release,
            self.collective_full,
            tx_done,
            rx_done,
            latest,
            done,
        )
        return (
            rows, release, n_flows, f_src, f_dst, f_q, f_rel, f_plen, f_res, duration,
            change, bottleneck, tx_done, rx_done, latest, done,
        )

    def flow_witness(self, release_ns_r, rows_sr, row_bytes: int) -> dict:
        """Per-flow view of one phase for resource-directed move generation.

        Returns numpy arrays: ``src``, ``dst``, ``release``, ``done`` and
        ``bottleneck`` (resource index) per flow, per-rank ``done_r`` /
        ``tx_done_r`` / ``rx_done_r``, and ``load_ns`` = busy time of every
        resource (bytes routed through it / capacity) -- the static
        resource-load profile the bottleneck witness is read against.
        """

        (
            rows, release, n_flows, f_src, f_dst, f_q, f_rel, f_plen, f_res, duration,
            _change, bottleneck, tx_done, rx_done, _latest, done,
        ) = self._solve(release_ns_r, rows_sr, row_bytes)
        load = np.zeros(self.capacity.shape[0], dtype=np.float64)
        for p in range(f_res.shape[1] if n_flows else 0):
            mask = f_plen > p
            np.add.at(load, f_res[mask, p], f_q[mask])
        load = load / self.capacity
        return {
            "src": f_src[:n_flows],
            "dst": f_dst[:n_flows],
            "bytes": f_q[:n_flows],
            "release": f_rel[:n_flows],
            "done": (f_rel + duration)[:n_flows],
            "bottleneck": bottleneck[:n_flows],
            "done_r": done,
            "tx_done_r": tx_done,
            "rx_done_r": rx_done,
            "release_r": release,
            "load_ns": load,
            "resource_keys": self._resource_keys,
        }

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        *,
        phase: str = "dispatch",
        layer: int = 0,
    ) -> PhaseCompletion:
        (
            rows, _release, n_flows, f_src, f_dst, _f_q, f_rel, _f_plen, _f_res, duration,
            change, bottleneck, tx_done, rx_done, latest, done,
        ) = self._solve(release_ns_r, rows_sr, row_bytes)
        world = self.world
        suffix = []
        for r in range(world):
            f = int(latest[r])
            if f < 0:
                suffix.append(None)
            else:
                suffix.append(
                    {
                        "source": int(f_src[f]),
                        "flow_id": f"l{layer}-{phase}-s{int(f_src[f])}-d{int(f_dst[f])}",
                        "finish_ns": float(f_rel[f] + duration[f]),
                    }
                )
        details: dict[str, object] = {"model": self.name, "fixed_iterations": self.iterations}
        if self.emit_details:
            details["flow_done_ns_by_id"] = {
                f"l{layer}-{phase}-s{int(f_src[f])}-d{int(f_dst[f])}": float(
                    f_rel[f] + duration[f]
                )
                for f in range(n_flows)
            }
            details["bottleneck_resource_by_id"] = {
                f"l{layer}-{phase}-s{int(f_src[f])}-d{int(f_dst[f])}": repr(
                    self._resource_keys[int(bottleneck[f])]
                )
                for f in range(n_flows)
            }
            details["iteration_max_relative_change"] = tuple(float(v) for v in change)
        tx_tuple = tuple(float(v) for v in tx_done)
        return PhaseCompletion(
            done_ns_r=tuple(float(v) for v in done),
            tx_done_ns_r=tx_tuple,
            source_share_done_ns_r=tx_tuple,
            rx_done_ns_r=tuple(float(v) for v in rx_done),
            regime=_regime(rows),
            critical_rx_suffix_r=tuple(suffix),
            details=details,
        )
