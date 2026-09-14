"""Compiled twin of the Exact port-equal-share release/completion calendar.

The reference remains ``solve_exact_port_fluid``. This is NOT another WPF
approximation: it preserves releases, hierarchical shares, the two sequential
divisions per offer, completion tolerances and repr-order bottleneck ties.
Only the implementation changes: graph keys are indexed once, then numerical
arrays replace per-event dictionaries, sets and repr calls. No fastmath.

Unsupported policies are refused, rather than silently mapped to equal share.
The Python reporting/judge path is deliberately not replaced by this module.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numba import njit

from moeving.evaluator.comm.port_resource_graph import ResourceGraphPortFluidA2ACompletion
from moeving.evaluator.comm.ready_time import (
    PhaseCompletion,
    _validate_phase_inputs,
    traffic_regime,
)


@njit(cache=True)
def _exact_calendar(payload, starts, pending, lengths, resources, groups, capacities, group_slots):
    """Verbatim event arithmetic of solve_exact_port_fluid, using packed indices."""
    count = len(payload)
    remaining = payload.copy()
    active = np.zeros(count, dtype=np.bool_)
    finishes = np.full(count, -1.0)
    bottleneck = np.full(count, -1, dtype=np.int64)
    rates = np.zeros(count)
    members = np.zeros((len(capacities), group_slots), dtype=np.int64)
    active_groups = np.zeros(len(capacities), dtype=np.int64)
    if count == 0:
        return finishes, bottleneck, 0, 0
    cursor = 0
    n_active = 0
    n_done = 0
    now = starts[pending[0]]
    events = 0
    intervals = 0
    tolerance = 1e-10
    while n_done < count:
        released = False
        while cursor < count and starts[pending[cursor]] <= now + tolerance:
            active[pending[cursor]] = True
            n_active += 1
            cursor += 1
            released = True
        if released:
            events += 1
        if n_active == 0:
            if cursor >= count:
                raise RuntimeError("port-fluid calendar stalled with unfinished flows")
            now = starts[pending[cursor]]
            continue

        members[:, :] = 0
        active_groups[:] = 0
        for f in range(count):
            if not active[f]:
                continue
            for p in range(lengths[f]):
                k, g = resources[f, p], groups[f, p]
                if members[k, g] == 0:
                    active_groups[k] += 1
                members[k, g] += 1
        next_finish = np.inf
        for f in range(count):
            if not active[f]:
                continue
            best = np.inf
            winner = -1
            for p in range(lengths[f]):
                k, g = resources[f, p], groups[f, p]
                # Do not combine the two divisions: matches the Python offer.
                offer = capacities[k] / active_groups[k] / members[k, g]
                if offer < best or (offer == best and k < winner):
                    best, winner = offer, k
            rates[f] = best
            bottleneck[f] = winner
            next_finish = min(next_finish, remaining[f] / best)
        next_release = np.inf
        if cursor < count:
            next_release = max(0.0, starts[pending[cursor]] - now)
        delta = min(next_release, next_finish)
        if delta < -tolerance or not np.isfinite(delta):
            raise RuntimeError("port-fluid calendar produced an invalid event delta")
        delta = max(0.0, delta)
        if delta <= tolerance and next_release <= tolerance:
            now = starts[pending[cursor]]
            continue

        intervals += 1
        for f in range(count):
            if active[f]:
                remaining[f] = max(0.0, remaining[f] - rates[f] * delta)
        now += delta
        completed = False
        for f in range(count):
            if active[f] and remaining[f] <= tolerance * max(1.0, payload[f]):
                remaining[f] = 0.0
                finishes[f] = now
                active[f] = False
                n_active -= 1
                n_done += 1
                completed = True
        if completed:
            events += 1
    return finishes, bottleneck, events, intervals


class NumbaExactPortFluidA2ACompletion:
    """Exact equal-share phase adapter with an immutable, pre-indexed graph."""

    def __init__(self, reference: ResourceGraphPortFluidA2ACompletion, *, emit_details: bool = False):
        if reference.policy != "port_equal_share" or reference.fixed_iterations is not None:
            raise ValueError("compiled Exact requires an exact port_equal_share reference")
        self.reference = reference
        self._capacity_snapshot = dict(reference.capacity_bytes_per_ns)
        self.emit_details = emit_details
        self.world = len(reference.path_uses_sd)
        self.name = reference.name  # mathematics/model identity has not changed
        self.resources = tuple(sorted(reference.capacity_bytes_per_ns, key=repr))
        index = {key: i for i, key in enumerate(self.resources)}
        self.capacities = np.array([reference.capacity_bytes_per_ns[k] for k in self.resources], dtype=np.float64)
        # Pair order equals the reference's lexicographic flow-id order.
        self.pairs = tuple(sorted(((s, d) for s in range(self.world) for d in range(self.world) if s != d),
                                  key=lambda sd: f"s{sd[0]}-d{sd[1]}"))
        self.src = np.array([s for s, _ in self.pairs], dtype=np.int64)
        self.dst = np.array([d for _, d in self.pairs], dtype=np.int64)
        paths = [reference.path_uses_sd[s][d] for s, d in self.pairs]
        width = max((len(p) for p in paths), default=1)
        self.lengths = np.array([len(p) for p in paths], dtype=np.int64)
        self.path_res = np.full((len(paths), width), -1, dtype=np.int64)
        self.path_groups = np.full((len(paths), width), -1, dtype=np.int64)
        group_index = {}
        groups_per_resource = [0] * len(self.resources)
        for f, path in enumerate(paths):
            if len({use.resource for use in path}) != len(path):
                raise ValueError("a flow path must not contain one resource twice")
            for p, use in enumerate(path):
                k = index[use.resource]
                key = (k, use.share_group)
                if key not in group_index:
                    group_index[key] = groups_per_resource[k]
                    groups_per_resource[k] += 1
                self.path_res[f, p] = k
                self.path_groups[f, p] = group_index[key]
        self.group_slots = max(groups_per_resource, default=1)
        self.latency = np.array([0.0 if reference.path_latency_ns_sd is None else reference.path_latency_ns_sd[s][d]
                                 for s, d in self.pairs], dtype=np.float64)
        # Compilation/setup occurs once in the parent before it forks workers.
        self.complete(np.zeros(self.world), np.ones((self.world, self.world), dtype=np.int64), 1)

    def complete(self, release_ns_r: Sequence[float], rows_sr: Sequence[Sequence[int]], row_bytes: int,
                 *, phase: str = "dispatch", layer: int = 0) -> PhaseCompletion:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        if len(release) != self.world:
            raise ValueError("resource graph endpoint count does not match phase")
        if phase not in ("dispatch", "combine"):
            raise ValueError("phase must be dispatch or combine")
        if layer < 0:
            raise ValueError("layer must be >= 0")
        # Preserve Python's nonfinite-release/max behavior and arbitrary-integer
        # payload support outside the packed finite-input domain.
        largest = max(max(row) for row in rows)
        if (not np.isfinite(release).all() or largest > np.iinfo(np.int64).max
                or largest * row_bytes > np.iinfo(np.int64).max):
            return self.reference.complete(release, rows, row_bytes, phase=phase, layer=layer)
        if self.reference.capacity_bytes_per_ns != self._capacity_snapshot:
            raise ValueError("resource capacities changed after compilation; rebuild the adapter")
        q_rows = np.asarray(rows, dtype=np.int64)[self.src, self.dst]
        present = np.flatnonzero(q_rows > 0)
        src, dst = self.src[present], self.dst[present]
        payload = (q_rows[present] * row_bytes).astype(np.float64)
        rel = np.asarray(release, dtype=np.float64)
        startup = self.reference.active_startup_ns if len(present) else 0.0
        starts = (rel[src] + self.reference.receiver_gate_eta * np.maximum(0.0, rel[dst] - rel[src])
                  + startup + self.latency[present])
        if not np.isfinite(starts).all() or np.any(starts < 0):
            raise ValueError("release_ns must be finite and >= 0")
        pending = np.argsort(starts, kind="stable")
        finishes, bottleneck, events, intervals = _exact_calendar(
            payload, starts, pending, self.lengths[present], self.path_res[present], self.path_groups[present],
            self.capacities, self.group_slots,
        )
        tx = list(release)
        rx = list(release)
        suffix = [None] * self.world
        # present and hence iteration here retain sorted flow-id order for ties.
        ids = [f"l{layer}-{phase}-s{s}-d{d}" for s, d in zip(src, dst, strict=True)]
        for f, (s, d) in enumerate(zip(src, dst, strict=True)):
            finish = float(finishes[f])
            tx[s] = max(tx[s], finish)
            if finish >= rx[d]:
                rx[d] = finish
                suffix[d] = {"source": int(s), "flow_id": ids[f], "finish_ns": finish}
        done = tuple(max(release[r], tx[r], rx[r]) if self.reference.completion_contract == "collective_full"
                     else max(release[r], rx[r]) for r in range(self.world))
        details = {"model": self.name, "implementation": "numba_exact_port_equal_share_v1",
                   "evaluation_path": "exact_release_completion_calendar", "event_queue": True,
                   "event_count": events, "interval_count": intervals, "flow_count": len(present)}
        if self.emit_details:
            details.update(
                flow_done_ns_by_id={key: float(finishes[f]) for f, key in enumerate(ids)},
                flow_release_ns_by_id={key: float(starts[f]) for f, key in enumerate(ids)},
                bottleneck_resource_by_id={key: repr(self.resources[bottleneck[f]]) for f, key in enumerate(ids)},
            )
        return PhaseCompletion(done_ns_r=done, tx_done_ns_r=tuple(tx), source_share_done_ns_r=tuple(tx),
                               rx_done_ns_r=tuple(rx), regime=traffic_regime(rows),
                               critical_rx_suffix_r=tuple(suffix), details=details)
