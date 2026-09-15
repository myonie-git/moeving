"""Replica placement state: expert copies plus per-assignment routing.

Generalizes ``PlacementState``: an expert may hold copies on several ranks and
every (layer, token, assignment) is routed to exactly one copy — with **free
per-copy loads** (one copy may serve 10 tokens and another 20; the split is a
first-class decision, per the 2026-08-27 ruling).

The incremental bookkeeping is unchanged in spirit: ``hits[t][r]`` still means
"how many of token t's assignments land on rank r", so traffic dedup and the
scorer's query surface (``positive_counts`` / ``received_rows`` /
``resident_slots`` / ``traffic_lww``) keep their exact single-copy semantics.
State mutations are pure integer bookkeeping and never touch the Core, so the
calibrated resident-slot support is only consulted when a layer is scored.
"""

from __future__ import annotations

import numpy as np

from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.placement_state import LOWERING_CONTRACT
from moeving.evaluator.work import MappedStepWork


class ReplicaPlacementState:
    """Copies + assignment routing with O(moved assignments) updates."""

    def __init__(
        self,
        trace: RoutedStepTrace,
        owners_le: np.ndarray,
        *,
        slot_cap_per_rank: int,
    ) -> None:
        owners = np.array(owners_le, dtype=np.int64, copy=True)
        if owners.shape != (trace.num_layers, trace.num_experts):
            raise ValueError("owners_le must have shape [layers, experts]")
        if owners.min() < 0 or owners.max() >= trace.world_size:
            raise ValueError("owners_le contains an out-of-range rank")
        if slot_cap_per_rank <= 0:
            raise ValueError("slot_cap_per_rank must be positive")
        self.trace = trace
        self.slot_cap_per_rank = int(slot_cap_per_rank)
        layers, experts, world = trace.num_layers, trace.num_experts, trace.world_size

        # per-assignment routing, aligned with routes[layer].ravel()
        self.route_flat_l = [
            owners[layer][trace.routes_lxk[layer].ravel()].astype(np.int16)
            for layer in range(layers)
        ]
        self.hosts_lew = np.zeros((layers, experts, world), dtype=bool)
        self.hosts_lew[
            np.repeat(np.arange(layers), experts),
            np.tile(np.arange(experts), layers),
            owners.ravel(),
        ] = True
        self.routed_lew = np.zeros((layers, experts, world), dtype=np.int64)
        self.routed_lew[
            np.repeat(np.arange(layers), experts),
            np.tile(np.arange(experts), layers),
            owners.ravel(),
        ] = trace.n_le.ravel()
        self.resident_lw = self.hosts_lew.sum(axis=1).astype(np.int64)

        self.hits_lxw = np.zeros(
            (layers, trace.num_tokens, world), dtype=np.int16
        )
        self.traffic_lww = np.zeros((layers, world, world), dtype=np.int64)
        for layer in range(layers):
            hits, traffic = self.rebuild_layer(layer)
            self.hits_lxw[layer] = hits
            self.traffic_lww[layer] = traffic

    # ------------------------------------------------------------ scorer API
    def positive_counts(self, layer: int, rank: int) -> tuple[int, ...]:
        counts = self.routed_lew[layer, :, rank]
        return tuple(int(value) for value in counts[counts > 0])

    def received_rows(self, layer: int, rank: int) -> int:
        return int(self.traffic_lww[layer][:, rank].sum())

    def resident_slots(self, layer: int) -> tuple[int, ...]:
        return tuple(int(value) for value in self.resident_lw[layer])

    # ------------------------------------------------------------- mutations
    def has_host(self, layer: int, expert: int, rank: int) -> bool:
        return bool(self.hosts_lew[layer, expert, rank])

    def add_host(self, layer: int, expert: int, rank: int) -> None:
        if self.hosts_lew[layer, expert, rank]:
            raise ValueError("rank already hosts this expert")
        self.hosts_lew[layer, expert, rank] = True
        self.resident_lw[layer, rank] += 1

    def remove_host(self, layer: int, expert: int, rank: int) -> None:
        if not self.hosts_lew[layer, expert, rank]:
            raise ValueError("rank does not host this expert")
        if self.routed_lew[layer, expert, rank]:
            raise ValueError("cannot remove a host that still serves assignments")
        if int(self.hosts_lew[layer, expert].sum()) == 1:
            raise ValueError("an expert needs at least one host")
        self.hosts_lew[layer, expert, rank] = False
        self.resident_lw[layer, rank] -= 1

    def route_positions(self, layer: int, expert: int) -> np.ndarray:
        """Current destination rank per assignment position of the expert."""

        slots = self.trace.assignment_slots_of(layer, expert)
        return self.route_flat_l[layer][slots].astype(np.int64)

    def reroute(
        self, layer: int, expert: int, positions: np.ndarray, dst: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Route the given assignment positions of ``expert`` to ``dst``.

        Returns ``(positions, previous_ranks)`` for :meth:`reroute_back`.
        Positions index into ``trace.tokens_of(layer, expert)``.
        """

        if not self.hosts_lew[layer, expert, dst]:
            raise ValueError("destination rank does not host this expert")
        positions = np.asarray(positions, dtype=np.int64)
        slots = self.trace.assignment_slots_of(layer, expert)[positions]
        old = self.route_flat_l[layer][slots].astype(np.int64)
        moving = old != dst
        positions, slots, old = positions[moving], slots[moving], old[moving]
        if len(positions) == 0:
            return positions, old
        tokens = self.trace.tokens_of(layer, expert)[positions]
        homes = self.trace.home_x[tokens]
        hits = self.hits_lxw[layer]
        traffic = self.traffic_lww[layer]

        hits[tokens, old] -= 1
        went_dark = hits[tokens, old] == 0
        if went_dark.any():
            np.add.at(traffic, (homes[went_dark], old[went_dark]), -1)
        lit_up = hits[tokens, dst] == 0
        if lit_up.any():
            np.add.at(traffic, (homes[lit_up], dst), 1)
        hits[tokens, dst] += 1

        for rank in np.unique(old):
            self.routed_lew[layer, expert, rank] -= int((old == rank).sum())
        self.routed_lew[layer, expert, dst] += len(positions)
        self.route_flat_l[layer][slots] = dst
        return positions, old

    def reroute_back(
        self, layer: int, expert: int, positions: np.ndarray, old_ranks: np.ndarray
    ) -> None:
        for rank in np.unique(old_ranks):
            self.reroute(layer, expert, positions[old_ranks == rank], int(rank))

    def install_layer(self, layer: int, hosts_ew: np.ndarray, route_flat: np.ndarray) -> None:
        """Overwrite one layer's copies and assignment table (e.g. from a saved plan)."""

        trace = self.trace
        hosts = np.asarray(hosts_ew, dtype=bool)
        flat = np.asarray(route_flat, dtype=np.int64).ravel()
        if hosts.shape != (trace.num_experts, trace.world_size):
            raise ValueError("hosts_ew must have shape [experts, world]")
        if flat.shape != (trace.num_tokens * trace.top_k,):
            raise ValueError("route_flat must have tokens * top_k entries")
        routes = trace.routes_lxk[layer].ravel()
        if not hosts[routes, flat].all():
            raise ValueError("route_flat sends an assignment to a rank without a copy")
        self.hosts_lew[layer] = hosts
        self.route_flat_l[layer] = flat.astype(np.int16)
        routed = np.zeros((trace.num_experts, trace.world_size), dtype=np.int64)
        np.add.at(routed, (routes, flat), 1)
        self.routed_lew[layer] = routed
        self.resident_lw[layer] = hosts.sum(axis=0).astype(np.int64)
        hits, traffic = self.rebuild_layer(layer)
        self.hits_lxw[layer] = hits
        self.traffic_lww[layer] = traffic

    # ----------------------------------------------------------- validation
    def rebuild_layer(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        trace = self.trace
        dest = self.route_flat_l[layer].astype(np.int64).reshape(
            trace.num_tokens, trace.top_k
        )
        hits = np.zeros((trace.num_tokens, trace.world_size), dtype=np.int16)
        np.add.at(
            hits,
            (np.repeat(np.arange(trace.num_tokens), trace.top_k), dest.ravel()),
            1,
        )
        traffic = np.zeros((trace.world_size, trace.world_size), dtype=np.int64)
        np.add.at(traffic, trace.home_x, (hits > 0).astype(np.int64))
        return hits, traffic

    def verify_layer(self, layer: int) -> None:
        hits, traffic = self.rebuild_layer(layer)
        if not np.array_equal(self.hits_lxw[layer], hits):
            raise AssertionError(f"hits drifted at layer {layer}")
        if not np.array_equal(self.traffic_lww[layer], traffic):
            raise AssertionError(f"traffic drifted at layer {layer}")
        flat = self.route_flat_l[layer].astype(np.int64)
        routes = self.trace.routes_lxk[layer].ravel()
        for expert in range(self.trace.num_experts):
            mask = routes == expert
            expected = np.bincount(flat[mask], minlength=self.trace.world_size)
            if not np.array_equal(expected, self.routed_lew[layer, expert]):
                raise AssertionError(f"routed counts drifted at {layer}/{expert}")
        if (self.routed_lew[layer] > 0).any(axis=None) and not bool(
            (self.hosts_lew[layer] | (self.routed_lew[layer] == 0)).all()
        ):
            raise AssertionError("assignments routed to a non-host rank")
        if not np.array_equal(
            self.hosts_lew[layer].sum(axis=0), self.resident_lw[layer]
        ):
            raise AssertionError("resident counts drifted")

    def slots_ok(self, layer: int) -> bool:
        return bool((self.resident_lw[layer] <= self.slot_cap_per_rank).all())

    def extra_slots_used(self, layer: int) -> int:
        return int(self.resident_lw[layer].sum()) - self.trace.num_experts

    # -------------------------------------------------------------- lowering
    def to_work(self, mapping_id: str) -> MappedStepWork:
        trace = self.trace
        dispatch = self.traffic_lww
        combine = dispatch.transpose(0, 2, 1)
        slots = tuple(
            tuple(int(v) for v in self.resident_lw[layer])
            for layer in range(trace.num_layers)
        )
        return MappedStepWork(
            mapping_id=mapping_id,
            workload_fingerprint=trace.fingerprint,
            assignments_lre=self.routed_lew.transpose(0, 2, 1).tolist(),
            dispatch_rows_lsd=dispatch.tolist(),
            combine_rows_lsd=combine.tolist(),
            resident_slots_lr=slots,
            lowering_contract=LOWERING_CONTRACT,
        )
