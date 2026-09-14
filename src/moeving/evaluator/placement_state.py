"""Incremental placement state: owners plus exactly-maintained work matrices.

``PlacementState`` keeps, for every layer, the per-token per-rank hit counts
and the dispatch traffic matrix, and updates both in ``O(n_e)`` when one
expert moves.  ``rebuild_layer`` recomputes the same quantities from scratch
so tests can assert the incremental path never drifts.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.work import MappedStepWork

LOWERING_CONTRACT = "legacy_destination_coalesced_a2a_v0"


class MoveUndo(NamedTuple):
    """Token to revert one applied move."""

    layer: int
    expert: int
    src: int
    dst: int


class PlacementState:
    """Owners array plus incrementally-maintained lowering matrices.

    ``resident_mode`` controls the slots handed to the Core selector:

    * ``"equal_capacity"``: every rank always holds ``E / W`` slots (the
      panel contract; moves temporarily changing per-rank expert counts keep
      the selector bucket constant);
    * ``"exact_counts"``: slots equal the number of experts currently owned
      (variable-capacity contract).
    """

    def __init__(
        self,
        trace: RoutedStepTrace,
        owners_le: np.ndarray,
        *,
        resident_mode: str = "equal_capacity",
    ) -> None:
        owners = np.array(owners_le, dtype=np.int64, copy=True)
        if owners.shape != (trace.num_layers, trace.num_experts):
            raise ValueError("owners_le must have shape [layers, experts]")
        if owners.min() < 0 or owners.max() >= trace.world_size:
            raise ValueError("owners_le contains an out-of-range rank")
        if resident_mode not in {"equal_capacity", "exact_counts"}:
            raise ValueError("resident_mode must be equal_capacity or exact_counts")
        if resident_mode == "equal_capacity" and (
            trace.num_experts % trace.world_size
        ):
            raise ValueError("equal_capacity needs E divisible by W")
        self.trace = trace
        self.owners_le = owners
        self.resident_mode = resident_mode
        self.hits_lxw = np.zeros(
            (trace.num_layers, trace.num_tokens, trace.world_size), dtype=np.int16
        )
        self.traffic_lww = np.zeros(
            (trace.num_layers, trace.world_size, trace.world_size), dtype=np.int64
        )
        self.owned_counts_lw = np.zeros(
            (trace.num_layers, trace.world_size), dtype=np.int64
        )
        for layer in range(trace.num_layers):
            hits, traffic = self.rebuild_layer(layer)
            self.hits_lxw[layer] = hits
            self.traffic_lww[layer] = traffic
            self.owned_counts_lw[layer] = np.bincount(
                owners[layer], minlength=trace.world_size
            )

    def rebuild_layer(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """Recompute one layer's hit counts and traffic from scratch."""

        trace = self.trace
        dest_xk = self.owners_le[layer][trace.routes_lxk[layer]]
        hits = np.zeros((trace.num_tokens, trace.world_size), dtype=np.int16)
        np.add.at(
            hits,
            (
                np.repeat(np.arange(trace.num_tokens), trace.top_k),
                dest_xk.ravel(),
            ),
            1,
        )
        traffic = np.zeros((trace.world_size, trace.world_size), dtype=np.int64)
        np.add.at(traffic, trace.home_x, (hits > 0).astype(np.int64))
        return hits, traffic

    def apply_move(self, layer: int, expert: int, dst: int) -> MoveUndo:
        """Move ``expert`` at ``layer`` to rank ``dst``; return the undo token."""

        src = int(self.owners_le[layer, expert])
        if dst == src:
            raise ValueError("move destination equals the current owner")
        trace = self.trace
        tokens = trace.tokens_of(layer, expert)
        hits = self.hits_lxw[layer]
        traffic = self.traffic_lww[layer]
        homes = trace.home_x[tokens]

        hits[tokens, src] -= 1
        went_dark = hits[tokens, src] == 0
        if went_dark.any():
            np.add.at(traffic, (homes[went_dark], src), -1)
        lit_up = hits[tokens, dst] == 0
        if lit_up.any():
            np.add.at(traffic, (homes[lit_up], dst), 1)
        hits[tokens, dst] += 1

        self.owners_le[layer, expert] = dst
        self.owned_counts_lw[layer, src] -= 1
        self.owned_counts_lw[layer, dst] += 1
        return MoveUndo(layer=layer, expert=expert, src=src, dst=dst)

    def undo(self, token: MoveUndo) -> None:
        self.apply_move(token.layer, token.expert, token.src)

    def resident_slots(self, layer: int) -> tuple[int, ...]:
        if self.resident_mode == "equal_capacity":
            # Transiently overfull ranks (mid move-chain) price at their true
            # owned count; at every capacity-respecting state this is exactly
            # the panel's constant E/W contract.
            per_rank = self.trace.num_experts // self.trace.world_size
            return tuple(
                max(per_rank, int(value)) for value in self.owned_counts_lw[layer]
            )
        return tuple(int(value) for value in self.owned_counts_lw[layer])

    def positive_counts(self, layer: int, rank: int) -> tuple[int, ...]:
        """Positive per-expert assignment counts hosted by ``rank``."""

        mask = self.owners_le[layer] == rank
        counts = self.trace.n_le[layer][mask]
        return tuple(int(value) for value in counts[counts > 0])

    def received_rows(self, layer: int, rank: int) -> int:
        """Kernel input rows for ``rank``: column sum, local diagonal included."""

        return int(self.traffic_lww[layer][:, rank].sum())

    def to_work(self, mapping_id: str) -> MappedStepWork:
        """Lower the current placement to the evaluator's work descriptor."""

        trace = self.trace
        n = np.zeros(
            (trace.num_layers, trace.world_size, trace.num_experts), dtype=np.int64
        )
        for layer in range(trace.num_layers):
            n[layer, self.owners_le[layer], np.arange(trace.num_experts)] = (
                trace.n_le[layer]
            )
        dispatch = self.traffic_lww
        combine = dispatch.transpose(0, 2, 1)
        slots = tuple(self.resident_slots(layer) for layer in range(trace.num_layers))
        return MappedStepWork(
            mapping_id=mapping_id,
            workload_fingerprint=trace.fingerprint,
            assignments_lre=n.tolist(),
            dispatch_rows_lsd=dispatch.tolist(),
            combine_rows_lsd=combine.tolist(),
            resident_slots_lr=slots,
            lowering_contract=LOWERING_CONTRACT,
        )
