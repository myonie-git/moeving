"""Incremental scorer: exact per-move deltas against the frozen V3 contract.

Two tiers with one shared state:

* **fast tier** — per-layer advances computed at a zero entering frontier by
  calling the *same* phase objects (``PapAwareA2ACompletion.complete``) and the
  *same* per-rank Core query the frozen estimator uses.  Under the ``settled``
  contract the step cost is exactly the sum of per-layer advances; the only
  difference versus the frozen estimator is float summation order (relative
  drift ~1e-15 per op, gated in tests at 1e-9).
* **exact tier** — lower the maintained matrices to ``MappedStepWork`` and call
  the frozen scorer itself.  Every reported number uses this tier, so reported
  costs are bit-identical to the frozen contract by construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Protocol

from moeving.evaluator.comm.ready_time import (
    LinearRowLocalStageCost,
)
from moeving.evaluator.compute.wave_core import Fused018WaveCoreCost, _intermediate_size
from moeving.evaluator.contract import FrozenV3Scorer
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.placement_state import MoveUndo, PlacementState


class RankCoreQuery(Protocol):
    """Per-rank Core query mirroring the bound Core model's own math."""

    def layer_key(self, model: MoEModelSpec, layer: int) -> object: ...

    def rank_time_ns(
        self,
        model: MoEModelSpec,
        layer: int,
        counts: Sequence[int],
        received_rows: int,
        resident_slots: int,
    ) -> float: ...


class WaveRankCore:
    """Adapter over ``Fused018WaveCoreCost``'s single-rank evaluation.

    It calls the same ``_rank_time_ns`` the Core's ``estimate`` loops over, so
    per-rank values match the frozen binding exactly; the adapter-consistency
    gate in the unit tests catches any drift of that private seam.
    """

    def __init__(self, core: Fused018WaveCoreCost) -> None:
        self._core = core

    def layer_key(self, model: MoEModelSpec, layer: int) -> object:
        return (model.hidden_size, _intermediate_size(model, layer))

    def rank_time_ns(
        self,
        model: MoEModelSpec,
        layer: int,
        counts: Sequence[int],
        received_rows: int,
        resident_slots: int,
    ) -> float:
        latency_ns, _ = self._core._rank_time_ns(
            model=model,
            layer=layer,
            counts=counts,
            received_rows=received_rows,
            selector_experts=resident_slots,
        )
        return latency_ns


class AppliedChange(NamedTuple):
    """One committed single-layer change (a move chain scored atomically).

    With a screen tier bound, ``screen_rejected`` marks a change the cheap
    screen refused before the bound model was consulted; ``delta_ns`` then
    carries the (non-negative) screen delta and ``old_advance_ns`` is
    untouched.  ``old_screen_ns`` restores the screen cache on undo.
    """

    delta_ns: float
    undos: tuple[MoveUndo, ...]
    old_advance_ns: float
    old_screen_ns: float = float("nan")
    screen_rejected: bool = False


def _resolve_rank_core(core: object) -> RankCoreQuery:
    if isinstance(core, Fused018WaveCoreCost):
        return WaveRankCore(core)
    if hasattr(core, "rank_time_ns") and hasattr(core, "layer_key"):
        return core  # type: ignore[return-value]
    raise TypeError(
        "no per-rank query for this Core model; wrap it with a RankCoreQuery"
    )


def _validate_zero_local(local: object) -> None:
    if not isinstance(local, LinearRowLocalStageCost):
        raise ValueError("fast tier supports the zero linear local stage only")
    prices = (
        local.pack_base_ns,
        local.pack_ns_per_row,
        local.prep_base_ns,
        local.prep_ns_per_row,
        local.prep_ns_per_assignment,
        local.local_combine_base_ns,
        local.local_combine_ns_per_row,
    )
    if any(price != 0.0 for price in prices):
        raise ValueError("fast tier requires all-zero P/H/L prices")


class IncrementalScorer:
    """Bind one frozen scorer + one placement state; score moves in O(n_e)."""

    def __init__(
        self,
        profile: FrozenV3Scorer,
        model: MoEModelSpec,
        state: PlacementState,
        *,
        rank_core: RankCoreQuery | None = None,
        screen: tuple[object, object] | None = None,
        naive_full_step: bool = False,
    ) -> None:
        estimator = profile.estimator
        if estimator.phase_release_contract != "rank_ready":
            raise ValueError("M1 kernel requires phase_release_contract=rank_ready")
        if estimator.schedule_contract != "settled":
            raise ValueError("M1 kernel requires schedule_contract=settled")
        # Any rank-ready phase model exposing ``complete`` binds here: the
        # endpoint-suffix PAP model (NVLink), or the resource-graph port-fluid
        # WPF model (PCIe).  Both return the same ``PhaseCompletion`` fields.
        for phase_model in (estimator.dispatch, estimator.combine):
            if not callable(getattr(phase_model, "complete", None)):
                raise ValueError("M1 kernel requires Dispatch/Combine models with complete()")
        _validate_zero_local(estimator.local)
        if model.num_layers != state.trace.num_layers:
            raise ValueError("model layer count does not match the trace")
        if model.num_experts != state.trace.num_experts:
            raise ValueError("model expert count does not match the trace")
        self.profile = profile
        self.model = model
        self.state = state
        self._dispatch = estimator.dispatch
        self._combine = estimator.combine
        self._rank_core = rank_core or _resolve_rank_core(estimator.core)
        self._zero_release = tuple(0.0 for _ in range(state.trace.world_size))
        self._core_memo: dict[object, float] = {}
        # Optional screen tier: a cheap twin of the bound phase models.  A
        # candidate is priced by the screen first and only reaches the bound
        # model when the screen says it improves; acceptance is always the
        # bound model's verdict.
        if screen is None:
            screen = getattr(estimator, "screen_phase_models", None)
        self._screen = None if screen is None else (screen[0], screen[1])
        # ablation: re-price every layer on each candidate (whole-step
        # re-evaluation, as a naive optimizer without incremental pricing)
        self._naive_full_step = bool(naive_full_step)
        self.screen_stats = {
            "screen_calls": 0,
            "screen_rejected": 0,
            "screen_passed": 0,
            "bound_calls": 0,
            "bound_accepted": 0,
        }
        self._advance_l = [
            self._compute_layer(layer) for layer in range(state.trace.num_layers)
        ]
        self._screen_advance_l = (
            None
            if self._screen is None
            else [
                self._compute_layer_screen(layer)
                for layer in range(state.trace.num_layers)
            ]
        )

    # ------------------------------------------------------------------ fast
    def total_fast(self) -> float:
        return sum(self._advance_l)

    def layer_advance(self, layer: int) -> float:
        return self._advance_l[layer]

    def _core_ns(self, layer: int, rank: int) -> float:
        counts = self.state.positive_counts(layer, rank)
        rows = self.state.received_rows(layer, rank)
        slots = self.state.resident_slots(layer)[rank]
        key = (
            self._rank_core.layer_key(self.model, layer),
            tuple(sorted(counts)),
            rows,
            slots,
        )
        cached = self._core_memo.get(key)
        if cached is None:
            cached = self._rank_core.rank_time_ns(
                self.model, layer, counts, rows, slots
            )
            self._core_memo[key] = cached
        return cached

    def _compute_layer(self, layer: int) -> float:
        """One settled layer advance from a zero frontier, evaluator-identical."""

        return self._compute_layer_with(layer, self._dispatch, self._combine)

    def _compute_layer_screen(self, layer: int) -> float:
        return self._compute_layer_with(layer, self._screen[0], self._screen[1])

    def _compute_layer_with(self, layer: int, dispatch, combine) -> float:
        state = self.state
        world = state.trace.world_size
        rows_dispatch = state.traffic_lww[layer]
        dispatch_done = dispatch.complete(
            self._zero_release, rows_dispatch, self.model.dispatch_row_bytes
        )
        core_done = tuple(
            dispatch_done.done_ns_r[rank] + self._core_ns(layer, rank)
            for rank in range(world)
        )
        combine_done = combine.complete(
            core_done, rows_dispatch.T, self.model.combine_row_bytes
        )
        return max(combine_done.done_ns_r)

    @property
    def has_screen(self) -> bool:
        return self._screen is not None

    def layer_detail(self, layer: int) -> dict:
        """Critical-path certificate of one layer at the current placement."""

        state = self.state
        world = state.trace.world_size
        rows_dispatch = state.traffic_lww[layer]
        dispatch_done = self._dispatch.complete(
            self._zero_release, rows_dispatch, self.model.dispatch_row_bytes
        )
        core_ns = tuple(self._core_ns(layer, rank) for rank in range(world))
        core_done = tuple(
            dispatch_done.done_ns_r[rank] + core_ns[rank] for rank in range(world)
        )
        combine_done = self._combine.complete(
            core_done, rows_dispatch.T, self.model.combine_row_bytes
        )
        critical = max(range(world), key=combine_done.done_ns_r.__getitem__)
        branches = {
            "release": combine_done.done_ns_r[critical],
            "tx": combine_done.tx_done_ns_r[critical],
            "share": combine_done.source_share_done_ns_r[critical],
            "rx": combine_done.rx_done_ns_r[critical],
        }
        suffix = combine_done.critical_rx_suffix_r[critical]
        return {
            "advance_ns": max(combine_done.done_ns_r),
            "critical_rank": critical,
            "critical_branch": max(branches, key=branches.__getitem__),
            "core_critical_rank": max(range(world), key=core_ns.__getitem__),
            "core_ns_r": core_ns,
            "combine_done_ns_r": combine_done.done_ns_r,
            "rx_suffix_source": None if suffix is None else suffix.get("source"),
        }

    def refresh_layer(self, layer: int) -> float:
        """Rescore one layer after a caller-driven state mutation.

        Replica searches mutate the state through its own primitives (reroute,
        add/remove host) and then refresh; returns the advance delta.
        """

        old = self._advance_l[layer]
        if self._screen is not None:
            old_screen = self._screen_advance_l[layer]
            new_screen = self._compute_layer_screen(layer)
            self.screen_stats["screen_calls"] += 1
            if new_screen - old_screen >= 0.0:
                # Screen refuses; the bound cache stays at ``old`` so the
                # caller's revert + ``set_layer_advance(old)`` is consistent.
                self.screen_stats["screen_rejected"] += 1
                return new_screen - old_screen
            self.screen_stats["screen_passed"] += 1
            self._screen_advance_l[layer] = new_screen
        new = self._compute_layer(layer)
        self.screen_stats["bound_calls"] += 1
        if new < old:
            self.screen_stats["bound_accepted"] += 1
        self._advance_l[layer] = new
        return new - old

    def resync_layer(self, layer: int) -> float:
        """Recompute the cached advance (and screen advance) of one layer from state.

        Needed after state mutations that bypass the scorer's own bookkeeping
        (seed installs, kicks); with a screen tier bound, ``apply_swap`` may
        leave the bound cache untouched when the screen rejects.
        """

        self._advance_l[layer] = self._compute_layer(layer)
        if self._screen is not None:
            self._screen_advance_l[layer] = self._compute_layer_screen(layer)
        return self._advance_l[layer]

    def set_layer_advance(self, layer: int, value: float) -> None:
        """Restore a cached advance after the caller reverted its mutations."""

        self._advance_l[layer] = value
        if self._screen is not None:
            self._screen_advance_l[layer] = self._compute_layer_screen(layer)

    # ------------------------------------------------------------- mutations
    def _apply_chain(
        self, layer: int, moves: Sequence[tuple[int, int]]
    ) -> AppliedChange:
        """Apply a same-layer move chain, then score the layer exactly once.

        Intermediate states inside the chain are never scored, so a
        capacity-preserving chain (e.g. a swap) stays inside the calibrated
        resident-slot support even when a lone move would overfill a rank.
        """

        undos = tuple(
            self.state.apply_move(layer, expert, dst) for expert, dst in moves
        )
        old = self._advance_l[layer]
        if self._naive_full_step:
            old_total = sum(self._advance_l)
            new_all = [self._compute_layer(other) for other in range(len(self._advance_l))]
            self._advance_l[layer] = new_all[layer]
            return AppliedChange(
                delta_ns=sum(new_all) - old_total, undos=undos, old_advance_ns=old
            )
        if self._screen is not None:
            old_screen = self._screen_advance_l[layer]
            new_screen = self._compute_layer_screen(layer)
            self.screen_stats["screen_calls"] += 1
            if new_screen - old_screen >= 0.0:
                self.screen_stats["screen_rejected"] += 1
                return AppliedChange(
                    delta_ns=new_screen - old_screen,
                    undos=undos,
                    old_advance_ns=old,
                    old_screen_ns=old_screen,
                    screen_rejected=True,
                )
            self.screen_stats["screen_passed"] += 1
            self._screen_advance_l[layer] = new_screen
            new = self._compute_layer(layer)
            self.screen_stats["bound_calls"] += 1
            if new < old:
                self.screen_stats["bound_accepted"] += 1
            self._advance_l[layer] = new
            return AppliedChange(
                delta_ns=new - old,
                undos=undos,
                old_advance_ns=old,
                old_screen_ns=old_screen,
            )
        new = self._compute_layer(layer)
        self._advance_l[layer] = new
        return AppliedChange(delta_ns=new - old, undos=undos, old_advance_ns=old)

    def apply_move(self, layer: int, expert: int, dst: int) -> AppliedChange:
        return self._apply_chain(layer, ((expert, dst),))

    def apply_swap(self, layer: int, expert_a: int, expert_b: int) -> AppliedChange:
        """Exchange the owners of two experts at one layer, atomically."""

        rank_a = int(self.state.owners_le[layer, expert_a])
        rank_b = int(self.state.owners_le[layer, expert_b])
        if rank_a == rank_b:
            raise ValueError("swap requires experts on different ranks")
        return self._apply_chain(
            layer, ((expert_a, rank_b), (expert_b, rank_a))
        )

    def undo(self, applied: AppliedChange) -> None:
        for token in reversed(applied.undos):
            self.state.undo(token)
        layer = applied.undos[0].layer
        self._advance_l[layer] = applied.old_advance_ns
        if self._screen is not None and not applied.screen_rejected:
            self._screen_advance_l[layer] = applied.old_screen_ns

    def peek_move(self, layer: int, expert: int, dst: int) -> float:
        applied = self.apply_move(layer, expert, dst)
        self.undo(applied)
        return applied.delta_ns

    def peek_swap(self, layer: int, expert_a: int, expert_b: int) -> float:
        applied = self.apply_swap(layer, expert_a, expert_b)
        self.undo(applied)
        return applied.delta_ns

    # ----------------------------------------------------------------- exact
    def to_work(self, mapping_id: str = "candidate"):
        return self.state.to_work(mapping_id)

    def score_exact(self, mapping_id: str = "candidate") -> float:
        """Frozen-scorer cost of the current placement (reporting tier)."""

        return self.profile.score(self.model, self.to_work(mapping_id))

    # ------------------------------------------------------------------ gates
    def verify_core_adapter(self) -> None:
        """Assert per-rank Core queries equal the bound Core's own estimate."""

        work = self.to_work("adapter-verify")
        estimate = self.profile.estimator.core.estimate(self.model, work)
        for layer in range(self.state.trace.num_layers):
            for rank in range(self.state.trace.world_size):
                expected = estimate.core_ns_lr[layer][rank]
                actual = self._core_ns(layer, rank)
                if actual != expected:
                    raise AssertionError(
                        "per-rank Core query drifted from the bound Core: "
                        f"layer={layer} rank={rank} {actual} != {expected}"
                    )
