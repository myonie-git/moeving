"""Search one layer: seeds, certificate-guided descent, sweep, kick, stop.

Under the ``settled`` schedule contract every layer's advance is independent,
so a step is optimized one layer at a time and layers can be searched on
separate cores.  A layer search:

1. installs the best of the seed portfolio (:mod:`.seeds`);
2. runs first-improvement swap descent over certificate-guided candidates
   (:mod:`.moves`), widening to random cross-rank pairs on a plateau;
3. when the sampled descent stalls and the budget allows, sweeps every
   cross-rank swap once (a proven swap-local optimum), then *kicks* the
   placement with a few random swaps and descends again -- iterated local
   search; the best placement seen is restored at the end;
4. stops at the budget, at the LP floor (when enabled), or when no candidate
   improves.

Budgets are wall-clock seconds (the runtime setting), process-CPU seconds
(robust to oversubscribed hosts) or a fixed number of evaluations (bit-for-bit
reproducible; used by the tests).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.lowering import RoutedStepTrace
from moeving.optimizer.moves import all_cross_rank_pairs, certificate_pairs, random_cross_rank_pairs
from moeving.optimizer.seeds import install_best_seed, seed_portfolio, with_layer_owners


@dataclass(frozen=True)
class SearchConfig:
    """Knobs of the per-layer search.  Defaults are the paper's runtime setting."""

    seconds_per_layer: float | None = 5.0  # wall (or process) seconds; None = unlimited
    max_evaluations: int | None = None  # per-layer evaluation budget; deterministic when seconds is None
    clock: str = "wall"  # "wall" | "process"
    epsilon_gap: float = 0.02  # stop when within this fraction of the LP floor
    max_passes: int = 100_000
    candidate_sample: int = 512
    rng_seed: int = 20260828
    widen_on_plateau: bool = True
    candidate_fn: Callable | None = None  # (scorer, layer, rng, sample) -> [(a, b), ...]
    ils: bool = True  # exhaustive sweep + kicks after a stall
    kick_swaps: int = 3
    max_kicks: int | None = None  # deterministic ILS termination
    use_floor: bool = False  # LP floor as stopping rule and seed (needs scipy)
    floor_mode: str = "aggregated"
    naive_full_step_pricing: bool = False  # ablation: re-score the whole step per candidate

    def __post_init__(self) -> None:
        if self.clock not in ("wall", "process"):
            raise ValueError("clock must be wall or process")
        if self.seconds_per_layer is None and self.max_evaluations is None and self.max_kicks is None and self.ils:
            raise ValueError("an unlimited ILS needs max_evaluations or max_kicks")

    @property
    def deterministic(self) -> bool:
        return self.seconds_per_layer is None


@dataclass
class LayerReport:
    layer: int
    seed_choice: str = ""
    seed_advance_ns: float = 0.0
    start_advance_ns: float = 0.0
    final_advance_ns: float = 0.0
    floor_ns: float = 0.0
    floor_seconds: float = 0.0
    descents: int = 0
    sweeps: int = 0
    sweep_improvements: int = 0
    kicks: int = 0
    swaps_evaluated: int = 0
    swaps_applied: int = 0
    seconds: float = 0.0
    stop_reason: str = ""
    trajectory: list[tuple[float, float]] = field(default_factory=list)  # (seconds since layer start, best advance)

    @property
    def gap(self) -> float:
        if self.floor_ns <= 0.0:
            return float("inf")
        return (self.final_advance_ns - self.floor_ns) / self.floor_ns

    def as_dict(self) -> dict:
        return {k: (list(v) if k == "trajectory" else v) for k, v in self.__dict__.items()}


class Budget:
    """Wall/process deadline and evaluation counter shared by one layer search."""

    def __init__(self, config: SearchConfig, *, evaluations_used: int = 0) -> None:
        self._now = time.perf_counter if config.clock == "wall" else time.process_time
        self.start = self._now()
        self.deadline = None if config.seconds_per_layer is None else self.start + float(config.seconds_per_layer)
        self.max_evaluations = config.max_evaluations
        self.evaluations = int(evaluations_used)

    def elapsed(self) -> float:
        return self._now() - self.start

    def exhausted(self) -> bool:
        if self.deadline is not None and self._now() > self.deadline:
            return True
        return self.max_evaluations is not None and self.evaluations >= self.max_evaluations

    def charge(self) -> None:
        self.evaluations += 1


def _try_pairs(scorer, layer, pairs, budget, report, on_accept) -> bool:
    """Apply the first improving swap among ``pairs``; return whether one was found."""

    for expert_a, expert_b in pairs:
        if budget.exhausted():
            return False
        applied = scorer.apply_swap(layer, expert_a, expert_b)
        budget.charge()
        report.swaps_evaluated += 1
        if applied.delta_ns < 0.0:
            report.swaps_applied += 1
            if on_accept is not None:
                on_accept()
            return True
        scorer.undo(applied)
    return False


def descend(
    scorer: IncrementalScorer,
    layer: int,
    floor_ns: float,
    config: SearchConfig,
    rng: np.random.Generator,
    budget: Budget,
    report: LayerReport,
    *,
    on_accept: Callable[[], None] | None = None,
    exhaustive_stall: bool = False,
) -> str:
    """First-improvement certificate-guided swap descent; returns the stop reason."""

    candidate_fn = config.candidate_fn or certificate_pairs
    for _ in range(config.max_passes):
        if scorer.layer_advance(layer) <= floor_ns * (1.0 + config.epsilon_gap):
            return "floor_epsilon"
        if budget.exhausted():
            return "budget"
        improved = _try_pairs(scorer, layer, candidate_fn(scorer, layer, rng, config.candidate_sample), budget, report, on_accept)
        if not improved and config.widen_on_plateau:
            improved = _try_pairs(scorer, layer, random_cross_rank_pairs(scorer, layer, rng, config.candidate_sample), budget, report, on_accept)
        if not improved and exhaustive_stall and not budget.exhausted():
            report.sweeps += 1
            improved = _try_pairs(scorer, layer, all_cross_rank_pairs(scorer, layer, rng), budget, report, on_accept)
        if not improved:
            return "budget" if budget.exhausted() else "critically_stable"
    return "pass_limit"


def search_layer(
    scorer: IncrementalScorer,
    trace: RoutedStepTrace,
    layer: int,
    config: SearchConfig,
    rng: np.random.Generator,
    *,
    experts_per_rank: int,
    extra_seeds: Mapping[str, np.ndarray] | None = None,
    floor: tuple[float, float, np.ndarray | None] | None = None,
) -> LayerReport:
    """Seed, then search one layer within its budget; leaves the best placement installed.

    ``floor`` is ``(floor_ns, solve_seconds, lp_solution)`` when the LP floor
    was computed by the caller, else ``None``.
    """

    budget = Budget(config)
    state = scorer.state
    report = LayerReport(layer=layer, start_advance_ns=float(scorer.layer_advance(layer)))
    floor_ns, floor_seconds, lp_solution = floor if floor is not None else (0.0, 0.0, None)
    report.floor_ns, report.floor_seconds = float(floor_ns), float(floor_seconds)

    seeds = seed_portfolio(trace, layer, state.owners_le[layer], experts_per_rank, extra=extra_seeds, lp_solution=lp_solution)
    report.seed_choice, report.seed_advance_ns = install_best_seed(scorer, layer, seeds)
    best_owners = state.owners_le[layer].copy()
    best_advance = float(scorer.layer_advance(layer))

    def record() -> None:
        report.trajectory.append((budget.elapsed(), best_advance))

    def on_accept() -> None:
        nonlocal best_advance
        advance = float(scorer.layer_advance(layer))
        if advance < best_advance:
            best_advance = advance
            best_owners[:] = state.owners_le[layer]
            record()

    record()
    stop = "budget"
    while not budget.exhausted():
        reason = descend(scorer, layer, floor_ns, config, rng, budget, report, on_accept=on_accept)
        report.descents += 1
        if reason in ("floor_epsilon", "budget", "pass_limit"):
            stop = reason
            break
        if not config.ils:
            stop = reason
            break
        # sampled descent stalled: exhaustive sweep proves or escapes a swap-local optimum
        report.sweeps += 1
        if _try_pairs(scorer, layer, all_cross_rank_pairs(scorer, layer, rng), budget, report, on_accept):
            report.sweep_improvements += 1
            continue
        if budget.exhausted():
            break
        if config.max_kicks is not None and report.kicks >= config.max_kicks:
            stop = "kick_limit"
            break
        # kick: a few random cross-rank swaps accepted regardless of sign, then descend again
        report.kicks += 1
        owners = state.owners_le[layer]
        for _ in range(config.kick_swaps):
            for _try in range(20):
                a, b = int(rng.integers(len(owners))), int(rng.integers(len(owners)))
                if owners[a] != owners[b]:
                    scorer.apply_swap(layer, a, b)
                    break
        scorer.resync_layer(layer)
    if not np.array_equal(state.owners_le[layer], best_owners):
        with_layer_owners(scorer, layer, best_owners)
    report.final_advance_ns = float(scorer.layer_advance(layer))
    report.stop_reason = stop
    report.seconds = budget.elapsed()
    record()
    return report


def layer_config(config: SearchConfig, **overrides) -> SearchConfig:
    return replace(config, **overrides)


__all__ = ["Budget", "LayerReport", "SearchConfig", "descend", "layer_config", "search_layer"]
