"""Global best-improvement swap search (the paper's single-core baseline).

Each round scans candidate swaps in every layer, prices each candidate with a
full-step evaluation, and accepts only the single best improving swap found in
the round.  Candidates are ranked by projected token balance (max rank load,
then load variance) among the hottest experts of the layer, so the baseline
searches with the balance heuristic and pays a whole-step re-evaluation per
candidate -- the two costs the incremental, layer-parallel optimizer removes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.placement_state import PlacementState
from moeving.optimizer.plan import Plan


@dataclass(frozen=True)
class GlobalSwapBudget:
    max_rounds: int = 8
    max_hot_experts_per_layer: int = 32
    max_evaluations: int = 4_000
    improvement_epsilon_ns: float = 0.0


@dataclass
class GlobalSwapReport:
    rounds: int = 0
    evaluations: int = 0
    accepted: list[tuple[int, int, int, int, float]] = field(default_factory=list)  # (round, layer, a, b, J after)
    stop_reason: str = ""
    seconds: float = 0.0


def _hot_experts(trace: RoutedStepTrace, layer: int, limit: int) -> tuple[int, ...]:
    counts = trace.n_le[layer]
    return tuple(sorted(range(trace.num_experts), key=lambda e: (-int(counts[e]), e))[:limit])


def ranked_candidates(trace: RoutedStepTrace, owners: np.ndarray, layer: int, *, hot_limit: int, limit: int) -> list[tuple[int, int]]:
    """Cross-rank swaps of hot experts, best projected token balance first."""

    counts = trace.n_le[layer].astype(np.int64)
    rank_loads = np.bincount(owners, weights=counts, minlength=trace.world_size).astype(np.int64)
    ranked = []
    for a in _hot_experts(trace, layer, min(hot_limit, trace.num_experts)):
        rank_a = int(owners[a])
        for b in range(trace.num_experts):
            rank_b = int(owners[b])
            if rank_a == rank_b:
                continue
            projected = rank_loads.copy()
            projected[rank_a] += int(counts[b]) - int(counts[a])
            projected[rank_b] += int(counts[a]) - int(counts[b])
            mean = float(projected.mean())
            pair = (min(a, b), max(a, b))
            ranked.append(((float(projected.max()), float(np.square(projected - mean).sum()), -float(abs(int(counts[a]) - int(counts[b]))), float(pair[0]), float(pair[1])), pair))
    out, seen = [], set()
    for _key, pair in sorted(ranked):
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
            if len(out) >= limit:
                break
    return out


def global_swap_search(
    platform,
    model,
    trace: RoutedStepTrace,
    *,
    start: np.ndarray | None = None,
    budget: GlobalSwapBudget | None = None,
) -> Plan:
    """Best-improvement global swap search priced by whole-step evaluation."""

    cfg = budget or GlobalSwapBudget()
    spec = platform.model_spec(model)
    scorer = IncrementalScorer(platform.scorer(model), spec, PlacementState(trace, trace.block_owner_baseline() if start is None else np.array(start, dtype=np.int64, copy=True)))
    state = scorer.state
    clock0 = time.perf_counter()
    report = GlobalSwapReport()
    current = float(scorer.score_exact("start"))
    start_ns = current
    trajectory = [(0.0, current)]
    tried: dict[str, float] = {}
    stop = "rounds"
    for round_index in range(cfg.max_rounds):
        report.rounds = round_index + 1
        best = None
        remaining = cfg.max_evaluations - report.evaluations
        if remaining <= 0:
            stop = "evaluations"
            break
        per_layer = max(1, remaining // max(1, (cfg.max_rounds - round_index) * trace.num_layers))
        layer_order = [(round_index + offset) % trace.num_layers for offset in range(trace.num_layers)]
        exhausted = False
        for layer in layer_order:
            for a, b in ranked_candidates(trace, state.owners_le[layer], layer, hot_limit=cfg.max_hot_experts_per_layer, limit=per_layer):
                key = f"{layer}:{a}:{b}:{state.owners_le[layer][a]}:{state.owners_le[layer][b]}"
                if key in tried:
                    value = tried[key]
                else:
                    if report.evaluations >= cfg.max_evaluations:
                        exhausted = True
                        break
                    applied = scorer.apply_swap(layer, a, b)
                    value = float(scorer.score_exact("candidate"))  # whole-step price
                    scorer.undo(applied)
                    report.evaluations += 1
                    tried[key] = value
                if best is None or value < best[0]:
                    best = (value, layer, a, b)
            if exhausted:
                break
        if best is None or best[0] >= current - cfg.improvement_epsilon_ns:
            stop = "evaluations" if exhausted else "converged"
            break
        value, layer, a, b = best
        scorer.apply_swap(layer, a, b)
        current = float(scorer.score_exact("accepted"))
        report.accepted.append((round_index, layer, a, b, current))
        trajectory.append((time.perf_counter() - clock0, current))
        if exhausted:
            stop = "evaluations"
            break
    report.stop_reason = stop
    report.seconds = time.perf_counter() - clock0
    owners = np.array(state.owners_le, dtype=np.int64, copy=True)
    return Plan(
        owners=owners,
        predicted_ns=current,
        start_ns=start_ns,
        trajectory=trajectory,
        provenance={"baseline": "global_swap", "platform": platform.name, "model": spec.name, "budget": dict(cfg.__dict__), "report": {**report.__dict__, "accepted": list(report.accepted)}},
    )


__all__ = ["GlobalSwapBudget", "GlobalSwapReport", "global_swap_search", "ranked_candidates"]
