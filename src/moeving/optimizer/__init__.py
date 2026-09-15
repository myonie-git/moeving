"""MoEving placement optimizer.

Given a routed step, a platform and a starting placement, find a placement
(and, optionally, replicas with a token-assignment table) that minimizes the
evaluator's predicted step latency within a budget::

    from moeving.optimizer import optimize
    plan = optimize(platform, "qwen235b", trace, start=deployed, budget_s=5.0, workers=16, replicas=2)
    plan.owners, plan.hosts, plan.routes, plan.predicted_ns, plan.trajectory

The same search runs on every platform: it only sees the evaluator's
incremental prices and bottleneck certificates.  Platform specifics enter
through the platform's phase models (and, when enabled, its floor constants).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from moeving.evaluator.lowering import RoutedStepTrace
from moeving.optimizer.baselines.global_swap import GlobalSwapBudget, global_swap_search
from moeving.optimizer.layer_search import Budget, LayerReport, SearchConfig, descend, search_layer
from moeving.optimizer.moves import (
    ResourceDirectedCandidates,
    all_cross_rank_pairs,
    certificate_pairs,
    random_cross_rank_pairs,
)
from moeving.optimizer.plan import Plan
from moeving.optimizer.replicas import (
    ReplicaSearchConfig,
    optimize_layer_replicas,
    optimize_step_replicas,
)
from moeving.optimizer.seeds import (
    install_best_seed,
    locality_regret_seed,
    lp_regret_rounding,
    seed_portfolio,
    with_layer_owners,
)
from moeving.optimizer.step_search import optimize_step

ReplicaBudget = ReplicaSearchConfig


def optimize(
    platform,
    model,
    trace: RoutedStepTrace,
    *,
    start: np.ndarray | None = None,
    budget_s: float | None = 5.0,
    evaluations: int | None = None,
    workers: int = 1,
    replicas: int | ReplicaSearchConfig | None = None,
    floor: bool = False,
    seed: int = 20260828,
    seeds: Mapping[str, np.ndarray] | None = None,
    candidate_fn: Callable | None = None,
    ils: bool = True,
    max_kicks: int | None = None,
    clock: str = "wall",
    naive_full_step_pricing: bool = False,
    pin_cpus: bool = False,
) -> Plan:
    """Search a placement (and replicas) for ``trace`` on ``platform``.

    ``budget_s`` is the wall-clock budget per layer (``None`` for a
    deterministic search bounded by ``evaluations`` and ``max_kicks``).
    ``replicas`` is the number of extra resident slots per rank (or a full
    :class:`ReplicaSearchConfig`); ``seeds`` adds named full placements to the
    per-layer seed portfolio; ``start`` is the placement in service and is
    always one of the seeds, so the result never scores worse than it.
    """

    config = SearchConfig(
        seconds_per_layer=budget_s,
        max_evaluations=evaluations,
        clock=clock,
        rng_seed=int(seed),
        candidate_fn=candidate_fn,
        ils=ils,
        max_kicks=max_kicks,
        use_floor=floor,
        naive_full_step_pricing=naive_full_step_pricing,
    )
    if isinstance(replicas, int):
        replicas = ReplicaSearchConfig(extra_slots_per_rank=replicas, rng_seed=int(seed)) if replicas > 0 else None
    return optimize_step(platform, model, trace, start=start, config=config, replicas=replicas, workers=workers, extra_seeds=seeds, pin_cpus=pin_cpus)


__all__ = [
    "Budget",
    "GlobalSwapBudget",
    "LayerReport",
    "Plan",
    "ReplicaBudget",
    "ReplicaSearchConfig",
    "ResourceDirectedCandidates",
    "SearchConfig",
    "all_cross_rank_pairs",
    "certificate_pairs",
    "descend",
    "global_swap_search",
    "install_best_seed",
    "locality_regret_seed",
    "lp_regret_rounding",
    "optimize",
    "optimize_layer_replicas",
    "optimize_step",
    "optimize_step_replicas",
    "random_cross_rank_pairs",
    "search_layer",
    "seed_portfolio",
    "with_layer_owners",
]
