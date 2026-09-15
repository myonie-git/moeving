"""Optimizer gates: seeds are valid, search never worsens, budgets and determinism hold."""

from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator import IncrementalScorer, PlacementState, ReplicaPlacementState
from moeving.optimizer import (
    GlobalSwapBudget,
    Plan,
    SearchConfig,
    global_swap_search,
    lp_regret_rounding,
    optimize,
    optimize_step,
    search_layer,
)
from moeving.optimizer.layer_search import Budget, LayerReport, descend
from tests.unit.toy_platform import EXPERTS, WORLD, ToyPlatform, skewed_trace, toy_model


def _valid_equal_capacity(owners: np.ndarray) -> bool:
    return all(np.array_equal(np.bincount(row, minlength=WORLD), np.full(WORLD, EXPERTS // WORLD)) for row in owners)


def test_lp_regret_rounding_valid_and_follows_concentrated_mass() -> None:
    rng = np.random.default_rng(3)
    x = rng.random((EXPERTS, WORLD))
    x[:4] = 0.0
    x[np.arange(4), [0, 1, 2, 3]] = 1.0
    owners = lp_regret_rounding(x, EXPERTS // WORLD)
    assert np.array_equal(np.bincount(owners, minlength=WORLD), np.full(WORLD, EXPERTS // WORLD))
    assert list(owners[:4]) == [0, 1, 2, 3]


def test_descend_stops_at_floor_epsilon_without_evaluations() -> None:
    platform = ToyPlatform()
    trace = skewed_trace()
    scorer = IncrementalScorer(platform.scorer("toy"), toy_model(), PlacementState(trace, trace.block_owner_baseline()))
    config = SearchConfig(seconds_per_layer=None, max_evaluations=100, ils=False)
    report = LayerReport(layer=0)
    reason = descend(scorer, 0, scorer.layer_advance(0), config, np.random.default_rng(0), Budget(config), report)
    assert reason == "floor_epsilon" and report.swaps_evaluated == 0


def test_search_layer_never_worsens_and_improves_the_skewed_block_seed() -> None:
    platform = ToyPlatform()
    trace = skewed_trace()
    scorer = IncrementalScorer(platform.scorer("toy"), toy_model(), PlacementState(trace, trace.block_owner_baseline()))
    start = scorer.layer_advance(0)
    config = SearchConfig(seconds_per_layer=None, max_evaluations=400, max_kicks=2)
    report = search_layer(scorer, trace, 0, config, np.random.default_rng(1), experts_per_rank=EXPERTS // WORLD)
    assert report.final_advance_ns < start
    assert report.final_advance_ns == pytest.approx(scorer.layer_advance(0), rel=0)
    assert report.trajectory[0][1] >= report.trajectory[-1][1] == report.final_advance_ns
    assert report.stop_reason in ("budget", "kick_limit", "critically_stable")
    assert _valid_equal_capacity(scorer.state.owners_le)


def test_optimize_step_improves_matches_exact_tier_and_is_valid() -> None:
    platform = ToyPlatform()
    trace = skewed_trace()
    plan = optimize(platform, "toy", trace, budget_s=None, evaluations=300, max_kicks=2, seed=5)
    assert plan.predicted_ns < plan.start_ns
    assert plan.predicted_ns == pytest.approx(platform.score("toy", trace, plan.owners), rel=0)
    assert _valid_equal_capacity(plan.owners)
    assert len(plan.layer_reports) == trace.num_layers and plan.trajectory[0][1] >= plan.trajectory[-1][1]
    assert plan.provenance["platform"] == "toy" and plan.provenance["workers"] == 1


def test_deterministic_mode_is_reproducible_and_worker_independent() -> None:
    platform = ToyPlatform()
    trace = skewed_trace(seed=8)
    plans = [optimize(platform, "toy", trace, budget_s=None, evaluations=250, max_kicks=1, seed=11, workers=w) for w in (1, 1, 2)]
    for other in plans[1:]:
        assert np.array_equal(plans[0].owners, other.owners)
        assert other.predicted_ns == plans[0].predicted_ns


def test_start_placement_is_a_seed_so_the_result_never_scores_worse() -> None:
    platform = ToyPlatform()
    trace = skewed_trace(seed=2)
    good = optimize(platform, "toy", trace, budget_s=None, evaluations=300, max_kicks=1, seed=1).owners
    again = optimize(platform, "toy", trace, start=good, budget_s=None, evaluations=5, max_kicks=0, ils=False)
    assert again.predicted_ns <= platform.score("toy", trace, good) + 1e-9


def test_replica_plan_reinstalls_bit_for_bit_and_saves() -> None:
    platform = ToyPlatform()
    trace = skewed_trace(seed=4)
    plan = optimize(platform, "toy", trace, budget_s=None, evaluations=200, max_kicks=1, replicas=2, seed=3)
    assert plan.hosts is not None and plan.routes is not None and plan.hosts.shape == (trace.num_layers, EXPERTS, WORLD)
    state = ReplicaPlacementState(trace, plan.owners, slot_cap_per_rank=EXPERTS // WORLD + 2)
    for layer in range(trace.num_layers):
        state.install_layer(layer, plan.hosts[layer], plan.routes[layer])
        state.verify_layer(layer)
    assert platform.score_work("toy", state.to_work("again")) == pytest.approx(plan.predicted_ns, rel=0)
    assert plan.predicted_ns <= platform.score("toy", trace, plan.owners) + 1e-9


def test_plan_roundtrips_through_npz(tmp_path) -> None:
    platform = ToyPlatform()
    trace = skewed_trace(seed=6)
    plan = optimize(platform, "toy", trace, budget_s=None, evaluations=50, max_kicks=0, replicas=1, seed=2)
    path = tmp_path / "plan.npz"
    plan.save(path)
    loaded = Plan.load(path)
    assert np.array_equal(loaded.owners, plan.owners) and np.array_equal(loaded.hosts, plan.hosts)
    assert all(np.array_equal(a, b) for a, b in zip(loaded.routes, plan.routes, strict=True))
    assert loaded.predicted_ns == plan.predicted_ns and loaded.start_ns == plan.start_ns


def test_naive_full_step_pricing_reaches_the_same_objective_values() -> None:
    platform = ToyPlatform()
    trace = skewed_trace(seed=9)
    fast = optimize_step(platform, "toy", trace, config=SearchConfig(seconds_per_layer=None, max_evaluations=120, max_kicks=1, rng_seed=7))
    naive = optimize_step(platform, "toy", trace, config=SearchConfig(seconds_per_layer=None, max_evaluations=120, max_kicks=1, rng_seed=7, naive_full_step_pricing=True))
    assert np.array_equal(fast.owners, naive.owners) and fast.predicted_ns == naive.predicted_ns


def test_global_swap_baseline_never_worsens_and_stops_on_budget() -> None:
    platform = ToyPlatform()
    trace = skewed_trace(seed=12)
    plan = global_swap_search(platform, "toy", trace, budget=GlobalSwapBudget(max_rounds=3, max_evaluations=40))
    assert plan.predicted_ns <= plan.start_ns
    assert plan.predicted_ns == pytest.approx(platform.score("toy", trace, plan.owners), rel=0)
    report = plan.provenance["report"]
    assert report["evaluations"] <= 40 and report["stop_reason"] in ("converged", "evaluations", "rounds")
    assert _valid_equal_capacity(plan.owners)
