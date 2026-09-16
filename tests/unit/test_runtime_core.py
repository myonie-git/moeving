"""Runtime core: deployments, migration ledger, dynamic routing and the refresh controller."""

from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator import Platform, RoutedStepTrace, load_model_profile
from moeving.runtime import (
    Controller,
    Deployment,
    RefreshConfig,
    drift_distance,
    expert_bytes_by_layer,
    lpt_owners,
    migration_ledger,
    route_step,
    score_deployment,
    search_delay_ns,
)
from moeving.runtime.controller import (
    Candidate,
    deployment_from_plan,
    distribution,
    placement_state,
)
from moeving.runtime.dynamic_routing import fractions_from_dest
from tests.unit.toy_platform import ToyPlatform

SMALL = {"name": "qwen3-235b-a22b", "num_layers": 2, "num_experts": 128, "top_k": 8, "hidden_size": 4096, "intermediate_size": 1536}


def _toy():
    tp = ToyPlatform()
    spec = tp.model_spec("toy")
    return tp, spec.num_layers, spec.num_experts, tp.world_size, spec.top_k


def _steps(rng, L, E, K, tokens, bias, n):
    p = np.ones(E)
    p[: E // 4] *= bias
    p /= p.sum()
    return [np.stack([np.stack([rng.choice(E, K, replace=False, p=p) for _ in range(tokens)]) for _ in range(L)]) for _ in range(n)]


# ---------------------------------------------------------------- deployment
def test_block_deployment_round_trips_through_the_vllm_physical_map():
    d = Deployment.block(3, 16, 4)
    p2l = d.physical_map()
    assert p2l.shape == (3, 16) and all(sorted(row.tolist()) == list(range(16)) for row in p2l)
    assert np.array_equal(Deployment.from_physical_map(p2l, 4).owners, d.owners)
    shuffled = Deployment.single_copy(lpt_owners(np.random.default_rng(0).integers(0, 50, (3, 16)), 4), 4)
    assert np.array_equal(Deployment.from_physical_map(shuffled.physical_map(), 4).owners, shuffled.owners)
    with pytest.raises(ValueError, match="permutation"):
        Deployment.from_physical_map(np.zeros((1, 16), dtype=np.int64), 4)
    with pytest.raises(ValueError, match="zero-replica"):
        Deployment.with_hosts(d.owners, d.hosts | np.eye(16, dtype=bool)[None, :, :4].repeat(3, 0), 5).physical_map()


def test_migration_ledger_prices_only_new_residents():
    old = Deployment.block(4, 16, 4)
    counts = np.random.default_rng(1).integers(0, 50, (4, 16))
    new = Deployment.single_copy(lpt_owners(counts, 4), 4)
    eb = np.full(4, 1000, dtype=np.int64)
    ledger = migration_ledger(old, new, eb, bw_bytes_per_ns=10.0)
    assert ledger["bytes"] == 1000 * int((old.owners != new.owners).sum())
    assert ledger["duration_ns"] == ledger["endpoint_bottleneck_bytes"] / 10.0
    assert migration_ledger(old, old, eb)["bytes"] == 0 and migration_ledger(old, old, eb)["duration_ns"] == 0.0
    mixed = old.replace_layers(new, [2])
    partial = migration_ledger(old, mixed, eb)
    assert partial["layers_changed"] == 1 and partial["bytes_by_layer"][2] == partial["bytes"]
    # a copy that stays resident moves nothing even if it becomes the owner
    with_copy = Deployment.with_hosts(old.owners, old.hosts | new.hosts, 8)
    assert migration_ledger(with_copy, Deployment.with_hosts(new.owners, old.hosts | new.hosts, 8), eb)["bytes"] == 0


def test_expert_bytes_follow_the_model_program():
    model = load_model_profile("qwen235b")
    eb = expert_bytes_by_layer(model)
    assert eb.shape == (model.num_layers,) and int(eb[0]) == 3 * 4096 * 1536 * 2


# ----------------------------------------------------------- dynamic routing
def test_dynamic_routing_prefers_least_loaded_copy_and_home_on_ties():
    L, X, K, E, W = 1, 4, 1, 4, 2
    routes = np.zeros((L, X, K), dtype=np.int64)  # every token wants expert 0
    homes = np.array([1, 1, 0, 0])
    owners = np.array([[0, 0, 1, 1]])
    hosts = np.zeros((L, E, W), dtype=bool)
    hosts[0, :, :] = np.array([[True, True], [True, False], [False, True], [False, True]])
    dest = route_step(routes, homes, owners, hosts)
    assert dest[0, :, 0].tolist() == [1, 0, 0, 1]  # ties go to the home rank, then the lighter copy
    fractions = fractions_from_dest(routes, homes, dest, hosts)
    assert fractions[0, 0, 1].tolist() == [0.5, 0.5] and fractions[0, 1, 1].tolist() == [1.0, 0.0]
    assert np.allclose(fractions.sum(axis=-1), 1.0)


def test_placement_state_with_replicas_scores_like_the_platform():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(2)
    trace = RoutedStepTrace(_steps(rng, L, E, K, 64, 4.0, 1)[0], num_experts=E, world_size=W)
    hosts = Deployment.block(L, E, W).hosts.copy()
    hosts[0, 0, 1] = True
    d = Deployment.with_hosts(Deployment.block(L, E, W).owners, hosts, E // W + 1)
    total, layers = score_deployment(tp, "toy", trace, d)
    assert total == pytest.approx(tp.score_work("toy", placement_state(trace, d).to_work("x")))
    assert layers.shape == (L,) and layers.sum() == pytest.approx(total)


# ---------------------------------------------------------------- controller
def test_trigger_fires_on_drift_and_commit_resets_the_reference():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(3)
    cfg = RefreshConfig(tv_threshold=0.2, tv_window_steps=8, history_window_steps=4, history_stride_steps=2, search_seconds_per_layer=0.05, search_workers=1, control_workers=2)
    c = Controller(tp, "toy", Deployment.block(L, E, W), cfg)
    for routes in _steps(rng, L, E, K, 128, 1.0, 8):
        c.observe(routes)
    stable = c.distance()
    assert stable < 0.2 and c.should_fire() == []
    for routes in _steps(rng, L, E, K, 128, 20.0, 8):
        c.observe(routes)
    assert c.distance() > stable and c.should_fire() == ["tv"]
    cand = c.propose(reasons=["tv"])
    assert isinstance(cand, Candidate) and cand.accepted and cand.gain_pct > 0
    assert set(cand.layers_switched) <= set(range(L)) and cand.migrated_bytes > 0
    assert cand.ready_delay_ns >= search_delay_ns(cand.ledger["layer_search_seconds"], 2)
    assert cand.ledger["train_after_ns"] <= cand.ledger["train_before_ns"]
    c.commit(cand)
    assert c.version == 1 and c.deployment.fingerprint == cand.fingerprint
    assert c.distance() == pytest.approx(0.0) and c.should_fire() == []


def test_certificate_rejects_small_gains_and_periodic_trigger_counts_steps():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(4)
    cfg = RefreshConfig(trigger="periodic", periodic_interval_steps=4, tv_window_steps=8, history_window_steps=4, history_stride_steps=2, search_seconds_per_layer=0.05, search_workers=1, control_workers=2, kappa_pct=1000.0)
    c = Controller(tp, "toy", Deployment.block(L, E, W), cfg)
    fired = []
    for i, routes in enumerate(_steps(rng, L, E, K, 64, 10.0, 8), start=1):
        c.observe(routes)
        if c.should_fire():
            fired.append(i)
    assert fired == [4, 8]
    cand = c.propose(reasons=["periodic"])
    assert not cand.accepted and cand.migrated_bytes == 0 and cand.install_duration_ns == 0.0
    assert cand.deployment.fingerprint == c.deployment.fingerprint
    c.commit(cand)
    assert c.version == 0  # nothing installed, but the reference moved to the fire-time window
    assert c.distance() == pytest.approx(0.0)


def test_lpt_mode_installs_the_token_balanced_placement_of_the_window():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(5)
    cfg = RefreshConfig(search_mode="lpt", tv_window_steps=8, history_window_steps=4, history_stride_steps=2, layer_atomic=False)
    c = Controller(tp, "toy", Deployment.block(L, E, W), cfg)
    for routes in _steps(rng, L, E, K, 64, 10.0, 8):
        c.observe(routes)
    cand = c.propose()
    counts = np.sum([np.asarray(h["counts"]) for h in c.training_history()], axis=0)
    assert np.array_equal(cand.deployment.owners, lpt_owners(counts, W)) or not cand.accepted
    assert cand.ledger["kind"] == "lpt" and cand.ledger["layer_search_seconds"] == []


def test_layer_atomic_switch_keeps_layers_that_do_not_gain():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(6)
    cfg = RefreshConfig(tv_window_steps=8, history_window_steps=4, history_stride_steps=2, search_seconds_per_layer=0.05, search_workers=1, control_workers=2, layer_kappa_pct=200.0)
    c = Controller(tp, "toy", Deployment.block(L, E, W), cfg)
    for routes in _steps(rng, L, E, K, 64, 10.0, 8):
        c.observe(routes)
    cand = c.propose()
    # no layer can gain 200 %, so nothing switches even though the search moved experts
    assert cand.layers_switched == () and not cand.accepted


def test_replica_search_path_builds_valid_fractions():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(7)
    cfg = RefreshConfig(tv_window_steps=8, history_window_steps=4, history_stride_steps=2, search_seconds_per_layer=0.05, replica_seconds_per_layer=0.05, search_workers=1, control_workers=2, extra_slots_per_rank=1)
    c = Controller(tp, "toy", Deployment.block(L, E, W, extra_slots=1), cfg)
    for routes in _steps(rng, L, E, K, 64, 6.0, 8):
        c.observe(routes)
    cand = c.propose()
    d = cand.deployment
    assert d.max_slots_per_rank == E // W + 1 and np.allclose(d.fractions.sum(axis=-1), 1.0)
    assert (d.hosts.sum(axis=1) <= d.max_slots_per_rank).all()


def test_window_export_and_detached_search_round_trip(tmp_path):
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(8)
    cfg = RefreshConfig(tv_window_steps=8, history_window_steps=4, history_stride_steps=2, search_seconds_per_layer=0.05, search_workers=1, control_workers=2, search_input="last_step")
    c = Controller(tp, "toy", Deployment.block(L, E, W), cfg)
    for routes in _steps(rng, L, E, K, 64, 10.0, 9):
        c.observe(routes, end_ns=1e6)
    window = c.export_window(tmp_path / "window.npz")
    twin = Controller.from_window(tp, "toy", window)
    assert twin.steps == c.steps and len(twin.history) == len(c.history) and twin.distance() == pytest.approx(c.distance())
    cand = twin.propose(seed=3)
    back = Candidate.load(cand.save(tmp_path / "cand.npz"))
    assert back.fingerprint == cand.fingerprint and back.accepted == cand.accepted and back.ledger["search_input"] == "last_step"
    c.commit(back)
    assert c.deployment.fingerprint == back.fingerprint


def test_controller_on_the_packaged_a100_platform():
    platform = Platform.load("a100_sxm_8x")
    model = load_model_profile(SMALL)
    L, E, W, K = 2, 128, 8, 8
    rng = np.random.default_rng(9)
    cfg = RefreshConfig(tv_threshold=0.05, tv_window_steps=4, history_window_steps=2, history_stride_steps=2, max_training_tokens=256, search_seconds_per_layer=0.2, search_workers=2, control_workers=2)
    c = Controller(platform, model, Deployment.block(L, E, W), cfg)
    for routes in _steps(rng, L, E, K, 256, 1.0, 4):
        c.observe(routes)
    for routes in _steps(rng, L, E, K, 256, 30.0, 4):
        c.observe(routes)
    assert "tv" in c.should_fire()
    cand = c.propose(reasons=["tv"])
    assert cand.ledger["train_after_ns"] <= cand.ledger["train_before_ns"]
    if cand.accepted:
        assert cand.migrated_bytes == cand.ledger["bytes"] and cand.migrated_bytes % (3 * 4096 * 1536 * 2) == 0
        p2l = cand.deployment.physical_map()
        assert p2l.shape == (L, E)
    plan_bytes = expert_bytes_by_layer(model)
    assert plan_bytes.shape == (L,)


def test_deployment_from_plan_handles_missing_routes():
    from moeving.optimizer.plan import Plan

    owners = Deployment.block(2, 8, 2).owners
    plan = Plan(owners=owners)
    trace = RoutedStepTrace(np.zeros((2, 4, 1), dtype=np.int64), num_experts=8, world_size=2)
    d = deployment_from_plan(plan, trace, 2, 1)
    assert d.zero_replica and d.max_slots_per_rank == 5
    assert drift_distance(np.ones((2, 8)), distribution(np.ones((2, 8)))) == 0.0


def test_arrival_mix_tracker_and_anticipated_search_window():
    from moeving.runtime import ArrivalMixTracker, blend_distributions
    from moeving.runtime.anticipate import resample_tokens, token_weights

    tp, L, E, W, K = _toy()
    tracker = ArrivalMixTracker(L, E, horizon_steps=4)
    assert tracker.arriving_counts(0) is None
    fp_a = np.zeros((L, E))
    fp_a[:, :4] = 1.0  # class a routes to the first four experts
    tracker.learn("a", fp_a * 10, tokens=10)
    tracker.learn("b", np.ones((L, E)), tokens=E)
    tracker.admit(step=1, label="a", expected_tokens=5)
    tracker.admit(step=2, label="unknown", expected_tokens=2)
    arriving = tracker.arriving_counts(2)
    assert arriving is not None and arriving[:, :4].sum() > arriving[:, 4:].sum()
    assert tracker.arriving_counts(10) is None  # admissions aged out of the horizon
    served = distribution(np.ones((L, E)))
    target = blend_distributions(served, distribution(fp_a), 0.4)
    assert np.allclose(target.sum(axis=-1), 1.0) and target[0, 0] > served[0, 0]
    rng = np.random.default_rng(10)
    routes = _steps(rng, L, E, K, 200, 1.0, 1)[0]
    weights = token_weights(routes, served, target)
    heavy = np.array([(routes[:, x, :] < 4).any() for x in range(200)])
    assert weights[heavy].mean() > weights[~heavy].mean()
    res_routes, res_homes = resample_tokens(routes, np.zeros(200, dtype=np.int64), weights, seed=1)
    assert res_routes.shape == routes.shape and (res_routes < 4).mean() > (routes < 4).mean()
    # the controller reweights its search window when anticipation is on
    cfg = RefreshConfig(tv_window_steps=8, history_window_steps=4, history_stride_steps=2, search_seconds_per_layer=0.05, search_workers=1, control_workers=2, anticipate_weight=0.4)
    c = Controller(tp, "toy", Deployment.block(L, E, W), cfg)
    for step in _steps(rng, L, E, K, 64, 1.0, 8):
        c.observe(step)
    c.set_arrival_counts(fp_a * 100)
    cand = c.propose()
    assert cand.ledger["anticipated"] is True and cand.ledger["anticipate_weight"] == 0.4
    c.set_arrival_counts(None)
    assert c.propose().ledger["anticipated"] is False
