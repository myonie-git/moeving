"""Replay: cached pricing, compiled lowering, the event engine and its audit."""

from __future__ import annotations

import json

import numpy as np
import pytest

from moeving.evaluator import Platform, RoutedStepTrace
from moeving.runtime import (
    Controller,
    Deployment,
    RefreshConfig,
    lpt_owners,
    route_step,
    score_deployment,
)
from moeving.runtime.audit import audit_replay
from moeving.runtime.controller import placement_state
from moeving.runtime.corpus import CausalPredictor, fit_aggregate_profiles, synthetic_corpus
from moeving.runtime.dynamic_routing import fractions_from_dest
from moeving.runtime.dynamic_routing_fast import (
    HAS_NUMBA,
    dest_from_fractions,
    lower_dest,
    lower_dynamic,
    route_step_fast,
)
from moeving.runtime.replay import (
    METRIC_SCOPE,
    SUMMARY_SCHEMA,
    JsonlLog,
    RawDirectory,
    ReplayConfig,
    ReplayEngine,
    read_log,
    run_replay,
)
from moeving.runtime.serving_cache import CachedStepScorer, rank_loads
from tests.unit.toy_platform import ToyPlatform

SMALL = {"name": "qwen3-235b-a22b", "num_layers": 2, "num_experts": 128, "top_k": 8, "hidden_size": 4096, "intermediate_size": 1536}


def _toy():
    tp = ToyPlatform()
    spec = tp.model_spec("toy")
    return tp, spec.num_layers, spec.num_experts, tp.world_size, spec.top_k


def _routes(rng, L, E, K, X, bias):
    p = np.ones(E)
    p[: E // 4] *= bias
    p /= p.sum()
    return np.stack([np.stack([rng.choice(E, K, replace=False, p=p) for _ in range(X)]) for _ in range(L)])


def _deployments(rng, L, E, W, extra):
    counts = rng.integers(0, 50, (L, E))
    block = Deployment.block(L, E, W)
    hosts = block.hosts.copy()
    for layer in range(L):
        for e in rng.choice(E, extra * W, replace=False):
            hosts[layer, e, int(rng.integers(W))] = True
    return [block, Deployment.single_copy(lpt_owners(counts, W), W), Deployment.with_hosts(block.owners, hosts, E // W + extra * W)]


class _Scaled:
    """Toy step prices are nanoseconds; scale them so searches finish within the replay."""

    def __init__(self, scorer, factor):
        self.scorer, self.factor = scorer, factor

    def __call__(self, routes, homes, deployment):
        return self.factor * self.scorer(routes, homes, deployment)

    @property
    def stats(self):
        return self.scorer.stats


# ----------------------------------------------------------------- pricing
def test_cached_scorer_and_compiled_lowering_match_the_evaluator_on_toy():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(1)
    routes = _routes(rng, L, E, K, 64, 5.0)
    homes = (np.arange(64) * W) // 64
    trace = RoutedStepTrace(routes, num_experts=E, world_size=W, home_x=homes)
    cs = CachedStepScorer(tp, "toy")
    for d in _deployments(rng, L, E, W, 1):
        ref, ref_layers = score_deployment(tp, "toy", trace, d)
        assert cs.score(routes, homes, d) == pytest.approx(ref, rel=1e-12)
        assert np.allclose(cs.score_layers(routes, homes, d), ref_layers)
        state = placement_state(trace, d)
        counts, traffic, dest = lower_dynamic(routes, homes, d.owners, d.hosts, want_dest=True)
        assert np.array_equal(traffic, state.traffic_lww)
        assert np.array_equal(counts.sum(axis=-1), trace.n_le)
        if hasattr(state, "routed_lew"):
            assert np.array_equal(counts, state.routed_lew)
        assert np.array_equal(dest, route_step(routes, homes, d.owners, d.hosts))
        assert np.array_equal(dest, route_step_fast(routes, homes, d.owners, d.hosts))
        c2, t2 = lower_dest(routes, homes, dest, E, W)
        assert np.array_equal(c2, counts) and np.array_equal(t2, traffic)
    assert cs.score(routes, homes, _deployments(rng, L, E, W, 1)[0]) and cs.stats["layer_hits"] > 0


def test_static_split_table_reproduces_its_own_fractions():
    tp, L, E, W, K = _toy()
    rng = np.random.default_rng(2)
    routes = _routes(rng, L, E, K, 96, 3.0)
    homes = (np.arange(96) * W) // 96
    d = _deployments(rng, L, E, W, 1)[2]
    dest = route_step(routes, homes, d.owners, d.hosts)
    fractions = fractions_from_dest(routes, homes, dest, d.hosts)
    split = dest_from_fractions(routes, homes, d.owners, d.hosts, fractions)
    ok = d.hosts[np.arange(L)[:, None, None], routes, split.astype(np.int64)]
    assert ok.all()
    # per (layer, expert, home) group the split honours the fractions up to one token
    again = fractions_from_dest(routes, homes, split, d.hosts)
    groups = np.stack([np.bincount(routes[layer].ravel() * W + np.repeat(homes, K), minlength=E * W) for layer in range(L)]).reshape(L, E, W)
    tol = np.divide(1.0, groups, out=np.ones_like(fractions[..., 0]), where=groups > 0)
    assert (np.abs(again - fractions).max(axis=-1) <= tol + 1e-12).all()


@pytest.mark.parametrize("name", ["a100_sxm_8x", "rtx3090_pcie_8x", "wafer_4x4_16"])
def test_cached_scorer_matches_score_deployment_on_packaged_platforms(name):
    platform = Platform.load(name)
    W = platform.world_size
    rng = np.random.default_rng(3)
    routes = _routes(rng, 2, 128, 8, 256, 6.0)
    homes = (np.arange(256) * W) // 256
    trace = RoutedStepTrace(routes, num_experts=128, world_size=W, home_x=homes)
    cs = CachedStepScorer(platform, SMALL)
    for d in _deployments(rng, 2, 128, W, 1):
        ref, ref_layers = score_deployment(platform, SMALL, trace, d)
        assert cs.score(routes, homes, d) == pytest.approx(ref, rel=1e-9)
        assert np.allclose(cs.score_layers(routes, homes, d), ref_layers)


def test_rank_loads_follow_the_routing_fractions():
    L, E, W, K = 2, 8, 2, 2
    d = Deployment.block(L, E, W)
    p = np.zeros((3, L, E))
    p[:, :, 0] = 1.0  # everything to expert 0 (rank 0)
    loads = rank_loads(p, [d, d], np.array([0, 1, 1]), K)
    assert loads.shape == (3, 2, L, W) and np.allclose(loads[:, :, :, 0], K) and np.allclose(loads[:, :, :, 1], 0.0)
    with pytest.raises(ValueError, match="normalized"):
        rank_loads(p * 2, [d], np.array([0, 1, 1]), K)


# ------------------------------------------------------------------ engine
def _corpus(L, E, K, W, n=90, seed=7):
    return synthetic_corpus(n, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=seed, mean_length=30, drift_period=30)


def _refresh(**kw):
    base = dict(tv_threshold=0.05, tv_window_steps=32, history_window_steps=4, history_stride_steps=4, search_seconds_per_layer=0.05, search_workers=1, control_workers=2, max_training_tokens=256)
    base.update(kw)
    return RefreshConfig(**base)


def test_fifo_replay_refreshes_installs_and_audits(tmp_path):
    tp, L, E, W, K = _toy()
    corpus = _corpus(L, E, K, W)
    scorer = _Scaled(CachedStepScorer(tp, "toy"), 1e5)
    ctrl = Controller(tp, "toy", Deployment.block(L, E, W), _refresh())
    caps = [6] * W
    raw = RawDirectory(tmp_path / "raw")
    result = ReplayEngine(corpus, scorer, [ctrl], config=ReplayConfig(max_queue=24, home_seat_caps=caps, charge_dispatch_time=True), raw_factory=raw).run()
    s = result.summary
    assert s["schema"] == SUMMARY_SCHEMA and s["metric_scope"] == METRIC_SCOPE
    assert s["total_processed_tokens"] == corpus.tokens == s["expected_tokens"]
    assert s["searches"] > 0 and s["installs"] > 0 and s["mapping_versions"] == [ctrl.version] == [s["installs"]]
    assert s["migrated_bytes"] > 0 and s["install_time_ns"] > 0
    assert s["scorer_cache"]["layer_misses"] > 0
    audit = audit_replay(result, corpus, home_seat_caps=caps)
    assert audit["status"] == "pass" and audit["installs"] == s["installs"] and audit["searches"] == s["searches"]
    manifest = raw.manifest()
    assert set(manifest) >= {"steps", "refreshes", "optimization", "completions"} and all(len(v["sha256"]) == 64 for v in manifest.values())
    searches = [r for r in read_log(tmp_path / "raw" / "refreshes.jsonl.gz") if r["event"] == "search_start"]
    assert all(r["history_max_end_ns"] <= r["time_ns"] <= r["ready_time_ns"] for r in searches)
    assert len({r["trigger_id"] for r in searches}) == len(searches)
    steps = list(read_log(tmp_path / "raw" / "steps.jsonl.gz"))
    assert max(r["live_count"] for r in steps) <= sum(caps) and all(r["mapping_version"] <= ctrl.version for r in steps)
    opt = list(read_log(tmp_path / "raw" / "optimization.jsonl.gz"))
    assert len(opt) == s["searches"] and all("train_before_ns" in o and "transfers" not in o for o in opt)


def test_two_clusters_with_placement_aware_admission_audit_clean():
    tp, L, E, W, K = _toy()
    corpus = _corpus(L, E, K, W, n=80, seed=8)
    scorer = _Scaled(CachedStepScorer(tp, "toy"), 1e5)
    ctrls = [Controller(tp, "toy", Deployment.block(L, E, W), _refresh()) for _ in range(2)]
    predictor = CausalPredictor(corpus, fit_aggregate_profiles(corpus, range(30), max_bin=12, min_bin_count=2))
    caps = [5] * W
    result = run_replay(corpus, scorer, ctrls, config=ReplayConfig(n_clusters=2, max_queue=16, home_seat_caps=caps, policy="affinity_load"), predictor=predictor)
    s = result.summary
    assert s["n_clusters"] == 2 and s["completed_requests"] == corpus.n_requests
    served = {r["cluster"] for r in result.raw["steps"]}
    assert served == {0, 1}
    assert audit_replay(result, corpus, home_seat_caps=caps)["status"] == "pass"
    assert json.loads(result.to_json())["summary"]["policy"] == "affinity_load"


def test_certificate_rejections_retain_the_incumbent_without_stalls():
    tp, L, E, W, K = _toy()
    corpus = _corpus(L, E, K, W, n=60, seed=9)
    scorer = _Scaled(CachedStepScorer(tp, "toy"), 1e5)
    ctrl = Controller(tp, "toy", Deployment.block(L, E, W), _refresh(trigger="periodic", periodic_interval_steps=16, kappa_pct=1000.0))
    caps = [6] * W
    result = run_replay(corpus, scorer, [ctrl], config=ReplayConfig(max_queue=24, home_seat_caps=caps))
    s = result.summary
    assert s["searches"] > 0 and s["installs"] == 0 and s["retained_incumbents"] == s["searches"] - s["discarded_pending_searches"]
    assert s["install_time_ns"] == 0 and s["migrated_bytes"] == 0 and s["mapping_versions"] == [0]
    assert audit_replay(result, corpus, home_seat_caps=caps)["status"] == "pass"
    installs = [r for r in result.raw["refreshes"] if r["event"] == "install_start"]
    assert installs and all(not r["accepted"] and r["duration_ns"] == 0 for r in installs)


def test_no_trigger_replay_never_searches_and_config_is_validated():
    tp, L, E, W, K = _toy()
    corpus = _corpus(L, E, K, W, n=30, seed=10)
    scorer = CachedStepScorer(tp, "toy")
    ctrl = Controller(tp, "toy", Deployment.block(L, E, W), RefreshConfig(trigger="none"))
    result = run_replay(corpus, scorer, [ctrl], config=ReplayConfig(max_queue=8, home_seat_caps=[4] * W))
    assert result.summary["searches"] == 0 and result.summary["trigger"] == "none"
    assert audit_replay(result, corpus, home_seat_caps=[4] * W)["status"] == "pass"
    with pytest.raises(ValueError, match="policy"):
        ReplayConfig(policy="random")
    with pytest.raises(ValueError, match="predictor"):
        ReplayEngine(corpus, scorer, [ctrl], config=ReplayConfig(policy="load", home_seat_caps=[4] * W))
    with pytest.raises(ValueError, match="one controller"):
        ReplayEngine(corpus, scorer, [ctrl], config=ReplayConfig(n_clusters=2, home_seat_caps=[4] * W))


def test_jsonl_log_round_trip(tmp_path):
    log = JsonlLog(tmp_path / "x.jsonl.gz")
    log.append({"a": 1})
    log.append({"b": [1, 2]})
    assert len(log) == 2 and list(log) == [{"a": 1}, {"b": [1, 2]}] and list(read_log(tmp_path / "x.jsonl.gz")) == list(log)
    assert log.metadata()["rows"] == 2 and list(read_log(tmp_path / "missing.jsonl.gz")) == []
    with pytest.raises(FileExistsError):
        JsonlLog(tmp_path / "x.jsonl.gz")


def test_numba_twin_is_bound():
    assert HAS_NUMBA
