"""Wafer-scale mesh binding: graph pins, compiled K3 parity, platform façade, floor."""

from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator import (
    IncrementalScorer,
    PlacementState,
    Platform,
    RoutedStepTrace,
    load_model_profile,
)
from moeving.evaluator.compute.fused_wave import card_profile_path, wave_profile_sha256
from moeving.evaluator.platform_mesh import (
    MeshBindingSpec,
    build_mesh_profile,
    build_mesh_wpf,
    mesh_graph_fingerprint,
    mesh_port_graph,
)
from moeving.optimizer.floor import extract_floor_params_mesh, layer_floor

numba = pytest.importorskip("numba")

FINGERPRINT_4X4_XY = "6dc9f10b6091"


def _random_routes(rng, layers, tokens=64, experts=128, top_k=8):
    return np.ascontiguousarray(
        np.stack([np.stack([rng.choice(experts, size=top_k, replace=False) for _ in range(tokens)]) for _ in range(layers)]), dtype=np.int64
    )


def test_mesh_graphs_are_pinned():
    paths, capacity, latency = mesh_port_graph("xy", 8)
    assert len(capacity) == 32 and {float(v) for v in capacity.values()} == {160.0}
    paths16, capacity16, latency16 = mesh_port_graph("xy", 16)
    assert len(capacity16) == 88 and {float(v) for v in capacity16.values()} == {160.0}
    assert mesh_graph_fingerprint(paths16, capacity16, latency16).startswith(FINGERPRINT_4X4_XY)
    model = build_mesh_wpf(fixed_iterations=None, world=16)
    assert model.path_uses_sd == paths16 and model.active_startup_ns == 100.0
    assert model.receiver_gate_eta == 0.0 and model.policy == "port_equal_share"


def test_numba_k3_matches_python_k3_on_the_mesh_graph():
    from moeving.evaluator.comm.numba_k3 import NumbaGroupedK3A2ACompletion

    ref = build_mesh_wpf(fixed_iterations=3, world=16)
    fast = NumbaGroupedK3A2ACompletion(ref, emit_details=True)
    rng = np.random.default_rng(23)
    for case in range(20):
        rows = rng.integers(0, 3000, size=(16, 16))
        if case % 3 == 0:
            rows = rows * (rng.random((16, 16)) < 0.5)
        release = np.zeros(16) if case % 2 == 0 else rng.random(16) * 3e6
        a = ref.complete(tuple(release), rows, 8192)
        b = fast.complete(tuple(release), rows, 8192)
        assert a.done_ns_r == b.done_ns_r and a.tx_done_ns_r == b.tx_done_ns_r and a.rx_done_ns_r == b.rx_done_ns_r


@pytest.mark.parametrize("solver", ["k3", "exact"])
def test_mesh_kernel_sum_equals_reporting_scorer(solver):
    model = load_model_profile("qwen235b")
    profile = build_mesh_profile(MeshBindingSpec(solver=solver, world=16), model)
    assert profile.provenance["core_profile"]["sha256"] == wave_profile_sha256(card_profile_path("a100"))
    rng = np.random.default_rng(3)
    routes = np.concatenate([_random_routes(rng, layers=2, tokens=64)] * 2)
    small = load_model_profile({"name": "qwen3-235b-a22b", "num_layers": 4, "num_experts": 128, "top_k": 8, "hidden_size": 4096, "intermediate_size": 1536})
    trace = RoutedStepTrace(routes, num_experts=128, world_size=16)
    scorer = IncrementalScorer(profile, small, PlacementState(trace, trace.block_owner_baseline()))
    assert scorer.total_fast() == pytest.approx(scorer.score_exact("A"), rel=1e-12)


def test_wafer_platform_scores_and_matches_python_reference():
    platform = Platform.load("wafer_4x4_16")
    assert platform.world_size == 16
    spec = platform.model_spec("qwen30b")
    rng = np.random.default_rng(1)
    routes = _random_routes(rng, layers=spec.num_layers, tokens=32)
    trace = RoutedStepTrace(routes, num_experts=spec.num_experts, world_size=16)
    owners = trace.block_owner_baseline()
    fast = platform.score("qwen30b", trace, owners)
    reference = platform.scorer("qwen30b").score_with(spec, platform.lower(trace, owners), "k3")
    assert fast == pytest.approx(reference, rel=0)
    assert platform.incremental("qwen30b", trace, owners).score_exact("x") == pytest.approx(fast, rel=0)


def test_mesh_floor_is_valid_and_below_advance():
    model = load_model_profile("qwen235b")
    profile = build_mesh_profile(MeshBindingSpec(solver="k3", world=16), model)
    params = extract_floor_params_mesh(profile, model, 8)
    assert params.tx_bytes_per_ns >= 160.0 and params.rx_bytes_per_ns >= 160.0
    rng = np.random.default_rng(5)
    routes = np.concatenate([_random_routes(rng, 1, tokens=256)] * model.num_layers)
    trace = RoutedStepTrace(routes, num_experts=model.num_experts, world_size=16)
    for owners in (trace.block_owner_baseline(), trace.round_robin_owner_baseline()):
        scorer = IncrementalScorer(profile, model, PlacementState(trace, owners))
        result = layer_floor(trace, 0, params, mode="aggregated")
        assert 0 < result.floor_ns <= scorer.layer_advance(0)
