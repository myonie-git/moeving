"""PCIe-specific optimizer pieces: resource-directed candidates and the ablation hooks."""

from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator import IncrementalScorer, PlacementState, RoutedStepTrace, load_model_profile
from moeving.evaluator.platform_pcie import PcieBindingSpec, build_pcie_profile
from moeving.optimizer import SearchConfig, search_layer
from moeving.optimizer.floor import extract_floor_params_pcie, layer_floor
from moeving.optimizer.moves import ResourceDirectedCandidates
from moeving.optimizer.moves_resource import pcie_layer_witness


def _random_routes(rng, layers, tokens=64, experts=128, top_k=8):
    return np.ascontiguousarray(
        np.stack([np.stack([rng.choice(experts, size=top_k, replace=False) for _ in range(tokens)]) for _ in range(layers)]), dtype=np.int64
    )


def test_pcie_floor_is_below_the_kernel_advance():
    model = load_model_profile("qwen235b")
    profile = build_pcie_profile(PcieBindingSpec(solver="k3"), model)
    params = extract_floor_params_pcie(profile, model, model.num_experts // 8)
    assert params.tx_bytes_per_ns == 25.0 and params.rx_bytes_per_ns == 25.0 and params.rho_ns_per_assignment > 0
    rng = np.random.default_rng(9)
    routes = np.concatenate([_random_routes(rng, layers=1, tokens=256)] * model.num_layers)
    trace = RoutedStepTrace(routes, num_experts=model.num_experts, world_size=8)
    for owners in (trace.block_owner_baseline(), trace.round_robin_owner_baseline()):
        scorer = IncrementalScorer(profile, model, PlacementState(trace, owners))
        result = layer_floor(trace, 0, params, mode="aggregated")
        assert 0 < result.floor_ns <= scorer.layer_advance(0)


def test_resource_directed_candidates_plug_into_the_layer_search():
    model = load_model_profile("qwen235b")
    profile = build_pcie_profile(PcieBindingSpec(solver="k3"), model)
    rng = np.random.default_rng(21)
    routes = np.concatenate([_random_routes(rng, layers=1, tokens=512)] * model.num_layers)
    trace = RoutedStepTrace(routes, num_experts=model.num_experts, world_size=8)
    scorer = IncrementalScorer(profile, model, PlacementState(trace, trace.block_owner_baseline()))
    k3 = profile.estimator.witness_model
    witness = pcie_layer_witness(scorer, 0, k3)
    assert witness.kind in ("host_write", "host_read", "inter_numa", "gpu_tx", "gpu_rx", "core")
    assert 0 <= witness.critical_rank < 8
    gen = ResourceDirectedCandidates(k3, profile.spec.node_by_rank)
    pairs = gen(scorer, 0, np.random.default_rng(1), 64)
    assert 0 < len(pairs) <= 64
    owners = scorer.state.owners_le[0]
    assert all(owners[a] != owners[b] for a, b in pairs)
    start = scorer.layer_advance(0)
    config = SearchConfig(seconds_per_layer=None, max_evaluations=80, max_kicks=0, candidate_fn=gen)
    report = search_layer(scorer, trace, 0, config, np.random.default_rng(2), experts_per_rank=16)
    assert scorer.layer_advance(0) <= start and report.swaps_evaluated > 0
    assert scorer.layer_advance(0) == pytest.approx(scorer._compute_layer(0), rel=0)
