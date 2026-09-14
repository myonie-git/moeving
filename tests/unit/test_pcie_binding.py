"""PCIe binding of the M1 kernel: parity with the validated evaluator stack.

Pins (1) the vendored NUMA resource graph and layer recurrence to the PCIe
evaluator script, (2) the numba grouped-K3 twin to the Python solver (bitwise
on random matrices), (3) the kernel's per-layer sum to the reporting scorer,
and (4) the screen-tier bookkeeping of ``IncrementalScorer``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from moeving.evaluator import IncrementalScorer, PlacementState, RoutedStepTrace, load_model_profile
from moeving.evaluator.comm.numba_k3 import NumbaGroupedK3A2ACompletion
from moeving.evaluator.platform_pcie import (
    PcieBindingSpec,
    build_numa_wpf,
    build_pcie_profile,
    predict_recurrent_ns,
)

ROOT = Path(__file__).resolve().parents[2]



def _random_routes(rng, layers=3, tokens=64, experts=128, top_k=8):
    routes = np.stack(
        [
            np.stack([rng.choice(experts, size=top_k, replace=False) for _ in range(tokens)])
            for _ in range(layers)
        ]
    )
    return np.ascontiguousarray(routes, dtype=np.int64)



def test_numba_k3_matches_python_k3_bitwise():
    ref = build_numa_wpf(fixed_iterations=3)
    fast = NumbaGroupedK3A2ACompletion(ref, emit_details=True)
    rng = np.random.default_rng(11)
    for case in range(60):
        rows = rng.integers(0, 2000, size=(8, 8))
        if case % 3 == 1:
            rows = rows * (rng.random((8, 8)) < 0.4)
        if case % 5 == 4:
            rows[rng.integers(8)] = 0
        release = np.zeros(8) if case % 2 == 0 else rng.random(8) * 4e6
        a = ref.complete(tuple(release), rows, 8192, phase="combine", layer=2)
        b = fast.complete(tuple(release), rows, 8192, phase="combine", layer=2)
        assert a.done_ns_r == b.done_ns_r
        assert a.tx_done_ns_r == b.tx_done_ns_r
        assert a.rx_done_ns_r == b.rx_done_ns_r
        assert a.regime == b.regime
        for sa, sb in zip(a.critical_rx_suffix_r, b.critical_rx_suffix_r, strict=True):
            if sa is None:
                assert sb is None
            else:
                assert (sa["source"], sa["flow_id"], sa["finish_ns"]) == (
                    sb["source"],
                    sb["flow_id"],
                    sb["finish_ns"],
                )
        assert a.details["flow_done_ns_by_id"] == b.details["flow_done_ns_by_id"]
        assert a.details["bottleneck_resource_by_id"] == b.details["bottleneck_resource_by_id"]


def test_numba_k3_rejects_non_k3_reference():
    with pytest.raises(ValueError):
        NumbaGroupedK3A2ACompletion(build_numa_wpf(fixed_iterations=None))


@pytest.mark.parametrize("solver", ["k3", "exact"])
def test_kernel_layer_sum_equals_reporting_scorer(solver):
    model = load_model_profile("qwen235b")
    profile = build_pcie_profile(PcieBindingSpec(solver=solver), model)
    rng = np.random.default_rng(3)
    routes = _random_routes(rng, layers=2, tokens=64)
    routes = np.concatenate([routes] * 47, axis=0)  # 94 layers like the model
    trace = RoutedStepTrace(routes, num_experts=model.num_experts, world_size=8)
    state = PlacementState(trace, trace.round_robin_owner_baseline())
    scorer = IncrementalScorer(profile, model, state)
    assert scorer.total_fast() == pytest.approx(scorer.score_exact("rr"), rel=1e-12)
    # and the exact tier equals the reporting scorer's own recurrence on the same work
    work = state.to_work("rr")
    core = profile.core_ns_lr(work)
    ref = profile.estimator.reference_models[solver]
    assert predict_recurrent_ns(ref, work, core, model.dispatch_row_bytes) == pytest.approx(
        profile.score_with(model, work, solver), rel=0
    )
    assert scorer.score_exact("rr") == pytest.approx(profile.score_with(model, work, solver), rel=0)


def test_screen_tier_bookkeeping_and_consistency():
    model = load_model_profile("qwen235b")
    profile = build_pcie_profile(PcieBindingSpec(solver="exact"), model)
    assert profile.estimator.screen_phase_models is not None
    rng = np.random.default_rng(5)
    routes = np.concatenate([_random_routes(rng, layers=1, tokens=128)] * model.num_layers)
    trace = RoutedStepTrace(routes, num_experts=model.num_experts, world_size=8)
    state = PlacementState(trace, trace.block_owner_baseline())
    scorer = IncrementalScorer(profile, model, state)
    assert scorer.has_screen
    owners = scorer.state.owners_le[0]
    passed = rejected = 0
    for _ in range(40):
        a, b = rng.choice(model.num_experts, size=2, replace=False)
        if owners[a] == owners[b]:
            continue
        before = (scorer.layer_advance(0), scorer._screen_advance_l[0])
        applied = scorer.apply_swap(0, int(a), int(b))
        if applied.screen_rejected:
            rejected += 1
            assert applied.delta_ns >= 0.0
            assert scorer.layer_advance(0) == before[0]
        else:
            passed += 1
            # bound verdict recomputed from scratch must match the cache
            assert scorer.layer_advance(0) == pytest.approx(
                scorer._compute_layer(0), rel=0
            )
        scorer.undo(applied)
        assert (scorer.layer_advance(0), scorer._screen_advance_l[0]) == before
    stats = scorer.screen_stats
    assert stats["screen_calls"] == passed + rejected
    assert stats["bound_calls"] == passed
    # cache still consistent with a from-scratch evaluation
    assert scorer.layer_advance(0) == pytest.approx(scorer._compute_layer(0), rel=0)
    assert scorer._screen_advance_l[0] == pytest.approx(scorer._compute_layer_screen(0), rel=0)
