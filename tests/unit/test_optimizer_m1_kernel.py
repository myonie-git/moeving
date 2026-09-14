"""M1a gates: lowering reference, incremental integrity, fast-vs-exact drift."""

from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator import (
    V3_FUSED018_WAVE_SCORER_ID,
    EndpointRates,
    IncrementalScorer,
    LinearRowLocalStageCost,
    MoEModelSpec,
    NvlinkEndpointPhaseModel,
    PlacementState,
    ReadyTimeNvlinkCostModel,
    RoutedStepTrace,
    build_frozen_v3_scorers,
)
from moeving.evaluator.cost import CoreEstimate

LAYERS, TOKENS, TOP_K, EXPERTS, WORLD = 3, 64, 3, 16, 4


class StaircaseToyCore:
    """Nonlinear per-rank Core mirroring the fused evaluation loop shape."""

    name = "toy-staircase"

    def layer_key(self, model: MoEModelSpec, layer: int) -> object:
        return layer

    def rank_time_ns(self, model, layer, counts, received_rows, resident_slots):
        del model, layer
        if not counts:
            return 0.0
        tiles = sum((count + 3) // 4 for count in counts)
        waves = -(-tiles // 5)
        return (
            100.0 * waves
            + 7.0 * len(counts)
            + 0.5 * received_rows
            + 1.0 * resident_slots
        )

    def estimate(self, model: MoEModelSpec, work) -> CoreEstimate:
        values = []
        for layer in range(work.num_layers):
            row = []
            for rank in range(work.num_endpoints):
                counts = tuple(
                    count for count in work.assignments_lre[layer][rank] if count > 0
                )
                rows_in = sum(
                    work.dispatch_rows_lsd[layer][source][rank]
                    for source in range(work.num_endpoints)
                )
                slots = work.resident_slots_lr[layer][rank]
                row.append(self.rank_time_ns(model, layer, counts, rows_in, slots))
            values.append(tuple(row))
        return CoreEstimate(core_ns_lr=tuple(values), estimate_kind="toy")


def _random_trace(seed: int = 0) -> RoutedStepTrace:
    rng = np.random.default_rng(seed)
    scores = rng.random((LAYERS, TOKENS, EXPERTS))
    routes = np.argsort(scores, axis=2)[:, :, :TOP_K].astype(np.int64)
    return RoutedStepTrace(routes, num_experts=EXPERTS, world_size=WORLD)


def _model() -> MoEModelSpec:
    return MoEModelSpec.swiglu(
        name="toy-model",
        num_layers=LAYERS,
        num_experts=EXPERTS,
        top_k=TOP_K,
        hidden_size=4,
        intermediate_size=8,
        activation_dtype_bytes=2,
        output_dtype_bytes=2,
    )


def _scorer_profile(core: StaircaseToyCore):
    endpoint = NvlinkEndpointPhaseModel(
        rates_by_regime={
            "multi": EndpointRates(8.0, 8.0, active_startup_ns=50.0),
            "single_destination": EndpointRates(8.0, 4.0, active_startup_ns=80.0),
        }
    )
    template = ReadyTimeNvlinkCostModel(
        platform_id="toy-platform",
        profile_id="toy-v3",
        core=core,
        dispatch=endpoint,
        combine=endpoint,
        local=LinearRowLocalStageCost(),
        phase_release_contract="rank_ready",
        schedule_contract="settled",
    )
    scorers = build_frozen_v3_scorers(
        template, lut_core=core, v11_core=core, fused018_wave_core=core
    )
    return scorers[V3_FUSED018_WAVE_SCORER_ID]


def _naive_lower(trace: RoutedStepTrace, owners: np.ndarray):
    n = np.zeros((LAYERS, WORLD, EXPERTS), dtype=np.int64)
    dispatch = np.zeros((LAYERS, WORLD, WORLD), dtype=np.int64)
    for layer in range(LAYERS):
        for token in range(TOKENS):
            destinations = {
                int(owners[layer, expert])
                for expert in trace.routes_lxk[layer, token]
            }
            for destination in destinations:
                dispatch[layer, trace.home_x[token], destination] += 1
            for expert in trace.routes_lxk[layer, token]:
                n[layer, int(owners[layer, expert]), int(expert)] += 1
    return n, dispatch, dispatch.transpose(0, 2, 1)


def _random_walk(state: PlacementState, steps: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        layer = int(rng.integers(LAYERS))
        expert = int(rng.integers(EXPERTS))
        current = int(state.owners_le[layer, expert])
        dst = int((current + 1 + rng.integers(WORLD - 1)) % WORLD)
        yield layer, expert, dst


def test_gate1_lowering_matches_naive_reference() -> None:
    trace = _random_trace()
    for owners in (
        trace.block_owner_baseline(),
        trace.round_robin_owner_baseline(),
    ):
        state = PlacementState(trace, owners)
        work = state.to_work("check")
        n, dispatch, combine = _naive_lower(trace, owners)
        assert np.array_equal(np.array(work.assignments_lre), n)
        assert np.array_equal(np.array(work.dispatch_rows_lsd), dispatch)
        assert np.array_equal(np.array(work.combine_rows_lsd), combine)
        # diagonal (local) rows are present: every token has some destination
        assert dispatch.sum() >= TOKENS * LAYERS


def test_gate2_incremental_state_matches_rebuild_after_walk() -> None:
    trace = _random_trace()
    state = PlacementState(trace, trace.block_owner_baseline())
    for layer, expert, dst in _random_walk(state, steps=300):
        state.apply_move(layer, expert, dst)
    for layer in range(LAYERS):
        hits, traffic = state.rebuild_layer(layer)
        assert np.array_equal(state.hits_lxw[layer], hits)
        assert np.array_equal(state.traffic_lww[layer], traffic)
        assert np.array_equal(
            state.owned_counts_lw[layer],
            np.bincount(state.owners_le[layer], minlength=WORLD),
        )
    n, dispatch, combine = _naive_lower(trace, state.owners_le)
    work = state.to_work("post-walk")
    assert np.array_equal(np.array(work.assignments_lre), n)
    assert np.array_equal(np.array(work.dispatch_rows_lsd), dispatch)


def test_gate3_fast_tier_tracks_frozen_scorer() -> None:
    trace = _random_trace()
    core = StaircaseToyCore()
    profile = _scorer_profile(core)
    state = PlacementState(trace, trace.block_owner_baseline())
    scorer = IncrementalScorer(profile, _model(), state)
    scorer.verify_core_adapter()
    for step, (layer, expert, dst) in enumerate(_random_walk(state, steps=120)):
        if int(state.owners_le[layer, expert]) == dst:
            continue
        scorer.apply_move(layer, expert, dst)
        if step % 20 == 0:
            fast = scorer.total_fast()
            exact = scorer.score_exact()
            assert exact > 0.0
            assert abs(fast - exact) / exact < 1e-9
    scorer.verify_core_adapter()


def test_delta_and_undo_are_exact() -> None:
    trace = _random_trace(seed=7)
    core = StaircaseToyCore()
    profile = _scorer_profile(core)
    state = PlacementState(trace, trace.block_owner_baseline())
    scorer = IncrementalScorer(profile, _model(), state)
    before_total = scorer.total_fast()
    before_owners = state.owners_le.copy()
    before_traffic = state.traffic_lww.copy()

    peeked = scorer.peek_move(0, 3, 2)
    assert scorer.total_fast() == before_total
    assert np.array_equal(state.owners_le, before_owners)
    assert np.array_equal(state.traffic_lww, before_traffic)

    applied = scorer.apply_move(0, 3, 2)
    assert applied.delta_ns == peeked
    assert scorer.total_fast() == before_total + applied.delta_ns
    scorer.undo(applied)
    assert scorer.total_fast() == before_total
    assert np.array_equal(state.owners_le, before_owners)
    assert np.array_equal(state.traffic_lww, before_traffic)


def test_swap_preserves_equal_capacity() -> None:
    trace = _random_trace(seed=9)
    core = StaircaseToyCore()
    profile = _scorer_profile(core)
    state = PlacementState(trace, trace.block_owner_baseline())
    scorer = IncrementalScorer(profile, _model(), state)
    expert_a = 0
    expert_b = EXPERTS - 1
    assert int(state.owners_le[0, expert_a]) != int(state.owners_le[0, expert_b])
    counts_before = state.owned_counts_lw[0].copy()
    scorer.apply_swap(0, expert_a, expert_b)
    assert np.array_equal(state.owned_counts_lw[0], counts_before)
    fast = scorer.total_fast()
    exact = scorer.score_exact()
    assert abs(fast - exact) / exact < 1e-9


def test_exact_counts_resident_mode_follows_moves() -> None:
    trace = _random_trace(seed=11)
    state = PlacementState(
        trace, trace.block_owner_baseline(), resident_mode="exact_counts"
    )
    per_rank = EXPERTS // WORLD
    assert state.resident_slots(0) == tuple(per_rank for _ in range(WORLD))
    expert = 0
    src = int(state.owners_le[0, expert])
    dst = (src + 1) % WORLD
    state.apply_move(0, expert, dst)
    slots = state.resident_slots(0)
    assert slots[src] == per_rank - 1
    assert slots[dst] == per_rank + 1


def test_kernel_rejects_wrong_contracts() -> None:
    trace = _random_trace(seed=13)
    core = StaircaseToyCore()
    endpoint = NvlinkEndpointPhaseModel(
        rates_by_regime={"multi": EndpointRates(8.0, 8.0)}
    )
    async_template = ReadyTimeNvlinkCostModel(
        platform_id="toy-platform",
        profile_id="toy-async",
        core=core,
        dispatch=endpoint,
        combine=endpoint,
        local=LinearRowLocalStageCost(),
        phase_release_contract="rank_ready",
        schedule_contract="async",
    )
    from moeving.evaluator.contract import FrozenV3Scorer

    bad_profile = FrozenV3Scorer(
        scorer_id="toy-async",
        contract_id="toy",
        purpose="test",
        estimator=async_template,
    )
    state = PlacementState(trace, trace.block_owner_baseline())
    with pytest.raises(ValueError):
        IncrementalScorer(bad_profile, _model(), state)
