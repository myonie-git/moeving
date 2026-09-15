"""Replica-phase gates: state integrity, kernel exactness, floor validity."""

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
    ReplicaPlacementState,
    RoutedStepTrace,
    build_frozen_v3_scorers,
)
from moeving.evaluator.cost import CoreEstimate
from moeving.optimizer.floor import FloorParams, layer_floor, layer_floor_replica
from moeving.optimizer.replicas import ReplicaSearchConfig, optimize_step_replicas

LAYERS, TOKENS, TOP_K, EXPERTS, WORLD = 2, 64, 3, 16, 4
EPR = EXPERTS // WORLD


class StaircaseToyCore:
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


def _profile():
    core = StaircaseToyCore()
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
    return build_frozen_v3_scorers(
        template, lut_core=core, v11_core=core, fused018_wave_core=core
    )[V3_FUSED018_WAVE_SCORER_ID]


def _model():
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


def _skewed_trace(seed: int = 51) -> RoutedStepTrace:
    rng = np.random.default_rng(seed)
    popularity = 1.0 / np.arange(1, EXPERTS + 1) ** 1.6
    routes = np.empty((LAYERS, TOKENS, TOP_K), dtype=np.int64)
    for layer in range(LAYERS):
        scores = np.log(popularity)[None, :] + rng.gumbel(size=(TOKENS, EXPERTS))
        routes[layer] = np.argsort(-scores, axis=1)[:, :TOP_K]
    return RoutedStepTrace(routes, num_experts=EXPERTS, world_size=WORLD)


def _toy_params() -> FloorParams:
    model = _model()
    return FloorParams(
        tx_bytes_per_ns=8.0,
        rx_bytes_per_ns=8.0,
        dispatch_row_bytes=model.dispatch_row_bytes,
        combine_row_bytes=model.combine_row_bytes,
        overhead_a_ns=4.0,
        overhead_b_ns_per_row=0.5,
        rho_ns_per_assignment=5.0,
        floor_hull_lines=((100.0, 7.0),),
        experts_per_rank=EPR,
        provenance="toy-hand-derived",
    )


def _random_replica_state(
    trace: RoutedStepTrace, rng: np.random.Generator, extra: int
) -> ReplicaPlacementState:
    state = ReplicaPlacementState(
        trace,
        trace.block_owner_baseline(),
        slot_cap_per_rank=EPR + extra,
    )
    for layer in range(trace.num_layers):
        for _ in range(extra * WORLD // 2):
            expert = int(rng.integers(EXPERTS))
            rank = int(rng.integers(WORLD))
            if (
                state.has_host(layer, expert, rank)
                or state.resident_lw[layer, rank] >= state.slot_cap_per_rank
            ):
                continue
            state.add_host(layer, expert, rank)
            positions = np.arange(len(trace.tokens_of(layer, expert)))
            take = rng.random(len(positions)) < rng.random()
            if take.any():
                state.reroute(layer, expert, positions[take], rank)
    return state


def test_replica_state_single_copy_matches_placement_state() -> None:
    trace = _skewed_trace()
    owners = trace.block_owner_baseline()
    single = PlacementState(trace, owners)
    replica = ReplicaPlacementState(trace, owners, slot_cap_per_rank=EPR)
    work_a = single.to_work("x")
    work_b = replica.to_work("x")
    assert work_a.assignments_lre == work_b.assignments_lre
    assert work_a.dispatch_rows_lsd == work_b.dispatch_rows_lsd
    assert work_a.resident_slots_lr == work_b.resident_slots_lr


def test_replica_state_integrity_after_random_operations() -> None:
    trace = _skewed_trace(seed=52)
    rng = np.random.default_rng(9)
    state = _random_replica_state(trace, rng, extra=2)
    for layer in range(trace.num_layers):
        state.verify_layer(layer)
        assert state.slots_ok(layer)
    # reroute_back restores exactly
    layer, expert = 0, int(np.argmax(trace.n_le[0]))
    before_hits = state.hits_lxw[layer].copy()
    before_traffic = state.traffic_lww[layer].copy()
    target = int(np.nonzero(state.hosts_lew[layer, expert])[0][0])
    positions = np.arange(len(trace.tokens_of(layer, expert)))
    moved, old = state.reroute(layer, expert, positions, target)
    state.reroute_back(layer, expert, moved, old)
    assert np.array_equal(state.hits_lxw[layer], before_hits)
    assert np.array_equal(state.traffic_lww[layer], before_traffic)


def test_kernel_exact_on_replica_state() -> None:
    trace = _skewed_trace(seed=53)
    rng = np.random.default_rng(11)
    state = _random_replica_state(trace, rng, extra=2)
    scorer = IncrementalScorer(_profile(), _model(), state)
    fast = scorer.total_fast()
    exact = scorer.score_exact()
    assert exact > 0.0
    assert abs(fast - exact) / exact < 1e-9


def test_replica_floor_valid_over_replica_space_and_below_single_copy() -> None:
    trace = _skewed_trace(seed=54)
    params = _toy_params()
    profile = _profile()
    model = _model()
    extra = 2
    floor_replica = layer_floor_replica(
        trace, 0, params, extra_slots_per_rank=extra
    ).floor_ns
    floor_single = layer_floor(trace, 0, params, mode="exact").floor_ns
    assert floor_replica <= floor_single * (1 + 1e-9)
    assert floor_replica > 0.0
    rng = np.random.default_rng(13)
    for _ in range(12):
        state = _random_replica_state(trace, rng, extra=extra)
        scorer = IncrementalScorer(profile, model, state)
        assert floor_replica <= scorer.layer_advance(0) * (1 + 1e-9)


def test_replica_search_never_worsens_and_respects_budget() -> None:
    trace = _skewed_trace(seed=55)
    profile = _profile()
    model = _model()
    owners = trace.block_owner_baseline()
    single = IncrementalScorer(profile, model, PlacementState(trace, owners))
    single_total = single.score_exact()
    config = ReplicaSearchConfig(
        extra_slots_per_rank=2, seconds_per_layer=3.0, rng_seed=7
    )
    state, report = optimize_step_replicas(
        profile, model, trace, owners, config=config
    )
    for layer in range(trace.num_layers):
        state.verify_layer(layer)
        assert state.slots_ok(layer)
    final = IncrementalScorer(profile, model, state).score_exact()
    assert final <= single_total * (1 + 1e-12)
    assert abs(report.total_final_ns - final) / final < 1e-9
    # the skewed trace leaves room: at least one copy should pay off
    assert report.copies_kept >= 1


def test_replica_state_guards() -> None:
    trace = _skewed_trace(seed=56)
    state = ReplicaPlacementState(
        trace, trace.block_owner_baseline(), slot_cap_per_rank=EPR + 1
    )
    expert = int(np.argmax(trace.n_le[0]))
    home = int(np.nonzero(state.hosts_lew[0, expert])[0][0])
    other = (home + 1) % WORLD
    with pytest.raises(ValueError):
        state.reroute(0, expert, np.array([0]), other)  # not a host yet
    state.add_host(0, expert, other)
    with pytest.raises(ValueError):
        state.add_host(0, expert, other)
    positions = np.arange(len(trace.tokens_of(0, expert)))
    state.reroute(0, expert, positions, other)
    with pytest.raises(ValueError):
        state.remove_host(0, expert, other)  # still serving assignments
    state.reroute(0, expert, positions, home)
    state.remove_host(0, expert, other)
    with pytest.raises(ValueError):
        state.remove_host(0, expert, home)  # last host
