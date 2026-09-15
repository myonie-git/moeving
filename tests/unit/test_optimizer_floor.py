"""M1b gates: the LP floor never exceeds any evaluated placement's cost."""

from __future__ import annotations

from itertools import combinations

import numpy as np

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
from moeving.evaluator.compute.wave_core import Fused018WaveCoreCost
from moeving.evaluator.cost import CoreEstimate
from moeving.optimizer.floor import (
    FloorParams,
    _linear_wave_slope,
    _lower_hull_lines,
    layer_floor,
)


class StaircaseToyCore:
    """Same nonlinear toy semantics as the kernel gate (fused-style loop)."""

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


def _profile(core: StaircaseToyCore):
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


def _toy_params(epr: int, dispatch_bytes: int, combine_bytes: int) -> FloorParams:
    """Hand-derived valid constants for ``StaircaseToyCore`` + the toy PAP.

    rank_time >= 4*alpha + 0.5*recv + 5*assignments   (100*ceil(tiles/5) >=
    20*tiles >= 5*n; the +7K and slots terms are dropped)
    rank_time >= (4+100)*alpha + 0.5*recv + 7*K       (any hot rank runs at
    least one wave of 100ns; slots term dropped)
    rates: fastest regime is 8.0 both ways; startups dropped.
    """

    return FloorParams(
        tx_bytes_per_ns=8.0,
        rx_bytes_per_ns=8.0,
        dispatch_row_bytes=dispatch_bytes,
        combine_row_bytes=combine_bytes,
        overhead_a_ns=4.0,
        overhead_b_ns_per_row=0.5,
        rho_ns_per_assignment=5.0,
        floor_hull_lines=((100.0, 7.0),),
        experts_per_rank=epr,
        provenance="toy-hand-derived",
    )


def _model(layers: int, experts: int, top_k: int) -> MoEModelSpec:
    return MoEModelSpec.swiglu(
        name="toy-model",
        num_layers=layers,
        num_experts=experts,
        top_k=top_k,
        hidden_size=4,
        intermediate_size=8,
        activation_dtype_bytes=2,
        output_dtype_bytes=2,
    )


def test_floor_below_bruteforce_min_on_tiny_instance() -> None:
    experts, world, tokens, top_k = 8, 2, 16, 2
    rng = np.random.default_rng(5)
    scores = rng.random((1, tokens, experts))
    routes = np.argsort(scores, axis=2)[:, :, :top_k].astype(np.int64)
    trace = RoutedStepTrace(routes, num_experts=experts, world_size=world)
    model = _model(1, experts, top_k)
    profile = _profile(StaircaseToyCore())
    params = _toy_params(4, model.dispatch_row_bytes, model.combine_row_bytes)

    best = float("inf")
    costs = []
    for rank0_set in combinations(range(experts), 4):
        owners = np.ones((1, experts), dtype=np.int64)
        owners[0, list(rank0_set)] = 0
        state = PlacementState(trace, owners)
        cost = profile.score(model, state.to_work("bf"))
        costs.append(cost)
        best = min(best, cost)
    result = layer_floor(trace, 0, params)
    assert result.floor_ns > 0.0
    assert result.floor_ns <= best * (1.0 + 1e-9), (
        f"floor {result.floor_ns} violates brute-force min {best}"
    )
    # the floor is not vacuous: it clears a decent share of the optimum
    assert result.floor_ns >= 0.1 * best


def test_floor_below_many_placements_on_larger_toy() -> None:
    layers, tokens, top_k, experts, world = 2, 64, 3, 16, 4
    rng = np.random.default_rng(6)
    scores = rng.random((layers, tokens, experts))
    routes = np.argsort(scores, axis=2)[:, :, :top_k].astype(np.int64)
    trace = RoutedStepTrace(routes, num_experts=experts, world_size=world)
    model = _model(layers, experts, top_k)
    profile = _profile(StaircaseToyCore())
    params = _toy_params(4, model.dispatch_row_bytes, model.combine_row_bytes)
    floors = [layer_floor(trace, layer, params).floor_ns for layer in range(layers)]

    placements = [trace.block_owner_baseline(), trace.round_robin_owner_baseline()]
    for _ in range(60):
        owners = np.stack(
            [
                np.repeat(np.arange(world), experts // world)[
                    rng.permutation(experts)
                ]
                for _ in range(layers)
            ]
        )
        placements.append(owners)
    for owners in placements:
        scorer = IncrementalScorer(profile, model, PlacementState(trace, owners))
        for layer in range(layers):
            advance = scorer.layer_advance(layer)
            assert floors[layer] <= advance * (1.0 + 1e-9)


def test_lower_hull_lines_support_all_points() -> None:
    rng = np.random.default_rng(7)
    ks = np.arange(1, 33, dtype=np.float64)
    values = np.cumsum(rng.random(32) * 10.0) + 50.0
    lines = _lower_hull_lines(ks, values)
    for k, value in zip(ks, values, strict=True):
        for intercept, slope in lines:
            assert intercept + slope * k <= value * (1.0 + 1e-12)


def test_linear_wave_slope_is_a_valid_underestimate() -> None:
    tail = {"g_min": 0.35, "q": 0.8, "eta_w0": 0.7}
    for capacity in (5, 108, 216):
        slope = _linear_wave_slope(capacity, tail, n_max=50_000)
        ctas = np.arange(1, 5001)
        effective = np.array(
            [
                Fused018WaveCoreCost._effective_waves(
                    int(c),
                    capacity,
                    g_min=tail["g_min"],
                    q=tail["q"],
                    eta=tail["eta_w0"],
                )
                for c in ctas
            ]
        )
        assert (slope * ctas <= effective * (1.0 + 1e-12)).all()
