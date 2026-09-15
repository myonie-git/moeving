"""A toy platform (staircase compute core + endpoint fabric) for optimizer tests."""

from __future__ import annotations

import numpy as np

from moeving.evaluator import (
    V3_FUSED018_WAVE_SCORER_ID,
    EndpointRates,
    LinearRowLocalStageCost,
    MoEModelSpec,
    NvlinkEndpointPhaseModel,
    PlacementState,
    ReadyTimeNvlinkCostModel,
    RoutedStepTrace,
    build_frozen_v3_scorers,
)
from moeving.evaluator.cost import CoreEstimate
from moeving.optimizer.floor import FloorParams

LAYERS, TOKENS, TOP_K, EXPERTS, WORLD = 2, 64, 3, 16, 4


class StaircaseToyCore:
    """Nonlinear per-rank core mirroring the fused evaluation loop shape."""

    name = "toy-staircase"

    def layer_key(self, model: MoEModelSpec, layer: int) -> object:
        return layer

    def rank_time_ns(self, model, layer, counts, received_rows, resident_slots):
        del model, layer
        if not counts:
            return 0.0
        tiles = sum((count + 3) // 4 for count in counts)
        waves = -(-tiles // 5)
        return 100.0 * waves + 7.0 * len(counts) + 0.5 * received_rows + 1.0 * resident_slots

    def estimate(self, model: MoEModelSpec, work) -> CoreEstimate:
        values = []
        for layer in range(work.num_layers):
            row = []
            for rank in range(work.num_endpoints):
                counts = tuple(count for count in work.assignments_lre[layer][rank] if count > 0)
                rows_in = sum(work.dispatch_rows_lsd[layer][source][rank] for source in range(work.num_endpoints))
                row.append(self.rank_time_ns(model, layer, counts, rows_in, work.resident_slots_lr[layer][rank]))
            values.append(tuple(row))
        return CoreEstimate(core_ns_lr=tuple(values), estimate_kind="toy")


def toy_scorer():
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
    return build_frozen_v3_scorers(template, lut_core=core, v11_core=core, fused018_wave_core=core)[V3_FUSED018_WAVE_SCORER_ID]


def toy_model() -> MoEModelSpec:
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


def skewed_trace(seed: int = 21, layers: int = LAYERS, tokens: int = TOKENS) -> RoutedStepTrace:
    """Hot experts clustered at low ids, so the block placement concentrates the load."""

    rng = np.random.default_rng(seed)
    popularity = 1.0 / np.arange(1, EXPERTS + 1) ** 1.6
    routes = np.empty((layers, tokens, TOP_K), dtype=np.int64)
    for layer in range(layers):
        scores = np.log(popularity)[None, :] + rng.gumbel(size=(tokens, EXPERTS))
        routes[layer] = np.argsort(-scores, axis=1)[:, :TOP_K]
    return RoutedStepTrace(routes, num_experts=EXPERTS, world_size=WORLD)


def toy_floor_params() -> FloorParams:
    model = toy_model()
    return FloorParams(
        tx_bytes_per_ns=8.0,
        rx_bytes_per_ns=8.0,
        dispatch_row_bytes=model.dispatch_row_bytes,
        combine_row_bytes=model.combine_row_bytes,
        overhead_a_ns=4.0,
        overhead_b_ns_per_row=0.5,
        rho_ns_per_assignment=5.0,
        floor_hull_lines=((100.0, 7.0),),
        experts_per_rank=EXPERTS // WORLD,
        provenance="toy-hand-derived",
    )


class ToyPlatform:
    """Duck-typed stand-in for ``moeving.evaluator.Platform``."""

    name = "toy"
    kind = "toy"
    world_size = WORLD

    def __init__(self) -> None:
        self._scorer = toy_scorer()
        self._model = toy_model()

    def model_spec(self, model):
        return self._model if isinstance(model, str) else model

    def scorer(self, model):
        return self._scorer

    def score_work(self, model, work) -> float:
        return float(self._scorer.score(self.model_spec(model), work))

    def score(self, model, trace, owners, tag="candidate") -> float:
        return self.score_work(model, PlacementState(trace, owners).to_work(tag))
