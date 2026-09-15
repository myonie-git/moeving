"""Platform façade: both packaged platforms load and score a synthetic step."""

from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator import Platform, RoutedStepTrace
from moeving.evaluator.comm.allready import AllReadyA2ACompletion
from moeving.evaluator.comm.ready_time import EndpointRates, NvlinkEndpointPhaseModel


def _trace(model_spec, tokens: int, seed: int = 0) -> RoutedStepTrace:
    rng = np.random.default_rng(seed)
    routes = np.stack(
        [
            np.stack([rng.choice(model_spec.num_experts, size=model_spec.top_k, replace=False) for _ in range(tokens)])
            for _ in range(model_spec.num_layers)
        ]
    )
    return RoutedStepTrace(np.ascontiguousarray(routes, dtype=np.int64), num_experts=model_spec.num_experts, world_size=8)


def test_packaged_platforms_are_listed() -> None:
    assert set(Platform.available()) >= {"a100_sxm_8x", "rtx3090_pcie_8x"}


@pytest.mark.parametrize("name", ["a100_sxm_8x", "rtx3090_pcie_8x"])
def test_platform_scores_block_and_round_robin_placements(name: str) -> None:
    platform = Platform.load(name)
    spec = platform.model_spec("qwen30b")
    trace = _trace(spec, tokens=64)
    block = platform.score("qwen30b", trace, trace.block_owner_baseline(), "block")
    rr = platform.score("qwen30b", trace, trace.round_robin_owner_baseline(), "rr")
    assert block > 0 and rr > 0
    # the incremental pricer reports the same exact number as the platform façade
    scorer = platform.incremental("qwen30b", trace, trace.block_owner_baseline())
    assert scorer.score_exact("block") == pytest.approx(block, rel=0)


def test_all_ready_baseline_delays_to_the_last_ready_rank() -> None:
    inner = NvlinkEndpointPhaseModel(rates_by_regime={"default": EndpointRates(1.0, 1.0)})
    baseline = AllReadyA2ACompletion(inner)
    rows = [[0, 4], [4, 0]]
    aligned = inner.complete([0.0, 0.0], rows, 1)
    delayed = baseline.complete([0.0, 10.0], rows, 1)
    assert delayed.done_ns_r == tuple(v + 10.0 for v in aligned.done_ns_r)
    assert delayed.details["ready_skew_ns"] == 10.0
    assert baseline.name.startswith("all_ready(")


def test_pcie_platform_accepts_model_specs_and_names() -> None:
    platform = Platform.load("rtx3090_pcie_8x")
    spec = platform.model_spec("qwen235b")
    assert platform.calibrated_shape("qwen235b") == "qwen235b"
    assert platform.calibrated_shape(spec) == "qwen235b"
    assert platform.calibrated_shape("qwen3-235b-a22b") == "qwen235b"
    assert platform.calibrated_shape("deepseek671b") == "ds671b"
    trace = _trace(spec, tokens=16)
    by_id = platform.score("qwen235b", trace, trace.block_owner_baseline())
    by_spec = platform.score(spec, trace, trace.block_owner_baseline())
    assert by_id == pytest.approx(by_spec, rel=0)
