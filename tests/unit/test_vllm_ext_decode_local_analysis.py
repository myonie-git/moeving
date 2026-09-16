from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pandas")

from moeving.vllm_ext.analysis.dynamic_validation import (
    _audit_worst_hot_round,
)
from moeving.vllm_ext.analysis.local_validation import compare_route_loads


def test_compare_route_loads_distinguishes_order_from_set_and_load() -> None:
    expected = np.array([[[[0, 1]], [[0, 2]]]], dtype=np.int16)
    actual = np.array([[[[1, 0]], [[0, 2]]]], dtype=np.int16)

    report = compare_route_loads(actual, expected, experts=4)

    assert report["ordered_expert_id_match_fraction"] == 0.5
    assert report["topk_set_match_fraction"] == 1.0
    assert report["changed_set_rows"] == 0
    assert report["changed_rows_sharing_topk_minus_one_fraction"] == 1.0
    assert report["aggregate_load_pearson"] == 1.0
    assert report["aggregate_load_spearman"] == 1.0
    assert report["layer_distribution_tv_median"] == 0.0
    assert report["mean_abs_layer_expert_count_difference"] == 0.0


def test_compare_route_loads_reports_one_expert_boundary_change() -> None:
    expected = np.array([[[[0, 1]]]], dtype=np.int16)
    actual = np.array([[[[0, 2]]]], dtype=np.int16)

    report = compare_route_loads(actual, expected, experts=3)

    assert report["topk_set_match_fraction"] == 0.0
    assert report["changed_set_rows"] == 1
    assert report["changed_rows_sharing_topk_minus_one_fraction"] == 1.0
    assert report["layer_distribution_tv_median"] == 0.5
    assert report["mean_abs_layer_expert_count_difference"] == 2 / 3


def test_worst_hot_round_audit_keeps_and_describes_outlier() -> None:
    def arm(name: str, step_seconds: float, tpot: float, ttft: float) -> dict:
        return {
            "arm": name,
            "dynamic_step_audit": [{"engine_step_seconds": step_seconds}],
            "request_metrics": {
                "per_request": [
                    {
                        "mean_tpot_seconds": tpot,
                        "first_token_latency_seconds": ttft,
                    }
                ]
            },
        }

    rounds = []
    for index in range(4):
        hot_step = 2.0 if index == 3 else 1.0
        hot_tpot = 2.0 if index == 3 else 1.0
        rounds.append(
            {
                "round": index,
                "arms": [
                    arm("A1", 1.0, 1.0, 2.0),
                    arm("A2", 1.0, 1.0, 2.0),
                    arm("Aopt", 1.0, 1.0, 2.0),
                    arm("HOT32", hot_step, hot_tpot, 2.2),
                ],
            }
        )

    audit = _audit_worst_hot_round(
        {"rounds": rounds},
        "HOT32",
        {"HOT32/A": [1.0, 1.0, 1.0, 0.5]},
    )

    assert audit["round"] == 3
    assert audit["throughput_ratio"] == 0.5
    assert audit["wall_time_ratio"] == 2.0
    assert audit["aggregate_step_time_ratio"] == 0.5
    assert audit["tpot_p50_ratio"] == 2.0
    assert audit["ttft_p50_ratio"] == 1.1
    assert audit["extra_step_seconds_vs_other_hot_round_median"] == 1.0
    assert audit["is_tukey_low_outlier"] is True
    assert audit["posthoc_without_worst"] == {
        "rounds": 3,
        "median": 1.0,
        "mean": 1.0,
        "rounds_below_A": 0,
    }
