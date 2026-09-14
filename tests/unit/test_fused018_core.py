from __future__ import annotations

import json
import math

import pytest

from moeving.evaluator.compute.wave_core import (
    Fused018SmoothCoreCost,
    Fused018WaveCoreCost,
)
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork


def _model() -> MoEModelSpec:
    return MoEModelSpec.swiglu(
        name="toy-fused",
        num_layers=1,
        num_experts=8,
        top_k=8,
        hidden_size=4,
        intermediate_size=2,
    )


def _work(counts_rank0=(2, 1, 0, 0, 0, 0, 0, 0)) -> MappedStepWork:
    return MappedStepWork(
        mapping_id="candidate",
        workload_fingerprint="toy-step",
        assignments_lre=((counts_rank0, (0, 0, 0, 0, 0, 0, 0, 0)),),
        dispatch_rows_lsd=(((1, 0), (1, 0)),),
        combine_rows_lsd=(((0, 0), (0, 0)),),
        resident_slots_lr=((4, 4),),
    )


def _node_profile(tmp_path):
    payload = {
        "cards": {
            "toy": {
                "calibrated": {"k_max": 32, "sum_tokens_max": 131072},
                "shapes": {"toyshape": {"hidden": 4, "inter": 2}},
                "fused_vllm018": {
                    "shapes": {
                        "toyshape": {
                            "params": {
                                "c0_ns": 7.0,
                                "b_pool_bytes_per_s": 100.0,
                                "p_pl_flops": 200.0,
                                "p_norm": 2.0,
                            },
                            "bands": {
                                "1": [
                                    {
                                        "rows_lo": 1,
                                        "rows_hi": 131072,
                                        "block_m": 2,
                                        "block_n": 4,
                                    }
                                ]
                            },
                        }
                    }
                },
            }
        }
    }
    path = tmp_path / "node.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_smooth_core_preserves_the_per_expert_padding_histogram(tmp_path) -> None:
    path = _node_profile(tmp_path)
    core = Fused018SmoothCoreCost(card="toy", profile_path=path)

    estimate = core.estimate(_model(), _work())

    # counts=(2,1), block_m=2 -> four padded assignments.  The rank with no
    # routed tokens launches no fused Core kernel.
    stream_s = 2 * (3 * 4 * 2 * 2) / 100.0
    compute_s = 6 * 4 * 2 * 4 / 200.0
    expected_ns = 7.0 + 1e9 * math.sqrt(stream_s**2 + compute_s**2)
    assert estimate.core_ns_lr[0] == pytest.approx((expected_ns, 0.0))
    assert estimate.details["padded_assignments_total"] == 4


def test_smooth_core_rejects_a_shape_outside_its_profile(tmp_path) -> None:
    path = _node_profile(tmp_path)
    core = Fused018SmoothCoreCost(card="toy", profile_path=path)
    other = MoEModelSpec.swiglu(
        name="other",
        num_layers=1,
        num_experts=8,
        top_k=8,
        hidden_size=8,
        intermediate_size=2,
    )

    with pytest.raises(ValueError, match="no FUSED018 calibration"):
        core.estimate(other, _work())


def test_wave_core_joins_full_selector_config_and_scores_exact_counts(tmp_path) -> None:
    node_path = _node_profile(tmp_path)
    config = {
        "BLOCK_SIZE_K": 4,
        "BLOCK_SIZE_M": 2,
        "BLOCK_SIZE_N": 4,
        "GROUP_SIZE_M": 1,
        "num_stages": 2,
        "num_warps": 4,
    }
    wave = {
        "cards": {
            "toy": {
                "sm": 1,
                "tail_discount": {"g_min": 1.0, "q": 1.0, "eta_w0": 1.0},
                "shapes": {
                    "toyshape": {
                        "config_table": [
                            {
                                "op_name": "w13",
                                "block_m": 2,
                                "block_n": 4,
                                "num_warps": 4,
                                "num_stages": 2,
                                "config": config,
                                "config_key": json.dumps(config, sort_keys=True),
                                "resident_ctas_per_sm": 1,
                                "ns_per_wave": 10.0,
                            },
                            {
                                "op_name": "w2",
                                "block_m": 2,
                                "block_n": 4,
                                "num_warps": 4,
                                "num_stages": 2,
                                "config": config,
                                "config_key": json.dumps(config, sort_keys=True),
                                "resident_ctas_per_sm": 1,
                                "ns_per_wave": 5.0,
                            },
                        ],
                        "gemm_floor": {"anchors_K_to_ns": [[1, 10.0], [2, 20.0]]},
                        "overhead": {"a_ns": 7.0, "b_ns_per_row": 2.0},
                    }
                },
            }
        }
    }
    wave_path = tmp_path / "wave.json"
    wave_path.write_text(json.dumps(wave), encoding="utf-8")
    selector_path = tmp_path / "selector.jsonl"
    selector_path.write_text(
        json.dumps(
            {
                "shape": "toyshape",
                "elocal": 1,
                "bands": [{"rows_lo": 1, "rows_hi": 131072, "cfg": config}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    measurement_path = tmp_path / "measurements.jsonl"
    measurement_path.write_text(
        json.dumps({"shape": "toyshape", "cfg": config}) + "\n",
        encoding="utf-8",
    )
    core = Fused018WaveCoreCost(
        card="toy",
        node_profile_path=node_path,
        wave_profile_path=wave_path,
        selector_path=selector_path,
        measurement_path=measurement_path,
    )

    estimate = core.estimate(_model(), _work())

    # Two tiles, two CTAs for each GEMM, one CTA of capacity -> two waves.
    # max(2*10 + 2*5, floor(K=2)=20) + 7 + rows(2)*2 = 41 ns.
    assert estimate.core_ns_lr[0] == pytest.approx((41.0, 0.0))
    assert estimate.details["tiles_total"] == 2


def test_wave_core_joins_colliding_bands_by_full_config_key(tmp_path) -> None:
    node_path = _node_profile(tmp_path)
    selected_config = {
        "BLOCK_SIZE_K": 4,
        "BLOCK_SIZE_M": 2,
        "BLOCK_SIZE_N": 4,
        "GROUP_SIZE_M": 1,
        "num_stages": 2,
        "num_warps": 4,
    }
    colliding_config = dict(selected_config, GROUP_SIZE_M=64)

    def config_rows(config, w13_ns, w2_ns):
        config_key = json.dumps(config, sort_keys=True)
        return [
            {
                "op_name": op_name,
                "block_m": 2,
                "block_n": 4,
                "num_warps": 4,
                "num_stages": 2,
                "config": config,
                "config_key": config_key,
                "resident_ctas_per_sm": 1,
                "ns_per_wave": ns_per_wave,
            }
            for op_name, ns_per_wave in (("w13", w13_ns), ("w2", w2_ns))
        ]

    wave = {
        "cards": {
            "toy": {
                "sm": 1,
                "tail_discount": {"g_min": 1.0, "q": 1.0, "eta_w0": 1.0},
                "shapes": {
                    "toyshape": {
                        # Reverse full-config order deliberately.  The old
                        # positional join silently accepted this because both
                        # configs have the same four-field projection.
                        "config_table": config_rows(colliding_config, 100.0, 50.0)
                        + config_rows(selected_config, 10.0, 5.0),
                        "gemm_floor": {
                            "anchors_K_to_ns": [[1, 10.0], [2, 20.0]]
                        },
                        "overhead": {"a_ns": 7.0, "b_ns_per_row": 2.0},
                    }
                },
            }
        }
    }
    wave_path = tmp_path / "wave-config-collision.json"
    wave_path.write_text(json.dumps(wave), encoding="utf-8")
    selector_path = tmp_path / "selector-config-collision.jsonl"
    selector_path.write_text(
        json.dumps(
            {
                "shape": "toyshape",
                "elocal": 1,
                "bands": [
                    {
                        "rows_lo": 1,
                        "rows_hi": 131072,
                        "cfg": selected_config,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    measurement_path = tmp_path / "measurements-config-collision.jsonl"
    measurement_path.write_text(
        "\n".join(
            json.dumps({"shape": "toyshape", "cfg": config})
            for config in (selected_config, colliding_config)
        )
        + "\n",
        encoding="utf-8",
    )
    core = Fused018WaveCoreCost(
        card="toy",
        node_profile_path=node_path,
        wave_profile_path=wave_path,
        selector_path=selector_path,
        measurement_path=measurement_path,
    )

    estimate = core.estimate(_model(), _work())

    # The selected config is the 10/5 ns band: two waves per GEMM plus
    # floor/overhead gives 41 ns.  A positional join returns 311 ns instead.
    assert estimate.core_ns_lr[0] == pytest.approx((41.0, 0.0))


def test_wave_core_uses_exact_received_rows_for_overhead(tmp_path) -> None:
    node_path = _node_profile(tmp_path)
    config = {
        "BLOCK_SIZE_K": 4,
        "BLOCK_SIZE_M": 2,
        "BLOCK_SIZE_N": 4,
        "GROUP_SIZE_M": 1,
        "num_stages": 2,
        "num_warps": 4,
    }
    wave = {
        "cards": {
            "toy": {
                "sm": 1,
                "tail_discount": {"g_min": 1.0, "q": 1.0, "eta_w0": 1.0},
                "shapes": {
                    "toyshape": {
                        "config_table": [
                            {
                                "op_name": op,
                                "block_m": 2,
                                "block_n": 4,
                                "num_warps": 4,
                                "num_stages": 2,
                                "config": config,
                                "config_key": json.dumps(config, sort_keys=True),
                                "resident_ctas_per_sm": 1,
                                "ns_per_wave": ns,
                            }
                            for op, ns in (("w13", 10.0), ("w2", 5.0))
                        ],
                        "gemm_floor": {"anchors_K_to_ns": [[1, 10.0], [2, 20.0]]},
                        "overhead": {"a_ns": 7.0, "b_ns_per_row": 2.0},
                    }
                },
            }
        }
    }
    wave_path = tmp_path / "wave-exact-rows.json"
    wave_path.write_text(json.dumps(wave), encoding="utf-8")
    selector_path = tmp_path / "selector-exact-rows.jsonl"
    selector_path.write_text(
        json.dumps(
            {
                "shape": "toyshape",
                "elocal": 1,
                "bands": [{"rows_lo": 1, "rows_hi": 131072, "cfg": config}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    measurement_path = tmp_path / "measurements-exact-rows.jsonl"
    measurement_path.write_text(
        json.dumps({"shape": "toyshape", "cfg": config}) + "\n",
        encoding="utf-8",
    )
    core = Fused018WaveCoreCost(
        card="toy",
        node_profile_path=node_path,
        wave_profile_path=wave_path,
        selector_path=selector_path,
        measurement_path=measurement_path,
    )
    work = MappedStepWork(
        mapping_id="candidate",
        workload_fingerprint="toy-step",
        assignments_lre=(((2, 1, 0, 0, 0, 0, 0, 0), (0,) * 8),),
        dispatch_rows_lsd=(((4, 0), (3, 0)),),
        combine_rows_lsd=(((0, 0), (0, 0)),),
        resident_slots_lr=((4, 4),),
    )

    estimate = core.estimate(_model(), work)

    # Exact incoming rows are 4 + 3 = 7.  The old A/1.5 approximation was 2.
    assert estimate.core_ns_lr[0] == pytest.approx((51.0, 0.0))
