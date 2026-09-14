"""Focused contract tests for the rank-level vLLM 0.18 Core service.

Golden anchors below are outputs of the vendored FUSED018 wave profile, so they
move whenever that profile is re-exported. The original A100/H100 anchors were
refreshed on 2026-08-25 after replacing the pre-2026-08-16 calibration, in which
three shapes carried a contaminated overhead slope b=0. The RTX3090, RTX5090,
and RTXPRO6000 anchors were added from the five-card export on 2026-09-03. Each
value was cross-checked against an independent implementation of the wave
formula run directly on the source profile; the two agreed to 1e-9. Regenerate
rather than hand-edit if the profile changes again.
"""

from __future__ import annotations

import json

import pytest

from moeving.evaluator import MappedStepWork
from moeving.evaluator.compute.fused_wave import DEFAULT_WAVE_PROFILE
from moeving.evaluator.compute.rank_service import (
    DeviceCoreServiceResult,
    Vllm018FusedRankService,
    estimate_mapped_step_core,
)


def test_explicit_profile_keeps_old_and_new_core_calibrations_separate(tmp_path) -> None:
    old = Vllm018FusedRankService("rtx3090", "qwen235b")
    histogram = (64,) * 8
    context = {"received_rows": 342, "resident_slots": 8}
    old_result = old.estimate(histogram, **context)
    profile = json.loads(DEFAULT_WAVE_PROFILE.read_text())
    profile["cards"]["rtx3090"]["shapes"]["qwen235b"]["overhead"]["a_ns"] += 17.0
    path = tmp_path / "new_core.json"
    path.write_text(json.dumps(profile))

    new = Vllm018FusedRankService("rtx3090", "qwen235b", profile=str(path))
    new_result = new.estimate(histogram, **context)

    assert new_result.service_ns == pytest.approx(old_result.service_ns + 17.0)
    assert old.estimate(histogram, **context).service_ns == old_result.service_ns
    assert new_result.details["profile_sha256"] != old_result.details["profile_sha256"]


@pytest.mark.parametrize(
    ("card", "expected_ns"),
    (
        ("a100", 1_284_966.124),
        ("h100", 532_782.097),
        ("rtx3090", 3_520_608.076),
        ("rtx5090", 1_095_277.895),
        ("rtxpro6000", 851_933.901),
    ),
)
def test_service_matches_handover_uniform_anchor(card: str, expected_ns: float) -> None:
    result = Vllm018FusedRankService(card, "qwen235b").estimate(
        (256,) * 16,
        received_rows=2_749,
        resident_slots=16,
    )

    assert result.service_ns == pytest.approx(expected_ns, abs=0.001)
    assert result.expert_service_ns_e is None
    assert result.details["aggregation"] == "fused018_wave_rank_histogram"
    assert result.details["formula_id"] == "fused018_wave"
    assert result.details["estimate_kind"] == "calibrated_fused018_wave"
    assert result.details["grouped_fused_concurrency_modeled"] is True
    assert result.details["per_expert_service_decomposition_available"] is False
    assert result.details["external_hbm_charge_allowed"] is False
    assert result.details["profile_schema"] == "fused018_wave_rank_profile_v1"
    assert len(result.details["profile_sha256"]) == 64
    assert result.details["tiles"] == 32
    assert result.details["waves_w13"] > 0
    assert result.details["waves_w2"] > 0
    assert result.details["gemm_floor_ns"] > 0
    assert result.details["wave_identified_w13"] is True
    assert result.details["wave_identified_w2"] is True
    assert result.details["wave_identified"] is True


def test_service_uses_the_complete_ragged_histogram() -> None:
    core = Vllm018FusedRankService("A100", "QWEN235B")

    uniform = core.estimate((128,) * 8, received_rows=683, resident_slots=8)
    ragged = core.estimate(
        (1017, 1, 1, 1, 1, 1, 1, 1),
        received_rows=683,
        resident_slots=8,
    )

    assert uniform.service_ns == pytest.approx(373_761.994, abs=0.001)
    assert ragged.service_ns == pytest.approx(597_097.502, abs=0.001)
    assert ragged.service_ns > uniform.service_ns
    assert ragged.details["tiles"] > uniform.details["tiles"]


def test_zero_slots_do_not_count_as_active_experts_and_alias_is_normalized() -> None:
    sparse = Vllm018FusedRankService("a100", "hy3").estimate(
        (128, 0, 128, 0), received_rows=171, resident_slots=4
    )
    dense = Vllm018FusedRankService("a100", "qwen235b").estimate(
        (128, 128), received_rows=171, resident_slots=4
    )
    empty = Vllm018FusedRankService("a100", "qwen235b").estimate(
        (0, 0, 0), received_rows=0, resident_slots=3
    )

    assert sparse.service_ns == pytest.approx(dense.service_ns)
    assert sparse.details["shape"] == "qwen235b"
    assert sparse.details["active_experts"] == 2
    assert empty.service_ns == 0.0
    assert empty.details["active_experts"] == 0


def test_service_requires_exact_rows_and_resident_slots() -> None:
    core = Vllm018FusedRankService("a100", "qwen235b")

    with pytest.raises(ValueError, match="received_rows"):
        core.estimate((64,))
    with pytest.raises(ValueError, match="resident_slots"):
        core.estimate((64,), received_rows=32)


def test_exact_received_rows_replace_the_random_routing_proxy() -> None:
    core = Vllm018FusedRankService("a100", "qwen235b")

    result = core.estimate((16,) * 8, received_rows=32, resident_slots=8)

    assert result.details["received_rows"] == 32
    assert result.details["rows_contract"] == "exact_incoming_dispatch_rows"
    assert result.details["block_m"] == 16


def test_resident_slots_and_active_experts_have_separate_roles() -> None:
    core = Vllm018FusedRankService("a100", "dsv4flash")

    one_slot = core.estimate((33,), received_rows=33, resident_slots=1)
    eight_slots = core.estimate((33,), received_rows=33, resident_slots=8)

    assert one_slot.details["active_experts"] == 1
    assert eight_slots.details["active_experts"] == 1
    assert one_slot.details["resident_slots"] == 1
    assert eight_slots.details["resident_slots"] == 8
    assert one_slot.details["selector_k_bucket"] == 1
    assert eight_slots.details["selector_k_bucket"] == 8
    assert one_slot.details["block_m"] == 32
    assert eight_slots.details["block_m"] == 16
    assert one_slot.service_ns != pytest.approx(eight_slots.service_ns)


def test_missing_exact_wave_band_uses_nearest_wave_not_smooth() -> None:
    core = Vllm018FusedRankService("a100", "dsv4flash")

    result = core.estimate((1,), received_rows=1, resident_slots=8)

    assert result.details["formula_id"] == "fused018_wave"
    assert result.details["selector_config_exact"] is False
    assert result.details["smooth_fallback_used"] is False
    assert result.details["extrapolated"] is True


def test_unidentified_wave_band_is_visible_in_rank_and_step_metadata() -> None:
    core = Vllm018FusedRankService("a100", "ds671b")
    rank = core.estimate((4,) + (0,) * 7, received_rows=4, resident_slots=8)
    work = MappedStepWork(
        mapping_id="unidentified-wave",
        workload_fingerprint="unidentified-wave-step",
        assignments_lre=(((4,) + (0,) * 7,),),
        dispatch_rows_lsd=(((4,),),),
        combine_rows_lsd=(((4,),),),
        resident_slots_lr=((8,),),
    )

    step = estimate_mapped_step_core(core, work)

    assert rank.details["selector_config_exact"] is True
    assert rank.details["wave_identified_w13"] is False
    assert rank.details["wave_identified_w2"] is False
    assert rank.details["wave_identified"] is False
    assert step.wave_identified_all is False
    assert step.wave_unidentified_rank_layer_count == 1


def test_calibration_scope_is_enforced_unless_explicitly_extrapolated() -> None:
    with pytest.raises(ValueError, match="beyond calibrated K"):
        Vllm018FusedRankService("h100", "qwen30b").estimate(
            (1,) * 33, received_rows=33, resident_slots=33
        )

    result = Vllm018FusedRankService(
        "h100", "qwen30b", allow_extrapolation=True
    ).estimate((1,) * 33, received_rows=33, resident_slots=33)
    assert result.details["extrapolated"] is True


@pytest.mark.parametrize("bad_histogram", [(True,), (1.5,), (-1,)])
def test_service_rejects_invalid_histograms(bad_histogram) -> None:
    with pytest.raises((TypeError, ValueError)):
        Vllm018FusedRankService("a100", "qwen235b").estimate(
            bad_histogram, received_rows=1, resident_slots=1
        )




def test_mapped_step_core_uses_exact_rows_slots_and_layer_rank_max() -> None:
    class RecordingCore:
        name = "recording-exact-core"
        accepts_exact_work_context = True

        def __init__(self) -> None:
            self.calls = []

        def estimate(self, histogram, *, received_rows, resident_slots):
            values = tuple(histogram)
            self.calls.append((values, received_rows, resident_slots))
            service_ns = float(sum(values) + received_rows + resident_slots)
            return DeviceCoreServiceResult(
                service_ns=service_ns,
                expert_tokens_e=values,
                expert_service_ns_e=None,
                details={
                    "selector_config_exact": True,
                    "extrapolated": resident_slots == 7,
                },
            )

    core = RecordingCore()
    work = MappedStepWork(
        mapping_id="exact-step-core",
        workload_fingerprint="exact-step-core-workload",
        assignments_lre=(
            ((2, 0), (0, 5)),
            ((1, 1), (4, 0)),
        ),
        dispatch_rows_lsd=(
            ((1, 2), (3, 4)),
            ((4, 6), (6, 2)),
        ),
        combine_rows_lsd=(
            ((1, 3), (2, 4)),
            ((4, 6), (6, 2)),
        ),
        resident_slots_lr=((2, 3), (5, 7)),
    )

    result = estimate_mapped_step_core(core, work)

    assert core.calls == [
        ((2, 0), 4, 2),
        ((0, 5), 6, 3),
        ((1, 1), 10, 5),
        ((4, 0), 8, 7),
    ]
    assert result.core_service_ns_lr == ((8.0, 14.0), (17.0, 19.0))
    assert result.layer_critical_ns_l == (14.0, 19.0)
    assert result.critical_ns_total == 33.0
    assert result.selector_config_exact_all is True
    assert result.extrapolated_any is True
    assert result.approximate_rank_layer_count == 1
    assert result.wave_identified_all is None
    assert result.wave_unidentified_rank_layer_count is None
