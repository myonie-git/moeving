from __future__ import annotations

import numpy as np
import pytest

from moeving.vllm_ext.workload import (
    audit_routed_expert_arrays,
    build_decode_window_plan,
)


def _row(prompt, slot, admission, length, prompt_tokens=(10, 11)):
    return {
        "prompt_index": prompt,
        "slot": slot,
        "admission_step": admission,
        "completion_step": admission + length,
        "effective_decode_tokens": length,
        "prompt_token_ids": list(prompt_tokens),
        "prompt_token_count": len(prompt_tokens),
        "fixed_continuation_token_ids": list(
            range(1000 + prompt * 10, 1000 + prompt * 10 + length)
        ),
    }


def test_window_plan_restores_active_prefix_and_preserves_refill_order() -> None:
    rows = [
        _row(1, 0, 0, 5),
        _row(2, 1, 0, 8),
        _row(3, 0, 5, 5),
    ]

    plan = build_decode_window_plan(
        rows, window_start=3, window_end=8, concurrency=2, max_model_len=32
    )

    assert plan["total_output_tokens"] == 10
    assert plan["initial_active_requests"] == 2
    assert [row["prompt_index"] for row in plan["requests"]] == [1, 2, 3]
    first, second, refill = plan["requests"]
    assert first["prompt_token_ids"] == [10, 11, 1010, 1011, 1012]
    assert first["forced_token_ids"] == [1013, 1014]
    assert first["relative_admission_step"] == 0
    assert second["forced_token_ids"] == [1023, 1024, 1025, 1026, 1027]
    assert refill["forced_token_ids"] == [1030, 1031, 1032]
    assert refill["relative_admission_step"] == 2


def test_window_plan_fails_if_it_is_not_saturated() -> None:
    rows = [_row(1, 0, 0, 2), _row(2, 1, 0, 5)]
    with pytest.raises(ValueError, match="expected 10 output tokens, planned 7"):
        build_decode_window_plan(
            rows, window_start=0, window_end=5, concurrency=2, max_model_len=32
        )


def test_window_plan_fails_when_restored_context_exceeds_model_limit() -> None:
    rows = [_row(1, 0, 0, 10, prompt_tokens=tuple(range(8)))]
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        build_decode_window_plan(
            rows, window_start=5, window_end=10, concurrency=1, max_model_len=12
        )


def test_route_audit_reassembles_initial_and_refill_slots() -> None:
    expected = np.arange(4 * 2 * 2 * 2).reshape(4, 2, 2, 2)
    planned = [
        {"prompt_index": 10, "slot": 0, "relative_admission_step": 0, "output_tokens": 4},
        {"prompt_index": 11, "slot": 1, "relative_admission_step": 0, "output_tokens": 2},
        {"prompt_index": 12, "slot": 1, "relative_admission_step": 2, "output_tokens": 2},
    ]
    routed = [expected[:, 0], expected[:2, 1], expected[2:, 1]]

    report = audit_routed_expert_arrays(
        routed,
        planned,
        expected,
        window_start=0,
        window_end=4,
    )

    assert report["matches"] is True
    assert report["mismatch_count"] == 0
    assert report["actual_sha256"] == report["expected_sha256"]


def test_route_audit_reports_mismatches() -> None:
    expected = np.zeros((2, 1, 1, 1), dtype=np.int64)
    actual = expected[:, 0].copy()
    actual[1, 0, 0] = 7
    report = audit_routed_expert_arrays(
        [actual],
        [{"prompt_index": 1, "slot": 0, "relative_admission_step": 0, "output_tokens": 2}],
        expected,
        window_start=0,
        window_end=2,
    )

    assert report["matches"] is False
    assert report["mismatch_count"] == 1


def test_route_audit_takes_decode_tail_from_full_forward_capture() -> None:
    expected = np.arange(2 * 1 * 1 * 2).reshape(2, 1, 1, 2)
    prompt_prefix_routes = np.full((3, 1, 2), 99)
    full_forward = np.concatenate([prompt_prefix_routes, expected[:, 0]], axis=0)
    planned = [
        {
            "prompt_index": 1,
            "slot": 0,
            "relative_admission_step": 0,
            "output_tokens": 2,
            # len(prompt)=4, output=2 -> five full-forward route rows.
            "prompt_token_ids": [10, 11, 12, 13],
        }
    ]

    report = audit_routed_expert_arrays(
        [full_forward], planned, expected, window_start=0, window_end=2
    )

    assert report["matches"] is True
