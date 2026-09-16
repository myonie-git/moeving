from __future__ import annotations

import pytest

from moeving.vllm_ext.dbo.plan import (
    DboExperimentPlan,
    validate_paired_vllm_kwargs,
)


def test_a100_eight_gpu_plan_emits_external_launcher_vllm_kwargs() -> None:
    plan = DboExperimentPlan.a100_sxm8()

    assert (plan.world_size, plan.data_parallel_size, plan.tensor_parallel_size) == (
        8,
        2,
        4,
    )
    assert plan.effective_expert_parallel_size == 8
    assert plan.vllm_kwargs(enable_dbo=True) == {
        "tensor_parallel_size": 4,
        "data_parallel_size": 2,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": True,
        "distributed_executor_backend": "external_launcher",
        "all2all_backend": "deepep_high_throughput",
        "enable_dbo": True,
        "dbo_decode_token_threshold": 32,
        "dbo_prefill_token_threshold": 512,
        "enforce_eager": False,
        "disable_cascade_attn": True,
    }


def test_off_on_pair_changes_only_enable_dbo_and_keeps_backend_fixed() -> None:
    plan = DboExperimentPlan.a100_sxm8()
    off_kwargs, on_kwargs = plan.paired_vllm_kwargs()

    validate_paired_vllm_kwargs(off_kwargs, on_kwargs)
    assert off_kwargs["all2all_backend"] == on_kwargs["all2all_backend"]
    assert off_kwargs["enable_dbo"] is False
    assert on_kwargs["enable_dbo"] is True
    assert {
        key for key in off_kwargs if off_kwargs[key] != on_kwargs[key]
    } == {"enable_dbo"}


def test_pair_validation_rejects_backend_confound() -> None:
    plan = DboExperimentPlan.a100_sxm8()
    off_kwargs, on_kwargs = plan.paired_vllm_kwargs()
    on_kwargs["all2all_backend"] = "deepep_low_latency"

    with pytest.raises(ValueError, match="only enable_dbo may differ"):
        validate_paired_vllm_kwargs(off_kwargs, on_kwargs)


def test_pair_validation_rejects_key_present_on_only_one_arm_even_if_none() -> None:
    plan = DboExperimentPlan.a100_sxm8()
    off_kwargs, on_kwargs = plan.paired_vllm_kwargs()
    on_kwargs["unpaired_optional_setting"] = None

    with pytest.raises(ValueError, match="only enable_dbo may differ"):
        validate_paired_vllm_kwargs(off_kwargs, on_kwargs)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda kwargs: kwargs.pop("tensor_parallel_size"), "required DP2xTP4xEP8"),
        (
            lambda kwargs: kwargs.__setitem__("data_parallel_size", 1),
            "required DP2xTP4xEP8",
        ),
        (
            lambda kwargs: kwargs.__setitem__("enable_expert_parallel", False),
            "required DP2xTP4xEP8",
        ),
        (
            lambda kwargs: kwargs.__setitem__("disable_cascade_attn", False),
            "required DP2xTP4xEP8",
        ),
    ],
)
def test_pair_validation_rejects_common_missing_or_wrong_preflight_values(
    mutation, message: str
) -> None:
    off_kwargs, on_kwargs = DboExperimentPlan.a100_sxm8().paired_vllm_kwargs()
    mutation(off_kwargs)
    mutation(on_kwargs)

    with pytest.raises(ValueError, match=message):
        validate_paired_vllm_kwargs(off_kwargs, on_kwargs)


def test_threshold_matrix_has_below_threshold_negative_and_main_control() -> None:
    plan = DboExperimentPlan.a100_sxm8()
    arms = plan.comparison_arms()

    assert [arm.name for arm in arms] == [
        "below_threshold_off",
        "below_threshold_on",
        "main_off",
        "main_on",
    ]
    assert [arm.decode_tokens_per_dp_rank for arm in arms] == [31, 31, 64, 64]
    assert [arm.expected_microbatch for arm in arms] == [False, False, False, True]
    assert {arm.all2all_backend for arm in arms} == {"deepep_high_throughput"}

    # vLLM's threshold check is inclusive: 32 is a positive control, not a
    # below-threshold negative control.
    assert (
        plan.expects_uniform_decode_microbatch(enable_dbo=True, num_tokens=31) is False
    )
    assert plan.expects_uniform_decode_microbatch(enable_dbo=True, num_tokens=32) is True


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"world_size": 4}, "exactly 8 GPUs"),
        ({"data_parallel_size": 1, "tensor_parallel_size": 8}, "DP=2, TP=4"),
        ({"expert_parallel_size": 4}, "EP=8"),
        ({"all2all_backend": "allgather_reducescatter"}, "DeepEP backend"),
        ({"all2all_backend": "deepep_low_latency"}, "high-throughput backend"),
        ({"dbo_decode_token_threshold": 64}, "decode threshold fixed at 32"),
        ({"dbo_prefill_token_threshold": 1024}, "prefill threshold fixed at 512"),
        ({"negative_decode_tokens": 32}, "strictly below"),
        ({"main_decode_tokens": 31}, "at or above"),
    ],
)
def test_plan_fails_closed_on_invalid_topology_backend_or_controls(
    overrides: dict[str, object], message: str
) -> None:
    kwargs: dict[str, object] = {
        "world_size": 8,
        "data_parallel_size": 2,
        "tensor_parallel_size": 4,
        "expert_parallel_size": 8,
        "all2all_backend": "deepep_high_throughput",
        "dbo_decode_token_threshold": 32,
        "dbo_prefill_token_threshold": 512,
        "negative_decode_tokens": 31,
        "main_decode_tokens": 64,
    }
    kwargs.update(overrides)

    with pytest.raises(ValueError, match=message):
        DboExperimentPlan(**kwargs)


def test_external_launcher_spec_matches_vllm_rank_layout() -> None:
    launcher = DboExperimentPlan.a100_sxm8().external_launcher()

    assert launcher.torchrun_prefix == (
        "torchrun",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=8",
    )
    assert launcher.required_env == (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    )
    assert [
        (rank.global_rank, rank.data_parallel_rank, rank.tensor_parallel_rank)
        for rank in launcher.rank_layout
    ] == [
        (0, 0, 0),
        (1, 0, 1),
        (2, 0, 2),
        (3, 0, 3),
        (4, 1, 0),
        (5, 1, 1),
        (6, 1, 2),
        (7, 1, 3),
    ]


def test_external_launcher_env_preflight_is_cpu_only_and_fail_closed() -> None:
    launcher = DboExperimentPlan.a100_sxm8().external_launcher()
    env = {
        "RANK": "5",
        "LOCAL_RANK": "5",
        "WORLD_SIZE": "8",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
    }

    assert launcher.validate_process_env(env) == launcher.rank_layout[5]

    with pytest.raises(ValueError, match="WORLD_SIZE=8"):
        launcher.validate_process_env({**env, "WORLD_SIZE": "4"})
    with pytest.raises(ValueError, match="LOCAL_RANK must equal RANK"):
        launcher.validate_process_env({**env, "LOCAL_RANK": "1"})
    with pytest.raises(ValueError, match="missing torchrun environment"):
        launcher.validate_process_env(
            {key: value for key, value in env.items() if key != "RANK"}
        )
