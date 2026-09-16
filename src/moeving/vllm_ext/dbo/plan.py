"""CPU-only configuration and launcher preflight for the A100 DBO experiment.

This module deliberately does not import vLLM, torch, or CUDA.  It defines the
single-node 8-GPU DP2 x TP4 x EP8 comparison contract that a GPU runner can
consume later.  Keeping the contract separate lets us reject confounded DBO
off/on comparisons before an A100 instance starts billing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

_A100_DBO_BACKEND = "deepep_high_throughput"
_REQUIRED_COMMON_VLLM_KWARGS: dict[str, object] = {
    "tensor_parallel_size": 4,
    "data_parallel_size": 2,
    "pipeline_parallel_size": 1,
    "enable_expert_parallel": True,
    "distributed_executor_backend": "external_launcher",
    "all2all_backend": _A100_DBO_BACKEND,
    "dbo_decode_token_threshold": 32,
    "dbo_prefill_token_threshold": 512,
    "enforce_eager": False,
    # vLLM disables cascade attention when DBO is enabled.  Pin it in both
    # arms so the DBO-off control does not silently use a different attention
    # implementation.
    "disable_cascade_attn": True,
}


@dataclass(frozen=True)
class DboComparisonArm:
    """One uniform-decode workload arm in the controlled DBO matrix."""

    name: str
    enable_dbo: bool
    decode_tokens_per_dp_rank: int
    expected_microbatch: bool
    all2all_backend: str


@dataclass(frozen=True)
class LauncherRank:
    """Expected vLLM rank coordinates for one single-node torchrun process."""

    global_rank: int
    local_rank: int
    data_parallel_rank: int
    tensor_parallel_rank: int
    expert_parallel_rank: int


@dataclass(frozen=True)
class ExternalLauncherSpec:
    """Fail-closed expectations for vLLM's external-launcher mode."""

    world_size: int
    data_parallel_size: int
    tensor_parallel_size: int

    @property
    def torchrun_prefix(self) -> tuple[str, ...]:
        return (
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={self.world_size}",
        )

    @property
    def required_env(self) -> tuple[str, ...]:
        return (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        )

    @property
    def rank_layout(self) -> tuple[LauncherRank, ...]:
        return tuple(self._rank_coordinates(rank) for rank in range(self.world_size))

    def _rank_coordinates(self, rank: int) -> LauncherRank:
        return LauncherRank(
            global_rank=rank,
            local_rank=rank,
            data_parallel_rank=rank // self.tensor_parallel_size,
            tensor_parallel_rank=rank % self.tensor_parallel_size,
            # With EP enabled, vLLM forms an EP group across DP x TP.
            expert_parallel_rank=rank,
        )

    def validate_process_env(self, env: Mapping[str, str]) -> LauncherRank:
        """Validate torchrun variables and return this process's rank layout."""

        missing = [name for name in self.required_env if not env.get(name)]
        if missing:
            raise ValueError(
                "missing torchrun environment variables: " + ", ".join(missing)
            )

        try:
            rank = int(env["RANK"])
            local_rank = int(env["LOCAL_RANK"])
            world_size = int(env["WORLD_SIZE"])
            master_port = int(env["MASTER_PORT"])
        except ValueError as error:
            raise ValueError(
                "torchrun rank, world size, and port must be integers"
            ) from error

        if world_size != self.world_size:
            raise ValueError(
                f"external launcher requires WORLD_SIZE={self.world_size}, got {world_size}"
            )
        if not 0 <= rank < self.world_size:
            raise ValueError(f"RANK must lie in [0,{self.world_size}), got {rank}")
        if local_rank != rank:
            raise ValueError(
                "on the single-node plan LOCAL_RANK must equal RANK; "
                f"got LOCAL_RANK={local_rank}, RANK={rank}"
            )
        if not 1 <= master_port <= 65535:
            raise ValueError(f"MASTER_PORT must lie in [1,65535], got {master_port}")

        return self._rank_coordinates(rank)


@dataclass(frozen=True)
class DboExperimentPlan:
    """The pre-registered single-node 8-GPU DP2 x TP4 x EP8 DBO plan."""

    world_size: int = 8
    data_parallel_size: int = 2
    tensor_parallel_size: int = 4
    expert_parallel_size: int = 8
    all2all_backend: str = "deepep_high_throughput"
    dbo_decode_token_threshold: int = 32
    dbo_prefill_token_threshold: int = 512
    negative_decode_tokens: int = 31
    # The primary X=128 workload is global. DP=2 assigns 64 active decode
    # tokens to each DP rank, which remains above the inclusive DBO threshold.
    main_decode_tokens: int = 64

    def __post_init__(self) -> None:
        if self.world_size != 8:
            raise ValueError(
                f"the A100 SXM validation plan requires exactly 8 GPUs, got {self.world_size}"
            )
        if (self.data_parallel_size, self.tensor_parallel_size) != (2, 4):
            raise ValueError(
                "the A100 SXM validation plan requires DP=2, TP=4; "
                f"got DP={self.data_parallel_size}, TP={self.tensor_parallel_size}"
            )
        if self.data_parallel_size * self.tensor_parallel_size != self.world_size:
            raise ValueError("DP x TP must equal the external-launcher world size")
        if self.expert_parallel_size != 8:
            raise ValueError(
                f"the A100 SXM validation plan requires EP=8, got EP={self.expert_parallel_size}"
            )
        if self.expert_parallel_size != self.effective_expert_parallel_size:
            raise ValueError("EP must span the complete DP x TP worker group")
        if not self.all2all_backend.startswith("deepep_"):
            raise ValueError(
                "DBO requires a DeepEP backend; got " + repr(self.all2all_backend)
            )
        if self.all2all_backend != _A100_DBO_BACKEND:
            raise ValueError(
                "the A100 plan requires the DeepEP high-throughput backend; "
                f"got {self.all2all_backend!r}"
            )
        if self.dbo_decode_token_threshold != 32:
            raise ValueError(
                "the pre-registered vLLM 0.18 decode threshold fixed at 32; "
                f"got {self.dbo_decode_token_threshold}"
            )
        if self.dbo_prefill_token_threshold != 512:
            raise ValueError(
                "the pre-registered vLLM 0.18 prefill threshold fixed at 512; "
                f"got {self.dbo_prefill_token_threshold}"
            )
        if not 0 < self.negative_decode_tokens < self.dbo_decode_token_threshold:
            raise ValueError(
                "negative decode control must be positive and strictly below "
                "the DBO decode threshold"
            )
        if self.main_decode_tokens < self.dbo_decode_token_threshold:
            raise ValueError(
                "main decode control must be at or above the DBO decode threshold"
            )

    @classmethod
    def a100_sxm8(cls) -> DboExperimentPlan:
        """Return the default A100-compatible DeepEP high-throughput plan."""

        return cls()

    @property
    def effective_expert_parallel_size(self) -> int:
        return self.data_parallel_size * self.tensor_parallel_size

    def vllm_kwargs(self, *, enable_dbo: bool) -> dict[str, object]:
        """Emit the parallelism kwargs to merge into a vLLM ``LLM`` call."""

        return {
            "tensor_parallel_size": self.tensor_parallel_size,
            "data_parallel_size": self.data_parallel_size,
            "pipeline_parallel_size": 1,
            "enable_expert_parallel": True,
            "distributed_executor_backend": "external_launcher",
            "all2all_backend": self.all2all_backend,
            "enable_dbo": enable_dbo,
            "dbo_decode_token_threshold": self.dbo_decode_token_threshold,
            "dbo_prefill_token_threshold": self.dbo_prefill_token_threshold,
            # Current vLLM DBO manages full CUDA graphs itself.  Keep both
            # paired arms in the same non-eager execution regime.
            "enforce_eager": False,
            "disable_cascade_attn": True,
        }

    def paired_vllm_kwargs(
        self,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Build and validate the same-backend DBO-off/on configuration pair."""

        off_kwargs = self.vllm_kwargs(enable_dbo=False)
        on_kwargs = self.vllm_kwargs(enable_dbo=True)
        validate_paired_vllm_kwargs(off_kwargs, on_kwargs)
        return off_kwargs, on_kwargs

    def expects_uniform_decode_microbatch(
        self, *, enable_dbo: bool, num_tokens: int
    ) -> bool:
        """Apply vLLM's inclusive decode threshold for a uniform DP batch."""

        if num_tokens < 0:
            raise ValueError("decode token count must be non-negative")
        return enable_dbo and num_tokens >= self.dbo_decode_token_threshold

    def comparison_arms(self) -> tuple[DboComparisonArm, ...]:
        """Return below-threshold and main DBO off/on controls."""

        cases = (
            ("below_threshold_off", False, self.negative_decode_tokens),
            ("below_threshold_on", True, self.negative_decode_tokens),
            ("main_off", False, self.main_decode_tokens),
            ("main_on", True, self.main_decode_tokens),
        )
        return tuple(
            DboComparisonArm(
                name=name,
                enable_dbo=enabled,
                decode_tokens_per_dp_rank=tokens,
                expected_microbatch=self.expects_uniform_decode_microbatch(
                    enable_dbo=enabled, num_tokens=tokens
                ),
                all2all_backend=self.all2all_backend,
            )
            for name, enabled, tokens in cases
        )

    def external_launcher(self) -> ExternalLauncherSpec:
        return ExternalLauncherSpec(
            world_size=self.world_size,
            data_parallel_size=self.data_parallel_size,
            tensor_parallel_size=self.tensor_parallel_size,
        )


def validate_paired_vllm_kwargs(
    off_kwargs: Mapping[str, object], on_kwargs: Mapping[str, object]
) -> None:
    """Reject a DBO off/on comparison with any additional configuration drift."""

    if off_kwargs.get("enable_dbo") is not False:
        raise ValueError("DBO-off kwargs must set enable_dbo=False explicitly")
    if on_kwargs.get("enable_dbo") is not True:
        raise ValueError("DBO-on kwargs must set enable_dbo=True explicitly")

    keys = set(off_kwargs) | set(on_kwargs)
    differences = {
        key
        for key in keys
        if key not in off_kwargs
        or key not in on_kwargs
        or off_kwargs[key] != on_kwargs[key]
    }
    if differences != {"enable_dbo"}:
        raise ValueError(
            "only enable_dbo may differ between paired vLLM kwargs; "
            f"differing keys={sorted(differences)}"
        )

    invalid_common = {
        key: {
            "expected": expected,
            "actual": off_kwargs.get(key, "<missing>"),
        }
        for key, expected in _REQUIRED_COMMON_VLLM_KWARGS.items()
        if key not in off_kwargs or off_kwargs[key] != expected
    }
    if invalid_common:
        raise ValueError(
            "paired vLLM kwargs do not match the required DP2xTP4xEP8 "
            f"A100 DBO preflight: {invalid_common}"
        )
