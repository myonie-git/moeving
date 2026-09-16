"""Engine construction shared by every single-process runner.

The runners construct the vLLM engine identically: expert parallelism on,
EPLB enabled but frozen (``step_interval`` of a billion steps keeps vLLM's
automatic rebalancing off while leaving the rearrange machinery alive for the
static-map extension), the all-gather / reduce-scatter all-to-all backend, the
static-map worker extension and, when a captured token stream is replayed,
the forced-continuation logits processor.  Runner-specific scheduler settings
are passed through ``**engine_kwargs`` unchanged.
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Any

from moeving.vllm_ext.forced_continuation import LOGITS_PROCESSOR_FQCN
from moeving.vllm_ext.static_map_worker import WORKER_EXTENSION_FQCN

PINNED_VLLM_VERSION = "0.18.0"

# EPLB stays enabled so the extension can drive ``rearrange``; automatic
# rebalancing never fires within a run.
EPLB_STATIC_CONFIG: dict[str, Any] = {
    "num_redundant_experts": 0,
    "window_size": 1000,
    "step_interval": 1_000_000_000,
    "log_balancedness": False,
    "use_async": False,
}
DEFAULT_ALL2ALL_BACKEND = "allgather_reducescatter"


def require_vllm_version(expected: str = PINNED_VLLM_VERSION) -> str:
    """Refuse to run on a vLLM the private worker surface was not validated on."""

    found = version("vllm")
    if found != expected:
        raise RuntimeError(f"this harness is pinned to vLLM {expected}, got {found}")
    return found


def build_engine(
    model: str | Path,
    *,
    world_size: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    all2all_backend: str = DEFAULT_ALL2ALL_BACKEND,
    enforce_eager: bool = True,
    forced_logits: bool = True,
    enable_return_routed_experts: bool = False,
    worker_extension_cls: str = WORKER_EXTENSION_FQCN,
    **engine_kwargs: Any,
):
    """``vllm.LLM`` with the shared expert-parallel + static-map configuration."""

    from vllm import LLM

    return LLM(
        model=str(model),
        tokenizer=str(model),
        trust_remote_code=True,
        tensor_parallel_size=int(world_size),
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
        enable_expert_parallel=True,
        enable_return_routed_experts=enable_return_routed_experts,
        enable_eplb=True,
        eplb_config=dict(EPLB_STATIC_CONFIG),
        all2all_backend=all2all_backend,
        worker_extension_cls=worker_extension_cls,
        logits_processors=[LOGITS_PROCESSOR_FQCN] if forced_logits else None,
        max_model_len=max_model_len,
        **engine_kwargs,
    )


__all__ = [
    "DEFAULT_ALL2ALL_BACKEND",
    "EPLB_STATIC_CONFIG",
    "PINNED_VLLM_VERSION",
    "build_engine",
    "require_vllm_version",
]
