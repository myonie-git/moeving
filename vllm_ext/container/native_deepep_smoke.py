"""Exercise each framework's native DeepEP high-throughput integration.

The main four-cell benchmark deliberately shares one framework-neutral
transport wrapper.  This smoke test serves a different purpose: it proves that
the installed framework's own DeepEP prepare/dispatch/finalize path can make a
real eight-rank round trip before paid measurements begin.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # helpers live beside this script

import argparse
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from contract import (
    Framework,
    atomic_write_json,
)


def build_probe_inputs(
    *,
    rank: int,
    tokens_per_rank: int,
    hidden_size: int,
    top_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if min(tokens_per_rank, hidden_size, top_k) <= 0:
        raise ValueError("probe dimensions must be positive")
    values = torch.arange(
        tokens_per_rank * hidden_size,
        dtype=torch.float32,
        device=device,
    ).reshape(tokens_per_rank, hidden_size)
    hidden = (values / max(hidden_size, 1) + rank).to(torch.bfloat16)
    # Repeating expert 0 across top-k makes every token visit exactly one
    # destination rank.  Dispatch+combine must therefore reproduce the input
    # bit-for-bit when the local "expert" is an identity operation.
    topk_ids = torch.zeros((tokens_per_rank, top_k), dtype=torch.int64, device=device)
    topk_weights = torch.full(
        (tokens_per_rank, top_k),
        1.0 / top_k,
        dtype=torch.float32,
        device=device,
    )
    return hidden.contiguous(), topk_weights, topk_ids


def validate_probe_error(max_absolute_error: float) -> None:
    if not math.isfinite(max_absolute_error):
        raise RuntimeError("native DeepEP smoke produced a non-finite error")
    if max_absolute_error != 0.0:
        raise RuntimeError(
            f"native DeepEP dispatch/combine round-trip mismatch: max_abs={max_absolute_error}"
        )


def _run_vllm(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    experts: int,
    buffer_bytes: int,
) -> tuple[torch.Tensor, dict[str, Any], Any]:
    deep_ep = importlib.import_module("deep_ep")
    prepare_module = importlib.import_module(
        "vllm.model_executor.layers.fused_moe.deepep_ht_prepare_finalize"
    )
    config_module = importlib.import_module("vllm.model_executor.layers.fused_moe.config")
    reduce_module = importlib.import_module(
        "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce"
    )
    deep_ep.Buffer.set_num_sms(20)
    buffer = deep_ep.Buffer(
        dist.group.WORLD,
        buffer_bytes,
        0,
        low_latency_mode=False,
        num_qps_per_rank=1,
        explicitly_destroy=True,
    )
    prepare_finalize = prepare_module.DeepEPHTPrepareAndFinalize(
        buffer,
        num_dispatchers=world_size,
        dp_size=world_size,
        rank_expert_offset=rank * (experts // world_size),
    )
    (
        expert_hidden,
        expert_scale,
        _,
        expert_topk_ids,
        expert_topk_weights,
    ) = prepare_finalize.prepare(
        hidden,
        topk_weights,
        topk_ids,
        experts,
        None,
        False,
        config_module.FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    if expert_scale is not None:
        raise RuntimeError("BF16 native vLLM smoke unexpectedly returned scales")
    output = torch.empty_like(hidden)
    prepare_finalize.finalize(
        output,
        expert_hidden,
        expert_topk_weights,
        expert_topk_ids,
        False,
        reduce_module.TopKWeightAndReduceNoOP(),
    )
    return (
        output,
        {
            "integration": (
                "vllm.model_executor.layers.fused_moe."
                "deepep_ht_prepare_finalize.DeepEPHTPrepareAndFinalize"
            ),
            "received_rows": int(expert_hidden.shape[0]),
        },
        buffer,
    )


def _run_sglang(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    world_size: int,
    experts: int,
) -> tuple[torch.Tensor, dict[str, Any], Any]:
    capability = torch.cuda.get_device_capability(hidden.device)
    if capability[0] < 9:
        raise RuntimeError(
            "the pinned SGLang native DeepEP normal dispatcher is coupled to "
            "DeepGEMM and requires SM90+; use the controlled SGLang+common-DeepEP "
            "benchmark on A100"
        )
    # These are production SGLang switches.  They must be set before importing
    # its DeepEP dispatcher module.
    os.environ.setdefault("SGLANG_ENABLE_JIT_DEEPGEMM", "1")
    os.environ.setdefault("SGLANG_DEEPEP_BF16_DISPATCH", "1")
    dispatcher_module = importlib.import_module("sglang.srt.layers.moe.token_dispatcher.deepep")
    topk_module = importlib.import_module("sglang.srt.layers.moe.topk")
    utils_module = importlib.import_module("sglang.srt.layers.moe.utils")
    dispatcher = dispatcher_module.DeepEPDispatcher(
        group=dist.group.WORLD,
        router_topk=topk_ids.shape[1],
        num_experts=experts,
        num_local_experts=experts // world_size,
        hidden_size=hidden.shape[1],
        params_dtype=torch.bfloat16,
        deepep_mode=utils_module.DeepEPMode.NORMAL,
        async_finish=False,
    )
    topk_output = topk_module.StandardTopKOutput(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        router_logits=torch.empty((hidden.shape[0], 0), dtype=hidden.dtype, device=hidden.device),
    )
    dispatched = dispatcher.dispatch(hidden, topk_output)
    combined = dispatcher.combine(
        dispatcher_module.DeepEPNormalCombineInput(
            hidden_states=dispatched.hidden_states,
            topk_ids=dispatched.topk_ids,
            topk_weights=dispatched.topk_weights,
        )
    )
    return (
        combined,
        {
            "integration": ("sglang.srt.layers.moe.token_dispatcher.deepep.DeepEPDispatcher"),
            "received_rows": int(dispatched.hidden_states.shape[0]),
        },
        dispatcher_module.DeepEPBuffer,
    )


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=[item.value for item in Framework], required=True)
    parser.add_argument("--tokens-per-rank", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--vllm-buffer-mb", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    framework = Framework(args.framework)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    native_resource: Any | None = None
    try:
        if world_size != 8 or args.experts % world_size:
            raise RuntimeError("native DeepEP smoke requires EP=8 and divisible experts")
        hidden, weights, ids = build_probe_inputs(
            rank=rank,
            tokens_per_rank=args.tokens_per_rank,
            hidden_size=args.hidden_size,
            top_k=args.top_k,
            device=device,
        )
        dist.barrier()
        if framework is Framework.VLLM:
            output, detail, native_resource = _run_vllm(
                hidden,
                weights,
                ids,
                rank=rank,
                world_size=world_size,
                experts=args.experts,
                buffer_bytes=args.vllm_buffer_mb * 1024 * 1024,
            )
        else:
            output, detail, native_resource = _run_sglang(
                hidden,
                weights,
                ids,
                world_size=world_size,
                experts=args.experts,
            )
        torch.cuda.synchronize(device)
        error = (output.float() - hidden.float()).abs().max()
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        maximum_absolute_error = float(error)
        validate_probe_error(maximum_absolute_error)

        received_rows: list[Any] = [None] * world_size
        dist.all_gather_object(received_rows, detail["received_rows"])
        if rank == 0:
            payload = {
                "schema": "moe-framework-native-deepep-smoke-v1",
                "status": "passed",
                "framework": framework.value,
                "world_size": world_size,
                "integration": detail["integration"],
                "configuration": {
                    "tokens_per_rank": args.tokens_per_rank,
                    "hidden_size": args.hidden_size,
                    "experts": args.experts,
                    "top_k": args.top_k,
                    "vllm_buffer_mb": (
                        args.vllm_buffer_mb if framework is Framework.VLLM else None
                    ),
                },
                "received_rows_by_rank": received_rows,
                "max_absolute_error": maximum_absolute_error,
                "packages": {
                    framework.value: _package_version(framework.value),
                    "torch": _package_version("torch"),
                    "deep_ep": _package_version("deep-ep") or _package_version("deep_ep"),
                },
            }
            atomic_write_json(args.output, payload)
            print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    finally:
        if framework is Framework.VLLM and native_resource is not None:
            native_resource.destroy()
        # SGLang owns a process-global non-explicit buffer.  Let its destructor
        # run at process exit; calling Buffer.destroy() would violate the
        # upstream explicitly_destroy contract.
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
