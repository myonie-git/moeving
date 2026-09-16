#!/usr/bin/env python3
"""Compare two decode windows with and without a middle map migration.

One vLLM engine is loaded and warmed once.  Both arms begin from the baseline
map and replay the same forced-continuation requests twice.  The control arm
does no work at the middle boundary; the treatment arm executes an in-place
baseline-to-target EPLB rearrangement before its second window.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import importlib
import json
import math
import os
import socket
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def summarize_midwindow_comparison(
    *,
    control: Mapping[str, float],
    treatment: Mapping[str, float],
) -> dict[str, float]:
    """Decompose treatment-minus-control using raw, non-overlapping clocks."""

    required = (
        "total_seconds",
        "window1_seconds",
        "window2_seconds",
        "migration_seconds",
    )
    normalized: dict[str, dict[str, float]] = {}
    gaps: dict[str, float] = {}
    for name, row in (("control", control), ("treatment", treatment)):
        try:
            values = {key: float(row[key]) for key in required}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{name} is missing a required timing") from error
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("all timings must be finite and non-negative")
        components = (
            values["window1_seconds"]
            + values["window2_seconds"]
            + values["migration_seconds"]
        )
        gap = values["total_seconds"] - components
        if gap < -1e-6:
            raise ValueError(f"{name} total is smaller than its measured components")
        normalized[name] = values
        gaps[name] = max(0.0, gap)
    if normalized["control"]["total_seconds"] <= 0:
        raise ValueError("control total must be positive")
    if normalized["control"]["migration_seconds"] != 0:
        raise ValueError("control must not contain a migration")

    control_row = normalized["control"]
    treatment_row = normalized["treatment"]
    window1_delta = treatment_row["window1_seconds"] - control_row["window1_seconds"]
    window2_delta = treatment_row["window2_seconds"] - control_row["window2_seconds"]
    execution_delta = window1_delta + window2_delta
    gap_delta = gaps["treatment"] - gaps["control"]
    total_delta = treatment_row["total_seconds"] - control_row["total_seconds"]
    residual = total_delta - (
        treatment_row["migration_seconds"] + execution_delta + gap_delta
    )
    if abs(residual) < 1e-12:
        residual = 0.0
    return {
        "control_total_seconds": control_row["total_seconds"],
        "treatment_total_seconds": treatment_row["total_seconds"],
        "total_delta_seconds": total_delta,
        "total_ratio": treatment_row["total_seconds"] / control_row["total_seconds"],
        "measured_migration_seconds": treatment_row["migration_seconds"],
        "window_execution_delta_seconds": execution_delta,
        "window1_delta_seconds": window1_delta,
        "window2_mapping_delta_seconds": window2_delta,
        "unattributed_gap_delta_seconds": gap_delta,
        "decomposition_residual_seconds": residual,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _load_requests(
    path: Path,
    *,
    count: int,
    steps: int,
    max_model_len: int,
) -> list[dict]:
    selected = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["prompt_token_count"]) + steps > max_model_len:
                continue
            if len(row["fixed_continuation_token_ids"]) < steps:
                continue
            selected.append(row)
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} requests can provide {steps} forced steps")
    return selected


def _token_lists(outputs) -> list[list[int]]:
    return [[int(token) for token in output.outputs[0].token_ids] for output in outputs]


def _token_sha256(outputs) -> str:
    payload = json.dumps(_token_lists(outputs), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _cache_summary(outputs, requests: list[dict]) -> dict[str, float | int]:
    prompt_tokens = sum(int(row["prompt_token_count"]) for row in requests)
    cached_tokens = sum(int(output.num_cached_tokens or 0) for output in outputs)
    return {
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_tokens,
        "prefix_cache_hit_fraction": cached_tokens / prompt_tokens,
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _shutdown_llm(llm: Any) -> None:
    """Shut down the vLLM 0.18 engine through its public core-client API."""

    llm.llm_engine.engine_core.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    from importlib.metadata import version

    import torch
    from vllm import SamplingParams

    # Importing NumPy before vLLM segfaults in the pinned local CUDA wheel set.
    # vLLM initializes its extension stack first; NumPy is then safe to load.
    np = importlib.import_module("numpy")

    from moeving.vllm_ext.engine import build_engine, require_vllm_version
    from moeving.vllm_ext.mapping_controller import (
        fingerprint_static_expert_weights,
        install_static_map,
        profile_static_map_install,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--baseline-map", type=Path, required=True)
    parser.add_argument("--target-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--num-requests", type=int, default=64)
    parser.add_argument("--steps-per-window", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--rpc-timeout-seconds", type=float, default=300.0)
    parser.add_argument(
        "--migration-mode",
        choices=("production", "profiled"),
        default="production",
        help=(
            "production measures the native install path; profiled adds CUDA "
            "synchronization to expose phase timings"
        ),
    )
    parser.add_argument(
        "--order",
        choices=("control-first", "treatment-first"),
        default="control-first",
    )
    args = parser.parse_args(argv)
    if args.world_size <= 0 or args.num_requests <= 0 or args.steps_per_window <= 0:
        raise ValueError("world-size, num-requests, and steps-per-window must be positive")
    require_vllm_version()

    model_config_path = args.model / "config.json"
    model_config = json.loads(model_config_path.read_text())
    expected_layers = int(model_config["num_hidden_layers"])
    expected_experts = int(model_config["num_experts"])
    intermediate_size = model_config.get(
        "moe_intermediate_size", model_config.get("intermediate_size")
    )
    model_identity = {
        "num_layers": expected_layers,
        "num_logical_experts": expected_experts,
        "hidden_size": int(model_config["hidden_size"]),
        "intermediate_size": int(intermediate_size),
        "dtype_bytes": 2,
        "runtime_dtype": "bfloat16",
        "config_sha256": _sha256_file(model_config_path),
    }
    requests = _load_requests(
        args.workload,
        count=args.num_requests,
        steps=args.steps_per_window,
        max_model_len=args.max_model_len,
    )
    prompts = [row["rendered_prompt"] for row in requests]
    expected_tokens = [
        [int(token) for token in row["fixed_continuation_token_ids"][: args.steps_per_window]]
        for row in requests
    ]
    sampling = [
        SamplingParams(
            temperature=0,
            max_tokens=args.steps_per_window,
            ignore_eos=True,
            detokenize=False,
            extra_args={"forced_token_ids": tokens},
        )
        for tokens in expected_tokens
    ]
    warmup_sampling = [
        SamplingParams(
            temperature=0,
            max_tokens=1,
            ignore_eos=True,
            detokenize=False,
            extra_args={"forced_token_ids": tokens[:1]},
        )
        for tokens in expected_tokens
    ]
    baseline_hash = _sha256_file(args.baseline_map)
    target_hash = _sha256_file(args.target_map)
    baseline_array = np.ascontiguousarray(np.load(args.baseline_map, allow_pickle=False))
    target_array = np.ascontiguousarray(np.load(args.target_map, allow_pickle=False))
    expected_map_shape = (expected_layers, expected_experts)
    if baseline_array.shape != expected_map_shape or target_array.shape != expected_map_shape:
        raise ValueError(f"both maps must have shape {expected_map_shape}")
    baseline_array_hash = hashlib.sha256(baseline_array.tobytes()).hexdigest()
    target_array_hash = hashlib.sha256(target_array.tobytes()).hexdigest()
    if baseline_array_hash == target_array_hash:
        raise ValueError("baseline and target mapping arrays must differ")

    result: dict[str, Any] = {
        "schema_version": "midwindow-rebalance-v2",
        "status": "running",
        "conclusions_allowed": False,
        "experiment": {
            "control": (
                f"{args.steps_per_window}-step A + no middle migration + "
                f"{args.steps_per_window}-step A"
            ),
            "treatment": (
                f"{args.steps_per_window}-step A + {args.migration_mode} "
                "A-to-Aopt migration + "
                f"{args.steps_per_window}-step Aopt"
            ),
            "same_requests_and_forced_tokens_in_all_windows": True,
            "steps_per_window": args.steps_per_window,
            "num_requests": args.num_requests,
            "execution_order": args.order,
            "migration_mode": args.migration_mode,
            "engine_load_excluded": True,
            "initial_map_install_excluded": True,
        },
        "inputs": {
            "model": str(args.model.resolve()),
            "model_identity": model_identity,
            "workload": str(args.workload.resolve()),
            "workload_sha256": _sha256_file(args.workload),
            "baseline_map": str(args.baseline_map.resolve()),
            "baseline_map_file_sha256": baseline_hash,
            "baseline_map_array_sha256": baseline_array_hash,
            "target_map": str(args.target_map.resolve()),
            "target_map_file_sha256": target_hash,
            "target_map_array_sha256": target_array_hash,
            "prompt_indices": [int(row["prompt_index"]) for row in requests],
        },
        "environment": {
            "hostname": socket.gethostname(),
            "git_head": _git_head(),
            "vllm": version("vllm"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            "runner_sha256": _sha256_file(Path(__file__).resolve()),
        },
        "arms": {},
    }
    _write_json_atomic(args.output, result)

    load_started = time.perf_counter()
    llm = build_engine(
        args.model,
        world_size=args.world_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.num_requests,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_custom_all_reduce=True,
        disable_log_stats=False,
        async_scheduling=False,
    )
    atexit.register(_shutdown_llm, llm)
    result["engine_load_seconds"] = time.perf_counter() - load_started

    install_static_map(
        llm,
        args.baseline_map,
        expected_world_size=args.world_size,
        rpc_timeout_seconds=args.rpc_timeout_seconds,
    )
    llm.generate(prompts, warmup_sampling, use_tqdm=False)
    cache_probe = llm.generate(prompts, warmup_sampling, use_tqdm=False)
    result["cache_probe"] = _cache_summary(cache_probe, requests)
    if result["cache_probe"]["prefix_cache_hit_fraction"] < 0.95:
        raise RuntimeError("prefix-cache prime covered less than 95% of prompt tokens")
    baseline_fingerprint = fingerprint_static_expert_weights(
        llm,
        expected_world_size=args.world_size,
        expected_layers=expected_layers,
        expected_experts=expected_experts,
    )
    result["baseline_logical_weight_sample_sha256"] = baseline_fingerprint[
        "logical_weight_sample_sha256"
    ]
    _write_json_atomic(args.output, result)

    def run_arm(name: str) -> dict[str, Any]:
        reset_started = time.perf_counter()
        reset_reports = install_static_map(
            llm,
            args.baseline_map,
            expected_world_size=args.world_size,
            rpc_timeout_seconds=args.rpc_timeout_seconds,
        )
        reset_seconds = time.perf_counter() - reset_started
        total_started = time.perf_counter()
        window1_started = time.perf_counter()
        first_outputs = llm.generate(prompts, sampling, use_tqdm=False)
        window1_seconds = time.perf_counter() - window1_started

        migration_profile = None
        migration_install_reports = None
        migration_seconds = 0.0
        if name == "treatment":
            migration_started = time.perf_counter()
            if args.migration_mode == "profiled":
                migration_profile = profile_static_map_install(
                    llm,
                    args.target_map,
                    require_changed=True,
                    expected_world_size=args.world_size,
                    rpc_timeout_seconds=args.rpc_timeout_seconds,
                )
                migration_profile["model_identity"] = model_identity
                migration_install_reports = migration_profile["commit_reports"]
            else:
                migration_install_reports = install_static_map(
                    llm,
                    args.target_map,
                    require_changed=True,
                    expected_world_size=args.world_size,
                    rpc_timeout_seconds=args.rpc_timeout_seconds,
                )
            migration_seconds = time.perf_counter() - migration_started

        window2_started = time.perf_counter()
        second_outputs = llm.generate(prompts, sampling, use_tqdm=False)
        window2_seconds = time.perf_counter() - window2_started
        total_seconds = time.perf_counter() - total_started
        if _token_lists(first_outputs) != expected_tokens:
            raise RuntimeError(f"{name} first window forced tokens differ")
        if _token_lists(second_outputs) != expected_tokens:
            raise RuntimeError(f"{name} second window forced tokens differ")
        row = {
            "name": name,
            "initial_map_reset_seconds_excluded": reset_seconds,
            "initial_map_reset_reports": reset_reports,
            "total_seconds": total_seconds,
            "window1_seconds": window1_seconds,
            "migration_seconds": migration_seconds,
            "window2_seconds": window2_seconds,
            "middle_unattributed_seconds": max(
                0.0,
                total_seconds - window1_seconds - migration_seconds - window2_seconds,
            ),
            "window1_tokens_per_second": (
                args.num_requests * args.steps_per_window / window1_seconds
            ),
            "window2_tokens_per_second": (
                args.num_requests * args.steps_per_window / window2_seconds
            ),
            "window1_output_sha256": _token_sha256(first_outputs),
            "window2_output_sha256": _token_sha256(second_outputs),
            "window1_cache": _cache_summary(first_outputs, requests),
            "window2_cache": _cache_summary(second_outputs, requests),
            "migration_mode": args.migration_mode if name == "treatment" else None,
            "migration_install_reports": migration_install_reports,
            "migration_profile": migration_profile,
        }
        for window_name in ("window1_cache", "window2_cache"):
            if row[window_name]["prefix_cache_hit_fraction"] < 0.95:
                raise RuntimeError(
                    f"{name} {window_name} covered less than 95% of prompt tokens"
                )
        print(
            f"[{name}] total={total_seconds:.6f}s "
            f"w1={window1_seconds:.6f}s migration={migration_seconds:.6f}s "
            f"w2={window2_seconds:.6f}s",
            flush=True,
        )
        return row

    order = (
        ("control", "treatment")
        if args.order == "control-first"
        else ("treatment", "control")
    )
    for arm_name in order:
        result["arms"][arm_name] = run_arm(arm_name)
        _write_json_atomic(args.output, result)

    final_fingerprint = fingerprint_static_expert_weights(
        llm,
        expected_world_size=args.world_size,
        expected_layers=expected_layers,
        expected_experts=expected_experts,
    )
    result["final_logical_weight_sample_sha256"] = final_fingerprint[
        "logical_weight_sample_sha256"
    ]
    result["weight_fingerprint_preserved"] = (
        result["final_logical_weight_sample_sha256"]
        == result["baseline_logical_weight_sample_sha256"]
    )
    if not result["weight_fingerprint_preserved"]:
        raise RuntimeError("logical expert weight fingerprint changed across migration")
    result["summary"] = summarize_midwindow_comparison(
        control=result["arms"]["control"],
        treatment=result["arms"]["treatment"],
    )
    result["status"] = "complete"
    result["conclusions_allowed"] = False
    result["caveats"] = [
        "single control/treatment pair; no A/A noise-floor estimate",
        (
            f"each {args.steps_per_window}-step call restores cached prompts and is "
            "decode-dominant, not prefill-free"
        ),
        (
            "profiled migration uses extra CUDA synchronization to expose phase boundaries"
            if args.migration_mode == "profiled"
            else "production mode uses the native unprofiled static-map install path"
        ),
        "migration consumes a precomputed target map; map planning time is excluded",
        "total delta includes both migration pause and the Aopt second-window execution effect",
    ]
    _write_json_atomic(args.output, result)
    print(json.dumps(result["summary"], indent=2, sort_keys=True), flush=True)
    print(f"wrote {args.output}", flush=True)
    _shutdown_llm(llm)
    atexit.unregister(_shutdown_llm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
