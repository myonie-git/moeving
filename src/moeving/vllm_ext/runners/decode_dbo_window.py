#!/usr/bin/env python3
"""Run one A100 DP2 x TP4 x EP8 decode-window arm with DBO off or on.

This is an external-launcher adapter, not a local multi-GPU launcher.  Invoke
it with the exact eight-process ``torchrun`` contract emitted by
``dbo_external.build_launch_contract``.  Every process constructs one vLLM
external-launcher engine; TP peers receive the same slot-preserving DP shard.

The script intentionally writes no partial per-rank JSON files.  After the
measured replay it gathers all eight rank reports, validates global and
intra-DP consensus, computes rank-max latency, and lets only global rank 0
atomically write the artifact.  ``conclusions_allowed`` remains false until a
paired A/A protocol and an Nsight overlap trace are evaluated separately.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from moeving.vllm_ext.dbo.external import (
    finalize_rank0_artifact,
    install_static_map_two_phase_external,
    partition_requests_for_dp,
    validate_a100_sxm_topology,
)
from moeving.vllm_ext.dbo.plan import DboExperimentPlan
from moeving.vllm_ext.dbo.runtime import (
    assert_dp_token_conservation,
    compare_natural_greedy_canaries,
    run_audit_then_measure,
    select_local_cuda_device,
    validate_deep_ep_legacy_v1,
    validate_deepep_provenance,
)
from moeving.vllm_ext.engine import require_vllm_version
from moeving.vllm_ext.forced_continuation import LOGITS_PROCESSOR_FQCN
from moeving.vllm_ext.workload import (
    build_decode_window_plan,
    run_dynamic_cbatch,
    summarize_schedule_audit,
)

DEFAULT_DEEPEP_PROVENANCE = Path(__file__).with_name("deepep_provenance.json")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--map", dest="map_path", type=Path, required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--dbo", choices=("off", "on"), required=True)
    parser.add_argument("--rank0-output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--window-start", type=int, default=256)
    parser.add_argument("--window-end", type=int, default=320)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--rpc-timeout-seconds", type=float, default=300.0)
    parser.add_argument(
        "--deepep-provenance",
        type=Path,
        default=DEFAULT_DEEPEP_PROVENANCE,
        help="provenance emitted by prepare_deepep_vllm018_a100.sh",
    )
    parser.add_argument(
        "--dynamic-refills",
        action="store_true",
        help="preserve completion-triggered refill admission with LLMEngine.step",
    )
    parser.add_argument(
        "--strict-step-check",
        action="store_true",
        help="also prove one emitted token per active request on every decode step",
    )
    return parser.parse_args(argv)


def _runtime_preflight(
    args: argparse.Namespace,
    *,
    rank: int,
) -> dict[str, Any]:
    if version("vllm") != "0.18.0":
        raise RuntimeError(f"this adapter requires vLLM 0.18.0, got {version('vllm')}")
    if importlib.util.find_spec("deep_ep") is None:
        raise RuntimeError("DeepEP is not importable; refusing to label a non-DeepEP run as DBO")
    if os.environ.get("NCCL_P2P_DISABLE") not in (None, "", "0"):
        raise RuntimeError("NCCL_P2P_DISABLE must not disable the A100 NVLink path")
    for label, path in (
        ("model", args.model),
        ("workload", args.workload),
        ("map", args.map_path),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} path does not exist: {path}")
    if not args.arm_name.strip():
        raise ValueError("arm-name must be non-empty")
    if args.max_num_batched_tokens <= 0:
        raise ValueError("max-num-batched-tokens must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("gpu-memory-utilization must lie in (0,1]")

    import torch

    # Bind this torchrun process before any CUDA inventory call.  On an
    # eight-process launch, querying before set_device can create context on
    # GPU0 in every process and contaminate both memory and timing.
    device_names = select_local_cuda_device(torch, local_rank=rank)
    deep_ep_api = validate_deep_ep_legacy_v1(importlib.import_module("deep_ep"))
    deep_ep_provenance = validate_deepep_provenance(
        args.deepep_provenance, deep_ep_api
    )
    topology_text = subprocess.run(
        ["nvidia-smi", "topo", "-m"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    hardware = validate_a100_sxm_topology(device_names, topology_text)
    hardware.update(
        {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "vllm": version("vllm"),
            "deep_ep_importable": True,
            "deep_ep_legacy_v1_api": deep_ep_api,
            "deep_ep_provenance": deep_ep_provenance,
            "local_rank_device_name": device_names[rank],
        }
    )
    return hardware


def _engine_parallel_evidence(llm: Any, *, expected_enable_dbo: bool) -> dict[str, Any]:
    config = llm.llm_engine.vllm_config.parallel_config
    evidence = {
        "tensor_parallel_size": int(config.tensor_parallel_size),
        "data_parallel_size": int(config.data_parallel_size),
        "data_parallel_rank": int(config.data_parallel_rank),
        "enable_expert_parallel": bool(config.enable_expert_parallel),
        "effective_expert_parallel_size": int(
            config.tensor_parallel_size * config.data_parallel_size
        ),
        "distributed_executor_backend": str(config.distributed_executor_backend),
        "all2all_backend": str(config.all2all_backend),
        "enable_dbo": bool(config.enable_dbo),
        "dbo_decode_token_threshold": int(config.dbo_decode_token_threshold),
        "dbo_prefill_token_threshold": int(config.dbo_prefill_token_threshold),
    }
    expected = {
        "tensor_parallel_size": 4,
        "data_parallel_size": 2,
        "enable_expert_parallel": True,
        "effective_expert_parallel_size": 8,
        "distributed_executor_backend": "external_launcher",
        "all2all_backend": "deepep_high_throughput",
        "enable_dbo": expected_enable_dbo,
        "dbo_decode_token_threshold": 32,
        "dbo_prefill_token_threshold": 512,
    }
    wrong = {
        key: {"expected": value, "actual": evidence.get(key)}
        for key, value in expected.items()
        if evidence.get(key) != value
    }
    if wrong:
        raise RuntimeError(f"constructed engine violates the DBO launch contract: {wrong}")
    return evidence


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    require_vllm_version()
    plan = DboExperimentPlan.a100_sxm8()
    launcher = plan.external_launcher()
    coordinates = launcher.validate_process_env(os.environ)
    enable_dbo = args.dbo == "on"
    hardware = _runtime_preflight(args, rank=coordinates.local_rank)

    rows = _load_jsonl(args.workload)
    global_plan = build_decode_window_plan(
        rows,
        window_start=args.window_start,
        window_end=args.window_end,
        concurrency=args.concurrency,
        max_model_len=args.max_model_len,
    )
    shard = partition_requests_for_dp(
        global_plan["requests"],
        data_parallel_rank=coordinates.data_parallel_rank,
        data_parallel_size=plan.data_parallel_size,
        global_concurrency=args.concurrency,
    )
    # Rebuild both DP shards independently on every process.  This makes the
    # global token denominator a checked partition of the original plan rather
    # than an assumption inferred from eight TP-replicated reports.
    dp_output_tokens = tuple(
        partition_requests_for_dp(
            global_plan["requests"],
            data_parallel_rank=dp_rank,
            data_parallel_size=plan.data_parallel_size,
            global_concurrency=args.concurrency,
        ).output_tokens
        for dp_rank in range(plan.data_parallel_size)
    )
    token_conservation = assert_dp_token_conservation(
        global_output_tokens=int(global_plan["total_output_tokens"]),
        dp_output_tokens=dp_output_tokens,
        data_parallel_rank=coordinates.data_parallel_rank,
        local_output_tokens=shard.output_tokens,
    )
    refill_count = sum(int(row["relative_admission_step"]) > 0 for row in shard.requests)
    if refill_count and not args.dynamic_refills:
        raise RuntimeError(
            f"DP rank {coordinates.data_parallel_rank} contains {refill_count} refills; "
            "pass --dynamic-refills rather than admitting them before step zero"
        )

    # Import the vLLM-dependent replay helpers only after the fail-closed
    # topology and DeepEP checks above.
    import torch
    import torch.distributed as dist
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import get_world_group

    from moeving.vllm_ext.runners.decode_window import (
        _hash_token_lists,
        _request_metrics,
        _sampling,
        _token_lists,
    )

    vllm_kwargs = plan.vllm_kwargs(enable_dbo=enable_dbo)
    engine_contract = {
        **vllm_kwargs,
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "max_num_seqs": shard.local_concurrency,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "disable_custom_all_reduce": True,
        # vLLM 0.18 defaults this to True, which leaves RequestState.stats
        # unset and makes request-level TTFT/TPOT unavailable.
        "disable_log_stats": False,
        "async_scheduling": False,
    }
    config_sha256 = _json_sha256(engine_contract)
    workload_sha256 = _file_sha256(args.workload)
    map_sha256 = _file_sha256(args.map_path)

    if coordinates.global_rank == 0:
        print(
            "[engine] constructing DP2 x TP4 x EP8 external-launcher engines",
            flush=True,
        )
    engine_load_start = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.model),
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=shard.local_concurrency,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_custom_all_reduce=True,
        disable_log_stats=False,
        async_scheduling=False,
        enable_eplb=True,
        eplb_config={
            "num_redundant_experts": 0,
            "window_size": 1000,
            "step_interval": 1_000_000_000,
            "log_balancedness": False,
            "use_async": False,
        },
        worker_extension_cls=(
            "moeving.vllm_ext.static_map_worker.StaticMapWorkerExtension"
        ),
        logits_processors=[LOGITS_PROCESSOR_FQCN],
        **vllm_kwargs,
    )
    engine_load_seconds = time.perf_counter() - engine_load_start
    engine_parallel = _engine_parallel_evidence(llm, expected_enable_dbo=enable_dbo)
    if engine_parallel["data_parallel_rank"] != coordinates.data_parallel_rank:
        raise RuntimeError(
            "vLLM inferred a different DP rank: "
            f"{engine_parallel['data_parallel_rank']} != "
            f"{coordinates.data_parallel_rank}"
        )
    engine_core_client = type(llm.llm_engine.engine_core).__name__
    if args.dynamic_refills and engine_core_client != "InprocClient":
        raise RuntimeError(
            "dynamic refill replay requires external-launcher InprocClient, "
            f"got {engine_core_client}"
        )

    world_group = get_world_group()
    cpu_group = world_group.cpu_group
    if dist.get_world_size(cpu_group) != plan.world_size:
        raise RuntimeError(
            f"vLLM CPU world group has size {dist.get_world_size(cpu_group)}, expected 8"
        )

    def all_gather_object(output: list[dict[str, Any] | None], local: dict[str, Any]) -> None:
        dist.all_gather_object(output, local, group=cpu_group)

    # The natural-greedy canary deliberately omits forced-token extra_args.
    # It catches a map/weight association error even if the forced replay path
    # would otherwise overwrite the incorrect model argmax.
    canary_prompt = [{"prompt_token_ids": list(global_plan["requests"][0]["prompt_token_ids"])}]

    def natural_greedy_canary() -> list[list[int]]:
        canary_outputs = llm.generate(
            canary_prompt,
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )
        token_lists = [list(tokens) for tokens in _token_lists(canary_outputs)]
        if len(token_lists) != 1 or len(token_lists[0]) != 1:
            raise RuntimeError(
                "natural-greedy canary must emit exactly one token, got "
                f"{[len(tokens) for tokens in token_lists]}"
            )
        return token_lists

    natural_canary_before = natural_greedy_canary()

    # Each external-launcher executor owns exactly one global worker.  Do not
    # let any worker enter vLLM's in-place collective weight move until every
    # global rank has prepared and agreed on the exact map through the CPU PG.
    dist.barrier(group=cpu_group)
    map_install_start = time.perf_counter()
    map_transaction = install_static_map_two_phase_external(
        llm,
        args.map_path,
        global_rank=coordinates.global_rank,
        world_size=plan.world_size,
        all_gather_object=all_gather_object,
        barrier=lambda: dist.barrier(group=cpu_group),
        rpc_timeout_seconds=args.rpc_timeout_seconds,
    )
    prepared_consensus = map_transaction["prepared"]
    committed_consensus = map_transaction["committed"]
    weight_fingerprint = map_transaction["weight_fingerprint"]

    natural_canary_after = natural_greedy_canary()
    natural_canary_evidence = compare_natural_greedy_canaries(
        natural_canary_before, natural_canary_after
    )
    dist.barrier(group=cpu_group)
    map_install_seconds = time.perf_counter() - map_install_start

    local_plan = {"requests": list(shard.requests)}
    prompts = [{"prompt_token_ids": list(row["prompt_token_ids"])} for row in shard.requests]
    measured_sampling = _sampling(local_plan)
    warmup_sampling = _sampling(local_plan, output_limit=1)
    expected_tokens = [list(row["forced_token_ids"]) for row in shard.requests]

    # Prime the restored prefixes identically on every TP peer.
    llm.generate(prompts, warmup_sampling, use_tqdm=False)
    cache_probe = llm.generate(prompts, warmup_sampling, use_tqdm=False)
    cache_metrics = _request_metrics(cache_probe, list(shard.requests))
    if cache_metrics["prefix_cache_hit_fraction"] < 0.95:
        raise RuntimeError("prefix-cache prime covered less than 95% of restored prompt tokens")

    step_audit: list[dict[str, Any]] = []

    def verify_forced_outputs(candidate_outputs: Any, *, phase: str) -> None:
        candidate_tokens = _token_lists(candidate_outputs)
        if candidate_tokens != expected_tokens:
            raise RuntimeError(
                f"forced continuation mismatch during {phase} on rank {coordinates.global_rank}"
            )

    def run_strict_audit() -> bool:
        audit_outputs = (
            run_dynamic_cbatch(
                llm,
                prompts,
                measured_sampling,
                list(shard.requests),
                concurrency=shard.local_concurrency,
                request_id_prefix=(
                    f"{args.arm_name}-dbo-{args.dbo}-audit-dp{coordinates.data_parallel_rank}"
                ),
                strict_step_check=args.strict_step_check,
                strict_schedule_check=True,
                step_audit=step_audit,
            )
            if args.dynamic_refills
            else llm.generate(prompts, measured_sampling, use_tqdm=False)
        )
        # Reject a bad correctness pass before reading either timing clock.
        verify_forced_outputs(audit_outputs, phase="strict pre-measurement audit")
        # Do not retain the full RequestOutput list across the measured pass.
        return True

    def run_low_disturbance_measured() -> Any:
        return (
            run_dynamic_cbatch(
                llm,
                prompts,
                measured_sampling,
                list(shard.requests),
                concurrency=shard.local_concurrency,
                request_id_prefix=(
                    f"{args.arm_name}-dbo-{args.dbo}-measured-dp{coordinates.data_parallel_rank}"
                ),
                strict_step_check=False,
                strict_schedule_check=False,
                step_audit=None,
            )
            if args.dynamic_refills
            else llm.generate(prompts, measured_sampling, use_tqdm=False)
        )

    measurement = run_audit_then_measure(
        run_strict_audit=run_strict_audit,
        run_low_disturbance_measured=run_low_disturbance_measured,
        barrier=lambda: dist.barrier(group=cpu_group),
        synchronize=lambda: torch.cuda.synchronize(coordinates.local_rank),
        measurement_marker=lambda: datetime.now(timezone.utc).isoformat(),
    )
    outputs = measurement.measured_output
    local_measured_seconds = measurement.measured_seconds
    measured_start_utc = str(measurement.measured_start_marker)
    measured_end_utc = str(measurement.measured_end_marker)

    actual_tokens = _token_lists(outputs)
    verify_forced_outputs(outputs, phase="low-disturbance measured replay")
    actual_output_tokens = sum(len(tokens) for tokens in actual_tokens)
    if actual_output_tokens != shard.output_tokens:
        raise RuntimeError(
            f"rank {coordinates.global_rank} produced {actual_output_tokens} tokens, "
            f"expected {shard.output_tokens}"
        )
    # Extract request-level TTFT/TPOT only after the measured CUDA/CPU timing
    # boundary.  TP ranks replay the same DP shard, so retain the full samples
    # only on TP0; the global reducer merges the two canonical DP shards.
    measured_request_metrics = _request_metrics(outputs, list(shard.requests))
    schedule_report = (
        summarize_schedule_audit(step_audit)
        if args.dynamic_refills
        else {
            "passed": True,
            "logical_steps": args.window_end - args.window_start,
            "event_sha256": shard.schedule_sha256,
        }
    )
    schedule_report.update(
        {
            "audit_phase": "pre_measurement",
            "strict_step_check": bool(args.strict_step_check),
            "measured_region_step_audit": False,
            "measured_region_schedule_audit": False,
        }
    )

    local_report = {
        "schema_version": 1,
        "status": "complete",
        "global_rank": coordinates.global_rank,
        "local_rank": coordinates.local_rank,
        "data_parallel_rank": coordinates.data_parallel_rank,
        "tensor_parallel_rank": coordinates.tensor_parallel_rank,
        "expert_parallel_rank": coordinates.expert_parallel_rank,
        "arm": args.arm_name,
        "enable_dbo": enable_dbo,
        "expected_microbatch": bool(
            enable_dbo and shard.local_concurrency >= plan.dbo_decode_token_threshold
        ),
        "config_sha256": config_sha256,
        "workload_sha256": workload_sha256,
        "map_sha256": map_sha256,
        "map_install_array_sha256": committed_consensus["array_sha256"],
        "map_install_logical_to_physical_sha256": committed_consensus["logical_to_physical_sha256"],
        "map_install_replica_count_sha256": committed_consensus["replica_count_sha256"],
        "map_install_map_changed": bool(committed_consensus["map_changed"]),
        "logical_weight_sample_sha256": weight_fingerprint["logical_weight_sample_sha256"],
        "logical_experts_fingerprinted": weight_fingerprint["logical_experts_fingerprinted"],
        "natural_greedy_canary_sha256": natural_canary_evidence["after_sha256"],
        "planned_schedule_sha256": shard.schedule_sha256,
        "local_schedule_sha256": schedule_report["event_sha256"],
        "forced_output_sha256": _hash_token_lists(actual_tokens),
        "local_output_tokens": actual_output_tokens,
        "token_conservation": token_conservation,
        "request_metrics": (
            measured_request_metrics if coordinates.tensor_parallel_rank == 0 else None
        ),
        "local_measured_seconds": local_measured_seconds,
        "measured_start_utc": measured_start_utc,
        "measured_end_utc": measured_end_utc,
        "engine_load_seconds": engine_load_seconds,
        "map_install_seconds": map_install_seconds,
        "prefix_cache_hit_fraction": cache_metrics["prefix_cache_hit_fraction"],
        "engine_parallel": engine_parallel,
        "engine_core_client": engine_core_client,
        "schedule_report": schedule_report,
    }

    summary = finalize_rank0_artifact(
        local_report=local_report,
        launcher=launcher,
        all_gather_object=all_gather_object,
        output=args.rank0_output,
        artifact_context={
            "experiment": "a100_external_launcher_dbo_decode_window",
            "model": str(args.model.resolve()),
            "workload": str(args.workload.resolve()),
            "map": str(args.map_path.resolve()),
            "global_plan": {key: value for key, value in global_plan.items() if key != "requests"},
            "parallelism": {"dp": 2, "tp": 4, "ep": 8},
            "all2all_backend": plan.all2all_backend,
            "hardware_preflight": hardware,
            "engine_contract": engine_contract,
            "dynamic_refills": bool(args.dynamic_refills),
            "token_conservation": token_conservation,
            "map_install_consensus": {
                "prepared_file_sha256": prepared_consensus["file_sha256"],
                "prepared_array_sha256": prepared_consensus["array_sha256"],
                "committed_array_sha256": committed_consensus["array_sha256"],
                "logical_to_physical_sha256": committed_consensus["logical_to_physical_sha256"],
                "replica_count_sha256": committed_consensus["replica_count_sha256"],
                "map_changed": bool(committed_consensus["map_changed"]),
            },
            "expert_weight_fingerprint": {
                "logical_experts_fingerprinted": weight_fingerprint[
                    "logical_experts_fingerprinted"
                ],
                "logical_weight_sample_sha256": weight_fingerprint["logical_weight_sample_sha256"],
                "per_rank_record_counts": [
                    {
                        "rank": int(report["rank"]),
                        "records": len(report["records"]),
                    }
                    for report in weight_fingerprint["per_rank"]
                ],
            },
            "natural_greedy_canary": natural_canary_evidence,
            "measurement_protocol": {
                "strict_audit_outside_timing": True,
                "measured_step_audit": False,
                "measured_schedule_audit": False,
                "measured_forced_output_validation_after_timing": True,
                "request_metrics_extracted_after_timing": True,
                "request_latency_authority": (
                    "tensor_parallel_rank_0_per_data_parallel_shard"
                ),
            },
            "validation_remaining": [
                "run paired A/A repetitions before interpreting sub-percent effects",
                "capture Nsight evidence that DBO kernels overlap communication and compute",
                "compare the same mapping and workload with DBO off and on",
            ],
        },
    )
    dist.barrier(group=cpu_group)
    if coordinates.global_rank == 0:
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        print(f"wrote {args.rank0_output}", flush=True)


if __name__ == "__main__":
    main()
