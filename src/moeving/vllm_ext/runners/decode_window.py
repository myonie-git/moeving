"""Replay one chronological saturated c-batch decode window in full vLLM.

Prompt KV is primed into vLLM's prefix cache before timing.  The measured call
restores the captured continuation position at the window boundary, submits the
same initial active set and ordered refills, and forces the captured output token
history.  The result is decode-dominant but not literally prefill-free: vLLM may
recompute a final partial cache block for each request.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind

from moeving.vllm_ext.engine import build_engine, require_vllm_version
from moeving.vllm_ext.mapping_controller import (
    fingerprint_static_expert_weights,
    install_static_map,
)
from moeving.vllm_ext.workload import (
    audit_routed_expert_arrays,
    build_decode_window_plan,
    reassemble_routed_expert_arrays,
    run_dynamic_cbatch,
    summarize_schedule_audit,
)

DEFAULT_SEQUENCES = (
    ("A1", "Aopt", "HOT16", "A2"),
    ("Aopt", "A2", "A1", "HOT16"),
    ("A2", "HOT16", "Aopt", "A1"),
    ("HOT16", "A1", "A2", "Aopt"),
)


def _parse_arm(value: str) -> tuple[str, Path]:
    try:
        name, path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("arm must be NAME=/path/to/map.npy") from error
    return name, Path(path)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _schedule_sha256(plan: dict) -> str:
    rows = [
        {
            "prompt_index": int(row["prompt_index"]),
            "slot": int(row["slot"]),
            "relative_admission_step": int(row["relative_admission_step"]),
            "output_tokens": int(row["output_tokens"]),
        }
        for row in plan["requests"]
    ]
    encoded = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sampling(plan: dict, *, output_limit: int | None = None) -> list[SamplingParams]:
    params = []
    for row in plan["requests"]:
        forced = row["forced_token_ids"]
        if output_limit is not None:
            forced = forced[:output_limit]
        params.append(
            SamplingParams(
                temperature=0,
                max_tokens=len(forced),
                ignore_eos=True,
                detokenize=False,
                extra_args={"forced_token_ids": forced},
            )
        )
    return params


def _token_lists(outputs) -> list[list[int]]:
    return [[int(token) for token in row.outputs[0].token_ids] for row in outputs]


def _hash_token_lists(token_lists: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps(token_lists, separators=(",", ":")).encode()).hexdigest()


def _percentiles(values: list[float]) -> dict[str, float] | None:
    import numpy as np

    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def _request_metrics(outputs, planned: list[dict]) -> dict:
    first_token_latency = []
    time_per_output_token = []
    first_token_times = []
    per_request = []
    cached = 0
    prompt_tokens = 0
    for output, plan_row in zip(outputs, planned, strict=True):
        metrics = output.metrics
        count = len(output.outputs[0].token_ids)
        cached_tokens = int(output.num_cached_tokens or 0)
        cached += cached_tokens
        prompt_tokens += len(plan_row["prompt_token_ids"])
        row = {
            "prompt_index": plan_row["prompt_index"],
            "slot": plan_row["slot"],
            "relative_admission_step": plan_row["relative_admission_step"],
            "output_tokens": count,
            "prompt_tokens": len(plan_row["prompt_token_ids"]),
            "num_cached_tokens": cached_tokens,
        }
        if metrics is not None:
            row.update(
                {
                    "first_token_latency_seconds": float(metrics.first_token_latency),
                    "scheduled_ts": float(metrics.scheduled_ts),
                    "first_token_ts": float(metrics.first_token_ts),
                    "last_token_ts": float(metrics.last_token_ts),
                }
            )
            first_token_latency.append(float(metrics.first_token_latency))
            first_token_times.append(float(metrics.first_token_ts))
            if count > 1:
                tpot = float(metrics.last_token_ts - metrics.first_token_ts) / (count - 1)
                row["mean_tpot_seconds"] = tpot
                time_per_output_token.append(tpot)
        per_request.append(row)
    first = min(first_token_times) if first_token_times else 0.0
    for row in per_request:
        if "first_token_ts" in row:
            row["first_token_from_batch_start_seconds"] = row["first_token_ts"] - first
    return {
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached,
        "prefix_cache_hit_fraction": cached / prompt_tokens if prompt_tokens else 0.0,
        "first_token_latency_seconds": _percentiles(first_token_latency),
        "mean_tpot_seconds": _percentiles(time_per_output_token),
        "per_request": per_request,
    }


def _round_sequences(rounds: int) -> list[tuple[str, ...]]:
    if rounds <= 0 or rounds % len(DEFAULT_SEQUENCES) != 0:
        raise ValueError("rounds must be a positive multiple of four")
    if rounds == 4:
        return list(DEFAULT_SEQUENCES)
    blocks = rounds // 4
    sequences: list[tuple[str, ...]] = []
    for block in range(blocks):
        block_rows = list(DEFAULT_SEQUENCES)
        if block % 2:
            block_rows.reverse()
        sequences.extend(block_rows)
    return sequences


def _summarize(round_rows: list[dict], hot_arm: str) -> dict:
    import numpy as np

    aa = []
    ratios: dict[str, list[float]] = {"Aopt": [], hot_arm: []}
    for round_row in round_rows:
        speeds = {row["arm"]: row["output_tokens_per_second"] for row in round_row["arms"]}
        baseline = math.sqrt(speeds["A1"] * speeds["A2"])
        aa.append(speeds["A2"] / speeds["A1"])
        for arm in ratios:
            ratios[arm].append(speeds[arm] / baseline)

    def stats(values: list[float]) -> dict:
        array = np.asarray(values, dtype=np.float64)
        return {
            "values": values,
            "median": float(np.median(array)),
            "q1": float(np.percentile(array, 25)),
            "q3": float(np.percentile(array, 75)),
            "iqr_width": float(np.percentile(array, 75) - np.percentile(array, 25)),
        }

    return {
        "aa_A2_over_A1": stats(aa),
        "arm_over_geomean_A1_A2": {arm: stats(values) for arm, values in ratios.items()},
    }


class _Telemetry:
    def __init__(self, output: Path | None, interval_ms: int) -> None:
        self.output = output
        self.interval_ms = interval_ms
        self.process: subprocess.Popen | None = None
        self.handle = None

    def __enter__(self):
        if self.output is None:
            return self
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.output.open("w")
        fields = (
            "timestamp,index,temperature.gpu,clocks.sm,clocks.mem,power.draw,"
            "utilization.gpu,memory.used,clocks_throttle_reasons.active"
        )
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                f"--query-gpu={fields}",
                "--format=csv",
                f"--loop-ms={self.interval_ms}",
            ],
            stdout=self.handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.handle is not None:
            self.handle.close()


def _audit_telemetry(output: Path | None, result: dict, visible_devices: str | None) -> dict:
    """Fail closed on target throttling or concurrent activity on unused GPUs."""
    if output is None or not output.exists():
        return {"passed": False, "reason": "telemetry output is missing"}
    if visible_devices:
        target_indices = {int(value) for value in visible_devices.split(",")}
    else:
        target_indices = set(range(len(result["rounds"][0]["arms"])))
    intervals = [
        (float(arm["measured_start_unix_seconds"]), float(arm["measured_end_unix_seconds"]))
        for round_row in result["rounds"]
        for arm in round_row["arms"]
    ]
    target_samples = {index: 0 for index in target_indices}
    target_power_cap_samples = 0
    target_severe_throttle_samples = 0
    target_max_temperature = {index: 0.0 for index in target_indices}
    neighbor_activity: dict[int, dict[str, float]] = {}
    with output.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {str(key).strip(): str(value).strip() for key, value in raw.items()}
            timestamp = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if not any(start <= timestamp <= end for start, end in intervals):
                continue
            index = int(row["index"])
            utilization = float(row["utilization.gpu [%]"].split()[0])
            memory_mib = float(row["memory.used [MiB]"].split()[0])
            temperature = float(row["temperature.gpu"])
            reason = int(row["clocks_event_reasons.active"], 16)
            if index in target_indices:
                target_samples[index] += 1
                target_max_temperature[index] = max(target_max_temperature[index], temperature)
                # Power-cap limiting (bit 0x4) is normal at steady load and is
                # retained as telemetry, not treated as an invalid run.  HW
                # slowdown, thermal slowdown, and power-brake events are fatal.
                target_power_cap_samples += int(bool(reason & 0x4))
                target_severe_throttle_samples += int(bool(reason & 0xE8))
            else:
                current = neighbor_activity.setdefault(
                    index, {"max_utilization_pct": 0.0, "max_memory_used_mib": 0.0}
                )
                current["max_utilization_pct"] = max(
                    current["max_utilization_pct"], utilization
                )
                current["max_memory_used_mib"] = max(
                    current["max_memory_used_mib"], memory_mib
                )
    active_neighbors = {
        index: values
        for index, values in neighbor_activity.items()
        if values["max_utilization_pct"] >= 10.0
        or values["max_memory_used_mib"] >= 256.0
    }
    passed = (
        all(count > 0 for count in target_samples.values())
        and target_severe_throttle_samples == 0
        and max(target_max_temperature.values(), default=0.0) < 85.0
        and not active_neighbors
    )
    return {
        "passed": passed,
        "file": str(output.resolve()),
        "file_sha256": _file_sha256(output),
        "target_samples": target_samples,
        "target_power_cap_samples": target_power_cap_samples,
        "target_severe_throttle_samples": target_severe_throttle_samples,
        "target_max_temperature_c": target_max_temperature,
        "active_neighbors": active_neighbors,
    }


def main(argv: Sequence[str] | None = None) -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--arm", action="append", type=_parse_arm, required=True)
    parser.add_argument(
        "--staging-map",
        type=Path,
        help="install this distinct map before every arm to equalize map transitions",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--telemetry-output", type=Path)
    parser.add_argument("--telemetry-interval-ms", type=int, default=200)
    parser.add_argument(
        "--route-audit-only",
        action="store_true",
        help="run one untimed A continuation and compare returned router IDs, then exit",
    )
    parser.add_argument("--expected-route-trace", type=Path)
    parser.add_argument("--actual-route-output", type=Path)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--window-start", type=int, default=256)
    parser.add_argument("--window-end", type=int, default=320)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--dynamic-refills",
        action="store_true",
        help="drive LLMEngine.step and admit each refill only after slot completion",
    )
    parser.add_argument(
        "--discard-rounds",
        type=int,
        default=0,
        help="full four-arm rounds to execute and retain as warmup-only data",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--rpc-timeout-seconds", type=float, default=300.0)
    args = parser.parse_args(argv)

    vllm_version = require_vllm_version()
    arm_paths = dict(args.arm)
    common_arms = {"A1", "Aopt", "A2"}
    hot_arms = set(arm_paths) - common_arms
    if not common_arms.issubset(arm_paths) or len(hot_arms) != 1 or len(arm_paths) != 4:
        raise ValueError(
            "arms must contain A1, Aopt, A2, and exactly one adversarial arm"
        )
    hot_arm = hot_arms.pop()
    if len(args.arm) != len(arm_paths):
        raise ValueError("arm names must be unique")
    if args.telemetry_interval_ms <= 0:
        raise ValueError("telemetry-interval-ms must be positive")
    if args.route_audit_only != (args.expected_route_trace is not None):
        raise ValueError("--route-audit-only and --expected-route-trace must be used together")
    if args.actual_route_output is not None and not args.route_audit_only:
        raise ValueError("--actual-route-output requires --route-audit-only")
    if args.dynamic_refills and os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError(
            "strict dynamic refill replay requires VLLM_ENABLE_V1_MULTIPROCESSING=0 "
            "so the controller can add refills before the next engine-core step"
        )

    if not args.route_audit_only and args.staging_map is None:
        raise ValueError("formal performance replay requires a distinct --staging-map")
    if args.staging_map is not None:
        import numpy as np

        staging = np.load(args.staging_map, allow_pickle=False)
        staging_hash = hashlib.sha256(np.ascontiguousarray(staging).tobytes()).hexdigest()
        for arm, path in arm_paths.items():
            mapping = np.load(path, allow_pickle=False)
            mapping_hash = hashlib.sha256(np.ascontiguousarray(mapping).tobytes()).hexdigest()
            if mapping_hash == staging_hash:
                raise ValueError(f"staging map is byte-equivalent to target arm {arm}")
        target_hashes = {
            arm: hashlib.sha256(
                np.ascontiguousarray(np.load(path, allow_pickle=False)).tobytes()
            ).hexdigest()
            for arm, path in arm_paths.items()
        }
        if target_hashes["A1"] != target_hashes["A2"]:
            raise ValueError("A1 and A2 must be byte-equivalent A/A controls")
        comparison_hashes = {target_hashes["A1"], target_hashes["Aopt"], target_hashes[hot_arm]}
        if len(comparison_hashes) != 3:
            raise ValueError("A, Aopt, and the adversarial arm must be distinct maps")
    rows = _load_jsonl(args.workload)
    plan = build_decode_window_plan(
        rows,
        window_start=args.window_start,
        window_end=args.window_end,
        concurrency=args.concurrency,
        max_model_len=args.max_model_len,
    )
    if plan["refill_requests"] and not args.dynamic_refills:
        raise RuntimeError(
            "this offline LLM.generate harness cannot preserve delayed refill admission; "
            f"choose a no-refill window or pass --dynamic-refills ({plan['refill_requests']} "
            "refills found)"
        )
    prompts = [{"prompt_token_ids": row["prompt_token_ids"]} for row in plan["requests"]]
    measured_sampling = _sampling(plan)
    if args.dynamic_refills and not args.route_audit_only:
        for params in measured_sampling:
            params.output_kind = RequestOutputKind.FINAL_ONLY
    warmup_sampling = _sampling(plan, output_limit=1)
    expected_tokens = [row["forced_token_ids"] for row in plan["requests"]]
    model_config = json.loads((args.model / "config.json").read_text())
    vocab_size = int(model_config["vocab_size"])
    expected_layers = int(model_config["num_hidden_layers"])
    expected_experts = int(model_config["num_experts"])
    max_token = max(max(tokens) for tokens in expected_tokens)
    if max_token >= vocab_size:
        raise ValueError(f"forced token {max_token} exceeds vocab size {vocab_size}")

    if args.discard_rounds < 0 or args.discard_rounds % 4:
        raise ValueError("discard-rounds must be a non-negative multiple of four")
    sequences = [
        tuple(hot_arm if arm == "HOT16" else arm for arm in sequence)
        for sequence in _round_sequences(args.discard_rounds + args.rounds)
    ]
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "conclusions_allowed": False,
        "model": str(args.model.resolve()),
        "workload": str(args.workload.resolve()),
        "workload_sha256": _file_sha256(args.workload),
        "schedule_sha256": _schedule_sha256(plan),
        "plan": {key: value for key, value in plan.items() if key != "requests"},
        "planned_prompt_indices": [row["prompt_index"] for row in plan["requests"]],
        "planned_relative_admission_steps": [
            row["relative_admission_step"] for row in plan["requests"]
        ],
        "environment": {
            "vllm": vllm_version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "vllm_enable_v1_multiprocessing": os.environ.get(
                "VLLM_ENABLE_V1_MULTIPROCESSING"
            ),
        },
        "discard_round_count": args.discard_rounds,
        "measured_round_count": args.rounds,
        "route_audit_only": args.route_audit_only,
        "dynamic_refills": bool(args.dynamic_refills),
        "staging_map": str(args.staging_map.resolve()) if args.staging_map else None,
        "adversarial_arm": hot_arm,
        "telemetry_interval_ms": args.telemetry_interval_ms,
        "round_sequences": sequences,
        "discard_rounds": [],
        "rounds": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[preflight] plan_requests={len(plan['requests'])} "
        f"output_tokens={plan['total_output_tokens']} "
        f"discard_rounds={args.discard_rounds} measured_rounds={args.rounds}",
        flush=True,
    )

    with _Telemetry(args.telemetry_output, args.telemetry_interval_ms):
        print("[engine] constructing vLLM engine", flush=True)
        load_start = time.perf_counter()
        llm = build_engine(
            args.model,
            world_size=args.world_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_return_routed_experts=args.route_audit_only,
            max_num_seqs=args.concurrency,
            max_num_batched_tokens=8192,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            disable_custom_all_reduce=True,
            disable_log_stats=False,
            async_scheduling=False if args.dynamic_refills else None,
        )
        result["engine_load_seconds"] = time.perf_counter() - load_start
        engine_client = type(llm.llm_engine.engine_core).__name__
        result["environment"]["engine_core_client"] = engine_client
        if args.dynamic_refills and engine_client != "InprocClient":
            raise RuntimeError(
                f"strict dynamic refill replay requires InprocClient, got {engine_client}"
            )

        # Prime and audit the exact restored prefixes once under identity A.
        install_static_map(
            llm,
            arm_paths["A1"],
            expected_world_size=args.world_size,
            rpc_timeout_seconds=args.rpc_timeout_seconds,
        )
        prime_start = time.perf_counter()
        llm.generate(prompts, warmup_sampling, use_tqdm=False)
        result["prefix_prime_seconds"] = time.perf_counter() - prime_start
        cache_probe = llm.generate(prompts, warmup_sampling, use_tqdm=False)
        cache_probe_metrics = _request_metrics(cache_probe, plan["requests"])
        result["cache_probe"] = {
            key: value for key, value in cache_probe_metrics.items() if key != "per_request"
        }
        if cache_probe_metrics["prefix_cache_hit_fraction"] < 0.95:
            raise RuntimeError("prefix-cache prime covered less than 95% of restored prompt tokens")

        if args.route_audit_only:
            import numpy as np

            dynamic_step_audit = []
            audit_outputs = (
                run_dynamic_cbatch(
                    llm,
                    prompts,
                    measured_sampling,
                    plan["requests"],
                    concurrency=args.concurrency,
                    request_id_prefix="route-audit",
                    strict_step_check=True,
                    step_audit=dynamic_step_audit,
                )
                if args.dynamic_refills
                else llm.generate(prompts, measured_sampling, use_tqdm=False)
            )
            actual_tokens = _token_lists(audit_outputs)
            if actual_tokens != expected_tokens:
                raise RuntimeError("forced continuation mismatch during route audit")
            expected_route = np.load(args.expected_route_trace, mmap_mode="r")
            route_report = audit_routed_expert_arrays(
                [output.outputs[0].routed_experts for output in audit_outputs],
                plan["requests"],
                expected_route,
                window_start=args.window_start,
                window_end=args.window_end,
            )
            result["route_audit"] = route_report
            if args.dynamic_refills:
                result["dynamic_step_audit"] = dynamic_step_audit
                result["schedule_gate"] = summarize_schedule_audit(dynamic_step_audit)
            result["forced_output_token_sha256"] = _hash_token_lists(actual_tokens)
            if args.actual_route_output is not None:
                actual_routes = reassemble_routed_expert_arrays(
                    [output.outputs[0].routed_experts for output in audit_outputs],
                    plan["requests"],
                    expected_route,
                    window_start=args.window_start,
                    window_end=args.window_end,
                )
                args.actual_route_output.parent.mkdir(parents=True, exist_ok=True)
                np.save(args.actual_route_output, actual_routes)
                result["actual_route_output"] = str(args.actual_route_output.resolve())
            result["status"] = "complete" if route_report["matches"] else "failed"
            result["conclusions_allowed"] = bool(route_report["matches"])
            args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            if not route_report["matches"]:
                raise RuntimeError(
                    f"router trace mismatch: {route_report['mismatch_count']} expert IDs differ"
                )
            print(json.dumps(route_report, indent=2, sort_keys=True))
            print(f"wrote {args.output}")
            return

        baseline_weight_hash = None
        baseline_natural_hash = None
        baseline_cache_vector = None
        baseline_schedule_hash = None
        for execution_round, sequence in enumerate(sequences):
            is_discard = execution_round < args.discard_rounds
            round_index = (
                execution_round
                if is_discard
                else execution_round - args.discard_rounds
            )
            round_row = {
                "round": round_index,
                "execution_round": execution_round,
                "discarded": is_discard,
                "sequence": sequence,
                "arms": [],
            }
            result["active_round"] = round_row
            for position, arm in enumerate(sequence):
                arm_start_unix_seconds = time.time()
                staging_install_seconds = None
                staging_reports = None
                if args.staging_map is not None:
                    staging_start = time.perf_counter()
                    staging_reports = install_static_map(
                        llm,
                        args.staging_map,
                        require_changed=True,
                        expected_world_size=args.world_size,
                        rpc_timeout_seconds=args.rpc_timeout_seconds,
                    )
                    staging_install_seconds = time.perf_counter() - staging_start
                install_start = time.perf_counter()
                install_reports = install_static_map(
                    llm,
                    arm_paths[arm],
                    require_changed=True,
                    expected_world_size=args.world_size,
                    rpc_timeout_seconds=args.rpc_timeout_seconds,
                )
                install_seconds = time.perf_counter() - install_start
                weight_report = fingerprint_static_expert_weights(
                    llm,
                    rpc_timeout_seconds=args.rpc_timeout_seconds,
                    expected_world_size=args.world_size,
                    expected_layers=expected_layers,
                    expected_experts=expected_experts,
                )
                weight_hash = weight_report["logical_weight_sample_sha256"]
                if baseline_weight_hash is None:
                    baseline_weight_hash = weight_hash
                elif weight_hash != baseline_weight_hash:
                    raise RuntimeError(f"logical expert weight fingerprint changed in {arm}")

                natural = llm.generate(
                    prompts[:2],
                    SamplingParams(
                        temperature=0,
                        max_tokens=2,
                        ignore_eos=True,
                        detokenize=False,
                    ),
                    use_tqdm=False,
                )
                natural_hash = _hash_token_lists(_token_lists(natural))
                if baseline_natural_hash is None:
                    baseline_natural_hash = natural_hash
                elif natural_hash != baseline_natural_hash:
                    raise RuntimeError(f"natural greedy canary diverged in arm {arm}")

                llm.generate(prompts, warmup_sampling, use_tqdm=False)
                gc.collect()
                measured_start_utc = datetime.now(timezone.utc).isoformat()
                measured_start_unix_seconds = time.time()
                measured_start = time.perf_counter()
                dynamic_prefix = f"round-{execution_round}-position-{position}-{arm}"
                dynamic_step_audit = []
                gc_was_enabled = gc.isenabled()
                gc.disable()
                try:
                    outputs = (
                        run_dynamic_cbatch(
                            llm,
                            prompts,
                            measured_sampling,
                            plan["requests"],
                            concurrency=args.concurrency,
                            request_id_prefix=dynamic_prefix,
                            strict_schedule_check=True,
                            step_audit=dynamic_step_audit,
                        )
                        if args.dynamic_refills
                        else llm.generate(prompts, measured_sampling, use_tqdm=False)
                    )
                finally:
                    if gc_was_enabled:
                        gc.enable()
                measured_seconds = time.perf_counter() - measured_start
                measured_end_unix_seconds = time.time()
                measured_end_utc = datetime.now(timezone.utc).isoformat()
                actual_tokens = _token_lists(outputs)
                if actual_tokens != expected_tokens:
                    raise RuntimeError(f"forced continuation mismatch in arm {arm}")
                metrics = _request_metrics(outputs, plan["requests"])
                cache_vector = [
                    int(row["num_cached_tokens"]) for row in metrics["per_request"]
                ]
                if baseline_cache_vector is None:
                    baseline_cache_vector = cache_vector
                elif cache_vector != baseline_cache_vector:
                    raise RuntimeError(f"per-request prefix-cache vector changed in {arm}")
                for field in ("prompt_tokens", "cached_prompt_tokens"):
                    if metrics[field] != result["cache_probe"][field]:
                        raise RuntimeError(
                            f"prefix-cache {field} changed in {arm}: "
                            f"{metrics[field]} != {result['cache_probe'][field]}"
                        )
                arm_row = {
                    "arm": arm,
                    "position": position,
                    "map_path": str(arm_paths[arm].resolve()),
                    "map_array_sha256": install_reports[0]["array_sha256"],
                    "map_changed": install_reports[0]["map_changed"],
                    "install_reports": install_reports,
                    "staging_install_seconds": staging_install_seconds,
                    "staging_install_reports": staging_reports,
                    "logical_weight_sample_sha256": weight_hash,
                    "logical_experts_fingerprinted": weight_report[
                        "logical_experts_fingerprinted"
                    ],
                    "natural_canary_token_sha256": natural_hash,
                    "forced_output_token_sha256": _hash_token_lists(actual_tokens),
                    "install_seconds": install_seconds,
                    "arm_start_unix_seconds": arm_start_unix_seconds,
                    "measured_start_utc": measured_start_utc,
                    "measured_start_unix_seconds": measured_start_unix_seconds,
                    "measured_end_utc": measured_end_utc,
                    "measured_end_unix_seconds": measured_end_unix_seconds,
                    "measured_seconds": measured_seconds,
                    "output_tokens_per_second": (plan["total_output_tokens"] / measured_seconds),
                    "request_metrics": metrics,
                }
                if args.dynamic_refills:
                    schedule_report = summarize_schedule_audit(dynamic_step_audit)
                    if baseline_schedule_hash is None:
                        baseline_schedule_hash = schedule_report["event_sha256"]
                    elif schedule_report["event_sha256"] != baseline_schedule_hash:
                        raise RuntimeError(f"dynamic schedule signature changed in {arm}")
                    arm_row["dynamic_schedule"] = schedule_report
                    arm_row["dynamic_step_audit"] = dynamic_step_audit
                round_row["arms"].append(arm_row)
                args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
                print(
                    f"[{'discard' if is_discard else 'round'}={round_index} "
                    f"pos={position} {arm}] "
                    f"install={install_seconds:.3f}s generation={measured_seconds:.3f}s "
                    f"tok/s={arm_row['output_tokens_per_second']:.2f} "
                    f"cache={metrics['prefix_cache_hit_fraction']:.4f}",
                    flush=True,
                )
            result.pop("active_round")
            target = "discard_rounds" if is_discard else "rounds"
            result[target].append(round_row)
            if result["rounds"]:
                result["summary"] = _summarize(result["rounds"], hot_arm)
            args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    result["schedule_gate"] = {
        "passed": not args.dynamic_refills or baseline_schedule_hash is not None,
        "event_sha256": baseline_schedule_hash,
        "schedule_sha256": result["schedule_sha256"],
    }
    result["cache_gate"] = {
        "passed": baseline_cache_vector is not None,
        "per_request_vector_sha256": hashlib.sha256(
            json.dumps(baseline_cache_vector, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    result["telemetry_gate"] = _audit_telemetry(
        args.telemetry_output,
        result,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    aa = result["summary"]["aa_A2_over_A1"]
    aa_bias = abs(float(aa["median"]) - 1.0)
    aa_iqr = float(aa["iqr_width"])
    performance_pass = (
        aa_bias <= 0.01
        and aa_iqr <= 0.02
        and result["schedule_gate"]["passed"]
        and result["cache_gate"]["passed"]
        and result["telemetry_gate"]["passed"]
    )
    result["performance_gate"] = {
        "passed": performance_pass,
        "aa_median_bias_limit": 0.01,
        "aa_iqr_width_limit": 0.02,
        "observed_aa_median_bias": aa_bias,
        "observed_aa_iqr_width": aa_iqr,
    }
    result["status"] = "complete"
    result["conclusions_allowed"] = performance_pass
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
