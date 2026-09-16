"""Pure-control helpers for the eight-rank external-launcher DBO replay.

The runtime has two levels of replication that must not be confused:

* DP=2 partitions the chronological c-batch into two distinct request shards;
* TP=4 runs the same shard on four ranks and therefore produces four copies of
  the same scheduler/output report.

This module is intentionally free of torch, CUDA, vLLM, and DeepEP imports.  It
defines the partition, cross-rank consensus, rank-max timing, and rank-0-only
artifact contract so those semantics can be tested before renting an A100 box.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moeving.vllm_ext.dbo.plan import (
    DboExperimentPlan,
    ExternalLauncherSpec,
)
from moeving.vllm_ext.mapping_controller import (
    aggregate_expert_fingerprint_reports,
    collect_static_expert_weight_fingerprints,
    commit_prepared_static_map,
    prepare_static_map,
    validate_static_map_phase_reports,
)


@dataclass(frozen=True)
class DpRequestShard:
    """One deterministic slot-preserving DP shard of a decode-window plan."""

    data_parallel_rank: int
    data_parallel_size: int
    global_concurrency: int
    local_concurrency: int
    requests: tuple[dict[str, Any], ...]
    output_tokens: int
    schedule_sha256: str


def _output_token_count(row: Mapping[str, Any]) -> int:
    if "forced_token_ids" in row:
        tokens = row["forced_token_ids"]
        if not isinstance(tokens, Sequence) or isinstance(tokens, (str, bytes)):
            raise ValueError("forced_token_ids must be a sequence")
        return len(tokens)
    if "output_tokens" in row:
        count = int(row["output_tokens"])
        if count < 0:
            raise ValueError("output_tokens must be non-negative")
        return count
    raise ValueError("request is missing forced_token_ids or output_tokens")


def _shard_schedule_sha256(requests: Sequence[Mapping[str, Any]]) -> str:
    canonical = [
        {
            "prompt_index": int(row["prompt_index"]),
            "global_slot": int(row["global_slot"]),
            "local_slot": int(row["slot"]),
            "relative_admission_step": int(row["relative_admission_step"]),
            "output_tokens": _output_token_count(row),
        }
        for row in requests
    ]
    payload = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def partition_requests_for_dp(
    requests: Sequence[Mapping[str, Any]],
    *,
    data_parallel_rank: int,
    data_parallel_size: int,
    global_concurrency: int,
) -> DpRequestShard:
    """Assign each global c-batch slot, including all refills, to one DP rank.

    Ownership is ``global_slot % DP``.  A refill therefore stays on the same
    DP engine as the request that previously occupied the slot.  The exposed
    ``slot`` is rewritten to a dense local slot while ``global_slot`` retains
    the auditable source address.
    """

    if data_parallel_size <= 0:
        raise ValueError("data_parallel_size must be positive")
    if not 0 <= data_parallel_rank < data_parallel_size:
        raise ValueError(
            f"data_parallel_rank must lie in [0,{data_parallel_size}), got {data_parallel_rank}"
        )
    if global_concurrency <= 0:
        raise ValueError("global_concurrency must be positive")
    if global_concurrency % data_parallel_size:
        raise ValueError("global_concurrency must be divisible by data_parallel_size")

    selected: list[dict[str, Any]] = []
    for source in requests:
        if "slot" not in source:
            raise ValueError("request is missing slot")
        global_slot = int(source["slot"])
        if not 0 <= global_slot < global_concurrency:
            raise ValueError(f"request slot {global_slot} is outside [0,{global_concurrency})")
        # Validate required schedule fields even for the other DP shard so a
        # malformed global plan cannot hide behind partitioning.
        for field in ("prompt_index", "relative_admission_step"):
            if field not in source:
                raise ValueError(f"request is missing {field}")
        _output_token_count(source)
        if global_slot % data_parallel_size != data_parallel_rank:
            continue
        local = dict(source)
        local["global_slot"] = global_slot
        local["slot"] = global_slot // data_parallel_size
        selected.append(local)

    output_tokens = sum(_output_token_count(row) for row in selected)
    return DpRequestShard(
        data_parallel_rank=data_parallel_rank,
        data_parallel_size=data_parallel_size,
        global_concurrency=global_concurrency,
        local_concurrency=global_concurrency // data_parallel_size,
        requests=tuple(selected),
        output_tokens=output_tokens,
        schedule_sha256=_shard_schedule_sha256(selected),
    )


_COMMON_REPORT_FIELDS = (
    "schema_version",
    "arm",
    "enable_dbo",
    "config_sha256",
    "workload_sha256",
    "map_sha256",
    "map_install_array_sha256",
    "map_install_logical_to_physical_sha256",
    "map_install_replica_count_sha256",
    "map_install_map_changed",
    "logical_weight_sample_sha256",
    "logical_experts_fingerprinted",
    "natural_greedy_canary_sha256",
    "token_conservation",
)
_DP_REPORT_FIELDS = (
    "local_schedule_sha256",
    "forced_output_sha256",
    "local_output_tokens",
)


def _require_consensus(
    reports: Sequence[Mapping[str, Any]], fields: Sequence[str], context: str
) -> None:
    for field in fields:
        missing = [row.get("global_rank", "?") for row in reports if field not in row]
        if missing:
            raise RuntimeError(f"{context} ranks {missing} are missing {field}")
        values = {json.dumps(row[field], sort_keys=True) for row in reports}
        if len(values) != 1:
            raise RuntimeError(f"{context} reports disagree on {field}: {sorted(values)}")


def _percentile_summary(values: Sequence[float]) -> dict[str, float] | None:
    """Return NumPy-compatible linear p50/p95/p99 without adding a dependency."""

    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if any(not math.isfinite(value) for value in ordered):
        raise RuntimeError("request latency samples must all be finite")

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
    }


def _validate_dp_request_metrics(
    value: Any, *, data_parallel_rank: int
) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise RuntimeError(
            f"DP rank {data_parallel_rank} TP0 request_metrics must be a mapping"
        )
    per_request = value.get("per_request")
    if not isinstance(per_request, list) or not per_request:
        raise RuntimeError(
            f"DP rank {data_parallel_rank} TP0 request_metrics.per_request "
            "must be a non-empty list"
        )
    normalized = []
    for index, source in enumerate(per_request):
        if not isinstance(source, Mapping):
            raise RuntimeError(
                f"DP rank {data_parallel_rank} request metric {index} is not a mapping"
            )
        row = dict(source)
        ttft = row.get("first_token_latency_seconds")
        ttft_value = float(ttft) if ttft is not None else math.nan
        if not math.isfinite(ttft_value) or ttft_value < 0:
            raise RuntimeError(
                f"DP rank {data_parallel_rank} request metric {index} TTFT must be finite"
            )
        if "mean_tpot_seconds" in row:
            tpot_value = float(row["mean_tpot_seconds"])
            if not math.isfinite(tpot_value) or tpot_value < 0:
                raise RuntimeError(
                    f"DP rank {data_parallel_rank} request metric {index} "
                    "TPOT must be finite"
                )
        row["data_parallel_rank"] = data_parallel_rank
        normalized.append(row)
    return normalized


def aggregate_rank_reports(
    reports: Sequence[Mapping[str, Any]], launcher: ExternalLauncherSpec
) -> dict[str, Any]:
    """Validate all eight reports and compute the global rank-max result.

    Output tokens are counted once per DP shard (TP rank 0 is canonical), while
    elapsed time is the maximum across every participating GPU rank.
    """

    if len(reports) != launcher.world_size:
        raise RuntimeError(
            f"expected exactly {launcher.world_size} rank reports, got {len(reports)}"
        )
    ranks = [int(row.get("global_rank", -1)) for row in reports]
    if len(set(ranks)) != len(ranks):
        raise RuntimeError(f"rank reports contain duplicate global ranks: {ranks}")
    if sorted(ranks) != list(range(launcher.world_size)):
        raise RuntimeError(
            f"rank reports cover {sorted(ranks)}, expected {list(range(launcher.world_size))}"
        )
    ordered = sorted((dict(row) for row in reports), key=lambda row: row["global_rank"])

    failed = [row["global_rank"] for row in ordered if row.get("status") != "complete"]
    if failed:
        raise RuntimeError(f"global report contains failed ranks: {failed}")
    _require_consensus(ordered, _COMMON_REPORT_FIELDS, "global ranks")

    for expected, row in zip(launcher.rank_layout, ordered, strict=True):
        coordinates = (
            int(row.get("global_rank", -1)),
            int(row.get("local_rank", -1)),
            int(row.get("data_parallel_rank", -1)),
            int(row.get("tensor_parallel_rank", -1)),
        )
        expected_coordinates = (
            expected.global_rank,
            expected.local_rank,
            expected.data_parallel_rank,
            expected.tensor_parallel_rank,
        )
        if coordinates != expected_coordinates:
            raise RuntimeError(
                f"rank {expected.global_rank} coordinates {coordinates} do not match "
                f"the launcher layout {expected_coordinates}"
            )
        seconds = float(row.get("local_measured_seconds", 0.0))
        tokens = int(row.get("local_output_tokens", -1))
        if not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError(
                f"rank {expected.global_rank} local_measured_seconds must be finite and positive"
            )
        if tokens < 0:
            raise RuntimeError(
                f"rank {expected.global_rank} local_output_tokens must be non-negative"
            )

    dp_groups = []
    global_request_rows: list[dict[str, Any]] = []
    global_output_tokens = 0
    for dp_rank in range(launcher.data_parallel_size):
        group = [row for row in ordered if row["data_parallel_rank"] == dp_rank]
        if len(group) != launcher.tensor_parallel_size:
            raise RuntimeError(
                f"DP rank {dp_rank} has {len(group)} reports, "
                f"expected {launcher.tensor_parallel_size}"
            )
        _require_consensus(group, _DP_REPORT_FIELDS, f"DP rank {dp_rank}")
        canonical = next(row for row in group if int(row["tensor_parallel_rank"]) == 0)
        request_rows = _validate_dp_request_metrics(
            canonical.get("request_metrics"), data_parallel_rank=dp_rank
        )
        noncanonical_with_metrics = [
            int(row["global_rank"])
            for row in group
            if int(row["tensor_parallel_rank"]) != 0
            and row.get("request_metrics") is not None
        ]
        if noncanonical_with_metrics:
            raise RuntimeError(
                f"DP rank {dp_rank} non-TP0 ranks unexpectedly retained request_metrics: "
                f"{noncanonical_with_metrics}"
            )
        global_request_rows.extend(request_rows)
        local_output_tokens = int(canonical["local_output_tokens"])
        global_output_tokens += local_output_tokens
        dp_groups.append(
            {
                "data_parallel_rank": dp_rank,
                "global_ranks": [int(row["global_rank"]) for row in group],
                "local_output_tokens": local_output_tokens,
                "rank_max_measured_seconds": max(
                    float(row["local_measured_seconds"]) for row in group
                ),
                "local_schedule_sha256": canonical["local_schedule_sha256"],
                "forced_output_sha256": canonical["forced_output_sha256"],
                "request_count": len(request_rows),
            }
        )

    rank_max_seconds = max(float(row["local_measured_seconds"]) for row in ordered)
    token_conservation = dict(ordered[0]["token_conservation"])
    planned_global_output_tokens = int(token_conservation["global_output_tokens"])
    if global_output_tokens != planned_global_output_tokens:
        raise RuntimeError(
            "measured DP token total does not match the global replay plan: "
            f"{global_output_tokens} != {planned_global_output_tokens}"
        )
    first_token_latencies = [
        float(row["first_token_latency_seconds"]) for row in global_request_rows
    ]
    mean_tpots = [
        float(row["mean_tpot_seconds"])
        for row in global_request_rows
        if "mean_tpot_seconds" in row
    ]
    global_request_metrics = {
        "authority": "tensor_parallel_rank_0_per_data_parallel_shard",
        "request_count": len(global_request_rows),
        "first_token_latency_seconds": _percentile_summary(first_token_latencies),
        "mean_tpot_seconds": _percentile_summary(mean_tpots),
        "per_request": global_request_rows,
    }
    return {
        "schema_version": 1,
        "consensus_passed": True,
        "arm": ordered[0]["arm"],
        "enable_dbo": bool(ordered[0]["enable_dbo"]),
        "config_sha256": ordered[0]["config_sha256"],
        "workload_sha256": ordered[0]["workload_sha256"],
        "map_sha256": ordered[0]["map_sha256"],
        "map_install_array_sha256": ordered[0]["map_install_array_sha256"],
        "map_install_logical_to_physical_sha256": ordered[0][
            "map_install_logical_to_physical_sha256"
        ],
        "map_install_replica_count_sha256": ordered[0]["map_install_replica_count_sha256"],
        "map_install_map_changed": bool(ordered[0]["map_install_map_changed"]),
        "logical_weight_sample_sha256": ordered[0]["logical_weight_sample_sha256"],
        "logical_experts_fingerprinted": int(ordered[0]["logical_experts_fingerprinted"]),
        "natural_greedy_canary_sha256": ordered[0]["natural_greedy_canary_sha256"],
        "rank_max_measured_seconds": rank_max_seconds,
        "global_output_tokens": global_output_tokens,
        "token_conservation": token_conservation,
        "global_output_tokens_per_second": (
            global_output_tokens / rank_max_seconds if rank_max_seconds else 0.0
        ),
        "global_request_metrics": global_request_metrics,
        "dp_groups": dp_groups,
        "rank_reports": ordered,
    }


AllGatherObject = Callable[[list[dict[str, Any] | None], dict[str, Any]], None]


def gather_all_rank_objects(
    *,
    local_object: Mapping[str, Any],
    world_size: int,
    all_gather_object: AllGatherObject,
    rank_field: str,
    context: str,
) -> list[dict[str, Any]]:
    """Gather one object per global process and validate exact rank coverage."""

    if world_size <= 0:
        raise ValueError("world_size must be positive")
    gathered: list[dict[str, Any] | None] = [None] * world_size
    all_gather_object(gathered, dict(local_object))
    if any(row is None for row in gathered):
        missing = [index for index, row in enumerate(gathered) if row is None]
        raise RuntimeError(f"{context} all_gather did not populate slots {missing}")
    complete = [dict(row) for row in gathered if row is not None]
    missing_field = [index for index, row in enumerate(complete) if rank_field not in row]
    if missing_field:
        raise RuntimeError(f"{context} gathered slots {missing_field} are missing {rank_field}")
    ranks = [int(row[rank_field]) for row in complete]
    if len(set(ranks)) != len(ranks):
        raise RuntimeError(f"duplicate {context} ranks: {ranks}")
    expected = list(range(world_size))
    if sorted(ranks) != expected:
        raise RuntimeError(f"{context} ranks cover {sorted(ranks)}, expected {expected}")
    return sorted(complete, key=lambda row: int(row[rank_field]))


def _run_local_stage_with_global_consensus(
    *,
    operation: Callable[[], Mapping[str, Any]],
    global_rank: int,
    world_size: int,
    all_gather_object: AllGatherObject,
    context: str,
) -> list[dict[str, Any]]:
    """Turn a rank-local exception into one globally agreed stage failure.

    Every rank enters the CPU all-gather even when its local worker RPC fails.
    This prevents successful peers from moving on to a later barrier or EP
    collective while the failing process has already unwound.
    """

    try:
        report = dict(operation())
        envelope: dict[str, Any] = {
            "rank": global_rank,
            "ok": True,
            "report": report,
            "error_type": None,
            "error": None,
        }
    except Exception as error:  # noqa: BLE001 - error is evidence for peer consensus
        envelope = {
            "rank": global_rank,
            "ok": False,
            "report": None,
            "error_type": type(error).__name__,
            "error": str(error),
        }

    envelopes = gather_all_rank_objects(
        local_object=envelope,
        world_size=world_size,
        all_gather_object=all_gather_object,
        rank_field="rank",
        context=f"{context} envelope",
    )
    failures = [row for row in envelopes if not bool(row.get("ok"))]
    if failures:
        failed_ranks = [int(row["rank"]) for row in failures]
        details = [
            {
                "rank": int(row["rank"]),
                "error_type": row.get("error_type"),
                "error": row.get("error"),
            }
            for row in failures
        ]
        raise RuntimeError(
            f"{context} failed on ranks {failed_ranks}: "
            f"{json.dumps(details, sort_keys=True)}"
        )

    reports = []
    for envelope_row in envelopes:
        report_value = envelope_row.get("report")
        if not isinstance(report_value, Mapping):
            raise RuntimeError(
                f"{context} rank {envelope_row['rank']} success envelope has no report"
            )
        report = dict(report_value)
        if int(report.get("rank", -1)) != int(envelope_row["rank"]):
            raise RuntimeError(
                f"{context} envelope/report rank mismatch: "
                f"{envelope_row['rank']} != {report.get('rank')}"
            )
        reports.append(report)
    return reports


def install_static_map_two_phase_external(
    llm: Any,
    map_path: Path,
    *,
    global_rank: int,
    world_size: int,
    all_gather_object: AllGatherObject,
    barrier: Callable[[], None],
    rpc_timeout_seconds: float = 300.0,
    samples_per_tensor: int = 16,
) -> dict[str, Any]:
    """Install one map through a global prepare/barrier/commit transaction.

    External-launcher ``LLM.collective_rpc`` only reaches the worker owned by
    the current process.  The CPU process group is therefore the authority for
    both global phase consensus and complete EP weight-fingerprint coverage.
    """

    map_path = Path(map_path).resolve()
    global_prepared = _run_local_stage_with_global_consensus(
        operation=lambda: prepare_static_map(
            llm,
            map_path,
            expected_ranks=(global_rank,),
            rpc_timeout_seconds=rpc_timeout_seconds,
        )[0],
        global_rank=global_rank,
        world_size=world_size,
        all_gather_object=all_gather_object,
        context="static-map prepare",
    )
    prepared = validate_static_map_phase_reports(
        global_prepared,
        phase="prepare",
        expected_world_size=world_size,
    )
    # The map file read and SHA computation happened inside the enveloped
    # prepare RPC on every rank.  Reuse the globally agreed value rather than
    # performing one more unguarded rank-local filesystem read here.
    file_sha256 = str(prepared["file_sha256"])

    # This barrier is the commit gate: no rank may move weights until every
    # prepare report has participated in, and passed, the global consensus.
    barrier()
    global_committed = _run_local_stage_with_global_consensus(
        operation=lambda: commit_prepared_static_map(
            llm,
            expected_array_sha256=prepared["array_sha256"],
            expected_file_sha256=file_sha256,
            expected_ranks=(global_rank,),
            rpc_timeout_seconds=rpc_timeout_seconds,
        )[0],
        global_rank=global_rank,
        world_size=world_size,
        all_gather_object=all_gather_object,
        context="static-map commit",
    )
    committed = validate_static_map_phase_reports(
        global_committed,
        phase="commit",
        expected_world_size=world_size,
    )
    if committed["array_sha256"] != prepared["array_sha256"]:
        raise RuntimeError("global commit differs from globally prepared map")

    global_fingerprints = _run_local_stage_with_global_consensus(
        operation=lambda: collect_static_expert_weight_fingerprints(
            llm,
            rpc_timeout_seconds=rpc_timeout_seconds,
            samples_per_tensor=samples_per_tensor,
            expected_ranks=(global_rank,),
        )[0],
        global_rank=global_rank,
        world_size=world_size,
        all_gather_object=all_gather_object,
        context="expert fingerprint",
    )
    layers, logical_experts = (int(value) for value in prepared["shape"])
    weight_fingerprint = aggregate_expert_fingerprint_reports(
        global_fingerprints,
        expected_world_size=world_size,
        expected_layers=layers,
        expected_experts=logical_experts,
    )
    return {
        "prepared": prepared,
        "committed": committed,
        "weight_fingerprint": weight_fingerprint,
        "prepare_reports": global_prepared,
        "commit_reports": global_committed,
    }


def finalize_rank0_artifact(
    *,
    local_report: Mapping[str, Any],
    launcher: ExternalLauncherSpec,
    all_gather_object: AllGatherObject,
    output: Path,
    artifact_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Gather on all ranks, enforce consensus, and atomically write on rank 0."""

    gathered = gather_all_rank_objects(
        local_object=local_report,
        world_size=launcher.world_size,
        all_gather_object=all_gather_object,
        rank_field="global_rank",
        context="final report",
    )
    summary = aggregate_rank_reports(gathered, launcher)

    global_rank = int(local_report["global_rank"])
    if global_rank != 0:
        return summary

    reserved = {"status", "conclusions_allowed", "global_summary"}
    context = dict(artifact_context or {})
    collision = reserved & set(context)
    if collision:
        raise ValueError(f"artifact_context uses reserved keys: {sorted(collision)}")
    artifact = {
        "status": "complete",
        # A successful control-plane consensus is not evidence that DBO kernels
        # actually overlapped.  Nsight and paired A/A gates remain mandatory.
        "conclusions_allowed": False,
        **context,
        "global_summary": summary,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    return summary


def build_launch_contract(
    *,
    script: Path,
    output_directory: Path,
    common_arguments: Sequence[str],
) -> dict[str, Any]:
    """Build the auditable two-process-group DBO off/on launch manifest."""

    plan = DboExperimentPlan.a100_sxm8()
    off_kwargs, on_kwargs = plan.paired_vllm_kwargs()
    launcher = plan.external_launcher()
    output_directory = Path(output_directory)
    arms = []
    for name, enabled, kwargs in (
        ("dbo_off", False, off_kwargs),
        ("dbo_on", True, on_kwargs),
    ):
        output = output_directory / f"{name}.json"
        command = [
            *launcher.torchrun_prefix,
            "--module",
            "--",
            ".".join(script.with_suffix("").parts),
            *[str(value) for value in common_arguments],
            "--dbo",
            "on" if enabled else "off",
            "--rank0-output",
            str(output),
        ]
        arms.append(
            {
                "name": name,
                "enable_dbo": enabled,
                "rank0_output": str(output),
                "command": command,
                "vllm_kwargs": kwargs,
            }
        )
    return {
        "schema_version": 1,
        "world_size": plan.world_size,
        "parallelism": {
            "dp": plan.data_parallel_size,
            "tp": plan.tensor_parallel_size,
            "ep": plan.expert_parallel_size,
        },
        "all2all_backend": plan.all2all_backend,
        "arms": arms,
        "rank0_artifact_only": True,
        "runtime_validation_required": [
            "8x A100 SXM GPUs and NVLink/NVSwitch topology",
            "vLLM 0.18.0 with DeepEP high-throughput backend importable",
            "all eight ranks complete engine construction and map installation",
            "TP-rank output and schedule consensus within both DP shards",
            "Nsight trace proves DBO communication/compute overlap",
        ],
    }


def validate_a100_sxm_topology(device_names: Sequence[str], topology_text: str) -> dict[str, Any]:
    """Fail closed unless eight A100 GPUs form a full NVLink/NVSwitch fabric."""

    if len(device_names) != 8 or any(
        "A100" not in name or "SXM" not in name.upper() for name in device_names
    ):
        raise RuntimeError(
            "the DBO validation requires A100 SXM GPUs on all eight visible devices; "
            f"got {list(device_names)}"
        )
    rows: dict[int, list[str]] = {}
    for line in topology_text.splitlines():
        cells = line.split()
        if not cells or not cells[0].startswith("GPU"):
            continue
        suffix = cells[0][3:]
        if not suffix.isdigit():
            continue
        source = int(suffix)
        if 0 <= source < 8 and len(cells) >= 9:
            rows[source] = cells[1:9]
    if sorted(rows) != list(range(8)):
        raise RuntimeError(f"nvidia-smi topology is missing GPU rows: found {sorted(rows)}")

    nvlink_edges = 0
    for source, links in rows.items():
        for target, link in enumerate(links):
            if source == target:
                if link != "X":
                    raise RuntimeError(
                        f"topology diagonal GPU{source}->GPU{target} is {link}, expected X"
                    )
                continue
            if not link.startswith("NV"):
                raise RuntimeError(f"GPU{source}->GPU{target} uses {link}, not NVLink")
            nvlink_edges += 1
    return {
        "gpu_count": 8,
        "device_names": list(device_names),
        "off_diagonal_nvlink_edges": nvlink_edges,
        "topology_sha256": hashlib.sha256(topology_text.encode()).hexdigest(),
    }
