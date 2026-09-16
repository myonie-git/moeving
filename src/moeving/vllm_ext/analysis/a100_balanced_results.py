#!/usr/bin/env python3
"""Audit and summarize the balanced two-round A100 end-to-end decode results.

The input artifacts remain immutable.  This analyzer recomputes raw metrics,
uses both a round-local mean A anchor and a time-interpolated A anchor, and
calibrates any mapping-effect confirmation against the largest multiplicative
drift observed between the equivalent A1/A2 controls.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

EXPECTED_ARMS = ("A1", "A2", "Aopt", "HOT16")
ANCHOR_ARMS = ("A1", "A2")
CANDIDATE_ARMS = ("Aopt", "HOT16")
PERCENTILES = ("p50", "p95", "p99")
PREFIX_CACHE_MINIMUM = 0.95
EXPECTED_GPU_COUNT = 8


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _midpoint(start: datetime, end: datetime) -> datetime:
    return start + (end - start) / 2


def _geometric_mean(values: Sequence[float]) -> float:
    normalized = [float(value) for value in values]
    if not normalized or any(value <= 0 or not math.isfinite(value) for value in normalized):
        raise ValueError("geometric mean requires finite positive values")
    return math.exp(fmean(math.log(value) for value in normalized))


def _finite_positive(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number > 0


def _metric_triplet(value: Any, *, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    result = {}
    for percentile in PERCENTILES:
        sample = value.get(percentile)
        if not _finite_positive(sample):
            raise ValueError(f"{label}.{percentile} must be finite and positive")
        result[percentile] = float(sample)
    return result


def _linear_percentiles(values: Sequence[float]) -> dict[str, float]:
    """Reproduce NumPy's default linear quantile interpolation."""

    ordered = sorted(float(value) for value in values)
    if not ordered or any(not math.isfinite(value) for value in ordered):
        raise ValueError("percentiles require a non-empty finite series")
    result = {}
    for label, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        weight = position - lower
        result[label] = ordered[lower] + weight * (ordered[upper] - ordered[lower])
    return result


def _artifact_gate_checks(payload: Mapping[str, Any]) -> dict[str, bool]:
    summary = payload.get("global_summary")
    if not isinstance(summary, Mapping):
        raise ValueError("artifact has no global_summary mapping")
    rank_reports = summary.get("rank_reports")
    if not isinstance(rank_reports, list) or not rank_reports:
        raise ValueError("artifact has no rank reports")
    plan = payload.get("global_plan")
    if not isinstance(plan, Mapping):
        raise ValueError("artifact has no global_plan")
    contract = payload.get("engine_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("artifact has no engine_contract")

    ranks = [int(row.get("global_rank", -1)) for row in rank_reports]
    local_seconds = [float(row.get("local_measured_seconds", math.nan)) for row in rank_reports]
    expected_tokens = int(plan.get("total_output_tokens", -1))
    measured_seconds = float(summary.get("rank_max_measured_seconds", math.nan))
    stored_throughput = float(summary.get("global_output_tokens_per_second", math.nan))
    top_conservation = payload.get("token_conservation", {})
    summary_conservation = summary.get("token_conservation", {})
    dp_groups = {
        int(row["data_parallel_rank"]): row
        for row in summary.get("dp_groups", [])
        if isinstance(row, Mapping) and "data_parallel_rank" in row
    }

    schedule_ok = True
    prefix_ok = True
    rank_hashes_ok = True
    for report in rank_reports:
        schedule = report.get("schedule_report")
        dp_group = dp_groups.get(int(report.get("data_parallel_rank", -1)))
        schedule_ok &= bool(
            isinstance(schedule, Mapping)
            and schedule.get("passed") is True
            and schedule.get("event_sha256") == report.get("local_schedule_sha256")
            and isinstance(dp_group, Mapping)
            and dp_group.get("local_schedule_sha256") == report.get("local_schedule_sha256")
        )
        try:
            prefix_ok &= float(report.get("prefix_cache_hit_fraction", -1.0)) >= (
                PREFIX_CACHE_MINIMUM
            )
        except (TypeError, ValueError):
            prefix_ok = False
        for field in (
            "config_sha256",
            "workload_sha256",
            "map_sha256",
            "map_install_array_sha256",
            "map_install_logical_to_physical_sha256",
            "map_install_replica_count_sha256",
            "logical_weight_sample_sha256",
            "natural_greedy_canary_sha256",
        ):
            rank_hashes_ok &= report.get(field) == summary.get(field)

    request_metrics = summary.get("global_request_metrics")
    request_metrics_ok = isinstance(request_metrics, Mapping)
    if request_metrics_ok:
        try:
            stored_ttft = _metric_triplet(
                request_metrics.get("first_token_latency_seconds"), label="TTFT"
            )
            stored_tpot = _metric_triplet(request_metrics.get("mean_tpot_seconds"), label="TPOT")
            per_request = request_metrics.get("per_request")
            expected_requests = int(plan.get("initial_active_requests", -1)) + int(
                plan.get("refill_requests", -1)
            )
            request_metrics_ok &= bool(
                isinstance(per_request, list)
                and len(per_request) == int(request_metrics.get("request_count", -1))
                and len(per_request) == expected_requests
            )
            if not isinstance(per_request, list):
                raise ValueError("per_request must be a list")
            ttft_values = []
            tpot_values = []
            output_tokens = 0
            for row in per_request:
                if not isinstance(row, Mapping):
                    raise ValueError("per-request metric row must be a mapping")
                ttft = float(row.get("first_token_latency_seconds", math.nan))
                tpot = float(row.get("mean_tpot_seconds", math.nan))
                tokens = int(row.get("output_tokens", -1))
                if not math.isfinite(ttft) or ttft < 0:
                    raise ValueError("per-request TTFT must be finite and non-negative")
                if not math.isfinite(tpot) or tpot < 0:
                    raise ValueError("per-request TPOT must be finite and non-negative")
                if tokens <= 0:
                    raise ValueError("per-request output tokens must be positive")
                ttft_values.append(ttft)
                tpot_values.append(tpot)
                output_tokens += tokens
            recomputed_ttft = _linear_percentiles(ttft_values)
            recomputed_tpot = _linear_percentiles(tpot_values)
            request_metrics_ok &= output_tokens == expected_tokens
            request_metrics_ok &= all(
                math.isclose(stored_ttft[key], recomputed_ttft[key], rel_tol=1e-12, abs_tol=1e-12)
                and math.isclose(
                    stored_tpot[key], recomputed_tpot[key], rel_tol=1e-12, abs_tol=1e-12
                )
                for key in PERCENTILES
            )
        except (TypeError, ValueError, OverflowError):
            request_metrics_ok = False

    map_consensus = payload.get("map_install_consensus", {})
    canary = payload.get("natural_greedy_canary", {})
    weights = payload.get("expert_weight_fingerprint", {})
    measurement = payload.get("measurement_protocol", {})
    hardware = payload.get("hardware_preflight", {})

    tokens_ok = bool(
        expected_tokens > 0
        and int(summary.get("global_output_tokens", -1)) == expected_tokens
        and int(top_conservation.get("global_output_tokens", -1)) == expected_tokens
        and int(summary_conservation.get("global_output_tokens", -1)) == expected_tokens
        and top_conservation.get("sum_matches_global") is True
        and top_conservation.get("local_matches_dp_plan") is True
        and summary_conservation.get("sum_matches_global") is True
        and summary_conservation.get("local_matches_dp_plan") is True
        and sum(int(value) for value in summary_conservation.get("dp_output_tokens", []))
        == expected_tokens
        and _finite_positive(measured_seconds)
        and _finite_positive(stored_throughput)
        and math.isclose(
            stored_throughput,
            expected_tokens / measured_seconds,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    )
    rank_timing_ok = bool(
        len(rank_reports) == EXPECTED_GPU_COUNT
        and sorted(ranks) == list(range(EXPECTED_GPU_COUNT))
        and all(_finite_positive(value) for value in local_seconds)
        and math.isclose(measured_seconds, max(local_seconds), rel_tol=1e-12, abs_tol=1e-12)
    )
    map_integrity_ok = bool(
        map_consensus.get("prepared_file_sha256") == summary.get("map_sha256")
        and map_consensus.get("prepared_array_sha256")
        == map_consensus.get("committed_array_sha256")
        and map_consensus.get("committed_array_sha256") == summary.get("map_install_array_sha256")
        and map_consensus.get("logical_to_physical_sha256")
        == summary.get("map_install_logical_to_physical_sha256")
        and map_consensus.get("replica_count_sha256")
        == summary.get("map_install_replica_count_sha256")
        and bool(map_consensus.get("map_changed")) == bool(summary.get("map_install_map_changed"))
    )
    canary_and_weights_ok = bool(
        canary.get("matches") is True
        and canary.get("after_sha256") == summary.get("natural_greedy_canary_sha256")
        and weights.get("logical_weight_sample_sha256")
        == summary.get("logical_weight_sample_sha256")
        and int(weights.get("logical_experts_fingerprinted", -1))
        == int(summary.get("logical_experts_fingerprinted", -2))
    )
    contract_ok = bool(
        contract.get("enable_dbo") is False
        and summary.get("enable_dbo") is False
        and contract.get("disable_log_stats") is False
        and contract.get("all2all_backend") == "deepep_high_throughput"
        and int(contract.get("data_parallel_size", -1)) == 2
        and int(contract.get("tensor_parallel_size", -1)) == 4
        and contract.get("enable_expert_parallel") is True
        and all(
            report.get("status") == "complete"
            and report.get("arm") == summary.get("arm")
            and report.get("enable_dbo") is False
            and report.get("expected_microbatch") is False
            for report in rank_reports
        )
    )
    hardware_ok = bool(
        int(hardware.get("gpu_count", -1)) == EXPECTED_GPU_COUNT
        and int(hardware.get("off_diagonal_nvlink_edges", -1)) == 56
        and hardware.get("deep_ep_importable") is True
        and len(hardware.get("device_names", [])) == EXPECTED_GPU_COUNT
        and all("A100-SXM4-80GB" in name for name in hardware.get("device_names", []))
    )
    measurement_ok = bool(
        measurement.get("strict_audit_outside_timing") is True
        and measurement.get("request_metrics_extracted_after_timing") is True
        and measurement.get("measured_step_audit") is False
        and measurement.get("measured_schedule_audit") is False
    )
    return {
        "artifact_complete": payload.get("status") == "complete",
        "rank_consensus": summary.get("consensus_passed") is True,
        "dbo_off_request_stats_contract": contract_ok,
        "rank_timing": rank_timing_ok,
        "token_conservation_and_throughput": tokens_ok,
        "request_metrics_complete": request_metrics_ok,
        "prefix_cache": prefix_ok,
        "schedule": schedule_ok,
        "rank_hash_consensus": rank_hashes_ok,
        "map_install_integrity": map_integrity_ok,
        "natural_canary_and_weight_fingerprint": canary_and_weights_ok,
        "measurement_protocol": measurement_ok,
        "a100_nvlink_hardware": hardware_ok,
    }


def load_run_artifact(path: Path, *, arm: str, round_index: int) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    summary = payload.get("global_summary")
    if not isinstance(summary, Mapping):
        raise ValueError(f"{path} has no global_summary")
    if summary.get("arm") != arm:
        raise ValueError(f"{path} reports arm {summary.get('arm')!r}, expected {arm!r}")
    rank_reports = summary.get("rank_reports")
    if not isinstance(rank_reports, list) or not rank_reports:
        raise ValueError(f"{path} has no rank reports")

    starts = [_parse_utc(str(row["measured_start_utc"])) for row in rank_reports]
    ends = [_parse_utc(str(row["measured_end_utc"])) for row in rank_reports]
    start = min(starts)
    end = max(ends)
    if end <= start:
        raise ValueError(f"{path} has a non-positive measured interval")

    metrics = summary.get("global_request_metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{path} has no request metrics")
    ttft = _metric_triplet(metrics.get("first_token_latency_seconds"), label="TTFT")
    tpot = _metric_triplet(metrics.get("mean_tpot_seconds"), label="TPOT")
    checks = _artifact_gate_checks(payload)
    prefix_values = [float(row["prefix_cache_hit_fraction"]) for row in rank_reports]

    dp_groups = sorted(summary.get("dp_groups", []), key=lambda row: row["data_parallel_rank"])
    contract = payload["engine_contract"]
    return {
        "arm": arm,
        "round": round_index,
        "source": str(path),
        "source_sha256": _file_sha256(path),
        "source_conclusions_allowed": bool(payload.get("conclusions_allowed")),
        "measured_start_utc": start.isoformat(),
        "measured_end_utc": end.isoformat(),
        "measured_midpoint_utc": _midpoint(start, end).isoformat(),
        "rank_max_seconds": float(summary["rank_max_measured_seconds"]),
        "tokens_per_second": float(summary["global_output_tokens_per_second"]),
        "global_output_tokens": int(summary["global_output_tokens"]),
        "request_count": int(metrics["request_count"]),
        "ttft_seconds": ttft,
        "tpot_seconds": tpot,
        "prefix_cache_hit_fraction": {
            "minimum": min(prefix_values),
            "maximum": max(prefix_values),
        },
        "artifact_gates": {
            "passed": all(checks.values()),
            "checks": checks,
            "failed": [name for name, passed in checks.items() if not passed],
        },
        "identity": {
            "config_sha256": str(summary["config_sha256"]),
            "workload_sha256": str(summary["workload_sha256"]),
            "map_sha256": str(summary["map_sha256"]),
            "map_install_array_sha256": str(summary["map_install_array_sha256"]),
            "map_install_logical_to_physical_sha256": str(
                summary["map_install_logical_to_physical_sha256"]
            ),
            "map_install_replica_count_sha256": str(summary["map_install_replica_count_sha256"]),
            "logical_weight_sample_sha256": str(summary["logical_weight_sample_sha256"]),
            "natural_greedy_canary_sha256": str(summary["natural_greedy_canary_sha256"]),
            "engine_contract_sha256": hashlib.sha256(
                json.dumps(contract, separators=(",", ":"), sort_keys=True).encode()
            ).hexdigest(),
            "dp_schedule_sha256": [str(row["local_schedule_sha256"]) for row in dp_groups],
            "dp_forced_output_sha256": [str(row["forced_output_sha256"]) for row in dp_groups],
        },
    }


def _round_map(runs: Sequence[Mapping[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[int, str]] = set()
    for source in runs:
        row = dict(source)
        round_index = int(row["round"])
        arm = str(row["arm"])
        key = (round_index, arm)
        if key in seen:
            raise ValueError(f"duplicate run for round {round_index}, arm {arm}")
        seen.add(key)
        grouped[round_index].append(row)
    if sorted(grouped) != [1, 2]:
        raise ValueError(f"expected rounds [1, 2], got {sorted(grouped)}")
    for round_index, rows in grouped.items():
        if {str(row["arm"]) for row in rows} != set(EXPECTED_ARMS):
            raise ValueError(f"round {round_index} does not contain exactly {EXPECTED_ARMS}")
    return grouped


def _combined_raw(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "rank_max_seconds": _geometric_mean([float(row["rank_max_seconds"]) for row in rows]),
        "tokens_per_second": _geometric_mean([float(row["tokens_per_second"]) for row in rows]),
        "ttft_seconds": {
            percentile: _geometric_mean([float(row["ttft_seconds"][percentile]) for row in rows])
            for percentile in PERCENTILES
        },
        "tpot_seconds": {
            percentile: _geometric_mean([float(row["tpot_seconds"][percentile]) for row in rows])
            for percentile in PERCENTILES
        },
    }


def _effect_summary(
    ratios: Sequence[float],
    *,
    anchor_drift_floor_log_abs: float,
    artifact_integrity_passed: bool,
    source_conclusions_allowed: bool,
) -> dict[str, Any]:
    normalized = [float(value) for value in ratios]
    geometric_ratio = _geometric_mean(normalized)
    below = any(value < 1.0 for value in normalized)
    above = any(value > 1.0 for value in normalized)
    sign_reversal = below and above
    same_direction = (below and not above) or (above and not below)
    effect_log_abs = abs(math.log(geometric_ratio))
    exceeds_floor = effect_log_abs > anchor_drift_floor_log_abs
    reasons = []
    if len(normalized) < 2:
        reasons.append("fewer_than_two_rounds")
    if sign_reversal or not same_direction:
        reasons.append("round_effect_sign_reversal_or_zero")
    if not exceeds_floor:
        reasons.append("combined_effect_within_a_anchor_drift")
    if not artifact_integrity_passed:
        reasons.append("artifact_integrity_failed")
    if not source_conclusions_allowed:
        reasons.append("source_artifacts_disallow_conclusions")
    confirmed = not reasons
    if confirmed:
        decision = "confirmed_faster" if geometric_ratio < 1.0 else "confirmed_slower"
    elif sign_reversal:
        decision = "no_confirmation_sign_reversal"
    elif not exceeds_floor:
        decision = "no_confirmation_within_a_anchor_drift"
    elif not source_conclusions_allowed:
        decision = "no_confirmation_source_publication_gate"
    else:
        decision = "no_confirmation_integrity_gate"
    return {
        "round_latency_ratios": normalized,
        "round_throughput_ratios": [1.0 / value for value in normalized],
        "geometric_latency_ratio": geometric_ratio,
        "latency_effect_percent": (geometric_ratio - 1.0) * 100.0,
        "geometric_throughput_ratio": 1.0 / geometric_ratio,
        "throughput_effect_percent": (1.0 / geometric_ratio - 1.0) * 100.0,
        "sign_reversal": sign_reversal,
        "same_direction": same_direction,
        "effect_log_abs": effect_log_abs,
        "exceeds_anchor_drift_floor": exceeds_floor,
        "confirmed": confirmed,
        "decision": decision,
        "no_confirmation_reasons": reasons,
    }


def analyze_balanced_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute balanced-order anchors and drift-calibrated mapping effects."""

    grouped = _round_map(runs)
    enriched: list[dict[str, Any]] = []
    round_order = []
    anchor_drift = []
    all_artifact_gates_passed = all(
        bool(row.get("artifact_gates", {}).get("passed")) for row in runs
    )
    source_conclusions_allowed = all(
        bool(row.get("source_conclusions_allowed", False)) for row in runs
    )

    for round_index in sorted(grouped):
        rows = sorted(
            grouped[round_index], key=lambda row: _parse_utc(row["measured_midpoint_utc"])
        )
        order = [str(row["arm"]) for row in rows]
        round_order.append(
            {
                "round": round_index,
                "arms": order,
                "measured_midpoints_utc": [row["measured_midpoint_utc"] for row in rows],
            }
        )
        anchors = sorted(
            [row for row in rows if row["arm"] in ANCHOR_ARMS],
            key=lambda row: _parse_utc(row["measured_midpoint_utc"]),
        )
        early, late = anchors
        early_time = _parse_utc(early["measured_midpoint_utc"])
        late_time = _parse_utc(late["measured_midpoint_utc"])
        span = (late_time - early_time).total_seconds()
        if span <= 0:
            raise ValueError(f"round {round_index} A anchors do not span positive time")
        early_seconds = float(early["rank_max_seconds"])
        late_seconds = float(late["rank_max_seconds"])
        drift_ratio = late_seconds / early_seconds
        anchor_drift.append(
            {
                "round": round_index,
                "early_arm": early["arm"],
                "late_arm": late["arm"],
                "early_seconds": early_seconds,
                "late_seconds": late_seconds,
                "late_vs_early_latency_ratio": drift_ratio,
                "signed_latency_drift_percent": (drift_ratio - 1.0) * 100.0,
                "absolute_log_drift": abs(math.log(drift_ratio)),
            }
        )
        mean_anchor = (early_seconds + late_seconds) / 2.0
        for order_index, source in enumerate(rows):
            row = dict(source)
            position = (
                _parse_utc(row["measured_midpoint_utc"]) - early_time
            ).total_seconds() / span
            if not -1e-12 <= position <= 1.0 + 1e-12:
                raise ValueError(
                    f"round {round_index} arm {row['arm']} lies outside the two A anchors"
                )
            position = min(1.0, max(0.0, position))
            linear_anchor = early_seconds + position * (late_seconds - early_seconds)
            measured = float(row["rank_max_seconds"])
            row.update(
                {
                    "order_index": order_index,
                    "mean_a_anchor_seconds": mean_anchor,
                    "linear_a_anchor_seconds": linear_anchor,
                    "linear_a_anchor_position": position,
                    "latency_ratio_vs_mean_a": measured / mean_anchor,
                    "throughput_ratio_vs_mean_a": mean_anchor / measured,
                    "latency_ratio_vs_linear_a": measured / linear_anchor,
                    "throughput_ratio_vs_linear_a": linear_anchor / measured,
                }
            )
            enriched.append(row)

    balanced_reverse = round_order[1]["arms"] == list(reversed(round_order[0]["arms"]))
    floor = max(row["absolute_log_drift"] for row in anchor_drift)
    combined = {}
    for arm in CANDIDATE_ARMS:
        rows = sorted([row for row in enriched if row["arm"] == arm], key=lambda row: row["round"])
        combined[arm] = {
            "raw_geometric": _combined_raw(rows),
            "mean_a": _effect_summary(
                [row["latency_ratio_vs_mean_a"] for row in rows],
                anchor_drift_floor_log_abs=floor,
                artifact_integrity_passed=all_artifact_gates_passed,
                source_conclusions_allowed=source_conclusions_allowed,
            ),
            "linear_a": _effect_summary(
                [row["latency_ratio_vs_linear_a"] for row in rows],
                anchor_drift_floor_log_abs=floor,
                artifact_integrity_passed=all_artifact_gates_passed,
                source_conclusions_allowed=source_conclusions_allowed,
            ),
        }
    any_confirmed = any(
        value[basis]["confirmed"] for value in combined.values() for basis in ("mean_a", "linear_a")
    )
    return {
        "round_order": round_order,
        "balanced_reverse_order": balanced_reverse,
        "runs": sorted(enriched, key=lambda row: (row["round"], row["order_index"])),
        "a_anchor_drift": {
            "per_round": anchor_drift,
            "floor_definition": "max(abs(log(late_A_seconds / early_A_seconds)))",
            "confirmation_floor_uses_log_space": True,
            "maximum_absolute_log_drift": floor,
            "equivalent_symmetric_percent": math.expm1(floor) * 100.0,
            "equivalent_percent_bounds": {
                "lower": math.expm1(-floor) * 100.0,
                "upper": math.expm1(floor) * 100.0,
            },
        },
        "combined_effects": combined,
        "confirmation": {
            "method": (
                "two rounds must have the same effect sign and the absolute combined "
                "log ratio must exceed the maximum absolute A-anchor log drift"
            ),
            "anchor_drift_floor_log_abs": floor,
            "all_artifact_gates_passed": all_artifact_gates_passed,
            "source_artifacts_conclusions_allowed": source_conclusions_allowed,
            "any_mapping_confirmed": any_confirmed,
        },
    }


_STANDARD_LOG_TIMESTAMP = re.compile(
    r"\b(?:INFO|WARNING|ERROR|DEBUG)\s+(\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)"
)
_PREFIX_LOG_TIMESTAMP = re.compile(r"\b[IWEF](\d{2})(\d{2})\s+(\d{2}:\d{2}:\d{2}(?:\.\d+)?)")


def _timestamp_in_line(line: str) -> str | None:
    standard = _STANDARD_LOG_TIMESTAMP.search(line)
    if standard:
        return standard.group(1)
    prefixed = _PREFIX_LOG_TIMESTAMP.search(line)
    if prefixed:
        return f"{prefixed.group(1)}-{prefixed.group(2)} {prefixed.group(3)}"
    return None


def classify_dbo_failure_text(text: str) -> dict[str, Any]:
    """Classify the first DBO failure without promoting cascade timeouts."""

    # Count physical newline-delimited log lines so reported numbers match
    # `nl -ba` and clickable editor line numbers.  `str.splitlines()` also
    # splits embedded carriage returns from progress output and drifts here.
    lines = text.split("\n")
    preceding_timestamp: str | None = None
    primary = None
    first_timeout = None
    first_timeout_check = None
    termination = None
    timeout_count = 0
    timeout_check_count = 0
    for line_number, line in enumerate(lines, start=1):
        timestamp = _timestamp_in_line(line)
        if timestamp:
            preceding_timestamp = timestamp
        if primary is None and "block_table must have shape" in line:
            primary = {
                "line_number": line_number,
                "message": line.strip(),
                "preceding_log_timestamp": preceding_timestamp,
            }
        if "DeepEP error: CPU recv timeout" in line:
            timeout_count += 1
            if first_timeout is None:
                first_timeout = {
                    "line_number": line_number,
                    "message": line.strip(),
                    "preceding_log_timestamp": preceding_timestamp,
                }
        if "DeepEP timeout check failed" in line:
            timeout_check_count += 1
            if first_timeout_check is None:
                first_timeout_check = {
                    "line_number": line_number,
                    "message": line.strip(),
                    "preceding_log_timestamp": preceding_timestamp,
                }
        if termination is None and "Sending process" in line and "SIGTERM" in line:
            termination = {
                "line_number": line_number,
                "message": line.strip(),
                "timestamp": timestamp or preceding_timestamp,
            }

    if primary is not None:
        classification = "dbo_ubatch_flashattention_block_table_shape_mismatch"
        deep_ep_timeout_is_secondary = bool(
            first_timeout is not None and primary["line_number"] < first_timeout["line_number"]
        )
    elif first_timeout is not None:
        primary = first_timeout
        classification = "deepep_cpu_recv_timeout"
        deep_ep_timeout_is_secondary = False
    else:
        classification = "unclassified_failure"
        deep_ep_timeout_is_secondary = False

    return {
        "status": "failed_pre_measurement",
        "performance_result_available": False,
        "failure_phase": "pre_measurement_dbo_warmup_or_initial_generation",
        "classification": classification,
        "root_cause_scope": "vLLM DBO ubatch FlashAttention block-table metadata",
        "primary_failure": primary,
        "first_timeout_evidence": first_timeout,
        "first_timeout_check": first_timeout_check,
        "deep_ep_cpu_recv_timeout_count": timeout_count,
        "deep_ep_timeout_check_count": timeout_check_count,
        "deep_ep_timeout_is_secondary": deep_ep_timeout_is_secondary,
        "cascade": (
            "ubatch attention failure stops peer progress; remaining ranks later "
            "surface DeepEP CPU recv timeout"
            if deep_ep_timeout_is_secondary
            else None
        ),
        "termination": termination,
        "completed_artifact_marker_present": "wrote " in text,
    }


def classify_dbo_failure(path: Path) -> dict[str, Any]:
    # Decode bytes directly so Python's universal-newline layer does not turn
    # embedded carriage-return progress updates into apparent extra lines.
    text = path.read_bytes().decode("utf-8", errors="replace")
    result = classify_dbo_failure_text(text)
    result.update({"source": str(path), "source_sha256": _file_sha256(path)})
    return result


def _numeric(value: str) -> float:
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value)
    if not match:
        raise ValueError(f"telemetry value has no number: {value!r}")
    return float(match.group(0))


def _stats(values: Sequence[float]) -> dict[str, float]:
    normalized = [float(value) for value in values]
    if not normalized:
        raise ValueError("cannot summarize an empty telemetry series")
    return {
        "minimum": min(normalized),
        "mean": fmean(normalized),
        "maximum": max(normalized),
    }


def _telemetry_group_summary(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    reason_masks = sorted({str(row["reason_mask"]) for row in samples})
    non_idle = sum(int(row["reason_value"]) & ~0x1 != 0 for row in samples)
    return {
        "sample_count": len(samples),
        "gpu_utilization_percent": _stats([row["gpu_utilization"] for row in samples]),
        "memory_utilization_percent": _stats([row["memory_utilization"] for row in samples]),
        "temperature_c": _stats([row["temperature"] for row in samples]),
        "power_w": _stats([row["power"] for row in samples]),
        "graphics_clock_mhz": _stats([row["graphics_clock"] for row in samples]),
        "memory_clock_mhz": _stats([row["memory_clock"] for row in samples]),
        "reason_masks": reason_masks,
        "reason_mask_counts": dict(sorted(Counter(row["reason_mask"] for row in samples).items())),
        # Bit 0 is the benign GPU-idle reason. Preserve all raw masks above;
        # this count flags any additional active reason without over-labeling.
        "non_idle_reason_sample_count": non_idle,
    }


def summarize_telemetry(
    path: Path,
    runs: Sequence[Mapping[str, Any]],
    *,
    expected_gpu_count: int = EXPECTED_GPU_COUNT,
) -> dict[str, Any]:
    intervals = []
    for row in runs:
        intervals.append(
            {
                "key": (int(row["round"]), str(row["arm"])),
                "round": int(row["round"]),
                "arm": str(row["arm"]),
                "start": _parse_utc(str(row["measured_start_utc"])),
                "end": _parse_utc(str(row["measured_end_utc"])),
            }
        )
    samples_by_run: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    telemetry_start = None
    telemetry_end = None
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        if reader.fieldnames is None:
            raise ValueError("telemetry CSV has no header")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for source in reader:
            row = {key.strip(): value.strip() for key, value in source.items()}
            timestamp = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=timezone.utc
            )
            telemetry_start = (
                timestamp if telemetry_start is None else min(telemetry_start, timestamp)
            )
            telemetry_end = timestamp if telemetry_end is None else max(telemetry_end, timestamp)
            matching = [
                interval
                for interval in intervals
                if interval["start"] <= timestamp <= interval["end"]
            ]
            if len(matching) > 1:
                raise ValueError("measured telemetry intervals overlap")
            if not matching:
                continue
            reason_value = int(row["clocks_event_reasons.active"], 16)
            sample = {
                "timestamp_utc": timestamp.isoformat(),
                "gpu": int(row["index"]),
                "gpu_utilization": _numeric(row["utilization.gpu [%]"]),
                "memory_utilization": _numeric(row["utilization.memory [%]"]),
                "temperature": _numeric(row["temperature.gpu"]),
                "power": _numeric(row["power.draw [W]"]),
                "graphics_clock": _numeric(row["clocks.current.graphics [MHz]"]),
                "memory_clock": _numeric(row["clocks.current.memory [MHz]"]),
                "reason_value": reason_value,
                "reason_mask": hex(reason_value),
            }
            samples_by_run[matching[0]["key"]].append(sample)

    if telemetry_start is None or telemetry_end is None:
        raise ValueError("telemetry CSV has no samples")

    by_run = []
    per_gpu = []
    coverage_ok = telemetry_start <= min(
        row["start"] for row in intervals
    ) and telemetry_end >= max(row["end"] for row in intervals)
    all_runs_covered = True
    cadence_ok = True
    no_non_idle_reasons = True
    for interval in sorted(intervals, key=lambda row: (row["round"], row["start"])):
        samples = samples_by_run[interval["key"]]
        gpus = sorted({int(row["gpu"]) for row in samples})
        run_covered = gpus == list(range(expected_gpu_count))
        all_runs_covered &= run_covered
        if not samples:
            by_run.append(
                {
                    "round": interval["round"],
                    "arm": interval["arm"],
                    "sample_count": 0,
                    "gpu_coverage": gpus,
                    "cadence_gate_passed": False,
                    "gate_passed": False,
                }
            )
            cadence_ok = False
            no_non_idle_reasons = False
            continue
        summary = _telemetry_group_summary(samples)
        no_non_idle_reasons &= summary["non_idle_reason_sample_count"] == 0
        run_cadence_ok = True
        for gpu in range(expected_gpu_count):
            gpu_samples = sorted(
                [row for row in samples if int(row["gpu"]) == gpu],
                key=lambda row: str(row["timestamp_utc"]),
            )
            timestamps = [_parse_utc(str(row["timestamp_utc"])) for row in gpu_samples]
            gaps = [
                (right - left).total_seconds()
                for left, right in zip(timestamps, timestamps[1:], strict=False)
            ]
            first_offset = (
                (timestamps[0] - interval["start"]).total_seconds() if timestamps else math.inf
            )
            last_offset = (
                (interval["end"] - timestamps[-1]).total_seconds() if timestamps else math.inf
            )
            max_gap = max(gaps) if gaps else math.inf
            gpu_cadence_ok = bool(
                len(timestamps) >= 2
                and first_offset <= 0.75
                and last_offset <= 0.75
                and max_gap <= 0.8
            )
            run_cadence_ok &= gpu_cadence_ok
            if gpu_samples:
                per_gpu.append(
                    {
                        "round": interval["round"],
                        "arm": interval["arm"],
                        "gpu": gpu,
                        "first_sample_utc": timestamps[0].isoformat(),
                        "last_sample_utc": timestamps[-1].isoformat(),
                        "first_sample_offset_seconds": first_offset,
                        "last_sample_offset_seconds": last_offset,
                        "maximum_sample_gap_seconds": max_gap,
                        "cadence_gate_passed": gpu_cadence_ok,
                        **_telemetry_group_summary(gpu_samples),
                    }
                )
        cadence_ok &= run_cadence_ok
        by_run.append(
            {
                "round": interval["round"],
                "arm": interval["arm"],
                "measured_start_utc": interval["start"].isoformat(),
                "measured_end_utc": interval["end"].isoformat(),
                "gpu_coverage": gpus,
                "cadence_gate_passed": run_cadence_ok,
                "gate_passed": run_covered
                and run_cadence_ok
                and summary["non_idle_reason_sample_count"] == 0,
                **summary,
            }
        )
    all_measured_samples = [sample for samples in samples_by_run.values() for sample in samples]
    if all_measured_samples:
        overall = _telemetry_group_summary(all_measured_samples)
        graphics_clock_constant = (
            overall["graphics_clock_mhz"]["minimum"] == overall["graphics_clock_mhz"]["maximum"]
        )
        overall.update(
            {
                "graphics_clock_constant": graphics_clock_constant,
                "constant_graphics_clock_claim_supported": graphics_clock_constant,
                "clock_interpretation": (
                    "measured graphics clock was constant"
                    if graphics_clock_constant
                    else "measured graphics clock varied; do not claim constant E2E lock"
                ),
            }
        )
    else:
        overall = {
            "sample_count": 0,
            "graphics_clock_constant": False,
            "constant_graphics_clock_claim_supported": False,
            "clock_interpretation": "no telemetry samples intersect measured intervals",
        }
    return {
        "source": str(path),
        "source_sha256": _file_sha256(path),
        "timestamp_interpretation": (
            "CSV has no timezone field; naive wall clock is interpreted as UTC because "
            "it aligns with the artifact UTC intervals"
        ),
        "telemetry_start_utc": telemetry_start.isoformat(),
        "telemetry_end_utc": telemetry_end.isoformat(),
        "gate": {
            "passed": coverage_ok and all_runs_covered and cadence_ok and no_non_idle_reasons,
            "file_covers_all_measured_intervals": coverage_ok,
            "all_expected_gpus_sampled_per_run": all_runs_covered,
            "per_gpu_boundary_and_cadence_coverage": cadence_ok,
            "cadence_contract": {
                "minimum_samples_per_gpu_per_run": 2,
                "maximum_boundary_offset_seconds": 0.75,
                "maximum_sample_gap_seconds": 0.8,
            },
            "no_non_idle_clock_event_reasons": no_non_idle_reasons,
        },
        "overall_measured_intervals": overall,
        "by_run": by_run,
        "per_gpu": per_gpu,
    }


def _cross_run_checks(summary: Mapping[str, Any]) -> dict[str, bool]:
    runs = summary["runs"]
    identities = [row["identity"] for row in runs]

    def unique(field: str) -> set[str]:
        return {str(row[field]) for row in identities}

    map_by_arm = {
        arm: {row["identity"]["map_sha256"] for row in runs if row["arm"] == arm}
        for arm in EXPECTED_ARMS
    }
    anchor_maps = {row["identity"]["map_sha256"] for row in runs if row["arm"] in ANCHOR_ARMS}
    candidate_maps = {
        next(iter(map_by_arm[arm])) for arm in CANDIDATE_ARMS if len(map_by_arm[arm]) == 1
    }
    return {
        "all_artifact_gates_passed": all(bool(row["artifact_gates"]["passed"]) for row in runs),
        "two_complete_rounds": len(runs) == 8
        and {(row["round"], row["arm"]) for row in runs}
        == {(round_index, arm) for round_index in (1, 2) for arm in EXPECTED_ARMS},
        "balanced_reverse_order": bool(summary["balanced_reverse_order"]),
        "same_engine_contract": len(unique("engine_contract_sha256")) == 1,
        "same_config": len(unique("config_sha256")) == 1,
        "same_workload": len(unique("workload_sha256")) == 1,
        "same_dp_schedule": len({tuple(row["dp_schedule_sha256"]) for row in identities}) == 1,
        "same_forced_outputs": len({tuple(row["dp_forced_output_sha256"]) for row in identities})
        == 1,
        "same_logical_weights": len(unique("logical_weight_sample_sha256")) == 1,
        "same_natural_greedy_canary": len(unique("natural_greedy_canary_sha256")) == 1,
        "per_arm_map_stable_across_rounds": all(len(values) == 1 for values in map_by_arm.values()),
        "a1_a2_are_map_equivalent": len(anchor_maps) == 1,
        "candidate_maps_distinct_from_a_and_each_other": len(candidate_maps) == len(CANDIDATE_ARMS)
        and not candidate_maps.intersection(anchor_maps),
    }


def _discover_runs(snapshot_dir: Path) -> list[dict[str, Any]]:
    runs = []
    for arm in EXPECTED_ARMS:
        paths = sorted((snapshot_dir / arm).glob("dbo_off_r*.json"))
        if len(paths) != 2:
            raise ValueError(f"expected two dbo_off artifacts for {arm}, got {paths}")
        for path in paths:
            match = re.fullmatch(r"dbo_off_r(\d+)\.json", path.name)
            if match is None:
                raise ValueError(f"cannot parse round from {path}")
            runs.append(load_run_artifact(path, arm=arm, round_index=int(match.group(1))))
    return runs


def analyze_result_directory(
    result_dir: Path,
    *,
    snapshot_dir: Path | None = None,
    telemetry_path: Path | None = None,
    failure_log: Path | None = None,
) -> dict[str, Any]:
    result_dir = result_dir.resolve()
    snapshot_dir = snapshot_dir.resolve() if snapshot_dir else result_dir / "remote_snapshot"
    telemetry_path = telemetry_path.resolve() if telemetry_path else result_dir / "telemetry.csv.gz"
    failure_log = failure_log.resolve() if failure_log else snapshot_dir / "logs" / "A2_on.log"
    runs = _discover_runs(snapshot_dir)
    balanced = analyze_balanced_runs(runs)
    cross_checks = _cross_run_checks(balanced)
    telemetry = summarize_telemetry(telemetry_path, balanced["runs"])
    cross_checks["telemetry_measured_interval_gate"] = bool(telemetry["gate"]["passed"])
    gates_passed = all(cross_checks.values())
    if not gates_passed:
        for effect in balanced["combined_effects"].values():
            for basis in ("mean_a", "linear_a"):
                row = effect[basis]
                if row["confirmed"]:
                    row["confirmed"] = False
                    row["decision"] = "no_confirmation_integrity_gate"
                if "global_integrity_gate_failed" not in row["no_confirmation_reasons"]:
                    row["no_confirmation_reasons"].append("global_integrity_gate_failed")
        balanced["confirmation"]["any_mapping_confirmed"] = False

    telemetry_by_key = {(row["round"], row["arm"]): row for row in telemetry["by_run"]}
    for row in balanced["runs"]:
        row["telemetry"] = telemetry_by_key[(row["round"], row["arm"])]

    dbo_failure = classify_dbo_failure(failure_log)
    any_confirmed = bool(balanced["confirmation"]["any_mapping_confirmed"])
    source_conclusions_allowed = all(
        bool(row["source_conclusions_allowed"]) for row in balanced["runs"]
    )
    balanced.update(
        {
            "schema_version": 1,
            "experiment": "a100_sxm80_balanced_e2e_decode_dbo_off",
            "result_dir": str(result_dir),
            "snapshot_dir": str(snapshot_dir),
            "integrity_gates": {
                "passed": gates_passed,
                "checks": cross_checks,
                "failed": [name for name, passed in cross_checks.items() if not passed],
            },
            "telemetry": telemetry,
            "dbo_on_failure": dbo_failure,
            "conclusion": {
                "dbo_off_mapping_effect_confirmed": any_confirmed,
                "source_artifacts_conclusions_allowed": source_conclusions_allowed,
                "status": (
                    "mapping_effect_confirmed"
                    if any_confirmed
                    else "descriptive_only_no_mapping_effect_confirmed"
                ),
                "dbo_on_is_performance_result": False,
                "dbo_on_interpretation": (
                    "pre-measurement DBO backend/warmup failure; do not compare as latency"
                ),
            },
        }
    )
    return balanced


def _format_masks(value: Sequence[str]) -> str:
    return ";".join(value)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_balanced_rounds(analysis: Mapping[str, Any], figure_dir: Path) -> dict[str, Path]:
    """Render raw chronological timings and linear-anchor-normalized effects."""

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/moeving-matplotlib-cache")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["svg.fonttype"] = "none"
    figure_dir.mkdir(parents=True, exist_ok=True)
    png = figure_dir / "fig06_e2e_balanced_rounds.png"
    svg = figure_dir / "fig06_e2e_balanced_rounds.svg"
    colors = {
        "A1": "#2563eb",
        "A2": "#60a5fa",
        "Aopt": "#f59e0b",
        "HOT16": "#dc2626",
    }
    markers = {"A1": "s", "A2": "s", "Aopt": "o", "HOT16": "^"}
    runs = list(analysis["runs"])

    fig, (raw_ax, effect_ax) = plt.subplots(
        1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    chronological = sorted(runs, key=lambda row: _parse_utc(str(row["measured_midpoint_utc"])))
    x_positions = list(range(len(chronological)))
    raw_ax.plot(
        x_positions,
        [row["rank_max_seconds"] for row in chronological],
        color="#94a3b8",
        linewidth=1.4,
        zorder=1,
    )
    for x, row in zip(x_positions, chronological, strict=True):
        arm = str(row["arm"])
        raw_ax.scatter(
            x,
            row["rank_max_seconds"],
            color=colors[arm],
            marker=markers[arm],
            s=78,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        raw_ax.annotate(
            f"{row['rank_max_seconds']:.3f}s",
            (x, row["rank_max_seconds"]),
            xytext=(0, 9 if x % 2 == 0 else -15),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#334155",
        )
    raw_ax.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=1)
    raw_ax.text(1.5, 1.015, "Round 1  →", transform=raw_ax.get_xaxis_transform(), ha="center")
    raw_ax.text(5.5, 1.015, "Round 2  ←", transform=raw_ax.get_xaxis_transform(), ha="center")
    raw_ax.set_xticks(
        x_positions,
        [f"R{row['round']}\n{row['arm']}" for row in chronological],
    )
    raw_ax.set_ylabel("Rank-max measured time (s) ↓")
    raw_ax.set_title(
        "Raw execution order and A-anchor drift",
        loc="left",
        weight="bold",
        y=1.08,
    )
    raw_ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    raw_ax.spines[["top", "right"]].set_visible(False)

    floor_bounds = analysis["a_anchor_drift"]["equivalent_percent_bounds"]
    floor_lower = float(floor_bounds["lower"])
    floor_upper = float(floor_bounds["upper"])
    effect_ax.axhspan(
        floor_lower,
        floor_upper,
        color="#e2e8f0",
        alpha=0.65,
        label=f"A/A drift floor {floor_lower:.3f}% / +{floor_upper:.3f}%",
    )
    effect_ax.axhline(0.0, color="#475569", linewidth=1)
    bar_width = 0.34
    candidate_x = {"Aopt": 0.0, "HOT16": 1.0}
    for arm in CANDIDATE_ARMS:
        rows_for_arm = sorted(
            [row for row in runs if row["arm"] == arm], key=lambda row: row["round"]
        )
        effects = [(float(row["latency_ratio_vs_linear_a"]) - 1.0) * 100.0 for row in rows_for_arm]
        for offset, (round_index, effect) in enumerate(zip((1, 2), effects, strict=True)):
            x = candidate_x[arm] + (-bar_width / 2 if offset == 0 else bar_width / 2)
            hatch = "" if round_index == 1 else "//"
            effect_ax.bar(
                x,
                effect,
                width=bar_width,
                color=colors[arm],
                alpha=0.9,
                hatch=hatch,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            effect_ax.text(
                x,
                effect + (0.18 if effect >= 0 else -0.18),
                f"R{round_index} {effect:+.2f}%",
                ha="center",
                va="bottom" if effect >= 0 else "top",
                fontsize=8,
                weight="bold",
                color="#334155",
            )
    effect_ax.set_xticks([0.0, 1.0], ["Aopt", "HOT16"])
    effect_ax.set_ylabel("Latency effect vs time-interpolated A anchor (%) ↓")
    effect_ax.set_title("Both mapping effects reverse sign", loc="left", weight="bold")
    effect_ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    effect_ax.legend(loc="lower left", frameon=False, fontsize=8)
    effect_ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "A100 SXM80 end-to-end decode (DBO off): two balanced rounds",
        x=0.06,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.06,
        0.01,
        (
            "X=128, DP2×TP4×EP8, 8192 output tokens/run. "
            "A1/A2 are the same map. Sign reversal + effects inside the A/A floor "
            "⇒ no mapping effect is confirmed. DBO-on failed before measurement and is excluded."
        ),
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=(0.04, 0.07, 0.99, 0.92))
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return {"figure_png": png, "figure_svg": svg}


def write_outputs(analysis: Mapping[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "a100_balanced_summary.json"
    runs_path = output_dir / "a100_balanced_runs.csv"
    effects_path = output_dir / "a100_balanced_effects.csv"
    telemetry_path = output_dir / "a100_balanced_telemetry.csv"

    figures = plot_balanced_rounds(analysis, output_dir / "final" / "figures")
    compact = dict(analysis)
    compact_telemetry = dict(analysis["telemetry"])
    compact_telemetry["per_gpu"] = {
        "row_count": len(analysis["telemetry"]["per_gpu"]),
        "csv": telemetry_path.name,
    }
    compact["telemetry"] = compact_telemetry
    compact["figures"] = {key: str(value) for key, value in figures.items()}
    summary_path.write_text(json.dumps(compact, indent=2, sort_keys=True) + "\n")

    run_rows = []
    for row in analysis["runs"]:
        telemetry = row["telemetry"]
        run_rows.append(
            {
                "round": row["round"],
                "order_index": row["order_index"],
                "arm": row["arm"],
                "source": row["source"],
                "measured_start_utc": row["measured_start_utc"],
                "measured_end_utc": row["measured_end_utc"],
                "rank_max_seconds": row["rank_max_seconds"],
                "tokens_per_second": row["tokens_per_second"],
                **{f"ttft_{p}_seconds": row["ttft_seconds"][p] for p in PERCENTILES},
                **{f"tpot_{p}_seconds": row["tpot_seconds"][p] for p in PERCENTILES},
                "mean_a_anchor_seconds": row["mean_a_anchor_seconds"],
                "linear_a_anchor_seconds": row["linear_a_anchor_seconds"],
                "linear_a_anchor_position": row["linear_a_anchor_position"],
                "latency_ratio_vs_mean_a": row["latency_ratio_vs_mean_a"],
                "throughput_ratio_vs_mean_a": row["throughput_ratio_vs_mean_a"],
                "latency_ratio_vs_linear_a": row["latency_ratio_vs_linear_a"],
                "throughput_ratio_vs_linear_a": row["throughput_ratio_vs_linear_a"],
                "prefix_cache_minimum": row["prefix_cache_hit_fraction"]["minimum"],
                "prefix_cache_maximum": row["prefix_cache_hit_fraction"]["maximum"],
                "artifact_gate_passed": row["artifact_gates"]["passed"],
                "telemetry_sample_count": telemetry["sample_count"],
                "graphics_clock_min_mhz": telemetry["graphics_clock_mhz"]["minimum"],
                "graphics_clock_mean_mhz": telemetry["graphics_clock_mhz"]["mean"],
                "graphics_clock_max_mhz": telemetry["graphics_clock_mhz"]["maximum"],
                "memory_clock_min_mhz": telemetry["memory_clock_mhz"]["minimum"],
                "memory_clock_max_mhz": telemetry["memory_clock_mhz"]["maximum"],
                "temperature_max_c": telemetry["temperature_c"]["maximum"],
                "power_mean_w": telemetry["power_w"]["mean"],
                "power_max_w": telemetry["power_w"]["maximum"],
                "clock_event_reason_masks": _format_masks(telemetry["reason_masks"]),
                "non_idle_reason_sample_count": telemetry["non_idle_reason_sample_count"],
                "telemetry_gate_passed": telemetry["gate_passed"],
            }
        )
    _write_csv(runs_path, run_rows, list(run_rows[0]))

    effect_rows = []
    for arm in CANDIDATE_ARMS:
        value = analysis["combined_effects"][arm]
        effect_rows.append(
            {
                "arm": arm,
                "raw_geometric_rank_max_seconds": value["raw_geometric"]["rank_max_seconds"],
                "raw_geometric_tokens_per_second": value["raw_geometric"]["tokens_per_second"],
                "mean_a_round_latency_ratios": ";".join(
                    str(sample) for sample in value["mean_a"]["round_latency_ratios"]
                ),
                "mean_a_geometric_latency_ratio": value["mean_a"]["geometric_latency_ratio"],
                "mean_a_latency_effect_percent": value["mean_a"]["latency_effect_percent"],
                "mean_a_sign_reversal": value["mean_a"]["sign_reversal"],
                "mean_a_confirmed": value["mean_a"]["confirmed"],
                "mean_a_decision": value["mean_a"]["decision"],
                "linear_a_round_latency_ratios": ";".join(
                    str(sample) for sample in value["linear_a"]["round_latency_ratios"]
                ),
                "linear_a_geometric_latency_ratio": value["linear_a"]["geometric_latency_ratio"],
                "linear_a_latency_effect_percent": value["linear_a"]["latency_effect_percent"],
                "linear_a_throughput_effect_percent": value["linear_a"][
                    "throughput_effect_percent"
                ],
                "linear_a_sign_reversal": value["linear_a"]["sign_reversal"],
                "linear_a_exceeds_anchor_drift_floor": value["linear_a"][
                    "exceeds_anchor_drift_floor"
                ],
                "linear_a_confirmed": value["linear_a"]["confirmed"],
                "linear_a_decision": value["linear_a"]["decision"],
                "linear_a_no_confirmation_reasons": ";".join(
                    value["linear_a"]["no_confirmation_reasons"]
                ),
                "anchor_drift_floor_log_abs": analysis["confirmation"][
                    "anchor_drift_floor_log_abs"
                ],
                "source_artifacts_conclusions_allowed": analysis["confirmation"][
                    "source_artifacts_conclusions_allowed"
                ],
            }
        )
    _write_csv(effects_path, effect_rows, list(effect_rows[0]))

    telemetry_rows = []
    for row in analysis["telemetry"]["per_gpu"]:
        telemetry_rows.append(
            {
                "round": row["round"],
                "arm": row["arm"],
                "gpu": row["gpu"],
                "sample_count": row["sample_count"],
                "first_sample_utc": row["first_sample_utc"],
                "last_sample_utc": row["last_sample_utc"],
                "first_sample_offset_seconds": row["first_sample_offset_seconds"],
                "last_sample_offset_seconds": row["last_sample_offset_seconds"],
                "maximum_sample_gap_seconds": row["maximum_sample_gap_seconds"],
                "cadence_gate_passed": row["cadence_gate_passed"],
                "gpu_utilization_min_percent": row["gpu_utilization_percent"]["minimum"],
                "gpu_utilization_mean_percent": row["gpu_utilization_percent"]["mean"],
                "gpu_utilization_max_percent": row["gpu_utilization_percent"]["maximum"],
                "graphics_clock_min_mhz": row["graphics_clock_mhz"]["minimum"],
                "graphics_clock_mean_mhz": row["graphics_clock_mhz"]["mean"],
                "graphics_clock_max_mhz": row["graphics_clock_mhz"]["maximum"],
                "memory_clock_min_mhz": row["memory_clock_mhz"]["minimum"],
                "memory_clock_max_mhz": row["memory_clock_mhz"]["maximum"],
                "temperature_min_c": row["temperature_c"]["minimum"],
                "temperature_mean_c": row["temperature_c"]["mean"],
                "temperature_max_c": row["temperature_c"]["maximum"],
                "power_min_w": row["power_w"]["minimum"],
                "power_mean_w": row["power_w"]["mean"],
                "power_max_w": row["power_w"]["maximum"],
                "clock_event_reason_masks": _format_masks(row["reason_masks"]),
                "non_idle_reason_sample_count": row["non_idle_reason_sample_count"],
            }
        )
    _write_csv(telemetry_path, telemetry_rows, list(telemetry_rows[0]))
    return {
        "summary_json": summary_path,
        "runs_csv": runs_path,
        "effects_csv": effects_path,
        "telemetry_csv": telemetry_path,
        **figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_result = Path(__file__).with_name("results") / "a100_sxm80_20260717_live"
    parser.add_argument("--result-dir", type=Path, default=default_result)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--dbo-failure-log", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--report-figure-dir",
        type=Path,
        help="also render fig06 into the final report's figure directory",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit nonzero if a DBO-off artifact or telemetry integrity gate fails",
    )
    args = parser.parse_args(argv)
    analysis = analyze_result_directory(
        args.result_dir,
        snapshot_dir=args.snapshot_dir,
        telemetry_path=args.telemetry,
        failure_log=args.dbo_failure_log,
    )
    outputs = write_outputs(analysis, args.output_dir or args.result_dir)
    if args.report_figure_dir is not None:
        report_figures = plot_balanced_rounds(analysis, args.report_figure_dir)
        outputs.update(
            {
                "report_figure_png": report_figures["figure_png"],
                "report_figure_svg": report_figures["figure_svg"],
            }
        )
    print(
        json.dumps(
            {
                "integrity_gates": analysis["integrity_gates"],
                "a_anchor_drift": analysis["a_anchor_drift"],
                "combined_effects": analysis["combined_effects"],
                "dbo_on_failure": analysis["dbo_on_failure"],
                "outputs": {key: str(value) for key, value in outputs.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    if args.strict and not analysis["integrity_gates"]["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
