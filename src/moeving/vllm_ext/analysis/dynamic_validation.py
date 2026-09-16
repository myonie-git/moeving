"""Audit and visualize the strict dynamic WildChat decode validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from moeving.vllm_ext.analysis.local_validation import (
    _file_sha256,
    _ratio_series,
    _stats,
)


def _event_rows(step_audit: list[dict]) -> list[dict]:
    return [
        {
            "logical_step": int(row["logical_step"]),
            "active_before": int(row["active_before"]),
            "finished_plan_indices": [int(value) for value in row["finished_plan_indices"]],
            "refilled_plan_indices": [int(value) for value in row["refilled_plan_indices"]],
            "active_after_refill": int(row["active_after_refill"]),
        }
        for row in step_audit
    ]


def _event_sha256(step_audit: list[dict]) -> str:
    encoded = json.dumps(
        _event_rows(step_audit), separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _request_metric_p50(arm: dict, field: str) -> float:
    values = [
        float(row[field])
        for row in arm["request_metrics"]["per_request"]
        if field in row
    ]
    if not values:
        raise ValueError(f"arm {arm['arm']} has no {field} samples")
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _audit_worst_hot_round(run: dict, hot_arm: str, ratios: dict) -> dict:
    """Describe the worst adversarial round without silently deleting it."""
    hot_ratios = np.asarray(ratios[f"{hot_arm}/A"], dtype=np.float64)
    worst_offset = int(np.argmin(hot_ratios))
    worst_round = run["rounds"][worst_offset]
    arms = {row["arm"]: row for row in worst_round["arms"]}
    worst = arms[hot_arm]
    ratio = float(hot_ratios[worst_offset])

    step_totals = {
        name: sum(float(row["engine_step_seconds"]) for row in arm["dynamic_step_audit"])
        for name, arm in arms.items()
    }
    baseline_step_seconds = math.sqrt(step_totals["A1"] * step_totals["A2"])

    def metric_ratio(field: str) -> float:
        baseline = math.sqrt(
            _request_metric_p50(arms["A1"], field)
            * _request_metric_p50(arms["A2"], field)
        )
        return _request_metric_p50(worst, field) / baseline

    reference_steps = np.asarray(
        [
            [float(step["engine_step_seconds"]) for step in row["dynamic_step_audit"]]
            for offset, round_row in enumerate(run["rounds"])
            if offset != worst_offset
            for row in round_row["arms"]
            if row["arm"] == hot_arm
        ],
        dtype=np.float64,
    )
    worst_steps = np.asarray(
        [float(step["engine_step_seconds"]) for step in worst["dynamic_step_audit"]],
        dtype=np.float64,
    )
    extra_vs_other_round_step_median = float(
        np.sum(worst_steps - np.median(reference_steps, axis=0))
    )

    q1 = float(np.percentile(hot_ratios, 25))
    q3 = float(np.percentile(hot_ratios, 75))
    lower_fence = q1 - 1.5 * (q3 - q1)
    retained = np.delete(hot_ratios, worst_offset)
    return {
        "arm": hot_arm,
        "round": int(worst_round["round"]),
        "throughput_ratio": ratio,
        "throughput_change_fraction": ratio - 1.0,
        "wall_time_ratio": 1.0 / ratio,
        "aggregate_step_time_ratio": baseline_step_seconds / step_totals[hot_arm],
        "tpot_p50_ratio": metric_ratio("mean_tpot_seconds"),
        "ttft_p50_ratio": metric_ratio("first_token_latency_seconds"),
        "extra_step_seconds_vs_other_hot_round_median": (
            extra_vs_other_round_step_median
        ),
        "tukey_lower_fence": lower_fence,
        "is_tukey_low_outlier": ratio < lower_fence,
        "posthoc_without_worst": {
            "rounds": int(retained.size),
            "median": float(np.median(retained)),
            "mean": float(np.mean(retained)),
            "rounds_below_A": int(np.sum(retained < 1.0)),
        },
    }


def summarize_dynamic_run(run: dict, ledger: dict, route_audit: dict) -> dict:
    """Recompute conclusions from raw arm timings and strict schedule events."""
    if run.get("status") != "complete":
        raise ValueError("dynamic performance run is not complete")
    hot_arm, ratios = _ratio_series(run)
    ratio_stats = {name: _stats(values) for name, values in ratios.items()}
    aa = ratio_stats["A2/A1"]
    recomputed_aa_pass = (
        abs(float(aa["median"]) - 1.0) <= 0.01
        and float(aa["iqr_width"]) <= 0.02
    )
    if recomputed_aa_pass != bool(run["performance_gate"]["passed"]):
        raise ValueError("stored performance gate differs from raw A/A timing")

    formal_arms = [arm for row in run["rounds"] for arm in row["arms"]]
    schedule_hashes = {
        str(arm["dynamic_schedule"]["event_sha256"]) for arm in formal_arms
    }
    if schedule_hashes != {str(run["schedule_gate"]["event_sha256"])}:
        raise ValueError("formal arms do not share one dynamic schedule signature")
    strict_event_hash = _event_sha256(route_audit["dynamic_step_audit"])
    if strict_event_hash not in schedule_hashes:
        raise ValueError("strict route audit and formal replay use different schedules")

    cache_vectors = {
        tuple(
            int(request["num_cached_tokens"])
            for request in arm["request_metrics"]["per_request"]
        )
        for arm in formal_arms
    }
    if len(cache_vectors) != 1:
        raise ValueError("per-request prefix-cache vectors differ across formal arms")
    if not all(
        gate.get("passed")
        for gate in (
            run["schedule_gate"],
            run["cache_gate"],
            run["telemetry_gate"],
        )
    ):
        raise ValueError("one of schedule/cache/telemetry gates failed")

    proxies = {
        "Aopt": {
            "hard_gate": float(ledger["arms"]["W4_Aopttrue64"]["hard_gate_ratio_vs_A"]),
            "free_run": float(ledger["arms"]["W4_Aopttrue64"]["free_run_ratio_vs_A"]),
        },
        hot_arm: {
            "hard_gate": float(ledger["arms"][f"W4_{hot_arm}"]["hard_gate_ratio_vs_A"]),
            "free_run": float(ledger["arms"][f"W4_{hot_arm}"]["free_run_ratio_vs_A"]),
        },
    }
    baseline_speeds = []
    for round_row in run["rounds"]:
        speeds = {
            arm["arm"]: int(run["plan"]["total_output_tokens"])
            / float(arm["measured_seconds"])
            for arm in round_row["arms"]
        }
        baseline_speeds.append(math.sqrt(speeds["A1"] * speeds["A2"]))

    return {
        "conclusions_allowed": bool(run["conclusions_allowed"]),
        "rounds": len(run["rounds"]),
        "formal_arms": len(formal_arms),
        "plan": run["plan"],
        "ratio_stats": ratio_stats,
        "rounds_faster_than_A": {
            name: sum(value > 1.0 for value in values)
            for name, values in ratios.items()
            if name != "A2/A1"
        },
        "baseline_output_tokens_per_second": _stats(baseline_speeds),
        "tile_proxies": proxies,
        "worst_hot_round": _audit_worst_hot_round(run, hot_arm, ratios),
        "schedule": {
            "strict_route_audit_event_sha256": strict_event_hash,
            "formal_event_sha256": next(iter(schedule_hashes)),
            "logical_steps": len(route_audit["dynamic_step_audit"]),
            "total_emissions": sum(
                int(row["emitted"]) for row in route_audit["dynamic_step_audit"]
            ),
            "total_refills": sum(
                len(row["refilled_plan_indices"])
                for row in route_audit["dynamic_step_audit"]
            ),
        },
        "route_reuse": {
            "old_capture_ordered_id_mismatch_fraction": float(
                route_audit["route_audit"]["mismatch_fraction"]
            ),
            "old_capture_topk_set_mismatch_fraction": float(
                route_audit["route_audit"]["topk_set_mismatch_fraction"]
            ),
            "live_route_path": route_audit["actual_route_output"],
        },
        "gates": {
            "performance": run["performance_gate"],
            "schedule": run["schedule_gate"],
            "cache": run["cache_gate"],
            "telemetry": run["telemetry_gate"],
        },
    }


def _plot_round_ratios(run: dict, output: Path) -> None:
    _, ratios = _ratio_series(run)
    colors = {"A2/A1": "#4C78A8", "Aopt/A": "#59A14F", "HOT32/A": "#E15759"}
    figure, axis = plt.subplots(figsize=(9, 4.8))
    rounds = np.arange(len(run["rounds"]))
    for name, values in ratios.items():
        axis.plot(
            rounds,
            values,
            marker="o",
            linewidth=1.5,
            color=colors.get(name),
            label=f"{name} (median={np.median(values):.4f})",
        )
    axis.axhline(1.0, color="black", linewidth=1)
    axis.set_xlabel("paired measured round")
    axis.set_ylabel("throughput ratio (>1 is faster)")
    axis.set_title("Strict dynamic c-batch: paired end-to-end decode ratios")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_proxy(summary: dict, output: Path) -> None:
    arms = ["Aopt", "HOT32"]
    hard = [summary["tile_proxies"][arm]["hard_gate"] for arm in arms]
    free = [summary["tile_proxies"][arm]["free_run"] for arm in arms]
    measured_stats = [summary["ratio_stats"][f"{arm}/A"] for arm in arms]
    measured = [float(row["median"]) for row in measured_stats]
    errors = np.asarray(
        [
            [
                value - float(row["q1"])
                for value, row in zip(measured, measured_stats, strict=True)
            ],
            [
                float(row["q3"]) - value
                for value, row in zip(measured, measured_stats, strict=True)
            ],
        ]
    )
    x = np.arange(len(arms))
    width = 0.24
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    axis.bar(x - width, hard, width, label="tile hard-gate proxy", color="#4C78A8")
    axis.bar(x, free, width, label="tile free-run proxy", color="#F28E2B")
    axis.bar(
        x + width,
        measured,
        width,
        yerr=errors,
        capsize=4,
        label="measured E2E median ± IQR",
        color="#59A14F",
    )
    axis.axhline(1.0, color="black", linewidth=1)
    axis.set_xticks(x, arms)
    axis.set_ylabel("ratio versus A (>1 is faster)")
    axis.set_title("Compute proxy and full-decode observation are different quantities")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_worst_round_steps(run: dict, output: Path) -> None:
    candidates = [
        (
            int(round_row["round"]),
            arm,
        )
        for round_row in run["rounds"]
        for arm in round_row["arms"]
        if arm["arm"] not in {"A1", "A2"}
    ]
    worst = min(candidates, key=lambda item: float(item[1]["output_tokens_per_second"]))
    round_index, worst_arm = worst
    round_row = next(row for row in run["rounds"] if int(row["round"]) == round_index)
    colors = {"A1": "#4C78A8", "A2": "#76B7B2", "Aopt": "#59A14F", "HOT32": "#E15759"}
    figure, axis = plt.subplots(figsize=(10, 5))
    for arm in round_row["arms"]:
        steps = arm["dynamic_step_audit"]
        axis.plot(
            [int(row["logical_step"]) for row in steps],
            [1000.0 * float(row["engine_step_seconds"]) for row in steps],
            linewidth=1.4,
            label=f"{arm['arm']} ({arm['measured_seconds']:.3f}s)",
            color=colors.get(arm["arm"]),
        )
    axis.set_xlabel("logical decode step")
    axis.set_ylabel("LLMEngine.step wall time (ms)")
    axis.set_title(
        f"Worst observed non-control arm: round {round_index} {worst_arm['arm']} "
        "(descriptive outlier, not a causal attribution)"
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_schedule(route_audit: dict, output: Path) -> None:
    audit = route_audit["dynamic_step_audit"]
    steps = np.asarray([int(row["logical_step"]) for row in audit])
    active = np.asarray([int(row["active_before"]) for row in audit])
    refills = np.asarray([len(row["refilled_plan_indices"]) for row in audit])
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(steps, active, color="#4C78A8", linewidth=2, label="active before step")
    axis.bar(steps, refills, color="#F28E2B", alpha=0.8, label="refills after step")
    axis.set_xlabel("logical decode step")
    axis.set_ylabel("request count")
    axis.set_title("Strict saturated c-batch audit: completion-triggered refills keep X=64")
    axis.set_ylim(0, 68)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--route-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    run = json.loads(args.run.read_text())
    ledger = json.loads(args.ledger.read_text())
    route_audit = json.loads(args.route_audit.read_text())
    workload_path = Path(run["workload"])
    if _file_sha256(workload_path) != run["workload_sha256"]:
        raise ValueError("formal run workload SHA256 no longer matches its file")
    live_route = Path(ledger["trace"]["path"])
    if _file_sha256(live_route) != ledger["trace"]["sha256"]:
        raise ValueError("map ledger live-route SHA256 no longer matches its file")

    summary = summarize_dynamic_run(run, ledger, route_audit)
    summary["sources"] = {
        name: {"path": str(path.resolve()), "sha256": _file_sha256(path)}
        for name, path in {
            "performance_run": args.run,
            "map_ledger": args.ledger,
            "strict_route_audit": args.route_audit,
            "workload": workload_path,
            "live_route": live_route,
        }.items()
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    _plot_round_ratios(run, args.output_dir / "dynamic_round_ratios.png")
    _plot_proxy(summary, args.output_dir / "dynamic_proxy_vs_e2e.png")
    _plot_worst_round_steps(run, args.output_dir / "dynamic_worst_round_steps.png")
    _plot_schedule(route_audit, args.output_dir / "dynamic_cbatch_schedule.png")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
