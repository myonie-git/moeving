"""Summarize and plot the 2024-11-06 chronological decode validation runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _plt():
    """matplotlib is optional (``moeving[dev]``); imported when a figure is drawn."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arm_speed(run: dict, arm: dict) -> float:
    expected_tokens = int(run["plan"]["total_output_tokens"])
    request_rows = arm["request_metrics"]["per_request"]
    actual_tokens = sum(int(row["output_tokens"]) for row in request_rows)
    if actual_tokens != expected_tokens:
        raise ValueError(
            f"{arm['arm']} request rows contain {actual_tokens} tokens, expected {expected_tokens}"
        )
    measured_seconds = float(arm["measured_seconds"])
    if measured_seconds <= 0:
        raise ValueError(f"{arm['arm']} has non-positive measured_seconds")
    recomputed = actual_tokens / measured_seconds
    stored = float(arm["output_tokens_per_second"])
    if not math.isclose(recomputed, stored, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"{arm['arm']} stored throughput {stored} differs from RAW timing {recomputed}"
        )
    return recomputed


def _ratio_series(run: dict) -> tuple[str, dict[str, list[float]]]:
    hot_arm = run.get("adversarial_arm", "HOT16")
    ratios = {"A2/A1": [], "Aopt/A": [], f"{hot_arm}/A": []}
    for round_row in run["rounds"]:
        speeds = {arm["arm"]: _arm_speed(run, arm) for arm in round_row["arms"]}
        baseline = math.sqrt(speeds["A1"] * speeds["A2"])
        ratios["A2/A1"].append(speeds["A2"] / speeds["A1"])
        ratios["Aopt/A"].append(speeds["Aopt"] / baseline)
        ratios[f"{hot_arm}/A"].append(speeds[hot_arm] / baseline)
    return hot_arm, ratios


def _stats(values: list[float]) -> dict[str, float | list[float]]:
    array = np.asarray(values, dtype=np.float64)
    q1, median, q3 = np.percentile(array, [25, 50, 75])
    return {
        "values": values,
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr_width": float(q3 - q1),
    }


def compare_route_loads(
    actual_routes: np.ndarray,
    expected_routes: np.ndarray,
    *,
    experts: int,
) -> dict[str, float | int | list[int] | str]:
    """Recompute route agreement and aggregate-load similarity from RAW arrays."""
    actual = np.asarray(actual_routes, dtype=np.int64)
    expected = np.asarray(expected_routes, dtype=np.int64)
    if actual.shape != expected.shape or actual.ndim != 4:
        raise ValueError(
            "actual and expected routes must have the same [step,slot,layer,topk] shape"
        )
    if actual.size == 0 or actual.min() < 0 or expected.min() < 0:
        raise ValueError("route arrays must be non-empty and contain non-negative expert IDs")
    if actual.max() >= experts or expected.max() >= experts:
        raise ValueError(f"route array contains an expert ID outside [0,{experts})")

    layers = actual.shape[2]
    actual_loads = np.stack(
        [np.bincount(actual[:, :, layer, :].ravel(), minlength=experts) for layer in range(layers)]
    )
    expected_loads = np.stack(
        [
            np.bincount(expected[:, :, layer, :].ravel(), minlength=experts)
            for layer in range(layers)
        ]
    )
    flat_actual = actual_loads.ravel().astype(np.float64)
    flat_expected = expected_loads.ravel().astype(np.float64)
    pearson = float(np.corrcoef(flat_actual, flat_expected)[0, 1])
    spearman = float(
        _pandas().Series(flat_actual).corr(_pandas().Series(flat_expected), method="spearman")
    )

    actual_distribution = actual_loads / actual_loads.sum(axis=1, keepdims=True)
    expected_distribution = expected_loads / expected_loads.sum(axis=1, keepdims=True)
    tv_by_layer = 0.5 * np.abs(actual_distribution - expected_distribution).sum(axis=1)

    actual_sorted = np.sort(actual, axis=-1)
    expected_sorted = np.sort(expected, axis=-1)
    same_set = np.all(actual_sorted == expected_sorted, axis=-1)
    intersection = np.empty(same_set.shape, dtype=np.int16)
    for index in np.ndindex(same_set.shape):
        intersection[index] = len(
            set(actual_sorted[index].tolist()) & set(expected_sorted[index].tolist())
        )
    changed_intersection = intersection[~same_set]
    topk = actual.shape[-1]

    top_n = min(16, experts)
    hot_overlap = []
    for layer in range(layers):
        # Resolve count ties by ascending expert ID so the overlap metric is
        # deterministic across NumPy sorting implementations.
        actual_hot = set(
            np.argsort(-actual_loads[layer], kind="stable")[:top_n].tolist()
        )
        expected_hot = set(
            np.argsort(-expected_loads[layer], kind="stable")[:top_n].tolist()
        )
        hot_overlap.append(len(actual_hot & expected_hot) / top_n)

    return {
        "shape": list(actual.shape),
        "experts": experts,
        "actual_normalized_sha256": hashlib.sha256(
            np.ascontiguousarray(actual).tobytes()
        ).hexdigest(),
        "expected_normalized_sha256": hashlib.sha256(
            np.ascontiguousarray(expected).tobytes()
        ).hexdigest(),
        "ordered_expert_id_match_fraction": float(np.mean(actual == expected)),
        "topk_set_match_fraction": float(same_set.mean()),
        "changed_set_rows": int((~same_set).sum()),
        "changed_rows_sharing_topk_minus_one_fraction": (
            float(np.mean(changed_intersection == topk - 1))
            if changed_intersection.size
            else 1.0
        ),
        "aggregate_load_pearson": pearson,
        "aggregate_load_spearman": spearman,
        "layer_distribution_tv_median": float(np.median(tv_by_layer)),
        "layer_distribution_tv_mean": float(np.mean(tv_by_layer)),
        "top_hot_expert_overlap_mean": float(np.mean(hot_overlap)),
        "top_hot_expert_count": top_n,
        "top_hot_expert_tie_break": "expert_id_ascending",
        "mean_abs_layer_expert_count_difference": float(
            np.mean(np.abs(actual_loads - expected_loads))
        ),
    }


def _plot_ratios(runs: list[tuple[str, dict]], output: Path) -> None:
    plt = _plt()
    figure, axes = plt.subplots(1, len(runs), figsize=(12, 4), sharey=True)
    if len(runs) == 1:
        axes = [axes]
    colors = ["#4C78A8", "#59A14F", "#E15759"]
    for axis, (label, run) in zip(axes, runs, strict=True):
        _, ratios = _ratio_series(run)
        rounds = np.arange(len(run["rounds"]))
        for color, (name, values) in zip(colors, ratios.items(), strict=True):
            axis.plot(rounds, values, marker="o", linewidth=1.4, color=color, label=name)
            axis.axhline(np.median(values), color=color, linestyle=":", alpha=0.65)
        axis.axhline(1.0, color="black", linewidth=1)
        axis.set_title(label)
        axis.set_xlabel("measured round")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("throughput ratio (>1 is faster)")
    axes[-1].legend(fontsize=8, loc="best")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_proxy_vs_measured(
    hot16: dict,
    hot32: dict,
    ledger: dict,
    output: Path,
) -> None:
    plt = _plt()
    _, hot16_ratios = _ratio_series(hot16)
    _, hot32_ratios = _ratio_series(hot32)
    arms = ["Aopt", "HOT16", "HOT32"]
    hard = [
        ledger["arms"]["W4_Aopttrue64"]["hard_gate_ratio_vs_A"],
        ledger["arms"]["W4_HOT16"]["hard_gate_ratio_vs_A"],
        ledger["arms"]["W4_HOT32"]["hard_gate_ratio_vs_A"],
    ]
    free = [
        ledger["arms"]["W4_Aopttrue64"]["free_run_ratio_vs_A"],
        ledger["arms"]["W4_HOT16"]["free_run_ratio_vs_A"],
        ledger["arms"]["W4_HOT32"]["free_run_ratio_vs_A"],
    ]
    measured = [
        np.median(hot16_ratios["Aopt/A"] + hot32_ratios["Aopt/A"]),
        np.median(hot16_ratios["HOT16/A"]),
        np.median(hot32_ratios["HOT32/A"]),
    ]

    x = np.arange(len(arms))
    width = 0.24
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(x - width, hard, width, label="tile hard-gate proxy", color="#4C78A8")
    axis.bar(x, free, width, label="tile free-run proxy", color="#F28E2B")
    axis.bar(x + width, measured, width, label="measured E2E throughput", color="#59A14F")
    axis.axhline(1.0, color="black", linewidth=1)
    axis.set_xticks(x, arms)
    axis.set_ylabel("ratio versus A (>1 is faster)")
    axis.set_title("Tile proxy vs observed full decode (A/A gate failed)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _pandas():
    import pandas as pd

    return pd


def _numeric(series):
    return series.astype(str).str.extract(r"([0-9.]+)")[0].astype(float)


def _plot_a2_stall(run: dict, telemetry_path: Path, output: Path) -> None:
    plt = _plt()
    pd = _pandas()
    telemetry = pd.read_csv(telemetry_path, skipinitialspace=True)
    telemetry.columns = [
        "timestamp",
        "gpu",
        "temperature",
        "clock",
        "memory_clock",
        "power",
        "utilization",
        "memory",
        "reason",
    ]
    telemetry["unix"] = (
        pd.to_datetime(telemetry["timestamp"])
        .dt.tz_localize("Asia/Singapore")
        .astype("int64")
        / 1e9
    )
    for field in ("clock", "power", "utilization"):
        telemetry[field] = _numeric(telemetry[field])

    outlier = next(
        arm
        for round_row in run["rounds"]
        if round_row["round"] == 1
        for arm in round_row["arms"]
        if arm["arm"] == "A2"
    )
    start = float(outlier["measured_start_unix_seconds"])
    end = float(outlier["measured_end_unix_seconds"])
    window = telemetry[
        (telemetry["gpu"] < 4)
        & (telemetry["unix"] >= start - 0.25)
        & (telemetry["unix"] <= end + 0.25)
    ].copy()
    window["relative_seconds"] = window["unix"] - start

    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for gpu, frame in window.groupby("gpu"):
        axes[0].plot(
            frame["relative_seconds"],
            frame["utilization"],
            marker=".",
            linewidth=1,
            label=f"GPU{gpu}",
        )
        axes[1].plot(
            frame["relative_seconds"],
            frame["clock"],
            marker=".",
            linewidth=1,
            label=f"GPU{gpu}",
        )
    for axis in axes:
        axis.axvline(0, color="black", linewidth=1)
        axis.axvline(end - start, color="black", linewidth=1)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("GPU utilization (%)")
    axes[0].set_title("6.02 s A2 outlier: common-mode idle gap, not clock throttling")
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].set_ylabel("SM clock (MHz)")
    axes[1].set_xlabel("seconds from measured-arm start")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hot16-run", type=Path, required=True)
    parser.add_argument("--hot32-run", type=Path, required=True)
    parser.add_argument("--hot16-telemetry", type=Path, required=True)
    parser.add_argument("--hot32-telemetry", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--expected-route", type=Path)
    parser.add_argument("--actual-route", type=Path)
    parser.add_argument("--route-window-start", type=int, default=256)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if (args.expected_route is None) != (args.actual_route is None):
        parser.error("--expected-route and --actual-route must be supplied together")

    hot16 = _load(args.hot16_run)
    hot32 = _load(args.hot32_run)
    ledger = _load(args.ledger)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for label, run in (("HOT16 run", hot16), ("HOT32 run", hot32)):
        hot_arm, ratios = _ratio_series(run)
        summary[label] = {
            "adversarial_arm": hot_arm,
            "ratios": {name: _stats(values) for name, values in ratios.items()},
        }
    summary["sources"] = {
        name: {"path": str(path.resolve()), "sha256": _file_sha256(path)}
        for name, path in {
            "hot16_run": args.hot16_run,
            "hot32_run": args.hot32_run,
            "hot16_telemetry": args.hot16_telemetry,
            "hot32_telemetry": args.hot32_telemetry,
            "map_ledger": args.ledger,
        }.items()
    }
    if args.expected_route is not None:
        ledger_trace = ledger.get("trace")
        if not isinstance(ledger_trace, dict):
            raise ValueError("map ledger does not bind its input route trace")
        ledger_trace_path = Path(ledger_trace["path"]).resolve()
        if ledger_trace_path != args.actual_route.resolve():
            raise ValueError(
                f"map ledger trace {ledger_trace_path} is not the supplied actual route "
                f"{args.actual_route.resolve()}"
            )
        if _file_sha256(ledger_trace_path) != ledger_trace["sha256"]:
            raise ValueError("map ledger input trace SHA256 no longer matches its file")
        actual_routes = np.load(args.actual_route, allow_pickle=False)
        expected_all = np.load(args.expected_route, mmap_mode="r", allow_pickle=False)
        stop = args.route_window_start + actual_routes.shape[0]
        if args.route_window_start < 0 or stop > expected_all.shape[0]:
            raise ValueError("actual route window lies outside the expected route trace")
        summary["route_comparison"] = compare_route_loads(
            actual_routes,
            expected_all[args.route_window_start:stop],
            experts=args.experts,
        )
        summary["sources"]["expected_route"] = {
            "path": str(args.expected_route.resolve()),
            "sha256": _file_sha256(args.expected_route),
        }
        summary["sources"]["actual_route"] = {
            "path": str(args.actual_route.resolve()),
            "sha256": _file_sha256(args.actual_route),
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    _plot_ratios(
        [("HOT16 run", hot16), ("HOT32 run", hot32)],
        args.output_dir / "round_ratios.png",
    )
    _plot_proxy_vs_measured(
        hot16,
        hot32,
        ledger,
        args.output_dir / "proxy_vs_e2e.png",
    )
    _plot_a2_stall(
        hot16,
        args.hot16_telemetry,
        args.output_dir / "a2_common_mode_stall.png",
    )
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
