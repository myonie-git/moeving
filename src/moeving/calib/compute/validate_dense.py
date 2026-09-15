"""Out-of-sample validation of a card profile on the dense per-expert sweep.

The dense sweep (``bench_fused018_dense``) measures one shape at fixed touched
expert counts while the tokens per expert grow in steps fine enough to resolve
every tile boundary.  Those cells are never pooled into the fit, so every point
is out of sample.  The profile is evaluated at exactly the measured
tokens-per-expert values with the full pipeline (config selection by received
rows, tiles, waves, floor, overhead), and the gate compares the absolute
relative error distribution against thresholds.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moeving.calib.compute.fit_wave import FIT_RATIOS, RATIO_CAL, load_rows, t_of
from moeving.calib.compute.pool import load_jsonl
from moeving.calib.compute.shapes import DEFAULT_SHAPES, Shape, shape_table
from moeving.evaluator.compute.fused_wave import predict_fused_vllm018_wave_rank

DEFAULT_SHAPE = "qwen235b"
DEFAULT_KS = (8, 32)


@dataclass(frozen=True)
class DenseGate:
    """Acceptance thresholds on the absolute relative error (percent)."""

    median_pct: float = 5.0
    p90_pct: float = 12.0
    min_points: int = 50


@dataclass
class DenseStats:
    card: str
    shape: str
    K: int
    n: int
    plateau_tflops: float
    median_abs_err_pct: float
    p90_abs_err_pct: float
    max_abs_err_pct: float
    signed_median_pct: float
    max_adjacent_drop_measured_pct: float
    max_adjacent_drop_model_pct: float
    points: list[dict[str, Any]] = field(default_factory=list)

    def passes(self, gate: DenseGate) -> bool:
        return self.n >= gate.min_points and self.median_abs_err_pct <= gate.median_pct and self.p90_abs_err_pct <= gate.p90_pct

    def summary(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "points"}


def uniform_counts(k: int, total: int) -> list[int]:
    base = total // k
    counts = [base] * k
    for j in range(total - base * k):
        counts[j] += 1
    return counts


def load_dense(results: str | Path, dense_tag: str, shape: str, K: int, *, ratio: float = RATIO_CAL) -> list[tuple[int, float]]:
    """``[(A, seconds)]`` of the dense sweep cells for one shape and K."""

    path = Path(results) / f"{dense_tag}fused018_dense_time.jsonl"
    if not path.exists():
        return []
    out = []
    for r in load_jsonl(path):
        if r.get("shape") == shape and r.get("exp") == "dense" and r["K"] == K and r["elocal"] == K and r["dist"] == "uniform" and r["ratio"] == ratio:
            out.append((int(r["A"]), t_of(r)))
    return sorted(out)


def _max_adjacent_drop(x: np.ndarray, y: np.ndarray) -> float:
    mask = x >= 16
    if mask.sum() <= 2:
        return float("nan")
    ys = y[mask]
    return float(np.max(np.abs(np.diff(ys) / ys[:-1]))) * 100


def dense_stats(
    *,
    card: str,
    profile: str | Path,
    results: str | Path,
    data_tag: str,
    dense_tag: str | None = None,
    shape: str = DEFAULT_SHAPE,
    K: int = 32,
    shapes: Sequence[Shape] = DEFAULT_SHAPES,
    ratio: float = RATIO_CAL,
) -> DenseStats | None:
    """Score the dense sweep of one (shape, K) with ``profile``; ``None`` if no data."""

    dense_tag = dense_tag or data_tag
    geometry = shape_table(shapes)[shape]
    dense = load_dense(results, dense_tag, shape, K, ratio=ratio)
    if not dense:
        return None
    fpa = 6.0 * geometry.hidden * geometry.inter
    pool = [r for r in load_rows(results, data_tag) if r["shape"] == shape and r["dist"] == "uniform" and r["elocal"] == r["K"]]
    plateau = max([fpa * r["A"] / t_of(r) for r in pool] + [fpa * A / t for A, t in dense])
    xm = np.array([A / K for A, _ in dense], float)
    ym = np.array([fpa * A / t / plateau * 100 for A, t in dense], float)
    yp, errs, points = [], [], []
    for A, t in dense:
        prediction = predict_fused_vllm018_wave_rank(
            card,
            shape,
            uniform_counts(K, A),
            received_rows=max(1, math.ceil(A / ratio)),
            resident_slots=K,
            profile=profile,
        )
        ns = float(prediction.service_ns)
        yp.append(fpa * A / (ns * 1e-9) / plateau * 100)
        errs.append((ns * 1e-9 / t - 1) * 100)
        points.append(
            {
                "card": card,
                "K": K,
                "tokens_per_expert": A / K,
                "A": A,
                "measured_us": t * 1e6,
                "predicted_us": ns / 1e3,
                "measured_eff_pct": float(ym[len(yp) - 1]),
                "predicted_eff_pct": float(yp[-1]),
                "err_pct": errs[-1],
            }
        )
    yp_a = np.array(yp, float)
    ae = np.abs(np.array(errs, float))
    return DenseStats(
        card=card,
        shape=shape,
        K=K,
        n=len(dense),
        plateau_tflops=round(plateau / 1e12, 1),
        median_abs_err_pct=round(float(np.median(ae)), 2),
        p90_abs_err_pct=round(float(np.percentile(ae, 90)), 2),
        max_abs_err_pct=round(float(ae.max()), 1),
        signed_median_pct=round(float(np.median(errs)), 2),
        max_adjacent_drop_measured_pct=round(_max_adjacent_drop(xm, ym), 1),
        max_adjacent_drop_model_pct=round(_max_adjacent_drop(xm, yp_a), 1),
        points=points,
    )


def validate_card(
    *,
    card: str,
    profile: str | Path,
    results: str | Path,
    data_tag: str,
    dense_tag: str | None = None,
    shape: str = DEFAULT_SHAPE,
    ks: Sequence[int] = DEFAULT_KS,
    gate: DenseGate = DenseGate(),
    shapes: Sequence[Shape] = DEFAULT_SHAPES,
) -> dict[str, Any]:
    """Dense gate verdict for one card: ``{"passed": bool, "stats": [...], "gate": {...}}``."""

    stats = []
    for K in ks:
        result = dense_stats(card=card, profile=profile, results=results, data_tag=data_tag, dense_tag=dense_tag, shape=shape, K=K, shapes=shapes)
        if result is not None:
            stats.append(result)
    passed = bool(stats) and all(s.passes(gate) for s in stats)
    return {
        "passed": passed,
        "gate": gate.__dict__,
        "stats": [s.summary() for s in stats],
        "reason": None if passed else ("no dense sweep data" if not stats else "error above threshold"),
    }


def write_points_csv(path: str | Path, stats: Sequence[DenseStats]) -> Path:
    import csv

    target = Path(path)
    rows = [p for s in stats for p in s.points]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["card"])
        writer.writeheader()
        writer.writerows(rows)
    return target


def dump_report(path: str | Path, verdicts: dict[str, dict[str, Any]]) -> Path:
    target = Path(path)
    target.write_text(json.dumps(verdicts, indent=1) + "\n", encoding="utf-8")
    return target


__all__ = [
    "DEFAULT_KS",
    "DEFAULT_SHAPE",
    "FIT_RATIOS",
    "DenseGate",
    "DenseStats",
    "dense_stats",
    "dump_report",
    "load_dense",
    "uniform_counts",
    "validate_card",
    "write_points_csv",
]
