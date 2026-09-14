#!/usr/bin/env python
"""Re-score a frozen hardware-exam bundle with the MoEving evaluator.

Every question of an exam bundle ships the routed step (``trace_step.npy``),
one expert map per arm (``maps/<arm>.npy``) and the prediction the original
stack produced (``PREDICTIONS.csv``, ``J_ms``).  This script lowers the same
inputs through ``moeving.evaluator`` and reports the relative difference, so a
refactor can be proven number-preserving.

Usage::

    python tests/parity/exam_parity.py --bundle <dir> --platform a100_sxm_8x \
        [--x-max 4096] [--per-model 2] [--workers 16] [--out report.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

_G: dict = {}


def mapping_to_owners(mapping: np.ndarray, world_size: int) -> np.ndarray:
    """Exam maps list, per layer, the logical expert held by each physical slot."""

    layers, experts = mapping.shape
    inverse = np.empty_like(mapping)
    for layer in range(layers):
        inverse[layer, mapping[layer]] = np.arange(experts)
    return (inverse // (experts // world_size)).astype(np.int64)


def _init(platform_name: str) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from moeving.evaluator import Platform

    _G["platform"] = Platform.load(platform_name)


def _score_question(task: dict) -> dict:
    from moeving.evaluator import RoutedStepTrace

    platform = _G["platform"]
    qdir = Path(task["qdir"])
    started = time.perf_counter()
    arr = np.load(qdir / "trace_step.npy")
    routes = np.ascontiguousarray(np.transpose(arr[0], (1, 0, 2)), dtype=np.int64)
    spec = platform.model_spec(task["model"])
    trace = RoutedStepTrace(routes, num_experts=spec.num_experts, world_size=platform.world_size)
    rows = []
    for arm, expected_ms in task["arms"].items():
        owners = mapping_to_owners(np.load(qdir / "maps" / f"{arm}.npy"), platform.world_size)
        predicted_ns = platform.score(task["model"], trace, owners, arm)
        expected_ns = expected_ms * 1e6
        rows.append(
            {
                "qid": task["qid"],
                "arm": arm,
                "expected_ns": expected_ns,
                "predicted_ns": predicted_ns,
                "abs_diff_ns": abs(predicted_ns - expected_ns),
                "rel_diff": abs(predicted_ns - expected_ns) / expected_ns,
            }
        )
    return {"qid": task["qid"], "seconds": time.perf_counter() - started, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--x-max", type=int, default=None)
    parser.add_argument("--per-model", type=int, default=None, help="questions per model (smallest X first)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tol-ns", type=float, default=0.5, help="absolute tolerance; PREDICTIONS.csv stores J_ms with 6 decimals (1 ns)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    bundle = Path(args.bundle)
    by_q: dict[str, dict] = {}
    with open(bundle / "PREDICTIONS.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            q = by_q.setdefault(
                row["qid"],
                {"qid": row["qid"], "model": row["profile"], "X": int(row["X"]), "arms": {}, "qdir": str(bundle / "questions" / row["qid"])},
            )
            q["arms"][row["arm"]] = float(row["J_ms"])  # J_ms has 6 decimals: 1e-9 relative resolution at ~10 ms
    tasks = [q for q in by_q.values() if Path(q["qdir"]).is_dir()]
    if args.x_max is not None:
        tasks = [q for q in tasks if q["X"] <= args.x_max]
    if args.per_model is not None:
        per_model: dict[str, list] = defaultdict(list)
        for q in sorted(tasks, key=lambda t: (t["X"], t["qid"])):
            if len(per_model[q["model"]]) < args.per_model:
                per_model[q["model"]].append(q)
        tasks = [q for qs in per_model.values() for q in qs]
    print(f"{len(tasks)} questions, {sum(len(q['arms']) for q in tasks)} arms, platform {args.platform}", flush=True)

    ctx = mp.get_context("fork")
    results = []
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.platform,)) as pool:
        for done, res in enumerate(pool.imap_unordered(_score_question, tasks), 1):
            worst = max(r["abs_diff_ns"] for r in res["rows"])
            print(f"[{done}/{len(tasks)}] {res['qid']}: {len(res['rows'])} arms, max abs diff {worst:.3f} ns, {res['seconds']:.1f}s", flush=True)
            results.append(res)
    rows = [r for res in results for r in res["rows"]]
    worst = max(r["abs_diff_ns"] for r in rows) if rows else float("nan")
    bad = [r for r in rows if r["abs_diff_ns"] > args.tol_ns]
    summary = {
        "bundle": str(bundle),
        "platform": args.platform,
        "questions": len(results),
        "arms": len(rows),
        "max_abs_diff_ns": worst,
        "max_rel_diff": max(r["rel_diff"] for r in rows) if rows else float("nan"),
        "tolerance_ns": args.tol_ns,
        "mismatches": bad[:50],
        "ok": not bad,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "mismatches"}, indent=2))
    if bad:
        print(f"{len(bad)} arms exceed tolerance; first: {bad[0]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
