#!/usr/bin/env python3
"""Aggregate end-to-end replay cells: summed-time ratios versus the default
arm (ratios of summed raw times, not averaged per-step percentages), paired
per-step distributions, budgets (installs, bytes, search CPU) and the
install-stall share.  Reads only ``COMPLETE.json`` and the raw logs.

    python experiments/e2e/analyze_e2e.py results/main --out results/main/analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from moeving.runtime.replay import read_log


def load_cell(path: Path):
    c = json.loads((path / "COMPLETE.json").read_text())
    raw = path / c["raw_directory"]
    steps = [(r["step_index"], r["duration_ns"], r["live_count"], r["mapping_fingerprint"]) for r in read_log(raw / "steps.jsonl.gz")]
    refreshes = list(read_log(raw / "refreshes.jsonl.gz"))
    opt = list(read_log(raw / "optimization.jsonl.gz"))
    return c, steps, refreshes, opt


def summarize(cells):
    rows = {}
    for name, (c, steps, refreshes, opt) in cells.items():
        s, t = c["summary"], c["task"]
        dur = np.array([x[1] for x in steps])
        live = np.array([x[2] for x in steps])
        installs = [r for r in refreshes if r["event"] == "install_start" and r.get("accepted", True)]
        rows[name] = {
            "batch": t["batch"],
            "arm": t["arm"],
            "steps": len(steps),
            "service_s": dur.sum() / 1e9,
            "install_s": s["install_time_ns"] / 1e9,
            "installs": len(installs),
            "moved_TB": s["migrated_bytes"] / 1e12,
            "search_cpu_s": sum(sum(o.get("layer_search_seconds", [])) + o.get("serial_overhead_cpu_seconds", 0.0) for o in opt),
            "search_delay_s": sum(o.get("search_delay_ns", 0.0) for o in opt) / 1e9,
            "triggers_blocked": sum(r["event"] == "trigger_blocked" for r in refreshes),
            "discarded": sum(r["event"] == "search_discarded" for r in refreshes),
            "retained": sum(1 for o in opt if not o.get("accepted", True)),
            "wall_min": c["worker_wall_s"] / 60,
            "drain_s": s["fleet_drain_time_ns"] / 1e9,
            "mean_live": float(live.mean()) if len(live) else 0.0,
            "saturated_steps": int((live >= t["batch"] * 0.98).sum()),
        }
    return rows


def paired(cells, base_name, batch):
    b_steps = cells[base_name][1]
    b_dur = {i: d for i, d, _, _ in b_steps}
    b_live = {i: lv for i, _, lv, _ in b_steps}
    out = {}
    for name, (c, steps, _refreshes, _opt) in cells.items():
        if c["task"]["batch"] != batch:
            continue
        pairs = [(d, b_dur[i]) for i, d, _, _ in steps if i in b_dur]
        if not pairs:
            continue
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        ratio = a / b
        s = c["summary"]
        total, total_b = a.sum(), b.sum()
        sat = np.array([b_live[i] >= 0.98 * batch for i, _, _, _ in steps if i in b_dur])
        a_sat, b_sat = a[sat], b[sat]
        out[name] = {
            "paired_steps": len(pairs),
            "unpaired": len(steps) - len(pairs),
            "summed_ratio": total / total_b,
            "summed_ratio_with_install": (total + s["install_time_ns"]) / total_b,
            "gain_pct": 100 * (1 - total / total_b),
            "gain_pct_with_install": 100 * (1 - (total + s["install_time_ns"]) / total_b),
            "p50_step_ratio": float(np.percentile(ratio, 50)),
            "p95_step_ratio": float(np.percentile(ratio, 95)),
            "p05_step_ratio": float(np.percentile(ratio, 5)),
            "saturated_steps": int(sat.sum()),
            "saturated_share_of_base_time": float(b_sat.sum() / total_b) if total_b else None,
            "saturated_gain_pct": 100 * (1 - a_sat.sum() / b_sat.sum()) if sat.any() else None,
            "saturated_gain_pct_with_install": 100 * (1 - (a_sat.sum() + s["install_time_ns"]) / b_sat.sum()) if sat.any() else None,
            "drain_gain_pct": 100 * (1 - a[~sat].sum() / b[~sat].sum()) if (~sat).any() else None,
        }
    return out


def analyze(results: Path, base_arm: str = "default"):
    cells = {p.name: load_cell(p) for p in sorted(results.iterdir()) if (p / "COMPLETE.json").exists()}
    summary = summarize(cells)
    report = {"cells": summary, "paired": {}, "base_arm": base_arm}
    for batch in sorted({v["batch"] for v in summary.values()}):
        base = [n for n, v in summary.items() if v["batch"] == batch and v["arm"] == base_arm]
        if base:
            report["paired"][str(batch)] = paired(cells, base[0], batch)
    return report


def render(report) -> str:
    def f(x):
        return x if x is not None else float("nan")

    text = [f"{'cell':44s} {'steps':>6s} {'serv_s':>8s} {'inst_s':>7s} {'#inst':>5s} {'movTB':>6s} {'cpu_s':>7s} {'wall_m':>6s}"]
    for n, v in report["cells"].items():
        text.append(f"{n:44s} {v['steps']:6d} {v['service_s']:8.1f} {v['install_s']:7.1f} {v['installs']:5d} {v['moved_TB']:6.2f} {v['search_cpu_s']:7.0f} {v['wall_min']:6.1f}")
    for batch, pr in report["paired"].items():
        text.append(f"--- batch {batch}: gain vs {report['base_arm']} (summed raw time; positive = faster)")
        text.append(f"{'cell':44s} {'gain%':>7s} {'+inst%':>7s} {'sat%':>7s} {'sat+i%':>7s} {'drain%':>7s} {'p50':>6s} {'p95':>6s} {'pairs':>6s} {'satT':>5s}")
        for n, v in pr.items():
            text.append(f"{n:44s} {v['gain_pct']:7.2f} {v['gain_pct_with_install']:7.2f} {f(v['saturated_gain_pct']):7.2f} {f(v['saturated_gain_pct_with_install']):7.2f} {f(v['drain_gain_pct']):7.2f} {v['p50_step_ratio']:6.3f} {v['p95_step_ratio']:6.3f} {v['paired_steps']:6d} {f(v['saturated_share_of_base_time']):5.2f}")
    return "\n".join(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--base-arm", default="default")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    report = analyze(args.results, args.base_arm)
    print(render(report))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
