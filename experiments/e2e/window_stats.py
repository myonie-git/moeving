#!/usr/bin/env python3
"""Best and typical fixed-length windows of a replay: summed step time of each
arm relative to a base arm and to a static reference arm inside every window
of ``--window`` steps, plus the installs of each arm inside the window priced
at a per-install stall (seconds).

    python experiments/e2e/window_stats.py --window 4096 \\
        --cell default=results/main/e2e_a100_sxm_8x_x16384_default \\
        --cell lpt_static=results/main/e2e_a100_sxm_8x_x16384_lpt_static \\
        --cell ours=results/main/e2e_a100_sxm_8x_x16384_ours_tv_th0.16 \\
        --base default --static lpt_static --pick ours --install-s ours=0.20 --install-s lpt=0.27
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from moeving.runtime.replay import read_log


def load(path: Path):
    c = json.loads((path / "COMPLETE.json").read_text())
    raw = path / c["raw_directory"]
    steps = list(read_log(raw / "steps.jsonl.gz"))
    n = max(r["step_index"] for r in steps) + 1
    dur, t_end = np.zeros(n), np.zeros(n)
    for r in steps:
        dur[r["step_index"]] = r["duration_ns"]
        t_end[r["step_index"]] = r["end_ns"]
    installs = [r["time_ns"] for r in read_log(raw / "refreshes.jsonl.gz") if r["event"] == "install_start" and r.get("accepted", True)]
    idx = np.searchsorted(t_end, np.array(installs)) if installs else np.array([], dtype=int)
    return dur, idx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", action="append", required=True, help="name=cell_dir")
    ap.add_argument("--base", required=True, help="cell name of the default arm")
    ap.add_argument("--static", required=True, help="cell name of the static reference arm")
    ap.add_argument("--pick", required=True, help="cell name whose best window is reported")
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--install-s", action="append", default=[], help="name=seconds per install (default 0)")
    args = ap.parse_args(argv)
    cells = dict(c.split("=", 1) for c in args.cell)
    stall = {k: float(v) for k, v in (s.split("=", 1) for s in args.install_s)}
    dur, inst = {}, {}
    for name, path in cells.items():
        dur[name], inst[name] = load(Path(path))
    n = min(len(v) for v in dur.values())
    W = args.window
    if n < W:
        raise SystemExit(f"cells have only {n} steps, window is {W}")
    cs = {k: np.concatenate([[0], np.cumsum(v[:n])]) for k, v in dur.items()}

    def win(k, s):
        return cs[k][s + W] - cs[k][s]

    starts = np.arange(0, n - W + 1)
    gap_static = np.array([100 * (1 - win(args.pick, s) / win(args.static, s)) for s in starts])

    def report(s, label):
        print(f"--- {label}: steps {s}..{s + W - 1}")
        b = win(args.base, s)
        ls = win(args.static, s)
        for k in cells:
            v = win(k, s)
            ni = int(((inst[k] >= s) & (inst[k] < s + W)).sum()) if len(inst[k]) else 0
            vm = v + ni * stall.get(k, 0.0) * 1e9
            print(f"   {k:12s} step-time gain {100 * (1 - v / b):6.2f}%  installs {ni:3d}  | incl. stalls: gain {100 * (1 - vm / b):6.2f}%  rel. over static {100 * (1 - vm / ls):6.2f}%")
        print(f"   base summed step time in window: {b / 1e9:.1f} s")

    report(int(starts[np.argmax(gap_static)]), f"BEST window for {args.pick} vs {args.static}")
    report(int(starts[np.argmin(np.abs(gap_static - np.median(gap_static)))]), "MEDIAN window")
    print(f"rel. speedup of {args.pick} over {args.static} across {len(starts)} windows: min {gap_static.min():.2f}  median {np.median(gap_static):.2f}  max {gap_static.max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
