#!/usr/bin/env python3
"""Per-anchor OURS versus TOKEN_LPT statistics from a GPU-lane ``GRADES.csv``.

Prints, per batch size: the number of anchors, median/min/max of each arm's
measured gain over Default, the paired gap (ours gain minus LPT gain, in
points), the relative speedup of ours over LPT (``1 - t_ours / t_lpt``) and
the predicted gap.  Accepts the GPU-lane format (``qid, arm, X,
meas_delta_pct, pred_delta_pct``) and the simulator format (``conc,
causal_sync_delta_vs_A_pct, pred_delta100_vs_A_pct``).
"""

from __future__ import annotations

import csv
import sys

import numpy as np

ARMS = {"OURS": "OURS", "OURS_R_ANCHOR": "OURS", "TOKEN_LPT": "LPT"}


def stats(path: str) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    xcol = "X" if "X" in rows[0] else "conc"
    mcol = "meas_delta_pct" if "meas_delta_pct" in rows[0] else "causal_sync_delta_vs_A_pct"
    pcol = "pred_delta_pct" if "pred_delta_pct" in rows[0] else "pred_delta100_vs_A_pct"
    for X in sorted({int(float(r[xcol])) for r in rows}):
        q: dict[str, dict[str, tuple[float, float]]] = {}
        for r in rows:
            if int(float(r[xcol])) != X or "__ctrl" in r["qid"] or r[mcol] in ("", None):
                continue
            arm = ARMS.get(r["arm"])
            if arm:
                q.setdefault(r["qid"], {})[arm] = (-float(r[mcol]), -float(r[pcol]) if r[pcol] not in ("", None) else np.nan)
        q = {k: v for k, v in q.items() if "OURS" in v and "LPT" in v}
        if not q:
            continue
        o = np.array([v["OURS"][0] for v in q.values()])
        lpt = np.array([v["LPT"][0] for v in q.values()])
        po = np.array([v["OURS"][1] for v in q.values()])
        pl = np.array([v["LPT"][1] for v in q.values()])
        gap = o - lpt
        rel = 100 * (1 - (1 - o / 100) / (1 - lpt / 100))
        pgap = po - pl
        print(f"{path} X={X} n={len(q)}")
        print(f"  ours gain  med {np.median(o):6.2f}  [{o.min():6.2f}, {o.max():6.2f}]   pred med {np.nanmedian(po):6.2f}")
        print(f"  LPT  gain  med {np.median(lpt):6.2f}  [{lpt.min():6.2f}, {lpt.max():6.2f}]   pred med {np.nanmedian(pl):6.2f}")
        print(f"  gap (pts)  med {np.median(gap):6.2f}  [{gap.min():6.2f}, {gap.max():6.2f}]   pred med {np.nanmedian(pgap):6.2f}   ours wins {int((gap > 0).sum())}/{len(gap)}")
        print(f"  rel speedup ours over LPT  med {np.median(rel):6.2f}%  [{rel.min():6.2f}, {rel.max():6.2f}]")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        stats(p)
