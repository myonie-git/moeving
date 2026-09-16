#!/usr/bin/env python3
"""Hardware summary figure: one panel per platform, one group per batch size,
two bars per group (Token-LPT, Ours) = median over anchors of the measured
step-time gain over Default, whiskers = min..max over anchors, black tick =
median frozen prediction.

    plot_hw.py [--width=W] [--height=H] SPEC... OUT
    SPEC = "<panel title>|<group label>=<GRADES.csv>[@<lpt arm>][|<group label>=<GRADES.csv>...]"

``GRADES.csv`` is the GPU lane's grade table (columns ``qid, arm, X,
meas_delta_pct, pred_delta_pct``) or the simulator format (``arm,
causal_sync_delta_vs_A_pct, pred_delta100_vs_A_pct``); the OURS arm is
``OURS`` or ``OURS_R_ANCHOR``.  A group label that is an integer selects that
batch size from the file.  Missing files plot as gaps.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np


def load(path: str, xsel: int | None = None):
    lpt_arms = ("TOKEN_LPT",)
    if "@" in path:
        path, arm = path.split("@", 1)
        lpt_arms = (arm,)
    empty = (np.array([]), np.array([]))
    if not os.path.exists(path):
        return {"LPT": empty, "OURS": empty}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if xsel is not None and rows:
        col = "X" if "X" in rows[0] else ("conc" if "conc" in rows[0] else None)
        if col:
            rows = [r for r in rows if int(float(r[col])) == xsel]
    out = {}
    for arm_key, arms in (("LPT", lpt_arms), ("OURS", ("OURS", "OURS_R_ANCHOR"))):
        meas, pred = [], []
        for r in rows:
            if r["arm"] not in arms or "__ctrl" in r["qid"]:
                continue
            if "meas_delta_pct" in r:
                m, p = r["meas_delta_pct"], r.get("pred_delta_pct", "")
            else:
                m, p = r["causal_sync_delta_vs_A_pct"], r.get("pred_delta100_vs_A_pct", "")
            if m in ("", None):
                continue
            meas.append(-float(m))
            pred.append(-float(p) if p not in ("", None) else np.nan)
        out[arm_key] = (np.array(meas), np.array(pred))
    return out


def main(argv=None) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = list(sys.argv[1:] if argv is None else argv)
    width, height = None, 1.75
    while args and args[0].startswith("--"):
        key, value = args.pop(0).split("=", 1)
        if key == "--width":
            width = float(value)
        elif key == "--height":
            height = float(value)
    specs, out = args[:-1], args[-1]
    panels = []
    for s in specs:
        parts = s.split("|")
        panels.append((parts[0], [g.split("=", 1) for g in parts[1:]]))
    widths = [0.6 + 0.9 * len(g) for _, g in panels]
    fs = 1.0 if width is None else max(0.75, width / (sum(widths) + 0.6))
    fig, axes = plt.subplots(1, len(panels), figsize=(width or (sum(widths) + 0.6), height), squeeze=False, gridspec_kw={"width_ratios": widths})
    summary = []
    for k, (ax, (title, groups)) in enumerate(zip(axes[0], panels, strict=True)):
        x = np.arange(len(groups))
        for arm, off, col, lab in (("LPT", -0.19, "#9e9e9e", "Token-LPT"), ("OURS", 0.19, "#1f77b4", "Ours")):
            med, lo, hi, pm = [], [], [], []
            for glab, path in groups:
                xsel = int(glab) if glab.strip().isdigit() else None
                m, p = load(path, xsel)[arm]
                if len(m) == 0:
                    med.append(np.nan)
                    lo.append(np.nan)
                    hi.append(np.nan)
                    pm.append(np.nan)
                    summary.append((title, glab, arm, 0, np.nan, np.nan, np.nan, np.nan))
                    continue
                med.append(np.median(m))
                lo.append(m.min())
                hi.append(m.max())
                pm.append(np.nanmedian(p) if np.isfinite(p).any() else np.nan)
                summary.append((title, glab, arm, len(m), np.median(m), m.min(), m.max(), pm[-1]))
            med, lo, hi, pm = map(np.array, (med, lo, hi, pm))
            ax.bar(x + off, med, 0.36, color=col, label=lab if k == 0 else None)
            ax.errorbar(x + off, med, yerr=[med - lo, hi - med], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
            ax.scatter(x + off, pm, marker="_", s=110, color="k", zorder=3, linewidths=1.1, label=("predicted" if (arm == "OURS" and k == 0) else None))
            for xi, v in zip(x + off, med, strict=True):
                if np.isfinite(v):
                    ax.text(xi, (max(v, 0) + 0.6) if v >= 0 else (v - 0.6), f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=5.5 * fs)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([g for g, _ in groups], fontsize=6.5 * fs)
        ax.set_title(title, fontsize=7 * fs)
        ax.tick_params(labelsize=6 * fs)
        ax.text(0.02, 0.97, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=7 * fs, va="top")
    axes[0][0].set_ylabel("Gain over Default (%)", fontsize=7 * fs)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6 * fs, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), columnspacing=1.0, handlelength=1.4)
    ymin = min(a.get_ylim()[0] for a in axes[0])
    ymax = max(a.get_ylim()[1] for a in axes[0])
    for a in axes[0]:
        a.set_ylim(min(ymin, -3), ymax + 2)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)
    print("saved", out)
    print(f"{'panel':36s} {'group':10s} {'arm':5s} n  median   min     max    pred_med")
    for t, g, a, n, m, lo, hi, p in summary:
        print(f"{t:36s} {g:10s} {a:5s} {n:<2d} {m:7.2f} {lo:7.2f} {hi:7.2f} {p:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
