#!/usr/bin/env python3
"""In-model headline figure from ``analyze_e2e.py`` output: per batch, one bar
per selected cell showing the steady-state (saturated) gain over the default
arm; the bar includes install stalls priced at ``--bw`` GB/s, the black tick
is the step time only.

    python experiments/e2e/plot_e2e.py results/main/analysis.json \\
        --cells "Token-LPT static=e2e_a100_sxm_8x_x4096_lpt_static" \\
                "Token-LPT reset/256=e2e_a100_sxm_8x_x4096_lpt_p256" \\
                "Ours θ=.16=e2e_a100_sxm_8x_x4096_ours_tv_th0.16" --batch 4096 --out fig_e2e
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def with_install(v, bw: float, contract_bw: float = 50.0) -> float:
    """Saturated gain including install stalls re-priced from the contract bandwidth to ``bw``."""

    return v["saturated_gain_pct"] - (v["saturated_gain_pct"] - v["saturated_gain_pct_with_install"]) * contract_bw / bw


def main(argv=None) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis")
    ap.add_argument("--cells", nargs="+", required=True, help="label=cell_name entries (labels may contain \\n)")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--bw", type=float, default=50.0, help="migration bandwidth in GB/s used to price install stalls")
    ap.add_argument("--contract-bw", type=float, default=50.0, help="bandwidth the replay charged (RefreshConfig.migration_bw_bytes_per_ns)")
    ap.add_argument("--out", default="fig_e2e")
    args = ap.parse_args(argv)
    report = json.load(open(args.analysis))
    pr = report["paired"][str(args.batch)]
    labels, names = zip(*[c.split("=", 1) for c in args.cells], strict=True)
    rows = [pr[n] for n in names]
    x = np.arange(len(rows))
    g = [r["saturated_gain_pct"] for r in rows]
    gi = [with_install(r, args.bw, args.contract_bw) for r in rows]
    fig, ax = plt.subplots(figsize=(0.9 * len(rows) + 1.2, 1.9))
    ax.bar(x, gi, 0.55, color=["#9e9e9e" if "LPT" in lab.upper() else "#1f77b4" for lab in labels])
    ax.scatter(x, g, marker="_", s=120, color="k", zorder=3, linewidths=1.2, label="step time only")
    for xi, a in zip(x, gi, strict=True):
        ax.text(xi, max(a, 0) + 0.4, f"{a:.1f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([lab.replace("\\n", "\n") for lab in labels], fontsize=6.5)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Gain over Default (%)\nincl. migration stalls", fontsize=7)
    ax.set_title(f"batch {args.batch} (frozen scorer)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out + ".pdf")
    fig.savefig(args.out + ".png", dpi=300)
    for lab, r, v in zip(labels, rows, gi, strict=True):
        print(f"{lab.replace(chr(92) + 'n', ' '):28s} step-only {r['saturated_gain_pct']:6.2f}%  with install @{args.bw:g} GB/s {v:6.2f}%")
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
