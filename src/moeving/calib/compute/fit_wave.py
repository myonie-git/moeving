"""Wave-level fit of the vLLM 0.18 ``fused_experts`` calibration (one card).

Model per (shape, band), band = the full Triton config the selector chose::

    for op in {w13 (N = 2*inter), w2 (N = hidden)}:
        CTAs_op = tiles * ceil(N_op / block_n)        tiles = sum_e ceil(B_e / block_m)
        S_eff   = sm * occ[band]                      occ in {1, 2, 3, 4}
        w, phi  = CTAs_op // S_eff, (CTAs_op % S_eff) / S_eff
        ew_op   = w + (eta if w == 0 else 1) * (g_min + (1 - g_min) * phi ** q)
        T_op    = ns_per_wave_op[band] * ew_op
    t = max(T_w13 + T_w2, floor(K)) + a_shape + b_shape * R

Fitting discipline (unchanged from the research-tree ``fit_fused018_wave``):

* the overhead slope ``b`` per shape is pinned from a wall-clock fixed-effects
  regression over received rows within (band, K, A) groups;
* the per-K weight-read floor is the lower envelope of small-batch cells;
* per band, the occupancy is enumerated and one wave scale is solved in
  closed form given the kern-measured w13/w2 split ``rho``;
* the outer parameters ``(g_min, q, eta, a)`` are solved per card by
  ``scipy.optimize.least_squares`` over all uniform fit cells;
* slow-clock-phase cells are excluded by a duplicate-evidence rule.

Fit set: uniform cells, fit ratios, ``elocal == K``.  Holdouts (ragged, other
ratios, resident slots) are scored with their own recorded config and tiles and
never fitted.  Card identity (SM count, GPU name) is read from the measurement
rows, not from a table.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moeving.calib.compute.pool import dedupe_by_key, load_jsonl, pool_rows
from moeving.calib.compute.shapes import DEFAULT_SHAPES, Shape, shape_table

WAVE_FIT_SCHEMA = "routeweaver-gpu-wave-family/vllm018-fused-v2"
RATIO_CAL = 1.5
FIT_RATIOS = (1.0, 1.5, 3.0, 8.0)  # coalescing campaign ratios allowed into the fit
HOLD_RATIOS = (1.25, 2.0, 4.0, 6.0)  # never fitted; pure holdout

WAVE_CONVENTION = (
    "band = full triton config; for op in {w13: N=2*inter, w2: N=hidden}: "
    "CTAs_op = tiles*ceil(N_op/block_n) with tiles = sum_e ceil(B_e/block_m); "
    "S_eff = sm*resident_ctas_per_sm; w = CTAs//S_eff; phi = frac; "
    "eff_waves = w + (eta if w==0 else 1)*(g_min+(1-g_min)*phi^q) [tail only if phi>0]; "
    "band identity = config_key (the FULL triton config JSON); block_m/block_n/"
    "num_warps/num_stages are convenience columns and are NOT unique; "
    "t = max(ns_per_wave_w13*ew13 + ns_per_wave_w2*ew2, gemm_floor(K)) "
    "+ overhead_a + overhead_b*received_rows; gemm_floor(K) = "
    "interp(gemm_floor.anchors_K_to_ns, K_touched), i.e. piecewise-linear over the "
    "MEASURED per-K lower envelope (constant below the first anchor, last-segment "
    "slope extrapolated above the last) -- it is NOT a closed form; an earlier "
    "floor_a+floor_b*K parameterisation was dropped in favour of the anchors "
    "(a linear fit misses the anchors by 4.6-7.5%). This is the per-shape "
    "cold-weight-read floor (flat in tiles, growing with touched experts) that "
    "dominates the small-A region"
)
PROTOCOL = (
    "cold (256MB L2 flush per rep) medians WITH in-loop clock-keeper "
    "(dense 4096^2 GEMM bursts every 4 reps, outside event windows): "
    "without it, low-duty-cycle rep blocks settle into a downclocked "
    "state and latency-bound floors read 1.4-3.5x above the "
    "sustained-serving level. Overhead pinned from torch.profiler "
    "wall-minus-GEMM on kern cells (act_and_mul-separator re-pairing "
    "recovers profiler leading-event drops). Cross-host sustained-perf "
    "drift of about 10% is expected between venues of the same card."
)
DEFAULT_STACK = "vLLM 0.18.0 / torch 2.10.0+cu128 / CUDA 12.8 / triton 3.6.0 (frozen image)"


@dataclass
class CardFit:
    """Everything the fit produced for one data tag."""

    tag: str
    gpu: str
    sm: int
    params: dict[str, Any]  # g_min, q, eta, overhead, floors, bands, slow_keys, a_card
    block: dict[str, Any]  # the ``cards[<card>]`` block of the v2 wave-fit JSON
    report: list[str] = field(default_factory=list)
    kern_cells: int = 0


# ----------------------------------------------------------------- loading
def load_rows(results: str | Path, tag: str, *, log: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Main + tagged campaigns + supplements, deduplicated (later rows win)."""

    return dedupe_by_key(pool_rows(results, tag, "time", log=log))


def load_kern(results: str | Path, tag: str, *, log: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    return pool_rows(results, tag, "kern", log=log)


def card_identity(rows: Sequence[dict[str, Any]]) -> tuple[str, int]:
    """``(gpu name, SM count)`` recorded by the bench; must be unique per campaign."""

    names = {str(r["device"]) for r in rows if "device" in r}
    sms = {int(r["sm"]) for r in rows if "sm" in r}
    if len(sms) != 1:
        raise ValueError(f"campaign rows disagree on the SM count: {sorted(sms)}")
    if len(names) != 1:
        raise ValueError(f"campaign rows disagree on the device name: {sorted(names)}")
    return names.pop(), sms.pop()


# ------------------------------------------------------------- primitives
def t_of(r: dict[str, Any]) -> float:
    """Robust cell target: median clamped to 1.15x min (transient-proof)."""

    return min(r["cold"]["med"], 1.15 * r["cold"]["min"])


def band_key(cfg: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in sorted(cfg.items())}, sort_keys=True)


def pin_b(rows: Sequence[dict[str, Any]], shape: str) -> float:
    """Overhead slope b (s/row) from a wall-clock fixed-effects regression."""

    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["shape"] == shape and r["dist"] == "uniform" and r["elocal"] == r["K"] and r["ratio"] in FIT_RATIOS:
            groups[(band_key(r["cfg"]), r["K"], r["A"])].append(r)
    xs, ys = [], []
    for cells in groups.values():
        if len({c["R"] for c in cells}) < 2:
            continue
        R = np.array([c["R"] for c in cells], float)
        t = np.array([t_of(c) for c in cells], float)
        w = 1.0 / t.mean()
        xs.append((R - R.mean()) * w)
        ys.append((t - t.mean()) * w)
    if not xs:
        return 0.0
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    return max(float(np.sum(x * y) / max(np.sum(x * x), 1e-30)), 0.0)


def split_gemms(events: Sequence[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """(w13_us, w2_us) using act_and_mul as the in-invoke separator; leading-drop safe."""

    w13: list[float] = []
    w2: list[float] = []
    pending = None
    after_act = False
    for e in events:
        n = e["name"]
        if "fused_moe_kernel" in n:
            if after_act:
                w2.append(e["us"])
                after_act = False
            else:
                if pending is not None:
                    return [], []
                pending = e["us"]
        elif "act_and_mul" in n:
            if pending is None:
                after_act = False
            else:
                w13.append(pending)
                pending = None
                after_act = True
    return w13, w2


def kern_measurements(
    kern_rows: Sequence[dict[str, Any]],
    time_by_key: dict[str, dict[str, Any]],
    geometry: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    """Per kern cell with a wall-time twin: GEMM per-invoke means + overhead."""

    out = []
    for kr in kern_rows:
        key = kr["key"].replace("KERN:", "")
        tr = time_by_key.get(key)
        if tr is None:
            continue
        w13, w2 = split_gemms(kr["events"])
        if not w13 or not w2:
            continue
        g13, g2 = float(np.mean(w13)), float(np.mean(w2))
        wall = t_of(tr)
        h, i = geometry[tr["shape"]]
        bn = tr["cfg"]["BLOCK_SIZE_N"]
        blocks13, blocks2 = math.ceil(2 * i / bn), math.ceil(h / bn)
        out.append(
            {
                "key": key,
                "shape": tr["shape"],
                "R": tr["R"],
                "tiles": tr["tiles"],
                "cfg": tr["cfg"],
                "gemm13_s": g13 * 1e-6,
                "gemm2_s": g2 * 1e-6,
                "overhead_s": max(wall - (g13 + g2) * 1e-6, 0.0),
                "nspw_ratio": (g13 / g2) * (blocks2 / blocks13),
                "n13": len(w13),
                "n2": len(w2),
            }
        )
    return out


def rho_map(kerns: Sequence[dict[str, Any]]) -> dict[tuple[str, int, int], float]:
    groups: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    for k in kerns:
        groups[(k["shape"], k["cfg"]["BLOCK_SIZE_M"], k["cfg"]["BLOCK_SIZE_N"])].append(k["nspw_ratio"])
    return {g: float(np.median(v)) for g, v in groups.items()}


def rho_for(rhos: dict[tuple[str, int, int], float], shape: str, cfg: dict[str, Any], geometry: dict[str, tuple[int, int]]) -> float:
    bm, bn = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]
    if (shape, bm, bn) in rhos:
        return rhos[(shape, bm, bn)]
    same = [v for (s, _m, _n), v in rhos.items() if s == shape]
    if same:
        return float(np.median(same))
    h, i = geometry[shape]
    return h / i


def pin_overhead(kerns: Sequence[dict[str, Any]], shape_names: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Per shape: OV(R) = a + b*R least squares on kern overheads (nnls)."""

    from scipy.optimize import nnls

    ov: dict[str, tuple[float, float]] = {}
    for shape in shape_names:
        pts = [k for k in kerns if k["shape"] == shape]
        if len(pts) < 3:
            ov[shape] = (2e-5, 0.0)
            continue
        R = np.array([p["R"] for p in pts], float)
        y = np.array([p["overhead_s"] for p in pts], float)
        w = 1.0 / np.clip(y, 1e-7, None)
        A = np.vstack([np.ones_like(R), R]).T * w[:, None]
        (a, b), _ = nnls(A, y * w)
        ov[shape] = (float(a), float(b))
    return ov


def eff_waves(ctas: int, s_eff: int, g_min: float, q: float, eta: float) -> float:
    w, rem = divmod(int(ctas), int(s_eff))
    ew = float(w)
    if rem:
        phi = rem / s_eff
        tail = g_min + (1.0 - g_min) * phi**q
        ew += (eta if w == 0 else 1.0) * tail
    return ew


def cell_ews(cell: dict[str, Any], h: int, i: int, sm: int, occ: int, g_min: float, q: float, eta: float) -> tuple[float, float]:
    bn = cell["cfg"]["BLOCK_SIZE_N"]
    s_eff = sm * occ
    e13 = eff_waves(cell["tiles"] * math.ceil(2 * i / bn), s_eff, g_min, q, eta)
    e2 = eff_waves(cell["tiles"] * math.ceil(h / bn), s_eff, g_min, q, eta)
    return e13, e2


def pin_floor(rows: Sequence[dict[str, Any]], shape: str, ov: tuple[float, float]) -> list[tuple[int, float]]:
    """Cold-weight-read floor per shape as per-K anchors (lower envelope of small-B cells)."""

    cand: dict[int, float] = {}
    for r in rows:
        if r["shape"] == shape and r["dist"] == "uniform" and r["elocal"] == r["K"] and r["A"] <= 64 * r["K"]:
            y = max(t_of(r) - ov[0] - ov[1] * r["R"], 1e-7)
            cand[r["K"]] = min(cand.get(r["K"], np.inf), y)
    return sorted((int(k), float(v)) for k, v in cand.items())


def floor_of(anchors: Sequence[tuple[int, float]], K: int) -> float:
    if not anchors:
        return 0.0
    Ks = [a[0] for a in anchors]
    ys = [a[1] for a in anchors]
    if K <= Ks[0]:
        return ys[0]
    if K >= Ks[-1]:
        if len(Ks) >= 2:
            sl = (ys[-1] - ys[-2]) / (Ks[-1] - Ks[-2])
            return ys[-1] + sl * (K - Ks[-1])
        return ys[-1]
    return float(np.interp(K, Ks, ys))


OCC_TIE_RTOL = 1e-9  # occupancy hypotheses whose costs agree to this are indistinguishable by the data


def solve_band(cells, h, i, sm, ov, floor_anchors, rho, g_min, q, eta):
    """Enumerate occ; split fixed by rho; one scale per band; floor-clamped.

    Returns ``(cost, occ, coef, pred, identified)``.  When every cell of a
    band sits inside the first wave, all occupancy hypotheses fit equally
    well (their costs agree to floating-point noise); the smallest occupancy
    is taken and ``identified`` is False, so the choice does not depend on
    the CPU's rounding and the band is reported as unidentified.
    """

    t = np.array([t_of(c) for c in cells], float)
    ovs = np.array([ov[0] + ov[1] * c["R"] for c in cells], float)
    fl = np.array([floor_of(floor_anchors, c["K"]) for c in cells], float)
    y = np.clip(t - ovs, 1e-7, None)
    candidates = []
    for occ in (1, 2, 3, 4):
        E = np.array([cell_ews(c, h, i, sm, occ, g_min, q, eta) for c in cells], float)
        x = rho * E[:, 0] + E[:, 1]
        wgt = 1.0 / t**2
        wave_m = y > 1.15 * fl
        if wave_m.sum():
            s = max(float(np.sum((wgt * y * x)[wave_m]) / max(np.sum((wgt * x * x)[wave_m]), 1e-30)), 0.0)
        else:
            s = 0.0
        pred = np.maximum(s * x, fl) + ovs
        cost = float(np.sum(np.log(np.clip(pred, 1e-9, None) / t) ** 2))
        candidates.append((cost, occ, np.array([s * rho, s]), pred))
    lowest = min(c[0] for c in candidates)
    tied = [c for c in candidates if c[0] <= lowest + OCC_TIE_RTOL * max(lowest, 1e-300) + 1e-15]
    cost, occ, coef, pred = tied[0]  # candidates are in ascending occ order
    return cost, occ, coef, pred, len(tied) == 1


def effective_rows(results: str | Path, tag: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Substitute a phase-decorrelated floor recheck (``<tag>fused018_floor.jsonl``) if present."""

    path = Path(results) / f"{tag}fused018_floor.jsonl"
    if not path.exists():
        return rows
    floor_rows = []
    for r in load_jsonl(path):
        floor_rows.append(
            {
                "key": r["key"],
                "shape": r["shape"],
                "exp": "floor",
                "K": r["K"],
                "A": r["A"],
                "R": r["R"],
                "dist": "uniform",
                "ratio": RATIO_CAL,
                "elocal": r["K"],
                "cfg": r["cfg"],
                "tiles": r["tiles"],
                "cold": {"med": r["sec_best"], "min": r["min_overall"]},
            }
        )
    rechecked = {fr["shape"] for fr in floor_rows}
    kept = [
        r
        for r in rows
        if not (
            r["shape"] in rechecked
            and r["dist"] == "uniform"
            and r["ratio"] == RATIO_CAL
            and r["elocal"] == r["K"]
            and r["K"] <= 8
            and r["A"] <= 2048
        )
    ]
    return kept + floor_rows


# --------------------------------------------------------------------- fit
def predict_cell(sm: int, geometry: dict[str, tuple[int, int]], fitp: dict[str, Any], r: dict[str, Any]) -> tuple[float | None, bool]:
    """Predict one measured cell with the fitted parameters; ``(seconds, fallback)``."""

    shape = r["shape"]
    h, i = geometry[shape]
    bk = band_key(r["cfg"])
    band = fitp["bands"].get((shape, bk))
    fallback = False
    if band is None:
        bm, bn = r["cfg"]["BLOCK_SIZE_M"], r["cfg"]["BLOCK_SIZE_N"]
        cands = [(s, k) for (s, k) in fitp["bands"] if s == shape]
        same = [k for (s, k) in cands if json.loads(k)["BLOCK_SIZE_M"] == bm and json.loads(k)["BLOCK_SIZE_N"] == bn]
        if same:
            band = fitp["bands"][(shape, same[0])]
            fallback = True
        else:
            return None, True
    a, b = fitp["overhead"][shape]
    e13, e2 = cell_ews(r, h, i, sm, band["occ"], fitp["g_min"], fitp["q"], fitp["eta"])
    gemm = max(band["nspw13"] * e13 + band["nspw2"] * e2, floor_of(fitp["floors"][shape], r["K"]))
    return gemm + a + b * r["R"], fallback


def fit_params(rows: list[dict[str, Any]], kerns: Sequence[dict[str, Any]], *, sm: int, shapes: Sequence[Shape]) -> dict[str, Any]:
    """The outer/inner fit of one card over already-substituted ``rows``."""

    from scipy.optimize import least_squares

    geometry = {s.name: (s.hidden, s.inter) for s in shapes}
    shape_names = [s.name for s in shapes]
    fitcells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rhos = rho_map(kerns)
    bmap = {shape: pin_b(rows, shape) for shape in shape_names}
    slow_keys: set[str] = set()
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["dist"] == "uniform" and r["ratio"] in FIT_RATIOS and r["elocal"] == r["K"]:
            groups[(r["shape"], r["K"])].append(r)
    for cells in groups.values():
        for c in cells:
            bk_c, tl_c, y_c = band_key(c["cfg"]), max(c["tiles"], 1), t_of(c)
            for s in cells:
                if s["key"] != c["key"] and band_key(s["cfg"]) == bk_c and 0.7 <= s["tiles"] / tl_c <= 1.43 and t_of(s) <= 0.68 * y_c:
                    slow_keys.add(c["key"])
                    break

    eligible = [r for r in rows if r["dist"] == "uniform" and r["ratio"] in FIT_RATIOS and r["elocal"] == r["K"]]

    def maps_for(a_card):
        ovmap = {shape: (a_card, bmap[shape]) for shape in shape_names}
        floors = {shape: pin_floor(rows, shape, ovmap[shape]) for shape in shape_names}
        return ovmap, floors

    def all_resid(theta):
        g_min, q, eta, a_card = theta
        ovmap, floors = maps_for(a_card)
        res = []
        for (shape, _bk), cells in fitcells.items():
            h, i = geometry[shape]
            rho = rho_for(rhos, shape, cells[0]["cfg"], geometry)
            _cost, _occ, _coef, pred, _identified = solve_band(cells, h, i, sm, ovmap[shape], floors[shape], rho, g_min, q, eta)
            t = np.array([t_of(c) for c in cells], float)
            res.append(np.log(np.clip(pred, 1e-9, None) / t))
        return np.concatenate(res)

    fitp: dict[str, Any] = {}
    for _round in range(3):
        fitcells.clear()
        for r in eligible:
            if r["key"] not in slow_keys:
                fitcells[(r["shape"], band_key(r["cfg"]))].append(r)
        sol = least_squares(
            all_resid,
            x0=[0.45, 1.5, 1.3, 2.5e-5],
            bounds=([0.02, 0.3, 0.8, 5e-6], [1.0, 9.0, 3.0, 2e-4]),
            diff_step=0.05,
            max_nfev=150,
        )
        g_min, q, eta, a_card = sol.x
        ovmap, floors = maps_for(a_card)
        bands = {}
        for (shape, bk), cells in fitcells.items():
            h, i = geometry[shape]
            rho = rho_for(rhos, shape, cells[0]["cfg"], geometry)
            _cost, occ, coef, _pred, identified = solve_band(cells, h, i, sm, ovmap[shape], floors[shape], rho, g_min, q, eta)
            bands[(shape, bk)] = {"occ": occ, "nspw13": float(coef[0]), "nspw2": float(coef[1]), "n_cells": len(cells), "rho": rho, "occ_identified": identified}
        fitp = {
            "g_min": float(g_min),
            "q": float(q),
            "eta": float(eta),
            "overhead": ovmap,
            "floors": floors,
            "bands": bands,
            "rho_groups": len(rhos),
            "slow_keys": slow_keys,
            "a_card": float(a_card),
        }
        by_sk: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for r in eligible:
            by_sk[(r["shape"], r["K"])].append(r)
        new_slow: set[str] = set()
        for r in eligible:
            if r["key"] in slow_keys:
                continue
            p, _fb = predict_cell(sm, geometry, fitp, r)
            y = t_of(r)
            if p is None or y <= 1.3 * p:
                continue
            for sib in by_sk[(r["shape"], r["K"])]:
                if sib["key"] != r["key"] and 0.4 <= sib["A"] / max(r["A"], 1) <= 2.5 and t_of(sib) <= 0.72 * y:
                    new_slow.add(r["key"])
                    break
        if not new_slow:
            break
        slow_keys |= new_slow
    return fitp


def seg_table(errs: Sequence[float], A: Sequence[int]) -> dict[str, dict[str, Any]]:
    errs_a, A_a = np.array(errs), np.array(A)
    out: dict[str, dict[str, Any]] = {}
    for tag, m in (
        ("all", np.ones_like(A_a, bool)),
        ("A<=512", A_a <= 512),
        ("512<A<=8192", (A_a > 512) & (A_a <= 8192)),
        ("A>8192", A_a > 8192),
    ):
        if m.sum():
            out[tag] = {
                "n": int(m.sum()),
                "median": round(float(np.median(errs_a[m])), 2),
                "p90": round(float(np.percentile(errs_a[m], 90)), 2),
                "max": round(float(errs_a[m].max()), 2),
            }
    return out


def _shapes_block(sm: int, shapes: Sequence[Shape], fitp: dict[str, Any], rows: Sequence[dict[str, Any]], report: list[str]) -> dict[str, Any]:
    geometry = {s.name: (s.hidden, s.inter) for s in shapes}
    topk = {s.name: s.topk for s in shapes}
    shapes_block: dict[str, Any] = {}
    for shape in (s.name for s in shapes):
        sub = [r for r in rows if r["shape"] == shape]
        if not sub:
            continue
        fit = [r for r in sub if r["dist"] == "uniform" and r["ratio"] in FIT_RATIOS and r["elocal"] == r["K"]]
        errs, As, slow_devs = [], [], []
        for r in fit:
            p, _fb = predict_cell(sm, geometry, fitp, r)
            e = abs(p / t_of(r) - 1) * 100
            if r["key"] in fitp["slow_keys"]:
                slow_devs.append(e)
            else:
                errs.append(e)
                As.append(r["A"])
        segs = seg_table(errs, As)
        if slow_devs:
            segs["slow_phase_excluded"] = {
                "n": len(slow_devs),
                "median": round(float(np.median(slow_devs)), 2),
                "max": round(float(np.max(slow_devs)), 2),
                "note": "persistent slow-clock phases on the venue GPU; duplicates at same (K,~A) ran 1.4-1.8x faster; excluded from fit+headline",
            }
        hold: dict[str, Any] = {}
        for tag, sel in (
            ("ragged", lambda r: r["dist"] != "uniform"),
            ("ratio_holdout", lambda r: r["dist"] == "uniform" and r["ratio"] in HOLD_RATIOS),
            ("resident", lambda r: r["exp"] == "resident"),
        ):
            ho = [r for r in sub if sel(r)]
            if not ho:
                continue
            he, nfb = [], 0
            for r in ho:
                p, fb = predict_cell(sm, geometry, fitp, r)
                if p is None:
                    nfb += 1
                    continue
                nfb += fb
                he.append(abs(p / t_of(r) - 1) * 100)
            hold[tag] = {"n": len(he), "median": round(float(np.median(he)), 2), "max": round(float(np.max(he)), 2), "band_fallbacks": nfb}
        table = []
        for (s, bk), band in sorted(fitp["bands"].items()):
            if s != shape:
                continue
            cfg = json.loads(bk)
            for op, nspw in (("w13", band["nspw13"]), ("w2", band["nspw2"])):
                table.append(
                    {
                        "op_name": op,
                        "block_m": cfg["BLOCK_SIZE_M"],
                        "block_n": cfg["BLOCK_SIZE_N"],
                        "num_warps": cfg.get("num_warps"),
                        "num_stages": cfg.get("num_stages"),
                        "config": cfg,
                        "config_key": bk,
                        "resident_ctas_per_sm": band["occ"],
                        "ns_per_wave": round(nspw * 1e9, 1),
                        "wave_identified": bool(nspw > 0),
                        "occupancy_identified": bool(band.get("occ_identified", True)),
                        "n_cells": band["n_cells"],
                    }
                )
        a, b = fitp["overhead"][shape]
        shapes_block[shape] = {
            "config_table": table,
            "overhead": {
                "a_ns": round(a * 1e9, 1),
                "b_ns_per_row": round(b * 1e9, 4),
                "provenance": "b: wall-clock fixed-effects slope over R within (config band, K, A) groups of the coalescing campaign (profiler-free — profiler kernel sums are instrumentation-inflated); a: per-card free parameter of the outer fit",
            },
            "topk": topk[shape],
            "gemm_floor": {
                "anchors_K_to_ns": [[k, round(v * 1e9, 1)] for k, v in fitp["floors"][shape]],
                "note": "t_gemm = max(wave_sum, interp(anchors, K_touched)); lower envelope of small-B cells per touched-expert count (cold weight-read floor)",
            },
            "validation": {"fit_uniform": segs, "holdouts": hold},
        }
        report.append(f"### {shape}")
        report.append("| segment | n | median% | p90% | max% |")
        report.append("|---|---|---|---|---|")
        for tag, v in segs.items():
            report.append(f"| {tag} | {v['n']} | {v['median']} | {v.get('p90', '-')} | {v.get('max', '-')} |")
        report.append(f"holdouts: {json.dumps(hold)}")
        report.append("")
    return shapes_block


def shape_block_differences(fresh: Mapping[str, Any], pinned: Mapping[str, Any]) -> dict[str, Any]:
    """What differs between two fitted shape blocks, ignoring bands the fresh fit could not identify.

    Config-table rows are compared by ``(op_name, config_key)`` without the
    ``occupancy_identified`` flag (older blocks do not carry it); a row whose
    occupancy the fresh fit reports as unidentified is skipped, because any
    of the tied hypotheses is an equally valid reading of the data.  Every
    other key of the block must match exactly, except the holdout tables of a
    shape with unidentified bands (they depend on which tied hypothesis was
    taken; the fit-cell tables do not).
    """

    diffs: dict[str, Any] = {}
    def rows(block):
        return {(r["op_name"], r["config_key"]): {k: v for k, v in r.items() if k != "occupancy_identified"} for r in block.get("config_table", [])}
    fresh_rows, pinned_rows = rows(fresh), rows(pinned)
    unidentified = {(r["op_name"], r["config_key"]) for r in fresh.get("config_table", []) if not r.get("occupancy_identified", True)}
    bands = sorted(f"{op}:{key}" for key_pair in set(fresh_rows) | set(pinned_rows) for op, key in [key_pair] if key_pair not in unidentified and fresh_rows.get(key_pair) != pinned_rows.get(key_pair))
    if bands:
        diffs["config_table"] = bands
    for key in sorted(set(fresh) | set(pinned)):
        if key in ("config_table", "validation"):
            continue
        if fresh.get(key) != pinned.get(key):
            diffs[key] = True
    fv, pv = fresh.get("validation", {}), pinned.get("validation", {})
    if fv.get("fit_uniform") != pv.get("fit_uniform"):
        diffs["validation.fit_uniform"] = True
    # the holdout cells (ragged, ratio, resident) do respond to the occupancy choice, so their
    # tables are compared only when every band of the shape is identified by the fit cells
    if not unidentified and fv.get("holdouts") != pv.get("holdouts"):
        diffs["validation.holdouts"] = True
    return diffs


def fit_card(
    results: str | Path,
    tag: str,
    *,
    shapes: Sequence[Shape] = DEFAULT_SHAPES,
    venue: str | None = None,
    log: Callable[[str], None] | None = None,
) -> CardFit:
    """Fit one campaign (data tag) and build its v2 card block."""

    table = shape_table(shapes)
    rows = load_rows(results, tag, log=log)
    unknown = sorted({r["shape"] for r in rows} - set(table))
    if unknown:
        raise ValueError(f"campaign {tag!r} measured shapes missing from the registry: {unknown}")
    gpu, sm = card_identity(rows)
    time_by_key = {r["key"]: r for r in rows}
    geometry = {s.name: (s.hidden, s.inter) for s in shapes}
    kerns = kern_measurements(load_kern(results, tag, log=log), time_by_key, geometry)
    rows = effective_rows(results, tag, rows)
    fitp = fit_params(rows, kerns, sm=sm, shapes=shapes)
    report = [f"## {tag}  (g_min={fitp['g_min']:.3f}, q={fitp['q']:.2f}, eta={fitp['eta']:.2f}; kern cells used {len(kerns)})"]
    shapes_block = _shapes_block(sm, shapes, fitp, rows, report)
    block = {
        "gpu": gpu,
        "data_tag": tag,
        "venue": venue or gpu,
        "sm": sm,
        "tail_discount": {"g_min": round(fitp["g_min"], 4), "q": round(fitp["q"], 3), "eta_w0": round(fitp["eta"], 3)},
        "shapes": shapes_block,
    }
    return CardFit(tag=tag, gpu=gpu, sm=sm, params=fitp, block=block, report=report, kern_cells=len(kerns))


def wave_fit_blob(cards: dict[str, dict[str, Any]], *, stack: str = DEFAULT_STACK) -> dict[str, Any]:
    """Assemble the v2 wave-fit JSON (``cards`` keyed by evaluator card id)."""

    return {
        "schema": WAVE_FIT_SCHEMA,
        "wave_convention": WAVE_CONVENTION,
        "protocol": PROTOCOL,
        "stack": stack,
        "cards": dict(cards),
    }


__all__ = [
    "DEFAULT_STACK",
    "FIT_RATIOS",
    "HOLD_RATIOS",
    "RATIO_CAL",
    "WAVE_FIT_SCHEMA",
    "CardFit",
    "band_key",
    "card_identity",
    "effective_rows",
    "fit_card",
    "fit_params",
    "floor_of",
    "load_kern",
    "load_rows",
    "predict_cell",
    "t_of",
    "wave_fit_blob",
]
