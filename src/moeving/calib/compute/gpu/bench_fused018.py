#!/usr/bin/env python3
"""vLLM 0.18 ``fused_experts`` calibration bench (runs on the GPU, inside the frozen image).

One executable for the whole compute campaign; ``--experiment`` selects the
measurement matrix, everything else (weights, cold protocol, clock-keeper,
selector band mapping, profiler splits, resumable append-only JSONL) is shared:

* ``main``  -- grid K x B, fine K=8 / K=1 sweeps, ragged, ratio, resident, kern
               subset; selector bands for E_local in {1, 8, 16, 32}.
* ``k64``   -- K in {48, 64} anchors, replica-slot (resident) cells, ragged
               holdouts; selector bands for E_local in {32, 48, 64}.
* ``ratio`` -- the coalescing campaign: at fixed (K, A) the assignments-per-row
               ratio A/R sweeps {1, 1.25, 1.5, 2, 3, 4, 6, 8} (capped at
               min(top_k, K)); ratios 1/1.5/3/8 enter the fit, the others are
               holdouts; plus extreme-split probes and a profiler subset.
* ``dense`` -- one shape at fixed K, tokens per expert on a grid dense enough
               to resolve every tile boundary; never pooled into the fit
               (out-of-sample).

The top-k 6 shapes are ordinary shapes here (``--shapes dsv4flash_tk6,...``);
their ratio sweep caps at 6 because a row holds ``top_k`` slots.

Protocol lineage (unchanged from the research tree; md5 of the originals:
main 7c4715d04de7c49c34060fe7cc857311, k64 a4e7bbac242c97bfd6f0da8ba7779445,
tk6 da0a77982f4326bcc1d731d7dc9a639c, k64_tk6 d8a224933532ffc913da7b267e14d82b,
ratio 2d9d77008ca44d680386d1ae65ef9bed, ratio_tk6 adaece686bd9c14a968e9dbb1d0500b4,
dense 9df213aa48974692430e559709890196):
  * fused_experts call signature (bf16 weights*0.02, fp32 topk weights=1/topk,
    GLOBAL topk ids + expert_map with -1 for nonlocal, inplace=False);
  * COLD timing = 256MB L2 flush (FLUSH.zero_()) enqueued before every timed
    iteration, inside the same stream but outside the event window; median
    over adaptive reps; in-loop clock-keeper bursts every ``--heat-every`` reps;
  * WARM timing recorded alongside.
One extension, off by default (``--host-lead``).  The repetitions of a cell are queued
without waiting for the GPU, so a window is GPU time as long as the host queues work
faster than the card executes it.  A fast card under a slow or busy host turns that
around for the small cells: the card finishes the flush and the kernels before the
host has launched the next ones, waits, and the window reads the host's launch time
(repeats split into two modes; the median lands on the wrong one).  ``--host-lead
auto`` queues more of the same flush ahead of each window, enough that one repetition
(the flushes, the cell and its share of the keeper) holds twice the host's launch time
of GPU work; a cell that already does is measured exactly as before.  No more than
that: on a power-capped card the padding lowers the duty cycle, the clock stays higher,
and a padded cell of 0.5 ms and more reads 1-3 % faster than the unpadded one would.
Every row records the host's launch time and the GPU work queued per repetition, and a
cell whose host is the slower of the two is logged ``HOSTBOUND``.
Outputs (resumable, append-only JSONL):
  {prefix}_time.jsonl  one row per workload cell (cold+warm stats, config, tiles, waves)
  {prefix}_cfg.jsonl   config-selector band map per (shape, E_local)
  {prefix}_kern.jsonl  torch.profiler kernel splits for a subset of cells
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time

import numpy as np
import torch

SHAPES = {
    # name: (hidden, inter, E_global, top_k)
    "qwen235b": (4096, 1536, 128, 8),
    "qwen30b": (2048, 768, 128, 8),
    "dsv4flash": (4096, 2048, 256, 8),
    "dsv4pro": (7168, 3072, 256, 8),
    "ds671b": (7168, 2048, 256, 8),
    # top-k 6 variants of the two DeepSeek-V4 shapes: same weight geometry, but every
    # per-row stage (id tensor, act_and_mul, moe_sum, align) runs over R x 6 slots
    "dsv4flash_tk6": (4096, 2048, 256, 6),
    "dsv4pro_tk6": (7168, 3072, 256, 6),
}
SHAPE_ORDER = ["qwen235b", "qwen30b", "dsv4flash", "dsv4pro", "ds671b"]
TK6_SHAPES = ["dsv4flash_tk6", "dsv4pro_tk6"]
E_LOCAL_MAX = 32             # 64 for the k64 experiment (replica slots up to 64)
DEFAULT_RATIO = 1.5          # assignments per received row (their staircase: 4096/2749)
RATIOS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)   # coalescing campaign; a row holds at most min(top_k, K) locals
FLUSH_BYTES = 256 * 1024 * 1024
HOST_LEAD_FACTOR = 2.0            # --host-lead auto: GPU work per repetition, in host launch times
HOSTBOUND_ABORT_AFTER = 40        # cells timed before the bench judges the machine
HOSTBOUND_ABORT_FRACTION = 0.25   # of them host-bound: stop, the campaign would be thrown away


def parse_host_lead(text) -> tuple[str, float]:
    """``off`` | ``auto`` | microseconds -> (mode, seconds of GPU work to queue per repetition)."""

    text = str(text).strip().lower()
    if text in ("", "off", "0", "0.0"):
        return "off", 0.0
    if text == "auto":
        return "auto", 0.0
    try:
        value = float(text)
    except ValueError:
        raise SystemExit(f"--host-lead must be off, auto or a number of microseconds, got {text!r}") from None
    if value < 0:
        raise SystemExit("--host-lead must not be negative")
    return "fixed", value * 1e-6


def lead_flushes(need_s: float, cell_s: float, flush_s: float, keeper_share_s: float = 0.0) -> int:
    """Flushes to queue ahead of a window so that one repetition holds ``need_s`` of GPU work.

    The cell, the protocol's own flush and the repetition's share of the keeper
    count toward it; a cell that is long enough gets none and is measured
    exactly as without the option.
    """

    if need_s <= 0 or flush_s <= 0:
        return 0
    return max(0, math.ceil((need_s - cell_s - flush_s - keeper_share_s) / flush_s))


def keeper_share(keeper_s: float, heat_every: int, heat_iters: int) -> float:
    """GPU time of the clock keeper per repetition (``heat_iters`` matmuls every ``heat_every`` repetitions)."""

    return heat_iters * keeper_s / heat_every if heat_every > 0 else 0.0


def gpu_work_per_rep(cell_s: float, flush_s: float, lead: int, keeper_s: float, heat_every: int, heat_iters: int) -> float:
    """GPU time one repetition of the cold loop queues: the flushes, the cell, its share of the keeper."""

    return cell_s + (lead + 1) * flush_s + keeper_share(keeper_s, heat_every, heat_iters)


def add_shape_spec(spec: str) -> str:
    """Register ``name:hidden:inter:experts:topk`` in SHAPES; returns the name."""

    parts = spec.split(":")
    if len(parts) != 5:
        raise SystemExit(f"--shape-spec must be name:hidden:inter:experts:topk, got {spec!r}")
    name = parts[0].strip().lower()
    dims = tuple(int(p) for p in parts[1:])
    if not name or min(dims) <= 0:
        raise SystemExit(f"invalid shape spec {spec!r}")
    SHAPES[name] = dims
    return name


# --------------------------------------------------------------------- vllm
def import_vllm_bits():
    from vllm.model_executor.layers.fused_moe.fused_moe import (  # noqa
        fused_experts,
        try_get_optimal_moe_config,
    )
    return fused_experts, try_get_optimal_moe_config


def select_config(try_cfg, shape, e_local, top_k, rows):
    h, i = shape
    cfg = try_cfg((e_local, 2 * i, h), (e_local, h, i), top_k, None, int(rows))
    return {k: int(v) if isinstance(v, (int, np.integer)) else v for k, v in dict(cfg).items()}


# ---------------------------------------------------------------- workloads
def counts_for(dist: str, k: int, total: int) -> list[int]:
    if total < k:
        raise ValueError("total assignments < touched experts")
    if dist == "uniform":
        base = total // k
        counts = [base] * k
        for j in range(total - base * k):
            counts[j] += 1
        return counts
    if dist == "geom":                      # geometric decay, ratio 0.6, min 1
        w = np.power(0.6, np.arange(k))
        c = np.maximum(1, np.floor(w / w.sum() * total).astype(int))
        c[0] += total - int(c.sum())
        if c[0] < 1:
            raise ValueError("geom counts infeasible")
        return [int(x) for x in c]
    if dist == "extreme":                   # one hot expert, rest 1 token each
        return [total - (k - 1)] + [1] * (k - 1)
    raise ValueError(dist)


def build_ids(counts, rows, top_k, e_local, e_global, device):
    """Their staircase construction, generalised: spread local assignments across
    rows round-robin; unused slots point at the first NONLOCAL global expert."""
    total = int(sum(counts))
    if total > rows * top_k:
        raise ValueError(f"rows*top_k={rows * top_k} cannot hold {total} assignments")
    nonlocal_id = e_local if e_local < e_global else e_global - 1
    assignments = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    ids = np.full((rows, top_k), nonlocal_id, dtype=np.int32)
    idx = np.arange(total)
    ids[idx % rows, idx // rows] = assignments
    return torch.tensor(ids, dtype=torch.int32, device=device)


def tiles_of(counts, block_m):
    return int(sum(math.ceil(c / block_m) for c in counts))


# ------------------------------------------------------------------- timing
class Bench:
    def __init__(self, device, heat_every=4, heat_iters=4, host_lead="off"):
        # heat_every/heat_iters default to the A100/H100 campaign values; they are
        # per-card knobs the protocol already declares (FUSED018_HANDOVER §6:
        # "A100 每 8×2 就够, H100 个别宿主机 DVFS 更黏"). Defaults keep the code
        # path bit-identical to the 2026-08-12 campaign.
        self.heat_every, self.heat_iters = int(heat_every), int(heat_iters)
        self.lead_mode, self.lead_s = parse_host_lead(host_lead)
        self.flush_s = self.keeper_s = 0.0   # GPU time of one flush / one keeper matmul (measure_fixed)
        self.last = {}                       # host launch time and queued GPU work of the last cold cell
        self.device = device
        self.flush = torch.zeros(FLUSH_BYTES // 4, dtype=torch.float32, device=device)
        self.sm = torch.cuda.get_device_properties(device).multi_processor_count
        self.heat = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device) * 0.02
        self.heat_out = torch.empty_like(self.heat)

    def keep_hot(self, iters=10):
        """Clock-keeper: ~5ms of dense work before each cell so SM clocks stay at
        sustained-serving boost. Without this, phases of the microbench idle-downclock
        and small-cell floors inflate 1.4-3.5x (measured 2026-08-12)."""
        for _ in range(iters):
            torch.matmul(self.heat, self.heat, out=self.heat_out)

    def soak(self, seconds):
        """Optional thermal/boost settle before the FIRST timed cell. seconds=0 is
        a strict no-op (the A100/H100 campaign default). Consumer cards need this
        because they slide from boost into a thermal steady state over ~2 min; the
        in-loop keeper holds a state but cannot skip the transient."""
        if seconds <= 0:
            return
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.keep_hot(50)
            torch.cuda.synchronize()
        print(f"SOAK {seconds}s done clk={self.clock_khz()}", flush=True)

    def measure_fixed(self, reps=30):
        """GPU time of the two fixed pieces of work the protocol queues around a window.

        Each is timed with keeper work queued ahead of it, so the host is not
        the limit.  Used to tell whether the host or the card is the slower
        side of a cell, and by ``--host-lead`` to size the queue.
        """
        def gpu_time(work):
            evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
            for s, e in evs:
                self.keep_hot(2)
                s.record(); work(); e.record()
            torch.cuda.synchronize()
            return float(statistics.median(s.elapsed_time(e) for s, e in evs)) * 1e-3
        self.flush_s = gpu_time(self.flush.zero_)
        self.keeper_s = gpu_time(lambda: self.keep_hot(1))
        return {"flush_us": round(self.flush_s * 1e6, 1), "keeper_us": round(self.keeper_s * 1e6, 1)}

    def clock_khz(self):
        try:
            return int(torch.cuda.clock_rate(self.device))
        except Exception:
            return -1

    def time_cold(self, fn, target_s=1.0, min_reps=30, max_reps=120):
        launches = []
        for _ in range(5):
            t0 = time.perf_counter(); fn(); launches.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
        host_call = float(statistics.median(launches))   # what the host needs to launch the cell once
        padded = self.lead_mode != "off"
        # quick estimate for rep count
        if padded:
            self.keep_hot(self.heat_iters)   # queued ahead, so the estimate is the card's time, not the host's
        self.flush.zero_()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        est = max(e0.elapsed_time(e1) * 1e-3, 1e-6)
        reps = int(min(max_reps, max(min_reps, target_s / est)))
        need = HOST_LEAD_FACTOR * host_call if self.lead_mode == "auto" else self.lead_s
        lead = lead_flushes(need, est, self.flush_s, keeper_share(self.keeper_s, self.heat_every, self.heat_iters)) if padded else 0
        evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
        for j, (s, e) in enumerate(evs):
            if j % self.heat_every == 0:
                self.keep_hot(self.heat_iters)  # in-loop clock-keeper: without it, long rep blocks
                                     # settle into a low-duty-cycle state and tiny-kernel
                                     # floors read 2-3x above the sustained-serving level
                                     # (every-8x2 sufficed on A100; H100 hosts with
                                     # stickier DVFS need every-4x4)
            for _ in range(lead):
                self.flush.zero_()           # --host-lead: more of the same flush ahead of the window
            self.flush.zero_()
            s.record(); fn(); e.record()
        torch.cuda.synchronize()
        xs = sorted(s.elapsed_time(e) * 1e-3 for s, e in evs)
        queued = gpu_work_per_rep(xs[0], self.flush_s, lead, self.keeper_s, self.heat_every, self.heat_iters)
        self.last = {"host_call_us": round(host_call * 1e6, 1), "gpu_rep_us": round(queued * 1e6, 1), "lead_flushes": lead}
        return xs, reps

    def time_warm(self, fn, reps=30, warmup=5):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
        for s, e in evs:
            s.record(); fn(); e.record()
        torch.cuda.synchronize()
        return sorted(s.elapsed_time(e) * 1e-3 for s, e in evs)


def stats(xs):
    n = len(xs)
    return {
        "med": float(statistics.median(xs)),
        "min": float(xs[0]),
        "p25": float(xs[max(0, int(0.25 * n) - 1)]),
        "p75": float(xs[min(n - 1, int(0.75 * n))]),
    }


# ----------------------------------------------------------------- campaign
class Campaign:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda", int(getattr(args, "device", 0)))
        torch.cuda.set_device(self.device)
        torch.manual_seed(20260812)
        self.fused, self.try_cfg = import_vllm_bits()
        self.bench = Bench(self.device, args.heat_every, args.heat_iters, getattr(args, "host_lead", "off"))
        self.cells = self.hostbound = 0
        self.done = self.load_done(args.out_prefix + "_time.jsonl")
        self.fh_time = open(args.out_prefix + "_time.jsonl", "a")
        self.fh_cfg = open(args.out_prefix + "_cfg.jsonl", "a")
        self.fh_kern = open(args.out_prefix + "_kern.jsonl", "a")
        props = torch.cuda.get_device_properties(self.device)
        self.meta = {
            "device": props.name, "sm": props.multi_processor_count,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "vllm": self.vllm_version(),
            "soak_s": args.soak_seconds, "heat_every": args.heat_every,
            "heat_iters": args.heat_iters, "host_lead": str(getattr(args, "host_lead", "off")),
        }
        print("META", json.dumps(self.meta), flush=True)

    @staticmethod
    def vllm_version():
        try:
            import vllm
            return getattr(vllm, "__version__", "?")
        except Exception:
            return "?"

    @staticmethod
    def load_done(path):
        done = set()
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                        done.add(r["key"])
                    except Exception:
                        pass
        return done

    # ------------------------------------------------------------ weights
    def alloc_shape(self, name):
        h, i, eg, tk = SHAPES[name]
        w13 = torch.randn(E_LOCAL_MAX, 2 * i, h, dtype=torch.bfloat16, device=self.device) * 0.02
        w2 = torch.randn(E_LOCAL_MAX, h, i, dtype=torch.bfloat16, device=self.device) * 0.02
        return w13, w2

    # ------------------------------------------------------------- one cell
    def run_cell(self, *a, **kw):
        try:
            self._run_cell(*a, **kw)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"CELLERR OOM {kw}", flush=True)
        except Exception as exc:
            print(f"CELLERR {kw}: {type(exc).__name__}: {exc}", flush=True)

    def _run_cell(self, name, w13, w2, *, exp, k, total, dist="uniform",
                  ratio=DEFAULT_RATIO, e_local=None, kern=False):
        h, i, eg, tk = SHAPES[name]
        e_local = e_local or k
        key = f"{name}|{exp}|k{k}|a{total}|{dist}|r{ratio}|e{e_local}"
        if key in self.done:
            return
        rows = max(1, math.ceil(total / ratio))
        if total > rows * tk:
            rows = math.ceil(total / tk)
        counts = counts_for(dist, k, total)
        if max(counts) > rows * tk:
            return  # infeasible construction
        cfg = select_config(self.try_cfg, (h, i), e_local, tk, rows)
        bm, bn = int(cfg["BLOCK_SIZE_M"]), int(cfg["BLOCK_SIZE_N"])
        hid = torch.randn(rows, h, dtype=torch.bfloat16, device=self.device)
        wts = torch.full((rows, tk), 1.0 / tk, dtype=torch.float32, device=self.device)
        emap = torch.full((eg,), -1, dtype=torch.int32, device=self.device)
        emap[:e_local] = torch.arange(e_local, dtype=torch.int32, device=self.device)
        ids = build_ids(counts, rows, tk, e_local, eg, self.device)
        v13, v2 = w13[:e_local], w2[:e_local]

        def fn():
            self.fused(hid, v13, v2, wts, ids, inplace=False,
                       global_num_experts=eg, expert_map=emap)

        self.bench.keep_hot()
        cold, reps = self.bench.time_cold(fn)
        timing = dict(self.bench.last)
        clock = self.bench.clock_khz()
        self.bench.keep_hot(3)
        warm = self.bench.time_warm(fn)
        tiles = tiles_of(counts, bm)
        row = {
            "key": key, "shape": name, "exp": exp, "K": k, "A": total, "R": rows,
            "dist": dist, "ratio": ratio, "elocal": e_local, "eglobal": eg, "topk": tk,
            "cfg": cfg, "tiles": tiles,
            "waves_w13": math.ceil(tiles * math.ceil(2 * i / bn) / self.bench.sm),
            "waves_w2": math.ceil(tiles * math.ceil(h / bn) / self.bench.sm),
            "reps": reps, "cold": stats(cold), "warm": stats(warm),
            "clock_khz": clock,
            "sec": float(statistics.median(cold)),
            **{k2: v for k2, v in self.meta.items() if k2 in ("device", "sm")},
            **timing,
            "ts": time.time(),
        }
        if dist != "uniform":
            row["counts"] = counts
        self.fh_time.write(json.dumps(row) + "\n"); self.fh_time.flush()
        self.done.add(key)
        self.note_host(key, timing)
        print(f"[{name}/{exp}] K={k} A={total} {dist} r={ratio} e={e_local} "
              f"cold={row['cold']['med']*1e3:.3f}ms warm={row['warm']['med']*1e3:.3f}ms "
              f"bm={bm} tiles={tiles}", flush=True)
        if kern:
            self.run_kern(key, fn)
        del hid, wts, emap, ids
        torch.cuda.empty_cache()

    def note_host(self, key, timing):
        """Log a cell whose host is slower than the GPU work queued per repetition; stop a hopeless run."""
        self.cells += 1
        if timing["gpu_rep_us"] <= 0 or timing["host_call_us"] <= timing["gpu_rep_us"]:
            return
        self.hostbound += 1
        print(f"HOSTBOUND {key} host_launch={timing['host_call_us']}us queued_gpu_work={timing['gpu_rep_us']}us", flush=True)
        if self.bench.lead_mode == "off" and self.cells >= HOSTBOUND_ABORT_AFTER and self.hostbound > HOSTBOUND_ABORT_FRACTION * self.cells:
            print(f"HOSTBOUND ABORT {self.hostbound} of {self.cells} cells: the card finishes its queued work before the host "
                  "has launched the next repetition, so the timed windows hold the host's launch time. "
                  "Run with --host-lead auto.", flush=True)
            raise SystemExit(3)

    def run_kern(self, key, fn, invokes=5):
        try:
            from torch.profiler import profile, ProfilerActivity
            fn(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(invokes):
                    self.bench.flush.zero_()
                    fn()
                torch.cuda.synchronize()
            evs = []
            for ev in prof.events():
                dev = getattr(ev, "device_type", None)
                us = getattr(ev, "self_device_time_total",
                             getattr(ev, "self_cuda_time_total", 0))
                if dev is not None and "CUDA" in str(dev) and us > 0:
                    evs.append({"name": str(ev.name)[:80], "us": float(us)})
            self.fh_kern.write(json.dumps({"key": key, "invokes": invokes,
                                           "events": evs, "ts": time.time()}) + "\n")
            self.fh_kern.flush()
        except Exception as exc:                       # profiling is best-effort
            print(f"KERNERR {key}: {type(exc).__name__}: {exc}", flush=True)

    # ---------------------------------------------------------- band mapping
    def map_bands(self, name, e_local, lo=1, hi=131072):
        h, i, eg, tk = SHAPES[name]
        cfg_at = lambda m: json.dumps(select_config(self.try_cfg, (h, i), e_local, tk, m),
                                      sort_keys=True)
        edges, bands = [], []
        m, cur = lo, cfg_at(lo)
        probes = sorted({int(round(lo * (1.13 ** j))) for j in range(0, 200)} | {hi})
        probes = [p for p in probes if lo <= p <= hi]
        start = lo
        for p in probes[1:]:
            c = cfg_at(p)
            if c != cur:
                a, b = start, p            # edge in (a_last_same, p]; binary search
                x, y = a, p
                while y - x > 1:
                    mid = (x + y) // 2
                    if cfg_at(mid) == cur:
                        x = mid
                    else:
                        y = mid
                bands.append({"rows_lo": start, "rows_hi": x, "cfg": json.loads(cur)})
                edges.append(y)
                start, cur = y, cfg_at(y)
            else:
                pass
        bands.append({"rows_lo": start, "rows_hi": hi, "cfg": json.loads(cur)})
        self.fh_cfg.write(json.dumps({"shape": name, "elocal": e_local, "topk": tk,
                                      "bands": bands, **self.meta}) + "\n")
        self.fh_cfg.flush()
        return bands

    # ------------------------------------------------------------ per shape
    def run_shape_main(self, name):
        print(f"===== {name} =====", flush=True)
        w13, w2 = self.alloc_shape(name)
        band_cache = {e: self.map_bands(name, e) for e in (1, 8, 16, 32)}

        # grid: uniform K x B
        for k in (1, 2, 4, 8, 16, 32):
            bs = [1, 4, 16, 64, 256, 1024]
            if k <= 8:
                bs += [2048, 4096]
            if k >= 16:
                bs += [2048, 4096]         # K=16: A<=64k, K=32: A<=128k
            for b in bs:
                if k * b > self.args.max_a:
                    continue
                self.run_cell(name, w13, w2, exp="grid", k=k, total=k * b)

        # fine8: geometric + band edges (K=8)
        As = sorted({int(round(8 * (1.25 ** j))) for j in range(0, 60)})
        As = [a for a in As if 8 <= a <= min(65536, self.args.max_a)]
        edge_as = []
        for band in band_cache[8]:
            r0 = band["rows_lo"]
            for r in (r0 - 1, r0, r0 + max(1, (band["rows_hi"] - r0) // 2)):
                if r >= 1:
                    a = int(round(r * DEFAULT_RATIO))
                    if 8 <= a <= min(65536, self.args.max_a):
                        edge_as.append(a)
        for a in sorted(set(As + edge_as)):
            self.run_cell(name, w13, w2, exp="fine8", k=8, total=a)

        # fine1: single expert
        As = sorted({int(round(1.35 ** j)) for j in range(0, 32)})
        for a in [a for a in As if 1 <= a <= 4096]:
            self.run_cell(name, w13, w2, exp="fine1", k=1, total=a)

        # dist: ragged
        for k, a in ((8, 64), (8, 1024), (16, 4096), (16, 32768)):
            if a > self.args.max_a:
                continue
            for dist in ("uniform", "geom", "extreme"):
                self.run_cell(name, w13, w2, exp="dist", k=k, total=a, dist=dist)

        # ratio: assignments-per-row sensitivity
        for k, a in ((8, 256), (8, 4096)):
            for ratio in (1.0, 1.5, 3.0, min(8.0, float(SHAPES[name][3]))):   # top-k 6 shapes: 6.0 replaces 8.0 (a row holds top_k slots)
                self.run_cell(name, w13, w2, exp="ratio", k=k, total=a, ratio=ratio)

        # resident: allocated 32, touched K
        for k in (4, 8, 16):
            self.run_cell(name, w13, w2, exp="resident", k=k, total=4096, e_local=32)

        # kern subset: band mids at K=8 + K in {1,16,32} single point
        kern_as = []
        for band in band_cache[8]:
            mid_r = (band["rows_lo"] + min(band["rows_hi"], 65536)) // 2
            a = int(round(mid_r * DEFAULT_RATIO))
            if 8 <= a <= min(65536, self.args.max_a):
                kern_as.append(a)
        for a in kern_as[:10]:
            self.run_cell_kern_only(name, w13, w2, exp="fine8", k=8, total=a)
        for k, a in ((1, 512), (16, 8192), (32, 16384)):
            if a <= self.args.max_a:
                self.run_cell_kern_only(name, w13, w2, exp="grid", k=k, total=a)

        del w13, w2
        torch.cuda.empty_cache()

    def run_shape_k64(self, name):
        print(f"===== {name} k64 =====", flush=True)
        w13, w2 = self.alloc_shape(name)
        # selector bands: 32 re-mapped as a cross-check against the main campaign
        band_cache = {e: self.map_bands(name, e) for e in (32, 48, 64)}

        # grid: uniform K x B at the new K (floor anchors come from the small-B cells)
        for k in (48, 64):
            for b in (1, 4, 16, 64, 256, 1024, 2048):
                if k * b > self.args.max_a:
                    continue
                self.run_cell(name, w13, w2, exp="grid", k=k, total=k * b)

        # resident: allocated E > touched K -- the replica scenario (slots > active)
        for e_local, ks in ((48, (8, 16, 32)), (64, (8, 16, 32, 48))):
            for k in ks:
                self.run_cell(name, w13, w2, exp="resident", k=k, total=4096, e_local=e_local)

        # dist: ragged holdout at the new K
        for k, a in ((48, 4096), (64, 8192)):
            for dist in ("uniform", "geom", "extreme"):
                self.run_cell(name, w13, w2, exp="dist", k=k, total=a, dist=dist)

        # kern subset (grid-aligned A so the timing twin exists)
        for k, a in ((48, 12288), (64, 16384)):
            self.run_cell_kern_only(name, w13, w2, exp="grid", k=k, total=a)

        del w13, w2
        torch.cuda.empty_cache()

    def run_shape_dense(self, name):
        """DENSE per-expert sweep (2026-09-06): for K in --ks, tokens per expert M on a grid
        dense enough to resolve every tile / wave cliff: 1..16 step 1, 18..64 step 2, then
        x1.12 geometric, plus -1/0/+1 probes around BLOCK_SIZE_M multiples up to 4096.
        A = K*M, uniform split, A/R = 1.5; exp = "dense". Everything else (weights, cold
        protocol, clock-keeper, band map) is the main bench verbatim. These cells are NOT
        pooled into the fit -- they are an out-of-sample test of the calibrated profile."""
        print(f"===== {name} =====", flush=True)
        w13, w2 = self.alloc_shape(name)
        ks = [int(x) for x in self.args.ks.split(",")]
        for e in sorted({k for k in ks if k in (1, 8, 16, 32)}):
            self.map_bands(name, e)
        for k in ks:
            cap_m = min(16384, self.args.max_a // k)
            ms = set(range(1, 17)) | set(range(18, 65, 2))
            m = 64.0
            while m * 1.12 <= cap_m:
                m *= 1.12
                ms.add(int(round(m)))
            for b in (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
                for probe in (b - 1, b, b + 1):
                    if 1 <= probe <= cap_m:
                        ms.add(probe)
            ms = sorted(mm for mm in ms if 1 <= mm <= cap_m)
            print(f"[{name}/dense] K={k}: {len(ms)} tokens-per-expert points, M in [{ms[0]}, {ms[-1]}]", flush=True)
            for mm in ms:
                self.run_cell(name, w13, w2, exp="dense", k=k, total=k * mm)
        del w13, w2
        torch.cuda.empty_cache()

    def run_shape_ratio(self, name):
        """Coalescing (A/R) campaign, verbatim matrix of bench_fused018_ratio(_tk6)."""
        print(f"===== {name} ratio =====", flush=True)
        h, i, eg, tk = SHAPES[name]
        w13, w2 = self.alloc_shape(name)
        for k in (4, 8, 16):
            for a in (64, 128, 256, 512, 1024, 2048):
                for r in RATIOS:
                    if r > min(tk, k):       # a row holds at most min(top_k, K) locals
                        continue
                    self.run_cell(name, w13, w2, exp="ratio", k=k, total=a, ratio=r)
        for a in (256, 1024):                # dist x ratio separability probe
            for r in (1.5, 3.0, min(8.0, float(tk))):
                self.run_cell(name, w13, w2, exp="ratio", k=8, total=a, ratio=r, dist="extreme")
        for a in (256, 1024):                # attribution subset: all ratios
            for r in RATIOS:
                if r > tk:
                    continue
                self.run_kern_ratio(name, w13, w2, k=8, total=a, ratio=r)
        del w13, w2
        torch.cuda.empty_cache()

    def run_kern_ratio(self, name, w13, w2, *, k, total, ratio, invokes=6):
        """Profiler split of one coalescing cell (key shared with its timing row)."""
        h, i, eg, tk = SHAPES[name]
        key = f"{name}|ratio|k{k}|a{total}|uniform|r{ratio}|e{k}"
        kkey = "KERN:" + key
        if kkey in self.done:
            return
        rows = max(1, math.ceil(total / ratio))
        if total > rows * tk:
            rows = math.ceil(total / tk)
        counts = counts_for("uniform", k, total)
        hid = torch.randn(rows, h, dtype=torch.bfloat16, device=self.device)
        wts = torch.full((rows, tk), 1.0 / tk, dtype=torch.float32, device=self.device)
        emap = torch.full((eg,), -1, dtype=torch.int32, device=self.device)
        emap[:k] = torch.arange(k, dtype=torch.int32, device=self.device)
        ids = build_ids(counts, rows, tk, k, eg, self.device)
        v13, v2 = w13[:k], w2[:k]

        def fn():
            self.fused(hid, v13, v2, wts, ids, inplace=False,
                       global_num_experts=eg, expert_map=emap)

        self.run_kern(kkey, fn, invokes=invokes)
        self.done.add(kkey)
        del hid, wts, emap, ids
        torch.cuda.empty_cache()

    def run_cell_kern_only(self, name, w13, w2, *, exp, k, total):
        """Profile a cell that (usually) already has a timing row."""
        h, i, eg, tk = SHAPES[name]
        key = f"{name}|{exp}|k{k}|a{total}|uniform|r{DEFAULT_RATIO}|e{k}"
        kkey = "KERN:" + key
        if kkey in self.done:
            return
        rows = max(1, math.ceil(total / DEFAULT_RATIO))
        counts = counts_for("uniform", k, total)
        hid = torch.randn(rows, h, dtype=torch.bfloat16, device=self.device)
        wts = torch.full((rows, tk), 1.0 / tk, dtype=torch.float32, device=self.device)
        emap = torch.full((eg,), -1, dtype=torch.int32, device=self.device)
        emap[:k] = torch.arange(k, dtype=torch.int32, device=self.device)
        ids = build_ids(counts, rows, tk, k, eg, self.device)
        v13, v2 = w13[:k], w2[:k]

        def fn():
            self.fused(hid, v13, v2, wts, ids, inplace=False,
                       global_num_experts=eg, expert_map=emap)

        self.run_kern(key, fn)
        self.done.add(kkey)
        del hid, wts, emap, ids
        torch.cuda.empty_cache()

    def run(self):
        self.bench.soak(self.args.soak_seconds)
        print("FIXED", json.dumps(self.bench.measure_fixed()), flush=True)
        runner = {"main": self.run_shape_main, "ratio": self.run_shape_ratio, "k64": self.run_shape_k64, "dense": self.run_shape_dense}[self.args.experiment]
        for name in self.args.shapes:
            runner(name)
        print("ALL DONE", flush=True)


def main(argv=None):
    global E_LOCAL_MAX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--experiment", choices=("main", "ratio", "k64", "dense"), default="main")
    ap.add_argument("--shapes", default=None, help="comma list; default main/k64: the five top-k-8 shapes, dense: qwen235b")
    ap.add_argument("--shape-spec", action="append", default=[], help="name:hidden:inter:experts:topk (repeatable)")
    ap.add_argument("--max-a", type=int, default=131072)
    ap.add_argument("--ks", default="8,32", help="dense only: touched-expert counts to sweep (comma list)")
    ap.add_argument("--soak-seconds", type=float, default=0.0,
                    help="thermal settle before the first timed cell; 0 = campaign default")
    ap.add_argument("--heat-every", type=int, default=4, help="in-loop keeper cadence (reps)")
    ap.add_argument("--heat-iters", type=int, default=4, help="in-loop keeper iters per burst")
    ap.add_argument("--host-lead", default="off",
                    help="off (default) | auto | microseconds: GPU work queued per repetition so the card never waits "
                         "for the host inside a timed window (fast card under a slow or busy host; see the module docstring)")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = ap.parse_args(argv)
    for spec in args.shape_spec:
        add_shape_spec(spec)
    if args.shapes is None:
        args.shapes = ["qwen235b"] if args.experiment == "dense" else list(SHAPE_ORDER)
    else:
        args.shapes = [s for s in args.shapes.split(",") if s]
    for s in args.shapes:
        if s not in SHAPES:
            raise SystemExit(f"unknown shape {s}")
    if args.experiment == "k64":
        E_LOCAL_MAX = 64
    parse_host_lead(args.host_lead)   # reject a bad value before the weights are allocated
    Campaign(args).run()


if __name__ == "__main__":
    main()
