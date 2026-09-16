#!/usr/bin/env python3
"""End-to-end causal replay of a request corpus: the runtime (drift-triggered
warm search, replicas, per-step routing) against token balance (LPT / EPLB)
and the default block placement, on a frozen platform scorer.

One *cell* = one (arm, batch) run.  Each cell writes ``COMPLETE.json``, the
raw logs (``raw/*.jsonl.gz``) and every deployment that was in service
(``deployments/*.npz``), which ``analyze_e2e.py`` aggregates and
``moeving.runtime.anchors`` exports for GPU timing.

Examples::

    # synthetic smoke (no data needed; a few minutes on the toy geometry)
    python experiments/e2e/run_e2e.py --synthetic 400 --model qwen235b --platform a100_sxm_8x \\
        --batches 256 --arms default lpt_static ours_tv --search-spl 0.2 --results results/smoke

    # a real corpus written with moeving.runtime.corpus.write_corpus
    python experiments/e2e/run_e2e.py --corpus /data/corpora/oct --begin 0 --end 40115 \\
        --batches 4096 16384 --arms default lpt_static lpt_p256 ours_tv --theta 0.16

All times are the frozen scorer's model of the MoE decode step; nothing here
is GPU timing (the summary carries ``metric_scope``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from moeving.evaluator import Platform, RoutedStepTrace
from moeving.optimizer import ReplicaSearchConfig, optimize
from moeving.runtime import Controller, Deployment, RefreshConfig, lpt_owners
from moeving.runtime.anchors import save_cell_deployments
from moeving.runtime.audit import audit_replay
from moeving.runtime.controller import deployment_from_plan
from moeving.runtime.corpus import (
    CausalPredictor,
    Corpus,
    UniformPredictor,
    load_aggregate_profiles,
    synthetic_corpus,
)
from moeving.runtime.replay import METRIC_SCOPE, RawDirectory, ReplayConfig, ReplayEngine, read_log
from moeving.runtime.serving_cache import CachedStepScorer


class RecordingController(Controller):
    """Controller that archives every deployment it took into service (for the anchors)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.installed = {self.deployment.fingerprint: self.deployment}

    def commit(self, candidate):
        super().commit(candidate)
        self.installed[self.deployment.fingerprint] = self.deployment


# init: identity (block placement) | lpt (token balance on the provisioning window) | ours (searched on it)
# trigger/mode: the controller's refresh policy for the run
ARMS = {
    "default": dict(init="identity", trigger="none"),
    "lpt_static": dict(init="lpt", trigger="none"),
    "lpt_tv": dict(init="lpt", trigger="tv", mode="lpt"),
    "lpt_p256": dict(init="lpt", trigger="periodic", period_steps=256, mode="lpt"),
    "lpt_p128": dict(init="lpt", trigger="periodic", period_steps=128, mode="lpt"),
    "lpt_p64": dict(init="lpt", trigger="periodic", period_steps=64, mode="lpt"),
    "ours_static": dict(init="ours", trigger="none"),
    "ours_tv": dict(init="ours", trigger="tv", mode="warm"),
    "ours_p256": dict(init="ours", trigger="periodic", period_steps=256, mode="warm"),
    "ours_p128": dict(init="ours", trigger="periodic", period_steps=128, mode="warm"),
    "ours_p64": dict(init="ours", trigger="periodic", period_steps=64, mode="warm"),
    "ours_cold_tv": dict(init="ours", trigger="tv", mode="cold"),
    "block_tv": dict(init="identity", trigger="tv", mode="warm"),
}


def provisioning_window(corpus: Corpus, task: dict) -> RoutedStepTrace:
    """The routed tokens the initial deployments are provisioned on.

    ``--train-window`` (npz with ``routes`` [L, X, K] and ``homes``) when given;
    otherwise the first ``train_requests`` requests of the corpus slice,
    sampled to ``batch`` whole tokens (a stand-in for the previous window of
    the same service).
    """

    W = corpus.world_size
    if task.get("train_window"):
        with np.load(task["train_window"]) as z:
            routes, homes = np.asarray(z["routes"], dtype=np.int64), np.asarray(z["homes"], dtype=np.int64)
    else:
        n = min(int(task["train_requests"]), corpus.n_requests)
        blocks, homes_l = [], []
        for rid in range(n):
            r = corpus.request_routes(rid)
            if len(r):
                blocks.append(np.asarray(r, dtype=np.int64).transpose(1, 0, 2))
                homes_l.append(np.full(len(r), corpus.homes[rid], dtype=np.int64))
        routes, homes = np.concatenate(blocks, axis=1), np.concatenate(homes_l)
    if routes.shape[1] > task["batch"]:
        sel = np.sort(np.random.default_rng(task["seed"]).choice(routes.shape[1], task["batch"], replace=False))
        routes, homes = routes[:, sel], homes[sel]
    return RoutedStepTrace(np.ascontiguousarray(routes), num_experts=corpus.num_experts, world_size=W, home_x=np.ascontiguousarray(homes))


def initial_deployment(platform, model, kind: str, corpus: Corpus, task: dict, cache_dir: Path) -> tuple[Deployment, np.ndarray, dict]:
    trace = provisioning_window(corpus, task)
    L, E, W = trace.num_layers, trace.num_experts, trace.world_size
    counts = trace.n_le
    info = {"kind": kind, "window_tokens": int(trace.num_tokens)}
    if kind == "identity":
        return Deployment.block(L, E, W), counts, info
    if kind == "lpt":
        return Deployment.single_copy(lpt_owners(counts, W), W), counts, info
    if kind == "lpt_file":
        with np.load(task["init_from"]) as z:
            return Deployment.single_copy(np.asarray(z["owners"], dtype=np.int64), W), counts, info | {"file": task["init_from"]}
    if kind == "ours":
        extra = int(task["extra_slots"])
        key = hashlib.sha256(json.dumps({"platform": task["platform"], "model": task["model"], "fp": trace.fingerprint, "spl": task["search_spl"], "rspl": task["replica_spl"], "x": extra, "seed": task["seed"]}, sort_keys=True).encode()).hexdigest()[:16]
        path = cache_dir / f"ours_init_{key}.npz"
        if path.exists():
            return Deployment.load(path), counts, info | {"cache": str(path)}
        if task.get("init_from"):
            with np.load(task["init_from"]) as z:
                d = Deployment.with_hosts(np.asarray(z["owners"], dtype=np.int64), np.asarray(z["hosts"], dtype=bool), E // W + extra)
            return d, counts, info | {"file": task["init_from"]}
        replicas = ReplicaSearchConfig(extra_slots_per_rank=extra, seconds_per_layer=float(task["replica_spl"]), rng_seed=int(task["seed"])) if extra > 0 and task["replica_spl"] > 0 else None
        t0 = time.time()
        plan = optimize(platform, model, trace, start=Deployment.block(L, E, W).owners, budget_s=float(task["search_spl"]), workers=int(task["search_workers"]), replicas=replicas, seed=int(task["seed"]), seeds={"lpt": lpt_owners(counts, W)}, clock="process")
        d = deployment_from_plan(plan, trace, W, extra)
        d.save(path)
        return d, counts, info | {"cache": str(path), "search_wall_s": time.time() - t0, "predicted_ns": float(plan.predicted_ns), "start_ns": float(plan.start_ns), "replicas": int(d.replica_count)}
    raise ValueError(kind)


def load_corpus(task: dict) -> Corpus:
    if task.get("synthetic"):
        g = task["geometry"]
        return synthetic_corpus(int(task["synthetic"]), num_layers=g["num_layers"], num_experts=g["num_experts"], top_k=g["top_k"], world_size=task["world_size"], seed=int(task["seed"]), drift_period=int(task["synthetic_drift"]), mean_length=float(task["synthetic_length"]))
    full = Corpus.open(task["corpus"], world_size=task["world_size"])
    begin, end = task["request_range"]
    return full.subset(np.arange(begin, min(end, full.n_requests), dtype=np.int64))


def run_job(task: dict) -> dict:
    out = Path(task["results"]) / task["id"]
    signature = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
    if (out / "COMPLETE.json").exists():
        old = json.loads((out / "COMPLETE.json").read_text())
        if old["task_sha256"] != signature:
            raise RuntimeError(f"{task['id']}: completed cell has a different configuration")
        return old
    out.mkdir(parents=True, exist_ok=True)
    attempt = out / f"attempt_{len(sorted(out.glob('attempt_*'))):03d}"
    attempt.mkdir()
    started = time.time()
    try:
        arm = ARMS[task["arm"]]
        platform = Platform.load(task["platform"])
        model = task["model"]
        corpus = load_corpus(task)
        W = corpus.world_size
        if platform.world_size != W:
            raise ValueError(f"platform world size {platform.world_size} != corpus world size {W}")
        spec = platform.model_spec(model)
        if (spec.num_layers, spec.num_experts, spec.top_k) != (corpus.n_layers, corpus.num_experts, corpus.top_k):
            raise ValueError("model geometry does not match the corpus")
        scorer = CachedStepScorer(platform, model)
        cache_dir = Path(task["results"]) / "inputs"
        cache_dir.mkdir(parents=True, exist_ok=True)
        init, ref_counts, init_info = initial_deployment(platform, model, arm["init"], corpus, task, cache_dir)
        extra = int(task["extra_slots"]) if arm["init"] == "ours" else 0
        rcfg = RefreshConfig(
            trigger=arm["trigger"],
            tv_threshold=float(task["theta"]),
            periodic_interval_steps=int(arm.get("period_steps", 0)),
            tv_window_steps=int(task["tv_window"]),
            history_window_steps=int(task["history_window"]),
            history_stride_steps=int(task["history_stride"]),
            max_training_tokens=int(task["batch"]),
            search_input="last_step" if task.get("search_v2") else "history_sample",
            search_mode=arm.get("mode", "warm"),
            search_seconds_per_layer=float(task["search_spl"]),
            search_workers=int(task["search_workers"]),
            control_workers=int(task["control_workers"]),
            replica_seconds_per_layer=float(task["replica_spl"]) if extra > 0 else 0.0,
            extra_slots_per_rank=extra,
            kappa_pct=float(task["kappa"]),
            migration_bw_bytes_per_ns=float(task["migration_bw"]),
            seed=int(task["seed"]),
        )
        controller = RecordingController(platform, model, init, rcfg, reference_counts=ref_counts)
        caps = [task["batch"] // W] * W
        rc = ReplayConfig(n_clusters=1, max_queue=int(task["max_queue"]), home_seat_caps=caps, policy=task["policy"], max_visible_wait_ns=1e9, charge_dispatch_time=True)
        predictor = None
        if task["policy"] != "fifo":
            predictor = CausalPredictor(corpus, load_aggregate_profiles(task["predictor"])) if task.get("predictor") else UniformPredictor(corpus.n_layers, corpus.num_experts)
        raw = RawDirectory(attempt / "raw")
        engine = ReplayEngine(corpus, scorer, [controller], config=rc, predictor=predictor, raw_factory=raw)
        result = engine.run()
        audit = audit_replay(result, corpus, home_seat_caps=caps, recompute_routes=bool(task.get("audit_routes", True)))
        deployments = dict(controller.installed)
        missing = {row["mapping_fingerprint"] for row in read_log(attempt / "raw" / "steps.jsonl.gz")} - set(deployments)
        if missing:
            raise AssertionError(f"steps served on unarchived deployments: {sorted(missing)}")
        save_cell_deployments(attempt / "deployments", deployments)
        row = {
            "status": "pass",
            "task": task,
            "task_sha256": signature,
            "summary": result.summary,
            "audit": audit,
            "initial_deployment": dict(init_info, fingerprint=init.fingerprint),
            "installed_fingerprints": list(deployments),
            "raw_directory": str((attempt / "raw").relative_to(out)),
            "raw_manifest": raw.manifest(),
            "host": os.uname().nodename,
            "worker_wall_s": time.time() - started,
            "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "scorer_cache": scorer.stats,
            "metric_scope": METRIC_SCOPE,
        }
        (attempt / "RESULT.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        (out / "COMPLETE.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        return row
    except Exception as e:  # noqa: BLE001 - the cell reports its failure
        row = {"status": "error", "task": task, "error": repr(e), "traceback": traceback.format_exc(), "worker_wall_s": time.time() - started}
        (attempt / "ERROR.json").write_text(json.dumps(row, indent=2) + "\n")
        return row


def make_tasks(args) -> list[dict]:
    geometry = None
    if args.synthetic:
        spec = Platform.load(args.platform).model_spec(args.model)
        geometry = {"num_layers": spec.num_layers, "num_experts": spec.num_experts, "top_k": spec.top_k}
    tasks = []
    for batch in args.batches:
        for arm in args.arms:
            if arm not in ARMS:
                raise SystemExit(f"unknown arm {arm}; choose from {list(ARMS)}")
            t = {
                "id": f"{args.tag}_{args.platform}_x{batch}_{arm}",
                "platform": args.platform,
                "model": args.model,
                "world_size": args.world_size or Platform.load(args.platform).world_size,
                "corpus": args.corpus,
                "synthetic": args.synthetic,
                "synthetic_drift": args.synthetic_drift,
                "synthetic_length": args.synthetic_length,
                "geometry": geometry,
                "request_range": [args.begin, args.end],
                "train_requests": args.train_requests,
                "train_window": args.train_window,
                "batch": int(batch),
                "arm": arm,
                "theta": args.theta,
                "kappa": args.kappa,
                "tv_window": args.tv_window,
                "history_window": args.history_window,
                "history_stride": args.history_stride,
                "search_spl": args.search_spl,
                "replica_spl": args.replica_spl,
                "extra_slots": args.extra_slots,
                "search_workers": args.search_workers,
                "control_workers": args.control_workers,
                "migration_bw": args.migration_bw,
                "max_queue": args.max_queue,
                "policy": args.policy,
                "predictor": args.predictor,
                "seed": args.seed,
                "results": str(Path(args.results).resolve()),
                "audit_routes": not args.no_audit_routes,
                "init_from": args.init_from,
                "search_v2": bool(args.search_v2),
            }
            if arm.endswith("_tv") or "_tv" in arm:
                t["id"] += f"_th{args.theta}"
            tasks.append(t)
    return tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="e2e")
    ap.add_argument("--platform", default="a100_sxm_8x", help="packaged platform name or platform JSON")
    ap.add_argument("--model", default="qwen235b", help="packaged model profile name")
    ap.add_argument("--world-size", type=int, default=None, help="home ranks of the corpus (default: the platform's)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--corpus", default=None, help="corpus root (moeving.runtime.corpus.write_corpus)")
    src.add_argument("--synthetic", type=int, default=None, help="use a synthetic corpus of this many requests")
    ap.add_argument("--synthetic-drift", type=int, default=200, help="synthetic: requests per hot-set rotation")
    ap.add_argument("--synthetic-length", type=float, default=64.0, help="synthetic: mean decode length")
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--train-requests", type=int, default=512, help="provisioning window: first N requests of the slice")
    ap.add_argument("--train-window", default=None, help="provisioning window npz (routes [L,X,K], homes) instead")
    ap.add_argument("--batches", type=int, nargs="+", default=[4096])
    ap.add_argument("--arms", nargs="+", default=["default", "lpt_static", "lpt_p256", "ours_tv"])
    ap.add_argument("--theta", type=float, default=0.16)
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--tv-window", type=int, default=256)
    ap.add_argument("--history-window", type=int, default=16)
    ap.add_argument("--history-stride", type=int, default=16)
    ap.add_argument("--search-spl", type=float, default=3.56, help="search seconds per layer (process clock)")
    ap.add_argument("--replica-spl", type=float, default=0.5)
    ap.add_argument("--extra-slots", type=int, default=2)
    ap.add_argument("--search-workers", type=int, default=32)
    ap.add_argument("--control-workers", type=int, default=32)
    ap.add_argument("--migration-bw", type=float, default=50.0, help="bytes per ns")
    ap.add_argument("--max-queue", type=int, default=128)
    ap.add_argument("--policy", default="fifo", choices=["fifo", "load", "affinity", "affinity_load"])
    ap.add_argument("--predictor", default=None, help="aggregate profiles npz for placement-aware policies")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--results", default="results/main")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-audit-routes", action="store_true")
    ap.add_argument("--init-from", default=None, help="npz with owners/hosts for the ours initial deployment")
    ap.add_argument("--search-v2", action="store_true", help="search on the last real step instead of the sampled window")
    args = ap.parse_args(argv)
    if args.corpus is None and args.synthetic is None:
        ap.error("--corpus or --synthetic is required")
    tasks = make_tasks(args)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    (results / f"plan_{args.tag}_{int(time.time())}.json").write_text(json.dumps(tasks, indent=2) + "\n")
    failed = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_job, t) for t in tasks]
        for f in as_completed(futures):
            r = f.result()
            if r["status"] != "pass":
                failed.append(r)
            s = r.get("summary", {})
            print(json.dumps({"task": r["task"]["id"], "status": r["status"], "wall_min": round(r["worker_wall_s"] / 60, 2), "service_s": s.get("aggregate_cluster_service_time_ns", 0) / 1e9, "install_s": s.get("install_time_ns", 0) / 1e9, "versions": s.get("mapping_versions"), "moved_GB": s.get("migrated_bytes", 0) / 1e9, "error": r.get("error")}), flush=True)
    if failed:
        for r in failed:
            print(r["traceback"], file=sys.stderr)
        raise SystemExit(f"{len(failed)} cells failed")
    print(json.dumps({"status": "complete", "cells": len(tasks)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
