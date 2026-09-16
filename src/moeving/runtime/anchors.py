"""Hardware anchors: real steps of a replay, exported for GPU timing.

The replay prices steps on the frozen scorer.  To check the modelled gains
on hardware, a few served steps are exported as *anchors*: the step's real
routes, the deployment every arm had in service at that step (arms share the
FIFO admission sequence, so steps pair by index), the per-assignment
destination table of replicated deployments, the served-history window that
provisioned the reference deployment, and the scorer's predictions.  The GPU
lane (``moeving.vllm_ext``) times each anchor under each arm.

Anchor directory contract (one directory per anchor)::

    trace_step.npy        int16 [1, X, L, K]   tokens sorted by home, X/W per home
    homes.npy / home.npy  int64 / int16 [X]    home rank of every token
    source_rows.npy       int64 [X]            corpus row of every token
    owners_<ARM>.npy      int64 [L, E]         per arm, plus owners_Default.npy
    hosts_<ARM>.npy       bool  [L, E, W]
    dest_<ARM>.npy        int16 [L, X, K]      destination of every assignment
    window.npz            routes uint8 [L, n, K], homes, steps, source_rows
    window_counts_le.npy  int64 [L, E]         expert counts of the window
    owners_TOKEN_LPT_window.npy                token-balance placement of the window
    meta.json, predictions.json (ms per step, per arm)
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moeving.runtime.baseline import lpt_owners
from moeving.runtime.deployment import Deployment
from moeving.runtime.dynamic_routing_fast import dest_from_fractions, lower_dynamic
from moeving.runtime.replay import read_log


@dataclass
class Cell:
    """One finished replay cell: its result, step rows and installed deployments."""

    path: Path
    complete: dict[str, Any]
    steps: dict[int, dict[str, Any]]
    installs: list[dict[str, Any]]
    deployments: dict[str, Deployment] = field(default_factory=dict)

    @property
    def task(self) -> dict[str, Any]:
        return self.complete.get("task", {})

    def deployment_at(self, fingerprint: str) -> Deployment:
        key = fingerprint[:24]
        if key not in self.deployments:
            raise KeyError(f"{self.path.name}: no saved deployment for {fingerprint}")
        return self.deployments[key]


def load_cell(path: str | Path) -> Cell:
    """Load a cell written by ``experiments/e2e/run_e2e.py`` (``COMPLETE.json`` + raw logs + deployments)."""

    path = Path(path)
    complete = json.loads((path / "COMPLETE.json").read_text(encoding="utf-8"))
    raw = path / complete["raw_directory"]
    steps = {r["step_index"]: r for r in read_log(raw / "steps.jsonl.gz")}
    installs = [r for r in read_log(raw / "refreshes.jsonl.gz") if r["event"] == "install_complete" and r.get("accepted", True)]
    deployments = {}
    dep_dir = raw.parent / "deployments"
    if dep_dir.exists():
        for f in dep_dir.glob("*.npz"):
            deployments[f.stem] = Deployment.load(f)
    return Cell(path, complete, steps, installs, deployments)


def save_cell_deployments(dep_dir: str | Path, deployments: Mapping[str, Deployment]) -> list[str]:
    """Save deployments keyed by fingerprint as ``<fingerprint[:24]>.npz``."""

    dep_dir = Path(dep_dir)
    dep_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for fp, d in deployments.items():
        d.save(dep_dir / f"{fp[:24]}.npz")
        names.append(fp[:24])
    return names


def choose_anchor_steps(steps: Mapping[int, Mapping[str, Any]], batch: int, n_anchors: int, *, sat_frac: float = 0.98, min_step: int = 256) -> list[int]:
    """``n_anchors`` evenly spaced saturated steps (``live_count >= sat_frac * batch``), after ``min_step``."""

    sat = [i for i, r in sorted(steps.items()) if r["live_count"] == batch and i >= min_step] if sat_frac >= 0.98 else []
    if not sat:
        sat = [i for i, r in sorted(steps.items()) if r["live_count"] >= sat_frac * batch and i >= min_step]
    if not sat:
        sat = [i for i, r in sorted(steps.items()) if r["live_count"] >= sat_frac * batch]
    if not sat:
        raise ValueError("no saturated steps")
    idx = np.linspace(0, len(sat) - 1, min(n_anchors, len(sat))).round().astype(int)
    return [sat[i] for i in dict.fromkeys(idx.tolist())]


def step_tokens(corpus, steps: Mapping[int, Mapping[str, Any]], step: int, batch: int, world_size: int, *, top_up_steps: int = 8, strict: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """The routed tokens of one step in the GPU bench layout.

    The bench needs exactly ``batch`` tokens, ``batch / W`` per home.  A step
    can be a few seats short (visible-queue quota gaps), so deficient homes
    are topped up with the same home's rows from the following steps (real
    routed tokens, one step later).  Tokens are then sorted by home and the
    homes relabelled as contiguous blocks; the number of relabelled tokens is
    reported.  Returns ``(routes[L, X, K], homes[X], source_rows[X], info)``.
    """

    r = steps[step]
    ids = list(r["request_ids"])
    pos = np.array(r["positions"], dtype=np.int64)
    routes = np.asarray(corpus.routes(ids, pos), dtype=np.int64)
    homes = np.array(r["homes"], dtype=np.int64)
    src_rows = np.asarray(corpus.source_index)[np.array(ids, dtype=np.int64)]
    W = int(world_size)
    per_home = batch // W
    deficit = {h: per_home - int((homes == h).sum()) for h in range(W)}
    topped = 0
    nxt = step + 1
    while any(v > 0 for v in deficit.values()) and nxt in steps and nxt <= step + top_up_steps:
        rr = steps[nxt]
        nid = list(rr["request_ids"])
        npos = np.array(rr["positions"], dtype=np.int64)
        nh = np.array(rr["homes"], dtype=np.int64)
        pick = []
        for h, dv in deficit.items():
            if dv > 0:
                cand = [i for i in range(len(nid)) if nh[i] == h][:dv]
                pick.extend(cand)
                deficit[h] -= len(cand)
        if pick:
            add = np.asarray(corpus.routes([nid[i] for i in pick], npos[pick]), dtype=np.int64)
            routes = np.concatenate([routes, add], axis=1)
            homes = np.concatenate([homes, nh[pick]])
            src_rows = np.concatenate([src_rows, np.asarray(corpus.source_index)[np.array([nid[i] for i in pick], dtype=np.int64)]])
            topped += len(pick)
        nxt += 1
    info = {"step": int(step), "topped_up_tokens": topped, "deficit": {str(k): int(v) for k, v in deficit.items()}}
    if any(v > 0 for v in deficit.values()):
        if strict:
            raise ValueError(f"anchor step {step}: could not fill seats {deficit}")
        info["filled"] = False
    order = np.argsort(homes, kind="stable")
    routes, homes, src_rows = routes[:, order], homes[order], src_rows[order]
    X = routes.shape[1]
    if X % W:
        raise ValueError(f"anchor step {step}: X={X} not divisible by W={W}")
    target = np.repeat(np.arange(W), X // W)
    info["rehomed"] = int((homes != target).sum())
    info["X"] = int(X)
    return routes, target, src_rows, info


def served_window(corpus, steps: Mapping[int, Mapping[str, Any]], step: int, *, window_steps: int = 256, stride: int = 16, max_tokens: int | None = None, seed: int | None = None) -> dict[str, np.ndarray] | None:
    """Past-only served window (snapshots every ``stride`` steps, ending ``stride`` steps before ``step``)."""

    win_ids = [s for s in range(step - window_steps, step) if s in steps and (step - s) % stride == 0]
    if not win_ids:
        return None
    wr, wh, wsrc = [], [], []
    for s in win_ids:
        rr = steps[s]
        wr.append(np.asarray(corpus.routes(rr["request_ids"], np.array(rr["positions"], dtype=np.int64)), dtype=np.uint8))
        wh.append(np.array(rr["homes"], dtype=np.int64))
        wsrc.append(np.asarray(corpus.source_index)[np.array(rr["request_ids"], dtype=np.int64)])
    routes = np.concatenate(wr, axis=1)
    homes = np.concatenate(wh)
    src = np.concatenate(wsrc)
    if max_tokens is not None and routes.shape[1] > max_tokens:
        sel = np.sort(np.random.default_rng(step if seed is None else seed).choice(routes.shape[1], max_tokens, replace=False))
        routes, homes, src = routes[:, sel], homes[sel], src[sel]
    return {"routes": routes, "homes": homes, "steps": np.array(win_ids, dtype=np.int64), "source_rows": src}


def destination_table(routes_lxk: np.ndarray, homes: np.ndarray, deployment: Deployment, *, mode: str = "dynamic") -> np.ndarray:
    """``dest[L, X, K]`` of a deployment on a step (``dynamic`` per-step routing, ``fractions`` static split, ``owners`` single copy)."""

    if mode == "owners" or deployment.zero_replica:
        return np.ascontiguousarray(deployment.owners[np.arange(deployment.num_layers)[:, None, None], np.asarray(routes_lxk, dtype=np.int64)]).astype(np.int16)
    if mode == "fractions":
        return dest_from_fractions(routes_lxk, homes, deployment.owners, deployment.hosts, deployment.fractions)
    if mode != "dynamic":
        raise ValueError("mode must be dynamic, fractions or owners")
    return lower_dynamic(routes_lxk, homes, deployment.owners, deployment.hosts, want_dest=True)[2]


def _write_arm(d: Path, arm: str, deployment: Deployment, routes: np.ndarray, homes: np.ndarray, dest_mode: str) -> np.ndarray:
    dest = destination_table(routes, homes, deployment, mode=dest_mode)
    L = deployment.num_layers
    ok = deployment.hosts[np.arange(L)[:, None, None], np.asarray(routes, dtype=np.int64), dest.astype(np.int64)]
    if not ok.all():
        raise AssertionError(f"{arm}: destination table sends a token to a non-host rank")
    np.save(d / f"owners_{arm}.npy", deployment.owners.astype(np.int64))
    np.save(d / f"hosts_{arm}.npy", deployment.hosts.astype(bool))
    np.save(d / f"dest_{arm}.npy", np.ascontiguousarray(dest.astype(np.int16)))
    return dest


def export_anchors(
    cells: Mapping[str, str | Path | Cell],
    reference: str,
    corpus,
    scorer,
    out: str | Path,
    *,
    batch: int,
    world_size: int,
    steps: Sequence[int] | None = None,
    n_anchors: int = 6,
    sat_frac: float = 0.98,
    label: str = "even",
    platform: str = "a100_sxm_8x",
    model: str = "qwen235b",
    prefix: str | None = None,
    dest_mode: str = "dynamic",
    window_steps: int = 256,
    window_stride: int = 16,
) -> dict[str, Any]:
    """Export anchors from replay cells (see the module docstring).

    ``cells`` maps arm names (``OURS``, ``TOKEN_LPT``, ...) to cell directories;
    ``reference`` names the arm whose steps choose the anchors.  All cells must
    share the admission sequence (same corpus slice, FIFO policy).
    """

    loaded = {arm: (c if isinstance(c, Cell) else load_cell(c)) for arm, c in cells.items()}
    ref = loaded[reference]
    chosen = [s for s in steps if s in ref.steps] if steps else choose_anchor_steps(ref.steps, batch, n_anchors, sat_frac=sat_frac)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = prefix or platform.split("_")[0]
    L, E, K = corpus.n_layers, corpus.num_experts, corpus.top_k
    default = Deployment.block(L, E, world_size)
    manifest = []
    for n, step in enumerate(chosen):
        try:
            routes, homes, src_rows, info = step_tokens(corpus, ref.steps, step, batch, world_size)
        except ValueError as e:
            manifest.append({"step": int(step), "skipped": str(e)})
            continue
        if routes.shape[1] != batch and sat_frac >= 0.98:
            manifest.append({"step": int(step), "skipped": f"{routes.shape[1]} tokens after top-up, expected {batch}"})
            continue
        r = ref.steps[step]
        for arm, cell in loaded.items():
            other = cell.steps.get(step)
            if other is None or list(other["request_ids"]) != list(r["request_ids"]) or list(other["positions"]) != list(r["positions"]):
                raise ValueError(f"step {step}: live set of arm {arm} differs from the reference arm")
        window = served_window(corpus, ref.steps, step, window_steps=window_steps, stride=window_stride, max_tokens=batch)
        if window is None:
            manifest.append({"step": int(step), "skipped": "no past window"})
            continue
        aid = f"{prefix}_x{batch}_s{step:06d}_{label}{n}"
        d = out / aid
        d.mkdir(exist_ok=True)
        np.save(d / "trace_step.npy", np.ascontiguousarray(routes.transpose(1, 0, 2)[None].astype(np.int16)))
        np.save(d / "homes.npy", homes.astype(np.int64))
        np.save(d / "home.npy", homes.astype(np.int16))
        np.save(d / "source_rows.npy", src_rows.astype(np.int64))
        np.save(d / "owners_Default.npy", default.owners.astype(np.int64))
        predictions = {"Default": float(scorer(routes, homes, default)) / 1e6}
        replicas = {}
        for arm, cell in loaded.items():
            dep = cell.deployment_at(cell.steps[step]["mapping_fingerprint"])
            _write_arm(d, arm, dep, routes, homes, dest_mode)
            predictions[arm] = float(scorer(routes, homes, dep)) / 1e6
            replicas[arm] = float(dep.replica_count) / L
        np.savez_compressed(d / "window.npz", **window)
        counts = np.stack([np.bincount(window["routes"][l].ravel(), minlength=E) for l in range(L)])
        np.save(d / "window_counts_le.npy", counts)
        np.save(d / "owners_TOKEN_LPT_window.npy", lpt_owners(counts, world_size))
        meta = {
            "anchor_id": aid,
            "model": model,
            "platform": platform,
            "X": int(routes.shape[1]),
            "world_size": int(world_size),
            "E": E,
            "K": K,
            "L": L,
            "step": int(step),
            "step_label": f"step {step} ({label}{n})",
            "reference_arm": reference,
            "arms": list(loaded),
            "rehomed": info["rehomed"],
            "topped_up_tokens": info["topped_up_tokens"],
            "home_rule": "t // (X/W); tokens sorted by home",
            "dest_mode": dest_mode,
            "replicas_per_layer": replicas,
            "mapping_versions": {arm: cell.steps[step]["mapping_version"] for arm, cell in loaded.items()},
            "cells": {arm: cell.path.name for arm, cell in loaded.items()},
            "window": {"steps": window["steps"].tolist(), "tokens": int(window["routes"].shape[1])},
            "predictions_unit": "ms per step, frozen scorer",
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        (d / "predictions.json").write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
        row = {"anchor_id": aid, "step": int(step), "pred_ms": predictions, "replicas_per_layer": replicas}
        for arm in loaded:
            row[f"gain_vs_default_pct_{arm}"] = 100.0 * (1.0 - predictions[arm] / predictions["Default"])
        manifest.append(row)
    result = {"batch": int(batch), "world_size": int(world_size), "reference_arm": reference, "cells": {arm: cell.path.name for arm, cell in loaded.items()}, "anchors": manifest}
    (out / "MANIFEST.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def retarget_anchors(
    src: str | Path,
    deployments: str | Path,
    out: str | Path,
    *,
    world_size: int,
    platform: str,
    prefix: str,
    arm: str = "OURS",
    dest_mode: str = "dynamic",
    max_slots: int = 64,
    replica_tlk: bool = False,
) -> dict[str, Any]:
    """Anchors for another platform from exported anchors plus offline-searched deployments.

    ``deployments/<anchor_id>/`` holds ``owners_<ARM>.npy``, ``hosts_<ARM>.npy``
    (and ``fractions_<ARM>.npy`` for ``dest_mode="fractions"``, optional
    ``owners_TOKEN_LPT.npy`` and ``predictions_*.json``) produced by searching
    the anchor's window on the target platform.  Homes follow the bench rule
    for the target world size; the destination table is rebuilt with the
    replay's routing rule.
    """

    src, deployments, out = Path(src), Path(deployments), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for a in sorted(p for p in src.iterdir() if p.is_dir()):
        pc = deployments / a.name
        if not (pc / f"owners_{arm}.npy").exists():
            manifest.append({"anchor_id": a.name, "skipped": "no deployment"})
            continue
        dst = out / a.name.replace(a.name.split("_")[0] + "_", prefix + "_", 1)
        dst.mkdir(exist_ok=True)
        trace = np.load(a / "trace_step.npy")
        routes = np.ascontiguousarray(trace[0].transpose(1, 0, 2).astype(np.int64))
        source_rows = np.load(a / "source_rows.npy").astype(np.int64)
        X = routes.shape[1]
        W = int(world_size)
        if X % W:
            raise ValueError("X must be divisible by the world size")
        order = np.argsort(source_rows % W, kind="stable")
        routes, source_rows = routes[:, order], source_rows[order]
        homes = np.repeat(np.arange(W), X // W).astype(np.int64)
        rehomed = int((homes != source_rows % W).sum())
        owners = np.load(pc / f"owners_{arm}.npy").astype(np.int64)
        hosts = np.load(pc / f"hosts_{arm}.npy").astype(bool)
        L, E, hw = hosts.shape
        if hw != W:
            raise ValueError(f"{a.name}: hosts world size {hw} != world_size {W}")
        if not hosts[np.arange(L)[:, None], np.arange(E)[None, :], owners].all():
            raise ValueError("owner must host its expert")
        slots = int(hosts.sum(axis=1).max())
        if slots > max_slots:
            raise ValueError(f"{a.name}: {slots} slots per rank exceeds {max_slots}")
        if dest_mode == "fractions":
            fr = np.load(pc / f"fractions_{arm}.npy").astype(np.float64)
            dep = Deployment(owners, hosts, fr, max(slots, E // W))
        elif dest_mode == "owners":
            dep = Deployment.single_copy(owners, W)
            hosts = dep.hosts
        else:
            dep = Deployment.with_hosts(owners, hosts, max(slots, E // W))
        dest = _write_arm(dst, arm, dep, routes, homes, dest_mode)
        for f in ("window.npz", "window_counts_le.npy"):
            if (a / f).exists():
                shutil.copy(a / f, dst / f)
        np.save(dst / "trace_step.npy", np.ascontiguousarray(routes.transpose(1, 0, 2)[None]).astype(np.int16))
        np.save(dst / "source_rows.npy", source_rows)
        np.save(dst / "homes.npy", homes)
        np.save(dst / "home.npy", homes.astype(np.int16))
        np.save(dst / "owners_Default.npy", np.tile(np.arange(E) // (E // W), (L, 1)).astype(np.int64))
        lpt = pc / "owners_TOKEN_LPT.npy"
        if lpt.exists():
            shutil.copy(lpt, dst / "owners_TOKEN_LPT.npy")
        else:  # token balance rebuilt for this world size from the same served window
            np.save(dst / "owners_TOKEN_LPT.npy", lpt_owners(np.load(a / "window_counts_le.npy"), W))
        if replica_tlk:
            np.save(dst / "trace_tlk.npy", np.ascontiguousarray(routes.transpose(1, 0, 2)).astype(np.int16))
            np.save(dst / "primaries_le.npy", owners.astype(np.int64))
            np.save(dst / "mask_ler.npy", hosts.astype(bool))
            np.save(dst / "route_tlk.npy", np.ascontiguousarray(dest.transpose(1, 0, 2)).astype(np.int16))
            np.save(dst / "primaries_le_TOKEN_LPT.npy", np.load(dst / "owners_TOKEN_LPT.npy").astype(np.int64))
        meta = json.loads((a / "meta.json").read_text(encoding="utf-8"))
        meta.update({"anchor_id": dst.name, "platform": platform, "world_size": W, "dest_mode": dest_mode, "rehomed": rehomed, "retargeted_from": a.name, "deployments_from": str(pc), "replicas_per_layer": {arm: float((hosts.sum() - L * E) / L)}, "max_slots": slots})
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        for pf in pc.glob("predictions_*.json"):
            shutil.copy(pf, dst / pf.name)
        manifest.append({"anchor_id": dst.name, "replicas_per_layer": float((hosts.sum() - L * E) / L), "max_slots": slots, "rehomed": rehomed})
    result = {"world_size": int(world_size), "platform": platform, "anchors": manifest}
    (out / "MANIFEST.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


__all__ = [
    "Cell",
    "choose_anchor_steps",
    "destination_table",
    "export_anchors",
    "load_cell",
    "retarget_anchors",
    "save_cell_deployments",
    "served_window",
    "step_tokens",
]
