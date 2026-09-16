"""Hardware anchors exported from replay cells and retargeted to another platform."""

from __future__ import annotations

import json

import numpy as np
import pytest

from moeving.runtime import Controller, Deployment, RefreshConfig
from moeving.runtime.anchors import (
    choose_anchor_steps,
    export_anchors,
    load_cell,
    retarget_anchors,
    save_cell_deployments,
    served_window,
    step_tokens,
)
from moeving.runtime.corpus import synthetic_corpus
from moeving.runtime.replay import RawDirectory, ReplayConfig, ReplayEngine
from moeving.runtime.serving_cache import CachedStepScorer
from tests.unit.toy_platform import ToyPlatform


def _cell(root, corpus, tp, deployment, caps):
    ctrl = Controller(tp, "toy", deployment, RefreshConfig(trigger="none"))
    scorer = CachedStepScorer(tp, "toy")
    raw = RawDirectory(root / "attempt_000" / "raw")
    result = ReplayEngine(corpus, scorer, [ctrl], config=ReplayConfig(max_queue=32, home_seat_caps=caps), raw_factory=raw).run()
    save_cell_deployments(root / "attempt_000" / "deployments", {deployment.fingerprint: deployment})
    (root / "COMPLETE.json").write_text(json.dumps({"task": {"batch": sum(caps)}, "summary": result.summary, "raw_directory": "attempt_000/raw"}) + "\n")
    return root


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    tp = ToyPlatform()
    spec = tp.model_spec("toy")
    L, E, K, W = spec.num_layers, spec.num_experts, spec.top_k, tp.world_size
    corpus = synthetic_corpus(64, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=21, mean_length=24)
    caps = [4] * W
    root = tmp_path_factory.mktemp("cells")
    hosts = Deployment.block(L, E, W).hosts.copy()
    hosts[:, 0, 1] = True  # one replica of expert 0 on rank 1 in every layer
    ours = Deployment.with_hosts(Deployment.block(L, E, W).owners, hosts, E // W + 1)
    lpt = Deployment.single_copy(np.tile(np.arange(E)[::-1] // (E // W), (L, 1)), W)
    ours_dir = _cell(root / "ours", corpus, tp, ours, caps)
    lpt_dir = _cell(root / "lpt", corpus, tp, lpt, caps)
    return tp, corpus, caps, ours_dir, lpt_dir, ours, lpt


def test_export_anchors_writes_the_bench_contract(cells, tmp_path):
    tp, corpus, caps, ours_dir, lpt_dir, ours, lpt = cells
    W = tp.world_size
    batch = sum(caps)
    cell = load_cell(ours_dir)
    assert cell.deployment_at(ours.fingerprint).fingerprint == ours.fingerprint
    steps = choose_anchor_steps(cell.steps, batch, 3, sat_frac=0.98, min_step=8)
    assert len(steps) == 3 and all(cell.steps[s]["live_count"] == batch for s in steps)
    scorer = CachedStepScorer(tp, "toy")
    out = tmp_path / "anchors"
    manifest = export_anchors({"OURS": ours_dir, "TOKEN_LPT": lpt_dir}, "OURS", corpus, scorer, out, batch=batch, world_size=W, steps=steps, window_steps=16, window_stride=4, platform="toy", prefix="toy")
    exported = [a for a in manifest["anchors"] if "anchor_id" in a]
    assert exported, manifest
    for a in exported:
        d = out / a["anchor_id"]
        trace = np.load(d / "trace_step.npy")
        homes = np.load(d / "homes.npy")
        assert trace.shape == (1, batch, corpus.n_layers, corpus.top_k) and trace.dtype == np.int16
        assert np.array_equal(homes, np.repeat(np.arange(W), batch // W))
        routes = trace[0].transpose(1, 0, 2).astype(np.int64)
        for arm, dep in (("OURS", ours), ("TOKEN_LPT", lpt)):
            assert np.array_equal(np.load(d / f"owners_{arm}.npy"), dep.owners)
            dest = np.load(d / f"dest_{arm}.npy").astype(np.int64)
            assert dep.hosts[np.arange(corpus.n_layers)[:, None, None], routes, dest].all()
        assert (np.load(d / "dest_TOKEN_LPT.npy") == lpt.owners[np.arange(corpus.n_layers)[:, None, None], routes]).all()
        with np.load(d / "window.npz") as z:
            assert z["routes"].shape[0] == corpus.n_layers and z["steps"].max() < a["step"] and (a["step"] - z["steps"]) .min() >= 4
            assert np.array_equal(z["homes"], z["source_rows"] % W)
        meta = json.loads((d / "meta.json").read_text())
        pred = json.loads((d / "predictions.json").read_text())
        assert meta["X"] == batch and set(pred) == {"Default", "OURS", "TOKEN_LPT"} and pred["OURS"] > 0
        assert pred["OURS"] == pytest.approx(scorer(routes, homes, ours) / 1e6)
        assert np.load(d / "owners_TOKEN_LPT_window.npy").shape == (corpus.n_layers, corpus.num_experts)
    assert (out / "MANIFEST.json").exists()


def test_retarget_anchors_rebuilds_destinations_for_the_target_world(cells, tmp_path):
    tp, corpus, caps, ours_dir, lpt_dir, ours, lpt = cells
    W = tp.world_size
    batch = sum(caps)
    cell = load_cell(ours_dir)
    steps = choose_anchor_steps(cell.steps, batch, 2, min_step=8)
    src = tmp_path / "src"
    export_anchors({"OURS": ours_dir}, "OURS", corpus, CachedStepScorer(tp, "toy"), src, batch=batch, world_size=W, steps=steps, window_steps=16, window_stride=4, platform="toy", prefix="toy")
    deployments = tmp_path / "searched"
    for a in src.iterdir():
        if a.is_dir():
            (deployments / a.name).mkdir(parents=True)
            np.save(deployments / a.name / "owners_OURS.npy", ours.owners)
            np.save(deployments / a.name / "hosts_OURS.npy", ours.hosts)
            (deployments / a.name / "predictions_pcie.json").write_text("{}")
    out = tmp_path / "retargeted"
    manifest = retarget_anchors(src, deployments, out, world_size=W, platform="toy2", prefix="toy2", dest_mode="dynamic", replica_tlk=True)
    done = [a for a in manifest["anchors"] if "skipped" not in a]
    assert len(done) == len(steps)
    for a in done:
        d = out / a["anchor_id"]
        assert d.name.startswith("toy2_")
        routes = np.load(d / "trace_step.npy")[0].transpose(1, 0, 2).astype(np.int64)
        dest = np.load(d / "dest_OURS.npy").astype(np.int64)
        assert ours.hosts[np.arange(corpus.n_layers)[:, None, None], routes, dest].all()
        assert np.load(d / "route_tlk.npy").shape == (batch, corpus.n_layers, corpus.top_k)
        assert (d / "owners_TOKEN_LPT.npy").exists() and (d / "predictions_pcie.json").exists()
        assert json.loads((d / "meta.json").read_text())["platform"] == "toy2"
    with pytest.raises(ValueError, match="world size"):
        retarget_anchors(src, deployments, tmp_path / "bad", world_size=W * 2, platform="x", prefix="x")


def test_step_tokens_tops_up_short_steps_from_following_steps(cells):
    tp, corpus, caps, ours_dir, *_ = cells
    W = tp.world_size
    cell = load_cell(ours_dir)
    full = choose_anchor_steps(cell.steps, sum(caps), 1, min_step=8)[0]
    short = dict(cell.steps[full])
    keep = [i for i, h in enumerate(short["homes"]) if not (h == 0 and i == short["homes"].index(0))]
    short = {k: ([v[i] for i in keep] if k in ("request_ids", "positions", "homes") else v) for k, v in short.items()}
    short["live_count"] = len(keep)
    steps = dict(cell.steps)
    steps[full] = short
    routes, homes, src_rows, info = step_tokens(corpus, steps, full, sum(caps), W)
    assert routes.shape[1] == sum(caps) and info["topped_up_tokens"] == 1 and np.array_equal(homes, np.repeat(np.arange(W), sum(caps) // W))
    assert served_window(corpus, cell.steps, 0, window_steps=16, stride=4) is None
    with pytest.raises(ValueError, match="could not fill"):
        step_tokens(corpus, {full: short}, full, sum(caps), W)
