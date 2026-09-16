"""The online refresh loop with a fake engine, installer and search launcher (no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from moeving.runtime import Deployment, RefreshConfig
from moeving.runtime.controller import Controller
from moeving.vllm_ext.online import OnlineConfig, OnlineLoop, load_prompts, routes_from_outputs
from tests.unit.toy_platform import ToyPlatform


class _Completion:
    def __init__(self, routed, token_ids):
        self.routed_experts = routed
        self.token_ids = token_ids


class _Output:
    def __init__(self, request_id, finished, routed):
        self.request_id = request_id
        self.finished = finished
        self.outputs = [_Completion(routed, list(range(len(routed))))]


class FakeEngine:
    """Serves each request for `length` steps; a request finishes with its routed experts."""

    def __init__(self, L, E, K, bias_after: int, rng):
        self.L, self.E, self.K = L, E, K
        self.rng = rng
        self.bias_after = bias_after
        self.requests: dict[str, int] = {}
        self.lengths: dict[str, int] = {}
        self.step_count = 0
        self.rpc_calls: list[tuple] = []

    def add_request(self, rid, prompt, sp):
        self.requests[rid] = 0
        self.lengths[rid] = 6 + (hash(rid) % 5)

    def has_unfinished_requests(self):
        return bool(self.requests)

    def _routes(self, tokens):
        p = np.ones(self.E)
        if self.step_count > self.bias_after:
            p[: self.E // 4] *= 20.0
        p /= p.sum()
        return np.stack([np.stack([self.rng.choice(self.E, self.K, replace=False, p=p) for _ in range(self.L)]) for _ in range(tokens)])  # [T, L, K]

    def step(self):
        self.step_count += 1
        outputs = []
        for rid in list(self.requests):
            self.requests[rid] += 1
            if self.requests[rid] >= self.lengths[rid]:
                outputs.append(_Output(rid, True, self._routes(self.lengths[rid])))
                del self.requests[rid]
        return outputs

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        self.rpc_calls.append((method, kwargs))
        if method == "collect_expert_load":
            counts = np.full((self.L, self.E), 10, dtype=np.int64)
            if self.step_count > self.bias_after:
                counts[:, : self.E // 4] = 200
            return [{"rank": r, "counts": counts.tolist(), "steps_summed": kwargs["steps"]} for r in range(4)]
        raise AssertionError(method)


class FakeSearch:
    """Runs the controller search inline (in this process) but behaves like a subprocess."""

    def __init__(self, platform, model):
        self.platform, self.model = platform, model
        self.launched = 0

    def __call__(self, cfg, window, out, reasons, log):
        self.launched += 1
        controller = Controller.from_window(self.platform, self.model, window)
        candidate = controller.propose(reasons=reasons)
        candidate.save(out)

        class Done:
            def poll(self_inner):
                return 0

            def terminate(self_inner):
                pass

        return Done()


def _write_prompts(path: Path, n: int) -> Path:
    with path.open("w") as handle:
        for i in range(n):
            handle.write(json.dumps({"prompt_index": i, "rendered_prompt": f"prompt {i}"}) + "\n")
        handle.write("\n\"stray\"\n")
    return path


def _config(tmp_path: Path, **kw) -> OnlineConfig:
    refresh = RefreshConfig(tv_threshold=0.15, tv_window_steps=4, history_window_steps=4, history_stride_steps=1, search_seconds_per_layer=0.05, search_workers=1, control_workers=2, extra_slots_per_rank=0, migration_bw_bytes_per_ns=4.3)
    base = dict(model_dir="model", platform="toy", model="toy", prompts=str(_write_prompts(tmp_path / "p.jsonl", 24)), workdir=str(tmp_path / "run"), world_size=4, refresh=refresh, check_every_steps=2, max_new_tokens=8)
    base.update(kw)
    return OnlineConfig(**base)


def test_prompt_loader_skips_malformed_lines(tmp_path: Path):
    rows = load_prompts(_write_prompts(tmp_path / "p.jsonl", 3), limit=2)
    assert [r["request_id"] for r in rows] == ["0", "1"] and rows[0]["prompt"] == "prompt 0"
    assert routes_from_outputs([]) is None
    stacked = routes_from_outputs([np.zeros((3, 2, 4), dtype=np.int64), np.ones((2, 2, 4), dtype=np.int64)])
    assert stacked.shape == (2, 5, 4) and stacked[0, 3, 0] == 1


def test_online_loop_fires_installs_and_reports(tmp_path: Path):
    tp = ToyPlatform()
    spec = tp.model_spec("toy")
    L, E, K = spec.num_layers, spec.num_experts, spec.top_k
    rng = np.random.default_rng(0)
    engine = FakeEngine(L, E, K, bias_after=8, rng=rng)
    installs: list[Path] = []

    def installer(eng, map_path, *, world_size, timeout):
        assert eng is engine and world_size == 4
        p2l = np.load(map_path)
        assert p2l.shape == (L, E) and all(sorted(r.tolist()) == list(range(E)) for r in p2l)
        installs.append(map_path)
        return [{"rank": r} for r in range(4)]

    search = FakeSearch(tp, "toy")
    loop = OnlineLoop(_config(tmp_path), platform=tp, engine_factory=lambda cfg: engine, installer=installer, search_launcher=search, sampling_params_factory=lambda cfg: None)
    summary = loop.run()
    assert summary["finished"] == 24 and summary["engine_steps"] == engine.step_count
    assert search.launched >= 1 and summary["controller"]["searches"] == search.launched
    events = [e["event"] for e in loop.events]
    assert events[0] == "start" and events[-1] == "end" and "search_start" in events
    if installs:
        assert summary["controller"]["installs"] == len(installs) == len(summary["stalls"])
        assert "install_done" in events
        assert loop.controller.deployment.fingerprint == summary["controller"]["final_fingerprint"]
    assert (tmp_path / "run" / "summary.json").is_file() and (tmp_path / "run" / "events.jsonl").is_file()


def test_online_loop_dry_run_and_eplb_window_source(tmp_path: Path):
    tp = ToyPlatform()
    spec = tp.model_spec("toy")
    L, E, K = spec.num_layers, spec.num_experts, spec.top_k
    engine = FakeEngine(L, E, K, bias_after=6, rng=np.random.default_rng(1))
    search = FakeSearch(tp, "toy")

    def installer(*a, **k):
        raise AssertionError("dry run must not install")

    cfg = _config(tmp_path, install=False, load_source="eplb_window")
    loop = OnlineLoop(cfg, platform=tp, engine_factory=lambda c: engine, installer=installer, search_launcher=search, sampling_params_factory=lambda c: None)
    summary = loop.run()
    assert any(m == "collect_expert_load" for m, _ in engine.rpc_calls)
    assert summary["controller"]["installs"] == 0 and summary["stalls"] == []
    assert search.launched >= 1
    assert any(e["event"] == "install_skipped" for e in loop.events) or any(e["event"] == "candidate_rejected" for e in loop.events)


def test_online_config_requires_zero_replicas(tmp_path: Path):
    with pytest.raises(ValueError, match="zero-replica"):
        _config(tmp_path, refresh=RefreshConfig(extra_slots_per_rank=1))
    d = Deployment.block(2, 16, 4)
    assert d.physical_map().shape == (2, 16)
