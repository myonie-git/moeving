"""The refresh controller beside a live vLLM engine (online loop).

``OnlineLoop`` serves a request stream through ``LLMEngine`` with continuous
batching, observes the routed experts of every finished request, and every
``check_every_steps`` engine steps hands the served tokens to the
:class:`moeving.runtime.Controller`.  When the controller fires, the search
runs in a detached process (``moeving.runtime.search_job``) while the engine
keeps serving; the accepted candidate is installed at the next step boundary
through the static-map worker extension (prepare -> consensus -> commit), the
stall is measured, and the controller commits.  Nothing inside vLLM changes.

Observation: a request's routed experts become visible when it finishes, so
the controller's window is attributed at completion time (the offline replay
attributes per step).  With ``load_source="eplb_window"`` the trigger instead
reads vLLM's own per-step expert-load window through the worker extension.
Installs are zero-replica (vLLM holds one copy per expert); the controller is
configured with ``extra_slots_per_rank=0``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from moeving.runtime.controller import Candidate, Controller, RefreshConfig, block_homes
from moeving.runtime.deployment import Deployment


@dataclass
class OnlineConfig:
    model_dir: str
    platform: str  # packaged platform name or platform JSON path
    model: str  # evaluator model id or profile path
    prompts: str  # JSONL with "rendered_prompt" (or "prompt") per line
    workdir: str
    world_size: int = 8
    refresh: RefreshConfig = field(default_factory=lambda: RefreshConfig(extra_slots_per_rank=0))
    limit: int | None = None
    max_new_tokens: int = 128
    temperature: float = 0.0
    seed: int = 0
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.85
    max_num_seqs: int = 64
    all2all_backend: str = "allgather_reducescatter"
    check_every_steps: int = 16
    load_source: str = "routed_experts"  # routed_experts | eplb_window
    install: bool = True
    rpc_timeout_seconds: float = 300.0
    python: str = sys.executable
    search_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.refresh.extra_slots_per_rank != 0:
            raise ValueError("online installs are zero-replica: RefreshConfig.extra_slots_per_rank must be 0")
        if self.check_every_steps < 1:
            raise ValueError("check_every_steps must be >= 1")
        if self.load_source not in ("routed_experts", "eplb_window"):
            raise ValueError("load_source must be routed_experts or eplb_window")

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["refresh"] = self.refresh.as_dict()
        return d


def load_prompts(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            text = row.get("rendered_prompt", row.get("prompt"))
            if not isinstance(text, str) or not text.strip():
                continue
            rows.append({"request_id": str(row.get("prompt_index", index)), "prompt": text, "meta": {k: v for k, v in row.items() if k not in ("rendered_prompt", "prompt")}})
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"no prompts in {path}")
    return rows


def routes_from_outputs(routed: Iterable[np.ndarray]) -> np.ndarray | None:
    """Stack finished requests' ``[T, L, K]`` routed experts into one ``[L, T_total, K]`` step."""

    arrays = [np.asarray(a, dtype=np.int64) for a in routed if a is not None and np.asarray(a).size]
    if not arrays:
        return None
    stacked = np.concatenate(arrays, axis=0)  # [T, L, K]
    return np.ascontiguousarray(stacked.transpose(1, 0, 2))


class SearchJob:
    """A detached ``moeving.runtime.search_job`` process and its result file."""

    def __init__(self, process: subprocess.Popen, out: Path, trigger_id: int, started: float, reasons: Sequence[str]):
        self.process = process
        self.out = out
        self.trigger_id = trigger_id
        self.started = started
        self.reasons = list(reasons)

    def poll(self) -> Candidate | None:
        code = self.process.poll()
        if code is None:
            return None
        if code != 0 or not self.out.is_file():
            raise RuntimeError(f"search job for trigger {self.trigger_id} failed with exit code {code}")
        return Candidate.load(self.out)


def default_engine_factory(cfg: OnlineConfig):
    from vllm import EngineArgs, LLMEngine

    from moeving.vllm_ext.engine import EPLB_STATIC_CONFIG, require_vllm_version
    from moeving.vllm_ext.static_map_worker import WORKER_EXTENSION_FQCN

    require_vllm_version()
    return LLMEngine.from_engine_args(
        EngineArgs(
            model=cfg.model_dir,
            tokenizer=cfg.model_dir,
            trust_remote_code=True,
            tensor_parallel_size=int(cfg.world_size),
            dtype="bfloat16",
            seed=cfg.seed,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enforce_eager=True,
            enable_expert_parallel=True,
            enable_return_routed_experts=True,
            enable_eplb=True,
            eplb_config=dict(EPLB_STATIC_CONFIG),
            all2all_backend=cfg.all2all_backend,
            worker_extension_cls=WORKER_EXTENSION_FQCN,
            max_model_len=cfg.max_model_len,
            max_num_seqs=cfg.max_num_seqs,
        )
    )


def default_installer(engine, map_path: Path, *, world_size: int, timeout: float) -> list[dict]:
    from moeving.vllm_ext.mapping_controller import install_static_map

    return install_static_map(engine, map_path, freeze=True, require_changed=True, expected_world_size=world_size, rpc_timeout_seconds=timeout)


def default_search_launcher(cfg: OnlineConfig, window: Path, out: Path, reasons: Sequence[str], log: Path) -> subprocess.Popen:
    argv = [cfg.python, "-m", "moeving.runtime.search_job", "--platform", cfg.platform, "--model", cfg.model, "--window", str(window), "--out", str(out)]
    for reason in reasons:
        argv += ["--reason", reason]
    env = dict(os.environ)
    env.update(cfg.search_env)
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    handle = log.open("a", encoding="utf-8")
    # its own session, so abandoning the search kills the optimizer's worker pool with it
    return subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, env=env, start_new_session=True)


class OnlineLoop:
    def __init__(
        self,
        cfg: OnlineConfig,
        *,
        platform=None,
        engine_factory: Callable[[OnlineConfig], Any] = default_engine_factory,
        installer: Callable[..., list[dict]] = default_installer,
        search_launcher: Callable[..., subprocess.Popen] = default_search_launcher,
        sampling_params_factory: Callable[[OnlineConfig], Any] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.cfg = cfg
        self.workdir = Path(cfg.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        if platform is None:
            from moeving.evaluator import Platform

            platform = Platform.load(cfg.platform)
        self.platform = platform
        self.spec = platform.model_spec(cfg.model)
        self.engine_factory = engine_factory
        self.installer = installer
        self.search_launcher = search_launcher
        self.sampling_params_factory = sampling_params_factory
        self.clock = clock
        self.events: list[dict[str, Any]] = []
        self.step_ns: list[float] = []
        self.stalls: list[dict[str, Any]] = []
        self.search: SearchJob | None = None
        self.pending_routes: list[np.ndarray] = []
        self.finished = 0
        self.requests_skipped = 0
        self.generated_tokens = 0
        self.steps = 0

    # -- helpers ---------------------------------------------------------------
    def _log(self, event: str, **payload: Any) -> None:
        record = {"event": event, "t": self.clock(), "step": self.steps, **payload}
        self.events.append(record)
        with (self.workdir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=float) + "\n")

    def _sampling_params(self):
        if self.sampling_params_factory is not None:
            return self.sampling_params_factory(self.cfg)
        from vllm import SamplingParams

        cfg = self.cfg
        return SamplingParams(n=1, temperature=cfg.temperature, top_p=1.0 if cfg.temperature == 0 else 0.95, max_tokens=cfg.max_new_tokens, seed=cfg.seed)

    def _observe(self, controller: Controller, engine) -> None:
        if self.cfg.load_source == "eplb_window":
            reports = engine.collective_rpc("collect_expert_load", timeout=self.cfg.rpc_timeout_seconds, kwargs={"steps": self.cfg.check_every_steps})
            counts = np.asarray(reports[0]["counts"], dtype=np.int64)
            controller.observe_counts(counts)
        routes = routes_from_outputs(self.pending_routes)
        self.pending_routes = []
        if routes is None:
            return
        if self.cfg.load_source == "eplb_window":
            # the routes feed the search history only; the counts window came from vLLM
            record = {"routes_lxk": routes, "home_x": block_homes(routes.shape[1], controller.W), "counts": controller.step_counts_of(routes) if hasattr(controller, "step_counts_of") else None, "end_ns": self.clock() * 1e9, "step": controller.steps}
            from moeving.runtime.controller import step_counts

            record["counts"] = step_counts(routes, controller.E)
            controller.latest = record
            controller.history.append(record)
        else:
            controller.observe(routes, end_ns=self.clock() * 1e9)

    def _install(self, controller: Controller, engine, candidate: Candidate) -> None:
        if not candidate.accepted:
            controller.commit(candidate)
            self._log("candidate_rejected", trigger_id=candidate.trigger_id, gain_pct=candidate.gain_pct)
            return
        map_path = self.workdir / "maps" / f"trigger_{candidate.trigger_id:04d}.npy"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(map_path, candidate.deployment.physical_map())
        if not self.cfg.install:
            # dry run: the engine keeps its placement, so the controller keeps the incumbent too
            controller.commit(replace(candidate, deployment=controller.deployment, accepted=False))
            self._log("install_skipped", trigger_id=candidate.trigger_id, map=str(map_path), gain_pct=candidate.gain_pct)
            return
        t0 = self.clock()
        reports = self.installer(engine, map_path, world_size=self.cfg.world_size, timeout=self.cfg.rpc_timeout_seconds)
        stall = self.clock() - t0
        controller.commit(candidate)
        self.stalls.append({"trigger_id": candidate.trigger_id, "seconds": stall, "bytes": candidate.migrated_bytes, "layers": len(candidate.layers_switched)})
        self._log("install_done", trigger_id=candidate.trigger_id, seconds=stall, migrated_bytes=candidate.migrated_bytes, layers_switched=list(candidate.layers_switched), gain_pct=candidate.gain_pct, ranks=len(reports), map=str(map_path), version=controller.version)

    def _maybe_fire(self, controller: Controller) -> None:
        reasons = controller.should_fire()
        if not reasons or self.search is not None:
            return
        trigger_id = controller.trigger_id + 1
        window = self.workdir / "windows" / f"trigger_{trigger_id:04d}.npz"
        out = self.workdir / "candidates" / f"trigger_{trigger_id:04d}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        controller.export_window(window)
        process = self.search_launcher(self.cfg, window, out, reasons, self.workdir / "search.log")
        controller.trigger_id = trigger_id
        controller.searches += 1
        self.search = SearchJob(process, out, trigger_id, self.clock(), reasons)
        self._log("search_start", trigger_id=trigger_id, reasons=reasons, distance=controller.distance(), history_steps=len(controller.history))

    # -- main loop ----------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        (self.workdir / "config.json").write_text(json.dumps(cfg.as_dict(), indent=1, default=str) + "\n", encoding="utf-8")
        prompts = load_prompts(cfg.prompts, cfg.limit)
        engine = self.engine_factory(cfg)
        L, E, W = self.spec.num_layers, self.spec.num_experts, cfg.world_size
        controller = Controller(self.platform, cfg.model, Deployment.block(L, E, W), cfg.refresh)
        self.controller = controller
        sp = self._sampling_params()
        submitted = 0
        for row in prompts:
            try:
                engine.add_request(row["request_id"], row["prompt"], sp)
            except Exception as exc:  # noqa: BLE001 - a prompt over the context length must not end the run
                self.requests_skipped += 1
                self._log("request_skipped", request_id=row["request_id"], error=type(exc).__name__, detail=str(exc)[:200])
                continue
            submitted += 1
        self._log("start", requests=submitted, skipped=self.requests_skipped, world_size=W, layers=L, experts=E)
        t_start = self.clock()
        try:
            summary = self._serve(engine, controller, submitted, t_start)
        finally:
            _shutdown_engine(engine)
        return summary

    def _serve(self, engine: Any, controller: Controller, submitted: int, t_start: float) -> dict[str, Any]:
        cfg = self.cfg
        while engine.has_unfinished_requests():
            t0 = self.clock()
            outputs = engine.step()
            self.step_ns.append((self.clock() - t0) * 1e9)
            self.steps += 1
            for output in outputs:
                if not getattr(output, "finished", False):
                    continue
                completion = output.outputs[0]
                routed = getattr(completion, "routed_experts", None)
                self.finished += 1
                self.generated_tokens += len(getattr(completion, "token_ids", []) or [])
                if routed is not None:
                    self.pending_routes.append(np.asarray(routed, dtype=np.int64))
            if self.search is not None:
                candidate = self.search.poll()
                if candidate is not None:
                    self._log("search_done", trigger_id=self.search.trigger_id, seconds=self.clock() - self.search.started, accepted=candidate.accepted, gain_pct=candidate.gain_pct, layers=len(candidate.layers_switched))
                    self.search = None
                    self._install(controller, engine, candidate)
            if self.steps % cfg.check_every_steps == 0:
                self._observe(controller, engine)
                self._maybe_fire(controller)
        if self.search is not None:
            _stop_process(self.search.process)
            self._log("search_abandoned", trigger_id=self.search.trigger_id)
        elapsed = self.clock() - t_start
        summary = {
            "requests": submitted,
            "requests_skipped": self.requests_skipped,
            "finished": self.finished,
            "generated_tokens": self.generated_tokens,
            "engine_steps": self.steps,
            "elapsed_seconds": elapsed,
            "tokens_per_second": self.generated_tokens / elapsed if elapsed > 0 else 0.0,
            "step_ms_median": float(np.median(self.step_ns) / 1e6) if self.step_ns else 0.0,
            "step_ms_p90": float(np.percentile(self.step_ns, 90) / 1e6) if self.step_ns else 0.0,
            "controller": {"steps_observed": controller.steps, "searches": controller.searches, "installs": controller.version, "final_fingerprint": controller.deployment.fingerprint},
            "stalls": self.stalls,
            "stall_seconds_total": float(sum(s["seconds"] for s in self.stalls)),
            "load_source": cfg.load_source,
            "scope": "functional online loop; step times include engine overhead and are not calibration-grade",
        }
        (self.workdir / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
        np.save(self.workdir / "step_ns.npy", np.asarray(self.step_ns))
        self._log("end", **{k: v for k, v in summary.items() if k not in ("stalls",)})
        return summary


def _stop_process(process: Any) -> None:
    """Stop a detached search (its whole process group when it has one)."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (AttributeError, ProcessLookupError, PermissionError, OSError):
        try:
            process.terminate()
        except Exception:  # noqa: BLE001 - best effort
            return
    try:
        process.wait(timeout=10)
    except Exception:  # noqa: BLE001 - best effort
        pass


def _shutdown_engine(engine: Any) -> None:
    """Stop the engine-core process so the loop exits even after an error."""
    core = getattr(engine, "engine_core", None)
    shutdown = getattr(core, "shutdown", None) or getattr(engine, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:  # noqa: BLE001 - best effort at exit
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m moeving.vllm_ext.online", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--platform", required=True, help="packaged platform name or platform JSON")
    p.add_argument("--model", required=True, help="evaluator model id (e.g. qwen30b) or profile JSON")
    p.add_argument("--prompts", required=True, help="JSONL with rendered_prompt/prompt per line")
    p.add_argument("--workdir", required=True)
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--all2all-backend", default="allgather_reducescatter")
    p.add_argument("--check-every-steps", type=int, default=16)
    p.add_argument("--load-source", choices=("routed_experts", "eplb_window"), default="routed_experts")
    p.add_argument("--no-install", action="store_true", help="search and log, never install (baseline / dry run)")
    p.add_argument("--policy", choices=("ours", "lpt", "static"), default="ours")
    p.add_argument("--theta", type=float, default=0.16)
    p.add_argument("--tv-window-steps", type=int, default=16)
    p.add_argument("--history-window-steps", type=int, default=8)
    p.add_argument("--history-stride-steps", type=int, default=2)
    p.add_argument("--max-training-tokens", type=int, default=4096)
    p.add_argument("--search-spl", type=float, default=1.0, help="search seconds per layer")
    p.add_argument("--search-workers", type=int, default=16)
    p.add_argument("--control-workers", type=int, default=16)
    p.add_argument("--kappa-pct", type=float, default=0.0)
    p.add_argument("--no-layer-atomic", action="store_true")
    p.add_argument("--migration-bw", type=float, default=4.3, help="bytes/ns used in the install ledger")
    p.add_argument("--rpc-timeout-seconds", type=float, default=300.0)
    return p


def config_from_args(args: argparse.Namespace) -> OnlineConfig:
    refresh = RefreshConfig(
        trigger="none" if args.policy == "static" else "tv",
        tv_threshold=args.theta,
        tv_window_steps=args.tv_window_steps,
        history_window_steps=args.history_window_steps,
        history_stride_steps=args.history_stride_steps,
        max_training_tokens=args.max_training_tokens,
        search_mode="lpt" if args.policy == "lpt" else "warm",
        search_seconds_per_layer=args.search_spl,
        search_workers=args.search_workers,
        control_workers=args.control_workers,
        extra_slots_per_rank=0,
        kappa_pct=args.kappa_pct,
        layer_atomic=not args.no_layer_atomic,
        migration_bw_bytes_per_ns=args.migration_bw,
        seed=args.seed,
    )
    return OnlineConfig(
        model_dir=args.model_dir,
        platform=args.platform,
        model=args.model,
        prompts=args.prompts,
        workdir=args.workdir,
        world_size=args.world_size,
        refresh=refresh,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        all2all_backend=args.all2all_backend,
        check_every_steps=args.check_every_steps,
        load_source=args.load_source,
        install=not args.no_install,
        rpc_timeout_seconds=args.rpc_timeout_seconds,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = OnlineLoop(config_from_args(args)).run()
    print(json.dumps({k: v for k, v in summary.items() if k != "stalls"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
