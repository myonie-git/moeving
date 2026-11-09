"""One-command compute calibration of a GPU: measure, gate, fit, export, validate.

The campaign runs the GPU benches as subprocesses of the interpreter that has
vLLM 0.18 (``--python``), keeps every stage's state in ``<out>/campaign.json``
(so an interrupted campaign resumes), applies the acceptance gates of
:mod:`moeving.calib.compute.gates` after each stage, and only writes the
evaluator-ready ``<out>/<card>.json`` when every gate passed.  A failed gate
stops the campaign with a report; thresholds are never relaxed automatically.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from moeving.calib.compute.export import build_card_profile, write_profile
from moeving.calib.compute.fit_wave import FIT_RATIOS, CardFit, fit_card, load_rows, wave_fit_blob
from moeving.calib.compute.gates import (
    GateResult,
    GateThresholds,
    log_gate,
    preflight,
    recheck_gate,
    scope_decision,
    slow_phase_gate,
    unstable_gate,
)
from moeving.calib.compute.pool import load_jsonl, write_manifest
from moeving.calib.compute.settle import soak_seconds_for
from moeving.calib.compute.shapes import DEFAULT_SHAPES, Shape, shape_table, write_shapes
from moeving.calib.compute.validate_dense import validate_card
from moeving.calib.occupancy import CardWatch, drop_rows_since
from moeving.calib.provenance import collect as collect_provenance
from moeving.calib.provenance import smi_selector, utc_now

BENCH_MODULE = "moeving.calib.compute.gpu.bench_fused018"
SETTLE_MODULE = "moeving.calib.compute.settle"
MAIN_SHAPES: tuple[str, ...] = ("qwen235b", "qwen30b", "dsv4flash", "dsv4pro", "ds671b")
TK6_SHAPES: tuple[str, ...] = ("dsv4flash_tk6", "dsv4pro_tk6")
EXPERIMENTS: tuple[str, ...] = ("main", "ratio", "k64", "tk6", "tk6ratio", "tk6k64", "dense", "recheck")
STAGES: tuple[str, ...] = ("preflight", "settle", *EXPERIMENTS, "manifest", "fit", "export", "validate", "report")
# data-tag file family of each experiment (pool conventions)
PREFIX_SUFFIX = {"main": "", "ratio": "_ratio", "k64": "_k64", "tk6": "_tk6", "tk6ratio": "_tk6ratio", "tk6k64": "_tk6k64", "dense": "_dense", "recheck": "_recheck"}
BENCH_EXPERIMENT = {"main": "main", "ratio": "ratio", "k64": "k64", "tk6": "main", "tk6ratio": "ratio", "tk6k64": "k64", "dense": "dense", "recheck": "main"}

Runner = Callable[[Sequence[str], Path, dict[str, str]], int]


class CampaignError(RuntimeError):
    """A stage or gate failed; the campaign stopped and reported."""


def slugify_card(device_name: str) -> str:
    """``NVIDIA GeForce RTX 3090`` -> ``rtx3090``; ``NVIDIA A100-SXM4-80GB`` -> ``a100-sxm4-80gb``."""

    name = device_name.lower().replace("nvidia", "").replace("geforce", "").strip()
    name = re.sub(r"[^a-z0-9]+", "-", name).strip("-")
    return name.replace("rtx-", "rtx") or "gpu"


@dataclass
class CampaignConfig:
    out: Path
    card: str | None = None
    tag: str | None = None
    shapes: tuple[Shape, ...] = DEFAULT_SHAPES
    main_shapes: tuple[str, ...] = MAIN_SHAPES
    tk6_shapes: tuple[str, ...] = TK6_SHAPES
    dense_shape: str = "qwen235b"
    dense_ks: tuple[int, ...] = (8, 32)
    experiments: tuple[str, ...] = EXPERIMENTS
    max_a: int = 131072
    soak_seconds: float | None = None
    settle_seconds: float = 300.0
    heat_every: int = 4
    heat_iters: int = 4
    host_lead: str = "off"  # off | auto | microseconds (bench --host-lead): a fast card under a slow or busy host
    device: int = 0
    python: str = sys.executable
    allow_shared_gpu: bool = False
    watch_interval: float = 5.0  # seconds between looks at who is on the card; 0 turns the watch off
    thresholds: GateThresholds = field(default_factory=GateThresholds)
    stack_note: str | None = None
    venue: str | None = None

    def __post_init__(self) -> None:
        self.out = Path(self.out)
        unknown = [e for e in self.experiments if e not in EXPERIMENTS]
        if unknown:
            raise ValueError(f"unknown experiments {unknown}; choose from {EXPERIMENTS}")
        table = shape_table(self.shapes)
        for name in (*self.main_shapes, *self.tk6_shapes, self.dense_shape):
            if name not in table:
                raise ValueError(f"shape {name!r} is not in the registry")

    @property
    def results(self) -> Path:
        return self.out / "results"

    @property
    def logs(self) -> Path:
        return self.out / "logs"

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k not in ("thresholds", "shapes")}
        # the state file travels with the results: names, not this machine's directories
        d["out"] = self.out.name
        d["python"] = Path(self.python).name
        d["shapes"] = {s.name: s.as_dict() for s in self.shapes}
        d["thresholds"] = self.thresholds.as_dict()
        return d


def gpu_program_env(base: Mapping[str, str] | None = None, *, visible: str | None = None) -> dict[str, str]:
    """Environment of a GPU program started by the calibration commands.

    * ``visible`` (when given) becomes ``CUDA_VISIBLE_DEVICES``, so the program
      addresses the selected card(s) from device 0;
    * ``CUDA_DEVICE_ORDER`` defaults to ``PCI_BUS_ID``: a numeric index then
      names the card ``nvidia-smi`` lists under that index (CUDA's own default
      order is "fastest first");
    * a source checkout of this package is put on ``PYTHONPATH``, so ``--python``
      may be an interpreter the package is not installed in (the serving
      image's).  An installed package is left alone: its directory holds other
      distributions that must not leak into another interpreter.
    """

    env = dict(os.environ if base is None else base)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    root = Path(__file__).resolve().parents[3]
    if root.name not in ("site-packages", "dist-packages"):
        paths = [entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry]
        if str(root) not in paths:
            env["PYTHONPATH"] = os.pathsep.join([str(root), *paths])
    return env


def require_fit_dependencies() -> None:
    """Fail before any measurement when this interpreter cannot run the wave fit.

    The fit is the first stage that needs scipy, an hour into a campaign; the
    measurements would survive, but the run would stop there.
    """

    from importlib.util import find_spec

    if find_spec("scipy") is None:
        raise CampaignError('the wave fit needs scipy in the interpreter running this command: pip install "moeving[calib]"')


class SubprocessRunner:
    """Default runner: run ``argv`` with stdout+stderr appended to ``log_path``.

    ``terminate()`` stops the program that is running; the card watch calls it
    from its own thread when another job lands on the measured card.
    """

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None

    def __call__(self, argv: Sequence[str], log_path: Path, env: dict[str, str]) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n# {utc_now()} $ {shlex.join(str(a) for a in argv)}\n")
            handle.flush()
            process = subprocess.Popen([str(a) for a in argv], stdout=handle, stderr=subprocess.STDOUT, env=env)
            self._process = process
            try:
                return process.wait()
            except BaseException:  # interrupted: the GPU program must not outlive its controller
                process.kill()
                process.wait()
                raise
            finally:
                self._process = None

    def terminate(self, grace: float = 20.0) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            process.kill()


subprocess_runner = SubprocessRunner()


class Campaign:
    """Stage machine over one output directory (see module docstring)."""

    def __init__(
        self,
        config: CampaignConfig,
        *,
        runner: Runner = subprocess_runner,
        preflight_fn: Callable[[], GateResult] | None = None,
        env: dict[str, str] | None = None,
        watch: CardWatch | None = None,
    ) -> None:
        self.cfg = config
        self.runner = runner
        self.preflight_fn = preflight_fn or (lambda: preflight(config.device, allow_shared=config.allow_shared_gpu))
        self.env = dict(env) if env is not None else None
        try:
            # the one physical card this campaign measures, as nvidia-smi and CUDA_VISIBLE_DEVICES name it
            self.gpu_selector = smi_selector(config.device, self.env)
        except ValueError as exc:
            raise CampaignError(str(exc)) from exc
        # The live checks come as a pair: a campaign given its own preflight (a replay, a test)
        # is not looking at this machine's card, and gets no live watch either unless one is passed.
        if watch is None and preflight_fn is None and config.watch_interval > 0:
            watch = CardWatch([self.gpu_selector], log=config.out / "occupancy.jsonl", interval=config.watch_interval)
        self.watch = watch
        self.state_path = self.cfg.out / "campaign.json"
        self.state: dict[str, Any] = self._load_state()
        self.fit: CardFit | None = None
        self.profile: dict[str, Any] | None = None

    # -- state ----------------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"config": self.cfg.as_dict(), "stages": {s: {"status": "pending"} for s in STAGES}, "gates": [], "created_utc": utc_now()}

    def _save(self) -> None:
        self.cfg.out.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=1, default=str) + "\n", encoding="utf-8")

    def _stage(self, name: str) -> dict[str, Any]:
        return self.state["stages"].setdefault(name, {"status": "pending"})

    def _done(self, name: str) -> bool:
        return self._stage(name).get("status") == "done"

    def measured(self) -> bool:
        """Every GPU stage is finished; what remains (pool, fit, export, validation) needs no card."""

        return all(self._stage(s).get("status") in ("done", "skipped") for s in ("preflight", "settle", *EXPERIMENTS))

    def _finish(self, name: str, status: str, **notes: Any) -> None:
        stage = self._stage(name)
        stage.update({"status": status, "finished_utc": utc_now(), **({"notes": notes} if notes else {})})
        self._save()

    def _gate(self, result: GateResult) -> GateResult:
        self.state["gates"].append({**result.as_dict(), "utc": utc_now()})
        self._save()
        if not result.passed:
            raise CampaignError(f"gate {result.name!r} failed: {json.dumps(result.detail, default=str)}")
        return result

    # -- identity ---------------------------------------------------------
    @property
    def tag(self) -> str:
        return self.cfg.tag or self.card

    @property
    def card(self) -> str:
        if self.cfg.card:
            return self.cfg.card
        stage = self._stage("preflight")
        name = stage.get("notes", {}).get("identity", {}).get("name") or stage.get("notes", {}).get("device_name")
        if not name:
            raise CampaignError("card id unknown before preflight; pass --card")
        return slugify_card(name)

    def prefix(self, experiment: str) -> Path:
        return self.cfg.results / f"{self.tag}fused018{PREFIX_SUFFIX[experiment]}"

    def custom_shape_specs(self) -> list[str]:
        table = shape_table(DEFAULT_SHAPES)
        out = []
        for shape in self.cfg.shapes:
            if shape.name not in table or table[shape.name] != shape:
                out.append(f"{shape.name}:{shape.hidden}:{shape.inter}:{shape.experts}:{shape.topk}")
        return out

    # -- stages -------------------------------------------------------------
    def run(self) -> Path | None:
        """Run every pending stage; returns the profile path when all gates passed."""

        if not self._done("fit"):
            require_fit_dependencies()
        self.cfg.out.mkdir(parents=True, exist_ok=True)
        self.cfg.results.mkdir(exist_ok=True)
        self.cfg.logs.mkdir(exist_ok=True)
        if self.state.get("status") != "done":
            self.state["status"] = "running"  # a resumed campaign is no longer the failed one
        self._save()
        try:
            for stage in STAGES:
                if self._done(stage):
                    continue
                if stage in EXPERIMENTS and stage not in self.cfg.experiments:
                    self._finish(stage, "skipped")
                    continue
                self._stage(stage)["started_utc"] = utc_now()
                self._save()
                getattr(self, f"stage_{stage}")()
        except CampaignError as exc:
            current = next((s for s in STAGES if self._stage(s).get("status") not in ("done", "skipped")), "?")
            self._finish(current, "failed", error=str(exc))
            self.state["status"] = "failed"
            self._save()
            self.stage_report(failed=str(exc))
            raise
        self.state["status"] = "done"
        self._save()
        return self.cfg.out / f"{self.card}.json"

    def stage_preflight(self) -> None:
        result = self.preflight_fn()
        self._finish("preflight", "done" if result.passed else "failed", **result.detail)
        self._gate(result)
        # persist the card id once known
        self.state["card"] = self.card
        self.state["tag"] = self.tag
        write_shapes(self.cfg.out / "shapes.json", self.cfg.shapes)
        self.state["provenance"] = collect_provenance(device=self.cfg.device, python=self.cfg.python, scripts=self._bench_scripts())
        self._save()

    def _bench_scripts(self) -> list[Path]:
        # locate the GPU program without importing it (it needs torch; the controller side does not)
        from importlib.util import find_spec

        spec = find_spec(BENCH_MODULE)
        if spec is None or not spec.origin:
            raise CampaignError(f"bench module {BENCH_MODULE} not found")
        return [Path(spec.origin)]

    def stage_settle(self) -> None:
        if self.cfg.soak_seconds is not None:
            self._finish("settle", "done", soak_seconds=float(self.cfg.soak_seconds), source="configured")
            return
        out = self.cfg.out / "settle.json"
        # device 0: CUDA_VISIBLE_DEVICES pins the physical card (see _env)
        argv = [self.cfg.python, "-m", SETTLE_MODULE, "--seconds", str(self.cfg.settle_seconds), "--device", "0", "--out", str(out)]
        code = self._launch("settle", argv, self.cfg.logs / "settle.log")
        if self._sighting("settle"):
            out.unlink(missing_ok=True)
            raise CampaignError(self._interrupted("settle"))
        if code != 0 or not out.is_file():
            raise CampaignError(f"settle probe failed (exit {code})")
        probe = json.loads(out.read_text(encoding="utf-8"))
        soak = soak_seconds_for(float(probe["settle_s"]))
        self._finish("settle", "done", soak_seconds=soak, settle_s=probe["settle_s"], steady_mhz=probe.get("steady_mhz"), source="probe")

    def soak(self) -> float:
        return float(self._stage("settle").get("notes", {}).get("soak_seconds", self.cfg.soak_seconds or 0.0))

    def _env(self) -> dict[str, str]:
        """Environment of the GPU programs: the calibrated card is their only visible device.

        Every GPU program therefore addresses the card as device 0, whichever
        combination of ``--device`` and ``CUDA_VISIBLE_DEVICES`` selected it, and
        the preflight, the settle probe and the benches all see the same card.
        """

        return gpu_program_env(self.env, visible=self.gpu_selector)

    # -- the card stays ours ------------------------------------------------
    def _launch(self, stage: str, argv: Sequence[str], log: Path) -> int:
        """Run one GPU program of the campaign with the card watched (:mod:`moeving.calib.occupancy`).

        The card must be idle before the program starts.  While it runs, the
        watch looks every few seconds; when another compute process appears it
        stops our program and the stage's record says since when the card was
        no longer ours.
        """

        env = self._env()
        watch, shared = self.watch, self.cfg.allow_shared_gpu
        if watch is None:
            return self.runner(argv, log, env)
        try:
            busy = watch.wait_idle()
        except (OSError, subprocess.SubprocessError) as exc:
            if shared:  # no nvidia-smi and the caller said so: nothing to watch with
                return self.runner(argv, log, env)
            raise CampaignError(f"cannot ask nvidia-smi whether the card is idle: {exc}") from exc
        if busy and not shared:
            raise CampaignError(f"the card is not idle before stage {stage!r}: {'; '.join(busy)}. Rerun the same command when it is free; the campaign continues at this stage")
        with watch.during(stage, stop=None if shared else getattr(self.runner, "terminate", None)) as session:
            code = self.runner(argv, log, env)
        self._stage(stage)["occupancy"] = session.report
        sighting = session.report.get("sighting")
        if sighting:
            self.state.setdefault("sightings", []).append({"stage": stage, "utc": utc_now(), "shared_allowed": shared, **sighting})
        self._save()
        return code

    def _sighting(self, stage: str) -> dict[str, Any] | None:
        """Another job's arrival on the card during the stage's last run (None when shared cards are allowed)."""

        if self.cfg.allow_shared_gpu:
            return None
        return (self._stage(stage).get("occupancy") or {}).get("sighting")

    def _interrupted(self, stage: str, discarded: int | None = None) -> str:
        sighting = self._sighting(stage) or {}
        who = "; ".join(f"card {index}: {', '.join(names)}" for index, names in sighting.get("cards", {}).items()) or "?"
        kept = "" if discarded is None else f" {discarded} row(s) timed since the card was last seen clean were discarded."
        return f"another compute process appeared on the measured card during stage {stage!r} ({who}); our program was stopped.{kept} Rerun the same command when the card is free; the stage continues with what is missing"

    def card_watch_summary(self) -> dict[str, Any] | None:
        """What the watch saw over the GPU stages (goes into the profile's provenance)."""

        reports = [r for r in (self._stage(s).get("occupancy") for s in ("settle", *EXPERIMENTS)) if r]
        if not reports:
            return None
        busy = [r["other_cards_busy_max"] for r in reports if r.get("other_cards_busy_max") is not None]
        load = [r["load_average_median"] for r in reports if r.get("load_average_median") is not None]
        sightings = self.state.get("sightings", [])
        return {
            "stages_watched": len(reports),
            "interval_s": reports[0].get("interval_s"),
            "samples": sum(int(r.get("samples", 0)) for r in reports),
            "failed_samples": sum(int(r.get("failed_samples", 0)) for r in reports),
            "interruptions_by_other_jobs": sum(1 for s in sightings if not s.get("shared_allowed")),
            "shared_with_other_jobs": sum(1 for s in sightings if s.get("shared_allowed")),
            "other_cards_busy_max": max(busy) if busy else None,
            "host_load_average_max_of_stage_medians": max(load) if load else None,
        }

    def _bench(self, experiment: str, shapes: Sequence[str], *, ks: Sequence[int] | None = None) -> None:
        prefix = self.prefix(experiment)
        argv = [
            self.cfg.python,
            "-m",
            BENCH_MODULE,
            "--experiment",
            BENCH_EXPERIMENT[experiment],
            "--out-prefix",
            str(prefix),
            "--shapes",
            ",".join(shapes),
            "--max-a",
            str(self.cfg.max_a),
            "--soak-seconds",
            str(self.soak()),
            "--heat-every",
            str(self.cfg.heat_every),
            "--heat-iters",
            str(self.cfg.heat_iters),
            "--device",
            "0",  # CUDA_VISIBLE_DEVICES pins the physical card
        ]
        if str(self.cfg.host_lead).lower() not in ("", "off"):
            argv += ["--host-lead", str(self.cfg.host_lead)]
        if ks:
            argv += ["--ks", ",".join(str(k) for k in ks)]
        for spec in self.custom_shape_specs():
            argv += ["--shape-spec", spec]
        log = self.cfg.logs / f"{experiment}.log"
        code = self._launch(experiment, argv, log)
        sighting = self._sighting(experiment)
        if sighting:
            # cells finished after the card was last seen clean may have shared it
            discarded = sum(drop_rows_since(prefix.with_name(prefix.name + suffix), float(sighting["last_clean_t"])) for suffix in ("_time.jsonl", "_kern.jsonl"))
            raise CampaignError(self._interrupted(experiment, discarded))
        gate = log_gate(log, self.cfg.thresholds)
        if gate.detail.get("host_bound_abort"):
            # the bench gave up early: what it timed holds the host's launch time, not the card's
            for suffix in ("_time.jsonl", "_kern.jsonl", "_cfg.jsonl"):
                prefix.with_name(prefix.name + suffix).unlink(missing_ok=True)
            raise CampaignError(
                f"stage {experiment!r}: the card finishes its queued work before the host has launched the next repetition "
                f"({gate.detail['host_bound_cells']} cells), so the timed windows would hold the host's launch time; the stage's rows were removed. "
                "Run the same command with --host-lead auto"
            )
        gate.detail["exit_code"] = code
        if code != 0:
            gate = GateResult(gate.name, False, gate.detail)
        self._finish(experiment, "done" if gate.passed else "failed", prefix=prefix.name, shapes=list(shapes), exit_code=code)
        self._gate(gate)

    def stage_main(self) -> None:
        self._bench("main", self.cfg.main_shapes)

    def stage_ratio(self) -> None:
        self._bench("ratio", self.cfg.main_shapes)

    def stage_k64(self) -> None:
        self._bench("k64", self.cfg.main_shapes)

    def stage_tk6ratio(self) -> None:
        self._bench("tk6ratio", self.cfg.tk6_shapes)

    def stage_tk6(self) -> None:
        self._bench("tk6", self.cfg.tk6_shapes)

    def stage_tk6k64(self) -> None:
        self._bench("tk6k64", self.cfg.tk6_shapes)

    def stage_dense(self) -> None:
        self._bench("dense", (self.cfg.dense_shape,), ks=self.cfg.dense_ks)

    def stage_recheck(self) -> None:
        self._bench("recheck", (self.cfg.dense_shape,))
        original = load_jsonl(self.prefix("main").with_name(self.prefix("main").name + "_time.jsonl"))
        recheck = load_jsonl(self.prefix("recheck").with_name(self.prefix("recheck").name + "_time.jsonl"))
        gate = recheck_gate(original, recheck, self.cfg.thresholds)
        if not gate.passed:
            # the bench finished, the drift gate did not pass: the stage is not done, or a
            # second invocation would walk past the gate
            self._finish("recheck", "failed", **self._stage("recheck").get("notes", {}))
        self._gate(gate)

    def stage_manifest(self) -> None:
        adds = []
        if self._done("tk6") and (self.prefix("tk6").with_name(self.prefix("tk6").name + "_time.jsonl")).is_file():
            adds.append({"prefix": self.prefix("tk6").name, "tag": "main", "reason": "top-k 6 shapes measured in the same session (main matrix)"})
        if self._done("tk6ratio") and (self.prefix("tk6ratio").with_name(self.prefix("tk6ratio").name + "_time.jsonl")).is_file():
            adds.append({"prefix": self.prefix("tk6ratio").name, "tag": "ratio", "reason": "coalescing (A/R) cells of the top-k 6 shapes, same session"})
        if self._done("tk6k64") and (self.prefix("tk6k64").with_name(self.prefix("tk6k64").name + "_time.jsonl")).is_file():
            adds.append({"prefix": self.prefix("tk6k64").name, "tag": "k64", "reason": "K=48/64 cells of the top-k 6 shapes, same session"})
        write_manifest(self.cfg.results, self.tag, add=adds, written=utc_now()[:10])
        self._finish("manifest", "done", add=[a["prefix"] for a in adds])

    def stage_fit(self) -> None:
        rows = load_rows(self.cfg.results, self.tag)
        self._gate(unstable_gate(rows, self.cfg.thresholds))
        fit = fit_card(self.cfg.results, self.tag, shapes=self.cfg.shapes, venue=self.cfg.venue)
        eligible = sum(1 for r in rows if r["dist"] == "uniform" and r["ratio"] in FIT_RATIOS and r["elocal"] == r["K"])
        self._gate(slow_phase_gate(eligible, len(fit.params["slow_keys"]), self.cfg.thresholds))
        self.fit = fit
        blob = wave_fit_blob({self.card: fit.block}, stack=self.cfg.stack_note or _stack_string(self.state.get("provenance", {})))
        (self.cfg.out / "wave_fit.json").write_text(json.dumps(blob, indent=1) + "\n", encoding="utf-8")
        (self.cfg.out / "FIT_REPORT.md").write_text("\n".join(fit.report) + "\n", encoding="utf-8")
        summary = {
            s: {"fit": v["validation"]["fit_uniform"].get("all"), "holdouts": v["validation"]["holdouts"]}
            for s, v in fit.block["shapes"].items()
        }
        self._finish("fit", "done", gpu=fit.gpu, sm=fit.sm, kern_cells=fit.kern_cells, tail=fit.block["tail_discount"], shapes=summary)

    def _load_fit(self) -> CardFit:
        if self.fit is None:
            self.fit = fit_card(self.cfg.results, self.tag, shapes=self.cfg.shapes, venue=self.cfg.venue)
        return self.fit

    def stage_export(self) -> None:
        fit = self._load_fit()
        scope = scope_decision(fit.block["shapes"], k64_measured=self._done("k64"), thresholds=self.cfg.thresholds)
        provenance = dict(self.state.get("provenance", {}))
        provenance.update({"campaign": str(self.cfg.out.name), "stages": {s: self._stage(s).get("status") for s in STAGES}, "soak_seconds": self.soak()})
        watched = self.card_watch_summary()
        if watched:
            provenance["card_watch"] = watched
        profile = build_card_profile(
            card=self.card,
            wave_card=fit.block,
            results=self.cfg.results,
            shapes=self.cfg.shapes,
            calibrated={k: scope[k] for k in ("k_max", "sum_tokens_max", "k_max_provenance")},
            aliases={},
            stack=self.cfg.stack_note or _stack_string(provenance),
            extra_provenance=provenance,
        )
        self.profile = profile
        write_profile(self.cfg.out / f"{self.card}.unverified.json", profile)
        self._finish("export", "done", scope=scope)

    def stage_validate(self) -> None:
        unverified = self.cfg.out / f"{self.card}.unverified.json"
        if not unverified.is_file():
            raise CampaignError("export stage did not produce a profile")
        verdict: dict[str, Any] = {"passed": True, "stats": [], "reason": "dense experiment skipped"}
        if self._done("dense"):
            verdict = validate_card(
                card=self.card,
                profile=unverified,
                results=self.cfg.results,
                data_tag=self.tag,
                dense_tag=self.tag,
                shape=self.cfg.dense_shape,
                ks=self.cfg.dense_ks,
                gate=self.cfg.thresholds.dense,
                shapes=self.cfg.shapes,
            )
        (self.cfg.out / "dense_validation.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf-8")
        gate = GateResult("dense_out_of_sample", bool(verdict["passed"]), {"stats": verdict["stats"], "reason": verdict.get("reason")})
        self._finish("validate", "done" if gate.passed else "failed", **gate.detail)
        self._gate(gate)
        profile = json.loads(unverified.read_text(encoding="utf-8"))
        profile["cards"][self.card]["calibration_provenance"]["validation"] = {"dense": verdict["stats"], "gates": self.state["gates"]}
        write_profile(self.cfg.out / f"{self.card}.json", profile)
        unverified.unlink()

    def stage_report(self, failed: str | None = None) -> None:
        if not failed:
            # the report lists the stages, itself included: it is done once it is written
            self._stage("report").update({"status": "done", "finished_utc": utc_now()})
        lines = [f"# MoEving compute calibration: {self.state.get('card', self.cfg.card or '?')}", ""]
        prov = self.state.get("provenance", {})
        lines += [f"- status: {'FAILED: ' + failed if failed else 'passed'}", f"- created: {self.state.get('created_utc')}", f"- gpu: {prov.get('gpu')}", f"- stack: {prov.get('stack')}", f"- image: {prov.get('image_digest')}", f"- soak seconds: {self.soak()}"]
        watched = self.card_watch_summary()
        if watched:
            lines.append(
                f"- card watch: {watched['samples']} looks every {watched['interval_s']} s over {watched['stages_watched']} GPU stage(s); "
                f"interrupted by another job {watched['interruptions_by_other_jobs']} time(s); other cards busy at most {watched['other_cards_busy_max']}"
            )
            for s in self.state.get("sightings", []):
                lines.append(f"- {'shared' if s.get('shared_allowed') else 'INTERRUPTED'} in stage {s['stage']} at {s['utc']}: {s.get('cards')}")
        lines.append("")
        lines += ["## Stages", "", "| stage | status | started | finished |", "|---|---|---|---|"]
        for s in STAGES:
            st = self._stage(s)
            lines.append(f"| {s} | {st.get('status')} | {st.get('started_utc', '')} | {st.get('finished_utc', '')} |")
        lines += ["", "## Gates", "", "| gate | passed | detail |", "|---|---|---|"]
        for g in self.state.get("gates", []):
            detail = json.dumps({k: v for k, v in g["detail"].items() if k not in ("stats", "identity", "log")}, default=str)[:300]
            lines.append(f"| {g['name']} | {g['passed']} | {detail} |")
        fit_notes = self._stage("fit").get("notes", {})
        if fit_notes:
            lines += ["", "## Fit", "", f"tail discount: {fit_notes.get('tail')}", "", "| shape | fit median % | fit p90 % | ragged median % | resident median % |", "|---|---|---|---|---|"]
            for s, v in fit_notes.get("shapes", {}).items():
                f = v.get("fit") or {}
                h = v.get("holdouts") or {}
                lines.append(f"| {s} | {f.get('median')} | {f.get('p90')} | {h.get('ragged', {}).get('median')} | {h.get('resident', {}).get('median')} |")
        export_notes = self._stage("export").get("notes", {})
        if export_notes:
            lines += ["", "## Scope", "", f"{json.dumps(export_notes.get('scope'), default=str)}"]
        (self.cfg.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if not failed:
            self._finish("report", "done")


def _stack_string(provenance: dict[str, Any]) -> str:
    stack = provenance.get("stack") or {}
    parts = [f"{k} {v}" for k, v in stack.items() if v and k in ("vllm", "torch", "cuda", "triton")]
    digest = provenance.get("image_digest")
    return " / ".join(parts) + (f" (image {digest})" if digest else "")


__all__ = [
    "BENCH_MODULE",
    "EXPERIMENTS",
    "STAGES",
    "Campaign",
    "CampaignConfig",
    "CampaignError",
    "Runner",
    "SubprocessRunner",
    "gpu_program_env",
    "require_fit_dependencies",
    "slugify_card",
    "subprocess_runner",
]
