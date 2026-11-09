"""One-command calibration of an NVLink / NVSwitch machine.

``moeving-calibrate nvlink-box`` chains everything a new machine of this kind
needs, in the order that asks least of it:

==========  ===================================================================
stage       what
==========  ===================================================================
receipt     what the machine is (cards, link classes, software stack) and that
            no other compute process is on a visible card
smoke       a two-minute pass through the fused-kernel bench and the
            all-to-all capture, so a broken environment fails early
fabric      the endpoint microcalibration on every card (three runs by
            default) and one capture at larger messages the fit never sees
compute     the compute campaign of one card
            (:mod:`moeving.calib.compute.campaign`)
recheck     one more fabric capture after the campaign
platform    the endpoint fit and the evaluator-ready ``<name>.json``
check       the platform loads and prices a step; the fit against the two
            captures it did not see
archive     ``<out>.tar.gz`` and its sha256
==========  ===================================================================

The fabric runs first because it needs every card idle at once, which is the
scarcer condition on a shared machine; the campaign only needs one card.

State lives in ``<out>/box.json``; a second invocation continues after the
last finished stage.  ``<out>/<name>.json`` refers to ``compute/<card>.json``
and ``fabric/microcalibration_*.json`` by relative path, so the directory is
loadable wherever it is copied: ``Platform.load("<out>/<name>.json")``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform as host_platform
import re
import statistics
import subprocess
import tarfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moeving.calib.compute.campaign import (
    BENCH_MODULE,
    Campaign,
    CampaignConfig,
    CampaignError,
    Runner,
    gpu_program_env,
    require_fit_dependencies,
    subprocess_runner,
)
from moeving.calib.compute.gates import GateResult
from moeving.calib.fabric.nvlink import (
    build_platform_spec,
    fit_from_files,
    load_calibration,
    write_platform,
)
from moeving.calib.fabric.nvlink_capture import DEFAULT_FABRIC_ROWS, gpu_link_classes
from moeving.calib.occupancy import CardWatch
from moeving.calib.provenance import (
    hashed_hostname,
    image_digest,
    nccl_environment,
    package_versions,
    smi_selector,
    token,
    utc_now,
)

STAGES: tuple[str, ...] = ("receipt", "smoke", "fabric", "compute", "recheck", "platform", "check", "archive")
CAPTURE_MODULE = "moeving.calib.fabric.nvlink_capture"
LAUNCHER_MODULE = "torch.distributed.run"
DEFAULT_HOLDOUT_ROWS: tuple[int, ...] = (1024, 2048, 4096)
# Host-staged all-to-all (PCIe through host memory) measures 5-25 B/ns per endpoint; NVLink
# measures hundreds (230 on A100 / NVLink 3).  A rate under this on an NVLink machine means
# the capture did not use the links.
HOST_STAGED_BYTES_PER_NS = 50.0
CHECK_MODELS: tuple[str, ...] = ("qwen235b", "qwen30b")
_GPU_QUERY = ("index", "name", "driver_version", "memory.total", "power.limit", "power.default_limit", "clocks.max.sm", "ecc.mode.current", "mig.mode.current", "persistence_mode", "compute_cap", "uuid")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

Inventory = Callable[[], dict[str, Any]]


class BoxError(RuntimeError):
    """A stage failed; the calibration stopped and can be resumed."""


@dataclass
class BoxConfig:
    out: Path
    card: str
    compute: CampaignConfig
    name: str | None = None
    world: int | None = None
    fabric_runs: int = 3
    fabric_rows: tuple[int, ...] = DEFAULT_FABRIC_ROWS
    holdout_rows: tuple[int, ...] = DEFAULT_HOLDOUT_ROWS
    core_profile: str = "qwen235b"
    smoke: bool = True
    allow_shared_gpu: bool = False
    description: str | None = None
    stages: tuple[str, ...] = STAGES

    def __post_init__(self) -> None:
        self.out = Path(self.out)
        unknown = [stage for stage in self.stages if stage not in STAGES]
        if unknown:
            raise ValueError(f"unknown stages {unknown}; choose from {STAGES}")
        if self.fabric_runs < 1:
            raise ValueError("at least one fabric run is required")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", self.card):
            raise ValueError(f"card id {self.card!r} must be lower-case letters, digits, '-' or '_'")
        if self.compute.card not in (None, self.card):
            raise ValueError("the compute campaign must calibrate the same card id")
        self.compute.card = self.card
        self.compute.out = self.out / "compute"
        self.compute.allow_shared_gpu = self.compute.allow_shared_gpu or self.allow_shared_gpu

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "compute"}
        d["out"] = self.out.name
        d["compute"] = {k: v for k, v in self.compute.as_dict().items() if k not in ("out", "python")}
        return d


# ------------------------------------------------------------------ machine
def _smi(args: Sequence[str], timeout: float = 30.0) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout, check=False).stdout


def _watts(text: object) -> float:
    match = re.match(r"\s*([0-9.]+)", str(text or ""))
    return float(match.group(1)) if match else 0.0


def parse_nvlink_status(text: str) -> dict[str, Any]:
    """Link counts and speeds of ``nvidia-smi nvlink --status`` (no card ids kept)."""

    per_gpu: list[int] = []
    speeds: dict[str, int] = {}
    for line in _ANSI.sub("", text).splitlines():
        stripped = line.strip()
        if stripped.startswith("GPU ") and ":" in stripped:
            per_gpu.append(0)
        match = re.match(r"Link\s+\d+:\s*(.+)$", stripped)
        if match and per_gpu:
            per_gpu[-1] += 1
            speeds[match.group(1).strip()] = speeds.get(match.group(1).strip(), 0) + 1
    return {"links_per_gpu": per_gpu, "links_by_state": speeds}


def parse_lscpu(text: str) -> dict[str, str]:
    wanted = {"Model name": "model", "Socket(s)": "sockets", "Core(s) per socket": "cores_per_socket", "Thread(s) per core": "threads_per_core", "NUMA node(s)": "numa_nodes"}
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in wanted and wanted[key.strip()] not in out:
            out[wanted[key.strip()]] = value.strip()
    return out


def machine_inventory(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The visible cards, how they are joined, and the compute processes on them.

    Card serial ids are reduced to tokens and other users' command lines to
    their program names: the receipt is meant to be kept with the profile.
    """

    env = os.environ if environ is None else environ
    visible = [v.strip() for v in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    select = ["-i", ",".join(visible)] if visible else []
    rows = _smi([*select, f"--query-gpu={','.join(_GPU_QUERY)}", "--format=csv,noheader"]).strip().splitlines()
    gpus, uuids = [], set()
    for row in rows:
        fields = [f.strip() for f in row.split(",")]
        if len(fields) != len(_GPU_QUERY):
            continue
        gpu = dict(zip([k.replace(".", "_") for k in _GPU_QUERY], fields, strict=True))
        uuids.add(gpu["uuid"])
        gpu["uuid_token"] = token(gpu.pop("uuid"))
        gpus.append(gpu)
    apps = _smi(["--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"]).strip().splitlines()
    foreign = [line for line in apps if line.strip() and line.split(",")[0].strip() in uuids]
    try:
        cpu = parse_lscpu(subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10, check=False).stdout)
    except (OSError, subprocess.SubprocessError):
        cpu = {}
    return {
        "gpus": gpus,
        "foreign_processes": len(foreign),
        "foreign_process_names": [Path(line.split(",")[-1].strip()).name for line in foreign],
        "gpu_link_classes": gpu_link_classes(_smi(["topo", "-m"]), [int(g["index"]) for g in gpus if g["index"].isdigit()] if visible else None),
        "nvlink": parse_nvlink_status(_smi(["nvlink", "--status"])),
        "cpu": cpu,
    }


# ------------------------------------------------------------------- stages
class BoxCalibration:
    """Stage machine over one output directory (see module docstring)."""

    def __init__(
        self,
        config: BoxConfig,
        *,
        runner: Runner = subprocess_runner,
        inventory_fn: Inventory | None = None,
        compute_preflight_fn: Callable[[], GateResult] | None = None,
        env: dict[str, str] | None = None,
        watch: CardWatch | None = None,
    ) -> None:
        self.cfg = config
        self.runner = runner
        self.env = dict(env) if env is not None else None
        # a box given its own inventory (a test, a replay) is not looking at this machine: no live watch
        if watch is None and inventory_fn is None and config.compute.watch_interval > 0:
            visible = [v.strip() for v in (os.environ if self.env is None else self.env).get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
            watch = CardWatch(visible or None, log=config.out / "occupancy.jsonl", interval=config.compute.watch_interval)
        self.watch = watch
        self.inventory_fn = inventory_fn or (lambda: machine_inventory(self.env))
        self.compute_preflight_fn = compute_preflight_fn
        self.state_path = self.cfg.out / "box.json"
        self.state: dict[str, Any] = self._load_state()

    # -- state ------------------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"config": self.cfg.as_dict(), "stages": {s: {"status": "pending"} for s in STAGES}, "created_utc": utc_now()}

    def _save(self) -> None:
        self.cfg.out.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=1, default=str) + "\n", encoding="utf-8")

    def _stage(self, name: str) -> dict[str, Any]:
        return self.state["stages"].setdefault(name, {"status": "pending"})

    def _finish(self, name: str, status: str = "done", **notes: Any) -> None:
        self._stage(name).update({"status": status, "finished_utc": utc_now(), **({"notes": notes} if notes else {})})
        self._save()

    def _notes(self, name: str) -> dict[str, Any]:
        return dict(self._stage(name).get("notes", {}))

    # -- layout -----------------------------------------------------------
    @property
    def logs(self) -> Path:
        return self.cfg.out / "logs"

    @property
    def fabric_dir(self) -> Path:
        return self.cfg.out / "fabric"

    @property
    def python(self) -> str:
        return self.cfg.compute.python

    @property
    def world(self) -> int:
        world = self.cfg.world or self._notes("receipt").get("world_size")
        if not world:
            raise BoxError("rank count unknown before the receipt stage; pass --world")
        return int(world)

    @property
    def name(self) -> str:
        return self.cfg.name or f"{self.cfg.card}_nvlink_{self.world}x"

    def fabric_files(self) -> list[Path]:
        return [self.fabric_dir / f"microcalibration_{i}.json" for i in range(1, self.cfg.fabric_runs + 1)]

    @property
    def card_profile(self) -> Path:
        return self.cfg.compute.out / f"{self.cfg.card}.json"

    @property
    def platform_path(self) -> Path:
        return self.cfg.out / f"{self.name}.json"

    # -- run --------------------------------------------------------------
    def run(self) -> Path | None:
        """Run the selected pending stages; returns the platform JSON once it exists."""

        self.cfg.out.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(exist_ok=True)
        if self.state.get("status") != "done":
            self.state["status"] = "running"
        self._save()
        current = "?"
        try:
            for stage in STAGES:
                if self._stage(stage).get("status") in ("done", "skipped") or stage not in self.cfg.stages:
                    continue
                current = stage
                self._stage(stage)["started_utc"] = utc_now()
                self._save()
                getattr(self, f"stage_{stage}")()
        except BoxError as exc:
            self._finish(current, "failed", error=str(exc))
            self.state["status"] = "failed"
            self._save()
            self.write_report(failed=f"{current}: {exc}")
            raise
        complete = all(self._stage(s).get("status") in ("done", "skipped") for s in STAGES)
        self.state["status"] = "done" if complete else "partial"
        self._save()
        self.write_report()
        return self.platform_path if self.platform_path.is_file() else None

    def _inventory(self) -> dict[str, Any]:
        try:
            return self.inventory_fn()
        except (OSError, subprocess.SubprocessError) as exc:
            raise BoxError(f"nvidia-smi is not usable here: {exc}") from exc

    def _disturbed(self) -> int:
        """Other compute processes on the visible cards right now (asked after a GPU stage)."""

        try:
            return int(self._inventory()["foreign_processes"])
        except BoxError:
            return 0

    def _require_idle(self, what: str) -> None:
        inventory = self._inventory()
        if inventory["foreign_processes"] and not self.cfg.allow_shared_gpu:
            raise BoxError(
                f"{inventory['foreign_processes']} other compute process(es) on the visible cards "
                f"({', '.join(inventory['foreign_process_names']) or '?'}); {what} needs them idle "
                "(--allow-shared-gpu records a warning instead)"
            )

    def _launch(self, label: str, argv: Sequence[str], log: Path, env: dict[str, str]) -> int:
        """Run one GPU program on the visible cards, watched (:mod:`moeving.calib.occupancy`).

        Another job landing on a visible card stops the program; the caller
        discards what it wrote.
        """

        watch, shared = self.watch, self.cfg.allow_shared_gpu
        if watch is None:
            return self.runner(argv, log, env)
        with watch.during(label, stop=None if shared else getattr(self.runner, "terminate", None)) as session:
            code = self.runner(argv, log, env)
        report = session.report
        watched = self.state.setdefault("card_watch", {"interval_s": watch.interval, "programs": 0, "samples": 0, "failed_samples": 0, "sightings": []})
        watched["programs"] += 1
        watched["samples"] += int(report.get("samples", 0))
        watched["failed_samples"] += int(report.get("failed_samples", 0))
        sighting = report.get("sighting")
        if sighting:
            watched["sightings"].append({"program": label, "utc": utc_now(), "shared_allowed": shared, **sighting})
        self._save()
        if sighting and not shared:
            who = "; ".join(f"card {index}: {', '.join(names)}" for index, names in sighting.get("cards", {}).items())
            raise BoxError(f"another compute process appeared on a visible card during {label} ({who}); our program was stopped and its output discarded. Run the same command again when the machine is idle")
        return code

    def stage_receipt(self) -> None:
        if "compute" in self.cfg.stages and self._stage("compute").get("status") != "done":
            try:
                require_fit_dependencies()  # an hour before the fit would find out
            except CampaignError as exc:
                raise BoxError(str(exc)) from exc
        inventory = self._inventory()
        gpus = inventory["gpus"]
        if not gpus:
            raise BoxError("nvidia-smi lists no visible card")
        names = sorted({gpu["name"] for gpu in gpus})
        if len(names) > 1:
            raise BoxError(f"the visible cards differ ({names}); one card profile cannot describe them (restrict CUDA_VISIBLE_DEVICES)")
        partitioned = [gpu["index"] for gpu in gpus if str(gpu.get("mig_mode_current", "")).strip().lower() == "enabled"]
        if partitioned:
            raise BoxError(f"MIG is enabled on card(s) {partitioned}: a partitioned card is not the card the profile would describe")
        world = self.cfg.world or len(gpus)
        if world > len(gpus):
            raise BoxError(f"--world {world} exceeds the {len(gpus)} visible cards")
        if world < 3:
            raise BoxError("the endpoint microcalibration needs at least three cards (two-card boxes: fabric nvlink --uniform-only)")
        try:
            smi_selector(self.cfg.compute.device, self.env)
        except ValueError as exc:
            raise BoxError(str(exc)) from exc
        warnings = []
        capped = [gpu["index"] for gpu in gpus if _watts(gpu.get("power_limit")) and _watts(gpu.get("power_default_limit")) and _watts(gpu["power_limit"]) < _watts(gpu["power_default_limit"])]
        if capped:
            warnings.append(f"card(s) {capped} run below their default power limit; the profile describes the capped card")
        classes = inventory.get("gpu_link_classes") or {}
        if not classes:
            warnings.append("nvidia-smi topo -m gave no GPU link classes; the interconnect is not on record")
        elif not all(link.startswith("NV") for link in classes):
            warnings.append(f"GPU pairs are joined by {sorted(classes)}, not NVLink only: the endpoint model is meant for NVLink / NVSwitch machines")
        if inventory["foreign_processes"]:
            if not self.cfg.allow_shared_gpu:
                raise BoxError(
                    f"{inventory['foreign_processes']} other compute process(es) on the visible cards "
                    f"({', '.join(inventory['foreign_process_names']) or '?'}); calibrate an idle machine "
                    "(--allow-shared-gpu records a warning instead)"
                )
            warnings.append("cards shared with other compute processes (allowed by --allow-shared-gpu); timings are not calibration grade")
        receipt = {
            "created_utc": utc_now(),
            "host_token": hashed_hostname(),
            "os": host_platform.platform(),
            "image_digest": image_digest(),
            "stack": package_versions(self.python),
            "nccl_env": nccl_environment(self.env),
            "world_size": world,
            "warnings": warnings,
            **{k: inventory[k] for k in ("gpus", "gpu_link_classes", "nvlink", "cpu") if k in inventory},
        }
        (self.cfg.out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        self._finish("receipt", card_name=names[0], world_size=world, gpu_link_classes=classes, warnings=warnings, stack=receipt["stack"])

    def _capture(self, output: Path, *, rows: Sequence[int], log: str, repeats: int = 5, warmup: int = 2, core: bool = True) -> dict[str, Any]:
        self._require_idle("the fabric capture")
        output.parent.mkdir(parents=True, exist_ok=True)
        argv = [
            self.python,
            "-m",
            LAUNCHER_MODULE,
            "--standalone",
            f"--nproc_per_node={self.world}",
            "-m",
            CAPTURE_MODULE,
            "--output",
            str(output),
            "--overwrite",
            "--fabric-rows",
            ",".join(str(r) for r in rows),
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
        ]
        if core and self.cfg.core_profile:
            argv += ["--core-profiles", self.cfg.core_profile]
        try:
            code = self._launch(f"the capture {output.name}", argv, self.logs / log, gpu_program_env(self.env))
        except BoxError:
            output.unlink(missing_ok=True)  # written while the cards were shared
            raise
        if code != 0 or not output.is_file():
            raise BoxError(f"fabric capture failed (exit {code}); see logs/{log}")
        payload = load_calibration(output)
        recorded = payload.get("runtime", {}).get("world_size")
        if recorded is not None and int(recorded) != self.world:
            raise BoxError(f"{output.name} was captured on {recorded} ranks, expected {self.world}")
        return payload

    def stage_smoke(self) -> None:
        if not self.cfg.smoke:
            self._finish("smoke", "skipped")
            return
        self._require_idle("the smoke run")
        smoke = self.cfg.out / "smoke"
        smoke.mkdir(exist_ok=True)
        log = self.logs / "smoke_bench.log"
        argv = [self.python, "-m", BENCH_MODULE, "--experiment", "main", "--shapes", "qwen30b", "--max-a", "64", "--out-prefix", str(smoke / "bench"), "--device", "0"]
        if str(self.cfg.compute.host_lead).lower() not in ("", "off"):
            argv += ["--host-lead", str(self.cfg.compute.host_lead)]
        code = self._launch("the smoke bench", argv, log, gpu_program_env(self.env, visible=smi_selector(self.cfg.compute.device, self.env)))
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        errors = len(re.findall(r"^CELLERR", text, re.M))
        if "HOSTBOUND ABORT" in text:
            for leftover in smoke.glob("bench_*.jsonl"):
                leftover.unlink()
            raise BoxError("the card finishes its queued work before the host has launched the next repetition, so timed windows would hold the host's launch time (see logs/smoke_bench.log); run the same command with --host-lead auto")
        if code != 0 or "ALL DONE" not in text or errors:
            raise BoxError(f"the fused-kernel smoke failed (exit {code}, {errors} cell errors); see logs/smoke_bench.log")
        payload = self._capture(smoke / "fabric.json", rows=(2, 8), log="smoke_fabric.log", repeats=2, warmup=1)
        self._finish("smoke", bench_exit=code, fabric_samples=len(payload["fabric"]["samples"]))

    def stage_fabric(self) -> None:
        for index, path in enumerate(self.fabric_files(), 1):
            if not path.is_file():  # a capture is written atomically, so an existing file is a finished run
                self._capture(path, rows=self.cfg.fabric_rows, log=f"fabric_{index}.log")
        if self.cfg.holdout_rows:
            holdout = self.fabric_dir / "holdout_large.json"
            if not holdout.is_file():
                self._capture(holdout, rows=self.cfg.holdout_rows, log="fabric_holdout.log", core=False)
        fit = fit_from_files(self.fabric_files())
        warnings = []
        classes = self._notes("receipt").get("gpu_link_classes") or {}
        if classes and all(link.startswith("NV") for link in classes) and fit["multi_endpoint_bytes_per_ns"] < HOST_STAGED_BYTES_PER_NS:
            warnings.append(
                f"the cards are joined by NVLink but the fitted endpoint rate is {fit['multi_endpoint_bytes_per_ns']:.1f} B/ns, "
                "the range of host-staged traffic: NCCL is probably not on the NVLink path (NCCL_P2P_DISABLE, peer-to-peer support)"
            )
        self._finish(
            "fabric",
            files=[p.name for p in self.fabric_files()],
            fit=fit,
            core_spread=self._core_spread(),
            foreign_processes_after=self._disturbed(),
            warnings=warnings,
        )

    def _core_spread(self) -> dict[str, Any] | None:
        """Card-to-card spread of the fused kernel, from the per-rank timings of the captures."""

        spreads = []
        for path in self.fabric_files():
            core = json.loads(path.read_text(encoding="utf-8")).get("core", {})
            for profile in core.get("profiles", {}).values():
                for sample in profile.get("samples", []):
                    medians = [float(v) for v in sample.get("rank_medians_ms", [])]
                    if len(medians) > 1 and min(medians) > 0:
                        spreads.append(max(medians) / min(medians) - 1.0)
        if not spreads:
            return None
        return {
            "cells": len(spreads),
            "median_slowest_over_fastest_pct": round(100 * statistics.median(spreads), 3),
            "max_slowest_over_fastest_pct": round(100 * max(spreads), 3),
        }

    def stage_compute(self) -> None:
        try:
            campaign = Campaign(self.cfg.compute, runner=self.runner, preflight_fn=self.compute_preflight_fn, env=self.env)
        except CampaignError as exc:
            raise BoxError(str(exc)) from exc
        if not campaign.measured():  # the CPU stages of a measured campaign can be finished anywhere
            self._require_idle("the compute campaign")
        try:
            profile = campaign.run()
        except CampaignError as exc:
            note = ""
            if campaign.measured():
                # nothing left of the campaign needs the card; take the one capture that still
                # needs the machine now, so the rest can be finished without it
                note = "; the measurements are complete and the remaining stages need no GPU"
                recheck = self.fabric_dir / "recheck.json"
                if "recheck" in self.cfg.stages and not recheck.is_file():
                    try:
                        self._capture(recheck, rows=self.cfg.fabric_rows, log="fabric_recheck.log", core=False)
                        note += " (the capture after the campaign was taken)"
                    except BoxError as capture_error:
                        note += f" (the capture after the campaign failed: {capture_error})"
            raise BoxError(f"compute campaign stopped: {exc} (see compute/report.md){note}") from exc
        if profile is None or not Path(profile).is_file():
            raise BoxError("the compute campaign wrote no card profile")
        blob = json.loads(Path(profile).read_text(encoding="utf-8"))["cards"][self.cfg.card]
        self._finish(
            "compute",
            profile=Path(profile).name,
            gpu=blob["gpu"],
            sm=blob["sm"],
            calibrated=blob["calibrated"],
            shapes=sorted(blob["shapes"]),
            foreign_processes_after=self._disturbed(),
        )

    def stage_recheck(self) -> None:
        path = self.fabric_dir / "recheck.json"
        if not path.is_file():
            self._capture(path, rows=self.cfg.fabric_rows, log="fabric_recheck.log", core=False)
        self._finish("recheck", file=path.name, largest_message_time_drift_pct=self._largest_message_drift(path))

    def _largest_message_drift(self, path: Path) -> dict[str, float]:
        """Time of each pattern's largest message after the campaign against the fitted runs' median."""

        def largest(file: Path) -> dict[str, float]:
            best: dict[str, tuple[float, float]] = {}
            for sample in json.loads(file.read_text(encoding="utf-8"))["fabric"]["samples"]:
                size, ms = float(sample["max_recv_remote_bytes"]), float(sample["rank_max_ms"])
                if sample["pattern"] not in best or size > best[sample["pattern"]][0]:
                    best[sample["pattern"]] = (size, ms)
            return {pattern: ms for pattern, (_, ms) in best.items()}

        before = [largest(p) for p in self.fabric_files()]
        after = largest(path)
        drift = {}
        for pattern, ms in after.items():
            reference = [row[pattern] for row in before if pattern in row]
            if reference and statistics.median(reference) > 0:
                drift[pattern] = round(100 * (ms / statistics.median(reference) - 1.0), 2)
        return drift

    def stage_platform(self) -> None:
        if not self.card_profile.is_file():
            raise BoxError(f"no card profile at compute/{self.card_profile.name}; the compute stage has not passed")
        missing = [p.name for p in self.fabric_files() if not p.is_file()]
        if missing:
            raise BoxError(f"fabric captures missing: {missing}")
        try:
            spec = build_platform_spec(
                name=self.name,
                card=self.cfg.card,
                card_profile=str(self.card_profile.resolve()),
                calibration_paths=[p.resolve() for p in self.fabric_files()],
                world_size=self.world,
                description=self.cfg.description,
                relative_to=self.cfg.out,
            )
        except ValueError as exc:
            raise BoxError(f"endpoint fit failed: {exc}") from exc
        spec["provenance"]["receipt"] = "receipt.json"
        write_platform(self.platform_path, spec)
        self._finish("platform", file=self.platform_path.name, fabric=spec["fabric"])

    def stage_check(self) -> None:
        from moeving.evaluator import Platform

        try:
            platform = Platform.load(self.platform_path)
        except Exception as exc:  # noqa: BLE001 - whatever the loader rejects is a failed check
            raise BoxError(f"the platform JSON does not load: {type(exc).__name__}: {exc}") from exc
        result: dict[str, Any] = {"platform": self.platform_path.name, "unseen_captures": self._unseen_capture_errors(platform.spec["fabric"])}
        shapes = set(json.loads(self.card_profile.read_text(encoding="utf-8"))["cards"][self.cfg.card]["shapes"])
        model = next((m for m in CHECK_MODELS if m in shapes), None)
        if model is None:
            result["step"] = {"skipped": f"none of {CHECK_MODELS} was calibrated"}
        else:
            try:
                result["step"] = self._price_step(platform, model)
            except Exception as exc:  # noqa: BLE001
                raise BoxError(f"the platform loads but does not price a step: {type(exc).__name__}: {exc}") from exc
        (self.cfg.out / "check.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        self._finish("check", **result)

    def _price_step(self, platform: Any, model: str, tokens: int = 1024) -> dict[str, Any]:
        import numpy as np

        from moeving.evaluator import RoutedStepTrace

        spec = platform.model_spec(model)
        if spec.num_experts % platform.world_size:
            return {"skipped": f"{spec.num_experts} experts do not divide across {platform.world_size} ranks"}
        rng = np.random.default_rng(0)
        routes = np.stack([np.argsort(rng.random((tokens, spec.num_experts)), axis=1)[:, : spec.top_k] for _ in range(spec.num_layers)]).astype(np.int64)
        trace = RoutedStepTrace(routes, num_experts=spec.num_experts, world_size=platform.world_size)
        block = float(platform.score(model, trace, trace.block_owner_baseline(), "block"))
        robin = float(platform.score(model, trace, trace.round_robin_owner_baseline(), "round_robin"))
        if not (block > 0 and robin > 0):
            raise ValueError(f"non-positive step latency ({block}, {robin})")
        return {"model": model, "tokens": tokens, "block_ms": round(block / 1e6, 4), "round_robin_ms": round(robin / 1e6, 4)}

    def _unseen_capture_errors(self, fabric: Mapping[str, float]) -> dict[str, Any]:
        """Endpoint lines against the captures that did not enter the fit."""

        out: dict[str, Any] = {}
        for label, path in (("holdout_large", self.fabric_dir / "holdout_large.json"), ("recheck", self.fabric_dir / "recheck.json")):
            if not path.is_file():
                continue
            rows = []
            for sample in json.loads(path.read_text(encoding="utf-8"))["fabric"]["samples"]:
                received = float(sample["max_recv_remote_bytes"])
                if sample["pattern"] == "uniform":
                    predicted = float(fabric["multi_startup_ns"]) + received / float(fabric["multi_endpoint_bytes_per_ns"])
                else:
                    predicted = float(fabric["single_destination_startup_ns"]) + received / float(fabric["single_destination_rx_bytes_per_ns"])
                measured = float(sample["rank_max_ms"]) * 1e6
                rows.append({"pattern": sample["pattern"], "rows_per_edge": sample.get("rows_per_edge"), "measured_us": round(measured / 1e3, 2), "predicted_us": round(predicted / 1e3, 2), "error_pct": round(100 * (predicted / measured - 1.0), 2)})
            errors = [abs(r["error_pct"]) for r in rows]
            # small messages sit on the startup, which moves by tens of percent between runs;
            # the largest message of each pattern is the one that tests the fitted rate
            largest = {}
            for pattern in sorted({r["pattern"] for r in rows}):
                top = max((r for r in rows if r["pattern"] == pattern), key=lambda r: r["measured_us"])
                largest[pattern] = {"rows_per_edge": top["rows_per_edge"], "error_pct": top["error_pct"]}
            out[label] = {
                "largest_message": largest,
                "median_abs_error_pct": round(statistics.median(errors), 2),
                "max_abs_error_pct": round(max(errors), 2),
                "samples": rows,
            }
        return out

    def stage_archive(self) -> None:
        self.state["status"] = "done"
        self._finish("archive")  # so the archived state already says so
        self.write_report()
        target = self.cfg.out.parent / f"{self.cfg.out.name}.tar.gz"
        with tarfile.open(target, "w:gz") as archive:
            archive.add(self.cfg.out, arcname=self.cfg.out.name)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        target.with_name(target.name + ".sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
        self._finish("archive", file=target.name, sha256=digest)

    # -- report -----------------------------------------------------------
    def write_report(self, failed: str | None = None) -> Path:
        lines = [f"# MoEving machine calibration: {self.cfg.card}", "", f"- status: {'FAILED at ' + failed if failed else self.state.get('status', 'partial')}", f"- created: {self.state.get('created_utc')}"]
        receipt = self._notes("receipt")
        if receipt:
            lines += [f"- cards: {receipt.get('world_size')} x {receipt.get('card_name')}", f"- GPU link classes: {receipt.get('gpu_link_classes')}", f"- stack: {receipt.get('stack')}"]
            lines += [f"- WARNING: {w}" for w in receipt.get("warnings", [])]
        lines += [f"- WARNING: {w}" for w in self._notes("fabric").get("warnings", [])]
        for stage in ("fabric", "compute"):
            if self._notes(stage).get("foreign_processes_after"):
                lines.append(f"- WARNING: another compute process was on the cards when the {stage} stage ended; the machine did not stay idle")
        watched = self.state.get("card_watch")
        if watched:
            stopped = [s for s in watched["sightings"] if not s.get("shared_allowed")]
            lines.append(f"- card watch (smoke and fabric programs): {watched['samples']} looks every {watched['interval_s']} s over {watched['programs']} program(s); stopped by another job {len(stopped)} time(s)")
            lines += [f"- {'shared' if s.get('shared_allowed') else 'STOPPED'}: {s['program']} at {s['utc']}: {s.get('cards')}" for s in watched["sightings"]]
        lines += ["", "## Stages", "", "| stage | status | started | finished |", "|---|---|---|---|"]
        for stage in STAGES:
            st = self._stage(stage)
            lines.append(f"| {stage} | {st.get('status')} | {st.get('started_utc', '')} | {st.get('finished_utc', '')} |")
        fabric = self._notes("fabric").get("fit")
        if fabric:
            lines += ["", "## Fabric", "", f"- endpoint {fabric['multi_endpoint_bytes_per_ns']:.2f} B/ns, startup {fabric['multi_startup_ns'] / 1e3:.1f} us", f"- single-destination receive {fabric['single_destination_rx_bytes_per_ns']:.2f} B/ns, startup {fabric['single_destination_startup_ns'] / 1e3:.1f} us"]
            spread = self._notes("fabric").get("core_spread")
            if spread:
                lines.append(
                    f"- fused kernel, slowest card over fastest (five quick repeats per cell, no clock keeper): "
                    f"median {spread['median_slowest_over_fastest_pct']} %, max {spread['max_slowest_over_fastest_pct']} % over {spread['cells']} cells"
                )
        drift = self._notes("recheck").get("largest_message_time_drift_pct")
        if drift:
            lines.append(f"- largest message after the campaign against the fitted runs' median: {drift} %")
        compute = self._notes("compute")
        if compute:
            lines += ["", "## Compute", "", f"- {compute.get('gpu')} ({compute.get('sm')} SMs), shapes {compute.get('shapes')}", f"- scope: {json.dumps(compute.get('calibrated'), default=str)[:400]}", "- gates and fit: compute/report.md"]
        check = self._notes("check")
        if check:
            lines += ["", "## Check", "", f"- step: {check.get('step')}"]
            for label, block in (check.get("unseen_captures") or {}).items():
                lines.append(f"- {label}: fitted lines at the largest message {block['largest_message']}; all sizes median {block['median_abs_error_pct']} %, max {block['max_abs_error_pct']} % (small messages sit on the run-to-run startup)")
        platform_file = self._notes("platform").get("file")
        if platform_file:
            lines += ["", f"Platform: `{platform_file}` (load with `Platform.load`)."]
        path = self.cfg.out / "BOX_REPORT.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


__all__ = [
    "STAGES",
    "BoxCalibration",
    "BoxConfig",
    "BoxError",
    "machine_inventory",
    "parse_lscpu",
    "parse_nvlink_status",
]
