"""The compute campaign stage machine, driven by a fake bench runner.

The fake runner "measures" by copying the shipped A100 results into the
campaign layout, so every CPU stage (gates, fit, export, dense validation,
report) runs for real on real data.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import pytest

from moeving.calib import provenance
from moeving.calib.compute import gates
from moeving.calib.compute.campaign import (
    PREFIX_SUFFIX,
    STAGES,
    Campaign,
    CampaignConfig,
    CampaignError,
    slugify_card,
)
from moeving.calib.compute.gates import GateResult, GateThresholds
from moeving.calib.compute.validate_dense import DenseGate
from moeving.calib.occupancy import App, Card, CardWatch, Reading
from moeving.calib.rebuild import default_data_dir
from moeving.evaluator.compute.fused_wave import card_profile_path, load_wave_profile

pytest.importorskip("scipy")

RESULTS = default_data_dir() / "results"
FAMILIES = {
    "main": ("",),
    "ratio": ("_ratio",),
    "k64": ("_k64",),
    "tk6": ("_tk6",),
    "tk6ratio": ("_tk6ratio",),
    "tk6k64": ("_tk6k64",),
    "dense": ("_dense",),
    "recheck": (),
}


class FakeRunner:
    """Copies the shipped a100 files for the requested experiment; records argv."""

    def __init__(self, fail_stage: str | None = None):
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.fail_stage = fail_stage

    def __call__(self, argv, log_path: Path, env) -> int:
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        self.envs.append(dict(env))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if "moeving.calib.compute.settle" in argv:
            out = Path(argv[argv.index("--out") + 1])
            out.write_text(json.dumps({"settle_s": 20.0, "steady_mhz": 1400.0, "trace": []}))
            log_path.write_text("settle ok\n")
            return 0
        prefix = Path(argv[argv.index("--out-prefix") + 1])
        experiment = prefix.name.replace("a100fused018", "")
        stage = {"": "main", "_ratio": "ratio", "_k64": "k64", "_tk6": "tk6", "_tk6ratio": "tk6ratio", "_tk6k64": "tk6k64", "_dense": "dense", "_recheck": "recheck"}[experiment]
        if stage == self.fail_stage:
            log_path.write_text("CELLERR boom\nALL DONE\n")
            return 0
        for family in FAMILIES[stage]:
            for kind in ("time", "cfg", "kern"):
                src = RESULTS / f"a100fused018{family}_{kind}.jsonl"
                if src.exists():
                    shutil.copy2(src, prefix.parent / src.name)
        if stage == "recheck":
            # re-measure = the main file itself (zero drift)
            shutil.copy2(RESULTS / "a100fused018_time.jsonl", prefix.parent / "a100fused018_recheck_time.jsonl")
        log_path.write_text("META {}\nALL DONE\n")
        return 0


def _preflight_ok() -> GateResult:
    return GateResult("preflight", True, {"identity": {"name": "NVIDIA A100-SXM4-80GB", "uuid": "GPU-x"}, "foreign_processes": []})


def _config(tmp_path: Path, **overrides) -> CampaignConfig:
    base = dict(out=tmp_path / "campaign", card="a100", python="python-with-vllm", settle_seconds=1.0)
    base.update(overrides)
    return CampaignConfig(**base)


def test_slugify_card():
    assert slugify_card("NVIDIA GeForce RTX 3090") == "rtx3090"
    assert slugify_card("NVIDIA A100-SXM4-80GB") == "a100-sxm4-80gb"
    assert slugify_card("NVIDIA H100 80GB HBM3") == "h100-80gb-hbm3"


def _identified_keys(configs: dict) -> set[str]:
    """Config keys whose occupancy the fresh fit could identify (see fit_wave.solve_band)."""

    return {k for k, e in configs.items() if all(e[op].get("occupancy_identified", True) for op in ("w13", "w2"))}


def _identified_configs(configs: dict, keep: set[str] | None = None) -> dict:
    keep = _identified_keys(configs) if keep is None else keep
    return {k: {op: ({kk: vv for kk, vv in v.items() if kk != "occupancy_identified"} if isinstance(v, dict) else v) for op, v in e.items()} for k, e in configs.items() if k in keep}


def test_full_campaign_reproduces_the_packaged_a100_profile(tmp_path: Path):
    runner = FakeRunner()
    campaign = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={})
    profile_path = campaign.run()
    assert profile_path == tmp_path / "campaign" / "a100.json"
    state = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
    assert [state["stages"][s]["status"] for s in STAGES] == ["done"] * len(STAGES)
    assert all(g["passed"] for g in state["gates"])
    assert "| report | done |" in (tmp_path / "campaign" / "report.md").read_text()  # the report counts itself
    assert state["stages"]["settle"]["notes"]["soak_seconds"] == 40  # 20 s settle -> 1.5x + 10
    # every bench was launched with the requested interpreter and the soak
    benches = [c for c in runner.calls if "moeving.calib.compute.gpu.bench_fused018" in c]
    assert len(benches) == 8 and all(c[0] == "python-with-vllm" and "--soak-seconds" in c and c[c.index("--soak-seconds") + 1] == "40.0" for c in benches)
    assert [c[c.index("--experiment") + 1] for c in benches] == ["main", "ratio", "k64", "main", "ratio", "k64", "dense", "main"]
    # every GPU program sees one card and addresses it as device 0
    assert all(env["CUDA_VISIBLE_DEVICES"] == "0" for env in runner.envs)
    assert all(c[c.index("--device") + 1] == "0" for c in runner.calls)
    # the profile is published: no directory of the machine it was measured on
    assert str(tmp_path) not in profile_path.read_text()
    fresh = load_wave_profile(profile_path)
    packaged = load_wave_profile(card_profile_path("a100"))
    # the fit of the shipped data differs from the pinned fit only in the documented tk6 leaf history
    for shape, block in packaged["cards"]["a100"]["shapes"].items():
        got = fresh["cards"]["a100"]["shapes"][shape]
        assert got["selectors"] == block["selectors"]
        if shape != "dsv4flash_tk6":
            assert _identified_configs(got["configs"]) == _identified_configs(block["configs"], keep=_identified_keys(got["configs"]))
            assert got["gemm_floor"] == block["gemm_floor"] and got["overhead"] == block["overhead"]
    assert fresh["cards"]["a100"]["calibrated"]["k_max"] == 64
    assert fresh["cards"]["a100"]["tail_discount"] == packaged["cards"]["a100"]["tail_discount"]
    validation = fresh["cards"]["a100"]["calibration_provenance"]["validation"]
    assert {s["K"]: s["median_abs_err_pct"] for s in validation["dense"]} == {8: 2.12, 32: 1.74}
    report = (tmp_path / "campaign" / "report.md").read_text()
    assert "status: passed" in report and "| dense_out_of_sample | True |" in report
    # resume: a second run does nothing
    again = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={})
    calls = len(runner.calls)
    assert again.run() == profile_path and len(runner.calls) == calls


def test_failed_bench_gate_stops_the_campaign_with_a_report(tmp_path: Path):
    runner = FakeRunner(fail_stage="k64")
    campaign = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={})
    with pytest.raises(CampaignError, match="bench_log"):
        campaign.run()
    state = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
    assert state["status"] == "failed" and state["stages"]["k64"]["status"] == "failed"
    assert state["stages"]["fit"]["status"] == "pending"
    assert not (tmp_path / "campaign" / "a100.json").exists()
    assert "FAILED" in (tmp_path / "campaign" / "report.md").read_text()


def test_a_resumed_campaign_clears_the_failure_and_keeps_the_history(tmp_path: Path):
    with pytest.raises(CampaignError):
        Campaign(_config(tmp_path), runner=FakeRunner(fail_stage="k64"), preflight_fn=_preflight_ok, env={}).run()
    runner = FakeRunner()
    profile = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={}).run()
    state = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
    assert profile.is_file() and state["status"] == "done" and state["stages"]["k64"]["status"] == "done"
    # main and ratio were done before the failure and are not measured again
    assert [c[c.index("--experiment") + 1] for c in runner.calls if "--experiment" in c] == ["k64", "main", "ratio", "k64", "dense", "main"]
    assert [g["passed"] for g in state["gates"] if g["name"] == "bench_log"].count(False) == 1


class DriftingRunner(FakeRunner):
    """The cells measured again at the end read 20 % slower than at the start."""

    def __call__(self, argv, log_path: Path, env) -> int:
        code = super().__call__(argv, log_path, env)
        argv = [str(a) for a in argv]
        if "--out-prefix" in argv and argv[argv.index("--out-prefix") + 1].endswith("_recheck"):
            path = Path(argv[argv.index("--out-prefix") + 1] + "_time.jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            for row in rows:
                row["cold"] = {k: v * 1.2 for k, v in row["cold"].items()}
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return code


def test_a_failed_drift_gate_is_not_walked_past_on_the_next_run(tmp_path: Path):
    runner = DriftingRunner()
    for _ in range(2):  # the second invocation meets the same gate, not the stages behind it
        campaign = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={})
        with pytest.raises(CampaignError, match="recheck"):
            campaign.run()
        state = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
        assert state["stages"]["recheck"]["status"] == "failed" and state["stages"]["fit"]["status"] == "pending"
        assert not (tmp_path / "campaign" / "a100.json").exists() and not (tmp_path / "campaign" / "a100.unverified.json").exists()
        assert campaign.measured() is False


def test_preflight_refuses_a_shared_gpu(tmp_path: Path):
    shared = GateResult("preflight", False, {"identity": {"name": "NVIDIA A100-SXM4-80GB"}, "foreign_processes": ["GPU-x, 4242, 1034 MiB, python"]})
    campaign = Campaign(_config(tmp_path), runner=FakeRunner(), preflight_fn=lambda: shared, env={})
    with pytest.raises(CampaignError, match="preflight"):
        campaign.run()


@pytest.mark.parametrize(
    ("device", "visible", "expected"),
    [
        (0, None, "0"),
        (5, None, "5"),  # --device 5 with nothing exported
        (0, "5", "5"),  # CUDA_VISIBLE_DEVICES=5
        (1, "4,5", "5"),  # the second visible card
        (0, "GPU-8d06,GPU-1f2e", "GPU-8d06"),
    ],
)
def test_gpu_programs_see_only_the_calibrated_card(tmp_path: Path, device: int, visible: str | None, expected: str):
    seen = []

    def runner(argv, log_path: Path, env) -> int:
        argv = [str(a) for a in argv]
        seen.append((argv, dict(env)))
        Path(argv[argv.index("--out") + 1]).write_text(json.dumps({"settle_s": 20.0, "steady_mhz": 1400.0, "trace": []}))
        return 0

    env = {} if visible is None else {"CUDA_VISIBLE_DEVICES": visible}
    campaign = Campaign(_config(tmp_path, device=device), runner=runner, preflight_fn=_preflight_ok, env=env)
    campaign.cfg.out.mkdir(parents=True)
    campaign.stage_settle()
    argv, run_env = seen[0]
    assert run_env["CUDA_VISIBLE_DEVICES"] == expected and argv[argv.index("--device") + 1] == "0"
    assert campaign._env()["CUDA_VISIBLE_DEVICES"] == expected


def test_device_outside_the_visible_set_is_refused(tmp_path: Path):
    with pytest.raises(CampaignError, match="CUDA_VISIBLE_DEVICES"):
        Campaign(_config(tmp_path, device=3), runner=FakeRunner(), preflight_fn=_preflight_ok, env={"CUDA_VISIBLE_DEVICES": "4,5"})


def test_preflight_detail_carries_no_serial_and_no_command_lines(monkeypatch: pytest.MonkeyPatch):
    uuid = "GPU-8d0697b4-b30a-96b9-1bb0-1b8f9fa655f4"

    def fake_smi(args):
        if any(str(a).startswith("--query-gpu") for a in args):
            return f"NVIDIA H200, {uuid}, 570.86.15, Enabled, 1980 MHz, 0 MHz, 700.00 W, Enabled, 5, 16\n"
        return f"{uuid}, 4242, 1034 MiB, /home/someone/env/bin/python\nGPU-other, 7, 10 MiB, python\n"

    monkeypatch.setattr(gates, "_smi", fake_smi)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    refused = gates.preflight(0)
    assert not refused.passed and refused.detail["foreign_processes"] == 1
    assert refused.detail["foreign_process_names"] == ["python"]
    text = json.dumps(refused.detail)
    assert uuid not in text and "/home/someone" not in text
    assert refused.detail["identity"]["name"] == "NVIDIA H200" and len(refused.detail["identity"]["uuid_token"]) == 16
    allowed = gates.preflight(0, allow_shared=True)
    assert allowed.passed and "warning" in allowed.detail


def test_public_argv_keeps_options_and_drops_directories():
    argv = ["/opt/env/bin/moeving-calibrate", "compute", "--out", "/data/private/runs/h200", "--python=/opt/env/bin/python", "--device", "3", "--venue", "8x H200"]
    assert provenance.public_argv(argv) == ["moeving-calibrate", "compute", "--out", "h200", "--python=python", "--device", "3", "--venue", "8x H200"]


def test_log_gate_reads_the_latest_launch_and_lets_one_oom_cell_through(tmp_path: Path):
    thresholds = GateThresholds()
    log = tmp_path / "k64.log"
    oom = "CELLERR OOM {'exp': 'grid', 'k': 64, 'total': 131072}\n"
    log.write_text("META {}\n" + oom + "ALL DONE\n")
    one = gates.log_gate(log, thresholds)
    assert one.passed and one.detail["oom_cells"] == 1 and one.detail["cell_errors"] == 0
    assert one.detail["oom_cell_list"] == ["{'exp': 'grid', 'k': 64, 'total': 131072}"]
    log.write_text("META {}\n" + oom + oom + "ALL DONE\n")
    assert not gates.log_gate(log, thresholds).passed  # the card cannot hold the matrix
    log.write_text("META {}\nCELLERR {'k': 8}: RuntimeError: boom\nALL DONE\n")
    assert not gates.log_gate(log, thresholds).passed  # any other cell error still stops the campaign
    # a resumed bench appends: the first launch failed a cell, the second cleared it and repeats the OOM
    log.write_text(
        "\n# 2026-11-09T10:08:47Z $ python -m bench --experiment k64\nMETA {}\nCELLERR {'k': 8}: RuntimeError: transient\n" + oom + "ALL DONE\n"
        "\n# 2026-11-09T10:20:00Z $ python -m bench --experiment k64\nMETA {}\n" + oom + "ALL DONE\n"
    )
    resumed = gates.log_gate(log, thresholds)
    assert resumed.passed and resumed.detail["cell_errors"] == 0 and resumed.detail["oom_cells"] == 1
    # an unfinished latest launch is not done, whatever the earlier one printed
    log.write_text("\n# t $ python -m bench\nALL DONE\n\n# t $ python -m bench\nMETA {}\n")
    assert not gates.log_gate(log, thresholds).passed


def test_a_missing_fit_dependency_stops_before_any_measurement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "scipy" else real(name, *a, **k))
    runner = FakeRunner()
    with pytest.raises(CampaignError, match="scipy"):
        Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={}).run()
    assert runner.calls == []


def test_dense_gate_failure_keeps_the_profile_unverified(tmp_path: Path):
    thresholds = GateThresholds(dense=DenseGate(median_pct=0.5, p90_pct=1.0))
    campaign = Campaign(_config(tmp_path, thresholds=thresholds), runner=FakeRunner(), preflight_fn=_preflight_ok, env={})
    with pytest.raises(CampaignError, match="dense_out_of_sample"):
        campaign.run()
    assert (tmp_path / "campaign" / "a100.unverified.json").exists()
    assert not (tmp_path / "campaign" / "a100.json").exists()


def test_subset_of_experiments_keeps_scope_at_32(tmp_path: Path):
    campaign = Campaign(_config(tmp_path, experiments=("main", "dense")), runner=FakeRunner(), preflight_fn=_preflight_ok, env={})
    profile_path = campaign.run()
    fresh = load_wave_profile(profile_path)
    assert fresh["cards"]["a100"]["calibrated"]["k_max"] == 32
    assert sorted(int(b) for b in fresh["cards"]["a100"]["shapes"]["qwen235b"]["selectors"]) == [1, 8, 16, 32]
    state = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
    assert state["stages"]["k64"]["status"] == "skipped" and state["stages"]["tk6"]["status"] == "skipped"


# ------------------------------------------------------------------ card watch
class Neighbour:
    """A scripted ``nvidia-smi`` for card 0: idle, or with somebody else's job on it."""

    def __init__(self, present: bool = False) -> None:
        self.present = present
        self.looked = threading.Event()

    def __call__(self, selectors) -> Reading:
        self.looked.set()
        apps = (App(555, 9000, "/home/somebody/train.py"),) if self.present else ()
        return Reading((Card("0", "GPU-x", 9000 if self.present else 4, 100 if self.present else 0, apps),), others_busy=2)


def _watch(tmp_path: Path, neighbour: Neighbour) -> CardWatch:
    return CardWatch(["0"], log=tmp_path / "campaign" / "occupancy.jsonl", interval=0.01, idle_pause=0.0, reader=neighbour, own_pids=lambda: {100}, resolves=lambda pid: True)


class InterruptedRunner(FakeRunner):
    """During ``stage`` another job lands on the card; the watch stops our program (``terminate``)."""

    def __init__(self, stage: str, neighbour: Neighbour):
        super().__init__()
        self.stage = stage
        self.neighbour = neighbour
        self.stopped = threading.Event()
        self.interrupted = False

    def __call__(self, argv, log_path: Path, env) -> int:
        code = super().__call__(argv, log_path, env)
        argv = [str(a) for a in argv]
        if self.interrupted or "--out-prefix" not in argv:
            return code
        prefix = Path(argv[argv.index("--out-prefix") + 1])
        if prefix.name != "a100fused018" + PREFIX_SUFFIX[self.stage]:
            return code
        self.interrupted = True
        self.neighbour.looked.clear()
        assert self.neighbour.looked.wait(5)  # one clean look inside the stage
        self.neighbour.present = True
        with prefix.with_name(prefix.name + "_time.jsonl").open("a") as handle:
            handle.write(json.dumps({"key": "timed-while-shared", "ts": time.time() + 3600}) + "\n")
        assert self.stopped.wait(5), "the watch did not stop the program"
        self.neighbour.present = False  # the other job has left by the time the campaign is run again
        return -15

    def terminate(self) -> None:
        self.stopped.set()


def test_another_job_on_the_card_stops_the_stage_and_its_rows_are_discarded(tmp_path: Path):
    neighbour = Neighbour()
    runner = InterruptedRunner("ratio", neighbour)
    campaign = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={}, watch=_watch(tmp_path, neighbour))
    with pytest.raises(CampaignError, match="another compute process appeared on the measured card during stage 'ratio'"):
        campaign.run()
    state = json.loads((tmp_path / "campaign" / "campaign.json").read_text())
    assert state["stages"]["main"]["status"] == "done" and state["stages"]["ratio"]["status"] == "failed"
    assert [(s["stage"], s["cards"]) for s in state["sightings"]] == [("ratio", {"0": ["train.py"]})]
    assert "1 row(s) timed since the card was last seen clean were discarded" in state["stages"]["ratio"]["notes"]["error"]
    measured = (tmp_path / "campaign" / "results" / "a100fused018_ratio_time.jsonl").read_text()
    assert "timed-while-shared" not in measured and measured == (RESULTS / "a100fused018_ratio_time.jsonl").read_text()
    # the same command once the card is free: the stage is measured, and the profile says what happened
    profile_path = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={}, watch=_watch(tmp_path, neighbour)).run()
    watched = json.loads(profile_path.read_text())["cards"]["a100"]["calibration_provenance"]["card_watch"]
    assert watched["interruptions_by_other_jobs"] == 1 and watched["shared_with_other_jobs"] == 0 and watched["stages_watched"] == 9
    assert "INTERRUPTED in stage ratio" in (tmp_path / "campaign" / "report.md").read_text()
    kept = "".join(path.read_text() for path in (tmp_path / "campaign").rglob("*") if path.is_file() and path.suffix in (".json", ".jsonl", ".md"))
    assert "somebody" not in kept  # other users' directories stay out of what is published


def test_a_card_that_is_not_idle_before_a_stage_is_not_measured(tmp_path: Path):
    runner = FakeRunner()
    campaign = Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={}, watch=_watch(tmp_path, Neighbour(present=True)))
    with pytest.raises(CampaignError, match=r"not idle before stage 'settle': card 0: 1 compute process\(es\) \(train.py\)"):
        campaign.run()
    assert runner.calls == []


class LookedAtRunner(FakeRunner):
    """Every program runs long enough for the watch to look once."""

    def __init__(self, neighbour: Neighbour):
        super().__init__()
        self.neighbour = neighbour

    def __call__(self, argv, log_path: Path, env) -> int:
        self.neighbour.looked.clear()
        code = super().__call__(argv, log_path, env)
        assert self.neighbour.looked.wait(5)
        return code


def test_a_shared_card_that_was_allowed_is_measured_and_recorded_as_shared(tmp_path: Path):
    neighbour = Neighbour(present=True)
    campaign = Campaign(_config(tmp_path, allow_shared_gpu=True), runner=LookedAtRunner(neighbour), preflight_fn=_preflight_ok, env={}, watch=_watch(tmp_path, neighbour))
    profile_path = campaign.run()
    watched = json.loads(profile_path.read_text())["cards"]["a100"]["calibration_provenance"]["card_watch"]
    assert watched["interruptions_by_other_jobs"] == 0 and watched["shared_with_other_jobs"] == 9 and watched["samples"] >= 9
    assert watched["other_cards_busy_max"] == 2


def test_a_campaign_given_its_own_preflight_starts_no_live_watch(tmp_path: Path):
    assert Campaign(_config(tmp_path), runner=FakeRunner(), preflight_fn=_preflight_ok, env={}).watch is None
    live = Campaign(_config(tmp_path), runner=FakeRunner(), env={"CUDA_VISIBLE_DEVICES": "4,5"})
    assert live.watch is not None and live.watch.selectors == ["4"] and live.watch.interval == 5.0
    assert Campaign(_config(tmp_path, watch_interval=0.0), runner=FakeRunner(), env={}).watch is None


def test_preflight_refuses_memory_that_no_listed_process_explains(monkeypatch: pytest.MonkeyPatch):
    def fake_smi(args):
        if any(a.startswith("--query-gpu") for a in args):
            return "NVIDIA H200, GPU-aaaa, 580.159.03, Disabled, 1980 MHz, 1980 MHz, 700.00 W, Enabled, 5, 16, 30000 MiB\n"
        return ""

    monkeypatch.setattr(gates, "_smi", fake_smi)
    result = gates.preflight(0)
    assert not result.passed and result.detail["memory_used_mib"] == 30000 and "no compute process listed" in result.detail["unexplained_memory"]
    assert gates.preflight(0, allow_shared=True).passed


# ------------------------------------------------------------ fast card, slow host
def test_host_lead_sizes_the_queue_ahead_of_a_window():
    bench = pytest.importorskip("moeving.calib.compute.gpu.bench_fused018")
    assert bench.parse_host_lead("off") == ("off", 0.0) and bench.parse_host_lead("auto") == ("auto", 0.0)
    assert bench.parse_host_lead("800") == ("fixed", pytest.approx(800e-6))
    with pytest.raises(SystemExit):
        bench.parse_host_lead("fast")
    # H200 numbers: a 57 us cell, a 61.5 us flush, a keeper of 4 x 198 us every 4 repetitions; the host needs 440 us per launch
    share = bench.keeper_share(198e-6, 4, 4)
    assert share == pytest.approx(198e-6) and bench.keeper_share(198e-6, 0, 4) == 0.0
    lead = bench.lead_flushes(2 * 440e-6, 57e-6, 61.5e-6, share)
    assert lead == 10 and bench.gpu_work_per_rep(57e-6, 61.5e-6, lead, 198e-6, 4, 4) >= 2 * 440e-6
    # a cell that already queues twice the host's launch time is measured as without the option
    assert bench.lead_flushes(2 * 440e-6, 621e-6, 61.5e-6, share) == 0 and bench.lead_flushes(2 * 440e-6, 600e-6, 61.5e-6, share) == 1
    assert bench.lead_flushes(0.0, 57e-6, 61.5e-6) == 0 and bench.lead_flushes(1e-3, 57e-6, 0.0) == 0
    # default cadence (keeper 4 matmuls of 198 us every 4 repetitions): 57 + 61.5 + 198 = 316.5 us queued, the host needs more
    assert bench.gpu_work_per_rep(57e-6, 61.5e-6, 0, 198e-6, 4, 4) == pytest.approx(316.5e-6)
    assert bench.gpu_work_per_rep(57e-6, 61.5e-6, 10, 198e-6, 4, 4) == pytest.approx(931.5e-6)


class HostBoundRunner(FakeRunner):
    """The bench gives up on the main stage: the card outruns the host."""

    def __call__(self, argv, log_path: Path, env) -> int:
        argv = [str(a) for a in argv]
        if "--out-prefix" in argv and "--host-lead" not in argv:
            self.calls.append(argv)
            prefix = Path(argv[argv.index("--out-prefix") + 1])
            prefix.parent.mkdir(parents=True, exist_ok=True)
            prefix.with_name(prefix.name + "_time.jsonl").write_text(json.dumps({"key": "x", "ts": 1.0}) + "\n")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("".join(f"HOSTBOUND cell{i} host_launch=360.0us queued_gpu_work=316.5us\n" for i in range(30)) + "HOSTBOUND ABORT 30 of 40 cells: ...\n")
            return 3
        return super().__call__(argv, log_path, env)


def test_a_card_that_outruns_its_host_stops_early_and_names_the_option(tmp_path: Path):
    runner = HostBoundRunner()
    with pytest.raises(CampaignError, match=r"stage 'main'.*30 cells.*--host-lead auto"):
        Campaign(_config(tmp_path), runner=runner, preflight_fn=_preflight_ok, env={}).run()
    assert not (tmp_path / "campaign" / "results" / "a100fused018_time.jsonl").exists()  # host times, not the card's
    # the same campaign with the option: every bench gets it, and the campaign completes
    profile = Campaign(_config(tmp_path, host_lead="auto"), runner=runner, preflight_fn=_preflight_ok, env={}).run()
    assert profile.is_file()
    benches = [c for c in runner.calls if "--out-prefix" in c and "--host-lead" in c]
    assert len(benches) == 8 and all(c[c.index("--host-lead") + 1] == "auto" for c in benches)


def test_log_gate_counts_host_bound_cells(tmp_path: Path):
    log = tmp_path / "main.log"
    log.write_text("# 2026-11-09T00:00:00Z $ python -m bench\nHOSTBOUND a host_launch=1us queued_gpu_work=0.5us\n[q/grid] K=1\nALL DONE\n")
    gate = gates.log_gate(log, GateThresholds())
    assert gate.passed and gate.detail["host_bound_cells"] == 1 and "host_bound_abort" not in gate.detail
