"""``moeving-calibrate nvlink-box``: the machine-level stage machine, on fakes.

GPU programs are replaced by a runner that copies shipped measurements: the
A100 microcalibration files for the captures and the A100 bench results for
the compute campaign.  Every CPU stage (fits, platform JSON, load check,
report, archive) runs for real.
"""

from __future__ import annotations

import json
import shutil
import tarfile
import threading
from pathlib import Path

import pytest

from moeving.calib import box
from moeving.calib.box import STAGES, BoxCalibration, BoxConfig, BoxError
from moeving.calib.cli import main
from moeving.calib.compute.campaign import BENCH_MODULE, CampaignConfig
from moeving.calib.occupancy import CardWatch
from moeving.evaluator import Platform
from moeving.evaluator.platform import PROFILE_ROOT, fit_nvlink_fabric
from tests.unit.test_calib_campaign import FakeRunner, Neighbour, _preflight_ok

pytest.importorskip("scipy")

A100_RUNS = sorted((PROFILE_ROOT / "nvlink_a100").glob("microcalibration_*.json"))


class BoxRunner:
    """Captures copy a shipped A100 run; benches go to the campaign's fake runner."""

    def __init__(self, fail_capture: int | None = None):
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.captures = 0
        self.fail_capture = fail_capture
        self.campaign = FakeRunner()

    def __call__(self, argv, log_path: Path, env) -> int:
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        self.envs.append(dict(env))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if box.CAPTURE_MODULE in argv:
            self.captures += 1
            if self.captures == self.fail_capture:
                log_path.write_text("error: NCCL\n")
                return 2
            shutil.copy2(A100_RUNS[(self.captures - 1) % len(A100_RUNS)], argv[argv.index("--output") + 1])
            log_path.write_text("captured\n")
            return 0
        if BENCH_MODULE in argv and Path(argv[argv.index("--out-prefix") + 1]).parent.name == "smoke":
            log_path.write_text("META {}\nALL DONE\n")
            return 0
        return self.campaign(argv, log_path, env)


def _inventory(cards: int = 8, *, foreign: int = 0, classes: dict | None = None, names: list[str] | None = None):
    names = names or ["NVIDIA A100-SXM4-80GB"] * cards

    def inventory() -> dict:
        return {
            "gpus": [{"index": str(i), "name": names[i], "driver_version": "570.86.15", "uuid_token": f"token{i}"} for i in range(cards)],
            "foreign_processes": foreign,
            "foreign_process_names": ["python"] * foreign,
            "gpu_link_classes": {"NV12": cards * (cards - 1)} if classes is None else classes,
            "nvlink": {"links_per_gpu": [12] * cards, "links_by_state": {"25 GB/s": 12 * cards}},
            "cpu": {"model": "test cpu", "sockets": "2"},
        }

    return inventory


def _box(out: Path, runner: BoxRunner, inventory=None, **overrides) -> BoxCalibration:
    compute = CampaignConfig(out=out / "compute", card="a100", python="python-with-vllm", settle_seconds=1.0)
    config = BoxConfig(out=out, card="a100", compute=compute, **overrides)
    return BoxCalibration(config, runner=runner, inventory_fn=inventory or _inventory(), compute_preflight_fn=_preflight_ok, env={})


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory):
    out = tmp_path_factory.mktemp("machine") / "a100box"
    runner = BoxRunner()
    calibration = _box(out, runner)
    platform_path = calibration.run()
    return out, runner, calibration, platform_path


def test_every_stage_finishes_and_the_platform_loads(finished):
    out, runner, calibration, platform_path = finished
    state = json.loads((out / "box.json").read_text())
    assert [state["stages"][s]["status"] for s in STAGES] == ["done"] * len(STAGES) and state["status"] == "done"
    assert platform_path == out / "a100_nvlink_8x.json"
    spec = json.loads(platform_path.read_text())
    assert spec["kind"] == "nvlink_endpoint" and spec["world_size"] == 8 and spec["card"] == "a100"
    # the captures are the shipped A100 runs, so the fit is the shipped A100 fabric
    assert spec["fabric"] == pytest.approx(fit_nvlink_fabric(A100_RUNS))
    assert state["stages"]["fabric"]["notes"]["warnings"] == []
    platform = Platform.load(platform_path)
    assert platform.kind == "nvlink_endpoint"
    check = json.loads((out / "check.json").read_text())
    assert check["step"]["model"] == "qwen235b" and check["step"]["block_ms"] > 0 and check["step"]["round_robin_ms"] > 0
    assert set(check["unseen_captures"]) == {"holdout_large", "recheck"}
    # the largest message is what tests the fitted rate; a recheck that is one of the fitted runs sits on the lines
    largest = check["unseen_captures"]["recheck"]["largest_message"]
    assert set(largest) == {"uniform", "receive_hot"} and all(v["rows_per_edge"] == 512 and abs(v["error_pct"]) < 10 for v in largest.values())
    drift = json.loads((out / "box.json").read_text())["stages"]["recheck"]["notes"]["largest_message_time_drift_pct"]
    assert set(drift) == {"uniform", "receive_hot"} and all(abs(v) < 15 for v in drift.values())


def test_gpu_programs_and_their_order(finished):
    out, runner, calibration, _ = finished
    captures = [c for c in runner.calls if box.CAPTURE_MODULE in c]
    # smoke, three fitted runs, the large-message capture, the recheck
    assert len(captures) == 6
    assert all(c[0] == "python-with-vllm" and c[1:3] == ["-m", "torch.distributed.run"] and "--nproc_per_node=8" in c for c in captures)
    assert [Path(c[c.index("--output") + 1]).name for c in captures] == ["fabric.json", "microcalibration_1.json", "microcalibration_2.json", "microcalibration_3.json", "holdout_large.json", "recheck.json"]
    assert captures[4][captures[4].index("--fabric-rows") + 1] == "1024,2048,4096"
    # the fabric runs before the campaign: it is the stage that needs every card idle
    first_campaign_bench = next(i for i, c in enumerate(runner.calls) if BENCH_MODULE in c and "compute" in c[c.index("--out-prefix") + 1])
    assert runner.calls.index(captures[4]) < first_campaign_bench < runner.calls.index(captures[5])
    # captures see every card; the benches see one
    assert all("CUDA_VISIBLE_DEVICES" not in env for c, env in zip(runner.calls, runner.envs, strict=True) if box.CAPTURE_MODULE in c)
    assert all(env["CUDA_VISIBLE_DEVICES"] == "0" for c, env in zip(runner.calls, runner.envs, strict=True) if BENCH_MODULE in c)
    assert all(env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" for env in runner.envs)


def test_the_directory_is_portable_and_publishable(finished, tmp_path: Path):
    out, _, _, platform_path = finished
    spec = json.loads(platform_path.read_text())
    assert spec["card_profile"] == "compute/a100.json"
    assert spec["fabric_calibration"] == [f"fabric/microcalibration_{i}.json" for i in (1, 2, 3)]
    for name in ("a100_nvlink_8x.json", "receipt.json", "check.json", "BOX_REPORT.md", "compute/a100.json"):
        assert str(out.parent) not in (out / name).read_text(), name
    moved = tmp_path / "elsewhere"
    shutil.copytree(out, moved)
    assert Platform.load(moved / "a100_nvlink_8x.json").spec["fabric"] == Platform.load(platform_path).spec["fabric"]
    archive = out.parent / "a100box.tar.gz"
    digest = (out.parent / "a100box.tar.gz.sha256").read_text().split()[0]
    assert json.loads((out / "box.json").read_text())["stages"]["archive"]["notes"]["sha256"] == digest
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert "a100box/a100_nvlink_8x.json" in names and "a100box/compute/a100.json" in names and "a100box/fabric/recheck.json" in names


def test_nothing_outside_the_logs_names_this_machine(finished):
    out, _, _, _ = finished
    private = str(out.parent)
    leaking = [str(path.relative_to(out)) for path in sorted(out.rglob("*")) if path.is_file() and "logs" not in path.relative_to(out).parts and private in path.read_text(errors="replace")]
    assert leaking == []
    state = json.loads((out / "compute" / "campaign.json").read_text())
    assert state["config"]["out"] == "compute" and state["config"]["python"] == "python-with-vllm"


def test_report_names_the_numbers(finished):
    out, _, _, _ = finished
    report = (out / "BOX_REPORT.md").read_text()
    assert "status: done" in report and "8 x NVIDIA A100-SXM4-80GB" in report
    assert "endpoint 230.17 B/ns" in report and "## Compute" in report and "holdout_large" in report


def test_a_second_run_does_nothing(finished):
    out, runner, _, platform_path = finished
    calls = len(runner.calls)
    assert _box(out, runner).run() == platform_path and len(runner.calls) == calls


def test_a_failed_capture_stops_and_resumes_without_repeating(tmp_path: Path):
    out = tmp_path / "box"
    runner = BoxRunner(fail_capture=3)  # smoke, run 1, then run 2 fails
    with pytest.raises(BoxError, match="fabric capture failed"):
        _box(out, runner, stages=("receipt", "smoke", "fabric")).run()
    state = json.loads((out / "box.json").read_text())
    assert state["status"] == "failed" and state["stages"]["fabric"]["status"] == "failed" and state["stages"]["smoke"]["status"] == "done"
    assert "FAILED at fabric" in (out / "BOX_REPORT.md").read_text()
    assert (out / "fabric" / "microcalibration_1.json").is_file() and not (out / "fabric" / "microcalibration_2.json").exists()
    before = runner.captures
    assert _box(out, runner, stages=("receipt", "smoke", "fabric")).run() is None
    # runs 2 and 3 and the large-message capture; the smoke and run 1 are not repeated
    assert runner.captures - before == 3
    state = json.loads((out / "box.json").read_text())
    assert state["stages"]["fabric"]["status"] == "done" and state["status"] == "partial"
    assert state["stages"]["compute"]["status"] == "pending"


def test_a_campaign_stopped_after_measuring_leaves_nothing_that_needs_the_machine(tmp_path: Path):
    from moeving.calib.compute.gates import GateThresholds
    from moeving.calib.compute.validate_dense import DenseGate

    out = tmp_path / "box"
    runner = BoxRunner()
    strict = CampaignConfig(out=out / "compute", card="a100", python="python-with-vllm", settle_seconds=1.0, thresholds=GateThresholds(dense=DenseGate(median_pct=0.5, p90_pct=1.0)))
    first = BoxCalibration(BoxConfig(out=out, card="a100", compute=strict), runner=runner, inventory_fn=_inventory(), compute_preflight_fn=_preflight_ok, env={})
    with pytest.raises(BoxError, match="measurements are complete.*capture after the campaign was taken"):
        first.run()
    assert (out / "fabric" / "recheck.json").is_file() and (out / "compute" / "a100.unverified.json").is_file()
    gpu_programs = len(runner.calls)

    # the remaining stages run where there is no card at all: nvidia-smi is not even there
    def no_nvidia_smi() -> dict:
        raise FileNotFoundError("nvidia-smi")

    relaxed = CampaignConfig(out=out / "compute", card="a100", python="python-with-vllm", settle_seconds=1.0)
    second = BoxCalibration(BoxConfig(out=out, card="a100", compute=relaxed), runner=runner, inventory_fn=no_nvidia_smi, compute_preflight_fn=_preflight_ok, env={})
    platform_path = second.run()
    assert platform_path is not None and Platform.load(platform_path).kind == "nvlink_endpoint"
    assert len(runner.calls) == gpu_programs  # no GPU program was started
    assert json.loads((out / "box.json").read_text())["status"] == "done"


def test_a_busy_machine_is_refused_unless_allowed(tmp_path: Path):
    with pytest.raises(BoxError, match="other compute process"):
        _box(tmp_path / "busy", BoxRunner(), _inventory(foreign=2), stages=("receipt",)).run()
    allowed = _box(tmp_path / "shared", BoxRunner(), _inventory(foreign=2), stages=("receipt",), allow_shared_gpu=True)
    allowed.run()
    receipt = json.loads((tmp_path / "shared" / "receipt.json").read_text())
    assert any("not calibration grade" in w for w in receipt["warnings"])


def test_a_machine_that_becomes_busy_stops_before_the_next_gpu_stage(tmp_path: Path):
    state = {"calls": 0}

    def inventory() -> dict:
        state["calls"] += 1
        return _inventory(foreign=0 if state["calls"] == 1 else 1)()

    runner = BoxRunner()
    with pytest.raises(BoxError, match="the smoke run needs them idle"):
        _box(tmp_path / "box", runner, inventory, stages=("receipt", "smoke")).run()
    assert runner.calls == []


def test_a_visitor_during_a_stage_is_put_on_record(tmp_path: Path):
    state = {"calls": 0}

    def inventory() -> dict:
        state["calls"] += 1
        # receipt, smoke, four captures see an idle machine; the look after the fabric stage does not
        return _inventory(foreign=1 if state["calls"] == 8 else 0)()

    out = tmp_path / "box"
    _box(out, BoxRunner(), inventory, stages=("receipt", "smoke", "fabric")).run()
    notes = json.loads((out / "box.json").read_text())["stages"]["fabric"]["notes"]
    assert notes["foreign_processes_after"] == 1
    assert "did not stay idle" in (out / "BOX_REPORT.md").read_text()


def test_nvlink_cards_with_a_host_staged_rate_are_flagged(tmp_path: Path):
    class SlowRunner(BoxRunner):
        def __call__(self, argv, log_path: Path, env) -> int:
            code = super().__call__(argv, log_path, env)
            argv = [str(a) for a in argv]
            if box.CAPTURE_MODULE in argv:  # the same traffic, twenty times slower: host memory, not the links
                path = Path(argv[argv.index("--output") + 1])
                payload = json.loads(path.read_text())
                for sample in payload["fabric"]["samples"]:
                    sample["rank_max_ms"] *= 20
                path.write_text(json.dumps(payload))
            return code

    out = tmp_path / "box"
    _box(out, SlowRunner(), stages=("receipt", "smoke", "fabric")).run()
    notes = json.loads((out / "box.json").read_text())["stages"]["fabric"]["notes"]
    assert notes["fit"]["multi_endpoint_bytes_per_ns"] < 50 and any("not on the NVLink path" in w for w in notes["warnings"])
    assert "not on the NVLink path" in (out / "BOX_REPORT.md").read_text()


def test_receipt_refuses_what_one_profile_cannot_describe(tmp_path: Path):
    mixed = _inventory(names=["NVIDIA H200"] * 7 + ["NVIDIA H100 80GB HBM3"])
    with pytest.raises(BoxError, match="visible cards differ"):
        _box(tmp_path / "mixed", BoxRunner(), mixed, stages=("receipt",)).run()
    with pytest.raises(BoxError, match="at least three cards"):
        _box(tmp_path / "two", BoxRunner(), _inventory(2), stages=("receipt",)).run()
    with pytest.raises(BoxError, match="exceeds the 4 visible cards"):
        _box(tmp_path / "world", BoxRunner(), _inventory(4), stages=("receipt",), world=8).run()


def test_receipt_refuses_partitioned_cards_and_flags_capped_ones(tmp_path: Path):
    def with_field(**fields):
        def inventory() -> dict:
            base = _inventory()()
            base["gpus"][3].update(fields)
            return base

        return inventory

    with pytest.raises(BoxError, match="MIG is enabled on card"):
        _box(tmp_path / "mig", BoxRunner(), with_field(mig_mode_current="Enabled"), stages=("receipt",)).run()
    _box(tmp_path / "cap", BoxRunner(), with_field(power_limit="450.00 W", power_default_limit="700.00 W"), stages=("receipt",)).run()
    receipt = json.loads((tmp_path / "cap" / "receipt.json").read_text())
    assert any("below their default power limit" in w and "'3'" in w for w in receipt["warnings"])


def test_receipt_flags_a_machine_without_nvlink(tmp_path: Path):
    pcie = _inventory(classes={"PXB": 20, "SYS": 32, "PIX": 4})
    _box(tmp_path / "pcie", BoxRunner(), pcie, stages=("receipt",)).run()
    receipt = json.loads((tmp_path / "pcie" / "receipt.json").read_text())
    assert any("not NVLink only" in w for w in receipt["warnings"])
    assert "WARNING" in (tmp_path / "pcie" / "BOX_REPORT.md").read_text()


def test_config_validation(tmp_path: Path):
    compute = CampaignConfig(out=tmp_path / "c", python="python")
    with pytest.raises(ValueError, match="unknown stages"):
        BoxConfig(out=tmp_path, card="h200", compute=compute, stages=("receipt", "nope"))
    with pytest.raises(ValueError, match="card id"):
        BoxConfig(out=tmp_path, card="NVIDIA H200", compute=compute)
    config = BoxConfig(out=tmp_path / "x", card="h200", compute=compute)
    assert config.compute.card == "h200" and config.compute.out == tmp_path / "x" / "compute"


NVLINK_STATUS = (
    "GPU 0: NVIDIA H200 (UUID: GPU-8d0697b4-b30a-96b9-1bb0-1b8f9fa655f4)\n"
    "\t Link 0: 26.562 GB/s\n\t Link 1: 26.562 GB/s\n\t Link 2: <inactive>\n"
    "GPU 1: NVIDIA H200 (UUID: GPU-1f2e3d4c-b30a-96b9-1bb0-1b8f9fa655f4)\n"
    "\t Link 0: 26.562 GB/s\n\t Link 1: 26.562 GB/s\n"
)


def test_machine_inventory_keeps_no_serials(monkeypatch: pytest.MonkeyPatch):
    uuids = ["GPU-8d0697b4-b30a-96b9-1bb0-1b8f9fa655f4", "GPU-1f2e3d4c-b30a-96b9-1bb0-1b8f9fa655f4"]

    def fake_smi(args, timeout: float = 30.0) -> str:
        args = [str(a) for a in args]
        if any(a.startswith("--query-gpu") for a in args):
            return "".join(f"{i}, NVIDIA H200, 570.86.15, 143771 MiB, 700.00 W, 700.00 W, 1980 MHz, Enabled, Disabled, Enabled, 9.0, {u}\n" for i, u in enumerate(uuids))
        if any(a.startswith("--query-compute-apps") for a in args):
            return f"{uuids[1]}, 4242, 1034 MiB, /home/someone/env/bin/python\nGPU-not-visible, 7, 10 MiB, python\n"
        if args[:1] == ["topo"]:
            return "\t\x1b[4mGPU0\tGPU1\tCPU Affinity\x1b[0m\nGPU0\t X \tNV18\t0-31\nGPU1\tNV18\t X \t0-31\n"
        return NVLINK_STATUS

    monkeypatch.setattr(box, "_smi", fake_smi)
    inventory = box.machine_inventory({})
    text = json.dumps(inventory)
    assert all(u not in text for u in uuids) and "/home/someone" not in text
    assert [g["name"] for g in inventory["gpus"]] == ["NVIDIA H200"] * 2 and inventory["gpus"][0]["compute_cap"] == "9.0"
    assert inventory["foreign_processes"] == 1 and inventory["foreign_process_names"] == ["python"]
    assert inventory["gpu_link_classes"] == {"NV18": 2}
    assert inventory["nvlink"] == {"links_per_gpu": [3, 2], "links_by_state": {"26.562 GB/s": 4, "<inactive>": 1}}


def test_parse_lscpu():
    text = "Architecture:            x86_64\nModel name:              Intel(R) Xeon(R) Platinum 8480+\nSocket(s):               2\nCore(s) per socket:      56\nThread(s) per core:      2\nNUMA node(s):            2\n"
    assert box.parse_lscpu(text) == {"model": "Intel(R) Xeon(R) Platinum 8480+", "sockets": "2", "cores_per_socket": "56", "threads_per_core": "2", "numa_nodes": "2"}


def test_command_line_help_and_bad_arguments(capsys: pytest.CaptureFixture[str], tmp_path: Path):
    with pytest.raises(SystemExit) as info:
        main(["nvlink-box", "--help"])
    assert info.value.code == 0 and "resumable" in capsys.readouterr().out
    assert main(["nvlink-box", "--out", str(tmp_path / "x"), "--card", "h200", "--only", "receipt,bogus"]) == 2
    assert "unknown stages" in capsys.readouterr().err


class SharedCaptureRunner(BoxRunner):
    """Another job lands on a card during one capture; the watch stops the capture."""

    def __init__(self, capture: int, neighbour: Neighbour):
        super().__init__()
        self.shared_capture = capture
        self.neighbour = neighbour
        self.stopped = threading.Event()

    def __call__(self, argv, log_path: Path, env) -> int:
        code = super().__call__(argv, log_path, env)
        if box.CAPTURE_MODULE in [str(a) for a in argv] and self.captures == self.shared_capture:
            self.neighbour.present = True
            assert self.stopped.wait(5), "the watch did not stop the capture"
            self.neighbour.present = False
            return -15
        return code

    def terminate(self) -> None:
        self.stopped.set()


def test_another_job_during_a_capture_stops_it_and_the_file_is_not_kept(tmp_path: Path):
    out = tmp_path / "box"
    neighbour = Neighbour()
    runner = SharedCaptureRunner(2, neighbour)  # capture 1 is the smoke's, 2 the first fitted run

    def make() -> BoxCalibration:
        compute = CampaignConfig(out=out / "compute", card="a100", python="python-with-vllm", settle_seconds=1.0)
        watch = CardWatch(None, log=out / "occupancy.jsonl", interval=0.01, idle_pause=0.0, reader=neighbour, own_pids=lambda: {100}, resolves=lambda pid: True)
        return BoxCalibration(BoxConfig(out=out, card="a100", compute=compute), runner=runner, inventory_fn=_inventory(), compute_preflight_fn=_preflight_ok, env={}, watch=watch)

    with pytest.raises(BoxError, match=r"another compute process appeared on a visible card during the capture microcalibration_1.json \(card 0: train.py\)"):
        make().run()
    assert not (out / "fabric" / "microcalibration_1.json").exists()
    state = json.loads((out / "box.json").read_text())
    assert state["stages"]["fabric"]["status"] == "failed" and len(state["card_watch"]["sightings"]) == 1
    # run again once the machine is idle
    assert make().run() == out / "a100_nvlink_8x.json"
    assert json.loads((out / "box.json").read_text())["status"] == "done"
    report = (out / "BOX_REPORT.md").read_text()
    assert "stopped by another job 1 time(s)" in report and "somebody" not in report
