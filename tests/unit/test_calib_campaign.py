"""The compute campaign stage machine, driven by a fake bench runner.

The fake runner "measures" by copying the shipped A100 results into the
campaign layout, so every CPU stage (gates, fit, export, dense validation,
report) runs for real on real data.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from moeving.calib.compute.campaign import (
    STAGES,
    Campaign,
    CampaignConfig,
    CampaignError,
    slugify_card,
)
from moeving.calib.compute.gates import GateResult, GateThresholds
from moeving.calib.compute.validate_dense import DenseGate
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
        self.fail_stage = fail_stage

    def __call__(self, argv, log_path: Path, env) -> int:
        argv = [str(a) for a in argv]
        self.calls.append(argv)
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
    assert state["stages"]["settle"]["notes"]["soak_seconds"] == 40  # 20 s settle -> 1.5x + 10
    # every bench was launched with the requested interpreter and the soak
    benches = [c for c in runner.calls if "moeving.calib.compute.gpu.bench_fused018" in c]
    assert len(benches) == 8 and all(c[0] == "python-with-vllm" and "--soak-seconds" in c and c[c.index("--soak-seconds") + 1] == "40.0" for c in benches)
    assert [c[c.index("--experiment") + 1] for c in benches] == ["main", "ratio", "k64", "main", "ratio", "k64", "dense", "main"]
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


def test_preflight_refuses_a_shared_gpu(tmp_path: Path):
    shared = GateResult("preflight", False, {"identity": {"name": "NVIDIA A100-SXM4-80GB"}, "foreign_processes": ["GPU-x, 4242, 1034 MiB, python"]})
    campaign = Campaign(_config(tmp_path), runner=FakeRunner(), preflight_fn=lambda: shared, env={})
    with pytest.raises(CampaignError, match="preflight"):
        campaign.run()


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
