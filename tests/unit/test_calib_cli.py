"""``moeving-calibrate`` sub-commands that run without a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moeving.calib.cli import main
from moeving.calib.rebuild import default_data_dir
from moeving.evaluator import Platform
from moeving.evaluator.compute.fused_wave import card_profile_path

DATA = default_data_dir()
CASES = DATA.parent / "pcie_rtx3090" / "phase_cases_w4_20260729.json"


def test_help_of_every_subcommand(capsys):
    for argv in (["--help"], ["nvlink-box", "--help"], ["compute", "--help"], ["fabric", "--help"], ["fabric", "nvlink", "--help"], ["fabric", "pcie", "--help"], ["topology", "--help"], ["topology", "graph", "--help"]):
        with pytest.raises(SystemExit) as info:
            main(argv)
        assert info.value.code == 0, argv
        assert "usage" in capsys.readouterr().out.lower()


def test_rebuild_and_validate(tmp_path: Path, capsys):
    assert main(["rebuild", "--out", str(tmp_path / "cards"), "--cards", "rtx5090"]) == 0
    fresh = json.loads((tmp_path / "cards" / "rtx5090.json").read_text())
    assert fresh == json.loads(card_profile_path("rtx5090").read_text())
    code = main(["validate", "--card", "rtx5090", "--profile", str(tmp_path / "cards" / "rtx5090.json"), "--results", str(DATA / "results"), "--ks", "32"])
    assert code == 0
    out = capsys.readouterr().out
    verdict = json.loads(out[out.index("{"):])
    assert verdict["passed"] and verdict["stats"][0]["n"] == 118


def test_fabric_nvlink_fit_writes_a_loadable_platform(tmp_path: Path):
    files = sorted(str(p) for p in (Path(Platform.load("a100_sxm_8x").provenance["calibration"]).parent if False else card_profile_path("a100").parents[1] / "nvlink_a100").glob("microcalibration_*.json"))
    out = tmp_path / "my_a100.json"
    assert main(["fabric", "nvlink", "--calibration", *files, "--card", "a100", "--card-profile", "cards/a100.json", "--name", "my_a100", "--output", str(out)]) == 0
    platform = Platform.load(out)
    assert platform.kind == "nvlink_endpoint"
    assert platform.provenance["fabric"]["multi_endpoint_bytes_per_ns"] == pytest.approx(230.166815064445)
    packaged = Platform.load("a100_sxm_8x")
    assert platform.provenance["fabric"] == packaged.provenance["fabric"]


def test_topology_graph_fit_platform_chain(tmp_path: Path, capsys):
    graph = tmp_path / "w4.json"
    assert main(["topology", "graph", "host_staging", "--world", "4", "--output", str(graph)]) == 0
    fitted = tmp_path / "w4_fitted.json"
    report = tmp_path / "w4_report.json"
    assert main(["topology", "fit", "--graph", str(graph), "--cases", str(CASES), "--output", str(fitted), "--report", str(report)]) == 0
    spec = json.loads(fitted.read_text())
    assert spec["classes"]["host_shm"]["capacity_bytes_per_ns"] == 19.183346345154888
    assert json.loads(report.read_text())["classes"][0]["bound"] == "two-sided"
    assert main(["topology", "validate", "--graph", str(fitted), "--cases", str(CASES)]) == 0
    assert "heldout/all" in capsys.readouterr().out
    platform = tmp_path / "w4_platform.json"
    assert main(["topology", "platform", "--graph", str(fitted), "--card", "rtx3090", "--card-profile", "cards/rtx3090.json", "--name", "w4_box", "--output", str(platform)]) == 0
    loaded = Platform.load(platform)
    assert loaded.kind == "resource_graph_wpf" and loaded.world_size == 4
    assert loaded.scorer("qwen235b").provenance["graph"]["name"] == "host_staging"


def test_topology_export_matches_packaged_platform(tmp_path: Path):
    out = tmp_path / "pcie.json"
    assert main(["topology", "export", "--platform", "rtx3090_pcie_8x", "--output", str(out)]) == 0
    spec = json.loads(out.read_text())
    assert spec["world"] == 8 and spec["node_by_rank"] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert spec["resources"]["pcie/gpu_tx/0"]["ports"] == [{"kind": "tx", "rank": 0}]


def test_unknown_extra_arguments_are_rejected():
    with pytest.raises(SystemExit):
        main(["rebuild", "--bogus"])
