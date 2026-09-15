"""NVLink fabric calibration chain: traffic matrices, fit, platform JSON."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from moeving.calib.fabric import nvlink, nvlink_capture
from moeving.evaluator.platform import PROFILE_ROOT, fit_nvlink_fabric

PACKAGED = sorted((PROFILE_ROOT / "nvlink_a100").glob("microcalibration_*.json"))
SRC_ROOT = Path(__file__).resolve().parents[2] / "src"


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("rows", [2, 8, 64, 512])
def test_uniform_matrix_is_all_pairs(world: int, rows: int) -> None:
    matrix = nvlink_capture.uniform_matrix(world, rows)
    assert matrix.shape == (world, world)
    assert np.all(np.diag(matrix) == 0)
    off = matrix[~np.eye(world, dtype=bool)]
    assert np.all(off == rows)
    summary = nvlink_capture.remote_summary(matrix, 8192)
    assert summary["total_remote_bytes"] == world * (world - 1) * rows * 8192
    assert summary["max_recv_remote_bytes"] == (world - 1) * rows * 8192
    assert summary["per_rank_send_rows"] == [(world - 1) * rows] * world


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("rows", [2, 8, 64, 512])
def test_receive_hot_keeps_totals_fanout_and_raises_max_receive(world: int, rows: int) -> None:
    uniform = nvlink_capture.uniform_matrix(world, rows)
    hot = nvlink_capture.receive_hot_matrix(world, rows)
    assert np.all(np.diag(hot) == 0)
    # same total bytes and the same outgoing volume per source
    assert hot.sum() == uniform.sum()
    assert np.array_equal(hot.sum(axis=1), uniform.sum(axis=1))
    # every source still talks to every peer (active-peer count unchanged)
    assert np.array_equal((hot > 0).sum(axis=1), (uniform > 0).sum(axis=1))
    # the target keeps a uniform fan-out and receives strictly more than in the uniform case
    assert np.all(hot[0, 1:] == rows)
    assert hot[:, 0].sum() > uniform[:, 0].sum()
    assert hot[1:, 0].max() == (world - 1) * rows - (world - 2)
    summary = nvlink_capture.remote_summary(hot, 8192)
    assert summary["max_recv_remote_bytes"] == int(hot.sum(axis=0).max()) * 8192


def test_receive_hot_rejects_two_ranks_and_single_rows() -> None:
    with pytest.raises(ValueError):
        nvlink_capture.receive_hot_matrix(2, 8)
    with pytest.raises(ValueError):
        nvlink_capture.receive_hot_matrix(4, 1)
    with pytest.raises(ValueError):
        nvlink_capture.check_case_plan(2, ("uniform", "receive_hot"), (2, 8))
    with pytest.raises(ValueError):
        nvlink_capture.check_case_plan(8, ("uniform", "receive_hot"), (1, 8))
    nvlink_capture.check_case_plan(2, ("uniform",), (1, 8))


def test_self_check_builds_every_case_without_torch() -> None:
    report = nvlink_capture.self_check(4, fabric_rows=(2, 8), hidden_size=4096)
    assert report["world_size"] == 4 and report["reference_row_bytes"] == 8192
    assert [(c["pattern"], c["rows_per_edge"]) for c in report["cases"]] == [
        ("uniform", 2),
        ("uniform", 8),
        ("receive_hot", 2),
        ("receive_hot", 8),
    ]
    # the command-line self-check must not pull torch in
    code = (
        "import runpy, sys\n"
        "sys.argv = ['nvlink_capture', '--self-check', '--world', '4', '--fabric-rows', '2,8']\n"
        "try:\n"
        "    runpy.run_module('moeving.calib.fabric.nvlink_capture', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code in (0, None), exc.code\n"
        "assert 'torch' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC_ROOT), "PATH": ""},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["world_size"] == 4 and len(payload["cases"]) == 4


def test_fit_reproduces_the_packaged_a100_numbers() -> None:
    assert len(PACKAGED) == 3
    direct = fit_nvlink_fabric(PACKAGED)
    fabric = nvlink.fit_from_files(PACKAGED)
    assert fabric == direct
    assert fabric["multi_endpoint_bytes_per_ns"] == pytest.approx(230.166815064445, rel=1e-9)
    assert fabric["multi_startup_ns"] == pytest.approx(176374.918200083, rel=1e-9)
    assert fabric["single_destination_rx_bytes_per_ns"] == pytest.approx(277.6991670340425, rel=1e-9)
    assert fabric["aggregate_bytes_per_ns"] == pytest.approx(8 * fabric["multi_endpoint_bytes_per_ns"], rel=1e-9)


def test_packaged_files_load_with_the_compatible_schema() -> None:
    for path in PACKAGED:
        payload = nvlink.load_calibration(path)
        counts = nvlink.sample_counts(payload["fabric"]["samples"])
        assert counts == {"uniform": 4, "receive_hot": 4}
        assert payload["runtime"]["world_size"] == 8


def test_uniform_only_fit_reuses_the_uniform_line() -> None:
    full = nvlink.fit_from_files(PACKAGED)
    uniform_only = nvlink.fit_from_files(PACKAGED, uniform_only=True)
    assert uniform_only["multi_endpoint_bytes_per_ns"] == pytest.approx(full["multi_endpoint_bytes_per_ns"], rel=1e-12)
    assert uniform_only["single_destination_rx_bytes_per_ns"] == pytest.approx(
        full["multi_endpoint_bytes_per_ns"], rel=1e-12
    )
    assert uniform_only["single_destination_startup_ns"] == pytest.approx(full["multi_startup_ns"], rel=1e-12)


def test_line_summary_reports_a_sensible_r2() -> None:
    samples = [s for s in nvlink.fabric_samples(PACKAGED) if s["pattern"] == "uniform"]
    summary = nvlink.line_summary(samples, "max_recv_remote_bytes")
    assert summary["samples"] == 12
    assert 0.0 < summary["r2"] <= 1.0
    assert summary["slope_ns_per_byte"] == pytest.approx(1.0 / 230.166815064445, rel=1e-6)


def test_build_and_write_platform_spec_round_trip(tmp_path: Path) -> None:
    spec = nvlink.build_platform_spec(
        name="my_a100_box",
        card="a100",
        card_profile="cards/a100.json",
        calibration_paths=PACKAGED,
        world_size=8,
    )
    assert spec["kind"] == "nvlink_endpoint"
    assert spec["fabric"] == nvlink.fit_from_files(PACKAGED)
    assert spec["fabric_calibration"] == [str(p) for p in PACKAGED]
    assert spec["provenance"]["fit"]["receive_hot_evidence"] is True
    assert spec["provenance"]["fit"]["uniform_samples"] == 12
    assert len(spec["provenance"]["calibration_files"]) == 3
    assert all(len(rec["sha256"]) == 64 for rec in spec["provenance"]["calibration_files"])

    target = nvlink.write_platform(tmp_path / "my_a100_box.json", spec)
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["schema"] == "moeving-platform-v1"
    assert written["kind"] == "nvlink_endpoint"
    assert written["world_size"] == 8
    assert written["card"] == "a100" and written["card_profile"] == "cards/a100.json"
    assert written["fabric"] == spec["fabric"]
    assert written["contract"] == {"phase_release": "rank_ready", "schedule": "settled"}
    assert written["provenance"]["generator"] == nvlink.GENERATOR
    assert "created_utc" in written["provenance"]
    assert written["provenance"]["fit"]["multi_endpoint_bytes_per_ns"] == pytest.approx(230.166815064445)


def test_world_size_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="world_size"):
        nvlink.build_platform_spec(
            name="x",
            card="a100",
            card_profile="cards/a100.json",
            calibration_paths=PACKAGED,
            world_size=4,
        )


def test_missing_receive_hot_needs_uniform_only(tmp_path: Path) -> None:
    payload = nvlink.load_calibration(PACKAGED[0])
    payload["fabric"]["samples"] = [s for s in payload["fabric"]["samples"] if s["pattern"] == "uniform"]
    path = tmp_path / "uniform.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="receive_hot"):
        nvlink.build_platform_spec(
            name="x", card="a100", card_profile="cards/a100.json", calibration_paths=[path], world_size=8
        )
    spec = nvlink.build_platform_spec(
        name="x",
        card="a100",
        card_profile="cards/a100.json",
        calibration_paths=[path],
        world_size=8,
        uniform_only=True,
    )
    assert spec["provenance"]["fit"]["receive_hot_evidence"] is False
    assert spec["fabric"]["single_destination_rx_bytes_per_ns"] == pytest.approx(
        spec["fabric"]["multi_endpoint_bytes_per_ns"]
    )


def test_bad_schema_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema": "something-else", "fabric": {"samples": []}}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        nvlink.load_calibration(path)


def test_command_line_writes_the_platform(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "box.json"
    code = nvlink.main(
        [
            "--calibration",
            *[str(p) for p in PACKAGED],
            "--card",
            "a100",
            "--card-profile",
            "cards/a100.json",
            "--name",
            "box",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    assert "230.167 B/ns" in capsys.readouterr().out
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["world_size"] == 8  # inferred from the files
    assert written["name"] == "box"
