"""PCIe fabric calibration chain: extraction, host-rate fit, NUMA ordering, capture catalog."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from moeving.calib.fabric import nsys_extract, numa, pcie_capture, pcie_fit
from moeving.calib.platform_json import validate_platform_spec

REPO = Path(__file__).resolve().parents[2]
SHIPPED_CASES = REPO / "calib" / "data" / "pcie_rtx3090" / "phase_cases_w4_20260729.json"
PAPER_HOST_BYTES_PER_NS = 19.183346345154888


# ------------------------------------------------------------------------- fit


def test_shipped_cases_document_is_well_formed() -> None:
    document = nsys_extract.load_cases_document(SHIPPED_CASES)
    assert document["world"] == 4 and document["row_bytes"] == 8192
    assert len(document["cases"]) == 16
    splits = {case["split"] for case in document["cases"]}
    assert splits == {"calibration", "heldout"}
    text = SHIPPED_CASES.read_text(encoding="utf-8")
    assert "/data/" not in text and "@" not in text


def test_fit_reproduces_paper_host_rate_bit_for_bit() -> None:
    cases = pcie_fit.load_cases(SHIPPED_CASES)
    builder, name = pcie_fit.graph_builder_for(cases.world)
    assert name == "host_shm_single_domain"
    result = pcie_fit.fit_shared_host_bandwidth(cases, graph_builder=builder, graph_name=name)
    assert result.host_bytes_per_ns == PAPER_HOST_BYTES_PER_NS
    assert result.endpoint_bytes_per_ns == 25.0
    assert pcie_fit.fit_cases(cases).host_bytes_per_ns == PAPER_HOST_BYTES_PER_NS


def test_fit_reports_held_out_accuracy() -> None:
    cases = pcie_fit.load_cases(SHIPPED_CASES)
    result = pcie_fit.fit_cases(cases)
    assert len(result.rows) == 16
    assert result.calibration_case_ids == (
        "BAL/dispatch",
        "BAL/combine",
        "BAL_CONTROL/dispatch",
        "BAL_CONTROL/combine",
    )
    heldout = result.summary_row("heldout", "all")
    assert heldout["case_count"] == 12
    assert 0.0 < heldout["median_re"] < heldout["p90_re"] <= heldout["max_re"] < 1.0
    calibration = result.summary_row("calibration", "all")
    assert calibration["case_count"] == 4
    assert result.search["rounds"][-1]["winner"] == PAPER_HOST_BYTES_PER_NS
    assert all(row["predicted_ns"] > 0 for row in result.rows)


def test_numa_graph_family_for_two_domains() -> None:
    builder, name = pcie_fit.graph_builder_for(8, (0, 0, 0, 0, 1, 1, 1, 1))
    assert name == "host_shm_numa"
    model = builder(PAPER_HOST_BYTES_PER_NS, 25.0)
    case = pcie_fit.PhaseCase(
        id="synthetic/dispatch",
        scenario="synthetic",
        phase="dispatch",
        split="calibration",
        rows_sr=tuple(tuple(0 if s == d else 64 for d in range(8)) for s in range(8)),
        release_ns_r=tuple(float(1000 * r) for r in range(8)),
        actual_ns=1.0,
    )
    assert pcie_fit.predict_case(model, case, 8192) > 7000.0
    with pytest.raises(ValueError):
        pcie_fit.graph_builder_for(8, (0, 1))


# ------------------------------------------------------------------ platform spec


def test_platform_spec_round_trip(tmp_path: Path) -> None:
    spec = pcie_fit.build_platform_spec(
        name="my_pcie_box",
        card="rtx3090",
        card_profile="cards/rtx3090.json",
        node_by_rank=(0, 0, 0, 0, 1, 1, 1, 1),
        host_bytes_per_ns=PAPER_HOST_BYTES_PER_NS,
    )
    validated = validate_platform_spec(spec)
    assert validated["kind"] == "pcie_numa_wpf" and validated["world_size"] == 8
    target = pcie_fit.write_platform(tmp_path / "my_pcie_box.json", spec, provenance={"note": "test"})
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["schema"] == "moeving-platform-v1"
    assert payload["node_by_rank"] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert payload["host_bytes_per_ns"] == PAPER_HOST_BYTES_PER_NS
    assert payload["provenance"]["generator"] == pcie_fit.GENERATOR
    assert payload["provenance"]["note"] == "test"
    with pytest.raises(ValueError):
        pcie_fit.build_platform_spec(
            name="bad",
            card="rtx3090",
            card_profile="cards/rtx3090.json",
            node_by_rank=(0, 1),
            host_bytes_per_ns=1.0,
            world_size=4,
        )


def test_fit_cli_writes_platform_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "box.json"
    report = tmp_path / "report.json"
    code = pcie_fit.main(
        [
            "--cases",
            str(SHIPPED_CASES),
            "--node-by-rank",
            "0,0,0,0,1,1,1,1",
            "--card",
            "rtx3090",
            "--card-profile",
            "cards/rtx3090.json",
            "--name",
            "box",
            "--output",
            str(output),
            "--report",
            str(report),
        ]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["host_bytes_per_ns"] == PAPER_HOST_BYTES_PER_NS
    assert payload["world_size"] == 8 and payload["solver"] == "exact"
    assert payload["provenance"]["fit"]["graph"] == "host_shm_single_domain"
    assert payload["provenance"]["phase_cases"]["path"] == SHIPPED_CASES.name
    assert json.loads(report.read_text(encoding="utf-8"))["host_bytes_per_ns"] == PAPER_HOST_BYTES_PER_NS
    assert "held-out median RE" in capsys.readouterr().out


# ------------------------------------------------------------------------ numa


def _topo_two_nodes() -> str:
    header = "\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"
    rows = []
    for gpu in range(8):
        cells = []
        for other in range(8):
            if other == gpu:
                cells.append(" X ")
            elif other // 4 == gpu // 4:
                cells.append("PHB" if other // 2 != gpu // 2 else "PIX")
            else:
                cells.append("SYS")
        node = gpu // 4
        rows.append(f"GPU{gpu}\t" + "\t".join(cells) + f"\t{'0-31' if node == 0 else '32-63'}\t{node}\tN/A")
    return "\x1b[4m" + header + "\x1b[0m\n" + "\n".join(rows) + "\n\nLegend:\n  X = Self\n"


def _topo_one_node_two_switches() -> str:
    header = "\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"
    rows = []
    for gpu in range(4):
        cells = []
        for other in range(4):
            if other == gpu:
                cells.append(" X ")
            elif other // 2 == gpu // 2:
                cells.append("PIX")
            else:
                cells.append("PHB")
        rows.append(f"GPU{gpu}\t" + "\t".join(cells) + "\t0-15\t0\tN/A")
    return header + "\n" + "\n".join(rows) + "\n"


def test_numa_two_nodes_four_gpus_each() -> None:
    topo = _topo_two_nodes()
    assert numa.parse_topo(topo) == {gpu: gpu // 4 for gpu in range(8)}
    groups, basis = numa.domain_groups(topo)
    assert basis == "numa" and groups == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert numa.node_by_rank_for(groups) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert numa.cuda_visible_devices(groups) == "0,1,2,3,4,5,6,7"
    receipt = numa.build_receipt(topo)
    assert receipt["schema"] == numa.RECEIPT_SCHEMA and receipt["uniform_domains"]
    assert receipt["switch_groups"] == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_numa_single_node_falls_back_to_pix_switch_groups() -> None:
    topo = _topo_one_node_two_switches()
    groups, basis = numa.domain_groups(topo)
    assert basis == "pix_switch" and groups == [[0, 1], [2, 3]]
    assert numa.node_by_rank_for(groups) == [0, 0, 1, 1]


def test_numa_cli_reads_saved_topology(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    topo_file = tmp_path / "topo.txt"
    topo_file.write_text(_topo_two_nodes(), encoding="utf-8")
    receipt_file = tmp_path / "numa.json"
    assert numa.main(["--topo-file", str(topo_file), "--output", str(receipt_file), "--print-only"]) == 0
    assert capsys.readouterr().out.strip() == "0,1,2,3,4,5,6,7"
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    assert receipt["node_by_rank"] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert receipt["grouping_basis"] == "numa"


# ------------------------------------------------------------------ nsys extract


def _tid(process: int, thread: int) -> int:
    return (process << 24) | thread


def _build_capture(path: Path) -> dict[str, dict[str, dict[int, tuple[int, int]]]]:
    """Two ranks, one scenario, dispatch/combine, three trials; returns the truth."""

    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, eventType INTEGER, globalTid INTEGER,
                                  text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER,
                                                  correlationId INTEGER, nameId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, deviceId INTEGER,
                                                 correlationId INTEGER, globalPid INTEGER,
                                                 demangledName INTEGER, shortName INTEGER);
        """
    )
    connection.execute("INSERT INTO StringIds VALUES (1, 'ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)')")
    connection.execute("INSERT INTO StringIds VALUES (2, 'cudaLaunchKernel')")
    connection.execute("INSERT INTO StringIds VALUES (3, 'void at::native::elementwise_kernel')")
    truth: dict[str, dict[str, dict[int, tuple[int, int]]]] = {"dispatch": {}, "combine": {}}
    correlation = 100
    clock = 1_000_000
    for phase_index, phase in enumerate(("dispatch", "combine")):
        for trial in range(3):
            for rank in range(2):
                process = 500 + rank
                tid = _tid(process, 7)
                host_start = clock + phase_index * 10_000_000 + trial * 1_000_000 + rank * 10
                host_end = host_start + 500
                label = nsys_extract.phase_label("BAL", phase, trial, rank)
                connection.execute(
                    "INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, ?, NULL)",
                    (host_start, host_end, tid, label),
                )
                # the launch inside the range
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, 2)",
                    (host_start + 100, host_start + 120, tid, correlation),
                )
                # kernel executes later than the host range closed
                kernel_start = host_end + 5_000 + rank * 2_000 + trial * 300
                kernel_end = kernel_start + 40_000 + trial * 7_000 + rank * 100
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, 1, 1)",
                    (kernel_start, kernel_end, rank, correlation, process << 24),
                )
                truth[phase].setdefault(trial, {})[rank] = (kernel_start, kernel_end)
                correlation += 1
                # a decoy SendRecv launched outside every range (warm-up)
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, 2)",
                    (host_start - 900, host_start - 880, tid, correlation),
                )
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, 1, 1)",
                    (host_start + 150, host_start + 400, rank, correlation, process << 24),
                )
                correlation += 1
                # an unrelated kernel launched inside the range must be ignored by name
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, 2)",
                    (host_start + 200, host_start + 210, tid, correlation),
                )
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, 3, 3)",
                    (kernel_start - 100, kernel_start - 50, rank, correlation, process << 24),
                )
                correlation += 1
    connection.commit()
    connection.close()
    return truth


def test_nsys_extraction_joins_kernels_through_correlation_ids(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "capture.sqlite"
    truth = _build_capture(sqlite_path)
    envelopes = nsys_extract.extract_sendrecv_envelopes(sqlite_path)
    assert len(envelopes) == 2 * 3 * 2
    for env in envelopes:
        assert env.kernel_count == 1
        assert (env.start_ns, env.end_ns) == truth[env.phase][env.trial][env.rank]
        assert env.device == env.rank
    rows = [[0, 300], [200, 0]]
    document = nsys_extract.phase_cases_from_envelopes(
        envelopes,
        world=2,
        row_bytes=8192,
        rows_by_scenario={"BAL": rows},
        calibration_scenarios=("BAL",),
        provenance={"origin": "synthetic"},
    )
    assert document["schema"] == nsys_extract.CASES_SCHEMA
    assert [case["id"] for case in document["cases"]] == ["BAL/dispatch", "BAL/combine"]
    dispatch, combine = document["cases"]
    assert dispatch["rows_sr"] == rows and combine["rows_sr"] == [[0, 200], [300, 0]]
    # trial 1 has the median makespan of the three
    assert dispatch["trial"] == 1 and dispatch["trial_count"] == 3
    trial = truth["dispatch"][1]
    origin = min(start for start, _end in trial.values())
    assert dispatch["release_ns_r"] == [float(trial[0][0] - origin), float(trial[1][0] - origin)]
    assert dispatch["actual_ns"] == float(max(end for _start, end in trial.values()) - origin)
    assert dispatch["split"] == "calibration"
    # the document round-trips through the fit loader
    written = nsys_extract.write_cases(tmp_path / "cases.json", document)
    cases = pcie_fit.load_cases(written)
    assert cases.world == 2 and len(cases.cases) == 2
    assert nsys_extract.summarize_trials(document["cases"])["cases_with_trials"] == 2


def test_nsys_extraction_rejects_missing_ranges(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "empty.sqlite"
    connection = sqlite3.connect(sqlite_path)
    connection.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, eventType INTEGER, globalTid INTEGER,
                                  text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER,
                                                  correlationId INTEGER, nameId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, deviceId INTEGER,
                                                 correlationId INTEGER, globalPid INTEGER,
                                                 demangledName INTEGER, shortName INTEGER);
        """
    )
    connection.commit()
    connection.close()
    with pytest.raises(nsys_extract.NsysExtractError):
        nsys_extract.extract_sendrecv_envelopes(sqlite_path)


# ---------------------------------------------------------------------- capture


def test_capture_catalog_matrices() -> None:
    catalog = pcie_capture.scenario_catalog(4, 256, node_by_rank=[0, 0, 1, 1], stagger_us=100.0)
    assert set(catalog) == {
        "BAL",
        "BAL_CONTROL",
        "RECV_HOT",
        "SEND_HOT",
        "INTRA_DOMAIN",
        "CROSS_DOMAIN",
        "BAL_STAGGER",
        "RECV_HOT_STAGGER",
    }
    for name, definition in catalog.items():
        matrix = definition["rows_sr"]
        assert all(matrix[i][i] == 0 for i in range(4)), name
        assert len(definition["stagger_us_r"]) == 4
    assert catalog["BAL"]["split"] == "calibration" and catalog["RECV_HOT"]["split"] == "heldout"
    assert catalog["BAL"]["rows_sr"] == catalog["BAL_CONTROL"]["rows_sr"]
    hot = catalog["RECV_HOT"]["rows_sr"]
    assert all(sum(row) == 3 * 256 for row in hot)  # per-source volume preserved
    assert sum(hot[s][0] for s in range(4)) > sum(hot[s][1] for s in range(4))
    assert catalog["SEND_HOT"]["rows_sr"] == [[hot[d][s] for d in range(4)] for s in range(4)]
    assert catalog["INTRA_DOMAIN"]["rows_sr"] == [[0, 256, 0, 0], [256, 0, 0, 0], [0, 0, 0, 256], [0, 0, 256, 0]]
    assert catalog["CROSS_DOMAIN"]["rows_sr"] == [[0, 0, 256, 256], [0, 0, 256, 256], [256, 256, 0, 0], [256, 256, 0, 0]]
    assert catalog["BAL_STAGGER"]["stagger_us_r"] == [100.0, 100.0, 0.0, 0.0]
    single = pcie_capture.scenario_catalog(2, 8)
    assert "INTRA_DOMAIN" not in single and "CROSS_DOMAIN" not in single


def test_capture_catalog_only_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert pcie_capture.main(["--catalog-only", "--world", "4", "--rows", "64"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == pcie_capture.CAPTURE_SCHEMA and payload["world"] == 4
    assert payload["scenarios"]["BAL"]["rows_sr"][0][1] == 64
    assert pcie_capture.main(["--nsys-command", "cap", "--world", "8", "--trials", "3"]) == 0
    command = capsys.readouterr().out.strip()
    assert command.startswith("nsys profile --trace=cuda,nvtx")
    assert "-m torch.distributed.run --standalone --nproc_per_node=8 -m moeving.calib.fabric.pcie_capture" in command
    assert "--trials 3" in command and "--output cap.json" in command


def test_capture_rank_max_ledger() -> None:
    capture = {
        "event_ledger_ms": {
            "BAL": {"dispatch": [[1.0, 2.0], [1.5, 1.0], [0.5, 3.0]], "combine": [[1.0, 1.0]]}
        }
    }
    ledger = pcie_capture.rank_max_ledger(capture)
    assert ledger["BAL"]["dispatch"] == 2.0 * 1e6 and ledger["BAL"]["combine"] == 1.0 * 1e6


def test_nsys_command_strips_wrapper_options_and_uses_this_interpreter(capsys):
    import sys

    from moeving.calib.fabric.pcie_capture import main as capture_main
    from moeving.calib.fabric.pcie_capture import nsys_command, strip_option

    assert strip_option(["--world", "4", "--rows", "8", "--world=2", "x"], "--world") == ["--rows", "8", "x"]
    line = nsys_command("cap", 4, ["--rows", "8"])
    assert line.startswith("nsys profile") and "--export=sqlite" in line
    assert f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node=4 -m moeving.calib.fabric.pcie_capture --rows 8" in line
    assert capture_main(["--nsys-command", "cap", "--world", "4", "--rows", "256"]) == 0
    printed = capsys.readouterr().out.strip()
    assert " 4 " not in printed.split("pcie_capture")[1] and "--output cap.json" in printed
