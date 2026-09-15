"""Turn an Nsight Systems SQLite export of a PCIe phase capture into phase cases.

The capture side (:mod:`moeving.calib.fabric.pcie_capture`) runs one process per
rank and wraps the host-side enqueue of every measured phase in one NVTX range::

    moeving|<scenario>|<phase>|<trial>|<rank>

The extractor recovers, for every (scenario, phase, trial, rank), the GPU-side
envelope of the NCCL ``SendRecv`` kernel that implements the all-to-all, and
folds the trials into *phase cases*: the per-rank release vector (kernel start
minus the earliest kernel start of the phase) and the phase makespan (latest
kernel end minus the earliest start).  These cases are what the host-staging
bandwidth fit consumes.

Attribution discipline (inherited from the research extractor): a GPU kernel
belongs to a phase if and only if the CUDA runtime call that launched it (same
process, same ``correlationId``) started inside that phase's NVTX range on the
launching thread.  Timestamp containment is never used, because GPU work is
asynchronous and can execute long after its host range closed.

Only the Python standard library is required.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CASES_SCHEMA = "moeving-phase-cases-v1"
SENDRECV_KERNEL = "ncclDevKernel_SendRecv"
RANGE_PREFIX = "moeving"
CALIBRATION_SPLIT = "calibration"
HELDOUT_SPLIT = "heldout"

#: Label written by ``pcie_capture`` around each measured phase.
DEFAULT_RANGE_PATTERN = re.compile(
    r"^moeving\|(?P<scenario>[A-Za-z0-9_.\-]+)\|(?P<phase>dispatch|combine)"
    r"\|(?P<trial>\d+)\|(?P<rank>\d+)$"
)
#: Label family of the 2026-07 research campaign (one trial per capture).
LEGACY_RWIMB_PATTERN = re.compile(
    r"^rwimb\|scenario=(?P<scenario>[A-Za-z0-9_]+)\|round=\d+\|position=\d+\|step=\d+"
    r"\|rank=(?P<rank>\d+)\|stage=(?P<phase>dispatch|combine)_residence$"
)
LEGACY_CALIBRATION_SCENARIOS = ("BAL", "BAL_CONTROL")


class NsysExtractError(ValueError):
    """The SQLite export does not satisfy the capture contract."""


def phase_label(scenario: str, phase: str, trial: int, rank: int) -> str:
    """The NVTX text the capture pushes around one measured phase."""

    return f"{RANGE_PREFIX}|{scenario}|{phase}|{int(trial)}|{int(rank)}"


@dataclass(frozen=True)
class PhaseRange:
    """One NVTX range of the capture, resolved to its (scenario, phase, trial, rank)."""

    scenario: str
    phase: str
    trial: int
    rank: int
    process: int
    thread: int
    start_ns: int
    end_ns: int
    rowid: int


@dataclass(frozen=True)
class KernelEnvelope:
    """GPU envelope of the SendRecv kernel(s) of one rank inside one phase."""

    scenario: str
    phase: str
    trial: int
    rank: int
    device: int
    process: int
    start_ns: int
    end_ns: int
    kernel_count: int


# ----------------------------------------------------------------------------- sqlite


def open_readonly(path: str | Path) -> sqlite3.Connection:
    target = Path(path)
    if not target.is_file():
        raise NsysExtractError(f"SQLite export does not exist: {target}")
    connection = sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def _require_table(connection: sqlite3.Connection, name: str) -> None:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    if row is None:
        raise NsysExtractError(f"capture has no {name} table (was it exported with --trace=cuda,nvtx?)")


def _process_of(global_id: int) -> int:
    # Nsight packs the process id into the upper bits of globalTid / globalPid.
    return int(global_id) >> 24


def load_phase_ranges(
    connection: sqlite3.Connection, pattern: re.Pattern[str] = DEFAULT_RANGE_PATTERN
) -> list[PhaseRange]:
    """NVTX ranges whose text matches ``pattern`` (named groups scenario/phase/rank[/trial])."""

    _require_table(connection, "NVTX_EVENTS")
    _require_table(connection, "StringIds")
    rows = connection.execute(
        """
        SELECT n.rowid, n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
        FROM NVTX_EVENTS AS n
        LEFT JOIN StringIds AS s ON s.id = n.textId
        WHERE n.end IS NOT NULL
        ORDER BY n.start, n.end, n.rowid
        """
    )
    result: list[PhaseRange] = []
    for rowid, start, end, global_tid, label in rows:
        if label is None:
            continue
        match = pattern.fullmatch(str(label).lstrip(":"))
        if match is None:
            continue
        if global_tid is None:
            raise NsysExtractError(f"NVTX row {rowid} has no globalTid")
        groups = match.groupdict()
        start_ns, end_ns = int(start), int(end)
        if end_ns < start_ns:
            raise NsysExtractError(f"negative NVTX duration at rowid={rowid}")
        result.append(
            PhaseRange(
                scenario=str(groups["scenario"]),
                phase=str(groups["phase"]),
                trial=int(groups.get("trial") or 0),
                rank=int(groups["rank"]),
                process=_process_of(int(global_tid)),
                thread=int(global_tid),
                start_ns=start_ns,
                end_ns=end_ns,
                rowid=int(rowid),
            )
        )
    if not result:
        raise NsysExtractError("no phase NVTX ranges matched the capture pattern")
    seen: set[tuple[str, str, int, int]] = set()
    for row in result:
        key = (row.scenario, row.phase, row.trial, row.rank)
        if key in seen:
            raise NsysExtractError(f"duplicate phase range {key}")
        seen.add(key)
    return result


def load_runtime_calls(connection: sqlite3.Connection) -> list[tuple[int, int, int, int, int]]:
    """``(rowid, thread, correlationId, start_ns, end_ns)`` of every CUDA runtime call."""

    _require_table(connection, "CUPTI_ACTIVITY_KIND_RUNTIME")
    rows = connection.execute(
        """
        SELECT r.rowid, r.globalTid, r.correlationId, r.start, r.end
        FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        ORDER BY r.start, r.rowid
        """
    )
    result = []
    for rowid, global_tid, correlation, start, end in rows:
        if global_tid is None or correlation is None:
            continue
        result.append((int(rowid), int(global_tid), int(correlation), int(start), int(end)))
    return result


def load_kernels(
    connection: sqlite3.Connection, name_substring: str = SENDRECV_KERNEL
) -> list[tuple[int, int, int, int, int, int, str]]:
    """``(rowid, process, device, correlationId, start_ns, end_ns, name)`` of matching kernels."""

    _require_table(connection, "CUPTI_ACTIVITY_KIND_KERNEL")
    rows = connection.execute(
        """
        SELECT k.rowid, k.globalPid, k.deviceId, k.correlationId, k.start, k.end,
               COALESCE(d.value, s.value)
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        LEFT JOIN StringIds AS d ON d.id = k.demangledName
        LEFT JOIN StringIds AS s ON s.id = k.shortName
        ORDER BY k.start, k.rowid
        """
    )
    result = []
    for rowid, global_pid, device, correlation, start, end, name in rows:
        if name is None or name_substring not in str(name):
            continue
        if global_pid is None or correlation is None or device is None:
            raise NsysExtractError(f"kernel row {rowid} lacks globalPid/correlationId/deviceId")
        result.append(
            (int(rowid), _process_of(int(global_pid)), int(device), int(correlation), int(start), int(end), str(name))
        )
    return result


# ------------------------------------------------------------------------ attribution


def attribute_kernels(
    ranges: Sequence[PhaseRange],
    runtime_calls: Sequence[tuple[int, int, int, int, int]],
    kernels: Sequence[tuple[int, int, int, int, int, int, str]],
) -> list[KernelEnvelope]:
    """Join kernels to phase ranges through the launching runtime call's correlation id."""

    by_thread: dict[int, list[PhaseRange]] = defaultdict(list)
    for row in ranges:
        by_thread[row.thread].append(row)
    for rows in by_thread.values():
        rows.sort(key=lambda r: (r.start_ns, r.end_ns))
        for previous, current in zip(rows, rows[1:], strict=False):
            if current.start_ns < previous.end_ns:
                raise NsysExtractError("phase ranges overlap on one thread; ranges must be sequential")

    scope: dict[tuple[int, int], PhaseRange] = {}
    for _rowid, thread, correlation, start_ns, _end_ns in runtime_calls:
        candidates = by_thread.get(thread)
        if not candidates:
            continue
        inside = [r for r in candidates if r.start_ns <= start_ns < r.end_ns]
        if not inside:
            continue
        key = (_process_of(thread), correlation)
        previous = scope.get(key)
        if previous is not None and previous != inside[0]:
            raise NsysExtractError(f"runtime correlation {key} launched from two phase ranges")
        scope[key] = inside[0]

    grouped: dict[tuple[str, str, int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for _rowid, process, device, correlation, start_ns, end_ns, _name in kernels:
        phase_range = scope.get((process, correlation))
        if phase_range is None:
            continue  # a kernel launched outside every measured phase (warm-up, other work)
        if end_ns <= start_ns:
            raise NsysExtractError("nonpositive kernel duration in the capture")
        key = (phase_range.scenario, phase_range.phase, phase_range.trial, phase_range.rank)
        grouped[key].append((device, start_ns, end_ns))
    if not grouped:
        raise NsysExtractError("no SendRecv kernel could be attributed to a phase range")

    envelopes: list[KernelEnvelope] = []
    process_by_key = {
        (r.scenario, r.phase, r.trial, r.rank): r.process for r in ranges
    }
    for key, items in sorted(grouped.items()):
        devices = {device for device, _s, _e in items}
        if len(devices) != 1:
            raise NsysExtractError(f"phase {key} ran SendRecv kernels on several devices")
        scenario, phase, trial, rank = key
        envelopes.append(
            KernelEnvelope(
                scenario=scenario,
                phase=phase,
                trial=trial,
                rank=rank,
                device=next(iter(devices)),
                process=process_by_key[key],
                start_ns=min(s for _d, s, _e in items),
                end_ns=max(e for _d, _s, e in items),
                kernel_count=len(items),
            )
        )
    return envelopes


def extract_sendrecv_envelopes(
    sqlite_path: str | Path,
    *,
    range_pattern: re.Pattern[str] = DEFAULT_RANGE_PATTERN,
    kernel_name: str = SENDRECV_KERNEL,
) -> list[KernelEnvelope]:
    """All SendRecv kernel envelopes of a capture, one per (scenario, phase, trial, rank)."""

    connection = open_readonly(sqlite_path)
    try:
        ranges = load_phase_ranges(connection, range_pattern)
        calls = load_runtime_calls(connection)
        kernels = load_kernels(connection, kernel_name)
    finally:
        connection.close()
    return attribute_kernels(ranges, calls, kernels)


# ------------------------------------------------------------------------ phase cases


def _median_trial(trials: Mapping[int, tuple[tuple[float, ...], float]]) -> int:
    """The trial whose makespan is the median (upper median for even counts)."""

    ordered = sorted(trials, key=lambda t: (trials[t][1], t))
    return ordered[len(ordered) // 2]


def phase_cases_from_envelopes(
    envelopes: Iterable[KernelEnvelope],
    *,
    world: int,
    row_bytes: int,
    rows_by_scenario: Mapping[str, Sequence[Sequence[int]]],
    calibration_scenarios: Sequence[str],
    provenance: Mapping[str, Any] | None = None,
    scenario_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fold envelopes into the phase-cases document (median trial per phase).

    ``rows_by_scenario`` holds the *dispatch* matrix ``M[src][dst]`` in rows; the
    combine phase of the same scenario carries ``M.T``.
    """

    grouped: dict[tuple[str, str], dict[int, dict[int, KernelEnvelope]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for env in envelopes:
        grouped[(env.scenario, env.phase)][env.trial][env.rank] = env
    order = list(scenario_order) if scenario_order is not None else sorted(
        {scenario for scenario, _phase in grouped}
    )
    cases: list[dict[str, Any]] = []
    for scenario in order:
        if scenario not in rows_by_scenario:
            raise NsysExtractError(f"scenario {scenario!r} has no registered traffic matrix")
        dispatch = [[int(v) for v in row] for row in rows_by_scenario[scenario]]
        if len(dispatch) != world or any(len(row) != world for row in dispatch):
            raise NsysExtractError(f"scenario {scenario!r} matrix is not {world}x{world}")
        combine = [[dispatch[d][s] for d in range(world)] for s in range(world)]
        for phase, rows in (("dispatch", dispatch), ("combine", combine)):
            trials = grouped.get((scenario, phase))
            if not trials:
                raise NsysExtractError(f"no envelopes for {scenario}/{phase}")
            folded: dict[int, tuple[tuple[float, ...], float]] = {}
            for trial, by_rank in trials.items():
                if set(by_rank) != set(range(world)):
                    raise NsysExtractError(
                        f"{scenario}/{phase} trial {trial} does not cover ranks 0..{world - 1}"
                    )
                origin = min(by_rank[r].start_ns for r in range(world))
                release = tuple(float(by_rank[r].start_ns - origin) for r in range(world))
                actual = float(max(by_rank[r].end_ns for r in range(world)) - origin)
                folded[trial] = (release, actual)
            chosen = _median_trial(folded)
            release, actual = folded[chosen]
            cases.append(
                {
                    "id": f"{scenario}/{phase}",
                    "scenario": scenario,
                    "phase": phase,
                    "split": CALIBRATION_SPLIT
                    if scenario in calibration_scenarios
                    else HELDOUT_SPLIT,
                    "rows_sr": rows,
                    "release_ns_r": list(release),
                    "actual_ns": actual,
                    "trial": chosen,
                    "trial_count": len(folded),
                    "trial_actual_ns": {str(t): folded[t][1] for t in sorted(folded)},
                    "device_r": [trials[chosen][r].device for r in range(world)],
                }
            )
    return {
        "schema": CASES_SCHEMA,
        "world": int(world),
        "row_bytes": int(row_bytes),
        "kernel": SENDRECV_KERNEL,
        "release_convention": "per-rank SendRecv kernel start minus the earliest start of the phase",
        "actual_convention": "latest SendRecv kernel end minus the earliest start of the phase",
        "trial_selection": "trial with the median makespan (upper median)",
        "calibration_scenarios": list(calibration_scenarios),
        "cases": cases,
        "provenance": dict(provenance or {}),
    }


def write_cases(path: str | Path, document: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    return target


def load_cases_document(path: str | Path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != CASES_SCHEMA:
        raise NsysExtractError(f"unsupported phase-cases schema {document.get('schema')!r}")
    return document


# --------------------------------------------------------------- research campaign


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases_from_legacy_campaign(
    root: str | Path,
    *,
    calibration_scenarios: Sequence[str] = LEGACY_CALIBRATION_SCENARIOS,
    row_bytes: int = 8192,
) -> dict[str, Any]:
    """Convert the 2026-07 four-GPU imbalance campaign (already extracted) to phase cases.

    ``root`` is the campaign directory or its ``analysis`` sub-directory, holding
    ``analysis.json`` (scenario catalog with the traffic matrices) and
    ``nsys/<scenario>.json`` (one shared-time-base capture per scenario with the
    attributed GPU activity intervals).  The conversion mirrors the research
    fit script: the per-rank ``ncclDevKernel_SendRecv`` interval of the
    ``dispatch_residence`` / ``combine_residence`` stage gives release and
    makespan; exactly one such interval per rank and stage is required.
    """

    base = Path(root)
    if not (base / "analysis.json").is_file() and (base / "analysis" / "analysis.json").is_file():
        base = base / "analysis"
    analysis_path = base / "analysis.json"
    if not analysis_path.is_file():
        raise NsysExtractError(f"no analysis.json under {root}")
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    catalog = analysis["scenario_catalog"]
    world = int(analysis.get("config", {}).get("formal", {}).get("world_size", 0)) or None
    files_sha256 = {"analysis.json": _sha256(analysis_path)}
    cases: list[dict[str, Any]] = []
    for scenario, definition in catalog.items():
        capture_path = base / "nsys" / f"{scenario}.json"
        files_sha256[f"nsys/{scenario}.json"] = _sha256(capture_path)
        capture = json.loads(capture_path.read_text(encoding="utf-8"))["captures"][0]
        ranks = sorted(capture["ranks"], key=lambda row: int(row["rank"]))
        if world is None:
            world = len(ranks)
        if [int(r["rank"]) for r in ranks] != list(range(world)):
            raise NsysExtractError(f"{scenario}: capture does not cover ranks 0..{world - 1}")
        for phase, stage, matrix_key in (
            ("dispatch", "dispatch_residence", "dispatch_matrix_rows"),
            ("combine", "combine_residence", "combine_matrix_rows"),
        ):
            kernels = []
            for rank in ranks:
                matches = [
                    interval
                    for interval in rank["gpu_activity_intervals"]
                    if interval["stage"] == stage and SENDRECV_KERNEL in interval["label"]
                ]
                if len(matches) != 1:
                    raise NsysExtractError(f"{scenario}/{phase}/rank{rank['rank']}: expected one SendRecv")
                kernels.append(matches[0])
            origin = min(int(row["start_ns"]) for row in kernels)
            release = [float(int(row["start_ns"]) - origin) for row in kernels]
            actual = float(max(int(row["end_ns"]) for row in kernels) - origin)
            rows = [[int(value) for value in row] for row in definition[matrix_key]]
            cases.append(
                {
                    "id": f"{scenario}/{phase}",
                    "scenario": scenario,
                    "phase": phase,
                    "split": CALIBRATION_SPLIT
                    if scenario in calibration_scenarios
                    else HELDOUT_SPLIT,
                    "rows_sr": rows,
                    "release_ns_r": release,
                    "actual_ns": actual,
                    "trial": 0,
                    "trial_count": 1,
                    "source_capture": str(capture.get("capture_id", scenario)),
                    "purpose": str(definition.get("purpose", "")),
                    "arrival_delay_us_by_rank": list(definition.get("arrival_delay_us_by_rank", [])),
                    "device_r": [int(rank["device"]) for rank in ranks],
                }
            )
    campaign_dir = base.parent if base.name == "analysis" else base
    provenance: dict[str, Any] = {
        "campaign": campaign_dir.name,
        "files_sha256": files_sha256,
        "converter": "moeving.calib.fabric.nsys_extract.cases_from_legacy_campaign",
    }
    # The benchmark's own per-scenario record (campaign/nsys/<scenario>.json) carries
    # the software environment; the extracted capture (analysis/nsys/...) does not.
    environment: Mapping[str, Any] = {}
    for candidate in (
        campaign_dir / "nsys" / f"{next(iter(catalog))}.json",
        base / "nsys" / f"{next(iter(catalog))}.json",
    ):
        if candidate.is_file():
            found = json.loads(candidate.read_text(encoding="utf-8")).get("environment")
            if isinstance(found, Mapping):
                environment = found
                break
    runtime = {
        key: environment[key] for key in ("torch", "cuda", "nccl", "world_size") if key in environment
    }
    gate = environment.get("forced_host_gate", {})
    if isinstance(gate, Mapping) and "required" in gate:
        runtime["nccl_environment"] = dict(gate["required"])
    if runtime:
        provenance["runtime"] = runtime
    manifest_path = campaign_dir / "run-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        provenance["clock"] = manifest.get("clock")
        provenance["written_utc"] = manifest.get("written_utc")
    return {
        "schema": CASES_SCHEMA,
        "world": int(world or 0),
        "row_bytes": int(row_bytes),
        "kernel": SENDRECV_KERNEL,
        "release_convention": "per-rank SendRecv kernel start minus the earliest start of the phase",
        "actual_convention": "latest SendRecv kernel end minus the earliest start of the phase",
        "trial_selection": "single representative Nsight capture per scenario",
        "calibration_scenarios": list(calibration_scenarios),
        "cases": cases,
        "provenance": provenance,
    }


def envelopes_to_records(envelopes: Iterable[KernelEnvelope]) -> list[dict[str, Any]]:
    return [asdict(env) for env in envelopes]


def summarize_trials(cases: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Trial-to-trial spread of the makespan, as a fraction of the chosen value."""

    spreads = []
    for case in cases:
        trials = [float(v) for v in dict(case.get("trial_actual_ns", {})).values()]
        if len(trials) >= 2 and float(case["actual_ns"]) > 0:
            spreads.append((max(trials) - min(trials)) / float(case["actual_ns"]))
    if not spreads:
        return {"cases_with_trials": 0}
    return {
        "cases_with_trials": len(spreads),
        "median_spread": statistics.median(spreads),
        "max_spread": max(spreads),
    }


__all__ = [
    "cases_from_capture",
    "CASES_SCHEMA",
    "DEFAULT_RANGE_PATTERN",
    "KernelEnvelope",
    "LEGACY_CALIBRATION_SCENARIOS",
    "LEGACY_RWIMB_PATTERN",
    "NsysExtractError",
    "PhaseRange",
    "SENDRECV_KERNEL",
    "attribute_kernels",
    "cases_from_legacy_campaign",
    "envelopes_to_records",
    "extract_sendrecv_envelopes",
    "load_cases_document",
    "load_kernels",
    "load_phase_ranges",
    "load_runtime_calls",
    "open_readonly",
    "phase_cases_from_envelopes",
    "phase_label",
    "summarize_trials",
    "write_cases",
]


# -------------------------------------------------------- our own capture
def cases_from_capture(
    sqlite_path: str | Path,
    capture_path: str | Path,
    *,
    kernel_name: str = SENDRECV_KERNEL,
) -> dict[str, Any]:
    """Phase cases of one ``moeving-calibrate fabric pcie-capture`` run.

    ``sqlite_path`` is the Nsight Systems SQLite export of the wrapped
    torchrun; ``capture_path`` the capture JSON the run wrote (scenario
    catalog with the traffic matrices, calibration split, runtime).  Kernel
    envelopes are attributed through the ``moeving|scenario|phase|trial|rank``
    NVTX ranges; the median trial per phase becomes one case.
    """

    capture = json.loads(Path(capture_path).read_text(encoding="utf-8"))
    world = int(capture["world"])
    rows_by_scenario = {name: definition["rows_sr"] for name, definition in capture["scenarios"].items()}
    calibration = list(capture.get("calibration_scenarios") or [name for name, d in capture["scenarios"].items() if d.get("split") == CALIBRATION_SPLIT])
    envelopes = extract_sendrecv_envelopes(sqlite_path, kernel_name=kernel_name)
    if not envelopes:
        raise NsysExtractError("no SendRecv envelopes found in the capture (were the NVTX ranges and CUDA trace enabled?)")
    provenance = {
        "source": "moeving-calibrate fabric pcie-capture",
        "capture_sha256": _sha256(Path(capture_path)),
        "sqlite_sha256": _sha256(Path(sqlite_path)),
        "runtime": capture.get("runtime"),
        "rows": capture.get("rows"),
        "trials": capture.get("trials"),
        "node_by_rank": capture.get("node_by_rank"),
        "stagger_us": {name: d.get("stagger_us_r") for name, d in capture["scenarios"].items()},
        "envelopes": len(envelopes),
    }
    return phase_cases_from_envelopes(
        envelopes,
        world=world,
        row_bytes=int(capture["row_bytes"]),
        rows_by_scenario=rows_by_scenario,
        calibration_scenarios=calibration,
        provenance=provenance,
        scenario_order=list(capture["scenarios"]),
    )
