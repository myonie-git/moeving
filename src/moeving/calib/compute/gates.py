"""Acceptance gates of a compute campaign.

Every gate is a pure function of measured data plus thresholds; the campaign
stops at the first failing gate and reports, it never relaxes a threshold.
The thresholds were set from the six calibrations of the paper (every shipped
card passes them with margin).
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moeving.calib.compute.fit_wave import FIT_RATIOS, t_of
from moeving.calib.compute.validate_dense import DenseGate
from moeving.calib.occupancy import IDLE_MEMORY_MAX_MIB
from moeving.calib.provenance import smi_selector, token


@dataclass(frozen=True)
class GateThresholds:
    cell_errors_max: int = 0
    # The largest cell of a matrix (K = 64, 131072 assignments, the widest shape) does not fit a
    # 24 GB card: the shipped RTX 3090 calibration has exactly one such cell.  It is the card's
    # memory, not a failed measurement, so one is recorded and let through; more than one means
    # the card cannot hold the matrix the profile's scope claims.
    oom_cells_max: int = 1
    unstable_spread: float = 0.25  # med/min - 1 of one cell's cold repeats
    unstable_fraction_max: float = 0.05
    slow_fraction_max: float = 0.05  # slow-clock-phase cells the fit excluded
    recheck_median_pct_max: float = 5.0
    recheck_p90_pct_max: float = 10.0
    holdout_resident_median_max: float = 12.0  # K<=64 scope rule (reproduces the six shipped decisions)
    holdout_ragged_median_max: float = 12.0
    dense: DenseGate = field(default_factory=DenseGate)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateResult:
    name: str
    passed: bool
    detail: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


# ----------------------------------------------------------------- preflight
def _smi(args: Sequence[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=10, check=False).stdout


def preflight(device: int = 0, *, allow_shared: bool = False) -> GateResult:
    """The GPU must be exclusively ours; record identity, clocks and power state."""

    try:
        query = _smi(
            [
                "-i",
                smi_selector(device),
                "--query-gpu=name,uuid,driver_version,persistence_mode,clocks.max.sm,clocks.sm,power.limit,ecc.mode.current,pcie.link.gen.current,pcie.link.width.current,memory.used",
                "--format=csv,noheader",
            ]
        ).strip()
        apps = _smi(["--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"]).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return GateResult("preflight", allow_shared, {"error": f"nvidia-smi unavailable: {exc}"})
    fields = [f.strip() for f in query.split(",")]
    keys = ("name", "uuid", "driver_version", "persistence_mode", "clocks_max_sm_mhz", "clocks_sm_mhz", "power_limit_w", "ecc_mode", "pcie_gen", "pcie_width", "memory_used")
    identity = dict(zip(keys, fields, strict=False))
    uuid = identity.pop("uuid", None) or "?"
    used = re.match(r"\s*(\d+)", identity.pop("memory_used", "") or "")
    foreign = [line for line in apps.splitlines() if line.strip() and uuid in line]
    if uuid != "?":
        identity["uuid_token"] = token(uuid)
    # the detail is copied into the published profile: no card serial, no other users' command lines
    names = [Path(line.split(",")[-1].strip()).name for line in foreign]
    detail = {"identity": identity, "foreign_processes": len(foreign), "foreign_process_names": names}
    # memory in use that no listed process explains: a driver that hides other containers'
    # processes, or a display server large enough to matter
    hidden = bool(used) and not foreign and int(used.group(1)) > IDLE_MEMORY_MAX_MIB
    if used:
        detail["memory_used_mib"] = int(used.group(1))
    if hidden:
        detail["unexplained_memory"] = f"{used.group(1)} MiB in use on the card and no compute process listed for it"
    shared = bool(foreign) or hidden
    if shared and allow_shared:
        detail["warning"] = "GPU shared with other processes (allowed by --allow-shared-gpu); timings are not calibration grade"
    return GateResult("preflight", not shared or allow_shared, detail)


# ------------------------------------------------------------- bench logs
_CELLERR = re.compile(r"^CELLERR(?! OOM)", re.M)
_CELLOOM = re.compile(r"^CELLERR OOM (.*)$", re.M)
_KERNERR = re.compile(r"^KERNERR", re.M)
_HOSTBOUND = re.compile(r"^HOSTBOUND (?!ABORT)", re.M)
_INVOCATION = re.compile(r"^# \S+ \$ ", re.M)  # the header subprocess_runner writes before every launch


def last_invocation(text: str) -> str:
    """The part of an appended bench log written by its latest launch.

    A resumed bench skips the cells it already timed and retries the rest, so
    the latest launch alone says which cells are still failing; errors of an
    earlier launch that the retry cleared must not fail the gate for ever.
    """

    headers = list(_INVOCATION.finditer(text))
    return text[headers[-1].start() :] if headers else text


def log_gate(log_path: Path, thresholds: GateThresholds, *, require_done: bool = True) -> GateResult:
    text = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).exists() else ""
    text = last_invocation(text)
    cell_errors = len(_CELLERR.findall(text))
    oom_cells = [match.strip() for match in _CELLOOM.findall(text)]
    kern_errors = len(_KERNERR.findall(text))
    done = "ALL DONE" in text
    passed = cell_errors <= thresholds.cell_errors_max and len(oom_cells) <= thresholds.oom_cells_max and (done or not require_done)
    detail = {"cell_errors": cell_errors, "oom_cells": len(oom_cells), "kern_errors": kern_errors, "all_done": done, "log": Path(log_path).name}
    host_bound = len(_HOSTBOUND.findall(text))
    if host_bound:
        detail["host_bound_cells"] = host_bound  # cells whose host launch outlasted the GPU work queued per repetition
    if "HOSTBOUND ABORT" in text:
        detail["host_bound_abort"] = True
    if oom_cells:
        detail["oom_cell_list"] = oom_cells  # goes into the profile: the cells its matrix lacks
    return GateResult("bench_log", passed, detail)


# --------------------------------------------------------------- stability
def unstable_gate(rows: Sequence[dict[str, Any]], thresholds: GateThresholds) -> GateResult:
    """Fraction of uniform fit cells whose cold median sits far above the best repeat."""

    fit = [r for r in rows if r["dist"] == "uniform" and r["ratio"] in FIT_RATIOS and r["elocal"] == r["K"]]
    if not fit:
        return GateResult("unstable_cells", False, {"reason": "no uniform fit cells"})
    spread = np.array([r["cold"]["med"] / max(r["cold"]["min"], 1e-12) - 1.0 for r in fit])
    fraction = float(np.mean(spread > thresholds.unstable_spread))
    return GateResult(
        "unstable_cells",
        fraction <= thresholds.unstable_fraction_max,
        {"cells": len(fit), "unstable_fraction": fraction, "spread_p50": float(np.median(spread)), "spread_p99": float(np.percentile(spread, 99))},
    )


def slow_phase_gate(eligible_cells: int, slow_keys: int, thresholds: GateThresholds) -> GateResult:
    fraction = slow_keys / max(eligible_cells, 1)
    return GateResult("slow_phase", fraction <= thresholds.slow_fraction_max, {"eligible": eligible_cells, "slow": slow_keys, "fraction": fraction})


def recheck_gate(original: Sequence[dict[str, Any]], recheck: Sequence[dict[str, Any]], thresholds: GateThresholds) -> GateResult:
    """Same cells measured again at the end of the campaign: drift of the robust target."""

    by_key = {r["key"]: r for r in original}
    ratios = []
    for r in recheck:
        o = by_key.get(r["key"])
        if o is None:
            continue
        ratios.append(t_of(r) / t_of(o) - 1.0)
    if not ratios:
        return GateResult("recheck", False, {"reason": "no overlapping cells"})
    arr = np.abs(np.array(ratios)) * 100
    median, p90 = float(np.median(arr)), float(np.percentile(arr, 90))
    return GateResult(
        "recheck",
        median <= thresholds.recheck_median_pct_max and p90 <= thresholds.recheck_p90_pct_max,
        {"cells": len(ratios), "median_abs_pct": median, "p90_abs_pct": p90, "signed_median_pct": float(np.median(ratios)) * 100},
    )


def scope_decision(shapes_block: dict[str, Any], *, k64_measured: bool, thresholds: GateThresholds) -> dict[str, Any]:
    """``k_max`` = 64 when the K=48/64 extension was measured and its holdouts are within scope."""

    if not k64_measured:
        return {"k_max": 32, "sum_tokens_max": 131072, "k_max_provenance": "K=48/64 extension not measured; scope kept at 32"}
    resident = {s: v["validation"]["holdouts"].get("resident", {}).get("median") for s, v in shapes_block.items()}
    ragged = {s: v["validation"]["holdouts"].get("ragged", {}).get("median") for s, v in shapes_block.items()}
    worst_resident = max((v for v in resident.values() if v is not None), default=0.0)
    worst_ragged = max((v for v in ragged.values() if v is not None), default=0.0)
    ok = worst_resident <= thresholds.holdout_resident_median_max and worst_ragged <= thresholds.holdout_ragged_median_max
    reason = (
        f"resident holdout median max {worst_resident:.2f}% (<= {thresholds.holdout_resident_median_max}), "
        f"ragged holdout median max {worst_ragged:.2f}% (<= {thresholds.holdout_ragged_median_max})"
    )
    return {
        "k_max": 64 if ok else 32,
        "sum_tokens_max": 131072,
        "k_max_provenance": ("raised to 64: " if ok else "kept at 32 (K=48/64 measured but out of scope): ") + reason,
        "holdout_resident_median": resident,
        "holdout_ragged_median": ragged,
    }


__all__ = [
    "GateResult",
    "GateThresholds",
    "last_invocation",
    "log_gate",
    "preflight",
    "recheck_gate",
    "scope_decision",
    "slow_phase_gate",
    "unstable_gate",
]
