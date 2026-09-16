"""Controller-side fail-closed helpers for static expert-map installation."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import socket
import time
from pathlib import Path
from typing import Any

_STATIC_MAP_PREPARE_FIELDS = (
    "file_sha256",
    "array_sha256",
    "shape",
    "map_path",
)
_STATIC_MAP_COMMIT_FIELDS = (
    "file_sha256",
    "array_sha256",
    "previous_array_sha256",
    "map_changed",
    "logical_to_physical_sha256",
    "replica_count_sha256",
    "shape",
    "frozen",
)
_STATIC_MAP_TIMING_FIELDS = {
    "prepare": (
        "read_and_hash",
        "load_and_validate",
        "total",
    ),
    "commit": (
        "host_mapping_prepare",
        "quiescence_wait",
        "mapping_tensor_upload",
        "state_count_allreduce",
        "static_policy_callback",
        "expert_weight_move",
        "state_rearrange_total",
        "verification",
        "total",
    ),
}


def _validate_rank_reports(
    reports: list[dict],
    phase: str,
    expected_world_size: int | None,
    expected_ranks: tuple[int, ...] | None = None,
) -> None:
    if expected_world_size is not None and expected_ranks is not None:
        raise ValueError("expected_world_size and expected_ranks are mutually exclusive")
    if not reports:
        raise RuntimeError(f"{phase} returned no worker reports")
    ranks = []
    for report in reports:
        if "rank" not in report:
            raise RuntimeError(f"{phase} worker report is missing rank")
        ranks.append(int(report["rank"]))
    if len(set(ranks)) != len(ranks):
        raise RuntimeError(f"{phase} returned duplicate ranks: {ranks}")
    if expected_ranks is not None:
        expected = sorted(int(rank) for rank in expected_ranks)
        if len(set(expected)) != len(expected):
            raise ValueError(f"expected_ranks contains duplicates: {expected_ranks}")
    else:
        world_size = expected_world_size if expected_world_size is not None else len(reports)
        expected = list(range(world_size))
    if sorted(ranks) != expected:
        raise RuntimeError(f"{phase} returned ranks {sorted(ranks)}, expected {expected}")


def _consensus(
    reports: list[dict],
    fields: tuple[str, ...],
    phase: str,
    expected_world_size: int | None,
    expected_ranks: tuple[int, ...] | None = None,
) -> dict:
    _validate_rank_reports(
        reports,
        phase,
        expected_world_size,
        expected_ranks,
    )
    for field in fields:
        missing = [int(report["rank"]) for report in reports if field not in report]
        if missing:
            raise RuntimeError(f"{phase} reports from ranks {missing} are missing {field}")
        values = {json.dumps(report[field], sort_keys=True) for report in reports}
        if len(values) != 1:
            raise RuntimeError(f"{phase} workers disagree on {field}: {values}")
    return reports[0]


def validate_static_map_phase_reports(
    reports: list[dict],
    *,
    phase: str,
    expected_world_size: int | None = None,
    expected_ranks: tuple[int, ...] | None = None,
) -> dict:
    """Fail closed on a prepare or commit report set and return its consensus.

    This public, side-effect-free validator lets an external launcher validate
    reports gathered through its global CPU process group before any rank is
    allowed to enter the in-place weight-moving commit.
    """

    if phase == "prepare":
        fields = _STATIC_MAP_PREPARE_FIELDS
    elif phase == "commit":
        fields = _STATIC_MAP_COMMIT_FIELDS
    else:
        raise ValueError(f"unknown static-map phase: {phase}")
    return _consensus(
        reports,
        fields,
        f"static-map {phase}",
        expected_world_size,
        expected_ranks,
    )


def prepare_static_map(
    llm: Any,
    map_path: Path,
    *,
    expected_world_size: int | None = None,
    expected_ranks: tuple[int, ...] | None = None,
    rpc_timeout_seconds: float = 300.0,
) -> list[dict]:
    """Load and validate a map on workers without moving expert weights."""

    if expected_world_size is not None and expected_ranks is not None:
        raise ValueError("expected_world_size and expected_ranks are mutually exclusive")
    map_path = Path(map_path).resolve()
    file_sha256 = hashlib.sha256(map_path.read_bytes()).hexdigest()
    prepared = llm.collective_rpc(
        "prepare_static_map",
        timeout=rpc_timeout_seconds,
        kwargs={
            "map_path": str(map_path),
            "expected_file_sha256": file_sha256,
        },
    )
    prepared_one = validate_static_map_phase_reports(
        prepared,
        phase="prepare",
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
    )
    if prepared_one["file_sha256"] != file_sha256:
        raise RuntimeError("prepared map file hash differs from controller input")
    return prepared


def commit_prepared_static_map(
    llm: Any,
    *,
    expected_array_sha256: str,
    expected_file_sha256: str | None = None,
    freeze: bool = True,
    require_changed: bool = False,
    expected_world_size: int | None = None,
    expected_ranks: tuple[int, ...] | None = None,
    rpc_timeout_seconds: float = 300.0,
    profile_timings: bool = False,
) -> list[dict]:
    """Collectively move weights for a map that every worker already prepared."""

    if expected_world_size is not None and expected_ranks is not None:
        raise ValueError("expected_world_size and expected_ranks are mutually exclusive")
    rpc_kwargs = {
        "expected_array_sha256": expected_array_sha256,
        "freeze": freeze,
    }
    if profile_timings:
        rpc_kwargs["profile_timings"] = True
    committed = llm.collective_rpc(
        "commit_static_map",
        timeout=rpc_timeout_seconds,
        kwargs=rpc_kwargs,
    )
    committed_one = validate_static_map_phase_reports(
        committed,
        phase="commit",
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
    )
    if expected_file_sha256 is not None and committed_one["file_sha256"] != expected_file_sha256:
        raise RuntimeError("committed map file hash differs from controller input")
    if committed_one["array_sha256"] != expected_array_sha256:
        raise RuntimeError("committed map array hash differs from prepared map")
    if bool(committed_one["frozen"]) != bool(freeze):
        raise RuntimeError("committed map frozen state differs from controller request")
    if require_changed and not bool(committed_one["map_changed"]):
        raise RuntimeError("map installation was required to move weights but was a no-op")
    return committed


def install_static_map(
    llm: Any,
    map_path: Path,
    *,
    freeze: bool = True,
    require_changed: bool = False,
    expected_world_size: int | None = None,
    expected_ranks: tuple[int, ...] | None = None,
    rpc_timeout_seconds: float = 300.0,
) -> list[dict]:
    """Validate on every rank, then collectively move and commit weights.

    A failure during the commit phase can leave vLLM's in-place expert move
    partially applied.  Callers must therefore treat any exception from this
    function as fatal for the current engine and exit rather than trying the
    next arm.
    """
    profile = _run_static_map_install(
        llm,
        map_path,
        freeze=freeze,
        require_changed=require_changed,
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
        rpc_timeout_seconds=rpc_timeout_seconds,
        profile_timings=False,
    )
    return profile["commit_reports"]


def _critical_worker_timings(
    prepare_reports: list[dict], commit_reports: list[dict]
) -> dict[str, float]:
    critical: dict[str, float] = {}
    for phase, reports in (("prepare", prepare_reports), ("commit", commit_reports)):
        required = _STATIC_MAP_TIMING_FIELDS[phase]
        for report in reports:
            rank = int(report["rank"])
            timings = report.get("timing_seconds")
            if not isinstance(timings, dict):
                raise RuntimeError(f"rank {rank} is missing {phase} timing_seconds")
            missing = [key for key in required if key not in timings]
            if missing:
                raise RuntimeError(
                    f"rank {rank} is missing timing phase {missing[0]} in {phase}"
                )
            extra = sorted(set(timings) - set(required))
            if extra:
                raise RuntimeError(f"rank {rank} has unknown {phase} timing phases {extra}")
            for key in required:
                value = float(timings[key])
                if not math.isfinite(value) or value < 0:
                    raise RuntimeError(
                        f"rank {rank} reported invalid {phase}.{key} duration {value}"
                    )
        for key in required:
            values = [float(report["timing_seconds"][key]) for report in reports]
            critical[f"{phase}.{key}"] = max(values)
    return critical


def _profile_environment() -> dict[str, Any]:
    """Capture the runtime identity needed to bind separately made artifacts."""

    environment: dict[str, Any] = {"hostname": socket.gethostname()}
    try:
        import torch

        environment.update(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
        )
    except ImportError:  # pragma: no cover - only used by dependency-light unit tests
        environment.update({"torch": None, "cuda": None})
    try:
        import vllm
        from vllm.distributed.eplb.policy.default import DefaultEplbPolicy

        policy_source = Path(inspect.getsourcefile(DefaultEplbPolicy) or "").resolve()
        environment.update(
            {
                "vllm": getattr(vllm, "__version__", "unknown"),
                "policy_source": str(policy_source),
                "policy_source_sha256": hashlib.sha256(policy_source.read_bytes()).hexdigest(),
            }
        )
    except (ImportError, OSError):  # pragma: no cover - dependency-light unit tests
        environment.update(
            {
                "vllm": None,
                "policy_source": None,
                "policy_source_sha256": None,
            }
        )
    return environment


def _run_static_map_install(
    llm: Any,
    map_path: Path,
    *,
    freeze: bool,
    require_changed: bool,
    expected_world_size: int | None,
    expected_ranks: tuple[int, ...] | None,
    rpc_timeout_seconds: float,
    profile_timings: bool,
) -> dict:
    if expected_world_size is not None and expected_ranks is not None:
        raise ValueError("expected_world_size and expected_ranks are mutually exclusive")
    map_path = Path(map_path).resolve()
    started = time.perf_counter()
    file_sha256 = hashlib.sha256(map_path.read_bytes()).hexdigest()
    prepare_started = time.perf_counter()
    prepared = prepare_static_map(
        llm,
        map_path,
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
        rpc_timeout_seconds=rpc_timeout_seconds,
    )
    prepare_finished = time.perf_counter()
    prepared_one = validate_static_map_phase_reports(
        prepared,
        phase="prepare",
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
    )
    committed = commit_prepared_static_map(
        llm,
        expected_array_sha256=prepared_one["array_sha256"],
        expected_file_sha256=file_sha256,
        freeze=freeze,
        require_changed=require_changed,
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
        rpc_timeout_seconds=rpc_timeout_seconds,
        profile_timings=profile_timings,
    )
    commit_finished = time.perf_counter()
    return {
        "schema_version": "static-map-install-profile-v1",
        "environment": _profile_environment() if profile_timings else None,
        "map_path": str(map_path),
        "file_sha256": file_sha256,
        "controller_seconds": {
            "prepare_rpc": prepare_finished - prepare_started,
            "commit_rpc": commit_finished - prepare_finished,
            "total": commit_finished - started,
        },
        "worker_critical_path_seconds": (
            _critical_worker_timings(prepared, committed) if profile_timings else None
        ),
        "prepare_reports": prepared,
        "commit_reports": committed,
    }


def profile_static_map_install(
    llm: Any,
    map_path: Path,
    *,
    freeze: bool = True,
    require_changed: bool = False,
    expected_world_size: int | None = None,
    expected_ranks: tuple[int, ...] | None = None,
    rpc_timeout_seconds: float = 300.0,
) -> dict:
    """Install a static map and preserve controller/worker phase timings.

    The same fail-closed two-phase protocol as :func:`install_static_map` is
    used.  The controller clock captures RPC and coordination latency; worker
    clocks expose the rank-max critical path when the extension reports its
    internal phases.
    """

    return _run_static_map_install(
        llm,
        map_path,
        freeze=freeze,
        require_changed=require_changed,
        expected_world_size=expected_world_size,
        expected_ranks=expected_ranks,
        rpc_timeout_seconds=rpc_timeout_seconds,
        profile_timings=True,
    )


def aggregate_expert_fingerprint_reports(
    reports: list[dict],
    *,
    expected_world_size: int | None = None,
    expected_layers: int | None = None,
    expected_experts: int | None = None,
) -> dict:
    """Build one canonical logical-expert fingerprint from all EP ranks."""

    _validate_rank_reports(reports, "expert fingerprint", expected_world_size)
    logical_records: dict[tuple[int, int], str] = {}
    for report in reports:
        if "records" not in report:
            raise RuntimeError(f"expert fingerprint rank {report['rank']} is missing records")
        for layer, logical_expert, fingerprint in report["records"]:
            key = (int(layer), int(logical_expert))
            if key in logical_records:
                raise RuntimeError(f"duplicate expert fingerprint for {key}")
            logical_records[key] = str(fingerprint)
    if not logical_records:
        raise RuntimeError("expert fingerprint returned no logical experts")
    if (expected_layers is None) != (expected_experts is None):
        raise ValueError("expected_layers and expected_experts must be provided together")
    if expected_layers is not None and expected_experts is not None:
        expected_keys = {
            (layer, expert)
            for layer in range(expected_layers)
            for expert in range(expected_experts)
        }
        actual_keys = set(logical_records)
        if actual_keys != expected_keys:
            missing = len(expected_keys - actual_keys)
            extra = len(actual_keys - expected_keys)
            raise RuntimeError(
                f"expert fingerprint coverage mismatch: missing={missing}, extra={extra}"
            )
    canonical = [
        [layer, logical, logical_records[(layer, logical)]]
        for layer, logical in sorted(logical_records)
    ]
    return {
        "logical_experts_fingerprinted": len(canonical),
        "logical_weight_sample_sha256": hashlib.sha256(
            json.dumps(canonical, separators=(",", ":")).encode()
        ).hexdigest(),
        "per_rank": sorted(reports, key=lambda report: int(report["rank"])),
    }


def fingerprint_static_expert_weights(
    llm: Any,
    *,
    rpc_timeout_seconds: float = 300.0,
    samples_per_tensor: int = 16,
    expected_world_size: int | None = None,
    expected_layers: int | None = None,
    expected_experts: int | None = None,
) -> dict:
    reports = collect_static_expert_weight_fingerprints(
        llm,
        rpc_timeout_seconds=rpc_timeout_seconds,
        samples_per_tensor=samples_per_tensor,
        expected_world_size=expected_world_size,
    )
    return aggregate_expert_fingerprint_reports(
        reports,
        expected_world_size=expected_world_size,
        expected_layers=expected_layers,
        expected_experts=expected_experts,
    )


def collect_static_expert_weight_fingerprints(
    llm: Any,
    *,
    rpc_timeout_seconds: float = 300.0,
    samples_per_tensor: int = 16,
    expected_world_size: int | None = None,
    expected_ranks: tuple[int, ...] | None = None,
) -> list[dict]:
    """Collect worker-local records without assuming executor-global RPC scope."""

    reports = llm.collective_rpc(
        "fingerprint_static_expert_weights",
        timeout=rpc_timeout_seconds,
        kwargs={"samples_per_tensor": samples_per_tensor},
    )
    _validate_rank_reports(
        reports,
        "expert fingerprint",
        expected_world_size,
        expected_ranks,
    )
    return reports
