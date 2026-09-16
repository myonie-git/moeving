"""Fail-closed runtime controls for the A100 DBO experiment.

The functions in this module are deliberately independent of vLLM and CUDA
imports.  This makes the expensive runner's ordering and compatibility gates
unit-testable on the local non-DeepEP host.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# vLLM 0.18.0's tools/ep_kernels installer pins the legacy NVSHMEM-backed
# DeepEP API.  Its NVSHMEM source/build input is independent of the NVSHMEM
# Python distribution that vLLM/PyTorch installs and loads at runtime.  Keep
# both pins explicit: conflating them makes a valid vLLM 0.18 environment look
# incompatible and can tempt the installer to replace PyTorch's runtime libs.
EXPECTED_DEEPEP_V1_COMMIT = "73b6ea4"
EXPECTED_NVSHMEM_SOURCE_VERSION = "3.3.24"
EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION = "nvidia-nvshmem-cu12"
EXPECTED_RUNTIME_NVSHMEM_VERSION = "3.4.5"
EXPECTED_DEEPEP_A100_SOURCE_PATCH = "guard-low-latency-mask-no-nvshmem-v1"
EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256 = (
    "e8bac1ce057557042935e0769d0f6cc84963426d7e3acaeabd558d1f41936510"
)
EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256 = (
    "9e4dee3437ff705245f926522959c7e509b81c50f1632a7b059f8e991740c947"
)
EXPECTED_INSTALLER_SHA256 = "f9c0f3a4ef63f2bdb30c3c8f505bb29bce9d8a78cf8fa0bce709fc75446d9550"
EXPECTED_A100_EXECUTED_INSTALLER_SHA256 = (
    "e87f13224b92109e3630cd0d93bb93a74aca90360e26716634e8f4258a1c0086"
)

_REQUIRED_DEEPEP_SYMBOLS = ("Buffer", "Config", "EventOverlap")
_REQUIRED_BUFFER_METHODS = (
    "capture",
    "combine",
    "destroy",
    "dispatch",
    "get_combine_config",
    "get_dispatch_config",
    "get_dispatch_layout",
    "set_num_sms",
)
_REQUIRED_EVENT_OVERLAP_METHODS = ("current_stream_wait",)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _validate_runtime_nvshmem(payload: object) -> str:
    """Verify the torch NVSHMEM namespace and shared libraries survived build."""

    if not isinstance(payload, dict):
        raise RuntimeError("DeepEP provenance has no runtime NVSHMEM evidence")
    if payload.get("distribution") != EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION:
        raise RuntimeError("DeepEP provenance runtime NVSHMEM distribution is wrong")
    if payload.get("version") != EXPECTED_RUNTIME_NVSHMEM_VERSION:
        raise RuntimeError(
            "DeepEP provenance runtime NVSHMEM version does not match "
            f"{EXPECTED_RUNTIME_NVSHMEM_VERSION}"
        )

    namespace = Path(str(payload.get("namespace_path", ""))).resolve()
    if not namespace.is_dir():
        raise RuntimeError(f"DeepEP provenance runtime NVSHMEM namespace is missing: {namespace}")
    library_root = (namespace / "lib").resolve()
    records = payload.get("shared_libraries")
    if not isinstance(records, list) or not records:
        raise RuntimeError("DeepEP provenance has no runtime NVSHMEM shared libraries")

    normalized = []
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("DeepEP provenance runtime NVSHMEM library record is invalid")
        path = Path(str(record.get("path", ""))).resolve()
        try:
            path.relative_to(library_root)
        except ValueError as error:
            raise RuntimeError(
                "DeepEP provenance runtime NVSHMEM library is outside its namespace"
            ) from error
        if not path.is_file() or "libnvshmem" not in path.name or ".so" not in path.name:
            raise RuntimeError(
                f"DeepEP provenance runtime NVSHMEM shared library is missing: {path}"
            )
        recorded_sha256 = record.get("sha256")
        if not _is_sha256(recorded_sha256) or _sha256(path) != recorded_sha256:
            raise RuntimeError(f"runtime NVSHMEM shared library SHA256 mismatch: {path}")
        normalized.append({"path": str(path), "sha256": str(recorded_sha256)})

    bundle_payload = json.dumps(normalized, separators=(",", ":"), sort_keys=True).encode()
    bundle_sha256 = hashlib.sha256(bundle_payload).hexdigest()
    if payload.get("shared_library_bundle_sha256") != bundle_sha256:
        raise RuntimeError("runtime NVSHMEM shared-library bundle SHA256 mismatch")
    return bundle_sha256


def _compiled_extension_evidence(deep_ep_module: Any, symbols: Sequence[Any]) -> dict[str, Any]:
    """Hash the pybind/CUDA extension, not only ``deep_ep/__init__.py``."""

    module_path = Path(deep_ep_module.__file__).resolve()
    candidates: set[Path] = set()
    if module_path.suffix == ".so":
        candidates.add(module_path)

    for symbol in symbols:
        module_name = str(getattr(symbol, "__module__", ""))
        if not module_name:
            continue
        try:
            symbol_module = importlib.import_module(module_name)
        except ImportError:
            continue
        symbol_path_raw = getattr(symbol_module, "__file__", None)
        if symbol_path_raw:
            symbol_path = Path(symbol_path_raw).resolve()
            if symbol_path.is_file() and symbol_path.suffix == ".so":
                candidates.add(symbol_path)

    package_directory = module_path.parent
    candidates.update(path.resolve() for path in package_directory.rglob("*.so"))
    for pattern in ("deep_ep*.so", "deep_ep_cpp*.so"):
        candidates.update(path.resolve() for path in package_directory.parent.glob(pattern))
    compiled = sorted(path for path in candidates if path.is_file())
    if not compiled:
        raise RuntimeError("deep_ep legacy V1 API has no discoverable compiled extension binary")
    records = [{"path": str(path), "sha256": _sha256(path)} for path in compiled]
    bundle_payload = json.dumps(records, separators=(",", ":"), sort_keys=True).encode()
    return {
        "compiled_extensions": records,
        "compiled_extension_bundle_sha256": hashlib.sha256(bundle_payload).hexdigest(),
    }


def validate_deep_ep_legacy_v1(deep_ep_module: Any) -> dict[str, Any]:
    """Prove that ``deep_ep`` exposes the API consumed by vLLM 0.18.0.

    DeepEP V2 replaced ``Buffer`` with ``ElasticBuffer`` and changed dispatch
    and combine contracts.  Importability alone is therefore not evidence of
    compatibility.  This gate rejects V2 (including mixed V1/V2 installs) and
    incomplete legacy modules before model construction starts.
    """

    module_path_raw = getattr(deep_ep_module, "__file__", None)
    if not module_path_raw:
        raise RuntimeError("deep_ep has no module file; cannot bind API evidence")
    module_path = Path(module_path_raw).resolve()
    if not module_path.is_file():
        raise RuntimeError(f"deep_ep module file does not exist: {module_path}")

    if hasattr(deep_ep_module, "ElasticBuffer"):
        if not hasattr(deep_ep_module, "Buffer"):
            raise RuntimeError(
                "DeepEP V2-only ElasticBuffer API detected; vLLM 0.18.0 "
                "requires the legacy V1 Buffer API"
            )
        raise RuntimeError(
            "DeepEP V2 ElasticBuffer API detected alongside Buffer; refusing "
            "an unpinned mixed API for the vLLM 0.18.0 experiment"
        )

    missing_symbols = [
        symbol for symbol in _REQUIRED_DEEPEP_SYMBOLS if not hasattr(deep_ep_module, symbol)
    ]
    if missing_symbols:
        raise RuntimeError(
            "deep_ep is missing required legacy V1 API symbols: " + ", ".join(missing_symbols)
        )

    buffer_type = deep_ep_module.Buffer
    missing_buffer = [
        method
        for method in _REQUIRED_BUFFER_METHODS
        if not callable(getattr(buffer_type, method, None))
    ]
    event_type = deep_ep_module.EventOverlap
    missing_event = [
        method
        for method in _REQUIRED_EVENT_OVERLAP_METHODS
        if not callable(getattr(event_type, method, None))
    ]
    if missing_buffer or missing_event:
        details = []
        if missing_buffer:
            details.append("Buffer=" + ",".join(missing_buffer))
        if missing_event:
            details.append("EventOverlap=" + ",".join(missing_event))
        raise RuntimeError(
            "deep_ep is missing required legacy V1 API methods: " + "; ".join(details)
        )
    config_type = deep_ep_module.Config
    if not isinstance(config_type, type):
        raise RuntimeError("deep_ep legacy V1 Config symbol is not constructible")

    config_probes = {}
    for operation, factory in (
        ("dispatch", buffer_type.get_dispatch_config),
        ("combine", buffer_type.get_combine_config),
    ):
        try:
            config = factory(8)
        except Exception as error:
            raise RuntimeError(
                f"deep_ep Buffer.get_{operation}_config(8) failed during legacy V1 preflight"
            ) from error
        if not isinstance(config, config_type):
            raise RuntimeError(f"deep_ep Buffer.get_{operation}_config(8) did not return Config")
        config_probes[f"{operation}_rank_count"] = 8
        config_probes[f"{operation}_type"] = type(config).__name__

    compiled_extension = _compiled_extension_evidence(
        deep_ep_module, (buffer_type, config_type, event_type)
    )

    return {
        "api_family": "legacy_v1_buffer",
        "module_path": str(module_path),
        "module_sha256": _sha256(module_path),
        "module_name": str(getattr(deep_ep_module, "__name__", "deep_ep")),
        **compiled_extension,
        "expected_deepep_commit": EXPECTED_DEEPEP_V1_COMMIT,
        "expected_nvshmem_source_version": EXPECTED_NVSHMEM_SOURCE_VERSION,
        "expected_runtime_nvshmem_distribution": EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION,
        "expected_runtime_nvshmem_version": EXPECTED_RUNTIME_NVSHMEM_VERSION,
        "required_symbols": list(_REQUIRED_DEEPEP_SYMBOLS),
        "buffer_methods": list(_REQUIRED_BUFFER_METHODS),
        # Config is passed opaquely by vLLM.  Calling the two factories at the
        # planned EP=8 proves the installed pybind type and rank config agree.
        "config_methods": [],
        "config_probe": dict(sorted(config_probes.items())),
        "event_overlap_methods": list(_REQUIRED_EVENT_OVERLAP_METHODS),
        "v2_elastic_buffer_present": False,
    }


def validate_deepep_provenance(
    provenance_path: Path, module_evidence: dict[str, Any]
) -> dict[str, Any]:
    """Bind the loaded extension to the exact source/install recipe.

    API probing alone cannot distinguish an API-compatible but unregistered
    DeepEP commit.  The companion A100 installer writes this provenance only
    after checking the clean source checkout and loaded extension hash.
    """

    path = Path(provenance_path).resolve()
    if not path.is_file():
        raise RuntimeError(f"DeepEP provenance file does not exist: {path}")
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot parse DeepEP provenance: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("DeepEP provenance root must be an object")
    if payload.get("schema") != "vllm-0.18.0-deepep-a100-provenance-v1":
        raise RuntimeError("DeepEP provenance schema is not registered")
    if payload.get("vllm_version") != "0.18.0":
        raise RuntimeError("DeepEP provenance was not built for vLLM 0.18.0")

    source_commit = str(payload.get("deepep_source_commit", ""))
    if not source_commit.startswith(EXPECTED_DEEPEP_V1_COMMIT):
        raise RuntimeError(
            "DeepEP provenance source commit does not match "
            f"{EXPECTED_DEEPEP_V1_COMMIT}: {source_commit}"
        )
    if payload.get("deepep_source_clean") is not True:
        raise RuntimeError("DeepEP provenance does not attest a clean source checkout")
    if payload.get("deepep_source_patch") != EXPECTED_DEEPEP_A100_SOURCE_PATCH:
        raise RuntimeError("DeepEP provenance has no registered A100 source patch")
    if payload.get("deepep_source_patch_sha256") != EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256:
        raise RuntimeError("DeepEP provenance source patch SHA256 is not registered")
    patched_source_sha256 = payload.get("patched_deep_ep_cpp_sha256")
    if patched_source_sha256 != EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256:
        raise RuntimeError("DeepEP provenance patched source SHA256 is not registered")
    # ``nvshmem_version`` is the official installer's source/build input.  It
    # is intentionally not the installed Python distribution version.
    if payload.get("nvshmem_version") != EXPECTED_NVSHMEM_SOURCE_VERSION:
        raise RuntimeError(
            "DeepEP provenance NVSHMEM source version does not match "
            f"{EXPECTED_NVSHMEM_SOURCE_VERSION}"
        )
    if payload.get("runtime_nvshmem_python_version") != EXPECTED_RUNTIME_NVSHMEM_VERSION:
        raise RuntimeError(
            "DeepEP provenance runtime NVSHMEM Python version does not match "
            f"{EXPECTED_RUNTIME_NVSHMEM_VERSION}"
        )
    if payload.get("official_installer_sha256") != EXPECTED_INSTALLER_SHA256:
        raise RuntimeError("DeepEP provenance installer SHA256 is not registered")
    if payload.get("disable_sm90_features") != "1":
        raise RuntimeError("DeepEP provenance did not disable SM90-only features for A100")
    if payload.get("disable_nvshmem") != "1":
        raise RuntimeError("DeepEP provenance did not select the A100 intranode-only build")
    if payload.get("installer_execution_patch") != "a100-intranode-no-nvshmem-v2":
        raise RuntimeError("DeepEP provenance has no registered A100 installer patch")
    executed_installer_sha256 = str(payload.get("executed_installer_sha256", ""))
    if executed_installer_sha256 != EXPECTED_A100_EXECUTED_INSTALLER_SHA256:
        raise RuntimeError("DeepEP provenance executed installer SHA256 is not registered")

    runtime_nvshmem_bundle_sha256 = _validate_runtime_nvshmem(payload.get("runtime_nvshmem"))

    recorded_module = payload.get("deep_ep_module")
    if not isinstance(recorded_module, dict):
        raise RuntimeError("DeepEP provenance has no module evidence")
    loaded_sha256 = str(module_evidence.get("module_sha256", ""))
    if not loaded_sha256 or recorded_module.get("module_sha256") != loaded_sha256:
        raise RuntimeError(
            "loaded DeepEP module SHA256 differs from the registered build provenance"
        )
    if recorded_module.get("api_family") != module_evidence.get("api_family"):
        raise RuntimeError("loaded DeepEP API family differs from build provenance")
    compiled_bundle_sha256 = str(module_evidence.get("compiled_extension_bundle_sha256", ""))
    if not compiled_bundle_sha256:
        raise RuntimeError("loaded DeepEP evidence has no compiled binary bundle SHA256")
    if recorded_module.get("compiled_extension_bundle_sha256") != compiled_bundle_sha256:
        raise RuntimeError("loaded DeepEP compiled binary bundle differs from build provenance")

    return {
        "verified": True,
        "path": str(path),
        "provenance_sha256": _sha256(path),
        "deepep_source_commit": source_commit,
        "deepep_source_clean": True,
        "deepep_source_patch": EXPECTED_DEEPEP_A100_SOURCE_PATCH,
        "deepep_source_patch_sha256": EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256,
        "patched_deep_ep_cpp_sha256": str(patched_source_sha256),
        "nvshmem_source_version": EXPECTED_NVSHMEM_SOURCE_VERSION,
        "runtime_nvshmem_distribution": EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION,
        "runtime_nvshmem_version": EXPECTED_RUNTIME_NVSHMEM_VERSION,
        "runtime_nvshmem_shared_library_bundle_sha256": (runtime_nvshmem_bundle_sha256),
        "official_installer_sha256": EXPECTED_INSTALLER_SHA256,
        "disable_sm90_features": "1",
        "disable_nvshmem": "1",
        "installer_execution_patch": "a100-intranode-no-nvshmem-v2",
        "executed_installer_sha256": executed_installer_sha256,
        "module_sha256": loaded_sha256,
        "compiled_extension_bundle_sha256": compiled_bundle_sha256,
    }


def select_local_cuda_device(torch_module: Any, *, local_rank: int) -> list[str]:
    """Bind the torchrun process before issuing any CUDA inventory query."""

    torch_module.cuda.set_device(local_rank)
    device_count = int(torch_module.cuda.device_count())
    return [str(torch_module.cuda.get_device_name(device)) for device in range(device_count)]


def assert_dp_token_conservation(
    *,
    global_output_tokens: int,
    dp_output_tokens: Sequence[int],
    data_parallel_rank: int,
    local_output_tokens: int,
) -> dict[str, Any]:
    """Prove DP shards partition, rather than duplicate or lose, global tokens."""

    global_count = int(global_output_tokens)
    per_dp = [int(value) for value in dp_output_tokens]
    if not 0 <= data_parallel_rank < len(per_dp):
        raise RuntimeError(
            f"data_parallel_rank {data_parallel_rank} is outside {len(per_dp)} shards"
        )
    if sum(per_dp) != global_count:
        raise RuntimeError(f"DP token sum {sum(per_dp)} does not match global plan {global_count}")
    if int(local_output_tokens) != per_dp[data_parallel_rank]:
        raise RuntimeError(
            "local DP token plan does not match the independently rebuilt shard: "
            f"{local_output_tokens} != {per_dp[data_parallel_rank]}"
        )
    return {
        "global_output_tokens": global_count,
        "dp_output_tokens": per_dp,
        "sum_matches_global": True,
        "local_matches_dp_plan": True,
    }


@dataclass(frozen=True)
class AuditedMeasurement:
    """Outputs from an unmeasured strict pass and a low-disturbance timed pass."""

    strict_audit_output: Any
    measured_output: Any
    measured_seconds: float
    measured_start_marker: Any
    measured_end_marker: Any


def run_audit_then_measure(
    *,
    run_strict_audit: Callable[[], Any],
    run_low_disturbance_measured: Callable[[], Any],
    barrier: Callable[[], None],
    synchronize: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
    measurement_marker: Callable[[], Any] | None = None,
) -> AuditedMeasurement:
    """Run correctness instrumentation entirely before the timing boundary."""

    audit_output = run_strict_audit()
    synchronize()
    barrier()
    synchronize()
    measured_start_marker = measurement_marker() if measurement_marker else None
    start = clock()
    measured_output = run_low_disturbance_measured()
    synchronize()
    measured_seconds = clock() - start
    measured_end_marker = measurement_marker() if measurement_marker else None
    if measured_seconds <= 0:
        raise RuntimeError(f"measured replay must take positive time, got {measured_seconds}")
    return AuditedMeasurement(
        strict_audit_output=audit_output,
        measured_output=measured_output,
        measured_seconds=measured_seconds,
        measured_start_marker=measured_start_marker,
        measured_end_marker=measured_end_marker,
    )


def _token_lists_sha256(tokens: Sequence[Sequence[int]]) -> str:
    canonical = [[int(token) for token in row] for row in tokens]
    payload = json.dumps(canonical, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def compare_natural_greedy_canaries(
    before_tokens: Sequence[Sequence[int]],
    after_tokens: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Fail if an unforced greedy canary changes across a map transition."""

    before = [[int(token) for token in row] for row in before_tokens]
    after = [[int(token) for token in row] for row in after_tokens]
    before_sha = _token_lists_sha256(before)
    after_sha = _token_lists_sha256(after)
    if before != after:
        raise RuntimeError(
            "natural greedy canary changed across static map installation: "
            f"{before_sha} != {after_sha}"
        )
    return {
        "matches": True,
        "request_count": len(before),
        "before_sha256": before_sha,
        "after_sha256": after_sha,
    }
