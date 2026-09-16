"""Fail-closed hardware and package preflight for a comparison cell."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # helpers live beside this script

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from contract import (
    COMMON_DEEPEP_COMMIT,
    Framework,
    atomic_write_json,
    sha256_file,
)

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def parse_nvidia_smi_topology(text: str) -> dict[tuple[int, int], str]:
    clean_text = _ANSI_ESCAPE.sub("", text)
    lines = [line.split() for line in clean_text.splitlines() if line.strip()]
    header = next(
        (
            line
            for line in lines
            if sum(bool(re.fullmatch(r"GPU\d+", token)) for token in line) >= 2
        ),
        None,
    )
    if header is None:
        raise ValueError("nvidia-smi topology has no GPU header")
    gpu_columns = [token for token in header if re.fullmatch(r"GPU\d+", token)]
    matrix: dict[tuple[int, int], str] = {}
    for fields in lines:
        if not fields or not re.fullmatch(r"GPU\d+", fields[0]):
            continue
        source = int(fields[0][3:])
        if len(fields) < len(gpu_columns) + 1:
            raise ValueError("nvidia-smi topology row is truncated")
        for column, label in enumerate(fields[1 : 1 + len(gpu_columns)]):
            destination = int(gpu_columns[column][3:])
            matrix[(source, destination)] = label
    return matrix


def nvlink_fully_connected(matrix: dict[tuple[int, int], str], world_size: int) -> bool:
    return all(
        matrix.get((source, destination), "").startswith("NV")
        for source in range(world_size)
        for destination in range(world_size)
        if source != destination
    )


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _binary_sha256(module: Any) -> dict[str, str] | None:
    module_path = Path(module.__file__).resolve()
    candidates = sorted(module_path.parent.parent.glob("deep_ep_cpp*.so"))
    if not candidates:
        candidates = sorted(module_path.parent.glob("deep_ep_cpp*.so"))
    if not candidates:
        return None
    path = candidates[0]
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def validate_environment_provenance(
    payload: dict[str, Any],
    *,
    framework: str,
    architecture: str,
    packages: dict[str, str | None],
    deep_ep_binary: dict[str, str] | None,
    capabilities: list[list[int]],
) -> list[str]:
    """Validate that the live process is the environment recorded before the run."""
    errors: list[str] = []
    if payload.get("schema") != "moe-framework-environment-v1":
        errors.append("environment provenance has an unsupported schema")
    if payload.get("framework") != framework:
        errors.append(
            f"environment provenance framework {payload.get('framework')!r} != {framework!r}"
        )
    if payload.get("architecture") != architecture:
        errors.append(
            "environment provenance architecture "
            f"{payload.get('architecture')!r} != {architecture!r}"
        )

    recorded_packages = payload.get("packages")
    if not isinstance(recorded_packages, dict):
        errors.append("environment provenance package inventory is missing")
    else:
        for package, live_version in packages.items():
            if recorded_packages.get(package) != live_version:
                errors.append(
                    f"live {package} version {live_version!r} != provenance "
                    f"{recorded_packages.get(package)!r}"
                )

    recorded_binary = payload.get("deep_ep_binary")
    recorded_sha = recorded_binary.get("sha256") if isinstance(recorded_binary, dict) else None
    live_sha = deep_ep_binary.get("sha256") if deep_ep_binary else None
    if not recorded_sha or live_sha != recorded_sha:
        errors.append(f"live DeepEP binary SHA256 {live_sha!r} != provenance {recorded_sha!r}")

    source = payload.get("source")
    deepep_source = source.get("deepep") if isinstance(source, dict) else None
    deepep_head = deepep_source.get("head") if isinstance(deepep_source, dict) else None
    if not isinstance(deepep_head, str) or not deepep_head.startswith(COMMON_DEEPEP_COMMIT):
        errors.append(f"provenance DeepEP HEAD {deepep_head!r} is not {COMMON_DEEPEP_COMMIT}")

    expected_capability = [8, 0] if architecture == "sm80" else [9, 0]
    wrong_capabilities = [item for item in capabilities if item != expected_capability]
    if not capabilities or wrong_capabilities:
        errors.append(
            f"CUDA capability must be {expected_capability} for {architecture}; "
            f"observed {capabilities}"
        )
    return errors


def collect_preflight(
    framework: Framework,
    world_size: int,
    *,
    architecture: str,
    provenance: Path,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        topo_text = subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        topology = parse_nvidia_smi_topology(topo_text)
        full_nvlink = nvlink_fully_connected(topology, world_size)
        if not full_nvlink:
            errors.append(f"first {world_size} GPUs are not fully NVLink connected")
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        topo_text = None
        full_nvlink = False
        errors.append(f"cannot validate NVLink topology: {error}")

    torch_version = _version("torch")
    triton_version = _version("triton")
    expected_framework_version = "0.18.0" if framework is Framework.VLLM else "0.5.6.post2"
    framework_version = _version(framework.value)
    if framework_version != expected_framework_version:
        errors.append(
            f"{framework.value} version {framework_version!r} != {expected_framework_version!r}"
        )

    deep_ep_version = _version("deep-ep") or _version("deep_ep")
    try:
        deep_ep = importlib.import_module("deep_ep")
        required = ("Buffer", "Config", "EventOverlap")
        missing = [name for name in required if not hasattr(deep_ep, name)]
        if missing:
            errors.append(f"deep_ep lacks legacy Buffer API: {missing}")
        binary = _binary_sha256(deep_ep)
        if binary is None:
            errors.append("deep_ep compiled extension was not found")
    except Exception as error:
        deep_ep = None
        binary = None
        errors.append(f"deep_ep import failed: {type(error).__name__}: {error}")
    if deep_ep_version is None or COMMON_DEEPEP_COMMIT not in deep_ep_version:
        errors.append(
            f"deep_ep package version {deep_ep_version!r} is not bound to {COMMON_DEEPEP_COMMIT}"
        )

    try:
        import torch

        visible_count = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(index) for index in range(visible_count)]
        capabilities = [
            list(torch.cuda.get_device_capability(index)) for index in range(visible_count)
        ]
        if visible_count != world_size:
            errors.append(f"visible CUDA device count {visible_count} != {world_size}")
    except Exception as error:
        visible_count = 0
        names = []
        capabilities = []
        errors.append(f"CUDA inventory failed: {type(error).__name__}: {error}")

    provenance_path = provenance.resolve()
    try:
        provenance_payload = json.loads(provenance_path.read_text(encoding="utf-8"))
        if not isinstance(provenance_payload, dict):
            raise ValueError("top-level JSON value is not an object")
        errors.extend(
            validate_environment_provenance(
                provenance_payload,
                framework=framework.value,
                architecture=architecture,
                packages={
                    framework.value: framework_version,
                    "torch": torch_version,
                    "triton": triton_version,
                    "deep_ep": deep_ep_version,
                },
                deep_ep_binary=binary,
                capabilities=capabilities,
            )
        )
        provenance_evidence = {
            "path": str(provenance_path),
            "sha256": sha256_file(provenance_path),
        }
    except (OSError, ValueError, json.JSONDecodeError) as error:
        provenance_evidence = {"path": str(provenance_path), "sha256": None}
        errors.append(f"cannot validate environment provenance: {error}")

    return {
        "schema": "moe-framework-compare-preflight-v1",
        "status": "passed" if not errors else "failed",
        "framework": framework.value,
        "architecture": architecture,
        "world_size": world_size,
        "versions": {
            "framework": framework_version,
            "torch": torch_version,
            "triton": triton_version,
            "deep_ep": deep_ep_version,
            "deep_ep_source_commit": COMMON_DEEPEP_COMMIT,
        },
        "cuda": {
            "visible_count": visible_count,
            "names": names,
            "capabilities": capabilities,
        },
        "topology": {
            "fully_connected_nvlink": full_nvlink,
            "raw": topo_text,
        },
        "deep_ep_binary": binary,
        "environment_provenance": provenance_evidence,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=[item.value for item in Framework], required=True)
    parser.add_argument("--architecture", choices=("sm80", "sm90"), required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = collect_preflight(
        Framework(args.framework),
        args.world_size,
        architecture=args.architecture,
        provenance=args.provenance,
    )
    if args.output:
        atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
