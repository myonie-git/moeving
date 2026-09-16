#!/usr/bin/env python3
"""Seal provenance for the patched DeepEP A100 intranode build."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from moeving.vllm_ext.dbo.runtime import (
    EXPECTED_A100_EXECUTED_INSTALLER_SHA256,
    EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256,
    EXPECTED_DEEPEP_A100_SOURCE_PATCH,
    EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256,
    EXPECTED_DEEPEP_V1_COMMIT,
    EXPECTED_NVSHMEM_SOURCE_VERSION,
    EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION,
    EXPECTED_RUNTIME_NVSHMEM_VERSION,
    validate_deep_ep_legacy_v1,
)

INSTALLER_URL = (
    "https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/"
    "tools/ep_kernels/install_python_libraries.sh"
)
INSTALLER_SHA256 = "f9c0f3a4ef63f2bdb30c3c8f505bb29bce9d8a78cf8fa0bce709fc75446d9550"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_nvshmem_evidence() -> dict[str, object]:
    """Bind the namespace and .so files temporarily hidden by the builder."""

    distribution = EXPECTED_RUNTIME_NVSHMEM_DISTRIBUTION
    distribution_version = version(distribution)
    if distribution_version != EXPECTED_RUNTIME_NVSHMEM_VERSION:
        raise SystemExit(f"unexpected {distribution} version: {distribution_version}")
    spec = importlib.util.find_spec("nvidia.nvshmem")
    locations = [] if spec is None else list(spec.submodule_search_locations or [])
    if len(locations) != 1:
        raise SystemExit(
            f"nvidia.nvshmem namespace was not restored before provenance: {locations}"
        )
    namespace = Path(locations[0]).resolve()
    libraries = sorted(
        {path.resolve() for path in (namespace / "lib").glob("libnvshmem*.so*") if path.is_file()}
    )
    if not libraries or not any(path.name.startswith("libnvshmem_host.so") for path in libraries):
        raise SystemExit(f"NVSHMEM host shared library is missing below {namespace / 'lib'}")
    records = [{"path": str(path), "sha256": sha256(path)} for path in libraries]
    bundle = hashlib.sha256(
        json.dumps(records, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return {
        "distribution": distribution,
        "version": distribution_version,
        "namespace_path": str(namespace),
        "shared_libraries": records,
        "shared_library_bundle_sha256": bundle,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--executed-installer", type=Path, required=True)
    parser.add_argument("--source-patch", type=Path, required=True)
    parser.add_argument("--patched-source-sha256-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    source = args.source.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if not commit.startswith(EXPECTED_DEEPEP_V1_COMMIT):
        raise SystemExit(f"unexpected DeepEP commit: {commit}")
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    ).strip():
        raise SystemExit("DeepEP checkout is not clean after the temporary patch")

    source_patch_sha256 = sha256(args.source_patch)
    if source_patch_sha256 != EXPECTED_DEEPEP_A100_SOURCE_PATCH_SHA256:
        raise SystemExit(f"unexpected DeepEP A100 source patch SHA256: {source_patch_sha256}")
    subprocess.check_call(["git", "-C", str(source), "apply", "--check", str(args.source_patch)])

    patched_source_sha256 = args.patched_source_sha256_file.read_text().split()[0]
    if patched_source_sha256 != EXPECTED_DEEPEP_A100_PATCHED_CPP_SHA256:
        raise SystemExit(f"unexpected patched DeepEP C++ SHA256: {patched_source_sha256}")

    executed_installer_sha256 = sha256(args.executed_installer)
    if executed_installer_sha256 != EXPECTED_A100_EXECUTED_INSTALLER_SHA256:
        raise SystemExit(f"unexpected executed installer SHA256: {executed_installer_sha256}")

    module = validate_deep_ep_legacy_v1(importlib.import_module("deep_ep"))
    nvshmem = runtime_nvshmem_evidence()
    payload = {
        "schema": "vllm-0.18.0-deepep-a100-provenance-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "vllm_version": version("vllm"),
        "torch_version": version("torch"),
        "cuda_home": os.environ.get("CUDA_HOME", "/usr/local/cuda"),
        "torch_cuda_arch_list": "8.0",
        "disable_sm90_features": "1",
        "disable_nvshmem": "1",
        "deepep_source_commit": commit,
        "deepep_source_clean": True,
        "deepep_source_patch": EXPECTED_DEEPEP_A100_SOURCE_PATCH,
        "deepep_source_patch_sha256": source_patch_sha256,
        "patched_deep_ep_cpp_sha256": patched_source_sha256,
        # The official helper's registered NVSHMEM input remains recorded even
        # though the A100 intranode binary deliberately compiles it out.
        "nvshmem_version": EXPECTED_NVSHMEM_SOURCE_VERSION,
        "runtime_nvshmem_python_version": nvshmem["version"],
        "runtime_nvshmem": nvshmem,
        "official_installer_url": INSTALLER_URL,
        "official_installer_sha256": INSTALLER_SHA256,
        "installer_execution_patch": "a100-intranode-no-nvshmem-v2",
        "executed_installer_sha256": executed_installer_sha256,
        "deep_ep_module": module,
    }
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps({"status": "passed", "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
