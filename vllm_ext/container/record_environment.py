"""Write immutable package/source provenance after environment preparation."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # helpers live beside this script

import argparse
import hashlib
import importlib.metadata
import importlib.util
import re
import subprocess
from pathlib import Path
from typing import Any

from contract import atomic_write_json, sha256_file


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def distribution_inventory() -> dict[str, str]:
    """Return the complete installed distribution set with PEP 503-style names."""

    inventory: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        version = distribution.version
        previous = inventory.get(normalized)
        if previous is not None and previous != version:
            raise RuntimeError(
                f"conflicting installed distributions for {normalized}: "
                f"{previous!r} and {version!r}"
            )
        inventory[normalized] = version
    return dict(sorted(inventory.items()))


def _patch_paths(path: Path) -> set[str]:
    result: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("+++ b/"):
            result.add(line[len("+++ b/") :].split("\t", 1)[0])
    if not result:
        raise RuntimeError(f"registered patch changes no files: {path}")
    return result


def validate_source_checkout(
    path: Path,
    *,
    expected_head: str,
    patch: Path | None,
) -> dict[str, Any]:
    path = path.resolve()
    try:
        resolved_expected = _git(path, "rev-parse", f"{expected_head}^{{commit}}")
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"cannot resolve registered source HEAD {expected_head!r} in {path}"
        ) from error
    actual_head = _git(path, "rev-parse", "HEAD")
    if actual_head != resolved_expected:
        raise RuntimeError(f"source HEAD {actual_head} != registered {resolved_expected} in {path}")

    status = _git(path, "status", "--porcelain", "--untracked-files=all")
    changed_paths = {
        fields[1].split(" -> ")[-1]
        for line in status.splitlines()
        if len(fields := line.split(maxsplit=1)) == 2
    }
    patch_applied = False
    if patch is None:
        if changed_paths:
            raise RuntimeError(f"unregistered source changes in {path}: {sorted(changed_paths)}")
    else:
        patch = patch.resolve()
        reverse_check = subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "apply",
                "--unidiff-zero",
                "--reverse",
                "--check",
                str(patch),
            ],
            capture_output=True,
            text=True,
        )
        if reverse_check.returncode != 0:
            raise RuntimeError(f"registered patch is not applied in {path}")
        expected_paths = _patch_paths(patch)
        if changed_paths != expected_paths:
            raise RuntimeError(
                f"unregistered source changes in {path}: "
                f"actual={sorted(changed_paths)}, registered={sorted(expected_paths)}"
            )
        patch_applied = True
    return {
        "head": actual_head,
        "status": status,
        "registered_patch_applied": patch_applied,
    }


def _deep_ep_binary() -> dict[str, str]:
    # Image construction intentionally has no NVIDIA driver mount. Resolving a
    # package spec is sufficient to locate and hash the extension without
    # loading libcuda.so.1; runtime preflight performs the real import on GPUs.
    spec = importlib.util.find_spec("deep_ep")
    if spec is None:
        raise RuntimeError("deep_ep package is missing")
    if spec.submodule_search_locations:
        module_path = Path(next(iter(spec.submodule_search_locations))).resolve()
    elif spec.origin:
        module_path = Path(spec.origin).resolve().parent
    else:
        raise RuntimeError("deep_ep package has no filesystem location")
    candidates = sorted(module_path.parent.glob("deep_ep_cpp*.so"))
    if not candidates:
        candidates = sorted(module_path.glob("deep_ep_cpp*.so"))
    if not candidates:
        raise RuntimeError("deep_ep_cpp extension is missing")
    binary = candidates[0]
    return {
        "path": str(binary),
        "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }


def collect(
    *,
    framework: str,
    architecture: str,
    deepep_source: Path,
    deepep_head: str,
    deepep_patch: Path | None,
    sglang_source: Path | None,
    sglang_head: str | None,
    sglang_patch: Path | None,
) -> dict[str, Any]:
    deepep_evidence = validate_source_checkout(
        deepep_source,
        expected_head=deepep_head,
        patch=deepep_patch,
    )
    source = {
        "deepep": {
            "path": str(deepep_source.resolve()),
            **deepep_evidence,
            "patch": (
                {
                    "path": str(deepep_patch.resolve()),
                    "sha256": sha256_file(deepep_patch),
                }
                if deepep_patch
                else None
            ),
        },
        "sglang": None,
    }
    if sglang_source is not None:
        if sglang_head is None:
            raise RuntimeError("SGLang source requires a registered HEAD")
        sglang_evidence = validate_source_checkout(
            sglang_source,
            expected_head=sglang_head,
            patch=sglang_patch,
        )
        source["sglang"] = {
            "path": str(sglang_source.resolve()),
            **sglang_evidence,
            "patch": (
                {
                    "path": str(sglang_patch.resolve()),
                    "sha256": sha256_file(sglang_patch),
                }
                if sglang_patch
                else None
            ),
        }
    return {
        "schema": "moe-framework-environment-v1",
        "framework": framework,
        "architecture": architecture,
        "packages": {
            "vllm": _version("vllm"),
            "sglang": _version("sglang"),
            "torch": _version("torch"),
            "triton": _version("triton"),
            "deep_ep": _version("deep-ep") or _version("deep_ep"),
        },
        "distribution_inventory": distribution_inventory(),
        "deep_ep_binary": _deep_ep_binary(),
        "source": source,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--architecture", choices=("sm80", "sm90"), required=True)
    parser.add_argument("--deepep-source", type=Path, required=True)
    parser.add_argument("--deepep-head", required=True)
    parser.add_argument("--deepep-patch", type=Path)
    parser.add_argument("--sglang-source", type=Path)
    parser.add_argument("--sglang-head")
    parser.add_argument("--sglang-patch", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = collect(
        framework=args.framework,
        architecture=args.architecture,
        deepep_source=args.deepep_source,
        deepep_head=args.deepep_head,
        deepep_patch=args.deepep_patch,
        sglang_source=args.sglang_source,
        sglang_head=args.sglang_head,
        sglang_patch=args.sglang_patch,
    )
    atomic_write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
