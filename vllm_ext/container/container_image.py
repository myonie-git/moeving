"""Build and verify the immutable contract embedded in the MoE GPU image."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # helpers live beside this script

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from contract import atomic_write_json, sha256_file

CONTRACT_SCHEMA = "moeving-serving-container-v1"
ENVIRONMENT_SCHEMA = "moe-framework-environment-v1"
FRAMEWORKS = ("vllm", "sglang")
ARCHITECTURES = ("sm80", "sm90")
_DIGEST_PIN = re.compile(r"@sha256:[0-9a-f]{64}$")
_GIT_REVISION = re.compile(r"[0-9a-f]{40,64}")


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Python 3.8-compatible equivalent of Path.is_relative_to()."""

    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload is not an object: {path}")
    return payload


def _validate_inventory(value: Any, *, label: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(name, str) and isinstance(version, str)
        for name, version in value.items()
    ):
        raise ValueError(f"{label} distribution inventory is malformed")
    return dict(sorted(value.items()))


def _live_inventory(python: Path, source_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    previous_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(source_root) + (
        os.pathsep + previous_pythonpath if previous_pythonpath else ""
    )
    completed = subprocess.run(
        [
            str(python),
            "-m",
            "vllm_ext/container/container_image.py",
            "inventory",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return _validate_inventory(json.loads(completed.stdout), label="live")


def build_contract(
    *,
    architecture: str,
    base_image: str,
    source_revision: str,
    source_state: str,
    source_root: Path,
    environment_root: Path,
) -> dict[str, Any]:
    """Bind the two framework environments into one auditable image contract."""

    if architecture not in ARCHITECTURES:
        raise ValueError(f"unsupported architecture: {architecture!r}")
    if _DIGEST_PIN.search(base_image) is None:
        raise ValueError("base image must be digest-pinned with @sha256:<64 hex>")
    if _GIT_REVISION.fullmatch(source_revision) is None:
        raise ValueError("source revision must be a 40-64 character hexadecimal revision")
    if source_state not in {"clean", "dirty"}:
        raise ValueError("source state must be exactly 'clean' or 'dirty'")

    source_root = source_root.resolve()
    environment_root = environment_root.resolve()
    frameworks: dict[str, Any] = {}
    for framework in FRAMEWORKS:
        environment = environment_root / f"env-{framework}"
        python = environment / "bin" / "python"
        provenance = environment_root / f"{framework}-{architecture}-provenance.json"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"{framework} Python is missing or not executable: {python}")
        payload = _read_object(provenance)
        if payload.get("schema") != ENVIRONMENT_SCHEMA:
            raise ValueError(f"{framework} provenance has an unsupported schema")
        if payload.get("framework") != framework:
            raise ValueError(
                f"{framework} provenance names framework {payload.get('framework')!r}"
            )
        if payload.get("architecture") != architecture:
            raise ValueError(
                f"{framework} provenance architecture {payload.get('architecture')!r} "
                f"!= {architecture!r}"
            )
        distribution_inventory = _validate_inventory(
            payload.get("distribution_inventory"), label=framework
        )
        binary = payload.get("deep_ep_binary")
        if not isinstance(binary, dict):
            raise ValueError(f"{framework} provenance has no DeepEP binary evidence")
        binary_path_value = binary.get("path")
        binary_sha = binary.get("sha256")
        if not isinstance(binary_path_value, str) or not isinstance(binary_sha, str):
            raise ValueError(f"{framework} provenance has malformed DeepEP binary evidence")
        binary_path = Path(binary_path_value).resolve()
        if not _is_relative_to(binary_path, environment):
            raise ValueError(f"{framework} DeepEP binary escapes its environment: {binary_path}")
        if not binary_path.is_file() or sha256_file(binary_path) != binary_sha:
            raise ValueError(f"{framework} DeepEP binary does not match provenance")
        frameworks[framework] = {
            "python": str(python),
            "provenance": {
                "path": str(provenance),
                "sha256": sha256_file(provenance),
            },
            "packages": payload.get("packages"),
            "distribution_inventory": distribution_inventory,
            "deep_ep_binary": {
                "path": str(binary_path),
                "sha256": binary_sha,
            },
        }

    contract = {
        "schema": CONTRACT_SCHEMA,
        "architecture": architecture,
        "base_image": base_image,
        "source": {
            "revision": source_revision,
            "state": source_state,
            "root": str(source_root),
        },
        "environment_root": str(environment_root),
        "frameworks": frameworks,
    }
    errors = validate_contract(contract)
    if errors:
        raise ValueError("invalid generated container contract: " + "; ".join(errors))
    return contract


def validate_contract(payload: dict[str, Any], *, require_clean: bool = False) -> list[str]:
    """Return every closed-world contract violation without mutating the image."""

    errors: list[str] = []
    if payload.get("schema") != CONTRACT_SCHEMA:
        errors.append("container contract has an unsupported schema")
    if payload.get("architecture") not in ARCHITECTURES:
        errors.append(f"container architecture is invalid: {payload.get('architecture')!r}")
    base_image = payload.get("base_image")
    if not isinstance(base_image, str) or _DIGEST_PIN.search(base_image) is None:
        errors.append("container base image is not digest-pinned")

    source_root: Path | None = None
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("container source identity is missing")
    else:
        revision = source.get("revision")
        state = source.get("state")
        root = source.get("root")
        if not isinstance(revision, str) or _GIT_REVISION.fullmatch(revision) is None:
            errors.append("container source revision is invalid")
        if state not in {"clean", "dirty"}:
            errors.append(f"container source state is invalid: {state!r}")
        elif require_clean and state != "clean":
            errors.append(
                f"container source state is {state!r}, but a clean image is required"
            )
        if not isinstance(root, str) or not Path(root).is_dir():
            errors.append(f"container source root is missing: {root!r}")
        else:
            source_root = Path(root).resolve()

    frameworks = payload.get("frameworks")
    if not isinstance(frameworks, dict) or set(frameworks) != set(FRAMEWORKS):
        errors.append("container framework set must be exactly vllm and sglang")
        return errors

    for framework in FRAMEWORKS:
        evidence = frameworks.get(framework)
        if not isinstance(evidence, dict):
            errors.append(f"container {framework} evidence is missing")
            continue
        python_value = evidence.get("python")
        python: Path | None = None
        if not isinstance(python_value, str):
            errors.append(f"container {framework} Python path is missing")
        else:
            python = Path(python_value)
            if not python.is_file() or not os.access(python, os.X_OK):
                errors.append(f"container {framework} Python is missing or not executable")

        for label, key in (("provenance", "provenance"), ("DeepEP binary", "deep_ep_binary")):
            artifact = evidence.get(key)
            if not isinstance(artifact, dict):
                errors.append(f"container {framework} {label} evidence is missing")
                continue
            path_value = artifact.get("path")
            expected_sha = artifact.get("sha256")
            if not isinstance(path_value, str) or not isinstance(expected_sha, str):
                errors.append(f"container {framework} {label} evidence is malformed")
                continue
            path = Path(path_value)
            if not path.is_file():
                errors.append(f"container {framework} {label} is missing: {path}")
            elif sha256_file(path) != expected_sha:
                errors.append(f"container {framework} {label} SHA256 does not match")

        try:
            recorded_inventory = _validate_inventory(
                evidence.get("distribution_inventory"), label=framework
            )
        except ValueError as error:
            errors.append(str(error))
            recorded_inventory = None
        if python is not None and python.is_file() and source_root is not None:
            try:
                live_inventory = _live_inventory(python, source_root)
                if recorded_inventory is not None and live_inventory != recorded_inventory:
                    missing = sorted(set(recorded_inventory) - set(live_inventory))
                    extra = sorted(set(live_inventory) - set(recorded_inventory))
                    changed = sorted(
                        name
                        for name in set(recorded_inventory) & set(live_inventory)
                        if recorded_inventory[name] != live_inventory[name]
                    )
                    errors.append(
                        f"container {framework} distribution inventory drift: "
                        f"missing={missing}, extra={extra}, changed={changed}"
                    )
            except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
                errors.append(
                    f"cannot inspect live {framework} distribution inventory: {error}"
                )
    return errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    create.add_argument("--base-image", required=True)
    create.add_argument("--source-revision", required=True)
    create.add_argument("--source-state", choices=("clean", "dirty"), required=True)
    create.add_argument("--source-root", type=Path, required=True)
    create.add_argument("--environment-root", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--contract", type=Path, required=True)
    verify.add_argument("--require-clean", action="store_true")
    subparsers.add_parser("inventory")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "inventory":
        from record_environment import (
            distribution_inventory,
        )

        print(json.dumps(distribution_inventory(), sort_keys=True))
        return 0
    if args.command == "create":
        payload = build_contract(
            architecture=args.architecture,
            base_image=args.base_image,
            source_revision=args.source_revision,
            source_state=args.source_state,
            source_root=args.source_root,
            environment_root=args.environment_root,
        )
        atomic_write_json(args.output, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    payload = _read_object(args.contract)
    errors = validate_contract(payload, require_clean=args.require_clean)
    result = {
        "schema": "moeving-serving-container-verification-v1",
        "status": "passed" if not errors else "failed",
        "contract": str(args.contract.resolve()),
        "errors": errors,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
