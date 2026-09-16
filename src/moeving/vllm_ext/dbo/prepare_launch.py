#!/usr/bin/env python3
"""Emit (but do not execute) the paired A100 DBO off/on torchrun contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from collections.abc import Sequence
from pathlib import Path

from moeving.vllm_ext.dbo.external import build_launch_contract

DEFAULT_DEEPEP_PROVENANCE = Path(__file__).with_name("deepep_provenance.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--map", dest="map_path", type=Path, required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--window-start", type=int, default=256)
    parser.add_argument("--window-end", type=int, default=320)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--rpc-timeout-seconds", type=float, default=300.0)
    parser.add_argument(
        "--deepep-provenance",
        type=Path,
        default=DEFAULT_DEEPEP_PROVENANCE,
    )
    parser.add_argument("--no-dynamic-refills", action="store_true")
    args = parser.parse_args(argv)

    for label, path in (("workload", args.workload), ("map", args.map_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")
    if not args.model.is_dir() or not (args.model / "config.json").is_file():
        raise FileNotFoundError(
            f"model directory does not contain config.json: {args.model}"
        )

    common = [
        "--model",
        str(args.model.resolve()),
        "--workload",
        str(args.workload.resolve()),
        "--map",
        str(args.map_path.resolve()),
        "--arm-name",
        args.arm_name,
        "--concurrency",
        str(args.concurrency),
        "--window-start",
        str(args.window_start),
        "--window-end",
        str(args.window_end),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--rpc-timeout-seconds",
        str(args.rpc_timeout_seconds),
        "--deepep-provenance",
        str(args.deepep_provenance.resolve()),
    ]
    if not args.no_dynamic_refills:
        common.extend(("--dynamic-refills", "--strict-step-check"))

    contract = build_launch_contract(
        script=Path("moeving/vllm_ext/runners/decode_dbo_window.py"),
        output_directory=args.output_directory.resolve(),
        common_arguments=common,
    )
    contract["inputs"] = {
        "model": str(args.model.resolve()),
        "model_config_sha256": _sha256(args.model / "config.json"),
        "workload": str(args.workload.resolve()),
        "workload_sha256": _sha256(args.workload),
        "map": str(args.map_path.resolve()),
        "map_sha256": _sha256(args.map_path),
        "arm_name": args.arm_name,
        "deepep_provenance": str(args.deepep_provenance.resolve()),
        "deepep_provenance_sha256": (
            _sha256(args.deepep_provenance)
            if args.deepep_provenance.is_file()
            else None
        ),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.manifest.with_name(args.manifest.name + ".tmp")
    temporary.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.manifest)
    print(f"wrote {args.manifest}")
    for arm in contract["arms"]:
        print(f"[{arm['name']}] {shlex.join(arm['command'])}")


if __name__ == "__main__":
    main()
