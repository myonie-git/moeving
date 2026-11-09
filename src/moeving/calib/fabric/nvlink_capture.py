#!/usr/bin/env python3
"""NVLink / NVSwitch endpoint microcalibration (``torchrun`` script).

One run measures direct NCCL all-to-all phases on every rank of the box and
writes one microcalibration JSON.  Three independent runs are the usual
input of the endpoint fit (``python -m moeving.calib.fabric.nvlink``)::

    python -m torch.distributed.run --standalone --nproc_per_node=8 \\
        -m moeving.calib.fabric.nvlink_capture --output microcalibration_1.json

The measurement is deliberately a *microbenchmark*: it never loads route
traces or placement candidates, so the fitted rates are platform prices, not
a fitted placement evaluator.  Two traffic patterns are timed at several
rows-per-edge sizes:

* ``uniform``: every rank sends ``rows`` rows to every other rank;
* ``receive_hot``: the same total bytes, the same per-source outgoing volume
  and the same number of active peers, but most rows converge on one target
  rank, which raises the maximum receive volume without changing the fan-out.

Each case is timed with CUDA events around ``all_to_all_single`` (asynchronous
issue followed by ``wait``), ``warmup`` untimed calls, one device synchronize
and one barrier before the timed block, ``repeats`` timed calls, the per-rank
median of the repeats, and the maximum of the rank medians as the case
scalar.  The optional ``--core-profiles`` section times vLLM's fused MoE
kernel on every rank for a few received-row regimes; it needs vLLM in the
environment and is not required by the evaluator.

``torch`` is imported only inside :func:`main`, so this module (and its
``--self-check`` mode, which prints the traffic matrices) works on a machine
without a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "moeving-nvlink-microcalibration-v1"
COMPATIBLE_SCHEMAS = ("routeweaver-formula-platform-microcalibration-v1",)
PATTERNS = ("uniform", "receive_hot")
DEFAULT_FABRIC_ROWS = (2, 8, 64, 512)
DEFAULT_CORE_ROWS = (16, 64, 256, 1024)
DEFAULT_HIDDEN_SIZE = 4096


# ---------------------------------------------------------------------------
# Traffic matrices (pure numpy; ``matrix[src, dst]`` = rows sent src -> dst)
# ---------------------------------------------------------------------------


def uniform_matrix(world: int, rows: int) -> np.ndarray:
    """Every rank sends ``rows`` rows to every other rank."""

    if world < 2:
        raise ValueError("uniform traffic needs at least two ranks")
    if rows < 1:
        raise ValueError("rows per edge must be >= 1")
    result = np.full((world, world), int(rows), dtype=np.int64)
    np.fill_diagonal(result, 0)
    return result


def receive_hot_matrix(world: int, rows: int, *, target: int = 0) -> np.ndarray:
    """Uniform totals and fan-out, but most rows converge on ``target``.

    Every source keeps its uniform outgoing volume ``(world - 1) * rows`` and
    all ``world - 1`` active peers: a non-target source sends one row to each
    non-target peer and the remainder to ``target``; the target itself keeps a
    uniform fan-out.  This raises the maximum receive volume without letting
    the endpoint coefficient stand in for a peer-count change.
    """

    if world < 3:
        raise ValueError("receive_hot traffic needs at least three ranks")
    if rows < 2:
        raise ValueError("receive_hot rows must be >= 2 to keep every peer active")
    if not 0 <= target < world:
        raise ValueError("target must be a rank index")
    result = np.zeros((world, world), dtype=np.int64)
    outgoing = (world - 1) * int(rows)
    for source in range(world):
        for destination in range(world):
            if destination == source:
                continue
            if source == target:
                result[source, destination] = int(rows)
            elif destination == target:
                result[source, destination] = outgoing - (world - 2)
            else:
                result[source, destination] = 1
    return result


def traffic_matrix(pattern: str, world: int, rows: int) -> np.ndarray:
    if pattern == "uniform":
        return uniform_matrix(world, rows)
    if pattern == "receive_hot":
        return receive_hot_matrix(world, rows)
    raise ValueError(f"unknown traffic pattern {pattern!r}; expected one of {PATTERNS}")


def remote_summary(matrix: np.ndarray, row_bytes: int) -> dict[str, Any]:
    """Byte and row totals of the off-diagonal (remote) traffic of ``matrix``."""

    remote = np.asarray(matrix, dtype=np.int64).copy()
    np.fill_diagonal(remote, 0)
    return {
        "total_remote_bytes": int(remote.sum()) * int(row_bytes),
        "max_recv_remote_bytes": int(remote.sum(axis=0).max()) * int(row_bytes),
        "per_rank_send_rows": [int(value) for value in remote.sum(axis=1)],
        "per_rank_recv_rows": [int(value) for value in remote.sum(axis=0)],
    }


def parse_int_list(text: str, *, name: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in text.split(",") if item.strip())
    if not values:
        raise ValueError(f"{name} must list at least one integer")
    if any(value <= 0 for value in values):
        raise ValueError(f"{name} entries must be positive")
    return values


def parse_patterns(text: str) -> tuple[str, ...]:
    patterns = tuple(item.strip() for item in text.split(",") if item.strip())
    if not patterns:
        raise ValueError("at least one traffic pattern is required")
    unknown = [pattern for pattern in patterns if pattern not in PATTERNS]
    if unknown:
        raise ValueError(f"unknown traffic patterns {unknown}; expected {PATTERNS}")
    return patterns


def check_case_plan(world: int, patterns: Sequence[str], fabric_rows: Sequence[int]) -> None:
    """Fail before any measurement when a requested case cannot be built."""

    if world < 2:
        raise ValueError("the fabric microcalibration needs at least two ranks")
    if "receive_hot" in patterns:
        if world < 3:
            raise ValueError(
                "receive_hot needs at least three ranks; run --patterns uniform "
                "and fit with --uniform-only"
            )
        if min(fabric_rows) < 2:
            raise ValueError("receive_hot needs every --fabric-rows entry >= 2")


def self_check(
    world: int,
    *,
    patterns: Sequence[str] = PATTERNS,
    fabric_rows: Sequence[int] = DEFAULT_FABRIC_ROWS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
) -> dict[str, Any]:
    """Build every traffic matrix of a run without touching a GPU."""

    check_case_plan(world, patterns, fabric_rows)
    row_bytes = 2 * int(hidden_size)
    cases = []
    for pattern in patterns:
        for rows in fabric_rows:
            matrix = traffic_matrix(pattern, world, rows)
            cases.append(
                {
                    "pattern": pattern,
                    "rows_per_edge": int(rows),
                    "matrix": matrix.tolist(),
                    **remote_summary(matrix, row_bytes),
                }
            )
    return {"world_size": int(world), "reference_row_bytes": row_bytes, "cases": cases}


# ---------------------------------------------------------------------------
# Helpers shared by the distributed measurements
# ---------------------------------------------------------------------------


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(float(value) for value in values))


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def gather_rank_objects(dist: Any, value: dict[str, Any], world: int) -> list[dict[str, Any]]:
    gathered: list[dict[str, Any] | None] = [None] * world
    dist.all_gather_object(gathered, value)
    return [item for item in gathered if item is not None]


def _timed_samples(torch: Any, invoke: Any, *, repeats: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        invoke()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
    return samples


def measure_fabric_case(
    *,
    torch: Any,
    dist: Any,
    rank: int,
    world: int,
    matrix: np.ndarray,
    hidden_size: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Time one all-to-all traffic matrix on every rank (CUDA-event medians)."""

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    input_splits = matrix[rank].astype(int).tolist()
    output_splits = matrix[:, rank].astype(int).tolist()
    send = torch.randn((sum(input_splits), hidden_size), dtype=torch.bfloat16, device=device)
    receive = torch.empty((sum(output_splits), hidden_size), dtype=torch.bfloat16, device=device)

    def invoke() -> None:
        work = dist.all_to_all_single(
            receive,
            send,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            async_op=True,
        )
        work.wait()

    for _ in range(warmup):
        invoke()
    torch.cuda.synchronize(device)
    dist.barrier()
    samples = _timed_samples(torch, invoke, repeats=repeats)
    ranks = gather_rank_objects(
        dist,
        {"rank": rank, "samples_ms": samples, "median_ms": _median(samples)},
        world,
    )
    ranks.sort(key=lambda row: int(row["rank"]))
    return {
        "rank_max_ms": max(float(row["median_ms"]) for row in ranks),
        **remote_summary(matrix, hidden_size * 2),
        "rank_medians_ms": [float(row["median_ms"]) for row in ranks],
    }


def _model_geometry(model_name: str) -> dict[str, int]:
    """Hidden / intermediate / expert / top-k sizes of a packaged model profile."""

    from moeving.evaluator.model_profiles import load_model_profile

    spec = load_model_profile(model_name)
    w13 = spec.expert_programs[0].operators[0]
    return {
        "hidden_size": int(spec.hidden_size),
        "intermediate_size": int(w13.out_features) // 2,
        "experts": int(spec.num_experts),
        "top_k": int(spec.top_k),
    }


def measure_core(
    *,
    torch: Any,
    dist: Any,
    rank: int,
    world: int,
    received_rows: int,
    model_name: str,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Time vLLM's ``fused_experts`` on every rank for one received-row regime."""

    geometry = _model_geometry(model_name)
    if geometry["experts"] % world:
        raise ValueError(f"{model_name}: experts must divide evenly across {world} ranks")
    local_experts = geometry["experts"] // world
    hidden_size = geometry["hidden_size"]
    intermediate = geometry["intermediate_size"]
    top_k = geometry["top_k"]
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    w13 = torch.randn((local_experts, 2 * intermediate, hidden_size), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((local_experts, hidden_size, intermediate), dtype=torch.bfloat16, device=device) * 0.02
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    hidden = torch.randn((received_rows, hidden_size), dtype=torch.bfloat16, device=device)
    ids = (
        torch.arange(received_rows * top_k, device=device, dtype=torch.int32)
        .reshape(received_rows, top_k)
        .remainder(local_experts)
        .add_(rank * local_experts)
    )
    weights = torch.full((received_rows, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    expert_map = torch.full((geometry["experts"],), -1, dtype=torch.int32, device=device)
    start = rank * local_experts
    expert_map[start : start + local_experts] = torch.arange(local_experts, dtype=torch.int32, device=device)

    def invoke() -> None:
        fused_experts(
            hidden,
            w13,
            w2,
            weights,
            ids,
            inplace=False,
            global_num_experts=geometry["experts"],
            expert_map=expert_map,
        )

    for _ in range(warmup):
        invoke()
    torch.cuda.synchronize(device)
    dist.barrier()
    samples = _timed_samples(torch, invoke, repeats=repeats)
    ranks = gather_rank_objects(
        dist,
        {"rank": rank, "samples_ms": samples, "median_ms": _median(samples)},
        world,
    )
    ranks.sort(key=lambda row: int(row["rank"]))
    return {
        "profile": model_name,
        "received_rows": int(received_rows),
        "rank_tail_ms": max(float(row["median_ms"]) for row in ranks),
        "rank_medians_ms": [float(row["median_ms"]) for row in ranks],
        "local_experts": local_experts,
        "top_k": top_k,
    }


def _nvidia_smi_query() -> str | None:
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                *(["-i", ",".join(visible)] if visible else []),
                "--query-gpu=name,driver_version,clocks.max.sm",
                "--format=csv",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _nvidia_smi_topology() -> str | None:
    """``nvidia-smi topo -m``: the link class (NV#, PIX, PHB, NODE, SYS) joining every GPU pair."""

    try:
        result = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def visible_gpu_indices(environ: Mapping[str, str] | None = None) -> set[int] | None:
    """Physical indices named by ``CUDA_VISIBLE_DEVICES``; ``None`` when all cards are visible or it lists ids."""

    entries = [v.strip() for v in (os.environ if environ is None else environ).get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if entries and all(entry.isdigit() for entry in entries):
        return {int(entry) for entry in entries}
    return None


def gpu_link_classes(topology: str | None, only: Iterable[int] | None = None) -> dict[str, int]:
    """Count the GPU-to-GPU link classes of an ``nvidia-smi topo -m`` matrix.

    ``{"NV18": 56}`` on an eight-GPU NVSwitch box (every ordered pair over 18
    NVLink lanes); ``PIX`` / ``PHB`` / ``NODE`` / ``SYS`` entries mean the pair
    talks over PCIe, where the endpoint model of this chain does not apply.
    ``only`` restricts the count to pairs of those physical indices.
    """

    counts: dict[str, int] = {}
    if not topology:
        return counts
    keep = None if only is None else {f"GPU{int(index)}" for index in only}
    header: list[str] = []
    for line in _ANSI.sub("", topology).splitlines():  # nvidia-smi underlines the header even off a terminal
        cells = line.split()
        if not cells:
            continue
        if cells[0] == "GPU0" and len(cells) > 1 and cells[1].startswith("GPU"):
            header = cells
            continue
        if header and cells[0].startswith("GPU") and cells[0][3:].isdigit() and (keep is None or cells[0] in keep):
            for column, value in zip(header, cells[1:], strict=False):
                if column.startswith("GPU") and column != cells[0] and value != "X" and (keep is None or column in keep):
                    counts[value] = counts.get(value, 0) + 1
    return counts


def provenance_block(torch: Any, devices: Sequence[str], argv: Sequence[str]) -> dict[str, Any]:
    """Machine identity without secrets: hashed hostname, device names, driver, link classes."""

    from moeving.calib.provenance import nccl_environment, public_argv

    host_digest = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:16]
    topology = _nvidia_smi_topology()
    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_sha256_16": host_digest,
        "devices": list(devices),
        "nvidia_smi": _nvidia_smi_query(),
        "gpu_link_classes": gpu_link_classes(topology, visible_gpu_indices()),
        "nccl_env": nccl_environment(),
        "torch": str(torch.__version__),
        "argv": public_argv(argv),
        "generator": "moeving-calibrate fabric nvlink capture",
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m moeving.calib.fabric.nvlink_capture",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, help="microcalibration JSON to write (rank 0)")
    parser.add_argument(
        "--fabric-rows",
        default=",".join(str(v) for v in DEFAULT_FABRIC_ROWS),
        help="rows per edge for every traffic case (comma list)",
    )
    parser.add_argument(
        "--patterns",
        default=",".join(PATTERNS),
        help=f"traffic patterns to time (comma list from {PATTERNS})",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=DEFAULT_HIDDEN_SIZE,
        help="bf16 hidden width of one routed row (row bytes = 2 * hidden)",
    )
    parser.add_argument(
        "--core-profiles",
        default="",
        help="optional comma list of packaged model profiles to time vLLM fused_experts on",
    )
    parser.add_argument(
        "--core-rows",
        default=",".join(str(v) for v in DEFAULT_CORE_ROWS),
        help="received-row regimes for the optional core section",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing --output")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="print the traffic matrices for --world ranks and exit (no GPU, no torch)",
    )
    parser.add_argument("--world", type=int, default=8, help="rank count for --self-check")
    return parser


def _run_self_check(args: argparse.Namespace) -> int:
    report = self_check(
        args.world,
        patterns=parse_patterns(args.patterns),
        fabric_rows=parse_int_list(args.fabric_rows, name="--fabric-rows"),
        hidden_size=args.hidden_size,
    )
    print(json.dumps(report, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.self_check:
            return _run_self_check(args)
        if args.output is None:
            parser.error("--output is required (or use --self-check)")
        if args.output.exists() and not args.overwrite:
            raise SystemExit(f"refusing to overwrite {args.output} (pass --overwrite)")
        if min(args.warmup, args.repeats) < 1:
            raise SystemExit("warmup and repeats must be positive")
        if args.hidden_size < 1:
            raise SystemExit("--hidden-size must be positive")
        fabric_rows = parse_int_list(args.fabric_rows, name="--fabric-rows")
        patterns = parse_patterns(args.patterns)
        core_profiles = tuple(item.strip() for item in args.core_profiles.split(",") if item.strip())
        core_rows = parse_int_list(args.core_rows, name="--core-rows") if core_profiles else ()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        import torch
        import torch.distributed as dist

        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        check_case_plan(world, patterns, fabric_rows)
        device_rows = gather_rank_objects(
            dist,
            {
                "rank": rank,
                "name": torch.cuda.get_device_name(local_rank),
                "sm": int(torch.cuda.get_device_properties(local_rank).multi_processor_count),
            },
            world,
        )
        device_rows.sort(key=lambda row: int(row["rank"]))
        devices = [f"{row['name']} (sm={row['sm']})" for row in device_rows]

        core: dict[str, dict[str, Any]] = {}
        for model_name in core_profiles:
            geometry = _model_geometry(model_name)
            samples = [
                measure_core(
                    torch=torch,
                    dist=dist,
                    rank=rank,
                    world=world,
                    received_rows=rows,
                    model_name=model_name,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                for rows in core_rows
            ]
            core[model_name] = {
                "local_experts": geometry["experts"] // world,
                "top_k": geometry["top_k"],
                "samples": samples,
            }

        fabric: list[dict[str, Any]] = []
        for pattern in patterns:
            for rows in fabric_rows:
                sample = measure_fabric_case(
                    torch=torch,
                    dist=dist,
                    rank=rank,
                    world=world,
                    matrix=traffic_matrix(pattern, world, rows),
                    hidden_size=args.hidden_size,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                sample.update({"pattern": pattern, "rows_per_edge": int(rows)})
                fabric.append(sample)

        if rank == 0:
            payload: dict[str, Any] = {
                "schema": SCHEMA,
                "compatible_schemas": list(COMPATIBLE_SCHEMAS),
                "fabric": {
                    "reference_row_bytes": 2 * int(args.hidden_size),
                    "patterns": list(patterns),
                    "rows_per_edge": list(fabric_rows),
                    "samples": fabric,
                },
                "runtime": {
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "nccl": list(torch.cuda.nccl.version()),
                    "world_size": world,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                },
                "provenance": provenance_block(torch, devices, sys.argv if argv is None else argv),
            }
            if core:
                reference = "qwen235b" if "qwen235b" in core else next(iter(core))
                payload["core"] = {"reference_profile": reference, "profiles": core}
            atomic_json(args.output, payload)
            print(args.output)
        dist.barrier()
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001 - report and fail the torchrun job
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
