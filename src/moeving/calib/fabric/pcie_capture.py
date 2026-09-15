"""Capture all-to-all phase envelopes on a PCIe host (``torchrun``, any world size).

Every registered scenario is a directed traffic matrix ``M[src][dst]`` in rows
of ``row_bytes`` bytes.  The dispatch phase moves ``M``, the combine phase moves
``M.T``, each as one ``all_to_all_single``.  Around the host-side enqueue of
every measured phase the process pushes the NVTX range::

    moeving|<scenario>|<phase>|<trial>|<rank>

so that an Nsight Systems export (``nsys profile --trace=cuda,nvtx``) lets
:mod:`moeving.calib.fabric.nsys_extract` recover the GPU-side envelope of the
NCCL SendRecv kernel per rank.  The script also keeps a CUDA-event ledger
(per-rank elapsed time of the call, rank-max per trial) so a run without
Nsight still yields a coarse, host-enclosed measurement.

A ``--stagger-us`` value delays the release of the first half of the ranks by a
GPU-side sleep before the collective, which exercises the ready-time model the
evaluator uses (ranks that start late).  The sleep is calibrated in cycles at
start-up on every rank.

Only the ``--catalog-only`` path is exercised in the test suite; the collective
path needs GPUs and is run through::

    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \\
        --export=sqlite -o <capture> \\
        torchrun --standalone --nproc_per_node=<W> \\
        -m moeving.calib.fabric.pcie_capture --output <capture>.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from moeving.calib.fabric.nsys_extract import LEGACY_CALIBRATION_SCENARIOS, phase_label

CAPTURE_SCHEMA = "moeving-pcie-capture-v1"
DEFAULT_ROWS = 512
DEFAULT_ROW_BYTES = 8192  # hidden 4096 x bf16
SCENARIO_ORDER = ("BAL", "RECV_HOT", "SEND_HOT", "INTRA_DOMAIN", "CROSS_DOMAIN")
#: The balanced scenario (and its byte-identical control) calibrates the host rate.
CALIBRATION_SCENARIOS = tuple(LEGACY_CALIBRATION_SCENARIOS)

Matrix = list[list[int]]


# --------------------------------------------------------------------- matrices


def uniform_matrix(world: int, rows: int) -> Matrix:
    return [[0 if s == d else int(rows) for d in range(world)] for s in range(world)]


def receive_hot_matrix(world: int, rows: int, *, target: int = 0) -> Matrix:
    """Every source keeps its outgoing volume; most of it lands on ``target``."""

    if rows < 2:
        raise ValueError("receive-hot rows must be >= 2 to keep every edge active")
    outgoing = (world - 1) * int(rows)
    matrix = [[0] * world for _ in range(world)]
    for s in range(world):
        for d in range(world):
            if s == d:
                continue
            if s == target:
                matrix[s][d] = int(rows)
            elif d == target:
                matrix[s][d] = outgoing - (world - 2)
            else:
                matrix[s][d] = 1
    return matrix


def send_hot_matrix(world: int, rows: int, *, source: int = 0) -> Matrix:
    """The transpose of receive-hot: one source pushes most of the traffic."""

    hot = receive_hot_matrix(world, rows, target=source)
    return [[hot[d][s] for d in range(world)] for s in range(world)]


def intra_domain_matrix(world: int, rows: int, node_by_rank: Sequence[int]) -> Matrix:
    return [
        [0 if s == d or node_by_rank[s] != node_by_rank[d] else int(rows) for d in range(world)]
        for s in range(world)
    ]


def cross_domain_matrix(world: int, rows: int, node_by_rank: Sequence[int]) -> Matrix:
    return [
        [0 if s == d or node_by_rank[s] == node_by_rank[d] else int(rows) for d in range(world)]
        for s in range(world)
    ]


def stagger_vector(world: int, stagger_us: float) -> list[float]:
    """Delay the first half of the ranks; the second half releases immediately."""

    return [float(stagger_us) if r < world // 2 else 0.0 for r in range(world)]


def scenario_catalog(
    world: int,
    rows: int = DEFAULT_ROWS,
    *,
    node_by_rank: Sequence[int] | None = None,
    stagger_us: float = 0.0,
    scenarios: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Registered scenarios: ``{name: {"rows_sr": M, "stagger_us_r": [...], "split": ...}}``."""

    if world < 2:
        raise ValueError("world must be >= 2")
    if node_by_rank is not None and len(node_by_rank) != world:
        raise ValueError("node_by_rank must have one entry per rank")
    domains = len(set(node_by_rank)) if node_by_rank is not None else 1
    wanted = list(scenarios) if scenarios is not None else list(SCENARIO_ORDER)
    catalog: dict[str, dict[str, Any]] = {}

    def add(name: str, matrix: Matrix, stagger: Sequence[float] | None = None) -> None:
        catalog[name] = {
            "rows_sr": matrix,
            "stagger_us_r": list(stagger) if stagger is not None else [0.0] * world,
            "split": "calibration" if name in CALIBRATION_SCENARIOS else "heldout",
        }

    for name in wanted:
        if name == "BAL":
            add("BAL", uniform_matrix(world, rows))
            add("BAL_CONTROL", uniform_matrix(world, rows))
        elif name == "RECV_HOT":
            add("RECV_HOT", receive_hot_matrix(world, rows))
        elif name == "SEND_HOT":
            add("SEND_HOT", send_hot_matrix(world, rows))
        elif name in ("INTRA_DOMAIN", "CROSS_DOMAIN"):
            if node_by_rank is None or domains < 2:
                continue  # needs at least two host domains
            builder = intra_domain_matrix if name == "INTRA_DOMAIN" else cross_domain_matrix
            add(name, builder(world, rows, node_by_rank))
        else:
            raise ValueError(f"unknown scenario {name!r}; known: {SCENARIO_ORDER}")
    if stagger_us > 0.0:
        for name in [n for n in ("BAL", "RECV_HOT") if n in catalog]:
            add(f"{name}_STAGGER", catalog[name]["rows_sr"], stagger_vector(world, stagger_us))
    return catalog


def strip_option(argv: Sequence[str], name: str) -> list[str]:
    """``argv`` without ``name`` and its value (``--name value`` or ``--name=value``)."""

    out: list[str] = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg == name:
            skip = True
            continue
        if arg.startswith(name + "="):
            continue
        out.append(arg)
    return out


def nsys_command(capture_prefix: str, world: int, script_args: Sequence[str], *, python: str | None = None) -> str:
    """The Nsight Systems wrapper that produces the SQLite export the extractor reads.

    torchrun is launched through ``python -m torch.distributed.run`` of the
    interpreter that prints the command (or ``python``), so the ranks run on
    the calibration environment rather than whatever ``torchrun`` is on PATH.
    """

    inner = " ".join(
        [
            python or sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            "-m",
            "moeving.calib.fabric.pcie_capture",
            *script_args,
        ]
    )
    return (
        "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none "
        f"--export=sqlite --force-overwrite=true -o {capture_prefix} {inner}"
    )


# ----------------------------------------------------------------------- torchrun


def _calibrate_sleep(torch: Any, device: Any) -> float:
    """Nanoseconds per ``torch.cuda._sleep`` cycle on this device."""

    cycles = 1_000_000
    torch.cuda.synchronize(device)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(5):
        begin.record()
        torch.cuda._sleep(cycles)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1e6 / cycles)
    return statistics.median(samples)


def _all_to_all(dist: Any, receive: Any, send: Any, output_splits: list[int], input_splits: list[int]) -> None:
    """One ``all_to_all_single`` (asynchronous enqueue, then wait), the measured unit."""

    work = dist.all_to_all_single(
        receive,
        send,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        async_op=True,
    )
    work.wait()


def _run_collectives(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    node_by_rank = _parse_ints(args.node_by_rank) if args.node_by_rank else None
    catalog = scenario_catalog(
        world,
        args.rows,
        node_by_rank=node_by_rank,
        stagger_us=args.stagger_us,
        scenarios=_parse_names(args.scenarios),
    )
    ns_per_cycle = _calibrate_sleep(torch, device)
    ledger: dict[str, dict[str, list[list[float]]]] = {}
    row_elems = args.row_bytes // 2  # bf16 elements per row

    for name, definition in catalog.items():
        dispatch = definition["rows_sr"]
        combine = [[dispatch[d][s] for d in range(world)] for s in range(world)]
        delay_ns = definition["stagger_us_r"][rank] * 1e3
        ledger[name] = {"dispatch": [], "combine": []}
        for phase, matrix in (("dispatch", dispatch), ("combine", combine)):
            input_splits = [int(matrix[rank][d]) for d in range(world)]
            output_splits = [int(matrix[s][rank]) for s in range(world)]
            send = torch.randn((max(sum(input_splits), 1), row_elems), dtype=torch.bfloat16, device=device)
            receive = torch.empty((max(sum(output_splits), 1), row_elems), dtype=torch.bfloat16, device=device)
            buffers = (receive[: sum(output_splits)], send[: sum(input_splits)], output_splits, input_splits)

            for _ in range(args.warmup):
                _all_to_all(dist, *buffers)
            torch.cuda.synchronize(device)
            for trial in range(args.trials):
                dist.barrier()
                torch.cuda.synchronize(device)
                if delay_ns > 0:
                    torch.cuda._sleep(int(delay_ns / ns_per_cycle))
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                torch.cuda.nvtx.range_push(phase_label(name, phase, trial, rank))
                try:
                    begin.record()
                    _all_to_all(dist, *buffers)
                    end.record()
                finally:
                    torch.cuda.nvtx.range_pop()
                end.synchronize()
                elapsed_ms = float(begin.elapsed_time(end))
                gathered: list[float | None] = [None] * world
                dist.all_gather_object(gathered, elapsed_ms)
                ledger[name][phase].append([float(v) for v in gathered if v is not None])
    dist.barrier()
    result = {
        "schema": CAPTURE_SCHEMA,
        "world": world,
        "row_bytes": int(args.row_bytes),
        "rows": int(args.rows),
        "trials": int(args.trials),
        "warmup": int(args.warmup),
        "node_by_rank": node_by_rank,
        "scenarios": catalog,
        "calibration_scenarios": list(CALIBRATION_SCENARIOS),
        "event_ledger_ms": ledger,
        "event_ledger_semantics": (
            "per-rank CUDA-event elapsed time of the all_to_all_single call per trial; "
            "host-enclosed, not the GPU kernel envelope; rank-max is a coarse fallback"
        ),
        "sleep_ns_per_cycle": ns_per_cycle,
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": list(torch.cuda.nccl.version()),
            "device": torch.cuda.get_device_name(device),
        },
    }
    if rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    dist.destroy_process_group()
    return result


def rank_max_ledger(capture: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Median over trials of the rank-max event time, in ns, per scenario and phase."""

    out: dict[str, dict[str, float]] = {}
    for name, phases in capture["event_ledger_ms"].items():
        out[name] = {
            phase: statistics.median(max(trial) for trial in trials) * 1e6
            for phase, trials in phases.items()
            if trials
        }
    return out


# ---------------------------------------------------------------------------- CLI


def _parse_ints(text: str) -> list[int]:
    return [int(v) for v in text.replace(";", ",").split(",") if v.strip()]


def _parse_names(text: str | None) -> list[str] | None:
    if text is None:
        return None
    return [v.strip() for v in text.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moeving.calib.fabric.pcie_capture",
        description="All-to-all phase capture for the PCIe host-staging fit (run under torchrun).",
    )
    parser.add_argument("--output", type=Path, help="capture JSON (event ledger + catalog)")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="rows per directed edge of the balanced scenario")
    parser.add_argument("--row-bytes", type=int, default=DEFAULT_ROW_BYTES)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--stagger-us", type=float, default=0.0, help="delay the first half of the ranks by this much")
    parser.add_argument("--node-by-rank", help="host domain per rank (enables INTRA/CROSS_DOMAIN scenarios)")
    parser.add_argument("--scenarios", help=f"comma list, default {','.join(SCENARIO_ORDER)}")
    parser.add_argument("--world", type=int, help="world size for --catalog-only / --nsys-command")
    parser.add_argument("--catalog-only", action="store_true", help="print the scenario matrices and exit (no torch)")
    parser.add_argument("--nsys-command", metavar="PREFIX", help="print the Nsight wrapper command for capture PREFIX and exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.catalog_only or args.nsys_command:
        world = args.world or int(os.environ.get("WORLD_SIZE", 0))
        if world < 2:
            parser.error("--world is required for --catalog-only / --nsys-command")
        if args.catalog_only:
            node_by_rank = _parse_ints(args.node_by_rank) if args.node_by_rank else None
            catalog = scenario_catalog(
                world,
                args.rows,
                node_by_rank=node_by_rank,
                stagger_us=args.stagger_us,
                scenarios=_parse_names(args.scenarios),
            )
            print(json.dumps({"schema": CAPTURE_SCHEMA, "world": world, "row_bytes": args.row_bytes, "scenarios": catalog}, indent=1))
            return 0
        passthrough = strip_option(strip_option(list(argv if argv is not None else sys.argv[1:]), "--nsys-command"), "--world")
        if "--output" not in passthrough:
            passthrough += ["--output", f"{args.nsys_command}.json"]
        print(nsys_command(args.nsys_command, world, passthrough))
        return 0
    if args.output is None:
        parser.error("--output is required when running the collectives")
    if args.trials < 1 or args.warmup < 0 or args.rows < 2:
        parser.error("trials >= 1, warmup >= 0, rows >= 2")
    _run_collectives(args)
    return 0


__all__ = [
    "CALIBRATION_SCENARIOS",
    "CAPTURE_SCHEMA",
    "SCENARIO_ORDER",
    "cross_domain_matrix",
    "intra_domain_matrix",
    "main",
    "nsys_command",
    "rank_max_ledger",
    "receive_hot_matrix",
    "scenario_catalog",
    "strip_option",
    "send_hot_matrix",
    "stagger_vector",
    "uniform_matrix",
]


if __name__ == "__main__":
    raise SystemExit(main())
