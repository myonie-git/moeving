"""Fit the PCIe host-staging service rate and write the platform specification.

On a PCIe host without peer-to-peer links, NCCL stages every all-to-all row
through host shared memory.  The evaluator models this with a compact port-fluid
resource graph: one GPU TX endpoint and one GPU RX endpoint per rank at a fixed
PCIe rate, plus host-side copy resources shared by everything that crosses the
host (one per NUMA domain and one per domain pair on a multi-domain machine).

Exactly one parameter is calibrated: the effective shared host service rate,
in bytes per nanosecond.  It is found by a deterministic log-grid search that
minimises the mean relative error between the predicted and the observed phase
makespan over the *calibration* cases (the balanced scenarios); every other
scenario is reported held out.  The endpoint rate stays fixed at the PCIe
nominal value.  The search is the one used for the paper's RTX 3090 platform,
so re-running it on the shipped cases reproduces its host rate bit for bit.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from moeving.calib.fabric.nsys_extract import (
    CALIBRATION_SPLIT,
    HELDOUT_SPLIT,
    load_cases_document,
)
from moeving.calib.platform_json import sha256_file, write_platform_spec
from moeving.evaluator.comm.port_fluid import PortResourceUse
from moeving.evaluator.comm.port_resource_graph import ResourceGraphPortFluidA2ACompletion

GENERATOR = "moeving-calibrate fabric pcie"
PCIE_ENDPOINT_BYTES_PER_NS = 25.0  # PCIe 4.0 x16 nominal, held fixed by the fit
DEFAULT_FIXED_ITERATIONS = 3

GraphBuilder = Callable[[float, float], ResourceGraphPortFluidA2ACompletion]


@dataclass(frozen=True)
class PhaseCase:
    """One observed all-to-all phase: traffic, release skew and makespan."""

    id: str
    scenario: str
    phase: str
    split: str
    rows_sr: tuple[tuple[int, ...], ...]
    release_ns_r: tuple[float, ...]
    actual_ns: float

    @property
    def world(self) -> int:
        return len(self.release_ns_r)

    @property
    def release_skew_ns(self) -> float:
        return max(self.release_ns_r) - min(self.release_ns_r)


@dataclass(frozen=True)
class PhaseCaseSet:
    world: int
    row_bytes: int
    cases: tuple[PhaseCase, ...]
    document: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def calibration(self) -> tuple[PhaseCase, ...]:
        return tuple(case for case in self.cases if case.split == CALIBRATION_SPLIT)


def case_set_from_document(document: Mapping[str, Any]) -> PhaseCaseSet:
    world = int(document["world"])
    cases = []
    for raw in document["cases"]:
        rows = tuple(tuple(int(v) for v in row) for row in raw["rows_sr"])
        release = tuple(float(v) for v in raw["release_ns_r"])
        if len(release) != world or len(rows) != world or any(len(r) != world for r in rows):
            raise ValueError(f"case {raw.get('id')!r} does not match world={world}")
        cases.append(
            PhaseCase(
                id=str(raw["id"]),
                scenario=str(raw["scenario"]),
                phase=str(raw["phase"]),
                split=str(raw["split"]),
                rows_sr=rows,
                release_ns_r=release,
                actual_ns=float(raw["actual_ns"]),
            )
        )
    if not any(case.split == CALIBRATION_SPLIT for case in cases):
        raise ValueError("phase cases contain no calibration split")
    return PhaseCaseSet(world=world, row_bytes=int(document["row_bytes"]), cases=tuple(cases), document=document)


def load_cases(path: str | Path) -> PhaseCaseSet:
    return case_set_from_document(load_cases_document(path))


# ------------------------------------------------------------------- resource graphs


def single_domain_graph(
    world: int,
    host_bytes_per_ns: float,
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS,
    *,
    fixed_iterations: int | None = DEFAULT_FIXED_ITERATIONS,
    platform_name: str = "host_shm_single_domain",
) -> ResourceGraphPortFluidA2ACompletion:
    """GPU TX -> one shared host copy path -> GPU RX, every rank on one host domain.

    This is the graph the paper's RTX 3090 host rate was fitted on (four GPUs
    of one NUMA domain, NCCL forced through host shared memory).
    """

    shared = ("host_shm", "shared_copy_path")
    capacity: dict[tuple[object, ...], float] = {shared: float(host_bytes_per_ns)}
    paths = []
    for src in range(world):
        tx = ("pcie", "gpu_tx", src)
        capacity[tx] = float(endpoint_bytes_per_ns)
        row: list[tuple[PortResourceUse, ...]] = []
        for dst in range(world):
            if src == dst:
                row.append(())
                continue
            rx = ("pcie", "gpu_rx", dst)
            capacity[rx] = float(endpoint_bytes_per_ns)
            row.append(
                (
                    PortResourceUse(tx, ("source_input", src)),
                    PortResourceUse(shared, ("host_input", src)),
                    PortResourceUse(rx, ("host_input", src)),
                )
            )
        paths.append(tuple(row))
    return ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=tuple(paths),
        capacity_bytes_per_ns=capacity,
        active_startup_ns=0.0,
        receiver_gate_eta=0.0,
        policy="port_equal_share",
        fixed_iterations=fixed_iterations,
        platform_name=platform_name,
    )


def numa_graph(
    node_by_rank: Sequence[int],
    host_bytes_per_ns: float,
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS,
    *,
    fixed_iterations: int | None = DEFAULT_FIXED_ITERATIONS,
    card: str = "pcie",
) -> ResourceGraphPortFluidA2ACompletion:
    """The evaluator's multi-domain host-staging graph (``platform_pcie.build_numa_wpf``)."""

    from moeving.evaluator.platform_pcie import build_numa_wpf

    return build_numa_wpf(
        topology="numa",
        host_bytes_per_ns=float(host_bytes_per_ns),
        endpoint_bytes_per_ns=float(endpoint_bytes_per_ns),
        fixed_iterations=fixed_iterations,
        node_by_rank=tuple(int(v) for v in node_by_rank),
        card=card,
    )


def graph_builder_for(
    world: int,
    node_by_rank: Sequence[int] | None = None,
    *,
    fixed_iterations: int | None = DEFAULT_FIXED_ITERATIONS,
    card: str = "pcie",
) -> tuple[GraphBuilder, str]:
    """Pick the graph family that matches the calibration machine.

    One host domain (or no domain information) selects the single shared copy
    path; several domains select the evaluator's NUMA graph.
    """

    if node_by_rank is None or len(set(int(v) for v in node_by_rank)) <= 1:

        def single(host: float, endpoint: float) -> ResourceGraphPortFluidA2ACompletion:
            return single_domain_graph(world, host, endpoint, fixed_iterations=fixed_iterations)

        return single, "host_shm_single_domain"
    if len(node_by_rank) != world:
        raise ValueError("node_by_rank must have one entry per rank")
    nodes = tuple(int(v) for v in node_by_rank)

    def numa(host: float, endpoint: float) -> ResourceGraphPortFluidA2ACompletion:
        return numa_graph(nodes, host, endpoint, fixed_iterations=fixed_iterations, card=card)

    return numa, "host_shm_numa"


# ----------------------------------------------------------------------------- fit


def predict_case(model: ResourceGraphPortFluidA2ACompletion, case: PhaseCase, row_bytes: int) -> float:
    """Predicted makespan of one phase from its release vector and traffic."""

    result = model.complete(case.release_ns_r, case.rows_sr, int(row_bytes), phase=case.phase, layer=0)
    return max(result.done_ns_r) - min(case.release_ns_r)


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


@dataclass(frozen=True)
class FitResult:
    host_bytes_per_ns: float
    endpoint_bytes_per_ns: float
    graph_name: str
    world: int
    row_bytes: int
    calibration_case_ids: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    summary: tuple[dict[str, Any], ...]
    search: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_row(self, split: str, phase: str) -> dict[str, Any]:
        for row in self.summary:
            if row["split"] == split and row["phase"] == phase:
                return row
        raise KeyError((split, phase))


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Median / p90 / max relative error per (split, phase), including totals."""

    output = []
    for split in (CALIBRATION_SPLIT, HELDOUT_SPLIT, "all"):
        for phase in ("dispatch", "combine", "all"):
            group = [
                row
                for row in rows
                if (split == "all" or row["split"] == split)
                and (phase == "all" or row["phase"] == phase)
            ]
            errors = [float(row["relative_error"]) for row in group]
            output.append(
                {
                    "split": split,
                    "phase": phase,
                    "case_count": len(group),
                    "median_re": statistics.median(errors) if errors else None,
                    "p90_re": _percentile(errors, 0.90) if errors else None,
                    "max_re": max(errors) if errors else None,
                }
            )
    return output


def fit_shared_host_bandwidth(
    cases: PhaseCaseSet | Sequence[PhaseCase],
    *,
    graph_builder: GraphBuilder,
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS,
    row_bytes: int | None = None,
    low: float = 0.25,
    high: float = 100.0,
    points: int = 121,
    rounds: int = 4,
    floor: float = 0.05,
    graph_name: str = "custom",
) -> FitResult:
    """Deterministic log-grid search of the shared host rate (bytes per ns).

    Each round scans ``points`` log-spaced rates in ``[low, high]``, keeps the
    rate with the smallest mean relative makespan error over the calibration
    cases (first minimum wins), and narrows the interval to one grid step around
    it; ``rounds`` rounds in total.  No SciPy is involved, so the result depends
    only on the cases and the graph.
    """

    if isinstance(cases, PhaseCaseSet):
        case_list = list(cases.cases)
        row_bytes = cases.row_bytes if row_bytes is None else row_bytes
        world = cases.world
    else:
        case_list = list(cases)
        if row_bytes is None:
            raise ValueError("row_bytes is required when cases are given as a sequence")
        world = case_list[0].world if case_list else 0
    calibration = [case for case in case_list if case.split == CALIBRATION_SPLIT]
    if not calibration:
        raise ValueError("no calibration cases (split == 'calibration')")
    if points < 2 or rounds < 1 or not 0 < low < high:
        raise ValueError("invalid grid parameters")

    def objective(bandwidth: float) -> float:
        return statistics.mean(
            abs(predict_case(graph_builder(bandwidth, endpoint_bytes_per_ns), case, row_bytes) - case.actual_ns)
            / case.actual_ns
            for case in calibration
        )

    winner = 1.0
    lo, hi = float(low), float(high)
    trace = []
    for _round in range(rounds):
        grid = [
            math.exp(math.log(lo) + index * (math.log(hi) - math.log(lo)) / (points - 1))
            for index in range(points)
        ]
        winner = min(grid, key=objective)
        step = math.exp((math.log(hi) - math.log(lo)) / (points - 1))
        trace.append({"low": lo, "high": hi, "winner": winner})
        lo = max(floor, winner / step)
        hi = winner * step

    model = graph_builder(winner, endpoint_bytes_per_ns)
    rows = []
    for case in case_list:
        predicted = predict_case(model, case, row_bytes)
        rows.append(
            {
                "id": case.id,
                "scenario": case.scenario,
                "split": case.split,
                "phase": case.phase,
                "actual_ns": case.actual_ns,
                "predicted_ns": predicted,
                "relative_error": abs(predicted - case.actual_ns) / case.actual_ns,
                "formula_over_actual": predicted / case.actual_ns,
                "release_skew_ns": case.release_skew_ns,
            }
        )
    return FitResult(
        host_bytes_per_ns=float(winner),
        endpoint_bytes_per_ns=float(endpoint_bytes_per_ns),
        graph_name=graph_name,
        world=int(world),
        row_bytes=int(row_bytes),
        calibration_case_ids=tuple(case.id for case in calibration),
        rows=tuple(rows),
        summary=tuple(summarize_rows(rows)),
        search={
            "objective": "mean relative makespan error over calibration cases",
            "grid": {"low": low, "high": high, "points": points, "rounds": rounds, "floor": floor},
            "rounds": trace,
            "model": model.name,
        },
    )


def fit_cases(
    cases: PhaseCaseSet,
    *,
    node_by_rank: Sequence[int] | None = None,
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS,
    fixed_iterations: int | None = DEFAULT_FIXED_ITERATIONS,
    card: str = "pcie",
) -> FitResult:
    """Fit with the graph family that matches the calibration machine."""

    builder, name = graph_builder_for(cases.world, node_by_rank, fixed_iterations=fixed_iterations, card=card)
    return fit_shared_host_bandwidth(
        cases, graph_builder=builder, endpoint_bytes_per_ns=endpoint_bytes_per_ns, graph_name=name
    )


# ------------------------------------------------------------------- platform spec


def build_platform_spec(
    *,
    name: str,
    card: str,
    card_profile: str,
    node_by_rank: Sequence[int],
    host_bytes_per_ns: float,
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS,
    solver: str = "exact",
    fixed_iterations: int = DEFAULT_FIXED_ITERATIONS,
    world_size: int | None = None,
    description: str | None = None,
    report_solver: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluator platform specification of kind ``pcie_numa_wpf``."""

    nodes = [int(v) for v in node_by_rank]
    world = len(nodes) if world_size is None else int(world_size)
    if world != len(nodes):
        raise ValueError("world_size must equal len(node_by_rank)")
    domains = len(set(nodes))
    spec: dict[str, Any] = {
        "name": name,
        "description": description
        or (
            f"{world}x {card} over PCIe with host shared-memory staging, "
            f"{domains} host domain{'s' if domains != 1 else ''}"
        ),
        "kind": "pcie_numa_wpf",
        "world_size": world,
        "card": card,
        "card_profile": card_profile,
        "topology": "numa",
        "node_by_rank": nodes,
        "host_bytes_per_ns": float(host_bytes_per_ns),
        "endpoint_bytes_per_ns": float(endpoint_bytes_per_ns),
        "solver": solver,
        "fixed_iterations": int(fixed_iterations),
        "report_solver": report_solver or solver,
        "contract": {"phase_release": "rank_ready", "schedule": "settled"},
    }
    if provenance:
        spec["provenance"] = dict(provenance)
    return spec


def write_platform(path: str | Path, spec: Mapping[str, Any], *, provenance: Mapping[str, Any] | None = None) -> Path:
    return write_platform_spec(path, spec, generator=GENERATOR, provenance=provenance)


def fit_provenance(result: FitResult, *, cases_path: str | Path | None = None, numa_receipt: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Provenance block for the platform JSON: what was fitted on what."""

    block: dict[str, Any] = {
        "fit": {
            "host_bytes_per_ns": result.host_bytes_per_ns,
            "endpoint_bytes_per_ns": result.endpoint_bytes_per_ns,
            "graph": result.graph_name,
            "calibration_world": result.world,
            "row_bytes": result.row_bytes,
            "calibration_cases": list(result.calibration_case_ids),
            "search": result.search,
            "accuracy": [row for row in result.summary if row["case_count"]],
        }
    }
    if cases_path is not None:
        block["phase_cases"] = {"path": Path(cases_path).name, "sha256": sha256_file(cases_path)}
    if numa_receipt is not None:
        block["numa"] = {
            key: numa_receipt[key]
            for key in ("grouping_basis", "domain_groups", "node_by_rank", "cuda_visible_devices")
            if key in numa_receipt
        }
    return block


# ----------------------------------------------------------------------------- CLI


def _parse_node_by_rank(text: str) -> list[int]:
    return [int(v) for v in text.replace(";", ",").split(",") if v.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="moeving-calibrate fabric pcie",
        description="Fit the PCIe host-staging rate from phase cases and write the platform JSON.",
    )
    parser.add_argument("--cases", type=Path, required=True, help="phase-cases JSON (nsys_extract output)")
    parser.add_argument("--numa", type=Path, help="NUMA receipt JSON from `moeving.calib.fabric.numa` (target machine)")
    parser.add_argument("--node-by-rank", help="target machine host domain per rank, e.g. 0,0,0,0,1,1,1,1")
    parser.add_argument(
        "--calibration-node-by-rank",
        help="host domain per rank of the machine the cases were captured on (default: one domain)",
    )
    parser.add_argument("--card", required=True, help="card id of the compute profile, e.g. rtx3090")
    parser.add_argument("--card-profile", required=True, help="card profile path, e.g. cards/rtx3090.json")
    parser.add_argument("--name", required=True, help="platform name")
    parser.add_argument("--description")
    parser.add_argument("--output", type=Path, required=True, help="platform JSON to write")
    parser.add_argument("--report", type=Path, help="optional JSON report with per-case errors")
    parser.add_argument("--endpoint-bytes-per-ns", type=float, default=PCIE_ENDPOINT_BYTES_PER_NS)
    parser.add_argument("--solver", choices=("k3", "exact"), default="exact")
    parser.add_argument("--fixed-iterations", type=int, default=DEFAULT_FIXED_ITERATIONS)
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    numa_receipt = json.loads(args.numa.read_text(encoding="utf-8")) if args.numa else None
    if args.node_by_rank:
        node_by_rank = _parse_node_by_rank(args.node_by_rank)
    elif numa_receipt is not None:
        node_by_rank = [int(v) for v in numa_receipt["node_by_rank"]]
    else:
        node_by_rank = [0] * cases.world
    calibration_nodes = (
        _parse_node_by_rank(args.calibration_node_by_rank) if args.calibration_node_by_rank else None
    )
    result = fit_cases(
        cases,
        node_by_rank=calibration_nodes,
        endpoint_bytes_per_ns=args.endpoint_bytes_per_ns,
        fixed_iterations=args.fixed_iterations,
        card=args.card,
    )
    spec = build_platform_spec(
        name=args.name,
        card=args.card,
        card_profile=args.card_profile,
        node_by_rank=node_by_rank,
        host_bytes_per_ns=result.host_bytes_per_ns,
        endpoint_bytes_per_ns=result.endpoint_bytes_per_ns,
        solver=args.solver,
        fixed_iterations=args.fixed_iterations,
        description=args.description,
    )
    write_platform(args.output, spec, provenance=fit_provenance(result, cases_path=args.cases, numa_receipt=numa_receipt))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result.to_dict(), indent=1) + "\n", encoding="utf-8")
    heldout = result.summary_row(HELDOUT_SPLIT, "all")
    median = heldout["median_re"]
    median_text = "n/a" if median is None else f"{100 * float(median):.2f}%"
    print(
        f"host {result.host_bytes_per_ns:.6f} B/ns, endpoint {result.endpoint_bytes_per_ns:.3f} B/ns "
        f"({result.graph_name}); held-out median RE {median_text} "
        f"over {heldout['case_count']} cases -> {args.output}"
    )
    return 0


__all__ = [
    "DEFAULT_FIXED_ITERATIONS",
    "FitResult",
    "GENERATOR",
    "PCIE_ENDPOINT_BYTES_PER_NS",
    "PhaseCase",
    "PhaseCaseSet",
    "build_platform_spec",
    "case_set_from_document",
    "fit_cases",
    "fit_provenance",
    "fit_shared_host_bandwidth",
    "graph_builder_for",
    "load_cases",
    "main",
    "numa_graph",
    "predict_case",
    "single_domain_graph",
    "summarize_rows",
    "write_platform",
]


if __name__ == "__main__":
    raise SystemExit(main())
