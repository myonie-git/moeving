"""Fit the unknown capacity classes of a resource graph from measured phases.

The phase cases are the same document the PCIe chain extracts from Nsight
(``moeving-phase-cases-v1``: per phase the traffic matrix, the observed per-rank
release vector and the observed makespan).  For each unknown class the fitter
runs the deterministic log-grid search of the PCIe chain (121 points, four
rounds, first minimum wins) on the mean relative makespan error over the
calibration cases; with several unknown classes it cycles over them until no
class moves.  A class whose capacity does not change the calibration error is
reported as *unconstrained* and left at the search midpoint.
"""

from __future__ import annotations

import copy
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from moeving.calib.fabric.pcie_fit import PhaseCase, PhaseCaseSet, predict_case, summarize_rows
from moeving.evaluator.platform_graph import (
    build_graph_wpf,
    resolve_capacities,
    validate_graph_spec,
)

DEFAULT_GRID = {"low": 0.25, "high": 100.0, "points": 121, "rounds": 4, "floor": 0.05}


@dataclass(frozen=True)
class ClassFit:
    """One fitted capacity class.

    ``bound`` says how the calibration cases pin the value: ``two-sided`` (the
    error rises both below and above the fit), ``lower`` (only a smaller
    capacity would hurt: the cases never saturate this class, the fit is the
    smallest capacity consistent with them), ``upper`` (the mirror case) or
    ``unconstrained`` (no flow of the cases crosses it at a binding rate).
    """

    name: str
    capacity_bytes_per_ns: float
    bound: str
    sensitivity_down: float  # objective increase (mean relative error) at x0.8
    sensitivity_up: float  # objective increase at x1.25
    resources: int

    @property
    def constrained(self) -> bool:
        return self.bound == "two-sided"


@dataclass(frozen=True)
class GraphFitResult:
    spec: dict[str, Any]
    classes: tuple[ClassFit, ...]
    objective: float
    calibration_case_ids: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    summary: tuple[dict[str, Any], ...]
    search: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "spec": self.spec}


def _with_classes(spec: Mapping[str, Any], values: Mapping[str, float]) -> dict[str, Any]:
    out = copy.deepcopy(dict(spec))
    classes = dict(out.get("classes", {}) or {})
    for name, value in values.items():
        classes[name] = {**(classes.get(name, {}) or {}), "capacity_bytes_per_ns": float(value)}
    out["classes"] = classes
    return out


def _objective(spec: Mapping[str, Any], cases: Sequence[PhaseCase], row_bytes: int, fixed_iterations: int | None) -> float:
    model = build_graph_wpf(spec, fixed_iterations=fixed_iterations)
    return statistics.mean(abs(predict_case(model, case, row_bytes) - case.actual_ns) / case.actual_ns for case in cases)


def _grid_search(objective, *, low: float, high: float, points: int, rounds: int, floor: float) -> tuple[float, list[dict[str, float]]]:
    winner = 1.0
    lo, hi = float(low), float(high)
    trace = []
    for _round in range(rounds):
        grid = [math.exp(math.log(lo) + index * (math.log(hi) - math.log(lo)) / (points - 1)) for index in range(points)]
        winner = min(grid, key=objective)
        step = math.exp((math.log(hi) - math.log(lo)) / (points - 1))
        trace.append({"low": lo, "high": hi, "winner": winner})
        lo = max(floor, winner / step)
        hi = winner * step
    return winner, trace


def fit_graph_capacities(
    spec: Mapping[str, Any],
    cases: PhaseCaseSet,
    *,
    classes: Sequence[str] | None = None,
    fixed_iterations: int | None = 3,
    grid: Mapping[str, float] | None = None,
    max_sweeps: int = 6,
    sensitivity_threshold: float = 0.005,
) -> GraphFitResult:
    """Fill the unknown classes of ``spec`` (or the named ``classes``) from ``cases``."""

    spec = validate_graph_spec(spec)
    if int(spec["world"]) != cases.world:
        raise ValueError(f"graph world {spec['world']} != cases world {cases.world}")
    _capacity, unknown = resolve_capacities(spec)
    targets = list(classes) if classes is not None else unknown
    if not targets:
        raise ValueError("no unknown capacity class to fit (set a class capacity to null or pass --class)")
    present = {str(r.get("class", "")) for r in spec["resources"].values()}
    missing = [c for c in targets if c not in present]
    if missing:
        raise ValueError(f"classes not in the graph: {missing}")
    calibration = list(cases.calibration)
    params = {**DEFAULT_GRID, **dict(grid or {})}
    # every unknown class starts at the top of the grid (non-binding), so the first
    # class fitted is not distorted by an artificially saturated other class
    values: dict[str, float] = {c: float(params["high"]) for c in unknown}
    trace: dict[str, list[Any]] = {c: [] for c in targets}
    for sweep in range(max_sweeps):
        moved = False
        for name in targets:
            others = {k: v for k, v in values.items() if k != name}

            def objective(x: float, _name=name, _others=others) -> float:
                return _objective(_with_classes(spec, {**_others, _name: x}), calibration, cases.row_bytes, fixed_iterations)

            winner, rounds = _grid_search(objective, **params)
            trace[name].append({"sweep": sweep, "rounds": rounds})
            if not math.isclose(winner, values[name], rel_tol=1e-12):
                moved = True
            values[name] = winner
        if not moved or len(targets) == 1:
            break
    fitted = _with_classes(spec, values)
    objective_value = _objective(fitted, calibration, cases.row_bytes, fixed_iterations)
    class_fits = []
    for name in targets:
        deltas = []
        for scale in (0.8, 1.25):
            trial = _with_classes(spec, {**values, name: values[name] * scale})
            deltas.append(max(_objective(trial, calibration, cases.row_bytes, fixed_iterations) - objective_value, 0.0))
        down, up = deltas
        bound = {
            (True, True): "two-sided",
            (True, False): "lower",
            (False, True): "upper",
            (False, False): "unconstrained",
        }[(down > sensitivity_threshold, up > sensitivity_threshold)]
        class_fits.append(
            ClassFit(
                name=name,
                capacity_bytes_per_ns=values[name],
                bound=bound,
                sensitivity_down=down,
                sensitivity_up=up,
                resources=sum(1 for r in spec["resources"].values() if str(r.get("class", "")) == name),
            )
        )
    model = build_graph_wpf(fitted, fixed_iterations=fixed_iterations)
    rows = []
    for case in cases.cases:
        predicted = predict_case(model, case, cases.row_bytes)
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
    fitted["fit"] = {
        "classes": {c.name: {"capacity_bytes_per_ns": c.capacity_bytes_per_ns, "bound": c.bound, "constrained": c.constrained, "sensitivity_down": c.sensitivity_down, "sensitivity_up": c.sensitivity_up} for c in class_fits},
        "objective": objective_value,
        "cases": [case.id for case in calibration],
        "fixed_iterations": fixed_iterations,
    }
    return GraphFitResult(
        spec=fitted,
        classes=tuple(class_fits),
        objective=objective_value,
        calibration_case_ids=tuple(case.id for case in calibration),
        rows=tuple(rows),
        summary=tuple(summarize_rows(rows)),
        search={"objective": "mean relative makespan error over calibration cases", "grid": params, "sweeps": trace, "model": model.name},
    )


def evaluate_graph(spec: Mapping[str, Any], cases: PhaseCaseSet, *, fixed_iterations: int | None = 3) -> dict[str, Any]:
    """Held-out style error summary of a fully specified graph on ``cases``."""

    model = build_graph_wpf(spec, fixed_iterations=fixed_iterations)
    rows = []
    for case in cases.cases:
        predicted = predict_case(model, case, cases.row_bytes)
        rows.append({"id": case.id, "scenario": case.scenario, "split": case.split, "phase": case.phase, "actual_ns": case.actual_ns, "predicted_ns": predicted, "relative_error": abs(predicted - case.actual_ns) / case.actual_ns})
    return {"model": model.name, "rows": rows, "summary": summarize_rows(rows)}


__all__ = ["DEFAULT_GRID", "ClassFit", "GraphFitResult", "evaluate_graph", "fit_graph_capacities"]
