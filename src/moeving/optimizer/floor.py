"""Per-layer LP floor: a provable lower bound on the settled layer advance.

The floor is the optimum of a linear relaxation whose feasible set contains
every equal-capacity single-copy placement, with an objective that never
exceeds the frozen scorer's layer advance at any integer placement.  The
validity argument, checked term by term in the constraints below, is: for any
placement, plug in the *true* dispatch completions ``d*``, core times ``G*``
and step advance ``T*`` — every constraint holds because each one only keeps a
subset of the max-terms of the frozen formulas (dropped terms: phase startups,
the conservative source-sharing bound, the late-source suffix beyond its
``k=1`` member, wave discreteness, tile ceilings, and regime-dependent rate
slowdowns; every drop lowers the left side only).  Hence ``LP_min <= J_l`` for
all placements: a *model floor* of the frozen contract, not a physical bound.

The gap between the incumbent and the floor therefore upper-bounds search
suboptimality; a large gap is inconclusive (search or floor looseness).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np

try:  # optional dependency: pip install "moeving[floor]"
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
except ImportError:  # pragma: no cover - exercised only without scipy
    linprog = None
    csr_matrix = None

from moeving.evaluator.comm.ready_time import PapAwareA2ACompletion
from moeving.evaluator.compute.fused_wave import _floor_ns, wave_profile_sha256
from moeving.evaluator.compute.wave_core import (
    Fused018WaveCoreCost,
    _intermediate_size,
    _selector_bucket,
)
from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.lowering import assignments_by_home as _assignments_by_home
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.platform_mesh import mesh_port_graph, rank_link_rates
from moeving.evaluator.platform_pcie import PcieProfile


@dataclass(frozen=True)
class FloorParams:
    """Constants of one layer-floor LP; every rate is an optimistic bound."""

    tx_bytes_per_ns: float
    rx_bytes_per_ns: float
    dispatch_row_bytes: int
    combine_row_bytes: int
    overhead_a_ns: float
    overhead_b_ns_per_row: float
    rho_ns_per_assignment: float
    floor_hull_lines: tuple[tuple[float, float], ...]
    experts_per_rank: int
    provenance: str = "manual"


@dataclass(frozen=True)
class LayerFloorResult:
    floor_ns: float
    status: str
    solve_seconds: float
    groups: int
    variables: int
    constraints: int
    x_solution: np.ndarray | None = None


def _linear_wave_slope(capacity: int, tail: dict, n_max: int = 200_000) -> float:
    """A slope ``s`` with ``effective_waves(ctas) >= s * ctas`` for all ctas.

    Numeric minimum over ``1..n_max`` plus the analytic tail bound
    ``eff/ctas >= 1/C - 1/ctas`` for larger CTA counts.
    """

    ctas = np.arange(1, n_max + 1, dtype=np.float64)
    waves = np.floor(ctas / capacity)
    remainder = ctas - waves * capacity
    phi = remainder / capacity
    g_min = float(tail["g_min"])
    q = float(tail["q"])
    eta = float(tail["eta_w0"])
    g = g_min + (1.0 - g_min) * phi**q
    scale = np.where(waves == 0, eta, 1.0)
    effective = waves + np.where(remainder > 0, scale * g, 0.0)
    numeric = float(np.min(effective / ctas))
    analytic_tail = 1.0 / capacity - 1.0 / n_max
    return max(0.0, min(numeric, analytic_tail))


def _lower_hull_lines(
    ks: np.ndarray, values: np.ndarray
) -> tuple[tuple[float, float], ...]:
    """Support lines ``value >= c + m*k`` of the lower convex hull of points."""

    points = sorted(zip(ks.tolist(), values.tolist(), strict=True))
    hull: list[tuple[float, float]] = []
    for point in points:
        while len(hull) >= 2:
            (x0, y0), (x1, y1) = hull[-2], hull[-1]
            cross = (x1 - x0) * (point[1] - y0) - (point[0] - x0) * (y1 - y0)
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(point)
    if len(hull) == 1:
        return ((hull[0][1], 0.0),)
    lines = []
    for (x0, y0), (x1, y1) in zip(hull, hull[1:], strict=False):
        slope = (y1 - y0) / (x1 - x0)
        lines.append((y0 - slope * x0, slope))
    return tuple(lines)


def extract_floor_params(
    estimator, model: MoEModelSpec, trace: RoutedStepTrace, *, layer: int = 0
) -> FloorParams:
    """Derive optimistic floor constants from the frozen Wave estimator.

    Equal-capacity contract only: the selector bucket is pinned by the
    constant ``E/W`` resident slots, so one bucket's configs cover every
    placement the floor ranges over.
    """

    if not isinstance(estimator.dispatch, PapAwareA2ACompletion) or not isinstance(
        estimator.combine, PapAwareA2ACompletion
    ):
        raise ValueError("floor extraction requires PAP dispatch/combine")
    core = estimator.core
    if not isinstance(core, Fused018WaveCoreCost):
        raise ValueError("floor extraction requires the FUSED018-Wave core")
    rates = {
        **estimator.dispatch.rates_by_regime,
        **estimator.combine.rates_by_regime,
    }.values()
    tx = max(rate.tx_bytes_per_ns for rate in rates)
    rx = max(rate.rx_bytes_per_ns for rate in rates)

    epr = trace.num_experts // trace.world_size
    signature = (model.hidden_size, _intermediate_size(model, layer), int(model.top_k))
    try:
        shape = core._signatures[signature]
    except KeyError as exc:
        raise ValueError(f"no wave calibration for expert shape {signature} (hidden, inter, top_k)") from exc
    buckets = sorted(bucket for candidate, bucket in core._selectors if candidate == shape)
    bucket = _selector_bucket(epr, buckets)
    intermediate = _intermediate_size(model, layer)
    tail = core._wave_card["tail_discount"]
    sm = int(core._wave_card["sm"])
    rho_candidates: list[float] = []
    seen_configs: set[str] = set()
    for band in core._selectors[(shape, bucket)]:
        config = band["cfg"]
        key = str(sorted(config.items()))
        if key in seen_configs:
            continue
        seen_configs.add(key)
        config_key = json.dumps(dict(config), sort_keys=True, separators=(",", ":"))
        wave_band = core._bands[(shape, config_key)]
        occupancy = int(wave_band["w13"]["resident_ctas_per_sm"])
        capacity = sm * occupancy
        block_m = int(config["BLOCK_SIZE_M"])
        block_n = int(config["BLOCK_SIZE_N"])
        f13 = -(-2 * intermediate // block_n)
        f2 = -(-model.hidden_size // block_n)
        slope = _linear_wave_slope(capacity, tail)
        sigma13 = float(wave_band["w13"]["ns_per_wave"]) * slope
        sigma2 = float(wave_band["w2"]["ns_per_wave"]) * slope
        rho_candidates.append((sigma13 * f13 + sigma2 * f2) / block_m)
    shape_payload = core._wave_card["shapes"][shape]
    overhead = shape_payload["overhead"]
    anchors = shape_payload["gemm_floor"]["anchors_K_to_ns"]
    ks = np.arange(1, epr + 1, dtype=np.float64)
    floor_values = np.array(
        [Fused018WaveCoreCost._floor_ns(anchors, int(k)) for k in ks]
    )
    return FloorParams(
        tx_bytes_per_ns=tx,
        rx_bytes_per_ns=rx,
        dispatch_row_bytes=model.dispatch_row_bytes,
        combine_row_bytes=model.combine_row_bytes,
        overhead_a_ns=float(overhead["a_ns"]),
        overhead_b_ns_per_row=float(overhead["b_ns_per_row"]),
        rho_ns_per_assignment=min(rho_candidates),
        floor_hull_lines=_lower_hull_lines(ks, floor_values),
        experts_per_rank=epr,
        provenance=f"wave:{core.card}:{shape}:bucket{bucket}",
    )


def _solve_floor_lp(cost, a_ub, b_ub, a_eq, b_eq, bounds):
    """Solve with a method ladder; HiGHS occasionally reports Status 15
    (model_status Unknown) on near-degenerate instances — retry with the
    other simplex/IPM variants and presolve toggled before giving up."""

    attempts = (
        ("highs", True),
        ("highs-ipm", True),
        ("highs-ds", False),
        ("highs-ipm", False),
    )
    last = None
    if linprog is None or csr_matrix is None:
        raise ImportError('the LP floor needs scipy: pip install "moeving[floor]"')
    for method, presolve in attempts:
        result = linprog(
            cost,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method=method,
            options={"presolve": presolve},
        )
        if result.success:
            return result
        last = result
    raise RuntimeError(f"floor LP failed after retries: {last.message}")


def _token_groups(trace: RoutedStepTrace, layer: int):
    """Collapse tokens sharing (home, top-k set) into weighted groups."""

    groups: dict[tuple[int, tuple[int, ...]], int] = {}
    routes = trace.routes_lxk[layer]
    for token in range(trace.num_tokens):
        key = (
            int(trace.home_x[token]),
            tuple(sorted(int(e) for e in routes[token])),
        )
        groups[key] = groups.get(key, 0) + 1
    homes = np.array([key[0] for key in groups], dtype=np.int64)
    expert_sets = [key[1] for key in groups]
    weights = np.array(list(groups.values()), dtype=np.float64)
    return homes, expert_sets, weights




def layer_floor(
    trace: RoutedStepTrace,
    layer: int,
    params: FloorParams,
    *,
    mode: str = "auto",
    exact_group_limit: int = 256,
    with_solution: bool = False,
) -> LayerFloorResult:
    """Solve one layer's floor LP; see the module docstring for validity.

    ``mode``:

    * ``"exact"`` — per-(home, top-k set) coverage variables; tightest, but
      the LP grows with the number of distinct token groups;
    * ``"aggregated"`` — no coverage variables; per-(source, destination) row
      variables bounded below by the largest single-expert flow
      (``rows >= a[e,s] * x[e,r]``) and by the dedup-cap mean
      (``rows >= assignments / top_k``).  Both bounds hold for every
      placement, so the floor stays valid — only looser;
    * ``"auto"`` — exact when the group count is small, else aggregated.
    """


    if mode not in {"auto", "exact", "aggregated"}:
        raise ValueError("mode must be auto, exact, or aggregated")
    if mode == "auto":
        groups: dict[tuple[int, tuple[int, ...]], int] = {}
        routes = trace.routes_lxk[layer]
        for token in range(trace.num_tokens):
            key = (
                int(trace.home_x[token]),
                tuple(sorted(int(e) for e in routes[token])),
            )
            groups[key] = groups.get(key, 0) + 1
        mode = "exact" if len(groups) <= exact_group_limit else "aggregated"
    if mode == "aggregated":
        return _layer_floor_aggregated(trace, layer, params, with_solution)
    return _layer_floor_exact(trace, layer, params, with_solution)


def _layer_floor_exact(
    trace: RoutedStepTrace, layer: int, params: FloorParams, with_solution: bool = False
) -> LayerFloorResult:
    start = perf_counter()
    world = trace.world_size
    experts = trace.num_experts
    n_e = trace.n_le[layer]
    hot = np.nonzero(n_e > 0)[0]
    homes, expert_sets, weights = _token_groups(trace, layer)
    n_groups = len(weights)

    # variable layout
    off_x = 1
    off_y = off_x + experts * world
    off_d = off_y + n_groups * world
    off_g = off_d + world
    off_a = off_g + world
    n_vars = off_a + world
    x_var = lambda e, r: off_x + e * world + r  # noqa: E731
    y_var = lambda g, r: off_y + g * world + r  # noqa: E731

    rows_ub: list[int] = []
    cols_ub: list[int] = []
    vals_ub: list[float] = []
    rhs_ub: list[float] = []

    def add_row(entries: list[tuple[int, float]], rhs: float) -> None:
        row = len(rhs_ub)
        for col, val in entries:
            rows_ub.append(row)
            cols_ub.append(col)
            vals_ub.append(val)
        rhs_ub.append(rhs)

    bd_tx = params.dispatch_row_bytes / params.tx_bytes_per_ns
    bd_rx = params.dispatch_row_bytes / params.rx_bytes_per_ns
    bc_tx = params.combine_row_bytes / params.tx_bytes_per_ns
    bc_rx = params.combine_row_bytes / params.rx_bytes_per_ns

    # 1. coverage: y[g,r] >= x[e,r] for every expert of the group
    for g, expert_set in enumerate(expert_sets):
        for r in range(world):
            for e in expert_set:
                add_row([(x_var(e, r), 1.0), (y_var(g, r), -1.0)], 0.0)
    # 2. hot-host indicator: alpha[r] >= x[e,r] for hot experts
    for e in hot:
        for r in range(world):
            add_row([(x_var(int(e), r), 1.0), (off_a + r, -1.0)], 0.0)
    # 3./4. dispatch TX and RX bounds on d[r] (remote rows only)
    for r in range(world):
        tx_entries: list[tuple[int, float]] = []
        rx_entries: list[tuple[int, float]] = []
        for g in range(n_groups):
            if homes[g] == r:
                for peer in range(world):
                    if peer != r:
                        tx_entries.append((y_var(g, peer), weights[g] * bd_tx))
            else:
                rx_entries.append((y_var(g, r), weights[g] * bd_rx))
        add_row(tx_entries + [(off_d + r, -1.0)], 0.0)
        add_row(rx_entries + [(off_d + r, -1.0)], 0.0)
    # 5./6. core lower bounds on G[r]
    for r in range(world):
        recv_entries = [
            (y_var(g, r), weights[g] * params.overhead_b_ns_per_row)
            for g in range(n_groups)
        ]
        wave_entries = [
            (x_var(int(e), r), params.rho_ns_per_assignment * float(n_e[e]))
            for e in hot
        ]
        add_row(
            recv_entries
            + wave_entries
            + [(off_a + r, params.overhead_a_ns), (off_g + r, -1.0)],
            0.0,
        )
        for intercept, slope in params.floor_hull_lines:
            k_entries = [(x_var(int(e), r), slope) for e in hot]
            add_row(
                recv_entries
                + k_entries
                + [(off_a + r, params.overhead_a_ns + intercept), (off_g + r, -1.0)],
                0.0,
            )
    # 7. combine own-release + TX:  d[r] + G[r] + outC(r)/Btx <= T
    for r in range(world):
        out_entries = [
            (y_var(g, r), weights[g] * bc_tx)
            for g in range(n_groups)
            if homes[g] != r
        ]
        add_row(
            [(off_d + r, 1.0), (off_g + r, 1.0), (0, -1.0)] + out_entries, 0.0
        )
    # 8. combine RX floor at each token home
    for r in range(world):
        entries = []
        for g in range(n_groups):
            if homes[g] == r:
                for peer in range(world):
                    if peer != r:
                        entries.append((y_var(g, peer), weights[g] * bc_rx))
        add_row(entries + [(0, -1.0)], 0.0)

    rows_eq: list[int] = []
    cols_eq: list[int] = []
    vals_eq: list[float] = []
    rhs_eq: list[float] = []
    for e in range(experts):
        for r in range(world):
            rows_eq.append(e)
            cols_eq.append(x_var(e, r))
            vals_eq.append(1.0)
        rhs_eq.append(1.0)
    for r in range(world):
        for e in range(experts):
            rows_eq.append(experts + r)
            cols_eq.append(x_var(e, r))
            vals_eq.append(1.0)
        rhs_eq.append(float(params.experts_per_rank))

    a_ub = csr_matrix(
        (vals_ub, (rows_ub, cols_ub)), shape=(len(rhs_ub), n_vars)
    )
    a_eq = csr_matrix(
        (vals_eq, (rows_eq, cols_eq)), shape=(len(rhs_eq), n_vars)
    )
    cost = np.zeros(n_vars)
    cost[0] = 1.0
    bounds = [(0.0, None)] * n_vars
    for col in range(off_x, off_y):
        bounds[col] = (0.0, 1.0)
    for col in range(off_y, off_d):
        bounds[col] = (0.0, 1.0)
    for col in range(off_a, off_a + world):
        bounds[col] = (0.0, 1.0)
    result = _solve_floor_lp(
        cost, a_ub, np.array(rhs_ub), a_eq, np.array(rhs_eq), bounds
    )
    solution = None
    if with_solution:
        solution = np.asarray(result.x[off_x : off_x + experts * world]).reshape(
            experts, world
        )
    return LayerFloorResult(
        floor_ns=float(result.fun),
        status=str(result.status),
        solve_seconds=perf_counter() - start,
        groups=n_groups,
        variables=n_vars,
        constraints=len(rhs_ub) + len(rhs_eq),
        x_solution=solution,
    )


def _layer_floor_aggregated(
    trace: RoutedStepTrace, layer: int, params: FloorParams, with_solution: bool = False
) -> LayerFloorResult:
    """Coverage-free floor LP: per-(source, destination) row variables.

    Validity of the two row bounds for any placement: every token selecting a
    hot expert ``e`` hosted on ``r`` sends one row from its home to ``r``, so
    the (s, r) flow carries at least ``a[e,s]`` rows when ``x[e,r] = 1``; and
    one row carries at most ``top_k`` assignments, so rows are at least the
    routed assignments divided by ``top_k``.
    """

    start = perf_counter()
    world = trace.world_size
    experts = trace.num_experts
    top_k = trace.top_k
    n_e = trace.n_le[layer]
    hot = np.nonzero(n_e > 0)[0]
    a_es = _assignments_by_home(trace, layer)

    off_x = 1
    off_f = off_x + experts * world
    pair_index: dict[tuple[int, int], int] = {}
    for s in range(world):
        for r in range(world):
            if s != r:
                pair_index[(s, r)] = off_f + len(pair_index)
    off_loc = off_f + len(pair_index)
    off_d = off_loc + world
    off_g = off_d + world
    off_a = off_g + world
    n_vars = off_a + world
    x_var = lambda e, r: off_x + e * world + r  # noqa: E731

    rows_ub: list[int] = []
    cols_ub: list[int] = []
    vals_ub: list[float] = []
    rhs_ub: list[float] = []

    def add_row(entries: list[tuple[int, float]], rhs: float) -> None:
        row = len(rhs_ub)
        for col, val in entries:
            rows_ub.append(row)
            cols_ub.append(col)
            vals_ub.append(val)
        rhs_ub.append(rhs)

    bd_tx = params.dispatch_row_bytes / params.tx_bytes_per_ns
    bd_rx = params.dispatch_row_bytes / params.rx_bytes_per_ns
    bc_tx = params.combine_row_bytes / params.tx_bytes_per_ns
    bc_rx = params.combine_row_bytes / params.rx_bytes_per_ns

    # single-expert-flow and dedup-cap lower bounds on the row variables
    for e in hot:
        for s in range(world):
            count = float(a_es[e, s])
            if count == 0.0:
                continue
            for r in range(world):
                target = pair_index[(s, r)] if s != r else off_loc + r
                add_row([(x_var(int(e), r), count), (target, -1.0)], 0.0)
    for (s, r), col in pair_index.items():
        entries = [
            (x_var(int(e), r), float(a_es[e, s]) / top_k)
            for e in hot
            if a_es[e, s] > 0
        ]
        add_row(entries + [(col, -1.0)], 0.0)
    for r in range(world):
        entries = [
            (x_var(int(e), r), float(a_es[e, r]) / top_k)
            for e in hot
            if a_es[e, r] > 0
        ]
        add_row(entries + [(off_loc + r, -1.0)], 0.0)
    # hot-host indicator
    for e in hot:
        for r in range(world):
            add_row([(x_var(int(e), r), 1.0), (off_a + r, -1.0)], 0.0)
    # dispatch TX / RX
    for r in range(world):
        add_row(
            [(pair_index[(s, r)], bd_rx) for s in range(world) if s != r]
            + [(off_d + r, -1.0)],
            0.0,
        )
        add_row(
            [(pair_index[(r, d)], bd_tx) for d in range(world) if d != r]
            + [(off_d + r, -1.0)],
            0.0,
        )
    # core: waves and gemm-floor hull, with recv >= remote rows + local rows
    for r in range(world):
        recv_entries = [
            (pair_index[(s, r)], params.overhead_b_ns_per_row)
            for s in range(world)
            if s != r
        ] + [(off_loc + r, params.overhead_b_ns_per_row)]
        wave_entries = [
            (x_var(int(e), r), params.rho_ns_per_assignment * float(n_e[e]))
            for e in hot
        ]
        add_row(
            recv_entries
            + wave_entries
            + [(off_a + r, params.overhead_a_ns), (off_g + r, -1.0)],
            0.0,
        )
        for intercept, slope in params.floor_hull_lines:
            k_entries = [(x_var(int(e), r), slope) for e in hot]
            add_row(
                recv_entries
                + k_entries
                + [(off_a + r, params.overhead_a_ns + intercept), (off_g + r, -1.0)],
                0.0,
            )
    # combine own-release + TX, and combine RX at each home
    for r in range(world):
        add_row(
            [(off_d + r, 1.0), (off_g + r, 1.0), (0, -1.0)]
            + [(pair_index[(s, r)], bc_tx) for s in range(world) if s != r],
            0.0,
        )
        add_row(
            [(pair_index[(r, d)], bc_rx) for d in range(world) if d != r]
            + [(0, -1.0)],
            0.0,
        )

    rows_eq: list[int] = []
    cols_eq: list[int] = []
    vals_eq: list[float] = []
    rhs_eq: list[float] = []
    for e in range(experts):
        for r in range(world):
            rows_eq.append(e)
            cols_eq.append(x_var(e, r))
            vals_eq.append(1.0)
        rhs_eq.append(1.0)
    for r in range(world):
        for e in range(experts):
            rows_eq.append(experts + r)
            cols_eq.append(x_var(e, r))
            vals_eq.append(1.0)
        rhs_eq.append(float(params.experts_per_rank))

    a_ub = csr_matrix((vals_ub, (rows_ub, cols_ub)), shape=(len(rhs_ub), n_vars))
    a_eq = csr_matrix((vals_eq, (rows_eq, cols_eq)), shape=(len(rhs_eq), n_vars))
    cost = np.zeros(n_vars)
    cost[0] = 1.0
    bounds = [(0.0, None)] * n_vars
    for col in range(off_x, off_f):
        bounds[col] = (0.0, 1.0)
    for col in range(off_a, off_a + world):
        bounds[col] = (0.0, 1.0)
    result = _solve_floor_lp(
        cost, a_ub, np.array(rhs_ub), a_eq, np.array(rhs_eq), bounds
    )
    solution = None
    if with_solution:
        solution = np.asarray(result.x[off_x : off_x + experts * world]).reshape(
            experts, world
        )
    return LayerFloorResult(
        floor_ns=float(result.fun),
        status="aggregated",
        solve_seconds=perf_counter() - start,
        groups=0,
        variables=n_vars,
        constraints=len(rhs_ub) + len(rhs_eq),
        x_solution=solution,
    )


def layer_floor_replica(
    trace: RoutedStepTrace,
    layer: int,
    params: FloorParams,
    *,
    extra_slots_per_rank: int,
) -> LayerFloorResult:
    """Valid floor over the REPLICA action space (free assignment routing).

    Variables: ``x[e,r]`` = share of expert e's assignments routed to rank r
    (sum to 1), ``z[e,r] >= x[e,r]`` relaxed slot indicators with capacity
    ``EPR + B``.  Under free routing the single-expert-flow bound of the
    single-copy floor is NOT valid (home-s tokens may be served elsewhere), so
    communication keeps only supply-corrected dedup-cap bounds:

    * remote assignments into r  >= sum_e max(0, n_e x[e,r] - a[e,r]);
    * remote assignments out of s >= sum_e max(0, a[e,s] - n_e x[e,s]);
    * rows >= assignments / top_k.

    Core keeps the wave slope on routed assignments, the hull on
    ``k_r >= sum_e x[e,r]`` (active experts on r are at least the summed
    shares), and ``b * recv >= b * assignments/k``.  Every replica placement
    with any routing satisfies all constraints at its true values, so
    ``LP_min <= J_l`` over the whole replica space (hence also weaker than the
    single-copy floor — replicas only help).
    """

    if extra_slots_per_rank < 0:
        raise ValueError("extra_slots_per_rank must be >= 0")
    start = perf_counter()
    world = trace.world_size
    experts = trace.num_experts
    top_k = trace.top_k
    n_e = trace.n_le[layer]
    hot = np.nonzero(n_e > 0)[0]
    a_es = _assignments_by_home(trace, layer)

    off_x = 1
    off_z = off_x + experts * world
    off_min = off_z + experts * world  # m_in[e,r] remote-in surplus
    off_mout = off_min + experts * world  # m_out[e,s] remote-out surplus
    off_d = off_mout + experts * world
    off_g = off_d + world
    off_a = off_g + world
    n_vars = off_a + world
    x_var = lambda e, r: off_x + e * world + r  # noqa: E731
    z_var = lambda e, r: off_z + e * world + r  # noqa: E731
    min_var = lambda e, r: off_min + e * world + r  # noqa: E731
    mout_var = lambda e, r: off_mout + e * world + r  # noqa: E731

    rows_ub: list[int] = []
    cols_ub: list[int] = []
    vals_ub: list[float] = []
    rhs_ub: list[float] = []

    def add_row(entries: list[tuple[int, float]], rhs: float) -> None:
        row = len(rhs_ub)
        for col, val in entries:
            rows_ub.append(row)
            cols_ub.append(col)
            vals_ub.append(val)
        rhs_ub.append(rhs)

    bd_tx = params.dispatch_row_bytes / params.tx_bytes_per_ns
    bd_rx = params.dispatch_row_bytes / params.rx_bytes_per_ns
    bc_tx = params.combine_row_bytes / params.tx_bytes_per_ns
    bc_rx = params.combine_row_bytes / params.rx_bytes_per_ns

    for e in hot:
        e = int(e)
        for r in range(world):
            # z >= x, alpha >= x
            add_row([(x_var(e, r), 1.0), (z_var(e, r), -1.0)], 0.0)
            add_row([(x_var(e, r), 1.0), (off_a + r, -1.0)], 0.0)
            # m_in >= n_e * x - a[e,r]
            add_row(
                [(x_var(e, r), float(n_e[e])), (min_var(e, r), -1.0)],
                float(a_es[e, r]),
            )
            # m_out >= a[e,r] - n_e * x   (s == r index reuse)
            add_row(
                [(x_var(e, r), -float(n_e[e])), (mout_var(e, r), -1.0)],
                -float(a_es[e, r]),
            )
    # capacity on relaxed slot indicators
    for r in range(world):
        add_row(
            [(z_var(int(e), r), 1.0) for e in hot],
            float(params.experts_per_rank + extra_slots_per_rank),
        )
    # dispatch RX / TX from supply-corrected surpluses
    for r in range(world):
        add_row(
            [(min_var(int(e), r), bd_rx / top_k) for e in hot]
            + [(off_d + r, -1.0)],
            0.0,
        )
        add_row(
            [(mout_var(int(e), r), bd_tx / top_k) for e in hot]
            + [(off_d + r, -1.0)],
            0.0,
        )
    # core bounds
    for r in range(world):
        recv_entries = [
            (x_var(int(e), r), params.overhead_b_ns_per_row * float(n_e[e]) / top_k)
            for e in hot
        ]
        wave_entries = [
            (x_var(int(e), r), params.rho_ns_per_assignment * float(n_e[e]))
            for e in hot
        ]
        add_row(
            recv_entries
            + wave_entries
            + [(off_a + r, params.overhead_a_ns), (off_g + r, -1.0)],
            0.0,
        )
        for intercept, slope in params.floor_hull_lines:
            k_entries = [(x_var(int(e), r), slope) for e in hot]
            add_row(
                recv_entries
                + k_entries
                + [(off_a + r, params.overhead_a_ns + intercept), (off_g + r, -1.0)],
                0.0,
            )
    # combine own-release+TX and RX
    for r in range(world):
        add_row(
            [(off_d + r, 1.0), (off_g + r, 1.0), (0, -1.0)]
            + [(min_var(int(e), r), bc_tx / top_k) for e in hot],
            0.0,
        )
        add_row(
            [(mout_var(int(e), r), bc_rx / top_k) for e in hot] + [(0, -1.0)],
            0.0,
        )

    rows_eq: list[int] = []
    cols_eq: list[int] = []
    vals_eq: list[float] = []
    rhs_eq: list[float] = []
    for e in range(experts):
        for r in range(world):
            rows_eq.append(e)
            cols_eq.append(x_var(e, r))
            vals_eq.append(1.0)
        rhs_eq.append(1.0)

    a_ub = csr_matrix((vals_ub, (rows_ub, cols_ub)), shape=(len(rhs_ub), n_vars))
    a_eq = csr_matrix((vals_eq, (rows_eq, cols_eq)), shape=(len(rhs_eq), n_vars))
    cost = np.zeros(n_vars)
    cost[0] = 1.0
    bounds = [(0.0, None)] * n_vars
    for col in range(off_x, off_min):
        bounds[col] = (0.0, 1.0)
    for col in range(off_a, off_a + world):
        bounds[col] = (0.0, 1.0)
    result = _solve_floor_lp(
        cost, a_ub, np.array(rhs_ub), a_eq, np.array(rhs_eq), bounds
    )
    return LayerFloorResult(
        floor_ns=float(result.fun),
        status=f"replica_aggregated_B{extra_slots_per_rank}",
        solve_seconds=perf_counter() - start,
        groups=0,
        variables=n_vars,
        constraints=len(rhs_ub) + len(rhs_eq),
    )


def step_floor(
    trace: RoutedStepTrace, params: FloorParams, *, mode: str = "auto"
) -> tuple[float, list[LayerFloorResult]]:
    """Sum of per-layer floors: a floor of the settled step cost."""

    results = [
        layer_floor(trace, layer, params, mode=mode)
        for layer in range(trace.num_layers)
    ]
    return sum(result.floor_ns for result in results), results


# ---------------------------------------------------------------------------
# Floor constants for the PCIe and wafer-scale bindings (read from the bound
# wave profile JSON; communication rates from the binding's resource graph).
# ---------------------------------------------------------------------------


def extract_floor_params_pcie(
    profile: PcieProfile, model: MoEModelSpec, experts_per_rank: int
) -> FloorParams:
    """Optimistic floor constants for the PCIe binding.

    Communication: every flow is rate-limited by its own GPU port
    (``endpoint_bytes_per_ns``) on both ends, so the endpoint rate is a valid
    optimistic bound for both directions; the shared host resources only slow
    flows further.  Core: same construction as the NVLink extractor, read
    from the bound Wave profile JSON (shape resolved by name/alias, never by
    signature).
    """

    spec = profile.spec
    blob = json.loads(spec.core_profile_path.read_text(encoding="utf-8"))
    card_profile = blob["cards"][spec.card]
    shape_key = blob.get("aliases", {}).get(spec.shape, spec.shape)
    shape_profile = card_profile["shapes"][shape_key]
    hidden = int(shape_profile["hidden"])
    intermediate = int(shape_profile["inter"])
    if hidden != model.hidden_size:
        raise ValueError("wave profile hidden size does not match the model spec")
    buckets = sorted(int(v) for v in shape_profile["selectors"])
    eligible = [b for b in buckets if b <= experts_per_rank]
    bucket = max(eligible) if eligible else buckets[0]
    tail = card_profile["tail_discount"]
    sm = int(card_profile["sm"])
    rho_candidates: list[float] = []
    seen: set[str] = set()
    for band in shape_profile["selectors"][str(bucket)]:
        config = dict(band["cfg"])
        config_key = json.dumps(config, sort_keys=True, separators=(",", ":"))
        if config_key in seen:
            continue
        seen.add(config_key)
        wave_band = shape_profile["configs"].get(config_key)
        if wave_band is None:
            continue  # selector interval without a fitted Wave row
        occupancy = int(wave_band["w13"]["resident_ctas_per_sm"])
        capacity = sm * occupancy
        block_m = int(config["BLOCK_SIZE_M"])
        block_n = int(config["BLOCK_SIZE_N"])
        f13 = -(-2 * intermediate // block_n)
        f2 = -(-hidden // block_n)
        slope = _linear_wave_slope(capacity, tail)
        sigma13 = float(wave_band["w13"]["ns_per_wave"]) * slope
        sigma2 = float(wave_band["w2"]["ns_per_wave"]) * slope
        rho_candidates.append((sigma13 * f13 + sigma2 * f2) / block_m)
    if not rho_candidates:
        raise ValueError("no calibrated Wave config in the selector bucket")
    overhead = shape_profile["overhead"]
    anchors = shape_profile["gemm_floor"]["anchors_K_to_ns"]
    ks = np.arange(1, experts_per_rank + 1, dtype=np.float64)
    floor_values = np.array([_floor_ns(anchors, int(k)) for k in ks])
    rate = float(spec.endpoint_bytes_per_ns)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("endpoint rate must be finite and > 0")
    return FloorParams(
        tx_bytes_per_ns=rate,
        rx_bytes_per_ns=rate,
        dispatch_row_bytes=model.dispatch_row_bytes,
        combine_row_bytes=model.combine_row_bytes,
        overhead_a_ns=float(overhead["a_ns"]),
        overhead_b_ns_per_row=float(overhead["b_ns_per_row"]),
        rho_ns_per_assignment=min(rho_candidates),
        floor_hull_lines=_lower_hull_lines(ks, floor_values),
        experts_per_rank=experts_per_rank,
        provenance=(
            f"wave:{spec.card}:{shape_key}:bucket{bucket}:"
            f"{wave_profile_sha256(spec.core_profile_path)[:12]}|endpoint{rate}"
        ),
    )


def extract_floor_params_mesh(
    profile: PcieProfile, model: MoEModelSpec, experts_per_rank: int
) -> FloorParams:
    spec = profile.spec
    blob = json.loads(spec.core_profile_path.read_text(encoding="utf-8"))
    card_profile = blob["cards"][spec.card]
    shape_key = blob.get("aliases", {}).get(spec.shape, spec.shape)
    shape_profile = card_profile["shapes"][shape_key]
    hidden = int(shape_profile["hidden"])
    intermediate = int(shape_profile["inter"])
    if hidden != model.hidden_size:
        raise ValueError("wave profile hidden size does not match the model spec")
    buckets = sorted(int(v) for v in shape_profile["selectors"])
    eligible = [b for b in buckets if b <= experts_per_rank]
    bucket = max(eligible) if eligible else buckets[0]
    tail = card_profile["tail_discount"]
    sm = int(card_profile["sm"])
    rho: list[float] = []
    seen: set[str] = set()
    for band in shape_profile["selectors"][str(bucket)]:
        config = dict(band["cfg"])
        key = json.dumps(config, sort_keys=True, separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        wave_band = shape_profile["configs"].get(key)
        if wave_band is None:
            continue
        capacity = sm * int(wave_band["w13"]["resident_ctas_per_sm"])
        block_m = int(config["BLOCK_SIZE_M"])
        block_n = int(config["BLOCK_SIZE_N"])
        f13 = -(-2 * intermediate // block_n)
        f2 = -(-hidden // block_n)
        slope = _linear_wave_slope(capacity, tail)
        rho.append(
            (float(wave_band["w13"]["ns_per_wave"]) * slope * f13
             + float(wave_band["w2"]["ns_per_wave"]) * slope * f2) / block_m
        )
    if not rho:
        raise ValueError("no calibrated Wave config in the selector bucket")
    overhead = shape_profile["overhead"]
    ks = np.arange(1, experts_per_rank + 1, dtype=np.float64)
    floor_values = np.array([_floor_ns(shape_profile["gemm_floor"]["anchors_K_to_ns"], int(k)) for k in ks])
    paths, capacity, _latency = mesh_port_graph(spec.route, spec.world)
    tx, rx = rank_link_rates(paths, capacity)
    return FloorParams(
        tx_bytes_per_ns=tx,
        rx_bytes_per_ns=rx,
        dispatch_row_bytes=model.dispatch_row_bytes,
        combine_row_bytes=model.combine_row_bytes,
        overhead_a_ns=float(overhead["a_ns"]),
        overhead_b_ns_per_row=float(overhead["b_ns_per_row"]),
        rho_ns_per_assignment=min(rho),
        floor_hull_lines=_lower_hull_lines(ks, floor_values),
        experts_per_rank=experts_per_rank,
        provenance=(
            f"wave:{spec.card}:{shape_key}:bucket{bucket}:"
            f"{wave_profile_sha256(spec.core_profile_path)[:12]}|mesh tx{tx:.0f} rx{rx:.0f}"
        ),
    )


def floor_params_for(platform, model, trace: RoutedStepTrace) -> FloorParams:
    """Floor constants for ``platform``'s bound scorer (dispatches on the platform kind)."""

    spec = platform.model_spec(model)
    profile = platform.scorer(model)
    experts_per_rank = trace.num_experts // trace.world_size
    kind = getattr(platform, "kind", "")
    if kind == "nvlink_endpoint":
        return extract_floor_params(profile.estimator, spec, trace)
    if kind == "pcie_numa_wpf":
        return extract_floor_params_pcie(profile, spec, experts_per_rank)
    if kind == "mesh_portaware_wpf":
        return extract_floor_params_mesh(profile, spec, experts_per_rank)
    raise ValueError(f"no floor extractor for platform kind {kind!r}")
