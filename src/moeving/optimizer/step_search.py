"""Optimize every layer of one routed step, serially or on a pool of cores.

The incremental scorer is built once in the parent process and inherited by
forked workers, which only receive layer ids.  Each worker searches its
layers (:func:`.layer_search.search_layer`) and, when a replica budget is
given, runs the replica phase on the same layers.  Because layers are
independent under the settled contract, the per-layer results assemble into
the step's plan without any further search.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.placement_state import PlacementState
from moeving.evaluator.replica_state import ReplicaPlacementState
from moeving.optimizer.layer_search import LayerReport, SearchConfig, search_layer
from moeving.optimizer.plan import Plan
from moeving.optimizer.replicas import ReplicaSearchConfig, optimize_layer_replicas

_CTX: dict[str, Any] = {}


@dataclass
class _LayerResult:
    layer: int
    owners: np.ndarray
    report: LayerReport
    hosts: np.ndarray | None = None
    routes: np.ndarray | None = None
    replica_report: dict[str, Any] = field(default_factory=dict)


def _floor_for_layer(layer: int):
    """LP floor of one layer (``(floor_ns, seconds, lp_solution)``) or ``None``."""

    params = _CTX.get("floor_params")
    if params is None:
        return None
    from moeving.optimizer.floor import layer_floor

    try:
        result = layer_floor(_CTX["trace"], layer, params, mode=_CTX["config"].floor_mode, with_solution=True)
    except RuntimeError:
        return (0.0, 0.0, None)
    return (float(result.floor_ns), float(result.solve_seconds), result.x_solution)


def _search_layers(args) -> list[_LayerResult]:
    layers, worker_index = args
    if _CTX.get("cpus"):
        cpus = _CTX["cpus"]
        try:
            os.sched_setaffinity(0, {cpus[worker_index % len(cpus)]})
        except (AttributeError, OSError):
            pass
    profile, spec, trace = _CTX["profile"], _CTX["spec"], _CTX["trace"]
    config: SearchConfig = _CTX["config"]
    # the priced scorer is built once in the parent and inherited copy-on-write
    # through fork; a worker only ever touches the layers it owns
    scorer: IncrementalScorer = _CTX["scorer"]
    epr = trace.num_experts // trace.world_size
    out: list[_LayerResult] = []
    for layer in layers:
        rng = np.random.default_rng((int(config.rng_seed) * 1000003 + layer) % (2**32))
        report = search_layer(
            scorer, trace, layer, config, rng, experts_per_rank=epr, extra_seeds=_CTX.get("extra_seeds"), floor=_floor_for_layer(layer)
        )
        out.append(_LayerResult(layer=layer, owners=np.array(scorer.state.owners_le[layer], dtype=np.int64, copy=True), report=report))
    replica_config: ReplicaSearchConfig | None = _CTX.get("replica_config")
    if replica_config is not None and replica_config.extra_slots_per_rank > 0:
        full = np.array(_CTX["owners"], dtype=np.int64, copy=True)
        for result in out:
            full[result.layer] = result.owners
        state = ReplicaPlacementState(trace, full, slot_cap_per_rank=epr + replica_config.extra_slots_per_rank)
        rscorer = IncrementalScorer(profile, spec, state)
        for result in out:
            rng = np.random.default_rng((int(config.rng_seed) * 7919 + result.layer) % (2**32))
            rep = optimize_layer_replicas(rscorer, result.layer, replica_config, rng)
            result.hosts = np.array(state.hosts_lew[result.layer], dtype=bool, copy=True)
            result.routes = np.array(state.route_flat_l[result.layer], dtype=np.int64, copy=True)
            result.replica_report = {k: v for k, v in rep.__dict__.items() if not k.startswith("_")}
    return out


def _physical_first_cpus() -> list[int]:
    """CPUs allowed to this process, one per physical core first, SMT siblings after."""

    allowed = sorted(os.sched_getaffinity(0))
    seen: set[str] = set()
    first, rest = [], []
    for cpu in allowed:
        try:
            key = open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read().strip()
        except OSError:
            first.append(cpu)
            continue
        (rest if key in seen else first).append(cpu)
        seen.add(key)
    return first + rest


def optimize_step(
    platform,
    model,
    trace: RoutedStepTrace,
    *,
    start: np.ndarray | None = None,
    config: SearchConfig | None = None,
    replicas: ReplicaSearchConfig | None = None,
    workers: int = 1,
    extra_seeds: Mapping[str, np.ndarray] | None = None,
    pin_cpus: bool = False,
) -> Plan:
    """Search every layer (optionally in parallel) and return the plan."""

    config = config or SearchConfig()
    spec = platform.model_spec(model)
    profile = platform.scorer(model)
    owners0 = trace.block_owner_baseline() if start is None else np.array(start, dtype=np.int64, copy=True)
    if owners0.shape != (trace.num_layers, trace.num_experts):
        raise ValueError("start must have shape [layers, experts]")
    epr = trace.num_experts // trace.world_size
    floor_params = None
    if config.use_floor:
        from moeving.optimizer.floor import floor_params_for

        floor_params = floor_params_for(platform, model, trace)
    clock0 = time.perf_counter()
    scorer = IncrementalScorer(profile, spec, PlacementState(trace, owners0), naive_full_step=config.naive_full_step_pricing)
    start_ns = float(scorer.score_exact("start"))
    _CTX.clear()
    _CTX.update(
        profile=profile,
        spec=spec,
        trace=trace,
        owners=owners0,
        scorer=scorer,
        config=config,
        replica_config=replicas,
        extra_seeds={k: np.asarray(v, dtype=np.int64) for k, v in (extra_seeds or {}).items()} or None,
        floor_params=floor_params,
        cpus=_physical_first_cpus() if pin_cpus else None,
    )
    layers = trace.num_layers
    workers = max(1, min(int(workers), layers))
    chunks = [list(range(w, layers, workers)) for w in range(workers)]
    try:
        if workers == 1:
            results = [_search_layers((chunks[0], 0))]
        else:
            with mp.get_context("fork").Pool(processes=workers) as pool:
                results = pool.map(_search_layers, [(chunk, w) for w, chunk in enumerate(chunks)], chunksize=1)
    finally:
        _CTX.clear()
    wall = time.perf_counter() - clock0
    records = sorted((r for rs in results for r in rs), key=lambda r: r.layer)
    if [r.layer for r in records] != list(range(layers)):
        raise RuntimeError("layer coverage mismatch in parallel search")
    owners = np.stack([r.owners for r in records])
    plan = Plan(owners=owners, start_ns=start_ns)
    plan.layer_reports = [r.report.as_dict() for r in records]
    if replicas is not None and replicas.extra_slots_per_rank > 0:
        plan.hosts = np.stack([r.hosts for r in records])
        plan.routes = [r.routes for r in records]
        plan.replica_reports = [r.replica_report for r in records]
        state = ReplicaPlacementState(trace, owners, slot_cap_per_rank=epr + replicas.extra_slots_per_rank)
        for r in records:
            state.install_layer(r.layer, r.hosts, r.routes)
        plan.predicted_ns = float(platform.score_work(model, state.to_work("plan")))
    else:
        plan.predicted_ns = float(platform.score_work(model, PlacementState(trace, owners).to_work("plan")))
    # step trajectory: after seeding and after every accepted swap, the sum over layers of the
    # best advance so far (each layer's clock starts when its worker reaches it)
    plan.trajectory = _step_trajectory(records)
    plan.provenance = {
        "platform": platform.name,
        "model": spec.name,
        "workers": workers,
        "wall_seconds": wall,
        "config": {k: (v if not callable(v) else getattr(v, "__name__", str(v))) for k, v in config.__dict__.items()},
        "replicas": None if replicas is None else dict(replicas.__dict__),
        "floor": None if floor_params is None else getattr(floor_params, "provenance", "enabled"),
        "trace_fingerprint": trace.fingerprint,
        "scorer": getattr(profile, "scorer_id", None),
    }
    return plan


def _step_trajectory(records: list[_LayerResult]) -> list[tuple[float, float]]:
    events: list[tuple[float, int, float]] = []
    current = {}
    for r in records:
        traj = r.report.trajectory
        if not traj:
            continue
        current[r.layer] = traj[0][1]
        for t, adv in traj[1:]:
            events.append((t, r.layer, adv))
    total = sum(current.values())
    out = [(0.0, total)]
    for t, layer, adv in sorted(events):
        total += adv - current[layer]
        current[layer] = adv
        out.append((t, total))
    return out


__all__ = ["optimize_step"]
