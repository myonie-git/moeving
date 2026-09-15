"""Replica phase: certificate-guided copy placement with free load routing.

Runs after the single-copy search.  Per layer, repeatedly:

1. read the critical certificate; candidate experts are the heaviest routed
   loads on the critical / core-critical ranks, candidate target ranks have
   slot headroom and early combine completion;
2. trial a copy: add the host, then shift assignment chunks to it in
   free-rider-first order (tokens already hitting the target contribute no new
   row; tokens whose old row disappears are a double win), keeping each chunk
   only if the exact layer delta improves — this realizes the "free per-copy
   load" ruling with the kernel as arbiter;
3. keep the copy if its net delta is negative, else revert everything
   (including the slot).

Slot budget: per-layer per-rank resident slots <= EPR + B (user contract).
All numbers are frozen-scorer J; slot usage is reported alongside, never
priced into J (free pre-residence caveat).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.replica_state import ReplicaPlacementState


@dataclass(frozen=True)
class ReplicaSearchConfig:
    extra_slots_per_rank: int = 2
    seconds_per_layer: float = 3.0
    max_passes: int = 24
    experts_per_pass: int = 4
    targets_per_expert: int = 3
    chunk_divisor: int = 8
    rng_seed: int = 20260828


@dataclass
class ReplicaLayerReport:
    layer: int
    start_advance_ns: float
    final_advance_ns: float
    copies_kept: int = 0
    copies_tried: int = 0
    chunks_moved: int = 0
    seconds: float = 0.0
    stop_reason: str = ""
    max_slots_used: int = 0


@dataclass
class ReplicaStepReport:
    layers: list[ReplicaLayerReport] = field(default_factory=list)
    screen_stats: dict[str, int] = field(default_factory=dict)

    @property
    def total_start_ns(self) -> float:
        return sum(report.start_advance_ns for report in self.layers)

    @property
    def total_final_ns(self) -> float:
        return sum(report.final_advance_ns for report in self.layers)

    @property
    def copies_kept(self) -> int:
        return sum(report.copies_kept for report in self.layers)


def _revert(scorer: IncrementalScorer, layer: int, ops: list, old_advance: float):
    state: ReplicaPlacementState = scorer.state
    for op in reversed(ops):
        kind = op[0]
        if kind == "reroute":
            _, expert, positions, old_ranks = op
            state.reroute_back(layer, expert, positions, old_ranks)
        elif kind == "host":
            _, expert, rank = op
            state.remove_host(layer, expert, rank)
    scorer.set_layer_advance(layer, old_advance)


def _try_copy(
    scorer: IncrementalScorer,
    layer: int,
    expert: int,
    target: int,
    config: ReplicaSearchConfig,
) -> tuple[float, int]:
    """Trial one copy of ``expert`` on ``target``; returns (delta, chunks)."""

    state: ReplicaPlacementState = scorer.state
    trace = state.trace
    entry_advance = scorer.layer_advance(layer)
    ops: list = []
    if not state.has_host(layer, expert, target):
        state.add_host(layer, expert, target)
        ops.append(("host", expert, target))

    tokens = trace.tokens_of(layer, expert)
    routed = state.route_positions(layer, expert)
    movable = np.nonzero(routed != target)[0]
    if len(movable) == 0:
        _revert(scorer, layer, ops, entry_advance)
        return 0.0, 0
    hits = state.hits_lxw[layer]
    free_rider = hits[tokens[movable], target] > 0
    frees_old_row = hits[tokens[movable], routed[movable]] == 1
    order = np.lexsort((~frees_old_row, ~free_rider))
    movable = movable[order]

    chunk = max(1, len(movable) // config.chunk_divisor)
    total_delta = 0.0
    chunks_moved = 0
    while len(movable) > 0:
        batch, movable = movable[:chunk], movable[chunk:]
        positions, old_ranks = state.reroute(layer, expert, batch, target)
        delta = scorer.refresh_layer(layer)
        if delta < 0.0:
            total_delta += delta
            chunks_moved += 1
            ops.append(("reroute", expert, positions, old_ranks))
        else:
            state.reroute_back(layer, expert, positions, old_ranks)
            scorer.refresh_layer(layer)
            break
    if total_delta < 0.0 and chunks_moved > 0:
        return total_delta, chunks_moved
    _revert(scorer, layer, ops, entry_advance)
    return 0.0, 0


def optimize_layer_replicas(
    scorer: IncrementalScorer,
    layer: int,
    config: ReplicaSearchConfig,
    rng: np.random.Generator,
) -> ReplicaLayerReport:
    state: ReplicaPlacementState = scorer.state
    trace = state.trace
    cap = state.slot_cap_per_rank
    report = ReplicaLayerReport(
        layer=layer,
        start_advance_ns=scorer.layer_advance(layer),
        final_advance_ns=scorer.layer_advance(layer),
    )
    start = perf_counter()
    deadline = start + config.seconds_per_layer
    for _ in range(config.max_passes):
        if perf_counter() > deadline:
            report.stop_reason = "budget"
            break
        detail = scorer.layer_detail(layer)
        focus_ranks = [detail["critical_rank"]]
        if detail["core_critical_rank"] not in focus_ranks:
            focus_ranks.append(detail["core_critical_rank"])
        combine_done = np.asarray(detail["combine_done_ns_r"])
        slack = np.nonzero(state.resident_lw[layer] < cap)[0]
        targets_all = slack[np.argsort(combine_done[slack])]
        improved = False
        for focus in focus_ranks:
            loads = state.routed_lew[layer, :, focus]
            candidates = np.argsort(-loads)[: config.experts_per_pass]
            candidates = candidates[loads[candidates] > 0]
            for expert in candidates:
                targets = [
                    int(rank)
                    for rank in targets_all
                    if rank != focus
                    and not state.has_host(layer, int(expert), int(rank))
                ][: config.targets_per_expert]
                for target in targets:
                    report.copies_tried += 1
                    delta, chunks = _try_copy(
                        scorer, layer, int(expert), target, config
                    )
                    if delta < 0.0:
                        report.copies_kept += 1
                        report.chunks_moved += chunks
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            report.stop_reason = "critically_stable"
            break
    if not report.stop_reason:
        report.stop_reason = "pass_limit"
    report.final_advance_ns = scorer.layer_advance(layer)
    report.seconds = perf_counter() - start
    report.max_slots_used = int(state.resident_lw[layer].max())
    if not state.slots_ok(layer):
        raise AssertionError(f"slot budget violated at layer {layer}")
    del rng, trace
    return report


def optimize_step_replicas(
    profile,
    model,
    trace,
    owners_single_copy: np.ndarray,
    *,
    config: ReplicaSearchConfig | None = None,
) -> tuple[ReplicaPlacementState, ReplicaStepReport]:
    """Replica phase over every layer, starting from a single-copy placement."""

    config = config or ReplicaSearchConfig()
    epr = trace.num_experts // trace.world_size
    state = ReplicaPlacementState(
        trace,
        owners_single_copy,
        slot_cap_per_rank=epr + config.extra_slots_per_rank,
    )
    scorer = IncrementalScorer(profile, model, state)
    rng = np.random.default_rng(config.rng_seed)
    report = ReplicaStepReport()
    for layer in range(trace.num_layers):
        report.layers.append(
            optimize_layer_replicas(scorer, layer, config, rng)
        )
    report.screen_stats = dict(scorer.screen_stats)
    return state, report
