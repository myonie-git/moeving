"""Compile variable-capacity and replica-routed MoE work.

The legacy single-step descriptor accepts one equal-capacity owner per logical
expert.  This module is the narrower bridge needed by trace-specific simulator
search: placement is an explicit ``[layer, expert, rank]`` copy mask, while
every token assignment independently selects one of those copies.

The lowering contract matches the current destination-coalesced A2A path.  A
source sends one hidden row per ``(token, destination rank)`` and the
destination performs its local weighted reduction before returning one row to
the token owner, so Combine is the transpose of Dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from moeving.evaluator.work import MappedStepWork

REPLICA_ROUTED_DESTINATION_COALESCED_A2A = (
    "replica_routed_destination_coalesced_a2a_v1"
)


class ReplicaWorkError(ValueError):
    """The placement or assignment-to-replica routing is invalid."""


@dataclass(frozen=True, slots=True)
class ReplicaRoutedWork:
    """Explicit work plus placement/routing resource accounting."""

    work: MappedStepWork
    slot_counts_lr: tuple[tuple[int, ...], ...]
    slot_limits_lr: tuple[tuple[int, ...], ...] | None
    replica_counts_le: tuple[tuple[int, ...], ...]
    extra_replicas_l: tuple[int, ...]
    total_extra_replicas: int


def _freeze_2d(array: np.ndarray) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(value) for value in row) for row in array)


def _validate_inputs(
    *,
    trace_step: np.ndarray,
    replica_mask_ler: np.ndarray,
    assignment_ranks_tlk: np.ndarray,
    slot_limits_lr: np.ndarray | None,
    world_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    trace = np.asarray(trace_step)
    replica_mask = np.asarray(replica_mask_ler)
    assignment_ranks = np.asarray(assignment_ranks_tlk)
    if trace.ndim != 3 or trace.dtype.kind not in "iu":
        raise ReplicaWorkError("trace_step must be integer [token, layer, top_k]")
    if replica_mask.ndim != 3 or replica_mask.dtype.kind not in "biu":
        raise ReplicaWorkError("replica_mask_ler must be [layer, expert, rank]")
    if assignment_ranks.shape != trace.shape or assignment_ranks.dtype.kind not in "iu":
        raise ReplicaWorkError("assignment_ranks_tlk must be an integer tensor matching trace_step")
    if world_size <= 0 or trace.shape[0] % world_size:
        raise ReplicaWorkError("world_size must be positive and divide the token count")
    tokens, layers, top_k = (int(value) for value in trace.shape)
    map_layers, experts, ranks = (int(value) for value in replica_mask.shape)
    if min(tokens, layers, top_k, experts) <= 0:
        raise ReplicaWorkError("all trace and placement axes must be non-empty")
    if map_layers != layers or ranks != world_size:
        raise ReplicaWorkError("replica_mask_ler must match the trace layer count and world_size")
    if int(trace.min()) < 0 or int(trace.max()) >= experts:
        raise ReplicaWorkError("trace contains an expert outside the placement")
    if int(assignment_ranks.min()) < 0 or int(assignment_ranks.max()) >= world_size:
        raise ReplicaWorkError("assignment_ranks_tlk contains an invalid rank")
    if not bool(np.logical_or(replica_mask == 0, replica_mask == 1).all()):
        raise ReplicaWorkError("replica_mask_ler must be a 0/1 copy mask")

    replica_mask = replica_mask.astype(bool, copy=False)
    if bool((replica_mask.sum(axis=2) == 0).any()):
        raise ReplicaWorkError("every logical expert needs at least one physical copy")

    # Keep validation memory proportional to one layer.  X16384 traces can
    # contain tens of millions of assignments, so a full int64 copy plus a
    # broadcast layer-index tensor is too expensive in a multicore search.
    for layer in range(layers):
        trace_layer = trace[:, layer, :]
        if top_k > 1 and bool(
            (np.diff(np.sort(trace_layer, axis=1), axis=1) == 0).any()
        ):
            raise ReplicaWorkError("trace contains duplicate Top-k expert ids")
        rank_layer = assignment_ranks[:, layer, :]
        selected_exists = replica_mask[layer, trace_layer, rank_layer]
        if not bool(selected_exists.all()):
            token, choice = (
                int(value) for value in np.argwhere(~selected_exists)[0]
            )
            expert = int(trace_layer[token, choice])
            rank = int(rank_layer[token, choice])
            raise ReplicaWorkError(
                f"assignment token={token}, layer={layer}, expert={expert} targets "
                f"rank={rank} without a replica"
            )
    limits: np.ndarray | None = None
    if slot_limits_lr is not None:
        raw_limits = np.asarray(slot_limits_lr)
        if raw_limits.shape != (layers, world_size) or raw_limits.dtype.kind not in "iu":
            raise ReplicaWorkError(
                "slot_limits_lr must be an integer [layer, rank] tensor"
            )
        if bool((raw_limits < 0).any()):
            raise ReplicaWorkError("slot_limits_lr must be non-negative")
        limits = np.ascontiguousarray(raw_limits, dtype=np.int64)
        slot_counts = replica_mask.sum(axis=1, dtype=np.int64)
        over_limit = slot_counts > limits
        if bool(over_limit.any()):
            layer, rank = (int(value) for value in np.argwhere(over_limit)[0])
            raise ReplicaWorkError(
                f"slot limit exceeded at layer={layer}, rank={rank}: "
                f"copies={int(slot_counts[layer, rank])}, "
                f"limit={int(limits[layer, rank])}"
            )
    return (
        np.ascontiguousarray(trace),
        np.ascontiguousarray(replica_mask),
        np.ascontiguousarray(assignment_ranks),
        limits,
    )


def compile_replica_routed_work(
    *,
    trace_step: np.ndarray,
    replica_mask_ler: np.ndarray,
    assignment_ranks_tlk: np.ndarray,
    slot_limits_lr: np.ndarray | None = None,
    world_size: int,
    mapping_id: str,
    workload_fingerprint: str,
) -> ReplicaRoutedWork:
    """Lower one explicit placement/routing plan to :class:`MappedStepWork`."""

    trace, replica_mask, assignment_ranks, slot_limits = _validate_inputs(
        trace_step=trace_step,
        replica_mask_ler=replica_mask_ler,
        assignment_ranks_tlk=assignment_ranks_tlk,
        slot_limits_lr=slot_limits_lr,
        world_size=world_size,
    )
    tokens, layers, _top_k = trace.shape
    experts = replica_mask.shape[1]
    tokens_per_source = tokens // world_size

    assignments_lre = np.zeros((layers, world_size, experts), dtype=np.int64)
    dispatch_rows_lsd = np.zeros((layers, world_size, world_size), dtype=np.int64)

    for layer in range(layers):
        experts_flat = trace[:, layer, :].reshape(-1)
        ranks_flat = assignment_ranks[:, layer, :].reshape(-1)
        np.add.at(assignments_lre[layer], (ranks_flat, experts_flat), 1)
        for source in range(world_size):
            begin = source * tokens_per_source
            end = begin + tokens_per_source
            destinations = assignment_ranks[begin:end, layer, :]
            for destination in range(world_size):
                dispatch_rows_lsd[layer, source, destination] = int(
                    np.count_nonzero(np.any(destinations == destination, axis=1))
                )

    combine_rows_lsd = dispatch_rows_lsd.transpose(0, 2, 1).copy()
    expected_per_layer = tokens * _top_k
    assignment_totals_l = assignments_lre.sum(axis=(1, 2), dtype=np.int64)
    if not bool((assignment_totals_l == expected_per_layer).all()):
        raise ReplicaWorkError("assignment conservation failed during replica lowering")
    for layer in range(layers):
        expected_expert_counts = np.bincount(
            trace[:, layer, :].reshape(-1),
            minlength=experts,
        )
        if not np.array_equal(
            assignments_lre[layer].sum(axis=0), expected_expert_counts
        ):
            raise ReplicaWorkError(
                f"per-expert assignment conservation failed at layer={layer}"
            )
    if not np.array_equal(combine_rows_lsd, dispatch_rows_lsd.transpose(0, 2, 1)):
        raise ReplicaWorkError("Combine transpose contract failed during replica lowering")
    slot_counts_lr = replica_mask.sum(axis=1, dtype=np.int64)
    work = MappedStepWork(
        mapping_id=mapping_id,
        workload_fingerprint=workload_fingerprint,
        assignments_lre=assignments_lre,
        dispatch_rows_lsd=dispatch_rows_lsd,
        combine_rows_lsd=combine_rows_lsd,
        resident_slots_lr=slot_counts_lr,
        lowering_contract=REPLICA_ROUTED_DESTINATION_COALESCED_A2A,
    )
    replica_counts_le = replica_mask.sum(axis=2, dtype=np.int64)
    extra_replicas_l = replica_counts_le.sum(axis=1, dtype=np.int64) - experts
    return ReplicaRoutedWork(
        work=work,
        slot_counts_lr=_freeze_2d(slot_counts_lr),
        slot_limits_lr=None if slot_limits is None else _freeze_2d(slot_limits),
        replica_counts_le=_freeze_2d(replica_counts_le),
        extra_replicas_l=tuple(int(value) for value in extra_replicas_l),
        total_extra_replicas=int(extra_replicas_l.sum(dtype=np.int64)),
    )


__all__ = [
    "REPLICA_ROUTED_DESTINATION_COALESCED_A2A",
    "ReplicaRoutedWork",
    "ReplicaWorkError",
    "compile_replica_routed_work",
]
