from __future__ import annotations

import numpy as np
import pytest

from moeving.evaluator.replica_work import (
    ReplicaWorkError,
    compile_replica_routed_work,
)


def _example() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trace = np.asarray(
        [
            [[0, 1]],
            [[0, 2]],
            [[0, 1]],
            [[2, 3]],
        ],
        dtype=np.int64,
    )
    replica_mask = np.asarray(
        [
            [
                [1, 1],  # expert 0 is replicated
                [1, 0],
                [0, 1],
                [0, 1],
            ]
        ],
        dtype=bool,
    )
    assignment_ranks = np.asarray(
        [
            [[0, 0]],
            [[1, 1]],
            [[1, 0]],
            [[1, 1]],
        ],
        dtype=np.int64,
    )
    return trace, replica_mask, assignment_ranks


def test_compiles_variable_capacity_replica_routing_into_explicit_work() -> None:
    trace, replica_mask, assignment_ranks = _example()
    result = compile_replica_routed_work(
        trace_step=trace,
        replica_mask_ler=replica_mask,
        assignment_ranks_tlk=assignment_ranks,
        world_size=2,
        mapping_id="replica-example",
        workload_fingerprint="trace-example",
    )

    assert result.work.lowering_contract == "replica_routed_destination_coalesced_a2a_v1"
    assert result.work.assignments_lre == (((1, 2, 0, 0), (2, 0, 2, 1)),)
    assert result.work.dispatch_rows_lsd == (((1, 1), (1, 2)),)
    assert result.work.combine_rows_lsd == (((1, 1), (1, 2)),)
    assert result.slot_counts_lr == ((2, 3),)
    assert result.work.resident_slots_lr == result.slot_counts_lr
    assert result.replica_counts_le == ((2, 1, 1, 1),)
    assert result.total_extra_replicas == 1
    assert result.extra_replicas_l == (1,)
    assert tuple(
        sum(sum(rank) for rank in layer)
        for layer in result.work.assignments_lre
    ) == (trace.shape[0] * trace.shape[2],)


def test_enforces_optional_per_layer_rank_slot_limits() -> None:
    trace, replica_mask, assignment_ranks = _example()
    result = compile_replica_routed_work(
        trace_step=trace,
        replica_mask_ler=replica_mask,
        assignment_ranks_tlk=assignment_ranks,
        slot_limits_lr=np.asarray([[2, 3]], dtype=np.int64),
        world_size=2,
        mapping_id="replica-example",
        workload_fingerprint="trace-example",
    )

    assert result.slot_counts_lr == ((2, 3),)
    assert result.slot_limits_lr == ((2, 3),)

    with pytest.raises(ReplicaWorkError, match="slot limit"):
        compile_replica_routed_work(
            trace_step=trace,
            replica_mask_ler=replica_mask,
            assignment_ranks_tlk=assignment_ranks,
            slot_limits_lr=np.asarray([[1, 3]], dtype=np.int64),
            world_size=2,
            mapping_id="over-capacity",
            workload_fingerprint="trace-example",
        )


def test_rejects_duplicate_topk_experts_and_non_boolean_copy_counts() -> None:
    trace, replica_mask, assignment_ranks = _example()
    trace[0, 0] = (0, 0)
    assignment_ranks[0, 0] = (0, 1)

    with pytest.raises(ReplicaWorkError, match="duplicate Top-k"):
        compile_replica_routed_work(
            trace_step=trace,
            replica_mask_ler=replica_mask,
            assignment_ranks_tlk=assignment_ranks,
            world_size=2,
            mapping_id="duplicate-topk",
            workload_fingerprint="trace-example",
        )

    trace, replica_mask, assignment_ranks = _example()
    invalid_mask = replica_mask.astype(np.int64)
    invalid_mask[0, 0, 0] = 2
    with pytest.raises(ReplicaWorkError, match="0/1 copy mask"):
        compile_replica_routed_work(
            trace_step=trace,
            replica_mask_ler=invalid_mask,
            assignment_ranks_tlk=assignment_ranks,
            world_size=2,
            mapping_id="duplicate-copy-on-rank",
            workload_fingerprint="trace-example",
        )


def test_rejects_assignment_sent_to_a_rank_without_the_expert() -> None:
    trace, replica_mask, assignment_ranks = _example()
    assignment_ranks[0, 0, 1] = 1  # expert 1 exists only on rank 0

    with pytest.raises(ReplicaWorkError, match="without a replica"):
        compile_replica_routed_work(
            trace_step=trace,
            replica_mask_ler=replica_mask,
            assignment_ranks_tlk=assignment_ranks,
            world_size=2,
            mapping_id="bad-routing",
            workload_fingerprint="trace-example",
        )


def test_rejects_missing_logical_expert_coverage() -> None:
    trace, replica_mask, assignment_ranks = _example()
    replica_mask[0, 3] = False

    with pytest.raises(ReplicaWorkError, match="at least one physical copy"):
        compile_replica_routed_work(
            trace_step=trace,
            replica_mask_ler=replica_mask,
            assignment_ranks_tlk=assignment_ranks,
            world_size=2,
            mapping_id="missing-expert",
            workload_fingerprint="trace-example",
        )


def test_combine_is_the_transpose_of_asymmetric_destination_coalesced_dispatch() -> None:
    trace = np.asarray([[[0]], [[0]], [[1]], [[1]]], dtype=np.int16)
    replica_mask = np.asarray([[[0, 1], [0, 1]]], dtype=bool)
    assignment_ranks = np.ones_like(trace, dtype=np.int8)

    result = compile_replica_routed_work(
        trace_step=trace,
        replica_mask_ler=replica_mask,
        assignment_ranks_tlk=assignment_ranks,
        world_size=2,
        mapping_id="asymmetric-traffic",
        workload_fingerprint="asymmetric-step",
    )

    assert result.work.dispatch_rows_lsd == (((0, 2), (0, 2)),)
    assert result.work.combine_rows_lsd == (((0, 0), (2, 2)),)
