from __future__ import annotations

import numpy as np
import pytest

from moeving.vllm_ext.mapping_controller import (
    aggregate_expert_fingerprint_reports,
    commit_prepared_static_map,
    fingerprint_static_expert_weights,
    install_static_map,
    prepare_static_map,
    profile_static_map_install,
    validate_static_map_phase_reports,
)
from moeving.vllm_ext.static_map_worker import (
    inverse_zero_replica_map,
    validate_static_map,
)


def test_zero_replica_map_validation_and_inverse_are_unambiguous() -> None:
    physical_to_logical = np.array([[2, 0, 3, 1], [1, 3, 0, 2]], dtype=np.int64)

    validated = validate_static_map(physical_to_logical, expected_layers=2, expected_experts=4)
    logical_to_physical, replica_count = inverse_zero_replica_map(validated)

    assert logical_to_physical[:, :, 0].tolist() == [[1, 3, 0, 2], [2, 0, 3, 1]]
    assert replica_count.tolist() == [[1, 1, 1, 1], [1, 1, 1, 1]]


def test_static_map_rejects_duplicate_or_missing_logical_experts() -> None:
    invalid = np.array([[0, 1, 1, 3]], dtype=np.int64)
    with pytest.raises(ValueError, match="strict permutation"):
        validate_static_map(invalid, expected_layers=1, expected_experts=4)


class _FakeLlm:
    def __init__(self, prepared: list[dict], committed: list[dict]) -> None:
        self.prepared = prepared
        self.committed = committed
        self.calls: list[tuple[str, float | None, dict]] = []

    def collective_rpc(self, method, timeout=None, kwargs=None):
        self.calls.append((method, timeout, kwargs or {}))
        return self.prepared if method == "prepare_static_map" else self.committed


def _prepare_report(rank: int, file_hash: str, array_hash: str = "array") -> dict:
    return {
        "rank": rank,
        "map_path": "/map.npy",
        "file_sha256": file_hash,
        "array_sha256": array_hash,
        "shape": [2, 4],
    }


def _commit_report(rank: int, file_hash: str, array_hash: str = "array") -> dict:
    return {
        **_prepare_report(rank, file_hash, array_hash),
        "previous_array_sha256": "previous",
        "map_changed": True,
        "logical_to_physical_sha256": "l2p",
        "replica_count_sha256": "count",
        "frozen": True,
    }


def test_controller_does_not_enter_collective_commit_when_prepare_disagrees(
    tmp_path,
) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    llm = _FakeLlm(
        [_prepare_report(0, file_hash), _prepare_report(1, file_hash, "different")],
        [],
    )

    with pytest.raises(RuntimeError, match="workers disagree on array_sha256"):
        install_static_map(llm, map_path)
    assert [call[0] for call in llm.calls] == ["prepare_static_map"]


def test_controller_prepares_before_collective_commit(tmp_path) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    llm = _FakeLlm(
        [_prepare_report(0, file_hash), _prepare_report(1, file_hash)],
        [_commit_report(0, file_hash), _commit_report(1, file_hash)],
    )

    reports = install_static_map(llm, map_path, rpc_timeout_seconds=12.5)

    assert len(reports) == 2
    assert [call[0] for call in llm.calls] == [
        "prepare_static_map",
        "commit_static_map",
    ]
    assert [call[1] for call in llm.calls] == [12.5, 12.5]


def test_profiled_install_keeps_controller_and_worker_phase_ledgers(tmp_path) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    prepared = [_prepare_report(rank, file_hash) for rank in range(2)]
    committed = [_commit_report(rank, file_hash) for rank in range(2)]
    prepared[0]["timing_seconds"] = {
        "read_and_hash": 0.004,
        "load_and_validate": 0.006,
        "total": 0.01,
    }
    prepared[1]["timing_seconds"] = {
        "read_and_hash": 0.008,
        "load_and_validate": 0.012,
        "total": 0.02,
    }
    commit_keys = {
        "host_mapping_prepare": 0.01,
        "quiescence_wait": 0.01,
        "mapping_tensor_upload": 0.01,
        "state_count_allreduce": 0.02,
        "static_policy_callback": 0.001,
        "expert_weight_move": 0.2,
        "state_rearrange_total": 0.25,
        "verification": 0.01,
        "total": 0.3,
    }
    committed[0]["timing_seconds"] = commit_keys
    committed[1]["timing_seconds"] = {
        **commit_keys,
        "expert_weight_move": 0.3,
        "state_rearrange_total": 0.35,
        "total": 0.4,
    }
    llm = _FakeLlm(prepared, committed)

    profile = profile_static_map_install(llm, map_path, expected_world_size=2)

    assert profile["controller_seconds"]["total"] >= 0
    assert profile["worker_critical_path_seconds"]["prepare.total"] == 0.02
    assert profile["worker_critical_path_seconds"]["commit.state_rearrange_total"] == 0.35
    assert profile["worker_critical_path_seconds"]["commit.expert_weight_move"] == 0.3
    assert profile["prepare_reports"] == prepared
    assert profile["commit_reports"] == committed
    assert llm.calls[1][2]["profile_timings"] is True


def test_profiled_install_fails_closed_when_a_worker_timing_is_incomplete(tmp_path) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    prepared = [_prepare_report(rank, file_hash) for rank in range(2)]
    committed = [_commit_report(rank, file_hash) for rank in range(2)]
    for report in prepared:
        report["timing_seconds"] = {
            "read_and_hash": 0.001,
            "load_and_validate": 0.001,
            "total": 0.002,
        }
    committed[0]["timing_seconds"] = {
        "host_mapping_prepare": 0.001,
        "quiescence_wait": 0.001,
        "mapping_tensor_upload": 0.001,
        "state_count_allreduce": 0.001,
        "static_policy_callback": 0.001,
        "expert_weight_move": 0.001,
        "state_rearrange_total": 0.004,
        "verification": 0.001,
        "total": 0.008,
    }
    committed[1]["timing_seconds"] = {**committed[0]["timing_seconds"]}
    del committed[1]["timing_seconds"]["verification"]

    with pytest.raises(RuntimeError, match="missing timing phase verification"):
        profile_static_map_install(
            _FakeLlm(prepared, committed),
            map_path,
            expected_world_size=2,
        )


def test_external_controller_can_prepare_and_commit_in_separate_global_phases(
    tmp_path,
) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    llm = _FakeLlm(
        [_prepare_report(5, file_hash)],
        [_commit_report(5, file_hash)],
    )

    local_prepared = prepare_static_map(
        llm,
        map_path,
        expected_ranks=(5,),
        rpc_timeout_seconds=12.5,
    )
    globally_prepared = validate_static_map_phase_reports(
        [_prepare_report(rank, file_hash) for rank in range(8)],
        phase="prepare",
        expected_world_size=8,
    )
    local_committed = commit_prepared_static_map(
        llm,
        expected_array_sha256=globally_prepared["array_sha256"],
        expected_file_sha256=file_hash,
        expected_ranks=(5,),
        rpc_timeout_seconds=12.5,
    )

    assert local_prepared == [_prepare_report(5, file_hash)]
    assert local_committed == [_commit_report(5, file_hash)]
    assert [call[0] for call in llm.calls] == [
        "prepare_static_map",
        "commit_static_map",
    ]


def test_global_commit_consensus_requires_derived_mapping_fields() -> None:
    reports = [_commit_report(rank, "file") for rank in range(8)]

    canonical = validate_static_map_phase_reports(
        reports,
        phase="commit",
        expected_world_size=8,
    )
    assert canonical["logical_to_physical_sha256"] == "l2p"
    assert canonical["replica_count_sha256"] == "count"
    assert canonical["map_changed"] is True

    del reports[7]["logical_to_physical_sha256"]
    with pytest.raises(RuntimeError, match="missing logical_to_physical_sha256"):
        validate_static_map_phase_reports(
            reports,
            phase="commit",
            expected_world_size=8,
        )


def test_controller_rejects_partial_rank_reports(tmp_path) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    llm = _FakeLlm(
        [_prepare_report(0, file_hash)],
        [_commit_report(0, file_hash)],
    )

    with pytest.raises(RuntimeError, match=r"expected \[0, 1\]"):
        install_static_map(llm, map_path, expected_world_size=2)


def test_controller_rejects_missing_consensus_field(tmp_path) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    missing_shape = _prepare_report(1, file_hash)
    del missing_shape["shape"]
    llm = _FakeLlm(
        [_prepare_report(0, file_hash), missing_shape],
        [],
    )

    with pytest.raises(RuntimeError, match="missing shape"):
        install_static_map(llm, map_path, expected_world_size=2)


def test_external_launcher_can_validate_one_global_rank_per_local_executor(
    tmp_path,
) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    file_hash = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    llm = _FakeLlm(
        [_prepare_report(5, file_hash)],
        [_commit_report(5, file_hash)],
    )

    reports = install_static_map(llm, map_path, expected_ranks=(5,))

    assert [report["rank"] for report in reports] == [5]


def test_controller_rejects_ambiguous_world_size_and_explicit_ranks(tmp_path) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8).reshape(2, 4))
    llm = _FakeLlm([], [])

    with pytest.raises(ValueError, match="mutually exclusive"):
        install_static_map(
            llm,
            map_path,
            expected_world_size=1,
            expected_ranks=(5,),
        )


def test_fingerprint_rejects_incomplete_logical_expert_coverage() -> None:
    llm = _FakeLlm(
        [],
        [
            {"rank": 0, "records": [[0, 0, "zero"]]},
            {"rank": 1, "records": [[0, 1, "one"]]},
        ],
    )

    with pytest.raises(RuntimeError, match="coverage mismatch: missing=2"):
        fingerprint_static_expert_weights(
            llm,
            expected_world_size=2,
            expected_layers=1,
            expected_experts=4,
        )


def test_global_expert_fingerprint_requires_exact_coverage_and_is_order_stable() -> None:
    reports = [
        {
            "rank": rank,
            "records": [[0, rank, f"expert-{rank}"]],
        }
        for rank in range(4)
    ]

    forward = aggregate_expert_fingerprint_reports(
        reports,
        expected_world_size=4,
        expected_layers=1,
        expected_experts=4,
    )
    reverse = aggregate_expert_fingerprint_reports(
        list(reversed(reports)),
        expected_world_size=4,
        expected_layers=1,
        expected_experts=4,
    )

    assert forward["logical_experts_fingerprinted"] == 4
    assert forward["logical_weight_sample_sha256"] == reverse["logical_weight_sample_sha256"]
    assert len(forward["logical_weight_sample_sha256"]) == 64


def test_global_expert_fingerprint_rejects_duplicate_cross_rank_record() -> None:
    reports = [
        {"rank": 0, "records": [[0, 0, "zero"]]},
        {"rank": 1, "records": [[0, 0, "duplicate"]]},
    ]

    with pytest.raises(RuntimeError, match="duplicate expert fingerprint"):
        aggregate_expert_fingerprint_reports(
            reports,
            expected_world_size=2,
            expected_layers=1,
            expected_experts=2,
        )
