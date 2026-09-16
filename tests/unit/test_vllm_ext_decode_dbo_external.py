from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from moeving.vllm_ext.dbo.external import (
    aggregate_rank_reports,
    build_launch_contract,
    finalize_rank0_artifact,
    gather_all_rank_objects,
    install_static_map_two_phase_external,
    partition_requests_for_dp,
    validate_a100_sxm_topology,
)
from moeving.vllm_ext.dbo.plan import DboExperimentPlan
from moeving.vllm_ext.runners import decode_dbo_window


def test_dbo_runner_enables_and_records_vllm_request_stats() -> None:
    """TTFT/TPOT require vLLM RequestState.stats in the measured run."""

    runner = (
        Path(decode_dbo_window.__file__)
    )
    tree = ast.parse(runner.read_text())

    engine_contract = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "engine_contract"
            for target in node.targets
        )
    )
    assert isinstance(engine_contract, ast.Dict)
    contract_values = {
        key.value: value
        for key, value in zip(engine_contract.keys, engine_contract.values, strict=True)
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    disable_log_stats = contract_values["disable_log_stats"]
    assert isinstance(disable_log_stats, ast.Constant)
    assert disable_log_stats.value is False

    llm_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "LLM"
    )
    llm_keywords = {keyword.arg: keyword.value for keyword in llm_call.keywords}
    llm_disable_log_stats = llm_keywords["disable_log_stats"]
    assert isinstance(llm_disable_log_stats, ast.Constant)
    assert llm_disable_log_stats.value is False

    finalize_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "finalize_rank0_artifact"
    )
    artifact_context = next(
        keyword.value
        for keyword in finalize_call.keywords
        if keyword.arg == "artifact_context"
    )
    assert isinstance(artifact_context, ast.Dict)
    artifact_values = {
        key.value: value
        for key, value in zip(
            artifact_context.keys, artifact_context.values, strict=True
        )
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    recorded_contract = artifact_values["engine_contract"]
    assert isinstance(recorded_contract, ast.Name)
    assert recorded_contract.id == "engine_contract"


def _requests() -> list[dict]:
    return [
        {
            "prompt_index": 10,
            "slot": 0,
            "relative_admission_step": 0,
            "forced_token_ids": [1, 2],
        },
        {
            "prompt_index": 11,
            "slot": 1,
            "relative_admission_step": 0,
            "forced_token_ids": [3],
        },
        {
            "prompt_index": 12,
            "slot": 2,
            "relative_admission_step": 0,
            "forced_token_ids": [4, 5, 6],
        },
        {
            "prompt_index": 13,
            "slot": 3,
            "relative_admission_step": 0,
            "forced_token_ids": [7, 8],
        },
        {
            "prompt_index": 14,
            "slot": 2,
            "relative_admission_step": 3,
            "forced_token_ids": [9],
        },
        {
            "prompt_index": 15,
            "slot": 1,
            "relative_admission_step": 1,
            "forced_token_ids": [10, 11],
        },
    ]


def test_dp_partition_keeps_each_slot_and_its_refills_on_one_dp_rank() -> None:
    dp0 = partition_requests_for_dp(
        _requests(), data_parallel_rank=0, data_parallel_size=2, global_concurrency=4
    )
    dp1 = partition_requests_for_dp(
        _requests(), data_parallel_rank=1, data_parallel_size=2, global_concurrency=4
    )

    assert dp0.local_concurrency == dp1.local_concurrency == 2
    assert [row["prompt_index"] for row in dp0.requests] == [10, 12, 14]
    assert [row["global_slot"] for row in dp0.requests] == [0, 2, 2]
    assert [row["slot"] for row in dp0.requests] == [0, 1, 1]
    assert dp0.output_tokens == 6

    assert [row["prompt_index"] for row in dp1.requests] == [11, 13, 15]
    assert [row["global_slot"] for row in dp1.requests] == [1, 3, 1]
    assert [row["slot"] for row in dp1.requests] == [0, 1, 0]
    assert dp1.output_tokens == 5
    assert dp0.schedule_sha256 != dp1.schedule_sha256

    # The input plan remains globally addressed and is not mutated in place.
    assert "global_slot" not in _requests()[0]


@pytest.mark.parametrize(
    ("requests", "rank", "size", "concurrency", "message"),
    [
        (_requests(), 2, 2, 4, "data_parallel_rank"),
        (_requests(), 0, 2, 3, "divisible"),
        ([{"prompt_index": 0}], 0, 2, 4, "missing slot"),
        (
            [{"prompt_index": 0, "slot": 4, "forced_token_ids": [1]}],
            0,
            2,
            4,
            "outside",
        ),
    ],
)
def test_dp_partition_fails_closed_on_invalid_layout(
    requests: list[dict], rank: int, size: int, concurrency: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        partition_requests_for_dp(
            requests,
            data_parallel_rank=rank,
            data_parallel_size=size,
            global_concurrency=concurrency,
        )


def _rank_reports() -> list[dict]:
    reports = []
    elapsed = [1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2, 2.3]
    for rank in range(8):
        dp_rank = rank // 4
        tp_rank = rank % 4
        reports.append(
            {
                "schema_version": 1,
                "status": "complete",
                "global_rank": rank,
                "local_rank": rank,
                "data_parallel_rank": dp_rank,
                "tensor_parallel_rank": tp_rank,
                "arm": "A",
                "enable_dbo": True,
                "config_sha256": "config",
                "workload_sha256": "workload",
                "map_sha256": "map",
                "local_schedule_sha256": f"schedule-dp{dp_rank}",
                "forced_output_sha256": f"tokens-dp{dp_rank}",
                "local_output_tokens": 100 + 20 * dp_rank,
                "local_measured_seconds": elapsed[rank],
                "map_install_array_sha256": "installed-map",
                "map_install_logical_to_physical_sha256": "installed-l2p",
                "map_install_replica_count_sha256": "installed-replicas",
                "map_install_map_changed": True,
                "logical_weight_sample_sha256": "weights",
                "logical_experts_fingerprinted": 48 * 128,
                "token_conservation": {
                    "global_output_tokens": 220,
                    "dp_output_tokens": [100, 120],
                    "sum_matches_global": True,
                    "local_matches_dp_plan": True,
                },
                "natural_greedy_canary_sha256": "natural-token",
                "request_metrics": (
                    {
                        "first_token_latency_seconds": {"p50": 0.1 + dp_rank},
                        "mean_tpot_seconds": {"p50": 0.01 + dp_rank},
                        "per_request": [
                            {
                                "prompt_index": 100 + dp_rank,
                                "slot": dp_rank,
                                "first_token_latency_seconds": 0.1 + dp_rank,
                                "mean_tpot_seconds": 0.01 + dp_rank,
                            },
                            {
                                "prompt_index": 200 + dp_rank,
                                "slot": dp_rank + 2,
                                "first_token_latency_seconds": 0.2 + dp_rank,
                                "mean_tpot_seconds": 0.02 + dp_rank,
                            },
                        ],
                    }
                    if tp_rank == 0
                    else None
                ),
            }
        )
    return reports


def test_global_consensus_uses_rank_max_time_and_counts_each_dp_shard_once() -> None:
    summary = aggregate_rank_reports(
        _rank_reports(), DboExperimentPlan.a100_sxm8().external_launcher()
    )

    assert summary["rank_max_measured_seconds"] == pytest.approx(2.3)
    assert summary["global_output_tokens"] == 220
    assert summary["token_conservation"]["dp_output_tokens"] == [100, 120]
    assert summary["global_output_tokens_per_second"] == pytest.approx(220 / 2.3)
    assert summary["map_install_logical_to_physical_sha256"] == "installed-l2p"
    assert summary["map_install_replica_count_sha256"] == "installed-replicas"
    assert summary["map_install_map_changed"] is True
    assert summary["logical_weight_sample_sha256"] == "weights"
    assert summary["logical_experts_fingerprinted"] == 48 * 128
    assert summary["natural_greedy_canary_sha256"] == "natural-token"
    assert summary["global_request_metrics"]["request_count"] == 4
    assert summary["global_request_metrics"]["first_token_latency_seconds"] == {
        "p50": pytest.approx(0.65),
        "p95": pytest.approx(1.185),
        "p99": pytest.approx(1.197),
    }
    assert summary["global_request_metrics"]["mean_tpot_seconds"] == {
        "p50": pytest.approx(0.515),
        "p95": pytest.approx(1.0185),
        "p99": pytest.approx(1.0197),
    }
    assert [
        row["data_parallel_rank"]
        for row in summary["global_request_metrics"]["per_request"]
    ] == [0, 0, 1, 1]
    assert summary["dp_groups"] == [
        {
            "data_parallel_rank": 0,
            "global_ranks": [0, 1, 2, 3],
            "local_output_tokens": 100,
            "rank_max_measured_seconds": 1.3,
            "local_schedule_sha256": "schedule-dp0",
            "forced_output_sha256": "tokens-dp0",
            "request_count": 2,
        },
        {
            "data_parallel_rank": 1,
            "global_ranks": [4, 5, 6, 7],
            "local_output_tokens": 120,
            "rank_max_measured_seconds": 2.3,
            "local_schedule_sha256": "schedule-dp1",
            "forced_output_sha256": "tokens-dp1",
            "request_count": 2,
        },
    ]
    assert [row["global_rank"] for row in summary["rank_reports"]] == list(range(8))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: rows.pop(), "exactly 8"),
        (lambda rows: rows[1].__setitem__("global_rank", 0), "duplicate"),
        (lambda rows: rows[7].__setitem__("arm", "HOT16"), "disagree on arm"),
        (
            lambda rows: rows[3].__setitem__("local_schedule_sha256", "different-schedule"),
            "DP rank 0 reports disagree",
        ),
        (lambda rows: rows[2].__setitem__("status", "failed"), "failed ranks"),
        (
            lambda rows: rows[6].__setitem__("map_install_array_sha256", "wrong"),
            "disagree on map_install_array_sha256",
        ),
        (
            lambda rows: rows[6].__setitem__("map_install_logical_to_physical_sha256", "wrong"),
            "disagree on map_install_logical_to_physical_sha256",
        ),
        (
            lambda rows: rows[6].__setitem__("logical_weight_sample_sha256", "wrong"),
            "disagree on logical_weight_sample_sha256",
        ),
    ],
)
def test_global_consensus_fails_closed_on_incomplete_or_divergent_ranks(
    mutate, message: str
) -> None:
    rows = _rank_reports()
    mutate(rows)

    with pytest.raises(RuntimeError, match=message):
        aggregate_rank_reports(rows, DboExperimentPlan.a100_sxm8().external_launcher())


def test_global_consensus_rejects_dp_token_total_that_differs_from_plan() -> None:
    rows = _rank_reports()
    for row in rows:
        row["token_conservation"] = {
            **row["token_conservation"],
            "global_output_tokens": 221,
        }

    with pytest.raises(RuntimeError, match="does not match the global replay plan"):
        aggregate_rank_reports(rows, DboExperimentPlan.a100_sxm8().external_launcher())


def test_global_consensus_requires_request_metrics_on_each_dp_tp0() -> None:
    rows = _rank_reports()
    rows[4]["request_metrics"] = None

    with pytest.raises(RuntimeError, match="TP0 request_metrics"):
        aggregate_rank_reports(rows, DboExperimentPlan.a100_sxm8().external_launcher())


def test_global_consensus_rejects_request_metrics_without_ttft() -> None:
    rows = _rank_reports()
    del rows[0]["request_metrics"]["per_request"][0][
        "first_token_latency_seconds"
    ]

    with pytest.raises(RuntimeError, match="TTFT must be finite"):
        aggregate_rank_reports(rows, DboExperimentPlan.a100_sxm8().external_launcher())


@pytest.mark.parametrize("field", ["local_measured_seconds", "request_ttft"])
def test_global_consensus_rejects_nonfinite_measurements(field: str) -> None:
    rows = _rank_reports()
    if field == "local_measured_seconds":
        rows[0][field] = float("nan")
    else:
        rows[0]["request_metrics"]["per_request"][0][
            "first_token_latency_seconds"
        ] = float("inf")

    with pytest.raises(RuntimeError, match="finite"):
        aggregate_rank_reports(rows, DboExperimentPlan.a100_sxm8().external_launcher())


def test_finalize_gathers_on_every_rank_but_only_global_rank_zero_writes(
    tmp_path: Path,
) -> None:
    reports = _rank_reports()
    calls: list[int] = []

    def gather(output: list[dict | None], local: dict) -> None:
        calls.append(local["global_rank"])
        output[:] = reports

    output = tmp_path / "global.json"
    nonzero_summary = finalize_rank0_artifact(
        local_report=reports[5],
        launcher=DboExperimentPlan.a100_sxm8().external_launcher(),
        all_gather_object=gather,
        output=output,
    )
    assert nonzero_summary["rank_max_measured_seconds"] == 2.3
    assert not output.exists()

    rank0_summary = finalize_rank0_artifact(
        local_report=reports[0],
        launcher=DboExperimentPlan.a100_sxm8().external_launcher(),
        all_gather_object=gather,
        output=output,
        artifact_context={"experiment": "dbo-a100"},
    )
    artifact = json.loads(output.read_text())
    assert calls == [5, 0]
    assert artifact["status"] == "complete"
    assert artifact["conclusions_allowed"] is False
    assert artifact["experiment"] == "dbo-a100"
    assert artifact["global_summary"] == rank0_summary
    assert not (tmp_path / "global.json.tmp").exists()


def test_gather_all_rank_objects_requires_every_global_rank_once() -> None:
    reports = [{"rank": rank, "value": "same"} for rank in range(8)]

    def gather(output: list[dict | None], local: dict) -> None:
        output[:] = reports

    gathered = gather_all_rank_objects(
        local_object=reports[3],
        world_size=8,
        all_gather_object=gather,
        rank_field="rank",
        context="map prepare",
    )
    assert [row["rank"] for row in gathered] == list(range(8))

    reports[7]["rank"] = 6
    with pytest.raises(RuntimeError, match="duplicate map prepare ranks"):
        gather_all_rank_objects(
            local_object=reports[0],
            world_size=8,
            all_gather_object=gather,
            rank_field="rank",
            context="map prepare",
        )


def test_external_map_install_has_global_prepare_barrier_commit_and_fingerprint(
    tmp_path: Path,
) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8, dtype=np.int64).reshape(2, 4))
    file_sha256 = __import__("hashlib").sha256(map_path.read_bytes()).hexdigest()
    events: list[str] = []

    class FakeLlm:
        def collective_rpc(self, method, timeout=None, kwargs=None):
            del timeout, kwargs
            events.append(f"rpc:{method}")
            if method == "prepare_static_map":
                return [
                    {
                        "rank": 3,
                        "map_path": str(map_path.resolve()),
                        "file_sha256": file_sha256,
                        "array_sha256": "array",
                        "shape": [2, 4],
                    }
                ]
            if method == "commit_static_map":
                return [
                    {
                        "rank": 3,
                        "map_path": str(map_path.resolve()),
                        "file_sha256": file_sha256,
                        "array_sha256": "array",
                        "previous_array_sha256": "old",
                        "map_changed": True,
                        "logical_to_physical_sha256": "l2p",
                        "replica_count_sha256": "replicas",
                        "shape": [2, 4],
                        "frozen": True,
                    }
                ]
            assert method == "fingerprint_static_expert_weights"
            return [{"rank": 3, "records": [[0, 3, "local"]]}]

    def gather(output: list[dict | None], local: dict) -> None:
        report = local["report"]
        if "records" in report:
            phase = "fingerprint"
            reports = [
                {
                    "rank": rank,
                    "records": [
                        [
                            rank // 2,
                            (rank % 2) * 2 + offset,
                            f"weight-{rank}-{offset}",
                        ]
                        for offset in range(2)
                    ],
                }
                for rank in range(4)
            ]
        elif "previous_array_sha256" in report:
            phase = "commit"
            reports = [{**report, "rank": rank} for rank in range(4)]
        else:
            phase = "prepare"
            reports = [{**report, "rank": rank} for rank in range(4)]
        output[:] = [
            {
                "rank": rank,
                "ok": True,
                "report": stage_report,
                "error_type": None,
                "error": None,
            }
            for rank, stage_report in enumerate(reports)
        ]
        events.append(f"gather:{phase}")

    def barrier() -> None:
        events.append("barrier")

    result = install_static_map_two_phase_external(
        FakeLlm(),
        map_path,
        global_rank=3,
        world_size=4,
        all_gather_object=gather,
        barrier=barrier,
    )

    assert events == [
        "rpc:prepare_static_map",
        "gather:prepare",
        "barrier",
        "rpc:commit_static_map",
        "gather:commit",
        "rpc:fingerprint_static_expert_weights",
        "gather:fingerprint",
    ]
    assert result["committed"]["logical_to_physical_sha256"] == "l2p"
    assert result["committed"]["replica_count_sha256"] == "replicas"
    assert result["committed"]["map_changed"] is True
    assert result["weight_fingerprint"]["logical_experts_fingerprinted"] == 8
    assert len(result["weight_fingerprint"]["logical_weight_sample_sha256"]) == 64


def test_external_map_install_gathers_prepare_failure_before_commit(
    tmp_path: Path,
) -> None:
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.arange(8, dtype=np.int64).reshape(2, 4))
    events: list[str] = []

    class FailingLlm:
        def collective_rpc(self, method, timeout=None, kwargs=None):
            del timeout, kwargs
            events.append(f"rpc:{method}")
            if method == "prepare_static_map":
                raise ValueError("bad local map")
            raise AssertionError("commit/fingerprint must not run after prepare failure")

    def gather(output: list[dict | None], local: dict) -> None:
        events.append("gather:prepare-envelope")
        output[:] = [
            {
                "rank": rank,
                "ok": rank != 3,
                "report": (
                    {
                        "rank": rank,
                        "map_path": str(map_path.resolve()),
                        "file_sha256": "unused",
                        "array_sha256": "array",
                        "shape": [2, 4],
                    }
                    if rank != 3
                    else None
                ),
                "error_type": "ValueError" if rank == 3 else None,
                "error": "bad local map" if rank == 3 else None,
            }
            for rank in range(4)
        ]

    with pytest.raises(RuntimeError, match=r"static-map prepare failed on ranks \[3\]"):
        install_static_map_two_phase_external(
            FailingLlm(),
            map_path,
            global_rank=3,
            world_size=4,
            all_gather_object=gather,
            barrier=lambda: events.append("barrier"),
        )

    assert events == ["rpc:prepare_static_map", "gather:prepare-envelope"]


def test_launch_contract_is_auditable_and_has_unique_rank0_artifacts(tmp_path: Path) -> None:
    contract = build_launch_contract(
        script=Path("moeving/vllm_ext/runners/decode_dbo_window.py"),
        output_directory=tmp_path,
        common_arguments=("--model", "/models/qwen", "--workload", "/data/w.jsonl"),
    )

    assert contract["world_size"] == 8
    assert contract["parallelism"] == {"dp": 2, "tp": 4, "ep": 8}
    assert [arm["name"] for arm in contract["arms"]] == ["dbo_off", "dbo_on"]
    assert [arm["enable_dbo"] for arm in contract["arms"]] == [False, True]
    assert contract["arms"][0]["rank0_output"] != contract["arms"][1]["rank0_output"]
    for arm in contract["arms"]:
        assert arm["command"][:7] == [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=8",
            "--module",
            "--",
            "moeving.vllm_ext.runners.decode_dbo_window",
        ]
        assert "--rank0-output" in arm["command"]
    assert contract["runtime_validation_required"] == [
        "8x A100 SXM GPUs and NVLink/NVSwitch topology",
        "vLLM 0.18.0 with DeepEP high-throughput backend importable",
        "all eight ranks complete engine construction and map installation",
        "TP-rank output and schedule consensus within both DP shards",
        "Nsight trace proves DBO communication/compute overlap",
    ]


def test_a100_topology_gate_requires_all_eight_pairs_to_use_nvlink() -> None:
    header = "        " + " ".join(f"GPU{rank}" for rank in range(8))
    rows = []
    for source in range(8):
        links = ["X" if source == target else "NV12" for target in range(8)]
        rows.append(f"GPU{source}   " + " ".join(links))
    topology = "\n".join([header, *rows, "Legend:"])

    evidence = validate_a100_sxm_topology(["NVIDIA A100-SXM4-40GB"] * 8, topology)

    assert evidence["gpu_count"] == 8
    assert evidence["off_diagonal_nvlink_edges"] == 56
    assert len(evidence["topology_sha256"]) == 64

    broken = topology.replace("GPU0   X NV12", "GPU0   X PHB", 1)
    with pytest.raises(RuntimeError, match="GPU0->GPU1 uses PHB"):
        validate_a100_sxm_topology(["NVIDIA A100-SXM4-40GB"] * 8, broken)
    with pytest.raises(RuntimeError, match="requires A100 SXM"):
        validate_a100_sxm_topology(["NVIDIA GeForce RTX 3090"] * 8, topology)
