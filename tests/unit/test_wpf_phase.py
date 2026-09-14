"""Contracts for Exact-WPF and the fixed-iteration Fast-WPF screen."""

from __future__ import annotations

import pytest

from moeving.evaluator.comm.wpf import (
    ExactWholePathEqualShareA2ACompletion,
    FastWholePathEqualShareA2ACompletion,
    WholePathFlow,
    solve_exact_wpf,
    solve_fast_wpf,
)
from moeving.evaluator.mesh import Mesh2D, TopologyConfig


def _mesh(rows: int, cols: int, *, bw: float = 1.0) -> Mesh2D:
    return Mesh2D(
        TopologyConfig(
            rows=rows,
            cols=cols,
            die_rows=rows,
            die_cols=cols,
            intra_die_bw_gbps=bw,
            inter_die_bw_gbps=bw,
            router_latency_cycles=0,
            ns_per_cycle=1.0,
            serialization_ns_per_byte=0.0,
            flit_bytes=1,
            routing="xy",
        )
    )


def test_exact_wpf_reallocates_share_after_short_flows_finish() -> None:
    resource = ("link", "shared")
    flows = (
        WholePathFlow("f0", 0, 3, 3_000.0, 0.0, (resource,)),
        WholePathFlow("f1", 1, 3, 6_000.0, 0.0, (resource,)),
        WholePathFlow("f2", 2, 3, 9_000.0, 0.0, (resource,)),
    )

    result = solve_exact_wpf(flows, {resource: 300.0})

    assert result.flow_done_ns_by_id == pytest.approx(
        {"f0": 30.0, "f1": 50.0, "f2": 60.0}
    )
    assert result.event_count == 4


def test_fast_wpf_matches_the_three_flow_equal_share_example_in_one_round() -> None:
    resource = ("link", "shared")
    flows = (
        WholePathFlow("f0", 0, 3, 3_000.0, 0.0, (resource,)),
        WholePathFlow("f1", 1, 3, 6_000.0, 0.0, (resource,)),
        WholePathFlow("f2", 2, 3, 9_000.0, 0.0, (resource,)),
    )

    result = solve_fast_wpf(flows, {resource: 300.0}, iterations=1)

    assert result.flow_done_ns_by_id == pytest.approx(
        {"f0": 30.0, "f1": 50.0, "f2": 60.0}
    )
    assert result.fixed_iterations == 1


@pytest.mark.parametrize(
    ("model_type", "expected_name"),
    (
        (ExactWholePathEqualShareA2ACompletion, "exact_wpf_a2a_v1"),
        (FastWholePathEqualShareA2ACompletion, "fast_wpf_a2a_k3_v1"),
    ),
)
def test_single_flow_includes_startup_and_path_latency(model_type, expected_name: str) -> None:
    mesh = _mesh(1, 2, bw=2.0)
    kwargs = {"fixed_iterations": 3} if model_type is FastWholePathEqualShareA2ACompletion else {}
    model = model_type(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
        active_startup_ns=5.0,
        path_latency_ns_per_hop=3.0,
        **kwargs,
    )

    result = model.complete((7.0, 0.0), ((0, 20), (0, 0)), 1, phase="dispatch")

    assert result.done_ns_r == pytest.approx((25.0, 25.0))
    assert result.details["model"] == expected_name
    assert result.details["message_regime_switch"] is False


def test_edge_disjoint_paths_are_not_serialized() -> None:
    mesh = _mesh(2, 2, bw=1.0)
    rows = (
        (0, 10, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 10),
        (0, 0, 0, 0),
    )
    release = (0.0,) * 4

    exact = ExactWholePathEqualShareA2ACompletion(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
    ).complete(release, rows, 1)
    fast = FastWholePathEqualShareA2ACompletion(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
        fixed_iterations=2,
    ).complete(release, rows, 1)

    assert max(exact.done_ns_r) == pytest.approx(10.0)
    assert fast.done_ns_r == pytest.approx(exact.done_ns_r)


def test_receiver_gate_eta_smoothly_changes_combine_flow_release() -> None:
    mesh = _mesh(1, 2, bw=1.0)
    rows = ((0, 10), (0, 0))
    ready = (1.0, 10.0)

    source_ready = ExactWholePathEqualShareA2ACompletion(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
        receiver_gate_eta=0.0,
    ).complete(ready, rows, 1, phase="combine")
    halfway = ExactWholePathEqualShareA2ACompletion(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
        receiver_gate_eta=0.5,
    ).complete(ready, rows, 1, phase="combine")
    both_ready = ExactWholePathEqualShareA2ACompletion(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
        receiver_gate_eta=1.0,
    ).complete(ready, rows, 1, phase="combine")

    assert source_ready.details["flow_release_ns_by_id"]["l0-combine-s0-d1"] == pytest.approx(1.0)
    assert halfway.details["flow_release_ns_by_id"]["l0-combine-s0-d1"] == pytest.approx(5.5)
    assert both_ready.details["flow_release_ns_by_id"]["l0-combine-s0-d1"] == pytest.approx(10.0)
    assert max(source_ready.done_ns_r) == pytest.approx(11.0)
    assert max(halfway.done_ns_r) == pytest.approx(15.5)
    assert max(both_ready.done_ns_r) == pytest.approx(20.0)


def test_fast_wpf_uses_exactly_the_configured_iteration_count() -> None:
    mesh = _mesh(1, 3, bw=1.0)
    rows = (
        (0, 0, 20),
        (0, 0, 7),
        (0, 0, 0),
    )
    model = FastWholePathEqualShareA2ACompletion(
        mesh=mesh,
        endpoint_tiles_r=tuple(mesh.tiles()),
        fixed_iterations=4,
    )

    result = model.complete((0.0, 4.0, 0.0), rows, 1)

    assert result.details["fixed_iterations"] == 4
    assert len(result.details["iteration_max_relative_change"]) == 4
    assert result.details["evaluation_path"] == "fixed_iteration_interval_overlap"


def test_invalid_fast_wpf_iteration_count_is_rejected() -> None:
    mesh = _mesh(1, 2)

    with pytest.raises(ValueError, match="fixed_iterations"):
        FastWholePathEqualShareA2ACompletion(
            mesh=mesh,
            endpoint_tiles_r=tuple(mesh.tiles()),
            fixed_iterations=0,
        )
