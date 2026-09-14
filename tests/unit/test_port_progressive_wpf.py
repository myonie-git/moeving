"""Mechanism goldens for physical-input progressive fluid service."""

from __future__ import annotations

import pytest

from moeving.evaluator.comm.port_fluid import (
    PortFluidFlow,
    PortResourceUse,
    solve_exact_port_fluid,
    solve_fast_grouped_wpf,
)
from moeving.evaluator.comm.wpf import WholePathFlow, solve_exact_wpf


def _use(resource, group):
    return PortResourceUse(resource=resource, share_group=group)


def test_physical_input_gets_one_vote_before_flows_share_it() -> None:
    east = ("link", "east")
    flows = (
        PortFluidFlow("s1", 0, 3, 1.0, 0.0, (_use(east, ("south",)),)),
        PortFluidFlow("s2", 1, 3, 1.0, 0.0, (_use(east, ("south",)),)),
        PortFluidFlow("n1", 2, 3, 1.0, 0.0, (_use(east, ("north",)),)),
    )

    solution = solve_exact_port_fluid(flows, {east: 1.0})

    assert solution.flow_done_ns_by_id == pytest.approx({"n1": 2.0, "s1": 3.0, "s2": 3.0})


def test_port_identity_alone_keeps_parking_lot_underutilization() -> None:
    e1 = ("link", "e1")
    e2 = ("link", "e2")
    flows = (
        PortFluidFlow(
            "f",
            0,
            2,
            5.0,
            0.0,
            (_use(e1, ("west",)), _use(e2, ("west",))),
        ),
        PortFluidFlow("g", 1, 2, 12.5, 0.0, (_use(e2, ("local",)),)),
    )

    solution = solve_exact_port_fluid(
        flows,
        {e1: 0.25, e2: 1.0},
        policy="port_equal_share",
    )

    assert max(solution.flow_done_ns_by_id.values()) == pytest.approx(22.5)


def test_progressive_fill_reuses_parking_lot_residual_capacity() -> None:
    e1 = ("link", "e1")
    e2 = ("link", "e2")
    flows = (
        PortFluidFlow(
            "f",
            0,
            2,
            5.0,
            0.0,
            (_use(e1, ("west",)), _use(e2, ("west",))),
        ),
        PortFluidFlow("g", 1, 2, 12.5, 0.0, (_use(e2, ("local",)),)),
    )

    solution = solve_exact_port_fluid(flows, {e1: 0.25, e2: 1.0})

    assert solution.flow_done_ns_by_id["g"] == pytest.approx(12.5 / 0.75)
    assert solution.flow_done_ns_by_id["f"] == pytest.approx(20.0)
    assert max(solution.flow_done_ns_by_id.values()) == pytest.approx(20.0)


def test_progressive_fill_keeps_residual_inside_the_physical_input_vote() -> None:
    output = ("link", "output")
    cap = ("link", "s1-cap")
    flows = (
        PortFluidFlow(
            "s1",
            0,
            3,
            10.0,
            0.0,
            (_use(cap, ("cap",)), _use(output, ("south",))),
        ),
        PortFluidFlow("s2", 1, 3, 40.0, 0.0, (_use(output, ("south",)),)),
        PortFluidFlow("n1", 2, 3, 50.0, 0.0, (_use(output, ("north",)),)),
    )

    solution = solve_exact_port_fluid(flows, {cap: 0.1, output: 1.0})

    # The output first gives South and North 0.5 each.  South then gives its
    # unused s1 share to s2; it must not leak across to North.
    assert solution.flow_done_ns_by_id == pytest.approx({"s1": 100.0, "s2": 100.0, "n1": 100.0})


def test_progressive_fill_converges_when_path_groupings_form_a_two_cycle() -> None:
    r0 = ("link", "r0")
    r1 = ("link", "r1")
    flows = (
        PortFluidFlow(
            "f0",
            0,
            3,
            7.0,
            0.0,
            (_use(r0, ("all",)), _use(r1, ("pair",))),
        ),
        PortFluidFlow(
            "f1",
            1,
            3,
            7.0,
            0.0,
            (_use(r0, ("all",)), _use(r1, ("pair",))),
        ),
        PortFluidFlow(
            "f2",
            2,
            3,
            10.0,
            0.0,
            (_use(r0, ("all",)), _use(r1, ("solo",))),
        ),
    )

    solution = solve_exact_port_fluid(flows, {r0: 1.0, r1: 1.0})

    # The undamped Jacobi offers alternate between (1/3,1/3,1/3) and
    # (1/4,1/4,1/2).  Their fixed point is (7/24,7/24,10/24).
    assert solution.flow_done_ns_by_id == pytest.approx({"f0": 24.0, "f1": 24.0, "f2": 24.0})


def test_legacy_wpf_remains_available_and_flow_count_weighted() -> None:
    east = ("link", "east")
    legacy = solve_exact_wpf(
        (
            WholePathFlow("s1", 0, 3, 1.0, 0.0, (east,)),
            WholePathFlow("s2", 1, 3, 1.0, 0.0, (east,)),
            WholePathFlow("n1", 2, 3, 1.0, 0.0, (east,)),
        ),
        {east: 1.0},
    )

    assert legacy.flow_done_ns_by_id == pytest.approx({"n1": 3.0, "s1": 3.0, "s2": 3.0})


def test_port_progressive_is_submission_order_and_label_invariant() -> None:
    e1 = ("link", "e1")
    e2 = ("link", "e2")
    capacity = {e1: 0.25, e2: 1.0}

    def run(prefix: str, reverse: bool):
        flows = [
            PortFluidFlow(
                f"{prefix}-long",
                0,
                2,
                5.0,
                0.0,
                (_use(e1, ("west",)), _use(e2, ("west",))),
            ),
            PortFluidFlow(
                f"{prefix}-direct",
                1,
                2,
                12.5,
                0.0,
                (_use(e2, ("local",)),),
            ),
        ]
        if reverse:
            flows.reverse()
        solution = solve_exact_port_fluid(flows, capacity)
        return sorted(solution.flow_done_ns_by_id.values())

    assert run("alpha", False) == pytest.approx(run("zeta", True))


def test_grouped_fast_k1_uses_physical_input_then_flow_sharing() -> None:
    east = ("link", "east")
    flows = (
        PortFluidFlow("s1", 0, 3, 1.0, 0.0, (_use(east, ("south",)),)),
        PortFluidFlow("s2", 1, 3, 1.0, 0.0, (_use(east, ("south",)),)),
        PortFluidFlow("n1", 2, 3, 1.0, 0.0, (_use(east, ("north",)),)),
    )

    solution = solve_fast_grouped_wpf(flows, {east: 1.0}, iterations=1)

    # Two active physical inputs split the output 1/2 each.  The two South
    # flows then split South's vote, so their contention is 2*2=4; North sees
    # 2*1=2.  This is the defining Grouped Fast-WPF update.
    assert solution.flow_done_ns_by_id == pytest.approx(
        {"n1": 2.0, "s1": 4.0, "s2": 4.0}
    )
    assert solution.fixed_iterations == 1
    assert solution.event_count == 0


def test_grouped_fast_k3_is_submission_order_and_label_invariant() -> None:
    e1 = ("link", "e1")
    e2 = ("link", "e2")
    capacity = {e1: 0.25, e2: 1.0}

    def run(prefix: str, reverse: bool):
        flows = [
            PortFluidFlow(
                f"{prefix}-long",
                0,
                2,
                5.0,
                0.0,
                (_use(e1, ("west",)), _use(e2, ("west",))),
            ),
            PortFluidFlow(
                f"{prefix}-direct",
                1,
                2,
                12.5,
                0.0,
                (_use(e2, ("local",)),),
            ),
        ]
        if reverse:
            flows.reverse()
        solution = solve_fast_grouped_wpf(flows, capacity, iterations=3)
        return sorted(solution.flow_done_ns_by_id.values())

    assert run("alpha", False) == pytest.approx(run("zeta", True))
