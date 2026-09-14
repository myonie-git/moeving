"""A2A lowering contracts for the port-progressive fluid evaluator."""

from __future__ import annotations

import pytest

from moeving.evaluator.comm.port_fluid import PortResourceUse
from moeving.evaluator.comm.port_resource_graph import (
    ResourceGraphPortFluidA2ACompletion,
)


def test_port_progressive_a2a_preserves_rank_completion_contract() -> None:
    east = ("link", "east")
    path = (PortResourceUse(east, ("local", 0)),)
    model = ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=(((), path), (path, ())),
        capacity_bytes_per_ns={east: 1.0},
        active_startup_ns=3.0,
        receiver_gate_eta=0.0,
    )

    phase = model.complete((0.0, 10.0), ((0, 4), (0, 0)), 1)

    assert phase.tx_done_ns_r == pytest.approx((7.0, 10.0))
    assert phase.rx_done_ns_r == pytest.approx((0.0, 10.0))
    assert phase.done_ns_r == pytest.approx((7.0, 10.0))
    assert phase.details["port_fluid_policy"] == "port_progressive"
    assert phase.details["finite_credit_modeled"] is False


def test_port_equal_share_remains_an_explicit_ablation() -> None:
    east = ("link", "east")
    path = (PortResourceUse(east, ("local", 0)),)
    model = ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=(((), path), (path, ())),
        capacity_bytes_per_ns={east: 1.0},
        policy="port_equal_share",
    )

    phase = model.complete((0.0, 0.0), ((0, 2), (0, 0)), 1)

    assert phase.done_ns_r == pytest.approx((2.0, 2.0))
    assert phase.details["residual_capacity_redistribution"] is False



def test_grouped_fast_adapter_has_fixed_iteration_contract() -> None:
    east = ("link", "east")
    path = (PortResourceUse(east, ("local", 0)),)
    model = ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=(((), path), (path, ())),
        capacity_bytes_per_ns={east: 1.0},
        policy="port_equal_share",
        fixed_iterations=3,
    )

    phase = model.complete((0.0, 0.0), ((0, 2), (0, 0)), 1)

    assert phase.done_ns_r == pytest.approx((2.0, 2.0))
    assert phase.details["fixed_iterations"] == 3
    assert phase.details["event_queue"] is False
    assert phase.details["physical_input_vote_identity"] is True
