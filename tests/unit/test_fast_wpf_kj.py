"""Public solver contracts for sampled instantaneous-rate Fast-WPF-KJ."""

from __future__ import annotations

import pytest

from moeving.evaluator import (
    PortFluidFlow,
    PortResourceUse,
    ResourceGraphPortFluidA2ACompletion,
    solve_exact_port_fluid,
    solve_fast_grouped_wpf,
    solve_fast_wpf_kj,
)


def test_kj_averages_rates_not_contention() -> None:
    link = ("link",)
    flows = (
        PortFluidFlow("early", 0, 2, 100.0, 0.0, (PortResourceUse(link, (0,)),)),
        PortFluidFlow("late", 1, 2, 100.0, 5.0, (PortResourceUse(link, (1,)),)),
    )
    result = solve_fast_wpf_kj(flows, {link: 10.0}, iterations=1, samples=2)

    # Solo intervals [0,10), [5,15): each sees one solo and one shared sample.
    # Mean rate is (10 + 5)/2 = 7.5, NOT 10 / mean(1,2).
    assert result.effective_bandwidth_bytes_per_ns_by_id == pytest.approx(
        {"early": 7.5, "late": 7.5}
    )
    assert result.flow_done_ns_by_id == pytest.approx(
        {"early": 13.333333333333334, "late": 18.333333333333332}
    )
    legacy = solve_fast_grouped_wpf(flows, {link: 10.0}, iterations=1)
    assert legacy.flow_done_ns_by_id == pytest.approx({"early": 15.0, "late": 20.0})


@pytest.mark.parametrize("phase_name", ["dispatch", "combine"])
@pytest.mark.parametrize("eta, expected", [(0.0, (9.0, 10.0)), (1.0, (19.0, 19.0))])
def test_kj_phase_preserves_release_gate_and_rank_completion(phase_name, eta, expected) -> None:
    link = ("link",)
    path = (PortResourceUse(link, ("input",)),)
    model = ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=(((), path), (path, ())),
        capacity_bytes_per_ns={link: 1.0},
        active_startup_ns=3.0,
        path_latency_ns_sd=((0.0, 2.0), (2.0, 0.0)),
        receiver_gate_eta=eta,
        policy="port_equal_share",
        fixed_iterations=3,
        samples_per_flow=8,
    )
    result = model.complete((0.0, 10.0), ((0, 4), (0, 0)), 1, phase=phase_name, layer=7)

    assert result.done_ns_r == pytest.approx(expected)
    assert result.details["evaluation_path"] == "fixed_iteration_sampled_bottleneck_rate"
    assert result.details["samples_per_flow"] == 8
    assert result.details["event_queue"] is False
    assert result.details["effective_bandwidth_bytes_per_ns_by_id"] == {
        f"l7-{phase_name}-s0-d1": 1.0
    }
    assert model.name == "fast_wpf_kj_resource_graph_k3_j8_v1"


def test_path_minimum_is_taken_before_sample_average() -> None:
    left, right = ("left",), ("right",)
    flows = (
        PortFluidFlow("target", 0, 3, 100.0, 0.0, (
            PortResourceUse(left, (0,)), PortResourceUse(right, (0,)),
        )),
        PortFluidFlow("early", 1, 3, 50.0, 0.0, (PortResourceUse(left, (1,)),)),
        PortFluidFlow("late", 2, 3, 50.0, 5.0, (PortResourceUse(right, (2,)),)),
    )
    result = solve_fast_wpf_kj(flows, {left: 10.0, right: 10.0}, iterations=1, samples=2)

    # Samples at 2.5 and 7.5: offers (5,10), then (10,5). E[min] = 5,
    # whereas min(E[offers]) = 7.5 would underestimate the duration.
    assert result.effective_bandwidth_bytes_per_ns_by_id["target"] == pytest.approx(5.0)
    assert result.flow_done_ns_by_id["target"] == pytest.approx(20.0)
    assert result.bottleneck_sample_counts_by_flow_resource["target"] == {left: 1, right: 1}


def test_samples_respect_physical_input_votes() -> None:
    link = ("link",)
    flows = tuple(
        PortFluidFlow(name, src, 3, 1.0, 0.0, (PortResourceUse(link, (group,)),))
        for name, src, group in (("s1", 0, "south"), ("s2", 1, "south"), ("n", 2, "north"))
    )
    result = solve_fast_wpf_kj(flows, {link: 1.0}, iterations=1, samples=4)
    assert result.effective_bandwidth_bytes_per_ns_by_id == pytest.approx(
        {"s1": 0.25, "s2": 0.25, "n": 0.5}
    )


@pytest.mark.parametrize("competitor_release", [0.0, 5.0])
def test_sample_on_event_uses_half_open_active_intervals(competitor_release) -> None:
    link = ("link",)
    flows = (
        PortFluidFlow("target", 0, 2, 10.0, 0.0, (PortResourceUse(link, (0,)),)),
        PortFluidFlow("other", 1, 2, 5.0, competitor_release, (PortResourceUse(link, (1,)),)),
    )
    result = solve_fast_wpf_kj(flows, {link: 1.0}, iterations=1, samples=1)
    # The sample is t=5: a competitor ending then is gone; one starting then is present.
    expected_rate = 1.0 if competitor_release == 0.0 else 0.5
    assert result.effective_bandwidth_bytes_per_ns_by_id["target"] == expected_rate


def test_equal_releases_and_payloads_match_exact_fluid() -> None:
    link = ("link",)
    # One shared group recovers ordinary logical-flow equal sharing.
    flows = tuple(
        PortFluidFlow(f"f{src}", src, 4, 10.0, 3.0, (PortResourceUse(link, ("all",)),))
        for src in range(4)
    )
    exact = solve_exact_port_fluid(flows, {link: 2.0}, policy="port_equal_share")
    result = solve_fast_wpf_kj(flows, {link: 2.0}, iterations=3, samples=8)
    assert result.flow_done_ns_by_id == pytest.approx({f"f{src}": 23.0 for src in range(4)})
    assert result.flow_done_ns_by_id == pytest.approx(exact.flow_done_ns_by_id)
    assert result.fixed_iterations == 3
    assert result.event_count == 0


def test_jacobi_round_is_submission_order_and_label_invariant() -> None:
    link = ("link",)
    original = (
        PortFluidFlow("a", 0, 2, 100.0, 0.0, (PortResourceUse(link, (0,)),)),
        PortFluidFlow("b", 1, 2, 100.0, 5.0, (PortResourceUse(link, (1,)),)),
    )
    renamed = (
        PortFluidFlow("z", 1, 2, 100.0, 5.0, (PortResourceUse(link, (1,)),)),
        PortFluidFlow("y", 0, 2, 100.0, 0.0, (PortResourceUse(link, (0,)),)),
    )
    first = solve_fast_wpf_kj(original, {link: 10.0}, iterations=3, samples=8)
    second = solve_fast_wpf_kj(renamed, {link: 10.0}, iterations=3, samples=8)
    assert first.flow_done_ns_by_id["a"] == second.flow_done_ns_by_id["y"]
    assert first.flow_done_ns_by_id["b"] == second.flow_done_ns_by_id["z"]


def test_no_remote_flow_has_no_startup_or_collective_cost() -> None:
    link = ("link",)
    path = (PortResourceUse(link, ("all",)),)
    empty = solve_fast_wpf_kj((), {}, iterations=3, samples=8)
    assert empty.flow_done_ns_by_id == {}
    assert empty.effective_bandwidth_bytes_per_ns_by_id == {}
    model = ResourceGraphPortFluidA2ACompletion(
        (((), path), (path, ())), {link: 2.0}, active_startup_ns=100.0,
        policy="port_equal_share", fixed_iterations=3, samples_per_flow=8,
    )
    # Diagonal work is local, not a communication flow.
    assert model.complete((2.0, 20.0), ((10, 0), (0, 10)), 2).done_ns_r == (2.0, 20.0)


@pytest.mark.parametrize("kwargs", [
    {"iterations": 0}, {"iterations": 1.5}, {"iterations": True},
    {"samples": 0}, {"samples": -1}, {"samples": 2.5},
])
def test_invalid_fixed_budgets_fail_at_public_boundary(kwargs) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        solve_fast_wpf_kj((), {}, **kwargs)


def test_phase_cannot_silently_enable_kj_for_progressive_sharing() -> None:
    link = ("link",)
    path = (PortResourceUse(link, ("all",)),)
    with pytest.raises(ValueError, match="port_equal_share"):
        ResourceGraphPortFluidA2ACompletion(
            (((), path), (path, ())), {link: 1.0},
            policy="port_progressive", fixed_iterations=3, samples_per_flow=8,
        )
