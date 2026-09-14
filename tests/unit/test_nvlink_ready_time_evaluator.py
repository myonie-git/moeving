from __future__ import annotations

from dataclasses import replace
from math import inf, nan

import pytest

from moeving.evaluator import (
    EndpointRates,
    LinearRowLocalStageCost,
    MappedStepWork,
    MoEModelSpec,
    NvlinkEndpointPhaseModel,
    ReadyTimeNvlinkCostModel,
)
from tests.unit.toy_cores import LinearAssignmentCoreCost


def _phase(*, tx: float = 1.0, rx: float = 1.0, source_sharing: bool = True):
    return NvlinkEndpointPhaseModel(
        rates_by_regime={"default": EndpointRates(tx, rx)},
        source_sharing=source_sharing,
    )


def _model(*, layers: int = 1, experts: int = 1, top_k: int = 1) -> MoEModelSpec:
    return MoEModelSpec.swiglu(
        name="toy",
        num_layers=layers,
        num_experts=experts,
        top_k=top_k,
        hidden_size=1,
        intermediate_size=1,
        activation_dtype_bytes=1,
        output_dtype_bytes=1,
    )


def _work(
    assignments,
    dispatch,
    combine,
    *,
    mapping_id: str = "m",
) -> MappedStepWork:
    return MappedStepWork(
        mapping_id=mapping_id,
        workload_fingerprint="toy-step",
        assignments_lre=assignments,
        dispatch_rows_lsd=dispatch,
        combine_rows_lsd=combine,
    )


def test_phi_is_time_translation_equivariant() -> None:
    phase = _phase(tx=2.0, rx=3.0)
    rows = ((0, 7, 0), (2, 0, 5), (3, 0, 0))
    original = phase.complete((1.0, 4.0, 9.0), rows, 2)
    shifted = phase.complete((12.0, 15.0, 20.0), rows, 2)
    assert shifted.done_ns_r == pytest.approx(
        tuple(value + 11 for value in original.done_ns_r)
    )
    assert shifted.tx_done_ns_r == pytest.approx(
        tuple(value + 11 for value in original.tx_done_ns_r)
    )
    assert shifted.source_share_done_ns_r == pytest.approx(
        tuple(value + 11 for value in original.source_share_done_ns_r)
    )
    assert shifted.rx_done_ns_r == pytest.approx(
        tuple(value + 11 for value in original.rx_done_ns_r)
    )


@pytest.mark.parametrize("zero_startup", [0.0, 7.0])
def test_phi_zero_remote_uses_zero_contract(zero_startup: float) -> None:
    phase = NvlinkEndpointPhaseModel(
        rates_by_regime={
            "default": EndpointRates(
                1.0,
                1.0,
                active_startup_ns=100.0,
                zero_startup_ns=zero_startup,
            )
        }
    )
    result = phase.complete((2.0, 5.0), ((3, 0), (0, 4)), 8)
    assert result.regime == "zero"
    assert result.done_ns_r == pytest.approx((2.0 + zero_startup, 5.0 + zero_startup))


def test_phi_is_rank_permutation_equivariant_on_symmetric_profile() -> None:
    phase = _phase(tx=2.0, rx=3.0)
    release = (2.0, 5.0, 11.0)
    rows = ((0, 3, 7), (2, 0, 0), (5, 1, 0))
    permutation = (2, 0, 1)
    permuted_release = tuple(release[index] for index in permutation)
    permuted_rows = tuple(
        tuple(rows[src][dst] for dst in permutation) for src in permutation
    )
    original = phase.complete(release, rows, 2).done_ns_r
    permuted = phase.complete(permuted_release, permuted_rows, 2).done_ns_r
    assert permuted == pytest.approx(tuple(original[index] for index in permutation))


def test_source_sharing_conservatively_couples_same_source_edges() -> None:
    phase = _phase(tx=10.0, rx=1e12, source_sharing=True)
    result = phase.complete((0.0, 0.0, 0.0), ((0, 10, 90), (0, 0, 0), (0, 0, 0)), 1)
    assert result.source_share_done_ns_r[1] == pytest.approx(10.0)
    assert result.source_share_done_ns_r[2] == pytest.approx(10.0)
    assert result.done_ns_r[1] == pytest.approx(10.0)


def test_rx_suffix_exposes_only_late_source_tail() -> None:
    phase = _phase(tx=1e12, rx=1.0, source_sharing=False)
    rows = (
        (0, 0, 0, 80),
        (0, 0, 0, 10),
        (0, 0, 0, 10),
        (0, 0, 0, 0),
    )
    result = phase.complete((0.0, 20.0, 100.0, 0.0), rows, 1)
    assert result.rx_done_ns_r[3] == pytest.approx(110.0)
    assert result.done_ns_r[3] == pytest.approx(110.0)


def test_async_and_settled_propagate_two_layers_differently() -> None:
    model = _model(layers=2)
    work = _work(
        assignments=(((10,), (0,)), ((0,), (10,))),
        dispatch=(((0, 0), (0, 0)), ((0, 0), (0, 0))),
        combine=(((0, 0), (0, 0)), ((0, 0), (0, 0))),
    )
    core = LinearAssignmentCoreCost({"toy": 1.0})
    common = dict(
        platform_id="toy",
        profile_id="toy",
        core=core,
        dispatch=_phase(),
        combine=_phase(),
        phase_release_contract="rank_ready",
    )
    asynchronous = ReadyTimeNvlinkCostModel(
        **common, schedule_contract="async"
    ).estimate(model, work)
    settled = ReadyTimeNvlinkCostModel(**common, schedule_contract="settled").estimate(
        model, work
    )
    assert asynchronous.cost_ns == pytest.approx(10.0)
    assert settled.cost_ns == pytest.approx(20.0)
    assert asynchronous.adapter_details["timeline"]["ready_out_ns_lr"][
        -1
    ] == pytest.approx((10.0, 10.0))
    assert settled.adapter_details["timeline"]["ready_out_ns_lr"][-1] == pytest.approx(
        (20.0, 20.0)
    )


@pytest.mark.parametrize("schedule", ["async", "settled"])
@pytest.mark.parametrize("phase_release", ["rank_ready", "aligned"])
def test_zero_initial_ready_preserves_the_existing_estimate_exactly(
    schedule: str,
    phase_release: str,
) -> None:
    model = _model(layers=2)
    work = _work(
        assignments=(((3,), (1,)), ((2,), (4,))),
        dispatch=(((0, 2), (1, 0)), ((0, 1), (3, 0))),
        combine=(((0, 1), (2, 0)), ((0, 3), (1, 0))),
    )
    estimator = ReadyTimeNvlinkCostModel(
        platform_id="toy",
        profile_id="initial-ready-equivalence",
        core=LinearAssignmentCoreCost({"toy": 2.0}),
        dispatch=NvlinkEndpointPhaseModel(
            rates_by_regime={
                "default": EndpointRates(2.0, 3.0, active_startup_ns=5.0)
            }
        ),
        combine=_phase(tx=4.0, rx=5.0),
        local=LinearRowLocalStageCost(
            pack_ns_per_row=0.5,
            prep_ns_per_assignment=0.25,
            local_combine_ns_per_row=0.75,
        ),
        phase_release_contract=phase_release,
        schedule_contract=schedule,
    )

    assert estimator.estimate(model, work) == estimator.estimate_from_ready(
        model,
        work,
        (0.0, 0.0),
    )


def test_multilayer_async_equals_sequential_single_layer_transitions() -> None:
    model = _model(layers=2)
    work = _work(
        assignments=(((5,), (0,)), ((0,), (7,))),
        dispatch=(((0, 2), (0, 0)), ((0, 0), (3, 0))),
        combine=(((0, 0), (2, 0)), ((0, 3), (0, 0))),
    )
    estimator = ReadyTimeNvlinkCostModel(
        platform_id="toy",
        profile_id="sequential-transition",
        core=LinearAssignmentCoreCost({"toy": 1.0}),
        dispatch=_phase(tx=2.0, rx=2.0),
        combine=_phase(tx=2.0, rx=2.0),
        phase_release_contract="rank_ready",
        schedule_contract="async",
    )
    full = estimator.estimate_from_ready(model, work, (3.0, 1.0))
    ready = (3.0, 1.0)
    transitions = []
    for layer in range(2):
        layer_model = replace(model, num_layers=1)
        layer_work = _work(
            assignments=(work.assignments_lre[layer],),
            dispatch=(work.dispatch_rows_lsd[layer],),
            combine=(work.combine_rows_lsd[layer],),
            mapping_id=f"layer-{layer}",
        )
        transition = estimator.transition_layer(layer_model, layer_work, ready)
        transitions.append(transition)
        ready = transition.ready_out_ns_r

    timeline = full.adapter_details["timeline"]
    assert ready == pytest.approx(timeline["ready_out_ns_lr"][-1])
    assert tuple(row.ready_in_ns_r for row in transitions) == timeline[
        "ready_in_ns_lr"
    ]
    assert tuple(row.ready_out_ns_r for row in transitions) == timeline[
        "ready_out_ns_lr"
    ]


def test_initial_ready_validation_rejects_bad_vectors() -> None:
    model = _model()
    work = _work(
        assignments=(((0,), (0,)),),
        dispatch=(((0, 0), (0, 0)),),
        combine=(((0, 0), (0, 0)),),
    )
    estimator = ReadyTimeNvlinkCostModel(
        platform_id="toy",
        profile_id="bad-ready",
        core=LinearAssignmentCoreCost({"toy": 0.0}),
        dispatch=_phase(),
        combine=_phase(),
    )

    with pytest.raises(ValueError, match="one value per endpoint"):
        estimator.estimate_from_ready(model, work, (0.0,))
    for invalid in (nan, inf, -inf):
        with pytest.raises(ValueError, match="finite"):
            estimator.estimate_from_ready(model, work, (0.0, invalid))


def test_dispatch_and_combine_use_independent_matrices() -> None:
    model = _model()
    work = _work(
        assignments=(((0,), (0,)),),
        dispatch=(((0, 10), (0, 0)),),
        combine=(((0, 0), (20, 0)),),
    )
    result = ReadyTimeNvlinkCostModel(
        platform_id="toy",
        profile_id="toy",
        core=LinearAssignmentCoreCost({"toy": 0.0}),
        dispatch=_phase(tx=10.0, rx=10.0),
        combine=_phase(tx=1.0, rx=1.0),
    ).estimate(model, work)
    timeline = result.adapter_details["timeline"]
    assert timeline["dispatch_done_ns_lr"][0] == pytest.approx((1.0, 1.0))
    assert timeline["combine_done_ns_lr"][0] == pytest.approx((21.0, 21.0))


def test_diagonal_rows_are_local_work_not_free_work() -> None:
    model = _model()
    local = LinearRowLocalStageCost(
        pack_ns_per_row=1.0,
        prep_ns_per_row=2.0,
        local_combine_ns_per_row=3.0,
    )
    estimator = ReadyTimeNvlinkCostModel(
        platform_id="toy",
        profile_id="toy",
        core=LinearAssignmentCoreCost({"toy": 0.0}),
        dispatch=_phase(),
        combine=_phase(),
        local=local,
    )
    one = _work(
        assignments=(((0,),),),
        dispatch=(((1,),),),
        combine=(((1,),),),
        mapping_id="one",
    )
    three = _work(
        assignments=(((0,),),),
        dispatch=(((3,),),),
        combine=(((3,),),),
        mapping_id="three",
    )
    assert estimator.estimate(model, one).cost_ns == pytest.approx(6.0)
    assert estimator.estimate(model, three).cost_ns == pytest.approx(18.0)
