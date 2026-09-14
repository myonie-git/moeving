from __future__ import annotations

import pytest

from moeving.evaluator import (
    V3_FROZEN_CONTRACT_ID,
    V3_FUSED018_WAVE_SCORER_ID,
    V3_LUT_SCORER_ID,
    V3_V11_SCORER_ID,
    EndpointRates,
    LinearRowLocalStageCost,
    MappedStepWork,
    MoEModelSpec,
    NvlinkEndpointPhaseModel,
    ReadyTimeNvlinkCostModel,
    ScalarA2APhaseModel,
    build_frozen_v3_scorers,
)
from moeving.evaluator.cost import CoreEstimate
from moeving.evaluator.model import ExpertProgram
from tests.unit.toy_cores import LinearAssignmentCoreCost


def _template(*, phase_release: str = "rank_ready", schedule: str = "settled"):
    endpoint = NvlinkEndpointPhaseModel(
        rates_by_regime={"multi": EndpointRates(8.0, 8.0)}
    )
    return ReadyTimeNvlinkCostModel(
        platform_id="toy-platform",
        profile_id="toy-v3",
        core=LinearAssignmentCoreCost({"toy-model": 1.0}),
        dispatch=endpoint,
        combine=endpoint,
        local=LinearRowLocalStageCost(),
        phase_release_contract=phase_release,
        schedule_contract=schedule,
    )


def test_frozen_v3_scorers_share_one_outer_and_bind_two_core_roles() -> None:
    template = _template()
    lut_core = LinearAssignmentCoreCost({"toy-model": 2.0})
    v11_core = LinearAssignmentCoreCost({"toy-model": 3.0})

    scorers = build_frozen_v3_scorers(
        template,
        lut_core=lut_core,
        v11_core=v11_core,
    )

    assert tuple(scorers) == (V3_LUT_SCORER_ID, V3_V11_SCORER_ID)
    assert scorers[V3_LUT_SCORER_ID].contract_id == V3_FROZEN_CONTRACT_ID
    assert scorers[V3_V11_SCORER_ID].contract_id == V3_FROZEN_CONTRACT_ID
    assert scorers[V3_LUT_SCORER_ID].purpose == "performance_evaluation"
    assert scorers[V3_V11_SCORER_ID].purpose == "performance_analysis"

    lut = scorers[V3_LUT_SCORER_ID].estimator
    v11 = scorers[V3_V11_SCORER_ID].estimator
    assert lut.core is lut_core
    assert v11.core is v11_core
    assert lut.dispatch is v11.dispatch is template.dispatch
    assert lut.combine is v11.combine is template.combine
    assert lut.local is v11.local is template.local
    assert lut.phase_release_contract == v11.phase_release_contract == "rank_ready"
    assert lut.schedule_contract == v11.schedule_contract == "settled"
    assert lut.profile_id.endswith(":V3-v0:LUT")
    assert v11.profile_id.endswith(":V3-v0:V11")


def test_frozen_v3_can_bind_fused018_without_changing_the_outer_contract() -> None:
    template = _template()
    lut_core = LinearAssignmentCoreCost({"toy-model": 2.0})
    v11_core = LinearAssignmentCoreCost({"toy-model": 3.0})
    wave_core = LinearAssignmentCoreCost({"toy-model": 4.0})

    scorers = build_frozen_v3_scorers(
        template,
        lut_core=lut_core,
        v11_core=v11_core,
        fused018_wave_core=wave_core,
    )

    assert tuple(scorers) == (
        V3_LUT_SCORER_ID,
        V3_V11_SCORER_ID,
        V3_FUSED018_WAVE_SCORER_ID,
    )
    for scorer in scorers.values():
        estimator = scorer.estimator
        assert estimator.dispatch is template.dispatch
        assert estimator.combine is template.combine
        assert estimator.local is template.local
        assert estimator.phase_release_contract == "rank_ready"
        assert estimator.schedule_contract == "settled"
    assert scorers[V3_FUSED018_WAVE_SCORER_ID].estimator.core is wave_core


def test_score_is_scalar_while_estimate_keeps_the_v3_timeline() -> None:
    model = MoEModelSpec.swiglu(
        name="toy-model",
        num_layers=1,
        num_experts=1,
        top_k=1,
        hidden_size=1,
        intermediate_size=1,
        activation_dtype_bytes=1,
        output_dtype_bytes=1,
    )
    work = MappedStepWork(
        mapping_id="candidate",
        workload_fingerprint="step-0",
        assignments_lre=(((4,), (1,)),),
        dispatch_rows_lsd=(((0, 0), (0, 0)),),
        combine_rows_lsd=(((0, 0), (0, 0)),),
    )
    scorers = build_frozen_v3_scorers(
        _template(),
        lut_core=LinearAssignmentCoreCost({"toy-model": 2.0}),
        v11_core=LinearAssignmentCoreCost({"toy-model": 3.0}),
    )

    lut_score = scorers[V3_LUT_SCORER_ID].score(model, work)
    v11_estimate = scorers[V3_V11_SCORER_ID].estimate(model, work)

    assert lut_score == 8.0
    assert v11_estimate.cost_ns == 12.0
    assert v11_estimate.adapter_details["timeline"]["schedule_contract"] == "settled"
    assert len(v11_estimate.adapter_details["timeline"]["ready_out_ns_lr"]) == 1

    def lower(step: str, mapping: str) -> MappedStepWork:
        assert (step, mapping) == ("step-0", "candidate")
        return work

    search_scorer = scorers[V3_LUT_SCORER_ID].bind(model, lower)
    assert search_scorer("step-0", "candidate") == 8.0
    assert search_scorer.score("step-0", "candidate") == 8.0


def test_frozen_v3_rejects_a_different_outer_contract() -> None:
    core = LinearAssignmentCoreCost({"toy-model": 1.0})

    with pytest.raises(ValueError, match="rank_ready"):
        build_frozen_v3_scorers(_template(phase_release="aligned"), lut_core=core, v11_core=core)
    with pytest.raises(ValueError, match="settled"):
        build_frozen_v3_scorers(_template(schedule="async"), lut_core=core, v11_core=core)

    scalar_template = ReadyTimeNvlinkCostModel(
        platform_id="toy-platform",
        profile_id="toy-v3",
        core=core,
        dispatch=ScalarA2APhaseModel(aggregate_bytes_per_ns=1.0),
        combine=ScalarA2APhaseModel(aggregate_bytes_per_ns=1.0),
        phase_release_contract="rank_ready",
        schedule_contract="settled",
    )
    with pytest.raises(ValueError, match="endpoint-suffix"):
        build_frozen_v3_scorers(scalar_template, lut_core=core, v11_core=core)


def test_bound_layer_scorer_preserves_the_original_heterogeneous_layer_program() -> None:
    class ProgramAwareCore:
        name = "program-aware-test-core"

        def estimate(self, model, work):
            rows = []
            for layer, assignments_re in enumerate(work.assignments_lre):
                operator = model.program_for_layer(layer).operators[0]
                factor = float(operator.out_features)
                rows.append(
                    tuple(factor * sum(expert_rows) for expert_rows in assignments_re)
                )
            return CoreEstimate(core_ns_lr=tuple(rows))

    model = MoEModelSpec(
        name="heterogeneous-toy",
        num_layers=2,
        num_experts=2,
        top_k=1,
        hidden_size=1,
        expert_programs=(
            ExpertProgram.swiglu(1, 1),
            ExpertProgram.swiglu(1, 3),
        ),
        activation_dtype_bytes=1,
        output_dtype_bytes=1,
    )
    full_work = MappedStepWork(
        mapping_id="candidate",
        workload_fingerprint="step-heterogeneous",
        assignments_lre=(
            ((1, 0), (0, 1)),
            ((2, 0), (0, 1)),
        ),
        dispatch_rows_lsd=(
            ((1, 0), (0, 1)),
            ((1, 0), (0, 1)),
        ),
        combine_rows_lsd=(
            ((1, 0), (0, 1)),
            ((1, 0), (0, 1)),
        ),
    )
    profiles = build_frozen_v3_scorers(
        _template(),
        lut_core=ProgramAwareCore(),
        v11_core=ProgramAwareCore(),
    )
    profile = profiles[V3_LUT_SCORER_ID]
    bound = profile.bind_layers(model)
    layer_scores = []
    for layer in range(model.num_layers):
        layer_work = MappedStepWork(
            mapping_id=f"candidate-layer-{layer}",
            workload_fingerprint=full_work.workload_fingerprint,
            assignments_lre=(full_work.assignments_lre[layer],),
            dispatch_rows_lsd=(full_work.dispatch_rows_lsd[layer],),
            combine_rows_lsd=(full_work.combine_rows_lsd[layer],),
        )
        layer_scores.append(bound.score_layer(layer, layer_work))

    full = profile.estimate(model, full_work)
    assert layer_scores == pytest.approx(full.breakdown.layer_total_ns)
    assert sum(layer_scores) == pytest.approx(bound.score_full(full_work))
