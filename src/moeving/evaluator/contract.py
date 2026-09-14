"""Frozen V3 scorer profiles for mapping search and mechanism analysis.

Both profiles use the same endpoint-suffix, rank-ready, settled V3 outer
contract.  They differ only in the Expert Core model bound to that contract.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from moeving.evaluator.attribution import (
    V3LayerEvaluation,
    V3LayerWitness,
    extract_v3_branch_witness,
)
from moeving.evaluator.comm.ready_time import PapAwareA2ACompletion, ReadyTimeNvlinkCostModel
from moeving.evaluator.cost import CoreCostModel, PlatformEstimate
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork

V3_FROZEN_CONTRACT_ID = "V3-v0"
V3_LUT_SCORER_ID = "V3-LUT"
V3_V11_SCORER_ID = "V3-V11"
V3_FUSED018_WAVE_SCORER_ID = "V3-FUSED018-WAVE"

StepT = TypeVar("StepT")
MappingT = TypeVar("MappingT")


@dataclass(frozen=True, slots=True)
class FrozenV3Scorer:
    """One named Core binding of the frozen V3 outer evaluator."""

    scorer_id: str
    contract_id: str
    purpose: str
    estimator: ReadyTimeNvlinkCostModel

    def score(self, model: MoEModelSpec, work: MappedStepWork) -> float:
        """Return the scalar cost used to rank mappings for one routed step."""

        return self.estimator.estimate(model, work).cost_ns

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> PlatformEstimate:
        """Return the full V3 timeline and stage breakdown for analysis."""

        return self.estimator.estimate(model, work)

    def bind(
        self,
        model: MoEModelSpec,
        lower: Callable[[StepT, MappingT], MappedStepWork],
    ) -> BoundFrozenV3Scorer[StepT, MappingT]:
        """Bind model and lowering so a searcher calls ``scorer(step, mapping)``."""

        return BoundFrozenV3Scorer(profile=self, model=model, lower=lower)

    def bind_layers(self, model: MoEModelSpec) -> BoundFrozenV3LayerScorer:
        """Bind a model while keeping original layer identity for M0 search."""

        return BoundFrozenV3LayerScorer(profile=self, model=model)


@dataclass(frozen=True, slots=True)
class BoundFrozenV3Scorer(Generic[StepT, MappingT]):
    """Search-facing adapter from ``(step, mapping)`` to a scalar V3 cost."""

    profile: FrozenV3Scorer
    model: MoEModelSpec
    lower: Callable[[StepT, MappingT], MappedStepWork]

    def score(self, step: StepT, mapping: MappingT) -> float:
        return self.profile.score(self.model, self.lower(step, mapping))

    def estimate(self, step: StepT, mapping: MappingT) -> PlatformEstimate:
        return self.profile.estimate(self.model, self.lower(step, mapping))

    def __call__(self, step: StepT, mapping: MappingT) -> float:
        return self.score(step, mapping)


@dataclass(frozen=True, slots=True)
class BoundFrozenV3LayerScorer:
    """Exact settled single-layer and full-step scorer for prepared search.

    A caller supplies a one-layer ``MappedStepWork`` plus its original layer
    index.  The adapter preserves a layer-specific expert program instead of
    silently treating every candidate as original layer zero.
    """

    profile: FrozenV3Scorer
    model: MoEModelSpec

    def __post_init__(self) -> None:
        _validate_frozen_v3_outer(self.profile.estimator)

    @property
    def scorer_id(self) -> str:
        return self.profile.scorer_id

    @property
    def contract_id(self) -> str:
        return self.profile.contract_id

    @property
    def purpose(self) -> str:
        return self.profile.purpose

    def _layer_model(self, layer: int, work: MappedStepWork) -> MoEModelSpec:
        if not 0 <= layer < self.model.num_layers:
            raise IndexError(f"layer {layer} out of range")
        if work.num_layers != 1:
            raise ValueError("score_layer requires a one-layer work descriptor")
        if work.num_experts != self.model.num_experts:
            raise ValueError("work descriptor expert count does not match model")
        return replace(
            self.model,
            num_layers=1,
            expert_programs=(self.model.program_for_layer(layer),),
        )

    def score_layer(self, layer: int, work: MappedStepWork) -> float:
        return self.profile.score(self._layer_model(layer, work), work)

    def estimate_layer(self, layer: int, work: MappedStepWork) -> PlatformEstimate:
        """Return the exact one-layer estimate used by ``score_layer``."""

        return self.profile.estimate(self._layer_model(layer, work), work)

    def witness_layer(self, layer: int, work: MappedStepWork) -> V3LayerWitness:
        """Return a tie-preserving typed witness for optimizer guidance."""

        return self.evaluate_layer(layer, work).witness

    def evaluate_layer(self, layer: int, work: MappedStepWork) -> V3LayerEvaluation:
        """Evaluate once and return both the scalar score and typed witness."""

        layer_model = self._layer_model(layer, work)
        estimate = self.profile.estimate(layer_model, work)
        witness = extract_v3_branch_witness(
            estimate=estimate,
            model=layer_model,
            work=work,
        ).layers[0]
        return V3LayerEvaluation(
            score_ns=estimate.cost_ns,
            witness=replace(witness, layer=layer),
        )

    def score_full(self, work: MappedStepWork) -> float:
        return self.profile.score(self.model, work)

    def estimate_full(self, work: MappedStepWork) -> PlatformEstimate:
        return self.profile.estimate(self.model, work)


def _validate_frozen_v3_outer(template: ReadyTimeNvlinkCostModel) -> None:
    if template.phase_release_contract != "rank_ready":
        raise ValueError("frozen V3 requires phase_release_contract='rank_ready'")
    if template.schedule_contract != "settled":
        raise ValueError("frozen V3 requires schedule_contract='settled'")
    if not isinstance(template.dispatch, PapAwareA2ACompletion) or not isinstance(
        template.combine, PapAwareA2ACompletion
    ):
        raise ValueError("frozen V3 requires endpoint-suffix Dispatch and Combine")


def build_frozen_v3_scorers(
    template: ReadyTimeNvlinkCostModel,
    *,
    lut_core: CoreCostModel,
    v11_core: CoreCostModel,
    fused018_wave_core: CoreCostModel | None = None,
) -> dict[str, FrozenV3Scorer]:
    """Bind alternative Core models to one immutable V3 outer contract.

    ``V3-LUT`` is the primary performance-evaluation/search profile.
    ``V3-V11`` keeps the same outer timing semantics and is intended for
    analytical and mechanism-oriented comparisons.  The optional FUSED018 arm
    is always the config-aware Wave calibration; Smooth is deliberately not a
    frozen scorer.  Dispatch, Combine, release, and layer-schedule semantics
    remain unchanged.
    """

    _validate_frozen_v3_outer(template)
    lut_estimator = replace(
        template,
        profile_id=f"{template.profile_id}:{V3_FROZEN_CONTRACT_ID}:LUT",
        core=lut_core,
    )
    v11_estimator = replace(
        template,
        profile_id=f"{template.profile_id}:{V3_FROZEN_CONTRACT_ID}:V11",
        core=v11_core,
    )
    scorers = {
        V3_LUT_SCORER_ID: FrozenV3Scorer(
            scorer_id=V3_LUT_SCORER_ID,
            contract_id=V3_FROZEN_CONTRACT_ID,
            purpose="performance_evaluation",
            estimator=lut_estimator,
        ),
        V3_V11_SCORER_ID: FrozenV3Scorer(
            scorer_id=V3_V11_SCORER_ID,
            contract_id=V3_FROZEN_CONTRACT_ID,
            purpose="performance_analysis",
            estimator=v11_estimator,
        ),
    }
    if fused018_wave_core is not None:
        scorers[V3_FUSED018_WAVE_SCORER_ID] = FrozenV3Scorer(
            scorer_id=V3_FUSED018_WAVE_SCORER_ID,
            contract_id=V3_FROZEN_CONTRACT_ID,
            purpose="performance_evaluation",
            estimator=replace(
                template,
                profile_id=(
                    f"{template.profile_id}:{V3_FROZEN_CONTRACT_ID}:FUSED018-WAVE"
                ),
                core=fused018_wave_core,
            ),
        )
    return scorers
