from __future__ import annotations

from dataclasses import dataclass

import pytest

from moeving.evaluator import (
    EndpointRates,
    MappedStepWork,
    MoEModelSpec,
    NvlinkEndpointPhaseModel,
    ReadyTimeNvlinkCostModel,
    V3PhaseBranch,
    extract_v3_branch_witness,
)
from moeving.evaluator.comm.ready_time import LocalStageEstimate
from tests.unit.toy_cores import LinearAssignmentCoreCost


@dataclass(frozen=True)
class _FixedLocal:
    pack: tuple[float, ...]
    name: str = "fixed-local-test"

    def estimate(self, model, work):
        del model
        zeros = tuple(0.0 for _ in self.pack)
        return LocalStageEstimate(
            pack_ns_lr=tuple(self.pack for _ in range(work.num_layers)),
            prep_ns_lr=tuple(zeros for _ in range(work.num_layers)),
            local_combine_ns_lr=tuple(zeros for _ in range(work.num_layers)),
        )


def _model(*, ranks: int) -> MoEModelSpec:
    return MoEModelSpec.swiglu(
        name=f"witness-toy-{ranks}",
        num_layers=1,
        num_experts=ranks,
        top_k=1,
        hidden_size=1,
        intermediate_size=1,
        activation_dtype_bytes=1,
        output_dtype_bytes=1,
    )


def _estimate(
    *,
    assignments: tuple[tuple[int, ...], ...],
    dispatch: tuple[tuple[int, ...], ...],
    combine: tuple[tuple[int, ...], ...] | None = None,
    pack: tuple[float, ...] | None = None,
    source_sharing: bool = True,
    core_price: float = 0.0,
    rx_rate: float = 1.0,
):
    ranks = len(assignments)
    model = _model(ranks=ranks)
    endpoint = NvlinkEndpointPhaseModel(
        rates_by_regime={"multi": EndpointRates(1.0, rx_rate)},
        source_sharing=source_sharing,
    )
    estimator = ReadyTimeNvlinkCostModel(
        platform_id="witness-toy",
        profile_id="witness-v3",
        core=LinearAssignmentCoreCost({model.name: core_price}),
        dispatch=endpoint,
        combine=endpoint,
        local=_FixedLocal(pack or tuple(0.0 for _ in range(ranks))),
        phase_release_contract="rank_ready",
        schedule_contract="settled",
    )
    zeros = tuple(tuple(0 for _ in range(ranks)) for _ in range(ranks))
    work = MappedStepWork(
        mapping_id="candidate",
        workload_fingerprint="witness-step",
        assignments_lre=(assignments,),
        dispatch_rows_lsd=(dispatch,),
        combine_rows_lsd=(combine or zeros,),
    )
    estimate = estimator.estimate(model, work)
    return extract_v3_branch_witness(estimate=estimate, model=model, work=work)


def test_witness_preserves_tied_tx_source_share_and_rx_suffix_branches() -> None:
    witness = _estimate(
        assignments=((0, 0), (0, 0)),
        dispatch=((0, 2), (2, 0)),
    )

    endpoint0 = witness.layers[0].dispatch.endpoint_r[0]
    assert endpoint0.active_branches == (
        V3PhaseBranch.TX,
        V3PhaseBranch.SOURCE_SHARE,
        V3PhaseBranch.RX_SUFFIX,
    )
    assert endpoint0.canonical_branch is V3PhaseBranch.TX
    assert endpoint0.bound(V3PhaseBranch.SOURCE_SHARE).predecessor_ranks == (1,)
    suffix = endpoint0.bound(V3PhaseBranch.RX_SUFFIX).tied_suffixes[0]
    assert suffix.pivot_source_rank == 1
    assert tuple(member.source_rank for member in suffix.members) == (1,)
    assert suffix.suffix_bytes == 2
    assert endpoint0.done_ns == pytest.approx(endpoint0.branch_frontier_ns)


def test_witness_reconstructs_the_late_source_suffix_members() -> None:
    witness = _estimate(
        assignments=tuple(tuple(0 for _ in range(4)) for _ in range(4)),
        dispatch=(
            (0, 0, 0, 10),
            (0, 0, 0, 8),
            (0, 0, 0, 2),
            (0, 0, 0, 0),
        ),
        pack=(0.0, 6.0, 7.0, 0.0),
        source_sharing=False,
        rx_rate=2.0,
    )

    endpoint3 = witness.layers[0].dispatch.endpoint_r[3]
    assert endpoint3.active_branches == (V3PhaseBranch.RX_SUFFIX,)
    suffix = endpoint3.bound(V3PhaseBranch.RX_SUFFIX).tied_suffixes[0]
    assert suffix.pivot_source_rank == 1
    assert tuple(member.source_rank for member in suffix.members) == (1, 2)
    assert suffix.suffix_bytes == 10
    assert suffix.bound_ns == pytest.approx(11.0)


def test_settled_layer_critical_rank_comes_from_pre_settle_local_done() -> None:
    witness = _estimate(
        assignments=((1, 0), (0, 4)),
        dispatch=((0, 0), (0, 0)),
        core_price=10.0,
    )

    layer = witness.layers[0]
    assert layer.local_done_ns_r == pytest.approx((10.0, 40.0))
    assert layer.layer_frontier.critical_ranks == (1,)
    assert witness.cost_ns == pytest.approx(40.0)
