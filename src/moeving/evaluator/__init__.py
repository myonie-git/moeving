"""MoEving placement evaluator.

Given a routed MoE workload ``x``, a candidate expert placement ``m`` and a
calibrated platform profile ``P``, the evaluator predicts the latency of the
step's MoE path by advancing per-rank ready times through every MoE layer
(paper Section 4.2, Eq. 1-2)::

    platform = Platform.load("a100_sxm_8x")
    trace = RoutedStepTrace(routes, num_experts=E, world_size=8)   # x
    latency_ns = platform.score("qwen235b", trace, owners)           # J(x, m)

Module map (paper term -> module):

* lowering ``(x, m) -> (N_l, Q^D_l, Q^C_l)``: :mod:`.lowering`, :mod:`.work`,
  :mod:`.placement_state`, :mod:`.replica_work`
* computation model ``G``: :mod:`.compute.fused_wave`, :mod:`.compute.rank_service`
* communication operators ``Phi_D``/``Phi_C``: :mod:`.comm`
* per-layer recurrence and ``J``: :mod:`.cost`, :mod:`.contract`
* bottleneck attribution for the optimizer: :mod:`.attribution`
* exact incremental pricing: :mod:`.incremental`
* calibrated platforms: :mod:`.platform`, :mod:`.model_profiles`
"""

from moeving.evaluator.attribution import (
    V3BranchBound,
    V3BranchWitness,
    V3CriticalRxSuffix,
    V3EndpointBranchWitness,
    V3LayerEvaluation,
    V3LayerWitness,
    V3Phase,
    V3PhaseBranch,
    V3PhaseWitness,
    V3RankFrontier,
    V3SuffixMember,
    extract_v3_branch_witness,
)
from moeving.evaluator.comm.fast_kj import solve_fast_wpf_kj
from moeving.evaluator.comm.port_fluid import (
    PortFluidFlow,
    PortFluidSolution,
    PortResourceUse,
    solve_exact_port_fluid,
    solve_fast_grouped_wpf,
)
from moeving.evaluator.comm.port_resource_graph import ResourceGraphPortFluidA2ACompletion
from moeving.evaluator.comm.ready_time import (
    A2APhaseModel,
    EndpointRates,
    LinearRowLocalStageCost,
    NvlinkEndpointPhaseModel,
    PapAwareA2ACompletion,
    PhaseCompletion,
    ReadyTimeLayerTransition,
    ReadyTimeNvlinkCostModel,
    ScalarA2APhaseModel,
    traffic_regime,
)
from moeving.evaluator.comm.resource_graph import (
    ResourceGraphWholePathEqualShareA2ACompletion,
    StripedResourceGraphWholePathEqualShareA2ACompletion,
)
from moeving.evaluator.comm.wpf import (
    ExactWholePathEqualShareA2ACompletion,
    FastWholePathEqualShareA2ACompletion,
    WholePathFlow,
    WholePathFluidSolution,
    solve_exact_wpf,
    solve_fast_wpf,
)
from moeving.evaluator.compute.fused_wave import (
    CARD_PROFILE_DIR,
    FusedVllm018WavePrediction,
    card_profile_path,
    load_wave_profile,
    predict_fused_vllm018_wave_rank,
    resolve_profile_path,
    wave_profile_sha256,
)
from moeving.evaluator.compute.rank_service import (
    DeviceCoreService,
    DeviceCoreServiceResult,
    FusedWaveRankCore,
    Vllm018FusedRankService,
    estimate_mapped_rank_core,
    estimate_mapped_step_core,
)
from moeving.evaluator.contract import (
    V3_FROZEN_CONTRACT_ID,
    V3_FUSED018_WAVE_SCORER_ID,
    V3_LUT_SCORER_ID,
    V3_V11_SCORER_ID,
    BoundFrozenV3LayerScorer,
    BoundFrozenV3Scorer,
    FrozenV3Scorer,
    build_frozen_v3_scorers,
)
from moeving.evaluator.cost import (
    CostBreakdown,
    LayerwiseCriticalRankComposer,
    PlatformCostModel,
    PlatformEstimate,
    PlatformEstimator,
    ScalarAdditiveComposer,
)
from moeving.evaluator.descriptor_io import (
    DescriptorReference,
    EvaluationCase,
    load_evaluation_manifest,
    load_mapped_step_work,
)
from moeving.evaluator.incremental import (
    AppliedChange,
    IncrementalScorer,
    RankCoreQuery,
)
from moeving.evaluator.lowering import RoutedStepTrace, assignments_by_home
from moeving.evaluator.model import (
    ElementwiseOperator,
    ExpertProgram,
    GemmOperator,
    MoEModelSpec,
)
from moeving.evaluator.model_profiles import (
    builtin_model_profiles,
    load_model_profile,
    model_id_for_name,
)
from moeving.evaluator.placement_state import LOWERING_CONTRACT, MoveUndo, PlacementState
from moeving.evaluator.platform import (
    PLATFORM_DIR,
    PROFILE_ROOT,
    Platform,
    build_nvlink_platform,
    fit_nvlink_fabric,
    load_platform,
)
from moeving.evaluator.platform_graph import (
    GraphBindingSpec,
    build_graph_profile,
    build_graph_wpf,
    graph_spec_from_model,
    load_graph_spec,
)
from moeving.evaluator.platform_mesh import (
    MeshBindingSpec,
    build_mesh_profile,
    build_mesh_wpf,
    mesh_port_graph,
)
from moeving.evaluator.platform_pcie import (
    PcieBindingSpec,
    PcieEstimator,
    PcieProfile,
    build_numa_wpf,
    build_pcie_profile,
)
from moeving.evaluator.replica_state import ReplicaPlacementState
from moeving.evaluator.replica_work import (
    ReplicaRoutedWork,
    ReplicaWorkError,
    compile_replica_routed_work,
)
from moeving.evaluator.work import MappedStepWork, from_legacy_descriptor_v0

__all__ = [
    "A2APhaseModel",
    "AppliedChange",
    "BoundFrozenV3LayerScorer",
    "BoundFrozenV3Scorer",
    "CostBreakdown",
    "CARD_PROFILE_DIR",
    "DescriptorReference",
    "DeviceCoreService",
    "DeviceCoreServiceResult",
    "ElementwiseOperator",
    "EndpointRates",
    "EvaluationCase",
    "ExactWholePathEqualShareA2ACompletion",
    "ExpertProgram",
    "FastWholePathEqualShareA2ACompletion",
    "FrozenV3Scorer",
    "FusedWaveRankCore",
    "FusedVllm018WavePrediction",
    "card_profile_path",
    "load_wave_profile",
    "resolve_profile_path",
    "GemmOperator",
    "IncrementalScorer",
    "LOWERING_CONTRACT",
    "LayerwiseCriticalRankComposer",
    "LinearRowLocalStageCost",
    "MappedStepWork",
    "GraphBindingSpec",
    "MeshBindingSpec",
    "MoEModelSpec",
    "MoveUndo",
    "NvlinkEndpointPhaseModel",
    "PLATFORM_DIR",
    "PROFILE_ROOT",
    "PapAwareA2ACompletion",
    "PcieBindingSpec",
    "PcieEstimator",
    "PcieProfile",
    "PhaseCompletion",
    "PlacementState",
    "Platform",
    "PlatformCostModel",
    "PlatformEstimate",
    "PlatformEstimator",
    "PortFluidFlow",
    "PortFluidSolution",
    "PortResourceUse",
    "RankCoreQuery",
    "ReadyTimeLayerTransition",
    "ReadyTimeNvlinkCostModel",
    "ReplicaPlacementState",
    "ReplicaRoutedWork",
    "ReplicaWorkError",
    "ResourceGraphPortFluidA2ACompletion",
    "ResourceGraphWholePathEqualShareA2ACompletion",
    "RoutedStepTrace",
    "ScalarA2APhaseModel",
    "ScalarAdditiveComposer",
    "StripedResourceGraphWholePathEqualShareA2ACompletion",
    "V3BranchBound",
    "V3BranchWitness",
    "V3CriticalRxSuffix",
    "V3EndpointBranchWitness",
    "V3LayerEvaluation",
    "V3LayerWitness",
    "V3Phase",
    "V3PhaseBranch",
    "V3PhaseWitness",
    "V3RankFrontier",
    "V3SuffixMember",
    "V3_FROZEN_CONTRACT_ID",
    "V3_FUSED018_WAVE_SCORER_ID",
    "V3_LUT_SCORER_ID",
    "V3_V11_SCORER_ID",
    "Vllm018FusedRankService",
    "WholePathFlow",
    "WholePathFluidSolution",
    "assignments_by_home",
    "build_graph_profile",
    "build_graph_wpf",
    "build_mesh_profile",
    "build_mesh_wpf",
    "build_numa_wpf",
    "build_frozen_v3_scorers",
    "build_nvlink_platform",
    "build_pcie_profile",
    "builtin_model_profiles",
    "compile_replica_routed_work",
    "estimate_mapped_rank_core",
    "estimate_mapped_step_core",
    "extract_v3_branch_witness",
    "fit_nvlink_fabric",
    "from_legacy_descriptor_v0",
    "load_evaluation_manifest",
    "load_mapped_step_work",
    "graph_spec_from_model",
    "load_graph_spec",
    "load_model_profile",
    "load_platform",
    "mesh_port_graph",
    "model_id_for_name",
    "predict_fused_vllm018_wave_rank",
    "solve_exact_port_fluid",
    "solve_exact_wpf",
    "solve_fast_grouped_wpf",
    "solve_fast_wpf",
    "solve_fast_wpf_kj",
    "traffic_regime",
    "wave_profile_sha256",
]
