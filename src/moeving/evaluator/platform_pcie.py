"""PCIe binding of the M1 kernel: RTX3090 x8 over PCIe with two NUMA domains.

The optimizer kernel is fabric-agnostic; a *binding* supplies

* the Dispatch/Combine phase models (here the resource-graph port-fluid WPF
  model of the NUMA host-staging path, ``fixed_iterations=3`` -> grouped Fast
  K3, ``None`` -> Exact event calendar),
* the per-rank Core query (the FUSED018 Wave rank service for the card),
* the settled step scorer used for reporting (identical to the evaluator
  lane's ``core_plus_numa_{k3,exact}_recurrent`` predictor), and
* optimistic floor constants for the per-layer LP lower bound.

Two solver variants share everything else:

``solver="k3"``     the kernel prices every candidate with the numba twin of
                    grouped K3 (bit-identical to the Python solver);
``solver="exact"``  the kernel screens candidates with the numba K3 twin and
                    confirms/accepts only on the Exact model.

The graph builder and the layer recurrence are vendored verbatim from
``scripts/evaluate_rtx3090_fused018_wpf_full_step.py`` (the validated PCIe
evaluator); ``tests/unit/test_pcie_binding.py`` pins both to the script.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

try:  # numba is optional (``pip install "moeving[fast]"``); the reference model is the fallback
    from moeving.evaluator.comm.numba_k3 import NumbaGroupedK3A2ACompletion

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - exercised by the base-install smoke
    NumbaGroupedK3A2ACompletion = None  # type: ignore[assignment]
    HAS_NUMBA = False
from moeving.evaluator.comm.port_fluid import PortResourceUse
from moeving.evaluator.comm.port_resource_graph import (
    ResourceGraphPortFluidA2ACompletion,
)
from moeving.evaluator.comm.ready_time import LinearRowLocalStageCost
from moeving.evaluator.compute.fused_wave import (
    card_profile_path,
    wave_profile_sha256,
)
from moeving.evaluator.compute.rank_service import (
    Vllm018FusedRankService,
    estimate_mapped_step_core,
)
from moeving.evaluator.model import MoEModelSpec

__all__ = [
    "PCIE_HOST_BYTES_PER_NS",
    "PCIE_ENDPOINT_BYTES_PER_NS",
    "PCIE_NODE_BY_RANK",
    "PcieBindingSpec",
    "PcieEstimator",
    "PcieProfile",
    "ServiceRankCore",
    "build_numa_wpf",
    "build_pcie_profile",
    "predict_recurrent_ns",
]

# Phase calibration retained by the PCIe evaluator campaign (grouped_fast_wpf
# cross-platform 2026-08-31, pcie_phase/RUN_CONFIG.json): one shared host
# service rate for every host resource and a fixed PCIe endpoint rate.
PCIE_HOST_BYTES_PER_NS = 19.183346345154888
PCIE_ENDPOINT_BYTES_PER_NS = 25.0
PCIE_NODE_BY_RANK = (0, 0, 0, 0, 1, 1, 1, 1)
WORLD = 8


def build_numa_wpf(
    *,
    topology: str = "numa",
    host_bytes_per_ns: float = PCIE_HOST_BYTES_PER_NS,
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS,
    fixed_iterations: int | None,
    node_by_rank: tuple[int, ...] = PCIE_NODE_BY_RANK,
    card: str = "rtx3090",
) -> ResourceGraphPortFluidA2ACompletion:
    """Lower one recorded PCIe host into a compact Host-SHM resource graph.

    Verbatim port of ``_build_wpf`` in the PCIe evaluator script, generalised
    to any rank count and any number of host domains (``node_by_rank`` has one
    domain id per rank).
    """

    world = len(node_by_rank)
    if world < 2:
        raise ValueError("node_by_rank needs at least two ranks")

    capacities: dict[tuple[object, ...], float] = {}
    paths: list[tuple[tuple[PortResourceUse, ...], ...]] = []
    shared = ("host_shm", "global_copy_path")
    if topology == "global":
        capacities[shared] = host_bytes_per_ns
    elif topology != "numa":
        raise ValueError("topology must be global or numa")

    for src in range(world):
        tx = ("pcie", "gpu_tx", src)
        capacities[tx] = endpoint_bytes_per_ns
        row: list[tuple[PortResourceUse, ...]] = []
        for dst in range(world):
            if src == dst:
                row.append(())
                continue
            rx = ("pcie", "gpu_rx", dst)
            capacities[rx] = endpoint_bytes_per_ns
            uses = [PortResourceUse(tx, ("source_input", src))]
            if topology == "global":
                uses.append(PortResourceUse(shared, ("source_input", src)))
            else:
                source_node = node_by_rank[src]
                destination_node = node_by_rank[dst]
                host_write = ("host_shm", "write", source_node)
                host_read = ("host_shm", "read", destination_node)
                capacities[host_write] = host_bytes_per_ns
                capacities[host_read] = host_bytes_per_ns
                uses.append(PortResourceUse(host_write, ("gpu_input", src)))
                if source_node != destination_node:
                    inter_numa = (
                        "host_shm",
                        "inter_numa",
                        source_node,
                        destination_node,
                    )
                    capacities[inter_numa] = host_bytes_per_ns
                    uses.append(
                        PortResourceUse(
                            inter_numa,
                            ("source_numa_input", source_node),
                        )
                    )
                uses.append(
                    PortResourceUse(
                        host_read,
                        ("source_numa_input", source_node),
                    )
                )
            uses.append(
                PortResourceUse(
                    rx,
                    ("host_input", node_by_rank[src]),
                )
            )
            row.append(tuple(uses))
        paths.append(tuple(row))

    return ResourceGraphPortFluidA2ACompletion(
        path_uses_sd=tuple(paths),
        capacity_bytes_per_ns=capacities,
        active_startup_ns=0.0,
        receiver_gate_eta=0.0,
        policy="port_equal_share",
        fixed_iterations=fixed_iterations,
        platform_name=(
            f"{card}_host_shm_{topology}_"
            f"{'exact' if fixed_iterations is None else f'k{fixed_iterations}'}"
        ),
    )


def predict_recurrent_ns(model, work, core_ns_lr, row_bytes: int) -> float:
    """Settled step cost: verbatim port of the evaluator's ``_predict_recurrent_ns``."""

    ready = tuple(0.0 for _ in range(work.num_endpoints))
    for layer in range(work.num_layers):
        dispatch = model.complete(
            ready,
            work.dispatch_rows_lsd[layer],
            row_bytes,
            phase="dispatch",
            layer=layer,
        )
        expert_done = tuple(
            dispatch.done_ns_r[rank] + float(core_ns_lr[layer][rank])
            for rank in range(work.num_endpoints)
        )
        combine = model.complete(
            expert_done,
            work.combine_rows_lsd[layer],
            row_bytes,
            phase="combine",
            layer=layer,
        )
        # The retained GPU campaign explicitly synchronizes every layer.
        settled = max(combine.done_ns_r)
        ready = tuple(settled for _ in range(work.num_endpoints))
    return max(ready)


class ServiceRankCore:
    """``RankCoreQuery`` over ``Vllm018FusedRankService`` (FUSED018 Wave rank)."""

    def __init__(self, service: Vllm018FusedRankService) -> None:
        self._service = service

    @property
    def service(self) -> Vllm018FusedRankService:
        return self._service

    def layer_key(self, model: MoEModelSpec, layer: int) -> object:
        # The rank service is shape-bound; layers of one model share it.
        return (self._service.card, self._service.shape, self._service.profile)

    def rank_time_ns(
        self,
        model: MoEModelSpec,
        layer: int,
        counts: Sequence[int],
        received_rows: int,
        resident_slots: int,
    ) -> float:
        histogram = tuple(int(c) for c in counts) or (0,)
        result = self._service.estimate(
            histogram,
            received_rows=int(received_rows),
            resident_slots=int(resident_slots),
        )
        return float(result.service_ns)


@dataclass(frozen=True)
class PcieBindingSpec:
    """Everything that identifies one PCIe binding (goes into provenance)."""

    card: str = "rtx3090"
    shape: str = "qwen235b"
    core_profile: str | None = None  # None -> repo default wave profile
    host_bytes_per_ns: float = PCIE_HOST_BYTES_PER_NS
    endpoint_bytes_per_ns: float = PCIE_ENDPOINT_BYTES_PER_NS
    node_by_rank: tuple[int, ...] = PCIE_NODE_BY_RANK
    topology: str = "numa"
    solver: str = "k3"  # "k3" | "exact"
    fixed_iterations: int = 3
    screen_with_k3: bool = True  # exact solver: screen candidates with numba K3
    dtype: str = "bf16"
    exact_backend: str = "python"  # identical math: Python reference or compiled numba

    def __post_init__(self) -> None:
        if self.exact_backend not in ("python", "numba"):
            raise ValueError("exact_backend must be python or numba")
        if self.solver not in ("k3", "exact"):
            raise ValueError("solver must be k3 or exact")
        if self.fixed_iterations <= 0:
            raise ValueError("fixed_iterations must be > 0")

    @property
    def core_profile_path(self) -> Path:
        return (
            card_profile_path(self.card)
            if self.core_profile is None
            else Path(self.core_profile)
        ).resolve()


@dataclass
class PcieEstimator:
    """Duck-typed estimator consumed by ``IncrementalScorer`` and the floor."""

    platform_id: str
    profile_id: str
    dispatch: object
    combine: object
    core: ServiceRankCore
    local: LinearRowLocalStageCost = field(default_factory=LinearRowLocalStageCost)
    phase_release_contract: str = "rank_ready"
    schedule_contract: str = "settled"
    # Python reference phase models keyed by solver name (reporting tier).
    reference_models: dict[str, ResourceGraphPortFluidA2ACompletion] = field(
        default_factory=dict
    )
    screen_phase_models: tuple[object, object] | None = None
    # numba K3 twin used for resource witnesses (move generation only)
    witness_model: object | None = None


@dataclass
class PcieProfile:
    """Minimal ``FrozenV3Scorer`` stand-in: ``estimator`` + ``score``."""

    scorer_id: str
    spec: PcieBindingSpec
    estimator: PcieEstimator
    provenance: dict = field(default_factory=dict)

    def core_ns_lr(self, work) -> list[list[float]]:
        return [
            [float(v) for v in row]
            for row in estimate_mapped_step_core(
                self.estimator.core.service, work
            ).core_service_ns_lr
        ]

    def score_with(self, model: MoEModelSpec, work, solver: str) -> float:
        """Settled step cost under the named solver (``k3`` or ``exact``)."""

        _check_row_bytes(model)
        phase_model = self.estimator.reference_models[solver]
        return float(
            predict_recurrent_ns(
                phase_model, work, self.core_ns_lr(work), model.dispatch_row_bytes
            )
        )

    def score(self, model: MoEModelSpec, work) -> float:
        """Reporting tier: the bound solver's own settled step cost."""

        return self.score_with(model, work, self.spec.solver)


def _check_row_bytes(model: MoEModelSpec) -> None:
    if model.dispatch_row_bytes != model.combine_row_bytes:
        raise ValueError(
            "PCIe binding assumes dispatch_row_bytes == combine_row_bytes "
            "(the validated evaluator prices both phases with one row_bytes)"
        )


def build_pcie_profile(spec: PcieBindingSpec, model: MoEModelSpec) -> PcieProfile:
    """Bind the PCIe evaluator stack for one model shape."""

    _check_row_bytes(model)
    service = Vllm018FusedRankService(
        card=spec.card,
        shape=spec.shape,
        dtype=spec.dtype,
        profile=str(spec.core_profile_path),
    )
    graph = dict(
        topology=spec.topology,
        host_bytes_per_ns=spec.host_bytes_per_ns,
        endpoint_bytes_per_ns=spec.endpoint_bytes_per_ns,
        node_by_rank=spec.node_by_rank,
        card=spec.card,
    )
    k3_ref = build_numa_wpf(fixed_iterations=spec.fixed_iterations, **graph)
    exact_ref = build_numa_wpf(fixed_iterations=None, **graph)
    k3_fast = NumbaGroupedK3A2ACompletion(k3_ref) if HAS_NUMBA else k3_ref
    if spec.solver == "k3":
        dispatch = combine = k3_fast
        screen = None
    else:
        if spec.exact_backend == "numba":
            if not HAS_NUMBA:
                raise ImportError("exact_backend='numba' needs numba: pip install \"moeving[fast]\"")
            from moeving.evaluator.comm.numba_exact import NumbaExactPortFluidA2ACompletion

            dispatch = combine = NumbaExactPortFluidA2ACompletion(exact_ref)
        else:
            dispatch = combine = exact_ref
        screen = (k3_fast, k3_fast) if spec.screen_with_k3 else None
    estimator = PcieEstimator(
        platform_id=f"{spec.card}_pcie{len(spec.node_by_rank)}_{spec.topology}",
        profile_id=(
            f"pcie-{spec.card}-{spec.topology}-{spec.solver}-settled-fused018-wave"
        ),
        dispatch=dispatch,
        combine=combine,
        core=ServiceRankCore(service),
        reference_models={"k3": k3_ref, "exact": exact_ref},
        screen_phase_models=screen,
        witness_model=k3_fast if HAS_NUMBA else None,
    )
    provenance = {
        "binding": "pcie_numa_wpf_v1",
        "spec": {
            **{k: v for k, v in spec.__dict__.items()},
            "node_by_rank": list(spec.node_by_rank),
        },
        "core_profile": {
            "path": str(spec.core_profile_path),
            "sha256": wave_profile_sha256(spec.core_profile_path),
            "card": service.card,
            "shape": service.shape,
        },
        "phase_models": {
            "bound": getattr(dispatch, "name", type(dispatch).__name__),
            "screen": None if screen is None else screen[0].name,
            "reference_k3": k3_ref.name,
            "reference_exact": exact_ref.name,
        },
        "resources": len(k3_ref.capacity_bytes_per_ns),
    }
    return PcieProfile(
        scorer_id=f"PCIE-NUMA-WPF-{spec.solver.upper()}-FUSED018-WAVE",
        spec=spec,
        estimator=estimator,
        provenance=provenance,
    )


# ------------------------------------------------------------------ floor
