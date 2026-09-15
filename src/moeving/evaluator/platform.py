"""Platform assembly: calibrated profiles -> a step evaluator.

A *platform* binds the three calibrated pieces of the evaluator described in
the paper (Section 4.2) to one hardware/software stack:

* the fused expert-computation model ``G`` (a per-card wave profile),
* the Dispatch/Combine completion operators ``Phi_D``/``Phi_C`` (an endpoint
  model fitted on NVLink microcalibrations, or a NUMA host-staging resource
  graph solved with the whole-path fluid solver on PCIe),
* the per-layer recurrence with the ``rank_ready`` release and ``settled``
  schedule contract.

Platforms are declared as JSON files under ``profiles/platforms`` so that a new
machine only needs new calibration files, not new code.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moeving.evaluator.comm.ready_time import (
    EndpointRates,
    LinearRowLocalStageCost,
    NvlinkEndpointPhaseModel,
    ReadyTimeNvlinkCostModel,
)
from moeving.evaluator.compute.fused_wave import card_profile_path, resolve_profile_path
from moeving.evaluator.compute.rank_service import FusedWaveRankCore
from moeving.evaluator.contract import (
    V3_FROZEN_CONTRACT_ID,
    V3_FUSED018_WAVE_SCORER_ID,
    FrozenV3Scorer,
)
from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.model_profiles import load_model_profile, model_id_for_name
from moeving.evaluator.placement_state import PlacementState
from moeving.evaluator.platform_graph import GraphBindingSpec, build_graph_profile, load_graph_spec
from moeving.evaluator.platform_mesh import MeshBindingSpec, build_mesh_profile
from moeving.evaluator.platform_pcie import (
    PcieBindingSpec,
    PcieProfile,
    build_pcie_profile,
    predict_recurrent_ns,
)
from moeving.evaluator.work import MappedStepWork

PROFILE_ROOT = Path(__file__).with_name("profiles")
PLATFORM_DIR = PROFILE_ROOT / "platforms"
PLATFORM_SCHEMA = "moeving-platform-v1"


def _resolve_data_path(value: str | Path, base_dir: str | Path | None) -> Path:
    """Absolute, packaged-relative or spec-relative data file reference."""

    raw = Path(value)
    candidates = [raw] if raw.is_absolute() else [PROFILE_ROOT / raw, *([Path(base_dir) / raw] if base_dir else []), raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"platform data file not found: {value}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# NVLink endpoint fabric: fitted once per platform from the microcalibration
# files (uniform and receive-hot all-to-all patterns).
# ---------------------------------------------------------------------------


def _fit_line(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    if len(xs) < 2 or len(xs) != len(ys):
        raise ValueError("line fit requires at least two paired samples")
    design = np.column_stack([np.ones(len(xs)), np.asarray(xs, dtype=np.float64)])
    intercept, slope = np.linalg.lstsq(design, np.asarray(ys, dtype=np.float64), rcond=None)[0]
    slope = max(0.0, float(slope))
    intercept = max(0.0, statistics.median(y - slope * x for x, y in zip(xs, ys, strict=True)))
    return intercept, slope


def fabric_samples(paths: Sequence[str | Path]) -> list[dict[str, object]]:
    """Concatenate the ``fabric.samples`` rows of every microcalibration file."""

    samples: list[dict[str, object]] = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        samples.extend(dict(sample) for sample in payload["fabric"]["samples"])
    return samples


def fit_nvlink_fabric(paths: Sequence[str | Path]) -> dict[str, float]:
    """Fit endpoint rates and startups from uniform / receive-hot A2A samples."""

    samples = fabric_samples(paths)
    uniform = [s for s in samples if s["pattern"] == "uniform"]
    receive_hot = [s for s in samples if s["pattern"] == "receive_hot"]
    if len(uniform) < 2 or len(receive_hot) < 2:
        raise ValueError("fabric calibration needs uniform and receive_hot samples")
    uniform_startup, uniform_slope = _fit_line(
        [float(s["max_recv_remote_bytes"]) for s in uniform],
        [float(s["rank_max_ms"]) * 1e6 for s in uniform],
    )
    scalar_startup, scalar_slope = _fit_line(
        [float(s["total_remote_bytes"]) for s in uniform],
        [float(s["rank_max_ms"]) * 1e6 for s in uniform],
    )
    receive_startup, receive_slope = _fit_line(
        [float(s["max_recv_remote_bytes"]) for s in receive_hot],
        [float(s["rank_max_ms"]) * 1e6 for s in receive_hot],
    )
    return {
        "multi_endpoint_bytes_per_ns": 1.0 / max(uniform_slope, 1e-12),
        "single_destination_rx_bytes_per_ns": 1.0 / max(receive_slope, 1e-12),
        "aggregate_bytes_per_ns": 1.0 / max(scalar_slope, 1e-12),
        "multi_startup_ns": uniform_startup,
        "single_destination_startup_ns": receive_startup,
        "scalar_startup_ns": scalar_startup,
    }


def endpoint_phase_model(fabric: Mapping[str, float]) -> NvlinkEndpointPhaseModel:
    """The regime-keyed endpoint operator used for both Dispatch and Combine."""

    multi = EndpointRates(
        float(fabric["multi_endpoint_bytes_per_ns"]),
        float(fabric["multi_endpoint_bytes_per_ns"]),
        active_startup_ns=float(fabric["multi_startup_ns"]),
    )
    single_destination = EndpointRates(
        float(fabric["multi_endpoint_bytes_per_ns"]),
        float(fabric["single_destination_rx_bytes_per_ns"]),
        active_startup_ns=float(fabric["single_destination_startup_ns"]),
    )
    return NvlinkEndpointPhaseModel(
        rates_by_regime={
            "multi": multi,
            "single_source": multi,
            "single_edge": multi,
            "single_destination": single_destination,
            "zero": multi,
        },
        source_sharing=True,
    )


def wave_core(card: str, card_profile: str | Path | None = None) -> tuple[FusedWaveRankCore, dict[str, Any]]:
    """Load the calibrated fused-kernel wave model of one card (compact profile)."""

    path = card_profile_path(card) if card_profile is None else Path(card_profile).resolve()
    core = FusedWaveRankCore(card=card, profile_path=path)
    return core, {"card_profile": {"path": str(path), "sha256": core.profile_sha256}}


def build_nvlink_platform(
    *,
    card: str = "a100",
    card_profile: str | Path | None = None,
    platform_id: str = "a100_sxm8",
    fabric: Mapping[str, float] | None = None,
    calibration_paths: Sequence[str | Path] | None = None,
) -> tuple[FrozenV3Scorer, dict[str, Any]]:
    """V3 outer contract + fused wave core + fitted NVLink endpoint operator.

    ``fabric`` (the fitted endpoint rates and startups) takes precedence; when
    it is absent the rates are fitted from ``calibration_paths`` (default: the
    packaged A100 microcalibration files).
    """

    if fabric is None:
        if calibration_paths is None:
            calibration_paths = sorted((PROFILE_ROOT / "nvlink_a100").glob("microcalibration_*.json"))
        calibration_paths = [Path(p) for p in calibration_paths]
        fabric = fit_nvlink_fabric(calibration_paths)
    else:
        fabric = {k: float(v) for k, v in fabric.items()}
        calibration_paths = [Path(p) for p in (calibration_paths or [])]
    endpoint = endpoint_phase_model(fabric)
    core, fused_files = wave_core(card, card_profile)
    estimator = ReadyTimeNvlinkCostModel(
        platform_id=platform_id,
        profile_id=f"moeving-{platform_id}-settled-v3-fused018-wave-core",
        core=core,
        dispatch=endpoint,
        combine=endpoint,
        local=LinearRowLocalStageCost(),
        phase_release_contract="rank_ready",
        schedule_contract="settled",
    )
    scorer = FrozenV3Scorer(
        scorer_id=V3_FUSED018_WAVE_SCORER_ID,
        contract_id=V3_FROZEN_CONTRACT_ID,
        purpose="performance_evaluation",
        estimator=estimator,
    )
    provenance = {
        "platform_id": platform_id,
        "profile_id": estimator.profile_id,
        "calibration": {str(p): sha256_file(p) for p in calibration_paths},
        "fabric": dict(fabric),
        **fused_files,
    }
    return scorer, provenance


# ---------------------------------------------------------------------------
# Platform façade
# ---------------------------------------------------------------------------


@dataclass
class Platform:
    """A calibrated evaluator for one hardware/software stack.

    ``score`` is the number the paper reports: the predicted latency of the
    step's MoE path (Eq. 2) in nanoseconds.  ``incremental`` returns the
    scorer the optimizer uses to price single-expert moves exactly.
    """

    name: str
    kind: str
    world_size: int
    spec: dict[str, Any]
    card_profile: Path | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    _shared: FrozenV3Scorer | None = None
    _per_model: dict[str, PcieProfile] = field(default_factory=dict)
    _specs: dict[str, MoEModelSpec] = field(default_factory=dict)

    # -- construction -------------------------------------------------------
    @classmethod
    def load(cls, name: str | Path, **overrides: Any) -> Platform:
        """Load ``profiles/platforms/<name>.json`` (or a JSON path)."""

        path = Path(name)
        if not path.is_file():
            path = PLATFORM_DIR / f"{name}.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec.get("schema") != PLATFORM_SCHEMA:
            raise ValueError(f"unsupported platform schema {spec.get('schema')!r}")
        spec.update(overrides)
        return cls.from_spec(spec, base_dir=path.resolve().parent)

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any], *, base_dir: str | Path | None = None) -> Platform:
        """Build a platform from a spec mapping.

        ``card_profile`` / ``fabric_calibration`` entries may be absolute,
        relative to the packaged ``profiles`` directory, or relative to
        ``base_dir`` (the directory of the JSON file when loaded from disk).
        """

        kind = str(spec["kind"])
        platform = cls(
            name=str(spec["name"]),
            kind=kind,
            world_size=int(spec["world_size"]),
            spec=dict(spec),
        )
        card = str(spec["card"])
        reference = spec.get("card_profile", spec.get("core_profile"))
        platform.card_profile = (
            card_profile_path(card) if reference is None else resolve_profile_path(str(reference), base_dir=base_dir)
        )
        if kind == "nvlink_endpoint":
            calibration = [_resolve_data_path(p, base_dir) for p in spec.get("fabric_calibration", [])]
            fabric = spec.get("fabric")
            if fabric is None and not calibration:
                raise ValueError("nvlink_endpoint platform needs an inline fabric block or fabric_calibration files")
            scorer, provenance = build_nvlink_platform(
                card=card,
                card_profile=platform.card_profile,
                platform_id=str(spec.get("platform_id", spec["name"])),
                fabric=fabric,
                calibration_paths=calibration,
            )
            platform._shared = scorer
            platform.provenance = provenance
        elif kind in ("pcie_numa_wpf", "mesh_portaware_wpf"):
            platform.provenance = {
                "binding": "pcie_numa_wpf_v1" if kind == "pcie_numa_wpf" else "mesh_portaware_wpf_v1",
                "card_profile": str(platform.card_profile),
                "card_profile_sha256": sha256_file(platform.card_profile),
            }
        elif kind == "resource_graph_wpf":
            graph = spec["graph"]
            if not isinstance(graph, Mapping):
                graph = load_graph_spec(_resolve_data_path(str(graph), base_dir))
                platform.spec["graph"] = graph
            else:
                graph = load_graph_spec(graph)
            if int(graph["world"]) != platform.world_size:
                raise ValueError("graph world does not match the platform world_size")
            platform.provenance = {
                "binding": "resource_graph_wpf_v1",
                "graph": str(spec["graph"]) if not isinstance(spec["graph"], Mapping) else "inline",
                "card_profile": str(platform.card_profile),
                "card_profile_sha256": sha256_file(platform.card_profile),
            }
        else:
            raise ValueError(f"unknown platform kind {kind!r}")
        return platform

    @staticmethod
    def available() -> tuple[str, ...]:
        return tuple(sorted(p.stem for p in PLATFORM_DIR.glob("*.json")))

    # -- models ---------------------------------------------------------------
    def model_spec(self, model: str | Path | Mapping[str, Any] | MoEModelSpec) -> MoEModelSpec:
        """Resolve a model id, JSON path, profile mapping or spec to a ``MoEModelSpec``."""

        if isinstance(model, MoEModelSpec):
            return model
        if isinstance(model, Mapping):
            return load_model_profile(model)
        key = str(model)
        if key not in self._specs:
            self._specs[key] = load_model_profile(model)
        return self._specs[key]

    def calibrated_shape(self, model: str | MoEModelSpec) -> str:
        """Name of the calibrated expert shape for ``model`` on this platform.

        Accepts a model id (``"qwen235b"``), a model name (``"qwen3-235b-a22b"``)
        or a ``MoEModelSpec``; ``shape_by_model`` in the platform JSON maps ids
        to the shape names of the packaged wave profile.
        """

        shape_by_model: dict[str, str] = dict(self.spec.get("shape_by_model", {}))
        candidates = [model] if isinstance(model, str) else []
        spec = self.model_spec(model)
        candidates.append(spec.name)
        candidates.append(model_id_for_name(spec.name) or spec.name)
        for candidate in candidates:
            if candidate in shape_by_model:
                return shape_by_model[candidate]
        # Signature matching: the calibrated shape with the model's (hidden, inter, top_k).
        assert self.card_profile is not None
        return FusedWaveRankCore(card=str(self.spec["card"]), profile_path=self.card_profile).shape_for(spec)

    def scorer(self, model: str | MoEModelSpec) -> FrozenV3Scorer | PcieProfile:
        """The bound scorer for ``model`` (shared on NVLink, per shape on PCIe)."""

        if self.kind == "nvlink_endpoint":
            assert self._shared is not None
            return self._shared
        spec = self.model_spec(model)
        key = spec.name
        if key not in self._per_model:
            shape = self.calibrated_shape(model)
            if self.kind == "mesh_portaware_wpf":
                binding = MeshBindingSpec(
                    card=str(self.spec["card"]),
                    shape=str(shape),
                    core_profile=str(self.card_profile),
                    route=str(self.spec.get("route", "xy")),
                    solver=str(self.spec.get("solver", "k3")),
                    fixed_iterations=int(self.spec.get("fixed_iterations", 3)),
                    world=int(self.spec["world_size"]),
                )
                self._per_model[key] = build_mesh_profile(binding, spec)
            elif self.kind == "resource_graph_wpf":
                binding = GraphBindingSpec(
                    graph=self.spec["graph"],
                    card=str(self.spec["card"]),
                    shape=str(shape),
                    core_profile=str(self.card_profile),
                    solver=str(self.spec.get("solver", "k3")),
                    fixed_iterations=int(self.spec.get("fixed_iterations", 3)),
                    exact_backend=str(self.spec.get("exact_backend", "python")),
                )
                self._per_model[key] = build_graph_profile(binding, spec)
            else:
                binding = PcieBindingSpec(
                    card=str(self.spec["card"]),
                    shape=str(shape),
                    core_profile=str(self.card_profile),
                    host_bytes_per_ns=float(self.spec["host_bytes_per_ns"]),
                    endpoint_bytes_per_ns=float(self.spec["endpoint_bytes_per_ns"]),
                    node_by_rank=tuple(int(n) for n in self.spec["node_by_rank"]),
                    topology=str(self.spec.get("topology", "numa")),
                    solver=str(self.spec.get("solver", "exact")),
                    fixed_iterations=int(self.spec.get("fixed_iterations", 3)),
                    exact_backend=str(self.spec.get("exact_backend", "python")),
                )
                self._per_model[key] = build_pcie_profile(binding, spec)
        return self._per_model[key]

    # -- evaluation -----------------------------------------------------------
    def lower(self, trace: RoutedStepTrace, owners: np.ndarray, tag: str = "candidate") -> MappedStepWork:
        """Lower (routed step, placement) to the hardware-independent work."""

        return PlacementState(trace, owners).to_work(tag)

    def score_work(self, model: str | MoEModelSpec, work: MappedStepWork) -> float:
        """Predicted MoE-path latency (ns) for already-lowered work."""

        spec = self.model_spec(model)
        scorer = self.scorer(model)
        if isinstance(scorer, PcieProfile):
            solver = str(self.spec.get("report_solver", scorer.spec.solver))
            if solver == scorer.spec.solver == "k3":
                # the bound K3 operator is the compiled twin when numba is
                # installed (bit-identical to the Python reference, ~50x faster)
                return float(
                    predict_recurrent_ns(
                        scorer.estimator.dispatch, work, scorer.core_ns_lr(work), spec.dispatch_row_bytes
                    )
                )
            return float(scorer.score_with(spec, work, solver))
        return float(scorer.score(spec, work))

    def score(
        self,
        model: str | MoEModelSpec,
        trace: RoutedStepTrace,
        owners: np.ndarray,
        tag: str = "candidate",
    ) -> float:
        """Predicted MoE-path latency (ns) of ``owners`` on ``trace``."""

        return self.score_work(model, self.lower(trace, owners, tag))

    def incremental(
        self, model: str | MoEModelSpec, trace: RoutedStepTrace, owners: np.ndarray
    ) -> IncrementalScorer:
        """Exact incremental pricer over a mutable placement state."""

        return IncrementalScorer(self.scorer(model), self.model_spec(model), PlacementState(trace, owners))


def load_platform(name: str | Path, **overrides: Any) -> Platform:
    return Platform.load(name, **overrides)


__all__ = [
    "PLATFORM_DIR",
    "PROFILE_ROOT",
    "Platform",
    "build_nvlink_platform",
    "endpoint_phase_model",
    "fabric_samples",
    "fit_nvlink_fabric",
    "load_platform",
    "sha256_file",
    "wave_core",
]
