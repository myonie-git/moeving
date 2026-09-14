"""Portable descriptor and evaluation-manifest I/O.

This module is deliberately an adapter at the edge of the evaluator.  It can
consume the existing DescriptorV0 audit+NPZ pair, a compact N/R NPZ, an inline
JSON descriptor, or the JSONL dataset rows already emitted by GPU-bench.  The
core :class:`MappedStepWork` remains free of NumPy and artifact conventions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moeving.evaluator.work import MappedStepWork, legacy_v0_resident_slots

EVALUATION_MANIFEST_SCHEMA = "routeweaver-mapping-evaluation-manifest-v1"
DATASET_ROW_SCHEMA = "routeweaver-cross-platform-mapping-evaluator-dataset-v1"
DESCRIPTOR_AUDIT_SCHEMA = "routeweaver-single-step-descriptor-v0"


@dataclass(frozen=True, slots=True)
class DescriptorReference:
    """One descriptor artifact plus identity absent from a bare NPZ."""

    path: Path | None = None
    inline: Mapping[str, Any] | None = None
    mapping_id: str | None = None
    workload_fingerprint: str | None = None
    lowering_contract: str | None = None

    def __post_init__(self) -> None:
        if (self.path is None) == (self.inline is None):
            raise ValueError("descriptor reference needs exactly one of path or inline")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One candidate/baseline comparison loaded from a manifest."""

    baseline: DescriptorReference
    candidate: DescriptorReference
    model_profile: str | Mapping[str, Any] | None = None
    platform_profile: str | Mapping[str, Any] | None = None
    baseline_time_ns: float | None = None
    case_id: str | None = None


def load_mapped_step_work(
    reference: DescriptorReference | str | Path,
    *,
    artifact_root: Path | None = None,
) -> MappedStepWork:
    """Load a portable N/R descriptor into the public evaluator type."""

    ref = (
        reference
        if isinstance(reference, DescriptorReference)
        else DescriptorReference(path=Path(reference))
    )
    if ref.inline is not None:
        payload = dict(ref.inline)
        arrays = _arrays_from_mapping(payload)
        metadata = payload
        source_path = None
    else:
        assert ref.path is not None
        source_path = _resolve_path(ref.path, (), artifact_root)
        if source_path.suffix.lower() == ".npz":
            arrays = _arrays_from_npz(source_path)
            metadata = {}
        elif source_path.suffix.lower() == ".json":
            payload = _read_json_object(source_path)
            if payload.get("schema") == DESCRIPTOR_AUDIT_SCHEMA:
                tensor = payload.get("tensor_artifact", {})
                if not isinstance(tensor, Mapping) or not tensor.get("path"):
                    raise ValueError(f"descriptor audit {source_path} lacks tensor path")
                preferred = Path(str(tensor["path"]))
                sibling = source_path.with_name(
                    source_path.name.replace(".audit.json", ".ledger.npz")
                )
                tensor_path = _resolve_path(
                    preferred,
                    (sibling, source_path.parent / preferred.name),
                    artifact_root,
                )
                arrays = _arrays_from_npz(tensor_path)
                metadata = payload
            else:
                arrays = _arrays_from_mapping(payload)
                metadata = payload
        else:
            raise ValueError(
                f"unsupported descriptor artifact {source_path}; expected .json or .npz"
            )

    mapping_id = ref.mapping_id or _mapping_identity(metadata)
    workload = ref.workload_fingerprint or _workload_identity(metadata)
    if mapping_id is None and source_path is not None:
        mapping_id = source_path.stem
    if not mapping_id:
        raise ValueError("descriptor lacks mapping_id")
    if not workload:
        raise ValueError(
            "descriptor lacks workload_fingerprint; provide it in the manifest "
            "when loading a bare N/R NPZ"
        )
    lowering = (
        ref.lowering_contract
        or _lowering_contract(metadata)
        or "explicit_rows_v1"
    )
    resident_slots = arrays.get("resident_slots_lr")
    if (
        resident_slots is None
        and str(lowering) == "legacy_destination_coalesced_a2a_v0"
    ):
        # Frozen DescriptorV0 accepts only a single-copy permutation with the
        # same number of physical slots on every endpoint, so this is exact.
        resident_slots = legacy_v0_resident_slots(arrays["N_lre"])
    return MappedStepWork(
        mapping_id=str(mapping_id),
        workload_fingerprint=str(workload),
        assignments_lre=arrays["N_lre"],
        dispatch_rows_lsd=arrays["R_dispatch_lsd"],
        combine_rows_lsd=arrays["R_combine_lsd"],
        resident_slots_lr=resident_slots,
        lowering_contract=str(lowering),
    )


def load_evaluation_manifest(
    path: str | Path,
    *,
    artifact_root: Path | None = None,
) -> tuple[EvaluationCase, ...]:
    """Load the compact manifest schema or existing evaluator JSONL rows."""

    manifest_path = Path(path).resolve()
    text = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in text.splitlines()
            if line.strip()
        ]
        return tuple(
            _case_from_dataset_row(
                _as_mapping(row, f"JSONL row {index}"),
                manifest_path.parent,
                artifact_root,
            )
            for index, row in enumerate(rows, start=1)
        )

    payload = _as_mapping(json.loads(text), f"manifest {manifest_path}")
    if payload.get("schema") != EVALUATION_MANIFEST_SCHEMA:
        raise ValueError(
            f"unsupported evaluation manifest schema: {payload.get('schema')!r}"
        )
    baseline_payload = _as_mapping(payload.get("baseline"), "manifest baseline")
    candidate_payloads = payload.get("candidates")
    if not isinstance(candidate_payloads, list) or not candidate_payloads:
        raise ValueError("evaluation manifest requires a non-empty candidates list")
    model_profile = _resolve_profile_reference(
        payload.get("model_profile"), manifest_path.parent, artifact_root
    )
    platform_profile = _resolve_profile_reference(
        payload.get("platform_profile"), manifest_path.parent, artifact_root
    )
    baseline_time = _optional_positive_float(
        payload.get("baseline_time_ns"), "baseline_time_ns"
    )
    baseline = _descriptor_reference(
        baseline_payload, manifest_path.parent, artifact_root
    )
    cases: list[EvaluationCase] = []
    for index, candidate_payload in enumerate(candidate_payloads):
        candidate_map = _as_mapping(
            candidate_payload, f"manifest candidate {index}"
        )
        cases.append(
            EvaluationCase(
                baseline=baseline,
                candidate=_descriptor_reference(
                    candidate_map, manifest_path.parent, artifact_root
                ),
                model_profile=model_profile,
                platform_profile=platform_profile,
                baseline_time_ns=baseline_time,
                case_id=str(candidate_map.get("case_id", candidate_map.get("mapping_id", index))),
            )
        )
    return tuple(cases)


def _case_from_dataset_row(
    row: Mapping[str, Any],
    base_dir: Path,
    artifact_root: Path | None,
) -> EvaluationCase:
    if row.get("schema") != DATASET_ROW_SCHEMA:
        raise ValueError(f"unsupported JSONL row schema: {row.get('schema')!r}")
    fingerprint = str(row["workload_fingerprint"])
    lowering = str(row["lowering_contract"])
    baseline = _dataset_descriptor_reference(
        inline=row.get("baseline_descriptor"),
        path=row.get("baseline_descriptor_npz"),
        mapping_id=str(row["baseline_mapping_id"]),
        workload_fingerprint=fingerprint,
        lowering_contract=lowering,
        base_dir=base_dir,
        artifact_root=artifact_root,
    )
    candidate = _dataset_descriptor_reference(
        inline=row.get("descriptor"),
        path=row.get("descriptor_npz"),
        mapping_id=str(row["mapping_id"]),
        workload_fingerprint=fingerprint,
        lowering_contract=lowering,
        base_dir=base_dir,
        artifact_root=artifact_root,
    )
    baseline_ms = _optional_positive_float(
        row.get("baseline_latency_ms"), "baseline_latency_ms"
    )
    return EvaluationCase(
        baseline=baseline,
        candidate=candidate,
        baseline_time_ns=(baseline_ms * 1_000_000.0 if baseline_ms else None),
        case_id=str(row.get("mapping_id", "candidate")),
    )


def _dataset_descriptor_reference(
    *,
    inline: object,
    path: object,
    mapping_id: str,
    workload_fingerprint: str,
    lowering_contract: str,
    base_dir: Path,
    artifact_root: Path | None,
) -> DescriptorReference:
    common = {
        "mapping_id": mapping_id,
        "workload_fingerprint": workload_fingerprint,
        "lowering_contract": lowering_contract,
    }
    if inline is not None:
        return DescriptorReference(inline=_as_mapping(inline, "inline descriptor"), **common)
    if path is None:
        raise ValueError("dataset row has neither inline nor NPZ descriptor")
    return DescriptorReference(
        path=_resolve_path(Path(str(path)), (), artifact_root, base_dir=base_dir),
        **common,
    )


def _descriptor_reference(
    payload: Mapping[str, Any],
    base_dir: Path,
    artifact_root: Path | None,
) -> DescriptorReference:
    common = {
        "mapping_id": _optional_string(payload.get("mapping_id")),
        "workload_fingerprint": _optional_string(
            payload.get("workload_fingerprint")
        ),
        "lowering_contract": _optional_string(payload.get("lowering_contract")),
    }
    if payload.get("inline") is not None:
        return DescriptorReference(
            inline=_as_mapping(payload["inline"], "inline descriptor"), **common
        )
    descriptor_path = payload.get("descriptor", payload.get("path"))
    if descriptor_path is None:
        raise ValueError("descriptor reference requires descriptor/path or inline")
    return DescriptorReference(
        path=_resolve_path(
            Path(str(descriptor_path)), (), artifact_root, base_dir=base_dir
        ),
        **common,
    )


def _arrays_from_npz(path: Path) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - evaluator artifact envs have NumPy
        raise RuntimeError("loading NPZ descriptors requires NumPy") from exc
    try:
        with np.load(path, allow_pickle=False) as ledger:
            arrays = {
                "N_lre": ledger["N_lre"],
                "R_dispatch_lsd": ledger["R_dispatch_lsd"],
                "R_combine_lsd": ledger["R_combine_lsd"],
            }
            if "resident_slots_lr" in ledger.files:
                arrays["resident_slots_lr"] = ledger["resident_slots_lr"]
            return arrays
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"cannot load N/R descriptor {path}: {exc}") from exc


def _arrays_from_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    aliases = {
        "N_lre": ("N_lre", "assignments_lre"),
        "R_dispatch_lsd": ("R_dispatch_lsd", "dispatch_rows_lsd"),
        "R_combine_lsd": ("R_combine_lsd", "combine_rows_lsd"),
    }
    output: dict[str, Any] = {}
    for canonical, names in aliases.items():
        for name in names:
            if name in payload:
                output[canonical] = payload[name]
                break
        else:
            raise ValueError(f"inline descriptor lacks {canonical}")
    for name in ("resident_slots_lr", "E_resident_lr"):
        if name in payload:
            output["resident_slots_lr"] = payload[name]
            break
    return output


def _mapping_identity(payload: Mapping[str, Any]) -> str | None:
    direct = _optional_string(payload.get("mapping_id"))
    if direct:
        return direct
    identity = payload.get("identity")
    if isinstance(identity, Mapping) and isinstance(identity.get("mapping"), Mapping):
        return _optional_string(identity["mapping"].get("array_sha256"))
    return None


def _workload_identity(payload: Mapping[str, Any]) -> str | None:
    direct = _optional_string(payload.get("workload_fingerprint"))
    if direct:
        return direct
    identity = payload.get("identity")
    if isinstance(identity, Mapping) and isinstance(identity.get("trace"), Mapping):
        return _optional_string(identity["trace"].get("selected_step_array_sha256"))
    return None


def _lowering_contract(payload: Mapping[str, Any]) -> str | None:
    direct = _optional_string(payload.get("lowering_contract"))
    if direct:
        return direct
    config = payload.get("configuration")
    if isinstance(config, Mapping):
        backend = config.get("backend_contract_id")
        if backend == "legacy-destination-coalesced-a2a-v1":
            return "legacy_destination_coalesced_a2a_v0"
        return _optional_string(backend)
    return None


def _resolve_profile_reference(
    value: object, base_dir: Path, artifact_root: Path | None
) -> str | Mapping[str, Any] | None:
    if value is None or isinstance(value, Mapping):
        return value
    text = str(value)
    if not text.endswith(".json"):
        return text
    return str(
        _resolve_path(Path(text), (), artifact_root, base_dir=base_dir)
    )


def _resolve_path(
    path: Path,
    alternates: Sequence[Path],
    artifact_root: Path | None,
    *,
    base_dir: Path | None = None,
) -> Path:
    if path.is_absolute():
        candidates: list[Path] = [path]
    else:
        candidates = []
        if base_dir is not None:
            candidates.append(base_dir / path)
        if artifact_root is not None:
            candidates.append(Path(artifact_root) / path)
        candidates.append(Path.cwd() / path)
    candidates.extend(alternates)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    rendered = ", ".join(str(candidate) for candidate in candidates)
    raise ValueError(f"artifact does not exist; tried: {rendered}")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        return _as_mapping(
            json.loads(path.read_text(encoding="utf-8")), f"descriptor {path}"
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load descriptor JSON {path}: {exc}") from exc


def _as_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _optional_string(value: object) -> str | None:
    return str(value) if value not in (None, "") else None


def _optional_positive_float(value: object, label: str) -> float | None:
    if value in (None, ""):
        return None
    number = float(value)
    if number <= 0:
        raise ValueError(f"{label} must be > 0")
    return number
