"""Shared, framework-neutral experiment contract.

The physical-to-logical map is the source of truth everywhere in this
package.  Physical slots are contiguous by rank, so changing a map changes the
rank that owns a logical expert without changing the communication or kernel
implementation selected for a matrix cell.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "moe-framework-compare-v1"
COMMON_DEEPEP_COMMIT = "567632d"
CELL_RUNTIME_FILES = (
    "agrs_transport.py",
    "bench.py",
    "contract.py",
    "core_backends.py",
    "deepep_transport.py",
)


class Framework(str, Enum):
    VLLM = "vllm"
    SGLANG = "sglang"


class Collective(str, Enum):
    ALLREDUCE = "allreduce"
    AGRS = "agrs"
    DEEPEP = "deepep"


@dataclass(frozen=True)
class ExperimentCell:
    framework: Framework
    collective: Collective

    @property
    def name(self) -> str:
        return f"{self.framework.value}-{self.collective.value}"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    layers: int
    experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    trace_layer_start: int = 0
    trace_layers: int | None = None
    shared_experts_ignored: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES = {
    "qwen30b": ModelProfile(
        name="qwen30b",
        layers=48,
        experts=128,
        top_k=8,
        hidden_size=2048,
        intermediate_size=768,
        trace_layers=48,
    ),
    "qwen235b": ModelProfile(
        name="qwen235b",
        layers=94,
        experts=128,
        top_k=8,
        hidden_size=4096,
        intermediate_size=1536,
        trace_layers=94,
    ),
    "deepseek671b": ModelProfile(
        name="deepseek671b",
        layers=58,
        experts=256,
        top_k=8,
        hidden_size=7168,
        intermediate_size=2048,
        trace_layer_start=3,
        trace_layers=61,
        shared_experts_ignored=1,
    ),
}


def get_profile(name: str) -> ModelProfile:
    try:
        return PROFILES[name]
    except KeyError as error:
        raise ValueError(
            f"unknown profile {name!r}; choose one of {', '.join(sorted(PROFILES))}"
        ) from error


def build_matrix(
    collectives: Iterable[Collective] | None = None,
) -> tuple[ExperimentCell, ...]:
    """Return the stable framework-by-execution-mode matrix order."""
    selected = tuple(Collective if collectives is None else collectives)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("collectives must be nonempty and unique")
    return tuple(
        ExperimentCell(framework, collective)
        for framework in (Framework.VLLM, Framework.SGLANG)
        for collective in selected
    )


def build_four_way_matrix() -> tuple[ExperimentCell, ...]:
    """Return the historical R-AR/S-A2A matrix for legacy artifacts."""
    return build_matrix((Collective.ALLREDUCE, Collective.DEEPEP))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_bundle_sha256() -> str:
    root = Path(__file__).resolve().parent
    return canonical_sha256(
        {relative: sha256_file(root / relative) for relative in CELL_RUNTIME_FILES}
    )


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )


def atomic_write_json(path: Path, value: Any, *, indent: int = 2) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            indent=indent,
            sort_keys=True,
        )
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_mapping(mapping: np.ndarray, profile: ModelProfile) -> np.ndarray:
    array = np.asarray(mapping)
    if array.shape != (profile.layers, profile.experts):
        raise ValueError(f"map shape {array.shape} != {(profile.layers, profile.experts)}")
    if array.dtype.kind not in "iu":
        raise ValueError(f"map must be integer, got {array.dtype}")
    expected = np.arange(profile.experts)
    for layer, row in enumerate(array):
        if not np.array_equal(np.sort(row), expected):
            raise ValueError(f"map layer {layer} is not a permutation")
    return np.ascontiguousarray(array, dtype=np.int32)


def inverse_mapping(physical_to_logical: np.ndarray) -> np.ndarray:
    mapping = np.asarray(physical_to_logical)
    if mapping.ndim != 2:
        raise ValueError("mapping must have [layer, physical_expert] axes")
    layers, experts = mapping.shape
    inverse = np.empty((layers, experts), dtype=np.int32)
    slots = np.arange(experts, dtype=np.int32)
    for layer in range(layers):
        if not np.array_equal(np.sort(mapping[layer]), slots):
            raise ValueError(f"mapping layer {layer} is not a permutation")
        inverse[layer, mapping[layer]] = slots
    return inverse


def localize_physical_routes(
    physical_routes: np.ndarray,
    *,
    rank: int,
    world_size: int,
    experts: int,
) -> np.ndarray:
    if experts % world_size:
        raise ValueError("expert count must divide world size")
    if not 0 <= rank < world_size:
        raise ValueError("rank is outside world")
    routes = np.asarray(physical_routes)
    if routes.dtype.kind not in "iu":
        raise ValueError("physical routes must be integer")
    per_rank = experts // world_size
    begin = rank * per_rank
    end = begin + per_rank
    result = np.full(routes.shape, -1, dtype=np.int32)
    owned = (routes >= begin) & (routes < end)
    result[owned] = routes[owned] - begin
    return result


@dataclass(frozen=True)
class MapSet:
    names: tuple[str, ...]
    mappings: dict[str, np.ndarray]
    inverses: dict[str, np.ndarray]
    file_sha256: dict[str, str]
    array_sha256: dict[str, str]
    set_sha256: str


def load_map_set(
    directory: Path,
    arms: Iterable[str],
    profile: ModelProfile,
) -> MapSet:
    names = tuple(arms)
    if not names or len(set(names)) != len(names):
        raise ValueError("arm names must be nonempty and unique")
    if "A" not in names or "Acontrol" not in names:
        raise ValueError("map set must include A and Acontrol")
    directory = Path(directory).resolve()
    mappings: dict[str, np.ndarray] = {}
    inverses: dict[str, np.ndarray] = {}
    file_hashes: dict[str, str] = {}
    array_hashes: dict[str, str] = {}
    for name in names:
        path = directory / f"{name}.npy"
        if not path.is_file():
            raise ValueError(f"missing map for {name}: {path}")
        mapping = validate_mapping(np.load(path, allow_pickle=False), profile)
        mappings[name] = mapping
        inverses[name] = inverse_mapping(mapping)
        file_hashes[name] = sha256_file(path)
        array_hashes[name] = sha256_bytes(mapping.tobytes())
    if not np.array_equal(mappings["A"], mappings["Acontrol"]):
        raise ValueError("A and Acontrol must be byte-equivalent maps")
    identity = np.tile(np.arange(profile.experts, dtype=np.int32), (profile.layers, 1))
    if not np.array_equal(mappings["A"], identity):
        raise ValueError("A must be the identity physical-to-logical map")
    set_hash = canonical_sha256(
        {"profile": profile.to_dict(), "arms": array_hashes, "order": names}
    )
    return MapSet(
        names=names,
        mappings=mappings,
        inverses=inverses,
        file_sha256=file_hashes,
        array_sha256=array_hashes,
        set_sha256=set_hash,
    )


def write_sglang_map(mapping: np.ndarray, output: Path) -> dict[str, Any]:
    array = np.ascontiguousarray(mapping, dtype=np.int32)
    if array.ndim != 2:
        raise ValueError("SGLang mapping must have [layer, physical_expert] axes")
    payload = {"physical_to_logical_map": array.tolist()}
    atomic_write_json(output, payload)
    return {
        "path": str(Path(output).resolve()),
        "shape": list(array.shape),
        "array_sha256": sha256_bytes(array.tobytes()),
        "file_sha256": sha256_file(Path(output)),
    }
