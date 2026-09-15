"""Calibrated FUSED018 Wave prediction for one rank-local Expert Core.

This is the runtime form of the vLLM 0.18 grouped/fused Wave model.  It uses
the measured Triton config selector and counts discrete W13/W2 CTA waves; it
does not fall back to the older Smooth pooled-bandwidth approximation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

__all__ = [
    "CARD_PROFILE_DIR",
    "load_wave_profile",
    "card_profile_path",
    "resolve_profile_path",
    "WAVE_PROFILE_SCHEMA",
    "FusedVllm018WavePrediction",
    "predict_fused_vllm018_wave_rank",
    "wave_profile_sha256",
]


WAVE_PROFILE_SCHEMA = "fused018_wave_rank_profile_v1"
CARD_PROFILE_DIR = Path(__file__).resolve().parents[1] / "profiles" / "cards"


def card_profile_path(card: str) -> Path:
    """Packaged ``profiles/cards/<card>.json`` for a calibrated card id."""

    key = str(card).strip().lower()
    path = CARD_PROFILE_DIR / f"{key}.json"
    if not path.is_file():
        available = sorted(p.stem for p in CARD_PROFILE_DIR.glob("*.json"))
        raise ValueError(f"no packaged card profile for {card!r}; available: {available}")
    return path


def resolve_profile_path(value: str | Path, *, base_dir: str | Path | None = None) -> Path:
    """Resolve a profile reference: absolute, packaged-relative, or relative to ``base_dir``."""

    raw = Path(value)
    candidates = [raw] if raw.is_absolute() else [
        CARD_PROFILE_DIR.parent / raw,
        *( [Path(base_dir) / raw] if base_dir is not None else [] ),
        raw,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"profile not found: {value}")


@dataclass(frozen=True)
class FusedVllm018WavePrediction:
    service_ns: float
    card: str
    shape: str
    dtype: str
    expert_token_counts: tuple[int, ...]
    k_experts: int
    sum_tokens: int
    rows: int
    resident_slots: int
    k_bucket: int
    config: Mapping[str, object]
    requested_config: Mapping[str, object]
    selector_config_exact: bool
    block_m: int
    block_n: int
    tiles: int
    ctas_w13: int
    ctas_w2: int
    capacity_ctas: int
    waves_w13: float
    waves_w2: float
    wave_identified_w13: bool
    wave_identified_w2: bool
    wave_identified: bool
    wave_ns: float
    gemm_floor_ns: float
    overhead_ns: float
    extrapolated: bool
    formula_id: str
    profile_schema: str
    profile_path: str
    profile_sha256: str
    source_files_sha256: Mapping[str, str]
    runtime_stack: str


@lru_cache(maxsize=4)
def _load_profile(path: str) -> dict:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    if blob.get("schema_version") != WAVE_PROFILE_SCHEMA:
        raise ValueError(
            f"unsupported FUSED018 Wave profile schema "
            f"{blob.get('schema_version')!r}"
        )
    return blob


def load_wave_profile(path: str | Path) -> dict:
    """Load (cached) a ``fused018_wave_rank_profile_v1`` JSON."""

    return _load_profile(str(Path(path).resolve()))


@lru_cache(maxsize=4)
def _profile_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wave_profile_sha256(path: str | Path) -> str:
    return _profile_sha256(str(Path(path).resolve()))


def _normalize_key(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string")
    return value.strip().lower()


def _normalize_count(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer count")
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be an integer count") from exc
    try:
        exact = value == count
    except Exception:
        exact = False
    if not exact:
        raise ValueError(f"{name} must be an integer count, got {value!r}")
    if count < 0:
        raise ValueError(f"{name} must be >= 0")
    return count


def _positive_counts(values: Iterable[object]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("expert_token_counts must be integer counts")
    try:
        raw = tuple(values)
    except TypeError as exc:
        raise TypeError("expert_token_counts must be iterable") from exc
    normalized = tuple(
        _normalize_count(value, f"expert_token_counts[{index}]")
        for index, value in enumerate(raw)
    )
    return tuple(value for value in normalized if value > 0)


def _selector_band(
    bands: Sequence[Mapping[str, object]],
    rows: int,
    *,
    allow_extrapolation: bool,
) -> Mapping[str, object]:
    for band in bands:
        if int(band["rows_lo"]) <= rows <= int(band["rows_hi"]):
            return band
    if allow_extrapolation and rows > int(bands[-1]["rows_hi"]):
        return bands[-1]
    raise ValueError(f"no FUSED018 Wave selector band covers rows={rows}")


def _effective_waves(
    ctas: int,
    capacity: int,
    *,
    g_min: float,
    q: float,
    eta: float,
) -> float:
    waves, remainder = divmod(ctas, capacity)
    result = float(waves)
    if remainder:
        phi = remainder / capacity
        result += (eta if waves == 0 else 1.0) * (
            g_min + (1.0 - g_min) * phi**q
        )
    return result


def _floor_ns(anchors: Sequence[Sequence[object]], k_experts: int) -> float:
    points = [(int(item[0]), float(item[1])) for item in anchors]
    if not points:
        return 0.0
    if k_experts <= points[0][0]:
        return points[0][1]
    if k_experts >= points[-1][0]:
        if len(points) == 1:
            return points[-1][1]
        (x0, y0), (x1, y1) = points[-2:]
        return y1 + (y1 - y0) * (k_experts - x1) / (x1 - x0)
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=True):
        if x0 <= k_experts <= x1:
            return y0 + (y1 - y0) * (k_experts - x0) / (x1 - x0)
    raise AssertionError("unreachable Wave floor interpolation")


def predict_fused_vllm018_wave_rank(
    card: str,
    shape: str,
    expert_token_counts: Iterable[object],
    dtype: str = "bf16",
    allow_extrapolation: bool = False,
    *,
    received_rows: int | None = None,
    resident_slots: int | None = None,
    profile: str | Path,
) -> FusedVllm018WavePrediction:
    """Predict one rank's fused Core using measured config-aware CTA waves."""

    profile_path = Path(profile).resolve()
    blob = _load_profile(str(profile_path))
    card_key = _normalize_key(card, "card")
    shape_input = _normalize_key(shape, "shape")
    dtype_key = _normalize_key(dtype, "dtype")
    if dtype_key != blob["dtype"]:
        raise ValueError(f"FUSED018 Wave is calibrated only for {blob['dtype']}")
    if card_key not in blob["cards"]:
        raise ValueError(f"unknown FUSED018 Wave card {card!r}")
    shape_key = blob.get("aliases", {}).get(shape_input, shape_input)
    card_profile = blob["cards"][card_key]
    if shape_key not in card_profile["shapes"]:
        raise ValueError(f"unknown FUSED018 Wave shape {shape!r} for {card_key}")

    counts = _positive_counts(expert_token_counts)
    k_experts = len(counts)
    sum_tokens = sum(counts)
    if received_rows is None:
        raise ValueError("received_rows is required; pass exact incoming Dispatch rows")
    if resident_slots is None:
        raise ValueError("resident_slots is required; pass exact physical expert slots")
    rows = _normalize_count(received_rows, "received_rows")
    slots = _normalize_count(resident_slots, "resident_slots")
    if slots < k_experts:
        raise ValueError(
            f"resident_slots={slots} cannot be smaller than active_experts={k_experts}"
        )

    common = {
        "card": card_key,
        "shape": shape_key,
        "dtype": dtype_key,
        "expert_token_counts": counts,
        "k_experts": k_experts,
        "sum_tokens": sum_tokens,
        "rows": rows,
        "resident_slots": slots,
        "formula_id": str(blob["formula_id"]),
        "profile_schema": str(blob["schema_version"]),
        "profile_path": str(profile_path),
        "profile_sha256": wave_profile_sha256(profile_path),
        "source_files_sha256": dict(blob["source"]["files_sha256"]),
        "runtime_stack": str(blob["runtime_stack"]),
    }
    if sum_tokens == 0:
        if rows != 0:
            raise ValueError("zero assignments require received_rows=0")
        return FusedVllm018WavePrediction(
            service_ns=0.0,
            k_bucket=0,
            config={},
            requested_config={},
            selector_config_exact=True,
            block_m=0,
            block_n=0,
            tiles=0,
            ctas_w13=0,
            ctas_w2=0,
            capacity_ctas=0,
            waves_w13=0.0,
            waves_w2=0.0,
            wave_identified_w13=True,
            wave_identified_w2=True,
            wave_identified=True,
            wave_ns=0.0,
            gemm_floor_ns=0.0,
            overhead_ns=0.0,
            extrapolated=False,
            **common,
        )
    if not 1 <= rows <= sum_tokens:
        raise ValueError(
            f"received_rows={rows} must be in [1, {sum_tokens}]"
        )

    calibration = card_profile["calibrated"]
    k_max = int(calibration["k_max"])
    assignments_max = int(calibration["sum_tokens_max"])
    extrapolated = (
        k_experts > k_max or slots > k_max or sum_tokens > assignments_max
    )
    if extrapolated and not allow_extrapolation:
        if max(k_experts, slots) > k_max:
            raise ValueError(
                f"active_experts={k_experts} or resident_slots={slots} "
                f"beyond calibrated K<= {k_max}"
            )
        raise ValueError(
            f"sum_tokens={sum_tokens} beyond calibrated <= {assignments_max}"
        )

    shape_profile = card_profile["shapes"][shape_key]
    buckets = sorted(int(value) for value in shape_profile["selectors"])
    eligible = [bucket for bucket in buckets if bucket <= slots]
    k_bucket = max(eligible) if eligible else buckets[0]
    selector = _selector_band(
        shape_profile["selectors"][str(k_bucket)],
        rows,
        allow_extrapolation=allow_extrapolation,
    )
    requested_config = dict(selector["cfg"])
    config = requested_config
    config_key = json.dumps(config, sort_keys=True, separators=(",", ":"))
    selector_config_exact = True
    try:
        wave_band = shape_profile["configs"][config_key]
    except KeyError:
        # A handful of selector intervals in the upstream handover name a
        # Triton config that has no fitted Wave row.  Stay in the Wave model:
        # use the nearest selector interval whose full config is calibrated,
        # and expose the approximation in metadata.  Never substitute Smooth.
        calibrated: list[tuple[int, Mapping[str, object], str]] = []
        for candidate in shape_profile["selectors"][str(k_bucket)]:
            candidate_config = dict(candidate["cfg"])
            candidate_key = json.dumps(
                candidate_config, sort_keys=True, separators=(",", ":")
            )
            if candidate_key not in shape_profile["configs"]:
                continue
            lo, hi = int(candidate["rows_lo"]), int(candidate["rows_hi"])
            distance = lo - rows if rows < lo else rows - hi if rows > hi else 0
            calibrated.append((distance, candidate_config, candidate_key))
        if not calibrated:
            raise ValueError(
                "selector bucket has no Wave calibration; Smooth fallback is forbidden"
            ) from None
        _, config, config_key = min(calibrated, key=lambda item: item[0])
        wave_band = shape_profile["configs"][config_key]
        selector_config_exact = False
        extrapolated = True

    block_m = int(config["BLOCK_SIZE_M"])
    block_n = int(config["BLOCK_SIZE_N"])
    tiles = sum(math.ceil(count / block_m) for count in counts)
    hidden = int(shape_profile["hidden"])
    intermediate = int(shape_profile["inter"])
    ctas_w13 = tiles * math.ceil(2 * intermediate / block_n)
    ctas_w2 = tiles * math.ceil(hidden / block_n)
    occupancy = int(wave_band["w13"]["resident_ctas_per_sm"])
    if occupancy != int(wave_band["w2"]["resident_ctas_per_sm"]):
        raise ValueError("FUSED018 Wave W13/W2 occupancy mismatch")
    capacity = int(card_profile["sm"]) * occupancy
    tail = card_profile["tail_discount"]
    wave_args = {
        "g_min": float(tail["g_min"]),
        "q": float(tail["q"]),
        "eta": float(tail["eta_w0"]),
    }
    waves_w13 = _effective_waves(ctas_w13, capacity, **wave_args)
    waves_w2 = _effective_waves(ctas_w2, capacity, **wave_args)
    wave_identified_w13 = bool(wave_band["w13"]["wave_identified"])
    wave_identified_w2 = bool(wave_band["w2"]["wave_identified"])
    wave_ns = (
        float(wave_band["w13"]["ns_per_wave"]) * waves_w13
        + float(wave_band["w2"]["ns_per_wave"]) * waves_w2
    )
    floor_ns = _floor_ns(
        shape_profile["gemm_floor"]["anchors_K_to_ns"], k_experts
    )
    overhead = shape_profile["overhead"]
    overhead_ns = float(overhead["a_ns"]) + float(overhead["b_ns_per_row"]) * rows
    return FusedVllm018WavePrediction(
        service_ns=max(wave_ns, floor_ns) + overhead_ns,
        k_bucket=k_bucket,
        config=config,
        requested_config=requested_config,
        selector_config_exact=selector_config_exact,
        block_m=block_m,
        block_n=block_n,
        tiles=tiles,
        ctas_w13=ctas_w13,
        ctas_w2=ctas_w2,
        capacity_ctas=capacity,
        waves_w13=waves_w13,
        waves_w2=waves_w2,
        wave_identified_w13=wave_identified_w13,
        wave_identified_w2=wave_identified_w2,
        wave_identified=wave_identified_w13 and wave_identified_w2,
        wave_ns=wave_ns,
        gemm_floor_ns=floor_ns,
        overhead_ns=overhead_ns,
        extrapolated=extrapolated,
        **common,
    )
