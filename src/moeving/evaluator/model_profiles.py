"""Load versioned MoE model profiles (shape only; platforms live in :mod:`moeving.evaluator.platform`).

The evaluator core intentionally has no model-name branches.  This module is
the small configuration seam that turns either a built-in convenience alias
or a JSON document into the existing architecture-neutral objects.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from moeving.evaluator.model import MoEModelSpec

MODEL_PROFILE_SCHEMA = "routeweaver-moe-model-profile-v1"


_BUILTIN_MODELS: dict[str, dict[str, Any]] = {
    "qwen30b": {
        "schema": MODEL_PROFILE_SCHEMA,
        "name": "qwen3-30b-a3b",
        "num_layers": 48,
        "num_experts": 128,
        "top_k": 8,
        "hidden_size": 2048,
        "intermediate_size": 768,
        "activation_dtype_bytes": 2,
        "weight_dtype_bytes": 2,
        "output_dtype_bytes": 2,
    },
    "qwen235b": {
        "schema": MODEL_PROFILE_SCHEMA,
        "name": "qwen3-235b-a22b",
        "num_layers": 94,
        "num_experts": 128,
        "top_k": 8,
        "hidden_size": 4096,
        "intermediate_size": 1536,
        "activation_dtype_bytes": 2,
        "weight_dtype_bytes": 2,
        "output_dtype_bytes": 2,
    },
    "deepseek671b": {
        "schema": MODEL_PROFILE_SCHEMA,
        "name": "deepseek-r1-671b",
        "num_layers": 58,
        "num_experts": 256,
        "top_k": 8,
        "hidden_size": 7168,
        "intermediate_size": 2048,
        "activation_dtype_bytes": 2,
        "weight_dtype_bytes": 2,
        "output_dtype_bytes": 2,
    },
}

_MODEL_ALIASES = {
    "qwen3-30b-a3b": "qwen30b",
    "qwen3_30b_a3b": "qwen30b",
    "qwen3-235b-a22b": "qwen235b",
    "qwen3_235b_a22b": "qwen235b",
    "deepseek-r1": "deepseek671b",
    "deepseek_r1": "deepseek671b",
    "deepseek-671b": "deepseek671b",
}


MODEL_PROFILE_DIR = Path(__file__).with_name("profiles") / "models"


def model_id_for_name(name: str) -> str | None:
    """Map a model *name* (``MoEModelSpec.name``) back to its short profile id."""

    key = str(name).lower()
    for model_id, payload in _BUILTIN_MODELS.items():
        if str(payload["name"]).lower() == key or model_id == key:
            return model_id
    if key in _MODEL_ALIASES:
        return _MODEL_ALIASES[key]
    for path in sorted(MODEL_PROFILE_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(payload.get("name", "")).lower() == key or path.stem == key:
            return path.stem
    return None


def builtin_model_profiles() -> tuple[str, ...]:
    """Return the stable short names accepted by :func:`load_model_profile`."""

    return tuple(sorted(_BUILTIN_MODELS))


def load_model_profile(
    profile: str | Path | Mapping[str, Any],
) -> MoEModelSpec:
    """Load a homogeneous SwiGLU MoE model profile.

    ``profile`` may be one of the built-in aliases, a JSON path, or an already
    decoded mapping.  JSON profiles use byte widths rather than framework
    dtype names so the evaluator stays independent of PyTorch/vLLM/SGLang.
    """

    if isinstance(profile, str) and (MODEL_PROFILE_DIR / f"{profile}.json").is_file():
        profile = MODEL_PROFILE_DIR / f"{profile}.json"
    payload = _profile_payload(profile, aliases=True)
    if payload.get("schema", MODEL_PROFILE_SCHEMA) != MODEL_PROFILE_SCHEMA:
        raise ValueError(f"unsupported model profile schema: {payload.get('schema')!r}")
    required = (
        "name",
        "num_layers",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
    )
    _require_fields(payload, required, "model profile")
    return MoEModelSpec.swiglu(
        name=str(payload["name"]),
        num_layers=int(payload["num_layers"]),
        num_experts=int(payload["num_experts"]),
        top_k=int(payload["top_k"]),
        hidden_size=int(payload["hidden_size"]),
        intermediate_size=int(payload["intermediate_size"]),
        activation_dtype_bytes=int(payload.get("activation_dtype_bytes", 2)),
        weight_dtype_bytes=int(payload.get("weight_dtype_bytes", 2)),
        output_dtype_bytes=int(payload.get("output_dtype_bytes", 2)),
    )


def _profile_payload(
    profile: str | Path | Mapping[str, Any],
    *,
    aliases: bool,
) -> dict[str, Any]:
    if isinstance(profile, Mapping):
        return dict(profile)
    text = str(profile)
    if aliases:
        key = _MODEL_ALIASES.get(text.lower(), text.lower())
        if key in _BUILTIN_MODELS:
            return dict(_BUILTIN_MODELS[key])
    path = Path(profile)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if aliases:
            choices = ", ".join(builtin_model_profiles())
            raise ValueError(
                f"unknown model profile {text!r}; use one of {choices} or a JSON path"
            ) from exc
        raise ValueError(f"cannot load platform profile {path}: {exc}") from exc
    return _mapping(payload, f"profile {path}")


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _require_fields(
    payload: Mapping[str, Any], fields: tuple[str, ...], label: str
) -> None:
    missing = [field for field in fields if field not in payload]
    if missing:
        raise ValueError(f"{label} lacks required fields: {', '.join(missing)}")
