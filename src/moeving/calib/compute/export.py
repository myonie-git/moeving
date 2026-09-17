"""Export one card's calibration as the compact profile the evaluator loads.

The fitter keeps selector rows (config-selector bands per resident-expert
bucket), measured Triton configurations and the wave calibration in separate
files.  Runtime evaluation only needs their deterministic join, so this module
emits one self-contained JSON per card with schema
``fused018_wave_rank_profile_v1`` (``moeving.evaluator.compute.fused_wave``).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from moeving.calib.compute.fit_wave import DEFAULT_STACK, PROTOCOL, WAVE_CONVENTION
from moeving.calib.compute.pool import pool_paths, pool_rows
from moeving.calib.compute.shapes import DEFAULT_SHAPES, Shape, shape_table

PROFILE_SCHEMA = "fused018_wave_rank_profile_v1"
PROTOCOL_SCOPE_NOTE = (
    "The measurement procedure is identical across cards; each card's venue, "
    "software stack and raw files are bound by its calibration_provenance block."
)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_config(config: Mapping[str, Any]) -> str:
    return json.dumps(dict(config), sort_keys=True, separators=(",", ":"))


def _validated_config_key(row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    try:
        keyed_config = json.loads(row["config_key"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Wave row must contain a valid JSON config_key") from exc
    if not isinstance(keyed_config, dict) or keyed_config != row.get("config"):
        raise ValueError("Wave row config_key does not match its full config")
    return _canonical_config(keyed_config), keyed_config


def compact_wave_shape(shape_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Fold the fitter's per-op config table into ``configs[config_key][op]``."""

    configs: dict[str, dict[str, Any]] = {}
    for row in shape_payload["config_table"]:
        key, config = _validated_config_key(row)
        wave_identified = row.get("wave_identified")
        if not isinstance(wave_identified, bool):
            raise ValueError("Wave row wave_identified must be a boolean")
        entry = configs.setdefault(key, {"config": config})
        entry[str(row["op_name"])] = {
            "resident_ctas_per_sm": int(row["resident_ctas_per_sm"]),
            "ns_per_wave": float(row["ns_per_wave"]),
            "n_cells": int(row["n_cells"]),
            "wave_identified": wave_identified,
        }
        if "occupancy_identified" in row:  # fresh fits carry the flag; pinned research fits predate it
            entry[str(row["op_name"])]["occupancy_identified"] = bool(row["occupancy_identified"])
    for key, entry in configs.items():
        if "w13" not in entry or "w2" not in entry:
            raise ValueError(f"incomplete Wave calibration for config {key}")
    return {
        "configs": configs,
        "gemm_floor": shape_payload["gemm_floor"],
        "overhead": shape_payload["overhead"],
        "validation": shape_payload.get("validation", {}),
    }


def selectors_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    selectors: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for row in rows:
        selectors[str(row["shape"])][str(int(row["elocal"]))] = row["bands"]
    return dict(selectors)


def calibrated_scope(selectors: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> dict[str, int]:
    """Scope implied by the selector tables alone (largest bucket / row band)."""

    return {
        "k_max": max(int(bucket) for shape in selectors.values() for bucket in shape),
        "sum_tokens_max": max(int(band["rows_hi"]) for shape in selectors.values() for bands in shape.values() for band in bands),
    }


def build_card_profile(
    *,
    card: str,
    wave_card: Mapping[str, Any],
    results: str | Path,
    shapes: Sequence[Shape] = DEFAULT_SHAPES,
    calibrated: Mapping[str, Any] | None = None,
    aliases: Mapping[str, str] | None = None,
    receipts: Sequence[str | Path] = (),
    stack: str = DEFAULT_STACK,
    extra_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Join one fitted card block with its selector tables into a compact profile.

    ``wave_card`` is the ``cards[<card>]`` block of the v2 wave-fit JSON (as
    produced by :func:`moeving.calib.compute.fit_wave.fit_card`); ``results``
    is the campaign results directory whose pooled ``cfg`` rows supply the
    selector bands; ``calibrated`` overrides the scope derived from the
    selectors (the shipped cards carry reviewed ``k_max`` decisions).
    """

    results = Path(results)
    table = shape_table(shapes)
    data_tag = str(wave_card.get("data_tag", card))
    selector_rows = pool_rows(results, data_tag, "cfg")
    selector_files = [path for path, _family in pool_paths(results, data_tag, "cfg")]
    if not selector_files:
        raise ValueError(f"no selector (cfg) files for data tag {data_tag!r} under {results}")
    selectors = selectors_from_rows(selector_rows)

    source_files: dict[str, str] = {}
    for path in selector_files:
        source_files[path.name] = sha256_file(path)
    manifest = results / f"{data_tag}fused018_pool.json"
    if manifest.is_file():
        source_files[manifest.name] = sha256_file(manifest)
    receipt_records = []
    for receipt in receipts:
        receipt = Path(receipt)
        if receipt.is_file():
            digest = sha256_file(receipt)
            source_files[receipt.name] = digest
            receipt_records.append({"file": receipt.name, "sha256": digest})

    profile_shapes: dict[str, dict[str, Any]] = {}
    for shape, wave_shape in wave_card["shapes"].items():
        if shape not in table:
            raise ValueError(f"fitted shape {shape!r} is not in the shape registry")
        if shape not in selectors:
            raise ValueError(f"no selector bands for shape {shape!r} in data tag {data_tag!r}")
        compact = compact_wave_shape(wave_shape)
        geometry = table[shape]
        compact.update(
            {
                "hidden": geometry.hidden,
                "inter": geometry.inter,
                "topk": int(wave_shape.get("topk", geometry.topk)),
                "selectors": selectors[shape],
            }
        )
        profile_shapes[shape] = compact

    scope = dict(calibrated) if calibrated is not None else calibrated_scope(selectors)
    provenance: dict[str, Any] = {
        "protocol_reference": "top-level protocol",
        "data_tag": data_tag,
        "venue": wave_card.get("venue"),
        "selector_files": [path.name for path in selector_files],
        "receipts": receipt_records,
    }
    if extra_provenance:
        provenance.update(dict(extra_provenance))
    return {
        "schema_version": PROFILE_SCHEMA,
        "formula_id": "fused018_wave",
        "dtype": "bf16",
        "aliases": dict(aliases or {}),
        "wave_convention": WAVE_CONVENTION,
        "protocol": PROTOCOL,
        "protocol_scope_note": PROTOCOL_SCOPE_NOTE,
        "runtime_stack": stack,
        "source": {
            "repository": "moeving/calib/data/ffn",
            "files_sha256": source_files,
            "node_provenance": (
                "Wave calibration fitted per card on the uniform fit cells of the "
                "main, ratio and K64 campaigns; ragged, ratio and resident cells are "
                "holdouts.  Selector bands measured per (shape, resident experts)."
            ),
        },
        "cards": {
            card: {
                "gpu": wave_card["gpu"],
                "sm": int(wave_card["sm"]),
                "data_tag": data_tag,
                "tail_discount": wave_card["tail_discount"],
                "calibrated": scope,
                "calibration_provenance": provenance,
                "shapes": profile_shapes,
            }
        },
    }


def write_profile(path: str | Path, profile: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


__all__ = [
    "PROFILE_SCHEMA",
    "build_card_profile",
    "calibrated_scope",
    "compact_wave_shape",
    "selectors_from_rows",
    "sha256_file",
    "write_profile",
]
