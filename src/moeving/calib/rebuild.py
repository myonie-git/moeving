"""Re-derive the packaged card profiles from the shipped calibration data.

``calib/data/ffn`` holds the raw measurements of every shipped card, the
pinned wave fits actually used by the paper (``wave_fit_pinned.json``) and the
reviewed calibration scope (``scope.json``).  :func:`rebuild_card_profiles`
joins them into ``profiles/cards/<card>.json`` exactly as the evaluator ships
them, so the packaged profiles are reproducible from data alone.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from moeving.calib.compute.export import build_card_profile, write_profile
from moeving.calib.compute.shapes import DEFAULT_SHAPES, Shape, load_shapes

CARDS_SCHEMA = "moeving-ffn-cards-v1"
SCOPE_SCHEMA = "moeving-ffn-scope-v1"


def default_data_dir() -> Path:
    """``<repo>/calib/data/ffn`` when running from a checkout."""

    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "calib" / "data" / "ffn"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("calib/data/ffn not found; pass --data explicitly")


def default_profile_dir() -> Path:
    from moeving.evaluator.compute.fused_wave import CARD_PROFILE_DIR

    return CARD_PROFILE_DIR


def receipts_for(receipts_dir: Path, *tags: str) -> list[Path]:
    """Receipts whose file name starts with one of ``tags`` (case-insensitive)."""

    if not receipts_dir.is_dir():
        return []
    wanted = tuple(tag.upper() for tag in tags if tag)
    out = []
    for path in sorted(receipts_dir.iterdir()):
        name = path.name.upper()
        if any(name.startswith(tag + "_") or name.endswith("_" + tag + ".TXT") for tag in wanted):
            out.append(path)
    return out


def rebuild_card_profiles(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    *,
    cards: Iterable[str] | None = None,
    write: bool = True,
) -> dict[str, dict]:
    """Return ``{card: profile}``; write ``<out_dir>/<card>.json`` when ``write``."""

    data = Path(data_dir) if data_dir is not None else default_data_dir()
    out = Path(out_dir) if out_dir is not None else default_profile_dir()
    cards_blob = json.loads((data / "cards.json").read_text(encoding="utf-8"))
    if cards_blob.get("schema") != CARDS_SCHEMA:
        raise ValueError(f"unsupported cards schema {cards_blob.get('schema')!r}")
    scope = json.loads((data / "scope.json").read_text(encoding="utf-8"))
    if scope.get("schema") != SCOPE_SCHEMA:
        raise ValueError(f"unsupported scope schema {scope.get('schema')!r}")
    pinned = json.loads((data / "wave_fit_pinned.json").read_text(encoding="utf-8"))
    shapes: tuple[Shape, ...] = load_shapes(data / "shapes.json") if (data / "shapes.json").is_file() else DEFAULT_SHAPES
    selected = list(cards) if cards is not None else list(cards_blob["cards"])
    profiles: dict[str, dict] = {}
    for card in selected:
        meta = cards_blob["cards"][card]
        wave_card = pinned["cards"][card]
        card_scope = scope["cards"].get(card, {})
        profile = build_card_profile(
            card=card,
            wave_card=wave_card,
            results=data / "results",
            shapes=shapes,
            calibrated=card_scope.get("calibrated"),
            aliases=scope.get("aliases", {}),
            receipts=receipts_for(data / "receipts", meta["data_tag"], meta.get("dense_tag", "")),
            stack=pinned.get("stack", "") or None or "vLLM 0.18.0 / torch 2.10.0+cu128 / CUDA 12.8 / triton 3.6.0 (frozen image)",
            extra_provenance={"dense_tag": meta.get("dense_tag", meta["data_tag"]), "pinned_fit": "wave_fit_pinned.json"},
        )
        profiles[card] = profile
        if write:
            write_profile(out / f"{card}.json", profile)
    return profiles


__all__ = ["default_data_dir", "default_profile_dir", "rebuild_card_profiles", "receipts_for"]
