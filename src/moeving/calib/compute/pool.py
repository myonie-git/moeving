"""Curated measurement pool of one compute campaign.

Raw results JSONL files are append-only and never edited.  A campaign may
declare, once, in ``<tag>fused018_pool.json`` next to its results:

* ``drop`` rules: rows of a campaign file family (``main`` / ``ratio`` /
  ``k64``) that must not enter a calibration (a contaminated cell family);
* ``add`` rules: supplement files ``<prefix>_{time,cfg,kern}.jsonl`` pooled
  after the campaign files (they win duplicate keys) and tagged as one of the
  families so downstream filters see them.

No manifest means the raw files are used as they are.  The loader reproduces
the research-tree ``fused018_pool`` order exactly: main file, then the
``ratio`` and ``k64`` families, then supplements in manifest order.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

TAGS: tuple[str, ...] = ("ratio", "k64")
KINDS: tuple[str, ...] = ("time", "cfg", "kern")
_KEY_FIELDS = ("shape", "exp", "K", "A", "dist", "ratio", "elocal")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def manifest_path(results: str | Path, tag: str) -> Path:
    return Path(results) / f"{tag}fused018_pool.json"


def load_manifest(results: str | Path, tag: str) -> dict[str, Any] | None:
    path = manifest_path(results, tag)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    for rule in payload.get("drop", []):
        if rule.get("tag") not in ("main",) + TAGS:
            raise ValueError(f"{path}: drop.tag must be main/ratio/k64, got {rule.get('tag')!r}")
    for rule in payload.get("add", []):
        if not rule.get("prefix") or rule.get("tag") not in ("main",) + TAGS:
            raise ValueError(f"{path}: add needs prefix and tag in main/{TAGS}")
    return payload


def _fields(row: dict[str, Any]) -> dict[str, Any]:
    """Row fields for rule matching; profiler rows only carry the cell key."""

    fields = dict(row)
    key = row.get("key")
    if key and any(k not in row for k in _KEY_FIELDS):
        parts = str(key).replace("KERN:", "").split("|")
        if len(parts) == 7:
            shape, exp, k, a, dist, ratio, e = parts
            derived = {
                "shape": shape,
                "exp": exp,
                "K": int(k[1:]),
                "A": int(a[1:]),
                "dist": dist,
                "ratio": float(ratio[1:]),
                "elocal": int(e[1:]),
            }
            for name, value in derived.items():
                fields.setdefault(name, value)
    return fields


def _matches(row: dict[str, Any], where: dict[str, Any] | None) -> bool:
    fields = _fields(row)
    return all(fields.get(k) == v for k, v in (where or {}).items())


def pool_rows(
    results: str | Path,
    tag: str,
    kind: str,
    *,
    tags: Sequence[str] = TAGS,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Rows of one kind for a data tag, in the canonical pool order."""

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    results = Path(results)
    manifest = load_manifest(results, tag) or {}
    drops = manifest.get("drop", [])
    say = log or (lambda _s: None)

    def take(path: Path, family: str, apply_drops: bool = True) -> list[dict[str, Any]] | None:
        if not path.exists():
            return None
        rows = load_jsonl(path)
        for row in rows:
            row["_src"] = family
        for rule in drops if apply_drops else ():
            if rule["tag"] != family:
                continue
            before = len(rows)
            rows = [r for r in rows if not _matches(r, rule.get("where"))]
            say(f"drop {family} where {rule.get('where') or 'ALL'}: {before - len(rows)} rows ({rule.get('reason', '')})")
        return rows

    out = take(results / f"{tag}fused018_{kind}.jsonl", "main") or []
    for family in tags:
        rows = take(results / f"{tag}fused018_{family}_{kind}.jsonl", family)
        if rows:
            out += rows
    for rule in manifest.get("add", []):
        if rule["tag"] not in ("main",) + tuple(tags):
            continue
        rows = take(results / f"{rule['prefix']}_{kind}.jsonl", rule["tag"], apply_drops=False)
        if rows is None:
            say(f"add {rule['prefix']}: PENDING (file not present) ({rule.get('reason', '')})")
            continue
        say(f"add {rule['prefix']} as {rule['tag']}: {len(rows)} rows ({rule.get('reason', '')})")
        out += rows
    return out


def pool_paths(results: str | Path, tag: str, kind: str, *, tags: Sequence[str] = TAGS) -> list[tuple[Path, str]]:
    """The files :func:`pool_rows` consumes, in load order, as ``(path, family)``."""

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    results = Path(results)
    manifest = load_manifest(results, tag) or {}
    out: list[tuple[Path, str]] = []
    path = results / f"{tag}fused018_{kind}.jsonl"
    if path.exists():
        out.append((path, "main"))
    for family in tags:
        path = results / f"{tag}fused018_{family}_{kind}.jsonl"
        if path.exists():
            out.append((path, family))
    for rule in manifest.get("add", []):
        if rule["tag"] not in ("main",) + tuple(tags):
            continue
        path = results / f"{rule['prefix']}_{kind}.jsonl"
        if path.exists():
            out.append((path, rule["tag"]))
    return out


def dedupe_by_key(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Later rows win duplicate keys (the pool order is oldest first)."""

    table: dict[str, dict[str, Any]] = {}
    for row in rows:
        table[str(row["key"])] = row
    return list(table.values())


def write_manifest(
    results: str | Path,
    tag: str,
    *,
    add: Sequence[dict[str, Any]] = (),
    drop: Sequence[dict[str, Any]] = (),
    written: str | None = None,
) -> Path:
    """Write ``<tag>fused018_pool.json`` (used by the campaign runner)."""

    payload: dict[str, Any] = {"card": tag}
    if written:
        payload["written"] = written
    if drop:
        payload["drop"] = list(drop)
    if add:
        payload["add"] = list(add)
    path = manifest_path(results, tag)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    load_manifest(results, tag)
    return path


__all__ = [
    "KINDS",
    "TAGS",
    "dedupe_by_key",
    "load_jsonl",
    "load_manifest",
    "manifest_path",
    "pool_paths",
    "pool_rows",
    "write_manifest",
]
