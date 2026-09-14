"""``TileId`` and ``Link`` value types — the smallest topology primitives."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TileId:
    die_id: int
    row: int
    col: int


@dataclass(frozen=True, slots=True)
class Link:
    a: TileId
    b: TileId
    inter_die: bool
    bw_gbps: float
