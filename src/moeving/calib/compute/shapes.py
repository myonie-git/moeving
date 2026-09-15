"""Expert shapes: the FFN geometries a compute campaign measures.

A *shape* is ``(hidden, inter, experts, topk)``: the expert weight geometry
plus the router top-k the per-row stages (id tensor, activation, sum, align)
scale with.  The evaluator matches a served model to a calibrated shape by the
``(hidden, inter, topk)`` signature, so any model with the same signature can
use the profile.  The registry below lists the shapes of the shipped
calibrations; a campaign can add its own with ``--shape name:h:i:E:k``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

SHAPES_SCHEMA = "moeving-ffn-shapes-v1"


@dataclass(frozen=True, slots=True)
class Shape:
    name: str
    hidden: int
    inter: int
    experts: int
    topk: int

    @property
    def signature(self) -> tuple[int, int, int]:
        return (self.hidden, self.inter, self.topk)

    def as_dict(self) -> dict[str, int]:
        return {"hidden": self.hidden, "inter": self.inter, "experts": self.experts, "topk": self.topk}


# Order matters: the fitter iterates shapes in registry order and the pinned
# fits were produced in exactly this order.
DEFAULT_SHAPES: tuple[Shape, ...] = (
    Shape("qwen235b", 4096, 1536, 128, 8),
    Shape("qwen30b", 2048, 768, 128, 8),
    Shape("dsv4flash", 4096, 2048, 256, 8),
    Shape("dsv4pro", 7168, 3072, 256, 8),
    Shape("ds671b", 7168, 2048, 256, 8),
    Shape("dsv4flash_tk6", 4096, 2048, 256, 6),
    Shape("dsv4pro_tk6", 7168, 3072, 256, 6),
)


def parse_shape(spec: str) -> Shape:
    """``name:hidden:inter:experts:topk`` -> :class:`Shape`."""

    parts = spec.split(":")
    if len(parts) != 5:
        raise ValueError(f"shape spec must be name:hidden:inter:experts:topk, got {spec!r}")
    name = parts[0].strip().lower()
    if not name:
        raise ValueError("shape name must not be empty")
    hidden, inter, experts, topk = (int(p) for p in parts[1:])
    if min(hidden, inter, experts, topk) <= 0:
        raise ValueError(f"shape dimensions must be positive: {spec!r}")
    return Shape(name, hidden, inter, experts, topk)


def shapes_from_mapping(payload: Mapping[str, Mapping[str, int]]) -> tuple[Shape, ...]:
    return tuple(
        Shape(str(name), int(v["hidden"]), int(v["inter"]), int(v["experts"]), int(v["topk"]))
        for name, v in payload.items()
    )


def load_shapes(path: str | Path) -> tuple[Shape, ...]:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    if blob.get("schema") != SHAPES_SCHEMA:
        raise ValueError(f"unsupported shapes schema {blob.get('schema')!r}")
    return shapes_from_mapping(blob["shapes"])


def write_shapes(path: str | Path, shapes: Iterable[Shape]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SHAPES_SCHEMA, "shapes": {s.name: s.as_dict() for s in shapes}}
    target.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return target


def shape_table(shapes: Iterable[Shape]) -> dict[str, Shape]:
    table: dict[str, Shape] = {}
    for shape in shapes:
        if shape.name in table:
            raise ValueError(f"duplicate shape {shape.name!r}")
        table[shape.name] = shape
    return table


__all__ = [
    "DEFAULT_SHAPES",
    "SHAPES_SCHEMA",
    "Shape",
    "load_shapes",
    "parse_shape",
    "shape_table",
    "shapes_from_mapping",
    "write_shapes",
]
