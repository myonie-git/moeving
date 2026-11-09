"""Fit the NVLink endpoint model and write an evaluator-ready platform JSON.

CPU side of the NVLink chain.  Input: one or more microcalibration files
written by ``moeving.calib.fabric.nvlink_capture`` (or the earlier
``routeweaver-formula-platform-microcalibration-v1`` files).  Output: a
``moeving-platform-v1`` specification of kind ``nvlink_endpoint`` with the
fitted ``fabric`` block inline, the raw files listed under
``fabric_calibration`` and their digests in ``provenance``::

    python -m moeving.calib.fabric.nvlink \\
        --calibration run1.json run2.json run3.json \\
        --card a100 --card-profile cards/a100.json \\
        --name my_a100_box --output my_a100_box.json

The fit itself is :func:`moeving.evaluator.platform.fit_nvlink_fabric`; this
module only validates the inputs, summarises them for provenance and writes
the specification.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from moeving.calib.platform_json import sha256_file, write_platform_spec
from moeving.evaluator.platform import fabric_samples, fit_nvlink_fabric

from .nvlink_capture import COMPATIBLE_SCHEMAS, PATTERNS, SCHEMA

GENERATOR = "moeving-calibrate fabric nvlink"
ACCEPTED_SCHEMAS = (SCHEMA, *COMPATIBLE_SCHEMAS)


def load_calibration(path: str | Path) -> dict[str, Any]:
    """Load one microcalibration file and check its schema and sample layout."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = payload.get("schema")
    compatible = set(payload.get("compatible_schemas", ()))
    if schema not in ACCEPTED_SCHEMAS and not (compatible & set(ACCEPTED_SCHEMAS)):
        raise ValueError(f"{path}: unsupported microcalibration schema {schema!r}")
    samples = payload.get("fabric", {}).get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{path}: no fabric samples")
    required = ("rank_max_ms", "total_remote_bytes", "max_recv_remote_bytes", "pattern")
    for index, sample in enumerate(samples):
        missing = [key for key in required if key not in sample]
        if missing:
            raise ValueError(f"{path}: sample {index} is missing {missing}")
        if sample["pattern"] not in PATTERNS:
            raise ValueError(f"{path}: sample {index} has unknown pattern {sample['pattern']!r}")
    return payload


def sample_counts(samples: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {pattern: 0 for pattern in PATTERNS}
    for sample in samples:
        counts[str(sample["pattern"])] = counts.get(str(sample["pattern"]), 0) + 1
    return counts


def line_summary(samples: Sequence[Mapping[str, Any]], x_key: str) -> dict[str, float | int]:
    """Ordinary least squares ``rank_max`` (ns) against ``x_key`` (bytes), with R^2.

    This is a provenance summary only; the evaluator's fit clips the slope at
    zero and takes the median residual as the startup, so its numbers can
    differ slightly from the plain OLS line reported here.
    """

    xs = np.asarray([float(sample[x_key]) for sample in samples], dtype=np.float64)
    ys = np.asarray([float(sample["rank_max_ms"]) * 1e6 for sample in samples], dtype=np.float64)
    if xs.size < 2:
        raise ValueError("a line summary needs at least two samples")
    design = np.column_stack([np.ones(xs.size), xs])
    intercept, slope = np.linalg.lstsq(design, ys, rcond=None)[0]
    predicted = intercept + slope * xs
    total = float(np.sum((ys - ys.mean()) ** 2))
    residual = float(np.sum((ys - predicted) ** 2))
    r2 = 1.0 - residual / total if total > 0.0 else 1.0
    return {
        "samples": int(xs.size),
        "slope_ns_per_byte": float(slope),
        "intercept_ns": float(intercept),
        "r2": float(r2),
        "bytes_min": float(xs.min()),
        "bytes_max": float(xs.max()),
    }


def _uniform_only_paths(paths: Sequence[Path], directory: Path) -> list[Path]:
    """Copy the uniform samples into a file that also presents them as receive-hot."""

    uniform = [s for s in fabric_samples(paths) if s["pattern"] == "uniform"]
    if len(uniform) < 2:
        raise ValueError("uniform-only fitting needs at least two uniform samples")
    mirrored = [dict(sample, pattern="receive_hot") for sample in uniform]
    target = directory / "uniform_only.json"
    target.write_text(
        json.dumps({"schema": SCHEMA, "fabric": {"samples": uniform + mirrored}}),
        encoding="utf-8",
    )
    return [target]


def fit_from_files(paths: Sequence[str | Path], *, uniform_only: bool = False) -> dict[str, float]:
    """Fit the endpoint model with the evaluator's own fitter.

    ``uniform_only`` reuses the uniform samples for the receive-hot line (the
    single-destination rate then equals the multi-endpoint rate); it exists
    for two-rank boxes where the receive-hot pattern cannot be built.
    """

    resolved = [Path(path) for path in paths]
    for path in resolved:
        load_calibration(path)
    if not uniform_only:
        return fit_nvlink_fabric(resolved)
    with tempfile.TemporaryDirectory(prefix="moeving-nvlink-") as tmp:
        return fit_nvlink_fabric(_uniform_only_paths(resolved, Path(tmp)))


def _recorded(path: str | Path, relative_to: Path | None) -> str:
    """``path`` as the platform JSON records it: relative when it lies under ``relative_to``.

    The evaluator resolves relative entries against the platform JSON's own
    directory, so a platform written next to its inputs stays loadable when
    the directory is moved, and carries no directory of the machine it was
    written on.
    """

    if relative_to is not None and Path(path).is_absolute():
        try:
            return Path(path).resolve().relative_to(Path(relative_to).resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def _file_record(path: Path, payload: Mapping[str, Any], relative_to: Path | None = None) -> dict[str, Any]:
    runtime = dict(payload.get("runtime", {}))
    return {
        "path": _recorded(path, relative_to),
        "sha256": sha256_file(path),
        "schema": payload.get("schema"),
        "world_size": runtime.get("world_size"),
        "samples": sample_counts(payload["fabric"]["samples"]),
        "runtime": runtime,
        "reference_row_bytes": payload["fabric"].get("reference_row_bytes"),
        "gpu_link_classes": dict(payload.get("provenance", {}).get("gpu_link_classes") or {}),
    }


def build_platform_spec(
    *,
    name: str,
    card: str,
    card_profile: str,
    calibration_paths: Sequence[str | Path],
    world_size: int,
    description: str | None = None,
    uniform_only: bool = False,
    relative_to: str | Path | None = None,
) -> dict[str, Any]:
    """Specification dict for an ``nvlink_endpoint`` platform (not yet written).

    ``relative_to`` is the directory the platform JSON will be written in;
    absolute input paths under it are recorded relative to it.
    """

    base = Path(relative_to) if relative_to is not None else None
    if not calibration_paths:
        raise ValueError("at least one microcalibration file is required")
    resolved = [Path(path) for path in calibration_paths]
    records = []
    for path in resolved:
        payload = load_calibration(path)
        record = _file_record(path, payload, base)
        recorded_world = record["world_size"]
        if recorded_world is not None and int(recorded_world) != int(world_size):
            raise ValueError(
                f"{path}: recorded world_size {recorded_world} does not match --world-size {world_size}"
            )
        records.append(record)
    samples = fabric_samples(resolved)
    counts = sample_counts(samples)
    uniform = [s for s in samples if s["pattern"] == "uniform"]
    receive_hot = [s for s in samples if s["pattern"] == "receive_hot"]
    if counts["receive_hot"] == 0 and not uniform_only:
        raise ValueError(
            "no receive_hot samples; capture them or pass uniform_only=True to reuse the uniform line"
        )
    fabric = fit_from_files(resolved, uniform_only=uniform_only)
    fit_summary: dict[str, Any] = {
        **{key: float(value) for key, value in fabric.items()},
        "uniform_samples": counts["uniform"],
        "receive_hot_samples": counts["receive_hot"],
        "receive_hot_evidence": counts["receive_hot"] > 0 and not uniform_only,
        "uniform_line": line_summary(uniform, "max_recv_remote_bytes"),
        "aggregate_line": line_summary(uniform, "total_remote_bytes"),
    }
    if receive_hot and not uniform_only:
        fit_summary["receive_hot_line"] = line_summary(receive_hot, "max_recv_remote_bytes")
    spec: dict[str, Any] = {
        "name": str(name),
        "description": description
        or f"{world_size}x {card} over NVLink; endpoint model fitted from {len(resolved)} microcalibration run(s)",
        "kind": "nvlink_endpoint",
        "world_size": int(world_size),
        "card": str(card),
        "card_profile": _recorded(card_profile, base),
        "fabric": {key: float(value) for key, value in fabric.items()},
        "fabric_calibration": [_recorded(path, base) for path in resolved],
        "contract": {"phase_release": "rank_ready", "schedule": "settled"},
        "provenance": {
            "calibration_files": records,
            "fit": fit_summary,
            "fit_function": "moeving.evaluator.platform.fit_nvlink_fabric",
        },
    }
    return spec


def write_platform(path: str | Path, spec: Mapping[str, Any]) -> Path:
    """Validate and write ``spec`` (see :func:`build_platform_spec`)."""

    return write_platform_spec(path, spec, generator=GENERATOR)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m moeving.calib.fabric.nvlink",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--calibration", nargs="+", required=True, type=Path, help="microcalibration JSON files")
    parser.add_argument("--card", required=True, help="card id of the compute profile (e.g. a100)")
    parser.add_argument("--card-profile", required=True, help="path of the card's compute profile JSON")
    parser.add_argument("--name", required=True, help="platform name")
    parser.add_argument("--output", required=True, type=Path, help="platform JSON to write")
    parser.add_argument("--world-size", type=int, help="rank count; default: read from the files")
    parser.add_argument("--description")
    parser.add_argument(
        "--uniform-only",
        action="store_true",
        help="fit without receive-hot samples (single-destination rate = multi-endpoint rate)",
    )
    return parser


def _world_from_files(paths: Sequence[Path]) -> int:
    worlds = set()
    for path in paths:
        runtime = load_calibration(path).get("runtime", {})
        if "world_size" in runtime:
            worlds.add(int(runtime["world_size"]))
    if len(worlds) != 1:
        raise ValueError(f"cannot infer one world size from the files (found {sorted(worlds)}); pass --world-size")
    return worlds.pop()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        world = args.world_size if args.world_size is not None else _world_from_files(args.calibration)
        spec = build_platform_spec(
            name=args.name,
            card=args.card,
            card_profile=args.card_profile,
            calibration_paths=args.calibration,
            world_size=world,
            description=args.description,
            uniform_only=args.uniform_only,
            relative_to=args.output.resolve().parent,
        )
        target = write_platform(args.output, spec)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}")
        return 2
    fabric = spec["fabric"]
    print(
        f"{target}: endpoint {fabric['multi_endpoint_bytes_per_ns']:.3f} B/ns, "
        f"startup {fabric['multi_startup_ns'] / 1e3:.1f} us, "
        f"single-destination rx {fabric['single_destination_rx_bytes_per_ns']:.3f} B/ns"
    )
    classes: dict[str, int] = {}
    for record in spec["provenance"]["calibration_files"]:
        for link, count in record["gpu_link_classes"].items():
            classes[link] = classes.get(link, 0) + int(count)
    if classes and not all(link.startswith("NV") for link in classes):
        print(
            f"note: the captures saw GPU pairs joined by {sorted(classes)}, not NVLink only; "
            "the endpoint model is meant for NVLink / NVSwitch boxes (PCIe boxes: fabric pcie)"
        )
    return 0


__all__ = [
    "ACCEPTED_SCHEMAS",
    "GENERATOR",
    "build_platform_spec",
    "fit_from_files",
    "line_summary",
    "load_calibration",
    "main",
    "sample_counts",
    "write_platform",
]


if __name__ == "__main__":
    raise SystemExit(main())
