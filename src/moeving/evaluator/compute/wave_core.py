"""vLLM 0.18 ``fused_experts`` Core adapters for the Mapping evaluator.

The adapters consume the exact per-expert assignment histogram already stored
in :class:`MappedStepWork`.  They deliberately model only one rank's local
Expert Core; Dispatch, Combine, and cross-rank ready times remain the outer
evaluator's responsibility.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from moeving.evaluator.cost import CoreEstimate
from moeving.evaluator.model import GemmOperator, MoEModelSpec
from moeving.evaluator.work import MappedStepWork

_FUSED_BUCKETS = (1, 8, 16, 32)


def _canonical_config(config: Mapping[str, object]) -> str:
    return json.dumps(dict(config), sort_keys=True, separators=(",", ":"))


def _positive_counts(values: Sequence[object]) -> tuple[int, ...]:
    counts = tuple(int(value) for value in values if int(value) > 0)
    if any(int(value) < 0 for value in values):
        raise ValueError("expert assignment counts must be non-negative")
    return counts


def _intermediate_size(model: MoEModelSpec, layer: int) -> int:
    program = model.program_for_layer(layer)
    w13 = next(
        (
            operator
            for operator in program.operators
            if isinstance(operator, GemmOperator) and operator.name == "w13"
        ),
        None,
    )
    if w13 is None or w13.in_features != model.hidden_size or w13.out_features % 2:
        raise ValueError("FUSED018 requires a homogeneous SwiGLU w13 operator")
    return w13.out_features // 2


def _shape_by_signature(node_blob: Mapping[str, object], card: str) -> dict[tuple[int, int, int], str]:
    """Map (hidden, inter, top_k) to the calibrated shape name (top-k aware, 2026-09-05 patch)."""
    result: dict[tuple[int, int, int], str] = {}
    for shape, payload in node_blob["cards"][card]["shapes"].items():
        signature = (int(payload["hidden"]), int(payload["inter"]), int(payload.get("topk", 8)))
        if signature in result:
            raise ValueError(f"ambiguous FUSED018 shape signature {signature}")
        result[signature] = str(shape)
    return result


def _shape_for_layer(
    model: MoEModelSpec,
    layer: int,
    signatures: Mapping[tuple[int, int, int], str],
) -> str:
    signature = (model.hidden_size, _intermediate_size(model, layer), int(model.top_k))
    try:
        return signatures[signature]
    except KeyError as exc:
        raise ValueError(
            f"no FUSED018 calibration for expert shape {signature} (hidden, inter, top_k)"
        ) from exc


def _validate_scope(
    *,
    model: MoEModelSpec,
    counts: Sequence[int],
    calibration: Mapping[str, object],
) -> None:
    if model.activation_dtype_bytes != 2 or model.weight_dtype_bytes != 2:
        raise ValueError("FUSED018 profiles are calibrated only for BF16")
    # top-k scope is enforced by the (hidden, inter, top_k) shape signature (2026-09-05 patch)
    if len(counts) > int(calibration.get("k_max", 32)):
        raise ValueError(f"FUSED018 K={len(counts)} exceeds calibrated K<=32")
    if sum(counts) > int(calibration.get("sum_tokens_max", 131072)):
        raise ValueError("FUSED018 assignments exceed the calibrated sum_tokens range")


def _selector_bucket(k_experts: int, available: Sequence[int]) -> int:
    choices = [bucket for bucket in available if bucket <= k_experts]
    if not choices:
        raise ValueError(f"no FUSED018 selector bucket for K={k_experts}")
    return max(choices)


def _selector_band(bands: Sequence[Mapping[str, object]], rows: int) -> Mapping[str, object]:
    for band in bands:
        if int(band["rows_lo"]) <= rows <= int(band["rows_hi"]):
            return band
    raise ValueError(f"no FUSED018 config-selector band covers rows={rows}")


def _resident_slots(work: MappedStepWork, layer: int, rank: int) -> int:
    if work.resident_slots_lr is None:
        raise ValueError(
            "FUSED018 requires resident_slots_lr from the placement lowering"
        )
    return work.resident_slots_lr[layer][rank]


def _validate_resident_slots(
    *,
    resident_slots: int,
    active_experts: int,
    calibration: Mapping[str, object],
) -> None:
    if resident_slots < active_experts:
        raise ValueError(
            f"resident_slots={resident_slots} cannot be smaller than "
            f"active_experts={active_experts}"
        )
    k_max = int(calibration.get("k_max", 32))
    if resident_slots > k_max:
        raise ValueError(
            f"FUSED018 resident_slots={resident_slots} exceeds calibrated K<={k_max}"
        )


class Fused018SmoothCoreCost:
    """Legacy Smooth FUSED018 analysis model; never use for formal evaluation.

    ``counts`` are retained when computing padded assignments, so two mappings
    with equal total assignments but different expert histograms can score
    differently.
    """

    def __init__(self, *, card: str, profile_path: str | Path):
        self.card = str(card)
        self.profile_path = Path(profile_path)
        self._blob = json.loads(self.profile_path.read_text(encoding="utf-8"))
        if self.card not in self._blob["cards"]:
            raise ValueError(f"unknown FUSED018 card {self.card!r}")
        self._card = self._blob["cards"][self.card]
        self._signatures = _shape_by_signature(self._blob, self.card)
        self.name = f"fused018-smooth-{self.card}"

    def _rank_time_ns(
        self,
        *,
        model: MoEModelSpec,
        layer: int,
        counts: Sequence[int],
        received_rows: int,
        resident_slots: int,
    ) -> tuple[float, Mapping[str, object]]:
        _validate_resident_slots(
            resident_slots=resident_slots,
            active_experts=len(counts),
            calibration=self._card["calibrated"],
        )
        if not counts:
            return 0.0, {
                "K": 0,
                "resident_slots": resident_slots,
                "assignments": 0,
                "padded_assignments": 0,
            }
        _validate_scope(model=model, counts=counts, calibration=self._card["calibrated"])
        shape = _shape_for_layer(model, layer, self._signatures)
        shape_payload = self._card["shapes"][shape]
        fused = self._card["fused_vllm018"]["shapes"][shape]
        k_experts = len(counts)
        assignments = sum(counts)
        if received_rows < 1:
            raise ValueError("positive FUSED018 assignments require received rows")
        rows = received_rows
        available = sorted(int(value) for value in fused["bands"])
        bucket = _selector_bucket(resident_slots, available)
        band = _selector_band(fused["bands"][str(bucket)], rows)
        block_m = int(band["block_m"])
        padded = sum(math.ceil(count / block_m) for count in counts) * block_m
        hidden = int(shape_payload["hidden"])
        intermediate = int(shape_payload["inter"])
        weight_bytes = 3 * hidden * intermediate * 2
        params = fused["params"]
        stream_s = k_experts * weight_bytes / float(params["b_pool_bytes_per_s"])
        compute_s = (
            6.0 * hidden * intermediate * padded / float(params["p_pl_flops"])
        )
        p_norm = float(params["p_norm"])
        latency_ns = float(params["c0_ns"]) + 1e9 * (
            stream_s**p_norm + compute_s**p_norm
        ) ** (1.0 / p_norm)
        return latency_ns, {
            "shape": shape,
            "K": k_experts,
            "resident_slots": resident_slots,
            "assignments": assignments,
            "rows": rows,
            "selector_bucket": bucket,
            "block_m": block_m,
            "padded_assignments": padded,
        }

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> CoreEstimate:
        rows: list[tuple[float, ...]] = []
        padded_total = 0
        for layer, assignments_re in enumerate(work.assignments_lre):
            rank_values: list[float] = []
            for rank, assignments_e in enumerate(assignments_re):
                counts = _positive_counts(assignments_e)
                received_rows = sum(
                    work.dispatch_rows_lsd[layer][source][rank]
                    for source in range(work.num_endpoints)
                )
                resident_slots = _resident_slots(work, layer, rank)
                latency_ns, details = self._rank_time_ns(
                    model=model,
                    layer=layer,
                    counts=counts,
                    received_rows=received_rows,
                    resident_slots=resident_slots,
                )
                rank_values.append(latency_ns)
                padded_total += int(details["padded_assignments"])
            rows.append(tuple(rank_values))
        return CoreEstimate(
            core_ns_lr=tuple(rows),
            details={
                "profile_path": str(self.profile_path),
                "card": self.card,
                "padded_assignments_total": padded_total,
                "selector_contract": "exact_resident_slots",
                "rows_contract": "exact_incoming_dispatch_rows",
                "aggregation": "one fused rank kernel per layer/rank",
            },
            estimate_kind="calibrated_fused018_smooth",
        )


class Fused018WaveCoreCost:
    """Config-aware FUSED018 wave model with the measured selector contract."""

    def __init__(
        self,
        *,
        card: str,
        node_profile_path: str | Path,
        wave_profile_path: str | Path,
        selector_path: str | Path,
        measurement_path: str | Path,
    ):
        self.card = str(card)
        self.node_profile_path = Path(node_profile_path)
        self.wave_profile_path = Path(wave_profile_path)
        self.selector_path = Path(selector_path)
        self.measurement_path = Path(measurement_path)
        self._node = json.loads(self.node_profile_path.read_text(encoding="utf-8"))
        wave = json.loads(self.wave_profile_path.read_text(encoding="utf-8"))
        if self.card not in wave["cards"] or self.card not in self._node["cards"]:
            raise ValueError(f"unknown FUSED018 card {self.card!r}")
        self._card = self._node["cards"][self.card]
        self._wave_card = wave["cards"][self.card]
        self._signatures = _shape_by_signature(self._node, self.card)
        self._selectors = self._load_selectors()
        self._bands = self._load_wave_bands()
        self.name = f"fused018-wave-{self.card}"

    def _load_selectors(self) -> dict[tuple[str, int], tuple[Mapping[str, object], ...]]:
        selectors: dict[tuple[str, int], tuple[Mapping[str, object], ...]] = {}
        with self.selector_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = (str(row["shape"]), int(row["elocal"]))
                bands = tuple(row["bands"])
                previous_hi = 0
                for band in bands:
                    if int(band["rows_lo"]) != previous_hi + 1:
                        raise ValueError(f"non-contiguous selector bands for {key}")
                    previous_hi = int(band["rows_hi"])
                selectors[key] = bands
        return selectors

    def _load_wave_bands(self) -> dict[tuple[str, str], Mapping[str, object]]:
        configs_by_shape: dict[str, set[str]] = defaultdict(set)
        with self.measurement_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                configs_by_shape[str(row["shape"])].add(
                    _canonical_config(row["cfg"])
                )
        rows_by_shape_config: dict[
            str, dict[str, dict[str, Mapping[str, object]]]
        ] = {}
        for shape, shape_payload in self._wave_card["shapes"].items():
            rows_by_config: dict[str, dict[str, Mapping[str, object]]] = {}
            for row in shape_payload["config_table"]:
                try:
                    config_from_key = json.loads(str(row["config_key"]))
                except (KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"invalid wave config_key for {self.card}/{shape}"
                    ) from exc
                if not isinstance(config_from_key, dict):
                    raise ValueError(
                        f"wave config_key for {self.card}/{shape} must encode an object"
                    )
                if config_from_key != row.get("config"):
                    raise ValueError(
                        f"wave config_key/config mismatch for {self.card}/{shape}"
                    )
                config_key = _canonical_config(config_from_key)
                op_name = str(row["op_name"])
                if op_name not in {"w13", "w2"}:
                    raise ValueError(
                        f"unknown wave operator {op_name!r} for {self.card}/{shape}"
                    )
                operators = rows_by_config.setdefault(config_key, {})
                if op_name in operators:
                    raise ValueError(
                        f"duplicate {op_name} wave row for {self.card}/{shape}"
                    )
                operators[op_name] = row
            rows_by_shape_config[shape] = rows_by_config

        result: dict[tuple[str, str], Mapping[str, object]] = {}
        all_shapes = set(configs_by_shape) | set(rows_by_shape_config)
        for shape in sorted(all_shapes):
            measured_configs = configs_by_shape.get(shape, set())
            table_configs = set(rows_by_shape_config.get(shape, {}))
            if measured_configs != table_configs:
                missing = sorted(measured_configs - table_configs)
                extra = sorted(table_configs - measured_configs)
                raise ValueError(
                    f"wave config table for {self.card}/{shape} does not match "
                    f"measured full Triton configs: missing={missing}, extra={extra}"
                )
            for config_key in sorted(measured_configs):
                operators = rows_by_shape_config[shape][config_key]
                if set(operators) != {"w13", "w2"}:
                    raise ValueError(
                        f"incomplete wave operators for {self.card}/{shape}/"
                        f"{config_key}"
                    )
                result[(shape, config_key)] = {
                    "w13": operators["w13"],
                    "w2": operators["w2"],
                }
        return result

    @staticmethod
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

    @staticmethod
    def _floor_ns(anchors: Sequence[Sequence[object]], k_experts: int) -> float:
        if not anchors:
            return 0.0
        points = [(int(item[0]), float(item[1])) for item in anchors]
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
        raise AssertionError("unreachable floor interpolation")

    def _rank_time_ns(
        self,
        *,
        model: MoEModelSpec,
        layer: int,
        counts: Sequence[int],
        received_rows: int,
        selector_experts: int | None = None,
    ) -> tuple[float, Mapping[str, object]]:
        if selector_experts is None:
            raise ValueError("FUSED018 wave Core requires exact resident slots")
        _validate_resident_slots(
            resident_slots=selector_experts,
            active_experts=len(counts),
            calibration=self._card["calibrated"],
        )
        if not counts:
            return 0.0, {
                "K": 0,
                "resident_slots": selector_experts,
                "assignments": 0,
                "tiles": 0,
            }
        _validate_scope(model=model, counts=counts, calibration=self._card["calibrated"])
        shape = _shape_for_layer(model, layer, self._signatures)
        k_experts = len(counts)
        assignments = sum(counts)
        if received_rows < 1:
            raise ValueError("positive FUSED018 assignments require received rows")
        rows = received_rows
        buckets = sorted(bucket for candidate, bucket in self._selectors if candidate == shape)
        bucket = _selector_bucket(selector_experts, buckets)
        selector = _selector_band(self._selectors[(shape, bucket)], rows)
        config_key = _canonical_config(selector["cfg"])
        try:
            wave_band = self._bands[(shape, config_key)]
        except KeyError as exc:
            raise ValueError(
                f"selected Triton config has no wave calibration for {self.card}/{shape}"
            ) from exc
        config = selector["cfg"]
        block_m = int(config["BLOCK_SIZE_M"])
        block_n = int(config["BLOCK_SIZE_N"])
        tiles = sum(math.ceil(count / block_m) for count in counts)
        intermediate = _intermediate_size(model, layer)
        ctas_w13 = tiles * math.ceil(2 * intermediate / block_n)
        ctas_w2 = tiles * math.ceil(model.hidden_size / block_n)
        tail = self._wave_card["tail_discount"]
        occupancy = int(wave_band["w13"]["resident_ctas_per_sm"])
        if occupancy != int(wave_band["w2"]["resident_ctas_per_sm"]):
            raise ValueError("FUSED018 w13/w2 occupancy mismatch")
        capacity = int(self._wave_card["sm"]) * occupancy
        wave_args = {
            "g_min": float(tail["g_min"]),
            "q": float(tail["q"]),
            "eta": float(tail["eta_w0"]),
        }
        waves_w13 = self._effective_waves(ctas_w13, capacity, **wave_args)
        waves_w2 = self._effective_waves(ctas_w2, capacity, **wave_args)
        wave_ns = (
            float(wave_band["w13"]["ns_per_wave"]) * waves_w13
            + float(wave_band["w2"]["ns_per_wave"]) * waves_w2
        )
        shape_payload = self._wave_card["shapes"][shape]
        floor_ns = self._floor_ns(
            shape_payload["gemm_floor"]["anchors_K_to_ns"], k_experts
        )
        overhead = shape_payload["overhead"]
        latency_ns = max(wave_ns, floor_ns) + float(overhead["a_ns"]) + float(
            overhead["b_ns_per_row"]
        ) * rows
        return latency_ns, {
            "shape": shape,
            "K": k_experts,
            "assignments": assignments,
            "rows": rows,
            "selector_bucket": bucket,
            "selector_experts": selector_experts,
            "config": config,
            "tiles": tiles,
            "waves_w13": waves_w13,
            "waves_w2": waves_w2,
            "gemm_floor_ns": floor_ns,
        }

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> CoreEstimate:
        rows: list[tuple[float, ...]] = []
        tiles_total = 0
        for layer, assignments_re in enumerate(work.assignments_lre):
            rank_values: list[float] = []
            for rank, assignments_e in enumerate(assignments_re):
                counts = _positive_counts(assignments_e)
                received_rows = sum(
                    work.dispatch_rows_lsd[layer][source][rank]
                    for source in range(work.num_endpoints)
                )
                resident_experts = _resident_slots(work, layer, rank)
                latency_ns, details = self._rank_time_ns(
                    model=model,
                    layer=layer,
                    counts=counts,
                    received_rows=received_rows,
                    selector_experts=resident_experts,
                )
                rank_values.append(latency_ns)
                tiles_total += int(details["tiles"])
            rows.append(tuple(rank_values))
        return CoreEstimate(
            core_ns_lr=tuple(rows),
            details={
                "node_profile_path": str(self.node_profile_path),
                "wave_profile_path": str(self.wave_profile_path),
                "selector_path": str(self.selector_path),
                "measurement_path": str(self.measurement_path),
                "card": self.card,
                "tiles_total": tiles_total,
                "selector_contract": "exact_resident_slots",
                "rows_contract": "exact_incoming_dispatch_rows",
                "aggregation": "one fused rank kernel per layer/rank",
            },
            estimate_kind="calibrated_fused018_wave",
        )
