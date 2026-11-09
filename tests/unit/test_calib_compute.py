"""Compute calibration chain: pool -> fit -> export -> validate, against the shipped data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from moeving.calib.compute.export import build_card_profile
from moeving.calib.compute.fit_wave import fit_card, shape_block_differences
from moeving.calib.compute.pool import load_jsonl, pool_paths, pool_rows
from moeving.calib.compute.shapes import DEFAULT_SHAPES, Shape, parse_shape, shape_table
from moeving.calib.compute.validate_dense import DenseGate, validate_card
from moeving.calib.rebuild import default_data_dir, rebuild_card_profiles
from moeving.evaluator import PlacementState, Platform, RoutedStepTrace, load_model_profile
from moeving.evaluator.compute.fused_wave import (
    card_profile_path,
    load_wave_profile,
    resolve_profile_path,
)
from moeving.evaluator.compute.rank_service import FusedWaveRankCore, Vllm018FusedRankService

pytest.importorskip("scipy")

DATA = default_data_dir()
RESULTS = DATA / "results"
CARDS = json.loads((DATA / "cards.json").read_text())["cards"]
PINNED = json.loads((DATA / "wave_fit_pinned.json").read_text())["cards"]

# Shapes whose pinned fit predates a later supplement of the same campaign
# (the pinned JSON was assembled by per-card sandbox fits merged at different
# pool states).  A fresh fit of the current pool differs only there.
REFIT_HISTORY = {
    "a100": {"dsv4flash_tk6"},
    "h100": {"ds671b", "dsv4pro", "dsv4flash_tk6", "dsv4pro_tk6"},
    "rtx3090": {"ds671b", "dsv4flash", "dsv4pro"},
    "rtxpro6000": {"ds671b", "dsv4flash", "dsv4flash_tk6"},
    "rtx5090": set(),
    "b200": set(),
    "h200": set(),  # one campaign, pinned as fitted
}


def test_shape_parsing_and_table() -> None:
    shape = parse_shape("custom:1024:512:64:4")
    assert shape == Shape("custom", 1024, 512, 64, 4)
    assert shape.signature == (1024, 512, 4)
    with pytest.raises(ValueError):
        parse_shape("bad:1:2")
    with pytest.raises(ValueError):
        shape_table([shape, shape])
    assert [s.name for s in DEFAULT_SHAPES][:2] == ["qwen235b", "qwen30b"]


def test_pool_applies_manifest_rules_in_canonical_order() -> None:
    names = [p.name for p, _ in pool_paths(RESULTS, "rtx5090", "cfg")]
    assert names[0] == "rtx5090fused018_cfg.jsonl"
    assert "rtx5090fused018_k64q30b_cfg.jsonl" in names
    rows = pool_rows(RESULTS, "rtx5090", "time")
    k64_qwen30b = [r for r in rows if r["_src"] == "k64" and r["shape"] == "qwen30b"]
    # the manifest drops the contaminated k64 qwen30b rows and re-adds the re-measured supplement
    raw_k64 = [r for r in load_jsonl(RESULTS / "rtx5090fused018_k64_time.jsonl") if r["shape"] == "qwen30b"]
    supplement = load_jsonl(RESULTS / "rtx5090fused018_k64q30b_time.jsonl")
    assert raw_k64 and supplement
    assert sorted(r["key"] for r in k64_qwen30b) == sorted(r["key"] for r in supplement)


@pytest.mark.parametrize("card", sorted(CARDS))
def test_fresh_fit_matches_pinned_outside_documented_history(card: str) -> None:
    fit = fit_card(RESULTS, CARDS[card]["data_tag"])
    pinned = PINNED[card]
    assert fit.sm == pinned["sm"]
    assert fit.block["tail_discount"] == pinned["tail_discount"]
    # bands whose occupancy the data cannot identify (every cell inside the first wave) are
    # skipped: the pinned fit holds one of the tied hypotheses, the fresh fit the smallest
    differing = {s: d for s in pinned["shapes"] if (d := shape_block_differences(fit.block["shapes"][s], pinned["shapes"][s]))}
    assert set(differing) <= REFIT_HISTORY[card], differing
    assert set(fit.block["shapes"]) == set(pinned["shapes"])


def test_unidentified_occupancy_is_flagged_and_exported() -> None:
    from moeving.calib.compute.export import compact_wave_shape

    fit = fit_card(RESULTS, CARDS["a100"]["data_tag"])
    rows = [r for s in fit.block["shapes"].values() for r in s["config_table"]]
    flagged = [r for r in rows if not r["occupancy_identified"]]
    assert flagged and all(r["resident_ctas_per_sm"] == 1 for r in flagged)  # ties resolve to the smallest occupancy
    assert all(r["occupancy_identified"] for r in fit.block["shapes"]["qwen235b"]["config_table"])
    compact = compact_wave_shape(fit.block["shapes"]["dsv4flash"])
    assert any(not e["w13"]["occupancy_identified"] for e in compact["configs"].values())


def test_packaged_card_profiles_are_rebuilt_from_the_data() -> None:
    fresh = rebuild_card_profiles(write=False)
    for card, profile in fresh.items():
        packaged = load_wave_profile(card_profile_path(card))
        assert packaged == profile, card


def test_export_binds_selectors_and_scope() -> None:
    profile = build_card_profile(card="b200", wave_card=PINNED["b200"], results=RESULTS)
    block = profile["cards"]["b200"]
    assert block["calibrated"] == {"k_max": 64, "sum_tokens_max": 131072}
    assert sorted(int(b) for b in block["shapes"]["qwen235b"]["selectors"]) == [1, 8, 16, 32, 48, 64]
    assert block["shapes"]["dsv4flash_tk6"]["topk"] == 6
    assert "b200fused018_cfg.jsonl" in profile["source"]["files_sha256"]


@pytest.mark.parametrize(
    ("card", "K", "expected"),
    (
        ("a100", 32, (118, 1.74, 5.47, 11.3)),
        ("a100", 8, (131, 2.12, 10.37, 11.1)),
        ("rtx3090", 32, (118, 2.97, 4.31, 4.9)),
        ("b200", 32, (118, 3.26, 9.08, 13.9)),
        ("h100", 32, (118, 2.24, 6.48, 35.8)),
        ("h200", 32, (118, 3.12, 6.18, 11.9)),
        ("h200", 8, (131, 2.66, 6.55, 9.7)),
    ),
)
def test_dense_out_of_sample_statistics(card: str, K: int, expected: tuple) -> None:
    verdict = validate_card(
        card=card,
        profile=card_profile_path(card),
        results=RESULTS,
        data_tag=CARDS[card]["data_tag"],
        dense_tag=CARDS[card]["dense_tag"],
        ks=(K,),
    )
    (stats,) = verdict["stats"]
    assert (stats["n"], stats["median_abs_err_pct"], stats["p90_abs_err_pct"], stats["max_abs_err_pct"]) == expected
    assert verdict["passed"]


def test_dense_gate_rejects_when_thresholds_are_tight() -> None:
    verdict = validate_card(
        card="a100",
        profile=card_profile_path("a100"),
        results=RESULTS,
        data_tag="a100",
        ks=(32,),
        gate=DenseGate(median_pct=1.0, p90_pct=2.0),
    )
    assert not verdict["passed"]


def test_core_resolves_shapes_by_signature() -> None:
    core = FusedWaveRankCore(card="a100", profile_path=card_profile_path("a100"))
    assert core.shape_for(load_model_profile("qwen235b")) == "qwen235b"
    assert core.shape_for(load_model_profile("hunyuan_hy3")) == "qwen235b"
    assert core.shape_for(load_model_profile("dsv4flash")) == "dsv4flash_tk6"
    assert core.shape_for(load_model_profile("deepseek671b")) == "ds671b"
    with pytest.raises(ValueError, match="no FUSED018 calibration"):
        core.shape_for(load_model_profile({"name": "odd", "num_layers": 1, "num_experts": 8, "top_k": 2, "hidden_size": 100, "intermediate_size": 50}))


def test_core_estimate_equals_rank_service_per_rank() -> None:
    model = load_model_profile("qwen235b")
    core = FusedWaveRankCore(card="a100", profile_path=card_profile_path("a100"))
    world, layers, experts, tokens = 4, 2, 32, 96
    rng = np.random.default_rng(0)
    routes = np.stack([np.stack([rng.choice(experts, size=8, replace=False) for _ in range(tokens)]) for _ in range(layers)])
    trace = RoutedStepTrace(routes, num_experts=experts, world_size=world)
    work = PlacementState(trace, trace.block_owner_baseline()).to_work("t")
    estimate = core.estimate(model, work)
    service = Vllm018FusedRankService("a100", "qwen235b")
    for layer in range(work.num_layers):
        for rank in range(work.num_endpoints):
            received = sum(work.dispatch_rows_lsd[layer][src][rank] for src in range(world))
            slots = work.resident_slots_lr[layer][rank]
            counts = work.assignments_lre[layer][rank]
            expected = service.estimate(tuple(counts), received_rows=received, resident_slots=slots).service_ns
            assert estimate.core_ns_lr[layer][rank] == expected
            assert core.rank_time_ns(model, layer, counts, received, slots) == expected
    assert estimate.estimate_kind == "calibrated_fused018_wave"


def test_platform_spec_resolves_card_profile_relative_to_its_file(tmp_path: Path) -> None:
    profile = load_wave_profile(card_profile_path("a100"))
    (tmp_path / "mycards").mkdir()
    (tmp_path / "mycards" / "a100.json").write_text(json.dumps(profile))
    packaged = Platform.load("a100_sxm_8x")
    spec = dict(packaged.spec)
    spec.update({"name": "my_box", "card_profile": "mycards/a100.json", "fabric": packaged.provenance["fabric"]})
    spec.pop("fabric_calibration", None)
    (tmp_path / "my_box.json").write_text(json.dumps(spec))
    platform = Platform.load(tmp_path / "my_box.json")
    assert platform.card_profile == (tmp_path / "mycards" / "a100.json").resolve()
    assert platform.provenance["fabric"] == packaged.provenance["fabric"]
    assert platform.calibrated_shape("dsv4flash") == "dsv4flash_tk6"
    assert resolve_profile_path("cards/a100.json") == card_profile_path("a100")
