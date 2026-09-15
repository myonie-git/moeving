"""Declarative resource-graph platforms reproduce the built-in bindings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from moeving.evaluator import (
    PlacementState,
    Platform,
    RoutedStepTrace,
    graph_spec_from_model,
    load_model_profile,
)
from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.platform_graph import (
    GraphBindingSpec,
    build_graph_profile,
    build_graph_wpf,
    load_graph_spec,
    rank_rate_bounds,
    resolve_capacities,
    validate_graph_spec,
)
from moeving.evaluator.platform_mesh import build_mesh_wpf
from moeving.evaluator.platform_pcie import build_numa_wpf
from moeving.optimizer.floor import floor_params_for

numba = pytest.importorskip("numba")

SMALL = {"name": "qwen3-235b-a22b", "num_layers": 2, "num_experts": 128, "top_k": 8, "hidden_size": 4096, "intermediate_size": 1536}


def _routes(rng, layers, tokens, experts=128, k=8):
    return np.stack([np.stack([rng.choice(experts, size=k, replace=False) for _ in range(tokens)]) for _ in range(layers)])


def _graph_platform(name, world, card, graph, solver):
    return Platform.from_spec({"schema": "moeving-platform-v1", "name": name, "kind": "resource_graph_wpf", "world_size": world, "card": card, "card_profile": f"cards/{card}.json", "graph": graph, "solver": solver, "report_solver": solver, "fixed_iterations": 3})


def test_exported_pcie_graph_scores_identically_and_prices_moves():
    rng = np.random.default_rng(1)
    pcie = Platform.load("rtx3090_pcie_8x")
    spec = graph_spec_from_model(build_numa_wpf(fixed_iterations=None), name="pcie_export", node_by_rank=(0, 0, 0, 0, 1, 1, 1, 1))
    assert sorted({r["class"] for r in spec["resources"].values()}) == ["host_shm", "pcie"]
    graph = _graph_platform("pcie_as_graph", 8, "rtx3090", spec, "exact")
    trace = RoutedStepTrace(_routes(rng, 2, 320), num_experts=128, world_size=8)
    owners = trace.block_owner_baseline()
    for model in ("qwen235b", "dsv4flash"):
        assert graph.score(model, trace, owners) == pcie.score(model, trace, owners)
    small = load_model_profile(SMALL)
    scorer = graph.incremental(small, trace, owners)
    reference = pcie.incremental(small, trace, owners)
    assert scorer.total_fast() == pytest.approx(reference.total_fast(), rel=1e-12)
    assert scorer.score_exact("A") == pytest.approx(reference.score_exact("A"), rel=1e-12)
    a, b = 0, 64
    assert scorer.peek_swap(0, a, b) == pytest.approx(reference.peek_swap(0, a, b), rel=1e-12)
    fp = floor_params_for(graph, small, trace)
    fq = floor_params_for(pcie, small, trace)
    assert (fp.tx_bytes_per_ns, fp.rx_bytes_per_ns) == (fq.tx_bytes_per_ns, fq.rx_bytes_per_ns) == (25.0, 25.0)
    assert fp.floor_hull_lines == fq.floor_hull_lines


def test_exported_mesh_graph_scores_identically():
    rng = np.random.default_rng(2)
    wafer = Platform.load("wafer_4x4_16")
    spec = graph_spec_from_model(build_mesh_wpf(fixed_iterations=3, route="xy", world=16), name="mesh_export")
    assert spec["latency_ns"] is not None and spec["startup_ns"] == 100.0
    graph = _graph_platform("mesh_as_graph", 16, "a100", spec, "k3")
    trace = RoutedStepTrace(_routes(rng, 2, 320), num_experts=128, world_size=16)
    owners = trace.block_owner_baseline()
    assert graph.score("qwen235b", trace, owners) == wafer.score("qwen235b", trace, owners)
    small = load_model_profile(SMALL)
    fm = floor_params_for(graph, small, trace)
    fw = floor_params_for(wafer, small, trace)
    assert (fm.tx_bytes_per_ns, fm.rx_bytes_per_ns) == (fw.tx_bytes_per_ns, fw.rx_bytes_per_ns) == (640.0, 640.0)
    scorer = IncrementalScorer(build_graph_profile(GraphBindingSpec(graph=spec, card="a100", solver="k3"), small), small, PlacementState(trace, owners))
    assert scorer.total_fast() == pytest.approx(scorer.score_exact("A"), rel=1e-12)


def test_graph_json_round_trip_and_relative_paths(tmp_path: Path):
    spec = graph_spec_from_model(build_numa_wpf(fixed_iterations=None), name="rt")
    path = tmp_path / "graphs" / "rt.json"
    path.parent.mkdir()
    path.write_text(json.dumps(spec))
    assert load_graph_spec(path) == validate_graph_spec(spec)
    platform_json = tmp_path / "box.json"
    platform_json.write_text(json.dumps({"schema": "moeving-platform-v1", "name": "box", "kind": "resource_graph_wpf", "world_size": 8, "card": "rtx3090", "card_profile": "cards/rtx3090.json", "graph": "graphs/rt.json", "solver": "k3", "fixed_iterations": 3}))
    platform = Platform.load(platform_json)
    assert platform.provenance["binding"] == "resource_graph_wpf_v1"
    assert platform.spec["graph"]["world"] == 8
    with pytest.raises(ValueError, match="world"):
        Platform.from_spec({"schema": "moeving-platform-v1", "name": "bad", "kind": "resource_graph_wpf", "world_size": 4, "card": "rtx3090", "card_profile": "cards/rtx3090.json", "graph": spec, "solver": "k3", "fixed_iterations": 3})


def test_unknown_classes_block_binding_but_not_fitting():
    spec = graph_spec_from_model(build_numa_wpf(fixed_iterations=None), name="u")
    for res in spec["resources"].values():
        if res["class"] == "host_shm":
            res["capacity_bytes_per_ns"] = None
    capacity, unknown = resolve_capacities(spec)
    assert unknown == ["host_shm"] and all(k.startswith("pcie") for k in capacity)
    with pytest.raises(ValueError, match="without capacity"):
        build_graph_wpf(spec, fixed_iterations=3)
    spec["classes"] = {"host_shm": {"capacity_bytes_per_ns": 19.0}}
    assert resolve_capacities(spec)[1] == []
    model = build_graph_wpf(spec, fixed_iterations=3)
    assert model.capacity_bytes_per_ns["host_shm/write/0"] == 19.0
    with pytest.raises(ValueError, match="invalid port"):
        bad = json.loads(json.dumps(spec))
        bad["resources"]["pcie/gpu_tx/0"]["ports"] = [{"kind": "up", "rank": 0}]
        validate_graph_spec(bad)


def test_rate_bounds_fall_back_to_cuts_without_ports():
    spec = graph_spec_from_model(build_numa_wpf(fixed_iterations=None), name="cuts")
    for res in spec["resources"].values():
        res.pop("ports", None)
    assert rank_rate_bounds(spec) == (25.0, 25.0)
