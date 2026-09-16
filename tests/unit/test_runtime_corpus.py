"""Request corpora: on-disk format, subsets and homes, the admission predictor."""

from __future__ import annotations

import json

import numpy as np
import pytest

from moeving.runtime.controller import drift_distance
from moeving.runtime.corpus import (
    CORPUS_SCHEMA,
    CausalPredictor,
    Corpus,
    UniformPredictor,
    fit_aggregate_profiles,
    load_aggregate_profiles,
    log2_bin,
    save_aggregate_profiles,
    synthetic_corpus,
    synthetic_requests,
    write_corpus,
)

L, E, K, W = 3, 16, 3, 4


def test_write_and_open_round_trip(tmp_path):
    requests = synthetic_requests(12, num_layers=L, num_experts=E, top_k=K, seed=1, mean_length=10)
    meta = write_corpus(tmp_path / "corpus", requests, num_layers=L, num_experts=E, top_k=K, notes="test")
    assert meta["schema"] == CORPUS_SCHEMA and meta["requests"] == 12 and meta["tokens"] == sum(len(r) for _, r in requests)
    c = Corpus.open(tmp_path / "corpus", world_size=W)
    assert c.n_requests == 12 and c.tokens == meta["tokens"] and (c.n_layers, c.num_experts, c.top_k) == (L, E, K)
    assert np.array_equal(c.lengths, [len(r) for _, r in requests])
    assert np.array_equal(c.homes, np.arange(12) % W)
    for rid in (0, 5, 11):
        assert np.array_equal(c.request_routes(rid), requests[rid][1])
    ids, pos = [3, 3, 7], [0, 2, 1]
    routes = c.routes(ids, pos)
    assert routes.shape == (L, 3, K) and routes.dtype == np.int64
    for i, (rid, p) in enumerate(zip(ids, pos, strict=True)):
        assert np.array_equal(routes[:, i, :], requests[rid][1][p])
    rows = [json.loads(line) for line in (tmp_path / "corpus" / "requests.jsonl").read_text().splitlines()]
    assert [r["uid"] for r in rows] == [f["uid"] for f, _ in requests] and rows[3]["off"] == sum(len(r) for _, r in requests[:3])
    assert c.describe()["requests"] == 12


def test_subset_keeps_source_homes_and_validates():
    c = synthetic_corpus(20, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=2, mean_length=6)
    sub = c.subset([1, 5, 6, 13])
    assert sub.n_requests == 4 and np.array_equal(sub.homes, np.array([1, 5, 6, 13]) % W)
    assert np.array_equal(sub.request_routes(2), c.request_routes(6))
    assert np.array_equal(sub.routes([2], [0])[:, 0, :], c.request_routes(6)[0])
    rng_sub = c.subset_source_range(5, 9)
    assert rng_sub.n_requests == 4 and np.array_equal(rng_sub.source_index, [5, 6, 7, 8])
    with pytest.raises(ValueError, match="increasing"):
        c.subset([5, 1])
    with pytest.raises(ValueError, match="position"):
        c.routes([0], [int(c.lengths[0])])
    with pytest.raises(ValueError, match="chronological"):
        Corpus.from_requests([({"ts": 2.0}, np.zeros((1, L, K), dtype=np.uint8)), ({"ts": 1.0}, np.zeros((1, L, K), dtype=np.uint8))], num_layers=L, num_experts=E, top_k=K)
    with pytest.raises(ValueError, match="out of range"):
        Corpus.from_requests([({}, np.full((1, L, K), E, dtype=np.int64))], num_layers=L, num_experts=E, top_k=K)
    with pytest.raises(ValueError, match="bytes"):
        Corpus.from_requests([({}, np.zeros((1, L, K), dtype=np.int64))], num_layers=L, num_experts=300, top_k=K)


def test_histogram_and_counts_agree_with_the_routes():
    c = synthetic_corpus(8, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=3, mean_length=12)
    h = c.histogram(2)
    assert h.shape == (L, E) and np.allclose(h.sum(axis=-1), 1.0)
    r = c.request_routes(2)
    assert np.allclose(h[0] * (len(r) * K), np.bincount(r[:, 0].ravel(), minlength=E))  # K assignments per token
    counts = c.counts([1, 4])
    expect = sum(np.stack([np.bincount(c.request_routes(rid)[:, layer].ravel(), minlength=E) for layer in range(L)]) for rid in (1, 4))
    assert np.array_equal(counts, expect) and counts.sum() == (c.lengths[1] + c.lengths[4]) * L * K


def test_synthetic_drift_rotates_the_hot_set():
    drifting = synthetic_corpus(60, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=4, mean_length=8, drift_period=20)
    steady = synthetic_corpus(60, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=4, mean_length=8, drift_period=0)
    first, last = np.arange(0, 20), np.arange(40, 60)
    d_drift = drift_distance(drifting.counts(last), drifting.counts(first) / drifting.counts(first).sum(axis=-1, keepdims=True))
    d_steady = drift_distance(steady.counts(last), steady.counts(first) / steady.counts(first).sum(axis=-1, keepdims=True))
    assert d_drift > 0.15 > d_steady


def test_aggregate_profiles_and_predictor_round_trip(tmp_path):
    c = synthetic_corpus(40, num_layers=L, num_experts=E, top_k=K, world_size=W, seed=5, mean_length=10)
    profiles = fit_aggregate_profiles(c, range(30), max_bin=12, min_bin_count=3, shrinkage=2.0)
    assert profiles.global_count == 30 and profiles.bin_counts.sum() == 30
    table = profiles.materialized()
    assert table.shape == (13, 2, L, E) and np.allclose(table.sum(axis=-1), 1.0) and (table > 0).all()
    empty = [(b, t) for b in range(13) for t in range(2) if profiles.bin_counts[b, t] < 3]
    assert empty and all(np.allclose(table[b, t], profiles.global_profile()) for b, t in empty)
    path = save_aggregate_profiles(tmp_path / "profiles.npz", profiles)
    loaded = load_aggregate_profiles(path)
    assert np.array_equal(loaded.bin_sums, profiles.bin_sums) and loaded.max_bin == 12 and loaded.shrinkage == 2.0
    predictor = CausalPredictor(c, loaded)
    p = predictor.predict([31, 35])
    bins = log2_bin(c.prompt_tokens[[31, 35]], 12)
    assert p.shape == (2, L, E) and np.allclose(p.sum(-1), 1.0)
    assert np.array_equal(p[0], table[bins[0], int(not c.first[31])])
    predictor.complete(31)
    u = UniformPredictor(L, E).predict([0, 1, 2])
    assert u.shape == (3, L, E) and np.allclose(u, 1.0 / E)
    assert log2_bin(np.array([0, 1, 7, 8, 100000]), 4).tolist() == [0, 1, 3, 3, 4]
