import json

import numpy as np
import pytest

from moeving.data.fetch import verify_corpus
from moeving.data.pack import iter_packed_corpus, pack_corpus
from moeving.runtime.corpus import Corpus, RouteShards, write_corpus

L, K, E = 4, 2, 8


def _research_corpus(root, *, n_requests=9, shards=2, seed=0):
    """A research-tree corpus: index jsonl + <prefix>_NNNN.{jsonl,u8}; returns per-request routes."""

    rng = np.random.default_rng(seed)
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True)
    lengths = rng.integers(1, 40, size=n_requests)
    if n_requests > 3:
        lengths[3] = 0  # a request that was cut before its first decode token
    routes = [rng.integers(0, E, size=(int(g), L, K)).astype(np.uint8) for g in lengths]
    per_shard = [list(range(i, n_requests, shards)) for i in range(shards)]
    stamps = [f"2024-09-16 00:00:{i * 5:02d}" if i % 2 else f"2024-09-16T00:00:{i * 5:02d}" for i in range(n_requests)]
    for sid, ids in enumerate(per_shard):
        off = 0
        with (shard_dir / f"wk_{sid:04d}.jsonl").open("w") as meta, (shard_dir / f"wk_{sid:04d}.u8").open("wb") as u8:
            for rid in ids:
                meta.write(json.dumps({"uid": f"cap#{rid}", "off": off, "g": int(lengths[rid]), "ts": stamps[rid]}) + "\n")
                u8.write(routes[rid].tobytes())
                off += int(lengths[rid])
    with (root / "corpus_index_wk.jsonl").open("w") as idx:
        for rid in range(n_requests):
            idx.write(json.dumps({"uid": f"cap#{rid}", "ts": stamps[rid], "ts_norm": stamps[rid].replace("T", " "), "g": int(lengths[rid]), "ptc": 10 + rid, "first": rid % 3 == 0, "turn": 1 + rid % 3, "hash": f"h{rid}", "src_model": "m", "finish": "stop", "gtc": int(lengths[rid]) + 1, "maxlen": 4096, "maxnew": 512, "tp": 4, "pp": 1, "align": "prompt_plus_generated_minus_last", "dtype": "int32", "dir": "cap", "idx": rid}) + "\n")
    return routes


def test_pack_round_trip_with_sharded_output(tmp_path):
    routes = _research_corpus(tmp_path / "src")
    out = tmp_path / "packed"
    # shard_gb chosen so several output files are needed (width L*K = 8 bytes per token)
    report = pack_corpus(tmp_path / "src" / "corpus_index_wk.jsonl", tmp_path / "src" / "shards", "wk", out, model="toy", num_layers=L, num_experts=E, top_k=K, shard_gb=50 * 8 / 1e9, verify=50)
    assert report["ok"], report
    meta = json.loads((out / "manifest.json").read_text())
    assert len(meta["routes_files"]) > 1 and meta["model"] == "toy"
    assert meta["capture"] == {"alignment": "prompt_plus_generated_minus_last", "max_model_len": 4096, "max_new_tokens": 512, "tensor_parallel": 4, "pipeline_parallel": 1, "route_dtype": "int32"}
    corpus = Corpus.open(out, world_size=4)
    assert corpus.n_requests == len(routes) and corpus.tokens == sum(len(r) for r in routes)
    for rid, src in enumerate(routes):
        assert np.array_equal(corpus.request_routes(rid), src)
    rows = [json.loads(l) for l in (out / "requests.jsonl").read_text().splitlines()]
    assert rows[1]["hash"] == "h1" and rows[1]["src_model"] == "m" and rows[1]["gtc"] == len(routes[1]) + 1
    assert "maxlen" not in rows[1] and "dir" not in rows[1]
    assert np.all(np.diff(corpus.ts) >= 0)
    # scattered tokens across output files
    ids = np.array([0, 1, 2, 4, 8]); pos = np.array([0, len(routes[1]) - 1, 0, len(routes[4]) // 2, 0])
    got = corpus.routes(ids, pos)
    for i, (r, p) in enumerate(zip(ids, pos, strict=True)):
        assert np.array_equal(got[:, i, :], routes[r][p])
    assert verify_corpus(out)["ok"]
    assert (out / "PACK_REPORT.json").is_file()


def test_verify_detects_corruption(tmp_path):
    _research_corpus(tmp_path / "src", n_requests=4, shards=1)
    out = tmp_path / "packed"
    pack_corpus(tmp_path / "src" / "corpus_index_wk.jsonl", tmp_path / "src" / "shards", "wk", out, model="toy", num_layers=L, num_experts=E, top_k=K, shard_gb=None, verify=4)
    meta = json.loads((out / "manifest.json").read_text())
    assert "routes_file" in meta and "routes_sha256" in meta
    path = out / meta["routes_file"]
    data = bytearray(path.read_bytes()); data[3] ^= 1; path.write_bytes(bytes(data))
    report = verify_corpus(out)
    assert not report["ok"] and any("sha256" in p for p in report["problems"])


def test_iter_packed_corpus_rejects_length_mismatch(tmp_path):
    _research_corpus(tmp_path / "src", n_requests=3, shards=1)
    idx = tmp_path / "src" / "corpus_index_wk.jsonl"
    rows = [json.loads(l) for l in idx.read_text().splitlines()]
    rows[0]["g"] += 1
    idx.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="decode length"):
        list(iter_packed_corpus(idx, tmp_path / "src" / "shards", "wk", num_layers=L, top_k=K))


def test_route_shards_indexing():
    a = np.arange(3 * L * K, dtype=np.uint8).reshape(3, L, K)
    b = (np.arange(5 * L * K, dtype=np.uint8) + 100).reshape(5, L, K)
    full = np.concatenate([a, b])
    shards = RouteShards([a, b])
    assert shards.shape == full.shape and len(shards) == 8
    assert np.array_equal(shards[1:3], full[1:3]) and np.array_equal(shards[2:6], full[2:6]) and np.array_equal(shards[5:8], full[5:8])
    assert shards[4:4].shape == (0, L, K)
    assert np.array_equal(shards[np.array([7, 0, 3, 2])], full[[7, 0, 3, 2]])
    assert np.array_equal(shards[np.int64(6)], full[6])
    with pytest.raises(IndexError):
        shards[np.array([8])]


def test_write_corpus_sharded_and_single(tmp_path):
    rng = np.random.default_rng(1)
    reqs = [({"uid": f"r{i}", "ts": float(i), "note": "x"}, rng.integers(0, E, size=(int(g), L, K))) for i, g in enumerate([5, 7, 0, 30, 2])]
    meta = write_corpus(tmp_path / "s", reqs, num_layers=L, num_experts=E, top_k=K, shard_tokens=10)
    assert [f["tokens"] for f in meta["routes_files"]] == [5, 7, 30, 2]  # the empty request joins a file; 30 > limit gets its own
    c = Corpus.open(tmp_path / "s")
    for i, (_, r) in enumerate(reqs):
        assert np.array_equal(c.request_routes(i), r)
    assert verify_corpus(tmp_path / "s")["ok"]
    meta1 = write_corpus(tmp_path / "one", reqs, num_layers=L, num_experts=E, top_k=K)
    assert meta1["routes_file"] == "routes.u8" and verify_corpus(tmp_path / "one")["ok"]
