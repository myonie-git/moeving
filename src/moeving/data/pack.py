"""Pack a research-tree routing corpus into ``moeving-corpus-v1``.

The research tree stores a served week as an index (``corpus_index_*.jsonl``,
one row per request in arrival order) plus shards ``<prefix>_NNNN.jsonl`` /
``<prefix>_NNNN.u8`` (``uint8 [tokens, layers, top_k]`` expert ids, the jsonl
giving each request's ``off`` and ``g`` inside its shard).  No text is stored
in either layout.  ``pack_corpus`` streams the requests in index order into
:func:`moeving.runtime.corpus.write_corpus`, keeps the request metadata that
describes the workload (conversation hash, source model, finish reason,
generated-token count), lifts the capture settings that are constant across
the corpus into the manifest, and then re-opens the result to compare a
sample of requests bit for bit with the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from moeving.runtime.corpus import Corpus, write_corpus

# request-row fields kept from the research index (besides the format's own)
ROW_EXTRAS = ("hash", "src_model", "finish", "gtc", "capped")
# capture settings: lifted into the manifest when constant, kept per row otherwise
CAPTURE_KEYS = {"align": "alignment", "maxlen": "max_model_len", "maxnew": "max_new_tokens", "tp": "tensor_parallel", "pp": "pipeline_parallel", "dtype": "route_dtype"}


def _sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_shard_table(shard_dir: str | Path, prefix: str, *, num_layers: int, top_k: int) -> tuple[dict[str, tuple[int, int, int]], list[Path]]:
    """``uid -> (shard, off, g)`` and the shard ``.u8`` paths of a research corpus."""

    shard_dir = Path(shard_dir)
    metas = sorted(shard_dir.glob(f"{prefix}_*.jsonl"))
    if not metas:
        raise FileNotFoundError(f"no shards named {prefix}_*.jsonl under {shard_dir}")
    width = int(num_layers) * int(top_k)
    table: dict[str, tuple[int, int, int]] = {}
    paths: list[Path] = []
    for sid, meta in enumerate(metas):
        u8 = meta.with_suffix(".u8")
        if not u8.is_file():
            raise FileNotFoundError(u8)
        size = u8.stat().st_size
        if size % width:
            raise ValueError(f"{u8.name}: byte size is not a multiple of layers*top_k")
        expected = 0
        for line in meta.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            uid, off, g = str(rec["uid"]), int(rec["off"]), int(rec["g"])
            if off != expected:
                raise ValueError(f"{meta.name}: shard rows are not contiguous at {uid}")
            if uid in table:
                raise ValueError(f"duplicate uid across shards: {uid}")
            table[uid] = (sid, off, g)
            expected = off + g
        if expected != size // width:
            raise ValueError(f"{u8.name}: shard token count {size // width} differs from its jsonl ({expected})")
        paths.append(u8)
    return table, paths


def iter_packed_corpus(index_path: str | Path, shard_dir: str | Path, prefix: str, *, num_layers: int, top_k: int) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """``(fields, routes[g, L, K])`` per request, in index (arrival) order."""

    table, paths = read_shard_table(shard_dir, prefix, num_layers=num_layers, top_k=top_k)
    maps = [np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, int(num_layers), int(top_k)) for p in paths]
    seen = 0
    with Path(index_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            uid = str(rec["uid"])
            loc = table.get(uid)
            if loc is None:
                raise ValueError(f"index uid missing from the shards: {uid}")
            sid, off, g = loc
            if int(rec["g"]) != g:
                raise ValueError(f"decode length of {uid} differs between index and shard")
            fields: dict[str, Any] = {
                "uid": uid,
                "ts": rec.get("ts_norm") or rec["ts"],
                "g": g,
                "ptc": int(rec.get("ptc", 0) or 0),
                "first": bool(rec["first"]) if "first" in rec else int(rec.get("turn", 1)) <= 1,
                "turn": int(rec.get("turn", 1)),
            }
            for key in ROW_EXTRAS:
                if key in rec:
                    fields[key] = rec[key]
            for key in CAPTURE_KEYS:
                if key in rec:
                    fields["_capture_" + key] = rec[key]
            seen += 1
            yield fields, np.asarray(maps[sid][off : off + g])
    if seen != len(table):
        raise ValueError(f"index has {seen} rows but the shards hold {len(table)} requests")


def pack_corpus(index_path: str | Path, shard_dir: str | Path, prefix: str, out: str | Path, *, model: str, num_layers: int = 94, num_experts: int = 128, top_k: int = 8, shard_gb: float | None = 20.0, verify: int = 200, seed: int = 0, notes: str = "") -> dict[str, Any]:
    """Convert one research corpus; returns the pack report (also written to ``out/PACK_REPORT.json``)."""

    index_path, shard_dir, out = Path(index_path), Path(shard_dir), Path(out)
    width = int(num_layers) * int(top_k)
    shard_tokens = None if shard_gb is None else max(1, int(float(shard_gb) * 1e9 // width))

    capture: dict[str, Any] = {}
    varying: set[str] = set()

    def stream() -> Iterator[tuple[dict[str, Any], np.ndarray]]:
        for fields, routes in iter_packed_corpus(index_path, shard_dir, prefix, num_layers=num_layers, top_k=top_k):
            row = {k: v for k, v in fields.items() if not k.startswith("_capture_")}
            for key, name in CAPTURE_KEYS.items():
                if "_capture_" + key not in fields:
                    continue
                value = fields["_capture_" + key]
                if name in varying:
                    row[name] = value
                elif name not in capture:
                    capture[name] = value
                elif capture[name] != value:
                    varying.add(name)
                    row[name] = value
            yield row, routes

    extra_meta = {
        "model": model,
        "source": {"index": index_path.name, "index_sha256": _sha256_file(index_path), "shard_prefix": prefix},
        "text": "none: expert ids and request metadata only",
    }
    meta = write_corpus(out, stream(), num_layers=num_layers, num_experts=num_experts, top_k=top_k, notes=notes, shard_tokens=shard_tokens, extra_meta=extra_meta)
    # capture settings that stayed constant are corpus-level facts; varying ones were kept per row
    meta["capture"] = {k: v for k, v in capture.items() if k not in varying}
    if varying:
        meta["capture_varies_per_request"] = sorted(varying)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    report = verify_pack(out, index_path, shard_dir, prefix, samples=verify, seed=seed)
    report["manifest"] = {k: meta[k] for k in ("schema", "model", "requests", "tokens", "num_layers", "num_experts", "top_k")}
    report["files"] = [f["file"] for f in meta.get("routes_files", [])] or [meta.get("routes_file")]
    (out / "PACK_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["ok"]:
        raise RuntimeError(f"pack verification failed: {report}")
    return report


def verify_pack(out: str | Path, index_path: str | Path, shard_dir: str | Path, prefix: str, *, samples: int = 200, seed: int = 0) -> dict[str, Any]:
    """Re-open the packed corpus and compare requests bit for bit with the source."""

    out = Path(out)
    corpus = Corpus.open(out)
    table, paths = read_shard_table(shard_dir, prefix, num_layers=corpus.n_layers, top_k=corpus.top_k)
    maps = [np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, corpus.n_layers, corpus.top_k) for p in paths]
    n = corpus.n_requests
    problems: list[str] = []
    if n != len(table):
        problems.append(f"request count {n} != source {len(table)}")
    source_tokens = sum(g for _, _, g in table.values())
    if corpus.tokens != source_tokens:
        problems.append(f"token count {corpus.tokens} != source {source_tokens}")
    rng = np.random.default_rng(seed)
    picks = sorted(set([0, n - 1] + rng.integers(0, n, size=min(samples, n)).tolist())) if n else []
    checked_tokens = 0
    for rid in picks:
        uid = str(corpus.uids[rid])
        sid, off, g = table[uid]
        src = np.asarray(maps[sid][off : off + g])
        got = corpus.request_routes(rid)
        if got.shape != src.shape or not np.array_equal(got, src):
            problems.append(f"routes differ for {uid}")
        checked_tokens += g
    # scattered single tokens (exercises the sharded table's gather path)
    if n:
        rid = rng.integers(0, n, size=min(4096, n))
        rid = rid[corpus.lengths[rid] > 0]
        pos = (rng.random(len(rid)) * corpus.lengths[rid]).astype(np.int64)
        got = corpus.routes(rid, pos)  # [L, n, K]
        for i, (r, p) in enumerate(zip(rid.tolist(), pos.tolist(), strict=True)):
            sid, off, g = table[str(corpus.uids[r])]
            if not np.array_equal(got[:, i, :], np.asarray(maps[sid][off + p], dtype=np.int64)):
                problems.append(f"token routes differ for request {r} position {p}")
                break
    return {"ok": not problems, "problems": problems, "requests": n, "tokens": corpus.tokens, "sampled_requests": len(picks), "sampled_tokens": int(checked_tokens), "scattered_tokens": int(len(rid)) if n else 0}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--index", required=True, help="corpus_index_*.jsonl of the research corpus")
    p.add_argument("--shards", required=True, help="directory holding <prefix>_NNNN.jsonl/.u8")
    p.add_argument("--prefix", required=True)
    p.add_argument("--out", required=True, help="output corpus directory (moeving-corpus-v1)")
    p.add_argument("--model", required=True, help="model id the routes were captured from (e.g. qwen235b)")
    p.add_argument("--num-layers", type=int, default=94)
    p.add_argument("--num-experts", type=int, default=128)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--shard-gb", type=float, default=20.0, help="max size of one routes file; 0 = single file")
    p.add_argument("--verify", type=int, default=200, help="requests compared bit for bit after packing")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--notes", default="")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = pack_corpus(args.index, args.shards, args.prefix, args.out, model=args.model, num_layers=args.num_layers, num_experts=args.num_experts, top_k=args.top_k, shard_gb=None if args.shard_gb <= 0 else args.shard_gb, verify=args.verify, seed=args.seed, notes=args.notes)
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
