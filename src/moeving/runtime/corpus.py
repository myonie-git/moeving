"""Request corpora for the replay: routed decode tokens of real requests.

A corpus is the routing record of a served workload: for every request, in
arrival order, the expert ids its decode tokens were routed to at every MoE
layer.  The replay re-serves the requests through a modelled cluster, so the
corpus carries no text, only expert ids and request metadata.

On-disk layout (``moeving-corpus-v1``)::

    root/
      manifest.json    geometry and counts (see :func:`write_corpus`)
      requests.jsonl   one row per request, chronological:
                       {"uid", "ts", "g", "ptc", "first", "turn", "off"}
      routes.u8        uint8 [tokens, layers, top_k], all requests back to back
                       (or several files ``routes_0000.u8, ...`` listed in the
                       manifest's ``routes_files``; a request never straddles two)

``g`` is the decode length in tokens, ``ptc`` the prompt token count, ``first``
whether the request opens a conversation, ``turn`` its turn index, ``off`` the
request's first row in the routes table.  Extra scalar fields of a request
row (a conversation hash, the source model, ...) are kept verbatim.  Expert
ids must fit in a byte (``num_experts <= 256``).  A request's home rank is its chronological row
modulo the world size, so the same corpus serves any world size and a subset
keeps the homes of the full corpus.

The admission predictor of the multi-cluster dispatcher lives here too:
:class:`AggregateProfiles` (per-layer expert distributions aggregated by
prompt-length bin and first/later turn) and :class:`CausalPredictor`, which
predicts a request's expert distribution before any of its tokens is served.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CORPUS_SCHEMA = "moeving-corpus-v1"
PROFILE_SCHEMA = "moeving-aggregate-profiles-v1"
REQUEST_FIELDS = ("uid", "ts", "g", "ptc", "first", "turn", "off")


def _normalize_ts(value: Any) -> float:
    """Timestamps as float seconds (numbers, or ISO-8601 strings)."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
    elif isinstance(value, str):
        from datetime import datetime

        text = value.strip()
        try:
            ts = float(text)
        except ValueError:
            ts = datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    else:
        raise ValueError(f"unsupported timestamp {value!r}")
    if not math.isfinite(ts):
        raise ValueError("timestamps must be finite")
    return ts


class RouteShards:
    """A ``uint8 [tokens, L, K]`` table spread over several memory-mapped files.

    Behaves like the array the loader needs: ``shape``, ``len``, slices and
    integer-array indexing with global token indices.
    """

    def __init__(self, maps: Sequence[np.ndarray]) -> None:
        if not maps:
            raise ValueError("at least one routes file is required")
        self.maps = [np.asarray(m) for m in maps]
        shapes = {m.shape[1:] for m in self.maps}
        if len(shapes) != 1 or any(m.ndim != 3 for m in self.maps):
            raise ValueError("all routes files must be [tokens, layers, top_k] with the same geometry")
        self.starts = np.cumsum([0] + [int(len(m)) for m in self.maps]).astype(np.int64)
        self.shape = (int(self.starts[-1]),) + tuple(int(x) for x in self.maps[0].shape[1:])
        self.ndim = 3
        self.dtype = self.maps[0].dtype

    def __len__(self) -> int:
        return self.shape[0]

    def _locate(self, idx: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.starts, idx, side="right") - 1

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1:
                raise IndexError("routes slices must be contiguous")
            if stop <= start:
                return np.zeros((0,) + self.shape[1:], dtype=self.dtype)
            first, last = int(self._locate(np.asarray([start]))[0]), int(self._locate(np.asarray([stop - 1]))[0])
            pieces = [self.maps[s][max(start, self.starts[s]) - self.starts[s] : min(stop, self.starts[s + 1]) - self.starts[s]] for s in range(first, last + 1)]
            return pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=0)
        idx = np.asarray(key, dtype=np.int64)
        if idx.ndim == 0:
            s = int(self._locate(idx[None])[0])
            return self.maps[s][int(idx) - self.starts[s]]
        if len(idx) and (idx.min() < 0 or idx.max() >= len(self)):
            raise IndexError("routes index out of range")
        shard = self._locate(idx)
        out = np.empty((len(idx),) + self.shape[1:], dtype=self.dtype)
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.maps[s][idx[m] - self.starts[s]]
        return out


class Corpus:
    """Routed requests, opened from disk or built in memory."""

    def __init__(self, table: Mapping[str, np.ndarray], routes_tlk: np.ndarray, *, meta: Mapping[str, Any], root: Path | None = None, source_index: np.ndarray | None = None, world_size: int = 8) -> None:
        self.meta = dict(meta)
        self.root = None if root is None else Path(root)
        self.n_layers = int(meta["num_layers"])
        self.num_experts = int(meta["num_experts"])
        self.top_k = int(meta["top_k"])
        self.world_size = int(world_size)
        if self.world_size < 1:
            raise ValueError("world_size must be positive")
        self.uids = np.asarray(table["uid"])
        self.ts = np.asarray(table["ts"], dtype=np.float64)
        self.lengths = np.asarray(table["g"], dtype=np.int64)
        self.prompt_tokens = np.asarray(table["ptc"], dtype=np.int64)
        self.first = np.asarray(table["first"], dtype=bool)
        self.turn = np.asarray(table["turn"], dtype=np.int64)
        self.offsets = np.asarray(table["off"], dtype=np.int64)
        self.n_requests = int(len(self.uids))
        n = self.n_requests
        for name, arr in (("ts", self.ts), ("g", self.lengths), ("ptc", self.prompt_tokens), ("first", self.first), ("turn", self.turn), ("off", self.offsets)):
            if arr.shape != (n,):
                raise ValueError(f"request field {name} must have one value per request")
        if (self.lengths < 0).any() or (self.prompt_tokens < 0).any() or (self.offsets < 0).any():
            raise ValueError("lengths, prompt counts and offsets must be nonnegative")
        self.source_index = np.arange(n, dtype=np.int64) if source_index is None else np.asarray(source_index, dtype=np.int64)
        if self.source_index.shape != (n,):
            raise ValueError("source_index must have one row per request")
        self._routes = routes_tlk
        if routes_tlk.ndim != 3 or routes_tlk.shape[1:] != (self.n_layers, self.top_k):
            raise ValueError("routes must be [tokens, layers, top_k]")
        if n and (self.offsets + self.lengths).max() > routes_tlk.shape[0]:
            raise ValueError("request offsets exceed the routes table")
        if n and (np.diff(self.ts) < 0).any():
            raise ValueError("requests must be chronological")

    # ---------------------------------------------------------------- io
    @classmethod
    def open(cls, root: str | Path, *, world_size: int = 8) -> Corpus:
        root = Path(root)
        meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if meta.get("schema") != CORPUS_SCHEMA:
            raise ValueError(f"unsupported corpus schema {meta.get('schema')!r}")
        rows = [json.loads(line) for line in (root / meta.get("requests_file", "requests.jsonl")).read_text(encoding="utf-8").splitlines() if line.strip()]
        table = _table_from_rows(rows)
        routes = open_routes(root, meta)
        if int(meta.get("tokens", routes.shape[0])) != routes.shape[0]:
            raise ValueError("manifest token count does not match the routes files")
        return cls(table, routes, meta=meta, root=root, world_size=world_size)

    @classmethod
    def from_requests(cls, requests: Sequence[tuple[Mapping[str, Any], np.ndarray]], *, num_layers: int, num_experts: int, top_k: int, world_size: int = 8, notes: str = "") -> Corpus:
        """In-memory corpus from ``(fields, routes_tlk)`` pairs (see :func:`write_corpus`)."""

        rows, blocks, off = [], [], 0
        for fields, routes in requests:
            block = _check_routes(routes, num_layers, num_experts, top_k)
            rows.append(_request_row(fields, off, len(block)))
            blocks.append(block)
            off += len(block)
        routes_tlk = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, num_layers, top_k), dtype=np.uint8)
        meta = {"schema": CORPUS_SCHEMA, "num_layers": int(num_layers), "num_experts": int(num_experts), "top_k": int(top_k), "requests": len(rows), "tokens": int(off), "notes": notes}
        return cls(_table_from_rows(rows), routes_tlk, meta=meta, world_size=world_size)

    # ---------------------------------------------------------- geometry
    def __len__(self) -> int:
        return self.n_requests

    @property
    def tokens(self) -> int:
        return int(self.lengths.sum())

    @property
    def homes(self) -> np.ndarray:
        """Home rank of every request: chronological row modulo the world size."""

        return self.source_index % self.world_size

    def subset(self, ids: Sequence[int]) -> Corpus:
        """The requests ``ids`` (indices into this corpus) as a corpus; homes are kept."""

        sel = np.asarray(ids, dtype=np.int64)
        if sel.ndim != 1 or (len(sel) and (sel.min() < 0 or sel.max() >= self.n_requests)):
            raise ValueError("subset ids out of range")
        if len(sel) and (np.diff(sel) <= 0).any():
            raise ValueError("subset ids must be strictly increasing (chronological)")
        table = {"uid": self.uids[sel], "ts": self.ts[sel], "g": self.lengths[sel], "ptc": self.prompt_tokens[sel], "first": self.first[sel], "turn": self.turn[sel], "off": self.offsets[sel]}
        return Corpus(table, self._routes, meta=self.meta, root=self.root, source_index=self.source_index[sel], world_size=self.world_size)

    def subset_source_range(self, begin: int, end: int) -> Corpus:
        rows = np.flatnonzero((self.source_index >= begin) & (self.source_index < end))
        return self.subset(rows)

    # ------------------------------------------------------------ routes
    def request_routes(self, rid: int) -> np.ndarray:
        """``[g, L, K]`` expert ids of one request."""

        off, g = int(self.offsets[rid]), int(self.lengths[rid])
        return np.asarray(self._routes[off : off + g])

    def routes(self, ids: Sequence[int], positions: Sequence[int]) -> np.ndarray:
        """``[L, n, K]`` expert ids of the given tokens (request ``ids[i]`` at decode position ``positions[i]``)."""

        rid = np.asarray(ids, dtype=np.int64)
        pos = np.asarray(positions, dtype=np.int64)
        if rid.shape != pos.shape or rid.ndim != 1:
            raise ValueError("ids and positions must be 1-D and aligned")
        if len(rid) and ((pos < 0).any() or (pos >= self.lengths[rid]).any()):
            raise ValueError("token position outside the request")
        rows = np.asarray(self._routes[self.offsets[rid] + pos], dtype=np.int64)  # [n, L, K]
        return np.ascontiguousarray(rows.transpose(1, 0, 2))

    def histogram(self, rid: int) -> np.ndarray:
        """Per-layer expert distribution ``[L, E]`` of one request."""

        r = self.request_routes(rid)
        if not len(r):
            return np.full((self.n_layers, self.num_experts), 1.0 / self.num_experts)
        counts = np.stack([np.bincount(r[:, l].ravel(), minlength=self.num_experts) for l in range(self.n_layers)]).astype(np.float64)
        return counts / counts.sum(axis=-1, keepdims=True)

    def counts(self, ids: Sequence[int] | None = None) -> np.ndarray:
        """Summed expert counts ``[L, E]`` over whole requests (all by default)."""

        sel = np.arange(self.n_requests) if ids is None else np.asarray(ids, dtype=np.int64)
        out = np.zeros((self.n_layers, self.num_experts), dtype=np.int64)
        for rid in sel:
            r = self.request_routes(int(rid))
            if len(r):
                for l in range(self.n_layers):
                    out[l] += np.bincount(r[:, l].ravel(), minlength=self.num_experts)
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "schema": CORPUS_SCHEMA,
            "root": None if self.root is None else str(self.root),
            "requests": self.n_requests,
            "tokens": self.tokens,
            "num_layers": self.n_layers,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "world_size": self.world_size,
            "mean_decode_length": float(self.lengths.mean()) if self.n_requests else 0.0,
            "span_seconds": float(self.ts[-1] - self.ts[0]) if self.n_requests else 0.0,
        }


def _check_routes(routes: np.ndarray, num_layers: int, num_experts: int, top_k: int) -> np.ndarray:
    block = np.asarray(routes)
    if block.ndim != 3 or block.shape[1:] != (num_layers, top_k):
        raise ValueError("request routes must be [tokens, layers, top_k]")
    if num_experts > 256:
        raise ValueError("corpus routes are stored as bytes: num_experts must be <= 256")
    if len(block) and (not np.issubdtype(block.dtype, np.integer) or block.min() < 0 or block.max() >= num_experts):
        raise ValueError("expert ids out of range")
    return np.ascontiguousarray(block, dtype=np.uint8)


def _request_row(fields: Mapping[str, Any], off: int, g: int) -> dict[str, Any]:
    row = {
        "uid": str(fields.get("uid", off)),
        "ts": _normalize_ts(fields.get("ts", 0.0)),
        "g": int(g),
        "ptc": int(fields.get("ptc", 0)),
        "first": bool(fields.get("first", True)),
        "turn": int(fields.get("turn", 0)),
        "off": int(off),
    }
    if "g" in fields and int(fields["g"]) != g:
        raise ValueError("declared decode length does not match the routes")
    for key, value in fields.items():
        if key in REQUEST_FIELDS or key in ("ts_norm",):
            continue
        if value is None or isinstance(value, (str, int, float, bool)):
            row[key] = value
    return row


def _table_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "uid": np.array([str(r["uid"]) for r in rows], dtype=object),
        "ts": np.array([_normalize_ts(r["ts"]) for r in rows], dtype=np.float64),
        "g": np.array([int(r["g"]) for r in rows], dtype=np.int64),
        "ptc": np.array([int(r.get("ptc", 0)) for r in rows], dtype=np.int64),
        "first": np.array([bool(r.get("first", True)) for r in rows], dtype=bool),
        "turn": np.array([int(r.get("turn", 0)) for r in rows], dtype=np.int64),
        "off": np.array([int(r["off"]) for r in rows], dtype=np.int64),
    }


def routes_file_names(meta: Mapping[str, Any]) -> list[tuple[str, int]]:
    """``(file, tokens)`` of every routes file named by a manifest."""

    if meta.get("routes_files"):
        return [(str(f["file"]), int(f["tokens"])) for f in meta["routes_files"]]
    return [(str(meta.get("routes_file", "routes.u8")), int(meta["tokens"]))]


def open_routes(root: str | Path, meta: Mapping[str, Any]) -> np.ndarray | RouteShards:
    """Memory-map the routes table (one file or the manifest's ``routes_files``)."""

    root = Path(root)
    L, K = int(meta["num_layers"]), int(meta["top_k"])
    maps = []
    for name, tokens in routes_file_names(meta):
        m = np.memmap(root / name, dtype=np.uint8, mode="r").reshape(-1, L, K)
        if len(m) != tokens:
            raise ValueError(f"{name}: expected {tokens} tokens, found {len(m)}")
        maps.append(m)
    return maps[0] if len(maps) == 1 and not meta.get("routes_files") else RouteShards(maps)


def write_corpus(root: str | Path, requests: Iterable[tuple[Mapping[str, Any], np.ndarray]], *, num_layers: int, num_experts: int, top_k: int, notes: str = "", shard_tokens: int | None = None, extra_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write a corpus from ``(fields, routes_tlk)`` pairs in arrival order.

    ``fields`` may carry ``uid``, ``ts`` (seconds or ISO-8601), ``ptc``,
    ``first`` and ``turn`` (other scalar fields are kept); ``routes_tlk`` is
    ``[g, L, K]`` expert ids.  The routes are streamed to disk, so the corpus
    never has to fit in memory.  With ``shard_tokens`` the routes go to
    ``routes_0000.u8, routes_0001.u8, ...`` of at most that many tokens each
    (a request never straddles two files; a request longer than the limit
    gets a file of its own).  The manifest records every file with its token
    count and SHA-256.  Returns the manifest.
    """

    import hashlib

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    state: dict[str, Any] = {"handle": None, "tokens": 0, "sha": None, "name": None}

    def open_file() -> None:
        name = "routes.u8" if shard_tokens is None else f"routes_{len(files):04d}.u8"
        state.update(handle=(root / name).open("wb"), tokens=0, sha=hashlib.sha256(), name=name)

    def close_file() -> None:
        if state["handle"] is None:
            return
        state["handle"].close()
        files.append({"file": state["name"], "tokens": int(state["tokens"]), "sha256": state["sha"].hexdigest()})
        state["handle"] = None

    off, n, last_ts = 0, 0, -math.inf
    index_sha = hashlib.sha256()
    with (root / "requests.jsonl").open("w", encoding="utf-8") as index:
        open_file()
        for fields, routes in requests:
            block = _check_routes(routes, num_layers, num_experts, top_k)
            row = _request_row(fields, off, len(block))
            if row["ts"] < last_ts:
                raise ValueError("requests must be written in chronological order")
            last_ts = row["ts"]
            if shard_tokens is not None and state["tokens"] and state["tokens"] + len(block) > shard_tokens:
                close_file()
                open_file()
            line = json.dumps(row, separators=(",", ":")) + "\n"
            index.write(line)
            index_sha.update(line.encode("utf-8"))
            data = block.tobytes()
            state["handle"].write(data)
            state["sha"].update(data)
            state["tokens"] += len(block)
            off += len(block)
            n += 1
        close_file()
    meta: dict[str, Any] = {"schema": CORPUS_SCHEMA, "num_layers": int(num_layers), "num_experts": int(num_experts), "top_k": int(top_k), "requests": n, "tokens": int(off), "requests_file": "requests.jsonl", "requests_sha256": index_sha.hexdigest(), "notes": notes}
    if shard_tokens is None:
        meta["routes_file"] = files[0]["file"]
        meta["routes_sha256"] = files[0]["sha256"]
    else:
        meta["routes_files"] = files
        meta["shard_tokens"] = int(shard_tokens)
    if extra_meta:
        for key, value in extra_meta.items():
            meta.setdefault(key, value)
    (root / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def synthetic_requests(num_requests: int, *, num_layers: int, num_experts: int, top_k: int, seed: int = 0, mean_length: float = 48.0, drift_period: int = 0, hot_share: float = 0.25, hot_bias: float = 6.0, ts_gap_s: float = 0.5) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Synthetic requests with a hot expert set that rotates every ``drift_period`` requests.

    For smoke tests and examples only: the routing has no relation to a real
    model.  A quarter of the experts (``hot_share``) draws ``hot_bias`` times
    the probability of the rest; with ``drift_period > 0`` the hot set shifts
    by ``num_experts * hot_share`` ids every period so the distribution drifts.
    """

    rng = np.random.default_rng(seed)
    hot = max(1, int(round(num_experts * hot_share)))
    out = []
    for i in range(num_requests):
        shift = 0 if drift_period <= 0 else (i // drift_period) * hot
        p = np.ones(num_experts)
        p[(np.arange(hot) + shift) % num_experts] *= hot_bias
        p /= p.sum()
        g = max(1, int(rng.poisson(mean_length)))
        routes = np.empty((g, num_layers, top_k), dtype=np.uint8)
        for l in range(num_layers):
            scores = np.log(p)[None, :] + rng.gumbel(size=(g, num_experts))
            routes[:, l, :] = np.argsort(-scores, axis=1)[:, :top_k]
        fields = {"uid": f"syn-{i:06d}", "ts": i * ts_gap_s, "ptc": int(rng.integers(8, 2048)), "first": bool(rng.random() < 0.6), "turn": int(rng.integers(0, 6))}
        out.append((fields, routes))
    return out


def synthetic_corpus(num_requests: int, *, num_layers: int, num_experts: int, top_k: int, world_size: int = 8, seed: int = 0, root: str | Path | None = None, **kwargs: Any) -> Corpus:
    """A synthetic corpus in memory, or written to ``root`` and reopened."""

    requests = synthetic_requests(num_requests, num_layers=num_layers, num_experts=num_experts, top_k=top_k, seed=seed, **kwargs)
    if root is None:
        return Corpus.from_requests(requests, num_layers=num_layers, num_experts=num_experts, top_k=top_k, world_size=world_size, notes="synthetic")
    write_corpus(root, requests, num_layers=num_layers, num_experts=num_experts, top_k=top_k, notes="synthetic")
    return Corpus.open(root, world_size=world_size)


# ------------------------------------------------------------ prediction
def log2_bin(prompt_tokens: np.ndarray, max_bin: int) -> np.ndarray:
    """Prompt-length bin ``floor(log2(ptc + 1))`` capped at ``max_bin``."""

    ptc = np.asarray(prompt_tokens, dtype=np.int64)
    return np.minimum(np.floor(np.log2(ptc + 1)).astype(np.int64), int(max_bin))


@dataclass
class AggregateProfiles:
    """Expert distributions aggregated by (prompt-length bin, first/later turn).

    ``bin_sums[b, t, l, e]`` sums per-request distributions, ``bin_counts[b, t]``
    the requests in the cell.  Cells with fewer than ``min_bin_count`` requests
    fall back to the global profile; every cell is shrunk toward it with
    ``shrinkage`` pseudo-requests.
    """

    bin_sums: np.ndarray
    bin_counts: np.ndarray
    global_sum: np.ndarray
    global_count: int
    max_bin: int
    min_bin_count: int = 32
    shrinkage: float = 16.0

    def global_profile(self) -> np.ndarray:
        L, E = self.global_sum.shape
        if self.global_count <= 0:
            return np.full((L, E), 1.0 / E)
        p = self.global_sum / max(self.global_count, 1)
        return p / p.sum(axis=-1, keepdims=True)

    def materialized(self) -> np.ndarray:
        """``[B, 2, L, E]`` shrunk cell profiles."""

        g = self.global_profile()
        B, T = self.bin_counts.shape
        out = np.empty((B, T, *g.shape), dtype=np.float64)
        for b in range(B):
            for t in range(T):
                n = float(self.bin_counts[b, t])
                if n < self.min_bin_count:
                    out[b, t] = g
                else:
                    p = (self.bin_sums[b, t] + self.shrinkage * g) / (n + self.shrinkage)
                    out[b, t] = p / p.sum(axis=-1, keepdims=True)
        return out


def fit_aggregate_profiles(corpus: Corpus, ids: Sequence[int] | None = None, *, max_bin: int = 18, min_bin_count: int = 32, shrinkage: float = 16.0) -> AggregateProfiles:
    """Fit :class:`AggregateProfiles` on whole requests of a corpus (training split)."""

    sel = np.arange(corpus.n_requests) if ids is None else np.asarray(ids, dtype=np.int64)
    L, E = corpus.n_layers, corpus.num_experts
    bin_sums = np.zeros((max_bin + 1, 2, L, E), dtype=np.float64)
    bin_counts = np.zeros((max_bin + 1, 2), dtype=np.int64)
    global_sum = np.zeros((L, E), dtype=np.float64)
    bins = log2_bin(corpus.prompt_tokens[sel], max_bin)
    later = (~corpus.first[sel]).astype(np.int64)
    n = 0
    for rid, b, t in zip(sel, bins, later, strict=True):
        if corpus.lengths[rid] == 0:
            continue
        h = corpus.histogram(int(rid))
        bin_sums[b, t] += h
        bin_counts[b, t] += 1
        global_sum += h
        n += 1
    return AggregateProfiles(bin_sums, bin_counts, global_sum, n, max_bin, min_bin_count, shrinkage)


def save_aggregate_profiles(path: str | Path, profiles: AggregateProfiles) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, schema=np.array(PROFILE_SCHEMA), bin_sums=profiles.bin_sums, bin_counts=profiles.bin_counts, global_sum=profiles.global_sum, global_count=profiles.global_count, max_bin=profiles.max_bin, min_bin_count=profiles.min_bin_count, shrinkage=profiles.shrinkage)
    return target


def load_aggregate_profiles(path: str | Path) -> AggregateProfiles:
    with np.load(path) as z:
        if str(z["schema"]) != PROFILE_SCHEMA:
            raise ValueError("unsupported profile schema")
        return AggregateProfiles(np.array(z["bin_sums"]), np.array(z["bin_counts"]), np.array(z["global_sum"]), int(z["global_count"]), int(z["max_bin"]), int(z["min_bin_count"]), float(z["shrinkage"]))


class CausalPredictor:
    """Pre-admission expert distribution of requests from their metadata only.

    ``predict(ids) -> [n, L, E]`` looks up the (prompt-length bin, first/later)
    cell; no routed token of the request is consulted.  ``complete(rid)`` is
    the engine's completion hook (a no-op here; online predictors may learn).
    """

    def __init__(self, corpus: Corpus, profiles: AggregateProfiles) -> None:
        self.corpus = corpus
        self.profiles = profiles
        self.table = profiles.materialized()
        if self.table.shape[2:] != (corpus.n_layers, corpus.num_experts):
            raise ValueError("profile geometry does not match the corpus")

    def predict(self, ids: Sequence[int]) -> np.ndarray:
        sel = np.asarray(ids, dtype=np.int64)
        bins = log2_bin(self.corpus.prompt_tokens[sel], self.profiles.max_bin)
        later = (~self.corpus.first[sel]).astype(np.int64)
        return self.table[bins, later]

    def complete(self, rid: int) -> None:
        return None


class UniformPredictor:
    """Uniform expert distribution (a dispatcher without prior knowledge)."""

    def __init__(self, num_layers: int, num_experts: int) -> None:
        self.row = np.full((num_layers, num_experts), 1.0 / num_experts)

    def predict(self, ids: Sequence[int]) -> np.ndarray:
        return np.broadcast_to(self.row, (len(ids), *self.row.shape)).copy()

    def complete(self, rid: int) -> None:
        return None


__all__ = [
    "CORPUS_SCHEMA",
    "RouteShards",
    "open_routes",
    "routes_file_names",
    "AggregateProfiles",
    "CausalPredictor",
    "Corpus",
    "UniformPredictor",
    "fit_aggregate_profiles",
    "load_aggregate_profiles",
    "log2_bin",
    "save_aggregate_profiles",
    "synthetic_corpus",
    "synthetic_requests",
    "write_corpus",
]
