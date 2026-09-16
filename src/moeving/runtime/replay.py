"""Event-driven replay of a request corpus through modelled MoE clusters.

The replay is the paper's runtime evaluation instrument: it re-serves the
requests of a :class:`~moeving.runtime.corpus.Corpus` in arrival order
through one or more clusters whose decode steps are priced on the frozen
scorer, while a :class:`~moeving.runtime.controller.Controller` per cluster
watches the served routes and refreshes the placement.  Everything a later
audit or figure needs is written to raw logs (``steps``, ``admissions``,
``dispatches``, ``completions``, ``refreshes``, ``optimization``).

Contract (what the numbers mean):

* the workload is a finite saturated backlog: a bounded visible queue of
  the next requests, admitted when a seat of their home rank frees; there is
  no wall clock from the source timestamps;
* a step serves one decode token of every live request of the cluster; its
  duration is the scorer's price of the routed step under the deployment in
  service (MoE dispatch, expert compute and combine of every layer; prefill,
  attention and local stages are outside the model);
* a refresh is proposed by the controller when its trigger fires; the
  candidate becomes ready after the modelled search delay and is installed at
  the next step boundary as a blocking stall of the migration ledger's
  duration (zero for a retained incumbent);
* the served history the controller learns from never includes a step that
  has not finished (causality is asserted by the audit).
"""

from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import math
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moeving.runtime.controller import Candidate, Controller
from moeving.runtime.serving_cache import rank_loads

SUMMARY_SCHEMA = "moeving-replay-v1"
METRIC_SCOPE = "modeled MoE decode on the frozen scorer; not GPU timing"
MIGRATION_SCOPE = "configured blocking transfer model; not measured GPU installation"
POLICIES = ("fifo", "load", "affinity", "affinity_load")
RAW_KINDS = ("steps", "admissions", "dispatches", "refreshes", "completions", "optimization")


# ------------------------------------------------------------------ raw logs
class JsonlLog:
    """Append-only gzip JSONL log; iterating re-reads the file."""

    def __init__(self, path: str | Path) -> None:
        self._writer = None
        self._count = 0
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = gzip.open(self.path, "at", encoding="utf-8", compresslevel=1)
        self._writer.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self._count += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __iter__(self):
        self.close()
        if self.path.exists():
            with gzip.open(self.path, "rt", encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)

    def __len__(self) -> int:
        return self._count

    def __del__(self) -> None:
        self.close()

    def metadata(self) -> dict[str, Any]:
        self.close()
        h = hashlib.sha256()
        size = 0
        if self.path.exists():
            with self.path.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            size = self.path.stat().st_size
        return {"file": self.path.name, "rows": self._count, "bytes": size, "sha256": h.hexdigest()}


class RawDirectory:
    """``raw(kind)`` -> the log of that kind under one new directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.mkdir(parents=True)
        self.logs: dict[str, JsonlLog] = {}

    def __call__(self, kind: str) -> JsonlLog:
        if kind not in self.logs:
            self.logs[kind] = JsonlLog(self.path / f"{kind}.jsonl.gz")
        return self.logs[kind]

    def manifest(self) -> dict[str, Any]:
        return {k: v.metadata() for k, v in self.logs.items()}


def read_log(path: str | Path):
    """Iterate the rows of a ``*.jsonl.gz`` log (nothing if the file is absent)."""

    path = Path(path)
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


# --------------------------------------------------------------- config/result
@dataclass(frozen=True)
class ReplayConfig:
    """Dispatcher and clock of the replay (the refresh policy is the controllers')."""

    n_clusters: int = 1
    max_queue: int = 128  # visible queue: the next requests a dispatch may admit
    home_seat_caps: Sequence[int] | None = None  # seats per home rank per cluster (batch / W)
    source_order: Sequence[int] | None = None  # permutation of request ids (default: arrival order)
    policy: str = "fifo"  # fifo | load | affinity | affinity_load (multi-cluster placement-aware admission)
    load_weight: float = 1.0
    max_visible_wait_ns: float = 1e9  # a request waiting longer in the visible queue is admitted first
    dispatch_delay_ns: float = 0.0  # fixed admission latency charged to the timeline
    charge_dispatch_time: bool = False  # add the dispatcher's own decision time to the timeline
    dispatch_clock: str = "process"  # process | wall
    use_demand_cache: bool = True

    def __post_init__(self) -> None:
        if self.n_clusters < 1 or self.max_queue < 1:
            raise ValueError("positive cluster and queue capacities required")
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.dispatch_clock not in ("process", "wall"):
            raise ValueError("dispatch_clock must be process or wall")
        for value in (self.max_visible_wait_ns, self.dispatch_delay_ns, self.load_weight):
            if not math.isfinite(value) or value < 0:
                raise ValueError("time/weight parameters must be finite and nonnegative")

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["home_seat_caps"] = None if self.home_seat_caps is None else [int(x) for x in self.home_seat_caps]
        d["source_order"] = None if self.source_order is None else "custom"
        return d


@dataclass
class ReplayResult:
    summary: dict[str, Any]
    raw: dict[str, Any]

    def to_json(self, **kwargs: Any) -> str:
        raw = {k: list(v) for k, v in self.raw.items()}
        return json.dumps({"summary": self.summary, "raw": raw}, sort_keys=True, allow_nan=False, **kwargs)


@dataclass
class _Pending:
    candidate: Candidate
    ready_time_ns: float
    trigger_id: int  # replay-wide search id (controllers count per cluster)
    ready: bool = False


@dataclass
class _Cluster:
    controller: Controller
    live: list[int] = field(default_factory=list)
    busy: bool = False
    steps: int = 0
    last_end: float = 0.0
    blocked_until: float = 0.0
    pending: _Pending | None = None
    installing: _Pending | None = None
    service_ns: float = 0.0
    install_ns: float = 0.0

    @property
    def deployment(self):
        return self.controller.deployment

    @property
    def version(self) -> int:
        return self.controller.version


# ------------------------------------------------------------------ engine
class ReplayEngine:
    """See the module docstring.  ``scorer(routes_lxk, home_x, deployment) -> ns``."""

    def __init__(
        self,
        corpus,
        scorer: Callable[[np.ndarray, np.ndarray, Any], float],
        controllers: Controller | Sequence[Controller],
        *,
        config: ReplayConfig | None = None,
        predictor=None,
        demand_fn=None,
        affinity_fn=None,
        raw_factory=None,
    ) -> None:
        self.corpus = corpus
        self.score = scorer
        self.cfg = config or ReplayConfig()
        self.predictor = predictor
        self.affinity_fn = affinity_fn
        self.lengths = np.array(corpus.lengths, dtype=np.int64, copy=True)
        self.homes = np.array(corpus.homes, dtype=np.int64, copy=True)
        self.N, self.L, self.E, self.K = int(corpus.n_requests), int(corpus.n_layers), int(corpus.num_experts), int(corpus.top_k)
        if self.lengths.shape != (self.N,) or self.homes.shape != (self.N,):
            raise ValueError("corpus dimensions disagree")
        if (self.lengths < 0).any() or (self.homes < 0).any() or self.L < 1 or self.E < 1:
            raise ValueError("invalid corpus geometry")
        ctrls = list(controllers) if isinstance(controllers, (list, tuple)) else [controllers]
        if len(ctrls) != self.cfg.n_clusters:
            raise ValueError("one controller per cluster is required")
        for c in ctrls:
            if c.L != self.L or c.E != self.E:
                raise ValueError("controller geometry does not match the corpus")
        self.clusters = [_Cluster(c) for c in ctrls]
        n_homes = int(self.homes.max(initial=0)) + 1
        self.caps = list(self.cfg.home_seat_caps) if self.cfg.home_seat_caps is not None else [1] * max(n_homes, ctrls[0].W)
        if len(self.caps) < n_homes or any(int(x) != x or x < 0 for x in self.caps) or not sum(self.caps):
            raise ValueError("invalid per-home capacity")
        if any(self.caps[h] == 0 for h in self.homes):
            raise ValueError("request home has zero capacity")
        if self.cfg.policy != "fifo":
            if predictor is None:
                raise ValueError("placement-aware policies need a predictor")
            self.demand_fn = demand_fn or (lambda p, bank, homes: rank_loads(p, bank, homes, self.K))
        else:
            self.demand_fn = demand_fn
        self.order = list(range(self.N)) if self.cfg.source_order is None else [int(x) for x in self.cfg.source_order]
        if sorted(self.order) != list(range(self.N)):
            raise ValueError("source_order must be a permutation")
        self.source_pos = {rid: i for i, rid in enumerate(self.order)}
        self.queue: deque[int] = deque()
        self.source_cursor = 0
        self.enter: dict[int, float] = {}
        self.positions = np.zeros(self.N, dtype=np.int64)
        self.admitted: set[int] = set()
        self.completed: set[int] = set()
        self.priors: dict[int, np.ndarray] = {}
        self.admit_time: dict[int, float] = {}
        self.prior_keys: dict[int, bytes] = {}
        self.prior_pool: dict[bytes, np.ndarray] = {}
        self.prior_refs: Counter = Counter()
        self.demand_memo: dict[tuple, np.ndarray] = {}
        self.memo_versions = None
        self.events: list[tuple] = []
        self.sequence = 0
        self.raw = {k: (raw_factory(k) if raw_factory is not None else []) for k in RAW_KINDS}
        self.now = 0.0
        self.group_id = self.step_id = 0
        self.total_tokens = 0
        self.triggers_blocked = 0
        self.trigger_seq = 0

    # ---------------------------------------------------------------- loop
    def _event(self, when: float, kind: str, cluster: int = -1, payload: Any = None) -> None:
        if not math.isfinite(when) or when < self.now:
            raise ValueError("event time must be finite and not in the past")
        self.sequence += 1
        heapq.heappush(self.events, (float(when), self.sequence, kind, cluster, payload))

    def run(self) -> ReplayResult:
        self._fill_queue()
        self._schedule_idle()
        while len(self.completed) < self.N:
            if not self.events:
                raise RuntimeError("deadlock: unfinished work but no future events")
            self.now = self.events[0][0]
            # drain every event at this timestamp before exposing new admissions
            while self.events and self.events[0][0] == self.now:
                _, _, kind, c, payload = heapq.heappop(self.events)
                if kind == "step_done":
                    self._finish_step(c, payload)
                elif kind == "candidate_ready":
                    if self.clusters[c].pending is payload:
                        payload.ready = True
                elif kind == "install_done":
                    self._finish_install(c, payload)
                elif kind == "resume":
                    pass
                else:
                    raise RuntimeError(f"unknown event {kind}")
            if len(self.completed) == self.N:
                break
            self._schedule_idle()
        for c, s in enumerate(self.clusters):
            if s.installing is not None:
                raise AssertionError("replay drained with an unfinished installation")
            self._discard_pending(c, "replay_drained")
        return ReplayResult(self._summary(), self.raw)

    def _summary(self) -> dict[str, Any]:
        completions = self.raw["completions"]
        refreshes = list(self.raw["refreshes"])
        installs = [r for r in refreshes if r["event"] == "install_start"]
        ctrl = self.clusters[0].controller
        summary = {
            "schema": SUMMARY_SCHEMA,
            "n_requests": self.N,
            "n_clusters": self.cfg.n_clusters,
            "policy": self.cfg.policy,
            "trigger": ctrl.cfg.trigger,
            "search_mode": ctrl.cfg.search_mode,
            "fleet_drain_time_ns": max((x["completion_time_ns"] for x in completions), default=0.0),
            "aggregate_cluster_service_time_ns": sum(s.service_ns for s in self.clusters),
            "install_time_ns": sum(s.install_ns for s in self.clusters),
            "total_processed_tokens": self.total_tokens,
            "expected_tokens": int(self.lengths.sum()),
            "admitted_requests": len(self.admitted),
            "completed_requests": len(self.completed),
            "steps": sum(s.steps for s in self.clusters),
            "mapping_versions": [s.version for s in self.clusters],
            "mapping_fingerprints": [s.deployment.fingerprint for s in self.clusters],
            "searches": sum(s.controller.searches for s in self.clusters),
            "installs": sum(1 for r in installs if r["accepted"]),
            "retained_incumbents": sum(1 for r in installs if not r["accepted"]),
            "migrated_bytes": int(sum(r.get("migrated_bytes", 0) for r in installs)),
            "triggers_blocked": self.triggers_blocked,
            "discarded_pending_searches": sum(r["event"] == "search_discarded" for r in refreshes),
            "home_seat_caps": list(self.caps),
            "max_queue": self.cfg.max_queue,
            "dispatch_cpu_ns_measured": sum(x.get("decision_cpu_ns", 0) for x in self.raw["dispatches"]),
            "dispatch_cost_charged": self.cfg.charge_dispatch_time or self.cfg.dispatch_delay_ns > 0,
            "workload_contract": "finite saturated backlog; bounded visible queue; no source-timestamp wall clock",
            "metric_scope": METRIC_SCOPE,
            "migration_model_scope": MIGRATION_SCOPE,
            "replay_config": self.cfg.as_dict(),
            "refresh_config": ctrl.cfg.as_dict(),
        }
        stats = getattr(self.score, "stats", None)
        if isinstance(stats, dict):
            summary["scorer_cache"] = stats
        if self.total_tokens != int(self.lengths.sum()):
            raise AssertionError("token conservation failed")
        return _jsonify(summary)

    # ------------------------------------------------------------- queueing
    def _fill_queue(self) -> None:
        while len(self.queue) < self.cfg.max_queue and self.source_cursor < self.N:
            rid = self.order[self.source_cursor]
            self.source_cursor += 1
            self.queue.append(rid)
            self.enter[rid] = self.now

    def _runnable(self, c: int) -> bool:
        s = self.clusters[c]
        return not s.busy and s.installing is None and s.blocked_until <= self.now

    def _no_remaining_work(self, s: _Cluster) -> bool:
        return not s.live and not self.queue and self.source_cursor == self.N

    def _discard_pending(self, c: int, reason: str) -> None:
        s = self.clusters[c]
        if s.pending is None:
            return
        p = s.pending
        s.pending = None
        self.raw["refreshes"].append({"event": "search_discarded", "cluster": c, "time_ns": self.now, "trigger_id": p.trigger_id, "ready_time_ns": p.ready_time_ns, "was_ready": p.ready, "reason": reason})

    def _finish_zero_requests(self, c: int) -> None:
        s = self.clusters[c]
        for rid in list(s.live):
            if self.lengths[rid] == 0:
                s.live.remove(rid)
                self._complete(rid, c)

    def _schedule_idle(self) -> None:
        for c, s in enumerate(self.clusters):
            if not self._runnable(c):
                continue
            self._finish_zero_requests(c)
            # never install onto an empty cluster merely because another one drains
            if s.live and s.pending is not None and s.pending.ready:
                self._start_install(c)
            elif self._no_remaining_work(s):
                self._discard_pending(c, "cluster_has_no_remaining_work")
        while True:
            self._fill_queue()
            free = [c for c in range(len(self.clusters)) if self._runnable(c)]
            if not free or not self.queue or not self._dispatch(free):
                break
        for c, s in enumerate(self.clusters):
            if not self._runnable(c):
                continue
            self._finish_zero_requests(c)
            if s.live and s.pending is not None and s.pending.ready:
                self._start_install(c)
            elif s.live:
                self._start_step(c)
            elif self._no_remaining_work(s):
                self._discard_pending(c, "cluster_has_no_remaining_work")
        if len(self.completed) < self.N and not self.events and self.queue:
            self._event(self.now, "resume")

    # ------------------------------------------------------------ dispatcher
    def _quotas(self, free: Sequence[int]) -> dict[str, list[int]]:
        return {str(c): [self.caps[h] - sum(int(self.homes[r] == h) for r in self.clusters[c].live) for h in range(len(self.caps))] for c in free}

    def _slots(self, free, quotas, home, n):
        remain = {c: quotas[str(c)][home] for c in free}
        taken: Counter = Counter()
        slots = []
        for _ in range(min(n, sum(remain.values()))):
            eligible = [c for c in free if remain[c] > 0]
            c = min(eligible, key=lambda c: (self.caps[home] - remain[c], c))
            slots.append((c, taken[c]))
            taken[c] += 1
            remain[c] -= 1
        return slots

    def _predict(self, ids):
        p = np.asarray(self.predictor.predict(list(ids)), dtype=float)
        if p.shape != (len(ids), self.L, self.E) or not np.isfinite(p).all():
            raise ValueError("invalid pre-admission prediction shape/value")
        if (p < 0).any() or not np.allclose(p.sum(-1), 1.0, atol=1e-5):
            raise ValueError("pre-admission probabilities must normalize per layer")
        return p

    @staticmethod
    def _prior_key(p) -> bytes:
        return hashlib.sha256(np.ascontiguousarray(p, dtype=np.float64).tobytes()).digest()

    def _intern_prior(self, p):
        key = self._prior_key(p)
        if key not in self.prior_pool:
            stored = np.array(p, dtype=np.float64, copy=True)
            stored.flags.writeable = False
            self.prior_pool[key] = stored
        return self.prior_pool[key]

    def _demands(self, ids, p):
        bank = [s.deployment for s in self.clusters]
        if self.demand_fn is None:
            return np.ones((len(ids), len(bank), 1), dtype=float)
        homes = self.homes[list(ids)]

        def evaluate(pp, hh):
            v = np.asarray(self.demand_fn(pp, bank, hh), dtype=float)
            if v.shape[:2] != (len(pp), len(bank)) or not np.isfinite(v).all() or (v < 0).any():
                raise ValueError("invalid request/cluster demand vectors")
            return v.reshape(len(pp), len(bank), -1)

        if not self.cfg.use_demand_cache:
            return evaluate(p, homes)
        versions = tuple(s.version for s in self.clusters)
        if versions != self.memo_versions or len(self.demand_memo) > 4096:
            self.demand_memo.clear()
            self.memo_versions = versions
        keys = [(self._prior_key(row), int(h)) for row, h in zip(p, homes, strict=True)]
        missing: dict[tuple, int] = {}
        for i, key in enumerate(keys):
            if key not in self.demand_memo:
                missing.setdefault(key, i)
        if missing:
            inds = list(missing.values())
            vals = evaluate(p[inds], homes[inds])
            for key, value in zip(missing, vals, strict=True):
                self.demand_memo[key] = value.copy()
        return np.stack([self.demand_memo[key] for key in keys])

    def _base_load(self, D: int) -> np.ndarray:
        loads = np.zeros((len(self.clusters), D), dtype=float)
        for c, s in enumerate(self.clusters):
            if not s.live:
                continue
            if self.demand_fn is None:
                loads[c] += len(s.live)
                continue
            ids = [rid for rid in s.live if rid in self.priors]
            if not ids:
                continue
            if not self.cfg.use_demand_cache:
                p = np.stack([self.priors[r] for r in ids])
                loads[c] += self._demands(ids, p)[:, c].sum(axis=0)
                continue
            counts = Counter((self.prior_keys[r], int(self.homes[r])) for r in ids)
            examples: dict[tuple, int] = {}
            for r in ids:
                examples.setdefault((self.prior_keys[r], int(self.homes[r])), r)
            representatives = list(examples.values())
            p = np.stack([self.priors[r] for r in representatives])
            v = self._demands(representatives, p)[:, c]
            loads[c] += np.sum(v * np.array([counts[key] for key in examples])[:, None], axis=0)
        return loads

    def _assign(self, rids, slots, already_assigned=()):
        if self.cfg.policy == "fifo":
            return [(r, c, k, None) for r, (c, k) in zip(rids, slots, strict=False)]
        p = self._predict(rids)
        v = self._demands(rids, p)
        loads = self._base_load(v.shape[-1])
        if already_assigned:  # earlier homes of this dispatch are part of the projected batch
            prior_ids = [r for r, _, _, _ in already_assigned]
            prior_p = np.stack([p0 for _, _, _, p0 in already_assigned])
            prior_v = self._demands(prior_ids, prior_p)
            for i, (_, c, _, _) in enumerate(already_assigned):
                loads[c] += prior_v[i].mean(axis=0) if self.cfg.policy == "load" else prior_v[i, c]
        remaining = list(range(len(rids)))
        available: dict[int, deque] = {}
        for c, k in sorted(slots):
            available.setdefault(c, deque()).append(k)
        out = []
        effective = v if self.cfg.policy != "load" else np.broadcast_to(v.mean(axis=1, keepdims=True), v.shape)
        fit = effective.max(axis=-1)
        if self.affinity_fn is not None:
            fit = np.array([[-float(self.affinity_fn(rids[i], p[i], s.deployment, c)) for c, s in enumerate(self.clusters)] for i in range(len(rids))])
        while remaining and available:
            overdue = [i for i in remaining if self.now - self.enter[rids[i]] >= self.cfg.max_visible_wait_ns]
            allowed = np.array([min(overdue)] if overdue else remaining, dtype=int)
            clusters = np.array(sorted(available), dtype=int)
            f = fit[np.ix_(allowed, clusters)]
            if self.cfg.policy == "affinity":
                objective = f
            else:
                current = (loads * self.cfg.load_weight).max(axis=-1)
                others = np.array([max((current[j] for j in range(len(loads)) if j != c), default=0) for c in clusters])
                trial = loads[clusters][None, :, :] * self.cfg.load_weight + effective[allowed[:, None], clusters[None, :], :]
                objective = np.maximum(trial.max(axis=-1), others[None, :])
            # ties at a fixed resolution so grouped/ungrouped summation cannot change them
            order = np.lexsort((np.tile(clusters, len(allowed)), np.repeat(allowed, len(clusters)), np.round(f.ravel(), 10), np.round(objective.ravel(), 10)))
            ii, cc = np.unravel_index(int(order[0]), objective.shape)
            i, c = int(allowed[ii]), int(clusters[cc])
            k = available[c].popleft()
            if not available[c]:
                del available[c]
            out.append((rids[i], c, k, self._intern_prior(p[i])))
            loads[c] += effective[i, c]
            remaining.remove(i)
        return out

    def _dispatch(self, free: Sequence[int]) -> bool:
        before = list(self.queue)
        quotas = self._quotas(free)
        assignments: list = []
        t0 = time.perf_counter_ns()
        cpu0 = time.process_time_ns()
        for home in range(len(self.caps)):
            candidates = [r for r in before if self.homes[r] == home]
            slots = self._slots(free, quotas, home, len(candidates))
            if slots:
                assignments.extend(self._assign(candidates, slots, assignments))
        if not assignments:
            return False
        measured = time.process_time_ns() - cpu0
        measured_wall = time.perf_counter_ns() - t0
        charged = measured if self.cfg.dispatch_clock == "process" else measured_wall
        delay = self.cfg.dispatch_delay_ns + (charged if self.cfg.charge_dispatch_time else 0)
        effective = self.now + delay
        assigned = {r for r, _, _, _ in assignments}
        self.queue = deque(r for r in self.queue if r not in assigned)
        gid = self.group_id
        self.group_id += 1
        row = {
            "event": "dispatch",
            "group_id": gid,
            "time_ns": self.now,
            "ready_ns": effective,
            "policy": self.cfg.policy,
            "clusters": list(free),
            "available_slot_quotas": quotas,
            "queue_depth_before": len(before),
            "queue_depth_after": len(self.queue),
            "queue_digest_before": _digest(before),
            "queue_digest_after": _digest(list(self.queue)),
            "decision_cpu_ns": measured,
            "decision_wall_ns": measured_wall,
            "decision_clock": self.cfg.dispatch_clock,
            "decision_delay_ns": delay,
            "admitted_by_home": dict(Counter(str(self.homes[r]) for r in assigned)),
            "assignments": [{"request_id": r, "cluster": c, "home": int(self.homes[r]), "slot": k} for r, c, k, _ in assignments],
        }
        self.raw["dispatches"].append(_jsonify(row))
        for rid, c, _, prior in assignments:
            if rid in self.admitted:
                raise AssertionError("duplicate admission")
            self.admitted.add(rid)
            self.admit_time[rid] = effective
            self.clusters[c].live.append(rid)
            if prior is not None:
                self.priors[rid] = prior
                key = self._prior_key(prior)
                self.prior_keys[rid] = key
                self.prior_refs[key] += 1
            self.clusters[c].blocked_until = max(self.clusters[c].blocked_until, effective)
            self.raw["admissions"].append({"request_id": rid, "cluster": c, "home": int(self.homes[rid]), "source_index": self.source_pos[rid], "decision_time_ns": self.now, "admit_time_ns": effective, "queue_enter_time_ns": self.enter[rid], "visible_wait_ns": effective - self.enter[rid], "group_id": gid})
        if delay > 0:
            self._event(effective, "resume")
        return True

    # ------------------------------------------------------------------ steps
    def _start_step(self, c: int) -> None:
        s = self.clusters[c]
        ids = list(s.live)
        pos = self.positions[ids].copy()
        if not ids or (pos >= self.lengths[ids]).any():
            raise AssertionError("invalid live token position")
        routes = np.asarray(self.corpus.routes(ids, pos))
        if routes.ndim != 3 or routes.shape[:2] != (self.L, len(ids)) or routes.shape[2] != self.K:
            raise ValueError("native routes shape mismatch")
        if not np.issubdtype(routes.dtype, np.integer) or routes.min() < 0 or routes.max() >= self.E:
            raise ValueError("invalid routed expert ids")
        homes = self.homes[ids].copy()
        duration = float(self.score(routes, homes, s.deployment))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("score must be finite and positive")
        end = self.now + duration
        s.busy = True
        counts = np.stack([np.bincount(routes[l].ravel(), minlength=self.E) for l in range(self.L)])
        record = {
            "step_index": self.step_id,
            "cluster": c,
            "start_ns": self.now,
            "end_ns": end,
            "duration_ns": duration,
            "request_ids": ids,
            "positions": pos.tolist(),
            "live_count": len(ids),
            "homes": homes.tolist(),
            "mapping_version": s.version,
            "mapping_fingerprint": s.deployment.fingerprint,
            "drift_before": s.controller.distance(),
            "counts": counts.tolist(),
            "assignment_digest": _digest(list(zip(ids, pos.tolist(), strict=True))),
        }
        self.step_id += 1
        self.raw["steps"].append(record)
        self._event(end, "step_done", c, {"ids": ids, "positions": pos, "duration": duration, "routes": routes, "homes": homes})

    def _finish_step(self, c: int, event: dict[str, Any]) -> None:
        s = self.clusters[c]
        if not s.busy:
            raise AssertionError("completion without running step")
        s.busy = False
        s.last_end = self.now
        s.steps += 1
        s.service_ns += event["duration"]
        # the only place a served token advances or becomes observable
        s.controller.observe(event["routes"], event["homes"], end_ns=self.now)
        self.total_tokens += len(event["ids"])
        for rid, pos in zip(event["ids"], event["positions"], strict=True):
            if self.positions[rid] != pos:
                raise AssertionError("overlapping step consumed the same token")
            self.positions[rid] += 1
            if self.positions[rid] == self.lengths[rid]:
                s.live.remove(rid)
                self._complete(rid, c)
        self._maybe_trigger(c)

    def _complete(self, rid: int, c: int) -> None:
        if rid in self.completed:
            raise AssertionError("duplicate completion")
        self.completed.add(rid)
        self.priors.pop(rid, None)
        key = self.prior_keys.pop(rid, None)
        if key is not None:
            self.prior_refs[key] -= 1
            if self.prior_refs[key] == 0:
                self.prior_refs.pop(key)
                self.prior_pool.pop(key, None)
        self.raw["completions"].append({"request_id": rid, "cluster": c, "admit_time_ns": self.admit_time[rid], "completion_time_ns": self.now, "tokens": int(self.lengths[rid]), "final_position": int(self.positions[rid])})
        if self.predictor is not None:
            self.predictor.complete(rid)

    # --------------------------------------------------------------- refresh
    def _maybe_trigger(self, c: int) -> None:
        s = self.clusters[c]
        ctrl = s.controller
        if len(self.completed) == self.N or self._no_remaining_work(s):
            return
        reasons = ctrl.should_fire()
        if not reasons:
            return
        distance = ctrl.distance()
        if s.pending is not None or s.installing is not None:
            self.triggers_blocked += 1
            self.raw["refreshes"].append({"event": "trigger_blocked", "cluster": c, "time_ns": self.now, "distance": distance, "reason": "+".join(reasons), "blocked_reason": "update_inflight"})
            return
        base_fp = s.deployment.fingerprint
        seed = (int(ctrl.cfg.seed) + c * 1000003 + ctrl.searches * 9176) % (2**32)
        cand = ctrl.propose(seed=seed, reasons=reasons)
        if s.deployment.fingerprint != base_fp:
            raise AssertionError("propose mutated the installed deployment")
        if cand.ledger.get("history_max_end_ns", 0.0) > self.now:
            raise AssertionError("noncausal training history")
        for value in (cand.ready_delay_ns, cand.install_duration_ns, cand.migrated_bytes):
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid candidate timing")
        if cand.migrated_bytes > 0 and cand.install_duration_ns <= 0:
            raise ValueError("a migration cannot be free")
        self.trigger_seq += 1
        pending = _Pending(cand, self.now + cand.ready_delay_ns, self.trigger_seq)
        s.pending = pending
        self.raw["optimization"].append(_jsonify({k: v for k, v in cand.ledger.items() if k not in ("transfers", "traffic_bytes")} | {"cluster": c, "time_ns": self.now, "replay_trigger_id": pending.trigger_id}))
        self.raw["refreshes"].append(
            {
                "event": "search_start",
                "trigger_id": pending.trigger_id,
                "controller_trigger_id": cand.trigger_id,
                "cluster": c,
                "time_ns": self.now,
                "ready_time_ns": pending.ready_time_ns,
                "ready_delay_ns": cand.ready_delay_ns,
                "distance": distance,
                "reason": "+".join(reasons),
                "mode": ctrl.cfg.search_mode,
                "search_seed": seed,
                "history_steps": int(cand.ledger.get("history_steps", 0)),
                "history_max_end_ns": float(cand.ledger.get("history_max_end_ns", 0.0)),
                "base_mapping_fingerprint": base_fp,
                "candidate_fingerprint": cand.fingerprint,
                "accepted": cand.accepted,
                "gain_pct": cand.gain_pct,
                "layers_switched": list(cand.layers_switched),
                "migrated_bytes": cand.migrated_bytes,
                "install_duration_ns": cand.install_duration_ns,
            }
        )
        self._event(pending.ready_time_ns, "candidate_ready", c, pending)

    def _start_install(self, c: int) -> None:
        s = self.clusters[c]
        pending = s.pending
        if s.busy or pending is None or not pending.ready:
            raise AssertionError("installation before safe boundary/readiness")
        cand = pending.candidate
        s.pending = None
        s.installing = pending
        duration = float(cand.install_duration_ns) if cand.accepted else 0.0
        s.blocked_until = self.now + duration
        s.install_ns += duration
        self.raw["refreshes"].append({"event": "install_start", "cluster": c, "time_ns": self.now, "end_ns": self.now + duration, "duration_ns": duration, "trigger_id": pending.trigger_id, "accepted": cand.accepted, "migrated_bytes": cand.migrated_bytes if cand.accepted else 0, "mapping_fingerprint": cand.fingerprint})
        self._event(self.now + duration, "install_done", c, pending)

    def _finish_install(self, c: int, pending: _Pending) -> None:
        s = self.clusters[c]
        if s.installing is not pending or s.busy:
            raise AssertionError("inconsistent install completion")
        cand = pending.candidate
        s.controller.commit(cand)
        s.installing = None
        self.raw["refreshes"].append({"event": "install_complete", "cluster": c, "time_ns": self.now, "trigger_id": pending.trigger_id, "accepted": cand.accepted, "mapping_version": s.version, "mapping_fingerprint": s.deployment.fingerprint})


def run_replay(corpus, scorer, controllers, **kwargs: Any) -> ReplayResult:
    """Run :class:`ReplayEngine` to completion."""

    return ReplayEngine(corpus, scorer, controllers, **kwargs).run()


# ---------------------------------------------------------------- helpers
def _jsonify(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _digest(x: Any) -> str:
    return hashlib.sha256(json.dumps(_jsonify(x), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


__all__ = [
    "METRIC_SCOPE",
    "MIGRATION_SCOPE",
    "POLICIES",
    "RAW_KINDS",
    "SUMMARY_SCHEMA",
    "JsonlLog",
    "RawDirectory",
    "ReplayConfig",
    "ReplayEngine",
    "ReplayResult",
    "read_log",
    "run_replay",
]
