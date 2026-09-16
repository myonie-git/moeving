"""Drift-triggered refresh of an expert placement, on the CPU beside the engine.

The controller watches the experts' token counts over a recent window,
measures how far they have drifted from the distribution the placement in
service was provisioned for, and when the drift crosses a threshold (or a
period elapses) it searches a fresh placement from the one in service, prices
the candidate against the incumbent on the same window (the certificate),
switches only the layers that gain (layers are independent under the settled
schedule), and prices the install as the bytes the switch moves.

Every parameter the paper leaves open is a field of :class:`RefreshConfig`
with the value the end-to-end campaign used.  The controller is pure CPU
logic: the replay engine and the vLLM online loop both drive it through
:meth:`Controller.observe`, :meth:`Controller.should_fire`,
:meth:`Controller.propose` and :meth:`Controller.commit`.
"""

from __future__ import annotations

import heapq
import json
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.lowering import RoutedStepTrace
from moeving.evaluator.placement_state import PlacementState
from moeving.evaluator.replica_state import ReplicaPlacementState
from moeving.optimizer import ReplicaSearchConfig, optimize
from moeving.runtime.anticipate import blend_distributions, resample_tokens, token_weights
from moeving.runtime.baseline import lpt_owners
from moeving.runtime.deployment import Deployment, expert_bytes_by_layer, migration_ledger
from moeving.runtime.dynamic_routing import fractions_from_dest, route_step

TRIGGERS = ("none", "tv", "periodic", "periodic_tv")
SEARCH_MODES = ("warm", "cold", "lpt")


@dataclass(frozen=True)
class RefreshConfig:
    """Policy of one controller (defaults: the end-to-end campaign)."""

    trigger: str = "tv"
    tv_threshold: float = 0.16  # theta: half the mean per-layer L1 distance of distributions
    tv_window_steps: int = 256  # rolling count window the trigger compares
    periodic_interval_steps: int = 0  # periodic trigger (steps); 0 = off
    history_window_steps: int = 16  # step snapshots kept for the search ...
    history_stride_steps: int = 16  # ... one every this many steps (16 x 16 = 256 steps)
    max_training_tokens: int = 4096  # whole-token sample of the history handed to the optimizer
    search_input: str = "history_sample"  # history_sample (tokens sampled over the window) | last_step
    search_mode: str = "warm"  # warm (from the placement in service) | cold (from block) | lpt (token balance)
    search_seconds_per_layer: float = 3.56
    search_clock: str = "process"
    search_workers: int = 32
    control_workers: int = 32  # CPUs the search delay is modeled on (LPT schedule of layer jobs)
    lpt_seed: bool = True  # add the window's token-balanced placement to the seed portfolio
    replica_seconds_per_layer: float = 0.5
    extra_slots_per_rank: int = 0  # replicas; vLLM installs need 0
    kappa_pct: float = 0.0  # certificate: minimum predicted gain (percent) at fire time
    layer_atomic: bool = True  # switch layer by layer, keeping incumbent layers that do not gain
    layer_kappa_pct: float = 0.0  # minimum per-layer gain (percent) for a layer to switch
    migration_bw_bytes_per_ns: float = 50.0
    migration_startup_ns: float = 0.0
    anticipate_weight: float = 0.0  # semantic level: weight of the arriving mix in the search window (0 = off)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {TRIGGERS}")
        if self.search_mode not in SEARCH_MODES:
            raise ValueError(f"search_mode must be one of {SEARCH_MODES}")
        if self.search_clock not in ("wall", "process"):
            raise ValueError("search_clock must be wall or process")
        if self.search_input not in ("history_sample", "last_step"):
            raise ValueError("search_input must be history_sample or last_step")
        if math.isnan(self.tv_threshold) or self.tv_threshold < 0:
            raise ValueError("tv_threshold must be >= 0")
        if min(self.tv_window_steps, self.history_window_steps, self.history_stride_steps, self.max_training_tokens) < 1:
            raise ValueError("windows must be positive")
        if self.periodic_interval_steps < 0 or self.extra_slots_per_rank < 0:
            raise ValueError("periodic_interval_steps and extra_slots_per_rank must be >= 0")
        if self.search_workers < 1 or self.control_workers < 1:
            raise ValueError("worker counts must be >= 1")
        if not math.isfinite(self.migration_bw_bytes_per_ns) or self.migration_bw_bytes_per_ns <= 0:
            raise ValueError("migration_bw_bytes_per_ns must be > 0")
        if not 0.0 <= self.anticipate_weight <= 1.0:
            raise ValueError("anticipate_weight must be in [0, 1]")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Candidate:
    """The outcome of one firing: what to install and what it costs."""

    deployment: Deployment
    accepted: bool
    gain_pct: float
    layers_switched: tuple[int, ...]
    ready_delay_ns: float
    install_duration_ns: float
    migrated_bytes: int
    reference: np.ndarray  # expert distribution [L, E] at fire time
    trigger_id: int
    ledger: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return self.deployment.fingerprint

    def save(self, path) -> Any:
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        ledger = {k: v for k, v in self.ledger.items() if k not in ("transfers",)}
        np.savez_compressed(
            target,
            owners=self.deployment.owners,
            hosts=self.deployment.hosts,
            fractions=self.deployment.fractions,
            max_slots_per_rank=self.deployment.max_slots_per_rank,
            accepted=self.accepted,
            gain_pct=self.gain_pct,
            layers_switched=np.array(self.layers_switched, dtype=np.int64),
            ready_delay_ns=self.ready_delay_ns,
            install_duration_ns=self.install_duration_ns,
            migrated_bytes=self.migrated_bytes,
            reference=self.reference,
            trigger_id=self.trigger_id,
            ledger=np.array(json.dumps(ledger, default=float)),
        )
        return target

    @classmethod
    def load(cls, path) -> Candidate:
        with np.load(path) as z:
            return cls(
                deployment=Deployment(z["owners"], z["hosts"], z["fractions"], int(z["max_slots_per_rank"])),
                accepted=bool(z["accepted"]),
                gain_pct=float(z["gain_pct"]),
                layers_switched=tuple(int(v) for v in z["layers_switched"]),
                ready_delay_ns=float(z["ready_delay_ns"]),
                install_duration_ns=float(z["install_duration_ns"]),
                migrated_bytes=int(z["migrated_bytes"]),
                reference=np.array(z["reference"]),
                trigger_id=int(z["trigger_id"]),
                ledger=json.loads(str(z["ledger"])),
            )


# ------------------------------------------------------------------ helpers
def distribution(counts: np.ndarray) -> np.ndarray:
    """Per-layer expert distribution of a count matrix (zero rows stay zero)."""

    a = np.asarray(counts, dtype=np.float64)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("invalid expert counts")
    total = a.sum(axis=-1, keepdims=True)
    return np.divide(a, total, out=np.zeros_like(a), where=total > 0)


def drift_distance(recent_counts: np.ndarray, reference: np.ndarray) -> float:
    """Half the mean per-layer L1 distance between the recent and reference distributions."""

    recent = distribution(recent_counts)
    return float(0.5 * np.abs(recent - np.asarray(reference, dtype=np.float64)).sum(axis=-1).mean())


def step_counts(routes_lxk: np.ndarray, num_experts: int) -> np.ndarray:
    routes = np.asarray(routes_lxk, dtype=np.int64)
    return np.stack([np.bincount(routes[l].ravel(), minlength=num_experts) for l in range(routes.shape[0])])


def block_homes(tokens: int, world_size: int) -> np.ndarray:
    """Contiguous token blocks per rank (the tensor-parallel dispatch convention)."""

    return (np.arange(tokens, dtype=np.int64) * world_size) // max(tokens, 1)


def served_trace(
    history: Sequence[Mapping[str, Any]],
    *,
    num_experts: int,
    world_size: int,
    max_tokens: int,
    seed: int,
) -> tuple[RoutedStepTrace, dict[str, Any]]:
    """Whole-token sample of the served history (layers, top-k and home kept together)."""

    if not history or max_tokens < 1:
        raise ValueError("nonempty served history and positive sample budget required")
    routes = np.concatenate([np.asarray(h["routes_lxk"]) for h in history], axis=1)
    homes = np.concatenate([np.asarray(h["home_x"]) for h in history])
    if routes.shape[1] != len(homes):
        raise ValueError("history home mismatch")
    ids = np.arange(len(homes))
    if len(ids) > max_tokens:
        ids = np.sort(np.random.default_rng(seed).choice(ids, max_tokens, replace=False))
    trace = RoutedStepTrace(np.ascontiguousarray(routes[:, ids]), num_experts=num_experts, world_size=world_size, home_x=np.ascontiguousarray(homes[ids]))
    info = {"history_steps": len(history), "available_tokens": int(len(homes)), "sampled_tokens": int(len(ids)), "history_max_end_ns": max(float(h.get("end_ns", 0.0)) for h in history)}
    return trace, info


def search_delay_ns(layer_seconds: Sequence[float], workers: int) -> float:
    """LPT schedule of independent layer jobs on a declared CPU worker count."""

    if workers < 1 or any((not math.isfinite(float(x)) or x < 0) for x in layer_seconds):
        raise ValueError("invalid CPU search jobs")
    heap = [0.0] * int(workers)
    for duration in sorted(map(float, layer_seconds), reverse=True):
        t = heapq.heappop(heap)
        heapq.heappush(heap, t + duration)
    return max(heap, default=0.0) * 1e9


def deployment_from_plan(plan, trace: RoutedStepTrace, world_size: int, extra_slots: int) -> Deployment:
    """The optimizer's plan as a deployment (token-assignment table -> routing fractions)."""

    owners = np.asarray(plan.owners, dtype=np.int64)
    L, E = owners.shape
    cap = E // world_size
    if plan.hosts is None or int(np.asarray(plan.hosts).sum()) == L * E:
        return Deployment.single_copy(owners, world_size, extra_slots)
    hosts = np.asarray(plan.hosts, dtype=bool)
    if plan.routes is None:
        return Deployment.with_hosts(owners, hosts, cap + extra_slots)
    X, K = trace.routes_lxk.shape[1], trace.routes_lxk.shape[2]
    dest = np.stack([np.asarray(plan.routes[l], dtype=np.int64).reshape(X, K) for l in range(L)])
    fractions = fractions_from_dest(trace.routes_lxk, trace.home_x, dest, hosts)
    return Deployment(owners, hosts, fractions, cap + extra_slots)


def placement_state(trace: RoutedStepTrace, deployment: Deployment):
    """The evaluator state of a deployment on a trace (replicas routed per step)."""

    if deployment.zero_replica:
        return PlacementState(trace, deployment.owners)
    state = ReplicaPlacementState(trace, deployment.owners, slot_cap_per_rank=deployment.max_slots_per_rank)
    for l, e, w in np.argwhere(deployment.hosts & ~state.hosts_lew):
        state.add_host(int(l), int(e), int(w))
    dest = route_step(trace.routes_lxk, trace.home_x, deployment.owners, deployment.hosts)
    for l, e in np.argwhere(deployment.hosts.sum(axis=-1) > 1):
        slots = trace.assignment_slots_of(int(l), int(e))
        if not len(slots):
            continue
        dst_of = dest[l].reshape(-1)[slots]
        for w in np.unique(dst_of):
            if int(w) != int(deployment.owners[l, e]):
                state.reroute(int(l), int(e), np.flatnonzero(dst_of == w), int(w))
    return state


def score_deployment(platform, model, trace: RoutedStepTrace, deployment: Deployment) -> tuple[float, np.ndarray]:
    """``(step latency ns, per-layer advance ns)`` of a deployment on a trace."""

    spec = platform.model_spec(model)
    scorer = IncrementalScorer(platform.scorer(model), spec, placement_state(trace, deployment))
    total = float(scorer.score_exact("candidate"))
    layers = np.array([float(scorer.layer_advance(l)) for l in range(deployment.num_layers)])
    return total, layers


# --------------------------------------------------------------- controller
class Controller:
    """Refresh control of one cluster's placement (see the module docstring)."""

    def __init__(self, platform, model, deployment: Deployment, config: RefreshConfig | None = None, *, reference_counts: np.ndarray | None = None) -> None:
        self.platform = platform
        self.model = model
        self.spec = platform.model_spec(model)
        self.cfg = config or RefreshConfig()
        self.deployment = deployment
        self.L, self.E, self.W = deployment.num_layers, deployment.num_experts, deployment.world_size
        if self.spec.num_layers != self.L or self.spec.num_experts != self.E:
            raise ValueError("deployment geometry does not match the model spec")
        self.expert_bytes = expert_bytes_by_layer(self.spec)
        self.counts: deque[np.ndarray] = deque(maxlen=self.cfg.tv_window_steps)
        self.count_sum = np.zeros((self.L, self.E), dtype=np.int64)
        self.history: deque[dict[str, Any]] = deque(maxlen=self.cfg.history_window_steps)
        self.latest: dict[str, Any] | None = None
        self.reference = None if reference_counts is None else distribution(reference_counts)
        self.steps = 0
        self.version = 0
        self.trigger_id = 0
        self.searches = 0
        self.events: list[dict[str, Any]] = []
        self.arrival_counts: np.ndarray | None = None

    # -- observation ---------------------------------------------------------
    def observe(self, routes_lxk: np.ndarray, home_x: np.ndarray | None = None, *, end_ns: float = 0.0) -> np.ndarray:
        """One served step: ``routes_lxk[L, X, K]`` and the tokens' home ranks."""

        routes = np.asarray(routes_lxk, dtype=np.int64)
        if routes.ndim != 3 or routes.shape[0] != self.L or routes.shape[2] != self.spec.top_k:
            raise ValueError("routes must have shape [layers, tokens, top_k]")
        if routes.shape[1] == 0:
            raise ValueError("a served step needs at least one token")
        homes = block_homes(routes.shape[1], self.W) if home_x is None else np.asarray(home_x, dtype=np.int64)
        if homes.shape != (routes.shape[1],) or homes.min() < 0 or homes.max() >= self.W:
            raise ValueError("home_x must give one rank per token")
        counts = step_counts(routes, self.E)
        self._push_counts(counts)
        record = {"routes_lxk": routes, "home_x": homes, "counts": counts, "end_ns": float(end_ns), "step": self.steps}
        self.latest = record
        if self.steps == 1 or self.steps % self.cfg.history_stride_steps == 0:
            self.history.append(record)
        return counts

    def observe_counts(self, counts_le: np.ndarray) -> None:
        """Counts-only observation (drives the trigger; a search still needs observed routes)."""

        counts = np.asarray(counts_le, dtype=np.int64)
        if counts.shape != (self.L, self.E):
            raise ValueError("counts must have shape [layers, experts]")
        self._push_counts(counts)

    def set_arrival_counts(self, counts_le: np.ndarray | None) -> None:
        """Expected expert counts of the arriving requests (semantic-level anticipation)."""

        if counts_le is None:
            self.arrival_counts = None
            return
        counts = np.asarray(counts_le, dtype=np.float64)
        if counts.shape != (self.L, self.E):
            raise ValueError("arrival counts must have shape [layers, experts]")
        self.arrival_counts = counts

    def _push_counts(self, counts: np.ndarray) -> None:
        self.steps += 1
        if len(self.counts) == self.counts.maxlen:
            self.count_sum -= self.counts[0]
        self.counts.append(counts)
        self.count_sum += counts
        if self.reference is None:
            self.reference = distribution(self.count_sum)

    # -- trigger -------------------------------------------------------------
    def distance(self) -> float:
        if self.reference is None or not self.counts:
            return 0.0
        return drift_distance(self.count_sum, self.reference)

    def should_fire(self) -> list[str]:
        """Reasons to refresh now (``[]`` when none)."""

        reasons = []
        cfg = self.cfg
        if cfg.trigger in ("periodic", "periodic_tv") and cfg.periodic_interval_steps > 0 and self.steps > 0 and self.steps % cfg.periodic_interval_steps == 0:
            reasons.append("periodic")
        if cfg.trigger in ("tv", "periodic_tv") and self.counts and self.distance() >= cfg.tv_threshold:
            reasons.append("tv")
        return reasons

    # -- search + certificate ---------------------------------------------------
    def training_history(self) -> list[dict[str, Any]]:
        sampled = list(self.history)
        if self.latest is not None and (not sampled or sampled[-1] is not self.latest):
            sampled.append(self.latest)
        return sampled

    def propose(self, *, seed: int | None = None, reasons: Sequence[str] = ()) -> Candidate:
        """Search from the placement in service and certify the result on the fire-time window."""

        cfg = self.cfg
        self.trigger_id += 1
        self.searches += 1
        seed = (int(cfg.seed) + (self.searches - 1) * 9176) % (2**32) if seed is None else int(seed)
        cpu0 = time.process_time()
        wall0 = time.perf_counter()
        fire_reference = distribution(self.count_sum) if self.counts else (self.reference if self.reference is not None else distribution(np.ones((self.L, self.E))))
        history = self.training_history()
        if not history:
            raise ValueError("no served routes observed yet; the search needs observe() steps")
        search_history = history[-1:] if cfg.search_input == "last_step" else history
        trace, sample = served_trace(search_history, num_experts=self.E, world_size=self.W, max_tokens=cfg.max_training_tokens, seed=seed)
        sample["search_input"] = cfg.search_input
        sample["anticipated"] = False
        if cfg.anticipate_weight > 0.0 and self.arrival_counts is not None and self.arrival_counts.sum() > 0:
            served = distribution(np.sum([np.asarray(h["counts"]) for h in search_history], axis=0))
            target = blend_distributions(served, distribution(self.arrival_counts), cfg.anticipate_weight)
            weights = token_weights(trace.routes_lxk, served, target)
            routes, homes = resample_tokens(trace.routes_lxk, trace.home_x, weights, seed=seed)
            trace = RoutedStepTrace(routes, num_experts=self.E, world_size=self.W, home_x=homes)
            sample.update({"anticipated": True, "anticipate_weight": cfg.anticipate_weight, "arrival_distance": drift_distance(self.arrival_counts, served)})
        incumbent = self.deployment
        j_before, adv_before = score_deployment(self.platform, self.model, trace, incumbent)
        window_counts = np.sum([np.asarray(h["counts"]) for h in history], axis=0)
        layer_seconds: list[float] = []
        search_info: dict[str, Any]
        if cfg.search_mode == "lpt":
            owners = lpt_owners(window_counts, self.W)
            candidate = Deployment.single_copy(owners, self.W, incumbent.max_slots_per_rank - self.E // self.W)
            search_info = {"kind": "lpt", "swaps_evaluated": 0}
        else:
            start = incumbent.owners if cfg.search_mode == "warm" else Deployment.block(self.L, self.E, self.W).owners
            seeds = {"lpt": lpt_owners(window_counts, self.W)} if cfg.lpt_seed else None
            replicas = None
            if cfg.extra_slots_per_rank > 0 and cfg.replica_seconds_per_layer > 0:
                replicas = ReplicaSearchConfig(extra_slots_per_rank=cfg.extra_slots_per_rank, seconds_per_layer=float(cfg.replica_seconds_per_layer), rng_seed=seed)
            plan = optimize(
                self.platform,
                self.model,
                trace,
                start=np.asarray(start),
                budget_s=float(cfg.search_seconds_per_layer),
                workers=int(cfg.search_workers),
                replicas=replicas,
                seed=seed,
                seeds=seeds,
                clock=cfg.search_clock,
            )
            replica_seconds = {int(r.get("layer", i)): float(r.get("seconds", 0.0)) for i, r in enumerate(plan.replica_reports)}
            layer_seconds = [float(r.get("seconds", 0.0)) + replica_seconds.get(int(r.get("layer", i)), 0.0) for i, r in enumerate(plan.layer_reports)]
            candidate = deployment_from_plan(plan, trace, self.W, cfg.extra_slots_per_rank)
            search_info = {
                "kind": "warm_descent" if cfg.search_mode == "warm" else "cold_descent",
                "swaps_evaluated": int(sum(int(r.get("swaps_evaluated", 0)) for r in plan.layer_reports)),
                "seed_choices": [r.get("seed_choice") for r in plan.layer_reports],
                "stop_reasons": [r.get("stop_reason") for r in plan.layer_reports],
                "plan_predicted_ns": float(plan.predicted_ns),
                "plan_start_ns": float(plan.start_ns),
                "replicas": int(candidate.replica_count),
            }
        j_after, adv_after = score_deployment(self.platform, self.model, trace, candidate)
        if cfg.layer_atomic:
            changed = [l for l in range(self.L) if not (np.array_equal(candidate.owners[l], incumbent.owners[l]) and np.array_equal(candidate.hosts[l], incumbent.hosts[l]))]
            gaining = [l for l in changed if adv_after[l] < adv_before[l] * (1.0 - cfg.layer_kappa_pct / 100.0)]
            mixed = incumbent.replace_layers(candidate, gaining) if gaining else incumbent
            j_mixed = score_deployment(self.platform, self.model, trace, mixed)[0] if gaining else j_before
            switched = tuple(gaining)
        else:
            mixed, j_mixed = candidate, j_after
            switched = tuple(l for l in range(self.L) if not np.array_equal(candidate.owners[l], incumbent.owners[l]) or not np.array_equal(candidate.hosts[l], incumbent.hosts[l]))
        gain_pct = (j_before - j_mixed) / j_before * 100.0 if j_before > 0 else 0.0
        accepted = bool(switched) and gain_pct >= cfg.kappa_pct and mixed.fingerprint != incumbent.fingerprint
        final = mixed if accepted else incumbent
        ledger = migration_ledger(incumbent, final, self.expert_bytes, bw_bytes_per_ns=cfg.migration_bw_bytes_per_ns, startup_ns=cfg.migration_startup_ns)
        total_cpu = time.process_time() - cpu0
        inline_search = sum(layer_seconds) if cfg.search_workers == 1 else 0.0
        overhead = max(0.0, total_cpu - inline_search)
        ready_delay = search_delay_ns(layer_seconds, cfg.control_workers) + overhead * 1e9
        ledger.update(
            {
                "trigger_id": self.trigger_id,
                "reasons": list(reasons),
                "mode": cfg.search_mode,
                "seed": seed,
                "distance_at_fire": self.distance(),
                "train_before_ns": j_before,
                "train_candidate_ns": j_after,
                "train_after_ns": j_mixed,
                "gain_pct": gain_pct,
                "kappa_pct": cfg.kappa_pct,
                "accepted": accepted,
                "layers_switched": list(switched),
                "layer_search_seconds": layer_seconds,
                "search_delay_ns": ready_delay,
                "serial_overhead_cpu_seconds": overhead,
                "host_wall_seconds": time.perf_counter() - wall0,
                "control_workers": cfg.control_workers,
                "before_fingerprint": incumbent.fingerprint,
                "after_fingerprint": final.fingerprint,
                **sample,
                **search_info,
            }
        )
        self.events.append({"event": "propose", **{k: v for k, v in ledger.items() if k not in ("transfers", "traffic_bytes")}})
        return Candidate(
            deployment=final,
            accepted=accepted,
            gain_pct=gain_pct,
            layers_switched=switched,
            ready_delay_ns=float(ready_delay),
            install_duration_ns=float(ledger["duration_ns"]) if accepted else 0.0,
            migrated_bytes=int(ledger["bytes"]) if accepted else 0,
            reference=fire_reference,
            trigger_id=self.trigger_id,
            ledger=ledger,
        )

    # -- install ---------------------------------------------------------------
    def commit(self, candidate: Candidate) -> None:
        """Take the candidate into service; the fire-time window becomes the new reference."""

        if candidate.accepted:
            self.deployment = candidate.deployment
            self.version += 1
        self.reference = np.array(candidate.reference, copy=True)
        self.events.append({"event": "commit", "trigger_id": candidate.trigger_id, "accepted": candidate.accepted, "version": self.version, "fingerprint": self.deployment.fingerprint})

    # -- detached search ---------------------------------------------------------
    def export_window(self, path) -> Any:
        """Save what a detached search needs: config, deployment, history and counts."""

        from pathlib import Path

        history = self.training_history()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            config=np.array(json.dumps(self.cfg.as_dict())),
            owners=self.deployment.owners,
            hosts=self.deployment.hosts,
            fractions=self.deployment.fractions,
            max_slots_per_rank=self.deployment.max_slots_per_rank,
            count_sum=self.count_sum,
            reference=self.reference if self.reference is not None else np.zeros((self.L, self.E)),
            has_reference=np.array(self.reference is not None),
            history_routes=np.concatenate([np.asarray(h["routes_lxk"]) for h in history], axis=1) if history else np.zeros((self.L, 0, self.spec.top_k), dtype=np.int64),
            history_homes=np.concatenate([np.asarray(h["home_x"]) for h in history]) if history else np.zeros(0, dtype=np.int64),
            history_sizes=np.array([int(np.asarray(h["routes_lxk"]).shape[1]) for h in history], dtype=np.int64),
            history_end_ns=np.array([float(h.get("end_ns", 0.0)) for h in history]),
            steps=self.steps,
            trigger_id=self.trigger_id,
            searches=self.searches,
        )
        return target

    @classmethod
    def from_window(cls, platform, model, path) -> Controller:
        """Rebuild a controller (deployment, history, counts) from :meth:`export_window`."""

        with np.load(path) as z:
            cfg = RefreshConfig(**json.loads(str(z["config"])))
            deployment = Deployment(z["owners"], z["hosts"], z["fractions"], int(z["max_slots_per_rank"]))
            controller = cls(platform, model, deployment, cfg)
            controller.count_sum = np.array(z["count_sum"], dtype=np.int64)
            controller.counts.append(np.array(z["count_sum"], dtype=np.int64))
            controller.reference = np.array(z["reference"]) if bool(z["has_reference"]) else None
            offset = 0
            for size, end_ns in zip(z["history_sizes"].tolist(), z["history_end_ns"].tolist(), strict=True):
                routes = np.array(z["history_routes"][:, offset : offset + size])
                homes = np.array(z["history_homes"][offset : offset + size])
                offset += size
                record = {"routes_lxk": routes, "home_x": homes, "counts": step_counts(routes, controller.E), "end_ns": end_ns, "step": 0}
                controller.history.append(record)
                controller.latest = record
            controller.steps = int(z["steps"])
            controller.trigger_id = int(z["trigger_id"])
            controller.searches = int(z["searches"])
        return controller

    # -- one-call convenience --------------------------------------------------
    def step(self, routes_lxk: np.ndarray, home_x: np.ndarray | None = None, *, end_ns: float = 0.0) -> Candidate | None:
        """Observe a step; if the trigger fires, search, certify and commit immediately."""

        self.observe(routes_lxk, home_x, end_ns=end_ns)
        reasons = self.should_fire()
        if not reasons:
            return None
        candidate = self.propose(reasons=reasons)
        self.commit(candidate)
        return candidate


__all__ = [
    "Candidate",
    "Controller",
    "RefreshConfig",
    "SEARCH_MODES",
    "TRIGGERS",
    "block_homes",
    "deployment_from_plan",
    "distribution",
    "drift_distance",
    "placement_state",
    "score_deployment",
    "search_delay_ns",
    "served_trace",
    "step_counts",
]
