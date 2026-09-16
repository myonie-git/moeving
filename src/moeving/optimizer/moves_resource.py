"""Resource-directed candidate family (PCIe host-staging fabrics).

The default M1 candidate generator focuses on *ranks* (the critical rank, the
core-critical rank and the source of the critical rank's latest incoming
flow).  On the PCIe host-staging graph the binding element is usually a
*shared resource* -- one NUMA domain's host write/read path carries the
remote traffic of four GPUs at 19 B/ns, five times slower than a GPU port --
so a rank-centric witness points at the wrong knob.

This module reads the bottleneck **resource** of the binding flow from the
numba K3 model (``flow_witness``) and turns it into swap candidates that act
on that resource:

* ``host_read(n)`` / ``gpu_rx(d)``: too many rows *received* by domain n /
  rank d  -> swap hot experts hosted there with cold experts elsewhere;
* ``host_write(n)`` / ``gpu_tx(s)``: too many remote rows *emitted* by domain
  n / rank s -> pull experts with high affinity to the emitter's own tokens
  onto the emitter (rows become local), pushing low-affinity experts out;
* ``inter_numa(a,b)``: too many bytes crossing a->b -> pull experts hosted in
  b that domain-a tokens want into domain a, pushing experts a's tokens do
  not want out;
* ``core``: the critical rank is compute-bound -> rebalance hot/cold experts.

Pairs are scored by a static proxy (assignment counts / home affinities),
the top of the list is shuffled and prepended to a slice of the default
rank-focused candidates, and the kernel prices them as usual (screen +
bound); acceptance never changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer

if TYPE_CHECKING:  # the compiled K3 twin is optional (moeving[fast]); only its witness is used here
    from moeving.evaluator.comm.numba_k3 import NumbaGroupedK3A2ACompletion
from moeving.evaluator.lowering import assignments_by_home as _assignments_by_home

__all__ = ["PcieWitness", "ResourceDirectedCandidates", "pcie_layer_witness", "resource_kind"]


def resource_kind(key: tuple) -> str:
    if key[0] == "pcie":
        return str(key[1])  # gpu_tx / gpu_rx
    if key[0] == "host_shm":
        return f"host_{key[1]}" if key[1] in ("write", "read") else str(key[1])
    return "other"


@dataclass(frozen=True)
class PcieWitness:
    critical_rank: int
    branch: str  # combine_tx | combine_rx | dispatch_tx | dispatch_rx | core
    flow: tuple[int, int] | None
    resource: tuple | None
    kind: str  # host_write | host_read | inter_numa | gpu_tx | gpu_rx | core
    load_ns: np.ndarray
    resource_keys: list


def _binding_flow(w: dict, rank: int) -> int | None:
    mask = (w["src"] == rank) | (w["dst"] == rank)
    if not mask.any():
        return None
    idx = np.flatnonzero(mask)
    return int(idx[np.argmax(w["done"][idx])])


def pcie_layer_witness(
    scorer: IncrementalScorer, layer: int, k3: NumbaGroupedK3A2ACompletion
) -> PcieWitness:
    """Binding flow and its bottleneck resource at the current placement."""

    state = scorer.state
    world = state.trace.world_size
    rows = state.traffic_lww[layer]
    zero = np.zeros(world)
    dispatch = k3.flow_witness(zero, rows, scorer.model.dispatch_row_bytes)
    core = np.array([scorer._core_ns(layer, r) for r in range(world)])
    core_done = dispatch["done_r"] + core
    combine = k3.flow_witness(core_done, np.ascontiguousarray(rows.T), scorer.model.combine_row_bytes)
    critical = int(np.argmax(combine["done_r"]))
    keys = combine["resource_keys"]
    if combine["done_r"][critical] > core_done[critical] * (1.0 + 1e-9):
        f = _binding_flow(combine, critical)
        assert f is not None
        src, dst = int(combine["src"][f]), int(combine["dst"][f])
        key = keys[int(combine["bottleneck"][f])]
        return PcieWitness(
            critical_rank=critical,
            branch="combine_tx" if src == critical else "combine_rx",
            flow=(src, dst),
            resource=key,
            kind=resource_kind(key),
            load_ns=combine["load_ns"],
            resource_keys=keys,
        )
    # Release-bound: the critical rank's core_done is the latest release.
    core_excess = core[critical] - float(np.mean(core))
    dispatch_excess = dispatch["done_r"][critical] - float(np.mean(dispatch["done_r"]))
    f = _binding_flow(dispatch, critical)
    if f is None or core_excess >= dispatch_excess:
        return PcieWitness(
            critical_rank=critical,
            branch="core",
            flow=None,
            resource=None,
            kind="core",
            load_ns=dispatch["load_ns"],
            resource_keys=keys,
        )
    src, dst = int(dispatch["src"][f]), int(dispatch["dst"][f])
    key = keys[int(dispatch["bottleneck"][f])]
    return PcieWitness(
        critical_rank=critical,
        branch="dispatch_tx" if src == critical else "dispatch_rx",
        flow=(src, dst),
        resource=key,
        kind=resource_kind(key),
        load_ns=dispatch["load_ns"],
        resource_keys=keys,
    )


class ResourceDirectedCandidates:
    """Callable ``(scorer, layer, rng, sample) -> [(expert_a, expert_b), ...]``."""

    def __init__(
        self,
        k3: NumbaGroupedK3A2ACompletion,
        node_by_rank: tuple[int, ...],
        *,
        directed_share: float = 0.75,
        hot: int = 24,
        cold: int = 32,
    ) -> None:
        self.k3 = k3
        self.node_by_rank = np.asarray(node_by_rank, dtype=np.int64)
        self.directed_share = float(directed_share)
        self.hot = int(hot)
        self.cold = int(cold)
        self._affinity: dict[tuple[int, int], np.ndarray] = {}
        self.witness_counts: dict[str, int] = {}
        self.last_witness: PcieWitness | None = None

    # ------------------------------------------------------------ helpers
    def affinity(self, trace, layer: int) -> np.ndarray:
        key = (id(trace), layer)
        a = self._affinity.get(key)
        if a is None:
            a = np.asarray(_assignments_by_home(trace, layer), dtype=np.float64)  # [E, W]
            self._affinity[key] = a
        return a

    @staticmethod
    def _pairs(pull: np.ndarray, push: np.ndarray, score_pull, score_push, owners):
        pairs = []
        for a in pull:
            for b in push:
                if owners[a] != owners[b]:
                    s = float(score_pull[a] - score_push[b])
                    if s > 0.0:
                        pairs.append((s, int(a), int(b)))
        pairs.sort(reverse=True)
        return [(a, b) for _, a, b in pairs]

    def directed_pairs(self, w: PcieWitness, owners: np.ndarray, a_es: np.ndarray) -> list:
        dom = self.node_by_rank
        n_e = a_es.sum(axis=1)
        experts = np.arange(owners.shape[0])
        rank_dom = dom[owners]  # domain of each expert's host rank
        if w.kind in ("host_read", "gpu_rx", "core"):
            if w.kind == "host_read":
                n = int(w.resource[2])
                inside = experts[rank_dom == n]
                outside = experts[rank_dom != n]
            else:
                r = int(w.resource[2]) if w.kind == "gpu_rx" else w.critical_rank
                inside = experts[owners == r]
                outside = experts[owners != r]
            hot = inside[np.argsort(-n_e[inside], kind="stable")][: self.hot]
            cold = outside[np.argsort(n_e[outside], kind="stable")][: self.cold]
            return self._pairs(hot, cold, n_e, n_e, owners)
        if w.kind in ("host_write", "gpu_tx"):
            if w.kind == "host_write":
                n = int(w.resource[2])
                ranks = np.flatnonzero(dom == n)
                # heaviest remote emitters first
                rows_emitted = np.array([self._emitted_rows(owners, a_es, s) for s in ranks])
                ranks = ranks[np.argsort(-rows_emitted, kind="stable")][:2]
            else:
                ranks = np.array([int(w.resource[2])])
            pairs = []
            for s in ranks:
                aff = a_es[:, s]
                on_s = experts[owners == s]
                off_s = experts[owners != s]
                pull = off_s[np.argsort(-aff[off_s], kind="stable")][: self.hot]
                push = on_s[np.argsort(aff[on_s], kind="stable")][: self.cold // 2]
                pairs += self._pairs(pull, push, aff, aff, owners)
            return pairs
        if w.kind == "inter_numa":
            a, b = int(w.resource[2]), int(w.resource[3])
            src_ranks = np.flatnonzero(dom == a)
            aff_a = a_es[:, src_ranks].sum(axis=1)
            in_b = experts[rank_dom == b]
            in_a = experts[rank_dom == a]
            pull = in_b[np.argsort(-aff_a[in_b], kind="stable")][: self.hot]
            push = in_a[np.argsort(aff_a[in_a], kind="stable")][: self.cold]
            return self._pairs(pull, push, aff_a, aff_a, owners)
        return []

    @staticmethod
    def _emitted_rows(owners: np.ndarray, a_es: np.ndarray, s: int) -> float:
        # proxy: assignments of s-homed tokens that land off-rank
        return float(a_es[owners != s, s].sum())

    # -------------------------------------------------------------- entry
    def __call__(self, scorer: IncrementalScorer, layer: int, rng, sample: int) -> list:
        from moeving.optimizer.moves import certificate_pairs as _candidate_pairs

        w = pcie_layer_witness(scorer, layer, self.k3)
        self.last_witness = w
        self.witness_counts[w.kind] = self.witness_counts.get(w.kind, 0) + 1
        owners = scorer.state.owners_le[layer]
        a_es = self.affinity(scorer.state.trace, layer)
        directed = self.directed_pairs(w, owners, a_es)
        n_dir = min(len(directed), int(sample * self.directed_share))
        head = directed[: 2 * n_dir]
        rng.shuffle(head)
        head = head[:n_dir]
        rest = _candidate_pairs(scorer, layer, rng, sample)
        seen = set(head)
        tail = [p for p in rest if p not in seen and (p[1], p[0]) not in seen]
        return head + tail[: max(0, sample - len(head))]
