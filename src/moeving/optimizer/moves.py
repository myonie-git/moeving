"""Candidate moves for one layer.

All candidates are atomic swaps of two experts on different ranks (they keep
every rank at equal capacity).  The default family is *certificate guided*:
under a max-plus objective only a change that touches the binding path can
lower the layer's advance, so candidates pair the experts of the layer's
critical rank, its compute-critical rank and the source of its latest
incoming flow with experts elsewhere.  Uniform cross-rank pairs widen the
neighbourhood on plateaus; the exhaustive sweep proves a swap-local optimum.
"""

from __future__ import annotations

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.optimizer.moves_resource import ResourceDirectedCandidates, resource_kind

CandidateFn = "callable(scorer, layer, rng, sample) -> list[tuple[int, int]]"


def certificate_pairs(
    scorer: IncrementalScorer, layer: int, rng: np.random.Generator, sample: int
) -> list[tuple[int, int]]:
    """Swap pairs touching the binding path: critical-rank experts x others."""

    detail = scorer.layer_detail(layer)
    owners = scorer.state.owners_le[layer]
    focus_ranks = {detail["critical_rank"], detail["core_critical_rank"]}
    if detail["rx_suffix_source"] is not None:
        focus_ranks.add(int(detail["rx_suffix_source"]))
    focus = np.nonzero(np.isin(owners, list(focus_ranks)))[0]
    others = np.nonzero(~np.isin(owners, list(focus_ranks)))[0]
    if len(focus) == 0 or len(others) == 0:
        return []
    pairs = [(int(a), int(b)) for a in focus for b in others]
    rng.shuffle(pairs)
    return pairs[:sample]


def random_cross_rank_pairs(
    scorer: IncrementalScorer, layer: int, rng: np.random.Generator, sample: int
) -> list[tuple[int, int]]:
    """Uniform cross-rank swap candidates (plateau-widening pass)."""

    owners = scorer.state.owners_le[layer]
    experts = len(owners)
    pairs: list[tuple[int, int]] = []
    for _ in range(sample * 3):
        a = int(rng.integers(experts))
        b = int(rng.integers(experts))
        if owners[a] != owners[b]:
            pairs.append((a, b))
            if len(pairs) >= sample:
                break
    return pairs


def all_cross_rank_pairs(
    scorer: IncrementalScorer, layer: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Every cross-rank swap pair once, in random order (exhaustive sweep)."""

    owners = scorer.state.owners_le[layer]
    a, b = np.triu_indices(len(owners), k=1)
    keep = owners[a] != owners[b]
    pairs = np.stack([a[keep], b[keep]], axis=1)
    rng.shuffle(pairs, axis=0)
    return [(int(x), int(y)) for x, y in pairs]


__all__ = [
    "CandidateFn",
    "ResourceDirectedCandidates",
    "all_cross_rank_pairs",
    "certificate_pairs",
    "random_cross_rank_pairs",
    "resource_kind",
]
