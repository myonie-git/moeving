"""Seed placements for one layer.

The search never starts from scratch: every layer begins from the best of a
small portfolio -- the placement already in service (the warm start the
runtime relies on), round-robin, a locality seed that hosts each expert on its
dominant token-home rank, the LP rounding when the floor is enabled, and any
caller-supplied full placements (known-good arms).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from moeving.evaluator.incremental import IncrementalScorer
from moeving.evaluator.lowering import RoutedStepTrace, assignments_by_home


def lp_regret_rounding(x_fractional: np.ndarray, experts_per_rank: int) -> np.ndarray:
    """Round a fractional placement by largest regret first.

    Experts whose LP mass is concentrated (large best-minus-second margin) are
    committed first to their preferred rank; capacity-full ranks fall back to
    the best open rank.  Always returns a valid equal-capacity assignment.
    """

    experts, world = x_fractional.shape
    ordered = np.sort(x_fractional, axis=1)
    margin = ordered[:, -1] - ordered[:, -2] if world > 1 else ordered[:, -1]
    owners = np.full(experts, -1, dtype=np.int64)
    load = np.zeros(world, dtype=np.int64)
    for expert in np.argsort(-margin):
        for rank in np.argsort(-x_fractional[expert]):
            if load[rank] < experts_per_rank:
                owners[expert] = rank
                load[rank] += 1
                break
    if (owners < 0).any():
        raise AssertionError("regret rounding left an expert unplaced")
    return owners


def locality_regret_seed(trace: RoutedStepTrace, layer: int, experts_per_rank: int) -> np.ndarray:
    """Place each expert on its dominant token-home rank, largest regret first."""

    a_es = assignments_by_home(trace, layer)
    experts, world = a_es.shape
    ordered = np.sort(a_es, axis=1)
    margin = ordered[:, -1] - (ordered[:, -2] if world > 1 else 0)
    owners = np.full(experts, -1, dtype=np.int64)
    load = np.zeros(world, dtype=np.int64)
    for expert in np.argsort(-margin):
        for rank in np.argsort(-a_es[expert]):
            if load[rank] < experts_per_rank:
                owners[expert] = rank
                load[rank] += 1
                break
    if (owners < 0).any():
        raise AssertionError("locality seed left an expert unplaced")
    return owners


def with_layer_owners(scorer: IncrementalScorer, layer: int, layer_owners: np.ndarray) -> IncrementalScorer:
    """Replace one layer's owners in place and resync its cached advance.

    Layer placements are independent under the settled contract, so every
    other layer's cached advance stays valid; swapping owners in place keeps
    the shared core memo that a plain reconstruction would lose.
    """

    state = scorer.state
    current = state.owners_le[layer]
    if np.array_equal(current, layer_owners):
        return scorer
    for expert in np.nonzero(current != layer_owners)[0]:
        state.apply_move(layer, int(expert), int(layer_owners[expert]))
    scorer.resync_layer(layer)
    return scorer


def seed_portfolio(
    trace: RoutedStepTrace,
    layer: int,
    incoming: np.ndarray,
    experts_per_rank: int,
    *,
    extra: Mapping[str, np.ndarray] | None = None,
    lp_solution: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The named seeds of one layer, in evaluation order."""

    seeds: dict[str, np.ndarray] = {
        "incoming": np.asarray(incoming, dtype=np.int64).copy(),
        "round_robin": trace.round_robin_owner_baseline()[layer],
        "locality": locality_regret_seed(trace, layer, experts_per_rank),
    }
    for name, owners in (extra or {}).items():
        seeds[name] = np.asarray(owners[layer], dtype=np.int64)
    if lp_solution is not None:
        seeds["lp_rounding"] = lp_regret_rounding(lp_solution, experts_per_rank)
    return seeds


def install_best_seed(
    scorer: IncrementalScorer, layer: int, seeds: Mapping[str, np.ndarray]
) -> tuple[str, float]:
    """Price every seed on the layer and leave the best one installed."""

    best_name, best_advance = "incoming", None
    for name, layer_owners in seeds.items():
        with_layer_owners(scorer, layer, layer_owners)
        advance = scorer.layer_advance(layer)
        if best_advance is None or advance < best_advance:
            best_name, best_advance = name, advance
    if best_name != list(seeds)[-1]:
        with_layer_owners(scorer, layer, seeds[best_name])
    return best_name, float(best_advance)


__all__ = [
    "install_best_seed",
    "locality_regret_seed",
    "lp_regret_rounding",
    "seed_portfolio",
    "with_layer_owners",
]
