"""Routed-trace workload container for the M1 mapping optimizer.

The optimizer operates on the *logical* routed trace of one decode step plus a
placement decision, and lowers them to the same ``MappedStepWork`` arrays the
frozen evaluators consume.  The lowering semantics mirror the panel's
``legacy_destination_coalesced_a2a_v0`` contract:

* one hidden row per (token, destination rank) pair — multiple assignments of
  one token that land on the same rank share a single row (destination
  coalescing);
* the traffic matrices keep the local diagonal (local rows are real kernel
  input rows; only the phase model prices the diagonal at zero bytes);
* Combine rows are the exact transpose of Dispatch rows (destination-local
  reduction, then the reverse A2A).
"""

from __future__ import annotations

import hashlib

import numpy as np


class RoutedStepTrace:
    """One routed decode step: logical top-k expert ids per token per layer.

    ``routes_lxk`` has shape ``[layers, tokens, top_k]`` and holds logical
    expert ids without duplicates inside one ``(layer, token)`` row, matching
    the runtime-ledger contract.  ``home_x`` gives each token's source rank.
    """

    def __init__(
        self,
        routes_lxk: np.ndarray,
        *,
        num_experts: int,
        world_size: int,
        home_x: np.ndarray | None = None,
    ) -> None:
        routes = np.ascontiguousarray(routes_lxk, dtype=np.int64)
        if routes.ndim != 3:
            raise ValueError("routes_lxk must have shape [layers, tokens, top_k]")
        layers, tokens, top_k = routes.shape
        if layers == 0 or tokens == 0 or top_k == 0:
            raise ValueError("routes_lxk cannot be empty")
        if num_experts <= 0 or world_size <= 0:
            raise ValueError("num_experts and world_size must be positive")
        if routes.min() < 0 or routes.max() >= num_experts:
            raise ValueError("routes_lxk contains an out-of-range expert id")
        if top_k > 1:
            ordered = np.sort(routes, axis=2)
            if bool((np.diff(ordered, axis=2) == 0).any()):
                raise ValueError("routes_lxk contains duplicate top-k ids in a row")
        if home_x is None:
            if tokens % world_size:
                raise ValueError(
                    "block-contiguous homes need tokens divisible by world_size"
                )
            home = np.repeat(
                np.arange(world_size, dtype=np.int64), tokens // world_size
            )
        else:
            home = np.ascontiguousarray(home_x, dtype=np.int64)
            if home.shape != (tokens,):
                raise ValueError("home_x must have one source rank per token")
            if home.min() < 0 or home.max() >= world_size:
                raise ValueError("home_x contains an out-of-range rank")
        self.routes_lxk = routes
        self.num_experts = int(num_experts)
        self.world_size = int(world_size)
        self.home_x = home
        self.num_layers = layers
        self.num_tokens = tokens
        self.top_k = top_k

        # Assignment histogram per layer/expert; placement-invariant.
        self.n_le = np.zeros((layers, num_experts), dtype=np.int64)
        for layer in range(layers):
            self.n_le[layer] = np.bincount(
                routes[layer].ravel(), minlength=num_experts
            )

        # Ragged token index per (layer, expert): the tokens selecting that
        # expert, used for O(n_e) incremental row updates on a move.
        self._token_order_l: list[np.ndarray] = []
        self._flat_order_l: list[np.ndarray] = []
        self._token_offsets_l: list[np.ndarray] = []
        for layer in range(layers):
            flat = routes[layer].ravel()
            order = np.argsort(flat, kind="stable")
            self._flat_order_l.append(order.astype(np.int64))
            self._token_order_l.append((order // top_k).astype(np.int64))
            self._token_offsets_l.append(
                np.searchsorted(flat[order], np.arange(num_experts + 1))
            )

        digest = hashlib.sha256()
        digest.update(routes.tobytes())
        digest.update(home.tobytes())
        digest.update(f"{num_experts}:{world_size}".encode())
        self.fingerprint = f"routed-step-{digest.hexdigest()[:16]}"

    def tokens_of(self, layer: int, expert: int) -> np.ndarray:
        """Return the token indices selecting ``expert`` at ``layer``."""

        offsets = self._token_offsets_l[layer]
        return self._token_order_l[layer][offsets[expert] : offsets[expert + 1]]

    def assignment_slots_of(self, layer: int, expert: int) -> np.ndarray:
        """Flat ``routes[layer].ravel()`` indices of ``expert``'s assignments.

        Aligned element-wise with :meth:`tokens_of`; used by replica states to
        address per-assignment routing choices.
        """

        offsets = self._token_offsets_l[layer]
        return self._flat_order_l[layer][offsets[expert] : offsets[expert + 1]]

    def block_owner_baseline(self) -> np.ndarray:
        """Panel A convention: expert ``e`` on rank ``e // (E / W)``."""

        if self.num_experts % self.world_size:
            raise ValueError("equal-capacity baseline needs E divisible by W")
        per_rank = self.num_experts // self.world_size
        owners = np.arange(self.num_experts, dtype=np.int64) // per_rank
        return np.tile(owners, (self.num_layers, 1))

    def round_robin_owner_baseline(self) -> np.ndarray:
        """Round-robin convention: expert ``e`` on rank ``e % W``."""

        owners = np.arange(self.num_experts, dtype=np.int64) % self.world_size
        return np.tile(owners, (self.num_layers, 1))


def assignments_by_home(trace: RoutedStepTrace, layer: int) -> np.ndarray:
    """``a[e, s]``: assignments of expert ``e`` contributed by home rank ``s``.

    A token's home rank is the rank that holds its hidden state; an expert
    hosted on its dominant home rank keeps those rows local.  Used by the
    locality seed, the LP floor and the resource-directed candidate family.
    """

    a_es = np.zeros((trace.num_experts, trace.world_size), dtype=np.int64)
    flat = trace.routes_lxk[layer].ravel()
    homes = np.repeat(trace.home_x, trace.top_k)
    np.add.at(a_es, (flat, homes), 1)
    return a_es
