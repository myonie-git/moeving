"""``Mesh2D`` — single- or multi-die 2D mesh.

In M0 only single-die topologies are exercised; multi-die exists in the
config schema for forward compatibility (and is enforced by tests in M1).
"""

from __future__ import annotations

from collections.abc import Iterator

from moeving.evaluator.mesh.config import TopologyConfig
from moeving.evaluator.mesh.link import Link, TileId
from moeving.evaluator.mesh.routing import RoutingPolicy, build_routing


class Mesh2D:
    def __init__(self, cfg: TopologyConfig):
        if cfg.rows <= 0 or cfg.cols <= 0:
            raise ValueError(f"mesh dims must be positive, got {cfg.rows}x{cfg.cols}")
        if cfg.rows % cfg.die_rows != 0 or cfg.cols % cfg.die_cols != 0:
            raise ValueError(
                f"mesh {cfg.rows}x{cfg.cols} not divisible by dies "
                f"{cfg.die_rows}x{cfg.die_cols}"
            )
        self.rows = cfg.rows
        self.cols = cfg.cols
        self.die_rows = cfg.die_rows
        self.die_cols = cfg.die_cols
        self.intra_die_bw_gbps = cfg.intra_die_bw_gbps
        self.inter_die_bw_gbps = cfg.inter_die_bw_gbps
        self.router_latency_cycles = cfg.router_latency_cycles
        self.ns_per_cycle = cfg.ns_per_cycle
        self.serialization_ns_per_byte = cfg.serialization_ns_per_byte
        self.buffer_bytes_per_port = cfg.buffer_bytes_per_port
        self.flit_bytes = cfg.flit_bytes
        self._routing: RoutingPolicy = build_routing(cfg.routing)
        self._rows_per_die = cfg.rows // cfg.die_rows
        self._cols_per_die = cfg.cols // cfg.die_cols
        self._tile_cache: tuple[TileId, ...] = tuple(self._all_tiles())
        # Route memo: routing policies are deterministic pure functions of
        # (src, dst), so the first computed tuple is returned for every
        # repeat query.  Entries accumulate only for actually-used pairs.
        self._path_cache: dict[tuple[TileId, TileId], tuple[Link, ...]] = {}

    @property
    def routing(self) -> RoutingPolicy:
        return self._routing

    def _all_tiles(self) -> Iterator[TileId]:
        for r in range(self.rows):
            for c in range(self.cols):
                yield TileId(self._die_id(r, c), r, c)

    def _die_id(self, row: int, col: int) -> int:
        die_row = row // self._rows_per_die
        die_col = col // self._cols_per_die
        return die_row * self.die_cols + die_col

    def tile_at(self, row: int, col: int) -> TileId:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError(f"tile ({row},{col}) out of range")
        return TileId(self._die_id(row, col), row, col)

    def tiles(self) -> tuple[TileId, ...]:
        return self._tile_cache

    def num_tiles(self) -> int:
        return self.rows * self.cols

    def num_dies(self) -> int:
        return self.die_rows * self.die_cols

    def neighbours(self, t: TileId) -> tuple[TileId, ...]:
        out: list[TileId] = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = t.row + dr, t.col + dc
            if 0 <= r < self.rows and 0 <= c < self.cols:
                out.append(self.tile_at(r, c))
        return tuple(out)

    def hop_count(self, a: TileId, b: TileId) -> int:
        return abs(a.row - b.row) + abs(a.col - b.col)

    def link(self, a: TileId, b: TileId) -> Link:
        if self.hop_count(a, b) != 1:
            raise ValueError(f"link requires adjacent tiles, got {a} -> {b}")
        is_inter = a.die_id != b.die_id
        bw = self.inter_die_bw_gbps if is_inter else self.intra_die_bw_gbps
        return Link(a=a, b=b, inter_die=is_inter, bw_gbps=bw)

    def is_inter_die(self, lnk: Link) -> bool:
        return lnk.inter_die

    def path(self, a: TileId, b: TileId) -> tuple[Link, ...]:
        # Only routing policies that explicitly declare deterministic path
        # selection may share cached routes.  This keeps future adaptive or
        # load-aware policies from being silently frozen on their first path.
        if not getattr(self._routing, "cacheable", False):
            return self._routing.path(self, a, b)
        key = (a, b)
        hit = self._path_cache.get(key)
        if hit is None:
            hit = self._routing.path(self, a, b)
            self._path_cache[key] = hit
        return hit

    # --- M1.4: chiplet helpers --------------------------------------------

    def die_id_for(self, tile: TileId) -> int:
        return self._die_id(tile.row, tile.col)

    def die_coords(self, die_id: int) -> tuple[int, int]:
        if not (0 <= die_id < self.num_dies()):
            raise IndexError(f"die_id {die_id} out of range [0,{self.num_dies()})")
        return divmod(die_id, self.die_cols)

    def die_id_at(self, die_row: int, die_col: int) -> int:
        if not (0 <= die_row < self.die_rows and 0 <= die_col < self.die_cols):
            raise IndexError(f"die coords ({die_row},{die_col}) out of range")
        return die_row * self.die_cols + die_col

    def tiles_in_die(self, die_id: int) -> tuple[TileId, ...]:
        dr, dc = self.die_coords(die_id)
        r0 = dr * self._rows_per_die
        c0 = dc * self._cols_per_die
        return tuple(
            self.tile_at(r, c)
            for r in range(r0, r0 + self._rows_per_die)
            for c in range(c0, c0 + self._cols_per_die)
        )

    def adjacent_dies(self, die_id: int) -> tuple[int, ...]:
        dr, dc = self.die_coords(die_id)
        out: list[int] = []
        for ddr, ddc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = dr + ddr, dc + ddc
            if 0 <= nr < self.die_rows and 0 <= nc < self.die_cols:
                out.append(self.die_id_at(nr, nc))
        return tuple(out)

    def gateway_pair_between(
        self, src_die: int, dst_die: int
    ) -> tuple[TileId, TileId]:
        """Return ``(source_gw, target_gw)`` for two ADJACENT dies.

        * Horizontal adjacency (left/right): both gateways at the centroid
          row of the shared die row span.
        * Vertical adjacency (up/down): both gateways at the centroid col.
        Centroid is ``rpd // 2`` / ``cpd // 2`` (floor), deterministic.
        """
        sdr, sdc = self.die_coords(src_die)
        ddr, ddc = self.die_coords(dst_die)
        if abs(sdr - ddr) + abs(sdc - ddc) != 1:
            raise ValueError(
                f"dies {src_die}({sdr},{sdc}) and {dst_die}({ddr},{ddc}) "
                f"are not adjacent in the die grid"
            )
        rpd = self._rows_per_die
        cpd = self._cols_per_die
        if sdc != ddc:
            row_start = sdr * rpd
            center_row = row_start + rpd // 2
            if ddc > sdc:
                src_col = (sdc + 1) * cpd - 1
                dst_col = src_col + 1
            else:
                src_col = sdc * cpd
                dst_col = src_col - 1
            return (self.tile_at(center_row, src_col),
                    self.tile_at(center_row, dst_col))
        col_start = sdc * cpd
        center_col = col_start + cpd // 2
        if ddr > sdr:
            src_row = (sdr + 1) * rpd - 1
            dst_row = src_row + 1
        else:
            src_row = sdr * rpd
            dst_row = src_row - 1
        return (self.tile_at(src_row, center_col),
                self.tile_at(dst_row, center_col))

    def gateway_pairs(self) -> list[tuple[int, int, TileId, TileId]]:
        """All ordered (src_die, dst_die, source_gw, target_gw) tuples."""
        out: list[tuple[int, int, TileId, TileId]] = []
        for src_die in range(self.num_dies()):
            for dst_die in self.adjacent_dies(src_die):
                src_gw, dst_gw = self.gateway_pair_between(src_die, dst_die)
                out.append((src_die, dst_die, src_gw, dst_gw))
        return out

    # --- M5B: memory topology helpers -----------------------------------------

    def tiles_per_die(self) -> int:
        """Number of tiles per die (same for all dies)."""
        return self._rows_per_die * self._cols_per_die

    def die_local_coords(self, tile: TileId) -> tuple[int, int]:
        """Return ``(row_in_die, col_in_die)`` for *tile* within its die.

        Both coordinates are in ``[0, _rows_per_die)`` and
        ``[0, _cols_per_die)`` respectively.
        """
        dr, dc = self.die_coords(tile.die_id)
        return (tile.row - dr * self._rows_per_die, tile.col - dc * self._cols_per_die)

    def tile_local_index(self, tile: TileId) -> int:
        """Row-major linear index of *tile* within its die, in ``[0, tiles_per_die())``."""
        r, c = self.die_local_coords(tile)
        return r * self._cols_per_die + c
