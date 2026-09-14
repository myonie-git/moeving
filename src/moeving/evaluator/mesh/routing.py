"""Routing policies (M1.4 / M3.EPLB-G6).

* ``XYRouting``        — original M0 X-first-then-Y. Crosses die
                         boundaries at whatever tile the XY walk lands
                         on; appropriate for single-die or for sweeps
                         that want raw boundary crossings.
* ``YXRouting``        — the other minimal dimension order: Y first,
                         then X.
* ``BalancedXYRouting`` — deterministic per-flow split between XY and YX.
                         It is still minimal and cacheable, but spreads a
                         traffic matrix over both legal dimension orders.
* ``XYGatewayRouting`` — chiplet-aware. Same-die path is identical to
                         ``XYRouting``; cross-die path walks the die
                         grid X-first-then-Y, crossing each die
                         boundary through the centroid gateway pair.
* ``SwitchNonblockingRouting`` — M3.EPLB-G6 SYNTHETIC GPU-like switch
                         fabric. Same-die (same-device) traffic is the
                         identical local XY mesh path; cross-die
                         (cross-device) traffic takes ONE dedicated
                         switch link per ordered (src_die, dst_die)
                         device pair, so different device pairs never
                         share an inter-device link → no route-dependent
                         hot-link contention and no multi-die transit.
                         NOT real hardware; bytes and per-hop service
                         time are still charged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from moeving.evaluator.mesh.link import Link, TileId

if TYPE_CHECKING:
    from moeving.evaluator.mesh.mesh2d import Mesh2D


@runtime_checkable
class RoutingPolicy(Protocol):
    name: str

    def path(self, mesh: Mesh2D, src: TileId, dst: TileId) -> tuple[Link, ...]:
        ...


@runtime_checkable
class RouteFunction(Protocol):
    """A bound route callable consumed by communication timing operators.

    Unlike :class:`RoutingPolicy`, the topology has already been bound.  This
    makes route selection an explicit input to a formula or event simulator:
    ``route_fn(src, dst) -> ordered directed resources``.
    """

    name: str

    def __call__(self, src: TileId, dst: TileId) -> tuple[Link, ...]: ...


class BoundRoutingFunction:
    """Bind one static routing policy to one mesh without mutating the mesh."""

    __slots__ = ("mesh", "name", "policy", "_cache")

    def __init__(self, mesh: Mesh2D, policy: RoutingPolicy) -> None:
        self.mesh = mesh
        self.policy = policy
        self.name = policy.name
        self._cache: dict[tuple[TileId, TileId], tuple[Link, ...]] = {}

    def __call__(self, src: TileId, dst: TileId) -> tuple[Link, ...]:
        if not getattr(self.policy, "cacheable", False):
            return tuple(self.policy.path(self.mesh, src, dst))
        key = (src, dst)
        path = self._cache.get(key)
        if path is None:
            path = tuple(self.policy.path(self.mesh, src, dst))
            self._cache[key] = path
        return path


def bind_routing(
    mesh: Mesh2D,
    policy: RoutingPolicy | None = None,
) -> BoundRoutingFunction:
    """Return a first-class route function for ``mesh`` and ``policy``."""

    return BoundRoutingFunction(mesh, mesh.routing if policy is None else policy)


class XYRouting:
    name = "xy"
    cacheable = True

    def path(self, mesh: Mesh2D, src: TileId, dst: TileId) -> tuple[Link, ...]:
        if src == dst:
            return ()
        links: list[Link] = []
        cur = src
        while cur.col != dst.col:
            step = 1 if dst.col > cur.col else -1
            nxt = mesh.tile_at(cur.row, cur.col + step)
            links.append(mesh.link(cur, nxt))
            cur = nxt
        while cur.row != dst.row:
            step = 1 if dst.row > cur.row else -1
            nxt = mesh.tile_at(cur.row + step, cur.col)
            links.append(mesh.link(cur, nxt))
            cur = nxt
        return tuple(links)


class YXRouting:
    """Minimal dimension-order routing: row/Y moves, then column/X moves."""

    name = "yx"
    cacheable = True

    def path(self, mesh: Mesh2D, src: TileId, dst: TileId) -> tuple[Link, ...]:
        if src == dst:
            return ()
        links: list[Link] = []
        cur = src
        while cur.row != dst.row:
            step = 1 if dst.row > cur.row else -1
            nxt = mesh.tile_at(cur.row + step, cur.col)
            links.append(mesh.link(cur, nxt))
            cur = nxt
        while cur.col != dst.col:
            step = 1 if dst.col > cur.col else -1
            nxt = mesh.tile_at(cur.row, cur.col + step)
            links.append(mesh.link(cur, nxt))
            cur = nxt
        return tuple(links)


class BalancedXYRouting:
    """Deterministically distribute ordered flows over XY and YX paths.

    This is a static route-table input, not an adaptive router.  The parity
    function is intentionally arithmetic (rather than Python ``hash``), so a
    route is reproducible across processes and runs.  Both choices have the
    same Manhattan hop count; only shared-link contention changes.
    """

    name = "balanced_xy_yx"
    cacheable = True

    def __init__(self) -> None:
        self._xy = XYRouting()
        self._yx = YXRouting()

    @staticmethod
    def _choose_xy(src: TileId, dst: TileId) -> bool:
        parity = src.row * 31 + src.col * 17 + dst.row * 13 + dst.col * 7
        return (parity & 1) == 0

    def path(self, mesh: Mesh2D, src: TileId, dst: TileId) -> tuple[Link, ...]:
        policy = self._xy if self._choose_xy(src, dst) else self._yx
        return policy.path(mesh, src, dst)


class XYGatewayRouting:
    """Chiplet-aware XY: cross-die hops go through deterministic gateways.

    Algorithm:

    1. Same-die: identical to ``XYRouting``.
    2. Different dies:
       a. Walk the die grid X-first-then-Y for a sequence of adjacent
          die-pair transitions ``(d_cur → d_next)``.
       b. For each transition:
          * intra-die XY from current tile to ``source_gateway``;
          * inter-die link ``source_gateway → target_gateway``;
          * current tile = ``target_gateway``.
       c. After the last transition, intra-die XY from current to dst.

    All links are real mesh links (``mesh.link`` rejects non-adjacent
    tiles), so inter-die crossings can only occur at gateway pairs.
    """

    name = "xy_gateway"
    cacheable = True

    def path(self, mesh: Mesh2D, src: TileId, dst: TileId) -> tuple[Link, ...]:
        if src == dst:
            return ()
        if src.die_id == dst.die_id:
            return XYRouting().path(mesh, src, dst)
        die_path = _die_grid_xy(mesh, src.die_id, dst.die_id)
        links: list[Link] = []
        current = src
        intra = XYRouting()
        for d_cur, d_next in die_path:
            source_gw, target_gw = mesh.gateway_pair_between(d_cur, d_next)
            links.extend(intra.path(mesh, current, source_gw))
            links.append(mesh.link(source_gw, target_gw))
            current = target_gw
        links.extend(intra.path(mesh, current, dst))
        return tuple(links)


def _die_grid_xy(
    mesh: Mesh2D, src_die: int, dst_die: int,
) -> list[tuple[int, int]]:
    """Walk the die grid X-first-then-Y; return [(d_cur, d_next), ...]."""
    sdr, sdc = mesh.die_coords(src_die)
    ddr, ddc = mesh.die_coords(dst_die)
    seq: list[tuple[int, int]] = []
    cur_dr, cur_dc = sdr, sdc
    while cur_dc != ddc:
        step = 1 if ddc > cur_dc else -1
        next_dc = cur_dc + step
        seq.append((mesh.die_id_at(cur_dr, cur_dc),
                    mesh.die_id_at(cur_dr, next_dc)))
        cur_dc = next_dc
    while cur_dr != ddr:
        step = 1 if ddr > cur_dr else -1
        next_dr = cur_dr + step
        seq.append((mesh.die_id_at(cur_dr, cur_dc),
                    mesh.die_id_at(next_dr, cur_dc)))
        cur_dr = next_dr
    return seq


class SwitchNonblockingRouting:
    """M3.EPLB-G6 — SYNTHETIC GPU-like nonblocking switch fabric.

    The G6 study models each **die** as a coarse communication *device*
    (endpoint). The SWITCH governs only the INTER-device fabric; intra-device
    transport is unchanged:

    * Same-die ``src``/``dst``: delegate to ``XYRouting`` (byte- and
      hop-identical to ``mesh_congested`` — within a device the local NoC is
      the same regardless of the inter-device fabric, so this part of the
      mesh-vs-switch comparison is held fixed).
    * Cross-die ``src``/``dst``: exactly ONE dedicated switch link
      ``src_port → dst_port`` (a synthetic ``Link`` keyed uniquely by the
      ordered ``(src_die, dst_die)`` device-port pair, carrying
      ``inter_die_bw_gbps``). There is NO intra-device transit and NO transit
      through intermediate devices — the device presents a single switch port,
      and staging to that port is treated as part of the device's internal
      pipeline (the spec's "intra-device very-high-BW" abstraction).

    Because the switch link object is unique per ordered device pair, packets
    on *different* device pairs never share a link → there is no
    route-dependent hot-link contention. Packets on the *same* device pair
    still serialize on that pair's dedicated link (per-pair bandwidth). This
    is a synthetic switch model — NO real-GPU-hardware latency claim; bytes
    and the per-hop switch service time are still charged. Per-pair link
    bandwidth equals the mesh ``inter_die_bw_gbps`` so the ONLY difference vs
    ``xy_gateway`` is the absence of shared-path congestion / multi-device
    transit.

    The switch port of a die is its centroid tile (deterministic), cached per
    die on first use.
    """

    name = "switch_nonblocking"
    cacheable = True

    def __init__(self) -> None:
        self._port_cache: dict[int, TileId] = {}
        self._xy = XYRouting()

    def _switch_port(self, mesh: Mesh2D, die_id: int) -> TileId:
        cached = self._port_cache.get(die_id)
        if cached is not None:
            return cached
        rpd = mesh.rows // mesh.die_rows
        cpd = mesh.cols // mesh.die_cols
        dr, dc = mesh.die_coords(die_id)
        cr = dr * rpd + (rpd - 1) / 2.0
        cc = dc * cpd + (cpd - 1) / 2.0
        port = min(
            mesh.tiles_in_die(die_id),
            key=lambda t: (abs(t.row - cr) + abs(t.col - cc), t.row, t.col),
        )
        self._port_cache[die_id] = port
        return port

    def path(self, mesh: Mesh2D, src: TileId, dst: TileId) -> tuple[Link, ...]:
        if src == dst:
            return ()
        if src.die_id == dst.die_id:
            return self._xy.path(mesh, src, dst)
        # Cross-device: exactly one dedicated switch link, contention-isolated
        # per ordered (src_die, dst_die) pair. No intra-device transit.
        src_port = self._switch_port(mesh, src.die_id)
        dst_port = self._switch_port(mesh, dst.die_id)
        return (Link(
            a=src_port, b=dst_port, inter_die=True,
            bw_gbps=mesh.inter_die_bw_gbps,
        ),)


def build_routing(kind: str) -> RoutingPolicy:
    if kind == "xy":
        return XYRouting()
    if kind == "yx":
        return YXRouting()
    if kind == "balanced_xy_yx":
        return BalancedXYRouting()
    if kind == "xy_gateway":
        return XYGatewayRouting()
    if kind == "switch_nonblocking":
        return SwitchNonblockingRouting()
    raise ValueError(f"unknown routing kind: {kind!r}")
