"""Physical-input-aware progressive fluid communication service.

Legacy WPF gives every logical flow one vote on every path resource.  The
target Causal arbitration contract instead selects between eligible physical
inputs; flows behind the same input share that input's vote.  This module keeps
the legacy solver intact and provides two explicit alternatives:

``port_equal_share``
    Fix only the arbitration identity, while retaining one scalar whole-path
    rate per flow.

``port_progressive``
    Progressively redistributes residual capacity when a flow is capped by a
    different path resource.  This makes every modeled resource
    work-conserving for the current active set (for example, the classic
    parking-lot residual-bandwidth case).

Both are flow-level evaluators.  They intentionally do not claim to model
finite FIFO credit, per-hop backlog age, HOL blocking, or chunk non-preemption;
those remain properties of the Causal chunk reference.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from moeving.evaluator.comm.wpf import ResourceKey

ShareGroup: TypeAlias = tuple[object, ...]
PortFluidPolicy: TypeAlias = Literal["port_equal_share", "port_progressive"]


@dataclass(frozen=True, slots=True)
class PortResourceUse:
    """One resource incidence and the physical-input vote used there."""

    resource: ResourceKey
    share_group: ShareGroup

    def __post_init__(self) -> None:
        if not self.resource:
            raise ValueError("resource must be non-empty")
        if not self.share_group:
            raise ValueError("share_group must be non-empty")


@dataclass(frozen=True, slots=True)
class PortFluidFlow:
    """One logical message with physical-input identity at each resource."""

    flow_id: str
    src: int
    dst: int
    payload_bytes: float
    release_ns: float
    path_uses: tuple[PortResourceUse, ...]

    def __post_init__(self) -> None:
        if not self.flow_id:
            raise ValueError("flow_id must be non-empty")
        if self.src < 0 or self.dst < 0 or self.src == self.dst:
            raise ValueError("a port-fluid flow requires distinct endpoints")
        if self.payload_bytes <= 0 or not math.isfinite(self.payload_bytes):
            raise ValueError("payload_bytes must be finite and > 0")
        if self.release_ns < 0 or not math.isfinite(self.release_ns):
            raise ValueError("release_ns must be finite and >= 0")
        if not self.path_uses:
            raise ValueError("path_uses must be non-empty")
        resources = [use.resource for use in self.path_uses]
        if len(resources) != len(set(resources)):
            raise ValueError("a flow path must not contain one resource twice")


@dataclass(frozen=True, slots=True)
class PortFluidSolution:
    """Per-flow completion and rate-allocation diagnostics."""

    flow_done_ns_by_id: Mapping[str, float]
    flow_duration_ns_by_id: Mapping[str, float]
    bottleneck_resource_by_id: Mapping[str, ResourceKey]
    event_count: int
    interval_count: int
    policy: PortFluidPolicy
    fixed_iterations: int | None = None
    iteration_max_relative_change: tuple[float, ...] = ()
    average_contention_by_flow_resource: Mapping[
        str, Mapping[ResourceKey, float]
    ] | None = None
    # KJ averages instantaneous bottleneck rates; it does not average contention.
    samples_per_flow: int | None = None
    effective_bandwidth_bytes_per_ns_by_id: Mapping[str, float] | None = None
    bottleneck_sample_counts_by_flow_resource: Mapping[
        str, Mapping[ResourceKey, int]
    ] | None = None


@dataclass(frozen=True, slots=True)
class _GroupedOccupancyPrefix:
    """Integral of ``active groups * active flows in one group``.

    Physical-input arbitration first gives every active input group one vote;
    logical flows behind that input then split its vote.  The inverse service
    rate seen by a flow is therefore ``G_e(t) * N_{e,g}(t) / B_e``.  This
    prefix stores the time integral of that contention term for every group.

    Router radix is bounded in the supported resource graphs, so building all
    group prefixes remains ``O(L log L)`` in the number of flow-resource
    incidences ``L``.
    """

    times: tuple[float, ...]
    area_at_time_by_group: Mapping[ShareGroup, tuple[float, ...]]
    contention_after_time_by_group: Mapping[ShareGroup, tuple[float, ...]]

    @classmethod
    def from_intervals(
        cls,
        intervals: Sequence[tuple[float, float, ShareGroup]],
    ) -> _GroupedOccupancyPrefix:
        deltas: dict[float, dict[ShareGroup, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        groups: set[ShareGroup] = set()
        for start, finish, group in intervals:
            deltas[start][group] += 1
            deltas[finish][group] -= 1
            groups.add(group)
        times = tuple(sorted(deltas))
        ordered_groups = tuple(sorted(groups, key=repr))
        counts = {group: 0 for group in ordered_groups}
        area = {group: 0.0 for group in ordered_groups}
        area_rows = {group: [] for group in ordered_groups}
        contention_rows = {group: [] for group in ordered_groups}
        previous = times[0]
        active_group_count = 0
        for time_ns in times:
            delta_ns = time_ns - previous
            for group in ordered_groups:
                area[group] += active_group_count * counts[group] * delta_ns
            for group, delta in deltas[time_ns].items():
                counts[group] += delta
                if counts[group] < 0:
                    raise RuntimeError("grouped occupancy became negative")
            active_group_count = sum(value > 0 for value in counts.values())
            for group in ordered_groups:
                area_rows[group].append(area[group])
                contention_rows[group].append(
                    float(active_group_count * counts[group])
                )
            previous = time_ns
        return cls(
            times=times,
            area_at_time_by_group={
                group: tuple(values) for group, values in area_rows.items()
            },
            contention_after_time_by_group={
                group: tuple(values) for group, values in contention_rows.items()
            },
        )

    def area(self, group: ShareGroup, time_ns: float) -> float:
        index = bisect_right(self.times, time_ns) - 1
        if index < 0:
            return 0.0
        return self.area_at_time_by_group[group][index] + self.contention_after_time_by_group[
            group
        ][index] * (time_ns - self.times[index])


def _validate_inputs(
    flows: Sequence[PortFluidFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
) -> tuple[tuple[PortFluidFlow, ...], dict[ResourceKey, float]]:
    frozen = tuple(flows)
    identifiers = [flow.flow_id for flow in frozen]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("flow_id values must be unique")
    capacity = {resource: float(value) for resource, value in capacity_bytes_per_ns.items()}
    if any(value <= 0 or not math.isfinite(value) for value in capacity.values()):
        raise ValueError("resource capacities must be finite and > 0")
    missing = {
        use.resource for flow in frozen for use in flow.path_uses if use.resource not in capacity
    }
    if missing:
        raise ValueError(f"missing capacities for resources: {sorted(missing, key=repr)!r}")
    return frozen, capacity


def _uses_by_resource(
    active: set[str],
    by_id: Mapping[str, PortFluidFlow],
) -> dict[ResourceKey, dict[ShareGroup, list[str]]]:
    grouped: dict[ResourceKey, dict[ShareGroup, list[str]]] = defaultdict(lambda: defaultdict(list))
    for flow_id in sorted(active):
        for use in by_id[flow_id].path_uses:
            grouped[use.resource][use.share_group].append(flow_id)
    return grouped


def _port_equal_share_rates(
    active: set[str],
    by_id: Mapping[str, PortFluidFlow],
    capacity: Mapping[ResourceKey, float],
) -> tuple[dict[str, float], dict[str, ResourceKey]]:
    grouped = _uses_by_resource(active, by_id)
    offer: dict[tuple[str, ResourceKey], float] = {}
    for resource, groups in grouped.items():
        group_share = capacity[resource] / len(groups)
        for members in groups.values():
            flow_share = group_share / len(members)
            for flow_id in members:
                offer[(flow_id, resource)] = flow_share
    bottleneck: dict[str, ResourceKey] = {}
    rate: dict[str, float] = {}
    for flow_id in active:
        resources = tuple(use.resource for use in by_id[flow_id].path_uses)
        winner = min(resources, key=lambda resource: (offer[(flow_id, resource)], repr(resource)))
        bottleneck[flow_id] = winner
        rate[flow_id] = offer[(flow_id, winner)]
    return rate, bottleneck


def _port_progressive_rates(
    active: set[str],
    by_id: Mapping[str, PortFluidFlow],
    capacity: Mapping[ResourceKey, float],
) -> tuple[dict[str, float], dict[str, ResourceKey]]:
    """Solve hierarchical port fairness with cross-resource demand caps.

    On each resource the outer max-min allocation is between physical-input
    groups.  The group's allocation is then max-min shared by its logical
    flows.  A flow's offer on every *other* resource acts as its demand cap,
    so bandwidth left unused by an upstream-bottlenecked flow is reclaimed
    without giving its physical input extra arbitration votes.

    The resource offers are a small fixed point.  Paths in this simulator are
    short and the map is piecewise linear, so the iteration normally settles
    in a handful of rounds.
    """

    def capped_waterfill(
        budget: float,
        caps: Mapping[object, float],
    ) -> dict[object, float]:
        """Max-min allocate ``budget`` subject to non-negative demand caps."""

        allocation = {item: 0.0 for item in caps}
        remaining = set(caps)
        residual = max(0.0, budget)
        while remaining:
            share = residual / len(remaining)
            capped = {
                item
                for item in remaining
                if math.isfinite(caps[item]) and caps[item] <= share + 1e-14
            }
            if not capped:
                for item in remaining:
                    allocation[item] = share
                break
            for item in capped:
                value = max(0.0, caps[item])
                allocation[item] = value
                residual = max(0.0, residual - value)
            remaining.difference_update(capped)
        return allocation

    grouped = _uses_by_resource(active, by_id)
    offers: dict[tuple[str, ResourceKey], float] = {}

    # Start from independent per-resource hierarchical equal sharing.
    for resource, groups in grouped.items():
        group_budget = capacity[resource] / len(groups)
        for members in groups.values():
            flow_budget = group_budget / len(members)
            for flow_id in members:
                offers[(flow_id, resource)] = flow_budget

    tolerance = 1e-11
    max_iterations = 512
    previous_offers: dict[tuple[str, ResourceKey], float] | None = None
    last_residual = math.inf
    for _iteration in range(max_iterations):
        candidate: dict[tuple[str, ResourceKey], float] = {}
        for resource, groups in grouped.items():
            member_caps_by_group: dict[ShareGroup, dict[str, float]] = {}
            group_caps: dict[ShareGroup, float] = {}
            for group, members in groups.items():
                member_caps: dict[str, float] = {}
                for flow_id in members:
                    other_offers = [
                        offers[(flow_id, use.resource)]
                        for use in by_id[flow_id].path_uses
                        if use.resource != resource
                    ]
                    member_caps[flow_id] = min(other_offers, default=math.inf)
                member_caps_by_group[group] = member_caps
                group_caps[group] = (
                    math.inf
                    if any(math.isinf(value) for value in member_caps.values())
                    else sum(member_caps.values())
                )

            group_allocations = capped_waterfill(capacity[resource], group_caps)
            for group, members in groups.items():
                member_allocations = capped_waterfill(
                    group_allocations[group],
                    member_caps_by_group[group],
                )
                for flow_id in members:
                    candidate[(flow_id, resource)] = member_allocations[flow_id]

        scale = max(1.0, max(capacity.values()))
        residual = max(abs(candidate[key] - offers[key]) for key in offers)
        last_residual = residual
        if residual <= tolerance * scale:
            offers = candidate
            break
        if previous_offers is not None:
            cycle_residual = max(abs(candidate[key] - previous_offers[key]) for key in offers)
            if cycle_residual <= tolerance * scale:
                # The Jacobi map is order-reversing and can form a two-cycle
                # when adjacent resources group the same flows differently.
                # Its midpoint is the fixed point for this piecewise-linear
                # hierarchy.  The next iteration still checks the ordinary
                # residual before returning.
                offers = {key: 0.5 * (offers[key] + candidate[key]) for key in offers}
                previous_offers = None
                continue
        previous_offers, offers = offers, candidate
    else:
        raise RuntimeError(
            "port progressive allocation did not converge: "
            f"normalized_residual={last_residual / scale:.3e}"
        )

    rate: dict[str, float] = {}
    bottleneck: dict[str, ResourceKey] = {}
    for flow_id in active:
        resources = tuple(use.resource for use in by_id[flow_id].path_uses)
        winner = min(resources, key=lambda resource: (offers[(flow_id, resource)], repr(resource)))
        value = offers[(flow_id, winner)]
        if value <= 0 or not math.isfinite(value):
            raise RuntimeError("port progressive allocation produced a non-positive rate")
        rate[flow_id] = value
        bottleneck[flow_id] = winner

    return rate, bottleneck


def solve_fast_grouped_wpf(
    flows: Sequence[PortFluidFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
    *,
    iterations: int = 3,
) -> PortFluidSolution:
    """Approximate physical-input equal share with a fixed iteration budget.

    This is the search-path lowering of ``port_equal_share``.  It retains one
    whole-path flow per ``src -> dst`` message and never expands messages into
    chunks.  In each round it averages the hierarchical contention

    ``active physical inputs * active flows behind this input``

    over the flow's current lifetime, then updates the flow duration from its
    worst path resource.  Three rounds are the intended production setting;
    the fixed budget keeps evaluation predictable and avoids an event queue.
    """

    if iterations <= 0:
        raise ValueError("iterations must be > 0")
    frozen, capacity = _validate_inputs(flows, capacity_bytes_per_ns)
    if not frozen:
        return PortFluidSolution(
            {},
            {},
            {},
            0,
            0,
            "port_equal_share",
            fixed_iterations=iterations,
            iteration_max_relative_change=tuple(0.0 for _ in range(iterations)),
            average_contention_by_flow_resource={},
        )

    duration = {
        flow.flow_id: flow.payload_bytes
        / min(capacity[use.resource] for use in flow.path_uses)
        for flow in frozen
    }
    iteration_change: list[float] = []
    final_average: dict[str, dict[ResourceKey, float]] = {}
    final_bottleneck: dict[str, ResourceKey] = {}
    for _round in range(iterations):
        completion = {
            flow.flow_id: flow.release_ns + duration[flow.flow_id]
            for flow in frozen
        }
        intervals_by_resource: dict[
            ResourceKey, list[tuple[float, float, ShareGroup]]
        ] = defaultdict(list)
        for flow in frozen:
            for use in flow.path_uses:
                intervals_by_resource[use.resource].append(
                    (flow.release_ns, completion[flow.flow_id], use.share_group)
                )
        prefixes = {
            resource: _GroupedOccupancyPrefix.from_intervals(intervals)
            for resource, intervals in intervals_by_resource.items()
        }

        next_duration: dict[str, float] = {}
        round_average: dict[str, dict[ResourceKey, float]] = {}
        round_bottleneck: dict[str, ResourceKey] = {}
        for flow in frozen:
            previous_duration = duration[flow.flow_id]
            averages: dict[ResourceKey, float] = {}
            for use in flow.path_uses:
                prefix = prefixes[use.resource]
                contention_area = prefix.area(
                    use.share_group, completion[flow.flow_id]
                ) - prefix.area(use.share_group, flow.release_ns)
                averages[use.resource] = max(
                    1.0,
                    contention_area / previous_duration,
                )
            winner = min(
                (use.resource for use in flow.path_uses),
                key=lambda resource: (
                    capacity[resource] / averages[resource],
                    repr(resource),
                ),
            )
            next_duration[flow.flow_id] = (
                flow.payload_bytes * averages[winner] / capacity[winner]
            )
            round_average[flow.flow_id] = averages
            round_bottleneck[flow.flow_id] = winner
        iteration_change.append(
            max(
                abs(next_duration[flow.flow_id] - duration[flow.flow_id])
                / max(duration[flow.flow_id], 1e-12)
                for flow in frozen
            )
        )
        duration = next_duration
        final_average = round_average
        final_bottleneck = round_bottleneck

    done = {
        flow.flow_id: flow.release_ns + duration[flow.flow_id]
        for flow in frozen
    }
    return PortFluidSolution(
        flow_done_ns_by_id=dict(sorted(done.items())),
        flow_duration_ns_by_id=dict(sorted(duration.items())),
        bottleneck_resource_by_id=dict(sorted(final_bottleneck.items())),
        event_count=0,
        interval_count=sum(len(flow.path_uses) for flow in frozen),
        policy="port_equal_share",
        fixed_iterations=iterations,
        iteration_max_relative_change=tuple(iteration_change),
        average_contention_by_flow_resource=final_average,
    )


def solve_exact_port_fluid(
    flows: Sequence[PortFluidFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
    *,
    policy: PortFluidPolicy = "port_progressive",
) -> PortFluidSolution:
    """Advance the exact release/completion calendar for a port-fluid policy."""

    if policy not in ("port_equal_share", "port_progressive"):
        raise ValueError("unsupported port-fluid policy")
    frozen, capacity = _validate_inputs(flows, capacity_bytes_per_ns)
    if not frozen:
        return PortFluidSolution({}, {}, {}, 0, 0, policy)

    by_id = {flow.flow_id: flow for flow in frozen}
    pending = sorted(frozen, key=lambda flow: (flow.release_ns, flow.flow_id))
    pending_index = 0
    remaining = {flow.flow_id: flow.payload_bytes for flow in frozen}
    active: set[str] = set()
    done: dict[str, float] = {}
    bottleneck: dict[str, ResourceKey] = {}
    event_count = 0
    interval_count = 0
    time_ns = pending[0].release_ns
    tolerance = 1e-10

    while len(done) != len(frozen):
        released_now = False
        while (
            pending_index < len(pending)
            and pending[pending_index].release_ns <= time_ns + tolerance
        ):
            active.add(pending[pending_index].flow_id)
            pending_index += 1
            released_now = True
        if released_now:
            event_count += 1
        if not active:
            if pending_index >= len(pending):
                raise RuntimeError("port-fluid calendar stalled with unfinished flows")
            time_ns = pending[pending_index].release_ns
            continue

        if policy == "port_progressive":
            rates, interval_bottleneck = _port_progressive_rates(active, by_id, capacity)
        else:
            rates, interval_bottleneck = _port_equal_share_rates(active, by_id, capacity)

        next_release_delta = math.inf
        if pending_index < len(pending):
            next_release_delta = max(0.0, pending[pending_index].release_ns - time_ns)
        next_finish_delta = min(remaining[flow_id] / rates[flow_id] for flow_id in active)
        delta = min(next_release_delta, next_finish_delta)
        if delta < -tolerance or not math.isfinite(delta):
            raise RuntimeError("port-fluid calendar produced an invalid event delta")
        delta = max(0.0, delta)
        if delta <= tolerance and next_release_delta <= tolerance:
            time_ns = pending[pending_index].release_ns
            continue

        interval_count += 1
        for flow_id in active:
            remaining[flow_id] = max(0.0, remaining[flow_id] - rates[flow_id] * delta)
            bottleneck[flow_id] = interval_bottleneck[flow_id]
        time_ns += delta

        completed = [
            flow_id
            for flow_id in active
            if remaining[flow_id] <= tolerance * max(1.0, by_id[flow_id].payload_bytes)
        ]
        if completed:
            event_count += 1
            for flow_id in completed:
                remaining[flow_id] = 0.0
                done[flow_id] = time_ns
                active.remove(flow_id)

    return PortFluidSolution(
        flow_done_ns_by_id=dict(sorted(done.items())),
        flow_duration_ns_by_id={
            flow.flow_id: done[flow.flow_id] - flow.release_ns for flow in frozen
        },
        bottleneck_resource_by_id=dict(sorted(bottleneck.items())),
        event_count=event_count,
        interval_count=interval_count,
        policy=policy,
    )


__all__ = [
    "PortFluidFlow",
    "PortFluidPolicy",
    "PortFluidSolution",
    "PortResourceUse",
    "ShareGroup",
    "solve_exact_port_fluid",
    "solve_fast_grouped_wpf",
]
