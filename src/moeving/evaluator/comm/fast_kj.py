"""Fixed-round, sampled-rate Whole-Path Fluid completion estimation.

KJ computes E_t[min_resource B*w(t)], not min_resource B/E_t[contention].
It uses the same flows and physical-input equal-sharing law as
``solve_exact_port_fluid(..., policy="port_equal_share")``. For ordinary
logical-flow equal sharing, assign all flows the same group on each resource.
No chunk expansion, progressive residual redistribution, or convergence claim
is implied by this solver.
"""

from __future__ import annotations

import math
import operator
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from moeving.evaluator.comm.port_fluid import (
    PortFluidFlow,
    PortFluidSolution,
    ShareGroup,
    _validate_inputs,
)
from moeving.evaluator.comm.wpf import ResourceKey


@dataclass(frozen=True, slots=True)
class _CountTimeline:
    times: tuple[float, ...]
    counts: tuple[int, ...]

    def at(self, time_ns: float) -> int:
        index = bisect_right(self.times, time_ns) - 1
        return self.counts[index] if index >= 0 else 0


@dataclass(frozen=True, slots=True)
class _ResourceActivityIndex:
    """Sparse count timelines, not a materialized set of flows per event.

    Only changed groups receive entries. Construction and storage do not
    multiply the number of events by the number of groups. Each query uses
    two binary searches, irrespective of the number of active competitors.
    """

    active_groups: _CountTimeline
    flows_by_group: Mapping[ShareGroup, _CountTimeline]

    @classmethod
    def build(
        cls, intervals: Sequence[tuple[float, float, ShareGroup]]
    ) -> _ResourceActivityIndex:
        deltas: dict[float, dict[ShareGroup, int]] = defaultdict(lambda: defaultdict(int))
        for start, finish, group in intervals:
            deltas[start][group] += 1
            deltas[finish][group] -= 1
        times = tuple(sorted(deltas))
        counts: dict[ShareGroup, int] = defaultdict(int)
        group_times: dict[ShareGroup, list[float]] = defaultdict(list)
        group_counts: dict[ShareGroup, list[int]] = defaultdict(list)
        active_count = 0
        active_counts: list[int] = []
        for time_ns in times:
            # Apply all equal-time ends and starts together: [start, finish).
            for group, delta in deltas[time_ns].items():
                previous = counts[group]
                current = previous + delta
                active_count += int(current > 0) - int(previous > 0)
                counts[group] = current
                group_times[group].append(time_ns)
                group_counts[group].append(current)
            active_counts.append(active_count)
        return cls(
            active_groups=_CountTimeline(times, tuple(active_counts)),
            flows_by_group={
                group: _CountTimeline(tuple(group_times[group]), tuple(values))
                for group, values in group_counts.items()
            },
        )

    def contention(self, group: ShareGroup, time_ns: float) -> int:
        return self.active_groups.at(time_ns) * self.flows_by_group[group].at(time_ns)


def _positive_budget(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def solve_fast_wpf_kj(
    flows: Sequence[PortFluidFlow],
    capacity_bytes_per_ns: Mapping[ResourceKey, float],
    *,
    iterations: int = 3,
    samples: int = 8,
) -> PortFluidSolution:
    """Estimate per-flow completion with K Jacobi rounds and J midpoints.

    Release times and routes are inputs, fixed throughout all rounds. In each
    round all flows read the SAME previous-round half-open active intervals.
    A resource offers ``capacity / active_groups / active_flows_in_own_group``.
    Each sample takes the path minimum BEFORE averaging the J rates. The
    next duration is payload / mean_rate; no damping or event-calendar solve
    is silently added. The last round's bandwidths are returned explicitly.

    ``bottleneck_resource_by_id`` is the most frequent final-round sampled
    bottleneck (ties by repr), not a claim that one resource limits the entire
    flow. The complete sample counts are also returned.

    For F flows and I flow-resource incidences, index construction is
    O(I log(1+F)), sampling O(J I log(1+F)) per round, and memory O(I+F+R),
    where R is the number of supplied capacity entries (including unused ones).
    Route construction is outside this function. Fixed K/J bound work, not
    accuracy; iterations can oscillate and finite J can miss short overlaps.
    """
    iterations = _positive_budget(iterations, "iterations")
    samples = _positive_budget(samples, "samples")
    frozen, capacity = _validate_inputs(flows, capacity_bytes_per_ns)
    duration = {
        flow.flow_id: flow.payload_bytes / min(capacity[use.resource] for use in flow.path_uses)
        for flow in frozen
    }
    iteration_change: list[float] = []
    final_rates: dict[str, float] = {}
    final_counts: dict[str, dict[ResourceKey, int]] = {}
    for _round in range(iterations):
        intervals_by_resource: dict[
            ResourceKey, list[tuple[float, float, ShareGroup]]
        ] = defaultdict(list)
        for flow in frozen:
            finish = flow.release_ns + duration[flow.flow_id]
            if not math.isfinite(finish) or finish <= flow.release_ns:
                raise ValueError("flow duration must be finite and representable at its release time")
            for use in flow.path_uses:
                intervals_by_resource[use.resource].append(
                    (flow.release_ns, finish, use.share_group)
                )
        indexes = {
            resource: _ResourceActivityIndex.build(intervals)
            for resource, intervals in intervals_by_resource.items()
        }
        next_duration: dict[str, float] = {}
        for flow in frozen:
            old_duration = duration[flow.flow_id]
            finish = flow.release_ns + old_duration
            path = [
                (use.resource, use.share_group, capacity[use.resource], indexes[use.resource],
                 repr(use.resource))
                for use in flow.path_uses
            ]
            mean_rate = 0.0
            counts: dict[ResourceKey, int] = defaultdict(int)
            for j in range(samples):
                time_ns = flow.release_ns + ((j + 0.5) / samples) * old_duration
                # Floating-point rounding must not put a midpoint at the end.
                time_ns = min(time_ns, math.nextafter(finish, flow.release_ns))
                best_rate = math.inf
                winner = path[0][0]
                winner_key = path[0][4]
                for resource, group, bandwidth, index, resource_key in path:
                    rate = bandwidth / index.contention(group, time_ns)
                    if rate < best_rate or (rate == best_rate and resource_key < winner_key):
                        best_rate = rate
                        winner = resource
                        winner_key = resource_key
                mean_rate += best_rate / samples
                counts[winner] += 1
            next_duration[flow.flow_id] = flow.payload_bytes / mean_rate
            final_rates[flow.flow_id] = mean_rate
            final_counts[flow.flow_id] = dict(counts)
        iteration_change.append(max(
            (abs(next_duration[key] - old) / old for key, old in duration.items()),
            default=0.0,
        ))
        duration = next_duration
    return PortFluidSolution(
        flow_done_ns_by_id={flow.flow_id: flow.release_ns + duration[flow.flow_id] for flow in frozen},
        flow_duration_ns_by_id=duration,
        bottleneck_resource_by_id={
            key: min(counts, key=lambda resource: (-counts[resource], repr(resource)))
            for key, counts in final_counts.items()
        },
        event_count=0,
        interval_count=sum(len(flow.path_uses) for flow in frozen),
        policy="port_equal_share",
        fixed_iterations=iterations,
        iteration_max_relative_change=tuple(iteration_change),
        samples_per_flow=samples,
        effective_bandwidth_bytes_per_ns_by_id=final_rates,
        bottleneck_sample_counts_by_flow_resource=final_counts,
    )


__all__ = ["solve_fast_wpf_kj"]
