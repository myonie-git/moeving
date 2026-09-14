"""Compiled Exact solver must preserve the Python release/completion calendar."""
from dataclasses import replace

import numpy as np
import pytest

from moeving.evaluator.comm.numba_exact import NumbaExactPortFluidA2ACompletion
from moeving.evaluator.platform_pcie import build_numa_wpf


def assert_same_phase(ref, fast, rows, release, row_bytes=8192):
    a = ref.complete(release, rows, row_bytes, phase="combine", layer=7)
    b = fast.complete(release, rows, row_bytes, phase="combine", layer=7)
    # No looser tolerance for candidate scoring. Preserve flow/witness decisions too.
    for key in ("done_ns_r", "tx_done_ns_r", "rx_done_ns_r", "source_share_done_ns_r",
                "regime", "critical_rx_suffix_r"):
        assert getattr(a, key) == getattr(b, key), key
    for key in ("flow_done_ns_by_id", "flow_release_ns_by_id", "bottleneck_resource_by_id",
                "event_count", "interval_count"):
        assert a.details[key] == b.details[key], key


@pytest.mark.parametrize("eta, startup, contract", [(0, 0, "collective_full"),
                                                   (0.5, 100, "collective_full"),
                                                   (1, 1000, "inbound_ready")])
def test_random_and_tied_calendars(eta, startup, contract):
    graph = build_numa_wpf(fixed_iterations=None)
    latency = tuple(tuple(0.0 if s == d else float(10 * (s + d)) for d in range(8)) for s in range(8))
    ref = replace(graph, receiver_gate_eta=eta, active_startup_ns=startup,
                  completion_contract=contract, path_latency_ns_sd=latency if eta else None)
    fast = NumbaExactPortFluidA2ACompletion(ref, emit_details=True)
    rng = np.random.default_rng(3729)
    for case in range(60):
        rows = rng.integers(0, 10000, (8, 8))
        if case % 4 == 0:
            rows[:] = 512  # many simultaneous completions
        elif case % 4 == 1:
            rows *= rng.random((8, 8)) < 0.2
        release = np.zeros(8) if case % 3 == 0 else rng.random(8) * 1e7
        if case % 7 == 0:
            release[:] = 2e8  # large settled offset
        assert_same_phase(ref, fast, rows, release)


def test_empty_single_flow_and_phase_validation():
    ref = build_numa_wpf(fixed_iterations=None)
    fast = NumbaExactPortFluidA2ACompletion(ref, emit_details=True)
    for rows in (np.zeros((8, 8), dtype=int), np.eye(8, dtype=int) * 32):
        assert_same_phase(ref, fast, rows, np.arange(8) * 123.5)
    for s, d in ((0, 7), (4, 5)):
        rows = np.zeros((8, 8), dtype=int)
        rows[s, d] = 1
        assert_same_phase(ref, fast, rows, np.zeros(8), row_bytes=1)
    for kwargs in ({"row_bytes": 0}, {"phase": "invalid"}, {"layer": -1}):
        params = dict(release_ns_r=np.zeros(8), rows_sr=np.zeros((8, 8), dtype=int), row_bytes=1)
        params.update(kwargs)
        with pytest.raises(ValueError):
            fast.complete(**params)


def test_unsupported_policy_never_silently_changes_math():
    with pytest.raises(ValueError):
        NumbaExactPortFluidA2ACompletion(build_numa_wpf(fixed_iterations=3))
    with pytest.raises(ValueError):
        NumbaExactPortFluidA2ACompletion(replace(build_numa_wpf(fixed_iterations=None), policy="port_progressive"))


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_active_flow_releases_match_reference(bad):
    ref = build_numa_wpf(fixed_iterations=None)
    fast = NumbaExactPortFluidA2ACompletion(ref)
    rows = np.zeros((8, 8), dtype=int)
    rows[0, 1] = 1
    release = np.zeros(8)
    release[0] = bad
    for impl in (ref, fast):
        with pytest.raises(ValueError):
            impl.complete(release, rows, 1)


def test_large_integer_payload_uses_the_reference_fallback():
    ref = build_numa_wpf(fixed_iterations=None)
    fast = NumbaExactPortFluidA2ACompletion(ref, emit_details=True)
    rows = [[0] * 8 for _ in range(8)]
    rows[0][7] = 2 ** 80
    assert_same_phase(ref, fast, rows, np.zeros(8))


def test_nonfinite_rank_release_delegates_reference_edge_cases():
    ref = build_numa_wpf(fixed_iterations=None)
    fast = NumbaExactPortFluidA2ACompletion(ref, emit_details=True)
    rows = np.zeros((8, 8), dtype=int)
    rows[0, 1] = 1
    release = np.zeros(8)
    release[1] = float("nan")  # Python max(0, NaN) differs from numpy.maximum.
    a = ref.complete(release, rows, 1)
    b = fast.complete(release, rows, 1)
    np.testing.assert_equal(a.done_ns_r, b.done_ns_r)
    assert a.details["flow_done_ns_by_id"] == b.details["flow_done_ns_by_id"]


def test_capacity_mutation_requires_rebuilding_the_adapter():
    ref = build_numa_wpf(fixed_iterations=None)
    fast = NumbaExactPortFluidA2ACompletion(ref)
    key = next(iter(ref.capacity_bytes_per_ns))
    ref.capacity_bytes_per_ns[key] *= 2
    with pytest.raises(ValueError, match="capacities changed"):
        fast.complete(np.zeros(8), np.ones((8, 8), dtype=int), 8192)
    assert_same_phase(ref, NumbaExactPortFluidA2ACompletion(ref, emit_details=True),
                      np.ones((8, 8), dtype=int), np.zeros(8))
