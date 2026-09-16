"""Re-derive a replay's outcome from its raw logs and check every invariant.

The audit reads only the raw rows and the corpus: every request admitted
once and completed once on the cluster that admitted it, seats never over
committed, every token served exactly once in order, steps of one cluster
never overlapping, recorded counts equal to the corpus routes, searches
causal (the history ends before the search starts), installs after
readiness and never overlapping a step, and the summary totals equal to the
re-derived sums.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np


def audit_replay(result, corpus, *, home_seat_caps: Sequence[int] | None = None, recompute_routes: bool = True) -> dict[str, Any]:
    raw = result.raw if hasattr(result, "raw") else result["raw"]
    summary = result.summary if hasattr(result, "summary") else result["summary"]
    caps = home_seat_caps if home_seat_caps is not None else summary.get("home_seat_caps")
    N = int(corpus.n_requests)
    lengths = np.asarray(corpus.lengths)
    homes = np.asarray(corpus.homes)
    dispatches: dict[int, dict] = {}
    assigned: dict[int, tuple] = {}
    for d in raw["dispatches"]:
        if d["event"] != "dispatch":
            continue
        gid = d["group_id"]
        assert gid not in dispatches, "duplicate dispatch id"
        assert math.isfinite(d["time_ns"]) and math.isfinite(d["ready_ns"])
        assert d["ready_ns"] >= d["time_ns"], "dispatch ready before decision"
        if "max_queue" in summary:
            assert d["queue_depth_before"] <= summary["max_queue"], "visible queue bound exceeded"
        dispatches[gid] = d
        counts: Counter = Counter()
        for a in d["assignments"]:
            rid, c, h = a["request_id"], a["cluster"], a["home"]
            assert rid not in assigned, "request assigned twice"
            assigned[rid] = (gid, c, h)
            counts[c, h] += 1
        for (c, h), count in counts.items():
            quota = d["available_slot_quotas"][str(c)][h]
            assert count <= quota, "dispatch quota exceeded"
            if caps is not None:
                assert 0 <= quota <= caps[h], "invalid declared slot quota"
    admissions: dict[int, dict] = {}
    for r in raw["admissions"]:
        rid = r["request_id"]
        assert rid not in admissions and 0 <= rid < N, "duplicate/invalid admission"
        assert rid in assigned, "admission without dispatch assignment"
        gid, c, h = assigned[rid]
        d = dispatches[gid]
        assert r["group_id"] == gid and r["cluster"] == c and r["home"] == h, "admission/dispatch linkage mismatch"
        assert r["decision_time_ns"] == d["time_ns"] and r["admit_time_ns"] == d["ready_ns"], "admission/dispatch time mismatch"
        assert r["admit_time_ns"] >= r["queue_enter_time_ns"], "admission precedes visibility"
        assert math.isclose(r["visible_wait_ns"], r["admit_time_ns"] - r["queue_enter_time_ns"], abs_tol=1e-6)
        admissions[rid] = r
    assert set(admissions) == set(assigned) == set(range(N)), "not every request admitted once"
    done: dict[int, dict] = {}
    for r in raw["completions"]:
        rid = r["request_id"]
        assert rid not in done, "duplicate completion in RAW"
        assert r["tokens"] == lengths[rid], "completion length mismatch"
        assert math.isfinite(r["completion_time_ns"]) and r["completion_time_ns"] >= admissions[rid]["admit_time_ns"]
        assert r["cluster"] == admissions[rid]["cluster"], "request moved clusters"
        done[rid] = r
    assert set(done) == set(range(N)), "not every request completed"
    times = [r["completion_time_ns"] for r in raw["completions"]]
    assert times == sorted(times), "completion notifications not chronological"
    # reservations hold seats from the decision, including dispatch latency
    occupancy = []
    for rid, r in admissions.items():
        start, end, h = r["decision_time_ns"], done[rid]["completion_time_ns"], int(homes[rid])
        assert h == r["home"], "source home changed"
        if end > start:
            occupancy.append((start, 1, r["cluster"], h))
            occupancy.append((end, -1, r["cluster"], h))
    occupied: Counter = Counter()
    for _, delta, c, h in sorted(occupancy):
        occupied[c, h] += delta
        assert occupied[c, h] >= 0, "negative seat occupancy"
        if caps is not None:
            assert occupied[c, h] <= caps[h], "admission occupancy exceeds capacity"
    assert not any(occupied.values()), "seat reservations not released"
    next_position = np.zeros(N, dtype=np.int64)
    last_token_end = np.zeros(N, dtype=float)
    cluster_steps: dict[int, list] = defaultdict(list)
    cluster_last_end: dict[int, float] = {}
    total = 0
    service = 0.0
    for r in raw["steps"]:
        start, end, duration = r["start_ns"], r["end_ns"], r["duration_ns"]
        assert all(math.isfinite(x) for x in (start, end, duration)) and duration > 0, "invalid service duration"
        assert end == start + duration, "bad step duration ledger"
        assert len(r["request_ids"]) == r["live_count"] == len(r["positions"]) == len(r["homes"]), "padded/missing live token"
        assert r["live_count"] > 0 and len(set(r["request_ids"])) == r["live_count"], "empty or duplicated step"
        for rid, pos, home in zip(r["request_ids"], r["positions"], r["homes"], strict=True):
            assert home == int(homes[rid]), "source home changed"
            assert r["cluster"] == admissions[rid]["cluster"], "token changed cluster"
            assert start >= admissions[rid]["admit_time_ns"], "token started before admission"
            assert pos == next_position[rid], "position sequence not contiguous"
            assert start >= last_token_end[rid], "overlapping request steps"
            next_position[rid] += 1
            last_token_end[rid] = end
        if caps is not None:
            count = Counter(r["homes"])
            assert all(count[h] <= caps[h] for h in count), "step home capacity exceeded"
        counts = np.asarray(r["counts"])
        assert counts.shape == (corpus.n_layers, corpus.num_experts), "RAW count shape mismatch"
        assert np.all(counts.sum(-1) == r["live_count"] * corpus.top_k), "route-count conservation failed"
        if recompute_routes:
            routes = corpus.routes(r["request_ids"], r["positions"])
            recomputed = np.stack([np.bincount(routes[l].ravel(), minlength=corpus.num_experts) for l in range(corpus.n_layers)])
            assert np.array_equal(recomputed, counts), "RAW counts differ from route reconstruction"
        c = r["cluster"]
        assert start >= cluster_last_end.get(c, 0.0), "overlapping cluster steps"
        cluster_last_end[c] = end
        cluster_steps[c].append({k: r[k] for k in ("start_ns", "end_ns", "mapping_version", "mapping_fingerprint")})
        total += r["live_count"]
        service += duration
    assert np.array_equal(next_position, lengths), "position sequence not contiguous"
    for rid in range(N):
        if lengths[rid] > 0:
            assert last_token_end[rid] == done[rid]["completion_time_ns"], "final-token completion mismatch"
    searches: dict[int, dict] = {}
    starts: dict[int, dict] = {}
    finished: dict[int, dict] = {}
    discarded: dict[int, dict] = {}
    for r in raw["refreshes"]:
        event = r["event"]
        if event == "search_start":
            assert r["trigger_id"] not in searches, "duplicate search id"
            searches[r["trigger_id"]] = r
            assert r["history_max_end_ns"] <= r["time_ns"], "search observes future steps"
            assert r["ready_time_ns"] >= r["time_ns"], "negative search readiness"
        elif event == "install_start":
            tid = r["trigger_id"]
            assert tid not in starts, "duplicate installation"
            starts[tid] = r
            s = searches[tid]
            assert s["cluster"] == r["cluster"], "candidate installed on wrong cluster"
            assert r["time_ns"] >= s["ready_time_ns"], "install precedes readiness"
            assert r["end_ns"] >= r["time_ns"], "negative install duration"
            assert r["accepted"] == s["accepted"] and r["mapping_fingerprint"] == s["candidate_fingerprint"], "install/search candidate mismatch"
            if not r["accepted"]:
                assert r["duration_ns"] == 0 and r["migrated_bytes"] == 0, "retained incumbent charged an install"
            assert not any(x["start_ns"] < r["end_ns"] and x["end_ns"] > r["time_ns"] for x in cluster_steps[r["cluster"]]), "install overlaps cluster execution"
        elif event == "install_complete":
            tid = r["trigger_id"]
            assert tid not in finished, "duplicate install completion"
            finished[tid] = r
        elif event == "search_discarded":
            tid = r["trigger_id"]
            assert tid not in discarded, "search discarded twice"
            discarded[tid] = r
    assert set(starts) == set(finished), "installation missing completion"
    assert not set(starts).intersection(discarded), "installed candidate also discarded"
    assert set(searches) == set(starts) | set(discarded), "search lifecycle incomplete"
    install_sum = 0.0
    moved = 0
    drain = max(times, default=0.0)
    for tid, r in starts.items():
        end = finished[tid]
        assert end["cluster"] == r["cluster"] and end["time_ns"] == r["end_ns"], "installation completion mismatch"
        assert end["time_ns"] <= drain, "installation extends beyond replay drain"
        assert end["accepted"] == r["accepted"], "install acceptance changed"
        if r["accepted"]:
            assert end["mapping_fingerprint"] == r["mapping_fingerprint"], "wrong candidate installed"
        install_sum += r["duration_ns"]
        moved += r["migrated_bytes"]
    for c, rows in cluster_steps.items():
        updates = sorted((r for r in finished.values() if r["cluster"] == c and r["accepted"]), key=lambda x: x["time_ns"])
        for r in rows:
            before = [u for u in updates if u["time_ns"] <= r["start_ns"]]
            assert r["mapping_version"] == len(before), "step uses wrong deployment version"
            if before:
                assert r["mapping_fingerprint"] == before[-1]["mapping_fingerprint"], "step uses wrong deployment"
    assert total == int(lengths.sum()) == summary["total_processed_tokens"], "total token mismatch"
    assert math.isclose(service, summary["aggregate_cluster_service_time_ns"], rel_tol=1e-12, abs_tol=1e-6)
    assert math.isclose(drain, summary["fleet_drain_time_ns"], rel_tol=1e-12, abs_tol=1e-6)
    assert math.isclose(install_sum, summary["install_time_ns"], rel_tol=1e-12, abs_tol=1e-6)
    assert moved == summary["migrated_bytes"] and len(discarded) == summary["discarded_pending_searches"]
    return {
        "status": "pass",
        "requests": N,
        "tokens": total,
        "steps": sum(len(v) for v in cluster_steps.values()),
        "searches": len(searches),
        "installs": sum(1 for r in starts.values() if r["accepted"]),
        "fleet_drain_time_ns_recomputed": drain,
        "aggregate_service_ns_recomputed": service,
        "migration_bytes_recomputed": moved,
        "routes_recomputed": bool(recompute_routes),
    }


__all__ = ["audit_replay"]
