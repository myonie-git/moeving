"""Workload construction and replay planning for the decode harnesses.

Three research-tree modules merged verbatim (function names unchanged):

* ``chronological_workload`` -- build an auditable time-ordered WildChat
  continuous-batch workload bundle from a capture directory;
* ``decode_window_replay`` -- construct a KV-restorable replay plan for one
  saturated c-batch window and reassemble/audit routed-expert arrays;
* ``dynamic_cbatch_replay`` -- drive vLLM's step API with
  completion-triggered c-batch refills.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CaptureRequest:
    prompt_index: int
    assistant_ts: str
    timestamp_us: int
    prompt_token_count: int
    generated_token_count: int
    effective_decode_tokens: int
    route_layers: int
    route_topk: int
    request_dir: Path


@dataclass(frozen=True)
class Placement:
    request: CaptureRequest
    slot: int
    admission_step: int

    @property
    def completion_step(self) -> int:
        return self.admission_step + self.request.effective_decode_tokens


@dataclass(frozen=True)
class CaptureExclusion:
    request_dir: Path
    reason: str


def _timestamp_us(value: str) -> int:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1_000_000)


def _read_request_metadata(request_dir: Path) -> CaptureRequest | CaptureExclusion:
    try:
        manifest = json.loads((request_dir / "run_manifest.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError) as error:
        raise ValueError(f"cannot read manifest for {request_dir}: {error}") from error

    if manifest.get("alignment_mode") == "prompt_prefix_fallback":
        return CaptureExclusion(request_dir, "prompt_prefix_fallback")
    try:
        wildchat = manifest.get("wildchat_meta") or {}
        timestamp = wildchat["assistant_ts"]
        prompt_tokens = int(manifest["prompt_token_count"])
        generated_tokens = int(manifest["generated_token_count"])
        route = np.load(request_dir / "routed_experts.npy", mmap_mode="r")
        if route.ndim != 3:
            raise ValueError(f"route array has shape {route.shape}, expected three dimensions")
        route_decode_tokens = int(route.shape[0]) - (prompt_tokens - 1)
        effective = min(generated_tokens, route_decode_tokens)
        if effective <= 0:
            return CaptureExclusion(request_dir, "no_effective_decode_route")
        prompt_index = int(manifest.get("prompt_index", request_dir.name.split("_")[-1]))
        return CaptureRequest(
            prompt_index=prompt_index,
            assistant_ts=str(timestamp),
            timestamp_us=_timestamp_us(str(timestamp)),
            prompt_token_count=prompt_tokens,
            generated_token_count=generated_tokens,
            effective_decode_tokens=effective,
            route_layers=int(route.shape[1]),
            route_topk=int(route.shape[2]),
            request_dir=request_dir,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, OSError) as error:
        raise ValueError(f"invalid capture request {request_dir}: {error}") from error


def _discover_requests_with_audit(
    capture_root: Path, *, workers: int = 1
) -> tuple[list[CaptureRequest], dict]:
    run_root = capture_root / "run" if (capture_root / "run").is_dir() else capture_root
    request_dirs = sorted(run_root.glob("prompt_*"))
    if not request_dirs:
        raise ValueError(f"no prompt_* request directories found under {run_root}")
    if workers <= 1:
        rows = [_read_request_metadata(path) for path in request_dirs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_read_request_metadata, request_dirs, chunksize=64))
    requests = [row for row in rows if isinstance(row, CaptureRequest)]
    exclusions = Counter(
        row.reason for row in rows if isinstance(row, CaptureExclusion)
    )
    requests.sort(key=lambda row: (row.timestamp_us, row.prompt_index))
    return requests, {
        "request_directories_scanned": len(request_dirs),
        "requests_accepted": len(requests),
        "requests_excluded": int(sum(exclusions.values())),
        "exclusion_reasons": dict(sorted(exclusions.items())),
    }


def discover_requests(capture_root: Path, *, workers: int = 1) -> list[CaptureRequest]:
    requests, _ = _discover_requests_with_audit(capture_root, workers=workers)
    return requests


def select_time_interval(
    requests: Iterable[CaptureRequest],
    *,
    start_timestamp: str | None,
    end_timestamp: str | None,
) -> list[CaptureRequest]:
    start_us = _timestamp_us(start_timestamp) if start_timestamp else None
    end_us = _timestamp_us(end_timestamp) if end_timestamp else None
    if start_us is not None and end_us is not None and start_us >= end_us:
        raise ValueError("start timestamp must be earlier than end timestamp")
    return [
        request
        for request in requests
        if (start_us is None or request.timestamp_us >= start_us)
        and (end_us is None or request.timestamp_us < end_us)
    ]


def saturated_schedule(
    requests: Sequence[CaptureRequest], *, concurrency: int, max_steps: int
) -> list[Placement]:
    if concurrency <= 0 or max_steps <= 0:
        raise ValueError("concurrency and max_steps must both be positive")
    if len(requests) < concurrency:
        raise ValueError(f"cannot fill {concurrency} initial slots from {len(requests)} requests")

    free_slots = [(0, slot) for slot in range(concurrency)]
    heapq.heapify(free_slots)
    placements: list[Placement] = []
    for request in requests:
        free_step, slot = heapq.heappop(free_slots)
        if free_step >= max_steps:
            heapq.heappush(free_slots, (free_step, slot))
            break
        placement = Placement(request=request, slot=slot, admission_step=free_step)
        placements.append(placement)
        heapq.heappush(free_slots, (placement.completion_step, slot))

    earliest_uncovered = min(step for step, _ in free_slots)
    if earliest_uncovered < max_steps:
        raise ValueError(
            f"cannot keep {concurrency} slots saturated through step {max_steps}; "
            f"first uncovered step is {earliest_uncovered}"
        )
    return placements


def materialize_route_steps(
    placements: Sequence[Placement], *, concurrency: int, max_steps: int
) -> np.ndarray:
    if not placements:
        raise ValueError("no placements to materialize")
    layers = placements[0].request.route_layers
    topk = placements[0].request.route_topk
    steps = np.empty((max_steps, concurrency, layers, topk), dtype=np.int16)
    filled = np.zeros((max_steps, concurrency), dtype=np.bool_)

    for placement in placements:
        request = placement.request
        if (request.route_layers, request.route_topk) != (layers, topk):
            raise ValueError(
                f"route shape mismatch for prompt {request.prompt_index}: "
                f"{request.route_layers}x{request.route_topk} vs {layers}x{topk}"
            )
        used = min(request.effective_decode_tokens, max_steps - placement.admission_step)
        if used <= 0:
            continue
        route = np.load(request.request_dir / "routed_experts.npy", mmap_mode="r")
        begin = request.prompt_token_count - 1
        decode = np.asarray(route[begin : begin + used], dtype=np.int16)
        expected = (used, layers, topk)
        if decode.shape != expected:
            raise ValueError(
                f"decode route mismatch for prompt {request.prompt_index}: "
                f"{decode.shape} vs {expected}"
            )
        start = placement.admission_step
        stop = start + used
        steps[start:stop, placement.slot] = decode
        filled[start:stop, placement.slot] = True

    if not bool(filled.all()):
        first = np.argwhere(~filled)[0].tolist()
        raise ValueError(f"route materialization left an unfilled step/slot at {first}")
    return steps


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_workload_bundle(
    *,
    capture_root: Path,
    output_dir: Path,
    concurrency: int,
    max_steps: int,
    start_timestamp: str | None = None,
    end_timestamp: str | None = None,
    workers: int = 1,
    tokenizer_path: Path | None = None,
) -> dict:
    tokenizer = None
    if tokenizer_path is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    discovered, discovery_audit = _discover_requests_with_audit(
        Path(capture_root), workers=workers
    )
    cohort = select_time_interval(
        discovered,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )
    placements = saturated_schedule(cohort, concurrency=concurrency, max_steps=max_steps)
    route_steps = materialize_route_steps(placements, concurrency=concurrency, max_steps=max_steps)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    route_path = output_dir / "route_steps.npy"
    np.save(route_path, route_steps)

    schedule_rows = []
    replay_rows = []
    for placement in placements:
        request = placement.request
        used = min(request.effective_decode_tokens, max_steps - placement.admission_step)
        manifest = json.loads((request.request_dir / "run_manifest.json").read_text())
        generation = json.loads((request.request_dir / "generation.json").read_text())
        token_ids = [int(token) for token in generation["generated_token_ids"]]
        if len(token_ids) < request.effective_decode_tokens:
            raise ValueError(
                f"prompt {request.prompt_index} has only {len(token_ids)} continuation "
                f"tokens for {request.effective_decode_tokens} decode rows"
            )
        common = {
            "prompt_index": request.prompt_index,
            "assistant_ts": request.assistant_ts,
            "slot": placement.slot,
            "admission_step": placement.admission_step,
            "completion_step": placement.completion_step,
            "effective_decode_tokens": request.effective_decode_tokens,
            "tokens_used_in_route_window": used,
        }
        schedule_rows.append(common)
        replay_row = {
            **common,
            "rendered_prompt": manifest["rendered_prompt"],
            "fixed_continuation_token_ids": token_ids[: request.effective_decode_tokens],
            "prompt_token_count": request.prompt_token_count,
        }
        if tokenizer is not None:
            prompt_token_ids = tokenizer.encode(
                manifest["rendered_prompt"], add_special_tokens=False
            )
            if len(prompt_token_ids) != request.prompt_token_count:
                raise ValueError(
                    f"prompt {request.prompt_index} retokenized to "
                    f"{len(prompt_token_ids)} tokens, capture recorded "
                    f"{request.prompt_token_count}"
                )
            replay_row["prompt_token_ids"] = [int(token) for token in prompt_token_ids]
        replay_rows.append(replay_row)

    schedule_path = output_dir / "schedule.jsonl"
    replay_path = output_dir / "replay_requests.jsonl"
    _write_jsonl(schedule_path, schedule_rows)
    _write_jsonl(replay_path, replay_rows)

    manifest = {
        "schema_version": 1,
        "source_capture": str(Path(capture_root).resolve()),
        "source_discovery": discovery_audit,
        "source_timestamp_field": "wildchat_meta.assistant_ts",
        "source_timestamp_timezone_assumption": "UTC",
        "timestamp_semantics": "response_completion_time_proxy",
        "timestamp_resolution": "seconds",
        "request_order": "assistant_completion_ts_then_prompt_index",
        "same_second_tie_break": "prompt_index_not_original_order",
        "pacing": "saturated_closed_loop_order_only",
        "wallclock_gaps_replayed": False,
        "route_alignment": "output_token_aligned_includes_prefill_first",
        "tokenizer": str(Path(tokenizer_path).resolve()) if tokenizer_path else None,
        "prompt_token_ids_included": tokenizer is not None,
        "start_timestamp_inclusive": start_timestamp,
        "end_timestamp_exclusive": end_timestamp,
        "candidate_requests_in_interval": len(cohort),
        "requests_admitted": len(placements),
        "selected_prompt_indices": [row.request.prompt_index for row in placements],
        "selected_timestamp_range": [
            placements[0].request.assistant_ts,
            placements[-1].request.assistant_ts,
        ],
        "concurrency": concurrency,
        "max_steps": max_steps,
        "route_steps_shape": list(route_steps.shape),
        "route_steps_dtype": str(route_steps.dtype),
        "files": {
            "route_steps.npy": _sha256(route_path),
            "schedule.jsonl": _sha256(schedule_path),
            "replay_requests.jsonl": _sha256(replay_path),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--start-timestamp")
    parser.add_argument("--end-timestamp")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="optional tokenizer used to persist and validate exact prompt token IDs",
    )
    args = parser.parse_args(argv)
    manifest = build_workload_bundle(
        capture_root=args.capture_root,
        output_dir=args.output_dir,
        concurrency=args.concurrency,
        max_steps=args.max_steps,
        start_timestamp=args.start_timestamp,
        end_timestamp=args.end_timestamp,
        workers=args.workers,
        tokenizer_path=args.tokenizer,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))




def build_decode_window_plan(
    rows: Sequence[dict],
    *,
    window_start: int,
    window_end: int,
    concurrency: int,
    max_model_len: int,
) -> dict:
    if not 0 <= window_start < window_end:
        raise ValueError("decode window must satisfy 0 <= start < end")
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")

    initial: list[dict] = []
    refills: list[dict] = []
    for source in rows:
        admission = int(source["admission_step"])
        completion = int(source["completion_step"])
        overlap_start = max(window_start, admission)
        overlap_end = min(window_end, completion)
        if overlap_start >= overlap_end:
            continue

        continuation = [int(token) for token in source["fixed_continuation_token_ids"]]
        local_offset = overlap_start - admission
        output_count = overlap_end - overlap_start
        if local_offset + output_count > len(continuation):
            raise ValueError(
                f"prompt {source['prompt_index']} continuation is shorter than its "
                "scheduled decode overlap"
            )
        prompt_token_ids = [int(token) for token in source["prompt_token_ids"]]
        if len(prompt_token_ids) != int(source["prompt_token_count"]):
            raise ValueError(f"prompt {source['prompt_index']} token count does not match capture")
        restored_prompt = prompt_token_ids + continuation[:local_offset]
        forced = continuation[local_offset : local_offset + output_count]
        if len(restored_prompt) + len(forced) > max_model_len:
            raise ValueError(
                f"prompt {source['prompt_index']} restored context and output "
                f"exceeds max_model_len={max_model_len}"
            )
        planned = {
            "prompt_index": int(source["prompt_index"]),
            "slot": int(source["slot"]),
            "source_admission_step": admission,
            "relative_admission_step": overlap_start - window_start,
            "local_decode_offset": local_offset,
            "prompt_token_ids": restored_prompt,
            "forced_token_ids": forced,
            "output_tokens": output_count,
        }
        if admission <= window_start < completion:
            initial.append(planned)
        else:
            refills.append(planned)

    initial.sort(key=lambda row: row["slot"])
    refills.sort(key=lambda row: (row["relative_admission_step"], row["slot"]))
    if len(initial) != concurrency:
        raise ValueError(
            f"expected {concurrency} active requests at step {window_start}, found {len(initial)}"
        )
    planned_rows = initial + refills
    actual_tokens = sum(row["output_tokens"] for row in planned_rows)
    expected_tokens = concurrency * (window_end - window_start)
    if actual_tokens != expected_tokens:
        raise ValueError(f"expected {expected_tokens} output tokens, planned {actual_tokens}")
    return {
        "schema_version": 1,
        "window_start": window_start,
        "window_end": window_end,
        "concurrency": concurrency,
        "initial_active_requests": len(initial),
        "refill_requests": len(refills),
        "total_output_tokens": actual_tokens,
        "requests": planned_rows,
    }


def reassemble_routed_expert_arrays(
    routed_arrays: Sequence[object],
    planned: Sequence[dict],
    expected_steps: object,
    *,
    window_start: int,
    window_end: int,
) -> object:
    """Reassemble per-request router outputs into ``[step,slot,layer,topk]``.

    ``expected_steps`` uses the capture layout ``[step, slot, layer, topk]``.
    Each routed array must use vLLM's completion layout
    ``[request_output_token, layer, topk]``.
    """
    import numpy as np

    if len(routed_arrays) != len(planned):
        raise ValueError("routed output count does not match the replay plan")
    expected = np.asarray(expected_steps)
    if expected.ndim != 4:
        raise ValueError("expected route trace must have shape [step, slot, layer, topk]")
    if not 0 <= window_start < window_end <= expected.shape[0]:
        raise ValueError("route audit window is outside the expected trace")

    expected_window = np.asarray(expected[window_start:window_end], dtype=np.int64)
    actual = np.full(expected_window.shape, -1, dtype=np.int64)
    covered = np.zeros(expected_window.shape[:2], dtype=bool)
    for routed, row in zip(routed_arrays, planned, strict=True):
        if routed is None:
            raise ValueError("vLLM did not return routed experts")
        array = np.asarray(routed, dtype=np.int64)
        relative_start = int(row["relative_admission_step"])
        relative_stop = relative_start + int(row["output_tokens"])
        slot = int(row["slot"])
        decode_shape = (
            relative_stop - relative_start,
            expected_window.shape[2],
            expected_window.shape[3],
        )
        if array.shape == decode_shape:
            decode_routes = array
        else:
            full_shape = (
                len(row["prompt_token_ids"]) + decode_shape[0] - 1,
                decode_shape[1],
                decode_shape[2],
            )
            if array.shape != full_shape:
                raise ValueError(
                    f"routed expert shape {array.shape} matches neither decode-only "
                    f"{decode_shape} nor full-forward {full_shape} for prompt "
                    f"{row['prompt_index']}"
                )
            # A causal model does not run a forward pass for the final sampled
            # token.  The final ``output_tokens`` route rows therefore start at
            # the last restored prompt token and align exactly with the capture's
            # output-token convention.
            decode_routes = array[-decode_shape[0] :]
        if decode_routes.shape != decode_shape:
            raise ValueError(
                f"decoded route shape {decode_routes.shape} does not match {decode_shape}"
            )
        if relative_stop > expected_window.shape[0] or slot >= expected_window.shape[1]:
            raise ValueError("planned routed output lies outside the expected trace window")
        if covered[relative_start:relative_stop, slot].any():
            raise ValueError("replay plan assigns overlapping route rows to one slot")
        actual[relative_start:relative_stop, slot] = decode_routes
        covered[relative_start:relative_stop, slot] = True

    if not covered.all():
        missing = int(covered.size - covered.sum())
        raise ValueError(f"route audit plan leaves {missing} step-slot rows uncovered")
    return actual


def audit_routed_expert_arrays(
    routed_arrays: Sequence[object],
    planned: Sequence[dict],
    expected_steps: object,
    *,
    window_start: int,
    window_end: int,
) -> dict:
    """Compare reassembled vLLM router outputs with a c-batch trace."""
    import numpy as np

    expected = np.asarray(expected_steps)
    expected_window = np.asarray(expected[window_start:window_end], dtype=np.int64)
    actual = reassemble_routed_expert_arrays(
        routed_arrays,
        planned,
        expected,
        window_start=window_start,
        window_end=window_end,
    )
    mismatch_mask = actual != expected_window
    mismatch_count = int(mismatch_mask.sum())
    set_mismatch_mask = np.any(
        np.sort(actual, axis=-1) != np.sort(expected_window, axis=-1), axis=-1
    )
    first_mismatches = []
    for step, slot, layer, topk in np.argwhere(mismatch_mask)[:16]:
        first_mismatches.append(
            {
                "step": int(step + window_start),
                "slot": int(slot),
                "layer": int(layer),
                "topk": int(topk),
                "actual": int(actual[step, slot, layer, topk]),
                "expected": int(expected_window[step, slot, layer, topk]),
            }
        )
    return {
        "shape": list(actual.shape),
        "actual_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
        "expected_sha256": hashlib.sha256(expected_window.tobytes()).hexdigest(),
        "mismatch_count": mismatch_count,
        "mismatch_fraction": mismatch_count / actual.size,
        "mismatch_count_by_layer": mismatch_mask.sum(axis=(0, 1, 3)).astype(int).tolist(),
        "topk_set_mismatch_rows": int(set_mismatch_mask.sum()),
        "topk_set_mismatch_fraction": float(set_mismatch_mask.mean()),
        "first_mismatches": first_mismatches,
        "matches": mismatch_count == 0,
    }



def validate_slot_chains(planned: Sequence[dict], concurrency: int) -> dict[int, list[int]]:
    """Return row indices per slot after proving a gap-free refill chain."""
    by_slot: dict[int, list[int]] = {slot: [] for slot in range(concurrency)}
    for index, row in enumerate(planned):
        slot = int(row["slot"])
        if slot not in by_slot:
            raise ValueError(f"planned row uses slot {slot} outside [0,{concurrency})")
        by_slot[slot].append(index)
    for slot, indices in by_slot.items():
        indices.sort(key=lambda index: int(planned[index]["relative_admission_step"]))
        if not indices or int(planned[indices[0]]["relative_admission_step"]) != 0:
            raise ValueError(f"slot {slot} does not have an initial request at step 0")
        expected_admission = 0
        for index in indices:
            row = planned[index]
            admission = int(row["relative_admission_step"])
            if admission != expected_admission:
                raise ValueError(
                    f"slot {slot} has a refill gap/overlap at {admission}, "
                    f"expected {expected_admission}"
                )
            expected_admission += int(row["output_tokens"])
    return by_slot


def run_dynamic_cbatch(
    llm: Any,
    prompts: Sequence[dict],
    sampling_params: Sequence[Any],
    planned: Sequence[dict],
    *,
    concurrency: int,
    request_id_prefix: str,
    strict_step_check: bool = False,
    strict_schedule_check: bool = False,
    step_audit: list[dict] | None = None,
) -> list[Any]:
    """Run one saturated c-batch, adding a refill only after its predecessor finishes.

    This deliberately uses vLLM's synchronous step API.  ``LLM.generate``
    cannot express delayed admission because it adds every request before the
    first engine step.
    """
    if not (len(prompts) == len(sampling_params) == len(planned)):
        raise ValueError("prompts, sampling params, and plan rows must have equal lengths")
    if llm.llm_engine.has_unfinished_requests():
        raise RuntimeError("dynamic c-batch requires a quiescent engine")

    by_slot = validate_slot_chains(planned, concurrency)
    next_position = {slot: 0 for slot in by_slot}
    request_to_index: dict[str, int] = {}
    active_slot: dict[int, str] = {}
    completed: dict[int, Any] = {}
    emitted_tokens: dict[str, int] = {}
    horizon = max(
        int(row["relative_admission_step"]) + int(row["output_tokens"])
        for row in planned
    )
    expected_finishes = {
        step: {
            index
            for index, row in enumerate(planned)
            if int(row["relative_admission_step"]) + int(row["output_tokens"]) == step
        }
        for step in range(1, horizon + 1)
    }
    expected_refills = {
        step: {
            index
            for index, row in enumerate(planned)
            if int(row["relative_admission_step"]) == step
        }
        for step in range(1, horizon + 1)
    }
    verify_schedule = strict_step_check or strict_schedule_check

    def add_index(index: int) -> None:
        row = planned[index]
        slot = int(row["slot"])
        if slot in active_slot:
            raise RuntimeError(f"slot {slot} already has an active request")
        request_id = f"{request_id_prefix}:{index}"
        if request_id in request_to_index:
            raise RuntimeError(f"vLLM reused request ID {request_id}")
        llm.llm_engine.add_request(
            request_id,
            prompts[index],
            sampling_params[index],
        )
        request_to_index[request_id] = index
        active_slot[slot] = request_id
        emitted_tokens[request_id] = 0

    for slot in range(concurrency):
        index = by_slot[slot][0]
        add_index(index)
        next_position[slot] = 1

    logical_step = 0
    while llm.llm_engine.has_unfinished_requests():
        logical_step += 1
        active_before = set(active_slot.values())
        finished_this_step = []
        finished_indices = set()
        emitted_this_step = set()
        step_start = time.perf_counter()
        step_outputs = llm.llm_engine.step()
        engine_step_seconds = time.perf_counter() - step_start
        for output in step_outputs:
            request_id = str(output.request_id)
            if request_id not in request_to_index:
                raise RuntimeError(f"vLLM returned unknown request ID {request_id}")
            if request_id in emitted_this_step:
                raise RuntimeError(f"vLLM emitted request {request_id} twice in one step")
            emitted_this_step.add(request_id)
            if strict_step_check:
                token_count = len(output.outputs[0].token_ids)
                expected_count = emitted_tokens[request_id] + 1
                if token_count != expected_count:
                    raise RuntimeError(
                        f"request {request_id} has {token_count} cumulative tokens at "
                        f"step {logical_step}, expected {expected_count}"
                    )
                emitted_tokens[request_id] = token_count
            if not output.finished:
                continue
            index = request_to_index.pop(request_id)
            if index in completed:
                raise RuntimeError(f"vLLM completed plan row {index} more than once")
            row = planned[index]
            slot = int(row["slot"])
            if active_slot.pop(slot, None) != request_id:
                raise RuntimeError(f"completion for {request_id} does not own slot {slot}")
            completed[index] = output
            finished_this_step.append(slot)
            finished_indices.add(index)

        if strict_step_check and emitted_this_step != active_before:
            missing = sorted(active_before - emitted_this_step)
            extra = sorted(emitted_this_step - active_before)
            raise RuntimeError(
                f"dynamic step {logical_step} did not emit one token per active request: "
                f"missing={missing[:8]}, extra={extra[:8]}"
            )

        if verify_schedule and finished_indices != expected_finishes.get(logical_step, set()):
            raise RuntimeError(
                f"dynamic step {logical_step} finish set {sorted(finished_indices)} != "
                f"planned {sorted(expected_finishes.get(logical_step, set()))}"
            )

        # Adding all same-step refills in slot order makes tie handling stable.
        refilled_indices = set()
        for slot in sorted(finished_this_step):
            position = next_position[slot]
            if position >= len(by_slot[slot]):
                continue
            index = by_slot[slot][position]
            add_index(index)
            next_position[slot] = position + 1
            refilled_indices.add(index)
        if verify_schedule and refilled_indices != expected_refills.get(logical_step, set()):
            raise RuntimeError(
                f"dynamic step {logical_step} refill set {sorted(refilled_indices)} != "
                f"planned {sorted(expected_refills.get(logical_step, set()))}"
            )
        if verify_schedule:
            expected_active = 0 if logical_step == horizon else concurrency
            if len(active_slot) != expected_active:
                raise RuntimeError(
                    f"dynamic step {logical_step} has {len(active_slot)} active requests, "
                    f"expected {expected_active}"
                )
        if step_audit is not None:
            audit_row = {
                "logical_step": logical_step,
                "active_before": len(active_before),
                "returned_outputs": len(emitted_this_step),
                "engine_step_seconds": engine_step_seconds,
                "finished_plan_indices": sorted(finished_indices),
                "refilled_plan_indices": sorted(refilled_indices),
                "active_after_refill": len(active_slot),
            }
            if strict_step_check:
                audit_row["emitted"] = len(emitted_this_step)
            step_audit.append(audit_row)

    if active_slot or request_to_index:
        raise RuntimeError("vLLM stopped with active dynamic c-batch requests")
    if len(completed) != len(planned):
        raise RuntimeError(f"completed {len(completed)} requests, expected {len(planned)}")
    if verify_schedule and logical_step != horizon:
        raise RuntimeError(f"dynamic replay took {logical_step} steps, expected {horizon}")
    return [completed[index] for index in range(len(planned))]


def summarize_schedule_audit(step_audit: Sequence[dict]) -> dict:
    """Return a timing summary and a stable hash of logical schedule events."""
    if not step_audit:
        raise ValueError("step audit is empty")
    event_rows = [
        {
            "logical_step": int(row["logical_step"]),
            "active_before": int(row["active_before"]),
            "finished_plan_indices": [int(index) for index in row["finished_plan_indices"]],
            "refilled_plan_indices": [int(index) for index in row["refilled_plan_indices"]],
            "active_after_refill": int(row["active_after_refill"]),
        }
        for row in step_audit
    ]
    encoded = json.dumps(event_rows, separators=(",", ":"), sort_keys=True).encode()
    durations = [float(row["engine_step_seconds"]) for row in step_audit]
    ordered = sorted(durations)

    def percentile(fraction: float) -> float:
        index = round((len(ordered) - 1) * fraction)
        return ordered[index]

    return {
        "passed": True,
        "logical_steps": len(step_audit),
        "total_finished_requests": sum(len(row["finished_plan_indices"]) for row in step_audit),
        "total_refilled_requests": sum(len(row["refilled_plan_indices"]) for row in step_audit),
        "event_sha256": hashlib.sha256(encoded).hexdigest(),
        "engine_step_seconds": {
            "total": sum(durations),
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "maximum": max(durations),
        },
    }


if __name__ == "__main__":
    main()
