"""Run a controlled end-to-end vLLM static-mapping smoke experiment.

One engine installs each map through vLLM's native EPLB weight-rearrangement
path, warms it up, and decodes the same chronological request set.  Mapping
installation time is reported separately from steady-state generation time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

from vllm import SamplingParams

from moeving.vllm_ext.engine import build_engine, require_vllm_version
from moeving.vllm_ext.mapping_controller import (
    fingerprint_static_expert_weights,
    profile_static_map_install,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_arm(value: str) -> tuple[str, Path]:
    try:
        name, path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("arm must be NAME=/path/to/map.npy") from error
    if not name or not path:
        raise argparse.ArgumentTypeError("arm must be NAME=/path/to/map.npy")
    return name, Path(path)


def _load_requests(path: Path, *, count: int, max_model_len: int, output_tokens: int) -> list[dict]:
    selected = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["prompt_token_count"]) + output_tokens > max_model_len:
                continue
            if len(row["fixed_continuation_token_ids"]) < output_tokens:
                continue
            selected.append(row)
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError(
            f"only {len(selected)} requests fit max_model_len={max_model_len} "
            f"and output_tokens={output_tokens}; need {count}"
        )
    return selected


def _sampling_params(requests: list[dict], *, output_tokens: int, forced: bool):
    if not forced:
        return SamplingParams(
            temperature=0,
            max_tokens=output_tokens,
            ignore_eos=True,
            detokenize=False,
        )
    return [
        SamplingParams(
            temperature=0,
            max_tokens=output_tokens,
            ignore_eos=True,
            detokenize=False,
            extra_args={"forced_token_ids": row["fixed_continuation_token_ids"][:output_tokens]},
        )
        for row in requests
    ]


def _output_token_ids(outputs) -> list[list[int]]:
    return [[int(token) for token in output.outputs[0].token_ids] for output in outputs]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--arm", action="append", type=_parse_arm, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--forced", action="store_true")
    args = parser.parse_args(argv)
    require_vllm_version()

    requests = _load_requests(
        args.workload,
        count=args.num_requests,
        max_model_len=args.max_model_len,
        output_tokens=args.output_tokens,
    )
    prompts = [row["rendered_prompt"] for row in requests]
    model_config_path = args.model / "config.json"
    model_config = json.loads(model_config_path.read_text())
    intermediate_size = model_config.get(
        "moe_intermediate_size", model_config.get("intermediate_size")
    )
    if intermediate_size is None:
        raise ValueError("model config has no MoE intermediate size")
    model_identity = {
        "model_path": str(args.model.resolve()),
        "config_sha256": _sha256(model_config_path),
        "num_layers": int(model_config["num_hidden_layers"]),
        "num_logical_experts": int(model_config["num_experts"]),
        "hidden_size": int(model_config["hidden_size"]),
        "intermediate_size": int(intermediate_size),
        "runtime_dtype": "bfloat16",
        "dtype_bytes": 2,
    }
    vocab_size = int(model_config["vocab_size"])
    largest_forced_token = max(
        max(row["fixed_continuation_token_ids"][: args.output_tokens]) for row in requests
    )
    if largest_forced_token >= vocab_size:
        raise ValueError(f"forced token {largest_forced_token} exceeds vocab size {vocab_size}")
    sampling = _sampling_params(requests, output_tokens=args.output_tokens, forced=args.forced)

    started = time.perf_counter()
    llm = build_engine(
        args.model,
        world_size=args.world_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        forced_logits=bool(args.forced),
        max_num_seqs=args.num_requests,
        max_num_batched_tokens=max(args.max_model_len, args.num_requests * 64),
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_custom_all_reduce=False,
    )
    engine_load_seconds = time.perf_counter() - started

    result = {
        "schema_version": 1,
        "model": str(args.model.resolve()),
        "workload": str(args.workload.resolve()),
        "world_size": args.world_size,
        "num_requests": args.num_requests,
        "output_tokens_per_request": args.output_tokens,
        "forced_continuation": bool(args.forced),
        "engine_load_seconds": engine_load_seconds,
        "prompt_indices": [row["prompt_index"] for row in requests],
        "arms": [],
    }

    baseline_weight_fingerprint = None
    baseline_natural_token_hash = None

    for arm_name, map_path in args.arm:
        map_sha256 = _sha256(map_path)
        install_profile = profile_static_map_install(
            llm,
            map_path,
            freeze=True,
            expected_world_size=args.world_size,
        )
        install_profile["model_identity"] = model_identity
        install_reports = install_profile["commit_reports"]
        install_seconds = install_profile["controller_seconds"]["total"]
        array_hashes = {report["array_sha256"] for report in install_reports}
        if len(array_hashes) != 1:
            raise RuntimeError(f"workers committed different map hashes: {array_hashes}")

        weight_fingerprint = fingerprint_static_expert_weights(
            llm,
            expected_world_size=args.world_size,
            expected_layers=int(model_config["num_hidden_layers"]),
            expected_experts=int(model_config["num_experts"]),
        )
        if baseline_weight_fingerprint is None:
            baseline_weight_fingerprint = weight_fingerprint["logical_weight_sample_sha256"]
        elif weight_fingerprint["logical_weight_sample_sha256"] != baseline_weight_fingerprint:
            raise RuntimeError(f"logical expert weight fingerprint changed in {arm_name}")

        natural_sampling = SamplingParams(
            temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
        )
        natural_outputs = llm.generate(
            prompts[: min(2, len(prompts))], natural_sampling, use_tqdm=False
        )
        natural_token_hash = hashlib.sha256(
            json.dumps(_output_token_ids(natural_outputs), separators=(",", ":")).encode()
        ).hexdigest()
        if baseline_natural_token_hash is None:
            baseline_natural_token_hash = natural_token_hash
        elif natural_token_hash != baseline_natural_token_hash:
            raise RuntimeError(f"natural greedy canary diverged in arm {arm_name}")

        if args.forced:
            warm_count = min(2, len(prompts))
            forced_warmup = _sampling_params(requests[:warm_count], output_tokens=2, forced=True)
            llm.generate(prompts[:warm_count], forced_warmup, use_tqdm=False)

        measured_start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        measured_seconds = time.perf_counter() - measured_start
        token_ids = _output_token_ids(outputs)
        if args.forced:
            expected = [
                row["fixed_continuation_token_ids"][: args.output_tokens] for row in requests
            ]
            if token_ids != expected:
                raise RuntimeError(f"forced continuation mismatch in arm {arm_name}")
        result["arms"].append(
            {
                "name": arm_name,
                "map_path": str(map_path.resolve()),
                "map_file_sha256": map_sha256,
                "map_array_sha256": next(iter(array_hashes)),
                "logical_weight_sample_sha256": weight_fingerprint["logical_weight_sample_sha256"],
                "natural_canary_token_sha256": natural_token_hash,
                "install_seconds": install_seconds,
                "install_profile": install_profile,
                "measured_seconds": measured_seconds,
                "output_tokens_per_second": (
                    args.num_requests * args.output_tokens / measured_seconds
                ),
                "output_token_ids_sha256": hashlib.sha256(
                    json.dumps(token_ids, separators=(",", ":")).encode()
                ).hexdigest(),
                "per_rank_install": install_reports,
            }
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(
            f"[{arm_name}] install={install_seconds:.3f}s "
            f"generation={measured_seconds:.3f}s "
            f"tok/s={result['arms'][-1]['output_tokens_per_second']:.2f}",
            flush=True,
        )

    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
