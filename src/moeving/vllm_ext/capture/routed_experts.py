#!/usr/bin/env python3
# Routed-expert capture through the stock vLLM offline API.

# python3 /path/to/capture_qwen3_moe_routed_experts_vllm.py \
#     --model-dir /path/to/Qwen3-30B-A3B-Instruct-2507 \
#     --prompts-file /path/to/multi_turn_prompts.jsonl \
#     --no-apply-chat-template \
#     --max-new-tokens 128

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def add_bool_argument(
    parser: argparse.ArgumentParser,
    name: str,
    default: bool,
    help_text: str,
) -> None:
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help_text)
    group.add_argument(
        f"--no-{name}",
        dest=dest,
        action="store_false",
        help=f"disable: {help_text}",
    )
    parser.set_defaults(**{dest: default})


def build_prompt(
    tokenizer,
    prompt: str,
    system_prompt: str | None,
    enable_thinking: bool,
    apply_chat_template: bool,
) -> str:
    if not apply_chat_template:
        return prompt

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    apply_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    try:
        return tokenizer.apply_chat_template(messages, **apply_kwargs)
    except TypeError:
        apply_kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **apply_kwargs)


def token_text(tokenizer, token_id: int) -> str:
    pieces = tokenizer.convert_ids_to_tokens([int(token_id)])
    if isinstance(pieces, list) and pieces:
        return pieces[0]
    return tokenizer.decode(
        [int(token_id)],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def resolve_processed_token_ids(
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    routed_token_count: int,
) -> tuple[str, list[int]]:
    candidates = [
        (
            "prompt_plus_generated_minus_last",
            prompt_token_ids + generated_token_ids[:-1],
        ),
        ("prompt_only", prompt_token_ids),
        ("prompt_plus_generated", prompt_token_ids + generated_token_ids),
    ]

    for mode, token_ids in candidates:
        if len(token_ids) == routed_token_count:
            return mode, token_ids

    if routed_token_count <= len(prompt_token_ids):
        return "prompt_prefix_fallback", prompt_token_ids[:routed_token_count]

    raise RuntimeError(
        "cannot align the routed_experts returned by vLLM with the token sequence."
        f"prompt_token_count={len(prompt_token_ids)}, "
        f"generated_token_count={len(generated_token_ids)}, "
        f"routed_token_count={routed_token_count}."
    )


def build_token_rows(
    tokenizer,
    processed_token_ids: list[int],
    prompt_token_count: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for token_position, token_id in enumerate(processed_token_ids):
        is_prefill = token_position < prompt_token_count
        rows.append(
            {
                "phase": "prefill" if is_prefill else "decode",
                "step_id": "" if is_prefill else token_position - prompt_token_count,
                "token_position": token_position,
                "token_id": int(token_id),
                "token_text": token_text(tokenizer, int(token_id)),
            }
        )
    return rows


def write_token_trace_csv(
    output_path: Path,
    token_rows: list[dict[str, Any]],
) -> int:
    fieldnames = [
        "phase",
        "step_id",
        "token_position",
        "token_id",
        "token_text",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(token_rows)
    return len(token_rows)


def write_token_expert_map_csv(
    output_path: Path,
    token_rows: list[dict[str, Any]],
    routed_experts: np.ndarray,
) -> int:
    fieldnames = [
        "phase",
        "step_id",
        "token_position",
        "token_id",
        "token_text",
        "layer_id",
        "topk_rank",
        "expert_id",
        "active",
    ]
    row_count = 0
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for token_row in token_rows:
            token_position = int(token_row["token_position"])
            for layer_id in range(routed_experts.shape[1]):
                for topk_rank in range(routed_experts.shape[2]):
                    writer.writerow(
                        {
                            "phase": token_row["phase"],
                            "step_id": token_row["step_id"],
                            "token_position": token_position,
                            "token_id": token_row["token_id"],
                            "token_text": token_row["token_text"],
                            "layer_id": layer_id,
                            "topk_rank": topk_rank + 1,
                            "expert_id": int(routed_experts[token_position, layer_id, topk_rank]),
                            "active": 1,
                        }
                    )
                    row_count += 1
    return row_count


def build_dense_activation_mask(
    routed_experts: np.ndarray,
    num_experts: int,
) -> np.ndarray:
    num_tokens, num_layers, topk = routed_experts.shape
    mask = np.zeros((num_tokens, num_layers, num_experts), dtype=np.uint8)
    token_indices = np.arange(num_tokens)[:, None]
    layer_indices = np.arange(num_layers)[None, :]
    for topk_idx in range(topk):
        mask[token_indices, layer_indices, routed_experts[:, :, topk_idx]] = 1
    return mask


def write_expert_hit_counts_csv(
    output_path: Path,
    expert_activation_mask: np.ndarray,
) -> int:
    fieldnames = [
        "layer_id",
        "expert_id",
        "hit_count",
        "hit_ratio",
    ]
    num_tokens = expert_activation_mask.shape[0]
    counts = expert_activation_mask.sum(axis=0)
    row_count = 0
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for layer_id in range(counts.shape[0]):
            for expert_id in range(counts.shape[1]):
                hit_count = int(counts[layer_id, expert_id])
                writer.writerow(
                    {
                        "layer_id": layer_id,
                        "expert_id": expert_id,
                        "hit_count": hit_count,
                        "hit_ratio": 0.0 if num_tokens == 0 else hit_count / num_tokens,
                    }
                )
                row_count += 1
    return row_count


def load_prompts_from_file(path: Path) -> list[str]:
    if not path.exists():
        raise RuntimeError(f"prompts file does not exist: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            if not all(isinstance(item, str) for item in payload):
                raise RuntimeError("--prompts-file as .json must be an array of strings.")
            prompts = [item for item in payload if item]
            if not prompts:
                raise RuntimeError("--prompts-file JSON contains no valid prompt.")
            return prompts
        if isinstance(payload, dict):
            prompts_payload = payload.get("prompts")
            if isinstance(prompts_payload, list) and all(isinstance(item, str) for item in prompts_payload):
                prompts = [item for item in prompts_payload if item]
                if not prompts:
                    raise RuntimeError("--prompts-file JSON has an empty prompts field.")
                return prompts
        raise RuntimeError("--prompts-file as .json must be [\"...\"] or {\"prompts\": [...]}.")

    if suffix == ".jsonl":
        prompts: list[str] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"--prompts-file JSONL line {line_no} is not valid JSON: {exc}"
                ) from exc

            if isinstance(payload, str):
                prompt = payload
            elif isinstance(payload, dict) and isinstance(payload.get("prompt"), str):
                prompt = payload["prompt"]
            else:
                raise RuntimeError(
                    f"--prompts-file JSONL line {line_no} must be a string or an object with a prompt field."
                )

            if prompt:
                prompts.append(prompt)

        if not prompts:
            raise RuntimeError("--prompts-file JSONL contains no valid prompt.")
        return prompts

    prompts = [line.rstrip("\n\r") for line in text.splitlines() if line.strip()]
    if not prompts:
        raise RuntimeError("--prompts-file text file contains no valid prompt (one per non-empty line).")
    return prompts


def collect_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = []
    if args.prompt:
        prompts.append(args.prompt)
    if args.prompt_file:
        prompts.append(args.prompt_file.read_text(encoding="utf-8"))
    if args.prompts_file:
        prompts.extend(load_prompts_from_file(args.prompts_file))
    return [item for item in prompts if item]


def process_single_request_output(
    *,
    args: argparse.Namespace,
    tokenizer,
    model_config: dict[str, Any],
    prompt: str,
    rendered_prompt: str,
    request_output,
    prompt_run_dir: Path,
    prompt_index: int,
    prompt_count: int,
    effective_request_batch_size: int,
) -> dict[str, Any]:
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")

    if not request_output.outputs:
        print(f"warning: vLLM returned no output for prompt_index={prompt_index} (max_model_len exceeded?); prompt skipped.")
        return {
            "prompt_index": prompt_index,
            "prompt_run_dir": str(prompt_run_dir.resolve()),
            "processed_token_count": 0,
            "routed_experts_shape": [],
            "token_expert_rows": 0,
            "alignment_mode": "skipped",
            "manifest_path": "",
            "error": "empty_output"
        }

    completion = request_output.outputs[0]
    if completion.routed_experts is None:
        raise RuntimeError(
            "vLLM returned no routed_experts. "
            "Check that this vLLM version supports enable_return_routed_experts."
        )

    routed_experts = np.asarray(completion.routed_experts, dtype=np.int32)
    if routed_experts.ndim != 3:
        raise RuntimeError(
            f"expected routed_experts to be 3-D [token, layer, topk], got {routed_experts.shape}."
        )

    prompt_token_ids = request_output.prompt_token_ids
    if prompt_token_ids is None:
        prompt_token_ids = tokenizer(
            rendered_prompt,
            add_special_tokens=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()
    generated_token_ids = list(completion.token_ids)

    alignment_mode, processed_token_ids = resolve_processed_token_ids(
        prompt_token_ids=list(prompt_token_ids),
        generated_token_ids=generated_token_ids,
        routed_token_count=routed_experts.shape[0],
    )
    token_rows = build_token_rows(
        tokenizer=tokenizer,
        processed_token_ids=processed_token_ids,
        prompt_token_count=len(prompt_token_ids),
    )

    raw_routed_experts_path = prompt_run_dir / "routed_experts.npy"
    np.save(raw_routed_experts_path, routed_experts)

    token_trace_path = prompt_run_dir / "token_trace.csv"
    token_expert_map_path = prompt_run_dir / "token_expert_map.csv"
    expert_hit_counts_path = prompt_run_dir / "expert_hit_counts.csv"
    dense_mask_path = prompt_run_dir / "expert_activation_mask.safetensors"
    generation_path = prompt_run_dir / "generation.json"
    manifest_path = prompt_run_dir / "run_manifest.json"

    token_trace_rows = 0
    if args.save_token_trace:
        token_trace_rows = write_token_trace_csv(
            token_trace_path,
            token_rows=token_rows,
        )

    token_expert_rows = write_token_expert_map_csv(
        token_expert_map_path,
        token_rows=token_rows,
        routed_experts=routed_experts,
    )

    inferred_num_experts = 0 if routed_experts.size == 0 else int(routed_experts.max()) + 1
    num_experts = int(model_config.get("num_experts") or inferred_num_experts)
    expert_activation_mask = build_dense_activation_mask(
        routed_experts=routed_experts,
        num_experts=num_experts,
    )
    expert_hit_count_rows = write_expert_hit_counts_csv(
        expert_hit_counts_path,
        expert_activation_mask=expert_activation_mask,
    )

    if args.save_dense_mask:
        save_file(
            {"expert_activation_mask": torch.from_numpy(expert_activation_mask)},
            str(dense_mask_path),
        )

    generation_payload = {
        "generated_token_ids": generated_token_ids,
        "generated_text": completion.text,
        "finish_reason": completion.finish_reason,
        "stop_reason": completion.stop_reason,
    }
    write_json(generation_path, generation_payload)

    finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest = {
        "model_dir": str(args.model_dir.resolve()),
        "prompt_index": prompt_index,
        "prompt_count": prompt_count,
        "prompt": prompt,
        "rendered_prompt": rendered_prompt,
        "system_prompt": args.system_prompt,
        "apply_chat_template": args.apply_chat_template,
        "enable_thinking": args.enable_thinking,
        "prompt_token_count": len(prompt_token_ids),
        "generated_token_count": len(generated_token_ids),
        "processed_token_count": len(processed_token_ids),
        "alignment_mode": alignment_mode,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tokenizer_mode": args.tokenizer_mode,
        "enforce_eager": args.enforce_eager,
        "disable_custom_all_reduce": args.disable_custom_all_reduce,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "effective_request_batch_size": effective_request_batch_size,
        "save_token_trace": args.save_token_trace,
        "save_dense_mask": args.save_dense_mask,
        "routed_experts_shape": list(routed_experts.shape),
        "num_hidden_layers": model_config.get("num_hidden_layers"),
        "num_experts": num_experts,
        "num_experts_per_tok": model_config.get("num_experts_per_tok"),
        "raw_routed_experts_path": str(raw_routed_experts_path.relative_to(prompt_run_dir)),
        "token_trace_path": str(token_trace_path.relative_to(prompt_run_dir)) if args.save_token_trace else "",
        "token_expert_map_path": str(token_expert_map_path.relative_to(prompt_run_dir)),
        "expert_hit_counts_path": str(expert_hit_counts_path.relative_to(prompt_run_dir)),
        "dense_mask_path": str(dense_mask_path.relative_to(prompt_run_dir)) if args.save_dense_mask else "",
        "generation_path": str(generation_path.relative_to(prompt_run_dir)),
        "token_trace_rows": token_trace_rows,
        "token_expert_rows": token_expert_rows,
        "expert_hit_count_rows": expert_hit_count_rows,
        "vllm_version": __import__("vllm").__version__,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "started_at": started_at,
        "finished_at": finished_at,
        "model_config": model_config,
    }
    write_json(manifest_path, manifest)

    return {
        "prompt_index": prompt_index,
        "prompt_run_dir": str(prompt_run_dir.resolve()),
        "processed_token_count": len(processed_token_ids),
        "routed_experts_shape": list(routed_experts.shape),
        "token_expert_rows": token_expert_rows,
        "alignment_mode": alignment_mode,
        "manifest_path": str(manifest_path.resolve()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record, through vLLM, the experts every token hits in every MoE layer. "
            "By default one extra token is generated so the prompt tokens' routed experts are returned."
        )
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=(Path(os.environ["MOEVING_MODEL_DIR"]) if os.environ.get("MOEVING_MODEL_DIR") else None),
        required=not os.environ.get("MOEVING_MODEL_DIR"),
        help="model directory (or set MOEVING_MODEL_DIR)",
    )
    parser.add_argument("--output-root", type=Path, default=Path("./capture_runs"))
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument(
        "--prompts-file",
        type=Path,
        help="prompt file: .txt one prompt per non-empty line, .json [\"...\"] or {\"prompts\": [...]}, .jsonl string lines or {\"prompt\": \"...\"}.",
    )
    parser.add_argument("--system-prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help="optional explicit vLLM max_num_seqs; unset lets vLLM decide.",
    )
    parser.add_argument(
        "--request-batch-size",
        type=int,
        default=0,
        help="prompts per vLLM.generate call; <= 0 submits all at once.",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--tokenizer-mode", type=str, default="auto")
    add_bool_argument(parser, "apply-chat-template", True, "render prompts with the instruct chat template")
    add_bool_argument(parser, "enable-thinking", False, "pass enable_thinking=True to the chat template")
    add_bool_argument(parser, "enforce-eager", True, "force vLLM eager mode")
    add_bool_argument(
        parser,
        "disable-custom-all-reduce",
        False,
        "disable vLLM custom all-reduce",
    )
    add_bool_argument(parser, "save-token-trace", True, "save token_trace.csv")
    add_bool_argument(
        parser,
        "save-dense-mask",
        True,
        "save the dense expert_activation_mask.safetensors",
    )

    args = parser.parse_args()
    if not args.prompt and not args.prompt_file and not args.prompts_file:
        parser.error("at least one of --prompt / --prompt-file / --prompts-file is required.")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be > 0.")
    if args.max_num_seqs is not None and args.max_num_seqs <= 0:
        parser.error("--max-num-seqs must be > 0.")
    if args.request_batch_size < 0:
        parser.error("--request-batch-size must be >= 0.")
    if args.tensor_parallel_size <= 0:
        parser.error("--tensor-parallel-size must be > 0.")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1].")
    return args


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if not args.model_dir.exists():
        raise RuntimeError(f"model directory does not exist: {args.model_dir}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "no CUDA GPU is visible to this process; vLLM cannot load the model here."
        )

    prompts = collect_prompts(args)
    if not prompts:
        raise RuntimeError("no valid prompt parsed; check --prompt/--prompt-file/--prompts-file.")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_root / f"qwen3-moe-vllm-capture-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    run_started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    rendered_prompts = [
        build_prompt(
            tokenizer=tokenizer,
            prompt=prompt,
            system_prompt=args.system_prompt or None,
            enable_thinking=args.enable_thinking,
            apply_chat_template=args.apply_chat_template,
        )
        for prompt in prompts
    ]

    llm_kwargs = {
        "model": str(args.model_dir),
        "tokenizer": str(args.model_dir),
        "tokenizer_mode": args.tokenizer_mode,
        "trust_remote_code": True,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "enable_return_routed_experts": True,
        "disable_custom_all_reduce": args.disable_custom_all_reduce,
        "max_model_len": args.max_model_len,
    }
    if args.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs

    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(
        n=1,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
    )

    model_config = read_json(args.model_dir / "config.json")

    effective_request_batch_size = (
        len(rendered_prompts)
        if args.request_batch_size <= 0
        else args.request_batch_size
    )
    prompt_summaries: list[dict[str, Any]] = []

    for batch_start in range(0, len(rendered_prompts), effective_request_batch_size):
        batch_end = min(batch_start + effective_request_batch_size, len(rendered_prompts))
        batch_rendered_prompts = rendered_prompts[batch_start:batch_end]

        # 1. pre-filter the batch
        cleaned_prompts = []
        skipped_local_indices = set()

        for local_idx, prompt_text in enumerate(batch_rendered_prompts):
            # 2. token length
            # rendered_prompt already carries the chat-template special tokens, hence add_special_tokens=False
            prompt_token_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            prompt_len = len(prompt_token_ids)

            # 3. intercept over-long prompts (vLLM aborts the batch when prompt_len >= max_model_len)
            # to guarantee max_new_tokens without truncation use prompt_len + args.max_new_tokens > args.max_model_len instead
            if prompt_len >= args.max_model_len:
                print(f"pre-filter: prompt_index={batch_start + local_idx} length ({prompt_len}) reaches max_model_len ({args.max_model_len}); replaced by a placeholder and skipped.")
                skipped_local_indices.add(local_idx)
                cleaned_prompts.append("Skip")  # a tiny placeholder vLLM finishes instantly
            else:
                cleaned_prompts.append(prompt_text)

        # 4. submit to vLLM (every prompt is now safe)
        try:
            batch_outputs = llm.generate(cleaned_prompts, sampling_params=sampling_params, use_tqdm=False)
        except Exception as e:
            print(f"error: batch generation failed despite the pre-filter: {e}")
            batch_outputs = [None] * len(cleaned_prompts)

        # 5. restore the results
        outputs = []
        for local_idx in range(len(batch_rendered_prompts)):
            if local_idx in skipped_local_indices:
                outputs.append(None)
            else:
                outputs.append(batch_outputs[local_idx])

        if len(outputs) != len(batch_rendered_prompts):
            raise RuntimeError(
                "vLLM returned a different number of results than requests."
                f" request_count={len(batch_rendered_prompts)}, output_count={len(outputs)}"
            )

        for local_index, request_output in enumerate(outputs):
            prompt_index = batch_start + local_index
            if len(prompts) == 1:
                prompt_run_dir = run_dir
            else:
                prompt_run_dir = run_dir / f"prompt_{prompt_index:05d}"
                prompt_run_dir.mkdir(parents=True, exist_ok=True)

            if request_output is None:
                summary = {
                    "prompt_index": prompt_index,
                    "prompt_run_dir": str(prompt_run_dir.resolve()),
                    "processed_token_count": 0,
                    "routed_experts_shape": [],
                    "token_expert_rows": 0,
                    "alignment_mode": "skipped",
                    "manifest_path": "",
                    "error": "skipped_due_to_prefilter_or_exception"
                }
            else:
                summary = process_single_request_output(
                args=args,
                tokenizer=tokenizer,
                model_config=model_config,
                prompt=prompts[prompt_index],
                rendered_prompt=rendered_prompts[prompt_index],
                request_output=request_output,
                prompt_run_dir=prompt_run_dir,
                prompt_index=prompt_index,
                prompt_count=len(prompts),
                effective_request_batch_size=effective_request_batch_size,
            )
            prompt_summaries.append(summary)

    if len(prompt_summaries) == 1:
        summary = prompt_summaries[0]
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir.resolve()),
                    "processed_token_count": summary["processed_token_count"],
                    "routed_experts_shape": summary["routed_experts_shape"],
                    "token_expert_rows": summary["token_expert_rows"],
                    "alignment_mode": summary["alignment_mode"],
                },
                ensure_ascii=False,
            )
        )
        return

    run_finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
    root_manifest_path = run_dir / "run_manifest.json"
    root_manifest = {
        "model_dir": str(args.model_dir.resolve()),
        "prompt_count": len(prompts),
        "system_prompt": args.system_prompt,
        "apply_chat_template": args.apply_chat_template,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tokenizer_mode": args.tokenizer_mode,
        "enforce_eager": args.enforce_eager,
        "disable_custom_all_reduce": args.disable_custom_all_reduce,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "effective_request_batch_size": effective_request_batch_size,
        "save_token_trace": args.save_token_trace,
        "save_dense_mask": args.save_dense_mask,
        "prompt_results": prompt_summaries,
        "started_at": run_started_at,
        "finished_at": run_finished_at,
    }
    write_json(root_manifest_path, root_manifest)

    print(
        json.dumps(
            {
                "run_dir": str(run_dir.resolve()),
                "prompt_count": len(prompts),
                "effective_request_batch_size": effective_request_batch_size,
                "max_num_seqs": args.max_num_seqs,
                "run_manifest_path": str(root_manifest_path.resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
    time.sleep(600)
