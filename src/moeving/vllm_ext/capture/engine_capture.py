"""Continuous-batching routed-expert capture with the vLLM engine API.

Streams a prompt set through ``LLMEngine`` (``add_request`` + ``step``) with
``enable_return_routed_experts=True`` and writes, per prompt,
``prompt_{idx:05d}/{routed_experts.npy, generation.json, run_manifest.json}``
(``routed_experts.npy`` is int32 ``[tokens, layers, top_k]``).  Resumable: a
prompt whose ``run_manifest.json`` exists is skipped.  Supports TP x PP (a
pipeline-parallel split is how a 235B FP8 checkpoint fits three 96 GB cards
when TP=3 is blocked by the attention head count) and an explicit KV-cache
dtype.  Prompts longer than the window are recorded as skipped manifests.

Usage::

    CUDA_VISIBLE_DEVICES=0,1,2,3 python -m moeving.vllm_ext.capture.engine_capture \
        --prompts-jsonl prompts.jsonl --output-dir runs/day1 \
        --model-dir /path/to/Qwen3-30B-A3B-Instruct-2507 \
        --tensor-parallel-size 4 --max-model-len 16384 --max-new-tokens 8192
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from moeving.vllm_ext.capture.routed_experts import resolve_processed_token_ids

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts-jsonl", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--pipeline-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--max-new-tokens", type=int, required=True)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--enforce-eager", type=int, default=1,
                   help="1 = eager (the default of every campaign); 0 = CUDA graphs (A/B-check routed_experts first)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--limit", type=int, default=0, help="> 0 runs only the first N prompts (smoke runs)")
    p.add_argument("--kv-cache-dtype", type=str, default="auto",
                   help="KV-cache dtype (DeepSeek-V4 requires fp8; auto leaves other models unchanged)")
    p.add_argument("--skip-margin", type=int, default=8,
                   help="skip prompts with prompt_token_count >= max_model_len - margin (0 reproduces the local 4x3090 campaigns)")
    p.add_argument("--progress-every", type=int, default=20, help="print progress every N finished prompts")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    a = parse_args(argv)
    outdir = Path(a.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in open(a.prompts_jsonl, encoding="utf-8") if l.strip()]
    if a.limit > 0:
        recs = recs[:a.limit]

    def od(idx): return outdir / f"prompt_{int(idx):05d}"

    todo, skip_long = [], []
    for r in recs:
        idx = r["prompt_index"]
        if (od(idx) / "run_manifest.json").exists():
            continue
        if (r.get("prompt_token_count") or 0) >= a.max_model_len - a.skip_margin:
            skip_long.append(r)
        else:
            todo.append(r)
    print(f"[{datetime.now().isoformat()}] total={len(recs)} todo={len(todo)} skip_exceeds_window={len(skip_long)}")
    print(f"  model={a.model_dir} TP={a.tensor_parallel_size} PP={a.pipeline_parallel_size} "
          f"max_model_len={a.max_model_len} max_new={a.max_new_tokens} temp={a.temperature}")
    for r in skip_long:
        d = od(r["prompt_index"]); d.mkdir(parents=True, exist_ok=True)
        (d / "run_manifest.json").write_text(json.dumps(
            {"prompt_index": r["prompt_index"], "skipped": True, "reason": "prompt_exceeds_window",
             "prompt_token_count": r.get("prompt_token_count"), "max_model_len": a.max_model_len},
            ensure_ascii=False, indent=2))
    if not todo:
        print("nothing to run."); return

    from vllm import EngineArgs, LLMEngine, SamplingParams

    eng = LLMEngine.from_engine_args(EngineArgs(
        model=a.model_dir, tokenizer=a.model_dir, trust_remote_code=True,
        tensor_parallel_size=a.tensor_parallel_size,
        pipeline_parallel_size=a.pipeline_parallel_size,
        dtype="auto", kv_cache_dtype=a.kv_cache_dtype, seed=a.seed,
        gpu_memory_utilization=a.gpu_memory_utilization, enforce_eager=bool(a.enforce_eager),
        enable_return_routed_experts=True, max_model_len=a.max_model_len))
    sp = SamplingParams(n=1, temperature=a.temperature,
                        top_p=1.0 if a.temperature == 0 else 0.95,
                        max_tokens=a.max_new_tokens, seed=a.seed)
    print(f"[{datetime.now().isoformat()}] LLM ready, adding {len(todo)} requests...")

    rid2rec = {}
    for r in todo:
        rid = str(r["prompt_index"]); rid2rec[rid] = r
        eng.add_request(rid, r["rendered_prompt"], sp)

    prog = outdir / "progress.jsonl"
    t0 = time.time(); nok = nerr = 0; fr = {}; maxed = 0
    while eng.has_unfinished_requests():
        for o in eng.step():
            if not o.finished:
                continue
            r = rid2rec.get(o.request_id)
            if r is None:
                continue
            try:
                comp = o.outputs[0]
                re_arr = np.asarray(comp.routed_experts, dtype=np.int32)
                ptoks = list(o.prompt_token_ids) if o.prompt_token_ids is not None else []
                gtoks = list(comp.token_ids)
                align, proc = resolve_processed_token_ids(ptoks, gtoks, re_arr.shape[0])
                d = od(r["prompt_index"]); d.mkdir(parents=True, exist_ok=True)
                np.save(d / "routed_experts.npy", re_arr)
                (d / "generation.json").write_text(json.dumps(
                    {"generated_token_ids": gtoks, "generated_text": comp.text,
                     "finish_reason": comp.finish_reason, "stop_reason": comp.stop_reason},
                    ensure_ascii=False))
                (d / "run_manifest.json").write_text(json.dumps({
                    "prompt_index": r["prompt_index"], "model_dir": a.model_dir,
                    "rendered_prompt": r["rendered_prompt"],
                    "tensor_parallel_size": a.tensor_parallel_size,
                    "pipeline_parallel_size": a.pipeline_parallel_size,
                    "max_model_len": a.max_model_len, "max_new_tokens": a.max_new_tokens,
                    "temperature": a.temperature, "seed": a.seed,
                    "prompt_token_count": len(ptoks), "generated_token_count": len(gtoks),
                    "processed_token_count": len(proc), "alignment_mode": align,
                    "routed_experts_shape": list(re_arr.shape),
                    "num_hidden_layers": int(re_arr.shape[1]),
                    "num_experts_per_tok": int(re_arr.shape[2]),
                    "finish_reason": comp.finish_reason,
                    "wildchat_meta": {k: r.get(k) for k in
                                      ("conversation_hash", "turn_idx", "assistant_ts", "is_first_turn", "source_model")},
                    "finished_at": datetime.now().isoformat(),
                }, ensure_ascii=False, indent=2))
                nok += 1
                fr[comp.finish_reason] = fr.get(comp.finish_reason, 0) + 1
                if comp.finish_reason == "length" and len(gtoks) >= a.max_new_tokens - 4:
                    maxed += 1
                with open(prog, "a") as f:
                    f.write(json.dumps({"idx": r["prompt_index"], "status": "ok",
                                        "gtok": len(gtoks), "proc": len(proc),
                                        "finish": comp.finish_reason}) + "\n")
                if nok % a.progress_every == 0 or not eng.has_unfinished_requests():
                    el = time.time() - t0; rate = nok / max(el, 1e-3)
                    eta = (len(todo) - nok) / max(rate, 1e-6) / 3600
                    print(f"[{datetime.now().isoformat()}] done={nok}/{len(todo)} "
                          f"rate={rate:.3f}/s ETA={eta:.1f}h finish={fr} maxed={maxed}", flush=True)
            except Exception as e:
                nerr += 1
                print(f"⚠️ {o.request_id} write failed: {e}", flush=True)
    print(f"\n[{datetime.now().isoformat()}] DONE ok={nok} err={nerr} finish={fr} maxed_out={maxed}")


if __name__ == "__main__":
    main()
