---
license: odc-by
pretty_name: MoE routing traces (MoEving)
language:
  - en
tags:
  - mixture-of-experts
  - expert-parallelism
  - llm-serving
  - routing-traces
size_categories:
  - 10M<n<100M
---

# MoE routing traces

Per-token expert routing of real LLM requests served through an MoE model,
recorded for the study of expert placement in MoE serving (the MoEving
artifact: https://github.com/myonie-git/moeving).  No prompt or generated text is included.

## Corpora

| directory | model | window | requests | routed tokens | files |
|---|---|---|---|---|---|
| `qwen235b_sepweek` | Qwen3-235B-A22B-Instruct-2507 (FP8) | 2024-09-16 .. 09-24 | 76,142 | 85.5 M | 4 x <= 20 GB |
| `qwen235b_oct1023` | Qwen3-235B-A22B-Instruct-2507 (FP8) | 2024-10-23 | 40,115 | 31.9 M | 2 x <= 20 GB |

Each directory is a `moeving-corpus-v1` corpus: `manifest.json` (geometry,
capture settings, SHA-256 of every file), `requests.jsonl` (one row per
request: WildChat conversation hash, original source model, arrival time,
turn, prompt and decode token counts, finish reason) and `routes_NNNN.u8`
(`uint8 [tokens, 94 layers, top-8]` expert ids, requests back to back).

## How the traces were made

WildChat-1M conversations were replayed in their original arrival order
through vLLM 0.18 (tensor parallelism 4, greedy decoding, temperature 0,
seed 1234; `max_model_len` 16384 and `max_new_tokens` 8192 for most requests,
larger windows for the longest conversations, recorded per request); the router's top-k
choices of every decode token were recorded at every MoE layer
(`enable_return_routed_experts`).  The routes cover the prompt's last token
and every generated token except the last one.

## Loading

```
pip install "moeving[data]"
python -m moeving.data.fetch --repo <REPO_ID> --name qwen235b_oct1023 --out data/corpora
python - <<'PY'
from moeving.runtime.corpus import Corpus
c = Corpus.open("data/corpora/qwen235b_oct1023", world_size=8)
print(c.describe()); print(c.request_routes(0).shape)   # [g, 94, 8]
PY
```

## Licence

ODC-BY.  Prompts originate from WildChat-1M (ODC-BY); the model checkpoints'
own licences apply to any use of the models.
