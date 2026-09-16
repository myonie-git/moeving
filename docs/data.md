# Routing-trace datasets

The runtime is evaluated by replaying real request streams; the data it needs
is the routing record of each request, not its text.  This page documents
the published corpus format, the corpora behind the paper's end-to-end
campaign, and how to pack a capture of your own.

## What a corpus is

A corpus is a served workload in arrival order.  For every request it holds
the request metadata and, for every decode token, the `top_k` expert ids the
router chose at every MoE layer.  No prompt or generated text is stored, and
the packed layout never held any: requests are identified by a WildChat
conversation hash and a capture id.

On-disk layout (`moeving-corpus-v1`, read by `moeving.runtime.corpus.Corpus.open`):

```
<corpus>/
  manifest.json      schema, geometry (num_layers, num_experts, top_k), request and token
                     counts, model, capture settings, SHA-256 of every file
  requests.jsonl     one row per request, chronological:
                     uid, ts (seconds), g (decode tokens), ptc (prompt tokens), first, turn, off,
                     hash (WildChat conversation), src_model (the conversation's original model),
                     finish (stop / length), gtc (generated tokens incl. the unrouted last one)
  routes_0000.u8 ..  uint8 [tokens, num_layers, top_k], requests back to back; a request never
                     straddles two files; files hold at most manifest.shard_tokens tokens each
```

`off` is the request's first token row in the concatenated routes table.  A
request's home rank is its chronological row modulo the world size, so the
same corpus serves any world size and a slice replays like the original.
The alignment rule `prompt_plus_generated_minus_last` means the routes cover
the prompt's last token and every generated token except the final one (which
is never fed back through the model).

## The paper's corpora

| corpus | requests | tokens | size | role in the paper |
|---|---|---|---|---|
| `qwen235b_sepweek` | 76,142 | 85.5 M | 64 GB (4 files) | provisioning week (2024-09-16 to 09-24): initial placements, static baselines |
| `qwen235b_oct1023` | 40,115 | 31.9 M | 24 GB (2 files) | replay day (2024-10-23): the end-to-end campaign of §6 |

Both were captured with Qwen3-235B-A22B-Instruct-2507 (FP8 checkpoint) under
vLLM 0.18 with tensor parallelism 4 and greedy decoding (temperature 0, seed
1234); the requests are WildChat-1M conversations replayed in their original
timestamps.  Most requests were served with `max_model_len` 16384 and
`max_new_tokens` 8192; the long conversations were re-served with larger
windows, so these two limits are per-request fields (`max_model_len`,
`max_new_tokens`) rather than corpus constants.  The manifest of each corpus
carries the constant settings, the checkpoint name and the SHA-256 of every
file.

The corpora are published as directories of one Hugging Face dataset
repository (the id is announced in the README once the upload is done):

```
pip install "moeving[data]"
python -m moeving.data.fetch --repo <owner>/moe-routing-traces --name qwen235b_oct1023 --out data/corpora
python -m moeving.data.fetch --verify-only data/corpora/qwen235b_oct1023
python experiments/e2e/run_e2e.py --corpus data/corpora/qwen235b_oct1023 --begin 0 --end 40115 ...
```

`fetch` downloads one corpus directory and verifies every file against the
manifest; `--verify-only` re-checks a local copy.

Not published: the gated `MoE_trace_data` corpora of other groups (obtain
them from their authors), the raw per-prompt capture directories (they carry
prompt and generated text), and the other model weeks of the research tree
(Qwen3-30B, DeepSeek-V3/R1, Hunyuan-3, DSV4-Flash), which can be packed with
the same tool when there is room to host them.

## Packing a capture of your own

Routes captured with `moeving.vllm_ext.capture` (one `routed_experts.npy`
per prompt plus a manifest) become a corpus through
`moeving.runtime.corpus.write_corpus`: yield `(fields, routes[g, L, K])` in
arrival order with `uid`, `ts`, `ptc`, `first`, `turn` and any scalar
metadata you want kept; pass `shard_tokens` to split the routes into files
of a bounded size.  The packer used for the paper's corpora,
`python -m moeving.data.pack`, converts the research tree's index + `.u8`
shard layout, lifts the constant capture settings into the manifest, and
re-opens the result to compare a sample of requests bit for bit with the
source (`PACK_REPORT.json`).

## Licence and attribution

The prompts come from WildChat-1M (ODC-BY); the corpora contain no text, but
users of the conversation hashes should credit WildChat-1M.  The routes were
produced by us with the model checkpoints named in each manifest, whose
licences apply to any use of the models themselves.  The corpora are
released under ODC-BY as well.
