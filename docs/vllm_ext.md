# vLLM extensions

`moeving.vllm_ext` is everything that touches the serving engine.  vLLM
0.18.0 itself is unmodified: every piece attaches through a public hook.

| hook | module | what it does |
|---|---|---|
| `worker_extension_cls` | `static_map_worker` | installs an arbitrary static expert placement on every worker through vLLM's own EPLB rearrange path (real weight movement) and fingerprints expert weights |
| `collective_rpc` | `mapping_controller` | drives the extension from the controller side with a fail-closed protocol |
| `logits_processors` | `forced_continuation` | replays a captured token stream, so router, dispatch and KV paths execute on the recorded tokens |
| `enable_return_routed_experts` | `capture` | records the experts every token hits in every layer |

`engine.build_engine` constructs the engine the way every runner does;
`runners/` are the measurement programs; `dbo/` the eight-process external
launcher; `workload` the replay workload construction; `analysis/` the result
analyzers.  The container recipe and third-party patches live in the
top-level `vllm_ext/` directory.

```
pip install "moeving[vllm]"      # vllm==0.18.0 (torch 2.10, CUDA 12.8); the runners refuse any other version
```

## Installing a placement

A placement file is a NumPy array, `int64`, shape `[num_layers,
num_physical_experts]`: for each layer, the logical expert id held by each
physical slot (`physical_to_logical_map`).  Every row must be a strict
permutation of `0..E-1`; this path installs zero-replica placements only.
`moeving.optimizer` plans store `owners[layer, expert]` (the rank of each
expert); converting to a map means listing, per rank, the experts it owns in
slot order.

```python
from moeving.vllm_ext.engine import build_engine
from moeving.vllm_ext.mapping_controller import install_static_map

llm = build_engine(model_dir, world_size=8, max_model_len=16384, gpu_memory_utilization=0.9)
install_static_map(llm, "placement.npy", expected_world_size=8, rpc_timeout_seconds=600)
```

The protocol behind `install_static_map`:

1. **prepare** -- the controller hashes the file, every worker loads it
   (`allow_pickle=False`), verifies the file hash, validates shape and
   permutations and stashes the array; no weights move.
2. **consensus** -- the controller requires answers from exactly the expected
   ranks and byte-identical `file_sha256 / array_sha256 / shape / map_path`
   on all of them.
3. **commit** -- each worker installs a one-shot EPLB policy that returns the
   prepared map, un-suppresses EPLB, calls `eplb_state.rearrange()` (vLLM's
   synchronous expert-weight movement), synchronises, verifies that the
   committed `physical_to_logical_map` hashes to the requested array, restores
   the policy and freezes EPLB again.
4. **verify** -- consensus over the committed hashes; a commit-phase failure
   leaves the engine unusable and the caller must exit rather than continue.
   `fingerprint_static_expert_weights` proves after an A -> B -> A round trip
   that weights stayed bound to their logical ids.

`profile_static_map_install` splits the install pause into the state
all-reduce, the policy callback and the weight movement.

### The private surface (why the version is pinned)

The extension reads and writes `worker.model_runner.eplb_state`
(`model_states`, `policy`, `is_async`, `_allreduce_list`, `rearrange()`),
`model_runner.eep_eplb_suppressed`, `model_state.{physical_to_logical_map,
logical_to_physical_map, logical_replica_count}`,
`model_state.model.{num_logical_experts, expert_weights}`,
`vllm.distributed.eplb.eplb_state.rearrange_expert_weights_inplace` and
`vllm.distributed.parallel_state.get_ep_group`.  None of it is public API.
The runners call `require_vllm_version()` and stop on anything but 0.18.0;
0.19.x renames are unverified.

### External launcher (DP2 x TP4 x EP8)

Under `distributed_executor_backend="external_launcher"` a `collective_rpc`
reaches only the local worker, so `dbo.external.install_static_map_two_phase_external`
uses the torchrun process group as the consensus authority: per-rank prepare,
`all_gather_object`, global validation, barrier (the commit gate), per-rank
commit, gather, validation, global weight-fingerprint aggregation.
`dbo.plan.DboExperimentPlan.a100_sxm8()` fixes the topology (8 x A100 SXM,
full NVLink, `deepep_high_throughput`), `dbo.prepare_launch` writes a
hash-bound manifest of the `dbo_off` / `dbo_on` arms and `dbo.manifest_arm`
executes exactly one arm and refuses to overwrite its output.

## The online refresh loop

`python -m moeving.vllm_ext.online` runs the refresh controller of
`moeving.runtime` beside a live engine.  It serves a prompt stream with
continuous batching, observes the routed experts of every finished request,
hands the served tokens to the controller every `--check-every-steps` engine
steps, searches in a detached process when the controller fires, and installs
the accepted candidate at the next step boundary through the placement
protocol above.  The engine keeps serving during the search; only the install
pauses it, and that pause is measured.

```
python -m moeving.vllm_ext.online --model-dir M --platform a100_sxm_8x --model qwen235b \
    --prompts prompts.jsonl --workdir runs/online --world-size 8 \
    --policy ours --theta 0.16 --search-spl 1.0 --search-workers 16 --control-workers 16
```

| flag | meaning |
|---|---|
| `--policy ours / lpt / static` | drift-triggered warm search (the paper's runtime) / drift-triggered token-balance re-seeding (EPLB with the same trigger) / never refresh |
| `--theta` | the drift trigger: half the L1 distance between the served expert distribution and the one at the last refresh |
| `--load-source routed_experts / eplb_window` | observe finished requests' routed experts (attributed at completion) or vLLM's own per-step expert-load window through the worker extension |
| `--search-spl`, `--search-workers`, `--control-workers` | seconds per layer and worker count of the detached search; the control workers set the certificate's ready delay |
| `--kappa-pct`, `--no-layer-atomic` | the certificate's minimum gain and whether only gaining layers switch |
| `--migration-bw` | bytes/ns assumed by the install ledger (the install itself is real and timed) |
| `--no-install` | search, certify and log but keep the engine's placement (dry run; the controller keeps the incumbent too) |

The controller starts from vLLM's initial placement (the identity map: rank
`r` holds the contiguous block of experts), so the first search is
warm-started from what is actually in service.  Installs are zero-replica: vLLM holds one copy per
expert, and the controller runs with `extra_slots_per_rank=0`.

Outputs in `--workdir`: `events.jsonl` (`start`, `search_start`,
`search_done`, `candidate_rejected`, `install_done` / `install_skipped`,
`search_abandoned`, `end`), the candidate windows and maps
(`trigger_<n>/`), `summary.json` (requests, generated tokens, engine steps,
tokens per second, step-time median and p90, controller counters, the list of
install stalls with their seconds) and `step_ns.npy`.  Step times include
engine overhead: this loop is a functional path, not a calibration-grade
timing harness; the paper's serving numbers come from the offline replay
(`docs/runtime.md`).

## Runners

| command | what it measures |
|---|---|
| `python -m moeving.vllm_ext.runners.mapping_smoke --model M --workload W --arm A=/map.npy --output out.json` | installs each arm and times a short generation; the first thing to run on a new box |
| `python -m moeving.vllm_ext.runners.decode_window ...` | one saturated continuous-batching window replayed under each placement, completion-triggered refills, telemetry, route audit (`--route-audit-only`) |
| `python -m moeving.vllm_ext.runners.midwindow_rebalance --baseline-map A --target-map B ...` | control (A + A) versus treatment (A, then a mid-window A -> B migration, then B), production or profiled migration |
| `torchrun --nproc-per-node=8 --module -- moeving.vllm_ext.runners.decode_dbo_window ...` | the eight-process DP2 x TP4 x EP8 window with dual-batch overlap on or off (produced through `dbo.prepare_launch` / `dbo.manifest_arm`) |

All single-process runners build the engine with `engine.build_engine`:
expert parallelism on, EPLB enabled but frozen (`step_interval` = 10^9, no
redundant experts, synchronous), the all-gather / reduce-scatter all-to-all
backend, the worker extension and, for replays, the forced-continuation
logits processor.  Requests carry `SamplingParams.extra_args["forced_token_ids"]`
(temperature 0, `max_tokens == len(forced)`), so the decode path follows the
captured stream exactly.

`workload` builds the replay workloads: `discover_requests` /
`build_workload_bundle` (time-ordered WildChat continuous-batch bundles from a
capture directory), `build_decode_window_plan` /
`reassemble_routed_expert_arrays` / `audit_routed_expert_arrays` (one
saturated window with KV-restorable prefixes) and `run_dynamic_cbatch`
(the step loop with completion-triggered refills).

## Capturing routing traces

```
python -m moeving.vllm_ext.capture.routed_experts --model-dir M --prompts-file prompts.jsonl --output-root runs/
python -m moeving.vllm_ext.capture.engine_capture --model-dir M --prompts-jsonl prompts.jsonl --output-dir runs/day1 \
    --tensor-parallel-size 4 --max-model-len 16384 --max-new-tokens 8192
python -m moeving.vllm_ext.capture.chain --root traces --prefix wildchat_ --days 20241104 20241105 --model-dir M --gpus 0 1 2 3
```

`routed_experts` is the offline-API tool: per prompt it writes
`routed_experts.npy` (int32 `[tokens, layers, top_k]`), `token_trace.csv`,
`token_expert_map.csv`, `expert_hit_counts.csv`, the dense
`expert_activation_mask.safetensors`, `generation.json` and
`run_manifest.json`.  `engine_capture` is the production path (engine step
loop, continuous batching, resume, TP x PP, KV-cache dtype) and writes only
`routed_experts.npy`, `generation.json`, `run_manifest.json` per prompt plus
`progress.jsonl`.  `chain` runs several days on one host, waiting for idle
GPUs and retrying until every manifest exists; `--notify-cmd` is the only
alerting hook.  Prompt text and generated text are in `generation.json` /
`run_manifest.json`: strip them before publishing a trace.

## Container and patches

`vllm_ext/container/` builds the frozen serving image: base image pinned by
digest, `vllm==0.18.0` from PyPI into `/opt/moe-compare/env-vllm`, DeepEP at
commit `567632d` rebuilt for SM80 with `patches/deepep_567632d_a100_intranode.patch`
(the NVSHMEM namespace is hidden during the build so DeepEP compiles with
`DISABLE_NVSHMEM`), Nsight Systems and Nsight Compute at the versions in the
`.lock` files, and a contract JSON binding base digest, git revision,
clean/dirty state and every provenance hash.

```
bash vllm_ext/container/build_sm80.sh --image REGISTRY/IMAGE:TAG [--push]
```

The build refuses `:latest` and tags without an explicit tag, and formal
builds snapshot the committed revision (`--allow-dirty` for development).
`fetch_source_archives.sh` fills `source-cache/` (DeepEP only; not committed).
`Dockerfile.vast-ssh` is a small sshd derivative for rented hosts;
`vast-template.sm80.example.json` shows how the expected image digest and
contract hash are pinned in a lease template.  The SGLang environment of the
research image is not shipped.

`vllm_ext/patches/`: `deepep_a100_intranode.patch` (guards the
`low_latency_*_mask_buffer` methods with `#ifndef DISABLE_NVSHMEM`) and
`vllm018_torch210_standalone_compile.patch` (the one patch that touches vLLM
source: `patch.object` instead of a string target for torch 2.10; applied
inside the rented environment, never to the pip package here).
`vllm_ext/prepare_deepep_vllm018_a100.sh` rebuilds DeepEP for A100 outside
the container using vLLM's own pinned installer script (URL + SHA256), and
`dbo.deepep_provenance` writes the provenance JSON `dbo.runtime` validates
before a DBO run.
