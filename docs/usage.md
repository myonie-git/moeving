# Using the evaluator

## 1. Install

```bash
cd moeving
pip install -e ".[fast,dev]"   # numba is optional; it speeds up the PCIe solvers
pytest -q tests/unit           # 119 tests, ~20 s
```

## 2. The three inputs

| Input | Type | Where it comes from |
|---|---|---|
| routed workload `x` | `RoutedStepTrace(routes, num_experts, world_size)` with `routes[layer, token, k]` = expert id (int64) | a routing trace of one decoding step |
| placement `m` | `owners[layer, expert]` = rank id (int64) | `trace.block_owner_baseline()`, `trace.round_robin_owner_baseline()`, or your own array |
| platform `P` | `Platform.load("a100_sxm_8x")` or `Platform.load("rtx3090_pcie_8x")` | packaged calibration profiles |

Model shapes: `platform.model_spec("qwen235b")` accepts the built-in ids
`qwen30b`, `qwen235b`, `deepseek671b`, the packaged `hunyuan_hy3`, `dsv4flash`,
a JSON path, or a mapping with `name / num_layers / num_experts / top_k /
hidden_size / intermediate_size`.

## 3. Score a placement

```python
import numpy as np
from moeving.evaluator import Platform, RoutedStepTrace

platform = Platform.load("a100_sxm_8x")
spec = platform.model_spec("qwen235b")
routes = np.load("step.npy")                      # [94, 4096, 8]
trace = RoutedStepTrace(routes, num_experts=spec.num_experts, world_size=platform.world_size)

block = trace.block_owner_baseline()              # contiguous blocks of 16 experts per rank
latency_ns = platform.score("qwen235b", trace, block)
```

`score` returns the predicted latency of the step's MoE path in nanoseconds
(paper Eq. 2).  Compare placements by their ratio: a candidate with
`0.90 * latency_block` is a 10 % predicted reduction.

## 4. Look inside a prediction

```python
work = platform.lower(trace, block, "block")             # N_l, Q^D_l, Q^C_l
estimate = platform.scorer("qwen235b").estimate(spec, work)

estimate.cost_ns                                          # J
estimate.breakdown.layer_total_ns                         # per-layer advance
estimate.breakdown.core_ns_lr                             # G: per-layer, per-rank compute
estimate.breakdown.critical_endpoint_l                    # rank that ends each layer
timeline = estimate.adapter_details["timeline"]           # dispatch_done / core_done / combine_done / ready_out, per layer and rank
```

For bottleneck-guided search, `extract_v3_branch_witness(estimate=..., model=..., work=...)`
returns, per layer, which rank and which bound (dispatch, compute, combine) is binding.

## 5. Price single moves incrementally (what the optimizer does)

```python
scorer = platform.incremental("qwen235b", trace, block)
scorer.peek_swap(layer=3, expert_a=5, expert_b=40)        # delta_ns without applying
change = scorer.apply_swap(3, 5, 40)                      # applies; change.delta_ns
scorer.undo(change)                                       # exact rollback
change = scorer.apply_move(3, expert=5, dst=7)            # move one expert to rank 7 (capacity rules apply)
scorer.total_fast()                                       # sum of per-layer advances (fast tier)
scorer.score_exact("candidate")                           # bit-identical to platform.score
scorer.layer_detail(3)                                    # critical rank / branch of one layer
```

## 6. Replicas (token-level provisioning)

```python
from moeving.evaluator import ReplicaPlacementState

state = ReplicaPlacementState(trace, block, slot_cap_per_rank=spec.num_experts // 8 + 2)
state.add_host(layer=0, expert=17, rank=3)                # a second copy of expert 17 on rank 3
positions = np.arange(len(trace.tokens_of(0, 17)))[:50]   # which of its assignments move
moved = state.reroute(0, 17, positions, dst=3)            # returns (positions, previous_ranks) for reroute_back
latency_ns = platform.score_work("qwen235b", state.to_work("with_replica"))
```

## 7. Use the two models on their own

```python
from moeving.evaluator import predict_fused_vllm018_wave_rank
pred = predict_fused_vllm018_wave_rank("a100", "qwen235b", expert_token_counts=[64] * 16,
                                       received_rows=128, resident_slots=16)
pred.service_ns, pred.config                              # fused kernel time and the Triton config it selects

phase = platform.scorer("qwen235b").estimator.dispatch    # the Dispatch operator Phi_D
done = phase.complete(release_ns_r=[0.0] * 8, rows_sr=work.dispatch_rows_lsd[0], row_bytes=spec.dispatch_row_bytes)
done.done_ns_r                                            # completion time of every rank
```

The paper's all-ready baseline is `moeving.evaluator.comm.allready.AllReadyA2ACompletion(phase)`.

## 8. Cost of a call

| Platform | Full model (94 layers), X = 4096 | Notes |
|---|---|---|
| `a100_sxm_8x` | ~0.3 s per placement | endpoint model, pure Python |
| `rtx3090_pcie_8x` | ~2 s per placement | exact event calendar; the first call also builds the shape-bound profile |

Incremental moves cost well under a millisecond each.
