# Using the optimizer

## 1. One call

```python
from moeving.evaluator import Platform, RoutedStepTrace
from moeving.optimizer import optimize

platform = Platform.load("a100_sxm_8x")            # or "rtx3090_pcie_8x", "wafer_4x4_16"
trace = RoutedStepTrace(routes, num_experts=128, world_size=platform.world_size)   # routes[layer, token, k]
plan = optimize(platform, "qwen235b", trace,
                start=deployed_owners,      # placement in service; always one of the seeds
                budget_s=5.0,               # wall-clock seconds per layer
                workers=16,                 # layers searched in parallel (fork pool)
                replicas=2)                 # extra resident slots per rank for the replica phase
```

What comes back (`Plan`):

| Field | Meaning |
|---|---|
| `owners[layer, expert]` | primary rank of every expert (equal capacity) |
| `hosts[layer, expert, rank]` | every rank holding a copy (with `replicas`) |
| `routes[layer]` | assignment table: the rank serving each `(token, k)` in `trace.routes_lxk[layer].ravel()` order |
| `predicted_ns`, `start_ns`, `improvement` | evaluator latency of the plan, of the start, and their ratio |
| `trajectory` | `(seconds, predicted step latency)` anytime curve |
| `layer_reports`, `replica_reports` | per-layer seed choice, evaluations, sweeps, kicks, stop reason, floor |
| `provenance` | platform, model, workers, wall time, config, trace fingerprint, scorer id |

`plan.save("plan.npz")` / `Plan.load(...)` persist it; a saved plan re-installs into the
evaluator bit-for-bit:

```python
from moeving.evaluator import ReplicaPlacementState
state = ReplicaPlacementState(trace, plan.owners, slot_cap_per_rank=16 + 2)
for layer in range(plan.num_layers):
    state.install_layer(layer, plan.hosts[layer], plan.routes[layer])
platform.score_work("qwen235b", state.to_work("plan")) == plan.predicted_ns
```

## 2. Budgets

| Goal | Arguments |
|---|---|
| runtime re-provisioning | `budget_s=5.0, workers=<cores>` (the paper's exam used 8 s per layer) |
| anytime curve for a figure | `budget_s=300.0, workers=94, pin_cpus=True` |
| shared or oversubscribed host | `clock="process"` (budget in CPU seconds of the worker) |
| reproducible result (tests, kick-the-tires) | `budget_s=None, evaluations=300, max_kicks=2` -- identical on any number of workers |
| plain descent only (no sweep/kick) | `ils=False` |

## 3. Warm start and extra seeds

`start` is the placement in service; every layer starts from the best of
{start, round-robin, locality, LP rounding (floor on), your `seeds`}, so the
result never scores worse than any of them:

```python
plan = optimize(platform, "qwen235b", trace, start=deployed,
                seeds={"token_lpt": lpt_owners, "yesterday": old_plan.owners})
```

## 4. Replicas

`replicas=2` gives every rank two extra resident slots.  After the single-copy
search each layer tries copies of the heaviest experts on ranks with headroom,
moving assignment chunks to the copy while the exact delta improves.  Tune with
`ReplicaSearchConfig(extra_slots_per_rank, seconds_per_layer, max_passes, ...)`
instead of an integer.

## 5. LP floor (optional, `pip install "moeving[floor]"`)

```python
plan = optimize(platform, "qwen235b", trace, budget_s=8.0, floor=True)
plan.layer_reports[0]["floor_ns"], plan.layer_reports[0]["final_advance_ns"]
```

The floor is a lower bound of the evaluator's layer advance (a model floor,
not a physical one).  It adds a stopping rule, the `lp_rounding` seed and a
quality certificate, at a cost of seconds per layer.  It is off by default; the
A100 hardware exam searched with it on (8 s per layer), the RTX 3090 exam and
the search-efficiency figure without it.

## 6. Platform-specific options

* PCIe: candidates aimed at the binding host resource
  ```python
  from moeving.optimizer import ResourceDirectedCandidates
  scorer = platform.scorer("qwen235b")
  gen = ResourceDirectedCandidates(scorer.estimator.witness_model, scorer.spec.node_by_rank)
  plan = optimize(platform, "qwen235b", trace, candidate_fn=gen)
  ```
  Any `candidate_fn(scorer, layer, rng, sample) -> [(expert_a, expert_b), ...]` works.
* PCIe `solver="exact"` platforms screen candidates with the compiled three-round
  solver and confirm accepted moves on the exact event calendar automatically.
* Wafer-scale: `Platform.load("wafer_4x4_16")`, 16 ranks; prices and accepts on K3.

## 7. Baseline and ablations

```python
from moeving.optimizer import global_swap_search, GlobalSwapBudget
base = global_swap_search(platform, "qwen235b", trace, budget=GlobalSwapBudget(max_rounds=8, max_evaluations=4000))
naive = optimize(platform, "qwen235b", trace, naive_full_step_pricing=True)   # whole-step re-evaluation per candidate
```

## 8. Lower-level pieces

`search_layer(scorer, trace, layer, config, rng, experts_per_rank=...)` searches
one layer on an `IncrementalScorer`; `descend(...)` is the plain descent;
`seeds.seed_portfolio` / `install_best_seed`, `moves.certificate_pairs`,
`replicas.optimize_layer_replicas` and `floor.layer_floor` are the building
blocks the step search composes.

## 9. Cost

Qwen3-235B, 94 layers, 2048 tokens, 0.5 s per layer on this host: 47 s serial,
3.5 s on 16 workers, 1.7 s on 80 workers, same result.  A single accepted or
rejected swap costs well under a millisecond on NVLink; the compiled PCIe
solver keeps a candidate under a few milliseconds.
