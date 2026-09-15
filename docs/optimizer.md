# The placement optimizer

`moeving.optimizer` searches for an expert placement (and, optionally,
replicas with a token-assignment table) that minimizes the evaluator's
predicted step latency within a budget (paper, Section 4.3).

```python
from moeving.evaluator import Platform, RoutedStepTrace
from moeving.optimizer import optimize

platform = Platform.load("a100_sxm_8x")
plan = optimize(platform, "qwen235b", trace, start=deployed_owners,
                budget_s=5.0, workers=16, replicas=2)
plan.owners          # [layers, experts] primary rank of every expert
plan.hosts           # [layers, experts, ranks] copies (when replicas > 0)
plan.routes          # per layer, the rank serving each (token, k) assignment
plan.predicted_ns    # evaluator latency of the plan; plan.start_ns for the starting placement
plan.trajectory      # (seconds, predicted step latency) anytime curve
```

## One search for every platform

The optimizer only sees the evaluator's incremental prices
(`IncrementalScorer`) and its bottleneck certificate (`layer_detail`): which
rank ends the layer, which rank's compute is critical, which late source
feeds the critical receive.  The same code therefore runs on NVLink, PCIe and
the wafer-scale mesh; the platform enters through the phase models the
evaluator binds, and, when the LP floor is enabled, through the platform's
floor constants (`floor.floor_params_for`).

## How a step is searched

Under the `settled` schedule contract the step latency is the sum of
independent per-layer advances, so layers are searched independently and, with
`workers > 1`, on separate cores (a forked pool inherits the priced state; a
worker only receives layer ids).  One layer:

| Stage | Module | What happens |
|---|---|---|
| seeds | `seeds.py` | best of: the placement in service (warm start), round-robin, a locality seed (each expert on its dominant token-home rank), the LP rounding when the floor is on, caller-supplied placements |
| descent | `layer_search.descend`, `moves.certificate_pairs` | first-improvement swap descent over pairs that touch the binding path (critical rank, compute-critical rank, late source); random cross-rank pairs widen the neighbourhood on a plateau |
| sweep and kick | `layer_search.search_layer` | when the sampled descent stalls: an exhaustive sweep of every cross-rank swap (proves or escapes a swap-local optimum), then a few random swaps and another descent; the best placement seen is restored |
| stop | | budget, LP floor within `epsilon_gap`, or no improving swap |
| replicas | `replicas.py` | after the single-copy search: try one copy at a time on ranks with slot headroom, move assignment chunks to it while the exact delta improves, keep the copy only if the layer gets faster |

Every accepted change is priced exactly by patching the cached state of the
affected tokens (`IncrementalScorer.apply_swap`), which is what makes the
descent about 50x cheaper than re-evaluating the whole step per candidate
(`naive_full_step_pricing=True` reproduces that baseline).

## Budgets and determinism

| Budget | Setting | Use |
|---|---|---|
| wall-clock seconds per layer | `budget_s=5.0` (default), `clock="wall"` | the runtime setting |
| process-CPU seconds per layer | `clock="process"` | robust to oversubscribed hosts |
| evaluations per layer | `budget_s=None, evaluations=N, max_kicks=K` | bit-for-bit reproducible: the same inputs give the same plan on any number of workers (each layer's random stream is seeded by `(seed, layer)`) |

Time-budgeted searches are not bit-reproducible; compare them by their
anytime curves, not by their placements.

## The LP floor

`floor.py` computes, per layer, a linear-programming lower bound of the
settled layer advance (a *model* floor of the evaluator, not a physical
bound).  It gives a stopping rule, a seed (LP rounding) and a certificate of
search quality (`gap`).  It needs scipy (`pip install "moeving[floor]"`),
costs seconds per layer, and is **off by default**: the paper's search-
efficiency figure and the runtime run without it.

## Baseline

`baselines/global_swap.py` is the single-core global-swap baseline of the
paper's search-efficiency figure: each round ranks candidate swaps of the
hottest experts by projected token balance, prices each with a whole-step
evaluation, and accepts only the best improving swap across all layers.

## Platform notes

* NVLink and the mesh price and accept every candidate with the bound phase
  model (endpoint model; three-round port-aware fluid solver, `M1K3m`).
* PCIe prices candidates with the compiled three-round solver and, when the
  platform's `solver` is `exact`, confirms accepted moves on the exact event
  calendar (`IncrementalScorer.has_screen`).  `moves.ResourceDirectedCandidates`
  adds a candidate family aimed at the host resources that bind on PCIe; it is
  an option, not the default.
* The wafer-scale platform defaults to the 4x4 mesh (16 ranks).

## Validation

* 147 unit tests: seeds are valid equal-capacity placements; the search
  never scores worse than its start; deterministic mode is reproducible and
  worker-independent; replica plans re-install bit-for-bit; naive pricing
  reaches the same objective values as incremental pricing; the floor is
  below every placement on brute-forced toy instances and below the kernel's
  advance on real profiles for all three platforms.
* Searched placements cannot be compared bit-for-bit with the frozen paper
  runs (those were wall-clock budgeted); the figure's data is reproduced by
  re-running the anytime protocol in `experiments/optimizer_ttq` (to be added).
