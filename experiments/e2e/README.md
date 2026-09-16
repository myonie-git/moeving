# End-to-end replay

The runtime's evaluation instrument: re-serve a request corpus through a
modelled MoE cluster, with the refresh controller of `moeving.runtime`
watching the served routes, and compare the placement arms on the frozen
scorer.  Everything here is the model of the MoE decode step (dispatch,
expert compute, combine of every layer); nothing is GPU timing.  The
hardware check of the modelled gains is the anchor lane:
`moeving.runtime.anchors` exports served steps, and the paper's paired-arm
step exam times them (that GPU harness is not in this package yet; see
`docs/runtime.md`).

## Quick start (no data needed)

```bash
pip install -e ".[fast,dev]"
python experiments/e2e/run_e2e.py --synthetic 400 --model qwen235b --platform a100_sxm_8x \
    --batches 64 --arms default lpt_static lpt_p128 ours_tv --theta 0.10 \
    --search-spl 0.05 --replica-spl 0.02 --extra-slots 1 --search-workers 8 --control-workers 8 \
    --tv-window 64 --history-window 4 --history-stride 4 --results results/smoke
python experiments/e2e/analyze_e2e.py results/smoke --out results/smoke/analysis.json
```

The synthetic corpus rotates a hot expert set every `--synthetic-drift`
requests; it exercises the machinery, not the paper's numbers.

## A real corpus

Write your served routes with `moeving.runtime.corpus.write_corpus` (one
`(fields, routes[g, L, K])` pair per request in arrival order; see
`docs/runtime.md`), then:

```bash
python experiments/e2e/run_e2e.py --corpus /data/corpora/oct --begin 0 --end 40115 \
    --batches 4096 16384 --arms default lpt_static lpt_p256 ours_tv --theta 0.16 \
    --search-spl 3.56 --replica-spl 0.5 --extra-slots 2 --search-workers 32 --control-workers 32 \
    --jobs 4 --results results/main
python experiments/e2e/analyze_e2e.py results/main --out results/main/analysis.json
```

Those are the campaign's settings (theta 0.16, window 256 steps = 16
snapshots x stride 16, 3.56 s per layer of process clock, replicas 2 extra
slots per rank, 50 B/ns migration contract).  The provisioning window of
the initial deployments is the first `--train-requests` requests of the
slice sampled to `batch` tokens, or `--train-window window.npz`
(`routes[L, X, K]`, `homes[X]`) for a window of the previous service period.

## Arms

| arm | initial deployment | refresh |
|---|---|---|
| `default` | block placement | none |
| `lpt_static` | token balance (LPT = vLLM EPLB at zero replicas) on the provisioning window | none |
| `lpt_tv`, `lpt_p256`, `lpt_p128`, `lpt_p64` | token balance | drift-triggered / periodic reset to token balance of the window |
| `ours_static` | searched (warm from block, replicas) | none |
| `ours_tv`, `ours_p256`, `ours_p128`, `ours_p64` | searched | drift-triggered / periodic warm search + certificate + layer-atomic switch |
| `ours_cold_tv` | searched | drift-triggered cold search (from block) |
| `block_tv` | block placement | drift-triggered warm search |

A cell (`<tag>_<platform>_x<batch>_<arm>[_th<theta>]`) writes
`COMPLETE.json` (task, summary, audit, provenance), `attempt_*/raw/*.jsonl.gz`
(steps, admissions, dispatches, completions, refreshes, optimization) and
`attempt_*/deployments/*.npz` (every deployment in service, by fingerprint).
Re-running a finished cell with the same task is a no-op; a different task
under the same id is refused.

## Reading the numbers

`analyze_e2e.py` prints per cell the summed modelled service time, the
install stalls, installs, migrated bytes and search CPU, and per batch the
gain of every arm over `default` as a ratio of summed raw step times
(`gain_pct`), the same including install stalls (`gain_pct_with_install`),
the gain over the saturated steps only (`saturated_gain_pct*`, the
steady-state number) and paired per-step ratio percentiles.  Arms are
paired by step index because all cells of a batch share the FIFO admission
sequence.

Scripts:

* `plot_e2e.py` — in-model bar figure from `analysis.json` (stalls re-priced at a chosen bandwidth);
* `window_stats.py` — best / typical fixed-length window of a replay (gain over default and over a static arm, installs inside the window priced per install);
* `plot_hw.py`, `gap_stats.py` — hardware summary figure and per-anchor gap statistics from the GPU lane's `GRADES.csv`.

## Anchors for GPU timing

```python
from moeving.runtime.anchors import export_anchors
from moeving.runtime.serving_cache import CachedStepScorer
from moeving.runtime.corpus import Corpus
from moeving.evaluator import Platform

corpus = Corpus.open("/data/corpora/oct").subset(range(0, 40115))
scorer = CachedStepScorer(Platform.load("a100_sxm_8x"), "qwen235b")
export_anchors({"OURS": "results/main/e2e_a100_sxm_8x_x4096_ours_tv_th0.16",
                "TOKEN_LPT": "results/main/e2e_a100_sxm_8x_x4096_lpt_static"},
               "OURS", corpus, scorer, "anchors/a100_x4096", batch=4096, world_size=8, n_anchors=6)
```

Each anchor directory holds the step's routes in the bench layout, every
arm's deployment and destination table, the served window that provisioned
the reference arm and the scorer's predictions; `retarget_anchors` builds
anchors for another platform from offline-searched deployments on the same
windows.  The paired-arm step exam of the paper's GPU lane times them
(not yet part of this package); `plot_hw.py` and `gap_stats.py` read its
`GRADES.csv`.
