# The serving runtime

`moeving.runtime` is the paper's §5: a placement in service, a controller
that refreshes it when the routed traffic drifts, and the replay that
evaluates the controller on recorded requests.  It is pure CPU code on top
of the evaluator and the optimizer; the vLLM side (`moeving.vllm_ext`)
installs what the controller decides.

```
corpus (routed requests)  ──►  ReplayEngine  ──►  raw logs, summary, audit
                                  │  ▲
                        observe / should_fire / propose / commit
                                  ▼  │
                               Controller ── optimize() on the served window
                                  │
                              Deployment (owners, copies, fractions) ── vLLM physical map
```

| module | what it holds |
|---|---|
| `deployment` | `Deployment` (owners `[L,E]`, resident copies `[L,E,W]`, routing fractions `[L,E,W,W]`), vLLM physical maps, the migration ledger |
| `controller` | `RefreshConfig`, `Controller`, `Candidate`: trigger, warm search, certificate, layer-atomic switch, search delay |
| `baseline` | `lpt_owners`: equal-capacity LPT = vLLM's EPLB at zero replicas |
| `dynamic_routing`, `dynamic_routing_fast` | per-step routing of replicated experts (NumPy reference and numba twin), lowering to counts/traffic |
| `serving_cache` | `CachedStepScorer`: the frozen scorer with per-rank and per-layer caches; `rank_loads` admission proxy |
| `corpus` | `Corpus` (on-disk request corpus), `write_corpus`, synthetic corpora, the admission predictor |
| `replay` | `ReplayConfig`, `ReplayEngine`, raw JSONL logs |
| `audit` | `audit_replay`: re-derive a replay from its raw logs and check every invariant |
| `anchors` | export served steps for GPU timing, retarget them to other platforms |
| `anticipate` | semantic level: arriving-mix tracker and token reweighting |
| `search_job` | one controller search in a separate process (for the online loop, `python -m moeving.vllm_ext.online`; see `docs/vllm_ext.md`) |

## Quick start

```python
from moeving.evaluator import Platform
from moeving.runtime import Controller, Deployment, RefreshConfig
from moeving.runtime.corpus import synthetic_corpus
from moeving.runtime.replay import ReplayConfig, run_replay
from moeving.runtime.serving_cache import CachedStepScorer
from moeving.runtime.audit import audit_replay

platform = Platform.load("a100_sxm_8x")
spec = platform.model_spec("qwen235b")
corpus = synthetic_corpus(400, num_layers=spec.num_layers, num_experts=spec.num_experts,
                          top_k=spec.top_k, world_size=8, drift_period=60)
scorer = CachedStepScorer(platform, "qwen235b")
controller = Controller(platform, "qwen235b", Deployment.block(spec.num_layers, spec.num_experts, 8),
                        RefreshConfig(tv_threshold=0.10, tv_window_steps=64, history_window_steps=4,
                                      history_stride_steps=4, search_seconds_per_layer=0.05,
                                      search_workers=8, control_workers=8))
result = run_replay(corpus, scorer, [controller], config=ReplayConfig(home_seat_caps=[8] * 8))
print(result.summary["aggregate_cluster_service_time_ns"], result.summary["installs"])
audit_replay(result, corpus)
```

`experiments/e2e/` wraps this into the paper's arms (`run_e2e.py`), the
aggregation (`analyze_e2e.py`) and the figures; see its README.

## Deployments

A `Deployment` is what a cluster has in service: the owner rank of every
expert per layer, the resident copies (owners plus replicas, at most
`max_slots_per_rank` per rank) and, for replicated experts, the static
routing fractions per home rank.  Constructors: `Deployment.block` (the
default contiguous placement), `single_copy(owners, W, extra_slots)`,
`with_hosts(owners, hosts, max_slots)`.  `replace_layers` builds the
layer-atomic mix of two deployments.  `physical_map` / `from_physical_map`
convert zero-replica deployments to vLLM's `physical_to_logical` table.
`save` / `load` use npz.

`migration_ledger(old, new, expert_bytes, bw_bytes_per_ns=50.0)` prices an
install as the bytes every rank must receive for its new residents, moved in
parallel, bottlenecked at the busiest endpoint (`duration_ns =
busiest endpoint bytes / bw + startup`).  A copy that stays resident costs
nothing even if it becomes the owner.  `expert_bytes_by_layer(model)` reads
the expert weight bytes from the model spec's GEMM programs.

## The controller

`Controller(platform, model, deployment, RefreshConfig(...))` runs beside an
engine.  The engine calls, after every served step,
`controller.observe(routes_lxk, home_x, end_ns=now)`; then
`reasons = controller.should_fire()`; when nonempty and no refresh is in
flight, `candidate = controller.propose(reasons=reasons)`; and, once the
candidate is ready and installed, `controller.commit(candidate)`.
`Controller.step(...)` does all four inline.

Every parameter the paper leaves open is a `RefreshConfig` field with the
value the end-to-end campaign used:

| field | default | paper |
|---|---|---|
| `trigger` | `tv` | drift-triggered refresh (`none`, `periodic`, `periodic_tv` also) |
| `tv_threshold` | 0.16 | theta: half the mean per-layer L1 distance between the recent window's expert distribution and the provisioning reference (0.08 in the sensitivity run) |
| `tv_window_steps` | 256 | steps in the recent window |
| `history_window_steps`, `history_stride_steps` | 16, 16 | served history handed to the search: 16 step snapshots, one every 16 steps |
| `max_training_tokens` | 4096 | whole-token sample of that history (layers, top-k and home kept together) |
| `search_input` | `history_sample` | or `last_step`: search on the last served step only |
| `search_mode` | `warm` | start the search from the placement in service (`cold`: from block; `lpt`: token balance of the window) |
| `search_seconds_per_layer`, `search_clock`, `search_workers` | 3.56, `process`, 32 | the optimizer's per-layer budget |
| `control_workers` | 32 | CPUs the search delay is modelled on: LPT schedule of the per-layer seconds plus the serial overhead measured in `propose` |
| `lpt_seed` | true | the window's token-balanced placement joins the seed portfolio |
| `replica_seconds_per_layer`, `extra_slots_per_rank` | 0.5, 0 | replica search (the campaign used 2 extra slots; vLLM installs need 0) |
| `kappa_pct` | 0 | certificate: install only if the candidate's predicted gain on the fire-time window is at least kappa (0 = incumbent retention) |
| `layer_atomic`, `layer_kappa_pct` | true, 0 | switch only the layers that gain (layers are independent under the settled schedule) |
| `migration_bw_bytes_per_ns`, `migration_startup_ns` | 50, 0 | the migration contract (A100 measured 180 B/ns) |
| `anticipate_weight` | 0 | semantic level: blend the arriving mix into the search window (see `anticipate`) |

`propose` prices the incumbent and the candidate on the same fire-time
window (`score_deployment`), builds the layer-atomic mix, applies the
certificate, prices the install with the migration ledger, and returns a
`Candidate` with `accepted`, `gain_pct`, `layers_switched`,
`ready_delay_ns` (the modelled search delay), `install_duration_ns`,
`migrated_bytes`, the fire-time `reference` distribution and a `ledger`
dict with every intermediate number.  `commit` takes an accepted candidate
into service (`version += 1`) and, accepted or not, makes the fire-time
window the new reference, so the trigger does not fire again until the
traffic drifts from there.

`export_window` / `Controller.from_window` move a controller's state to a
file so `python -m moeving.runtime.search_job` can search in another process
(the online loop does this to keep the optimizer's worker pool away from
CUDA state).

## Per-step routing and pricing

A replicated expert needs a destination for every assignment at every step.
`route_step` (NumPy) and `dynamic_routing_fast.lower_dynamic` (numba,
bit-identical) apply the runtime's rule: single-copy experts to their
owner; replicated experts heaviest first, each assignment to the
least-loaded resident copy, the token's home rank on ties.  The same table
drives the replay, the offline certificate and the GPU anchors, so all three
price one assignment.  `dest_from_fractions` is the static alternative (a
split table honoured in arrival order) used when a deployment's fractions
are to be applied verbatim.

`CachedStepScorer(platform, model).score(routes_lxk, home_x, deployment)`
is the frozen scorer's step latency, equal to
`controller.score_deployment(...)[0]` on every packaged platform (NVLink
endpoint model, PCIe/NUMA and mesh port-fluid models), with two caches: the
per-rank core time keyed by the multiset of positive expert counts, the
received rows and the resident slots; and the per-layer advance keyed by
the traffic matrix and the core tuple.  Under the settled schedule the step
cost is the sum of the layer advances, so repeated layer patterns are priced
once.

## Corpora

A corpus is the routing record of a served workload: for every request in
arrival order, the expert ids of its decode tokens at every MoE layer.  No
text is stored.  Write one from your own capture with

```python
from moeving.runtime.corpus import write_corpus

def requests():
    for req in my_capture:                      # in arrival order
        yield {"uid": req.id, "ts": req.arrival_s, "ptc": req.prompt_tokens,
               "first": req.turn == 0, "turn": req.turn}, req.routes_tlk   # uint8 [g, L, K]

write_corpus("/data/corpora/oct", requests(), num_layers=94, num_experts=128, top_k=8)
```

and open it with `Corpus.open(root, world_size=8)`.  A request's home rank
is its chronological row modulo the world size; `subset` keeps the homes of
the full corpus so any slice replays like the original.  `corpus.routes(ids,
positions)` returns the `[L, n, K]` step routes the engine serves.  The
gated `MoE_trace_data` corpora of the paper are not redistributed; the
format is documented so the campaign can be repeated on any capture
(`moeving.vllm_ext` records routes from vLLM).

`synthetic_corpus` builds a drifting synthetic corpus for tests and smoke
runs.  `fit_aggregate_profiles` / `CausalPredictor` give the multi-cluster
dispatcher a pre-admission expert distribution per request (by prompt-length
bin and first/later turn); the single-cluster campaign used the `fifo`
policy and needs no predictor.

## The replay

`ReplayEngine(corpus, scorer, controllers, config=ReplayConfig(...))`
re-serves the corpus through `n_clusters` clusters.  Contract:

* the workload is a finite saturated backlog: a bounded visible queue
  (`max_queue`) of the next requests, admitted when a seat of their home rank
  frees (`home_seat_caps`, batch / W per home); source timestamps are not a
  clock;
* a step serves one decode token of every live request of a cluster and
  lasts what the scorer prices for the routed step under the deployment in
  service; the dispatcher's own decision time can be charged
  (`charge_dispatch_time`) or a fixed `dispatch_delay_ns`;
* after each step the cluster's controller observes it; when the trigger
  fires and no refresh is in flight the controller proposes; the candidate
  becomes ready after `ready_delay_ns` and is installed at the next step
  boundary as a blocking stall of `install_duration_ns` (zero for a retained
  incumbent), then committed; a candidate still pending when the cluster runs
  out of work is discarded;
* multi-cluster dispatch policies `load`, `affinity`, `affinity_load` use the
  predictor's pre-admission distributions and each cluster's routing
  fractions (`rank_loads`) to place requests.

Raw logs (`raw_factory=RawDirectory(path)` writes gzip JSONL; without it the
rows stay in memory): `steps` (one row per step with request ids, positions,
homes, counts, duration, deployment fingerprint and version, drift before
the step), `admissions`, `dispatches`, `completions`, `refreshes`
(`search_start`, `trigger_blocked`, `install_start`, `install_complete`,
`search_discarded`) and `optimization` (the candidate ledgers).  The summary
(`moeving-replay-v1`) carries the totals (`aggregate_cluster_service_time_ns`,
`install_time_ns`, `fleet_drain_time_ns`, `migrated_bytes`, `searches`,
`installs`, `retained_incumbents`, `mapping_versions`), the configs and
`metric_scope: "modeled MoE decode on the frozen scorer; not GPU timing"`.

`audit_replay(result, corpus)` re-derives everything from the raw rows: each
request admitted once and completed on its cluster, seats never over
committed, every token served once in order, steps of one cluster never
overlapping, recorded counts equal to the corpus routes, searches causal,
installs after readiness and outside steps, and the summary totals equal to
the recomputed sums.  The end-to-end driver runs it on every cell.

## Anchors

`export_anchors(cells, reference, corpus, scorer, out, batch=..., world_size=...)`
takes a few saturated steps of the reference cell, pairs them with the
deployment every other arm had in service at the same step (all cells of a
batch share the FIFO admission sequence) and writes, per anchor, the routes
in the GPU bench layout (`trace_step.npy [1, X, L, K]`, tokens sorted by
home, X/W per home, short steps topped up from the following steps), the
arms' owners/hosts/destination tables, the served window that provisioned
the reference deployment, the window's token-balance placement and the
scorer's predictions.  `retarget_anchors` builds anchors for another
platform from deployments searched offline on the same windows.  The anchors are timed by the paper's paired-arm step exam (the
research tree's `bench_model_scale_paired` harness and its grader, which
write `GRADES.csv`); that harness is not part of this package yet and is
planned with the experiments component.  `experiments/e2e/plot_hw.py` and
`gap_stats.py` read its grade tables.  The serving-side hardware checks that
ship now are the vLLM runners (`docs/vllm_ext.md`).

## What differs from the paper campaign code

The replay is a port of the campaign's engine with the refresh logic moved
into `Controller`; the numbers it produces follow the same contracts.
Differences a reader of the campaign logs should know:

* `mapping_version` counts installed changes only; a retained incumbent
  (certificate rejection) is logged as an `install_start`/`install_complete`
  pair with `accepted: false`, zero duration and zero bytes, and still
  resets the trigger reference (the campaign counted it as a version);
* search ids in the raw logs are replay-wide (`trigger_id`), the
  controller's own counter is `controller_trigger_id`;
* the periodic trigger counts steps (`periodic_interval_steps`); the
  campaign's nanosecond periodic interval is not ported;
* the search seed is `seed + cluster * 1000003 + searches * 9176` as in the
  campaign; the optimizer is `moeving.optimizer.optimize`, so plans are not
  bit-identical to the campaign's research-tree optimizer;
* the corpus format is new (`moeving-corpus-v1`, one routes file, request
  rows with offsets) and homes are `row % world_size` as before.

## Tests

```
pytest tests/unit/test_runtime_core.py tests/unit/test_runtime_corpus.py \
       tests/unit/test_runtime_replay.py tests/unit/test_runtime_anchors.py
```

The replay tests check the cached scorer against `score_deployment` on the
toy platform and on the three packaged platforms, the compiled routing
against the NumPy reference and the evaluator's placement state, and run
audited replays (single cluster, two clusters with placement-aware
admission, certificate rejections).
