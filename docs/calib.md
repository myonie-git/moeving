# Calibration package

`moeving-calibrate` measures a platform once and writes the profiles the
evaluator loads.  Nothing in the chain is hand-edited: every number in a
profile comes from a measurement file, every threshold is a gate the run
either passes or stops at, and every output records what it was measured on.

```
pip install "moeving[calib]"          # scipy for the wave fit
```

The evaluator binds two things per platform (see `docs/evaluator.md`):

| piece | file | produced by |
|---|---|---|
| compute model `G` of one GPU | `profiles/cards/<card>.json` | `moeving-calibrate compute` |
| communication operator `Φ` of one machine | `profiles/platforms/<name>.json` | `moeving-calibrate fabric ...` or `topology ...` |

Seven cards ship (`a100`, `h100`, `h200`, `b200`, `rtx3090`, `rtx5090`,
`rtxpro6000`) and three platforms (`a100_sxm_8x`, `rtx3090_pcie_8x`,
`wafer_4x4_16`).  The paper's results use six of the cards; `h200` was
calibrated afterwards with the one-command chain of section 1, on a shared
machine (its receipt says what that changed).  `moeving-calibrate rebuild`
re-derives the card profiles from the raw measurements in `calib/data/ffn`
(see `calib/README.md`).

## Quick path: a whole NVLink / NVSwitch machine, `nvlink-box`

A new machine of this kind needs both pieces.  With every GPU idle, in the
serving image (or any environment with vLLM 0.18.0 and torch):

```
moeving-calibrate nvlink-box --out runs/h200box --card h200 --name h200_hgx_8x
```

| stage | what | stops when |
|---|---|---|
| receipt | cards, GPU link classes (`nvidia-smi topo -m`), NVLink link states, CPU, software stack | another compute process is on a visible card; the visible cards differ; fewer than three cards |
| smoke | the fused-kernel bench on a tiny matrix and a short all-to-all capture, about two minutes | either fails |
| fabric | three all-to-all captures on every card (section 2), plus one at 1024-4096 rows per edge that the fit never sees | a capture fails |
| compute | the compute campaign of one card (section 1), in `<out>/compute` | a campaign gate fails |
| recheck | one more capture after the campaign | the capture fails |
| platform | the endpoint fit; `<out>/<name>.json` | the fit fails |
| check | the platform loads and prices a synthetic step; the fitted lines against the two captures the fit did not see | the platform does not load or price |
| archive | `<out>.tar.gz` and its sha256 | |

The fabric stage comes first because it needs every card idle at once; the
campaign needs one.  State is in `<out>/box.json`: the same command again
continues after the last finished stage, and a capture that already exists is
not repeated.  `--only receipt,smoke` runs a five-minute visit that tells
whether the machine and the environment are ready, and leaves the rest
pending.  Every option of `compute` is accepted (`--device` picks the card the
campaign measures, among the visible ones).  On a shared machine the smoke
and fabric programs are watched on every visible card the way the campaign
watches its one card (section 1): another job stops the capture, the file is
not kept, and the same command later takes it again.

A campaign that stops after its last GPU stage (at the fit, the export or
the out-of-sample validation) has measured everything.  The capture after the
campaign is then taken before the command returns, so nothing that is left
needs the machine: the same command finishes the remaining stages wherever
the directory is copied, without a GPU.

`<out>/BOX_REPORT.md` is the summary.  `<out>/<name>.json` refers to
`compute/<card>.json` and `fabric/microcalibration_*.json` by relative path,
so the directory loads wherever it is copied:
`Platform.load("runs/h200box/h200_hgx_8x.json")`.

What the check stage reports and does not gate: the fitted endpoint lines
against the large-message capture.  The three fitted runs use 2-512 rows per
edge, where the measured time is mostly startup and the startup moves by tens
of percent between runs; the rate rests on the largest message.  A step of
4096-16384 tokens sends 512-2048 rows per edge, so the large-message capture
is where the fitted rate meets the sizes it is used at.

## 1. A new NVIDIA GPU: `compute`

Run on the machine with the GPU, inside the frozen serving image (vLLM 0.18.0,
torch 2.10, CUDA 12.8, Triton 3.6; built by `vllm_ext/container/build_sm80.sh`),
with the card idle and exclusively yours:

```
moeving-calibrate compute --out runs/h200 --python /opt/moe-compare/env-vllm/bin/python
```

`runs/h200/h200.json` is the card profile when every gate passed.  The run is
resumable: an interrupted campaign continues from the last finished stage.
What happens, in order:

| stage | what | gate |
|---|---|---|
| preflight | GPU identity, driver, clocks, power cap; other processes on the card, memory in use that no listed process explains | none allowed (`--allow-shared-gpu` records a warning instead) |
| settle | heat the card, sample the SM clock until it stays within 3 % | the soak the benches use = 1.5 × settle + 10 s |
| main | grid K × B, fine sweeps, ragged, resident cells, profiler subset, selector bands for 1/8/16/32 resident experts | no cell errors, bench finished (one cell that exceeds the card's memory is recorded and let through, see below) |
| ratio | the coalescing campaign: assignments-per-row ratio sweep at fixed (K, A), extreme-split probes, profiler subset | same |
| k64 | K = 48/64 anchors, replica-slot cells | same |
| tk6, tk6ratio, tk6k64 | the same three for the two top-k 6 shapes | same |
| dense | 118 tokens-per-expert points at K = 8 and 32, out of sample | same |
| recheck | the main cells measured again at the end | median drift ≤ 5 %, p90 ≤ 10 % |
| fit | pool, per-card wave fit | unstable cells ≤ 5 %, slow-clock cells excluded by the fit ≤ 5 % |
| export | scope decision (`k_max` 64 when the K=48/64 holdouts are within 12 %), compact profile | |
| validate | the dense sweep scored with the new profile | median ≤ 5 %, p90 ≤ 12 % (the seven shipped cards: 1.7–3.3 % / 4–10 %) |

A failed gate stops the run; `report.md` says which one and why, and
`<card>.unverified.json` keeps the profile for inspection.  Thresholds are
never relaxed automatically.  The same command again resumes: finished stages
are skipped, a bench retries only the cells it has not timed, and its gate
reads the latest launch.

Memory: the largest cell of the K = 64 matrix (131072 assignments on the
widest shape) does not fit a 24 GB card; the shipped RTX 3090 calibration
lacks exactly that cell.  A bench may therefore lose one cell to the card's
memory; the cell is listed in the gate record inside the profile.  Two or
more stop the run: the card cannot hold the matrix the scope claims.

Shapes: the seven expert geometries of the shipped calibrations are measured
by default (Qwen3-235B/30B, DeepSeek-V4 Flash/Pro at top-k 8 and 6, DeepSeek
V3/R1).  A model with another geometry needs its shape measured:
`--shape-spec mymoe:5120:1792:256:8 --main-shapes qwen235b,mymoe`.  The
evaluator matches a served model to a calibrated shape by
`(hidden, inter, top_k)`.

Cost: 30–60 minutes of GPU time per card (the B200 profile took 34 minutes).
Card ids are derived from the GPU name (`NVIDIA GeForce RTX 3090` →
`rtx3090`); pass `--card` to choose.

Which card: `--device N` is the N-th visible card, so `--device 5` alone and
`CUDA_VISIBLE_DEVICES=5` alone both measure the card `nvidia-smi` lists as 5.
The preflight, the clock probe and the benches all run on that one card: the
GPU programs are started with only it visible (`CUDA_DEVICE_ORDER=PCI_BUS_ID`
unless you set another order).

Shared machines: where no scheduler reserves a card, another user's job can
land on it in the middle of a campaign, so the campaign keeps watching the
card it measures.  Before every GPU stage the card must show no compute
process.  While a stage runs, `nvidia-smi` is asked every five seconds
(`--watch-interval`).  When another job appears, the stage's program is
stopped, the rows timed since the card was last seen clean are discarded,
and the run stops saying so; the same command later measures what is
missing.  `occupancy.jsonl` keeps every look (counts and memory, no process
ids, no paths), and the profile's provenance carries the totals under
`card_watch`, among them how often the campaign was interrupted and how many
other cards of the machine were busy.  In a container, start it with
`--pid=host`: `nvidia-smi` lists processes under the host's PIDs, which the
watch can only match to its own programs from the host's PID namespace;
without it the watch counts processes per card, and a second one is taken
for somebody else's.

Fast card, slow host: the repetitions of a cell are queued without waiting
for the GPU, so a timed window holds GPU time as long as the host queues
work faster than the card executes it.  Launching one fused-MoE call costs
the host 0.15-0.4 ms of Python; a small cell costs a fast card under 0.1 ms.
When the host is the slower side (a busy shared machine, a weak CPU), the
card waits inside the window and the window reads the host's launch time:
repeats split into two modes and the unstable-cells gate fails.  The bench
records both sides for every cell (`host_call_us`, `gpu_rep_us`), logs the
cells where the host is slower as `HOSTBOUND`, and stops within the first
minute when a quarter of them are.  `--host-lead auto` then queues more of
the protocol's own cache flush ahead of each window, enough that a
repetition (the flushes, the cell, its share of the clock keeper) holds
twice the host's launch time of GPU work.  A cell that already does is
measured exactly as without the option; for the padded cells the window,
and the cache state it starts from, are the same.  On the H200 the padded
small cells reproduced the fast mode of the unpadded repeats within 1 %.
The padding is kept to what the host needs because it lowers the duty
cycle: a power-capped card then holds a higher clock, and a padded cell of
half a millisecond read 1-3 % faster than unpadded.  A denser clock keeper
(`--heat-every 1`) also hides the host, but its matmuls push the card into
the power cap and every cell read 4-8 % slow.  The six cards of the paper
were measured without the option (their hosts kept ahead of the cards); the
H200 needed it on both of its hosts, busy and quiet (the host launches a
call in 0.3 ms, the card's smallest repetition queues 0.3 ms of work).  In
a Python 3.10 environment with the same vLLM, torch and Triton, outside the
container, one shape's main matrix on the H200 came out within 0.6 % (median)
of the frozen image's, which is the spread of two runs in the same image.

Which interpreter: `--python` runs the GPU programs; it needs vLLM, torch and
Triton.  From a source checkout the package is put on its `PYTHONPATH`, so
it does not have to be installed there; an installed copy must be installed
in that interpreter too.  The interpreter that runs `moeving-calibrate`
itself fits the measurements and needs SciPy; the command checks this before
it measures anything.  An image built from `vllm_ext/container` carries
SciPy; an environment that only has vLLM may not (`pip install scipy` there,
or run the command from another interpreter with `--python` pointing at it).

Boundaries: the compute model is the vLLM 0.18 fused MoE Triton kernel.  A
GPU that cannot run that image (a new CUDA architecture needing a rebuilt
image, or a non-NVIDIA accelerator) is outside this chain.

### Occupancy identifiability

Each config band's wave time is fitted together with a discrete occupancy
(resident CTAs per SM).  When every measured cell of a band lies inside the
first wave, the occupancy hypotheses fit the cells equally well: their costs
agree to floating-point noise, and which one wins would depend on the CPU's
rounding.  The fitter therefore takes the smallest tied occupancy and marks
the band `occupancy_identified: false` (in the fit block and in the exported
profile).  The uniform fit cells predict identically under every tied
hypothesis; the ragged, ratio and resident holdout tables of such a shape do
depend on the choice, and are reported, not used to choose (they stay
holdouts).  The packaged profiles keep the research fits' choice in those
bands, which is why a fresh fit is compared with them on identified bands
only.  Measuring a band beyond its first wave (larger token counts) is what
identifies it.

## 2. A new machine of a known kind: `fabric`

### NVLink / NVSwitch boxes

```
torchrun --standalone --nproc_per_node=8 -m moeving.calib.fabric.nvlink_capture --output run1.json
# repeat for run2.json, run3.json (three independent runs are what the shipped A100 model uses)
moeving-calibrate fabric nvlink --calibration run1.json run2.json run3.json \
    --card a100 --card-profile cards/a100.json --name my_a100_box --output my_a100_box.json
```

The capture times uniform and receive-hot all-to-all matrices with CUDA
events; the fit is the evaluator's own endpoint-model fit (slope = 1 /
endpoint rate, startup = median residual), written inline into the platform
JSON with the raw files' checksums.  Any rank count ≥ 3 works (receive-hot
needs three ranks; `--uniform-only` for two).

### PCIe boxes (host-staged traffic)

```
moeving-calibrate fabric numa --output numa.json          # host domains -> CUDA_VISIBLE_DEVICES order
export CUDA_VISIBLE_DEVICES=$(moeving-calibrate fabric numa --print-only)
moeving-calibrate fabric pcie-capture --nsys-command cap --world 8 --node-by-rank 0,0,0,0,1,1,1,1
#   prints the `nsys profile ... <this python> -m torch.distributed.run ...` line (run it from the
#   environment that has torch and NCCL); nsys writes cap.sqlite next to cap.nsys-rep
moeving-calibrate fabric pcie-extract --sqlite cap.sqlite --capture cap.json --output cases.json
moeving-calibrate fabric pcie --cases cases.json --numa numa.json \
    --card rtx3090 --card-profile cards/rtx3090.json --name my_pcie_box --output my_pcie_box.json
```

The capture runs balanced, receive-hot, send-hot, intra/cross-domain and
staggered-release scenarios under Nsight (the chain was exercised end to end
on a local 8x RTX 3090 host: capture, SQLite export, extraction, fit); the extractor takes the
`ncclDevKernel_SendRecv` envelope of every rank through the NVTX ranges and
CUDA correlation ids; the fit is the deterministic log-grid search of the
shared host-staging rate (the shipped 19.183 B/ns is reproduced bit for bit
from `calib/data/pcie_rtx3090`).  Any rank and domain count works.

## 3. A new topology: `topology`

A platform the evaluator has never seen is a resource graph: which resources
every source/destination pair crosses, in which physical-input group each is
arbitrated, and the capacities.  The whole-path fluid solvers run on any such
graph (`kind: resource_graph_wpf`).

```
moeving-calibrate topology graph host_staging --world 8 --node-by-rank 0,0,0,0,1,1,1,1 --output g.json
moeving-calibrate topology graph mesh2d --rows 4 --cols 8 --link-bytes-per-ns 160 --output g.json
moeving-calibrate topology graph endpoint --world 16 --with-fabric --output g.json
moeving-calibrate topology export --platform rtx3090_pcie_8x --output g.json     # a packaged binding as JSON
```

Capacities left unset (`null`) are *classes to fit*.  Measure phases on the
machine (`fabric pcie-capture` + `pcie-extract` produce the same phase-cases
file for any interconnect), then:

```
moeving-calibrate topology fit --graph g.json --cases cases.json --output g_fitted.json --report fit.json
moeving-calibrate topology validate --graph g_fitted.json --cases cases.json
moeving-calibrate topology platform --graph g_fitted.json --card a100 --card-profile cards/a100.json \
    --name my_box --output my_box.json
```

The fitter runs the same grid search per unknown class, cycling over classes
until none moves, and reports for each class whether the cases pin it from
both sides; a class the cases never saturate is reported as a one-sided bound
(the smallest capacity consistent with the data) and the command exits with
status 3 so a script cannot silently accept it.  `Platform.load("my_box.json")`
then evaluates and optimizes placements on the new machine; the packaged PCIe
and mesh bindings, exported and re-imported through this path, score and
price moves identically (`tests/unit/test_platform_graph.py`).

Boundaries: fixed-path fluid sharing (equal share per physical input).
Adaptive routing, packet-level congestion, and collectives other than the
MoE all-to-all are not modelled.

## Provenance

Every profile and platform JSON carries: the software stack seen by the bench
interpreter, the container image digest when the environment declares one
(`MOEVING_IMAGE_DIGEST` or `/etc/moeving-image`), a hashed host token, the
GPU identity from `nvidia-smi`, the sha256 of every input file, the campaign
stages and gates, and the validation statistics.  A fabric capture also
records the link class joining every GPU pair and the `NCCL_*` settings it ran
under.  No hostnames, addresses or rental identities are recorded; a card's
serial id is reduced to a token, command lines keep file names without their
directories, and other users' processes are counted, not listed.
