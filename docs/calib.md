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

Six cards ship (`a100`, `h100`, `b200`, `rtx3090`, `rtx5090`, `rtxpro6000`)
and three platforms (`a100_sxm_8x`, `rtx3090_pcie_8x`, `wafer_4x4_16`).
`moeving-calibrate rebuild` re-derives the six card profiles from the raw
measurements in `calib/data/ffn` (see `calib/README.md`).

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
| preflight | GPU identity, driver, clocks, power cap; other processes on the card | none allowed (`--allow-shared-gpu` records a warning instead) |
| settle | heat the card, sample the SM clock until it stays within 3 % | the soak the benches use = 1.5 × settle + 10 s |
| main | grid K × B, fine sweeps, ragged, resident cells, profiler subset, selector bands for 1/8/16/32 resident experts | no cell errors, bench finished |
| ratio | the coalescing campaign: assignments-per-row ratio sweep at fixed (K, A), extreme-split probes, profiler subset | same |
| k64 | K = 48/64 anchors, replica-slot cells | same |
| tk6, tk6ratio, tk6k64 | the same three for the two top-k 6 shapes | same |
| dense | 118 tokens-per-expert points at K = 8 and 32, out of sample | same |
| recheck | the main cells measured again at the end | median drift ≤ 5 %, p90 ≤ 10 % |
| fit | pool, per-card wave fit | unstable cells ≤ 5 %, slow-clock cells excluded by the fit ≤ 5 % |
| export | scope decision (`k_max` 64 when the K=48/64 holdouts are within 12 %), compact profile | |
| validate | the dense sweep scored with the new profile | median ≤ 5 %, p90 ≤ 12 % (the six shipped cards: 1.7–3.3 % / 4–10 %) |

A failed gate stops the run; `report.md` says which one and why, and
`<card>.unverified.json` keeps the profile for inspection.  Thresholds are
never relaxed automatically.

Shapes: the seven expert geometries of the shipped calibrations are measured
by default (Qwen3-235B/30B, DeepSeek-V4 Flash/Pro at top-k 8 and 6, DeepSeek
V3/R1).  A model with another geometry needs its shape measured:
`--shape-spec mymoe:5120:1792:256:8 --main-shapes qwen235b,mymoe`.  The
evaluator matches a served model to a calibrated shape by
`(hidden, inter, top_k)`.

Cost: 30–60 minutes of GPU time per card (the B200 profile took 34 minutes).
Card ids are derived from the GPU name (`NVIDIA GeForce RTX 3090` →
`rtx3090`); pass `--card` to choose.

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
stages and gates, and the validation statistics.  No hostnames, addresses or
rental identities are recorded.
