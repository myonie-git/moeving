# Artifact guide

MoEving is the artifact of *Beyond Token Balance: Chasing the Drifting
Optimum of Expert Placement in MoE Serving*.  This page maps the paper's
claims to the package, says what each part needs, and lists what is not
included.

## Components

| paper | package | needs | doc |
|---|---|---|---|
| §4.2 latency model of the MoE decode step (compute, dispatch/combine on NVLink, PCIe/NUMA and 2-D mesh) | `moeving.evaluator` | CPU (`numba` optional) | `docs/evaluator.md` |
| §4.3 placement search (warm start, incremental pricing, replicas, floor) | `moeving.optimizer` | CPU, many cores help | `docs/optimizer.md` |
| §4.2 calibration of a new GPU / machine / topology | `moeving.calib` (`moeving-calibrate`) | the GPU or machine being calibrated; Nsight for the PCIe phase | `docs/calib.md` |
| §5 serving runtime: drift-triggered refresh, certificate, layer-atomic switch; day replay | `moeving.runtime`, `experiments/e2e` | CPU | `docs/runtime.md` |
| §5 vLLM integration: placement install, replay runners, trace capture, online loop | `moeving.vllm_ext`, `vllm_ext/` | GPUs with vLLM 0.18.0 | `docs/vllm_ext.md` |
| §6 workloads | `moeving.data`, corpora on the Hub | disk (24 GB / 64 GB per corpus) | `docs/data.md` |

## Setting up

```
git clone https://github.com/myonie-git/moeving && cd moeving
python -m venv .venv && . .venv/bin/activate
pip install -e ".[fast,dev]"          # + [data] for the corpora, [vllm] for the GPU side
pytest -q                             # ~4 minutes; GPU-side tests skip without torch / vLLM
```

Python 3.10 or newer.  A base `pip install .` (NumPy only) also works: the
package imports without numba, torch, vLLM, SciPy, matplotlib or pandas, and
the compiled communication solvers fall back to their Python reference
(same numbers, much slower); a unit test keeps it that way.

The unit tests check every component against frozen numbers of the paper's
research stack (`tests/parity/` holds the exam-scale parity reports: two
platforms, 120 questions, 1,943 placements, all within 0.5 ns of the
recorded predictions).

## Reproducing the mechanisms without GPUs

* **Placement quality (§4.3):** `python -c "from moeving.optimizer import optimize; ..."` on any
  corpus window (see `docs/optimizer.md`); every packaged platform ships its
  calibrated profiles.
* **Runtime behaviour (§5, §6):** `experiments/e2e/run_e2e.py` replays a
  corpus through the modelled cluster with the paper's arms (`default`,
  `lpt_static`, `lpt_p*`, `ours_tv`, ...), audits every cell from its raw
  logs and aggregates the gains; a synthetic corpus runs in minutes
  (`--synthetic 400`), the paper's replay day needs the `qwen235b_oct1023`
  corpus and hours per cell on a multi-core host.

## Reproducing the hardware side

* **Calibration (§4.2):** `moeving-calibrate compute` on the target GPU
  produces the card profile the evaluator consumes; `fabric` and `topology`
  produce the platform JSON.  On an NVLink / NVSwitch machine
  `moeving-calibrate nvlink-box` runs both and writes the platform JSON in one
  resumable command.  A calibration run needs the machine idle.
* **Serving (§5):** `python -m moeving.vllm_ext.online` runs the refresh
  controller beside a live vLLM 0.18.0 engine and installs placements through
  vLLM's own expert-rearrangement path (see `docs/vllm_ext.md` for the
  protocol and the runners that time a placement window).  This needs an
  expert-parallel deployment (for example 4 or 8 GPUs); the package was
  exercised functionally on 4 x RTX 3090 with Qwen3-30B-A3B.

## What is not included

* The GPU harness that timed the paper's anchor steps (the paired-arm step
  exam and its grader); its grade tables are read by `experiments/e2e/plot_hw.py`.
* The gated third-party corpora (`MoE_trace_data`) and the raw per-prompt
  captures (they contain text); see `docs/data.md`.
* The wafer-scale simulator behind the mesh platform's ground truth; the
  evaluator's mesh model is included and calibrated against it.
