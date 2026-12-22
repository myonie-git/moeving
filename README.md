<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-clean-dark.png">
    <img src="docs/assets/logo-clean-light.png" alt="MoEving" width="850">
  </picture>
</p>

# MoEving

[![CI](https://github.com/myonie-git/moeving/actions/workflows/ci.yml/badge.svg)](https://github.com/myonie-git/moeving/actions/workflows/ci.yml)

Chasing the drifting optimum of expert placement in MoE serving.

Yicheng Xing<sup>1</sup>, Xiayi Wang<sup>2</sup>, Dahu Feng<sup>1</sup>,
Jianan Zhang<sup>2</sup>, Yuping Zhao<sup>2</sup>, Rong Zhao<sup>1</sup><br>
<sup>1</sup> Tsinghua University, <sup>2</sup> Peking University

MoEving is the artifact of the paper *Beyond Token Balance: Chasing the
Drifting Optimum of Expert Placement in MoE Serving*.  It is being assembled
component by component:

| Component | Package | Status |
|---|---|---|
| Placement evaluator | `moeving.evaluator` | assembled; number-preserving against the frozen paper stack (see `docs/evaluator.md`) |
| Placement optimizer | `moeving.optimizer` | assembled; one search for all three platforms, deterministic mode, replica phase, global-swap baseline (see `docs/optimizer.md`) |
| Calibration package | `moeving.calib` (`moeving-calibrate`), raw data in `calib/` | done |
| Serving runtime | `moeving.runtime` | assembled; refresh controller (drift trigger, warm-started search, certificate, layer-atomic switch), token-balance baseline, dynamic routing, day replay (see `docs/runtime.md`) |
| vLLM extensions | `moeving.vllm_ext`, recipes in `vllm_ext/` | assembled; placement install through vLLM 0.18.0's own EPLB path, replay runners, trace capture, online refresh loop (see `docs/vllm_ext.md`) |
| Routing-trace datasets | `moeving.data`, corpora on Hugging Face | tooling assembled; the paper's two Qwen3-235B corpora are packed and verified, upload pending (see `docs/data.md`) |

## Install

```bash
pip install -e ".[fast,dev]"      # fast = numba (recommended), dev = pytest, ruff, scipy, matplotlib, pandas
pytest -q                         # ~4 minutes; GPU-side tests skip without torch / vLLM
```

The base package needs only NumPy.  Without the `fast` extra the PCIe and
mesh communication models run on their Python reference implementation,
which gives the same numbers one to two orders of magnitude slower.  `[data]`
adds the corpus downloader, `[vllm]` pins vLLM 0.18.0 for the serving side.

## Optimize a placement

```python
from moeving.optimizer import optimize
plan = optimize(platform, "qwen235b", trace, start=trace.block_owner_baseline(), budget_s=5.0, workers=16, replicas=2)
plan.owners, plan.hosts, plan.routes, plan.predicted_ns
```

## Evaluate a placement

```python
import numpy as np
from moeving.evaluator import Platform, RoutedStepTrace

platform = Platform.load("a100_sxm_8x")
spec = platform.model_spec("qwen235b")
routes = np.load("step.npy")                       # [layers, tokens, top_k] expert ids
trace = RoutedStepTrace(routes, num_experts=spec.num_experts, world_size=8)
print(platform.score("qwen235b", trace, trace.block_owner_baseline()))   # predicted step MoE-path latency, ns
```

See `docs/evaluator.md` for the module map, the packaged platforms and the
parity evidence.

## Serve with placement refresh

```
pip install -e ".[vllm]"                                   # vllm==0.18.0, unmodified
python -m moeving.vllm_ext.online --model-dir M --platform a100_sxm_8x --model qwen235b \
    --prompts prompts.jsonl --workdir runs/online --world-size 8 --policy ours
```

The refresh controller (`moeving.runtime.Controller`) watches the served
expert distribution, fires on drift, warm-starts a search from the placement
in service, certifies the candidate against the incumbent and switches only
the layers that gain; the vLLM worker extension installs the new placement
through vLLM's own expert-rearrangement path.  See `docs/runtime.md` and
`docs/vllm_ext.md`.

## Replay a served day

```
pip install -e ".[data]"
python -m moeving.data.fetch --repo <owner>/moe-routing-traces --name qwen235b_oct1023 --out data/corpora
python experiments/e2e/run_e2e.py --corpus data/corpora/qwen235b_oct1023 --batches 4096 --arms default lpt_static ours_tv
```

The corpora hold expert ids and request metadata only (no text); see
`docs/data.md` for the format and `docs/artifact.md` for the map from the
paper's claims to the package.

## Calibrate a new platform

```
moeving-calibrate nvlink-box --out runs/h200box --card h200 --name h200_hgx_8x             # a whole NVLink machine -> platform JSON
moeving-calibrate compute --out runs/h200 --python /opt/moe-compare/env-vllm/bin/python   # a new GPU -> card profile
moeving-calibrate fabric nvlink ...   |   fabric pcie ...                                   # a new machine -> platform JSON
moeving-calibrate topology graph ... / fit ... / platform ...                              # a new interconnect topology
```

One command per case, gates instead of hand review, provenance in every
output; see `docs/calib.md`.

## Citation

```bibtex
@misc{xing2026beyond,
  title  = {Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving},
  author = {Xing, Yicheng and Wang, Xiayi and Feng, Dahu and Zhang, Jianan and Zhao, Yuping and Zhao, Rong},
  year   = {2026},
  url    = {https://github.com/myonie-git/moeving}
}
```

## License

Apache-2.0.
