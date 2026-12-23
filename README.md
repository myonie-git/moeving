<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-clean-dark.png">
    <img src="docs/assets/logo-clean-light.png" alt="MoEving" width="850">
  </picture>
</p>

[![CI](https://github.com/myonie-git/moeving/actions/workflows/ci.yml/badge.svg)](https://github.com/myonie-git/moeving/actions/workflows/ci.yml)

Code for the paper [Beyond Token Balance: Chasing the Drifting Optimum of
Expert Placement in MoE Serving](https://arxiv.org/abs/2612.37069).

Yicheng Xing<sup>1</sup>, Xiayi Wang<sup>2</sup>, Dahu Feng<sup>1</sup>,
Jianan Zhang<sup>2</sup>, Yuping Zhao<sup>2</sup>, Rong Zhao<sup>1</sup><br>
<sup>1</sup> Tsinghua University, <sup>2</sup> Peking University

MoEving decides which GPU holds which expert when serving a Mixture-of-Experts
model. It has three parts:

- **Evaluator**: predicts the latency of an expert placement on your hardware.
- **Optimizer**: searches for a placement with low predicted latency.
- **Runtime**: watches the workload in vLLM and updates the placement when it drifts.

## Install

```bash
git clone https://github.com/myonie-git/moeving && cd moeving
pip install -e ".[fast]"
```

Python 3.10 or newer. The evaluator and the optimizer run on CPU.

## Quick start

```python
import numpy as np
from moeving.evaluator import Platform, RoutedStepTrace
from moeving.optimizer import optimize

# The experts each token is routed to: [layers, tokens, top_k]. Random here; use your own.
rng = np.random.default_rng(0)
scores = rng.gumbel(size=(94, 1024, 128)) + rng.normal(size=(94, 1, 128))
routes = scores.argsort(axis=-1)[..., -8:]

platform = Platform.load("a100_sxm_8x")  # or "rtx3090_pcie_8x", "wafer_4x4_16"
trace = RoutedStepTrace(routes, num_experts=128, world_size=8)
plan = optimize(platform, "qwen235b", trace, budget_s=0.2, workers=8)

print(plan.start_ns, "->", plan.predicted_ns)  # predicted latency before and after, in ns
print(plan.owners)                             # the GPU of every expert: [layers, experts]
```

## Serve with vLLM

```bash
pip install -e ".[vllm]"  # vLLM 0.18.0
python -m moeving.vllm_ext.online --model-dir <model> --platform a100_sxm_8x --model qwen235b \
    --prompts prompts.jsonl --workdir runs/online --world-size 8 --policy ours
```

## Documentation

| | |
|---|---|
| Evaluator | [usage](docs/usage.md), [design](docs/evaluator.md) |
| Optimizer | [usage](docs/usage_optimizer.md), [design](docs/optimizer.md) |
| Runtime and vLLM | [runtime](docs/runtime.md), [vLLM](docs/vllm_ext.md) |
| Add a new GPU or machine | [calibration](docs/calib.md) |
| Routing traces (not uploaded yet) | [data](docs/data.md) |
| Reproduce the paper | [artifact guide](docs/artifact.md) |

## Citation

```bibtex
@misc{xing2026beyond,
  title         = {Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving},
  author        = {Xing, Yicheng and Wang, Xiayi and Feng, Dahu and Zhang, Jianan and Zhao, Yuping and Zhao, Rong},
  year          = {2026},
  eprint        = {2612.37069},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2612.37069}
}
```

## License

Apache-2.0.
