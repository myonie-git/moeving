# MoEving

Chasing the drifting optimum of expert placement in MoE serving.

MoEving is the artifact of the paper *Beyond Token Balance: Chasing the
Drifting Optimum of Expert Placement in MoE Serving*.  It is being assembled
component by component:

| Component | Package | Status |
|---|---|---|
| Placement evaluator | `moeving.evaluator` | assembled; number-preserving against the frozen paper stack (see `docs/evaluator.md`) |
| Placement optimizer | `moeving.optimizer` | assembled; one search for all three platforms, deterministic mode, replica phase, global-swap baseline (see `docs/optimizer.md`) |
| Calibration package | `moeving.calib` (`moeving-calibrate`), raw data in `calib/` | done |
| vLLM extensions and runtime | `vllm_ext/`, `moeving.runtime` | planned |
| Routing-trace datasets | Hugging Face | planned |

## Install

```bash
pip install -e ".[fast,dev]"      # numba speeds up the PCIe solvers; optional
pytest -q
```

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

## Calibrate a new platform

```
moeving-calibrate compute --out runs/h200 --python /opt/moe-compare/env-vllm/bin/python   # a new GPU -> card profile
moeving-calibrate fabric nvlink ...   |   fabric pcie ...                                   # a new machine -> platform JSON
moeving-calibrate topology graph ... / fit ... / platform ...                              # a new interconnect topology
```

One command per case, gates instead of hand review, provenance in every
output; see `docs/calib.md`.

## License

Apache-2.0.
