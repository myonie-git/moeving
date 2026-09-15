# The placement evaluator

`moeving.evaluator` predicts the latency of one decoding step's MoE path for a
routed workload `x`, a candidate expert placement `m`, and a calibrated
platform profile `P` (paper, Section 4.2).  It advances per-rank ready times
through every MoE layer:

    a_{l+1} = Phi_C( Phi_D(a_l, Q^D_l) + G(N_l), Q^C_l ),      J = max_r a_{L+1, r}

## Quick start

```python
import numpy as np
from moeving.evaluator import Platform, RoutedStepTrace

platform = Platform.load("a100_sxm_8x")          # or "rtx3090_pcie_8x"
spec = platform.model_spec("qwen235b")           # built-in shapes + profiles/models/*.json
routes = np.load("step.npy")                      # [layers, tokens, top_k] expert ids (int64)
trace = RoutedStepTrace(routes, num_experts=spec.num_experts, world_size=platform.world_size)
owners = trace.block_owner_baseline()             # [layers, experts] rank ids
latency_ns = platform.score("qwen235b", trace, owners)

scorer = platform.incremental("qwen235b", trace, owners)   # for the optimizer
change = scorer.apply_swap(layer=0, expert_a=3, expert_b=17)   # AppliedChange: exact delta_ns of one move
```

## Module map

| Paper term | Module | Notes |
|---|---|---|
| model shape (h, i, E, k, L) | `model.py`, `model_profiles.py` | architecture-neutral `MoEModelSpec`; JSON profiles under `profiles/models/` |
| lowering `(x, m) -> N_l, Q^D_l, Q^C_l` | `lowering.py` (`RoutedStepTrace`), `work.py` (`MappedStepWork`), `placement_state.py` (incrementally maintained matrices), `replica_state.py`, `replica_work.py` (copies + per-assignment routing) | Dispatch sends one row per (token, destination rank); Combine is the transpose |
| computation model `G` (Eq. 4-7) | `compute/fused_wave.py`, `compute/wave_core.py`, `compute/rank_service.py` | measured Triton config selector, discrete W13/W2 CTA waves, weight-load floor |
| communication operators `Phi` | `comm/ready_time.py` (endpoint model, phase contract), `comm/wpf.py` (exact / fast whole-path fluid solvers), `comm/port_fluid.py` + `comm/port_resource_graph.py` + `comm/resource_graph.py` (physical-input aware resource graphs), `comm/fast_kj.py` (Appendix algorithm: M rounds x J samples), `comm/numba_exact.py`, `comm/numba_k3.py` (compiled twins), `comm/allready.py` (paper's all-ready baseline), `comm/mesh.py` (wafer-scale causal operator, optional) | |
| per-layer recurrence and `J` | `cost.py`, `contract.py` (`FrozenV3Scorer`: `rank_ready` release, `settled` schedule) | |
| bottleneck attribution | `attribution.py` | which rank / phase / bound is binding, for bottleneck-guided search |
| exact incremental pricing | `incremental.py` | patches cached state per move; the exact tier reproduces the frozen scorer bit-for-bit |
| calibrated platforms | `platform.py`, `platform_pcie.py`, `profiles/platforms/*.json` | one JSON per machine, no code branches per platform |

## Packaged platforms and calibration inputs

| Platform | Compute model | Communication operator | Calibration files |
|---|---|---|---|
| `a100_sxm_8x` (8x A100 SXM4, NVLink) | fused wave profile, card `a100` (`profiles/cards/a100.json`) | endpoint model with regime rates fitted on uniform / receive-hot A2A samples | `profiles/nvlink_a100/microcalibration_{1,2,3}.json` |
| `rtx3090_pcie_8x` (8x RTX 3090, PCIe, host staging, two NUMA domains) | fused wave profile, card `rtx3090` (350 W, `profiles/cards/rtx3090.json`) | NUMA host-shm resource graph, port-equal-share whole-path fluid, exact event calendar | host rate 19.183 B/ns fitted on `calib/data/pcie_rtx3090` |
| `wafer_4x4_16` (4x4 mesh of one-tile dies, 16 ranks) | fused wave profile, card `a100` (the simulator's core) | port-aware whole-path fluid on the XY link graph, three-round solver (`K3`), 160 B/ns links, 30 ns per hop, 100 ns startup | `profiles/mesh/pap_4x4_16rank_reference_endpoint_map.json` |
| any `resource_graph_wpf` JSON | any card profile | whole-path fluid on a declarative resource graph (`platform_graph.py`) | written by `moeving-calibrate topology` |

Profiles carry their own `schema_version` and source sha256 fields.  They are
produced by the calibration package (`moeving-calibrate`, see `docs/calib.md`) and only read here.
Every card ships as one compact profile `profiles/cards/<card>.json`; a platform
JSON names its card profile (`card_profile`) and, for NVLink, carries the fitted
endpoint rates inline (`fabric`) or the microcalibration files to fit them from.

## Parity with the frozen paper stack

The refactor is number-preserving.  `tests/parity/exam_parity.py` re-scores the
frozen hardware-exam bundles used for the paper's evaluator-accuracy and
placement figures; the recorded reports are under `tests/parity/reports/`:

| Bundle | Platform | Questions | Arms | Max abs diff |
|---|---|---|---|---|
| A100 exam v1 | `a100_sxm_8x` | 60 | 889 | 0.50 ns (CSV rounding of `J_ms`) |
| RTX 3090 exam v1 | `rtx3090_pcie_8x` | 60 | 1054 | 0.50 ns (CSV rounding of `J_ms`) |

## Optional extras

* `moeving[fast]` installs numba for the compiled PCIe solvers (`comm/numba_*`).
  Without it, the pure-Python reference solvers are used (identical numbers, slower).
* The wafer-scale platform (`platform_mesh.py`, `mesh/`, `comm/mesh.py`) defaults to the 4x4 mesh (16 ranks); the 2x4 (8 ranks) graph of the early bake-offs is still available through `MeshBindingSpec(world=8)`.

## What was deliberately left out

The original research tree carried several earlier compute models (look-up
curves, the L1-L3 analytical formulas, the per-expert V11 model), the M0-M3 and
V0-V3 mechanism ablations, and a provisional async contract.  None of them are
used by the paper; they are not shipped.
