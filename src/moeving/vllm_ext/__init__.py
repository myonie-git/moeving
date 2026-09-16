"""vLLM extensions of MoEving.

vLLM 0.18.0 itself is unmodified.  Everything here attaches through public
hooks of the engine:

* ``worker_extension_cls`` -- :mod:`.static_map_worker` installs an arbitrary
  static expert placement through vLLM's own EPLB rearrange path (real weight
  movement, verified by hash) and can fingerprint the expert weights;
* ``collective_rpc`` -- :mod:`.mapping_controller` drives that extension with a
  fail-closed prepare / consensus / commit / verify protocol;
* ``logits_processors`` -- :mod:`.forced_continuation` replays a captured
  token stream so router, dispatch and KV paths execute on the recorded tokens;
* ``enable_return_routed_experts`` -- :mod:`.capture` records the experts every
  token hits in every layer.

:mod:`.engine` builds the engine with the configuration every runner shares,
:mod:`.runners` are the measurement programs, :mod:`.dbo` the eight-process
external launcher (DP2 x TP4 x EP8 with DeepEP), :mod:`.workload` the replay
workload construction and :mod:`.analysis` the result analyzers.
"""
