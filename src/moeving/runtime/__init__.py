"""The serving runtime: drift-triggered placement refresh and its replay.

* :mod:`.deployment` -- what is in service (owners, copies, routing fractions),
  vLLM physical maps, the migration ledger;
* :mod:`.controller` -- the refresh controller (trigger, warm-started search,
  certificate, layer-atomic switch);
* :mod:`.baseline` -- the token-balance baseline (equal-capacity LPT = vLLM EPLB);
* :mod:`.dynamic_routing` / :mod:`.dynamic_routing_fast` -- per-step routing of
  replicated experts (NumPy reference and numba twin);
* :mod:`.anticipate` -- the semantic level (arriving-mix tracker, token reweighting);
* :mod:`.search_job` -- one controller search in a separate process (online loop);
* :mod:`.corpus`, :mod:`.serving_cache`, :mod:`.replay`, :mod:`.audit`, :mod:`.anchors` --
  the day replay: request corpora, the cached step scorer, the replay engine, its
  audit and the anchor export for GPU timing (see ``docs/runtime.md``).
"""

from moeving.runtime.anticipate import ArrivalMixTracker, blend_distributions
from moeving.runtime.baseline import lpt_owners
from moeving.runtime.controller import (
    Candidate,
    Controller,
    RefreshConfig,
    distribution,
    drift_distance,
    score_deployment,
    search_delay_ns,
    served_trace,
)
from moeving.runtime.deployment import (
    Deployment,
    expert_bytes_by_layer,
    migration_ledger,
    moved_experts,
)
from moeving.runtime.dynamic_routing import fractions_from_dest, route_step

__all__ = [
    "ArrivalMixTracker",
    "Candidate",
    "Controller",
    "Deployment",
    "RefreshConfig",
    "blend_distributions",
    "distribution",
    "drift_distance",
    "expert_bytes_by_layer",
    "fractions_from_dest",
    "lpt_owners",
    "migration_ledger",
    "moved_experts",
    "route_step",
    "score_deployment",
    "search_delay_ns",
    "served_trace",
]
