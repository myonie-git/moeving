"""Fully qualified names vLLM loads by string (torch-free, importable anywhere).

``build_engine`` hands these to vLLM as ``worker_extension_cls`` and
``logits_processors``; the modules that define the classes need torch and
vLLM, so the names live here where engine construction and the CPU-side
tools can import them without either.
"""

WORKER_EXTENSION_FQCN = "moeving.vllm_ext.static_map_worker.StaticMapWorkerExtension"
LOGITS_PROCESSOR_FQCN = "moeving.vllm_ext.forced_continuation:ForcedContinuationLogitsProcessor"

__all__ = ["LOGITS_PROCESSOR_FQCN", "WORKER_EXTENSION_FQCN"]
