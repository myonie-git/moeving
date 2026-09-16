from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
vllm = pytest.importorskip("vllm")
from vllm import SamplingParams  # noqa: E402
from vllm.v1.sample.logits_processor.interface import BatchUpdate  # noqa: E402

from moeving.vllm_ext.forced_continuation import (
    LOGITS_PROCESSOR_FQCN,
    ForcedContinuationLogitsProcessor,
)


def test_logits_processor_fqcn_uses_vllm_module_colon_class_syntax() -> None:
    module_name, class_name = LOGITS_PROCESSOR_FQCN.split(":")
    assert module_name == "moeving.vllm_ext.forced_continuation"
    assert class_name == "ForcedContinuationLogitsProcessor"


def test_processor_forces_each_requests_next_captured_token() -> None:
    processor = ForcedContinuationLogitsProcessor(None, torch.device("cpu"), False)
    output_a: list[int] = []
    output_b: list[int] = []
    params_a = SamplingParams(extra_args={"forced_token_ids": [3, 4]}, max_tokens=2, temperature=0)
    params_b = SamplingParams(extra_args={"forced_token_ids": [1, 2]}, max_tokens=2, temperature=0)
    processor.update_state(
        BatchUpdate(
            batch_size=2,
            removed=[],
            added=[(0, params_a, None, output_a), (1, params_b, None, output_b)],
            moved=[],
        )
    )

    first = processor.apply(torch.zeros((2, 8), dtype=torch.float32))
    assert first.argmax(dim=-1).tolist() == [3, 1]

    output_a.append(3)
    output_b.append(1)
    processor.update_state(None)
    second = processor.apply(torch.zeros((2, 8), dtype=torch.float32))
    assert second.argmax(dim=-1).tolist() == [4, 2]
