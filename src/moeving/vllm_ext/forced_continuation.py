"""vLLM V1 logits processor for deterministic captured-token replay.

Each request supplies ``SamplingParams.extra_args["forced_token_ids"]``.  At
decode position ``t`` the processor makes that request's captured token the
greedy argmax.  This controls the token sequence while still executing the
model, router, expert dispatch, attention, and KV-cache path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

from moeving.vllm_ext.names import (
    LOGITS_PROCESSOR_FQCN as LOGITS_PROCESSOR_FQCN,  # re-exported for callers
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class ForcedContinuationLogitsProcessor(LogitsProcessor):
    KEY = "forced_token_ids"

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams):
        extra = sampling_params.extra_args or {}
        forced = extra.get(cls.KEY)
        if forced is None:
            return None
        if not isinstance(forced, (list, tuple)) or not forced:
            raise ValueError(f"{cls.KEY} must be a non-empty list of token IDs")
        if any(not isinstance(token, int) or token < 0 for token in forced):
            raise ValueError(f"{cls.KEY} must contain non-negative integers")
        if sampling_params.temperature != 0:
            raise ValueError("forced continuation requires temperature=0")
        if sampling_params.max_tokens != len(forced):
            raise ValueError(
                "max_tokens must equal the forced continuation length: "
                f"{sampling_params.max_tokens} != {len(forced)}"
            )
        return None

    def __init__(
        self,
        vllm_config: VllmConfig | None,
        device: torch.device,
        is_pin_memory: bool,
    ) -> None:
        max_requests = (
            int(vllm_config.scheduler_config.max_num_seqs) if vllm_config is not None else 1024
        )
        self.device = device
        self.entries: dict[int, tuple[tuple[int, ...], list[int]]] = {}
        self.rows_cpu = torch.empty(
            max_requests, dtype=torch.int64, device="cpu", pin_memory=is_pin_memory
        )
        self.targets_cpu = torch.empty(
            max_requests, dtype=torch.int64, device="cpu", pin_memory=is_pin_memory
        )
        if device.type == "cpu":
            self.rows_device = self.rows_cpu
            self.targets_device = self.targets_cpu
        else:
            self.rows_device = torch.empty(max_requests, dtype=torch.int64, device=device)
            self.targets_device = torch.empty(max_requests, dtype=torch.int64, device=device)
        self.active_count = 0

    def is_argmax_invariant(self) -> bool:
        return False

    def _add_request(self, index: int, params: SamplingParams, output_token_ids: list[int]) -> None:
        forced = (params.extra_args or {}).get(self.KEY)
        if forced is None:
            self.entries.pop(index, None)
            return
        self.validate_params(params)
        self.entries[index] = (tuple(int(token) for token in forced), output_token_ids)

    def _refresh_targets(self) -> None:
        count = 0
        for index in sorted(self.entries):
            forced, output_token_ids = self.entries[index]
            position = len(output_token_ids)
            if position >= len(forced):
                continue
            self.rows_cpu[count] = index
            self.targets_cpu[count] = forced[position]
            count += 1
        self.active_count = count
        if count and self.device.type != "cpu":
            self.rows_device[:count].copy_(self.rows_cpu[:count], non_blocking=True)
            self.targets_device[:count].copy_(self.targets_cpu[:count], non_blocking=True)

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if batch_update is not None:
            for index in batch_update.removed:
                self.entries.pop(index, None)
            for index, params, _, output_token_ids in batch_update.added:
                self._add_request(index, params, output_token_ids)
            for source, destination, directionality in batch_update.moved:
                source_entry = self.entries.get(source)
                destination_entry = self.entries.get(destination)
                if directionality == MoveDirectionality.SWAP:
                    if destination_entry is None:
                        self.entries.pop(source, None)
                    else:
                        self.entries[source] = destination_entry
                else:
                    self.entries.pop(source, None)
                if source_entry is None:
                    self.entries.pop(destination, None)
                else:
                    self.entries[destination] = source_entry
        self._refresh_targets()

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.active_count:
            return logits
        rows = self.rows_device[: self.active_count]
        targets = self.targets_device[: self.active_count]
        logits[rows, targets] = torch.finfo(logits.dtype).max
        return logits


# Registered by fully qualified name through ``LLM(logits_processors=[...])``.

