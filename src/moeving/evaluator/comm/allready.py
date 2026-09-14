"""The *all-ready* baseline used in the paper's communication-accuracy figure.

The baseline keeps the same traffic matrix and the same resource model as the
operator it wraps, but assumes that communication only starts once every rank
is ready: it delays the phase to the last ready time and then runs the wrapped
operator with all ranks released together.  It therefore removes the early
progress that ready-time-aware operators account for, and nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from moeving.evaluator.comm.ready_time import A2APhaseModel, PhaseCompletion, _validate_phase_inputs


@dataclass(frozen=True)
class AllReadyA2ACompletion:
    """Delay to the last ready rank, then run ``inner`` with aligned release times."""

    inner: A2APhaseModel

    @property
    def name(self) -> str:
        return f"all_ready({getattr(self.inner, 'name', type(self.inner).__name__)})"

    def complete(
        self,
        release_ns_r: Sequence[float],
        rows_sr: Sequence[Sequence[int]],
        row_bytes: int,
        **kwargs: object,
    ) -> PhaseCompletion:
        release, rows = _validate_phase_inputs(release_ns_r, rows_sr, row_bytes)
        aligned = self.inner.complete([0.0] * len(release), rows, row_bytes, **kwargs)
        shift = max(release)

        def shifted(values: Sequence[float]) -> tuple[float, ...]:
            return tuple(float(v) + shift for v in values)

        details = dict(aligned.details)
        details.update({"all_ready_shift_ns": shift, "ready_skew_ns": shift - min(release)})
        return replace(
            aligned,
            done_ns_r=shifted(aligned.done_ns_r),
            tx_done_ns_r=shifted(aligned.tx_done_ns_r),
            source_share_done_ns_r=shifted(aligned.source_share_done_ns_r),
            rx_done_ns_r=shifted(aligned.rx_done_ns_r),
            details=details,
        )


__all__ = ["AllReadyA2ACompletion"]
