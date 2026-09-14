"""Toy expert-compute models for unit tests (a linear per-assignment price)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from moeving.evaluator.cost import CoreEstimate
from moeving.evaluator.model import MoEModelSpec
from moeving.evaluator.work import MappedStepWork


@dataclass(frozen=True, slots=True)
class LinearAssignmentCoreCost:
    """Price every assignment linearly, plus an optional per-active-expert floor."""

    ns_per_assignment_by_model: Mapping[str, float]
    active_expert_ns_by_model: Mapping[str, float] = field(default_factory=dict)
    model_aliases: Mapping[str, str] = field(default_factory=dict)
    name: str = "linear_assignment_core"

    def __post_init__(self) -> None:
        if not self.ns_per_assignment_by_model:
            raise ValueError("ns_per_assignment_by_model must be non-empty")
        if any(value < 0 for value in self.ns_per_assignment_by_model.values()):
            raise ValueError("assignment prices must be >= 0")
        if any(value < 0 for value in self.active_expert_ns_by_model.values()):
            raise ValueError("active-expert prices must be >= 0")

    def estimate(self, model: MoEModelSpec, work: MappedStepWork) -> CoreEstimate:
        key = self.model_aliases.get(model.name, model.name)
        try:
            assignment_price = self.ns_per_assignment_by_model[key]
        except KeyError as exc:
            available = ", ".join(sorted(self.ns_per_assignment_by_model))
            raise KeyError(f"no linear Core price for model {model.name!r}; available: {available}") from exc
        active_price = self.active_expert_ns_by_model.get(key, 0.0)
        core = tuple(
            tuple(
                assignment_price * sum(expert_rows) + active_price * sum(rows > 0 for rows in expert_rows)
                for expert_rows in layer
            )
            for layer in work.assignments_lre
        )
        return CoreEstimate(
            core_ns_lr=core,
            estimate_kind="analytical_linear",
            details={"curve_model": key, "ns_per_assignment": assignment_price, "active_expert_ns": active_price},
        )
