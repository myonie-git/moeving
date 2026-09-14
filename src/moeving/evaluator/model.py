"""Architecture-neutral descriptions of an MoE expert program.

These types describe *what* an expert computes.  They deliberately avoid
CUDA kernels, systolic-array geometry, and network topology; those choices
belong to evaluator platform adapters.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GemmOperator:
    """One dense expert GEMM, evaluated once per routed assignment row."""

    name: str
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("GemmOperator.name must be non-empty")
        if self.in_features < 1 or self.out_features < 1:
            raise ValueError("GEMM dimensions must be >= 1")


@dataclass(frozen=True, slots=True)
class ElementwiseOperator:
    """An elementwise expert operation expressed per routed row."""

    name: str
    elements_per_row: int
    operations_per_element: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ElementwiseOperator.name must be non-empty")
        if self.elements_per_row < 1:
            raise ValueError("elements_per_row must be >= 1")
        if self.operations_per_element <= 0:
            raise ValueError("operations_per_element must be > 0")


ExpertOperator = GemmOperator | ElementwiseOperator


@dataclass(frozen=True, slots=True)
class ExpertProgram:
    """Semantic operator sequence for one logical expert invocation."""

    name: str
    operators: tuple[ExpertOperator, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ExpertProgram.name must be non-empty")
        if not self.operators:
            raise ValueError("ExpertProgram.operators must be non-empty")

    @classmethod
    def swiglu(cls, hidden_size: int, intermediate_size: int) -> ExpertProgram:
        """Build the common fused-up/gate, SiLU-mul, down expert program."""
        if hidden_size < 1 or intermediate_size < 1:
            raise ValueError("hidden_size and intermediate_size must be >= 1")
        return cls(
            name="swiglu_ffn",
            operators=(
                GemmOperator("w13", hidden_size, 2 * intermediate_size),
                ElementwiseOperator("silu_mul", intermediate_size, 3.0),
                GemmOperator("w2", intermediate_size, hidden_size),
            ),
        )


@dataclass(frozen=True, slots=True)
class MoEModelSpec:
    """Model shape consumed by the mapping evaluator.

    ``expert_programs`` may contain either one shared program or one program
    per MoE layer.  This covers the common homogeneous case without baking a
    Qwen-specific shape into the evaluator, while still allowing layer-varying
    expert shapes.
    """

    name: str
    num_layers: int
    num_experts: int
    top_k: int
    hidden_size: int
    expert_programs: tuple[ExpertProgram, ...]
    activation_dtype_bytes: int = 2
    weight_dtype_bytes: int = 2
    output_dtype_bytes: int = 2

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("MoEModelSpec.name must be non-empty")
        for field_name in ("num_layers", "num_experts", "top_k", "hidden_size"):
            if getattr(self, field_name) < 1:
                raise ValueError(f"MoEModelSpec.{field_name} must be >= 1")
        if len(self.expert_programs) not in (1, self.num_layers):
            raise ValueError(
                "expert_programs must contain one shared program or one per layer"
            )
        if min(
            self.activation_dtype_bytes,
            self.weight_dtype_bytes,
            self.output_dtype_bytes,
        ) < 1:
            raise ValueError("dtype byte widths must be >= 1")

    @classmethod
    def swiglu(
        cls,
        *,
        name: str,
        num_layers: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        activation_dtype_bytes: int = 2,
        weight_dtype_bytes: int = 2,
        output_dtype_bytes: int = 2,
    ) -> MoEModelSpec:
        return cls(
            name=name,
            num_layers=num_layers,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            expert_programs=(
                ExpertProgram.swiglu(hidden_size, intermediate_size),
            ),
            activation_dtype_bytes=activation_dtype_bytes,
            weight_dtype_bytes=weight_dtype_bytes,
            output_dtype_bytes=output_dtype_bytes,
        )

    def program_for_layer(self, layer: int) -> ExpertProgram:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of range")
        if len(self.expert_programs) == 1:
            return self.expert_programs[0]
        return self.expert_programs[layer]

    @property
    def dispatch_row_bytes(self) -> int:
        return self.hidden_size * self.activation_dtype_bytes

    @property
    def combine_row_bytes(self) -> int:
        return self.hidden_size * self.output_dtype_bytes

    @property
    def hidden_row_bytes(self) -> int:
        """Compatibility alias for Dispatch activation payload bytes."""
        return self.dispatch_row_bytes
