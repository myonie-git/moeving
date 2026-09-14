"""Mapping-dependent work descriptors independent of the target hardware."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from operator import index

Int3D = tuple[tuple[tuple[int, ...], ...], ...]
Int2D = tuple[tuple[int, ...], ...]


def _freeze_int2(values: Iterable[Iterable[int]], name: str) -> Int2D:
    try:
        frozen = tuple(tuple(index(value) for value in row) for row in values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain integers") from exc
    if not frozen or not frozen[0]:
        raise ValueError(f"{name} must be a non-empty rank-2 array")
    width = len(frozen[0])
    for row in frozen:
        if len(row) != width:
            raise ValueError(f"{name} must be rectangular")
        if any(value < 0 for value in row):
            raise ValueError(f"{name} must contain non-negative values")
    return frozen


def _freeze_int3(values: Iterable[Iterable[Iterable[int]]], name: str) -> Int3D:
    try:
        frozen = tuple(
            tuple(tuple(index(value) for value in row) for row in matrix)
            for matrix in values
        )
    except TypeError as exc:
        raise ValueError(f"{name} must contain integers") from exc
    if not frozen or not frozen[0] or not frozen[0][0]:
        raise ValueError(f"{name} must be a non-empty rank-3 array")
    dim1 = len(frozen[0])
    dim2 = len(frozen[0][0])
    for matrix in frozen:
        if len(matrix) != dim1:
            raise ValueError(f"{name} must be rectangular")
        for row in matrix:
            if len(row) != dim2:
                raise ValueError(f"{name} must be rectangular")
            if any(value < 0 for value in row):
                raise ValueError(f"{name} must contain non-negative values")
    return frozen


def legacy_v0_resident_slots(
    assignments_lre: Sequence[Sequence[Sequence[int]]],
) -> Int2D:
    """Recover slots guaranteed by DescriptorV0's equal-capacity contract."""

    layers = len(assignments_lre)
    endpoints = len(assignments_lre[0])
    experts = len(assignments_lre[0][0])
    if experts % endpoints:
        raise ValueError(
            "legacy DescriptorV0 experts must be divisible by endpoints"
        )
    per_rank = experts // endpoints
    return tuple(tuple(per_rank for _ in range(endpoints)) for _ in range(layers))


@dataclass(frozen=True, slots=True, init=False)
class MappedStepWork:
    """Dominant mapping-dependent work for one routed MoE step.

    Axes are:

    * ``assignments_lre``: layer, execution endpoint/rank, logical expert;
    * traffic arrays: layer, source endpoint, destination endpoint.
    * ``resident_slots_lr``: exact physical expert/copy slots per layer/rank,
      when the placement lowering owns that information.

    Dispatch and Combine are explicit and independent.  The descriptor does
    not assume destination coalescing, a transpose Combine, equal capacity,
    or any particular GPU/mesh implementation.
    """

    mapping_id: str
    workload_fingerprint: str
    assignments_lre: Int3D
    dispatch_rows_lsd: Int3D
    combine_rows_lsd: Int3D
    resident_slots_lr: Int2D | None
    lowering_contract: str

    def __init__(
        self,
        *,
        mapping_id: str,
        workload_fingerprint: str,
        assignments_lre: Sequence[Sequence[Sequence[int]]],
        dispatch_rows_lsd: Sequence[Sequence[Sequence[int]]],
        combine_rows_lsd: Sequence[Sequence[Sequence[int]]],
        resident_slots_lr: Sequence[Sequence[int]] | None = None,
        lowering_contract: str = "explicit_rows_v1",
    ) -> None:
        if not mapping_id or not workload_fingerprint or not lowering_contract:
            raise ValueError(
                "mapping_id, workload_fingerprint, and lowering_contract "
                "must be non-empty"
            )
        object.__setattr__(self, "mapping_id", mapping_id)
        object.__setattr__(self, "workload_fingerprint", workload_fingerprint)
        object.__setattr__(
            self,
            "assignments_lre",
            _freeze_int3(assignments_lre, "assignments_lre"),
        )
        object.__setattr__(
            self,
            "dispatch_rows_lsd",
            _freeze_int3(dispatch_rows_lsd, "dispatch_rows_lsd"),
        )
        object.__setattr__(
            self,
            "combine_rows_lsd",
            _freeze_int3(combine_rows_lsd, "combine_rows_lsd"),
        )
        object.__setattr__(
            self,
            "resident_slots_lr",
            None
            if resident_slots_lr is None
            else _freeze_int2(resident_slots_lr, "resident_slots_lr"),
        )
        object.__setattr__(self, "lowering_contract", lowering_contract)
        self._validate_internal_shapes()

    def _validate_internal_shapes(self) -> None:
        layers = len(self.assignments_lre)
        endpoints = len(self.assignments_lre[0])
        for name, traffic in (
            ("dispatch_rows_lsd", self.dispatch_rows_lsd),
            ("combine_rows_lsd", self.combine_rows_lsd),
        ):
            if len(traffic) != layers:
                raise ValueError(f"{name} layer count does not match assignments")
            if len(traffic[0]) != endpoints or len(traffic[0][0]) != endpoints:
                raise ValueError(f"{name} must have shape [layer, endpoint, endpoint]")
        if self.resident_slots_lr is not None:
            if len(self.resident_slots_lr) != layers:
                raise ValueError(
                    "resident_slots_lr layer count does not match assignments"
                )
            if any(len(row) != endpoints for row in self.resident_slots_lr):
                raise ValueError(
                    "resident_slots_lr must have shape [layer, endpoint]"
                )
            for layer, resident_slots_r in enumerate(self.resident_slots_lr):
                for rank, resident_slots in enumerate(resident_slots_r):
                    active_experts = sum(
                        count > 0 for count in self.assignments_lre[layer][rank]
                    )
                    if resident_slots < active_experts:
                        raise ValueError(
                            "resident_slots_lr cannot be smaller than the number "
                            f"of active experts at layer={layer}, rank={rank}: "
                            f"slots={resident_slots}, active={active_experts}"
                        )

    @property
    def num_layers(self) -> int:
        return len(self.assignments_lre)

    @property
    def num_endpoints(self) -> int:
        return len(self.assignments_lre[0])

    @property
    def num_experts(self) -> int:
        return len(self.assignments_lre[0][0])


def from_legacy_descriptor_v0(
    descriptor: object,
    *,
    mapping_id: str | None = None,
    workload_fingerprint: str | None = None,
) -> MappedStepWork:
    """Bridge a frozen GPU-bench ``DescriptorV0`` without importing it.

    The bridge copies both Dispatch and Combine arrays explicitly.  It does
    not recreate the legacy compiler's assumptions inside the core package.
    """
    try:
        arrays = descriptor.arrays  # type: ignore[attr-defined]
        assignments = arrays["N_lre"]
        dispatch = arrays["R_dispatch_lsd"]
        combine = arrays["R_combine_lsd"]
        metadata = descriptor.input_metadata  # type: ignore[attr-defined]
    except (AttributeError, KeyError, TypeError) as exc:
        raise TypeError("object is not a compatible DescriptorV0") from exc
    trace_metadata = metadata.get("trace_step", {})
    mapping_metadata = metadata.get("mapping", {})
    resolved_mapping_id = mapping_id or mapping_metadata.get("array_sha256")
    resolved_workload = workload_fingerprint or trace_metadata.get(
        "selected_step_array_sha256"
    )
    if not resolved_mapping_id or not resolved_workload:
        raise ValueError(
            "legacy descriptor metadata is incomplete; pass mapping_id and "
            "workload_fingerprint explicitly"
        )
    return MappedStepWork(
        mapping_id=str(resolved_mapping_id),
        workload_fingerprint=str(resolved_workload),
        assignments_lre=assignments,
        dispatch_rows_lsd=dispatch,
        combine_rows_lsd=combine,
        resident_slots_lr=legacy_v0_resident_slots(assignments),
        lowering_contract="legacy_destination_coalesced_a2a_v0",
    )
