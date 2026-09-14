"""Mesh topology parameters (vendored subset of the original simulator config)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class TopologyConfig:
    """A 2-D mesh of ``rows x cols`` tiles split into ``die_rows x die_cols`` dies.

    Bandwidth fields are bytes per nanosecond (the simulator's ``*_bw_gbps``
    convention, numerically equal to GB/s).
    """

    rows: int
    cols: int
    die_rows: int = 1
    die_cols: int = 1
    intra_die_bw_gbps: float = 256.0
    inter_die_bw_gbps: float = 64.0
    router_latency_cycles: int = 3
    ns_per_cycle: float = 1.0
    serialization_ns_per_byte: float = 0.5
    buffer_bytes_per_port: int = 16384
    flit_bytes: int = 64
    routing: Literal["xy", "yx", "balanced_xy_yx", "xy_gateway", "switch_nonblocking"] = "xy"

    def __post_init__(self) -> None:
        for name in ("rows", "cols", "die_rows", "die_cols"):
            if getattr(self, name) < 1:
                raise ValueError(f"TopologyConfig.{name} must be >= 1, got {getattr(self, name)}")
        for name in ("intra_die_bw_gbps", "inter_die_bw_gbps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"TopologyConfig.{name} must be > 0, got {getattr(self, name)}")
