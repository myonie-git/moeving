"""Order the GPUs of a PCIe host by host domain and record the binding receipt.

The PCIe evaluator lowers every rank onto its host domain (``node_by_rank``):
ranks of one NUMA node share that node's host copy resources, and traffic
between nodes crosses an extra inter-node resource.  ``torchrun`` assigns rank
``r`` to the ``r``-th visible device, so the visible-device order must be
domain-major and the platform JSON must carry the same ``node_by_rank``.

The domain of a GPU is its ``NUMA Affinity`` column in ``nvidia-smi topo -m``.
When every GPU reports the same node (or none), GPUs that are mutually ``PIX``
(behind one PCIe switch) form a domain instead, because a shared switch uplink
is the shared host path the model describes.  Any number of domains and any
number of GPUs per domain are accepted; an uneven layout is reported, not
refused.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RECEIPT_SCHEMA = "moeving-numa-order-v1"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _lines(text: str) -> list[str]:
    return [_ANSI.sub("", line) for line in text.splitlines() if line.strip()]


def _header(lines: Sequence[str]) -> list[str]:
    header = next((line for line in lines if "NUMA Affinity" in line), None)
    if header is None:
        raise ValueError("nvidia-smi topo -m: no 'NUMA Affinity' column")
    return [column.strip() for column in header.strip().strip("\t").split("\t")]


def parse_topo(text: str) -> dict[int, int | None]:
    """GPU index -> NUMA affinity (``None`` when the column is empty or N/A)."""

    lines = _lines(text)
    columns = _header(lines)
    numa_index = columns.index("NUMA Affinity")
    out: dict[int, int | None] = {}
    for line in lines:
        match = re.match(r"^GPU(\d+)\t", line)
        if not match:
            continue
        parts = [column.strip() for column in line.split("\t")]
        value = parts[1 + numa_index] if 1 + numa_index < len(parts) else ""
        out[int(match.group(1))] = int(value) if re.fullmatch(r"-?\d+", value) else None
    if not out:
        raise ValueError("nvidia-smi topo -m: no GPU rows parsed")
    return out


def parse_links(text: str) -> dict[int, dict[int, str]]:
    """GPU i -> {GPU j: link type (PIX/PXB/PHB/NODE/SYS/NV#)}."""

    lines = _lines(text)
    columns = _header(lines)
    gpu_columns = [(index, int(name[3:])) for index, name in enumerate(columns) if re.fullmatch(r"GPU\d+", name)]
    out: dict[int, dict[int, str]] = {}
    for line in lines:
        match = re.match(r"^GPU(\d+)\t", line)
        if not match:
            continue
        parts = [column.strip() for column in line.split("\t")]
        gpu = int(match.group(1))
        out[gpu] = {
            other: parts[1 + index]
            for index, other in gpu_columns
            if 1 + index < len(parts) and other != gpu
        }
    return out


def switch_groups(links: Mapping[int, Mapping[int, str]]) -> list[list[int]]:
    """Connected components of the ``PIX`` relation (GPUs behind one PCIe switch)."""

    seen: set[int] = set()
    groups: list[list[int]] = []
    for gpu in sorted(links):
        if gpu in seen:
            continue
        component: list[int] = []
        stack = [gpu]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.append(current)
            stack.extend(
                other for other, kind in links[current].items() if kind == "PIX" and other not in seen
            )
        groups.append(sorted(component))
    return groups


def domain_groups(topo_text: str) -> tuple[list[list[int]], str]:
    """Host-domain groups of the GPUs and the basis used (``numa`` / ``pix_switch`` / ``single``)."""

    affinity = parse_topo(topo_text)
    by_node: dict[int | None, list[int]] = {}
    for gpu, node in sorted(affinity.items()):
        by_node.setdefault(node, []).append(gpu)
    nodes = [node for node in by_node if node is not None]
    if len(nodes) >= 2 and None not in by_node:
        return [by_node[node] for node in sorted(nodes)], "numa"
    groups = switch_groups(parse_links(topo_text))
    if len(groups) >= 2:
        return groups, "pix_switch"
    return [sorted(affinity)], "single"


def node_by_rank_for(groups: Sequence[Sequence[int]]) -> list[int]:
    """Domain index of every rank when ranks are assigned domain-major."""

    return [index for index, group in enumerate(groups) for _gpu in group]


def cuda_visible_devices(groups: Sequence[Sequence[int]]) -> str:
    """Domain-major device order for ``CUDA_VISIBLE_DEVICES``."""

    return ",".join(str(gpu) for group in groups for gpu in group)


def build_receipt(
    topo_text: str,
    *,
    smi_list: str | None = None,
    p2p_text: str | None = None,
) -> dict[str, Any]:
    groups, basis = domain_groups(topo_text)
    sizes = sorted({len(group) for group in groups})
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_numa_affinity": {str(gpu): node for gpu, node in parse_topo(topo_text).items()},
        "switch_groups": switch_groups(parse_links(topo_text)),
        "grouping_basis": basis,
        "domain_groups": [list(group) for group in groups],
        "domain_count": len(groups),
        "uniform_domains": len(sizes) == 1,
        "node_by_rank": node_by_rank_for(groups),
        "cuda_visible_devices": cuda_visible_devices(groups),
        "rank_assignment": "rank r = r-th device of CUDA_VISIBLE_DEVICES; domains listed in order",
        "topo_m": topo_text,
    }
    if smi_list is not None:
        receipt["nvidia_smi_L"] = smi_list
    if p2p_text is not None:
        receipt["topo_p2p_r"] = p2p_text
    return receipt


def _run(argv: Sequence[str]) -> str:
    return subprocess.run(list(argv), capture_output=True, text=True, check=False).stdout


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="moeving-calibrate fabric numa",
        description="Group the GPUs of this host by host domain and write the binding receipt.",
    )
    parser.add_argument("--output", type=Path, help="receipt JSON to write")
    parser.add_argument("--topo-file", type=Path, help="parse this saved `nvidia-smi topo -m` output instead of running it")
    parser.add_argument("--print-only", action="store_true", help="print only the CUDA_VISIBLE_DEVICES value")
    args = parser.parse_args(argv)

    if args.topo_file is not None:
        topo = args.topo_file.read_text(encoding="utf-8")
        smi_list = p2p = None
    else:
        topo = _run(["nvidia-smi", "topo", "-m"])
        smi_list = _run(["nvidia-smi", "-L"])
        p2p = _run(["nvidia-smi", "topo", "-p2p", "r"])
    receipt = build_receipt(topo, smi_list=smi_list, p2p_text=p2p)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    if args.print_only:
        print(receipt["cuda_visible_devices"])
    else:
        print(
            json.dumps(
                {
                    key: receipt[key]
                    for key in (
                        "grouping_basis",
                        "domain_groups",
                        "node_by_rank",
                        "cuda_visible_devices",
                        "uniform_domains",
                    )
                },
                indent=1,
            )
        )
    if not receipt["uniform_domains"]:
        print(
            "warning: host domains hold different GPU counts; the binding still works, "
            "but the platform will not be symmetric",
            file=sys.stderr,
        )
    if receipt["domain_count"] == 1:
        print("note: one host domain; every rank shares one host copy path", file=sys.stderr)
    return 0


__all__ = [
    "RECEIPT_SCHEMA",
    "build_receipt",
    "cuda_visible_devices",
    "domain_groups",
    "main",
    "node_by_rank_for",
    "parse_links",
    "parse_topo",
    "switch_groups",
]


if __name__ == "__main__":
    raise SystemExit(main())
