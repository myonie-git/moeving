"""Provenance of a calibration run: what was measured, where, with which stack."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashed_hostname() -> str:
    """A stable, non-identifying host token (sha256 of the hostname, 16 hex)."""

    return hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]


def package_versions(python: str | None = None, names: Sequence[str] = ("torch", "vllm", "triton", "numpy", "scipy")) -> dict[str, str]:
    """Versions of ``names`` as seen by ``python`` (a subprocess so the bench interpreter is queried)."""

    code = (
        "import json,importlib.metadata as m,sys\n"
        f"names={list(names)!r}\n"
        "out={}\n"
        "for n in names:\n"
        "    try: out[n]=m.version(n)\n"
        "    except Exception: out[n]=None\n"
        "try:\n"
        "    import torch; out['cuda']=torch.version.cuda\n"
        "except Exception: out['cuda']=None\n"
        "out['python']=sys.version.split()[0]\n"
        "print(json.dumps(out))\n"
    )
    try:
        text = subprocess.run([python or sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False).stdout.strip()
        return json.loads(text.splitlines()[-1]) if text else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def smi_selector(device: int = 0) -> str:
    """The ``nvidia-smi -i`` selector of torch device ``device``.

    ``CUDA_VISIBLE_DEVICES`` remaps torch's device indices; its entries are
    physical indices or GPU UUIDs, both of which nvidia-smi accepts.
    """

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        entries = [v.strip() for v in visible.split(",") if v.strip()]
        if 0 <= int(device) < len(entries):
            return entries[int(device)]
    return str(int(device))


def nvidia_smi_identity(device: int = 0) -> dict[str, str]:
    keys = ("name", "uuid", "driver_version", "vbios_version", "clocks.max.sm", "power.limit", "memory.total", "pcie.link.gen.max", "compute_cap")
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", smi_selector(device), f"--query-gpu={','.join(keys)}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {}
    fields = [f.strip() for f in out.split(",")]
    return dict(zip([k.replace(".", "_") for k in keys], fields, strict=False))


def image_digest() -> str | None:
    """The container image digest, when the environment declares it."""

    for key in ("MOEVING_IMAGE_DIGEST", "IMAGE_DIGEST"):
        value = os.environ.get(key)
        if value:
            return value
    marker = Path("/etc/moeving-image")
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    return None


def collect(*, device: int = 0, python: str | None = None, argv: Sequence[str] | None = None, scripts: Sequence[Path] = ()) -> dict[str, Any]:
    return {
        "created_utc": utc_now(),
        "host_token": hashed_hostname(),
        "os": platform.platform(),
        "gpu": nvidia_smi_identity(device),
        "device_index": device,
        "stack": package_versions(python),
        "image_digest": image_digest(),
        "argv": list(argv) if argv is not None else list(sys.argv),
        "scripts_sha256": {Path(p).name: sha256_file(p) for p in scripts if Path(p).is_file()},
    }


__all__ = ["collect", "hashed_hostname", "image_digest", "nvidia_smi_identity", "package_versions", "sha256_file", "smi_selector", "utc_now"]
