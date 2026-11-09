"""Provenance of a calibration run: what was measured, where, with which stack."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def token(value: object) -> str:
    """A stable, non-identifying token of an identifier (sha256, 16 hex)."""

    return hashlib.sha256(str(value).encode()).hexdigest()[:16]


def hashed_hostname() -> str:
    """A stable, non-identifying host token (sha256 of the hostname, 16 hex)."""

    return token(socket.gethostname())


def public_argv(argv: Sequence[object]) -> list[str]:
    """``argv`` with every filesystem path reduced to its last component.

    A profile is published; the directories it was measured in are not part of
    what was measured.
    """

    out = []
    for arg in argv:
        text = str(arg)
        head, sep, tail = text.partition("=") if text.startswith("-") else ("", "", text)
        if os.sep in tail:
            tail = Path(tail).name
        out.append(f"{head}{sep}{tail}")
    return out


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


def nccl_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The ``NCCL_*`` settings a capture ran under; directory values keep their last component."""

    env = os.environ if environ is None else environ
    return {key: (Path(value).name if os.sep in value else value) for key, value in sorted(env.items()) if key.startswith("NCCL_")}


def smi_selector(device: int = 0, environ: Mapping[str, str] | None = None) -> str:
    """The ``nvidia-smi -i`` selector of torch device ``device``.

    ``CUDA_VISIBLE_DEVICES`` remaps torch's device indices; its entries are
    physical indices or GPU UUIDs, both of which nvidia-smi accepts.  The same
    string, exported as ``CUDA_VISIBLE_DEVICES``, makes that one card device 0
    of a subprocess.  ``environ`` defaults to this process's environment.
    """

    visible = (os.environ if environ is None else environ).get("CUDA_VISIBLE_DEVICES")
    if visible:
        entries = [v.strip() for v in visible.split(",") if v.strip()]
        if not 0 <= int(device) < len(entries):
            raise ValueError(f"device {device} is not among CUDA_VISIBLE_DEVICES={visible} ({len(entries)} visible)")
        return entries[int(device)]
    if int(device) < 0:
        raise ValueError(f"device index must be >= 0, got {device}")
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
    identity = dict(zip([k.replace(".", "_") for k in keys], fields, strict=False))
    if identity.get("uuid"):
        # the card's serial-like id stays on the machine; the token still tells two runs on one card apart
        identity["uuid_token"] = token(identity["uuid"])
    identity.pop("uuid", None)
    return identity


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
        "argv": public_argv(argv if argv is not None else sys.argv),
        "scripts_sha256": {Path(p).name: sha256_file(p) for p in scripts if Path(p).is_file()},
    }


__all__ = [
    "collect",
    "hashed_hostname",
    "image_digest",
    "nccl_environment",
    "nvidia_smi_identity",
    "package_versions",
    "public_argv",
    "sha256_file",
    "smi_selector",
    "token",
    "utc_now",
]
