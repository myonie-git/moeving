#!/usr/bin/env python3
"""Execute one hash-bound arm from a prepared A100 DBO launch manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("arm", help="manifest arm name, for example dbo_off")
    args = parser.parse_args(argv)

    manifest = args.manifest.resolve()
    payload = json.loads(manifest.read_text())
    matches = [row for row in payload.get("arms", []) if row.get("name") == args.arm]
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one arm named {args.arm!r}, got {len(matches)}")
    command = list(matches[0].get("command", []))
    if not command or command[0] != "torchrun":
        raise SystemExit("manifest arm must start with torchrun")
    if "--rank0-output" not in command:
        raise SystemExit("manifest arm has no rank0 output contract")
    output = Path(command[command.index("--rank0-output") + 1])
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing result: {output}")

    torchrun = Path(sys.executable).with_name("torchrun")
    if not torchrun.is_file():
        raise SystemExit(f"torchrun is not beside the active Python: {torchrun}")
    command[0] = str(torchrun)
    print(f"[manifest-arm] {manifest} arm={args.arm}", flush=True)
    subprocess.run(command, check=True)
    if not output.is_file():
        raise SystemExit(f"arm exited successfully but did not write {output}")
    print(f"[manifest-arm] complete output={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
