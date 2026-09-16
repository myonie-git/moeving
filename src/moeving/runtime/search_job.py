"""Run one controller search in a separate process.

The serving loop exports its controller window (:meth:`Controller.export_window`),
launches ``python -m moeving.runtime.search_job --platform ... --window w.npz
--out cand.npz`` and keeps serving; when the file appears it loads the
:class:`Candidate` and installs it at the next step boundary.  Keeping the
search in its own process avoids forking the optimizer's worker pool from a
process that owns CUDA state.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from moeving.evaluator import Platform
from moeving.runtime.controller import Controller


def run_search_job(platform_ref: str, model: str, window: str | Path, out: str | Path, *, seed: int | None = None, reasons: Sequence[str] = ()) -> Path:
    platform = Platform.load(platform_ref)
    controller = Controller.from_window(platform, model, window)
    candidate = controller.propose(seed=seed, reasons=reasons)
    target = candidate.save(out)
    summary = {k: candidate.ledger.get(k) for k in ("trigger_id", "accepted", "gain_pct", "layers_switched", "bytes", "duration_ns", "search_delay_ns", "host_wall_seconds")}
    Path(str(target) + ".json").write_text(json.dumps(summary, default=float) + "\n", encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="moeving.runtime.search_job", description=__doc__)
    parser.add_argument("--platform", required=True, help="packaged platform name or platform JSON path")
    parser.add_argument("--model", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reason", action="append", default=[])
    args = parser.parse_args(argv)
    target = run_search_job(args.platform, args.model, args.window, args.out, seed=args.seed, reasons=args.reason)
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
