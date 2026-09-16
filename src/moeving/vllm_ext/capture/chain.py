"""Chain several capture days on one host, resuming until every prompt is done.

A Python port of the shell drivers that produced the multi-day traces: for
each day directory ``<root>/<prefix><day>/`` holding ``prompts.jsonl`` (and
optionally a ``READY`` marker), wait until the selected GPUs are idle, run the
engine capture into ``<day>/run``, and retry until the number of
``run_manifest.json`` files reaches the prompt count.  A day whose manifests
are already complete is skipped.  ``--notify-cmd`` receives every status line
as its last argument (a hook for any alerting channel); nothing is built in.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path


def _stamp() -> str:
    return datetime.now().strftime("%F %T")


def gpu_memory_used_mib(gpus: Sequence[int]) -> list[int | None]:
    out = []
    for g in gpus:
        try:
            text = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(g)],
                capture_output=True, text=True, timeout=10, check=False,
            ).stdout
            digits = "".join(ch for ch in text if ch.isdigit())
            out.append(int(digits) if digits else None)
        except (OSError, subprocess.SubprocessError):
            out.append(None)
    return out


def gpus_free(gpus: Sequence[int], threshold_mib: int) -> bool:
    used = gpu_memory_used_mib(gpus)
    return all(u is not None and u <= threshold_mib for u in used)


def manifests_done(run_dir: Path) -> int:
    return sum(1 for _ in run_dir.glob("prompt_*/run_manifest.json")) if run_dir.is_dir() else 0


def count_prompts(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


class Notifier:
    def __init__(self, command: str | None):
        self.command = shlex.split(command) if command else None

    def __call__(self, message: str) -> None:
        print(f"[{_stamp()}] {message}", flush=True)
        if self.command:
            subprocess.run([*self.command, message], check=False)


def wait_gpus(gpus: Sequence[int], threshold_mib: int, notify: Notifier, *, poll_s: float = 120.0, alert_after_s: float = 180.0) -> None:
    notified = False
    t0 = time.time()
    while not gpus_free(gpus, threshold_mib):
        if not notified and time.time() - t0 >= alert_after_s:
            notify(f"GPUs {list(gpus)} busy; chain paused, resumes automatically")
            notified = True
        time.sleep(poll_s)
    if notified:
        notify(f"GPUs {list(gpus)} idle; chain resumed")


def run_day(day_dir: Path, args: argparse.Namespace, notify: Notifier) -> tuple[int, int]:
    prompts = day_dir / "prompts.jsonl"
    while args.wait_ready and not (day_dir / "READY").exists():
        time.sleep(60)
    total = count_prompts(prompts)
    run_dir = day_dir / "run"
    done = manifests_done(run_dir)
    if done >= total:
        notify(f"{day_dir.name} already complete ({done}/{total}), skip")
        return done, total
    notify(f"start {day_dir.name}: {total} prompts (done={done})")
    failures = 0
    while True:
        wait_gpus(args.gpus, args.idle_mib, notify)
        command = [
            sys.executable, "-m", "moeving.vllm_ext.capture.engine_capture",
            "--prompts-jsonl", str(prompts), "--output-dir", str(run_dir),
            "--model-dir", str(args.model_dir),
            "--tensor-parallel-size", str(len(args.gpus)),
            "--max-model-len", str(args.max_model_len), "--max-new-tokens", str(args.max_new_tokens),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--seed", str(args.seed if args.seed is not None else day_dir.name[-8:] or 0),
            "--skip-margin", str(args.skip_margin),
        ]
        env = {"CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in args.gpus)}
        with (day_dir / "capture.log").open("a", encoding="utf-8") as log:
            rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env={**dict(__import__("os").environ), **env}, check=False).returncode
        done = manifests_done(run_dir)
        if done >= total:
            break
        failures += 1
        notify(f"{day_dir.name} runner exited rc={rc} done={done}/{total} failure #{failures}; retrying")
        if failures == args.alert_after_failures:
            notify(f"{day_dir.name} failed {failures} times in a row; see {day_dir / 'capture.log'}")
        time.sleep(30)
    notify(f"{day_dir.name} done ({done}/{total})")
    return done, total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="directory holding the day directories")
    parser.add_argument("--prefix", default="", help="day directory prefix, e.g. wildchat_")
    parser.add_argument("--days", nargs="+", required=True, help="day ids, e.g. 20241106 20241107")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--idle-mib", type=int, default=1500, help="a GPU counts as idle below this memory use")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--seed", type=int, help="default: the day id")
    parser.add_argument("--skip-margin", type=int, default=0, help="0 reproduces the local campaigns (prompts of length max_model_len-1 still run)")
    parser.add_argument("--wait-ready", action="store_true", help="wait for a READY marker in each day directory")
    parser.add_argument("--alert-after-failures", type=int, default=5)
    parser.add_argument("--notify-cmd", help="command that receives each status line as its last argument")
    args = parser.parse_args(argv)
    notify = Notifier(args.notify_cmd)
    for day in args.days:
        run_day(args.root / f"{args.prefix}{day}", args, notify)
    notify(f"chain complete: {len(args.days)} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
