"""Clock-settle probe: how long must the card be heated before its SM clock is steady?

Datacenter cards settle in seconds (they only need to leave the idle state);
consumer cards slide from boost into a thermal steady state over minutes, and
timing during that slide is what produced the historical RTX 3090 repeat
spread.  The probe drives dense GEMMs, samples ``nvidia-smi`` and reports the
first time after which the remaining clock trace stays within 3 %.  The
campaign turns that into the bench's ``--soak-seconds``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

STEADY_BAND = 0.03


def smi_sample(selector: str = "0") -> list[float]:
    """``[sm_mhz, power_w, temp_c]`` of the GPU ``selector`` (index or UUID); NaN when unavailable."""

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(selector),
                "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip().split("\n")[0]
        return [float(x) for x in out.split(",")]
    except Exception:  # noqa: BLE001 - diagnostic sampling must never abort the probe
        return [float("nan")] * 3


def settle_time(trace: Sequence[dict[str, Any]], band: float = STEADY_BAND) -> tuple[float, float]:
    """``(settle_s, steady_mhz)``: first sample after which the trace stays within ``band``."""

    if not trace:
        raise ValueError("empty clock trace")
    mh = [float(x["sm_mhz"]) for x in trace]
    settle = float(trace[-1]["t"])
    for i in range(len(mh)):
        tail = mh[i:]
        if tail and (max(tail) - min(tail)) / max(statistics.median(tail), 1) <= band:
            settle = float(trace[i]["t"])
            break
    steady = float(statistics.median(mh[-max(3, len(mh) // 4) :]))
    if not steady > 0:
        raise ValueError("the clock probe read no SM clock (nvidia-smi selector does not match the CUDA device?)")
    return settle, steady


def soak_seconds_for(settle_s: float) -> int:
    """The bench soak the campaign uses for a measured settle time."""

    return int(settle_s * 1.5 + 10)


def probe(seconds: float = 300.0, interval: float = 5.0, device: int = 0) -> dict[str, Any]:
    """Heat the GPU and record the clock trace (needs torch + a CUDA device)."""

    import torch

    from moeving.calib.provenance import smi_selector, token

    dev = torch.device("cuda", device)
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    uuid = getattr(props, "uuid", None)
    selector = f"GPU-{uuid}" if uuid and not str(uuid).startswith("GPU-") else (str(uuid) if uuid else smi_selector(device))
    heat = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev) * 0.02
    out = torch.empty_like(heat)
    trace: list[dict[str, Any]] = []
    t0 = time.time()
    nxt = 0.0
    while time.time() - t0 < seconds:
        for _ in range(50):
            torch.matmul(heat, heat, out=out)
        torch.cuda.synchronize()
        el = time.time() - t0
        if el >= nxt:
            mhz, pw, tp = smi_sample(selector)
            trace.append({"t": round(el, 1), "sm_mhz": mhz, "power_w": pw, "temp_c": tp})
            print(f"  t={el:6.1f}s  clk={mhz:7.1f}MHz  {pw:6.1f}W  {tp:5.1f}C", flush=True)
            nxt = el + interval
    settle, steady = settle_time(trace)
    return {
        "device": props.name,
        "uuid_token": token(uuid) if uuid else None,  # the serial-like id itself stays on the machine
        "sampled_by": "uuid" if uuid else "index",
        "sm": props.multi_processor_count,
        "cc": f"{props.major}.{props.minor}",
        "probe_seconds": seconds,
        "trace": trace,
        "settle_s": settle,
        "steady_mhz": steady,
        "peak_mhz": max(x["sm_mhz"] for x in trace),
        "final_temp_c": trace[-1]["temp_c"],
        "final_power_w": trace[-1]["power_w"],
        "soak_seconds": soak_seconds_for(settle),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = probe(args.seconds, args.interval, args.device)
    summary = {k: v for k, v in result.items() if k != "trace"}
    print(json.dumps(summary, indent=1), flush=True)
    print(f"RECOMMEND --soak-seconds {result['soak_seconds']}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
