"""Who else is on a card while it is measured.

A calibration describes a card that was measured alone.  On a rented machine
that is given.  On a shared one nothing reserves a card, and somebody's job can
land on it in the middle of a campaign; the preflight looks once, before the
first stage, and would never know.  :class:`CardWatch` keeps looking.  It asks
``nvidia-smi`` who is on the watched cards

* before a GPU program of ours starts: the card must be idle;
* every few seconds while the program runs.

When another compute process shows up, the watch records the sighting, stops
our program (the other job is not disturbed further, and no time goes into
measurements that would be thrown away) and reports the last moment the card
was seen clean.  Whatever was measured after that moment is discarded by the
caller.

What counts as "ours".  ``nvidia-smi`` lists the compute processes of a card
under the PIDs the *host* knows them by.  On bare metal, and in a container
that shares the host's PID namespace (``docker run --pid=host``), a listed PID
is ours when it descends from this process and foreign otherwise.  In a
container with its own PID namespace the host's PIDs resolve to nothing, our
own program's included; there the watch can only count: a card running one
program of ours lists one process, and a second one is somebody else's.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Memory in use on a card that no listed compute process explains.  A headless card idles at
# a few MiB; a display server takes tens to hundreds.  Above this, something the process list
# does not show (a driver that hides other containers' processes) is using the card.
IDLE_MEMORY_MAX_MIB = 1024
# another card counts as busy in the log when it computes or holds a model
BUSY_UTILIZATION_PCT = 10
BUSY_MEMORY_MIB = 1024


@dataclass(frozen=True)
class App:
    pid: int
    used_mib: int
    name: str

    @property
    def program(self) -> str:
        """The program's name without its directory: what is kept of another user's process."""

        return Path(self.name).name or "?"


@dataclass(frozen=True)
class Card:
    index: str
    uuid: str
    memory_used_mib: int
    utilization_pct: int
    apps: tuple[App, ...] = ()


@dataclass(frozen=True)
class Reading:
    cards: tuple[Card, ...]  # the watched cards
    others_busy: int = 0  # cards outside the watch that compute or hold a model


def _number(text: str) -> int:
    try:
        return int(float(text.strip()))
    except ValueError:  # "[N/A]", "[Not Supported]"
        return 0


def _smi(args: Sequence[str]) -> str:
    done = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20, check=False)
    if done.returncode != 0:
        raise OSError(f"nvidia-smi exited {done.returncode}: {done.stderr.strip()[:200]}")
    return done.stdout


def parse_reading(gpus: str, apps: str, selectors: Sequence[str] | None) -> Reading:
    """``--query-gpu=index,uuid,memory.used,utilization.gpu`` and ``--query-compute-apps=gpu_uuid,pid,used_memory,process_name`` (csv, noheader, nounits)."""

    by_uuid: dict[str, list[App]] = {}
    for line in apps.splitlines():
        fields = [f.strip() for f in line.split(",", 3)]
        if len(fields) == 4 and fields[1].isdigit():
            by_uuid.setdefault(fields[0], []).append(App(int(fields[1]), _number(fields[2]), fields[3]))
    wanted = None if selectors is None else [str(s).strip() for s in selectors]
    cards, others_busy = [], 0
    for line in gpus.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 4:
            continue
        index, uuid = fields[0], fields[1]
        card = Card(index, uuid, _number(fields[2]), _number(fields[3]), tuple(by_uuid.get(uuid, ())))
        # a CUDA_VISIBLE_DEVICES entry is an index or a (possibly abbreviated) UUID
        if wanted is None or any(s == index or (s.startswith("GPU-") and uuid.startswith(s)) for s in wanted):
            cards.append(card)
        elif card.utilization_pct >= BUSY_UTILIZATION_PCT or card.memory_used_mib >= BUSY_MEMORY_MIB:
            others_busy += 1
    return Reading(tuple(cards), others_busy)


def read_cards(selectors: Sequence[str] | None = None) -> Reading:
    """Ask ``nvidia-smi`` about the watched cards (all cards when ``selectors`` is None)."""

    gpus = _smi(["--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"])
    apps = _smi(["--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader,nounits"])
    return parse_reading(gpus, apps, selectors)


def process_tree(root: int | None = None) -> set[int]:
    """PIDs of ``root`` (default: this process) and of everything that descends from it."""

    root = os.getpid() if root is None else root
    parents: dict[int, int] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return {root}
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            stat = Path("/proc", entry, "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue  # the process ended while we were reading
        tail = stat.rsplit(")", 1)[-1].split()  # the program name may hold spaces and brackets
        if len(tail) >= 2 and tail[1].lstrip("-").isdigit():
            parents[int(entry)] = int(tail[1])
    tree = {root}
    grew = True
    while grew:
        grew = False
        for pid, parent in parents.items():
            if parent in tree and pid not in tree:
                tree.add(pid)
                grew = True
    return tree


def pid_resolves(pid: int) -> bool:
    """The PID names a process of this PID namespace."""

    return Path("/proc", str(pid)).exists()


def strangers(card: Card, own: set[int], *, own_programs: int, resolves: Callable[[int], bool] = pid_resolves) -> list[str]:
    """Program names of the compute processes on ``card`` that are not ours."""

    mine = sum(1 for app in card.apps if app.pid in own)
    foreign = [app.program for app in card.apps if app.pid not in own and resolves(app.pid)]
    unmapped = [app for app in card.apps if app.pid not in own and not resolves(app.pid)]
    # PIDs of another namespace: our own programs are among them, under names we cannot read
    excess = len(unmapped) - max(0, own_programs - mine)
    return foreign + ["a process of another PID namespace"] * max(0, excess)


class WatchSession:
    """One watched run of a GPU program; ``report`` is complete once the ``with`` block ends."""

    def __init__(self, watch: CardWatch, label: str, stop: Callable[[], None] | None) -> None:
        self.watch = watch
        self.label = label
        self.stop = stop
        self.report: dict[str, Any] = {}
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples = 0
        self._failures = 0
        self._last_error = ""
        self._others: list[int] = []
        self._load: list[float] = []
        self._sighting: dict[str, Any] | None = None
        self._started = watch.clock()
        self._last_clean = self._started

    def __enter__(self) -> WatchSession:
        self._thread = threading.Thread(target=self._loop, name=f"card-watch:{self.label}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        self.report = {
            "label": self.label,
            "interval_s": self.watch.interval,
            "samples": self._samples,
            "failed_samples": self._failures,
            "seconds": round(self.watch.clock() - self._started, 1),
            "other_cards_busy_median": statistics.median(self._others) if self._others else None,
            "other_cards_busy_max": max(self._others) if self._others else None,
            "load_average_median": round(statistics.median(self._load), 1) if self._load else None,
            "sighting": self._sighting,
        }
        if self._failures and not self._samples:
            self.report["unavailable"] = self._last_error

    def _loop(self) -> None:
        while not self._halt.wait(self.watch.interval):
            self.sample()

    def sample(self) -> None:
        watch = self.watch
        asked = watch.clock()
        try:
            reading = watch.reader(watch.selectors)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self._failures += 1
            self._last_error = f"{type(exc).__name__}: {exc}"[:200]
            return
        own = watch.own_pids()
        seen = {card.index: strangers(card, own, own_programs=watch.own_programs, resolves=watch.resolves) for card in reading.cards}
        seen = {index: names for index, names in seen.items() if names}
        self._samples += 1
        self._others.append(reading.others_busy)
        try:
            load = round(os.getloadavg()[0], 1)
        except OSError:
            load = None
        if load is not None:
            self._load.append(load)
        watch.write(
            {
                "t": round(asked, 2),
                "label": self.label,
                "cards": [{"index": c.index, "mem_mib": c.memory_used_mib, "util_pct": c.utilization_pct, "apps": len(c.apps), "strangers": len(seen.get(c.index, []))} for c in reading.cards],
                "others_busy": reading.others_busy,
                "load1": load,
            }
        )
        if not seen:
            self._last_clean = asked
            return
        if self._sighting is None:
            self._sighting = {"t": round(asked, 2), "last_clean_t": round(self._last_clean, 2), "cards": seen}
            if self.stop is not None:
                try:
                    self.stop()
                except Exception as exc:  # noqa: BLE001 - the sighting is on record either way
                    self._sighting["stop_error"] = f"{type(exc).__name__}: {exc}"[:200]


class CardWatch:
    """Looks at the watched cards before and while a GPU program of ours runs (see module docstring).

    ``selectors`` are the cards as ``CUDA_VISIBLE_DEVICES`` names them (None: every
    card); ``own_programs`` is how many of our processes one card runs at a time.
    """

    def __init__(
        self,
        selectors: Sequence[str] | None,
        *,
        log: Path | None = None,
        interval: float = 5.0,
        own_programs: int = 1,
        idle_memory_max_mib: int = IDLE_MEMORY_MAX_MIB,
        idle_attempts: int = 3,
        idle_pause: float = 2.0,
        reader: Callable[[Sequence[str] | None], Reading] = read_cards,
        own_pids: Callable[[], set[int]] = process_tree,
        resolves: Callable[[int], bool] = pid_resolves,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.selectors = None if selectors is None else [str(s) for s in selectors]
        self.log = log
        self.interval = float(interval)
        self.own_programs = int(own_programs)
        self.idle_memory_max_mib = int(idle_memory_max_mib)
        self.idle_attempts = int(idle_attempts)
        self.idle_pause = float(idle_pause)
        self.reader = reader
        self.own_pids = own_pids
        self.resolves = resolves
        self.clock = clock
        self._write_lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        if self.log is None:
            return
        with self._write_lock:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

    def busy(self) -> list[str]:
        """Why the watched cards are not idle right now (empty: they are).

        Raises ``OSError`` when ``nvidia-smi`` cannot be asked.
        """

        reading = self.reader(self.selectors)
        if not reading.cards:
            return [f"nvidia-smi lists none of the cards {self.selectors}"]
        problems = []
        for card in reading.cards:
            if card.apps:
                names = sorted({app.program for app in card.apps})
                problems.append(f"card {card.index}: {len(card.apps)} compute process(es) ({', '.join(names)})")
            elif card.memory_used_mib > self.idle_memory_max_mib:
                problems.append(f"card {card.index}: {card.memory_used_mib} MiB in use that no listed compute process explains")
        return problems

    def wait_idle(self) -> list[str]:
        """``busy()``, asked again a few times: a program of ours that just ended may still be releasing the card."""

        problems: list[str] = []
        for attempt in range(max(1, self.idle_attempts)):
            problems = self.busy()
            if not problems:
                break
            if attempt + 1 < self.idle_attempts:
                time.sleep(self.idle_pause)
        return problems

    def during(self, label: str, stop: Callable[[], None] | None = None) -> WatchSession:
        """Context manager: sample every ``interval`` seconds while the block runs; ``stop`` is called once on a sighting."""

        return WatchSession(self, label, stop)


def drop_rows_since(path: Path, since: float) -> int:
    """Remove the JSONL rows of ``path`` stamped (``ts``) at or after ``since``; returns how many."""

    path = Path(path)
    if not path.is_file():
        return 0
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            stamp = json.loads(line).get("ts")
        except (ValueError, AttributeError):
            stamp = None
        if isinstance(stamp, (int, float)) and stamp >= since:
            dropped += 1
        else:
            kept.append(line)
    if dropped:
        path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return dropped


__all__ = [
    "IDLE_MEMORY_MAX_MIB",
    "App",
    "Card",
    "CardWatch",
    "Reading",
    "WatchSession",
    "drop_rows_since",
    "parse_reading",
    "pid_resolves",
    "process_tree",
    "read_cards",
    "strangers",
]
