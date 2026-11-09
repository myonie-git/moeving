"""The card watch: who else is on a card while it is measured."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from moeving.calib.compute.campaign import SubprocessRunner
from moeving.calib.occupancy import (
    App,
    Card,
    CardWatch,
    Reading,
    drop_rows_since,
    parse_reading,
    process_tree,
    strangers,
)

GPUS = """0, GPU-aaaa1111-0000, 13621, 0
1, GPU-bbbb2222-0000, 4, 0
2, GPU-cccc3333-0000, 116528, 96
3, GPU-dddd4444-0000, [N/A], [N/A]
"""
APPS = """GPU-aaaa1111-0000, 1410134, 13598, /data80/somebody/envs/runtime/bin/python
GPU-cccc3333-0000, 424376, 116500, VLLM::EngineCore
GPU-cccc3333-0000, 3944969, 66, nvidia-cuda-mps-server
"""


def test_a_reading_keeps_the_watched_cards_and_counts_the_busy_others():
    reading = parse_reading(GPUS, APPS, ["1"])
    assert [card.index for card in reading.cards] == ["1"]
    assert reading.cards[0].apps == () and reading.cards[0].memory_used_mib == 4
    assert reading.others_busy == 2  # card 0 holds a model, card 2 computes; card 3 reports nothing
    by_uuid = parse_reading(GPUS, APPS, ["GPU-cccc3333"])  # CUDA_VISIBLE_DEVICES may name a card by UUID prefix
    assert [card.index for card in by_uuid.cards] == ["2"]
    assert [app.program for app in by_uuid.cards[0].apps] == ["VLLM::EngineCore", "nvidia-cuda-mps-server"]
    everything = parse_reading(GPUS, APPS, None)
    assert len(everything.cards) == 4 and everything.others_busy == 0
    # what is reported of another user's process is its program, not where it lives
    assert everything.cards[0].apps[0].program == "python"


def test_strangers_on_bare_metal_are_the_processes_that_do_not_descend_from_us():
    card = Card("0", "GPU-x", 2000, 99, (App(100, 800, "python"), App(200, 1200, "python")))
    assert strangers(card, {100}, own_programs=1, resolves=lambda pid: True) == ["python"]
    assert strangers(card, {100, 200}, own_programs=1, resolves=lambda pid: True) == []


def test_in_a_private_pid_namespace_the_watch_can_only_count():
    # host PIDs resolve to nothing in the container, our own program's included
    ours_alone = Card("0", "GPU-x", 800, 99, (App(1022157, 800, "[Not Found]"),))
    assert strangers(ours_alone, {11}, own_programs=1, resolves=lambda pid: False) == []
    with_another = Card("0", "GPU-x", 2100, 99, (App(1021550, 1320, "[Not Found]"), App(1022157, 800, "[Not Found]")))
    assert strangers(with_another, {11}, own_programs=1, resolves=lambda pid: False) == ["a process of another PID namespace"]


def test_process_tree_holds_our_children():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        tree = process_tree()
        assert os.getpid() in tree and child.pid in tree
        assert 1 not in tree
    finally:
        child.kill()
        child.wait()


def _watch(tmp_path: Path, readings, **kwargs) -> CardWatch:
    script = list(readings)

    def reader(selectors):
        item = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(item, Exception):
            raise item
        return item

    return CardWatch(["0"], log=tmp_path / "occupancy.jsonl", interval=3600, idle_pause=0.0, reader=reader, own_pids=lambda: {100}, resolves=lambda pid: True, **kwargs)


CLEAN = Reading((Card("0", "GPU-x", 800, 99, (App(100, 800, "python"),)),), others_busy=3)
IDLE = Reading((Card("0", "GPU-x", 4, 0, ()),))
SHARED = Reading((Card("0", "GPU-x", 9000, 100, (App(100, 800, "python"), App(555, 8200, "/home/somebody/train.py"))),), others_busy=3)


def test_busy_names_processes_and_unexplained_memory(tmp_path: Path):
    assert _watch(tmp_path, [IDLE]).busy() == []
    assert _watch(tmp_path, [SHARED]).busy() == ["card 0: 2 compute process(es) (python, train.py)"]
    hidden = Reading((Card("0", "GPU-x", 30000, 0, ()),))
    assert _watch(tmp_path, [hidden]).busy() == ["card 0: 30000 MiB in use that no listed compute process explains"]
    desktop = Reading((Card("0", "GPU-x", 300, 2, ()),))  # a display server
    assert _watch(tmp_path, [desktop]).busy() == []
    assert _watch(tmp_path, [Reading(())]).busy() == ["nvidia-smi lists none of the cards ['0']"]
    # a program of ours that is still letting go of the card is asked about again
    assert _watch(tmp_path, [SHARED, SHARED, IDLE]).wait_idle() == []


def test_a_sighting_records_the_last_clean_look_and_stops_our_program_once(tmp_path: Path):
    ticks = iter([100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0])
    stops = []
    watch = _watch(tmp_path, [CLEAN, CLEAN, SHARED, SHARED], clock=lambda: next(ticks))
    session = watch.during("main", stop=lambda: stops.append(1))  # started at 100
    for _ in range(4):
        session.sample()  # looks at 105, 110 (clean), 115, 120 (shared)
    session.__exit__(None, None, None)
    assert stops == [1]
    assert session.report["sighting"] == {"t": 115.0, "last_clean_t": 110.0, "cards": {"0": ["train.py"]}}
    assert session.report["samples"] == 4 and session.report["other_cards_busy_max"] == 3
    rows = [json.loads(line) for line in (tmp_path / "occupancy.jsonl").read_text().splitlines()]
    assert [row["cards"][0]["strangers"] for row in rows] == [0, 0, 1, 1]
    # the log is kept with the profile: no PIDs, no directories of other users
    assert "555" not in (tmp_path / "occupancy.jsonl").read_text() and "somebody" not in (tmp_path / "occupancy.jsonl").read_text()


def test_a_watch_that_cannot_ask_says_so_instead_of_failing_the_measurement(tmp_path: Path):
    watch = _watch(tmp_path, [OSError("nvidia-smi exited 255")])
    with watch.during("main") as session:
        session.sample()
    assert session.report["samples"] == 0 and session.report["failed_samples"] == 1
    assert "nvidia-smi exited 255" in session.report["unavailable"] and session.report["sighting"] is None


def test_the_watch_thread_looks_while_the_block_runs(tmp_path: Path):
    looked = threading.Event()

    def reader(selectors):
        looked.set()
        return CLEAN

    watch = CardWatch(["0"], interval=0.01, reader=reader, own_pids=lambda: {100}, resolves=lambda pid: True)
    with watch.during("main") as session:
        assert looked.wait(5)
    assert session.report["samples"] >= 1 and session.report["sighting"] is None


def test_rows_stamped_after_the_last_clean_look_are_dropped(tmp_path: Path):
    path = tmp_path / "x_time.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in [{"key": "a", "ts": 10.0}, {"key": "b", "ts": 20.0}, {"key": "c"}, {"key": "d", "ts": 30.5}]))
    assert drop_rows_since(path, 20.0) == 2
    assert [json.loads(line)["key"] for line in path.read_text().splitlines()] == ["a", "c"]
    assert drop_rows_since(path, 20.0) == 0 and drop_rows_since(tmp_path / "missing.jsonl", 0.0) == 0


def test_the_default_runner_can_be_stopped_from_another_thread(tmp_path: Path):
    runner = SubprocessRunner()
    started = time.time()
    threading.Timer(0.5, runner.terminate).start()
    code = runner([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"], tmp_path / "logs" / "x.log", dict(os.environ))
    assert code != 0 and time.time() - started < 30
    assert "up" in (tmp_path / "logs" / "x.log").read_text()
    runner.terminate()  # nothing is running: a no-op
