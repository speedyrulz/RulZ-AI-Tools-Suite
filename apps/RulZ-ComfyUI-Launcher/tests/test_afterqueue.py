"""2.3.0: when a queue counts as done, what is known about each server, and keeping the PC awake. No Qt."""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from rulz_comfy_launcher import awake as awake_mod
from rulz_comfy_launcher.afterqueue import RESTART, STOP, AfterQueue, BusyTracker
from rulz_comfy_launcher.awake import ES_CONTINUOUS, ES_SYSTEM_REQUIRED, KeepAwake
from rulz_comfy_launcher.model import Settings

ON = ES_CONTINUOUS | ES_SYSTEM_REQUIRED


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


# ---------------------------------------------------------------- the queue is done
def test_done_needs_two_idle_readings_and_15_seconds(clock):
    after = AfterQueue(clock)
    after.arm("a", STOP)
    assert after.reading("a", False) is False
    clock.now += 5
    assert after.reading("a", False) is False      # two, but only 5 s
    clock.now += 9.9
    assert after.reading("a", False) is False
    clock.now += 0.1
    assert after.reading("a", False) is True


def test_one_idle_reading_is_never_enough(clock):
    after = AfterQueue(clock)
    after.arm("a", STOP)
    after.reading("a", False)
    clock.now += 3600
    assert after.due("a") is False
    assert after.reading("a", False) is True


@pytest.mark.parametrize("between", [True, None])
def test_a_busy_or_failed_reading_starts_the_wait_again(clock, between):
    after = AfterQueue(clock)
    after.arm("a", STOP)
    after.reading("a", False)
    clock.now += 14
    assert after.reading("a", between) is False
    clock.now += 5
    assert after.reading("a", False) is False
    clock.now += 14
    assert after.reading("a", False) is False
    clock.now += 1
    assert after.reading("a", False) is True


def test_arming_again_replaces_and_counts_from_zero(clock):
    after = AfterQueue(clock)
    first = after.arm("a", RESTART, "old")
    after.reading("a", False)
    clock.now += 20
    second = after.arm("a", RESTART, "new")
    assert after.get("a") is second and second is not first and second.payload == "new"
    assert after.reading("a", False) is False


def test_servers_do_not_mix(clock):
    after = AfterQueue(clock)
    after.arm("a", STOP)
    after.reading("a", False)
    clock.now += 20
    assert after.reading("b", False) is False and after.get("b") is None
    assert after.reading("a", False) is True


def test_the_text_names_the_time_of_the_settings(clock):
    asked = datetime(2026, 12, 24, 14, 32)
    after = AfterQueue(clock, lambda: asked)
    assert after.arm("a", STOP).text(asked) == "Stops when the queue is done"
    item = after.arm("a", RESTART)
    assert item.short_text() == "Restarts when the queue is done"
    assert item.text(asked) == "Restarts when the queue is done, with the settings from 14:32"
    assert item.text(datetime(2026, 12, 25, 1, 0)).endswith("with the settings from 2026-12-24 14:32")


# ---------------------------------------------------------------- last known busy
def test_busy_stays_until_a_reading_says_idle_or_the_run_ends(clock):
    tracker = BusyTracker(clock)
    assert not tracker.busy("a") and not tracker.seen_busy("a")
    tracker.reading("a", True)
    clock.now += 10_000
    assert tracker.busy("a") and tracker.busy_ids() == ["a"] and tracker.silent_seconds("a") == 10_000
    tracker.reading("a", False)
    assert not tracker.busy("a") and tracker.seen_busy("a") and tracker.silent_seconds("a") == 0
    tracker.ended("a")
    assert not tracker.seen_busy("a") and tracker.busy_ids() == []


# ---------------------------------------------------------------- keep awake
def test_awake_while_any_server_is_busy(clock):
    calls = []
    keep, tracker = KeepAwake(lambda f: calls.append(f) or True), BusyTracker(clock)
    keep.update(True, tracker)
    assert calls == []
    tracker.reading("a", True)
    tracker.reading("b", True)
    keep.update(True, tracker)
    keep.update(True, tracker)
    tracker.reading("a", False)
    keep.update(True, tracker)
    assert calls == [ON] and keep.on
    tracker.ended("b")
    keep.update(True, tracker)
    assert calls == [ON, ES_CONTINUOUS] and not keep.on


def test_awake_gives_up_after_two_hours_without_an_answer_and_says_so_once(clock):
    calls = []
    keep, tracker = KeepAwake(lambda f: calls.append(f) or True), BusyTracker(clock)
    tracker.reading("a", True)
    tracker.reading("b", True)
    assert keep.update(True, tracker) == []
    clock.now += 7199
    tracker.reading("b", True)
    assert keep.update(True, tracker) == []
    clock.now += 1
    assert keep.update(True, tracker) == ["a"] and keep.on     # b still answers
    assert keep.update(True, tracker) == []
    clock.now += 7200
    assert keep.update(True, tracker) == ["b"] and not keep.on
    tracker.reading("a", True)                                  # it answers again: awake again
    assert keep.update(True, tracker) == [] and keep.on
    assert calls == [ON, ES_CONTINUOUS, ON]


def test_awake_off_in_the_settings_and_release(clock):
    calls = []
    keep, tracker = KeepAwake(lambda f: calls.append(f) or True), BusyTracker(clock)
    tracker.reading("a", True)
    keep.update(False, tracker)
    assert calls == []
    keep.update(True, tracker)
    keep.update(False, tracker)
    assert calls == [ON, ES_CONTINUOUS]
    keep.update(True, tracker)
    keep.release()
    keep.release()
    assert calls == [ON, ES_CONTINUOUS] * 2


def test_a_refused_call_is_tried_again(clock):
    answers, calls = [False, True], []
    keep, tracker = KeepAwake(lambda f: calls.append(f) or answers.pop(0)), BusyTracker(clock)
    tracker.reading("a", True)
    keep.update(True, tracker)
    assert not keep.on
    keep.update(True, tracker)
    assert keep.on and calls == [ON, ON]


@pytest.mark.skipif(sys.platform == "win32", reason="other systems only")
def test_the_real_call_does_nothing_off_windows():
    assert awake_mod._set_execution_state(ON) is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_the_real_call_works_on_windows():
    assert awake_mod._set_execution_state(ON) is True
    assert awake_mod._set_execution_state(ES_CONTINUOUS) is True


def test_the_logic_does_not_need_qt():
    code = ("import sys; import rulz_comfy_launcher.afterqueue, rulz_comfy_launcher.awake; "
            "sys.exit(any(m.startswith('PySide6') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent).returncode == 0


# ---------------------------------------------------------------- the setting
def test_keep_awake_is_on_by_default_and_saved():
    assert Settings().keep_awake is True and Settings.from_dict({}).keep_awake is True
    assert Settings.from_dict({"keep_awake": False}).keep_awake is False
    assert Settings.from_dict({"keep_awake": "no"}).keep_awake is True
    assert Settings(keep_awake=False).to_dict()["keep_awake"] is False
