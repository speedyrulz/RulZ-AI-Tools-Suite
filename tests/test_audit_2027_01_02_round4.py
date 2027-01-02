"""The last round of 2027-01-02: joined describing words as evidence of what a subject is, a switch-off of AutoStop that
could not be written, and a stop that vast.ai accepted but that did not happen."""
import errno
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import webui  # noqa: E402
from rulztrainer import isolation, machine, notify  # noqa: E402

BOOT = 500_000.0


# ---------------------------------------------------------------- what the captions say of a joined trigger

@pytest.mark.parametrize("trigger, caption, fused", [
    ("emmaroman", "emmaroman, a young and beautiful woman in a red dress", "emmaromanwoman"),
    ("bobcat", "bobcat, a tall and slim man", "bobcatman"),
    ("bobcat", "bobcat, a tall and slim young man", "bobcatman"),
    ("emmaroman", "emmaroman, a black and white woman", "emmaromanwoman"),
    ("gweltman", "gweltman, a coffee and a dog", "gweltman"),
    ("gweltman", "gweltman, a coffee and small dog", "gweltman"),
    ("gweltman", "gweltman, a hat and brown dog", "gweltman"),
    ("gweltman", "gweltman, a coffee and a dog beside him", "gweltman"),
    ("gweltman", "gweltman, a selfie with a woman", "gweltman"),
    ("gweltman", "gweltman, a selfie and the other woman", "gweltman"),
    ("gweltman", "gweltman, a photo of a tall and slim woman", "gweltman")])
def test_joined_describing_words_are_evidence(trigger, caption, fused):
    assert isolation.resolve_subject("d", trigger, [caption] * 10).fused == fused


# ---------------------------------------------------------------- AutoStop

@pytest.fixture
def rental(tmp_path, monkeypatch):
    """An instance whose start time (.boot) can change, and whose stop answers with .answer."""
    r = SimpleNamespace(boot=BOOT, answer=(True, "sent"), calls=[], path=tmp_path / "_autostop.json")
    monkeypatch.setattr(machine, "booted", lambda: r.boot)

    def webui_start():
        return machine.AutoStop(r.path, grace=10, stop=lambda: (r.calls.append(1), r.answer)[1])

    def stopped():
        """Switched on, its runs done, and the stop sent at 11."""
        a = webui_start()
        a.arm(running=True)
        a.tick(False, 0, now=0)
        assert a.tick(False, 0, now=11) == r.answer
        return a
    r.webui_start, r.stopped = webui_start, stopped
    r.saved = lambda: json.loads(r.path.read_text(encoding="utf-8"))
    return r


@pytest.fixture
def full_disk(monkeypatch):
    disk = SimpleNamespace(full=False)
    real = machine.os.replace

    def replace(a, b):
        if disk.full:
            raise OSError(errno.ENOSPC, "full")
        return real(a, b)
    monkeypatch.setattr(machine.os, "replace", replace)
    return disk


@pytest.fixture
def page(monkeypatch):
    """webui.autostop_tick with nothing running; .sent: the notifications."""
    p = SimpleNamespace(sent=[])
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "_queue_waiting", lambda: 0)
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    monkeypatch.setattr(webui, "notify_post", lambda e, **k: p.sent.append(e))
    p.use = lambda a: monkeypatch.setattr(webui, "AUTOSTOP", a)
    return p


# ---- a switch-off that could not be written

@pytest.mark.parametrize("answer", [(False, "timed out"), (True, "sent")])
def test_a_switch_off_that_could_not_be_written_is_written_later(rental, full_disk, page, answer):
    rental.answer = answer
    a = rental.stopped()
    page.use(a)
    full_disk.full = True
    a.disarm("off by user")
    webui.autostop_tick()
    assert not rental.path.exists()  # (nothing could be written: no file, which means off)
    full_disk.full = False
    webui.autostop_tick()
    assert "retry_boot" not in rental.saved() and rental.saved()["last"] == "off by user"
    b = rental.webui_start()
    for now in range(0, 3000, 50):
        assert b.tick(False, 0, now=now) is None and not b.armed
    assert len(rental.calls) == 1


def test_a_switch_off_before_any_stop_is_written_later_too(rental, full_disk):
    a = rental.webui_start()
    a.arm(running=True)
    full_disk.full = True
    a.disarm()
    full_disk.full = False
    a.tick(False, 0, now=5)
    assert not rental.webui_start().armed and not rental.calls


@pytest.mark.parametrize("answer", [(False, "timed out"), (True, "sent")])
def test_what_is_written_later_keeps_the_next_start_of_the_instance_safe(rental, full_disk, answer):
    rental.answer = answer
    a = rental.webui_start()
    a.arm(running=True)
    a.tick(False, 0, now=0)
    full_disk.full = True
    a.tick(False, 0, now=11)
    assert not rental.path.exists()  # (nothing could be written: no file, which means off)
    full_disk.full = False
    a.tick(False, 0, now=14)
    assert rental.saved()["armed"] is False and rental.saved()["retry_boot"] == BOOT
    rental.boot = BOOT + 1000
    assert not rental.webui_start().active


# ---- a stop that vast.ai accepted but that did not happen

def test_an_accepted_stop_that_did_not_happen_is_asked_again(rental):
    a = rental.stopped()
    for now in (12, 30, 70):  # the machine goes down in these seconds: nothing counts down, the switch is off
        assert a.tick(False, 0, now=now) is None and not a.armed and a.seconds_left(now) is None
    assert a.tick(False, 0, now=71) is None and a.armed and a.seconds_left(71) == 540  # still here: the page says so
    assert "still on" in a.state["last"]
    assert a.tick(False, 0, now=610) is None and len(rental.calls) == 1
    assert a.tick(False, 0, now=611) == (True, "sent") and len(rental.calls) == 2
    assert not a.armed and a.seconds_left(612) is None
    a.tick(False, 0, now=700)
    assert a.tick(False, 0, now=1211) == (True, "sent")


def test_the_owner_is_told_once_that_the_instance_is_still_on(rental, page, monkeypatch):
    clock = SimpleNamespace(now=11.0)
    monkeypatch.setattr(machine.time, "time", lambda: clock.now)
    a = rental.webui_start()
    page.use(a)
    a.arm(running=True)
    a.tick(False, 0, now=0)
    assert webui.autostop_tick() == (True, "sent") and page.sent == []
    for clock.now in (100.0, 611.0, 700.0, 1211.0):
        webui.autostop_tick()
    assert len(rental.calls) == 3 and [e["kind"] for e in page.sent] == ["autostop_failed"]
    text = notify.message(page.sent[0])[1]
    assert "accepted" in text and "billing" in text


def test_a_stop_refused_the_second_time_is_told_once_and_tried_sooner(rental, page, monkeypatch):
    a = rental.stopped()
    a.tick(False, 0, now=71)
    rental.answer = (False, "timed out")
    assert a.tick(False, 0, now=611)[0] is False
    assert a.armed and a.seconds_left(611) == 60 and a.trouble
    a.trouble = ""
    assert a.tick(False, 0, now=671)[0] is False and not a.trouble
    a.tick(True, 0, now=700)  # (one stop was accepted: the file stays off for the instance's next start)
    assert rental.saved()["armed"] is False


def test_a_refused_stop_that_is_then_accepted_is_watched_too(rental):
    rental.answer = (False, "timed out")
    a = rental.stopped()
    rental.answer = (True, "sent")
    assert a.tick(False, 0, now=71) == (True, "sent") and not a.armed
    a.tick(False, 0, now=140)
    assert a.tick(False, 0, now=671) == (True, "sent") and len(rental.calls) == 3


@pytest.mark.parametrize("when", [20, 100])
@pytest.mark.parametrize("held", [(True, 0, False), (False, 1, False), (False, 0, True)])
def test_work_puts_the_second_request_off_until_it_has_been_idle_again(rental, when, held):
    a = rental.stopped()
    a.tick(False, 0, now=when - 5)
    for now in (when, 800):
        running, waiting, testing = held
        assert a.tick(running, waiting, now=now, testing=testing) is None and a.seconds_left(now) is None
    a.tick(False, 0, now=1000)
    assert a.tick(False, 0, now=1599) is None and len(rental.calls) == 1
    assert a.tick(False, 0, now=1600) == (True, "sent")
    assert rental.saved()["armed"] is False


@pytest.mark.parametrize("when", [20, 100])
def test_a_later_start_of_the_instance_is_never_stopped(rental, when):
    a = rental.stopped()
    a.tick(True, 0, now=when)
    rental.webui_start()
    rental.boot = BOOT + 1000
    b = rental.webui_start()
    for now in range(0, 3000, 50):
        assert b.tick(now < 100, 0, now=now) is None and not b.armed
    assert len(rental.calls) == 1


def test_a_restarted_webui_asks_again_on_the_same_start(rental):
    rental.stopped()
    a = rental.webui_start()
    assert not a.armed and a.active
    a.tick(False, 0, now=5000)
    assert not a.armed
    a.tick(False, 0, now=5060)
    assert a.armed and a.tick(False, 0, now=5599) is None
    assert a.tick(False, 0, now=5600) == (True, "sent") and a.trouble
    assert rental.webui_start().active


@pytest.mark.parametrize("before, after", [(None, None), (None, BOOT), (BOOT, None)])
def test_without_a_start_time_it_is_kept_in_memory_only(rental, before, after):
    rental.boot = before
    a = rental.stopped()
    a.tick(False, 0, now=100)
    assert a.tick(False, 0, now=611) == (True, "sent")
    rental.boot = after
    assert not rental.webui_start().active


@pytest.mark.parametrize("when", [12, 100])
@pytest.mark.parametrize("how", ["switch", "kill"])
def test_a_switch_off_ends_it(rental, page, monkeypatch, when, how):
    a = rental.stopped()
    a.tick(False, 0, now=when)
    page.use(a)
    if how == "switch":
        a.disarm()
    else:
        monkeypatch.setattr(webui, "_running", lambda: True)
        monkeypatch.setattr(webui.QUEUE, "snapshot", lambda strict=False: {"waiting": []})
        for name in ("reattach_job", "_job_pid", "_kill_tree"):
            monkeypatch.setattr(webui, name, lambda *a: None)
        monkeypatch.setattr(webui.JOB, "killed_pids", set())
        webui.kill_training()
    assert not a.active and not rental.webui_start().active
    assert a.tick(False, 0, now=5000) is None and len(rental.calls) == 1


def test_a_switch_off_while_the_stop_is_sent_is_kept(rental):
    a = rental.webui_start()
    a.stop = lambda: (a.disarm("off by user"), (True, "sent"))[1]
    a.arm(running=True)
    a.tick(False, 0, now=0)
    a.tick(False, 0, now=11)
    assert not a.active and not rental.webui_start().active and a.state["last"] == "off by user"


def test_switched_on_again_it_waits_for_a_new_run(rental):
    a = rental.stopped()
    a.arm()
    for now in (100, 700, 5000):
        assert a.tick(False, 0, now=now) is None and a.armed
    assert len(rental.calls) == 1 and rental.saved()["armed"] is True


@pytest.mark.parametrize("answer", [(True, "sent"), (False, "timed out")])
def test_a_disk_that_stays_full_does_not_stop_the_next_start_too(rental, full_disk, answer):
    """The run filled the disk: the switch cannot be written as off, and the instance is started again to make room."""
    rental.answer = answer
    a = rental.webui_start()
    a.arm(running=True)
    full_disk.full = True
    a.tick(False, 0, now=0)
    assert a.tick(False, 0, now=11) == answer
    rental.boot += 5000
    b = rental.webui_start()
    assert not b.active
    for now in range(20, 2000, 30):
        assert b.tick(False, 0, now=now) is None
    assert rental.calls == [1]


def test_switching_on_with_a_full_disk_keeps_the_file_there_was(rental, full_disk):
    rental.webui_start().arm(running=True)
    full_disk.full = True
    rental.webui_start().arm(running=True)
    assert rental.webui_start().armed
