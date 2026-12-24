"""2.3.0 in the window: a server that is rendering is not stopped without asking, "When the queue is done",
and what happens when something changes meanwhile. The servers, the questions, the quick look at a queue and
the clock are fakes; the instance manager, with its queue and crash restarts, is the real one."""
from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPushButton

import ui_support
from rulz_comfy_launcher import control
from rulz_comfy_launcher import instance as instance_mod
from rulz_comfy_launcher.afterqueue import RESTART, STOP
from rulz_comfy_launcher.awake import ES_CONTINUOUS, ES_SYSTEM_REQUIRED
from rulz_comfy_launcher.command import launch_signature
from rulz_comfy_launcher.comfyapi import ServerStatus
from rulz_comfy_launcher.instance import Instance, State
from rulz_comfy_launcher.model import GPU_AUTO, GPU_CPU, GPU_LEAST, GpuRef, Profile
from rulz_comfy_launcher.ui import main_window, stop_dialogs, theme
from rulz_comfy_launcher.ui.stop_dialogs import CANCEL, LATER, NOW
from test_control import FakePoller, FakeRamMonitor, Recorder, log_text, qapp, two_cards   # noqa: F401

ON = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
IDLE, BUSY = (0, 0), (1, 5)


class FakeServer(Instance):
    """An instance without a process: it starts and stops when the test says so."""
    detached = False
    checking = False       # found again after the launcher was closed, not known yet whether it runs

    def start(self, profile, catalog, stop_timeout=10):
        if self.active:
            return False
        self.profile, self.catalog = profile.snapshot(), catalog
        self.signature = launch_signature(self.profile, catalog)
        self.url = f"http://127.0.0.1:{profile.port}"
        self._stop_requested, self.exit_code = False, None
        self.stops, self.kills = 0, 0
        self._set_state(State.STARTING)
        return True

    def run(self):
        self.checking = False
        self._set_state(State.RUNNING)

    def stop(self):
        if self.state in (State.STARTING, State.RUNNING):
            self.stops += 1
            self._stop_requested = True
            self._set_state(State.STOPPING)

    def force_stop(self):
        if self.active:
            self.kills += 1
            self._stop_requested = True
            self._set_state(State.STOPPING)

    def end(self, code=0):
        self.checking = False
        self.exit_code = code
        self._set_state(State.STOPPED if self._stop_requested or code == 0 else State.FAILED)

    def release(self):
        pass


class Look:
    """One quick look at a queue that is out; the test answers it."""

    def __init__(self, url, done):
        self.url, self.done, self.cancelled, self.answered = url, done, False, False

    def cancel(self):
        self.cancelled = True

    def answer(self, result):
        assert not self.answered
        self.answered = True
        if not self.cancelled:
            self.done(result)


class Boxes:
    """The questions: each takes the next answer, which may be a function run while the box is open."""

    def __init__(self):
        self.shown, self.answers, self.can_wait, self.offer = [], [], None, None

    def __call__(self, parent, title, text, details, now_text, can_wait=True, offer=None):
        self.shown.append((title, text, details, now_text))
        self.can_wait, self.offer = can_wait, offer
        assert parent._start_questions > 0
        assert self.answers, f"a question nobody expected: {title} {text}"
        answer = self.answers.pop(0)
        return answer() if callable(answer) else answer


class Rig:
    def __init__(self, window, looks, boxes, awake, clock):
        self.w, self.looks, self.boxes, self.awake, self.clock = window, looks, boxes, awake, clock
        self.guard, self.manager = window.guard, window.manager

    def start(self, profile, state=State.RUNNING):
        assert self.manager.start(profile, self.w.catalog_for(profile))
        inst = self.manager.instance(profile.id)
        if state == State.RUNNING:
            inst.run()
        return inst

    def attach(self, profile):
        """A server that kept running while the launcher was closed; ``run`` or ``end`` ends the check."""
        inst = self.start(profile, State.STARTING)
        inst.detached = inst.checking = True
        self.w._on_state_changed(profile.id)
        return inst

    def read(self, profile, busy):
        """One regular reading: True, False, or None for a failed round."""
        if busy is None:
            self.w._on_round_failed(profile.id)
        else:
            self.w._on_status(profile.id, ServerStatus(int(busy), 5 if busy else 0, (), 0.0))

    def silence(self, profile):
        self.read(profile, None)
        self.w._on_responding(profile.id, False)

    def finish_queue(self, profile):
        """Two idle readings, 15 s apart: the last look is out after this."""
        self.read(profile, False)
        self.clock.now += 15
        self.read(profile, False)

    def pending(self, profile):
        item = self.guard.pending(profile.id)
        return item.kind if item else None

    def rcl(self, cmd, name=None):
        request = {"cmd": cmd} if name is None else {"cmd": cmd, "name": name}
        return control.handle(self.w, request, control.SOURCE_RCL)


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def rig(qapp, tmp_path, monkeypatch):   # noqa: F811
    made = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "StatusPoller", FakePoller)
    monkeypatch.setattr(main_window.wslmem, "read_once", lambda *a, **k: None)
    monkeypatch.setattr(instance_mod, "Instance", FakeServer)
    monkeypatch.setattr(main_window.QApplication, "quit", lambda *_: None)
    for name in ("warning", "information", "critical", "exec"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, _n=name, **k: pytest.fail(f"a {_n} box: {a[1:]}"))

    def build(profiles, **kwargs):
        looks, boxes, awake, clock = [], Boxes(), [], Clock()
        monkeypatch.setattr(stop_dialogs, "ask_when", boxes)
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.notifier = Recorder()
        monkeypatch.setattr(window, "_request_catalog", lambda *a, **k: None)

        def read_queue(url, done, timeout_ms):
            assert timeout_ms == 1000
            looks.append(Look(url, done))
            return looks[-1]
        window.status_poller.read_queue = read_queue
        window.guard.awake._call = lambda flags: awake.append(flags) or True
        window.guard.tracker._clock = window.guard.after._clock = clock
        made.append(window)
        return Rig(window, looks, boxes, awake, clock)

    yield build
    for window in made:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def cpu(name, port, **kwargs):
    return Profile(name=name, port=port, gpu_mode=GPU_CPU, **kwargs)


# ================================================================ Stop
def test_stop_on_a_rendering_server_asks_now(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [CANCEL, NOW]
    r.w._stop_current()
    assert inst.stops == 0 and inst.state == State.RUNNING and r.looks == []   # known to be busy: no look first
    title, text, details, now_text = r.boxes.shown[0]
    assert title == "Stop 'A'?" and text == "'A' is rendering (1 running, 5 waiting)." and now_text == "Stop now"
    r.w._on_row_action(a.id)                           # the button in the list asks too
    assert inst.stops == 1 and len(r.boxes.shown) == 2 and r.w._start_questions == 0


def test_a_server_that_does_not_answer_keeps_being_busy(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.silence(a)
    assert a.id not in r.w._statuses
    r.boxes.answers = [LATER]
    r.w._stop_current()
    assert "was rendering and does not answer now" in r.boxes.shown[0][1]
    assert inst.stops == 0 and r.pending(a) == STOP


@pytest.mark.parametrize("last", ["none", "idle"])
@pytest.mark.parametrize("fresh, asks", [(IDLE, False), (None, False), (BUSY, True)])
def test_an_idle_or_unknown_server_is_looked_at_first(rig, last, fresh, asks):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    if last == "idle":
        r.read(a, False)
    r.w._stop_current()
    assert inst.stops == 0 and len(r.looks) == 1 and r.looks[0].url == inst.url
    r.boxes.answers = [CANCEL] if asks else []
    r.looks[0].answer(fresh)
    assert inst.stops == (0 if asks else 1) and len(r.boxes.shown) == int(asks)


def test_no_answer_from_one_that_was_rendering_earlier_asks(rig):
    """Its last reading was idle, but a new job may be loading a model right now."""
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.read(a, False)
    r.boxes.answers = [CANCEL]
    r.w._stop_current()
    r.looks[0].answer(None)
    assert inst.stops == 0 and "was rendering earlier" in r.boxes.shown[0][1]


@pytest.mark.parametrize("state", [State.STARTING, State.QUEUED])
def test_a_server_that_is_not_running_yet_stops_at_once(rig, state):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    if state == State.STARTING:
        inst = r.start(a, State.STARTING)
        r.w._stop_current()
        assert inst.stops == 1
    else:
        r.manager.start_many([(p, r.w.catalog_for(p)) for p in (b, a)], 100)
        assert r.manager.state(a.id) == State.QUEUED
        r.w._stop_current()
        assert r.manager.state(a.id) == State.STOPPED
    assert r.looks == [] and r.boxes.shown == []


def test_a_second_click_during_the_look_does_not_double_up(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.w._stop_current()
    r.w._stop_current()
    r.w._on_row_action(a.id)
    assert len(r.looks) == 1
    r.looks[0].answer(IDLE)
    assert inst.stops == 1
    r.w._stop_current()            # "Force stop" now: at once
    assert inst.kills == 1 and len(r.looks) == 1


def test_force_stop_works_while_a_look_is_out(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.w._stop_current()
    r.rcl("stop", "A")             # stopping from elsewhere: the button says Force stop
    assert inst.state == State.STOPPING and r.w.stop_button.text() == "Force stop"
    r.w._stop_current()
    assert inst.kills == 1
    r.looks[0].answer(BUSY)
    assert r.boxes.shown == [] and inst.stops == 1


@pytest.mark.parametrize("button", ["_stop_current", "_restart_current", "_stop_all"])
def test_the_server_ends_during_the_look(rig, button):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    getattr(r.w, button)()
    inst.end(0)
    r.looks[0].answer(IDLE)
    assert inst.stops == 0 and r.manager.state(a.id) == State.STOPPED and r.boxes.shown == []


def test_a_new_run_during_the_look_is_not_stopped(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.w._stop_current()
    look = r.looks[0]
    inst.end(0)
    r.start(a)
    look.cancelled = False         # even if the answer still came through
    look.answer(IDLE)
    assert inst.stops == 0 and inst.state == State.RUNNING


@pytest.mark.parametrize("button", ["_stop_current", "_restart_current", "_stop_all"])
def test_the_launcher_closes_during_the_look(rig, button):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    getattr(r.w, button)()
    r.w._begin_quit()
    assert inst.stops == 1 and r.looks[0].cancelled
    r.looks[0].cancelled = False
    r.looks[0].answer(BUSY)
    assert r.boxes.shown == [] and inst.stops == 1 and r.pending(a) is None and not r.manager._restart


def test_what_happened_while_the_box_was_open(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)

    def crash(answer):
        def work():
            inst.end(1)
            return answer
        return work
    r.boxes.answers = [crash(NOW)]
    r.w._stop_current()
    assert inst.stops == 0
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [crash(LATER)]
    r.w._stop_current()
    assert r.pending(a) is None

    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [lambda: (r.rcl("stop", "A"), NOW)[1]]
    r.w._stop_current()
    assert inst.stops == 1 and inst.kills == 0          # not turned into a forced stop


def test_the_buttons_work_after_a_cancelled_sign_out(rig):
    """For a minute after it the launcher still refuses commands from outside."""
    a = cpu("A", 8188)
    r = rig([a])
    r.w._session_ending = True
    inst = r.start(a)
    r.w._stop_current()
    r.looks[0].answer(IDLE)
    assert inst.stops == 1
    r.w._session_ending = False


def test_two_servers_asked_about_at_once(rig):
    """The look at A ends while the question about B is open."""
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    first, second = r.start(a), r.start(b)
    r.read(b, True)
    r.w._stop_current()
    r.boxes.answers = [lambda: (r.looks[0].answer(BUSY), r.w._stop_current(), LATER)[-1], NOW]
    r.w._on_row_action(b.id)
    assert [box[0] for box in r.boxes.shown] == ["Stop 'B'?", "Stop 'A'?"]
    assert first.stops == 1 and second.stops == 0 and r.pending(b) == STOP and r.guard._boxes_open == 0


def test_later_still_works_when_the_queue_ran_empty_during_the_box(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [lambda: (r.read(a, False), LATER)[1]]
    r.w._stop_current()
    assert r.pending(a) == STOP and inst.stops == 0
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert inst.stops == 1


def test_remote_starts_are_refused_while_the_question_is_open(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    r.start(a)
    r.read(a, True)
    replies = []
    r.boxes.answers = [lambda: (replies.append(r.rcl("start", "B")), CANCEL)[1]]
    r.w._stop_current()
    assert replies[0]["message"] == main_window.WAITING_FOR_ANSWER


def test_a_second_click_while_the_box_is_open_opens_no_second_one(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    r.boxes.answers = [lambda: (r.w._stop_all(), r.w._stop_current(), r.w._restart_current(), CANCEL)[-1]]
    r.w._stop_current()
    assert len(r.boxes.shown) == 1


# ================================================================ when the queue is done
def test_the_command_waits_for_the_queue_and_takes_a_last_look(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.w.stop_later_action.trigger()
    assert r.boxes.shown == [] and r.pending(a) == STOP
    r.read(a, False)
    r.clock.now += 10
    r.read(a, False)
    assert r.looks == []                       # not 15 s yet
    r.clock.now += 5
    r.read(a, False)
    assert len(r.looks) == 1 and inst.stops == 0
    r.read(a, False)
    assert len(r.looks) == 1                   # one last look at a time
    r.looks[0].answer(IDLE)
    assert inst.stops == 1 and r.pending(a) is None
    assert "The queue is done: stopping the server." in log_text(r.w, a)
    inst.end(0)
    assert r.manager.state(a.id) == State.STOPPED


@pytest.mark.parametrize("kind", [STOP, RESTART])
@pytest.mark.parametrize("last", [BUSY, None])
def test_a_job_that_arrives_just_before_keeps_it_waiting(rig, kind, last):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [LATER]
    (r.w._stop_current if kind == STOP else r.w._restart_current)()
    r.finish_queue(a)
    r.looks[0].answer(last)
    assert inst.stops == 0 and r.pending(a) == kind
    r.read(a, False)
    assert len(r.looks) == 1                   # counted from the start again
    r.finish_queue(a)
    r.looks[1].answer(IDLE)
    assert inst.stops == 1


@pytest.mark.parametrize("said", [True, None])
def test_a_regular_reading_during_the_last_look_wins(rig, said):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.guard.stop_when_done(a.id)
    r.finish_queue(a)
    r.read(a, said)
    r.looks[0].answer(IDLE)
    assert inst.stops == 0 and r.pending(a) == STOP


def test_not_responding_starts_the_wait_again(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.guard.stop_when_done(a.id)
    r.read(a, False)
    r.clock.now += 20
    r.silence(a)
    r.read(a, False)
    assert r.looks == [] and r.pending(a) == STOP


def test_the_row_and_the_header_show_it_with_cancel(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    inst = r.start(a)
    row = r.w._rows[a.id]
    low = r.w._items[a.id].sizeHint().height()
    assert r.w.pending_line.isHidden() and row.pending.isHidden() and r.w.stop_menu_button.isEnabled()
    r.guard.stop_when_done(a.id)
    assert not r.w.pending_line.isHidden() and r.w.pending_line.text() == "Stops when the queue is done"
    assert not row.pending.isHidden() and row.pending.text() == "Stops when the queue is done"
    assert r.w._items[a.id].sizeHint().height() > low and not r.w.stop_menu_button.isEnabled()
    assert r.w.pill.text() == "Running"        # the words elsewhere stay as they are
    r.w._select_profile(b)
    assert r.w.pending_line.isHidden() and not r.w.stop_menu_button.isEnabled()
    row.pending.cancel.click()
    assert r.pending(a) is None and row.pending.isHidden() and inst.stops == 0
    assert r.w._items[a.id].sizeHint().height() == low
    assert "The stop that was waiting for the queue was cancelled." in log_text(r.w, a)
    r.w._select_profile(a)
    r.guard.stop_when_done(a.id)
    r.w.pending_line.cancel.click()
    assert r.pending(a) is None


def test_cancel_during_the_last_look(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.guard.stop_when_done(a.id)
    r.finish_queue(a)
    r.guard.cancel_by_user(a.id)
    r.looks[0].answer(IDLE)
    assert inst.stops == 0


def test_the_idle_stop_and_a_waiting_stop_stop_it_once(rig, monkeypatch):
    """Both are due on the same reading."""
    a = cpu("A", 8188, idle_stop_minutes=1)
    r = rig([a])
    inst = r.start(a)
    calls, verdicts = [], [None, "stop"]
    stop = r.manager.stop
    monkeypatch.setattr(r.manager, "stop", lambda profile_id: (calls.append(profile_id), stop(profile_id)))
    monkeypatch.setattr(r.w.idle, "update", lambda *args: verdicts.pop(0))
    r.guard.stop_when_done(a.id)
    r.finish_queue(a)
    assert verdicts == [] and calls == [a.id] and inst.stops == 1
    assert r.pending(a) is None and r.looks == []            # no last look at a server that is stopping
    assert a.id not in r.guard.tracker._servers              # and its reading is not kept for the next run


def test_status_for_rcl_has_no_new_fields(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.guard.stop_when_done(a.id)
    assert set(r.rcl("status")["configurations"][0]) == {"name", "id", "state", "port", "url", "status",
                                                         "responding", "checked"}


@pytest.mark.parametrize("answer", [CANCEL, NOW, LATER])
@pytest.mark.parametrize("button", ["_stop_current", "_restart_current"])
def test_a_waiting_stop_does_not_take_the_answer_away(rig, button, answer):
    """SM-1: the queue gets done while the user is asked about the same server."""
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.guard.stop_when_done(a.id)
    r.read(a, True)

    def meanwhile():
        r.finish_queue(a)
        r.read(a, False)
        assert r.looks == [] and inst.stops == 0
        return answer
    r.boxes.answers = [meanwhile]
    getattr(r.w, button)()
    if answer == CANCEL:
        assert inst.stops == 0 and r.pending(a) == STOP
        r.read(a, False)                       # the next idle reading carries it out
        r.looks[0].answer(IDLE)
        assert inst.stops == 1 and not r.manager._restart
    elif answer == NOW:
        assert inst.stops == 1 and bool(r.manager._restart) == (button == "_restart_current")
    else:
        assert inst.stops == 0 and r.pending(a) == (RESTART if button == "_restart_current" else STOP)


def test_a_last_look_that_is_out_when_the_box_opens(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.guard.stop_when_done(a.id)
    r.finish_queue(a)
    r.guard.tracker.reading(a.id, True)
    r.boxes.answers = [lambda: (r.looks[0].answer(IDLE), CANCEL)[1]]
    r.w._restart_current()
    assert inst.stops == 0 and r.pending(a) == STOP
    r.read(a, False)
    r.looks[1].answer(IDLE)
    assert inst.stops == 1


def test_a_waiting_stop_waits_for_the_quick_look_of_a_click(rig):
    """The user pressed Restart: the stop must not come first and make that click do nothing."""
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.guard.stop_when_done(a.id)
    r.read(a, False)
    r.w._restart_current()
    r.clock.now += 15
    r.read(a, False)
    assert len(r.looks) == 1
    r.looks[0].answer(IDLE)
    assert r.manager.restart_pending(a.id)


def test_a_waiting_stop_waits_for_restart_anyway(rig, monkeypatch):
    a, b = (Profile(name=n, port=p, gpu_mode=GPU_AUTO) for n, p in (("A", 8188), ("B", 8189)))
    r = rig([a, b], gpus=two_cards())
    inst = r.start(a)
    r.start(b)
    r.guard.stop_when_done(a.id)

    def confirm(*x, **k):
        r.finish_queue(a)
        assert r.looks == [] and inst.stops == 0
        return True
    monkeypatch.setattr(r.w, "_confirm", confirm)
    r.w._restart_current()
    r.looks[0].answer(IDLE)
    assert inst.stops == 1 and r.manager.restart_pending(a.id)


def test_nothing_fires_while_the_stop_all_box_is_open(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    first, second = r.start(a), r.start(b)
    r.read(b, True)
    r.guard.stop_when_done(a.id)
    r.read(a, True)

    def meanwhile():
        r.finish_queue(a)
        assert r.looks == []
        return CANCEL
    r.boxes.answers = [meanwhile]
    r.w._stop_all()
    assert first.stops == second.stops == 0
    r.read(a, False)
    r.looks[0].answer(IDLE)
    assert first.stops == 1 and second.stops == 0


def test_a_box_about_another_server_holds_nothing_up(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    first = r.start(a)
    r.start(b)
    r.read(b, True)
    r.guard.stop_when_done(a.id)
    r.boxes.answers = [lambda: (r.finish_queue(a), r.looks[0].answer(IDLE), CANCEL)[-1]]
    r.w._on_row_action(b.id)
    assert first.stops == 1


def test_the_idle_stop_waits_for_the_question_too(rig):
    a = cpu("A", 8188, idle_stop_minutes=1)
    r = rig([a])
    inst = r.start(a)
    r.w.idle._clock = r.clock
    r.w.idle.start(a.id, 1)
    r.read(a, True)

    def meanwhile():
        for _ in range(3):
            r.clock.now += 60
            r.read(a, False)
        assert inst.stops == 0
        return CANCEL
    r.boxes.answers = [meanwhile]
    r.w._stop_current()
    assert inst.stops == 0
    r.read(a, False)
    assert inst.stops == 1


@pytest.mark.parametrize("button", ["_stop_current", "_stop_all"])
def test_the_idle_stop_waits_for_a_quick_look(rig, button):
    """RG-2, and it still comes when nothing was stopped."""
    a = cpu("A", 8188, idle_stop_minutes=1)
    r = rig([a])
    inst = r.start(a)
    r.w.idle._clock = r.clock
    r.w.idle.start(a.id, 1)
    r.read(a, False)
    r.clock.now += 60
    getattr(r.w, button)()
    r.read(a, False)
    assert inst.stops == 0
    r.boxes.answers = [CANCEL]
    r.looks[0].answer(BUSY)
    assert inst.stops == 0
    r.read(a, False)
    assert inst.stops == 1


def test_a_restart_is_not_turned_into_an_idle_stop(rig):
    a = cpu("A", 8188, idle_stop_minutes=1)
    r = rig([a])
    inst = r.start(a)
    r.w.idle._clock = r.clock
    r.w.idle.start(a.id, 1)
    r.read(a, False)
    r.clock.now += 60
    r.w._restart_current()
    r.read(a, False)
    r.looks[0].answer(IDLE)
    assert inst.stops == 1 and r.manager.restart_pending(a.id)


# ================================================================ a server that is still being checked
@pytest.mark.parametrize("button", ["_stop_current", "_restart_current"])
@pytest.mark.parametrize("fresh, answer", [(IDLE, None), (None, None), (BUSY, CANCEL), (BUSY, NOW)])
def test_a_server_being_checked_is_looked_at(rig, button, fresh, answer):
    """SM-2: it kept running while the launcher was closed, so it may be rendering."""
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.attach(a)
    getattr(r.w, button)()
    assert inst.stops == 0 and [look.url for look in r.looks] == [inst.url]
    r.boxes.answers = [answer] if answer else []
    r.looks[0].answer(fresh)
    assert len(r.boxes.shown) == int(answer is not None)
    if answer:
        assert r.boxes.can_wait is False and "still checking" in r.boxes.shown[0][2]
        assert r.boxes.shown[0][1] == "'A' is rendering."
    stopped = answer != CANCEL
    assert inst.stops == int(stopped)
    assert r.manager.restart_pending(a.id) == (stopped and button == "_restart_current")


def test_it_is_looked_at_every_time(rig):
    """No regular readings keep "busy" up to date for it."""
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.attach(a)
    r.boxes.answers = [CANCEL, CANCEL]
    r.w._stop_current()
    r.looks[0].answer(BUSY)
    r.w._stop_current()
    r.looks[1].answer(None)                    # rendering a moment ago, silent now: still asks
    assert "does not answer now" in r.boxes.shown[1][1]
    r.w._stop_current()
    r.looks[2].answer(IDLE)
    assert inst.stops == 1 and len(r.boxes.shown) == 2


def test_running_when_the_look_returns_gives_the_normal_box(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.attach(a)
    r.w._stop_current()
    inst.run()
    r.boxes.answers = [LATER]
    r.looks[0].answer(BUSY)
    assert r.boxes.can_wait is True and r.pending(a) == STOP and inst.stops == 0


@pytest.mark.parametrize("button", ["_stop_current", "_restart_current", "_stop_all"])
@pytest.mark.parametrize("when", ["look", "box"])
def test_the_check_says_it_does_not_run_any_more(rig, button, when):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.attach(a)
    getattr(r.w, button)()
    if when == "look":
        inst.end(0)
        r.looks[0].answer(BUSY)
        assert r.boxes.shown == []
    else:
        r.boxes.answers = [lambda: (inst.end(0), NOW)[1]]
        r.looks[0].answer(BUSY)
    assert inst.stops == 0 and r.manager.state(a.id) == State.STOPPED and not r.manager.is_busy(a.id)
    assert r.guard.tracker.busy_ids() == [] and not r.guard.awake.on


def test_stop_all_later_keeps_a_rendering_server_that_is_being_checked(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    checked, idle = r.attach(a), r.start(b)
    r.boxes.answers = [LATER]
    r.w._stop_all()
    looks = {look.url: look for look in r.looks}
    looks[checked.url].answer(BUSY)
    looks[idle.url].answer(IDLE)
    assert "'A' (rendering)" in r.boxes.shown[0][2] and "'B'" in r.boxes.shown[0][2]
    r.looks[2].answer(IDLE)
    assert checked.stops == 0 and idle.stops == 1
    assert r.pending(a) == STOP and not r.w.pending_line.isHidden()      # shown, and it can be cancelled
    assert "once the check has shown that it still runs" in log_text(r.w, a)
    checked.run()
    assert r.pending(a) == STOP and checked.stops == 0
    r.finish_queue(a)
    r.looks[3].answer(IDLE)
    assert checked.stops == 1


def test_stop_all_now_and_no_answer_stop_a_server_being_checked(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    insts = [r.attach(a), r.attach(b)]
    r.boxes.answers = [NOW]
    r.w._stop_all()
    r.looks[0].answer(BUSY)
    r.looks[1].answer(None)
    assert [i.stops for i in insts] == [1, 1]


def test_a_waiting_stop_ends_with_a_check_that_finds_nothing(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.attach(a)
    r.boxes.answers = [LATER]
    r.w._stop_all()
    r.looks[0].answer(BUSY)
    inst.end(0)
    assert r.pending(a) is None and r.manager._stop_when_done == set() and r.w.pending_line.isHidden()


def test_rcl_and_force_stop_do_not_look_at_a_server_being_checked(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.attach(a)
    r.rcl("stop", "A")
    assert inst.stops == 1 and r.looks == []
    r.w._stop_current()
    assert inst.kills == 1 and r.looks == [] and r.boxes.shown == []


# ================================================================ Restart
def with_a_warning(rig):
    a, b = (Profile(name=n, port=p, gpu_mode=GPU_AUTO) for n, p in (("A", 8188), ("B", 8189)))
    r = rig([a, b], gpus=two_cards())
    r.start(b)
    return r, a


@pytest.mark.parametrize("state", [State.STARTING, State.RUNNING])
@pytest.mark.parametrize("ended", [False, True])
def test_a_stop_during_restart_anyway_is_not_undone(rig, monkeypatch, state, ended):
    """SM-3: rcl stops the server while "Restart anyway?" is open."""
    r, a = with_a_warning(rig)
    inst = r.start(a, state)

    def confirm(*x, **k):
        r.rcl("stop", "A")
        if ended:
            inst.end(0)
        return True
    monkeypatch.setattr(r.w, "_confirm", confirm)
    r.w._restart_current()
    assert r.looks == [] and not r.manager._restart and r.manager._queue == []
    assert inst.stops == 1 and inst.state == (State.STOPPED if ended else State.STOPPING)
    assert "A was not restarted" in r.w.statusBar().currentMessage()


def test_a_server_that_becomes_ready_during_restart_anyway_is_restarted(rig, monkeypatch):
    r, a = with_a_warning(rig)
    inst = r.start(a, State.STARTING)
    monkeypatch.setattr(r.w, "_confirm", lambda *x, **k: (inst.run(), True)[1])
    r.w._restart_current()
    r.looks[0].answer(IDLE)
    assert inst.stops == 1 and r.manager.restart_pending(a.id)


def test_restart_now_and_later(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [CANCEL, NOW]
    r.w._restart_current()
    assert inst.stops == 0 and r.boxes.shown[0][0] == "Restart 'A'?" and r.boxes.shown[0][3] == "Restart now"
    r.w._restart_current()
    assert inst.stops == 1 and r.manager.restart_pending(a.id)
    inst.end(0)
    r.manager._run_restart(a.id)
    assert inst.state == State.STARTING


def test_a_deferred_restart_uses_the_settings_of_the_click(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    a.extra_args = "--one"
    r.boxes.answers = [LATER]
    r.w._restart_current()
    assert r.pending(a) == RESTART
    assert r.w.pending_line.text().startswith("Restarts when the queue is done, with the settings from ")
    a.extra_args = "--half-typ"                 # typed on while it waits
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert inst.stops == 1 and r.manager._restart[a.id][0].extra_args == "--one"
    inst.end(0)
    r.manager._run_restart(a.id)
    assert inst.profile.extra_args == "--one" and "Settings changed" in r.w.notice.text()


def test_restart_again_takes_the_settings_of_the_second_click(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    r.boxes.answers = [LATER, CANCEL, LATER]
    a.extra_args = "--one"
    r.w._restart_current()
    a.extra_args = "--two"
    r.w._restart_current()                      # Cancel keeps the first one
    assert "Waiting already: restarts when the queue is done" in r.boxes.shown[1][2]
    assert r.guard.pending(a.id).payload[0].extra_args == "--one"
    r.w._restart_current()
    assert r.guard.pending(a.id).payload[0].extra_args == "--two"


def test_an_edit_during_the_look_is_not_used(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    a.extra_args = "--one"
    r.w._restart_current()
    a.extra_args = "--one --tw"
    r.looks[0].answer(IDLE)
    assert r.manager._restart[a.id][0].extra_args == "--one"


def later_restart(r, a):
    r.read(a, True)
    r.boxes.answers.append(LATER)
    r.w._restart_current()
    assert r.pending(a) == RESTART


def test_a_refused_deferred_restart_leaves_the_old_server_running(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    inst = r.start(a)
    a.port = 8190
    later_restart(r, a)
    ui_support.FakePortWatcher.open_ports = {8190}       # another program took it meanwhile
    notices = []
    r.w._tray_notice = notices.append
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert inst.stops == 0 and inst.state == State.RUNNING and r.pending(a) is None
    assert not r.manager._restart and r.w.pending_line.isHidden()
    assert "Port 8190 is already in use" in log_text(r.w, a) and "It keeps running" in log_text(r.w, a)
    assert len(notices) == 1 and "A was not restarted and keeps running: Port 8190" in notices[0]
    assert "A was not restarted" in r.w.statusBar().currentMessage()


def test_only_new_warnings_refuse_a_deferred_restart(rig, monkeypatch):
    a, b, c = (Profile(name=n, port=p, gpu_mode=GPU_AUTO) for n, p in (("A", 8188), ("B", 8189), ("C", 8190)))
    r = rig([a, b, c], gpus=two_cards())
    inst = r.start(a)
    r.start(b)
    asked = []
    monkeypatch.setattr(r.w, "_confirm", lambda title, text, *x, **k: asked.append(text) or True)
    later_restart(r, a)
    assert len(asked) == 1                       # "both use ..." with B, accepted at the click
    accepted = r.guard.pending(a.id).payload[2]
    assert accepted
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert inst.stops == 1 and len(asked) == 1   # nothing new: no box, no refusal

    inst.end(0)
    r.manager._restart.clear()
    inst = r.start(a)
    later_restart(r, a)
    r.start(c)                                   # a new clash nobody said yes to
    r.finish_queue(a)
    r.looks[1].answer(IDLE)
    assert inst.stops == 0 and inst.state == State.RUNNING
    text = log_text(r.w, a)
    assert "but the server was not restarted: " in text and "both use" in text and "'C'" in text


@pytest.mark.parametrize("taken", [True, False])
def test_a_changed_port_is_looked_at_when_it_restarts(rig, monkeypatch, taken):
    """A1: the port was edited again meanwhile, so the watcher does not watch the one from the click."""
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    a.port = 8190
    later_restart(r, a)
    a.port = 8191
    r.w._sync_watched_ports()
    probed = []
    monkeypatch.setattr(main_window, "probe_port", lambda port, timeout=0.3: probed.append((port, timeout)) or taken)
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert probed == [(8190, 0.3)]
    assert inst.stops == int(not taken) and bool(r.manager._restart) == (not taken)
    assert ("Port 8190 is already in use" in log_text(r.w, a)) == taken


@pytest.mark.parametrize("port, other", [(8188, 8189), (8190, 8190)])
def test_no_port_is_probed_that_our_own_servers_use(rig, monkeypatch, port, other):
    a, b = cpu("A", 8188), cpu("B", other)
    r = rig([a, b])
    r.start(a)
    later_restart(r, a)
    r.guard.pending(a.id).payload[0].port = port
    r.start(b)
    monkeypatch.setattr(main_window, "probe_port", lambda *x, **k: pytest.fail("a port was probed"))
    r.finish_queue(a)
    r.looks[0].answer(IDLE)


def test_the_low_ram_check_is_left_out(rig, monkeypatch):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    later_restart(r, a)
    monkeypatch.setattr(r.w, "_ram_warning", lambda *x, **k: pytest.fail("the RAM was read"))
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert inst.stops == 1


@pytest.mark.parametrize("in_tray", [False, True])
def test_least_used_is_picked_when_it_restarts(rig, monkeypatch, in_tray):
    a = Profile(name="A", port=8188, gpu_mode=GPU_LEAST, gpus=[])
    r = rig([a], gpus=two_cards())
    r.start(a)
    later_restart(r, a)
    assert r.guard.pending(a.id).payload[0].gpu_mode == GPU_LEAST
    now = [replace(card, memory_used=used) for card, used in zip(two_cards(), (30000, 0))]
    if in_tray:                                  # the monitor is stopped there: a fresh reading is taken
        r.w._in_tray = True
        monkeypatch.setattr(main_window, "read_gpus_once", lambda timeout_seconds=5.0: now)
    else:
        r.w.gpu_monitor._gpus = now
    r.finish_queue(a)
    r.looks[0].answer(IDLE)
    assert [g.uuid for g in r.manager._restart[a.id][0].gpus] == ["GPU-bbbb"]


def test_a_restart_waits_while_a_start_question_is_open(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    later_restart(r, a)
    r.w._start_questions = 1
    r.finish_queue(a)
    assert r.looks == []
    r.w._start_questions = 0
    r.read(a, False)
    r.w._start_questions = 1
    r.looks[0].answer(IDLE)
    assert inst.stops == 0 and r.pending(a) == RESTART
    r.w._start_questions = 0
    r.read(a, False)
    r.looks[1].answer(IDLE)
    assert inst.stops == 1


def test_a_job_that_comes_while_restart_asks_about_a_warning(rig, monkeypatch):
    a, b, c = (Profile(name=n, port=p, gpu_mode=GPU_AUTO) for n, p in (("A", 8188), ("B", 8189), ("C", 8190)))
    r = rig([a, b, c], gpus=two_cards())
    inst = r.start(a)
    r.start(b)
    monkeypatch.setattr(r.w, "_confirm", lambda *x, **k: True)
    r.w._restart_current()
    r.start(c)

    def confirm(*x, **k):
        r.read(a, True)                          # rendering now
        return True
    monkeypatch.setattr(r.w, "_confirm", confirm)
    r.boxes.answers = [CANCEL]
    r.looks[0].answer(IDLE)
    assert len(r.boxes.shown) == 1 and inst.stops == 0


# ================================================================ crashes
def test_a_crash_with_a_waiting_stop_is_not_restarted(rig):
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.guard.stop_when_done(a.id)
    inst.end(1)
    assert r.manager.state(a.id) == State.FAILED and r.manager._queue == [] and r.pending(a) is None
    assert ("crashed", "A", 1) in r.w.notifier.calls
    assert "Not restarted: it was going to stop when its queue is done." in log_text(r.w, a)
    inst = r.start(a)                            # a later run is not affected
    inst.end(1)
    assert r.manager.state(a.id) == State.QUEUED


def test_a_cancelled_stop_allows_the_crash_restart_again(rig):
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    inst = r.start(a)
    r.guard.stop_when_done(a.id)
    r.guard.cancel_by_user(a.id)
    inst.end(1)
    assert r.manager.state(a.id) == State.QUEUED


@pytest.mark.parametrize("restarts", [True, False])
def test_a_crash_with_a_waiting_restart_uses_the_old_settings(rig, restarts):
    a = cpu("A", 8188, restart_on_crash=restarts)
    r = rig([a])
    inst = r.start(a)
    a.extra_args = "--new"
    later_restart(r, a)
    inst.end(1)
    assert r.pending(a) is None and "The new settings were not used." in log_text(r.w, a)
    assert [p.extra_args for p, _c, _t in r.manager._queue] == ([""] if restarts else [])


def test_the_last_line_goes_into_the_log_file(rig):
    a = cpu("A", 8188, log_to_file=True)
    r = rig([a])
    inst = r.start(a)
    later_restart(r, a)
    inst.end(1)
    files = list(r.w._logs_dir().rglob("*.log"))
    assert files and "The new settings were not used." in files[0].read_text(encoding="utf-8")


def crash(r, inst, back):
    """It crashes, and its automatic restart waits ("queued") or has got to STARTING or RUNNING."""
    inst.end(1)
    assert r.manager.state(inst.profile_id) == State.QUEUED
    if back != State.QUEUED:
        r.manager._queue_timer.stop()
        r.manager._start_next()
        assert inst.state == State.STARTING
    if back == State.RUNNING:
        inst.run()


BACK = [State.QUEUED, State.STARTING, State.RUNNING]


@pytest.mark.parametrize("back", BACK)
@pytest.mark.parametrize("answer", [NOW, LATER, CANCEL])
def test_a_crash_while_the_stop_box_is_open(rig, back, answer):
    """RG-1: Stop also ends the automatic restart."""
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [lambda: (crash(r, inst, back), answer)[1]]
    r.w._stop_current()
    state = r.manager.state(a.id)
    if answer == CANCEL:
        assert state == back and inst.stops == 0 and r.pending(a) is None
    elif answer == LATER and back == State.RUNNING:
        assert state == State.RUNNING and r.pending(a) == STOP
    else:
        assert r.manager._queue == [] and r.pending(a) is None
        assert state == (State.FAILED if back == State.QUEUED else State.STOPPING)
        assert "Its automatic restart is stopped too." in log_text(r.w, a)


@pytest.mark.parametrize("back", BACK[:2])
@pytest.mark.parametrize("result", [IDLE, None])
def test_a_crash_during_the_quick_look_of_a_stop(rig, back, result):
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    inst = r.start(a)
    r.w._stop_current()
    crash(r, inst, back)
    r.looks[0].answer(result)
    assert r.manager._queue == [] and r.boxes.shown == []
    assert r.manager.state(a.id) == (State.FAILED if back == State.QUEUED else State.STOPPING)


@pytest.mark.parametrize("when", ["look", "box"])
def test_a_server_someone_started_meanwhile_is_not_stopped(rig, when):
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    crash(r, inst, State.RUNNING)               # this run is an automatic restart itself

    def meanwhile():
        inst.end(1)
        r.start(a)
        return NOW
    if when == "box":
        r.read(a, True)
        r.boxes.answers = [meanwhile]
        r.w._stop_current()
    else:
        r.w._stop_current()
        meanwhile()
        r.looks[0].answer(IDLE)
    assert inst.stops == 0 and inst.state == State.RUNNING


def test_a_stop_of_the_new_run_is_not_taken_for_a_second_click(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.w._stop_current()
    inst.end(1)
    r.start(a)
    r.w._stop_current()
    assert len(r.looks) == 2 and r.looks[0].cancelled
    r.looks[1].answer(IDLE)
    assert inst.stops == 1


@pytest.mark.parametrize("when", ["look", "box", "second look"])
@pytest.mark.parametrize("answer", [NOW, LATER])
@pytest.mark.parametrize("back", BACK[:2])
def test_a_crash_during_stop_all_does_not_bring_it_back(rig, when, answer, back):
    a, b = cpu("A", 8188, restart_on_crash=True), cpu("B", 8189)
    r = rig([a, b])
    inst = r.start(a)
    r.start(b)
    r.read(b, True)
    r.boxes.answers = [lambda: (crash(r, inst, back) if when == "box" else None, answer)[1]]
    r.w._stop_all()
    if when == "look":
        crash(r, inst, back)
    r.looks[0].answer(IDLE)
    if when == "second look" and answer == LATER:
        crash(r, inst, back)
        r.looks[1].answer(IDLE)
    assert r.manager._queue == [] and inst.state in (State.FAILED, State.STOPPING)
    assert (r.pending(b) == STOP) == (answer == LATER)


# ================================================================ everything that cancels
@pytest.mark.parametrize("how", ["stop", "force", "rcl", "rcl-all", "restart-now", "stop-all-now", "logoff",
                                 "exit"])
@pytest.mark.parametrize("kind", [STOP, RESTART])
def test_what_waits_is_dropped_by(rig, how, kind):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.boxes.answers = [LATER, NOW]
    (r.w._stop_current if kind == STOP else r.w._restart_current)()
    r.finish_queue(a)
    look = r.looks[0]
    r.w.SESSION_STOP_WAIT_MS = r.w.SESSION_KILL_WAIT_MS = 1
    if how not in ("rcl", "rcl-all", "logoff", "exit", "force"):
        r.read(a, True)
    {"stop": r.w._stop_current, "force": lambda: r.w._force_stop(a.id), "rcl": lambda: r.rcl("stop", "A"),
     "rcl-all": lambda: r.rcl("stop-all"), "restart-now": r.w._restart_current, "stop-all-now": r.w._stop_all,
     "logoff": r.w._on_commit_data, "exit": r.w._begin_quit}[how]()
    assert r.pending(a) is None and r.manager._stop_when_done == set()
    assert (inst.stops + inst.kills >= 1) and bool(r.manager._restart) == (how == "restart-now")
    before = (inst.stops, inst.kills)
    look.answer(IDLE)
    assert (inst.stops, inst.kills) == before
    if how in ("rcl", "rcl-all", "logoff", "exit", "force"):
        assert len(r.boxes.shown) == 1            # none of these asks


def test_a_deleted_configuration_leaves_nothing(rig, monkeypatch):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    inst = r.start(a)
    r.read(a, True)
    inst.end(0)
    monkeypatch.setattr(r.w, "_confirm", lambda *x, **k: True)
    r.w._delete_profile()
    assert a.id not in r.guard._runs and r.guard.tracker._servers == {} and a.id not in r.w._logs


def test_nothing_fires_when_the_launcher_is_closing(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.guard.stop_when_done(a.id)
    r.finish_queue(a)
    r.w._session_ending = True
    r.looks[0].answer(IDLE)
    assert inst.stops == 0
    r.finish_queue(a)
    assert len(r.looks) == 1
    r.w._session_ending = False


def test_a_cancelled_sign_out_leaves_a_working_guard(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a)
    r.read(a, True)
    r.guard.stop_when_done(a.id)
    r.w.SESSION_STOP_WAIT_MS = r.w.SESSION_KILL_WAIT_MS = 1
    r.w._on_commit_data()
    assert not r.guard.awake.on
    r.w._session_end_cancelled()
    assert not r.guard.awake.on and r.guard.tracker.busy_ids() == []
    inst.end(0)
    inst = r.start(a)
    r.read(a, True)
    assert r.guard.awake.on
    r.guard.stop_when_done(a.id)
    r.finish_queue(a)
    r.looks[-1].answer(IDLE)
    assert inst.stops == 1


# ================================================================ Stop all
def mixed(rig, **kwargs):
    names = ("Busy", "Idle", "Starting", "Queued", "Silent")
    profiles = [cpu(n, 8188 + i, **kwargs) for i, n in enumerate(names)]
    r = rig(profiles)
    busy, idle, starting, queued, silent = profiles
    insts = {p.name: r.start(p, State.STARTING if p is starting else State.RUNNING)
             for p in (busy, idle, starting, silent)}
    r.read(busy, True)
    r.read(idle, False)
    r.manager._queue.append((queued.snapshot(), r.w.catalog_for(queued), 10))
    r.manager._queue_timer.start(1000)
    return r, profiles, insts


def test_stop_all_with_nothing_running_is_immediate(rig):
    a = cpu("A", 8188)
    r = rig([a])
    inst = r.start(a, State.STARTING)
    r.w._stop_all()
    assert inst.stops == 1 and r.looks == [] and r.boxes.shown == []


@pytest.mark.parametrize("busy", [True, False])
def test_stop_all_during_an_exit_asks_nothing(rig, busy):
    """SM-4: the tray menu still works while the launcher waits for its servers to stop."""
    a, kept = cpu("A", 8188), cpu("Kept", 8189)
    r = rig([a, kept])
    r.start(a)
    inst = r.start(kept)
    r.read(kept, busy)
    r.w._quitting = True
    r.w._stop_all()
    assert inst.stops == 1 and r.boxes.shown == [] and r.looks == []


def test_no_looks_and_an_exit_do_nothing(rig):
    r = rig([cpu("A", 8188)])
    done = []
    r.guard._look_at_all([], done.append)
    r.w._quitting = True
    r.guard._look_at_all([], done.append)
    assert done == [{}]


def test_stop_all_looks_at_the_unknown_ones_together(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    insts = [r.start(a), r.start(b)]
    r.w._stop_all()
    r.w._stop_all()
    assert len(r.looks) == 2                      # both at once, and no second round
    r.looks[1].answer(IDLE)
    assert [i.stops for i in insts] == [0, 0]
    r.looks[0].answer(None)
    assert [i.stops for i in insts] == [1, 1] and r.boxes.shown == []


@pytest.mark.parametrize("new_run", [False, True])
def test_stop_all_remembers_who_was_rendering_at_the_click(rig, new_run):
    """RG-3: one idle reading that comes while the others are looked at is not a done queue."""
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    first, second = r.start(a), r.start(b)
    r.read(a, True)
    r.w._stop_all()
    if new_run:
        first.end(0)
        r.start(a)
    r.read(a, False)
    r.boxes.answers = [] if new_run else [LATER]
    r.looks[0].answer(IDLE)
    if new_run:
        assert first.stops == second.stops == 1
        return
    assert "'A' (rendering)" in r.boxes.shown[0][2] and first.stops == 0 and r.pending(a) == STOP


def test_stop_all_mixed_now(rig):
    r, _profiles, insts = mixed(rig)
    r.boxes.answers = [NOW]
    r.w._stop_all()
    assert len(r.looks) == 2
    for look in r.looks:
        look.answer(IDLE)
    title, text, details, now_text = r.boxes.shown[0]
    assert text == "1 server is rendering." and "'Busy' (1 running, 5 waiting)" in details
    assert "stops now either way: 'Idle', 'Starting' and 'Silent'" in details
    assert "will not start: 'Queued'" in details and now_text == "Stop all now"
    assert all(i.stops == 1 for i in insts.values()) and r.manager._queue == []


def test_stop_all_mixed_when_the_queue_is_done(rig):
    r, (busy, idle, _starting, queued, silent), insts = mixed(rig, restart_on_crash=True)

    def meanwhile():
        r.read(silent, True)                       # rendering by now: it moves to the other group
        return LATER
    r.boxes.answers = [meanwhile]
    r.w._stop_all()
    for look in list(r.looks):
        look.answer(IDLE)
    # At once: nothing waits to start any more, the starting one stops, the busy ones wait.
    assert r.manager._queue == [] and not r.manager._queue_timer.isActive()
    assert r.manager.state(queued.id) == State.STOPPED
    assert insts["Starting"].stops == 1 and insts["Busy"].stops == insts["Silent"].stops == 0
    assert r.pending(busy) == r.pending(silent) == STOP
    # The idle one is looked at once more: a job may have come while the box was open.
    assert insts["Idle"].stops == 0 and len(r.looks) == 3
    r.looks[2].answer(IDLE)
    assert insts["Idle"].stops == 1 and r.pending(idle) is None
    insts["Silent"].end(1)                         # a crash does not bring it back
    assert r.manager.state(silent.id) == State.FAILED
    r.finish_queue(busy)
    r.looks[3].answer(IDLE)
    assert insts["Busy"].stops == 1


def test_stop_all_later_keeps_a_server_whose_job_came_during_the_box(rig):
    r, (busy, idle, *_rest), insts = mixed(rig)
    r.boxes.answers = [LATER]
    r.w._stop_all()
    for look in list(r.looks):
        look.answer(IDLE)
    late = {look.url: look for look in r.looks[2:]}
    late[insts["Idle"].url].answer(BUSY)
    late[insts["Silent"].url].answer(None)
    assert insts["Idle"].stops == 0 and r.pending(idle) == STOP and insts["Silent"].stops == 1


def test_stop_all_later_does_not_bring_back_a_crashed_one(rig):
    r, (_busy, idle, *_rest), insts = mixed(rig, restart_on_crash=True)
    r.boxes.answers = [LATER]
    r.w._stop_all()
    for look in list(r.looks):
        look.answer(IDLE)
    insts["Idle"].end(1)                           # crashed while it was looked at again
    assert r.manager.state(idle.id) == State.QUEUED
    for look in r.looks[2:]:
        look.answer(None)
    assert r.manager.state(idle.id) != State.QUEUED and r.manager._queue == []


def test_stop_all_cancel_changes_nothing(rig):
    r, (_b, _i, _s, queued, _silent), insts = mixed(rig)
    r.boxes.answers = [CANCEL]
    r.w._stop_all()
    for look in r.looks:
        look.answer(IDLE)
    assert all(i.stops == 0 for i in insts.values()) and r.manager.state(queued.id) == State.QUEUED


def test_stop_all_from_the_tray_shows_the_window_for_the_question(rig, monkeypatch):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    shown = []
    r.w._in_tray = True
    monkeypatch.setattr(r.w, "show_and_raise", lambda: shown.append(1))
    r.boxes.answers = [CANCEL]
    r.w._stop_all()
    assert shown == [1]


# ================================================================ closing
class CloseBox:
    def __init__(self, monkeypatch, press=None):
        self.box = self.default = None
        self.primary = []

        def run(box):
            self.text = box.informativeText()
            self.formats = {label.objectName(): label.textFormat() for label in box.findChildren(QLabel)}
            self.default = box.defaultButton().text() if box.defaultButton() else None
            buttons = {b.text(): b for b in box.buttons()}
            self.primary = [t for t, b in buttons.items() if b.property("primary")]
            monkeypatch.setattr(box, "clickedButton", lambda: buttons.get(press))
            return 0
        monkeypatch.setattr(QMessageBox, "exec", run)


class Tray:
    def hide(self): pass
    def showMessage(self, *a): pass
    def setToolTip(self, *a): pass


def test_the_close_box_says_what_is_lost(rig, monkeypatch):
    a, b, kept, waits = (cpu(n, 8188 + i) for i, n in enumerate(("A", "B", "Kept", "Waits")))
    r = rig([a, b, kept, waits])
    for p in (a, b, kept, waits):
        r.start(p).detached = p in (kept, waits)
    r.w._tray = Tray()
    r.read(a, True)
    r.read(kept, True)
    r.guard.stop_when_done(waits.id)
    box = CloseBox(monkeypatch)
    r.w.close()
    assert "'A' is rendering and would lose its job." in box.text
    assert "'Kept' is rendering too. Exit leaves it running" in box.text
    assert "'Waits' was going to stop when its queue is done. That needs the launcher." in box.text
    assert "'B'" not in box.text
    assert box.default == "Keep running in the tray" and box.primary == ["Keep running in the tray"]
    assert r.pending(waits) == STOP and r.w.control_available()     # cancelled: all goes on


def test_a_name_in_the_close_box_is_not_read_as_html(rig, monkeypatch):
    a = cpu("<b>A</b><br>", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    box = CloseBox(monkeypatch)
    r.w.close()
    assert "'<b>A</b><br>' is rendering" in box.text and "job.\n\nInstances" in box.text
    plain = Qt.TextFormat.PlainText
    assert box.formats["qt_msgbox_label"] == plain and box.formats["qt_msgbox_informativelabel"] == plain


def test_the_close_box_without_anything_to_lose_is_as_before(rig, monkeypatch):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.w._tray = Tray()
    box = CloseBox(monkeypatch)
    r.w.close()
    assert box.text == "Instances belong to the launcher: they stop when it exits."
    assert box.default is None


def test_without_a_tray_cancel_is_the_default(rig, monkeypatch):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    r.w._tray = None
    box = CloseBox(monkeypatch)
    r.w.close()
    assert box.default.replace("&", "") == "Cancel"


@pytest.mark.parametrize("kind", [STOP, RESTART])
def test_exit_with_something_waiting_for_a_server_that_keeps_running(rig, monkeypatch, kind):
    kept, other = cpu("Kept", 8188), cpu("Other", 8189)
    r = rig([kept, other])
    inst = r.start(kept)
    inst.detached = True
    plain = r.start(other)
    r.read(kept, True)
    r.boxes.answers = [LATER]
    (r.w._stop_current if kind == STOP else r.w._restart_current)()
    r.finish_queue(kept)
    CloseBox(monkeypatch, "Exit")
    r.w._tray = None
    r.w.close()
    assert r.w._quitting and plain.stops == 1 and r.pending(kept) is None
    r.looks[0].answer(IDLE)
    assert inst.stops == 0 and inst.state == State.RUNNING and not r.manager._restart


# ================================================================ keep awake
def test_the_pc_is_kept_awake_while_a_queue_runs(rig):
    a, b = cpu("A", 8188), cpu("B", 8189)
    r = rig([a, b])
    inst = r.start(a)
    r.start(b)
    r.read(a, False)
    assert r.awake == []
    r.read(a, True)
    r.silence(a)
    r.read(b, True)
    assert r.awake == [ON]
    r.read(b, False)
    assert r.awake == [ON]
    inst.end(1)
    assert r.awake == [ON, ES_CONTINUOUS]


def test_two_hours_without_an_answer(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    r.clock.now += 7200
    r.read(a, None)
    r.read(a, None)
    assert r.awake == [ON, ES_CONTINUOUS]
    assert log_text(r.w, a).count("No answer for 2 hours") == 1
    r.read(a, True)
    assert r.awake[-1] == ON


def test_the_two_hours_hold_without_any_reading(rig, qapp):   # noqa: F811
    """RG-4: a server that is being checked gets one look and no regular readings."""
    a = cpu("A", 8188)
    r = rig([a])
    r.attach(a)
    r.boxes.answers = [CANCEL]
    r.w._stop_current()
    r.looks[0].answer(BUSY)
    timer = r.guard._awake_timer
    assert r.awake == [ON] and timer.isActive() and timer.interval() <= 60_000
    r.clock.now += 7199
    timer.timeout.emit()
    assert r.awake == [ON] and timer.isActive()
    r.clock.now += 1
    timer.setInterval(1)
    QTest.qWait(30)
    assert r.awake == [ON, ES_CONTINUOUS] and not timer.isActive()


def test_the_preference_applies_at_once(rig):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w)
    assert dialog.keep_awake.isChecked()
    dialog.keep_awake.setChecked(False)
    r.w._apply_preferences(dialog)
    assert r.w.store.settings.keep_awake is False and r.awake == [ON, ES_CONTINUOUS]
    dialog.keep_awake.setChecked(True)
    r.w._apply_preferences(dialog)
    assert r.awake == [ON, ES_CONTINUOUS, ON]
    dialog.close()


@pytest.mark.parametrize("how", ["_begin_quit", "_finish_quit", "_on_commit_data"])
def test_it_is_always_let_go_at_the_end(rig, how):
    a = cpu("A", 8188)
    r = rig([a])
    r.start(a)
    r.read(a, True)
    r.w.SESSION_STOP_WAIT_MS = r.w.SESSION_KILL_WAIT_MS = 1
    getattr(r.w, how)()
    assert r.awake == [ON, ES_CONTINUOUS] and not r.guard.awake.on and not r.guard._awake_timer.isActive()
    r.w._session_ending = False


# ================================================================ the real box and the header
def test_the_question_box(qapp, tmp_path, monkeypatch):   # noqa: F811
    theme.ensure_theme(qapp, "dark")
    seen = {}

    def press(label):
        def run():
            box = QApplication.activeModalWidget()
            buttons = {b.text().replace("&", ""): b for b in box.buttons()}
            seen.update({t: (bool(b.property("primary")), bool(b.property("danger"))) for t, b in buttons.items()})
            seen["default"] = box.defaultButton().text()
            if label is None:
                box.reject()                       # Escape or the title bar's X
            else:
                buttons[label].click()
        QTimer.singleShot(0, run)
        return stop_dialogs.ask_when(None, "Stop 'A'?", "'A' is <b>rendering</b>.", "Details.", "Stop now")

    assert press("Stop now") == NOW and press("When the queue is done") == LATER
    assert press("Cancel") == CANCEL and press(None) == CANCEL
    assert seen == {"Stop now": (False, True), "When the queue is done": (True, False),
                    "Cancel": (False, False), "default": "When the queue is done"}


def test_the_question_box_without_waiting(qapp):   # noqa: F811
    seen = []

    def run():
        box = QApplication.activeModalWidget()
        seen.extend(b.text().replace("&", "") for b in box.buttons())
        seen.append(box.defaultButton().text().replace("&", ""))
        box.reject()
    QTimer.singleShot(0, run)
    assert stop_dialogs.ask_when(None, "Stop 'A'?", "Text.", "Details.", "Stop now", False) == CANCEL
    assert sorted(seen[:2]) == ["Cancel", "Stop now"] and seen[2] == "Cancel"


def test_the_name_keeps_its_room_at_the_smallest_window(rig, qapp):   # noqa: F811
    """A4: the menu button shares the place of Stop. As in 2.2.6, "Main ComfyUI" is not cut."""
    a = cpu("Main ComfyUI", 8188)
    r = rig([a])
    r.w.resize(1100, 640)
    r.w.show()
    widths = set()
    place = r.w.stop_button.fontMetrics().horizontalAdvance("Force stop") + 30
    for state in (None, State.STARTING, State.RUNNING):
        if state == State.STARTING:
            inst = r.start(a, state)
        elif state == State.RUNNING:
            inst.run()
        for _ in range(5):
            qapp.processEvents()
        assert r.w.stop_menu_button.isVisible() == (state == State.RUNNING)
        # The buttons as wide as in 2.2.6, and the whole name next to them.
        widths.add(r.w.restart_button.mapTo(r.w, r.w.restart_button.rect().topLeft()).x()
                   - r.w.stop_button.mapTo(r.w, r.w.stop_button.rect().topLeft()).x())
        assert r.w.title.width() >= r.w.title.fontMetrics().horizontalAdvance("Main ComfyUI")
    assert len(widths) == 1 and widths.pop() <= place + 10
    group = r.w.stop_menu_button.parentWidget()
    assert group.minimumWidth() == group.maximumWidth()   # with every font, not only the one here
    force = r.w.stop_button.fontMetrics().horizontalAdvance("Force stop") + 30
    needed = r.w.stop_button.minimumWidth() + 2 + r.w.stop_menu_button.width()
    assert group.width() <= max(force, needed)            # no wider than the two buttons are
    assert r.w.stop_menu_button.width() >= 32 and r.w.stop_menu_button.height() >= 32
    assert r.w.stop_button.width() >= r.w.stop_button.fontMetrics().horizontalAdvance("Stop") + 30


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_the_header_fits_the_smallest_window(rig, qapp, mode):   # noqa: F811
    a = cpu("A configuration with quite a long name", 8188)
    r = rig([a], settings={"theme": mode})
    r.w.resize(r.w.minimumSize())
    r.w.show()
    r.start(a)
    a.extra_args = "--changed"
    r.guard._arm(a.id, RESTART, (a.snapshot(), None, frozenset()))
    qapp.processEvents()
    assert r.w.width() == r.w.minimumWidth() and r.w.notice.isVisible() and r.w.pending_line.isVisible()
    main = r.w.tabs.parentWidget()
    assert main.minimumSizeHint().width() <= main.width()
    for button in (r.w.start_button, r.w.stop_button, r.w.stop_menu_button, r.w.restart_button, r.w.open_button,
                   r.w.pending_line.cancel):
        assert button.mapTo(r.w, button.rect().topRight()).x() < r.w.width()
    assert isinstance(r.w.pending_line.cancel, QPushButton)
    assert r.w.stop_menu_button.geometry().left() >= r.w.stop_button.geometry().right()


def test_the_waiting_line_shows_a_name_that_looks_like_html_as_it_is(qapp):   # noqa: F811
    from rulz_comfy_launcher.ui.stop_dialogs import PendingLine
    line = PendingLine()
    line.set_pending("Waiting for 'Flux <s>old</s>'")
    assert "&lt;s&gt;old&lt;/s&gt;" in line._label.toolTip()
    line.set_pending("Stops when the queue is done")
    assert line._label.toolTip() == "Stops when the queue is done"
