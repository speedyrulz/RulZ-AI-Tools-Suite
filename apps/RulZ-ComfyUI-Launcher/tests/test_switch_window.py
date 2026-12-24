"""2.7.0 in the window: "Switch to this server", its menus, and everything that can get in its way. The
instance manager and the render guard are the real ones; processes, queue readings, drives and questions are
fakes."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from rulz_comfy_launcher import control, detached, wininstance
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.model import BACKEND_WINDOWS, GPU_AUTO, GPU_LEAST, GPU_SELECT, GpuRef, Profile
from rulz_comfy_launcher.switcher import STOP_MARGIN
from rulz_comfy_launcher.ui import main_window, server_menu
from rulz_comfy_launcher.ui.stop_dialogs import CANCEL, LATER, NOW

from test_drive_check_window import check, log_text  # noqa: F401 - fixtures
from test_render_guard import BUSY, IDLE, FakeServer, cpu, qapp, rig  # noqa: F401 - fixtures


class FakeKept(FakeServer):
    """A server that keeps running when the launcher closes, without a process."""
    detached = True
    gone = Signal(str)

    def __init__(self, profile_id, job, records, log_lines, parent=None):
        super().__init__(profile_id, job, parent)

    def set_log_lines(self, lines):
        pass

    def wsl_distro(self):
        return ""


class FakeWindows(FakeServer):
    windows = True


@pytest.fixture(autouse=True)
def _other_backends(monkeypatch):
    monkeypatch.setattr(detached, "DetachedInstance", FakeKept)
    monkeypatch.setattr(wininstance, "WindowsInstance", FakeWindows)


def card(name, port, uuid="GPU-aaaa", **kwargs):
    return Profile(name=name, port=port, gpu_mode=GPU_SELECT, gpus=[GpuRef(uuid=uuid, name=uuid)], **kwargs)


class Switch:
    """A rig with the switch's clock and short helpers."""

    def __init__(self, r, drives, shown):
        self.r, self.drives, self.shown = r, drives, shown
        self.w, self.control = r.w, r.w.switch
        self.control.switcher._clock = r.clock
        self.answered = 0

    def go(self, profile):
        self.control.switch_to(profile)

    def step(self):
        QApplication.processEvents()
        self.control.tick()

    def look(self, result=IDLE):
        """Answer every quick look that is out."""
        while self.answered < len(self.r.looks):
            look = self.r.looks[self.answered]
            self.answered += 1
            if not look.answered:
                look.answer(result)
        self.step()

    def inst(self, profile):
        return self.r.manager.instance(profile.id)

    def end(self, profile, code=0):
        self.inst(profile).end(code)
        self.step()

    def state(self, profile):
        return self.r.manager.state(profile.id)

    def start(self, profile, busy=False):
        inst = self.r.start(profile)
        if busy:
            self.r.read(profile, True)
        return inst


@pytest.fixture
def make(check):  # noqa: F811
    def build(profiles, answers=(), **kwargs):
        r, drives, shown = check(profiles, answers, **kwargs)
        return Switch(r, drives, shown)
    return build


def hidden(s):
    """The window is in the tray."""
    s.w._in_tray = True
    s.w.hide()


def notices(s):
    return list(s.w._pending_tray)


def row_text(s, profile):
    return s.w._rows[profile.id].pending.text() if not s.w._rows[profile.id].pending.isHidden() else ""


# ================================================================ the normal way
def test_an_idle_server_in_the_way_is_stopped_then_the_target_starts(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    assert s.inst(a).stops == 0 and len(s.r.looks) == 1
    s.look()
    assert s.inst(a).stops == 1 and s.state(t) == State.STOPPED and s.shown == [] and s.r.boxes.shown == []
    assert row_text(s, t) == "Waiting for A to stop" and row_text(s, a) == ""
    s.w._select_profile(t)
    assert s.w.pending_line.text() == "Waiting for A to stop" and not s.w.pending_line.isHidden()
    assert "Cancel the switch" in s.w.pending_line.cancel.toolTip()
    s.end(a)
    assert s.state(t) == State.STARTING and row_text(s, t) == "" and s.w.pending_line.isHidden()
    assert not s.control.active and not s.control._timer.isActive() and notices(s) == []
    assert "Switching to this server: 'A' is stopped first." in log_text(s.r, t)
    assert "The switch to 'T' is done. It is starting." in log_text(s.r, t)
    assert "Stopping: switching to 'T'." in log_text(s.r, a)


def test_nothing_in_the_way_is_an_ordinary_start(make):
    a, t = card("A", 8188), card("T", 8189, uuid="GPU-bbbb")
    s = make([a, t])
    s.start(a)
    s.go(t)
    assert s.state(t) == State.STARTING and s.r.looks == [] and s.inst(a).stops == 0 and not s.control.active


def test_cancel_in_the_question_stops_nothing(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    s.r.boxes.answers = [CANCEL]
    s.go(t)
    title, text, details, now_text = s.r.boxes.shown[0]
    assert title == "Switch to 'T'?" and text == "'A' is rendering (1 running, 5 waiting)."
    assert now_text == "Switch now" and "'T' starts once all have stopped" in details
    assert s.inst(a).stops == 0 and not s.control.active and s.state(t) == State.STOPPED
    assert "was cancelled. You chose Cancel. Nothing was started." in s.w.statusBar().currentMessage()


def test_one_question_for_two_servers_then_now(make):
    every = Profile(name="T", port=8190, gpu_mode=GPU_AUTO)
    a, b, c = card("A", 8188), card("B", 8189, uuid="GPU-bbbb"), cpu("C", 8190)
    s = make([a, b, c, every])
    s.start(a, busy=True)
    s.start(b, busy=True)
    s.start(c)
    s.r.boxes.answers = [NOW]
    s.go(every)
    s.look()                                                  # C was not known to be busy
    _title, text, details, _now = s.r.boxes.shown[0]
    assert text == "2 servers in the way are rendering." and len(s.r.boxes.shown) == 1
    assert "  'A' (1 running, 5 waiting)" in details and "  'B' (1 running, 5 waiting)" in details
    assert "Not rendering, will be stopped too: 'C'." in details
    assert s.inst(a).stops == 1 and s.inst(b).stops == 1
    s.look()                                                  # the idle one is looked at again
    assert s.inst(c).stops == 1
    for p in (a, b, c):
        s.end(p)
    assert s.state(every) == State.STARTING


def test_when_the_queue_is_done(make, monkeypatch):
    a, c, t = card("A", 8188), cpu("C", 8189), card("T", 8189)
    s = make([a, c, t], settings={"keep_awake": True})
    s.start(a, busy=True)
    s.start(c)
    order = []
    flush, stop = s.w._flush_queue_done, s.r.manager.stop
    monkeypatch.setattr(s.w, "_flush_queue_done", lambda i: (order.append(("flush", i)), flush(i)))
    monkeypatch.setattr(s.r.manager, "stop", lambda i: (order.append(("stop", i)), stop(i)))
    s.r.boxes.answers = [LATER]
    s.go(t)
    s.look()
    assert s.state(a) == State.RUNNING and s.state(c) == State.RUNNING and order == []
    assert row_text(s, t) == "Waiting for A's queue" and s.r.awake[-1] != 0 and s.r.guard.awake.on
    s.r.finish_queue(a)
    s.look()
    assert order[:2] == [("flush", a.id), ("stop", a.id)]    # "Queue finished" goes first
    assert s.inst(c).stops == 1                               # no queue is waited for any more
    s.end(a)
    s.end(c)
    assert s.state(t) == State.STARTING and len(s.r.boxes.shown) == 1


def test_an_idle_server_that_starts_to_render_is_waited_for(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.r.boxes.answers = [CANCEL]
    s.look(BUSY)                                              # rendering at the first look: asked
    assert s.r.boxes.shown and s.inst(a).stops == 0

    b = card("B", 8190)
    s = make([a, b, t], answers=())
    s.start(a, busy=True)
    s.start(b)
    s.r.boxes.answers = [NOW]
    s.go(t)
    s.r.looks[-1].answer(IDLE)                                # B idle: asked about A only
    s.answered = len(s.r.looks) - 1
    s.r.read(b, True)
    s.look(BUSY)
    assert s.inst(b).stops == 0 and s.control.status().text == "Waiting for B's queue"


def test_cancel_on_the_row_and_in_the_header(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    for way in ("row", "header"):
        s.r.boxes.answers = [LATER]
        s.go(t)
        assert s.control.active
        if way == "row":
            s.w._rows[t.id].pending.cancel.click()
        else:
            s.w._select_profile(t)
            s.w.pending_line.cancel.click()
        assert not s.control.active and row_text(s, t) == "" and s.inst(a).stops == 0
    assert "The switch to 'T' was cancelled. You chose Cancel." in log_text(s.r, t)


def test_a_server_that_does_not_stop_is_told_once(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.look()
    hidden(s)
    s.r.clock.now += s.inst(a).stop_timeout + STOP_MARGIN + 1
    s.step()
    s.step()
    assert not s.control.active and s.state(t) == State.STOPPED and s.inst(a).kills == 0
    assert len(notices(s)) == 1 and "'A' did not stop within" in notices(s)[0]
    assert "did not stop within" in log_text(s.r, t) and "did not stop" in s.w.statusBar().currentMessage()


def test_no_tray_message_while_the_window_shows(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.w.show()
    s.start(a)
    s.go(t)
    s.control.cancel_by_user()
    assert notices(s) == []


# ================================================================ drives and memory
def test_an_unmounted_drive_refuses_before_anything_is_stopped(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.drives.state["T"] = "unmounted"
    s.go(t)
    assert s.shown[0][0] == "Cannot switch" and s.inst(a).stops == 0 and s.r.looks == [] and not s.control.active


def test_other_findings_are_asked_at_the_click_and_only_logged_at_the_start(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t], answers=[True])
    s.start(a)
    s.drives.state["T"] = "low"
    s.go(t)
    assert s.shown[0][0] == "Switch anyway?" and "GB is free" in s.shown[0][1]
    assert len(s.drives.calls) == 1
    s.look()
    s.end(a)
    assert len(s.drives.calls) == 2 and s.state(t) == State.STARTING and len(s.shown) == 1
    assert "Warning:" in log_text(s.r, t) and "GB is free" in log_text(s.r, t)


def test_no_to_that_question_stops_nothing(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t], answers=[False])
    s.start(a)
    s.drives.state["T"] = "low"
    s.go(t)
    assert s.inst(a).stops == 0 and not s.control.active


def test_a_drive_that_is_gone_after_the_wait(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.look()
    s.drives.state["T"] = "unmounted"
    hidden(s)
    s.end(a)
    assert s.state(t) == State.STOPPED and not s.control.active
    message = notices(s)[0]
    assert "failed" in message and "Nothing was started. Already stopped for it: 'A'. It stays stopped." in message


def test_the_low_ram_warning_is_not_asked_before_and_logged_at_the_start(make, monkeypatch):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    monkeypatch.setattr(s.w, "_ram_warning", lambda profile, budget=None: "WSL has only little RAM.")
    s.go(t)
    assert s.shown == []
    s.look()
    s.end(a)
    assert s.state(t) == State.STARTING and "Warning: WSL has only little RAM." in log_text(s.r, t)


def test_the_click_counts_not_later_edits(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.look()
    t.port = 9999
    s.end(a)
    assert s.inst(t).profile.port == 8189


# ================================================================ crashes, the idle stop, restarts
def test_a_server_in_the_way_that_crashes_is_not_restarted(make):
    a, t = card("A", 8188, restart_on_crash=True), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    s.r.boxes.answers = [LATER]
    s.go(t)
    s.end(a, code=1)
    s.step()
    assert s.state(t) == State.STARTING and s.state(a) == State.FAILED
    assert "it was going to be stopped to switch to another server" in log_text(s.r, a)


def test_a_crash_after_the_switch_has_ended_restarts_as_before(make):
    a, t = card("A", 8188, restart_on_crash=True), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    s.r.boxes.answers = [LATER]
    s.go(t)
    s.control.cancel_by_user()
    s.end(a, code=1)
    assert s.state(a) == State.QUEUED


def test_a_waiting_crash_restart_is_dropped(make):
    a, t = card("A", 8188, restart_on_crash=True), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.inst(a).end(1)
    assert s.state(a) == State.QUEUED
    s.go(t)
    s.step()
    assert s.state(a) == State.FAILED and s.state(t) == State.STARTING
    assert "Not started: switching to 'T'." in log_text(s.r, a)


def test_a_queued_start_is_dropped(make):
    a, b, t = card("A", 8188, uuid="GPU-bbbb"), card("B", 8189), card("T", 8190)
    s = make([a, b, t])
    s.r.manager.start_many([(p, s.w.catalog_for(p)) for p in (a, b)], 100)
    assert s.state(b) == State.QUEUED
    s.go(t)
    s.step()
    assert s.state(b) == State.STOPPED and s.state(t) == State.STARTING


def test_the_idle_stop_of_a_server_in_the_way(make):
    a, t = card("A", 8188, idle_stop_minutes=1), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    s.r.boxes.answers = [LATER]
    s.go(t)
    s.w.manager.stop(a.id)                                    # what the idle stop does
    s.step()
    assert s.control.status().text == "Waiting for A to stop"
    s.end(a)
    assert s.state(t) == State.STARTING


def test_a_restart_waiting_for_the_queue_is_dropped(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    s.r.boxes.answers = [LATER, NOW]
    s.w._restart_profile(a)
    s.go(t)
    assert s.r.guard.pending(a.id) is None and s.inst(a).stops == 1 and s.control.active
    s.end(a)
    assert s.state(t) == State.STARTING and s.state(a) == State.STOPPED


# ================================================================ other commands during a switch
def waiting(make, a=None, t=None, **kwargs):
    a, t = a or card("A", 8188, **kwargs), t or card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    s.r.boxes.answers = [LATER]
    s.go(t)
    assert s.control.active
    return s, a, t


def assert_cancelled(s, t, words):
    assert not s.control.active and s.state(t) == State.STOPPED and words in log_text(s.r, t)
    for _ in range(3):
        s.step()
    assert s.state(t) == State.STOPPED


@pytest.mark.parametrize("source", [control.SOURCE_RCL, control.SOURCE_HTTP])
@pytest.mark.parametrize("request_, words", [
    ({"cmd": "stop", "name": "A"}, "A stop was asked for from outside the window."),
    ({"cmd": "stop-all"}, "A stop was asked for from outside the window."),
    ({"cmd": "stop", "name": "T"}, "A stop was asked for from outside the window.")])
def test_a_stop_from_outside(make, source, request_, words):
    s, a, t = waiting(make)
    reply = control.handle(s.w, request_, source)
    if request_.get("name") == "T":
        assert "will not start now" in reply["message"] and s.inst(a).stops == 0
    assert_cancelled(s, t, words)


def test_stop_all_from_outside_while_it_waits_for_a_stop(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.look()
    control.handle(s.w, {"cmd": "stop-all"}, control.SOURCE_RCL)
    s.end(a)
    assert_cancelled(s, t, "already told to stop")


def test_a_start_from_outside_of_the_target_ends_it(make):
    s, a, t = waiting(make, a=cpu("A", 8188), t=cpu("T", 8188))
    s.r.rcl("start", "T")
    assert s.control.active              # refused: the port is in use
    s.r.manager.start(t, s.w.catalog_for(t))
    s.step()
    assert not s.control.active and "'T' was started meanwhile" in log_text(s.r, t)


def test_a_start_from_outside_of_a_server_that_was_stopped_ends_it(make):
    a, b, t = cpu("A", 8188), card("B", 8189), card("T", 8188)
    s = make([a, b, t])
    s.start(a)
    s.start(b)
    s.go(t)
    s.look()
    s.end(a)
    s.r.rcl("start", "A")
    s.step()
    assert not s.control.active and "'A' was started again." in log_text(s.r, t)
    s.end(b)
    assert s.state(t) == State.STOPPED


def test_stop_now_on_a_server_in_the_way_cancels(make):
    s, a, t = waiting(make)
    s.r.boxes.answers = [NOW]
    s.w._on_row_action(a.id)
    assert s.inst(a).stops == 1
    assert_cancelled(s, t, "Stop was pressed.")


def test_stop_when_done_on_a_server_in_the_way_does_not_cancel(make):
    s, a, t = waiting(make)
    s.r.guard.stop_when_done(a.id)
    assert s.control.active
    s.r.boxes.answers = [LATER]
    s.w._on_row_action(a.id)
    assert s.control.active


def test_force_stop_cancels(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.look()
    s.w._on_row_action(a.id)                                  # "Force" while it is stopping
    assert s.inst(a).kills == 1
    s.end(a)
    assert_cancelled(s, t, "Force stop was pressed.")


@pytest.mark.parametrize("answer", [NOW, LATER])
def test_stop_all_cancels(make, answer):
    s, a, t = waiting(make)
    s.r.boxes.answers = [answer]
    s.w._stop_all()
    assert_cancelled(s, t, "Stop all was pressed.")


def test_a_stop_of_an_unrelated_server_leaves_it(make):
    a, b, t = card("A", 8188), card("B", 8190, uuid="GPU-bbbb"), card("T", 8189)
    s = make([a, b, t])
    s.start(a, busy=True)
    s.start(b)
    s.r.boxes.answers = [LATER]
    s.go(t)
    s.r.rcl("stop", "B")
    assert s.control.active


def test_restart_on_a_server_in_the_way_cancels(make):
    s, a, t = waiting(make)
    s.r.boxes.answers = [NOW]
    s.w._restart_profile(a)
    assert_cancelled(s, t, "Restart was pressed.")


def test_deleting_the_target_cancels(make, monkeypatch):
    s, a, t = waiting(make)
    monkeypatch.setattr(s.w, "_confirm", lambda *args, **kwargs: True)
    s.w._select_profile(t)
    s.w._delete_profile()
    assert s.w.store.find(t.id) is None and not s.control.active and s.inst(a).stops == 0
    assert "'T' was deleted." in s.w.statusBar().currentMessage()


@pytest.mark.parametrize("how", ["exit", "sign-out"])
def test_closing_never_starts_the_target(make, how):
    s, a, t = waiting(make)
    s.w.SESSION_STOP_WAIT_MS = s.w.SESSION_KILL_WAIT_MS = 1
    if how == "exit":
        s.w._begin_quit()
    else:
        s.w._on_commit_data()
    assert not s.control.active
    s.end(a)
    assert s.state(t) == State.STOPPED and notices(s) == []
    s.w._session_ending = False


def test_the_closing_question_names_it(make, monkeypatch):
    s, a, t = waiting(make)
    texts = []

    def exec_(box):
        texts.append(box.informativeText())
        assert not s.control.may_act()
    monkeypatch.setattr(QMessageBox, "exec", exec_)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: None)
    monkeypatch.setattr(s.w, "_tray", None)
    s.w.close()
    assert "A switch to 'T' is under way: Waiting for A's queue." in texts[0] and s.control.active


def test_a_second_switch_is_not_offered(make):
    a, t, u = card("A", 8188), card("T", 8189), card("U", 8190)
    s = make([a, t, u])
    s.start(a, busy=True)
    s.r.boxes.answers = [LATER]
    s.go(t)
    assert "A switch to 'T' is under way" in s.control.refusal(u)
    s.go(u)
    assert s.control.target_id == t.id and len(s.r.boxes.shown) == 1


# ================================================================ WSL, Windows and kept-running mixed
def test_windows_and_kept_running_servers_in_the_way(make):
    kept = card("Kept", 8188, keep_running=True)
    win = cpu("Win", 8189, backend=BACKEND_WINDOWS)
    target = card("T", 8189)
    s = make([kept, win, target])
    s.start(kept)
    s.start(win)
    assert type(s.inst(kept)) is FakeKept and type(s.inst(win)) is FakeWindows
    s.go(target)
    s.look()
    assert s.inst(kept).stops == 1 and s.inst(win).stops == 1
    s.end(kept)
    s.end(win)
    assert s.state(target) == State.STARTING


def test_a_server_that_is_still_being_checked(make):
    kept, t = card("Kept", 8188), card("T", 8189)
    s = make([kept, t])
    s.r.attach(kept)
    run = s.r.manager.run_number(kept.id)
    s.r.boxes.answers = [LATER]
    s.go(t)
    s.look(BUSY)
    assert "(still being checked)" in s.r.boxes.shown[0][2] or "rendering" in s.r.boxes.shown[0][1]
    s.inst(kept).run()                                        # the check is over: not a new run
    s.step()
    assert s.r.manager.run_number(kept.id) == run and s.control.active


def test_run_numbers_count_processes(make):
    a = cpu("A", 8188)
    s = make([a])
    assert s.r.manager.run_number(a.id) == 0
    s.start(a)
    s.r.manager.start(a, s.w.catalog_for(a))
    assert s.r.manager.run_number(a.id) == 1
    s.end(a)
    s.start(a)
    assert s.r.manager.run_number(a.id) == 2


# ================================================================ answers and looks that are out of date
def test_a_look_answered_while_a_question_is_open_is_not_used_after_it(make):
    s, a, t = waiting(make)
    s.r.finish_queue(a)
    s.step()                                                  # the last look is out
    s.w._start_questions = 1                                  # a question opens, the look answers
    s.look()
    s.r.read(a, True)                                         # and a job arrives
    s.w._start_questions = 0
    s.step()
    assert s.inst(a).stops == 0 and row_text(s, t) == "Waiting for A's queue"


def test_the_old_look_at_the_port_does_not_fail_the_start(make, monkeypatch):
    a, t = card("A", 8188), card("T", 8188)
    s = make([a, t])
    s.start(a)
    s.go(t)
    s.look()
    monkeypatch.setattr(s.w.watcher, "is_open", lambda port: True)   # it has not looked since A let go
    s.end(a)
    assert s.state(t) == State.STARTING


def test_a_waiting_restart_counts_where_it_will_be(make):
    a, t = card("A", 8188, uuid="GPU-bbbb"), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    a.gpus = [GpuRef(uuid="GPU-aaaa", name="GPU-aaaa")]       # saved: it is to move to T's card
    s.r.boxes.answers = [LATER, NOW]
    s.w._restart_profile(a)
    assert s.r.guard.pending(a.id).kind == "restart"
    s.go(t)
    assert s.control.active and s.state(t) == State.STOPPED
    assert s.r.guard.pending(a.id) is None and s.inst(a).stops == 1
    s.end(a)
    assert s.state(t) == State.STARTING


def test_a_restart_asked_during_the_switch_that_moves_onto_the_target_ends_it(make):
    a, b, t = card("A", 8188), card("B", 8190, uuid="GPU-bbbb"), card("T", 8189)
    s = make([a, b, t], answers=[True])                         # "Restart anyway?"
    s.start(a, busy=True)
    s.start(b, busy=True)
    s.r.boxes.answers = [LATER, LATER]                        # the switch and the restart: when the queue is done
    s.go(t)
    b.gpus = [GpuRef(uuid="GPU-aaaa", name="GPU-aaaa")]
    s.w._restart_profile(b)
    s.step()
    assert not s.control.active and s.inst(a).stops == 0
    assert "A restart of 'B' was asked for that would use the same GPU or port." in log_text(s.r, t)


# ================================================================ the menus
def entries(menu):
    return {a.text(): a.isEnabled() for a in menu.actions() if a.text()}


def menu_for(s, profile):
    menu = QMenu(s.w)
    server_menu.fill(menu, s.w, profile.id)
    return menu


def action(menu, text):
    return next(a for a in menu.actions() if a.text() == text)


def test_the_entries_follow_the_buttons(make):
    a, t = card("A", 8188), card("T", 8189)
    least = Profile(name="L", port=8190, gpu_mode=GPU_LEAST)
    s = make([a, t, least])
    assert entries(menu_for(s, t)) == {"Start": True, "Stop": False, "Restart": False, "Open in browser": False,
                                       "Switch to this server": True}
    s.start(a)
    assert entries(menu_for(s, a)) == {"Start": False, "Stop": True, "Restart": True, "Open in browser": True,
                                       "Switch to this server": False}
    assert action(menu_for(s, a), "Switch to this server").toolTip() == "'A' is already running."
    assert "Least used GPU" in action(menu_for(s, least), "Switch to this server").toolTip()
    s.w.manager.stop(a.id)
    assert entries(menu_for(s, a))["Force stop"] is True
    action(menu_for(s, a), "Force stop").trigger()
    assert s.inst(a).kills == 1


def test_an_entry_never_does_something_else_than_it_says(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    start = menu_for(s, a)
    s.start(a)
    action(start, "Start").trigger()                          # no "already running" box either
    running = menu_for(s, a)
    s.w.manager.stop(a.id)
    for text in ("Stop", "Restart", "Open in browser"):
        action(running, text).trigger()
    assert s.inst(a).kills == 0 and s.inst(a).stops == 1 and s.r.boxes.shown == [] and s.shown == []
    assert "has changed since the menu was opened" in s.w.statusBar().currentMessage()


@pytest.mark.parametrize("what", ["_boxes_open", "_start_questions"])
def test_switch_is_greyed_out_while_a_question_is_open(make, what):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a)
    before = menu_for(s, t)
    owner = s.w.guard if what == "_boxes_open" else s.w
    setattr(owner, what, 1)
    entry = action(menu_for(s, t), "Switch to this server")
    assert not entry.isEnabled() and "A question is open" in entry.toolTip()
    action(before, "Switch to this server").trigger()         # built before the question opened
    assert not s.control.active and s.r.looks == [] and s.inst(a).stops == 0
    assert "A question is open" in s.w.statusBar().currentMessage()


def test_an_entry_acts_on_its_own_configuration(make):
    a, b = card("A", 8188), card("B", 8189, uuid="GPU-bbbb")
    s = make([a, b])
    s.w._select_profile(a)
    action(menu_for(s, b), "Start").trigger()
    assert s.state(b) == State.STARTING and s.state(a) == State.STOPPED
    s.inst(b).run()
    s.r.read(b, True)
    s.r.boxes.answers = [CANCEL, CANCEL]
    action(menu_for(s, b), "Stop").trigger()                  # step 1's questions
    action(menu_for(s, b), "Restart").trigger()
    assert [box[0] for box in s.r.boxes.shown] == ["Stop 'B'?", "Restart 'B'?"]


def test_the_row_menu_by_mouse_and_keyboard(make, qapp):  # noqa: F811
    a, b = card("A", 8188), card("B", 8189, checked=True)
    s = make([a, b])
    s.w.show()
    qapp.processEvents()
    s.w._select_profile(a)
    view, rows = s.w.list, s.w.row_menu
    spot = view.visualItemRect(s.w._items[b.id]).center()
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, spot, view.viewport().mapToGlobal(spot))
    QApplication.sendEvent(view.viewport(), event)
    assert rows.menu.isVisible() and "Switch to this server" in entries(rows.menu)
    assert b.checked and not a.checked
    action(rows.menu, "Start").trigger()
    assert s.state(b) == State.STARTING
    rows.menu.close()
    s.w._select_profile(a)
    for send in (lambda: QApplication.sendEvent(view, QContextMenuEvent(
                     QContextMenuEvent.Reason.Keyboard, QPoint(0, 0), QPoint(0, 0))),
                 lambda: QTest.keyClick(view, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)):
        send()
        assert rows.menu.isVisible() and entries(rows.menu)["Start"] is True      # the current row: A
        rows.menu.close()


def tray_menu(s):
    menu = s.w._build_tray_menu()
    menu.aboutToShow.emit()
    return menu


def submenus(menu):
    return {a.text(): a.menu() for a in menu.actions() if a.menu() is not None}


def test_the_tray_menu(make):
    long = "A very long configuration name " * 8
    profiles = [card("R&D", 8188), card(long, 8189)] + [cpu(f"C{i}", 8200 + i) for i in range(30)]
    s = make(profiles)
    menu = tray_menu(s)
    menu.aboutToShow.emit()                                   # opened again: nothing doubles
    subs = list(submenus(menu))
    assert len(subs) == 32 and subs[0] == "R&&D"
    assert len(subs[1]) < 80 and "\u2026" in subs[1]
    assert submenus(menu)[subs[1]].menuAction().toolTip() == long
    for text in ("Show window", "Start checked", "Stop all", "Close to tray", "Exit"):
        assert text in [a.text() for a in menu.actions()]
    assert "Cancel switch" not in [a.text() for a in menu.actions()]
    action(submenus(menu)["C3"], "Start").trigger()
    assert s.state(profiles[5]) == State.STARTING


def test_a_switch_from_the_tray_shows_its_question(make):
    a, t = card("A", 8188), card("T", 8189)
    s = make([a, t])
    s.start(a, busy=True)
    hidden(s)
    seen = []
    s.r.boxes.answers = [lambda: (seen.append(s.w.isVisible()), LATER)[1]]
    action(submenus(tray_menu(s))["T"], "Switch to this server").trigger()
    assert seen == [True] and s.control.active
    menu = tray_menu(s)
    texts = [a.text() for a in menu.actions()]
    line = next(x for x in menu.actions() if x.text().startswith("Waiting for A's queue"))
    assert "Cancel switch" in texts and not line.isEnabled()
    action(menu, "Cancel switch").trigger()
    assert not s.control.active and s.inst(a).stops == 0


def test_a_warning_from_a_tray_start_is_visible(make):
    t = card("T", 8189)
    s = make([t], answers=[False])
    s.drives.state["T"] = "low"
    hidden(s)
    action(submenus(tray_menu(s))["T"], "Start").trigger()
    assert s.w.isVisible() and s.shown[0][0] == "Start anyway?"


def test_open_in_browser_opens_its_own_server(make, monkeypatch):
    a, b = card("A", 8188), card("B", 8189, uuid="GPU-bbbb")
    s = make([a, b])
    s.start(b)
    opened = []
    monkeypatch.setattr(s.w._page_opener, "open", lambda pid, *args, **kwargs: opened.append(pid))
    s.w._select_profile(a)
    action(menu_for(s, b), "Open in browser").trigger()
    assert opened == [b.id]
