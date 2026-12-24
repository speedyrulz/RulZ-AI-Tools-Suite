"""2.9.0 in the window: a restart that queues the waiting jobs again, and everything that can get in its way.

The window, the guard, the manager, the flows, the files and the HTTP connections are the real ones. ComfyUI is a
local fake (test_rescue.FakeComfy over test_rescue_http.Web), the processes are fakes that say what the test wants."""
from __future__ import annotations

import sys
import time

import pytest
from PySide6.QtCore import QPoint, QRect, QTimer, Signal
from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox, QPushButton, QScrollArea, QWidget

from rulz_comfy_launcher import detached, rescue, wininstance
from rulz_comfy_launcher.awake import ES_CONTINUOUS
from rulz_comfy_launcher.command import READY_PATTERN
from rulz_comfy_launcher.comfyapi import ServerStatus
from rulz_comfy_launcher.instance import Instance, State
from rulz_comfy_launcher.model import BACKEND_WINDOWS
from rulz_comfy_launcher.ui import queue_rescue, stop_dialogs, theme
from rulz_comfy_launcher.ui.queue_rescue import BACK, SEND, START, STOP, TAKE
from rulz_comfy_launcher.ui.stop_dialogs import CANCEL, LATER, NOW, RESCUE, RESCUE_TEXT

from test_drive_check_window import check, log_text  # noqa: F401 - fixtures
from test_render_guard import FakeServer, cpu, qapp, rig  # noqa: F401 - fixtures
from test_rescue import FakeComfy, filled
from test_rescue_http import web  # noqa: F401 - fixture

REAL_ASK, REAL_EXEC = stop_dialogs.ask_when, QMessageBox.exec
READY = "To see the GUI go to: http://127.0.0.1:8188\n"
KINDS = ("wsl", "kept", "windows")
# What one start of ComfyUI prints with "Listen on" 0.0.0.0,:: (server.py, start_multi_address).
START_LINE = "\x1b[32m[INFO]\x1b[0m Starting server\n\n"
IPV4 = "\x1b[32m[INFO]\x1b[0m To see the GUI go to: http://0.0.0.0:8188\n"
IPV6 = "\x1b[32m[INFO]\x1b[0m To see the GUI go to: http://[::]:8188\n"


class FakeKept(FakeServer):
    detached = True
    boot_id = "11111111-2222-3333-4444-555555555555"
    gone = Signal(str)
    pids = 100

    def __init__(self, profile_id, job, records, log_lines, parent=None):
        super().__init__(profile_id, job, parent)

    def start(self, *args, **kwargs):
        FakeKept.pids += 1
        self.linux_pid, self._linux_start = FakeKept.pids, "777"
        return super().start(*args, **kwargs)

    def set_log_lines(self, lines):
        pass

    def wsl_distro(self):
        return ""


class FakeWindows(FakeServer):
    windows = True


class One:
    """One configuration, its fake process, and the fake ComfyUI behind it."""

    def __init__(self, rounds, name, web, kind):
        self.rounds, self.web = rounds, web
        port = int(web.url.rsplit(":", 1)[1])
        extra = {"kept": {"keep_running": True}, "windows": {"backend": BACKEND_WINDOWS, "comfy_dir": "C:\\ComfyUI",
                                                             "python": "C:\\python.exe"}}.get(kind, {})
        self.profile = cpu(name, port, **extra)
        self.id = self.profile.id
        self.printed = 0

    @property
    def comfy(self):
        return self.web.comfy

    @property
    def inst(self):
        return self.rounds.r.manager.instance(self.id)

    @property
    def phase(self):
        return self.rounds.rescue._phase(self.id)

    def say(self, text):
        self.inst.output.emit(self.id, text)

    def log(self):
        """What the server has printed since the last call reaches the launcher."""
        text, self.printed = self.comfy.said[self.printed:], len(self.comfy.said)
        if text and self.inst.active:
            self.say(text)

    def start(self):
        self.rounds.r.start(self.profile, State.STARTING)
        self.get_ready()
        self.rounds.r.read(self.profile, True)

    def get_ready(self, line=True):
        if line:
            self.say(READY)
        self.inst.run()

    def end(self, last_line=True, code=0):
        """The old process ends after Ctrl+C; a new one has an empty queue."""
        self.log()
        if last_line:
            self.say("\nStopped server\n")
        old = self.comfy
        self.web.comfy, self.printed = FakeComfy(), 0
        self.inst.end(code)
        return old

    def restart_choice(self, answer=RESCUE, running=False, more=()):
        def look():
            offer = self.rounds.r.boxes.offer
            offer.begin()
            self.rounds.pump(lambda: offer.look is not None)
            assert answer != RESCUE or offer.can_offer, offer.text()
            offer.with_running = running
            self.offered = offer.text()
            return answer
        self.rounds.r.boxes.answers = [look, *more]
        self.rounds.w._restart_profile(self.profile)

    def until(self, *phases):
        self.rounds.pump(lambda: self.phase in phases)

    def saved(self):
        return [j.state for b in self.rounds.rescue.store.books if b.profile_id == self.id for j in b.left]


class Rounds:
    def __init__(self, r, qapp):   # noqa: F811
        self.r, self.w, self.rescue, self.qapp = r, r.w, r.w.rescue, qapp
        self.all = []

    def pump(self, until, seconds=8.0):
        end = time.time() + seconds
        while time.time() < end and not until():
            for one in self.all:
                one.log()
            self.qapp.processEvents()
            time.sleep(0.002)
        assert until()

    def wait(self, seconds=0.15):
        end = time.time() + seconds
        self.pump(lambda: time.time() > end)

    def header(self):
        return self.w.rescue.own.label.text() if not self.w.rescue.own.isHidden() else ""


@pytest.fixture
def make(check, web, qapp, monkeypatch):   # noqa: F811
    monkeypatch.setattr(detached, "DetachedInstance", FakeKept)
    monkeypatch.setattr(wininstance, "WindowsInstance", FakeWindows)
    made = []

    def build(*names, kind="wsl", comfy=None, answers=(), start=True, **kwargs):
        servers = [One(None, name, web(comfy or filled()), kind) for name in names or ("A",)]
        r, drives, shown = check([s.profile for s in servers], answers, **kwargs)
        rounds = Rounds(r, qapp)
        rounds.all, rounds.shown, rounds.drives = servers, shown, drives
        made.append(rounds)
        for server in servers:
            server.rounds = rounds
            if start:
                server.start()
        return (rounds, *servers)
    yield build
    for rounds in made:
        rounds.rescue.interrupt(None)


def whole_round(rounds, a, running=False):
    a.restart_choice(running=running)
    a.until(STOP)
    assert a.inst.stops == 1 and a.inst.kills == 0
    old = a.end()
    a.until(START)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.get_ready()
    rounds.pump(lambda: not a.phase)
    return old


# ================================================================ the whole round
@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_the_whole_round(make, kind, running):
    rounds, a = make(kind=kind)
    old_run = rounds.rescue.run_id(a.id)
    old = whole_round(rounds, a, running)
    assert old.names() == [] and old.finished == []
    # The one that was rendering goes first; the others keep their order.
    a.comfy.drain()
    assert a.comfy.finished == (["r"] if running else []) + ["j0", "j1", "j2", "j3"]
    assert rounds.r.manager.run_number(a.id) == 2
    assert rounds.rescue.store.books == [] and list(rounds.w.store.path.parent.glob("*.jobs")) == []
    assert rounds.header() == "" and rounds.w.rescue.panel.isHidden()
    assert rounds.rescue.run_id(a.id) != old_run
    assert old_run.startswith("wsl:1111") == (kind == "kept")
    assert "Saved" in log_text(rounds.r, a.profile) and "queued again" in log_text(rounds.r, a.profile)
    assert len(rounds.r.boxes.shown) == 1 and rounds.shown == []          # one question, no other box


def test_the_other_choices_stay_what_they_were(make):
    rounds, a = make()
    a.restart_choice(CANCEL)
    assert a.inst.stops == 0 and a.phase == ""
    a.restart_choice(LATER)
    assert a.inst.stops == 0 and rounds.r.pending(a.profile) == "restart" and a.phase == ""
    a.restart_choice(NOW)
    assert a.inst.stops == 1 and a.phase == "" and rounds.r.pending(a.profile) is None
    a.end()
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.get_ready()
    rounds.wait()
    assert a.comfy.names() == [] and rounds.rescue.store.books == []


def test_choosing_it_ends_a_restart_that_waits(make):
    rounds, a = make()
    a.restart_choice(LATER)
    whole_round(rounds, a)
    assert rounds.r.pending(a.profile) is None and len(a.comfy.names()) == 4
    assert rounds.r.manager.run_number(a.id) == 2


# ================================================================ the question
def press(qapp, offer, act):   # noqa: F811
    """Ask with the real box; ``act(box, buttons)`` runs in its event loop, once the look has ended."""
    def run():
        if offer.look is None and not offer._refused:
            QTimer.singleShot(10, run)
            return
        box = QApplication.activeModalWidget()
        try:
            act(box, {b.text().replace("&", ""): b for b in box.findChildren(QPushButton)})
        finally:
            box.reject()                                 # after an error; the test would hang
    before = {}

    def first():
        box = QApplication.activeModalWidget()
        button = next(b for b in box.buttons() if b.text().replace("&", "") == RESCUE_TEXT)
        before.update(enabled=button.isEnabled(), text=box.note.text())
    QTimer.singleShot(0, first)
    QTimer.singleShot(0, run)
    return REAL_ASK(None, "Restart 'A'?", "Text.", "Details.", "Restart now", True, offer), before


@pytest.mark.parametrize("tick", [False, True])
def test_the_real_question(qapp, make, monkeypatch, tick):   # noqa: F811
    rounds, a = make()
    monkeypatch.setattr(QMessageBox, "exec", REAL_EXEC)
    theme.ensure_theme(qapp, "dark")
    offer, seen = rounds.rescue.offer(a.id), {}

    def act(box, buttons):
        seen["text"] = box.note.text()
        seen["primary"] = [t for t, b in buttons.items() if b.property("primary")]
        seen["default"] = box.defaultButton().text().replace("&", "")
        tick_box = box.findChild(QCheckBox)
        seen["ticked"] = tick_box.isChecked()
        tick_box.setChecked(tick)
        assert buttons[RESCUE_TEXT].isEnabled()
        for _ in range(5):
            qapp.processEvents()             # the text has changed: the box has its new size after this
        places = [b.geometry() for b in box.buttons()]
        # With large fonts the test's own screen (800 pixels) can be narrower than the four buttons are.
        fits = box.layout().totalMinimumSize().width() <= box.screen().availableGeometry().width()
        assert len(places) == 4 and not (fits and any(a.intersects(b) for a in places for b in places
                                                      if a is not b))
        buttons[RESCUE_TEXT].click()
    answer, before = press(qapp, offer, act)
    assert answer == RESCUE and offer.with_running == tick
    assert before["enabled"] is False and "Looking at the waiting jobs" in before["text"]
    assert "4 waiting jobs" in seen["text"] and seen["ticked"] is False
    assert seen["primary"] == ["When the queue is done"] and seen["default"] == "When the queue is done"


class SlowOffer(queue_rescue.Offer):
    """The look ends when the test says so, with the text and the answer that it wants."""

    def __init__(self, words, can=True):
        super().__init__("http://127.0.0.1:1")
        self.words, self.can, self.ended = words, can, False

    def begin(self):
        pass

    def end(self):
        self.ended = True
        self.changed.emit()

    can_offer = can_save_running = property(lambda self: self.ended and self.can)

    def text(self):
        return self.words if self.ended else "Looking at the waiting jobs ..."


LONG = "\n\n".join(["A long line about jobs that are always lost, with the reason and what to do about it. " * 3] * 6)


@pytest.mark.parametrize("place", ["middle", "low", "high"])
@pytest.mark.parametrize("words, can", [("Short.", True), ("Short.", False), (LONG, True), (LONG * 6, True)],
                         ids=["short", "refused", "long", "too long for the screen"])
def test_nothing_moves_when_the_look_ends(qapp, monkeypatch, words, can, place):   # noqa: F811
    monkeypatch.setattr(QMessageBox, "exec", REAL_EXEC)
    theme.ensure_theme(qapp, "dark")
    screen = qapp.primaryScreen().availableGeometry()
    window = QWidget()
    window.setGeometry(screen.x() + 40, {"middle": screen.center().y() - 100, "low": screen.bottom() - 60,
                                         "high": screen.y()}[place], 600, 40)
    window.show()
    offer, seen = SlowOffer(words, can), {}

    def settle():
        for _ in range(10):
            qapp.processEvents()

    def places(box):
        clickable = [*box.buttons(), box.findChild(QCheckBox)]
        assert all(w.isVisible() for w in clickable)
        return {w.text(): QRect(w.mapToGlobal(QPoint(0, 0)), w.size()) for w in clickable}

    def run():
        box = QApplication.activeModalWidget()
        try:
            settle()
            seen.update(before=places(box), height=box.height(), early=box.findChild(QCheckBox).isEnabled())
            offer.end()
            settle()
            bar, note = box.findChild(QScrollArea).verticalScrollBar(), box.note
            seen.update(after=places(box), grown=box.height() - seen["height"], text=note.text(),
                        enabled=box.findChild(QCheckBox).isEnabled(), scrolls=bar.maximum() > 0,
                        shown=box.findChild(QScrollArea).height(), need=note.heightForWidth(note.width()),
                        whole=note.height() >= note.heightForWidth(note.width()), box=box.geometry())
        finally:
            box.reject()                                 # also after an error: the test would hang
    QTimer.singleShot(0, run)
    assert REAL_ASK(window, "Restart 'A'?", "Text.", "Details.", "Restart now", True, offer) == CANCEL
    assert len(seen["before"]) == 5 and seen["after"] == seen["before"]
    assert seen["early"] is False and seen["enabled"] == can
    assert seen["text"] == words and seen["whole"]       # all of it is there, if need be by scrolling
    assert seen["grown"] >= 0 and seen["box"].bottom() <= screen.bottom()
    if screen.height() > seen["height"] + stop_dialogs.NOTE_ROOM + 2 * stop_dialogs.EDGE:
        # Also at the end of the screen: the box opened higher, to have room for the text.
        assert seen["shown"] >= min(seen["need"], stop_dialogs.NOTE_ROOM)
    if len(words) > len(LONG):
        assert seen["scrolls"]
    if words == "Short.":
        assert not seen["scrolls"]
    window.deleteLater()


def test_what_is_lost_is_listed(make):
    comfy = filled(2)
    comfy.add("paid", node="Paid")
    rounds, a = make(comfy=comfy)
    a.restart_choice(CANCEL)
    assert "2 waiting jobs" in a.offered and "always loses" in a.offered and "paid ComfyUI API nodes" in a.offered


def test_a_hidden_log_is_said(make):
    rounds, a = make(comfy=filled(argv=("main.py", "--verbose", "WARNING")))
    a.restart_choice(CANCEL)
    assert "does not print its jobs" in a.offered and "queue the saved jobs yourself" in a.offered


@pytest.mark.parametrize("why", ["nothing", "silent", "full", "paid"])
def test_it_is_not_offered(make, why, monkeypatch):
    comfy = filled(0)
    if why == "paid":
        comfy.add("paid", node="Paid")
    rounds, a = make(comfy=comfy)
    if why == "silent":
        a.web.trouble = lambda method, path: "close"
    if why == "full":
        monkeypatch.setattr(rescue, "MAX_FILES", 0)
    offer = rounds.rescue.offer(a.id)
    offer.begin()
    if why != "full":
        rounds.pump(lambda: offer.look is not None)
    assert not offer.can_offer and not offer.can_save_running
    assert {"nothing": "nothing to queue again", "silent": "cannot be queued again", "full": "too many saved jobs",
            "paid": "always loses"}[why] in offer.text()
    offer.close()


def test_no_offer_for_a_server_that_is_checked_or_worked_on(make):
    rounds, a = make()
    a.inst.checking = True
    assert rounds.rescue.offer(a.id) is None
    a.inst.checking = False
    a.restart_choice()
    assert rounds.rescue.offer(a.id) is None


# ================================================================ taking off
def test_cancel_puts_the_jobs_back(make):
    rounds, a = make()
    names = a.comfy.names()
    a.restart_choice()
    seen = []

    def trouble(method, path):
        if (method, path) == ("POST", "/queue") and not seen:
            seen.append(1)
            QTimer.singleShot(0, rounds.w, lambda: rounds.w._cancel_waiting(a.id))
    a.web.trouble = trouble
    assert rounds.w.pending_line.text() and not rounds.w.pending_line.isHidden()
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == names and a.inst.stops == 0 and a.inst.state == State.RUNNING
    assert rounds.rescue.store.books == [] and "was not restarted" in log_text(rounds.r, a.profile)
    assert rounds.w.pending_line.isHidden() and rounds.r.pending(a.profile) is None


def test_a_server_that_stops_answering_is_not_touched(make):
    rounds, a = make()
    a.restart_choice()
    a.web.trouble = lambda method, path: "close"
    rounds.pump(lambda: not a.phase)
    assert a.inst.stops == 0 and len(a.comfy.names()) == 4 and rounds.rescue.store.books == []
    assert "was not restarted" in rounds.w.statusBar().currentMessage()


def test_something_new_in_the_way_puts_the_jobs_back(make, monkeypatch):
    rounds, a = make()
    names = a.comfy.names()
    a.restart_choice()
    check_now = rounds.w._restart_check
    monkeypatch.setattr(rounds.w, "_restart_check", lambda *args, **kw: (
        ["Port 9 is in use."], *check_now(*args, **kw)[1:]))
    rounds.pump(lambda: not a.phase)
    assert a.inst.stops == 0 and a.comfy.names() == names and rounds.rescue.store.books == []
    assert "Port 9 is in use." in log_text(rounds.r, a.profile) and rounds.shown == []


def test_a_check_that_breaks_puts_the_jobs_back(make, monkeypatch):
    rounds, a = make()
    names = a.comfy.names()
    a.restart_choice()
    monkeypatch.setattr(rounds.w, "_restart_check", lambda *args, **kw: 1 / 0)
    rounds.pump(lambda: not a.phase)
    assert a.inst.stops == 0 and a.comfy.names() == names and rounds.rescue.store.books == []


def test_a_server_that_is_not_stopped_gets_its_jobs_back(make, monkeypatch):
    rounds, a = make()
    names = a.comfy.names()
    monkeypatch.setattr(FakeServer, "stop", lambda self: None)
    a.restart_choice()
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == names and a.inst.state == State.RUNNING and rounds.rescue.store.books == []
    assert not rounds.r.manager.restart_pending(a.id) and "could not be stopped" in log_text(rounds.r, a.profile)
    monkeypatch.undo()


def test_the_settings_of_the_click_are_used(make):
    rounds, a = make()
    a.restart_choice()
    a.profile.extra_args = "--lowvram"
    a.until(STOP)
    a.end()
    rounds.pump(lambda: a.inst.state == State.STARTING)
    assert a.inst.profile.extra_args == ""


def test_the_jobs_that_ended_meanwhile_leave_a_plain_restart(make):
    rounds, a = make(comfy=filled(1))
    a.web.trouble = lambda method, path: a.comfy.drain() if (method, path) == ("POST", "/queue") else None
    a.restart_choice()
    a.until(STOP)
    a.end()
    rounds.pump(lambda: not a.phase and a.inst.state == State.STARTING)
    a.get_ready()
    rounds.wait()
    assert a.comfy.names() == [] and rounds.rescue.store.books == [] and rounds.header() == ""


# ================================================================ the old server's last words
def test_a_job_that_arrives_while_it_stops_is_told(make):
    rounds, a = make()
    a.restart_choice()
    a.until(STOP)
    a.comfy.add("late")
    a.end()
    assert "1 job may have arrived" in log_text(rounds.r, a.profile)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.get_ready()
    rounds.pump(lambda: not a.phase)
    assert len(a.comfy.names()) == 4


@pytest.mark.parametrize("how", ["line cut in two", "no last line", "killed", "finished"])
def test_the_running_job_is_only_sent_when_the_output_is_complete(make, how):
    rounds, a = make()
    a.restart_choice(running=True)
    a.until(STOP)
    if how == "line cut in two":
        a.say("\nStopped ser")
        a.say("ver\n")
    if how == "killed":
        a.inst._stop_stage = 1
    if how == "finished":
        a.comfy.finish()
    a.end(last_line=how in ("killed", "finished"))
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.get_ready()
    rounds.pump(lambda: not a.phase)
    sure = how == "line cut in two"
    assert (a.comfy.names()[0] == "r") == sure and len(a.comfy.names()) == (5 if sure else 4)
    assert a.saved() == ([] if sure else [rescue.UNSURE]) and rounds.header() == ("" if sure else "1 saved job")


def test_what_the_real_instances_say_about_their_end(qapp):   # noqa: F811
    for inst, code in ((Instance("x"), -1), (wininstance.WindowsInstance("x"), wininstance.EXIT_NOT_STARTED),
                       (detached.DetachedInstance("x", None, None), None)):
        assert not inst.ended_gently
        inst._stop_requested, inst.exit_code = True, 0
        if isinstance(inst, detached.DetachedInstance):
            assert not inst.ended_gently            # its log may not have been read to the end
            inst._end_seen = True
        assert inst.ended_gently
        inst._stop_stage = 1
        assert not inst.ended_gently
        inst._stop_stage = 0
        if code is not None:
            inst.exit_code = code
            assert not inst.ended_gently


# ================================================================ the new server
def stopped(rounds, a, running=False):
    a.restart_choice(running=running)
    a.until(STOP)
    a.end()
    a.until(START)


@pytest.mark.parametrize("how", ["fails", "crash", "stopped by the user", "by rcl", "stop all", "again", "cancel"])
def test_a_start_that_does_not_get_ready_only_offers(make, how):
    rounds, a = make()
    stopped(rounds, a)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    if how in ("fails", "crash"):
        a.inst.end(1)
    elif how == "stopped by the user":
        rounds.w._stop_current()
    elif how == "by rcl":
        rounds.r.rcl("stop", "A")
    elif how == "stop all":
        rounds.w._stop_all()
    elif how == "again":
        rounds.w._restart_current()
    else:
        rounds.w._cancel_waiting(a.id)
    assert a.phase == "" and a.saved() == [rescue.OFF] * 4
    if how in ("cancel",):
        a.get_ready()
    rounds.wait()
    assert a.comfy.names() == [] and rounds.header() == "4 saved jobs"


def test_a_later_run_does_not_get_them_by_itself(make):
    rounds, a = make()
    stopped(rounds, a)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.inst.end(1)
    a.rounds.r.start(a.profile, State.STARTING)
    a.get_ready()
    rounds.wait()
    assert a.comfy.names() == [] and rounds.header() == "4 saved jobs"
    rounds.w.rescue.own.again.click()                    # the user decides
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == ["j0", "j1", "j2", "j3"] and rounds.header() == ""


def test_a_stop_in_the_stop_phase_counts_even_if_a_restart_still_waits(make):
    """Someone stops it, and a new restart is asked for before the old run has ended: the jobs are only offered."""
    rounds, a = make()
    in_phase(rounds, a, STOP)
    rounds.rescue.interrupt(a.id)
    assert rounds.r.manager.restart_pending(a.id)
    a.end()
    rounds.pump(lambda: a.inst is not None and a.inst.state == State.STARTING)
    a.get_ready()
    rounds.wait()
    assert a.phase == "" and a.comfy.names() == [] and rounds.header() == "4 saved jobs"


def test_only_the_very_next_run_counts(make):
    rounds, a = make()
    stopped(rounds, a)
    rounds.r.manager._runs[a.id] += 1                    # as if one had come and gone without a word
    rounds.pump(lambda: a.inst is not None and a.inst.state != State.STOPPED)
    a.get_ready()
    rounds.wait()
    assert a.phase == "" and a.comfy.names() == [] and rounds.header() == "4 saved jobs"


def test_an_answer_at_the_port_is_not_enough(make, monkeypatch):
    monkeypatch.setattr(queue_rescue, "READY_LINE_MS", 60)
    rounds, a = make()
    stopped(rounds, a)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.get_ready(line=False)                              # something answers, but our process has not said it is ready
    assert a.phase == START
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == [] and "did not print that it is ready" in log_text(rounds.r, a.profile)
    a.say(READY)
    rounds.wait()
    assert a.comfy.names() == [] and rounds.header() == "4 saved jobs"


def test_the_ready_line_may_come_after_the_state(make):
    rounds, a = make()
    stopped(rounds, a)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    a.get_ready(line=False)
    a.say(READY[:9])
    assert a.phase == START
    a.say(READY[9:])
    rounds.pump(lambda: not a.phase)
    assert len(a.comfy.names()) == 4


def test_it_is_sent_once_whatever_the_server_prints(make):
    rounds, a = make()
    whole_round(rounds, a)
    a.say(READY)
    rounds.w._on_state_changed(a.id)
    rounds.wait()
    assert a.comfy.names() == ["j0", "j1", "j2", "j3"]


@pytest.mark.parametrize("pieces", [
    (START_LINE, IPV4, IPV6), (START_LINE + IPV4, IPV6), (START_LINE + IPV4 + IPV6,),
    (START_LINE[:20], START_LINE[20:] + IPV4[:40], IPV4[40:] + IPV6[:30], IPV6[30:]),
    (START_LINE, IPV4 + IPV6[:-3], IPV6[-3:])], ids=["three", "two", "one", "cut", "cut in the port"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_server_with_two_addresses(make, kind, pieces):
    """It prints a ready line for each. The second one is not another start, whenever it comes."""
    rounds, a = make(kind=kind)
    in_phase(rounds, a, START)
    hold(a, "POST", "/prompt")
    for n, piece in enumerate(pieces):
        a.say(piece)
        if "GUI" in "".join(pieces[:n + 1]) and a.inst.state == State.STARTING:
            a.inst.run()
        rounds.wait(0.03)
    assert a.phase == SEND
    a.web.trouble = lambda method, path: None
    a.web.release.set()
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == ["j0", "j1", "j2", "j3"] and rounds.header() == ""
    assert "restarted itself" not in log_text(rounds.r, a.profile)


@pytest.mark.parametrize("earlier_run", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_queue_again_and_a_second_address(make, kind, earlier_run):
    """The user is quicker than the output: the server answers, and its own lines come after the click."""
    rounds, a = make(kind=kind, comfy=FakeComfy(), start=False)
    left_over(rounds, a, (rescue.OFF,) * 2)
    if earlier_run:                                      # with the same lines
        rounds.r.start(a.profile, State.STARTING)
        a.say(START_LINE + IPV4 + IPV6)
        a.inst.end(0)
    rounds.r.start(a.profile, State.RUNNING)
    rounds.w._refresh_header()
    hold(a, "POST", "/prompt")
    rounds.rescue.queue_again(rounds.rescue._own_books())
    assert a.phase == SEND
    for piece in (START_LINE, IPV4, IPV6):
        a.say(piece)
    assert a.phase == SEND
    a.web.trouble = lambda method, path: None
    a.web.release.set()
    rounds.pump(lambda: not a.phase)
    assert len(a.comfy.names()) == 2 and rounds.header() == ""


SELF_RESTARTS = {
    "one address": (IPV4, (START_LINE + IPV4,)),
    "two addresses": (IPV4 + IPV6, (START_LINE, IPV4, IPV6)),
    "cut in two": (IPV4 + IPV6, ("Restarting...\n" + START_LINE[:25], START_LINE[25:] + IPV4[:35], IPV4[35:])),
    "another address": (IPV4, (START_LINE, IPV6)),
    "without the start line": (IPV4 + IPV6, (IPV4,)),
}


@pytest.mark.parametrize("phase", [TAKE, BACK, SEND])
@pytest.mark.parametrize("how", SELF_RESTARTS)
@pytest.mark.parametrize("kind", KINDS)
def test_a_self_restart_is_noticed_in_every_phase(make, monkeypatch, kind, phase, how):
    own, again = SELF_RESTARTS[how]
    monkeypatch.setattr(sys.modules[__name__], "READY", START_LINE + own)
    rounds, a = make(kind=kind)
    in_phase(rounds, a, phase)
    a.say("got prompt\n")
    assert a.phase == phase
    for piece in again:
        a.say(piece)
    assert a.phase == "" and a.inst.state == State.RUNNING and a.saved()
    assert log_text(rounds.r, a.profile).count("restarted itself") == 1


def test_a_self_restart_of_a_server_of_an_earlier_launcher(make):
    """Its own lines were printed long ago, and may never have been read here."""
    rounds, a = make(kind="kept")
    rounds.r.manager._runs[a.id] = 0
    rounds.rescue._starts.clear()
    in_phase(rounds, a, TAKE)
    a.say(START_LINE + IPV4)
    assert a.phase == "" and "restarted itself" in log_text(rounds.r, a.profile)


def test_the_jobs_of_the_window_with_two_addresses(make, monkeypatch):
    """The same lines tell the tray messages that the waiting jobs are gone."""
    rounds, a = make(start=False)
    rounds.r.start(a.profile, State.RUNNING)
    told = []
    monkeypatch.setattr(rounds.w._jobs[a.id], "restarted", lambda: told.append(1))
    for piece in (START_LINE, IPV4, IPV6):
        a.say(piece)
    assert told == []
    for piece in (START_LINE, IPV4, IPV6):
        a.say(piece)
    assert told == [1]


def test_a_server_that_ends_while_it_gets_the_jobs(make):
    rounds, a = make()
    stopped(rounds, a)
    rounds.pump(lambda: a.inst.state == State.STARTING)
    count = []
    a.web.trouble = lambda method, path: count.append(1) if path == "/prompt" else None
    a.get_ready()
    rounds.pump(lambda: len(count) >= 2)
    taken = len(a.comfy.names())
    a.inst.end(1)
    assert a.phase == "" and 0 < len(a.saved()) < 4 and taken < 4
    assert set(a.saved()) <= {rescue.OFF, rescue.UNSURE} and "ended while" in log_text(rounds.r, a.profile)


def test_comfyui_restarts_itself_while_the_jobs_are_taken_off(make):
    rounds, a = make()
    a.restart_choice()
    rounds.pump(lambda: a.saved())
    a.say(READY)
    assert a.phase == "" and a.inst.stops == 0 and a.saved()
    rounds.wait()
    assert a.inst.stops == 0 and "restarted itself" in log_text(rounds.r, a.profile)


# ================================================================ what gets in the way
def hold(a, method, path):
    """Requests to ``path`` are not answered (yet)."""
    a.web.trouble = lambda m, p: "slow" if m == method and p.startswith(path) else None


def in_phase(rounds, a, phase):
    """Bring it to a phase and keep it there."""
    if phase == "nothing saved":
        def later():
            offer = rounds.r.boxes.offer
            offer.begin()
            rounds.pump(lambda: offer.look is not None)
            hold(a, "GET", "/queue")
            return RESCUE
        rounds.r.boxes.answers = [later]
        rounds.w._restart_profile(a.profile)
        assert a.phase == TAKE
    elif phase == TAKE:
        a.restart_choice()
        hold(a, "POST", "/queue")
        rounds.pump(lambda: rounds.rescue.may_stop(a.id))
    elif phase == BACK:
        a.restart_choice()
        rounds.w._restart_check = lambda *args, **kw: (["No."], [], ([a.profile], {}))
        hold(a, "POST", "/prompt")
        a.until(BACK)
        rounds.pump(lambda: "/prompt" in [p for _m, p in a.web.seen])
        del rounds.w._restart_check
    elif phase == STOP:
        a.restart_choice()
        a.until(STOP)
    else:
        stopped(rounds, a)
        rounds.pump(lambda: a.inst.state == State.STARTING)
        if phase == SEND:
            hold(a, "POST", "/prompt")
            a.get_ready()
            rounds.pump(lambda: "/prompt" in [p for _m, p in a.web.seen])
    return a.inst


PHASES = ("nothing saved", TAKE, BACK, STOP, START, SEND)


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("how", ["exit", "sign-out", "rcl", "force", "ends", "stop all rcl"])
def test_it_is_given_up_and_nothing_is_forgotten(make, phase, how):
    if (phase, how) == (STOP, "ends"):
        return                                                # what the restart waits for: see the next test
    rounds, a = make(kind="kept" if how == "exit" else "wsl")
    inst = in_phase(rounds, a, phase)
    rounds.w.SESSION_STOP_WAIT_MS = rounds.w.SESSION_KILL_WAIT_MS = 1
    boxes = len(rounds.r.boxes.shown)
    if how == "exit":
        rounds.w._begin_quit(keep_detached=True)
    elif how == "sign-out":
        rounds.w._on_commit_data()
    elif how == "rcl":
        rounds.r.rcl("stop", "A")
    elif how == "force":
        rounds.w._force_stop(a.id)
    elif how == "stop all rcl":
        rounds.w.stop_all_by_command()
    if how == "ends" or inst.state == State.STOPPING:
        inst.end(0 if phase == STOP else 1)
    assert a.phase == "" and len(rounds.r.boxes.shown) == boxes
    rounds.wait(0.05)
    left = a.saved()
    if phase == "nothing saved":
        assert left == [] and len(a.comfy.names()) == 4       # every job is still on the server (that is stopped)
    elif phase in (STOP, START):
        assert left == [rescue.OFF] * 4
    else:
        assert left and set(left) <= {rescue.OFF, rescue.UNSURE}
        assert len(left) + len(a.comfy.names()) >= 4          # each job is in the file or on the server
    # The file says the same, and a new launcher offers them.
    again = rescue.RescueStore(rounds.w.store.path)
    again.load()
    assert sum(len(b.left) for b in again.books) == len(left) and again.problems == []
    rounds.w._session_ending = False


def test_the_end_of_the_stop_phase_starts_the_sending(make):
    """The end that the restart waits for."""
    rounds, a = make()
    in_phase(rounds, a, STOP)
    assert rounds.header() == ""                         # not offered while they are on their way
    a.end()
    assert a.phase == START and rounds.header() == ""


def test_the_book_hears_the_old_server_from_the_start(make):
    rounds, a = make()
    in_phase(rounds, a, TAKE)
    book = rounds.rescue._work[a.id].book
    before = book.arrived_late
    a.say("got prompt\n")
    assert book.arrived_late == before + 1


def test_stop_while_the_jobs_are_taken_off(make):
    rounds, a = make()
    inst = in_phase(rounds, a, TAKE)
    rounds.w._stop_current()                             # they are in the file: no question
    assert inst.stops == 1 and a.phase == "" and a.saved() == [rescue.UNSURE] * 4
    assert len(rounds.r.boxes.shown) == 1 and not rounds.r.manager.restart_pending(a.id)


@pytest.mark.parametrize("answer", [CANCEL, NOW, LATER])
def test_stop_before_anything_is_saved_asks_as_usual(make, answer):
    rounds, a = make()
    inst = in_phase(rounds, a, "nothing saved")
    rounds.r.boxes.answers = [answer]
    rounds.w._stop_current()
    assert a.phase == "" and rounds.r.boxes.shown[-1][0] == "Stop 'A'?"
    a.web.release.set()
    rounds.wait()
    assert inst.stops == int(answer == NOW) and len(a.comfy.names()) == 4
    assert (rounds.r.pending(a.profile) == "stop") == (answer == LATER)


def test_stop_all_before_anything_is_saved_drops_the_restart(make):
    rounds, a = make()
    inst = in_phase(rounds, a, "nothing saved")
    rounds.r.boxes.answers = [lambda: CANCEL if a.phase == "" else pytest.fail("it could restart behind the box")]
    rounds.w._stop_all()
    a.web.release.set()
    rounds.wait()
    assert inst.stops == 0 and len(a.comfy.names()) == 4 and rounds.r.boxes.answers == []


@pytest.mark.parametrize("answer", [CANCEL, NOW])
def test_stop_while_the_jobs_go_back_asks(make, answer):
    """The take-off was cancelled and the server has some of its jobs again: stopping it would lose them."""
    rounds, a = make()
    inst = in_phase(rounds, a, TAKE)
    sent = []

    def trouble(method, path):
        if path == "/prompt":
            sent.append(1)
            return "slow" if len(sent) == 3 else None
    a.web.trouble = trouble
    rounds.w._cancel_waiting(a.id)
    a.web.release.set()
    a.web.release = type(a.web.release)()
    rounds.pump(lambda: len(sent) == 3)
    assert a.phase == TAKE and not rounds.rescue.may_stop(a.id) and len(a.comfy.names()) == 2
    rounds.r.boxes.answers = [answer]
    rounds.w._stop_current()
    assert rounds.r.boxes.shown[-1][0] == "Stop 'A'?" and inst.stops == int(answer == NOW)
    a.web.release.set()
    if answer == CANCEL:
        rounds.pump(lambda: not a.phase)
        assert len(a.comfy.names()) == 4 and rounds.rescue.store.books == []
    else:
        assert sorted(a.saved()) == [rescue.OFF, rescue.UNSURE]


def going_back(rounds, a, why):
    """The take-off has ended without a restart, and the server is too slow to have any of its jobs back."""
    in_phase(rounds, a, TAKE)
    book, seen = rounds.rescue._work[a.id].book, []
    if why == "cancel":
        rounds.w._cancel_waiting(a.id)
    else:
        with a.web.lock:
            a.comfy.add("paid", node="Paid")             # a job that cannot be saved: it gives up by itself

    def trouble(method, path):
        if (method, path) == ("GET", "/queue") and not book._listening:      # the first request of the way back
            seen.append(1)
            return "slow"
    a.web.trouble = trouble
    release, a.web.release = a.web.release, type(a.web.release)()
    release.set()
    rounds.pump(lambda: seen)
    assert a.phase == TAKE and book.left and "j0" not in a.comfy.names()


@pytest.mark.parametrize("answer", [CANCEL, NOW, LATER])
@pytest.mark.parametrize("button", ["stop", "stop all"])
@pytest.mark.parametrize("why", ["cancel", "gives up"])
def test_the_running_job_is_not_given_up_any_more(make, why, button, answer):
    """It was only given up for the restart, and there is none now."""
    rounds, a = make()
    going_back(rounds, a, why)
    inst, boxes = a.inst, len(rounds.r.boxes.shown)
    rounds.r.boxes.answers = [answer]
    rounds.w._stop_current() if button == "stop" else rounds.w._stop_all()
    assert len(rounds.r.boxes.shown) == boxes + 1 and inst.stops == int(answer == NOW)
    a.web.trouble = lambda method, path: None
    a.web.release.set()
    if answer == NOW:
        assert a.phase == "" and len(a.saved()) == 4
        return
    rounds.pump(lambda: not a.phase)
    assert [n for n in a.comfy.names() if n != "paid"] == ["j0", "j1", "j2", "j3"]
    assert inst.stops == 0 and (rounds.r.pending(a.profile) == "stop") == (answer == LATER)


@pytest.mark.parametrize("button", ["stop", "stop all"])
def test_stop_right_after_cancel_asks(make, button):
    """The flow has not even noticed the cancel: it waits for an answer of the server."""
    rounds, a = make()
    in_phase(rounds, a, TAKE)
    rounds.w._cancel_waiting(a.id)
    boxes = len(rounds.r.boxes.shown)
    rounds.r.boxes.answers = [CANCEL]
    rounds.w._stop_current() if button == "stop" else rounds.w._stop_all()
    assert a.phase == TAKE and len(rounds.r.boxes.shown) == boxes + 1 and a.inst.stops == 0


def test_stop_all_while_a_take_off_turns_back_behind_the_look(make):
    """At the click A needed no question. It does when B has been looked at, even if nothing renders on A."""
    rounds, a, b = make("A", "B")
    a.comfy.running.clear()
    in_phase(rounds, a, TAKE)
    looks = []
    rounds.r.guard._look_at_all = lambda ids, done: looks.append((ids, done))
    rounds.w._stop_all()
    rounds.w._cancel_waiting(a.id)
    rounds.r.guard.tracker.busy = lambda server_id: False
    rounds.r.boxes.answers = [CANCEL]
    looks[0][1]({i: (0, 0) for i in looks[0][0]})
    rendering, _, others = rounds.r.boxes.shown[-1][2].partition("\n\n")
    assert "'A' (" in rendering and "'A'" not in others and a.inst.stops == 0


@pytest.mark.parametrize("phase", [BACK, "going back"])
def test_stop_asks_while_the_jobs_go_back_even_if_nothing_renders(make, monkeypatch, phase):
    rounds, a = make()
    in_phase(rounds, a, BACK) if phase == BACK else going_back(rounds, a, "cancel")
    monkeypatch.setattr(rounds.r.guard.tracker, "busy", lambda server_id: False)
    boxes = len(rounds.r.boxes.shown)
    rounds.r.boxes.answers = [CANCEL]
    rounds.w._stop_current()
    assert len(rounds.r.boxes.shown) == boxes + 1 and a.inst.stops == 0


@pytest.mark.parametrize("answer", [CANCEL, NOW])
def test_stop_while_the_new_server_gets_the_jobs_asks(make, answer):
    rounds, a = make()
    inst = in_phase(rounds, a, SEND)
    rounds.r.boxes.answers = [answer]
    rounds.w._stop_current()
    assert rounds.r.boxes.shown[-1][0] == "Stop 'A'?"
    assert inst.stops == int(answer == NOW) and (a.phase == SEND) == (answer == CANCEL)
    if answer == CANCEL:
        a.web.trouble = lambda method, path: None
        a.web.release.set()
        rounds.pump(lambda: not a.phase)
        assert len(a.comfy.names()) == 4 and rounds.header() == ""


@pytest.mark.parametrize("answer", [NOW, LATER])
def test_stop_all_with_one_that_renders_and_one_whose_jobs_are_saved(make, answer):
    rounds, a, b = make("A", "B")
    first = in_phase(rounds, a, TAKE)
    rounds.r.boxes.answers = [answer]
    rounds.w._stop_all()
    assert "stops now either way: 'A'" in rounds.r.boxes.shown[-1][2]
    assert first.stops == 1 and a.saved() == [rescue.UNSURE] * 4
    assert b.inst.stops == int(answer == NOW) and (rounds.r.pending(b.profile) == "stop") == (answer == LATER)


def test_two_servers_at_once(make):
    rounds, a, b = make("A", "B")
    b.web.comfy = filled(3)
    a.restart_choice()
    b.restart_choice()
    a.until(STOP)
    b.until(STOP)
    b.end()
    a.end()
    rounds.pump(lambda: a.inst.state == b.inst.state == State.STARTING)
    a.get_ready()
    b.get_ready()
    rounds.pump(lambda: not a.phase and not b.phase)
    assert a.comfy.names() == ["j0", "j1", "j2", "j3"] and b.comfy.names() == ["j0", "j1", "j2"]
    assert a.inst.stops == 0 and b.inst.stops == 0 and rounds.rescue.store.books == []


@pytest.mark.parametrize("phase", [TAKE, BACK, SEND])
def test_a_second_click_waits(make, phase):
    rounds, a = make()
    inst = in_phase(rounds, a, phase)
    boxes = len(rounds.r.boxes.shown)
    rounds.w._restart_current()
    rounds.w._stop_current_when_done()
    assert len(rounds.r.boxes.shown) == boxes and a.phase == phase and inst.stops == 0
    assert rounds.r.pending(a.profile) is None
    assert "on their way" in rounds.w.statusBar().currentMessage()


@pytest.mark.parametrize("phase", [TAKE, BACK, SEND])
def test_nothing_stops_it_by_itself_and_no_message_is_sent(make, phase, monkeypatch):
    rounds, a = make()
    in_phase(rounds, a, phase)
    told, seen = [], []
    monkeypatch.setattr(rounds.w, "_tell_queue_done", lambda profile_id, summary: told.append(summary))
    reading = rounds.w._jobs[a.id].reading
    rounds.w._jobs[a.id].reading = lambda running, pending: seen.append(running) or reading(running, pending)
    a.inst.profile.idle_stop_minutes = 1
    rounds.w.idle.start(a.id, 1)
    verdicts = []
    monkeypatch.setattr(rounds.w.idle, "update", lambda *args: verdicts.append(args))
    clock = [time.monotonic()]
    rounds.w._jobs[a.id]._clock = lambda: clock[0]
    for _ in range(6):
        clock[0] += 30
        rounds.w._on_status(a.id, ServerStatus(0, 0, (), 0.0))
    assert verdicts == [] and [s for s in told if s is not None] == [] and a.inst.stops == 0
    assert seen == [1] * 6                               # an empty queue is not a done one now
    assert rounds.r.guard.holds(a.id)


def test_the_pc_stays_awake_during_the_round(make):
    rounds, a = make()
    stopped(rounds, a)
    assert rounds.r.guard.awake.on
    rounds.w._cancel_waiting(a.id)
    assert not rounds.r.guard.awake.on and rounds.r.awake[-1] == ES_CONTINUOUS


def test_no_switch_while_jobs_are_moved(make):
    rounds, a, b = make("A", "B")
    in_phase(rounds, a, TAKE)
    b.inst.end(0)
    assert "are being moved" in rounds.w.switch.refusal(b.profile)
    rounds.w._stop_current()
    assert "are being moved" not in rounds.w.switch.refusal(b.profile)


@pytest.mark.parametrize("phase", [STOP, START, SEND])
def test_a_switch_away_from_a_server_whose_jobs_are_saved(make, phase):
    rounds, a, b = make("A", "B")
    b.inst.end(0)
    b.profile.port = a.profile.port                      # B can only run when A does not
    inst = in_phase(rounds, a, phase)
    rounds.r.boxes.answers = [NOW] if phase == SEND else []
    rounds.w.switch.switch_to(b.profile)

    def away():
        rounds.w.switch.tick()
        if inst.state == State.STOPPING:
            inst.end(0)
        return b.inst.state == State.STARTING
    rounds.pump(away)
    assert a.phase == "" and not rounds.r.manager.is_busy(a.id)
    left = a.saved()
    assert left == [rescue.OFF] * 4 if phase != SEND else sorted(left) == [rescue.OFF] * 3 + [rescue.UNSURE]


def test_a_crash_or_rcl_never_saves_a_queue(make):
    rounds, a = make(start=False)
    a.profile.restart_on_crash = True
    a.start()
    a.inst.end(1)
    rounds.pump(lambda: a.inst.state == State.STARTING, 12)
    a.get_ready()
    rounds.r.rcl("stop", "A")
    a.inst.end(0)
    rounds.r.rcl("start", "A")
    rounds.wait()
    assert rounds.r.boxes.shown == [] and rounds.rescue.store.books == [] and a.phase == ""
    assert not [p for m, p in a.web.seen if m == "POST"]


def test_a_crash_restart_during_the_take_off_is_no_rescue(make):
    rounds, a = make(start=False)
    a.profile.restart_on_crash = True
    a.start()
    in_phase(rounds, a, TAKE)
    a.inst.end(1)
    a.web.trouble = lambda method, path: None
    a.web.comfy = FakeComfy()
    a.web.release.set()
    rounds.pump(lambda: a.inst.state == State.STARTING, 12)
    a.get_ready()
    rounds.wait()
    assert a.comfy.names() == [] and rounds.header() == "4 saved jobs"


def test_closing_says_it(make):
    rounds, a = make()
    assert rounds.rescue.closing_text() == ""
    in_phase(rounds, a, TAKE)
    assert "waiting jobs of 'A'" in rounds.r.guard.closing_details()


NOT_SAVED = "The waiting jobs of 'A' are not saved yet."
OFFERED = "are offered when the launcher runs again"


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("kind", KINDS)
def test_closing_only_promises_what_is_true(make, kind, phase):
    rounds, a = make(kind=kind)
    in_phase(rounds, a, phase)
    text = rounds.r.guard.closing_details()
    assert (NOT_SAVED in text) == (phase == "nothing saved") and (OFFERED in text) == (phase != "nothing saved")
    if phase == "nothing saved":
        assert ("lost if the server stops now" in text) == (kind != "kept")
        assert ("Exit leaves them on the server, which keeps running; Stop all and exit loses them." in text) == (
            kind == "kept")
    # And that is what an exit does.
    rounds.rescue.interrupt(None)
    assert bool(a.saved()) == (OFFERED in text)


def test_closing_with_servers_in_different_phases(make):
    rounds, a, b, c = make("A", "B", "C")
    in_phase(rounds, a, "nothing saved")
    in_phase(rounds, b, "nothing saved")
    in_phase(rounds, c, STOP)
    text = rounds.rescue.closing_text()
    assert "jobs of 'A' and 'B' are not saved yet. They are lost if the servers stop now." in text
    assert "jobs of 'C' are being saved" in text and OFFERED in text
    kept = rounds.r.manager.detached_ids
    rounds.r.manager.detached_ids = lambda: [b.id]
    text = rounds.rescue.closing_text()
    assert NOT_SAVED + " They are lost if the server stops now." in text
    assert "jobs of 'B' are not saved yet. Exit leaves them" in text and "jobs of 'C' are being" in text
    rounds.r.manager.detached_ids = kept


def test_closing_says_nothing_when_no_job_is_left(make):
    rounds, a = make()
    in_phase(rounds, a, STOP)
    book = rounds.rescue._work[a.id].book
    for job in book.jobs:
        book.set(job, rescue.GONE)
    assert rounds.rescue.closing_text() == ""


# ================================================================ the header
class Clicks:
    """The module's own boxes: each takes the next label to press (None: Escape). It may also be a function."""

    def __init__(self, monkeypatch, *labels):
        self.labels, self.seen = list(labels), []

        def execute(box):
            texts = [b.text().replace("&", "") for b in box.buttons()]
            self.seen.append((box.text(), box.informativeText(), texts,
                              [b.text() for b in box.buttons() if b.property("primary")]))
            label = self.labels.pop(0)
            if callable(label):
                label = label()
            self.clicked = next((b for b in box.buttons() if b.text().replace("&", "") == label), box.escapeButton())
        monkeypatch.setattr(QMessageBox, "exec", execute)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: self.clicked)


def left_over(rounds, a, states=(rescue.OFF, rescue.OFF, rescue.UNSURE), profile_id=None, name="A"):
    """A rescue of an earlier session with jobs in these states."""
    server = filled(len(states), running=False)
    view = rescue.read_queue(server.handle("GET", "/queue")[1])
    book = rounds.rescue.store.new(profile_id or a.id, name, "earlier")
    book.add(list(view.waiting))
    for job, state in zip(list(book.jobs), states):
        book.set(job, state, rescue.WHY_LOST if state == rescue.UNSURE else "")
    rounds.rescue.store.load()
    rounds.w._refresh_header()


def test_jobs_of_an_earlier_session_are_only_offered(make):
    rounds, a = make(comfy=FakeComfy(), start=False)
    left_over(rounds, a)
    line = rounds.w.rescue.own
    assert rounds.header() == "3 saved jobs" and not line.again.isEnabled() and line.discard.isEnabled()
    a.start()
    rounds.wait()
    assert line.again.isEnabled() and a.comfy.names() == []


@pytest.mark.parametrize("label, expected, left", [
    ("Queue only the other 2 jobs", ["j0", "j1"], "1 saved job"),
    ("Queue all 3 jobs", ["j0", "j1", "j2"], ""), (None, [], "3 saved jobs")])
def test_unsure_jobs_are_asked_about(make, monkeypatch, label, expected, left):
    rounds, a = make(comfy=FakeComfy())
    left_over(rounds, a)
    clicks = Clicks(monkeypatch, label)
    rounds.w.rescue.own.again.click()
    rounds.pump(lambda: not a.phase)
    text, details, _buttons, primary = clicks.seen[0]
    assert "may render twice" in text and rescue.WHY_LOST in details and primary == ["Queue only the other 2 jobs"]
    assert a.comfy.names() == expected and rounds.header() == left


def test_certain_jobs_go_without_a_question_and_several_rescues_in_order(make):
    rounds, a = make(comfy=FakeComfy())
    left_over(rounds, a, (rescue.OFF, rescue.OFF))
    left_over(rounds, a, (rescue.OFF,))
    assert rounds.header() == "3 saved jobs"
    rounds.w.rescue.own.again.click()
    rounds.w.rescue.own.again.click()                    # a second click does nothing
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == ["j0", "j1", "j0"] and rounds.header() == ""


@pytest.mark.parametrize("label", ["Discard", None])
def test_discard_asks_first(make, monkeypatch, label):
    rounds, a = make(comfy=FakeComfy())
    left_over(rounds, a)
    clicks = Clicks(monkeypatch, label)
    rounds.w.rescue.own.discard.click()
    assert clicks.seen[0][0] == "Discard 3 saved jobs of 'A'?" and clicks.seen[0][3] == []
    assert rounds.header() == ("" if label else "3 saved jobs")
    assert bool(list(rounds.w.store.path.parent.glob("*.jobs"))) == (label is None)


def test_a_server_that_ends_behind_the_question(make, monkeypatch):
    rounds, a = make(comfy=FakeComfy())
    left_over(rounds, a)
    Clicks(monkeypatch, lambda: a.inst.end(1) or "Queue all 3 jobs")
    rounds.w.rescue.own.again.click()
    assert a.phase == "" and rounds.header() == "3 saved jobs" and "something changed" in log_text(
        rounds.r, a.profile)


def test_jobs_of_a_deleted_configuration(make, monkeypatch):
    rounds, a = make(comfy=FakeComfy())
    left_over(rounds, a, (rescue.OFF, rescue.OFF), profile_id="gone", name="Old")
    line = rounds.w.rescue.orphan
    assert rounds.header() == "" and line.label.text() == "2 saved jobs of 'Old' (deleted configuration)"
    line.show_text("2 saved jobs of 'Flux <s>old</s>' (deleted configuration)")
    assert "&lt;s&gt;old&lt;/s&gt;" in line.label.toolTip()
    # A config file that could not be read: nothing is known to be deleted, so nothing can be discarded.
    before, rounds.w.store._not_loaded = rounds.w.store._not_loaded, "unreadable"
    rounds.w.rescue.show()
    assert line.isHidden() and rounds.w.rescue._orphan_books() == [] and len(rounds.rescue.store.open_books()) == 1
    rounds.w.store._not_loaded = before
    rounds.w.rescue.show()
    assert not line.isHidden()
    clicks = Clicks(monkeypatch, None, "Queue 2 jobs")
    line.again.click()
    assert a.phase == "" and "saved for 'Old'" in clicks.seen[0][1]
    line.again.click()
    rounds.pump(lambda: not a.phase)
    assert a.comfy.names() == ["j0", "j1"] and line.isHidden()


def test_deleting_a_configuration_keeps_its_jobs(make, monkeypatch):
    rounds, a, b = make("A", "B", comfy=FakeComfy(), start=False)
    left_over(rounds, a, (rescue.OFF,))
    rounds.w._select_profile(a.profile)
    asked = []
    monkeypatch.setattr(rounds.w, "_confirm", lambda title, text, ok, danger=False: asked.append(text) or True)
    rounds.w._delete_profile()
    assert "Its saved jobs are kept." in asked[0]
    assert "'A' (deleted configuration)" in rounds.w.rescue.orphan.label.text()


def test_the_details_and_a_damaged_file(make):
    rounds, a = make(comfy=FakeComfy())
    left_over(rounds, a)
    text = rounds.rescue.details_text(rounds.rescue._own_books())
    assert "3 jobs of 'A'" in text and "2 can be queued again" in text and rescue.WHY_LOST in text
    assert "Sampler" not in text
    path = next(rounds.w.store.path.parent.glob("*.jobs"))
    path.write_bytes(b"nothing")
    rounds.rescue.store.load()
    rounds.w._refresh_header()
    assert rounds.header() == "" and "1 file of saved jobs" in rounds.w.rescue.damaged.label.text()
    assert "damaged" in rounds.rescue.details_text([])
    rounds.w.rescue.damaged.discard.click()
    assert rounds.w.rescue.panel.isHidden() and len(list(rounds.w.store.path.parent.glob("*.broken-*"))) == 1


def test_nothing_of_a_job_is_in_the_log_or_the_config(make):
    rounds, a = make()
    whole_round(rounds, a)
    rounds.w._save_now()
    assert READY_PATTERN.search(READY)
    for text in (log_text(rounds.r, a.profile), rounds.w.store.path.read_text(encoding="utf-8")):
        assert "Sampler" not in text and "j0" not in text


@pytest.mark.parametrize("where", ["row", "header"])
def test_the_progress_can_be_cancelled_from_both_places(make, where):
    rounds, a = make()
    in_phase(rounds, a, TAKE)
    line = rounds.w.pending_line if where == "header" else rounds.w._rows[a.id].pending
    assert line.text() and line.cancel.isEnabled() and "go back" in line.cancel.toolTip()
    a.web.trouble = lambda method, path: None
    line.cancel.click()
    assert not line.cancel.isEnabled() and "Cancelling" in line.text()
    a.web.release.set()
    rounds.pump(lambda: not a.phase)
    assert len(a.comfy.names()) == 4 and a.inst.stops == 0 and rounds.rescue.store.books == []


@pytest.mark.parametrize("details", ["", "Restarting it now ends the running job and drops the jobs that wait. " * 3])
def test_a_note_too_long_for_the_screen_scrolls_and_the_box_is_at_rest(qapp, details):   # noqa: F811
    """Fitting it used to change the note's height twice each time, which asked for the next fit, without end."""
    from PySide6.QtCore import QEvent, QObject

    class Count(QObject):
        seen = 0

        def eventFilter(self, _target, event):
            self.seen += event.type() == QEvent.Type.LayoutRequest
            return False

    box = stop_dialogs._WideBox(QMessageBox.Icon.Question, "Restart", "Restart?", QMessageBox.StandardButton.Cancel, None)
    box.setInformativeText(details)
    box.add_note("short")
    box.show()
    qapp.processEvents()
    low = box.height()
    box.set_note("\n".join(f"line {n}" for n in range(200)))
    for _ in range(20):
        qapp.processEvents()
    count = Count()
    box.installEventFilter(count)
    bar = box._area.verticalScrollBar()
    assert box.height() > low and bar.maximum() > 0
    bar.setValue(bar.maximum())
    for _ in range(20):
        qapp.processEvents()
    assert count.seen == 0 and bar.value() == bar.maximum() > 0
    assert box.geometry().bottom() <= box.screen().availableGeometry().bottom()
    box.set_note("short")                     # and it gets small again
    for _ in range(20):
        qapp.processEvents()
    assert box.height() == low and bar.maximum() == 0
    box.close()
    box.deleteLater()
