"""Restart a server and queue its waiting jobs again: the window's side of ``rescue.py`` and ``rescuehttp.py``.

``Offer`` looks at the queue while the restart question is open. ``QueueRescue`` then takes the jobs off the old
server, restarts it, and queues them again on the new one. What is left is offered in the header.

One server's rescue goes through these phases:

TAKE   the jobs are saved and taken off. Only an outcome with ``stop_now`` goes on, and then at once.
BACK   the server was not stopped after that: it gets its jobs back.
STOP   the old server ends. Everything it still prints is given to the book, which is told when it has ended.
START  the new server gets ready. The jobs are sent by themselves only to the very next run of this server, after
       that run printed its own ready line; anything else (a crash, a stop, an unknown program at the port) only
       leaves them in the header.
SEND   the jobs are queued. Also after "Queue again" in the header.

The manager's signals reach this object before the window (it is made first), so the old server's end is noted
before a new one can print anything, and while the run's log file is still open. A flow that nobody can follow any
more is dropped, never waited for: the file is right at every moment, and ``settle`` marks what is not certain.
"""
from __future__ import annotations

import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from ..instance import State
from ..rescue import (Book, LookFirst, Outcome, PutBack, Refused, RescueStore, Send, TakeOff,
                      render_client_ids)
from ..rescuehttp import RescueRunner
from ..startreport import AGAIN, FIRST, StartWatch
from . import theme
from .report_ui import ReportDialog
from .stop_dialogs import RESCUE_TEXT, name_list
from .widgets import ElidedLabel, plain

TAKE, STOP, START, BACK, SEND = "take", "stop", "start", "back", "send"

READY_LINE_MS = 30_000            # after the server answers: its ready line must have come by then
AWAKE_SECONDS = 30 * 60.0         # a rescue keeps the PC awake no longer than this
STOPPED_LINE = "Stopped server"   # ComfyUI's last line after Ctrl+C: after it no job can arrive

_TIPS = {TAKE: "Do not restart. The jobs go back to the server, which keeps running.",
         BACK: "The jobs are being put back.",
         STOP: "Restart, but do not queue the jobs by themselves. They stay saved.",
         START: "Do not queue the jobs by themselves. They stay saved.",
         SEND: "Stop queueing. The jobs that are not queued yet stay saved."}


def _jobs(count: int, kind: str = "") -> str:
    return f"{count} {kind + ' ' if kind else ''}job{'' if count == 1 else 's'}"


class Offer(QObject):
    """What the restart question says about the waiting jobs. ``changed`` when the look at the queue has ended."""
    changed = Signal()

    def __init__(self, url: str, refused: str = "", parent: QObject | None = None):
        super().__init__(parent)
        self._url = url
        self._refused = refused
        self._runner: RescueRunner | None = None
        self.look = None
        self.with_running = False

    def begin(self) -> None:
        if self._refused or self._runner is not None or self.look is not None:
            return
        self._runner = RescueRunner(self._url, LookFirst(render_client_ids()), self)
        self._runner.finished.connect(self._looked)

    def _looked(self, look) -> None:
        self._runner, self.look = None, look
        self.changed.emit()

    def close(self) -> None:
        """The question has been answered."""
        if self._runner is not None:
            self._runner.drop()
            self._runner = None
        self.deleteLater()

    @property
    def can_offer(self) -> bool:
        return self.look is not None and self.look.can_offer

    @property
    def can_save_running(self) -> bool:
        return self.can_offer and self.look.can_save_running

    def text(self) -> str:
        if self._refused:
            return f"The waiting jobs cannot be queued again: {self._refused}"
        look = self.look
        if look is None:
            return "Looking at the waiting jobs, to see whether they can be queued again ..."
        if look.refused:
            return f"The waiting jobs cannot be queued again: {look.refused}"
        parts = []
        if look.can_offer:
            count = len(look.waiting_ids)
            parts.append(f"\"{RESCUE_TEXT}\" saves {_jobs(count, 'waiting')} and queues "
                         f"{'it' if count == 1 else 'them'} on the restarted server.")
            if look.running_skipped:
                parts.append("The running job cannot be queued again.")
        else:
            parts.append("None of the waiting jobs can be queued again." if look.skipped
                         else "No job is waiting, so there is nothing to queue again.")
        lost = look.lost_lines()
        if lost:
            parts.append("Restarting now always loses:\n" + "\n".join(f"  {line}" for line in lost))
        if look.can_offer and look.log_note:
            parts.append(f"{look.log_note} You may have to queue the saved jobs yourself after the restart.")
        return "\n\n".join(parts)


@dataclass(eq=False)
class _Work:
    """What is going on for one server."""
    server_id: str
    name: str
    phase: str
    book: Book
    run: int                                     # the manager's number of the run it works with
    text: str = ""
    runner: RescueRunner | None = None
    restart: tuple = ()                          # (configuration, option list, accepted warnings)
    books: list[Book] = field(default_factory=list)       # SEND: the ones after ``book``
    with_unsure: bool = False
    auto: bool = True                            # still sent by itself
    cancelled: bool = False
    stopped_line: bool = False
    ready_line: bool = False
    tail: str = ""                               # the end of the output so far
    told: list[str] = field(default_factory=list)
    timer: QTimer | None = None
    since: float = field(default_factory=time.monotonic)

    def saw(self, text: str, line: str) -> bool:
        """Whether ``line`` came with this piece of output, also when it is cut in two."""
        text = self.tail + text
        at = text.rfind(line)
        self.tail = text[at + len(line):][-200:] if at >= 0 else text[-200:]
        return at >= 0


class SavedLine(QWidget):
    """An icon, "3 saved jobs", and the buttons."""

    def __init__(self, first: str, second: str, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._icon = QLabel()
        self._icon.setFixedSize(14, 14)
        self.label = ElidedLabel()
        self.label.setObjectName("notice")
        self.again = QPushButton(first)
        self.discard = QPushButton(second)
        self.details = QPushButton("Details")
        self.details.setProperty("flat", True)
        row.addWidget(self._icon)
        row.addWidget(self.label)
        for button in (self.again, self.discard, self.details):
            button.setProperty("controlSize", "sm")
            row.addWidget(button)
        self.again.setVisible(bool(first))
        row.addStretch(1)
        self.retheme()
        self.setVisible(False)

    def show_text(self, text: str) -> None:
        self.label.setText(text)
        self.label.setToolTip(plain(text))
        self.setVisible(bool(text))

    def retheme(self) -> None:
        self._icon.setPixmap(theme.lucide_pixmap("triangle-alert", theme.C["warn"], 14))


class QueueRescue(QObject):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._session = secrets.token_hex(8)
        self._work: dict[str, _Work] = {}        # server id -> what is going on
        self._starts: dict[str, StartWatch] = {}  # server id -> the starts seen in its run
        self._problems_hidden = False
        self.store = RescueStore(window.store.path)
        self.store.load()
        window.manager.output.connect(self._on_output)
        window.manager.state_changed.connect(self._on_state)

        # Under the header's title: this configuration's jobs, those of a deleted one, and files that failed.
        self.panel = QWidget()
        column = QVBoxLayout(self.panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self.own = SavedLine("Queue again", "Discard")
        self.orphan = SavedLine("Queue again", "Discard")
        self.damaged = SavedLine("", "Hide")
        for line in (self.own, self.orphan, self.damaged):
            column.addWidget(line)
        self.own.again.clicked.connect(lambda: self.queue_again(self._own_books()))
        self.own.discard.clicked.connect(lambda: self.discard(self._own_books()))
        self.own.details.clicked.connect(lambda: self.show_details(self._own_books()))
        self.orphan.again.clicked.connect(lambda: self.queue_again(self._orphan_books()))
        self.orphan.discard.clicked.connect(lambda: self.discard(self._orphan_books()))
        self.orphan.details.clicked.connect(lambda: self.show_details(self._orphan_books()))
        self.damaged.details.clicked.connect(lambda: self.show_details([]))
        self.damaged.discard.clicked.connect(self._hide_problems)
        self.panel.setVisible(False)
        self.dialog: ReportDialog | None = None

    # -- what the rest of the window asks --------------------------------------
    def _phase(self, server_id: str) -> str:
        work = self._work.get(server_id)
        return work.phase if work is not None else ""

    def ids(self) -> list[str]:
        return list(self._work)

    def holds(self, server_id: str) -> bool:
        """Its jobs are on their way, so nothing stops or restarts it by itself (idle, waiting for its queue)."""
        return self._phase(server_id) in (TAKE, BACK, SEND)

    def sending(self, server_id: str) -> bool:
        """It is getting jobs (new, or its own back), so it is not idle whatever the last reading said."""
        return self._phase(server_id) in (BACK, SEND) or self._going_back(server_id)

    def _going_back(self, server_id: str) -> bool:
        """The take-off was cancelled or has given up: there is no restart any more, and the server keeps running."""
        work = self._work.get(server_id)
        return (work is not None and work.phase == TAKE and bool(work.book.jobs)
                and (work.cancelled or not work.book.leaving))

    def moving(self) -> str:
        """The name of a server that may be on its way out and in again, for a switch to wait for ("")."""
        return next((w.name for w in self._work.values() if w.phase in (TAKE, BACK)), "")

    def may_stop(self, server_id: str) -> bool:
        """Stop needs no question: its jobs are in a file already, and the running one was given up for the restart.
        That is only so while there is going to be a restart."""
        return (self._phase(server_id) == TAKE and bool(self._work[server_id].book.jobs)
                and not self._going_back(server_id))

    def before_stop(self, server_id: str | None = None) -> None:
        """Stop was pressed (None: Stop all). Where nothing is saved yet, the restart is dropped before the user
        is asked, so it cannot happen behind that question."""
        for one in (self.ids() if server_id is None else [server_id]):
            if self._phase(one) == TAKE and not self._work[one].book.jobs:
                self._give_up(self._work[one], "The restart was cancelled, because Stop was pressed.")

    def refuses(self, server_id: str) -> bool:
        """For a click on Restart (or a second one): said when it has to wait."""
        if not self.holds(server_id):
            return False
        self._window.statusBar().showMessage(
            f"The saved jobs of {self._window._profile_name(server_id)} are on their way. Wait until that is done, "
            "or cancel it.", 10000)
        return True

    def needs_pc(self) -> bool:
        now = time.monotonic()
        return any(now - w.since < AWAKE_SECONDS for w in self._work.values())

    def line_for(self, server_id: str) -> tuple[str, str, bool]:
        """(text, tip of Cancel, whether it can be cancelled) for the row and the header, or ("", "", False)."""
        work = self._work.get(server_id)
        if work is None or (work.phase in (STOP, START) and not work.auto):
            return "", "", False
        return work.text, _TIPS[work.phase], work.phase != BACK and not work.cancelled

    def closing_text(self) -> str:
        """For the question when the launcher closes: what happens to the jobs of each server that is worked on."""
        keep_running = set(self._window.manager.detached_ids())
        saved, lost, stay = [], [], []
        for work in self._work.values():
            if work.phase == TAKE and not work.book.jobs:
                (stay if work.server_id in keep_running else lost).append(work.name)   # nothing is in a file yet
            elif any(book.left for book in (work.book, *work.books)) and (work.phase != STOP or work.auto):
                saved.append(work.name)
        parts = []
        if lost:
            parts.append(f"The waiting jobs of {name_list(lost)} are not saved yet. They are lost if the "
                         f"server{'s stop' if len(lost) > 1 else ' stops'} now.")
        if stay:
            many = len(stay) > 1
            parts.append(f"The waiting jobs of {name_list(stay)} are not saved yet. Exit leaves them on the "
                         f"server{'s, which keep' if many else ', which keeps'} running; Stop all and exit loses them.")
        if saved:
            parts.append(f"The waiting jobs of {name_list(saved)} are being saved or queued again. After an exit, the "
                         "jobs that are not queued yet are offered when the launcher runs again.")
        return "\n\n".join(parts)

    # -- the question ------------------------------------------------------------
    def offer(self, server_id: str) -> Offer | None:
        """For the question before a restart. None: not for this server now."""
        if server_id in self._work or not self._window._is_running(server_id) \
                or self._window._is_checking(server_id):
            return None
        refused = ("There are too many saved jobs of earlier restarts. Queue them again or discard them first."
                   if self.store.full else "")
        return Offer(self._window.manager.instance(server_id).url, refused, self)

    # -- the round ---------------------------------------------------------------
    def begin(self, wanted, catalog, accepted: frozenset, offer: Offer) -> None:
        """The user chose it and every question is answered. ``wanted``: the settings to restart with."""
        window, server_id = self._window, wanted.id
        name = window._profile_name(server_id)
        if server_id in self._work or not offer.can_offer or not window._is_running(server_id):
            self._tell(server_id, "The server was not restarted: its jobs could not be saved now.")
            return
        try:
            book = self.store.new(server_id, name, self.run_id(server_id))
        except Refused as exc:
            self._tell(server_id, f"The server was not restarted: {exc}")
            return
        work = _Work(server_id, name, TAKE, book, window.manager.run_number(server_id),
                     "Saving the waiting jobs", restart=(wanted, catalog, accepted))
        self._work[server_id] = work
        self._run(work, TakeOff(self.store, book, offer.look, offer.with_running), self._taken)

    def run_id(self, server_id: str) -> str:
        """Text that is different for every start of a server. One that keeps running when the launcher closes has
        the same one for the next launcher."""
        manager = self._window.manager
        inst = manager.instance(server_id)
        if inst is not None and getattr(inst, "detached", False):
            pid, start, boot = inst.linux_pid, inst._linux_start, getattr(inst, "boot_id", "")
            if pid and start and boot:
                return f"wsl:{boot}:{pid}:{start}"
        return f"{self._session}:{server_id}:{manager.run_number(server_id)}"

    def _run(self, work: _Work, flow, done) -> None:
        runner = RescueRunner(self._window.manager.instance(work.server_id).url, flow, self)
        work.runner = runner

        def progress(event) -> None:
            if self._work.get(work.server_id) is work and work.runner is runner and not work.cancelled:
                work.text = event.text
                self._refresh(work.server_id)

        def finished(outcome) -> None:
            if self._work.get(work.server_id) is work and work.runner is runner:
                work.runner = None
                done(work, outcome)

        runner.progress.connect(progress)
        runner.finished.connect(finished)
        self._refresh(work.server_id)

    def _taken(self, work: _Work, outcome: Outcome) -> None:
        if not outcome.stop_now:
            self._end(work, outcome.text, notice=True)   # not touched, or it has its jobs back
            return
        why, resolved, reasons = self._last_check(work)
        if not why:
            manager, server_id = self._window.manager, work.server_id
            work.phase, work.tail, work.cancelled = STOP, "", False
            work.text = (f"Restarting. {_jobs(outcome.left)} to queue again" if outcome.left else "Restarting")
            if outcome.text:
                self._log(server_id, f"{outcome.text} Restarting the server.")
            # At once: every moment longer, a job can arrive that is not in the file.
            self._window._restart_now(resolved, work.restart[1], reasons)
            if self._work.get(server_id) is not work or work.phase != STOP:
                return                                   # it has ended already
            if not manager.not_stopping(server_id):
                self._refresh(server_id)
                return
            why = "it could not be stopped."
        work.phase, work.text = BACK, "Putting the jobs back"
        self._run(work, PutBack(work.book, why=why), self._put_back)

    def _last_check(self, work: _Work) -> tuple[str, object, dict]:
        """The checks of a restart once more, without a question: (why not, the settings, why each card)."""
        window = self._window
        wanted, catalog, accepted = work.restart
        if not window.guard._open():
            return "the launcher is closing.", None, {}
        if window.store.find(work.server_id) is None:
            return "its configuration was deleted.", None, {}
        try:
            errors, warnings, (resolved, reasons) = window._restart_check(wanted, catalog, look_at_port=True)
        except Exception as exc:   # noqa: BLE001 - the jobs are off the server: they must go back
            return f"its settings could not be checked ({type(exc).__name__}).", None, {}
        problems = errors + [text for key, text in warnings if key not in accepted]
        return " ".join(problems), resolved[0] if resolved else wanted, reasons

    def _put_back(self, work: _Work, outcome: Outcome) -> None:
        self._end(work, outcome.text, notice=True)

    def _old_server_ended(self, work: _Work, inst) -> None:
        """Its output is complete now, as far as it will ever be, and the new one has not started."""
        heard = work.stopped_line and inst is not None and bool(getattr(inst, "ended_gently", False))
        text = work.book.old_server_ended(heard)
        if text:
            self._tell(work.server_id, text, notice=True)
        left = len(work.book.left)
        if not left:
            self._end(work, "")
        elif left == work.book.unsure or not self._window.manager.restart_pending(work.server_id):
            self._end(work, self._kept(work))
        elif not work.auto:
            self._end(work, "")                          # the user has been told, or the launcher closes
        else:
            work.phase, work.ready_line = START, False
            work.text = f"Restarting. {_jobs(left)} to queue again"
            self._refresh(work.server_id)

    def _kept(self, work: _Work, why: str = "") -> str:
        left = len(work.book.left)
        if not left:
            return why
        return (f"{why} " if why else "") + (f"{_jobs(left)} {'is' if left == 1 else 'are'} still saved. "
                                             "Use Queue again when the server runs.")

    def _maybe_send(self, work: _Work) -> None:
        """START: the run after the old one is running."""
        if not work.auto:
            self._end(work, "")
            return
        if work.ready_line:
            work.phase, work.run, work.text = SEND, work.run + 1, "Queueing the jobs again"
            self._stop_timer(work)
            self._send(work, auto=True)
        elif work.timer is None:
            work.timer = QTimer(self)
            work.timer.setSingleShot(True)
            work.timer.timeout.connect(lambda: self._no_ready_line(work))
            work.timer.start(READY_LINE_MS)

    def _no_ready_line(self, work: _Work) -> None:
        if self._work.get(work.server_id) is work and work.phase == START:
            self._end(work, self._kept(work, "The server did not print that it is ready, so the launcher does not "
                                             "queue the jobs by itself."), notice=True)

    def _send(self, work: _Work, auto: bool) -> None:
        book = work.book
        self._run(work, Send(book, self.run_id(work.server_id), auto=auto, token=book.token,
                             profile_id=work.server_id, with_unsure=work.with_unsure), self._sent)

    def _sent(self, work: _Work, outcome: Outcome) -> None:
        if outcome.text:
            work.told.append(outcome.text)
        only_unsure = not work.with_unsure and outcome.left == work.book.unsure
        while work.books and not work.cancelled and (outcome.ok or only_unsure):
            work.book = work.books.pop(0)
            if work.book.left and not work.book.busy:
                self._send(work, auto=False)
                return
        self._end(work, " ".join(work.told), notice=not outcome.ok)

    # -- the end of the work --------------------------------------------------------
    @staticmethod
    def _stop_timer(work: _Work) -> None:
        if work.timer is not None:
            work.timer.stop()
            work.timer.deleteLater()
            work.timer = None

    def _end(self, work: _Work, text: str, notice: bool = False) -> None:
        self._stop_timer(work)
        if self._work.get(work.server_id) is work:
            del self._work[work.server_id]
        self.store.open_books()                          # forgets the ones that are done
        if text:
            self._tell(work.server_id, text, notice)
        self._refresh(work.server_id)

    def _give_up(self, work: _Work, text: str, notice: bool = False) -> None:
        """Nobody can follow the flow any more: the server has ended, or is about to."""
        if work.runner is not None:
            work.runner.drop()
            work.runner = None
        if work.phase == TAKE and not work.book.jobs:
            work.book.discard()                          # nothing was saved or taken off
        else:
            work.book.settle()
            work.book.tidy()
        self._end(work, self._kept(work, text), notice)

    def interrupt(self, server_id: str | None) -> None:
        """The server is stopped now by someone, or by an exit (None: all of them). Nothing is sent any more."""
        for work in ([w for w in self._work.values()] if server_id is None
                     else [w for w in (self._work.get(server_id),) if w is not None]):
            if work.phase == STOP:
                work.auto = False                        # what the old server still prints is still needed
                self._refresh(work.server_id)
            elif work.phase == START:
                self._end(work, self._kept(work))
            else:
                self._give_up(work, "")

    def cancel_by_user(self, server_id: str) -> None:
        work = self._work.get(server_id)
        if work is None or work.phase == BACK or work.cancelled:
            return
        if work.phase in (STOP, START):
            work.auto = False
            text = self._kept(work)
            if work.phase == START:
                self._end(work, text)
            else:
                self._tell(server_id, text)
                self._refresh(server_id)
            return
        work.cancelled = True
        work.text = "Cancelling. The jobs go back to the server" if work.phase == TAKE else "Cancelling"
        work.runner.cancel()
        self._refresh(server_id)

    # -- the manager's signals -------------------------------------------------------
    def _on_output(self, server_id: str, text: str) -> None:
        starts = self._starts.setdefault(server_id, StartWatch()).feed(text)
        work = self._work.get(server_id)
        if work is None:
            return
        if work.phase in (TAKE, STOP):
            work.book.old_server_said(text)
        if work.phase == STOP:
            if work.saw(text, STOPPED_LINE):
                work.stopped_line = True
        elif work.phase == START:
            if starts and self._window.manager.run_number(server_id) == work.run + 1:
                work.ready_line = True
                self._on_state(server_id)
        elif AGAIN in starts or (FIRST in starts and not self._window.manager.run_number(server_id)):
            # Of a server that an earlier launcher started (run 0), the lines of its own start may never have been
            # seen here, but they are not still to come.
            self._give_up(work, "The server restarted itself while its jobs were on their way.", notice=True)

    def _on_state(self, server_id: str) -> None:
        manager = self._window.manager
        inst, number = manager.instance(server_id), manager.run_number(server_id)
        active = inst is not None and inst.active
        if not active:
            self._starts.pop(server_id, None)
        work = self._work.get(server_id)
        if work is None:
            return
        if work.phase == STOP:
            if not active:
                self._old_server_ended(work, inst)
        elif work.phase == START:
            if manager.restart_pending(server_id):
                return                                   # the pause between the two
            if number == work.run + 1 and active and inst.state == State.RUNNING:
                self._maybe_send(work)
            elif not (number == work.run + 1 and active and inst.state == State.STARTING):
                self._end(work, self._kept(work, "The restarted server did not get ready."), notice=True)
        elif not active or number != work.run or inst.state != State.RUNNING:
            self._give_up(work, "The server ended while its jobs were on their way.", notice=True)

    # -- the header ------------------------------------------------------------------
    def _free(self, books: list[Book]) -> list[Book]:
        used = [b for w in self._work.values() for b in (w.book, *w.books)]
        return [b for b in books if b not in used]

    def _own_books(self) -> list[Book]:
        current = self._window._current
        return self._free(self.store.open_books(current.id)) if current is not None else []

    def _orphan_books(self) -> list[Book]:
        """Of the deleted configuration whose jobs are the oldest. None while the config file could not be read:
        its configurations are not deleted, they are only not known."""
        if self._window.store.unreadable:
            return []
        gone = [b for b in self._free(self.store.open_books()) if self._window.store.find(b.profile_id) is None]
        return [b for b in gone if b.profile_id == gone[0].profile_id]

    def show(self) -> None:
        """Bring the lines up to date for the selected configuration."""
        current = self._window._current
        own, orphan = self._own_books(), self._orphan_books()
        self.own.show_text(self._line(own))
        self.orphan.show_text(f"{self._line(orphan)} of '{orphan[0].name}' (deleted configuration)" if orphan
                              else "")
        problems = [] if self._problems_hidden else self.store.problems
        self.damaged.show_text(f"{len(problems)} file{'' if len(problems) == 1 else 's'} of saved jobs cannot be "
                               "used" if problems else "")
        can = current is not None and self._can_send(current.id)
        for line in (self.own, self.orphan):
            line.again.setEnabled(can)
            line.again.setToolTip("Add them to the end of this server's queue." if can
                                  else "Start this configuration first.")
            line.discard.setToolTip("Delete the saved jobs. Asks first.")
        self.panel.setVisible(bool(own or orphan or problems))

    @staticmethod
    def _line(books: list[Book]) -> str:
        count = sum(len(b.left) for b in books)
        return f"{count} saved job{'' if count == 1 else 's'}" if count else ""

    def retheme(self) -> None:
        for line in (self.own, self.orphan, self.damaged):
            line.retheme()

    def saved_for(self, server_id: str) -> int:
        """How many jobs are kept for a configuration."""
        return sum(len(b.left) for b in self.store.open_books(server_id))

    def _hide_problems(self) -> None:
        self._problems_hidden = True
        self.show()

    def _can_send(self, server_id: str) -> bool:
        return (self._window.guard._open() and self._window._is_running(server_id)
                and not self._window._is_checking(server_id) and server_id not in self._work)

    @contextmanager
    def _question(self, server_id: str):
        """While a box is open: nothing that waits for this server's queue is carried out."""
        guard, window = self._window.guard, self._window
        window._start_questions += 1
        guard._boxes_open += 1
        try:
            with guard._question(server_id):
                yield
        finally:
            guard._boxes_open -= 1
            window._start_questions -= 1

    def _box(self, title: str, text: str, details: str, icon=QMessageBox.Icon.Question) -> QMessageBox:
        box = QMessageBox(icon, title, text, QMessageBox.StandardButton.NoButton, self._window)
        box.setTextFormat(Qt.TextFormat.PlainText)       # a configuration's name is never read as HTML
        box.setInformativeText(details)
        return box

    def queue_again(self, books: list[Book]) -> None:
        """The header's button. Everything is looked at again after a question."""
        window, current = self._window, self._window._current
        if not books or current is None or window.guard._boxes_open:
            return
        server_id = current.id
        if not self._can_send(server_id):
            window.statusBar().showMessage(f"{current.name} is not running. Start it first.", 10000)
            return
        run = window.manager.run_number(server_id)
        before = [(b, len(b.left), b.unsure) for b in books]
        total, unsure = sum(n for _b, n, _u in before), sum(u for _b, _n, u in before)
        with_unsure = False
        if books[0].profile_id != server_id or unsure:
            answer = self._ask_again(server_id, current.name, books, total, unsure)
            if not answer:
                return
            with_unsure = answer == "all"
            if (not self._can_send(server_id) or window.manager.run_number(server_id) != run
                    or [(b, len(b.left), b.unsure) for b in self._free(books) if b in self.store.books] != before):
                self._tell(server_id, "The jobs were not queued: something changed meanwhile. Try again.")
                return
        work = _Work(server_id, current.name, SEND, books[0], run, "Queueing the jobs again",
                     books=list(books[1:]), with_unsure=with_unsure)
        self._work[server_id] = work
        self._send(work, auto=False)

    def _ask_again(self, server_id: str, name: str, books: list[Book], total: int, unsure: int) -> str:
        """"certain", "all", or "" for no. For jobs that may render twice, or that go to another configuration."""
        lines = []
        if books[0].profile_id != server_id:
            lines.append(f"These jobs were saved for '{books[0].name}', which was deleted. '{name}' needs the same "
                         "models and custom nodes.")
        if unsure:
            lines.append(f"{_jobs(unsure)} may have been rendered or queued already. Queued again, "
                         f"{'it' if unsure == 1 else 'they'} may render twice. Jobs that this server still knows are "
                         "left out.")
            reasons = dict.fromkeys(reason for b in books for reason in b.reasons())
            lines.append("\n".join(f"  {reason}" for reason in reasons))
        text = (f"{_jobs(unsure)} may render twice. Queue {'it' if unsure == 1 else 'them'} again?" if unsure
                else f"Queue {_jobs(total)} on '{name}'?")
        box = self._box("Queue again", text, "\n\n".join(lines))
        certain = total - unsure
        safe = every = None
        if certain:
            safe = box.addButton(f"Queue only the {'other ' if unsure else ''}{_jobs(certain)}" if unsure
                                 else f"Queue {_jobs(certain)}", QMessageBox.ButtonRole.AcceptRole)
            theme.set_role(safe, primary=True)
        if unsure:
            every = box.addButton(f"Queue all {_jobs(total)}" if total > 1 else "Queue it anyway",
                                  QMessageBox.ButtonRole.DestructiveRole)
            theme.set_role(every, primary=False, danger=True)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(safe if safe is not None else cancel)
        box.setEscapeButton(cancel)
        with self._question(server_id):
            box.exec()
        clicked = box.clickedButton()
        box.deleteLater()
        return ("certain" if safe is not None and clicked is safe
                else "all" if every is not None and clicked is every else "")

    def discard(self, books: list[Book]) -> None:
        window, current = self._window, self._window._current
        if not books or current is None or window.guard._boxes_open:
            return
        count = sum(len(b.left) for b in books)
        box = self._box("Discard saved jobs", f"Discard {_jobs(count, 'saved')} of '{books[0].name}'?",
                        "The launcher holds the only copy of these jobs. This cannot be undone.",
                        QMessageBox.Icon.Warning)
        yes = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        theme.set_role(yes, primary=False, danger=True)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        with self._question(current.id):
            box.exec()
        clicked = box.clickedButton()
        box.deleteLater()
        if clicked is not yes:
            return
        free = [b for b in self._free(books) if not b.busy]
        for book in free:
            book.discard()
        self.store.open_books()
        if len(free) != len(books):
            self._tell(current.id, "Some saved jobs are being queued, so they were not discarded.")
        self._refresh(current.id)

    def show_details(self, books: list[Book]) -> None:
        self.dialog = ReportDialog(self.details_text(books), self._window)   # deletes itself when closed
        self.dialog.setWindowTitle("Saved jobs")
        self.dialog.open()

    def details_text(self, books: list[Book]) -> str:
        parts = []
        for book in books:
            try:
                made = datetime.fromisoformat(book.made).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                made = "an unknown time"
            unsure, left = book.unsure, len(book.left)
            lines = [f"{_jobs(left)} of '{book.name}', saved when it was restarted ({made})."]
            if left - unsure:
                lines.append(f"  {left - unsure} can be queued again.")
            if unsure:
                lines.append(f"  {unsure} may have been rendered or queued already.")
            lines += [f"  {reason}" for reason in book.reasons()]
            parts.append("\n".join(lines))
        return "\n\n".join(parts + ([] if books else self.store.problems))

    # -- telling ---------------------------------------------------------------------
    def _log(self, server_id: str, text: str) -> None:
        window = self._window
        if window.store.find(server_id) is not None or window.manager.instance(server_id) is not None:
            window._log_launcher(server_id, text)

    def _tell(self, server_id: str, text: str, notice: bool = False) -> None:
        """In the server's log and the status bar; with ``notice`` in the tray too while the window is hidden."""
        window = self._window
        self._log(server_id, text)
        message = f"{window._profile_name(server_id)}: {text}"
        window.statusBar().showMessage(message, 15000)
        if notice and window.guard._open() and (window._in_tray or window.isMinimized()):
            window._tray_notice(message)

    def _refresh(self, server_id: str) -> None:
        self._window._refresh_status_views(server_id)
        self.show()
        self._window.guard.sync_awake()
