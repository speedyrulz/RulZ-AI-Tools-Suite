"""Protects running renders: asks before a busy server is stopped, carries out what waits for a queue, and
keeps the PC awake while one runs.

This is the window's side of ``afterqueue.py`` (what is known and what waits) and ``awake.py``. Only the
window's own buttons and menus come through ``stop``, ``restart`` and ``stop_all``, which may ask. rcl, the
control service, an exit, the idle stop and a Windows sign-out never do; they call ``cancel_deferred``.

A question runs its own event loop, and a fresh reading takes up to a second, so whatever was true before is
looked at again after them. ``_run_of`` is the number of a server's current run: when it has changed, the server
the user was asked about is gone and nothing happens. While a server is looked at for a question or asked about,
nothing that waits for its queue is carried out (``holds``): it would take the answer away from the user.

A server that kept running while the launcher was closed is "checking" at first (STARTING). It may be rendering, so
the buttons look at its queue too, but no regular readings come yet.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QApplication

from ..afterqueue import RESTART, STOP, AfterQueue, BusyTracker, Deferred
from ..awake import SILENT_LIMIT_SECONDS, KeepAwake
from ..instance import State
from . import drive_check, stop_dialogs
from .stop_dialogs import CANCEL, LATER, NOW, RESCUE

FRESH_READ_MS = 1000
AWAKE_CHECK_MS = 60_000

_LOSES = "Stopping it now ends the running job and drops the jobs that wait."


class RenderGuard(QObject):
    def __init__(self, window, tracker: BusyTracker | None = None, after: AfterQueue | None = None,
                 awake: KeepAwake | None = None):
        super().__init__(window)
        self._window = window
        self.tracker = tracker or BusyTracker()
        self.after = after or AfterQueue()
        self.awake = awake or KeepAwake()
        self._runs: dict[str, int] = {}
        # server id -> (STOP or RESTART, reading in flight, the run it was asked about)
        self._reads: dict[str, tuple[str, object, int]] = {}
        self._all_reads: list | None = None               # the readings of a Stop all in flight
        self._switch_reads: list = []                     # the readings of a switch in flight
        self._asked_about: list[str | None] = []   # server ids of the open questions; None: every server
        self._boxes_open = 0   # a quick look at one server may end while the box about another is open
        # The limit on keeping the PC awake must also hold when no reading comes any more.
        self._awake_timer = QTimer(self)
        self._awake_timer.setInterval(AWAKE_CHECK_MS)
        self._awake_timer.timeout.connect(self.sync_awake)

    # -- what is known ------------------------------------------------------
    def _running(self, server_id: str) -> bool:
        return self._window._is_running(server_id)

    def _checking(self, server_id: str) -> bool:
        """Found again after the launcher was closed, and not known yet whether it still runs."""
        inst = self._window.manager.instance(server_id)
        return inst is not None and inst.state == State.STARTING and self._window._is_checking(server_id)

    def _live(self, server_id: str) -> bool:
        """It may be rendering."""
        return self._running(server_id) or self._checking(server_id)

    def _run_of(self, server_id: str) -> int:
        return self._runs.get(server_id, 0)

    def _open(self) -> bool:
        """The launcher is not exiting. Not ``control_available``: that also says no for a minute after a
        Windows sign-out that was cancelled, and the buttons must work then."""
        return not (self._window._quitting or self._window._closing_for_real)

    def _same_run(self, server_id: str, run: int) -> bool:
        """Still the server the question was about, and the launcher is not exiting."""
        return self._open() and self._live(server_id) and self._run_of(server_id) == run

    @contextmanager
    def _question(self, server_id: str | None):
        """While a question about a server (None: about all) is open."""
        self._asked_about.append(server_id)
        try:
            yield
        finally:
            self._asked_about.remove(server_id)

    def holds(self, server_id: str) -> bool:
        """The user is being asked about it, or is about to be, or its jobs are on their way (queue_rescue.py):
        nothing happens to it by itself."""
        return (server_id in self._asked_about or None in self._asked_about
                or server_id in self._reads or self._all_reads is not None
                or self._window.rescue.holds(server_id))

    def on_reading(self, server_id: str, busy: bool) -> None:
        if not self._running(server_id):
            return   # the idle stop took the same reading first
        self.tracker.reading(server_id, busy)
        if self.after.reading(server_id, busy):
            self._last_look(server_id)
        self.sync_awake()

    def on_no_answer(self, server_id: str) -> None:
        self.after.reading(server_id, None)
        self.sync_awake()

    def on_state(self, server_id: str, inst) -> None:
        """Called first at every state change: a server that is not running (any more) has nothing left to
        wait for."""
        if self._live(server_id):
            return
        self._runs[server_id] = self._run_of(server_id) + 1
        read = self._reads.get(server_id)
        if read is not None and (read[0] != STOP or inst is None or inst.stop_requested):
            self._drop_read(server_id)   # a Stop is kept: after a crash it also ends the automatic restart
        self.tracker.ended(server_id)
        item = self.after.pop(server_id)
        if item is not None:
            self._log_ended(server_id, item, inst)
        self.sync_awake()

    def _log_ended(self, server_id: str, item: Deferred, inst) -> None:
        # The manager's own mark that a waiting stop forbids a crash restart stays: it handles the crash
        # after this.
        stopped = inst is not None and (inst.stop_requested or inst.state == State.STOPPING)
        if item.kind == STOP:
            if not stopped:
                self._log(server_id, "The server has ended, so nothing waits for its queue any more.")
        elif stopped:
            self._log(server_id, "The restart that was waiting for the queue is dropped: the server is being "
                                 "stopped.")
        else:
            self._log(server_id, "The restart that was waiting for the queue is dropped: the server has ended. "
                                 "The new settings were not used.")

    def forget(self, server_id: str) -> None:
        """Its configuration was deleted."""
        if self._window.switch.target_id == server_id:
            self._window.switch.cancel(f"'{self._window._profile_name(server_id)}' was deleted.")
        self._drop(server_id, "")
        self.tracker.ended(server_id)
        self._runs.pop(server_id, None)

    def pending(self, server_id: str) -> Deferred | None:
        return self.after.get(server_id)

    def sync_awake(self) -> None:
        window = self._window
        enabled = window.store.settings.keep_awake and window.control_available()
        for server_id in self.awake.update(enabled, self.tracker, window.rescue.needs_pc()):
            self._log(server_id, f"No answer for {SILENT_LIMIT_SECONDS / 3600:.0f} hours. The PC is not kept "
                                 "awake for this server any more.")
        if self.awake.on != self._awake_timer.isActive():
            (self._awake_timer.start if self.awake.on else self._awake_timer.stop)()

    def _log(self, server_id: str, message: str) -> None:
        self._window._log_launcher(server_id, message)

    def _tell(self, message: str) -> None:
        self._window.statusBar().showMessage(message, 10000)

    # -- waiting for the queue ----------------------------------------------
    def cancel_deferred(self, server_id: str | None = None, reason: str = "", keeps_running: bool = False) -> None:
        """Drop what waits for the queue of one server, or of every server (None), the quick looks before a
        question, and a switch that involves it. ``reason`` is written in the log of each server that had
        something waiting. Unless it ``keeps_running``, the server is stopped now, or the launcher closes: that
        ends the work on its saved jobs too."""
        switch = self._window.switch
        if server_id is None or switch.concerns(server_id):
            switch.cancel(reason)
        if server_id is None:
            for reading in self._all_reads or ():
                reading.cancel()
            self._all_reads = None
        if not keeps_running:
            self._window.rescue.interrupt(server_id)
        for one in (list(set(self._reads) | set(self.after.ids())) if server_id is None else [server_id]):
            self._drop(one, reason)

    def _drop(self, server_id: str, reason: str) -> None:
        self._drop_read(server_id)
        item = self.after.pop(server_id)
        self._window.manager.set_stop_when_done(server_id, False)
        if item is not None:
            if reason:
                self._log(server_id, reason)
            self._window._refresh_status_views(server_id)

    def drop_restart(self, server_id: str, reason: str) -> None:
        """For a switch: drop a restart that waits for this server's queue, without ending the switch."""
        item = self.after.get(server_id)
        if item is not None and item.kind == RESTART:
            self._drop(server_id, reason)

    def cancel_by_user(self, server_id: str) -> None:
        item = self.after.get(server_id)
        if item is not None:
            what = "restart" if item.kind == RESTART else "stop"
            self.cancel_deferred(server_id, f"The {what} that was waiting for the queue was cancelled. The "
                                            "server keeps running.", keeps_running=True)

    def _arm(self, server_id: str, kind: str, payload=None) -> None:
        again = self.after.get(server_id)
        item = self.after.arm(server_id, kind, payload)
        self._window.manager.set_stop_when_done(server_id, kind == STOP)
        if again is None or again.kind != kind or kind == RESTART:
            self._log(server_id, f"{item.text()}."
                      + (" The queue is read once the check has shown that it still runs."
                         if self._checking(server_id) else ""))
        self._tell(f"{self._window._profile_name(server_id)}: {item.text()[0].lower()}{item.text()[1:]}.")
        self._window._refresh_status_views(server_id)

    def stop_when_done(self, server_id: str) -> None:
        """The command of its own: no question, only for a running server."""
        if self._window.rescue.refuses(server_id):
            return
        if self._open() and self._running(server_id):
            self._arm(server_id, STOP)

    def _last_look(self, server_id: str) -> None:
        """The queue counts as done: one more fresh reading, and only when that is idle too it happens."""
        window = self._window
        item = self.after.get(server_id)
        if item is None or item.checking or not self._may_fire(server_id, item) or not self._running(server_id):
            return
        # Read before the last look, not after it: in the tray this can take a few seconds.
        gpus = window._unattended_gpus([item.payload[0]]) if item.kind == RESTART else None
        item.checking = True
        if item.kind != RESTART:
            self._look_again(server_id, item, gpus, [])
            return
        # A restart's drives and folders are read first, in the background: the queue is looked at after it,
        # right before the server is stopped.
        wanted, catalog, _accepted = item.payload
        reading = window._begin_drive_check([(wanted, catalog)], drive_check.UNATTENDED_LIMIT)

        def read() -> None:
            if self.after.get(server_id) is not item:
                return   # cancelled, replaced, the server ended, or the launcher closes
            if (not self.after.due(server_id) or not self._may_fire(server_id, item)
                    or not self._running(server_id)):
                item.checking = False
                return
            self._look_again(server_id, item, gpus, reading.findings().get(server_id, []))

        reading.when_done(self, read)

    def _look_again(self, server_id: str, item: Deferred, gpus, drives: list) -> None:
        def looked(result) -> None:
            if self.after.get(server_id) is not item:
                return   # cancelled, replaced, or the server ended
            item.checking = False
            busy = None if result is None else sum(result) > 0
            if busy is not None:
                self.tracker.reading(server_id, busy)
            if busy is not False:
                self.after.reading(server_id, busy)   # a job arrived, or no answer: the wait starts again
                self.sync_awake()
                return
            if (not self.after.due(server_id) or not self._may_fire(server_id, item)
                    or not self._running(server_id)):
                return   # a regular reading said something else, or a question is open: the next ones decide
            self._fire(server_id, item, gpus, drives)

        self._read(server_id, looked)

    def _may_fire(self, server_id: str, item: Deferred) -> bool:
        """Never while the launcher closes or the user is asked about this server; the next idle reading tries
        again. A restart also waits while any question about a start or an exit is open: the answer would be
        about servers that have changed."""
        return (self._window.control_available() and not self.holds(server_id)
                and not (item.kind == RESTART and self._window._start_questions))

    def _fire(self, server_id: str, item: Deferred, gpus, drives: list) -> None:
        window = self._window
        self.after.pop(server_id)
        window.manager.set_stop_when_done(server_id, False)
        window._flush_queue_done(server_id)   # "Queue finished" must not be lost with the server
        if item.kind == STOP:
            self._log(server_id, "The queue is done: stopping the server.")
            window.manager.stop(server_id)
            return
        wanted, catalog, accepted = item.payload
        errors, warnings, (resolved, reasons) = window._restart_check(wanted, catalog, gpus, look_at_port=True)
        # Of the drive check only a refusal stops it; its warnings go into the log.
        problems = errors + [text for key, text in warnings if key not in accepted]
        problems += [f.text for f in drives if f.refusal]
        if problems:
            name = window._profile_name(server_id)
            why = " ".join(problems)
            self._log(server_id, f"The queue is done, but the server was not restarted: {why} It keeps running "
                                 "with the settings it was started with.")
            message = f"{name} was not restarted and keeps running: {why}"
            self._tell(message)
            window._tray_notice(message)
            window._refresh_status_views(server_id)
            return
        self._log(server_id, f"The queue is done: restarting with the settings from {item.asked_text()}.")
        window._pending_checks[server_id] = drive_check.warnings(drives)
        window._restart_now(resolved[0], catalog, reasons)

    # -- quick looks --------------------------------------------------------
    def _read(self, server_id: str, done: Callable):
        inst = self._window.manager.instance(server_id)
        return self._window.status_poller.read_queue(inst.url, done, FRESH_READ_MS)

    def _drop_read(self, server_id: str) -> None:
        old = self._reads.pop(server_id, None)
        if old is not None:
            old[1].cancel()

    def _doubt(self, server_id: str, result) -> bool:
        """After a quick look: may this server be rendering? No answer from one that was rendering earlier in
        this run counts as yes (it may be loading the model of a new job)."""
        if result is not None and self._checking(server_id):
            self.tracker.reading(server_id, sum(result) > 0)   # no regular readings yet: this is the latest
            self.sync_awake()
        if self.tracker.busy(server_id) or self._window.rescue.sending(server_id):
            return True
        if result is None:
            return self.tracker.seen_busy(server_id)
        if sum(result) > 0:
            self.tracker.reading(server_id, True)
            self.sync_awake()
            return True
        return False

    def _known_busy(self, server_id: str) -> bool:
        """Known without a look. A server being checked is always looked at: no readings keep it up to date."""
        return ((self.tracker.busy(server_id) or self._window.rescue.sending(server_id))
                and not self._checking(server_id))

    def _when_known(self, server_id: str, kind: str, go: Callable[[bool, bool], None]) -> None:
        """Call ``go(may be rendering, no answer now)``: at once for a server known to be busy, else after
        one quick look. A second click while that is out does nothing; the other button replaces it."""
        if self._known_busy(server_id):
            self._drop_read(server_id)
            go(True, self._window._responding.get(server_id, True) is False)
            return
        run = self._run_of(server_id)
        old = self._reads.get(server_id)
        if old is not None and old[0] == kind and old[2] == run:
            return
        self._drop_read(server_id)

        def looked(result) -> None:
            self._reads.pop(server_id, None)
            if self._same_run(server_id, run):
                go(self._doubt(server_id, result), result is None)
            elif kind == STOP:
                self._stop_after_crash(server_id, NOW)

        self._reads[server_id] = (kind, self._read(server_id, looked), run)

    # -- the question -------------------------------------------------------
    def _ask(self, server_id: str | None, title: str, text: str, details: str, now_text: str,
             later: bool = True, **options) -> str:
        window = self._window
        if window._in_tray or window.isMinimized():
            window.show_and_raise()   # from the tray menu: a question nobody sees would block the window
        window._start_questions += 1
        self._boxes_open += 1
        try:
            with self._question(server_id):
                return stop_dialogs.ask_when(window, title, text, details, now_text, later, **options)
        finally:
            self._boxes_open -= 1
            window._start_questions -= 1

    def _ask_one(self, server_id: str, silent: bool, kind: str, offer=None) -> str:
        """Waiting for the queue needs readings, which a server being checked does not have yet: only now or
        not at all then."""
        name = self._window._profile_name(server_id)
        later = self._running(server_id)
        if not silent:
            status = self._window._statuses.get(server_id)
            jobs = f" ({status.running} running, {status.pending} waiting)" if status and status.busy else ""
            text = f"'{name}' is rendering{jobs}."
        elif self.tracker.busy(server_id):
            text = f"'{name}' was rendering and does not answer now. It may be loading a model."
        else:
            text = f"'{name}' does not answer now. It was rendering earlier, so it may have a new job."
        details = _LOSES
        if kind == RESTART:
            details = "Restarting it now ends the running job and drops the jobs that wait."
            if later:
                details += (" When the queue is done, it restarts with the settings as they are now, not with "
                            "later edits.")
        if not later:
            details += (" The launcher is still checking this server after its own start. Once that is done, you "
                        "can also let it finish its queue first.")
        item = self.after.get(server_id)
        if item is not None:
            details += f"\n\nWaiting already: {item.text()[0].lower()}{item.text()[1:]}."
        title, now_text = ("Restart", "Restart now") if kind == RESTART else ("Stop", "Stop now")
        options = {} if offer is None else {"offer": offer}
        return self._ask(server_id, f"{title} '{name}'?", text, details, now_text, later, **options)

    # -- the buttons --------------------------------------------------------
    def stop(self, server_id: str) -> None:
        if self._boxes_open:
            return
        if not self._open() or not self._live(server_id):
            self._stop_now(server_id)   # starting or queued: nothing renders
            return
        if self._window.rescue.may_stop(server_id):
            self._stop_now(server_id)   # its jobs are in a file, and the user has given up the running one
            return
        self._window.rescue.before_stop(server_id)

        def go(busy: bool, silent: bool) -> None:
            if busy:
                run = self._run_of(server_id)
                answer = self._ask_one(server_id, silent, STOP)
                if answer == CANCEL:
                    return
                if not self._same_run(server_id, run):
                    self._stop_after_crash(server_id, answer)
                    return
                if answer == LATER:
                    self._arm(server_id, STOP)
                    return
            self._stop_now(server_id)

        self._when_known(server_id, STOP, go)

    def _stop_after_crash(self, server_id: str, answer: str) -> None:
        """The server the user wanted to stop has ended meanwhile. When it crashed and comes back by itself,
        that is not wanted either; a server that someone has started since is left alone."""
        if not self._open() or not self._window.manager.crash_restarted(server_id):
            return
        if answer == LATER and self._running(server_id):
            self._arm(server_id, STOP)   # back already, and it may have new jobs
            return
        self._log(server_id, "The server crashed before it was stopped. Its automatic restart is stopped too.")
        self._stop_now(server_id)

    def _stop_now(self, server_id: str) -> None:
        self.cancel_deferred(server_id, "Stop was pressed, so nothing waits for the queue any more.")
        self._window.manager.stop(server_id)

    def restart(self, profile) -> None:
        """Everything uses the settings of this moment: the user may type on while the queue is looked at."""
        window = self._window
        server_id = profile.id
        if self._boxes_open or window.rescue.refuses(server_id):
            return
        wanted, catalog = profile.snapshot(), window.catalog_for(profile)
        accepted: set[str] = set()
        first_run = self._run_of(server_id)
        was_active = window.manager.is_busy(server_id)

        # Read once, at the click; the checks after a question use the same answer.
        drives = window._begin_drive_check([(wanted, catalog)], drive_check.MANUAL_LIMIT).findings().get(
            server_id, [])

        def settle():
            with self._question(server_id):
                return window._settle_restart(wanted, catalog, accepted, drives)

        def gone() -> None:
            """It ended or was stopped (by rcl, for example) while the user was asked: not started again."""
            if self._open():
                self._tell(f"{window._profile_name(server_id)} was not restarted: it ended or was stopped "
                           "meanwhile.")

        def restart_now(settled) -> None:
            self.cancel_deferred(server_id, "Restart was pressed, so nothing waits for the queue any more.")
            window._restart_now(settled[0][0], catalog, settled[1])

        def go(busy: bool, silent: bool) -> None:
            confirmed, saving = False, None
            while True:
                if busy and not confirmed:
                    run = self._run_of(server_id)
                    offer = window.rescue.offer(server_id)
                    answer = self._ask_one(server_id, silent, RESTART, offer)
                    if offer is not None:
                        offer.close()
                    if answer == CANCEL:
                        return
                    if not self._same_run(server_id, run):
                        gone()
                        return
                    if answer == LATER:
                        self._arm(server_id, RESTART, (wanted, catalog, frozenset(accepted)))
                        return
                    confirmed = True
                    saving = offer if answer == RESCUE else None
                # Again: something may have started since the first check. Asks only about what is new.
                run = self._run_of(server_id)
                settled = settle()
                if settled is None:
                    return
                if not self._same_run(server_id, run):
                    gone()
                    return
                busy = self.tracker.busy(server_id)   # a job may have come during that question
                silent = False
                if saving is not None:
                    self.cancel_deferred(server_id, "Restart was pressed, so nothing waits for the queue any more.")
                    window.rescue.begin(wanted, catalog, frozenset(accepted), saving)
                    return
                if confirmed or not busy:
                    restart_now(settled)
                    return

        settled = settle()
        if settled is None:
            return
        if was_active and self._run_of(server_id) != first_run:
            gone()
            return
        if self._live(server_id):
            self._when_known(server_id, RESTART, go)
        else:
            restart_now(settled)

    # -- for a switch to another server (ui/switch.py) ------------------------
    def may_ask(self) -> bool:
        """The launcher is not closing, and no question or Stop all is under way."""
        return (self._open() and not self._boxes_open and not self._window._start_questions
                and self._all_reads is None)

    def look(self, server_ids: list[str], done: Callable[[set[str]], None]) -> None:
        """Which of these servers may be rendering: at once for those known to be busy, after one quick look
        for the others, then ``done(ids)``."""
        for reading in self._switch_reads:
            reading.cancel()
        self._switch_reads = []
        busy = {i for i in server_ids if self._known_busy(i)}
        rest = [i for i in server_ids if i not in busy and self._live(i)]
        if not rest:
            done(busy)
            return
        results: dict[str, object] = {}

        def looked(server_id: str, result) -> None:
            results[server_id] = result
            if len(results) == len(rest) and self._open():
                self._switch_reads = []
                done({i for i in busy if self._live(i)}
                     | {i for i in rest if self._live(i) and self._doubt(i, results[i])})

        for server_id in rest:
            self._switch_reads.append(self._read(server_id, lambda r, i=server_id: looked(i, r)))

    def ask_switch(self, question) -> str:
        """The question before a switch (switcher.Question): now, when the queue is done, or not at all."""
        window = self._window
        entries, silent = [], False
        for server in question.rendering:
            status = window._statuses.get(server.id)
            if window._responding.get(server.id, True) is False:
                how, silent = "does not answer now", True
            elif status and status.busy:
                how = f"{status.running} running, {status.pending} waiting"
            else:
                how = "still being checked" if self._checking(server.id) else "rendering"
            entries.append((server.name, how))
        if len(entries) == 1:
            name, how = entries[0]
            text = (f"'{name}' is rendering ({how})." if "running" in how or how == "rendering"
                    else f"'{name}' {how}." if how == "does not answer now"
                    else f"'{name}' is {how}.")
        else:
            text = f"{len(entries)} servers in the way are rendering."
        details = stop_dialogs.switch_details(
            question.target_name, [f"'{name}' ({how})" for name, how in entries],
            [s.name for s in question.idle], [s.name for s in question.waiting], silent)
        return self._ask(None, f"Switch to '{question.target_name}'?", text, details, "Switch now")

    # -- Stop all -----------------------------------------------------------
    def _live_ids(self) -> list[str]:
        return [i for i in self._window.manager.active_ids() if self._live(i)]

    def _look_at_all(self, server_ids: list[str], done: Callable[[dict], None]) -> None:
        """Quick looks at several servers together (one limit for all of them), then ``done(results)``."""
        if not server_ids:
            if self._open():
                done({})
            return
        results: dict[str, object] = {}

        def looked(server_id: str, result) -> None:
            results[server_id] = result
            if len(results) == len(server_ids):
                self._all_reads = None
                if self._open():
                    done(results)

        reads: list = []
        self._all_reads = reads
        for server_id in server_ids:
            reads.append(self._read(server_id, lambda r, i=server_id: looked(i, r)))

    def stop_all(self) -> None:
        if not self._open():
            self._stop_all_now()   # the launcher is exiting: no question, everything stops at once
            return
        if self._boxes_open:
            box = QApplication.activeModalWidget()   # the tray menu works while a question is open: show it
            if box is not None:
                box.raise_()
                box.activateWindow()
            return
        if self._all_reads is not None:
            return
        # One whose jobs are being saved is stopped without a question once they are in the file (``may_stop``).
        self._window.rescue.before_stop()
        live = [i for i in self._live_ids() if not self._window.rescue.may_stop(i)]
        known = {i: self._run_of(i) for i in live if self._known_busy(i)}
        self._look_at_all([i for i in live if i not in known], lambda results: self._stop_all_known(results, known))

    def _stop_all_known(self, results: dict, known: dict[str, int]) -> None:
        """``known``: the servers that were rendering at the click, with their run. They count as rendering even
        if a regular reading said idle while the others were looked at: that is one reading, not a done queue."""
        window, manager = self._window, self._window.manager
        busy = [i for i in self._live_ids()
                if not window.rescue.may_stop(i)
                and (known.get(i) == self._run_of(i)
                     or (self._doubt(i, results[i]) if i in results
                         else self.tracker.busy(i) or window.rescue.sending(i)))]
        if not busy:
            self._stop_all_now()
            return
        entries, silent = [], []
        for server_id in busy:
            no_answer = (window._responding.get(server_id, True) is False
                         or (server_id in results and results[server_id] is None))
            status = window._statuses.get(server_id)
            if no_answer:
                silent.append(server_id)
                how = "does not answer now"
            else:
                how = (f"{status.running} running, {status.pending} waiting" if status and status.busy
                       else "rendering")
            entries.append(f"'{window._profile_name(server_id)}' ({how})")
        active = manager.active_ids()
        stopping = [window._profile_name(i) for i in active if i not in busy
                    and manager.instance(i).state != State.STOPPING]
        waiting = [p.name for p in manager.active_profiles() if p.id not in active or manager.restart_pending(p.id)]
        many = len(busy) > 1
        answer = self._ask(None, "Stop all?", f"{len(busy)} server{'s are' if many else ' is'} rendering.",
                           stop_dialogs.stop_all_details(entries, stopping, waiting, silent), "Stop all now")
        if answer == CANCEL or not self._open():
            return
        if answer == NOW:
            self._stop_all_now()
        else:
            self._stop_all_later(set(busy))

    def _stop_all_now(self) -> None:
        self.cancel_deferred(None, "Stop all was pressed, so nothing waits for the queue any more.")
        self._window.manager.stop_all()

    def _stop_all_later(self, asked: set[str]) -> None:
        """Everything has gone on while the box was open: the groups are made again. A server that was
        rendering then or is now waits for its queue; one that is not is looked at once more before it is
        stopped. Whatever has not started never does, from this moment. One that is still being checked can wait
        too: its readings begin when the check says that it runs, and until then nothing can stop it."""
        manager = self._window.manager
        self._window.switch.cancel("Stop all was pressed.")
        for server_id in self._window.rescue.ids():
            if self._window.rescue.may_stop(server_id):
                self.cancel_deferred(server_id, "Stop all was pressed, so nothing waits for the queue any more.")
                manager.stop(server_id)
        running = set(self._live_ids())
        for server_id in running:
            if server_id in asked or self.tracker.busy(server_id):
                self._arm(server_id, STOP)
        unsure = [i for i in running if i not in asked and not self.tracker.busy(i)]
        runs = {i: self._run_of(i) for i in unsure}
        manager.stop_all_except(running)

        def looked(results: dict) -> None:
            for server_id in unsure:
                if self._same_run(server_id, runs[server_id]) and self._doubt(server_id, results[server_id]):
                    self._arm(server_id, STOP)
                else:
                    # Also one that crashed meanwhile and would be started again.
                    self.cancel_deferred(server_id, "Stop all was pressed, so nothing waits for the queue any "
                                                    "more.")
                    manager.stop(server_id)

        self._look_at_all(unsure, looked)

    # -- closing ------------------------------------------------------------
    def closing_details(self) -> str:
        """What closing the launcher would cost, for its question ("" for nothing)."""
        window = self._window
        kept_ids = set(window.manager.detached_ids())
        busy = [i for i in self._live_ids() if self.tracker.busy(i)]
        name = window._profile_name
        details = stop_dialogs.closing_details(
            [name(i) for i in busy if i not in kept_ids], [name(i) for i in busy if i in kept_ids],
            [(name(i), self.after.get(i).kind) for i in self.after.ids() if i in kept_ids])
        return "\n\n".join(text for text in (details, window.rescue.closing_text()) if text)

    def release(self) -> None:
        """The launcher exits: nothing waits any more and the PC may sleep."""
        self.cancel_deferred(None, "The launcher is closing, so nothing waits for the queue any more.")
        self.awake.release()
        self._awake_timer.stop()
