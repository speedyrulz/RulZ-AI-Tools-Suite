""""Switch to this server": the window's side of ``switcher.py``.

``SwitchControl`` is what the switcher sees of the launcher (its ``Host``), and the one way the window starts,
ticks and ends a switch. The questions and the quick looks at a queue are RenderGuard's.

The switcher is ticked by a timer and, after a state change, from the event loop: never inside a manager signal,
because the manager handles a crash after ``state_changed``.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, QTimer

from .. import switcher as logic
from ..model import Profile
from ..switcher import Result, Server, Status, Switcher
from . import drive_check

TICK_MS = 500
CANCEL_TIP = "Cancel the switch. Nothing is started; a server already told to stop still stops."


class SwitchControl(QObject):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.switcher = Switcher(self)
        self._shown: Status | None = None    # what the rows and the header show
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self.tick)

    # -- for the window -----------------------------------------------------
    @property
    def active(self) -> bool:
        return self.switcher.active

    @property
    def target_id(self) -> str | None:
        return self.switcher.target_id

    def concerns(self, server_id: str) -> bool:
        return self.switcher.concerns(server_id)

    def status(self) -> Status | None:
        return self.switcher.status()

    def line_for(self, profile_id: str) -> str:
        """The text on the target's row and in its header ("" for none)."""
        status = self.status()
        return status.text if status is not None and status.target_id == profile_id else ""

    def refusal(self, profile: Profile) -> str:
        """Why "Switch to this server" is not offered for this configuration now ("" when it is)."""
        if not self._window.guard._open():
            return "The launcher is closing."
        status = self.status()
        if status is not None:
            return f"A switch to '{status.target_name}' is under way. Cancel it first."
        saving = self._window.rescue.moving()
        if saving:
            return f"The waiting jobs of '{saving}' are being moved. Wait until that is done."
        if not self._window.guard.may_ask():
            return "A question is open or Stop all is under way. Finish that first."
        return logic.refusal(profile, self.servers())

    def tick(self) -> None:
        self.switcher.tick()
        self._sync()

    def tick_later(self) -> None:
        if self.active:
            QTimer.singleShot(0, self, self.tick)

    def reading(self, server_id: str, busy: bool | None) -> None:
        self.switcher.reading(server_id, busy)
        self._sync()

    def cancel(self, reason: str = "") -> None:
        # Only the first part of a reason written for a waiting stop: "Stop was pressed, so nothing waits ..."
        self.switcher.cancel(reason.split(", so ")[0].rstrip(".") + "." if reason else "")
        self._sync()

    def cancel_by_user(self) -> None:
        self.cancel("You chose Cancel.")

    def switch_to(self, profile: Profile) -> None:
        """The menu command. Everything uses the settings of this moment."""
        window = self._window
        why = self.refusal(profile)
        if why:
            window.statusBar().showMessage(why, 10000)
            return
        if not logic.in_the_way(profile, self.servers()):
            window._start_profiles([profile])   # nothing to stop: an ordinary start
            return
        window._save_now()
        wanted, catalog = profile.snapshot(), window.catalog_for(profile)
        accepted: set[str] = set()
        # Read once, at the click; the checks after a question use the same answer.
        drives = window._begin_drive_check([(wanted, catalog)], drive_check.MANUAL_LIMIT).findings().get(
            wanted.id, [])

        def check():
            if window.manager.is_busy(wanted.id) or window.store.find(wanted.id) is None:
                return [], [], None
            errors, warnings = self._problems(wanted)
            errors += drive_check.refusals(wanted, drives)
            keyed = [(text, text) for text in warnings] + drive_check.questions(wanted, drives)
            return errors, keyed, True

        if window._settle_start(check, "Cannot switch", "Switch anyway?", "Switch anyway", accepted) is None:
            return
        why = self.switcher.begin(wanted, (wanted, catalog, frozenset(accepted)))
        if why:
            window.statusBar().showMessage(why, 10000)
        if self.active:
            self._timer.start()
        self._sync()

    def _problems(self, profile: Profile) -> tuple[list[str], list[str]]:
        """The checks of a start, as if the servers in the way were gone already."""
        window = self._window
        way = {s.id for s in logic.in_the_way(profile, self.servers())}
        others = [p for p in window.manager.active_profiles() if p.id not in way]
        return window._start_problems([profile], others=others)

    def _sync(self) -> None:
        """Show what has changed."""
        status = self.status()
        if not self.active:
            self._timer.stop()
        if status == self._shown:
            return
        old, self._shown = self._shown, status
        for target in {s.target_id for s in (old, status) if s is not None}:
            self._window._refresh_status_views(target)

    # -- the switcher's Host ------------------------------------------------
    def servers(self) -> list[Server]:
        window, manager = self._window, self._window.manager
        found = []
        for server_id in manager.busy_ids():
            settings, stop_timeout = manager.settings_of(server_id)
            if not settings:
                continue
            state = manager.state(server_id).name.lower()
            if state != logic.QUEUED and window._is_checking(server_id):
                state = logic.CHECKING if state != logic.STOPPING else state
            waits = window.guard.pending(server_id)
            if waits is not None and waits.kind == "restart":
                settings += (waits.payload[0],)   # where it will be once its queue is done
            found.append(Server(server_id, window._profile_name(server_id), state, settings,
                                manager.run_number(server_id), stop_timeout,
                                manager.restart_pending(server_id) or (waits is not None
                                                                       and waits.kind == "restart")))
        return found

    def exists(self, server_id: str) -> bool:
        return self._window.store.find(server_id) is not None

    def may_act(self) -> bool:
        return self._window.guard.may_ask()

    def look(self, server_ids: list[str], done: Callable[[set[str]], None]) -> None:
        def looked(busy: set[str]) -> None:
            done(busy)
            self._sync()

        self._window.guard.look(server_ids, looked)

    def rendering(self, server_id: str) -> bool:
        return self._window.guard.tracker.busy(server_id)

    def ask(self, question) -> str:
        return self._window.guard.ask_switch(question)

    def hold(self, server_id: str) -> None:
        self._window.manager.hold_for_switch(server_id, True)

    def release(self, server_id: str) -> None:
        self._window.manager.hold_for_switch(server_id, False)

    def drop_restart(self, server_id: str, reason: str) -> None:
        self._window.guard.drop_restart(server_id, reason)

    def stop(self, server_id: str) -> None:
        self._window._flush_queue_done(server_id)   # "Queue finished" must not be lost with the server
        self._window.manager.stop(server_id)

    def port_in_use(self, port: int) -> bool:
        from . import main_window   # looked up when it runs, so tests can replace it
        return main_window.probe_port(port)

    def prepare(self, payload, done: Callable[[list], None]) -> None:
        """Drives and folders are read again, in the background, right before the start."""
        wanted, catalog, _accepted = payload
        reading = self._window._begin_drive_check([(wanted, catalog)], drive_check.UNATTENDED_LIMIT)

        def ready() -> None:
            done(reading.findings().get(wanted.id, []))
            self._sync()

        reading.when_done(self, ready)

    def start(self, payload, drives: list) -> list[str]:
        """No question any more: an error or a drive refusal stops it, warnings go into its log."""
        window = self._window
        wanted, catalog, accepted = payload
        errors, warnings = window._start_problems([wanted])
        # The watcher's last look at the port may date from before the old server let go of it. The switcher has
        # just looked at the port itself.
        outside = window._external_port_text(wanted)
        errors = [text for text in errors if text != outside]
        errors += drive_check.refusals(wanted, drives)
        if errors:
            return errors
        notes = drive_check.warnings(drives) + [text for text in warnings if text not in accepted]
        memory = window._ram_warning(wanted)
        if memory:
            notes.append(memory)
        window._ensure_log(wanted.id)
        if window._catalog_key(wanted) not in window._catalog_tried:
            window._request_catalog(window.store.find(wanted.id), False)
        window._pending_checks[wanted.id] = notes   # logged when it starts
        if not window.manager.start(wanted, catalog, window.store.settings.stop_timeout):
            window._pending_checks.pop(wanted.id, None)
            return ["It could not be started. Its log says why."]
        return []

    def log(self, server_id: str, message: str) -> None:
        window = self._window
        if window.store.find(server_id) is not None or window.manager.instance(server_id) is not None:
            window._log_launcher(server_id, message)

    def ended(self, result: Result) -> None:
        window = self._window
        self._timer.stop()
        window._refresh_status_views(result.target_id)
        if result.kind == logic.STARTED or not window.guard._open():
            return
        window.statusBar().showMessage(result.message, 15000)
        if window._in_tray or window.isMinimized():
            window._tray_notice(result.message)
