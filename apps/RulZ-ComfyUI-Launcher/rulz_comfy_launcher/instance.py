"""Running ComfyUI instances.

Each instance is one ``wsl.exe`` process on Windows with ComfyUI attached to it
inside WSL. The two live and die together: when ComfyUI exits, ``wsl.exe``
exits, and when ``wsl.exe`` is ended, WSL hangs up the session and ComfyUI ends.

Stopping is done the gentle way first: Ctrl+C (SIGINT) to ComfyUI's process
group, the same as pressing Ctrl+C in a terminal. Only if that does not work in
time are SIGTERM, SIGKILL and finally ending ``wsl.exe`` used.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Callable

from PySide6.QtCore import QObject, QProcess, QTimer, Signal
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket

from . import wsl
from .command import (EXIT_NO_FOLDER, EXIT_NO_PIDFILE, EXIT_NO_PYTHON, LOG_PREFIX, PID_PATTERN,
                      READY_PATTERN, USAGE_EXIT, build_launch_script, build_signal_script, instance_url, launch_signature,
                      unknown_arguments, unknown_arguments_hint)
from .model import Profile
from .options import Catalog
from .textstream import LineSplitter, TextStream


class State(str, Enum):
    STOPPED = "Stopped"
    QUEUED = "Queued"
    STARTING = "Starting"
    RUNNING = "Running"
    STOPPING = "Stopping"
    FAILED = "Failed"


ACTIVE_STATES = (State.STARTING, State.RUNNING, State.STOPPING)

_TERM_GRACE_MS = 5000
_KILL_GRACE_MS = 2000
_CRASH_RESTART_DELAY_MS = 2000   # least wait before an automatic restart (a crash loop is not instant)


def _now() -> float:
    """Seconds on a clock that never goes back (a function, so tests can move it)."""
    return time.monotonic()


def is_crash(exit_code: int | None, detached: bool = False) -> bool:
    """Whether a Failed instance with this exit code died by itself.

    The launcher's own start-check codes (no folder, port busy, no GPU, ...) and -1 (wsl.exe
    could not be started, or the process was killed) would only fail the same way again.
    ``detached``: a server that keeps running when the launcher closes, whose run script has one more
    start check (EXIT_NO_PIDFILE).
    """
    if exit_code is None or exit_code == -1:
        return False
    if detached and exit_code == EXIT_NO_PIDFILE:
        return False
    return not (EXIT_NO_FOLDER <= exit_code <= EXIT_NO_PYTHON)


def delete_when_idle(obj: QObject) -> None:
    """``deleteLater`` once no process ``obj`` owns still runs: deleting the parent would delete a running
    QProcess with it (that blocks and warns). That covers every QProcess below it: short wsl.exe calls
    (also one killed after its timeout that has not ended yet), a log reader being stopped, and the
    server's own wsl.exe. One that never ends keeps ``obj`` alive. (Not checked from ``destroyed``: a child
    being destroyed must not be looked at.)"""
    state = {"deleting": False, "watched": set()}

    def check(*_args):
        if state["deleting"]:
            return
        try:
            # A short call not answered yet may not even have started its process.
            calls = [c for c in obj.findChildren(wsl.Command) if not c.done or c.process_running]
            running = [p for p in obj.findChildren(QProcess)
                       if p.state() != QProcess.ProcessState.NotRunning]
        except RuntimeError:   # already deleted
            return
        if not calls and not running:
            state["deleting"] = True
            obj.deleteLater()
            return
        for cmd in calls:
            if id(cmd) not in state["watched"]:
                state["watched"].add(id(cmd))
                cmd.ended.connect(check)
        for proc in running:
            if id(proc) not in state["watched"]:
                state["watched"].add(id(proc))
                proc.finished.connect(check)
                proc.errorOccurred.connect(check)

    check()


class Instance(QObject):
    state_changed = Signal(str)   # profile id
    output = Signal(str, str)     # profile id, text
    ready = Signal(str)           # profile id

    def __init__(self, profile_id: str, job=None, parent: QObject | None = None):
        super().__init__(parent)
        self.profile_id = profile_id
        self.state = State.STOPPED
        self.profile: Profile | None = None   # the settings this instance was started with
        self.catalog: Catalog | None = None   # the option list it was started with
        self.signature = ""
        self.url = ""
        self.linux_pid = 0
        self._linux_start = ""   # kernel start time of that process; identifies it for good
        self.exit_code: int | None = None
        self._job = job
        self._proc: QProcess | None = None
        self._script = ""
        self._stream = TextStream()
        self._lines = LineSplitter()
        self._stop_requested = False
        self._stop_stage = 0
        self._stop_timeout_ms = 10000
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._advance_stop)

    # -- public -------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def stop_requested(self) -> bool:
        """Whether the current (or last) run was told to stop, as opposed to ending by itself."""
        return self._stop_requested

    @property
    def ended_gently(self) -> bool:
        """Ctrl+C was enough to stop the run that has ended, so wsl.exe was not cut off while it passed on the
        output (ui/queue_rescue.py)."""
        return self._stop_requested and self._stop_stage == 0 and self.exit_code not in (None, -1)

    @property
    def stop_timeout(self) -> int:
        """The stop timeout in seconds this instance was started with."""
        return max(1, self._stop_timeout_ms // 1000)

    def start(self, profile: Profile, catalog: Catalog, stop_timeout: int = 10) -> bool:
        if self.active:
            return False
        self.profile = profile.snapshot()
        self.catalog = catalog
        self.signature = launch_signature(self.profile, catalog)
        self.url = instance_url(self.profile)
        self._script = build_launch_script(self.profile, catalog)
        self._stop_timeout_ms = max(1, int(stop_timeout)) * 1000
        self._stop_requested = False
        self._stop_stage = 0
        self.linux_pid = 0
        self._linux_start = ""
        self.exit_code = None
        self._stream = TextStream()
        self._lines = LineSplitter()

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.setProcessEnvironment(wsl.process_environment())
        proc.started.connect(self._on_started)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._proc = proc
        self._set_state(State.STARTING)
        # After the state change, so a log file opened for this run (on Starting) gets this line too.
        where = self.profile.distro or "the default WSL distro"
        self._say(f"Starting '{self.profile.name}' in {where} ...")
        proc.start(wsl.WSL_EXE, wsl.bash_stdin_args(self.profile.distro, self.profile.user))
        return True

    def stop(self) -> None:
        """Ask ComfyUI to stop. Escalates by itself if it does not."""
        if self.state not in (State.STARTING, State.RUNNING) or self._proc is None:
            return
        self._stop_requested = True
        self._stop_stage = 0
        self._set_state(State.STOPPING)
        if self.linux_pid:
            self._say("Stopping (Ctrl+C) ...")
            self._signal("INT")
            self._stop_timer.start(self._stop_timeout_ms)
        else:
            # ComfyUI has not started yet; ending wsl.exe ends the script.
            self._stop_stage = 3
            self._end_windows_process()
            self._stop_timer.start(_KILL_GRACE_MS)

    def force_stop(self) -> None:
        """Skip the waiting: end the process tree now."""
        if self._proc is None:
            return
        self._stop_requested = True
        if self.state in (State.STARTING, State.RUNNING):
            self._set_state(State.STOPPING)
        if self.linux_pid:
            self._signal("KILL")
        self._stop_stage = 3
        self._end_windows_process()
        self._stop_timer.start(_KILL_GRACE_MS)

    def mark_ready(self) -> None:
        """Called when the server answers on its port (or printed its ready line)."""
        if self.state == State.STARTING and self.linux_pid:
            self._set_state(State.RUNNING)
            self.ready.emit(self.profile_id)

    # -- process events -----------------------------------------------------
    def _on_started(self):
        proc = self._proc
        if proc is None:
            return
        if self._stop_requested:
            # Stop was pressed before the process was up: do not start ComfyUI at all.
            proc.closeWriteChannel()
            proc.kill()
            return
        if self._job is None or not self._job.assign(proc.processId()):
            self._say("Note: this instance could not be tied to the launcher. If the launcher "
                      "crashes, stop the instance by hand.")
        proc.write(self._script.encode("utf-8"))
        proc.closeWriteChannel()

    def _on_output(self):
        if self._proc is None:
            return
        text = self._stream.decode(self._proc.readAllStandardOutput().data()).replace("\x00", "")
        if not text:
            return
        for line in self._lines.feed(text):
            if not self.linux_pid:
                match = PID_PATTERN.match(line)
                if match:
                    self.linux_pid = int(match.group(1))
                    self._linux_start = match.group(2) or ""
                    continue
            if self.state == State.STARTING and READY_PATTERN.search(line):
                self.mark_ready()
        self.output.emit(self.profile_id, text)

    def _on_error(self, error):
        if error == QProcess.ProcessError.FailedToStart and self._proc is not None:
            self._say("ERROR: wsl.exe could not be started. Is WSL installed?")
            self._cleanup()
            self.exit_code = -1
            self._set_state(State.FAILED)

    def _on_finished(self, code, status):
        if self._proc is None:
            return
        self._on_output()
        crashed = status != QProcess.ExitStatus.NormalExit
        self.exit_code = -1 if crashed else code
        requested = self._stop_requested
        self._cleanup()
        if requested:
            self._say("Stopped.")
            self._set_state(State.STOPPED)
        elif code == 0 and not crashed:
            self._say("ComfyUI exited.")
            self._set_state(State.STOPPED)
        else:
            self._say(f"ComfyUI ended unexpectedly (exit code {self.exit_code}).")
            self._set_state(State.FAILED)

    # -- internals ----------------------------------------------------------
    def _cleanup(self):
        self._stop_timer.stop()
        proc, self._proc = self._proc, None
        self.linux_pid = 0
        self._linux_start = ""
        if proc is not None:
            proc.deleteLater()

    def _set_state(self, state: State):
        if state != self.state:
            self.state = state
            self.state_changed.emit(self.profile_id)

    def _say(self, message: str):
        self.output.emit(self.profile_id, f"\n{LOG_PREFIX}{message}\n")

    def _signal(self, name: str):
        """Send a signal to ComfyUI's process group inside WSL.

        The signal is sent by a second, short wsl.exe call, so it arrives a
        moment later. To be sure it can never reach a different program, the
        script checks the process's start time first: if the instance has ended
        meanwhile and its number was given to another process, nothing is sent.
        Without a known start time no signal is sent at all, and stopping falls
        back to ending wsl.exe.
        """
        if self._proc is None or not self.linux_pid or not self._linux_start or self.profile is None:
            return
        script = build_signal_script(self.linux_pid, self._linux_start, name)
        wsl.run_bash(script, self.profile.distro, self.profile.user, timeout_ms=8000, parent=self)

    def _advance_stop(self):
        if self._proc is None:
            return
        self._stop_stage += 1
        if self._stop_stage == 1:
            self._say("Still running; sending SIGTERM ...")
            self._signal("TERM")
            self._stop_timer.start(_TERM_GRACE_MS)
        elif self._stop_stage == 2:
            self._say("Still running; sending SIGKILL ...")
            self._signal("KILL")
            self._stop_timer.start(_KILL_GRACE_MS)
        else:
            self._end_windows_process()

    def _end_windows_process(self):
        """End our wsl.exe. WSL then hangs up the Linux session attached to it.

        QProcess ends the process through the handle it holds, so this can never
        hit another program (a "taskkill" by process number could, if Windows
        gave the number to a new process in between).
        """
        proc = self._proc
        if proc is not None:
            proc.kill()


class InstanceManager(QObject):
    state_changed = Signal(str)
    output = Signal(str, str)
    ready = Signal(str)
    crashed = Signal(str, int)             # profile id, exit code (restart on or off)
    restart_scheduled = Signal(str, int, int)   # profile id, try number, max tries
    restart_refused = Signal(str, str)     # profile id, reason
    restart_gave_up = Signal(str, int)     # profile id, tries used
    # A crash restart ended without another try and neither of the two above says so: its run ended before it
    # was ready and not as a crash, or a crash that would only happen again. Profile id.
    restart_abandoned = Signal(str)
    # A queued start nobody is watching (a batch from rcl, the control service or sign-in) that the
    # unattended check refused right before it would have started: profile id, reasons.
    queued_start_refused = Signal(str, str)
    unknown_option = Signal(str)           # profile id: it ended on an option ComfyUI does not know
    # Servers that keep running when the launcher closes (detached.py):
    reattach_gone = Signal(list)           # names found not running any more when the launcher started
    detached_gone = Signal(str)            # profile id: it ended while watched, how is not known

    def __init__(self, job=None, parent: QObject | None = None):
        super().__init__(parent)
        self._job = job
        self._instances: dict[str, Instance] = {}
        self._queue: list[tuple[Profile, Catalog, int]] = []
        # Per server, for this run: its output as whole lines, and the options ComfyUI said it does not know.
        self._arg_lines: dict[str, LineSplitter] = {}
        self._unknown_args: dict[str, list[str]] = {}
        self._restart: dict[str, tuple[Profile, Catalog, int]] = {}
        # Automatic crash restarts: ids whose entry in the queue is one, and when each
        # profile's automatic restarts were scheduled (for the retry cap).
        self._auto_ids: set[str] = set()
        self._restarting: set[str] = set()      # the run of a crash restart that is not ready yet
        self._auto_times: dict[str, list[float]] = {}
        # Servers that stop when their queue is done (the window decides when): a crash meanwhile does not
        # start them again. Kept here because state_changed, on which the window drops its waiting stop, comes
        # before the crash is handled. Forgotten when the run ends.
        self._stop_when_done: set[str] = set()
        # The same mark for a server that a switch to another server is about to stop (ui/switch.py).
        self._held_for_switch: set[str] = set()
        self._runs: dict[str, int] = {}     # profile id -> how many processes were started for it
        # Queued starts nobody is watching: each is checked again right before it really starts.
        self._unattended_ids: set[str] = set()
        self._unattended_check: Callable[[Profile], str | None] | None = None
        # What the check needs that takes a while is read first, in the background; the head of the queue
        # waits for it (``_preparing``) and can be stopped meanwhile like any queued start.
        self._unattended_prepare: Callable[[Profile, Catalog, Callable[[], None]], None] | None = None
        self._preparing: tuple | None = None
        self._stagger_ms = 0
        self._queue_timer = QTimer(self)
        self._queue_timer.setSingleShot(True)
        self._queue_timer.timeout.connect(self._start_next)
        self._records = None        # detachedrun.DetachedRecords; None: no record file (tests)
        self._log_lines = 5000      # old log lines shown when a detached server is re-attached
        self._reattach_checker = None

    # -- queries ------------------------------------------------------------
    def instance(self, profile_id: str) -> Instance | None:
        return self._instances.get(profile_id)

    def state(self, profile_id: str) -> State:
        if any(p.id == profile_id for p, _c, _t in self._queue) or profile_id in self._restart:
            inst = self._instances.get(profile_id)
            if inst is None or not inst.active:
                return State.QUEUED
        inst = self._instances.get(profile_id)
        return inst.state if inst else State.STOPPED

    def restart_pending(self, profile_id: str) -> bool:
        """True while a restart waits for the old process to end (it starts again by itself)."""
        return profile_id in self._restart

    def is_busy(self, profile_id: str) -> bool:
        return self.state(profile_id) not in (State.STOPPED, State.FAILED)

    def active_profiles(self) -> list[Profile]:
        """The settings of everything that is running, starting, stopping or queued."""
        profiles = [i.profile for i in self._instances.values() if i.active and i.profile]
        profiles += [p for p, _c, _t in self._queue]
        # A restart that waits for the old process to end counts with its new settings.
        waiting = {p.id: p for p, _c, _t in self._restart.values()}
        profiles = [waiting.pop(p.id, p) for p in profiles]
        return profiles + list(waiting.values())

    def busy_ids(self) -> list[str]:
        """Everything that is running, starting, stopping, queued or waiting to restart."""
        ids = self.active_ids() + [p.id for p, _c, _t in self._queue] + list(self._restart)
        return list(dict.fromkeys(ids))

    def settings_of(self, profile_id: str) -> tuple[tuple[Profile, ...], int]:
        """The settings of its process and those a queued start or a waiting restart will use (each may be
        missing), and its stop timeout."""
        inst = self._instances.get(profile_id)
        found, timeout = [], 10
        if inst is not None and inst.active and inst.profile is not None:
            found.append(inst.profile)
            timeout = inst.stop_timeout
        for profile, _catalog, stop_timeout in self._queue + list(self._restart.values()):
            if profile.id == profile_id:
                found.append(profile)
                timeout = stop_timeout
        return tuple(found), timeout

    def run_number(self, profile_id: str) -> int:
        """Changes each time a process is started for this profile, and at no other time."""
        return self._runs.get(profile_id, 0)

    def active_ids(self) -> list[str]:
        return [pid for pid, inst in self._instances.items() if inst.active]

    def any_active(self, include_detached: bool = True) -> bool:
        """Anything running, starting, stopping or waiting. ``include_detached`` False leaves out servers
        that keep running when the launcher closes (an exit waits only for the others)."""
        if include_detached:
            return bool(self._queue) or bool(self._restart) or any(i.active for i in self._instances.values())
        return any(i.active for i in self._instances.values() if not getattr(i, "detached", False))

    def detached_ids(self) -> list[str]:
        """Active servers that keep running when the launcher closes."""
        return [pid for pid, inst in self._instances.items() if inst.active and getattr(inst, "detached", False)]

    # -- actions ------------------------------------------------------------
    def set_unattended_check(self, fn: Callable[[Profile], str | None] | None) -> None:
        """Set the check run before an automatic restart and before each queued unattended start (see
        ``start_many``): it returns a reason to refuse, or None."""
        self._unattended_check = fn

    def set_unattended_prepare(self, fn) -> None:
        """``fn(profile, catalog, then)`` runs before each unattended check of the queue and calls ``then()``
        (now or later) when the check can run."""
        self._unattended_prepare = fn

    def set_detached_records(self, records) -> None:
        """The record file of the servers that keep running when the launcher closes."""
        self._records = records

    def set_log_lines(self, lines: int) -> None:
        self._log_lines = int(lines)
        for inst in self._instances.values():
            if getattr(inst, "detached", False):
                inst.set_log_lines(self._log_lines)

    def reattach(self, catalog_for: Callable[[Profile], Catalog | None], stop_timeout: int = 10) -> list[str]:
        """Take over the servers an earlier launcher left running (from the record file). They are busy
        ("checking") at once; whether each still runs is found out in the background. Returns their ids."""
        if self._records is None or not self._records.servers:
            return []
        from .detached import ReattachChecker, reattach_instances

        def make(profile_id: str):
            return self._make_instance(profile_id, True)

        made = reattach_instances(self._records, make, catalog_for, stop_timeout, self.is_busy)
        if made:
            checker = ReattachChecker(made, self)
            checker.finished_group.connect(self.reattach_gone)
            self._reattach_checker = checker
            QTimer.singleShot(0, self, checker.start)
        return [inst.profile_id for inst in made]

    def release_detached(self, unless_stopping: bool = False) -> None:
        """The launcher exits: stop watching the servers that keep running (their records stay).
        ``unless_stopping``: leave out the ones the user asked to stop (an exit waits for those)."""
        for inst in self._instances.values():
            if getattr(inst, "detached", False):
                if unless_stopping and inst.active and inst.stop_requested:
                    continue
                inst.release()

    def stopping_detached(self) -> list[str]:
        """Servers that keep running when the launcher closes, but that the user asked to stop and that
        have not ended yet (an exit that leaves the others running still waits for these)."""
        return [pid for pid, inst in self._instances.items()
                if getattr(inst, "detached", False) and inst.active and inst.stop_requested]

    def set_stagger_seconds(self, seconds: float) -> None:
        """The pause between queued starts (also used by automatic restarts)."""
        self._stagger_ms = int(max(0.0, float(seconds)) * 1000)

    def start(self, profile: Profile, catalog: Catalog, stop_timeout: int = 10) -> bool:
        """A start the user asked for: it also forgets earlier automatic restarts."""
        self._forget_auto(profile.id)
        return self._start_now(profile, catalog, stop_timeout)

    def _start_now(self, profile: Profile, catalog: Catalog, stop_timeout: int = 10) -> bool:
        windows = profile.is_windows
        # "Keep running when the launcher closes" is for WSL only; a Windows server ends with the launcher.
        detached = bool(profile.keep_running) and not windows
        inst = self._instances.get(profile.id)
        if inst is not None and not inst.active and (
                bool(getattr(inst, "detached", False)) != detached
                or bool(getattr(inst, "windows", False)) != windows):
            # The option or the backend was switched since the last run: the other kind of instance.
            self._drop_instance(profile.id)
            inst = None
        if inst is None:
            inst = self._make_instance(profile.id, detached, windows)
        if not inst.active:
            self._runs[profile.id] = self.run_number(profile.id) + 1
        return inst.start(profile, catalog, stop_timeout)

    def _make_instance(self, profile_id: str, detached: bool, windows: bool = False):
        if windows:
            from .wininstance import WindowsInstance
            inst = WindowsInstance(profile_id, self._job, self)
        elif detached:
            from .detached import DetachedInstance
            inst = DetachedInstance(profile_id, self._job, self._records, self._log_lines, self)
            inst.gone.connect(self.detached_gone)
        else:
            inst = Instance(profile_id, self._job, self)
        inst.state_changed.connect(self._on_state_changed)
        inst.output.connect(self._on_instance_output)
        inst.ready.connect(self.ready)
        self._instances[profile_id] = inst
        return inst

    def forget(self, profile_id: str) -> None:
        """Let go of what is kept for a configuration that was deleted. Nothing happens while it is busy."""
        if self.is_busy(profile_id):
            return
        self._drop_instance(profile_id)
        self._auto_times.pop(profile_id, None)

    def _drop_instance(self, profile_id: str) -> None:
        """Forget an instance that is not active. Its signals are disconnected at once; the object itself
        is deleted only once the short wsl.exe calls it started have ended (deleting a running QProcess
        blocks and warns)."""
        inst = self._instances.pop(profile_id, None)
        if inst is None:
            return
        links = [(inst.state_changed, self._on_state_changed), (inst.output, self._on_instance_output),
                 (inst.ready, self.ready)]
        if getattr(inst, "detached", False):
            links.append((inst.gone, self.detached_gone))
        for signal, slot in links:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        dispose = getattr(inst, "dispose", None)
        if dispose is not None:
            dispose()
        delete_when_idle(inst)

    def start_many(self, items: list[tuple[Profile, Catalog]], stagger_seconds: float,
                   stop_timeout: int = 10, unattended: bool = False) -> None:
        """Start several profiles, with a pause between them.

        ``unattended``: nobody is watching (rcl, the control service, sign-in). Things change during the
        pauses (RAM runs low, another server takes the port), so each profile that waits in the queue runs
        the unattended check again right before it starts; a refusal is logged ("Not started: ...") and
        reported with ``queued_start_refused``. One that starts at once is not checked again: the caller
        has just checked it."""
        first_now = not self._queue_timer.isActive() and not self._queue
        for profile, catalog in items:
            if self.is_busy(profile.id):
                continue
            self._forget_auto(profile.id)
            self._queue.append((profile.snapshot(), catalog, stop_timeout))
            if unattended:
                self._unattended_ids.add(profile.id)
            self.state_changed.emit(profile.id)
        self._stagger_ms = int(max(0.0, stagger_seconds) * 1000)
        if not self._queue_timer.isActive():
            self._start_next(checked_now=first_now)

    def stop(self, profile_id: str) -> None:
        self._cancel_restart(profile_id)
        if self._unqueue(profile_id):
            return
        inst = self._instances.get(profile_id)
        if inst:
            inst.stop()

    def force_stop(self, profile_id: str) -> None:
        self._cancel_restart(profile_id)
        self._unqueue(profile_id)
        inst = self._instances.get(profile_id)
        if inst:
            inst.force_stop()

    def stop_all(self, include_detached: bool = True) -> None:
        """Stop everything. ``include_detached`` False leaves the servers that keep running when the
        launcher closes alone (a normal exit)."""
        self._clear_waiting()
        for inst in list(self._instances.values()):
            if include_detached or not getattr(inst, "detached", False):
                inst.stop()

    def stop_all_except(self, keep: set[str]) -> None:
        """Stop everything but the servers in ``keep`` (they are rendering and stop later). Nothing that has
        not started yet starts any more: the queue is emptied before the first server is stopped."""
        self._clear_waiting()
        for profile_id, inst in list(self._instances.items()):
            if profile_id not in keep:
                inst.stop()

    def set_stop_when_done(self, profile_id: str, on: bool) -> None:
        """Whether this server, running now, is going to be stopped when its queue is done: it is not started
        again if it crashes before that."""
        inst = self._instances.get(profile_id)
        if on and inst is not None and inst.active:
            self._stop_when_done.add(profile_id)
        else:
            self._stop_when_done.discard(profile_id)

    def hold_for_switch(self, profile_id: str, on: bool) -> None:
        """Whether this server, running now, is about to be stopped to switch to another one: it is not started
        again if it crashes before that."""
        inst = self._instances.get(profile_id)
        if on and inst is not None and inst.active:
            self._held_for_switch.add(profile_id)
        else:
            self._held_for_switch.discard(profile_id)

    def crash_restarted(self, profile_id: str) -> bool:
        """After a crash: it waits to be started again by itself, or its present run is such a restart. Any
        start or restart someone asked for forgets the automatic ones (``_forget_auto``), so those say no."""
        if profile_id in self._auto_ids:
            return True
        inst = self._instances.get(profile_id)
        return (bool(self._auto_times.get(profile_id)) and inst is not None
                and inst.state in (State.STARTING, State.RUNNING))

    def force_stop_all(self, include_detached: bool = True) -> None:
        self._clear_waiting()
        for inst in list(self._instances.values()):
            if include_detached or not getattr(inst, "detached", False):
                inst.force_stop()

    def restart(self, profile: Profile, catalog: Catalog, stop_timeout: int = 10) -> None:
        inst = self._instances.get(profile.id)
        if inst is None or not inst.active:
            self.start(profile, catalog, stop_timeout)
            return
        self._forget_auto(profile.id)
        self._restart[profile.id] = (profile.snapshot(), catalog, stop_timeout)
        inst.stop()

    def not_stopping(self, profile_id: str) -> bool:
        """Right after ``restart``: the old process was not told to stop after all. Its restart is taken back
        then, and True is returned."""
        inst = self._instances.get(profile_id)
        if profile_id not in self._restart or inst is None or inst.state not in (State.STARTING, State.RUNNING):
            return False
        self._cancel_restart(profile_id)
        return True

    # -- internals ----------------------------------------------------------
    def _cancel_restart(self, profile_id: str) -> None:
        if self._restart.pop(profile_id, None) is not None:
            self.state_changed.emit(profile_id)

    def _clear_waiting(self) -> None:
        """Forget everything that has not started yet: the queue and pending restarts."""
        waiting = [p.id for p, _c, _t in self._queue] + list(self._restart)
        self._queue.clear()
        self._restart.clear()
        self._auto_ids.clear()
        self._unattended_ids.clear()
        self._preparing = None
        self._queue_timer.stop()
        for profile_id in waiting:
            self.state_changed.emit(profile_id)

    def _run_restart(self, profile_id: str) -> None:
        """Second half of a restart. Does nothing if the restart was cancelled meanwhile."""
        inst = self._instances.get(profile_id)
        if profile_id not in self._restart or (inst is not None and inst.active):
            return
        profile, catalog, stop_timeout = self._restart.pop(profile_id)
        if not self.start(profile, catalog, stop_timeout):
            self.state_changed.emit(profile_id)

    def _unqueue(self, profile_id: str) -> bool:
        self._auto_ids.discard(profile_id)
        self._unattended_ids.discard(profile_id)
        before = len(self._queue)
        self._queue = [item for item in self._queue if item[0].id != profile_id]
        if len(self._queue) != before:
            if self._preparing is not None and self._preparing[0].id == profile_id:
                self._preparing = None      # its answer is not waited for any more
                if self._queue and not self._queue_timer.isActive():
                    self._queue_timer.start(self._stagger_ms)
            self.state_changed.emit(profile_id)
            return True
        return False

    def _forget_auto(self, profile_id: str) -> None:
        """The user is starting this profile: drop its automatic restart and its restart count."""
        self._auto_times.pop(profile_id, None)
        if profile_id in self._auto_ids:
            self._unqueue(profile_id)

    def _log(self, profile_id: str, message: str) -> None:
        self.output.emit(profile_id, f"\n{LOG_PREFIX}{message}\n")

    def _start_next(self, checked_now: bool = False):
        """Start the first queued profile. ``checked_now``: the caller checked it a moment ago (the first
        of an unattended batch), so the unattended check is not run twice for it."""
        if not self._queue or self._preparing is not None:
            return
        item = self._queue[0]
        profile = item[0]
        checked = profile.id in self._auto_ids or (profile.id in self._unattended_ids and not checked_now)
        if checked and self._unattended_prepare is not None:
            self._preparing = item
            self._unattended_prepare(profile, item[1], lambda: self._prepared(item))
        else:
            self._start_head(checked_now)

    def _prepared(self, item: tuple) -> None:
        """The answer for a queued start is here. One that was stopped or replaced meanwhile gets nothing."""
        if self._preparing is not item:
            return
        self._preparing = None
        if self._queue and self._queue[0] is item:
            self._start_head()

    def _start_head(self, checked_now: bool = False):
        profile, catalog, stop_timeout = self._queue.pop(0)
        unattended = profile.id in self._unattended_ids
        self._unattended_ids.discard(profile.id)
        if profile.id in self._auto_ids:
            self._auto_ids.discard(profile.id)
            self._start_automatic(profile, catalog, stop_timeout)
        elif unattended and not checked_now:
            self._start_unattended_queued(profile, catalog, stop_timeout)
        elif not self.start(profile, catalog, stop_timeout):
            self.state_changed.emit(profile.id)
        if self._queue:
            self._queue_timer.start(self._stagger_ms)

    def _run_check(self, profile: Profile) -> str | None:
        if self._unattended_check is None:
            return None
        try:
            return self._unattended_check(profile)
        except Exception as exc:   # a broken check must not stop the queue
            return f"the safety check failed ({exc})"

    def _start_unattended_queued(self, profile: Profile, catalog: Catalog, stop_timeout: int) -> None:
        """Leave the queue as an unattended start: the same check as right before a crash restart."""
        reason = self._run_check(profile)
        if reason:
            self._log(profile.id, f"Not started: {reason}")
            # Before state_changed: the window still knows then where the start came from.
            self.queued_start_refused.emit(profile.id, str(reason))
            self.state_changed.emit(profile.id)
            return
        if not self.start(profile, catalog, stop_timeout):
            self.state_changed.emit(profile.id)

    def _start_automatic(self, profile: Profile, catalog: Catalog, stop_timeout: int) -> None:
        """Leave the queue as an automatic restart: ask the unattended check first."""
        reason = self._run_check(profile)
        if reason:
            times = self._auto_times.get(profile.id)
            if times:
                times.pop()   # a refusal does not use up a try
            self._log(profile.id, f"Not restarted: {reason}")
            self.restart_refused.emit(profile.id, str(reason))
            self.state_changed.emit(profile.id)
            return
        self._restarting.add(profile.id)
        if not self._start_now(profile, catalog, stop_timeout):
            self.state_changed.emit(profile.id)
            if not self.is_busy(profile.id):
                self._abandon_restart(profile.id)

    def _abandon_restart(self, profile_id: str) -> None:
        """Say that the crash restart is over, once."""
        if profile_id in self._restarting:
            self._restarting.discard(profile_id)
            self.restart_abandoned.emit(profile_id)

    def _handle_crash(self, inst: Instance, restart: bool = True) -> None:
        """A server ended by itself with an error: report it and, if wanted, restart it."""
        profile_id = inst.profile_id
        code = int(inst.exit_code if inst.exit_code is not None else 0)
        self.crashed.emit(profile_id, code)
        started_with = inst.profile
        if started_with is None or inst.catalog is None or not started_with.restart_on_crash:
            return
        if profile_id in self._stop_when_done:
            self._log(profile_id, "Not restarted: it was going to stop when its queue is done.")
            return
        if profile_id in self._held_for_switch:
            self._log(profile_id, "Not restarted: it was going to be stopped to switch to another server.")
            return
        if not restart:
            self._log(profile_id, "Not restarted: it would fail the same way again.")
            self._restarting.discard(profile_id)
            self.restart_abandoned.emit(profile_id)
            return
        window = started_with.restart_window_minutes * 60.0
        now = _now()
        recent = [t for t in self._auto_times.get(profile_id, []) if now - t < window]
        self._auto_times[profile_id] = recent
        max_tries = started_with.restart_max_tries
        if len(recent) >= max_tries:
            self._log(profile_id, f"Gave up after {len(recent)} restarts in "
                                  f"{started_with.restart_window_minutes} minutes.")
            self.restart_gave_up.emit(profile_id, len(recent))
            return
        recent.append(now)
        try_number = len(recent)
        # Several crashes at once go through the queue, one start per stagger.
        if self._queue_timer.isActive():
            wait_ms = self._queue_timer.remainingTime() + len(self._queue) * self._stagger_ms
        else:
            wait_ms = max(self._stagger_ms, _CRASH_RESTART_DELAY_MS)
        self._log(profile_id, f"ComfyUI crashed (exit code {code}). Restarting in "
                              f"{max(1, round(wait_ms / 1000))} s (try {try_number} of {max_tries}).")
        # The restart uses the settings the server was started with, not later edits.
        self._queue.append((started_with.snapshot(), inst.catalog, inst.stop_timeout))
        self._auto_ids.add(profile_id)
        self.restart_scheduled.emit(profile_id, try_number, max_tries)
        self.state_changed.emit(profile_id)
        if not self._queue_timer.isActive():
            self._queue_timer.start(wait_ms)

    def _on_instance_output(self, profile_id: str, text: str) -> None:
        lines = self._arg_lines.setdefault(profile_id, LineSplitter())
        for line in lines.feed(text):
            names = unknown_arguments(line)
            if names:
                self._unknown_args[profile_id] = names
        self.output.emit(profile_id, text)

    def _explain_unknown_args(self, inst) -> bool:
        """A run that ended on an option ComfyUI does not know: say so in its log. True when it did."""
        names = self._unknown_args.pop(inst.profile_id, None)
        # No exit code: a server that keeps running, watched again after the launcher was closed.
        if (not names or inst.state != State.FAILED or inst.stop_requested
                or inst.exit_code not in (USAGE_EXIT, None)):
            return False
        self._log(inst.profile_id, unknown_arguments_hint(names))
        self.unknown_option.emit(inst.profile_id)
        return True

    def _on_state_changed(self, profile_id: str):
        inst = self._instances.get(profile_id)
        unknown = False
        if inst is not None and inst.state == State.STARTING:
            self._arg_lines.pop(profile_id, None)
            self._unknown_args.pop(profile_id, None)
        elif inst is not None and not inst.active:
            # Before state_changed: the window closes the run's log file on it.
            unknown = self._explain_unknown_args(inst)
        if inst is not None and not inst.active and profile_id in self._restart:
            # The old process has ended. Start again from the event loop, a moment
            # later. The request stays registered until then, so Stop can cancel it.
            QTimer.singleShot(300, self, lambda: self._run_restart(profile_id))
        self.state_changed.emit(profile_id)
        if inst is not None and profile_id in self._restarting:
            if inst.state == State.RUNNING or inst.stop_requested:
                self._restarting.discard(profile_id)    # it is back, or stopped on purpose
            elif not inst.active:
                if inst.state == State.FAILED and is_crash(inst.exit_code, bool(getattr(inst, "detached", False))):
                    self._restarting.discard(profile_id)   # handled below: again, or given up
                else:
                    self._abandon_restart(profile_id)
        if (inst is not None and inst.state == State.FAILED and not inst.stop_requested
                and profile_id not in self._restart
                and is_crash(inst.exit_code, bool(getattr(inst, "detached", False)))):
            self._handle_crash(inst, restart=not unknown)
        if inst is None or not inst.active:
            self._stop_when_done.discard(profile_id)   # that run has ended
            self._held_for_switch.discard(profile_id)


class PortWatcher(QObject):
    """Checks now and then which of the watched local ports accept connections.

    Used to notice a server that was started outside the launcher, and as a
    second way to see that our own server has finished starting.
    """
    changed = Signal(int, bool)   # port, is open

    def __init__(self, interval_ms: int = 4000, parent: QObject | None = None):
        super().__init__(parent)
        self._ports: set[int] = set()
        self._open: dict[int, bool] = {}
        self._pending: dict[int, QTcpSocket] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.check_now)

    def start(self):
        self._timer.start()
        self.check_now()

    def stop(self):
        self._timer.stop()

    def set_interval(self, interval_ms: int) -> None:
        """Change how often the ports are checked (slower while the window is in the tray)."""
        # setInterval restarts a running timer: only change it when the value changes, or frequent
        # calls (one per state change) would keep putting the next check off.
        if self._timer.interval() != int(interval_ms):
            self._timer.setInterval(int(interval_ms))

    def set_ports(self, ports) -> None:
        old = self._ports
        self._ports = {int(p) for p in ports if 1 <= int(p) <= 65535}
        if self._ports - old:
            # A new port has no answer yet (the next regular check is up to 4 s away).
            QTimer.singleShot(0, self, self.check_now)
        for port in list(self._open):
            if port not in self._ports:
                del self._open[port]

    def is_open(self, port: int) -> bool:
        return self._open.get(port, False)

    def forget(self, port: int) -> None:
        """Drop what is known about a port (its server just ended) and look again."""
        self._open.pop(port, None)
        stale = self._pending.pop(port, None)
        if stale is not None:
            stale.abort()
            stale.deleteLater()
        QTimer.singleShot(400, self, self.check_now)

    def check_now(self):
        for port in self._ports:
            if port in self._pending:
                continue
            socket = QTcpSocket(self)
            self._pending[port] = socket
            socket.connected.connect(lambda port=port: self._result(port, True))
            socket.errorOccurred.connect(lambda _e, port=port: self._result(port, False))
            QTimer.singleShot(1500, socket, lambda port=port: self._result(port, False))
            socket.connectToHost("127.0.0.1", port)

    def _result(self, port: int, is_open: bool):
        socket = self._pending.pop(port, None)
        if socket is None:
            return
        if socket.state() != QAbstractSocket.SocketState.UnconnectedState:
            socket.abort()
        socket.deleteLater()
        if port not in self._ports:
            return
        if self._open.get(port) != is_open:
            self._open[port] = is_open
            self.changed.emit(port, is_open)
