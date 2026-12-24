"""A ComfyUI that runs on Windows itself (not in WSL).

``WindowsInstance`` has the same signals, states, properties and methods the manager and the window use on
``instance.Instance``, so both kinds are handled alike. What differs is underneath:

- The start checks of the WSL launch script (folder, main.py, port, GPUs, Python) run in Python on a worker
  thread (winlaunch.plan_start), with the same ``[launcher] ERROR: ...`` lines and exit codes, so a failed
  check is never taken for a crash.
- ComfyUI's Python is started suspended with ``subprocess.Popen`` in a hidden console, put into its own job
  object (winjob.ServerJob, kill on job close), then resumed: the real interpreter a venv's python.exe starts
  is inside the job too. The job is closed when the run ends and with the launcher, so a Windows server
  never outlives the launcher. A process that could not be put into a job is never resumed.
- ComfyUI restarting itself (os.execv: on Windows a new process, and the old one ends with 0) keeps the
  run going with the new process, which is in the same job, console and output pipe.
- A clean stop is Ctrl+C, sent by a helper process (ctrlc.py through rcl). A forced stop ends the job.
- Output is read on a thread and handed to the GUI thread through queued signals, into the same text path
  the WSL instance uses.
"""
from __future__ import annotations

import os
import subprocess
import threading

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from . import ctrlc, winlaunch
from . import gpus as _gpus  # noqa: F401 - loaded now: winlaunch imports it on a worker thread, and a module
#                               first loaded there could miss its DLLs while bundle_dlls_cleared runs elsewhere
from .command import EXIT_NO_PYTHON, LOG_PREFIX, READY_PATTERN, instance_url, launch_signature
from .instance import ACTIVE_STATES, State
from .model import Profile
from .options import Catalog
from .textstream import LineSplitter, TextStream
from .winjob import MemberProcess, ServerJob, bundle_dlls_cleared, main_member, resume_process

CREATE_NO_WINDOW = 0x08000000
CREATE_SUSPENDED = 0x00000004
EXIT_NOT_STARTED = -1          # Stop was pressed before the process existed, or it could not be started
_DRAIN_SECONDS = 2.0           # after the process ended: time for the rest of its output
_KILL_GRACE_MS = 2000
_HELPER_TIMEOUT = 15.0
_WATCH_MS = 1000               # after a restart: how often the job is looked at again
NOT_TIED_TEXT = ("ERROR: ComfyUI was not started: the launcher could not put it in a Windows job object, so it "
                 "could not be sure to stop it and every process it starts.")

_clear_lock = threading.Lock()
_cleared = [False]


def _clear_ignore_once() -> None:
    """The launcher may have inherited "ignore Ctrl+C" from whatever started it; servers would inherit it
    too and never stop cleanly. Cleared once, before the first server starts."""
    with _clear_lock:
        if not _cleared[0]:
            _cleared[0] = True
            ctrlc.clear_inherited_ignore()


def _signed(code: int) -> int:
    """A Windows status such as 0xC000013A, as the signed number Qt can carry."""
    code = int(code)
    return code - (1 << 32) if code >= 1 << 31 else code


def _discard(popen: subprocess.Popen, job: ServerJob | None) -> None:
    """A start that cannot go on: end the (suspended) process and its job, and close its output pipe."""
    if job is not None:
        job.terminate()
        job.close()
    try:
        popen.kill()
    except OSError:
        pass
    popen.wait()
    try:
        if popen.stdout is not None:
            popen.stdout.close()
    except OSError:
        pass


class _Run:
    """One start, shared by the GUI thread and its worker threads. ``lock`` guards popen, job and cancelled,
    so a stop never meets a process that is still suspended or a job that is being closed."""

    def __init__(self, number: int):
        self.number = number
        self.lock = threading.Lock()
        self.cancelled = False
        self.popen: subprocess.Popen | None = None
        self.job: ServerJob | None = None
        self.main_pid = 0   # the process the server runs as: the Popen's, or the one a restart of itself made

    def ctrl_c_targets(self) -> list[tuple[int, MemberProcess | None]]:
        """Processes whose console gets Ctrl+C, the server's own first: (number, the handle held for it, which
        the caller closes; None for the Popen's process, whose handle Popen holds). Held handles keep the
        numbers from going to other programs while the helper runs."""
        with self.lock:
            if self.popen is None:
                return []
            if self.popen.poll() is None:
                return [(self.popen.pid, None)]
            if self.job is None:
                return []
            members = self.job.members()
            main = self.main_pid
        # Only the process the server runs as: a child of it may have a console of its own, and a Ctrl+C there
        # would not stop ComfyUI. Without one, the stop timer ends the job.
        targets = []
        for member in members:
            if member.pid == main:
                targets.append((member.pid, member))
            else:
                member.close()
        return targets

    def terminate(self) -> bool:
        """End the process and everything it started: the job. (Every run has a job; the process through its
        handle is only a defence.) Never by process number."""
        with self.lock:
            if self.job is not None:
                return self.job.terminate()
            if self.popen is not None and self.popen.poll() is None:
                try:
                    self.popen.kill()
                    return True
                except OSError:
                    return False
        return False


class WindowsInstance(QObject):
    state_changed = Signal(str)   # profile id
    output = Signal(str, str)     # profile id, text
    ready = Signal(str)           # profile id
    # From the worker threads (queued to the GUI thread); the first value is the run number, so a late
    # signal of an earlier run is ignored.
    _data = Signal(int, object)          # raw output bytes
    _started = Signal(int, int)          # pid
    _restarted = Signal(int, int)        # the pid ComfyUI runs as after it restarted itself
    _exited = Signal(int, int)           # exit code
    _helper_done = Signal(int, int)      # Ctrl+C helper's exit code

    windows = True

    def __init__(self, profile_id: str, job=None, parent: QObject | None = None):
        super().__init__(parent)
        self.profile_id = profile_id
        self.state = State.STOPPED
        self.profile: Profile | None = None
        self.catalog: Catalog | None = None
        self.signature = ""
        self.url = ""
        self.pid = 0
        self.exit_code: int | None = None
        self._run: _Run | None = None
        self._runs = 0
        self._stream = TextStream()
        self._lines = LineSplitter()
        self._stop_requested = False
        self._stop_timeout_ms = 10000
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._advance_stop)
        self._stop_stage = 0
        queued = Qt.ConnectionType.QueuedConnection
        self._data.connect(self._on_data, queued)
        self._started.connect(self._on_started, queued)
        self._restarted.connect(self._on_restarted, queued)
        self._exited.connect(self._on_exited, queued)
        self._helper_done.connect(self._on_helper_done, queued)

    # -- public -------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    @property
    def ended_gently(self) -> bool:
        """See ``Instance.ended_gently``."""
        return self._stop_requested and self._stop_stage == 0 and self.exit_code not in (None, EXIT_NOT_STARTED)

    @property
    def stop_timeout(self) -> int:
        return max(1, self._stop_timeout_ms // 1000)

    def start(self, profile: Profile, catalog: Catalog, stop_timeout: int = 10) -> bool:
        if self.active:
            return False
        self.profile = profile.snapshot()
        self.catalog = catalog
        self.signature = launch_signature(self.profile, catalog)
        self.url = instance_url(self.profile)
        self._stop_timeout_ms = max(1, int(stop_timeout)) * 1000
        self._stop_requested = False
        self._stop_stage = 0
        self.pid = 0
        self.exit_code = None
        self._stream = TextStream()
        self._lines = LineSplitter()
        self._runs += 1
        run = _Run(self._runs)
        self._run = run
        self._set_state(State.STARTING)
        # After the state change, so a log file opened for this run (on Starting) gets this line too.
        self._say(f"Starting '{self.profile.name}' on Windows ...")
        args = (run, self.profile, catalog, dict(os.environ))
        threading.Thread(target=self._work, args=args, name=f"rulz-win-{self.profile_id}", daemon=True).start()
        return True

    def stop(self) -> None:
        """Ask ComfyUI to stop (Ctrl+C). Ends it after the stop timeout if it does not."""
        run = self._run
        if self.state not in (State.STARTING, State.RUNNING) or run is None:
            return
        self._stop_requested = True
        self._stop_stage = 0
        self._set_state(State.STOPPING)
        with run.lock:
            run.cancelled = True     # a start that has not made its process yet does not make it
            popen = run.popen
        if popen is None:
            # Still checking (port, GPUs): it ends by itself without starting ComfyUI.
            self._stop_timer.start(self._stop_timeout_ms)
            return
        self._say("Stopping (Ctrl+C) ...")
        self._send_ctrl_c(run)
        self._stop_timer.start(self._stop_timeout_ms)

    def force_stop(self) -> None:
        """Skip the waiting: end the process and everything it started now."""
        run = self._run
        if run is None:
            return
        self._stop_requested = True
        if self.state in (State.STARTING, State.RUNNING):
            self._set_state(State.STOPPING)
        with run.lock:
            run.cancelled = True
        self._stop_stage = 1
        run.terminate()
        self._stop_timer.start(_KILL_GRACE_MS)

    def mark_ready(self) -> None:
        if self.state == State.STARTING and self.pid:
            self._set_state(State.RUNNING)
            self.ready.emit(self.profile_id)

    # -- the worker thread --------------------------------------------------
    def _emit(self, signal, *args) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            pass   # this object is gone: nobody wants the event

    def _work(self, run: _Run, profile: Profile, catalog: Catalog, base_env: dict) -> None:
        number = run.number
        try:
            plan = winlaunch.plan_start(profile, catalog, base_env)
        except Exception as exc:   # noqa: BLE001 - reported in the log, never raised in a thread
            plan = winlaunch.LaunchPlan(lines=[f"ERROR: the start checks failed: {exc}"], exit_code=EXIT_NOT_STARTED)
        if plan.lines:
            self._emit(self._data, number, "".join(f"{LOG_PREFIX}{line}\n" for line in plan.lines).encode("utf-8"))
        if plan.exit_code:
            self._emit(self._exited, number, plan.exit_code)
            return
        with run.lock:
            if run.cancelled:
                popen = None
            else:
                _clear_ignore_once()
                try:
                    with bundle_dlls_cleared():   # a frozen launcher's DLL folder is not ComfyUI's
                        popen = subprocess.Popen(plan.argv, cwd=plan.cwd, env=plan.env, stdin=subprocess.DEVNULL,
                                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                 creationflags=CREATE_NO_WINDOW | CREATE_SUSPENDED)
                except (OSError, ValueError) as exc:
                    message = f"{LOG_PREFIX}ERROR: Python could not be started: {exc}\n"
                    self._emit(self._data, number, message.encode("utf-8"))
                    self._emit(self._exited, number, EXIT_NO_PYTHON)
                    return
                handle = getattr(popen, "_handle", None)
                job = ServerJob()
                try:
                    tied = job.active and job.assign_handle(handle)
                except Exception:   # noqa: BLE001 - treated as not tied
                    tied = False
                if not tied:
                    # Without a job nothing makes sure it and what it starts ever end: never let it run.
                    _discard(popen, job)
                    self._emit(self._data, number, f"{LOG_PREFIX}{NOT_TIED_TEXT}\n".encode("utf-8"))
                    self._emit(self._exited, number, EXIT_NOT_STARTED)
                    return
                try:
                    if not resume_process(handle):
                        raise OSError("the process could not be resumed")
                except Exception as exc:   # noqa: BLE001 - never leave a suspended process behind
                    _discard(popen, job)
                    message = f"{LOG_PREFIX}ERROR: ComfyUI could not be started: {exc}\n"
                    self._emit(self._data, number, message.encode("utf-8"))
                    self._emit(self._exited, number, EXIT_NOT_STARTED)
                    return
                run.popen = popen
                run.job = job
                run.main_pid = int(popen.pid)
        if popen is None:
            self._emit(self._exited, number, EXIT_NOT_STARTED)
            return
        self._emit(self._started, number, int(popen.pid))
        reader = threading.Thread(target=self._read, args=(run, popen), name=f"rulz-win-read-{number}",
                                  daemon=True)
        reader.start()
        # The end of the run is the process ending (its handle), not the end of the pipe: a program it
        # started may hold the pipe open after it ended.
        code = _signed(popen.wait())
        code = self._follow_restarts(run, code)
        reader.join(_DRAIN_SECONDS)
        with run.lock:
            job, run.job = run.job, None
            if job is not None:
                job.close()   # anything it left behind ends now (kill on job close)
        reader.join(_DRAIN_SECONDS)
        self._emit(self._exited, number, code)

    def _follow_restarts(self, run: _Run, code: int) -> int:
        """ComfyUI restarting itself (os.execv, as ComfyUI-Manager's Restart does) is, on Windows, a new
        process started by the old one, which then ends with 0. While its process ended with 0, no stop was
        asked for, and the job still has a process of the server, the run goes on with that process (the new
        one inherits the console and the output pipe). Returns the exit code of the last process followed, or
        ``code`` when that is not known. A process that ended with an error ends the run as before, even when
        it left programs behind (they end with the job)."""
        main: MemberProcess | None = None
        try:
            while code == 0:
                with run.lock:
                    job = run.job
                    if job is None or run.cancelled:
                        break
                    members = job.members()
                follow = main_member(members)
                for member in members:
                    if member is not follow:
                        member.close()
                if follow is None:
                    break
                if main is not None:
                    main.close()
                main = follow
                with run.lock:
                    run.main_pid = main.pid
                self._emit(self._restarted, run.number, main.pid)
                while not main.wait(_WATCH_MS):
                    pass
                ended = main.exit_code()
                if ended is not None:
                    code = _signed(ended)
        finally:
            if main is not None:
                main.close()
        return code

    def _read(self, run: _Run, popen: subprocess.Popen) -> None:
        stream = popen.stdout
        try:
            while True:
                chunk = stream.read1(65536)
                if not chunk:
                    break
                self._emit(self._data, run.number, chunk)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _send_ctrl_c(self, run: _Run) -> None:
        """Ctrl+C through the helper, on a thread (it takes a moment). Only to a process of this run that is
        still running, held by a handle (Popen's, or one opened for it) so its number cannot be given to
        another program meanwhile. After a restart that is the new process (same console); when the helper
        cannot attach to it, the stop timer ends the job."""
        targets = run.ctrl_c_targets()
        if not targets:
            return

        def work():
            code = -1
            try:
                for pid, _held in targets:
                    try:
                        done = subprocess.run(ctrlc.helper_command(pid), stdin=subprocess.DEVNULL,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                              creationflags=CREATE_NO_WINDOW, timeout=_HELPER_TIMEOUT)
                        code = int(done.returncode)
                    except (OSError, subprocess.SubprocessError, ValueError):
                        code = -1
                    if code != ctrlc.EXIT_ATTACH_FAILED:
                        break
            finally:
                for _pid, held in targets:
                    if held is not None:
                        held.close()
            self._emit(self._helper_done, run.number, code)

        threading.Thread(target=work, name=f"rulz-win-ctrlc-{run.number}", daemon=True).start()

    # -- events in the GUI thread -------------------------------------------
    def _current(self, number: int) -> _Run | None:
        run = self._run
        return run if run is not None and run.number == number else None

    def _on_data(self, number: int, chunk) -> None:
        if self._current(number) is None:
            return
        text = self._stream.decode(bytes(chunk)).replace("\x00", "")
        if not text:
            return
        for line in self._lines.feed(text):
            if self.state == State.STARTING and READY_PATTERN.search(line):
                self.mark_ready()
        self.output.emit(self.profile_id, text)

    def _on_started(self, number: int, pid: int) -> None:
        if self._current(number) is None:
            return
        self.pid = pid

    def _on_restarted(self, number: int, pid: int) -> None:
        """ComfyUI restarted itself: same run, same state (as in WSL, where the process number stays). A
        ready line from the new process does not count as a new start."""
        if self._current(number) is None:
            return
        self.pid = pid
        self._say(f"ComfyUI restarted itself (new process {pid}); still running.")

    def _on_helper_done(self, number: int, code: int) -> None:
        """A Ctrl+C that could not be sent: the stop timer already running ends the server after the stop
        timeout, as when ComfyUI ignores Ctrl+C."""
        run = self._current(number)
        if run is None or code == 0 or self.state != State.STOPPING or self._stop_stage != 0:
            return
        self._say(f"Ctrl+C could not be sent (code {code}); it is ended if it has not stopped after "
                  f"{self.stop_timeout} s.")

    def _advance_stop(self) -> None:
        run = self._run
        if run is None:
            return
        self._stop_stage += 1
        if self._stop_stage == 1:
            self._say("Still running; ending it ...")
        run.terminate()
        self._stop_timer.start(_KILL_GRACE_MS)

    def _on_exited(self, number: int, code: int) -> None:
        if self._current(number) is None:
            return
        self._stop_timer.stop()
        self._run = None
        self.pid = 0
        # The rest of the text (a last line without a line break) was already shown as it came.
        self.exit_code = code
        if self._stop_requested:
            self._say("Stopped.")
            self._set_state(State.STOPPED)
        elif code == 0:
            self._say("ComfyUI exited.")
            self._set_state(State.STOPPED)
        else:
            self._say(f"ComfyUI ended unexpectedly (exit code {code}).")
            self._set_state(State.FAILED)

    # -- internals ----------------------------------------------------------
    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            self.state_changed.emit(self.profile_id)

    def _say(self, message: str) -> None:
        self.output.emit(self.profile_id, f"\n{LOG_PREFIX}{message}\n")
