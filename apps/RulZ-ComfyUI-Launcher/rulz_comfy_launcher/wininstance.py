"""A ComfyUI that runs on Windows itself (not in WSL).

``WindowsInstance`` has the same signals, states, properties and methods the manager and the window use on
``instance.Instance``, so both kinds are handled alike. What differs is underneath:

- The start checks of the WSL launch script (folder, main.py, port, GPUs, Python) run in Python on a worker
  thread (winlaunch.plan_start), with the same ``[launcher] ERROR: ...`` lines and exit codes, so a failed
  check is never taken for a crash.
- ComfyUI's Python is started suspended with ``subprocess.Popen`` in a hidden console, put into its own job
  object (winjob.ServerJob, kill on job close), then resumed: the real interpreter a venv's python.exe starts
  is inside the job too. The job is closed when the run ends and with the launcher, so a Windows server
  never outlives the launcher.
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
from .command import EXIT_NO_PYTHON, LOG_PREFIX, READY_PATTERN, instance_url, launch_signature
from .instance import ACTIVE_STATES, State
from .model import Profile
from .options import Catalog
from .textstream import LineSplitter, TextStream
from .winjob import ServerJob, bundle_dlls_cleared, resume_process

CREATE_NO_WINDOW = 0x08000000
CREATE_SUSPENDED = 0x00000004
EXIT_NOT_STARTED = -1          # Stop was pressed before the process existed, or it could not be started
_DRAIN_SECONDS = 2.0           # after the process ended: time for the rest of its output
_KILL_GRACE_MS = 2000
_HELPER_TIMEOUT = 15.0

_clear_lock = threading.Lock()
_cleared = [False]


def _clear_ignore_once() -> None:
    """The launcher may have inherited "ignore Ctrl+C" from whatever started it; servers would inherit it
    too and never stop cleanly. Cleared once, before the first server starts."""
    with _clear_lock:
        if not _cleared[0]:
            _cleared[0] = True
            ctrlc.clear_inherited_ignore()


class _Run:
    """One start, shared by the GUI thread and its worker threads. ``lock`` guards popen, job and cancelled,
    so a stop never meets a process that is still suspended or a job that is being closed."""

    def __init__(self, number: int):
        self.number = number
        self.lock = threading.Lock()
        self.cancelled = False
        self.popen: subprocess.Popen | None = None
        self.job: ServerJob | None = None

    def running(self) -> bool:
        with self.lock:
            return self.popen is not None and self.popen.poll() is None

    def terminate(self) -> bool:
        """End the process and everything it started: the job, or (not tied to a job) the process through
        its handle. Never by process number."""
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
    _started = Signal(int, int, bool)    # pid, tied to its own job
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
        tied = False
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
                    if not tied:
                        job.close()
                        job = None
                    if not resume_process(handle):
                        raise OSError("the process could not be resumed")
                except Exception as exc:   # noqa: BLE001 - never leave a suspended process behind
                    if job is not None:
                        job.terminate()
                        job.close()
                    try:
                        popen.kill()
                    except OSError:
                        pass
                    popen.wait()
                    message = f"{LOG_PREFIX}ERROR: ComfyUI could not be started: {exc}\n"
                    self._emit(self._data, number, message.encode("utf-8"))
                    self._emit(self._exited, number, EXIT_NOT_STARTED)
                    return
                run.popen = popen
                run.job = job
        if popen is None:
            self._emit(self._exited, number, EXIT_NOT_STARTED)
            return
        self._emit(self._started, number, int(popen.pid), bool(tied))
        reader = threading.Thread(target=self._read, args=(run, popen), name=f"rulz-win-read-{number}",
                                  daemon=True)
        reader.start()
        # The end of the run is the process ending (its handle), not the end of the pipe: a program it
        # started may hold the pipe open after it ended.
        code = popen.wait()
        reader.join(_DRAIN_SECONDS)
        with run.lock:
            job, run.job = run.job, None
            if job is not None:
                job.close()   # anything it left behind ends now (kill on job close)
        reader.join(_DRAIN_SECONDS)
        code = int(code)
        if code >= 1 << 31:   # a Windows status such as 0xC000013A, as the signed number Qt can carry
            code -= 1 << 32
        self._emit(self._exited, number, code)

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
        """Ctrl+C through the helper, on a thread (it takes a moment). Only while this run's process is
        still running: the handle Popen holds keeps its number from being given to another program."""
        if not run.running():
            return
        command = ctrlc.helper_command(run.popen.pid)

        def work():
            try:
                done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW,
                                      timeout=_HELPER_TIMEOUT)
                code = int(done.returncode)
            except (OSError, subprocess.SubprocessError, ValueError):
                code = -1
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

    def _on_started(self, number: int, pid: int, tied: bool) -> None:
        if self._current(number) is None:
            return
        self.pid = pid
        if not tied:
            self._say("Note: this instance could not be tied to the launcher. If the launcher crashes, "
                      "stop the instance by hand.")

    def _on_helper_done(self, number: int, code: int) -> None:
        run = self._current(number)
        if run is None or code == 0 or self.state != State.STOPPING or not run.running():
            return
        self._say(f"Ctrl+C could not be sent (code {code}); ending it now.")
        self._stop_stage = 1
        run.terminate()
        self._stop_timer.start(_KILL_GRACE_MS)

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
