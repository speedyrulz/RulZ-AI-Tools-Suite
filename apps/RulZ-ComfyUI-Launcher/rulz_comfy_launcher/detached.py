"""Servers that keep running when the launcher closes ("Keep running when the launcher closes").

A ``DetachedInstance`` has the same interface as ``instance.Instance`` (state, signals, start, stop,
force_stop, mark_ready, profile, signature, url, linux_pid, ...), so the manager and the window use both the
same way. What differs is how the server runs:

- Its ``wsl.exe`` is started with ``subprocess.Popen`` (never QProcess, whose destructor kills the child),
  with no console, in its own process group, out of the launcher's kill-on-close job, its output going to a
  log file inside WSL (``detachedrun.build_run_script``). It survives the launcher closing or crashing.
- A helper ``wsl.exe`` that is in the job (it dies with the launcher) follows that log, so the log view,
  log files and ready detection work as for any server, and reports when the server's process has gone.
- A record file next to the config file (``detachedrun.DetachedRecords``) lists such servers, so the next
  launcher can re-attach to them (``ReattachChecker``).

Only the identity of the Linux process (pid, start time, boot id) decides whether a server still runs, and
the pid comes only from the pid file run.sh writes first thing (through the helper's report or a check),
never from the log. A helper that ends without its end marker, or a wsl.exe that ends, proves nothing by
itself; then the identity is checked, and while WSL does not answer, the server keeps its state and the
check is retried. The exit code of wsl.exe is kept when the server is found gone.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import time
from typing import Callable

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from . import winproc, wsl
from .command import (LOG_PREFIX, READY_PATTERN, build_detached_signal_script, instance_url, is_boot_id,
                      launch_signature)
from .detachedrun import (DetachedRecords, build_check_script, build_helper_script, build_log_rest_script,
                          build_run_script, build_write_script, is_run_dir, parse_check_output,
                          parse_running_distros, parse_write_output, split_log_rest, trusted_running)
from .instance import _KILL_GRACE_MS, _TERM_GRACE_MS, ACTIVE_STATES, State
from .model import Profile
from .options import Catalog
from .textstream import LineSplitter, TextStream

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
_CREATE_BREAKAWAY_FROM_JOB = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
_ERROR_ACCESS_DENIED = 5

POLL_MS = 1000                 # how often the detached wsl.exe is looked at while the launcher holds it
EARLY_END_GRACE_MS = 1500      # wsl.exe ended before the pid was known: time for the last log lines
LATE_END_GRACE_MS = 5000       # wsl.exe ended: the most the helper's end report is waited for
STOP_CHECK_MS = 10000          # after the last stop step, when to check again whether the server is gone
RETRY_FIRST_MS = 2000          # WSL did not answer a check: first retry, doubled each time ...
RETRY_MAX_MS = 60000           # ... up to this
WRITE_TIMEOUT_MS = 30000
CHECK_TIMEOUT_MS = 20000
STOP_RECHECK_FIRST_MS = 5000   # still there after every stop step: SIGKILL again and look again after this, doubled
HELPER_RETRY_FIRST_MS = 1000   # the log reader ended without its end report: check after this, doubled ...
HELPER_MAX_FAILS = 5           # ... this many times in a row; then the log is not followed any more
HELPER_POLL_MS = 60000         # without a log reader: how often the process is checked
HELPER_KILL_WAIT_MS = 5000     # a stopped reader is deleted once its wsl.exe has ended, or after this
PROVISIONAL_GRACE_S = 120      # a record without pid whose wsl.exe cannot be looked at: "gone" counts after this


def _neutral_folder() -> str | None:
    """A working folder for the detached wsl.exe that is not the app's folder (that folder would stay in
    use while the server runs): System32, else the temp folder."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    for folder in (os.path.join(root, "System32"), os.environ.get("TEMP") or ""):
        if folder and os.path.isdir(folder):
            return folder
    return None


def spawn(args: list[str], creationflags: int):
    """Start the detached wsl.exe (a module function, so tests can replace it)."""
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=creationflags, cwd=_neutral_folder(),
                            env=wsl.environment(), close_fds=True)


def open_windows_process(pid: int, created: int | None):
    """The detached wsl.exe of an earlier launcher, opened again by its number (None when it is not the same
    process any more). A module function, so tests can replace it."""
    return winproc.ProcessHandle.open(pid, created)


def _when_ended(cmd, fn: Callable[[], None]) -> None:
    """Run ``fn`` once the process of a ``wsl.Command`` has really ended (at once when it has)."""
    if getattr(cmd, "process_running", False):
        cmd.ended.connect(fn)
    else:
        fn()


class Helper(QObject):
    """The helper wsl.exe: runs a script, gives its stdout as text and its stderr as report lines. It is in
    the launcher's job, so it ends with the launcher."""
    text = Signal(str)
    report = Signal(str)
    finished = Signal()

    def __init__(self, script: str, distro: str, user: str, job=None, parent: QObject | None = None):
        super().__init__(parent)
        self._script = script
        self._distro = distro
        self._user = user
        self._job = job
        self._stopped = False
        self._done = False
        self._disposed = False
        self._received = 0
        self._stream = TextStream()
        self._errors = LineSplitter()
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        proc.setProcessEnvironment(wsl.process_environment())
        proc.started.connect(self._on_started)
        proc.readyReadStandardOutput.connect(self._on_stdout)
        proc.readyReadStandardError.connect(self._on_stderr)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._proc = proc

    def start(self) -> None:
        self._proc.start(wsl.WSL_EXE, wsl.bash_stdin_args(self._distro, self._user))

    def stop(self) -> None:
        """End the helper without reporting it."""
        self._stopped = True
        if self._proc.state() != QProcess.ProcessState.NotRunning:
            self._proc.kill()

    @property
    def consumed(self) -> int:
        """How many bytes of the log were given out as text (a cut-off character at the end not counted)."""
        return self._received - self._stream.undecoded

    @property
    def process_running(self) -> bool:
        return self._proc.state() != QProcess.ProcessState.NotRunning

    def dispose(self) -> None:
        """Stop it and delete it once its wsl.exe has really ended (deleting a running QProcess blocks and
        warns). Not ended after HELPER_KILL_WAIT_MS: killed again, and so on; one that never ends is left
        alive rather than deleted while it runs."""
        self.stop()
        self._disposed = True
        if not self.process_running:
            self.deleteLater()
        else:
            QTimer.singleShot(HELPER_KILL_WAIT_MS, self, self._kill_again)

    def _kill_again(self) -> None:
        if self.process_running:
            self._proc.kill()
            QTimer.singleShot(HELPER_KILL_WAIT_MS, self, self._kill_again)

    def _on_started(self):
        if self._stopped:
            self._proc.kill()
            return
        if self._job is not None:
            self._job.assign(self._proc.processId())
        self._proc.write(self._script.encode("utf-8"))
        self._proc.closeWriteChannel()

    def _on_stdout(self):
        data = self._proc.readAllStandardOutput().data()
        self._received += len(data)
        text = self._stream.decode(data).replace("\x00", "")
        if text and not self._stopped:
            self.text.emit(text)

    def _on_stderr(self):
        raw = wsl.decode(self._proc.readAllStandardError().data())
        for line in self._errors.feed(raw):
            if line.startswith("rcl-") and not self._stopped:
                self.report.emit(line.strip())

    def _finish(self):
        if self._done:
            return
        self._done = True
        self._on_stdout()
        self._on_stderr()
        if not self._stopped:
            self.finished.emit()

    def _on_finished(self, _code, _status):
        self._finish()
        if self._disposed:
            self.deleteLater()

    def _on_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finish()
            if self._disposed:
                self.deleteLater()


class DetachedInstance(QObject):
    state_changed = Signal(str)   # profile id
    output = Signal(str, str)     # profile id, text
    ready = Signal(str)           # profile id
    gone = Signal(str)            # profile id: it ended by itself and how is not known (no exit code)

    detached = True

    def __init__(self, profile_id: str, job=None, records: DetachedRecords | None = None,
                 log_lines: int = 5000, parent: QObject | None = None):
        super().__init__(parent)
        self.profile_id = profile_id
        self.state = State.STOPPED
        self.profile: Profile | None = None
        self.catalog: Catalog | None = None
        self.signature = ""
        self.url = ""
        self.linux_pid = 0
        self._linux_start = ""
        self.boot_id = ""
        self.exit_code: int | None = None
        self.checking = False          # re-attached, not yet known whether it still runs
        self.run_dir = ""
        self.distro_name = ""          # the distro's real name (the profile may say "" for the default)
        self.started_at = 0.0
        self._job = job
        self._records = records
        self._scope = getattr(records, "scope", "") if records is not None else ""
        self._log_lines = int(log_lines)
        self._gen = 0                  # each run (and each re-attach) has its own number
        self._writing = False          # the run folder is being prepared: nothing has been started yet
        self._popen = None             # the detached wsl.exe started here
        self._handle = None            # ... or the one of an earlier launcher, opened again
        self._win_pid = 0
        self._win_created: int | None = None
        self._win_exit: int | None = None
        self._helper: Helper | None = None
        self._helper_fails = 0         # helpers in a row that ended without reporting anything
        self._no_helper = False        # gave up following the log: only the identity is checked
        self._identity_pending = False
        self._record_error = ""
        self._token = ""
        self._end_seen = False
        self._ready_seen = False       # the "ready" line came before the pid (separate channels)
        self._first_tail: int | None = None   # old log lines the first reader shows (None: all, a new start)
        self._reader_from: int | None = None  # the byte of the log the current reader began at
        self._log_pos: int | None = None      # the byte the next reader goes on from (None: none has read yet)
        self._released = False
        self._stream = TextStream()
        self._lines = LineSplitter()
        self._stop_requested = False
        self._stop_stage = 0
        self._stop_timeout_ms = 10000
        self._stop_recheck_ms = STOP_RECHECK_FIRST_MS
        self._force_pending = False
        self._retry_ms = RETRY_FIRST_MS
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._advance_stop)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(POLL_MS)
        self._poll_timer.timeout.connect(self._poll_windows)
        self._end_timer = QTimer(self)
        self._end_timer.setSingleShot(True)
        self._end_timer.timeout.connect(self._on_end_timer)
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._check_identity)

    # -- public -------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    @property
    def ended_gently(self) -> bool:
        """See ``Instance.ended_gently``. Here the output comes from its log file: the reader's end report says
        that it has read all of it."""
        return self._stop_requested and self._stop_stage == 0 and self._end_seen

    @property
    def released(self) -> bool:
        return self._released

    @property
    def stop_timeout(self) -> int:
        return max(1, self._stop_timeout_ms // 1000)

    def set_log_lines(self, lines: int) -> None:
        self._log_lines = int(lines)

    def wsl_distro(self) -> str:
        """The distro to talk to: the configuration's, or for "default distro" the one the server was
        started in (the default may have been changed since)."""
        if self.profile is None:
            return ""
        return self.profile.distro or self.distro_name

    def start(self, profile: Profile, catalog: Catalog, stop_timeout: int = 10) -> bool:
        if self.active:
            return False
        self._new_run()
        self.profile = profile.snapshot()
        self.catalog = catalog
        self.signature = launch_signature(self.profile, catalog)
        self.url = instance_url(self.profile)
        self._stop_timeout_ms = max(1, int(stop_timeout)) * 1000
        self.started_at = time.time()
        try:
            script = build_run_script(self.profile, catalog, self._scope)
            write = build_write_script(self.profile.id, script, self._scope)
        except ValueError as exc:
            return self._fail_start(f"ERROR: the launch script could not be made ({exc}).")
        self._set_state(State.STARTING)
        where = self.profile.distro or "the default WSL distro"
        self._say(f"Starting '{self.profile.name}' in {where}. It keeps running when the launcher closes.")
        # The record first: a launcher that crashes from here on leaves it behind for the next one.
        if not self._save_record(self._entry()):
            return self._fail_start("ERROR: the list of servers that keep running could not be saved "
                                    f"({self._record_error}), so the server was not started.")
        gen = self._gen
        self._writing = True
        cmd = wsl.run_bash(write, self.profile.distro, self.profile.user, timeout_ms=WRITE_TIMEOUT_MS, parent=self)
        # Acted on only once its process has really ended (a write step killed after its timeout may still
        # be touching the run folder): a new start must never race it.
        cmd.finished.connect(lambda code, out, err, gen=gen, cmd=cmd: _when_ended(
            cmd, lambda: self._on_written(gen, code, out, err)))
        return True

    def attach(self, entry: dict, catalog: Catalog | None, stop_timeout: int = 10) -> None:
        """Take over a server from the record file of an earlier launcher. It stays "checking" (busy, in
        ``active_profiles`` with its saved settings) until ``check_result`` says whether it still runs."""
        self._new_run()
        profile = Profile.from_dict(entry.get("profile") or {})
        profile.id = self.profile_id
        profile.keep_running = True
        self.profile = profile
        self.catalog = catalog
        self.signature = str(entry.get("signature") or "") or (
            launch_signature(profile, catalog) if catalog is not None else "")
        self.url = instance_url(profile)
        self._stop_timeout_ms = max(1, int(entry.get("stop_timeout") or stop_timeout)) * 1000
        self.linux_pid = int(entry.get("linux_pid") or 0)
        self._linux_start = str(entry.get("linux_start") or "")
        self.boot_id = str(entry.get("boot_id") or "")
        self.run_dir = str(entry.get("run_dir") or "")
        self.distro_name = str(entry.get("distro_name") or "")
        self.started_at = float(entry.get("started_at") or 0.0)
        self._win_pid = int(entry.get("win_pid") or 0)
        self._win_created = int(entry.get("win_created") or 0) or None
        self.checking = True
        self._set_state(State.STARTING)
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.started_at)) if self.started_at else ""
        since = f" (started {when})" if when else ""
        self._say(f"Checking whether '{profile.name}'{since} is still running ...")

    def check_entry(self) -> tuple[int, str, str, str]:
        """(pid, start time, boot id, run folder) for the re-attach check."""
        return self.linux_pid, self._linux_start, self.boot_id, self.run_dir

    def check_result(self, result: tuple) -> bool:
        """The answer of the re-attach check: ("alive", pid, start, boot) or ("gone",). Returns False when
        the answer cannot be relied on yet and the check must be asked again: "gone" for a record without
        its pid while that server's wsl.exe may still be starting (it has not written its pid file yet)."""
        if not self.checking or self._released:
            return True
        if result and result[0] == "alive":
            self.checking = False
            _word, self.linux_pid, self._linux_start, self.boot_id = result
            self._update_record(linux_pid=self.linux_pid, linux_start=self._linux_start, boot_id=self.boot_id)
            self._handle = open_windows_process(self._win_pid, self._win_created)
            if self._handle is not None:
                self._poll_timer.start()
            name = self.profile.name if self.profile else "The server"
            self._first_tail = self._log_lines
            self._start_helper(self._first_tail)
            if self._stop_requested:
                # Stop was pressed while it was being checked: carried out now, with all identity checks.
                self.state_changed.emit(self.profile_id)   # no longer "checking"
                self._say(f"'{name}' still runs; carrying out the stop asked for during the check ...")
                self._begin_stop(force=self._force_pending)
                return True
            self._say(f"'{name}' kept running while the launcher was closed. It is watched again.")
            self._set_state(State.RUNNING)
            return True
        if not self.linux_pid and not self._saved_start_is_over():
            return False
        name = self.profile.name if self.profile else "The server"
        self._say(f"'{name}' was not running any more when the launcher started.")
        requested = self._stop_requested
        self._cleanup(drop_record=True)
        self.exit_code = None
        if requested:
            self._say("Stopped.")
        self._set_state(State.STOPPED)
        return True

    def stop(self) -> None:
        """Ask ComfyUI to stop. Escalates by itself if it does not."""
        if self._released or self.state not in (State.STARTING, State.RUNNING):
            return
        self._stop_requested = True
        self._stop_stage = 0
        self._set_state(State.STOPPING)
        if self.checking:
            self._say("It stops once the check is done.")
            return
        self._begin_stop(force=False)

    def force_stop(self) -> None:
        """Skip the waiting: kill it now."""
        if self._released or not self.active:
            return
        self._stop_requested = True
        if self.state in (State.STARTING, State.RUNNING):
            self._set_state(State.STOPPING)
        if self.checking:
            self._force_pending = True
            if self._identity_known():
                # The saved identity is complete: SIGKILL now. The signal script itself checks the boot id
                # and the start time, so a pid used by another process meanwhile is never touched.
                self._say("Force stop: sending SIGKILL now (only if it is still the same process).")
                self._signal("KILL")
            else:
                self._say("It is killed once the check is done.")
            return
        self._begin_stop(force=True)

    def mark_ready(self) -> None:
        if self.state == State.STARTING and not self.checking and self.linux_pid:
            self._set_state(State.RUNNING)
            self.ready.emit(self.profile_id)

    def release(self) -> None:
        """The launcher exits and leaves this server running: stop watching it, keep its record."""
        if self._released:
            return
        self._released = True
        for timer in (self._stop_timer, self._poll_timer, self._end_timer, self._retry_timer):
            timer.stop()
        self._dispose_helper()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self._writing:
            # Its run folder was still being prepared: nothing was started, so nothing keeps running.
            self._writing = False
            self._drop_record()
        elif self.active and self._stop_requested:
            self._say("The launcher closed before the stop was carried out; the server may still be running. "
                      "Its record is kept, so the next launcher finds it again (Stop it there).")

    def dispose(self) -> None:
        """The manager forgets this instance (it is not active): stop every timer and the helper."""
        self.release()

    # -- starting -----------------------------------------------------------
    def _new_run(self) -> None:
        self._gen += 1
        self._cleanup(drop_record=False)
        self._stop_requested = False
        self._stop_stage = 0
        self._stop_recheck_ms = STOP_RECHECK_FIRST_MS
        self._force_pending = False
        self._released = False
        self.exit_code = None
        self.checking = False
        self.run_dir = ""
        self.distro_name = ""
        self._win_pid = 0
        self._win_created = None
        self._win_exit = None
        self._end_seen = False
        self._ready_seen = False
        self._first_tail = None
        self._reader_from = None
        self._log_pos = None
        self._helper_fails = 0
        self._no_helper = False
        self._retry_ms = RETRY_FIRST_MS
        self._stream = TextStream()
        self._lines = LineSplitter()

    def _fail_start(self, message: str) -> bool:
        if self.state != State.STARTING:
            self._set_state(State.STARTING)
        self._say(message)
        self._cleanup(drop_record=True)
        self.exit_code = -1
        self._set_state(State.FAILED)
        return True

    def _entry(self) -> dict:
        p = self.profile
        return {
            "id": self.profile_id, "name": p.name, "distro": p.distro, "user": p.user,
            "distro_name": self.distro_name, "run_dir": self.run_dir, "started_at": self.started_at,
            "profile": p.to_dict(), "signature": self.signature, "stop_timeout": self.stop_timeout,
            "linux_pid": self.linux_pid, "linux_start": self._linux_start, "boot_id": self.boot_id,
            "win_pid": self._win_pid, "win_created": self._win_created or 0,
        }

    def _save_record(self, entry: dict) -> bool:
        if self._records is None:
            return True
        try:
            self._records.put(self.profile_id, entry)
            return True
        except OSError as exc:
            self._record_error = str(exc)
            return False

    def _update_record(self, quiet: bool = False, **fields) -> bool:
        if self._records is None or self.profile_id not in self._records.servers:
            return True
        try:
            self._records.update(self.profile_id, **fields)
            return True
        except OSError as exc:
            self._record_error = str(exc)
            if not quiet:
                self._say(f"Note: the list of servers that keep running could not be saved ({exc}).")
            return False

    def _drop_record(self) -> None:
        if self._records is None:
            return
        try:
            self._records.drop(self.profile_id)
        except OSError as exc:
            self._say(f"Note: the list of servers that keep running could not be saved ({exc}).")

    def _on_written(self, gen: int, code: int, out: str, err: str) -> None:
        if gen != self._gen or self._released:
            return
        self._writing = False
        if self._stop_requested:
            self._cleanup(drop_record=True)
            self._say("Stopped before it was started.")
            self._set_state(State.STOPPED)
            return
        folder, distro = parse_write_output(out)
        if code != 0 or not folder:
            detail = (err or out).strip().splitlines()[-1:] or [""]
            self._fail_start(f"ERROR: the run folder inside WSL could not be prepared (exit code {code}). "
                             f"{detail[0]}".rstrip())
            return
        distro = distro or self.profile.distro
        if not distro:
            # Without the distro's name a launcher started later could not find the server again.
            self._fail_start("ERROR: WSL did not say which distro is the default one (WSL_DISTRO_NAME is "
                             "empty), so the server was not started. Pick the distro in the configuration.")
            return
        self.run_dir = folder
        self.distro_name = distro
        # Saved before the spawn: a server is only started once its record says where to find it again.
        if not self._update_record(quiet=True, run_dir=self.run_dir, distro_name=self.distro_name):
            self._fail_start("ERROR: the list of servers that keep running could not be saved "
                             f"({self._record_error}), so the server was not started.")
            return
        args = [wsl.WSL_EXE, *wsl.base_args(self.wsl_distro(), self.profile.user),
                "--exec", "bash", f"{folder}/run.sh"]
        flags = _CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP
        try:
            try:
                popen = spawn(args, flags | _CREATE_BREAKAWAY_FROM_JOB)
            except OSError as exc:
                if getattr(exc, "winerror", None) != _ERROR_ACCESS_DENIED:
                    raise
                # The launcher itself runs in a job that does not allow leaving it (some terminals and
                # schedulers do that). Started inside it, the server may end when that job closes.
                self._say("Note: the server could not be started outside the job the launcher runs in; it "
                          "may end when the program that started the launcher ends.")
                popen = spawn(args, flags)
        except OSError as exc:
            self._fail_start(f"ERROR: wsl.exe could not be started ({exc}). Is WSL installed?")
            return
        self._popen = popen
        self._win_pid = int(getattr(popen, "pid", 0) or 0)
        self._win_created = winproc.popen_creation_time(popen)
        self._update_record(win_pid=self._win_pid, win_created=self._win_created or 0)
        self._poll_timer.start()
        self._start_helper(None)

    # -- the helper ---------------------------------------------------------
    def _dispose_helper(self) -> None:
        helper, self._helper = self._helper, None
        if helper is not None:
            if self._reader_from is not None:
                self._log_pos = self._reader_from + helper.consumed
            helper.dispose()

    def _start_helper(self, tail_lines: int | None) -> None:
        if self._released or self.profile is None or not is_run_dir(self.run_dir):
            return
        self._dispose_helper()
        if self._log_pos is not None:
            self._reader_from = self._log_pos
        else:
            self._reader_from = 0 if tail_lines is None else None   # else reported by the reader (rcl-pos)
        self._token = secrets.token_hex(8)
        self._end_seen = False
        script = build_helper_script(self.run_dir, self._token, tail_lines, self.linux_pid, self._linux_start,
                                     self.boot_id, self._log_pos)
        helper = Helper(script, self.wsl_distro(), self.profile.user, self._job, self)
        gen = self._gen
        helper.text.connect(lambda text, gen=gen: self._on_text(gen, text))
        helper.report.connect(lambda line, gen=gen: self._on_report(gen, line))
        helper.finished.connect(lambda gen=gen, h=helper: self._on_helper_finished(gen, h))
        self._helper = helper
        helper.start()

    def _on_text(self, gen: int, text: str) -> None:
        if gen != self._gen or self._released or not text:
            return
        # The pid comes only from the helper's report (the pid file), never from the log: a command of the
        # configuration could print a line that looks like the launcher's own pid line.
        for line in self._lines.feed(text):
            if self.state == State.STARTING and READY_PATTERN.search(line):
                if self.linux_pid:
                    self.mark_ready()
                else:
                    self._ready_seen = True
        self.output.emit(self.profile_id, text)

    def _on_report(self, gen: int, line: str) -> None:
        if gen != self._gen or self._released:
            return
        words = line.split()
        if words[:1] == ["rcl-pid"] and len(words) == 4 and words[1].isdigit() and words[2].isdigit() \
                and is_boot_id(words[3]):
            pid, start, boot = int(words[1]), words[2], words[3]
            if not self.linux_pid:
                self.linux_pid, self._linux_start, self.boot_id = pid, start, boot
                self._update_record(linux_pid=pid, linux_start=start, boot_id=boot)
            if self.linux_pid == pid:
                self._helper_fails = 0
                if self._ready_seen and self.state == State.STARTING:
                    self._ready_seen = False
                    self.mark_ready()
        elif words[:1] == ["rcl-pos"] and len(words) == 2 and words[1].isdigit():
            self._reader_from = int(words[1])
        elif words[:1] == ["rcl-end"] and len(words) == 2 and words[1] == self._token:
            self._end_seen = True

    def _on_helper_finished(self, gen: int, helper: Helper) -> None:
        if gen != self._gen or self._released or helper is not self._helper:
            return
        self._dispose_helper()
        if not self.active or self.checking:
            return
        if self._end_seen:
            if self._windows_exit() is None and (self._popen is not None or self._handle is not None):
                # The process has gone; its wsl.exe is about to end and gives the exit code (_poll_windows).
                self._end_timer.start(LATE_END_GRACE_MS)
                return
            self._server_ended()
            return
        # Ended without its end report (WSL restarted, wsl.exe killed, ...): that proves nothing. Check the
        # process itself, a little later each time it happens again, and stop following the log after a few.
        self._helper_fails += 1
        if self._helper_fails > HELPER_MAX_FAILS:
            if not self._no_helper:
                self._no_helper = True
                self._say(f"The log of the server could not be followed (its reader ended {HELPER_MAX_FAILS} "
                          f"times in a row). Whether it still runs is checked every "
                          f"{HELPER_POLL_MS // 1000} s; Stop still works.")
            self._retry_timer.start(HELPER_POLL_MS)
            return
        delay = HELPER_RETRY_FIRST_MS * (2 ** (self._helper_fails - 1))
        self._say(f"The log of the server is not followed any more; checking in {max(1, delay // 1000)} s "
                  "whether it still runs ...")
        self._retry_timer.start(delay)

    def _check_identity(self) -> None:
        """Is the server's process still there? Alive: follow its log again. Gone: it has ended. No answer
        (WSL busy or not running): keep everything as it is and ask again later. A server whose pid is not
        known yet is looked up through its pid file (written first thing by run.sh)."""
        if (self._released or not self.active or self.checking or self.profile is None or self._writing
                or self._identity_pending or not is_run_dir(self.run_dir)):
            return
        gen = self._gen
        script = build_check_script([(0, self.linux_pid, self._linux_start, self.boot_id, self.run_dir)])
        if self._helper is None:
            # Without a reader, the lines since the last one (why it ended) come with the answer.
            script += build_log_rest_script(self.run_dir, self._log_pos, self._first_tail, self._log_lines)
        cmd = wsl.run_bash(script, self.wsl_distro(), self.profile.user, timeout_ms=CHECK_TIMEOUT_MS,
                           parent=self)
        self._identity_pending = True
        cmd.finished.connect(lambda code, out, _err, gen=gen: self._on_identity(gen, code, out))

    def _on_identity(self, gen: int, code: int, out: str) -> None:
        if gen != self._gen:
            return
        self._identity_pending = False
        if self._released or not self.active or self.checking:
            return
        out, rest = split_log_rest(out)
        results = parse_check_output(out) if code == 0 else None
        result = results.get(0) if results else None
        if result is None:
            self._retry_later()
            return
        if result[0] != "alive":
            if not self.linux_pid and self._windows_exit() is None and (
                    self._popen is not None or self._handle is not None):
                # No pid file yet and its wsl.exe still runs: it is still starting. Its reader waits for the
                # pid file (without a reader: looked at again at the slow pace).
                if self._no_helper:
                    self._retry_timer.start(HELPER_POLL_MS)
                elif self._helper is None:
                    self._start_helper(self._first_tail)
                return
            if rest and self._helper is None:
                self.output.emit(self.profile_id, rest.replace("\x00", ""))
            self._server_ended()
            return
        self._retry_ms = RETRY_FIRST_MS
        _word, pid, start, boot = result
        if not self.linux_pid:
            self.linux_pid, self._linux_start, self.boot_id = pid, start, boot
            self._update_record(linux_pid=pid, linux_start=start, boot_id=boot)
        if self._windows_exit() is not None:
            # Its wsl.exe has ended but the server runs on: that exit code says nothing about how the server
            # ends later, so it is not kept.
            self._forget_windows_process()
        if self.state == State.STOPPING and self._stop_requested and self._stop_stage >= 4:
            # Every stop step is over (a check from elsewhere during Ctrl+C's grace time changes nothing).
            self._still_running_after_stop()
            return
        if self._ready_seen and self.state == State.STARTING:
            self._ready_seen = False
            self.mark_ready()
        if self._no_helper:
            self._retry_timer.start(HELPER_POLL_MS)
        elif self._helper is None:
            self._start_helper(self._first_tail)

    def _retry_later(self) -> None:
        self._say(f"WSL did not answer; asking again in {self._retry_ms // 1000} s.")
        self._retry_timer.start(self._retry_ms)
        self._retry_ms = min(RETRY_MAX_MS, self._retry_ms * 2)

    def _saved_start_is_over(self) -> bool:
        """For a record saved before its pid was known, whose check found no pid file: True when that can
        only mean the server is not running. Its wsl.exe may still be starting WSL (a cold start takes
        seconds) and write the pid file a moment later; then the answer must wait."""
        if not self.run_dir:
            return True   # never started: the run folder is saved before every start
        handle = open_windows_process(self._win_pid, self._win_created) if self._win_pid else None
        if handle is not None:
            try:
                ended = handle.poll() is not None
            except OSError:
                ended = False
            finally:
                handle.close()
            return ended
        if self._win_pid and self._win_created:
            return True   # its wsl.exe cannot be opened any more: it has ended
        # The launcher ended right after the start, before the wsl.exe's number was saved.
        return time.time() - self.started_at > PROVISIONAL_GRACE_S

    # -- the Windows process ------------------------------------------------
    def _windows_exit(self) -> int | None:
        if self._win_exit is not None:
            return self._win_exit
        proc = self._popen if self._popen is not None else self._handle
        if proc is None:
            return None
        try:
            code = proc.poll()
        except OSError:
            code = None
        if code is not None:
            code = int(code)
            # Popen gives the unsigned number. Qt's signals and is_crash() need the signed one, as the other
            # servers have it (-1 is wsl.exe's own failure, not a crash of ComfyUI).
            self._win_exit = code - (1 << 32) if code >= 1 << 31 else code
        return self._win_exit

    def _forget_windows_process(self) -> None:
        self._poll_timer.stop()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self._popen = None
        self._win_exit = None

    def _poll_windows(self) -> None:
        if self._released:
            self._poll_timer.stop()
            return
        if self._windows_exit() is None:
            return
        self._poll_timer.stop()
        if not self.active or self.checking:
            return
        if self._end_seen and self._helper is None:
            self._server_ended()
            return
        # wsl.exe has ended. That alone does not prove the server has (WSL may only have lost its Windows
        # side): give the helper time for its end report and the last log lines, then check the process.
        self._end_timer.start(EARLY_END_GRACE_MS if not self.linux_pid else LATE_END_GRACE_MS)

    def _on_end_timer(self) -> None:
        if self._end_seen:
            self._server_ended()
        else:
            self._check_identity()

    def _end_windows_process(self) -> None:
        proc = self._popen if self._popen is not None else self._handle
        if proc is None:
            return
        try:
            proc.terminate()
        except OSError:
            pass

    # -- ending -------------------------------------------------------------
    def _server_ended(self) -> None:
        if self._released or not self.active:
            return
        code = self._windows_exit()
        requested = self._stop_requested
        self._cleanup(drop_record=True)
        self.exit_code = code
        if requested:
            self._say("Stopped.")
            self._set_state(State.STOPPED)
        elif code == 0:
            self._say("ComfyUI exited.")
            self._set_state(State.STOPPED)
        elif code is None:
            # Not a crash restart: without an exit code nothing says it crashed.
            self._say("ComfyUI has ended (its exit code is not known).")
            self._set_state(State.FAILED)
            self.gone.emit(self.profile_id)
        else:
            self._say(f"ComfyUI ended unexpectedly (exit code {code}).")
            self._set_state(State.FAILED)

    def _cleanup(self, drop_record: bool) -> None:
        for timer in (self._stop_timer, self._poll_timer, self._end_timer, self._retry_timer):
            timer.stop()
        self._dispose_helper()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self._popen = None
        self.linux_pid = 0
        self._linux_start = ""
        self.boot_id = ""
        self.checking = False
        self._writing = False
        self._identity_pending = False
        if drop_record:
            self._drop_record()

    # -- stopping -----------------------------------------------------------
    def _identity_known(self) -> bool:
        return bool(self.linux_pid) and bool(self._linux_start) and is_boot_id(self.boot_id)

    def _begin_stop(self, force: bool) -> None:
        if self._writing:
            # The run folder is still being prepared: nothing has been started, but that step still works on
            # the run folder. Busy (STOPPING) until it has ended, so a new start cannot race it; then
            # _on_written drops the record and nothing is started.
            self._say("Stopping: nothing has been started yet; waiting for the run folder step to end ...")
            return
        if force:
            if self.linux_pid:
                self._signal("KILL")
            self._stop_stage = 3
            self._end_windows_process()
            self._stop_timer.start(_KILL_GRACE_MS)
            return
        if self.linux_pid:
            self._say("Stopping (Ctrl+C) ...")
            self._signal("INT")
            self._stop_timer.start(self._stop_timeout_ms)
        else:
            # ComfyUI has not started yet; ending wsl.exe ends the script (or, without one, the check finds
            # its process through the pid file).
            self._stop_stage = 3
            self._end_windows_process()
            self._stop_timer.start(_KILL_GRACE_MS)

    def _signal(self, name: str) -> None:
        """Send a signal to ComfyUI's process group, only if its pid, start time and WSL boot are still
        the ones it was started with (see build_detached_signal_script)."""
        if not self._identity_known() or self.profile is None:
            return
        script = build_detached_signal_script(self.linux_pid, self._linux_start, self.boot_id, name)
        wsl.run_bash(script, self.wsl_distro(), self.profile.user, timeout_ms=8000, parent=self)

    def _advance_stop(self) -> None:
        if self._released or self.state != State.STOPPING:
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
        elif self._stop_stage == 3:
            self._end_windows_process()
            self._stop_timer.start(STOP_CHECK_MS)
        else:
            # Still no end report: look for the process itself.
            self._check_identity()

    def _still_running_after_stop(self) -> None:
        """The last stop step is over and the process is still there: SIGKILL again (with all identity
        checks) and look again later, each time a little later. Force stop stays possible meanwhile."""
        delay = self._stop_recheck_ms
        self._stop_recheck_ms = min(RETRY_MAX_MS, delay * 2)
        self._say(f"Still running after the stop; sending SIGKILL again and checking again in "
                  f"{max(1, delay // 1000)} s.")
        self._signal("KILL")
        self._retry_timer.start(delay)

    # -- internals ----------------------------------------------------------
    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            self.state_changed.emit(self.profile_id)

    def _say(self, message: str) -> None:
        self.output.emit(self.profile_id, f"\n{LOG_PREFIX}{message}\n")


class ReattachChecker(QObject):
    """At launcher start: which of the re-attached servers still run.

    First ``wsl -l --running`` and ``wsl -l`` (neither starts WSL): a server whose distro is known not to
    run is gone. The running list is only trusted when every name in it is a registered distro.
    Then one short wsl.exe per distro and user checks each server's pid, start time and boot id. When the
    list of running distros is not known (wsl.exe failed or said something else), every server is checked
    anyway (that may start its distro). A record saved before its run folder was ready was never started
    (the folder is saved before every start): it is gone without asking WSL. A check that does not answer,
    or an answer that cannot be relied on yet, is asked again later, starting again with the list of running
    distros (a distro that has stopped meanwhile is not started by a check); its servers stay "checking".

    ``finished_group`` gives the names of the servers found gone in one answer (for one tray message)."""
    finished_group = Signal(list)

    def __init__(self, instances: list[DetachedInstance], parent: QObject | None = None):
        super().__init__(parent)
        self._instances = list(instances)
        self._retry_ms = RETRY_FIRST_MS
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._ask_running)
        self._asking = False
        self._inflight: set[tuple[str, str]] = set()

    def start(self) -> None:
        self._ask_running()

    def _waiting(self) -> list[DetachedInstance]:
        return [i for i in self._instances if i.checking and not i.released]

    def _again(self) -> None:
        if not self._timer.isActive():
            self._timer.start(self._retry_ms)
            self._retry_ms = min(RETRY_MAX_MS, self._retry_ms * 2)

    def _ask_running(self) -> None:
        if self._asking or not self._waiting():
            return
        self._asking = True
        answers: dict[str, set[str] | None] = {}

        def got(kind: str, code: int, out: str, cmd) -> None:
            answers[kind] = parse_running_distros(code, out, bool(getattr(cmd, "no_answer", False)))
            if len(answers) == 2:
                self._on_lists(answers["running"], answers["registered"])

        running = wsl.list_running(self)
        running.finished.connect(lambda code, out, _err, cmd=running: got("running", code, out, cmd))
        registered = wsl.list_registered(self)
        registered.finished.connect(lambda code, out, _err, cmd=registered: got("registered", code, out, cmd))

    def _on_lists(self, running: set[str] | None, registered: set[str] | None) -> None:
        self._asking = False
        running = trusted_running(running, registered)   # None: not known
        gone: list[str] = []
        groups: dict[tuple[str, str], list[DetachedInstance]] = {}
        again = False
        for inst in self._waiting():
            name = (inst.distro_name or (inst.profile.distro if inst.profile else "")).strip()
            never_started = not inst.run_dir
            distro_down = running is not None and (not running or (name and name.casefold() not in running))
            if never_started or distro_down:
                if inst.check_result(("gone",)):
                    gone.append(self._name(inst))
                else:
                    again = True   # its wsl.exe may still be starting the distro
                continue
            key = (inst.wsl_distro(), inst.profile.user)
            if key in self._inflight:
                continue
            groups.setdefault(key, []).append(inst)
        if gone:
            self.finished_group.emit(gone)
        for key, members in groups.items():
            self._check_group(key, members)
        if again:
            self._again()

    def _check_group(self, key: tuple[str, str], members: list[DetachedInstance]) -> None:
        members = [m for m in members if m.checking and not m.released]
        if not members:
            return
        entries = [(index, *m.check_entry()) for index, m in enumerate(members)]
        self._inflight.add(key)
        cmd = wsl.run_bash(build_check_script(entries), key[0], key[1], timeout_ms=CHECK_TIMEOUT_MS, parent=self)
        cmd.finished.connect(lambda code, out, _err, key=key, members=members:
                             self._on_group(key, members, code, out))

    def _on_group(self, key, members: list[DetachedInstance], code: int, out: str) -> None:
        self._inflight.discard(key)
        results = parse_check_output(out) if code == 0 else None
        if results is None or any(index not in results for index in range(len(members))):
            self._again()
            return
        gone = []
        again = False
        for index, inst in enumerate(members):
            if not inst.checking:
                continue
            if inst.check_result(results[index]):
                if results[index][0] != "alive":
                    gone.append(self._name(inst))
            else:
                again = True
        if gone:
            self.finished_group.emit(gone)
        if again:
            self._again()
        elif not self._waiting():
            self._retry_ms = RETRY_FIRST_MS

    @staticmethod
    def _name(inst: DetachedInstance) -> str:
        return inst.profile.name if inst.profile is not None else inst.profile_id


def reattach_instances(records: DetachedRecords, make: Callable[[str], DetachedInstance],
                       catalog_for: Callable[[Profile], Catalog | None], stop_timeout: int,
                       skip: Callable[[str], bool]) -> list[DetachedInstance]:
    """Make a checking DetachedInstance for each record (synchronously, so they count as busy before any
    command is served)."""
    made = []
    for profile_id, entry in list(records.servers.items()):
        if skip(profile_id):
            continue
        inst = make(profile_id)
        snapshot = Profile.from_dict(entry.get("profile") or {})
        snapshot.id = profile_id
        inst.attach(entry, catalog_for(snapshot), stop_timeout)
        made.append(inst)
    return made
