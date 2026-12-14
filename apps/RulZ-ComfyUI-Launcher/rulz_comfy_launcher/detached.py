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

Only the identity of the Linux process (pid, start time, boot id) decides whether a server still runs.
A helper that ends without its end marker proves nothing; then the identity is checked again, and while WSL
does not answer, the server keeps its state and the check is retried.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import time
from typing import Callable

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from . import winproc, wsl
from .command import (LOG_PREFIX, PID_PATTERN, READY_PATTERN, build_detached_signal_script, instance_url,
                      is_boot_id, launch_signature)
from .detachedrun import (DetachedRecords, build_check_script, build_helper_script, build_run_script,
                          build_write_script, is_run_dir, parse_check_output, parse_running_distros,
                          parse_write_output)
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


def _neutral_folder() -> str | None:
    """A working folder for the detached wsl.exe that is not the app's folder (that folder would stay in
    use while the server runs): System32, else the temp folder."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    for folder in (os.path.join(root, "System32"), os.environ.get("TEMP") or ""):
        if folder and os.path.isdir(folder):
            return folder
    return None


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["WSL_UTF8"] = "1"
    for name in list(env):
        if name.upper() == "PATH":
            env[name] = wsl.clean_windows_path(env[name])
    return env


def spawn(args: list[str], creationflags: int):
    """Start the detached wsl.exe (a module function, so tests can replace it)."""
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=creationflags, cwd=_neutral_folder(),
                            env=_environment(), close_fds=True)


def open_windows_process(pid: int, created: int | None):
    """The detached wsl.exe of an earlier launcher, opened again by its number (None when it is not the same
    process any more). A module function, so tests can replace it."""
    return winproc.ProcessHandle.open(pid, created)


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

    def _on_started(self):
        if self._stopped:
            self._proc.kill()
            return
        if self._job is not None:
            self._job.assign(self._proc.processId())
        self._proc.write(self._script.encode("utf-8"))
        self._proc.closeWriteChannel()

    def _on_stdout(self):
        text = self._stream.decode(self._proc.readAllStandardOutput().data()).replace("\x00", "")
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

    def _on_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finish()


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
        self._log_lines = int(log_lines)
        self._gen = 0                  # each run (and each re-attach) has its own number
        self._popen = None             # the detached wsl.exe started here
        self._handle = None            # ... or the one of an earlier launcher, opened again
        self._win_pid = 0
        self._win_created: int | None = None
        self._win_exit: int | None = None
        self._helper: Helper | None = None
        self._token = ""
        self._end_seen = False
        self._seen_output = False
        self._released = False
        self._stream = TextStream()
        self._lines = LineSplitter()
        self._stop_requested = False
        self._stop_stage = 0
        self._stop_timeout_ms = 10000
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
        self._end_timer.timeout.connect(self._server_ended)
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
            script = build_run_script(self.profile, catalog)
        except ValueError as exc:
            return self._fail_start(f"ERROR: the launch script could not be made ({exc}).")
        self._set_state(State.STARTING)
        where = self.profile.distro or "the default WSL distro"
        self._say(f"Starting '{self.profile.name}' in {where}. It keeps running when the launcher closes.")
        # The record first: a launcher that crashes from here on leaves it behind for the next one.
        if not self._save_record(self._entry()):
            return self._fail_start("ERROR: the list of servers that keep running could not be saved "
                                    f"({self._records.save_error}), so the server was not started.")
        gen = self._gen
        cmd = wsl.run_bash(build_write_script(self.profile.id, script), self.profile.distro, self.profile.user,
                           timeout_ms=WRITE_TIMEOUT_MS, parent=self)
        cmd.finished.connect(lambda code, out, err, gen=gen: self._on_written(gen, code, out, err))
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

    def check_result(self, result: tuple) -> None:
        """The answer of the re-attach check: ("alive", pid, start, boot) or ("gone",)."""
        if not self.checking or self._released:
            return
        if result and result[0] == "alive":
            self.checking = False
            _word, self.linux_pid, self._linux_start, self.boot_id = result
            self._update_record(linux_pid=self.linux_pid, linux_start=self._linux_start, boot_id=self.boot_id)
            self._handle = open_windows_process(self._win_pid, self._win_created)
            if self._handle is not None:
                self._poll_timer.start()
            name = self.profile.name if self.profile else "The server"
            self._start_helper(self._log_lines)
            if self._stop_requested:
                # Stop was pressed while it was being checked.
                self._begin_stop(force=self._force_pending)
                return
            self._say(f"'{name}' kept running while the launcher was closed. It is watched again.")
            self._set_state(State.RUNNING)
            return
        name = self.profile.name if self.profile else "The server"
        self._say(f"'{name}' was not running any more when the launcher started.")
        requested = self._stop_requested
        self._cleanup(drop_record=True)
        self.exit_code = None
        if requested:
            self._say("Stopped.")
        self._set_state(State.STOPPED)

    def stop(self) -> None:
        """Ask ComfyUI to stop. Escalates by itself if it does not."""
        if self.state not in (State.STARTING, State.RUNNING):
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
        if not self.active:
            return
        self._stop_requested = True
        if self.state in (State.STARTING, State.RUNNING):
            self._set_state(State.STOPPING)
        if self.checking:
            self._force_pending = True
            return
        self._begin_stop(force=True)

    def mark_ready(self) -> None:
        if self.state == State.STARTING and not self.checking and self.linux_pid:
            self._set_state(State.RUNNING)
            self.ready.emit(self.profile_id)

    def release(self) -> None:
        """The launcher exits and leaves this server running: stop watching it, keep its record."""
        self._released = True
        for timer in (self._stop_timer, self._poll_timer, self._end_timer, self._retry_timer):
            timer.stop()
        helper, self._helper = self._helper, None
        if helper is not None:
            helper.stop()
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    # -- starting -----------------------------------------------------------
    def _new_run(self) -> None:
        self._gen += 1
        self._cleanup(drop_record=False)
        self._stop_requested = False
        self._stop_stage = 0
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
        self._seen_output = False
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
        except OSError:
            return False

    def _update_record(self, **fields) -> None:
        if self._records is None or self.profile_id not in self._records.servers:
            return
        try:
            self._records.update(self.profile_id, **fields)
        except OSError as exc:
            self._say(f"Note: the list of servers that keep running could not be saved ({exc}).")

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
        if self._stop_requested:
            self._cleanup(drop_record=True)
            self._say("Stopped.")
            self._set_state(State.STOPPED)
            return
        folder, distro = parse_write_output(out)
        if code != 0 or not folder:
            detail = (err or out).strip().splitlines()[-1:] or [""]
            self._fail_start(f"ERROR: the run folder inside WSL could not be prepared (exit code {code}). "
                             f"{detail[0]}".rstrip())
            return
        self.run_dir = folder
        self.distro_name = distro or self.profile.distro
        self._update_record(run_dir=self.run_dir, distro_name=self.distro_name)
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
    def _start_helper(self, tail_lines: int | None) -> None:
        if self._released or self.profile is None or not is_run_dir(self.run_dir):
            return
        if self._helper is not None:
            self._helper.stop()
        self._token = secrets.token_hex(8)
        self._end_seen = False
        script = build_helper_script(self.run_dir, self._token, tail_lines, self.linux_pid, self._linux_start,
                                     self.boot_id)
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
        self._seen_output = True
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

    def _on_report(self, gen: int, line: str) -> None:
        if gen != self._gen or self._released:
            return
        words = line.split()
        if words[:1] == ["rcl-pid"] and len(words) == 4 and words[1].isdigit() and words[2].isdigit() \
                and is_boot_id(words[3]):
            pid, start, boot = int(words[1]), words[2], words[3]
            if not self.linux_pid or (self.linux_pid == pid and not self.boot_id):
                self.linux_pid, self._linux_start = pid, start
            if self.linux_pid == pid:
                self.boot_id = boot
                self._update_record(linux_pid=pid, linux_start=start, boot_id=boot)
        elif words[:1] == ["rcl-end"] and len(words) == 2 and words[1] == self._token:
            self._end_seen = True

    def _on_helper_finished(self, gen: int, helper: Helper) -> None:
        if gen != self._gen or self._released or helper is not self._helper:
            return
        self._helper = None
        helper.deleteLater()
        if not self.active or self.checking:
            return
        if self._end_seen and self._windows_exit() is None and (self._popen is not None or self._handle is not None):
            # The process has gone; its wsl.exe is about to end and gives the exit code (see _poll_windows).
            self._end_timer.start(LATE_END_GRACE_MS)
            return
        if self._end_seen or self._windows_exit() is not None:
            self._server_ended()
            return
        # Ended without its end report (WSL restarted, wsl.exe killed, ...): that proves nothing.
        self._say("The log of the server is not followed any more; checking whether it still runs ...")
        self._check_identity()

    def _check_identity(self) -> None:
        """Is the server's process still there? Alive: follow its log again. Gone: it has ended. No answer
        (WSL busy or not running): keep everything as it is and ask again later."""
        if self._released or not self.active or self.checking or self.profile is None:
            return
        if not self.linux_pid:
            if self._windows_exit() is not None:
                self._server_ended()
            elif self._popen is not None or self._handle is not None:
                self._start_helper(0 if self._seen_output else None)
            else:
                self._retry_later()
            return
        gen = self._gen
        script = build_check_script([(0, self.linux_pid, self._linux_start, self.boot_id, self.run_dir)])
        cmd = wsl.run_bash(script, self.wsl_distro(), self.profile.user, timeout_ms=CHECK_TIMEOUT_MS,
                           parent=self)
        cmd.finished.connect(lambda code, out, _err, gen=gen: self._on_identity(gen, code, out))

    def _on_identity(self, gen: int, code: int, out: str) -> None:
        if gen != self._gen or self._released or not self.active:
            return
        results = parse_check_output(out) if code == 0 else None
        result = results.get(0) if results else None
        if result is None:
            self._retry_later()
            return
        self._retry_ms = RETRY_FIRST_MS
        if result[0] == "alive":
            if self._helper is None:
                self._start_helper(0)
        else:
            self._server_ended()

    def _retry_later(self) -> None:
        self._say(f"WSL did not answer; asking again in {self._retry_ms // 1000} s.")
        self._retry_timer.start(self._retry_ms)
        self._retry_ms = min(RETRY_MAX_MS, self._retry_ms * 2)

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
            self._win_exit = int(code)
        return self._win_exit

    def _poll_windows(self) -> None:
        if self._released:
            self._poll_timer.stop()
            return
        if self._windows_exit() is None:
            return
        self._poll_timer.stop()
        if not self.active:
            return
        if self._end_seen and self._helper is None:
            self._server_ended()
            return
        # wsl.exe has ended, so its Linux side has ended too. The helper reports the end of a server whose
        # pid it knows; one that never got that far (a start check failed) only needs its last log lines.
        self._end_timer.start(EARLY_END_GRACE_MS if not self.linux_pid else LATE_END_GRACE_MS)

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
        helper, self._helper = self._helper, None
        if helper is not None:
            helper.stop()
            helper.deleteLater()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self._popen = None
        self.linux_pid = 0
        self._linux_start = ""
        self.boot_id = ""
        self.checking = False
        if drop_record:
            self._drop_record()

    # -- stopping -----------------------------------------------------------
    def _begin_stop(self, force: bool) -> None:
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
        elif self._popen is not None or self._handle is not None:
            # ComfyUI has not started yet; ending wsl.exe ends the script.
            self._stop_stage = 3
            self._end_windows_process()
            self._stop_timer.start(_KILL_GRACE_MS)
        # Otherwise the run folder is still being prepared: the start ends there (_on_written).

    def _signal(self, name: str) -> None:
        """Send a signal to ComfyUI's process group, only if its pid, start time and WSL boot are still
        the ones it was started with (see build_detached_signal_script)."""
        if not self.linux_pid or not self._linux_start or not is_boot_id(self.boot_id) or self.profile is None:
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

    # -- internals ----------------------------------------------------------
    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            self.state_changed.emit(self.profile_id)

    def _say(self, message: str) -> None:
        self.output.emit(self.profile_id, f"\n{LOG_PREFIX}{message}\n")


class ReattachChecker(QObject):
    """At launcher start: which of the re-attached servers still run.

    First ``wsl -l --running`` (it does not start WSL): a server whose distro is not running is gone. Then
    one short wsl.exe per distro and user checks each server's pid, start time and boot id. A distro that
    does not answer is asked again later; its servers stay "checking" meanwhile.

    ``finished_group`` gives the names of the servers found gone in one answer (for one tray message)."""
    finished_group = Signal(list)

    def __init__(self, instances: list[DetachedInstance], parent: QObject | None = None):
        super().__init__(parent)
        self._instances = list(instances)
        self._retry_ms = RETRY_FIRST_MS
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._ask_running)
        self._group_retry: dict[tuple[str, str], int] = {}

    def start(self) -> None:
        self._ask_running()

    def _waiting(self) -> list[DetachedInstance]:
        return [i for i in self._instances if i.checking and not i._released]

    def _ask_running(self) -> None:
        if not self._waiting():
            return
        cmd = wsl.list_running(self)
        cmd.finished.connect(lambda code, out, err, cmd=cmd:
                             self._on_running(code, out, err, bool(getattr(cmd, "no_answer", False))))

    def _on_running(self, code: int, out: str, _err: str, no_answer: bool = False) -> None:
        waiting = self._waiting()
        running = parse_running_distros(code, out, no_answer)
        if running is None:
            self._timer.start(self._retry_ms)
            self._retry_ms = min(RETRY_MAX_MS, self._retry_ms * 2)
            return
        gone: list[str] = []
        groups: dict[tuple[str, str], list[DetachedInstance]] = {}
        for inst in waiting:
            name = (inst.distro_name or (inst.profile.distro if inst.profile else "")).strip()
            # A record without the distro's name (made before the run folder was ready) is checked when
            # any distro runs; with none running it is gone.
            if (name and name.casefold() not in running) or not running:
                gone.append(self._name(inst))
                inst.check_result(("gone",))
                continue
            key = (inst.wsl_distro(), inst.profile.user)
            groups.setdefault(key, []).append(inst)
        if gone:
            self.finished_group.emit(gone)
        for key, members in groups.items():
            self._check_group(key, members)

    def _check_group(self, key: tuple[str, str], members: list[DetachedInstance]) -> None:
        members = [m for m in members if m.checking and not m._released]
        if not members:
            return
        entries = [(index, *m.check_entry()) for index, m in enumerate(members)]
        cmd = wsl.run_bash(build_check_script(entries), key[0], key[1], timeout_ms=CHECK_TIMEOUT_MS, parent=self)
        cmd.finished.connect(lambda code, out, _err, key=key, members=members:
                             self._on_group(key, members, code, out))

    def _on_group(self, key, members: list[DetachedInstance], code: int, out: str) -> None:
        results = parse_check_output(out) if code == 0 else None
        if results is None or any(index not in results for index in range(len(members))):
            delay = self._group_retry.get(key, RETRY_FIRST_MS)
            self._group_retry[key] = min(RETRY_MAX_MS, delay * 2)
            QTimer.singleShot(delay, self, lambda key=key, members=members: self._check_group(key, members))
            return
        self._group_retry.pop(key, None)
        gone = []
        for index, inst in enumerate(members):
            if not inst.checking:
                continue
            if results[index][0] != "alive":
                gone.append(self._name(inst))
            inst.check_result(results[index])
        if gone:
            self.finished_group.emit(gone)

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
