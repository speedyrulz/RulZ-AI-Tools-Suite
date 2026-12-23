"""Helpers for talking to WSL through ``wsl.exe``."""
from __future__ import annotations

import os
import re

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from .sysexe import WSL_EXE  # noqa: E402,F401 - the full System32 path, never a wsl.exe found on PATH


def base_args(distro: str = "", user: str = "") -> list[str]:
    args: list[str] = []
    if distro.strip():
        args += ["-d", distro.strip()]
    if user.strip():
        args += ["-u", user.strip()]
    return args


def bash_stdin_args(distro: str = "", user: str = "") -> list[str]:
    """Arguments that make bash read its script from stdin. ``--exec`` skips the
    login shell, so no quoting of the script through a second shell is needed."""
    return base_args(distro, user) + ["--exec", "bash", "-s"]


_BROKEN_PATH_ENTRY = re.compile(r"^[A-Za-z]:\s")   # for example "C: \"


def clean_windows_path(path: str) -> str:
    """Drop PATH entries that wsl.exe cannot translate.

    WSL hands the Windows PATH on to Linux and prints a warning such as
    "wsl: Failed to translate 'C: \\'" for every malformed entry, on every start.
    Stray quotes are removed and entries that are empty or broken are left out.
    Only the copy given to wsl.exe is changed, never the system setting.
    """
    kept = []
    for entry in path.split(";"):
        entry = entry.strip().replace('"', "").strip()
        if entry and not _BROKEN_PATH_ENTRY.match(entry):
            kept.append(entry)
    return ";".join(kept)


def environment() -> dict[str, str]:
    """The environment for a wsl.exe started with ``subprocess`` (a new dictionary each time)."""
    env = dict(os.environ)
    env["WSL_UTF8"] = "1"
    for name in list(env):
        if name.upper() == "PATH":
            env[name] = clean_windows_path(env[name])
    return env


def process_environment() -> QProcessEnvironment:
    env = QProcessEnvironment.systemEnvironment()
    env.insert("WSL_UTF8", "1")   # wsl.exe's own messages as UTF-8 instead of UTF-16
    for name in ("PATH", "Path"):
        if env.contains(name):
            env.insert(name, clean_windows_path(env.value(name)))
            break
    return env


def decode(data: bytes) -> str:
    """Decode output from wsl.exe. Its own messages can still be UTF-16 on old versions."""
    if data.count(b"\x00") > len(data) // 4:
        text = data.decode("utf-16-le", errors="replace").replace("\x00", "")
    else:
        text = data.decode("utf-8", errors="replace").replace("\x00", "")
    return text.lstrip("\ufeff")


class Command(QObject):
    """Run a short command and report its output once. Deletes itself when done.

    ``finished`` gives (exit code, stdout, stderr). The exit code is -1 when the
    program could not be started, crashed, or took longer than the timeout.
    ``no_answer`` is True (when ``finished`` is emitted) for all three: the program never ran, crashed, or
    did not end in time.

    A program killed for taking too long is waited for before this object is deleted: a running QProcess is
    never deleted (that blocks and warns). If it has not ended after KILL_WAIT_MS it is killed again, and so
    on; one that never ends keeps this object alive. ``ended`` is emitted once the process is really gone
    (right after ``finished`` when it already is); ``process_running`` tells whether it still runs.
    """
    KILL_WAIT_MS = 5000
    finished = Signal(int, str, str)
    ended = Signal()

    def __init__(self, program: str, args: list[str], stdin_text: str | None = None,
                 timeout_ms: int = 20000, parent: QObject | None = None,
                 environment: QProcessEnvironment | None = None, working_dir: str = ""):
        super().__init__(parent)
        self._done = False
        self._ended = False
        self.no_answer = False
        self._stdin = stdin_text
        self._proc = QProcess(self)
        # ``environment`` and ``working_dir``: for a program that is not wsl.exe (a Windows ComfyUI's Python).
        self._proc.setProcessEnvironment(environment if environment is not None else process_environment())
        if working_dir:
            self._proc.setWorkingDirectory(working_dir)
        self._proc.started.connect(self._on_started)
        self._proc.finished.connect(self._on_finished)
        self._proc.errorOccurred.connect(self._on_error)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timeout)
        self._timer.start(timeout_ms)
        # Started from the event loop, so the caller can connect to "finished"
        # first. A program that cannot be started reports that at once.
        if environment is not None:
            # A Windows program (not wsl.exe): started without the frozen launcher's DLL folder.
            QTimer.singleShot(0, self, lambda: self._start_clean(program, args))
        else:
            QTimer.singleShot(0, self, lambda: self._proc.start(program, args))

    def _start_clean(self, program: str, args: list[str]):
        from .winjob import bundle_dlls_cleared
        with bundle_dlls_cleared():
            self._proc.start(program, args)   # on Windows the child is created inside start()

    def _on_started(self):
        if self._stdin is not None:
            self._proc.write(self._stdin.encode("utf-8"))
        self._proc.closeWriteChannel()

    @property
    def done(self) -> bool:
        """``finished`` has been emitted."""
        return self._done

    @property
    def process_running(self) -> bool:
        return self._proc.state() != QProcess.ProcessState.NotRunning

    def _finish(self, code: int):
        if self._done:
            return
        self._done = True
        self._timer.stop()
        out = decode(self._proc.readAllStandardOutput().data())
        err = decode(self._proc.readAllStandardError().data())
        self.finished.emit(code, out, err)
        if not self.process_running:
            self._gone()
        else:
            # Killed after the timeout and not gone yet: deleted once it has ended (_on_finished).
            QTimer.singleShot(self.KILL_WAIT_MS, self, self._kill_again)

    def _kill_again(self):
        if self.process_running:
            self._proc.kill()
            QTimer.singleShot(self.KILL_WAIT_MS, self, self._kill_again)

    def _gone(self):
        if self._ended:
            return
        self._ended = True
        self.ended.emit()
        self.deleteLater()

    def _on_finished(self, code, status):
        if self._done:
            self._gone()   # the process killed after the timeout has ended now
            return
        if status != QProcess.ExitStatus.NormalExit:
            self.no_answer = True   # crashed: says nothing about what it was asked
        self._finish(code if status == QProcess.ExitStatus.NormalExit else -1)

    def _on_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.no_answer = True
            self._finish(-1)

    def _on_timeout(self):
        if self._done:
            return
        self.no_answer = True
        self._proc.kill()
        self._finish(-1)


def run_bash(script: str, distro: str = "", user: str = "", timeout_ms: int = 20000,
             parent: QObject | None = None) -> Command:
    """Run a bash script inside WSL (sent over stdin)."""
    return Command(WSL_EXE, bash_stdin_args(distro, user), script, timeout_ms, parent)


def list_distros(parent: QObject | None = None) -> Command:
    """``wsl -l -q``: one installed distro name per line."""
    return Command(WSL_EXE, ["-l", "-q"], None, 10000, parent)


def list_registered(parent: QObject | None = None) -> Command:
    """``wsl -l -q`` for the re-attach check: every registered distro (asking does not start WSL). Its own
    function (not ``list_distros``), so the window's use of that one stays separate."""
    return Command(WSL_EXE, ["-l", "-q"], None, 15000, parent)


def list_running(parent: QObject | None = None) -> Command:
    """``wsl -l --running -q``: the distros that run now. Asking does not start WSL."""
    return Command(WSL_EXE, ["-l", "--running", "-q"], None, 15000, parent)


def parse_distros(text: str) -> list[str]:
    names = (line.replace("\ufeff", "").strip() for line in text.splitlines())
    return [name for name in names if name]
