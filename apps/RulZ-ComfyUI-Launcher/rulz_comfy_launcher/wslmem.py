"""How much RAM the WSL machine has available, read from ``/proc/meminfo``.

All WSL 2 distros share one virtual machine, so the numbers from any distro are the
whole machine's. A ``wsl.exe`` call starts WSL when it is not running and keeps it
awake while the call lives, so the launcher never polls with a new ``wsl.exe``: the
monitor runs ONE long-lived reader, and the window starts it only while an instance
is active. ``read_once`` is the single blocking reading for the check right before a
server starts, where waking WSL is fine anyway.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

from PySide6.QtCore import QObject, QProcess, Signal

from . import wsl

_KB_PER_GB = 1024 * 1024
END_MARKER = "__RULZ_MEM_END__"


@dataclass(frozen=True)
class MemInfo:
    total_kb: int
    available_kb: int

    @property
    def total_gb(self) -> float:
        return self.total_kb / _KB_PER_GB

    @property
    def available_gb(self) -> float:
        return self.available_kb / _KB_PER_GB

    @property
    def available_percent(self) -> float:
        if self.total_kb <= 0:
            return 0.0
        return 100.0 * self.available_kb / self.total_kb

    def text(self) -> str:
        return f"{self.available_gb:.1f} / {self.total_gb:.1f} GB free"


def parse_meminfo(text: str) -> MemInfo | None:
    """Read MemTotal and MemAvailable (both in kB) from /proc/meminfo text.

    Returns None unless both are present and sensible; other lines are ignored.
    """
    found: dict[str, int] = {}
    for line in text.splitlines():
        name, sep, rest = line.partition(":")
        name = name.strip()
        if not sep or name not in ("MemTotal", "MemAvailable"):
            continue
        parts = rest.split()
        if not parts:
            continue
        try:
            found[name] = int(parts[0])
        except ValueError:
            continue
    total, available = found.get("MemTotal"), found.get("MemAvailable")
    if total is None or available is None or total <= 0 or available < 0:
        return None
    return MemInfo(total_kb=total, available_kb=available)


def is_low(info: MemInfo | None, warn_percent: int) -> bool:
    """True when less than ``warn_percent`` of the RAM is available."""
    if info is None:
        return False
    return info.available_percent < warn_percent


class MemStream:
    """Turns raw reader output into MemInfo values, however the chunks are split.

    The reader prints the two meminfo lines and an end marker per reading; a reading
    counts once its marker has arrived, so a half-received block is never used.
    """

    def __init__(self) -> None:
        self._buffer = b""
        self._block: list[str] = []

    def feed(self, data: bytes) -> list[MemInfo]:
        self._buffer += data
        *lines, self._buffer = self._buffer.split(b"\n")
        readings: list[MemInfo] = []
        for raw in lines:
            line = wsl.decode(raw).strip()
            if not line:
                continue
            if line == END_MARKER:
                info = parse_meminfo("\n".join(self._block))
                self._block = []
                if info is not None:
                    readings.append(info)
            else:
                self._block.append(line)
        return readings


def _script(interval_seconds: int) -> str:
    # The whole loop is one compound command, so bash has read all of it before the
    # script's stdin is closed. grep keeps the output to two short lines.
    interval = max(1, int(interval_seconds))
    return (
        "while :; do\n"
        "  grep -E '^(MemTotal|MemAvailable):' /proc/meminfo\n"
        f"  echo {END_MARKER}\n"
        f"  sleep {interval}\n"
        "done\n"
    )


class WslMemoryMonitor(QObject):
    """Keeps one ``wsl.exe`` reader running and reports each reading.

    ``updated`` carries a MemInfo. ``unavailable`` carries a reason when the reader
    cannot start or ends without being asked to.
    """
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds: int = 5, parent: QObject | None = None):
        super().__init__(parent)
        self._job = job
        self._interval = max(1, int(interval_seconds))
        self._proc: QProcess | None = None
        self._stream = MemStream()
        self._last: MemInfo | None = None
        self._last_at = 0.0                  # time.monotonic() of ``_last``
        self._retired: list[QProcess] = []   # killed readers waiting to be reported gone

    @property
    def running(self) -> bool:
        return self._proc is not None

    @property
    def last(self) -> MemInfo | None:
        """The newest reading of the CURRENT run, or None when stopped or nothing has arrived yet.

        After ``stop()`` the old reading is no longer a valid current one (the machine may have
        changed since), so decisions use this; ``last_seen`` is only for showing in the bar.
        """
        return self._last if self._proc is not None else None

    @property
    def last_seen(self) -> MemInfo | None:
        """The newest reading ever received, kept after ``stop()`` for display only."""
        return self._last

    @property
    def last_age(self) -> float | None:
        """Seconds since ``last`` arrived, or None when there is no current reading."""
        if self._proc is None or self._last is None:
            return None
        return time.monotonic() - self._last_at

    def start(self, distro: str = "", user: str = "") -> None:
        if self._proc is not None:
            return
        self._last = None                    # a reading from an earlier run is not a current one
        proc = QProcess(self)
        proc.setProcessEnvironment(wsl.process_environment())
        proc.readyReadStandardOutput.connect(self._on_output)
        # Bound methods only (they find the process through sender()): a lambda that holds
        # the monitor and the process together makes a reference cycle that aborts on collection.
        proc.started.connect(self._on_started)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._proc = proc
        self._stream = MemStream()
        proc.start(wsl.WSL_EXE, wsl.bash_stdin_args(distro, user))

    def stop(self) -> None:
        """End the reader now. Nothing waits: the process object is freed when it is gone."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.state() == QProcess.ProcessState.NotRunning:
            proc.deleteLater()
            return
        # Freed only once Windows reports it gone; deleting a running QProcess aborts.
        self._retired.append(proc)
        proc.closeWriteChannel()
        proc.kill()

    def _release(self, proc: QProcess) -> bool:
        """Free a killed reader once it is gone. True when ``proc`` was one of those."""
        if proc not in self._retired:
            return False
        self._retired.remove(proc)
        proc.deleteLater()
        return True

    # -- process events -----------------------------------------------------
    def _on_started(self) -> None:
        proc = self.sender()
        if proc is None or proc is not self._proc:
            return
        if self._job is not None:
            self._job.assign(proc.processId())
        proc.write(_script(self._interval).encode("utf-8"))
        proc.closeWriteChannel()

    def _on_output(self) -> None:
        proc = self._proc
        if proc is None:
            return
        for info in self._stream.feed(proc.readAllStandardOutput().data()):
            self._last = info
            self._last_at = time.monotonic()
            self.updated.emit(info)

    def _on_error(self, error) -> None:
        proc = self.sender()
        if error != QProcess.ProcessError.FailedToStart or proc is None:
            return
        if not self._release(proc) and proc is self._proc:
            self._end(proc, "wsl.exe could not be started")

    def _on_finished(self, *_args) -> None:
        proc = self.sender()
        if proc is None:
            return
        if not self._release(proc) and proc is self._proc:
            self._end(proc, "The WSL memory reader ended")

    def _end(self, proc: QProcess, reason: str) -> None:
        self._proc = None
        proc.deleteLater()
        self.unavailable.emit(reason)


def read_once(distro: str = "", user: str = "", timeout_seconds: float = 5.0) -> MemInfo | None:
    """One blocking reading of the WSL machine's memory; None on timeout or any error.

    Blocks the caller for up to ``timeout_seconds`` (accepted for the check right
    before a server starts). It starts WSL if it is not running.
    """
    env = dict(os.environ)
    env["WSL_UTF8"] = "1"
    for name in ("PATH", "Path"):
        if name in env:
            env[name] = wsl.clean_windows_path(env[name])
            break
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run(
            [wsl.WSL_EXE, *wsl.base_args(distro, user), "--exec", "cat", "/proc/meminfo"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_seconds, env=env, **kwargs)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if done.returncode != 0:
        return None
    return parse_meminfo(wsl.decode(done.stdout))
