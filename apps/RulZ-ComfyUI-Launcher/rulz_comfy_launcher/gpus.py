"""Live list of NVIDIA GPUs, read from the Windows ``nvidia-smi``.

The Windows tool is used (not the one inside WSL) so that looking at GPUs never
starts WSL. Cards are identified by UUID, which is the same on both sides; the
launch script turns UUIDs into WSL's own device numbers at start time.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from .sysexe import system_exe

_QUERY = "index,uuid,name,pci.bus_id,memory.used,memory.total,utilization.gpu,temperature.gpu"


def without_vendor(name: str) -> str:
    """"NVIDIA GeForce RTX 4090" as "RTX 4090"."""
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


@dataclass(frozen=True)
class GpuInfo:
    index: int            # nvidia-smi index (PCI bus order)
    uuid: str
    name: str
    bus_id: str = ""
    memory_used: int = 0  # MiB
    memory_total: int = 0  # MiB
    utilization: int = 0  # percent
    temperature: int = 0  # degrees C

    @property
    def short_name(self) -> str:
        return without_vendor(self.name)

    @property
    def memory_text(self) -> str:
        return f"{self.memory_used / 1024:.1f} / {self.memory_total / 1024:.1f} GB"


def _to_int(text: str) -> int:
    try:
        return int(float(text))
    except ValueError:
        return 0   # "[N/A]" and similar


def parse_gpu_line(line: str) -> GpuInfo | None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8 or not parts[1].startswith("GPU-"):
        return None
    try:
        index = int(parts[0])
    except ValueError:
        return None
    return GpuInfo(index=index, uuid=parts[1], name=parts[2], bus_id=parts[3],
                   memory_used=_to_int(parts[4]), memory_total=_to_int(parts[5]),
                   utilization=_to_int(parts[6]), temperature=_to_int(parts[7]))


def _free_mib(gpu: GpuInfo) -> int:
    return max(0, gpu.memory_total - gpu.memory_used)


def pick_least_used(gpus: list[GpuInfo], allowed_uuids: list[str],
                    taken_uuids: set[str]) -> tuple[GpuInfo | None, str]:
    """The card with the most free memory that no server of this launcher uses.

    ``allowed_uuids`` limits the choice (empty = every card). When every
    candidate is taken, the one with the most free memory is returned anyway and
    the reason says so; the caller then shows the usual same-GPU warning.
    Returns ``(card, one-line reason for the log)``.
    """
    allowed = set(allowed_uuids)
    candidates = [g for g in gpus if not allowed or g.uuid in allowed]
    if not candidates:
        if allowed:
            return None, "None of the allowed GPUs was found, so no card could be picked."
        return None, "No GPU readings are available, so no card could be picked."
    free = [g for g in candidates if g.uuid not in taken_uuids]
    pool = free or candidates
    best = min(pool, key=lambda g: (-_free_mib(g), g.index))
    gb = _free_mib(best) / 1024
    label = f"GPU {best.index} ({best.name}): {gb:.1f} GB free"
    if free:
        return best, f"Picked {label}, the most of the free cards."
    return best, f"Every allowed card is already used by this launcher; picked {label}, the most."


def find_nvidia_smi() -> str:
    if sys.platform != "win32":
        return shutil.which("nvidia-smi") or ""
    # Windows' own folder first: a lookup by name finds an nvidia-smi.exe planted in the working folder.
    fixed = system_exe("nvidia-smi.exe")
    if os.path.isabs(fixed):
        return fixed
    found = shutil.which("nvidia-smi")
    if found and os.path.isabs(found):   # one from the working folder comes back as .\\nvidia-smi.exe
        return found
    # Where drivers before about 2020 put it.
    old = os.path.join(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files",
                       "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")
    return old if os.path.isfile(old) else ""


def read_once(timeout_seconds: float = 5.0) -> list[GpuInfo] | None:
    """One blocking reading of every card, in the monitor's format; None when it cannot be read.

    For a start nobody is watching while the monitor is stopped (in the tray its readings are old).
    Blocks the caller for up to ``timeout_seconds``.
    """
    exe = find_nvidia_smi()
    if not exe:
        return None
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run([exe, f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_seconds, **kwargs)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if done.returncode != 0:
        return None
    found: dict[str, GpuInfo] = {}
    for line in done.stdout.decode("utf-8", errors="replace").splitlines():
        info = parse_gpu_line(line)
        if info is not None:
            found[info.uuid] = info
    return sorted(found.values(), key=lambda g: g.index)


class GpuMonitor(QObject):
    """Keeps one ``nvidia-smi --loop`` process running and reports each update."""
    updated = Signal()

    def __init__(self, job=None, interval_seconds: int = 2, parent: QObject | None = None):
        super().__init__(parent)
        self._job = job
        self._interval = interval_seconds
        self._exe = find_nvidia_smi()
        self._gpus: dict[str, GpuInfo] = {}
        self._buffer = b""
        self._reading: list[GpuInfo] = []   # the cards of the reading that is coming in
        self._proc: QProcess | None = None
        self._wanted = False
        self._failed_runs = 0   # processes in a row that ended without reading a card
        self._restart = QTimer(self)
        self._restart.setSingleShot(True)
        self._restart.timeout.connect(self._start_process)

    @property
    def available(self) -> bool:
        return bool(self._exe)

    def gpus(self) -> list[GpuInfo]:
        return sorted(self._gpus.values(), key=lambda g: g.index)

    def index_by_uuid(self) -> dict[str, int]:
        return {g.uuid: g.index for g in self._gpus.values()}

    def start(self):
        self._wanted = True
        if self._proc is None:
            self._start_process()

    def stop(self):
        self._wanted = False
        self._restart.stop()
        if self._proc is not None:
            proc, self._proc = self._proc, None
            proc.readyReadStandardOutput.disconnect(self._on_output)
            proc.finished.disconnect(self._on_finished)
            proc.kill()
            proc.waitForFinished(200)   # kill is immediate; a short wait avoids "destroyed while running"
            proc.deleteLater()

    def _start_process(self):
        if not self._wanted or not self._exe or self._proc is not None:
            return
        proc = QProcess(self)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        if self._job is not None:
            proc.started.connect(lambda p=proc: self._job.assign(p.processId()))
        self._proc = proc
        self._buffer = b""
        self._reading = []
        proc.start(self._exe, [f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits",
                               f"--loop={self._interval}"])

    def _on_output(self):
        if self._proc is None:
            return
        self._buffer += self._proc.readAllStandardOutput().data()
        *lines, self._buffer = self._buffer.split(b"\n")
        changed = False
        for raw in lines:
            info = parse_gpu_line(raw.decode("utf-8", errors="replace"))
            if info is None:
                continue
            self._failed_runs = 0
            # One line per card, in index order: a line that does not go up starts the next reading, and a
            # card that was not in the finished one is gone.
            if self._reading and info.index <= self._reading[-1].index:
                listed = {g.uuid for g in self._reading}
                self._reading = []
                for uuid in [u for u in self._gpus if u not in listed and u != info.uuid]:
                    del self._gpus[uuid]
                    changed = True
            self._reading.append(info)
            if self._gpus.get(info.uuid) != info:
                self._gpus[info.uuid] = info
                changed = True
        if changed:
            self.updated.emit()

    def _on_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._on_finished()

    def _on_finished(self, *_):
        if self._proc is not None:
            self._proc.deleteLater()
            self._proc = None
        self._failed_runs += 1
        if self._failed_runs >= 2 and self._gpus:
            # The run after this one gave nothing either (the driver crashed, the card is gone): old numbers
            # must not look live, nor choose the card of a start.
            self._gpus = {}
            self.updated.emit()
        if self._wanted:
            self._restart.start(5000)
