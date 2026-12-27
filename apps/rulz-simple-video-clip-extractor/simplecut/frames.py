"""Every frame of a clip as a PNG: the folder a clip gets, the size estimate, and the run that writes
one folder per clip, one clip after another (export.make_frames_job writes a single clip)."""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

from .cliplist import _file_stamp
from .export import ExportSettings, frames_file_re, make_frames_job
from .probe import VideoInfo

PNG_RATIO = 0.5   # a PNG is very roughly half of the raw RGB bytes (noisy or sharp footage: more)


def make_folder(path: str) -> str:
    """Create a folder that did not exist: `path`, or `path_1`, `path_2`, ... (the whole name counts,
    not an 'extension': clip names hold dots). Returns the folder made."""
    n = 0
    while True:
        p = path if n == 0 else f"{path}_{n}"
        try:
            os.makedirs(p)
            return p
        except FileExistsError:
            n += 1


def unique_dir(path: str) -> str:
    """The name make_folder would give, without creating it (for names shown before the work starts)."""
    p, n = path, 0
    while os.path.exists(p):
        n += 1
        p = f"{path}_{n}"
    return p


def remove_written(folder: str, stem: str) -> int:
    """Delete the PNGs a frames export wrote in `folder` (only names of its own pattern), then the
    folder when that leaves it empty. Anything else in it is left alone. Returns the files removed."""
    pat = frames_file_re(stem)
    n = 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    for name in names:
        if pat.fullmatch(name):
            try:
                os.remove(os.path.join(folder, name))
                n += 1
            except OSError:
                pass
    try:
        os.rmdir(folder)   # (fails, harmlessly, when something else is in it)
    except OSError:
        pass
    return n


def count_written(folder: str, stem: str) -> int:
    pat = frames_file_re(stem)
    try:
        return sum(1 for name in os.listdir(folder) if pat.fullmatch(name))
    except OSError:
        return 0


def frame_size(info: VideoInfo, s: ExportSettings) -> tuple[int, int]:
    """Size of the PNGs: the 'Scale to' size, else the crop, else the corrected frame, else the
    source frame with its own rotation flag and the chosen rotation."""
    if s.out_size:
        return s.out_size
    if s.crop:
        return s.crop[2], s.crop[3]
    if s.repair is not None:
        return s.repair.out_size
    w, h = info.width, info.height
    return (h, w) if (info.rotation + s.rotation) % 180 else (w, h)


def frame_count(info: VideoInfo, start: float, end: float) -> int:
    return max(round((end - start) * info.fps), 0)


def estimate_bytes(info: VideoInfo, start: float, end: float, s: ExportSettings) -> int:
    w, h = frame_size(info, s)
    return int(frame_count(info, start, end) * w * h * 3 * PNG_RATIO)


def fmt_bytes(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


@dataclass(eq=False)
class FramesItem:
    """One clip to write: its range, its picture settings and the name of its folder."""
    info: VideoInfo
    start: float
    end: float
    s: ExportSettings
    folder: str        # folder name (not a path): it is made inside the run's output folder


class FramesRun(QObject):
    """Writes the frames of several clips one after another, a folder each. A failed clip is
    reported at the end and the rest still run. Cancel stops the clip being written and removes its
    partial PNGs; clips already finished stay."""
    clip_started = Signal(str, int, int)   # folder name, number of this clip, clips in this run
    progress = Signal(float)               # of the clip being written, 0..1
    finished = Signal(int, int, bool)      # frames written, clips failed, cancelled

    def __init__(self, items: list[FramesItem], out_dir: str, parent=None):
        super().__init__(parent)
        self._queue: deque[FramesItem] = deque(items)
        self.total = len(items)
        self.out_dir = out_dir
        # (the files as they are now: one that is replaced while the run goes on would give other pictures)
        self._stamps = {it.info.path: _file_stamp(it.info.path) for it in items}
        self._job = None
        self._folder = ""
        self._stem = ""
        self._cancelling = False
        self._count = 0
        self.frames = 0               # written so far, in finished clips
        self.clips_saved = 0
        self.failed = 0
        self.first_failure = ""
        self.last_folder = ""         # of the last clip that was saved
        self.running = False

    def start(self):
        self.running = True
        self._next()

    def cancel(self):
        if not self.running:
            return
        self._cancelling = True
        self._queue.clear()
        if self._job is not None:
            self._job.cancel()

    def wait(self, msecs: int = 30000) -> bool:
        job = self._job
        return job.wait(msecs) if job is not None else True

    # ---- internals
    def _fail(self, message: str):
        self.failed += 1
        if not self.first_failure:
            self.first_failure = message

    def _next(self):
        while self._queue:
            it = self._queue.popleft()
            self._count += 1
            self._stem = os.path.splitext(os.path.basename(it.info.path))[0]
            self._folder = ""
            try:
                now = _file_stamp(it.info.path)
                if now is None:
                    raise ValueError("The source video is no longer there.")
                if now != self._stamps[it.info.path]:
                    raise ValueError("The source video was changed or replaced since the export was started.")
                self._folder = make_folder(os.path.join(self.out_dir, it.folder))
                self._job = make_frames_job(it.info, it.start, it.end, self._folder, self._stem, it.s, self)
            except Exception as err:  # noqa: BLE001 - whatever stops one clip must not stop the rest
                self._job = None
                if self._folder:
                    remove_written(self._folder, self._stem)
                self._fail(str(err) or type(err).__name__)
                continue
            self._job.progress.connect(self.progress)
            self._job.finished.connect(self._on_finished)
            self.clip_started.emit(os.path.basename(self._folder), self._count, self.total)
            self._job.start()
            return
        self._end(False)

    def _end(self, cancelled: bool):
        self.running = False
        self._cancelling = False
        self.finished.emit(self.frames, self.failed, cancelled)

    def _on_finished(self, ok: bool, log: str):
        job = self._job
        if job is None:
            return   # (a job reports once)
        self._job = None
        folder, stem = self._folder, self._stem
        n = count_written(folder, stem)
        cancelled = job.cancelled or self._cancelling
        if ok and n:
            # (also when Cancel came just after the last frame: the folder is whole, so it is kept)
            self.frames += n
            self.clips_saved += 1
            self.last_folder = folder
        elif cancelled:
            remove_written(folder, stem)
        else:
            remove_written(folder, stem)
            self._fail(f"{getattr(job, 'reason', '') or 'ffmpeg failed.'}\n\nCommand:\n{job.cmd_text}\n\nLog:\n{log}" if not ok
                       else "No frames were written for this range.")
        job.deleteLater()   # (a repair job holds the full-size remap tables)
        if cancelled:
            self._end(True)
        else:
            self._next()
