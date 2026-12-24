"""A background run that makes a file per clip, one clip after another, and never replaces or loses a file:
the names it writes under, and FilesRun, which the dataset export (dataset.py) and the sound files (sound.py)
are built on."""
from __future__ import annotations

import os
import time
from collections import deque

from PySide6.QtCore import QObject, Signal

from .cliplist import _file_stamp
from .export import unique_path

PARTIAL_EXT = ".partial"   # (after the real extension, so that nothing takes the file for a finished one)


def make_partial(final: str) -> str:
    """Create the file `final` is written under, and return its name. Made exclusively: a file of that name, of
    this app or another, raises FileExistsError."""
    path = final + PARTIAL_EXT
    with open(path, "xb"):
        pass
    return path


def discard(path: str, tries: int = 5, pause: float = 0.1) -> bool:
    """Delete a file the run made. (A virus scanner can hold a new file for a moment.) False if it is still there."""
    for i in range(tries):
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if i + 1 < tries:
                time.sleep(pause)
    return False


def rename_new(src: str, dst: str, tries: int = 5, pause: float = 0.15):
    """Give a finished file its name, never in place of another file: FileExistsError when there is one."""
    for i in range(tries):
        try:
            _rename_new(src, dst)
            return
        except FileExistsError:
            raise
        except OSError:                 # a virus scanner may have the new file open
            if i + 1 == tries:
                raise
            time.sleep(pause)


def _rename_new(src: str, dst: str):
    if os.name == "nt":
        os.rename(src, dst)             # (refuses a name that is taken; elsewhere it would replace the file)
        return
    try:
        os.link(src, dst)
    except FileExistsError:
        raise
    except OSError:                     # a file system without hard links (exFAT, some network shares)
        with open(dst, "xb"):           # take the name, then replace our own empty file
            pass
        try:
            os.replace(src, dst)
        except OSError:
            discard(dst)
            raise
        return
    discard(src)                        # (the file has both names until then)


def name_new(partial: str, final: str) -> str:
    """rename_new to `final`, or to the first free name after it (_1, _2, ...). Returns the name it got."""
    taken = set()
    while True:
        name = unique_path(final, taken)
        try:
            rename_new(partial, name)
            return name
        except FileExistsError:         # (taken a moment ago)
            taken.add(name)


class FilesRun(QObject):
    """Makes a file for each item, one after another. A failed clip is reported at the end and the rest still run.
    Cancel stops the clip being written and removes what there is of it; finished clips stay.

    It keeps what it needs of each clip's video, so another video can be opened (or this one closed) while it
    works. A subclass says how a clip is begun, checked and given its name; an item has an `info`."""
    clip_started = Signal(str, int, int)   # file name, number of this clip, clips in this run
    progress = Signal(float)               # of the clip being written, 0..1
    finished = Signal(int, int, bool)      # clips saved, clips failed, cancelled

    def __init__(self, items: list, out_dir: str, parent=None):
        super().__init__(parent)
        self._queue = deque(items)
        self.total = len(items)
        self.out_dir = out_dir
        # (the files as they are now: one that is replaced while the run goes on would give other pictures)
        self._stamps = {it.info.path: _file_stamp(it.info.path) for it in items}
        self._item = None
        self._job = None
        self._cancelling = False
        self._count = 0
        self.names: list[str] = []         # of the files saved
        self.failed = 0
        self.first_failure = ""
        self.running = False

    # ---- what a subclass fills in
    def _begin(self, item) -> tuple[str, object]:
        """Prepare a clip: the name to show, and the job that writes it (not started yet)."""
        raise NotImplementedError

    def _complete(self, item, job):
        """The job went well: check the file and give it its name (returned, without the folder), or return
        another job that has to follow. Raises when the clip can't be completed."""
        raise NotImplementedError

    def _instead(self, item, job):
        """The job failed: another one to try, or None."""
        return None

    def _clean(self):
        """Remove what the clip being written has left behind (nothing, once it has its name)."""
        raise NotImplementedError

    def _end_run(self):
        """The run is over: let go of what was only kept for it."""

    # ---- running it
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
        """Block until the running job has ended (after cancel(): `finished` is emitted first)."""
        job = self._job
        return job.wait(msecs) if job is not None else True

    # ---- internals
    def _fail(self, message: str):
        self._clean()
        self.failed += 1
        if not self.first_failure:
            self.first_failure = message

    def _next(self):
        while self._queue:
            it = self._item = self._queue.popleft()
            self._count += 1
            try:
                now = _file_stamp(it.info.path)
                if now is None:
                    raise ValueError("The source video is no longer there.")
                if now != self._stamps[it.info.path]:
                    raise ValueError("The source video was changed or replaced since the export was started.")
                name, job = self._begin(it)
            except Exception as err:  # noqa: BLE001 - whatever stops one clip must not stop the rest
                self._fail(str(err) or type(err).__name__)
                continue
            self.clip_started.emit(name, self._count, self.total)
            self._run(job)
            return
        self._end(False)

    def _run(self, job):
        self._job = job
        job.progress.connect(self.progress)
        job.finished.connect(self._on_finished)
        job.start()

    def _end(self, cancelled: bool):
        self.running = False
        self._item = None
        self._end_run()
        self.finished.emit(len(self.names), self.failed, cancelled)

    def _on_finished(self, ok: bool, log: str):
        it, job = self._item, self._job
        if job is None:
            return   # (a job reports once)
        self._job = None
        cancelled = job.cancelled or self._cancelling
        after = None
        if ok:
            # (also when Cancel came just after the clip was complete: it is whole, so it is kept)
            try:
                done = self._complete(it, job)
                if isinstance(done, str):
                    self.names.append(done)
                else:
                    after = done
            except Exception as err:  # noqa: BLE001 - e.g. a folder that went away
                self._fail(str(err) or type(err).__name__)
        elif not cancelled:
            try:
                after = self._instead(it, job)
            except Exception:  # noqa: BLE001 - what is reported is why the clip itself failed
                after = None
            if after is None:
                text = getattr(job, "reason", "") or "ffmpeg failed."
                if job.cmd_text:
                    text += f"\n\nCommand:\n{job.cmd_text}\n\nLog:\n{log}"
                self._fail(text)
        job.deleteLater()   # (a repair job holds the full-size remap tables)
        if cancelled:
            if after is not None:
                after.deleteLater()
            self._clean()
            self._end(True)
        elif after is not None:
            self._run(after)
        else:
            self._next()
