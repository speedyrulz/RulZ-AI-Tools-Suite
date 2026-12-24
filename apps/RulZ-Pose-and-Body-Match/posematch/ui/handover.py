"""Getting a picked reference into ComfyUI (in a browser) without the app contacting ComfyUI.

Drag it out, copy the image, copy its path, open its folder, save a copy to a remembered folder;
for a mirrored match, each of these can hand over a flipped copy instead. The pose skeleton of a
found person (``skeleton.py``) can be copied or saved the same way. ``save_several`` saves a
number of picked results into one folder in one go.

A reference file is never changed, moved or deleted, and nothing is written next to the user's
images. The flipped files a drag needs are written under ``<data dir>/handover/`` and deleted when
the app closes (a crash's leftovers at the next start), by the rules of ``inputs.py``: the name is
exactly ``flipped-<pid>-<time_ns>.jpg|png``, only regular files of that pattern are deleted, never
through a link or junction, and a pid is only asked whether it is running (never signalled).
"""

from __future__ import annotations

import errno
import ntpath
import os
import queue
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QObject, Qt, QUrl, Signal
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import QFileDialog, QMenu, QWidget

from posematch.contract import Person
from posematch.imageio import ImageReadError, load_image
from posematch.library.datadir import HANDOVER_NAME
from posematch.library.rank import RankedEntry
from posematch.library.store import LibraryError, connect_readonly, load_people
from posematch.skeleton import draw_skeleton

from .inputs import _is_link, clean_folder
from .settings import Settings

_PATTERN = re.compile(r"flipped-(\d+)-(\d+)\.(?:jpg|png)")
_JPEG_SUFFIXES = (".jpg", ".jpeg")
_MAX_NUMBERED = 10_000
_NAME_ATTEMPTS = 5
MAX_FLIPPED_COPIES = 10  # the newest flipped copies kept in handover/ while the app runs
NO_BODY_POINTS = "No body points to draw."
POSE_GONE = "The saved pose is no longer there. Analyse the library again."
NO_FOLDER = "The destination folder is not there"
_PROGRESS_S = 0.1  # save_several reports progress about this often at most
_MAX_NAME = 255  # UTF-16 units of a file name on Windows
_MAX_PATH = 259  # UTF-16 units of a whole path without long-path support
_BAD_IN_NAMES = '<>:"/\\|?*'
_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + [f"{device}{digit}" for device in ("COM", "LPT") for digit in "0123456789\u00b9\u00b2\u00b3"]
)

# A person and the (width, height) of the picture they were found in. It is called in a thread and
# raises HandoverError when there is none.
PoseSource = Callable[[], tuple[Person, int, int]]


class HandoverError(Exception):
    """A failure with a message that is fit to show the user as it is."""


def handover_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / HANDOVER_NAME


def clean_handover(data_dir: str | Path, *, own_only: bool = False) -> int:
    """Delete this app's flipped copies; return how many files were deleted. Never raises.

    ``own_only`` (at close): only files of this process. Otherwise (at start): the files whose
    process is not running. Nothing else is deleted; nothing at all when ``handover`` is a link.
    The folder is removed only when it is empty afterwards."""
    return clean_folder(handover_dir(data_dir), _PATTERN, own_only=own_only)


# -- flipping ---------------------------------------------------------------------------------
def _is_jpeg_name(path: str | Path) -> bool:
    return Path(path).suffix.lower() in _JPEG_SUFFIXES


def _load(path: str | Path) -> np.ndarray:
    """``load_image`` with a failure in words fit to show."""
    try:
        return load_image(path)
    except ImageReadError as exc:
        if not Path(path).exists():
            raise HandoverError("The file is no longer there") from exc
        raise HandoverError(f"Could not read {Path(path).name}") from exc


def _flipped_image(path: str | Path) -> Image.Image:
    """The picture upright (EXIF applied) and mirrored left-right."""
    return Image.fromarray(np.ascontiguousarray(_load(path)[:, ::-1]))


def _encode_flipped(image: Image.Image, fileobj, jpeg: bool) -> None:
    """A JPEG at quality 95 (4:4:4) when the original is a JPEG, else a PNG at compress level 1
    (both measured: the default PNG level takes 5.7 s on a 30 MP photo, level 1 takes 2.3 s)."""
    if jpeg:
        image.save(fileobj, format="JPEG", quality=95, subsampling=0)
    else:
        image.save(fileobj, format="PNG", compress_level=1)


def _flipped_suffix(path: str | Path) -> str:
    return ".jpg" if _is_jpeg_name(path) else ".png"


class FlippedCopies(QObject):
    """Flipped files for the drag and the clipboard, built one at a time in a background thread.

    ``request`` returns at once; ``ready`` or ``failed`` arrives later in the UI thread. A copy is
    reused while the original's path, size and modified time are the same."""

    ready = Signal(str, str)  # (original path, flipped file path)
    failed = Signal(str, str)  # (original path, plain message)

    def __init__(
        self, data_dir: str | Path, parent: QObject | None = None, *, keep: int = MAX_FLIPPED_COPIES
    ) -> None:
        super().__init__(parent)
        self._keep = max(1, keep)
        self._dir = handover_dir(data_dir)
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, int, Path]] = {}
        self._pending: set[str] = set()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stopped = False
        self._thread: threading.Thread | None = None

    @staticmethod
    def _stamp(path: str) -> tuple[int, int]:
        st = os.stat(path)
        return st.st_size, st.st_mtime_ns

    def get_ready(self, path: str) -> tuple[Path, tuple[int, int]] | None:
        """The flipped file and the (size, mtime_ns) of the original it was built from, if it is
        ready and the original still has that stamp, else None. Never blocks."""
        try:
            stamp = self._stamp(path)
        except OSError:
            return None
        with self._lock:
            hit = self._cache.get(path)
        if hit and hit[:2] == stamp and hit[2].is_file():
            return hit[2], (hit[0], hit[1])
        return None

    def get(self, path: str) -> Path | None:
        """The flipped file if it is ready and still current, else None. Never blocks."""
        ready = self.get_ready(path)
        return ready[0] if ready else None

    def request(self, path: str) -> None:
        if self._stopped:
            return
        file = self.get(path)
        if file is not None:
            self.ready.emit(path, str(file))
            return
        with self._lock:
            if path in self._pending:
                return
            self._pending.add(path)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="posematch-flip", daemon=True)
                self._thread.start()
        self._queue.put(path)

    def shutdown(self) -> None:
        """Stop the thread (it finishes the copy it is on). Files are deleted by clean_handover."""
        self._stopped = True
        self._queue.put(None)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=15)

    # -- the thread -----------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            path = self._queue.get()
            if path is None or self._stopped:
                return
            try:
                result = self._build(path)
            except HandoverError as exc:
                result = str(exc)
            except OSError as exc:
                result = f"Could not flip {Path(path).name}{_reason(exc)}"
            except Exception:
                result = f"Could not flip {Path(path).name}"
            with self._lock:
                self._pending.discard(path)
            if self._stopped:
                if isinstance(result, Path):
                    self._remove(result)
                return
            if isinstance(result, Path):
                self.ready.emit(path, str(result))
            else:
                self.failed.emit(path, result)

    def _build(self, path: str) -> Path:
        try:
            size, mtime = self._stamp(path)
        except OSError as exc:
            raise HandoverError("The file is no longer there") from exc
        image = _flipped_image(path)
        if _is_link(self._dir):
            raise HandoverError("The hand-over folder is a link; flipped copies are not saved through it")
        self._dir.mkdir(parents=True, exist_ok=True)
        target: Path | None = None
        out = None
        for _attempt in range(_NAME_ATTEMPTS):
            candidate = self._dir / f"flipped-{os.getpid()}-{time.time_ns()}{_flipped_suffix(path)}"
            try:
                out = open(candidate, "xb")
            except FileExistsError:
                continue  # not ours: never touched, try another name
            target = candidate
            break
        if target is None or out is None:
            raise HandoverError("Could not find a free name for the flipped copy")
        try:
            with out:
                _encode_flipped(image, out, _is_jpeg_name(path))
        except Exception:
            self._remove(target)  # created by this call
            raise
        with self._lock:
            old = self._cache.pop(path, None)  # pop and re-add: the dict order is the build order
            self._cache[path] = (size, mtime, target)
            evicted = []
            while len(self._cache) > self._keep:
                oldest = next(iter(self._cache))
                if oldest == path:  # the file just built is never deleted
                    break
                evicted.append(self._cache.pop(oldest)[2])
        if old is not None and old[2] != target:
            self._remove(old[2])
        for file in evicted:
            self._remove(file)
        return target

    @staticmethod
    def _remove(file: Path) -> None:
        try:
            if _PATTERN.fullmatch(file.name) and file.is_file() and not file.is_symlink():
                file.unlink()
        except OSError:
            pass


# -- the clipboard and the drag ---------------------------------------------------------------
def mime_for(path: str, flipped_file: Path | None = None) -> QMimeData:
    """Mime data for a drag: the file URL of the original, or of the flipped file when given."""
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(flipped_file if flipped_file is not None else path))])
    return mime


_clip_serial = 0  # the number of the latest clipboard request (UI thread only)


def _next_clip_serial() -> int:
    global _clip_serial
    _clip_serial += 1
    return _clip_serial


def copy_path(path: str) -> None:
    _next_clip_serial()  # a slower image copy started earlier must not replace this
    QGuiApplication.clipboard().setText(str(path))


_threads: set[threading.Thread] = set()  # the hand-over job threads that are running
_threads_lock = threading.Lock()
_several_stops: set[threading.Event] = set()  # one per running save_several; set = drop what is left


def wait_for_jobs(timeout: float) -> bool:
    """Wait up to ``timeout`` seconds in all for the running hand-over jobs (a save in progress) to
    finish. True when none is left running. A ``save_several`` finishes the file it is writing and
    drops the rest."""
    deadline = time.monotonic() + timeout
    with _threads_lock:
        for stop in _several_stops:
            stop.set()
    while True:
        with _threads_lock:
            running = [t for t in _threads if t.is_alive()]
        if not running:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        running[0].join(remaining)


def deliver_jobs() -> None:
    """Run now the answers of the finished jobs that still wait for the event loop. For the app's
    close, after ``wait_for_jobs``: what a last save did is then not lost. UI thread only."""
    for job in list(_Job._alive):
        QCoreApplication.sendPostedEvents(job, QEvent.Type.MetaCall)


class _Job(QObject):
    """Runs ``work`` in a thread and calls ``on_done(result)`` in the UI thread (the thread that
    made the job). ``work`` returns a result; an exception becomes the result."""

    finished = Signal(object)
    _alive: set[_Job] = set()

    def __init__(self, work: Callable[[], object], on_done: Callable[[object], None]) -> None:
        super().__init__()
        self._work = work
        self._on_done = on_done
        self.finished.connect(self._deliver)
        _Job._alive.add(self)

    def start(self) -> None:
        thread = threading.Thread(target=self._run, name="posematch-handover", daemon=True)
        with _threads_lock:
            _threads.add(thread)
        thread.start()

    def _run(self) -> None:
        try:
            result: object = self._work()
        except BaseException as exc:  # noqa: BLE001 - reported to the caller, never raised in a thread
            result = exc
        try:
            self.finished.emit(result)
        finally:  # after the answer is posted: `deliver_jobs` after `wait_for_jobs` then finds it
            with _threads_lock:
                _threads.discard(threading.current_thread())

    def _deliver(self, result: object) -> None:
        try:
            self._on_done(result)
        finally:
            _Job._alive.discard(self)
            self.deleteLater()


def _reason(exc: OSError) -> str:
    """": <why>", without the long path that str(exc) has; Pillow's own OSErrors have no strerror."""
    why = exc.strerror or str(exc)
    return f": {why}" if why else ""


def _message_of(exc: BaseException, what: str) -> str:
    if isinstance(exc, HandoverError):
        return str(exc)
    return f"Could not {what}{_reason(exc) if isinstance(exc, OSError) else ''}"


def _run_job(work: Callable[[], object], on_done: Callable[[object], None]) -> None:
    _Job(work, on_done).start()


def to_qimage(rgb: np.ndarray) -> QImage:
    """A QImage with its own pixels. They are written straight into it, also from a flipped view."""
    h, w = rgb.shape[:2]
    image = QImage(w, h, QImage.Format.Format_RGB888)
    if image.isNull():
        raise MemoryError(f"no memory for a {w} x {h} picture")
    lines = np.frombuffer(image.bits(), dtype=np.uint8).reshape(h, image.bytesPerLine())
    lines[:, :3 * w].reshape(h, w, 3)[:] = rgb[:, :, :3]
    return image


def copy_image(path: str, *, flipped: bool, done: Callable[[bool, str], None] | None = None) -> None:
    """Put the picture on the clipboard. The decode (and the flip) runs off the UI thread. The
    original goes with its file URL; a flipped picture is the image data only (a URL to a hand-over
    file would dangle once the app closes and deletes it). ``done(ok, message)`` when finished."""

    def work() -> QImage:
        array = _load(path)
        return to_qimage(array[:, ::-1] if flipped else array)

    serial = _next_clip_serial()

    def finish(result: object) -> None:
        if serial != _clip_serial:
            return  # a later copy was asked for: this one leaves the clipboard alone
        if isinstance(result, BaseException):
            if done:
                done(False, _message_of(result, "copy the image"))
            return
        mime = QMimeData()
        mime.setImageData(result)
        if not flipped:
            mime.setUrls([QUrl.fromLocalFile(str(path))])
        QGuiApplication.clipboard().setMimeData(mime)
        if done:
            done(True, "Copied the flipped image" if flipped else "Copied the image")

    _run_job(work, finish)


def explorer_command(path: str) -> str | None:
    """Explorer's command line: the file selected; for a missing file, its folder (or the nearest
    folder that exists); None when there is none. The path is always in quotes: Explorer splits an
    unquoted path at commas (``pose,1.png``). A Windows path cannot contain a quote."""
    target = os.path.normpath(str(path))
    if os.path.isfile(target):
        return f'explorer /select,"{target}"'
    folder = os.path.dirname(target)
    while folder and not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    if not folder or not os.path.isdir(folder):
        return None
    return f'explorer "{folder}"'


def open_folder(path: str) -> bool:
    """Explorer with the file selected; for a missing file, its folder (or the nearest folder
    that exists). No shell: the command line goes to Windows as it is. Returns False when
    Explorer could not be started."""
    command = explorer_command(path)
    if command is None or '"' in str(path):
        return False
    try:
        # The full path: by name alone Windows looks in the current folder before its own.
        windows = os.environ.get("SystemRoot") or r"C:\Windows"
        subprocess.Popen(command, executable=ntpath.join(windows, "explorer.exe"))
        return True
    except OSError:
        return False


# -- save a copy ------------------------------------------------------------------------------
def _create_exclusive(folder: Path, stem: str, suffix: str):
    """Create ``stem+suffix`` in ``folder``, or ``stem-2``, ``stem-3`` ... when a file of that name
    exists. The file is created exclusively ("xb"), so an existing file is never replaced, even in a
    race. Returns (path, open file)."""
    for number in range(1, _MAX_NUMBERED + 1):
        name = f"{stem}{suffix}" if number == 1 else f"{stem}-{number}{suffix}"
        candidate = folder / name
        try:
            return candidate, open(candidate, "xb")
        except FileExistsError:
            continue
        except PermissionError:
            if os.path.lexists(candidate):  # Windows: a folder of that name is "access denied"
                continue
            raise
    raise HandoverError("Too many files of that name in the folder")


def _save_new(folder: Path, stem: str, suffix: str, write: Callable) -> str:
    """A new file in ``folder`` (never over an existing one), filled by ``write(open file)``; a
    half-written one is removed. Returns its path."""
    if not folder.is_dir():
        raise HandoverError(NO_FOLDER)
    target, out = _create_exclusive(folder, stem, suffix)
    try:
        with out:
            write(out)
    except BaseException:
        try:
            target.unlink()  # our own half-written file
        except OSError:
            pass
        raise
    return str(target)


def safe_stem(stem: str, folder: str | Path, suffix: str) -> str:
    """``stem`` made fit to be a Windows file name in ``folder``, before ``suffix``. Characters
    Windows does not allow and control characters become "_", trailing dots and spaces go, a
    reserved name (CON, NUL, COM1 ...) gets a "_" in front. The name is shortened so that with a
    "-999" number and the suffix it has at most 255 UTF-16 units, and the whole path at most 259
    when the folder leaves room for that. Nothing left gives "copy"."""

    def units(text: str) -> int:
        return len(text.encode("utf-16-le", "surrogatepass")) // 2

    def fit(text: str, room: int) -> str:
        used = 0
        for index, char in enumerate(text):  # a character outside the BMP is one item here
            used += units(char)
            if used > room:
                return text[:index]
        return text

    extra = units("-999" + suffix)
    room = _MAX_NAME - extra
    path_room = _MAX_PATH - units(os.path.join(os.path.abspath(folder), "")) - extra
    if path_room >= 1:
        room = min(room, path_room)
    # join surrogate pairs into one character, so that shortening cannot cut one in two
    name = stem.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    name = "".join("_" if c in _BAD_IN_NAMES or unicodedata.category(c) == "Cc" else c for c in name)
    name = fit(name, room).rstrip(" .") or fit("copy", room)
    if name.split(".")[0].rstrip(" ").upper() in _RESERVED_NAMES:  # "nul.old" is reserved too
        name = fit("_" + name, room).rstrip(" .")
    return name


def _write_copy(
    src: Path,
    folder: Path,
    *,
    flipped: bool,
    stem: str | None = None,
    flipped_file: Path | None = None,
    source_stamp: tuple[int, int] | None = None,
) -> str:
    """Write one copy, by the rules of ``save_copy``, and return its path. ``stem`` is the wanted
    name without suffix (made safe by ``safe_stem``). Runs in a job thread."""
    if not src.is_file():
        raise HandoverError("The file is no longer there")
    if not folder.is_dir():  # before the flip below, which takes a while
        raise HandoverError(NO_FOLDER)
    suffix = _flipped_suffix(src) if flipped else src.suffix
    if stem is not None:
        stem = safe_stem(stem, folder, suffix)
    else:
        stem = src.stem + "-flipped" if flipped else src.stem
    use_ready = False
    if flipped and flipped_file is not None and source_stamp is not None:
        try:
            st = os.stat(src)
            use_ready = (st.st_size, st.st_mtime_ns) == tuple(source_stamp)
        except OSError:
            use_ready = False

    def write(out) -> None:
        fin = None
        if use_ready:
            try:
                fin = open(flipped_file, "rb")
            except OSError:
                fin = None  # the ready copy was deleted meanwhile: flip the original instead
        if fin is not None:
            with fin:
                shutil.copyfileobj(fin, out)
        elif flipped:
            _encode_flipped(_flipped_image(src), out, _is_jpeg_name(src))
        else:
            with open(src, "rb") as fin:
                shutil.copyfileobj(fin, out)

    return _save_new(folder, stem, suffix, write)


def save_copy(
    path: str,
    dest_dir: str,
    *,
    flipped: bool,
    done: Callable[[bool, str], None] | None = None,
    flipped_file: Path | None = None,
    source_stamp: tuple[int, int] | None = None,
) -> None:
    """Save a copy of the reference into ``dest_dir``, off the UI thread. The original: its bytes,
    under its own name. Flipped: ``<name>-flipped``, a JPEG (quality 95) for a JPEG, else a PNG; when
    ``flipped_file`` (a ready copy from FlippedCopies) is given its bytes are used. A name already
    in the folder gets a number (name-2, name-3 ...); nothing is ever overwritten. The ready copy
    is used only while the original's (size, mtime_ns) still equals ``source_stamp`` (taken when
    the copy was found); otherwise the original is flipped again.
    ``done(ok, saved path or message)``."""
    src = Path(path)
    folder = Path(dest_dir)

    def work() -> str:
        return _write_copy(src, folder, flipped=flipped, flipped_file=flipped_file, source_stamp=source_stamp)

    def finish(result: object) -> None:
        if done is None:
            return
        if isinstance(result, BaseException):
            done(False, _message_of(result, "save the copy"))
        else:
            done(True, str(result))

    _run_job(work, finish)


# -- save several copies ----------------------------------------------------------------------
@dataclass(frozen=True)
class SaveItem:
    """One file for ``save_several``. ``stem`` is the wanted file name without suffix; None means
    the names of ``save_copy`` ("<name>", "<name>-flipped")."""

    path: str
    flipped: bool = False
    stem: str | None = None


@dataclass(frozen=True)
class SeveralResult:
    """How a ``save_several`` went. The indexes are positions in its items."""

    saved: tuple[tuple[int, str], ...] = ()  # (index, saved path)
    failed: tuple[tuple[int, str], ...] = ()  # (index, reason sentence)
    cancelled: bool = False  # the user stopped it
    not_tried: int = 0
    stop_reason: str = ""  # why it gave up by itself (folder gone, disk full)

    @property
    def ok(self) -> bool:
        return not self.failed and (self.cancelled or not self.not_tried)

    @property
    def text(self) -> str:
        """The one closing message."""
        saved, failed = len(self.saved), len(self.failed)
        reason = self.stop_reason or (self.failed[0][1] if failed else "")
        stopped = self.cancelled or bool(self.not_tried and not failed)
        if not saved:
            if failed:
                count = "" if failed == 1 else f", {failed} failed"
                return f"Nothing saved{count}: {reason}"
            return "Nothing saved, stopped" if stopped else "Nothing to save"
        parts = [f"{saved} saved"]
        if failed:
            parts.append(f"{failed} failed")
        if stopped:
            parts.append("stopped")
        elif self.not_tried:
            parts.append(f"{self.not_tried} not tried")
        return ", ".join(parts) + (f": {reason}" if failed else "")


def _disk_full(exc: BaseException) -> bool:
    if not isinstance(exc, OSError):
        return False
    full = (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
    return exc.errno in full or getattr(exc, "winerror", None) in (39, 112)  # Windows: disk full


class _SeveralJob(_Job):
    """A job that also reports how far it is, in the UI thread."""

    progressed = Signal(int, int)

    def __init__(
        self, work: Callable[[], object], on_done: Callable[[object], None],
        on_progress: Callable[[int, int], None] | None,
    ) -> None:
        super().__init__(work, on_done)
        self._on_progress = on_progress
        self.progressed.connect(self._report)

    def _report(self, count: int, total: int) -> None:
        if self._on_progress is not None:
            self._on_progress(count, total)


def save_several(
    items: Iterable[SaveItem],
    dest_dir: str,
    *,
    done: Callable[[SeveralResult], None],
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """Save the items into ``dest_dir`` one after the other, off the UI thread, each by the rules of
    ``save_copy``. A failed item does not stop the rest; a destination folder that is gone or a full
    disk does. ``done(result)`` and ``progress(done_count, total)`` run in the UI thread; ``done``
    once, ``progress`` at most about 10 times a second and once more at the end. ``cancelled()`` is
    asked before each item, in the job's thread. ``wait_for_jobs`` drops the items not yet begun."""
    items = tuple(items)
    folder = Path(dest_dir)
    total = len(items)
    stop = threading.Event()
    saved: list[tuple[int, str]] = []
    failed: list[tuple[int, str]] = []
    was_cancelled = False
    stop_reason = ""

    def work() -> None:
        nonlocal was_cancelled, stop_reason
        reported, last = 0, float("-inf")
        try:
            for index, item in enumerate(items):
                if stop.is_set():
                    break
                if cancelled is not None and cancelled():
                    was_cancelled = True
                    break
                try:
                    path = _write_copy(Path(item.path), folder, flipped=item.flipped, stem=item.stem)
                    saved.append((index, path))
                except Exception as exc:
                    if not os.path.isdir(folder):
                        stop_reason = reason = NO_FOLDER
                    else:
                        reason = _message_of(exc, "save the copy")
                        if _disk_full(exc):
                            stop_reason = reason
                    failed.append((index, reason))
                now = time.monotonic()
                if now - last >= _PROGRESS_S:
                    reported, last = index + 1, now
                    job.progressed.emit(reported, total)
                if stop_reason:
                    break
            count = len(saved) + len(failed)
            if count != reported:
                job.progressed.emit(count, total)
        finally:
            with _threads_lock:
                _several_stops.discard(stop)

    def finish(result: object) -> None:
        if isinstance(result, BaseException) and len(saved) + len(failed) < total:
            failed.append((len(saved) + len(failed), _message_of(result, "save the copies")))
        done(SeveralResult(
            tuple(saved), tuple(failed), was_cancelled, total - len(saved) - len(failed), stop_reason
        ))

    job = _SeveralJob(work, finish, progress)
    with _threads_lock:
        _several_stops.add(stop)
    job.start()


# -- the pose skeleton ------------------------------------------------------------------------
def saved_pose(data_dir: str | Path, engine_id: str, file_id: int, key: str, person: int) -> tuple[Person, int, int]:
    """The saved person number ``person`` of a reference file, and the size it was analysed at.
    ``key`` guards against a files row that was freed and used again for another file."""
    try:
        conn = connect_readonly(data_dir)
        try:
            row = conn.execute(
                "SELECT a.width, a.height FROM files f JOIN analyses a ON a.file_id = f.id "
                "WHERE f.id = ? AND f.key = ? AND a.engine_id = ?", (file_id, key, engine_id),
            ).fetchone()
            people = load_people(conn, file_id, engine_id) if row else []
        finally:
            conn.close()
    except (LibraryError, sqlite3.Error, OSError, ValueError) as exc:
        raise HandoverError("The saved pose could not be read.") from exc
    if not row or not row[0] or not row[1] or not 0 <= person < len(people):
        raise HandoverError(POSE_GONE)
    return people[person], int(row[0]), int(row[1])


def _skeleton(source: PoseSource, flipped: bool) -> np.ndarray:
    person, width, height = source()
    image = draw_skeleton(person, width, height, flipped=flipped)
    if not image.any():
        raise HandoverError(NO_BODY_POINTS)
    return image


def _skeleton_name(flipped: bool) -> str:
    return "flipped pose skeleton" if flipped else "pose skeleton"


def copy_skeleton(source: PoseSource, *, flipped: bool, done: Callable[[bool, str], None]) -> None:
    """Put the pose skeleton on the clipboard, drawn off the UI thread."""
    serial = _next_clip_serial()

    def finish(result: object) -> None:
        if serial != _clip_serial:
            return  # a later copy was asked for
        if isinstance(result, BaseException):
            done(False, _message_of(result, "copy the pose skeleton"))
            return
        QGuiApplication.clipboard().setImage(result)
        done(True, f"Copied the {_skeleton_name(flipped)}")

    _run_job(lambda: to_qimage(_skeleton(source, flipped)), finish)


def save_skeleton(
    source: PoseSource, path: str, dest_dir: str, *, flipped: bool, done: Callable[[bool, str], None]
) -> None:
    """Save the pose skeleton as ``<name>-pose.png`` (``-flipped-pose``) into ``dest_dir``, off the
    UI thread. ``path`` is the picture it belongs to. ``done(ok, saved path or message)``."""
    stem = Path(path).stem + ("-flipped-pose" if flipped else "-pose")

    def work() -> str:
        image = Image.fromarray(_skeleton(source, flipped))
        return _save_new(Path(dest_dir), stem, ".png", lambda out: image.save(out, format="PNG", compress_level=1))

    def finish(result: object) -> None:
        if isinstance(result, BaseException):
            done(False, _message_of(result, "save the pose skeleton"))
        else:
            done(True, str(result))

    _run_job(work, finish)


# -- the menu ---------------------------------------------------------------------------------
def _folder_label(folder: str) -> str:
    return os.path.basename(os.path.normpath(folder)) or folder


_folder_checks: dict[str, tuple[threading.Thread, list[bool]]] = {}  # the latest check per folder (UI thread only)
_FOLDER_CHECK_S = 0.3


def _folder_usable(folder: str) -> bool:
    """False when the folder is not there. A network drive that is offline can take many seconds to
    answer, so the question is asked in a thread; with no answer in time the folder is offered (True),
    and save_copy checks it again in its own thread. A check that still runs is not started twice."""
    thread, answer = _folder_checks.get(folder, (None, []))
    if thread is None or not thread.is_alive():
        answer = []
        thread = threading.Thread(target=lambda: answer.append(os.path.isdir(folder)),
                                  name="posematch-folder-check", daemon=True)
        _folder_checks[folder] = (thread, answer)
        thread.start()
    thread.join(_FOLDER_CHECK_S)
    return answer[0] if answer else True


def _add(menu: QMenu, text: str, slot: Callable[[], None]) -> None:
    menu.addAction(text).triggered.connect(lambda _checked=False: slot())


def _saved_note(notify: Callable[[str, str], None]) -> Callable[[bool, str], None]:
    def saved(ok: bool, text: str) -> None:
        if ok:
            where = _folder_label(os.path.dirname(text))
            notify("muted", f"Saved as {os.path.basename(text)} in {where}")
        else:
            notify("error", text)

    return saved


def _ask_folder(
    parent: QWidget, title: str, start: str, settings: Settings, save_settings: Callable[[], None],
    chosen: Callable[[str], None],
) -> None:
    """A folder dialog; the folder picked is remembered and given to ``chosen``."""
    dialog = QFileDialog(parent, title, settings.save_to_dir or start)
    dialog.setFileMode(QFileDialog.FileMode.Directory)
    dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    dialog.setObjectName("handover-folder-dialog")

    def picked(folder: str) -> None:
        settings.save_to_dir = folder
        save_settings()
        chosen(folder)

    dialog.fileSelected.connect(picked)
    dialog.open()


def remembered_folder(settings: Settings) -> str | None:
    """The save folder of last time, when it can be offered."""
    folder = settings.save_to_dir
    return folder if folder and _folder_usable(folder) else None


def _menu_label(folder: str) -> str:
    return _folder_label(folder).replace("&", "&&")  # a single & marks a shortcut


def add_skeleton_actions(
    menu: QMenu,
    source: PoseSource,
    path: str,
    *,
    versions: tuple[bool, ...] = (False,),
    save_dir: str | None,
    settings: Settings,
    save_settings: Callable[[], None],
    parent: QWidget,
    notify: Callable[[str, str], None],
    start_dir: str | None = None,
) -> None:
    """Copy and save of the pose skeleton of the picture ``path``. ``versions``: a flipped flag
    per group, in the order shown. ``save_dir`` is ``remembered_folder(settings)``. The folder dialog
    starts in ``start_dir``, else beside the picture, when no folder is remembered."""

    def report(ok: bool, text: str) -> None:
        notify("muted" if ok else "error", text)

    def save_to(folder: str, flipped: bool) -> None:
        save_skeleton(source, path, folder, flipped=flipped, done=_saved_note(notify))

    def choose(flipped: bool) -> None:
        _ask_folder(parent, "Save pose skeleton to folder", start_dir or os.path.dirname(path), settings,
                    save_settings, lambda folder: save_to(folder, flipped))

    for number, flipped in enumerate(versions):
        if number:
            menu.addSeparator()
        name = _skeleton_name(flipped)
        _add(menu, f"Copy {name}", lambda f=flipped: copy_skeleton(source, flipped=f, done=report))
        if save_dir:
            _add(menu, f"Save {name} to {_menu_label(save_dir)}", lambda f=flipped: save_to(save_dir, f))
        _add(menu, f"Save {name} to another folder…", lambda f=flipped: choose(f))


def add_actions(
    menu: QMenu,
    entry: RankedEntry,
    *,
    flipped_shown: bool,
    settings: Settings,
    save_settings: Callable[[], None],
    copies: FlippedCopies,
    parent: QWidget,
    notify: Callable[[str, str], None],
    used: Callable[[], None] | None = None,
) -> str | None:
    """Fill a context menu with the hand-over actions for ``entry``. Results and errors go to
    ``notify(tone, text)`` ("muted" for a result, "error" for a failure). ``used()`` is called after
    a copy of the image or a save has succeeded. Returns the remembered folder that was offered,
    so a further group need not ask the disk again."""
    path = entry.path

    def report(ok: bool, text: str) -> None:
        notify("muted" if ok else "error", text)

    def handed_over(note: Callable[[bool, str], None]) -> Callable[[bool, str], None]:
        def done(ok: bool, text: str) -> None:
            note(ok, text)
            if ok and used is not None:
                used()

        return done

    def save_to(folder: str, flipped: bool) -> None:
        hit = copies.get_ready(path) if flipped else None  # the file and the stamp it was built from
        ready, stamp = hit if hit is not None else (None, None)
        save_copy(path, folder, flipped=flipped, done=handed_over(_saved_note(notify)), flipped_file=ready,
                  source_stamp=stamp)

    def choose_folder(flipped: bool) -> None:
        _ask_folder(parent, "Save copy to folder", os.path.dirname(path), settings, save_settings,
                    lambda folder: save_to(folder, flipped))

    def open_it() -> None:
        if not open_folder(path):
            notify("error", "Could not open the folder")

    def add(text: str, slot: Callable[[], None]) -> None:
        _add(menu, text, slot)

    save_dir = remembered_folder(settings)
    shown_dir = _menu_label(save_dir) if save_dir else ""

    def original_group() -> None:
        add("Copy image", lambda: copy_image(path, flipped=False, done=handed_over(report)))
        add("Copy path", lambda: (copy_path(path), notify("muted", "Copied the path")))
        add("Open folder", open_it)
        if save_dir:
            add(f"Save copy to {shown_dir}", lambda: save_to(save_dir, False))
        add("Save copy to another folder…", lambda: choose_folder(False))

    def flipped_group() -> None:
        add("Copy flipped image", lambda: copy_image(path, flipped=True, done=handed_over(report)))
        if save_dir:
            add(f"Save flipped copy to {shown_dir}", lambda: save_to(save_dir, True))
        add("Save flipped copy to another folder…", lambda: choose_folder(True))

    if not entry.mirrored:
        original_group()
    elif flipped_shown:
        flipped_group()
        menu.addSeparator()
        original_group()
    else:
        original_group()
        menu.addSeparator()
        flipped_group()
    return save_dir
