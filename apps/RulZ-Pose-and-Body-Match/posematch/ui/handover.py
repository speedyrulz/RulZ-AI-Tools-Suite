"""Getting a picked reference into ComfyUI (in a browser) without the app contacting ComfyUI.

Drag it out, copy the image, copy its path, open its folder, save a copy to a remembered folder;
for a mirrored match, each of these can hand over a flipped copy instead.

A reference file is never changed, moved or deleted, and nothing is written next to the user's
images. The flipped files a drag needs are written under ``<data dir>/handover/`` and deleted when
the app closes (a crash's leftovers at the next start), by the rules of ``inputs.py``: the name is
exactly ``flipped-<pid>-<time_ns>.jpg|png``, only regular files of that pattern are deleted, never
through a link or junction, and a pid is only asked whether it is running (never signalled).
"""

from __future__ import annotations

import ntpath
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QMimeData, QObject, Qt, QUrl, Signal
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import QFileDialog, QMenu, QWidget

from posematch.imageio import ImageReadError, load_image
from posematch.library.datadir import HANDOVER_NAME
from posematch.library.rank import RankedEntry

from .inputs import _is_link, clean_folder
from .settings import Settings

_PATTERN = re.compile(r"flipped-(\d+)-(\d+)\.(?:jpg|png)")
_JPEG_SUFFIXES = (".jpg", ".jpeg")
_MAX_NUMBERED = 10_000
_NAME_ATTEMPTS = 5
MAX_FLIPPED_COPIES = 10  # the newest flipped copies kept in handover/ while the app runs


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


def wait_for_jobs(timeout: float) -> bool:
    """Wait up to ``timeout`` seconds in all for the running hand-over jobs (a save in progress) to
    finish. True when none is left running."""
    deadline = time.monotonic() + timeout
    while True:
        with _threads_lock:
            running = [t for t in _threads if t.is_alive()]
        if not running:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        running[0].join(remaining)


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
        finally:
            with _threads_lock:
                _threads.discard(threading.current_thread())
        self.finished.emit(result)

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
        if not src.is_file():
            raise HandoverError("The file is no longer there")
        if not folder.is_dir():
            raise HandoverError("The destination folder is not there")
        if flipped:
            suffix, stem = _flipped_suffix(src), src.stem + "-flipped"
        else:
            suffix, stem = src.suffix, src.stem
        use_ready = False
        if flipped and flipped_file is not None and source_stamp is not None:
            try:
                st = os.stat(src)
                use_ready = (st.st_size, st.st_mtime_ns) == tuple(source_stamp)
            except OSError:
                use_ready = False
        target, out = _create_exclusive(folder, stem, suffix)
        try:
            with out:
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
        except BaseException:
            try:
                target.unlink()  # our own half-written file
            except OSError:
                pass
            raise
        return str(target)

    def finish(result: object) -> None:
        if done is None:
            return
        if isinstance(result, BaseException):
            done(False, _message_of(result, "save the copy"))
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
) -> None:
    """Fill a context menu with the hand-over actions for ``entry``. Results and errors go to
    ``notify(tone, text)`` ("muted" for a result, "error" for a failure)."""
    path = entry.path

    def report(ok: bool, text: str) -> None:
        notify("muted" if ok else "error", text)

    def saved(ok: bool, text: str) -> None:
        if ok:
            where = _folder_label(os.path.dirname(text))
            notify("muted", f"Saved as {os.path.basename(text)} in {where}")
        else:
            notify("error", text)

    def save_to(folder: str, flipped: bool) -> None:
        hit = copies.get_ready(path) if flipped else None  # the file and the stamp it was built from
        ready, stamp = hit if hit is not None else (None, None)
        save_copy(path, folder, flipped=flipped, done=saved, flipped_file=ready, source_stamp=stamp)

    def choose_folder(flipped: bool) -> None:
        dialog = QFileDialog(parent, "Save copy to folder", settings.save_to_dir or os.path.dirname(path))
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setObjectName("handover-folder-dialog")

        def chosen(folder: str) -> None:
            settings.save_to_dir = folder
            save_settings()
            save_to(folder, flipped)

        dialog.fileSelected.connect(chosen)
        dialog.open()

    def open_it() -> None:
        if not open_folder(path):
            notify("error", "Could not open the folder")

    def add(text: str, slot: Callable[[], None]) -> None:
        menu.addAction(text).triggered.connect(lambda _checked=False: slot())

    save_dir = settings.save_to_dir if settings.save_to_dir and _folder_usable(settings.save_to_dir) else None
    shown_dir = _folder_label(save_dir).replace("&", "&&") if save_dir else ""  # a single & marks a shortcut

    def original_group() -> None:
        add("Copy image", lambda: copy_image(path, flipped=False, done=report))
        add("Copy path", lambda: (copy_path(path), notify("muted", "Copied the path")))
        add("Open folder", open_it)
        if save_dir:
            add(f"Save copy to {shown_dir}", lambda: save_to(save_dir, False))
        add("Save copy to another folder…", lambda: choose_folder(False))

    def flipped_group() -> None:
        add("Copy flipped image", lambda: copy_image(path, flipped=True, done=report))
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
