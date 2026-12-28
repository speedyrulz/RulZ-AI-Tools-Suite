"""Image data plus background jobs: thumbnail loading, full-size previews and saving."""
from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThread, Signal

from .. import batch, checks, config, imageio, remove
from ..ai_jpeg import Cancelled
from ..filters import ADJUSTMENTS, BEST, process_cached
from ..handbox import HandBox
from ..remove import NotReady, RemoveEdit
from ..session import file_stamp, plain_key
from ..shadows import MASK_MAX_SIDE, ShadowEdit, render_mask  # noqa: F401 - the tests read MASK_MAX_SIDE here

# A file of these types takes its name: captions go by name alone, so a picture saved as photo.png beside
# another picture or a video "photo" would take over its caption.
_TAKES_NAME = imageio.IMAGE_EXTS | {".gif", ".jxl", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def _total_memory() -> int | None:
    """Physical memory in bytes, or None when it can't be told."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                            ("page_avail", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                            ("virtual_avail", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

            st = _Status()
            st.length = ctypes.sizeof(st)
            return int(st.total) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


# What is known of a picture's file (ImageItem.state); "" when there is nothing to say
MISSING, CHANGED, CHECKING = "missing", "changed", "checking"

# Why a picture shows its Remove areas unfilled (ImageItem.unfilled) when nothing went wrong
STOPPED = "You stopped the filling. It is done when you save or crop."

# A 24 MP picture takes about 1.7 GB while it's cleaned, a 50 MP one twice that: two at once only with 16 GB.
SAVE_WORKERS = 2 if (_total_memory() or 0) >= 15 * 2 ** 30 else 1


@dataclass(eq=False)
class ImageItem:
    path: Path
    thumb: np.ndarray | None = None  # small 8-bit copy of the original
    custom: dict[str, int] = field(default_factory=dict)  # own values; missing = follow global
    shadow: ShadowEdit | None = None  # painted shadow areas to lift (this picture only)
    remove: RemoveEdit | None = None  # what is painted with the Remove brush, to be filled (this picture only)
    # (the strokes, its thumbnail with them filled), set by load_filled(). Only for the strokes it was made with
    filled: tuple[RemoveEdit, np.ndarray] | None = None
    # (the strokes, why they are not filled, whether that can be over by now): set by not_filled()
    unfilled: tuple[RemoveEdit, str, bool] | None = None
    box: HandBox | None = None  # the crop box set by hand in Auto crop (this picture only)
    box_dropped: bool = False  # it had one, for another size of the picture: Auto crop says so once
    preview: object = None  # QPixmap of the processed thumbnail
    preview_key: tuple | None = None
    error: str | None = None
    why: str = ""  # said on the card when it can't be read and there is something to do about it
    removed: bool = False  # taken out of the list (its thumbnail isn't loaded any more)
    key: str = ""  # path_key(path) as worked out when it was added
    stamp: tuple[int, int] | None = None  # the file's size and time changed when it was added or last looked at
    read_stamp: tuple[int, int] | None = None  # the same, just before the file was last read (set by the workers)
    state: str = ""  # MISSING, CHANGED or CHECKING
    size: tuple[int, int] | None = None  # (width, height) of the full picture, upright (set by ThumbLoad)
    fingerprint: checks.Print | None = None  # to find pictures that look like it (set by ThumbLoad)
    alike: tuple[int, int, int] | None = None  # (group, its place in there, how many): showing.py
    # Whether it is saved as PNG for its transparency (batch.becomes_png), and the stamp of the file that was looked at
    as_png: tuple[tuple[int, int], bool] | None = None
    hidden: bool = False  # the Show filter hides its card: showing.py

    @property
    def absent(self) -> bool:
        """Its file isn't there now, as far as is known: nothing may be asked of it (a dead drive would hang)."""
        return self.state in (MISSING, CHECKING)

    @property
    def edited(self) -> bool:
        """It has work of the user's in it: own values, painted areas or a crop box set by hand."""
        return bool(self.custom) or self.painted or self.box is not None

    @property
    def painted(self) -> bool:
        """It has strokes of either brush."""
        return any(edit is not None and edit.strokes for edit in (self.shadow, self.remove))

    def drop_misfit(self) -> bool:
        """Let the crop box go when the picture has another size than the box was made on: it would cut out something
        else. Whether it went."""
        if self.box is None or self.size is None or self.box.fits(self.size[::-1]):
            return False
        self.box, self.box_dropped = None, True
        return True

    def value(self, key: str, globals_: dict[str, int]) -> int:
        return self.custom.get(key, globals_[key])

    def settings(self, globals_: dict[str, int]) -> dict[str, int]:
        return {k: self.value(k, globals_) for k in ADJUSTMENTS}

    def shadow_edit(self) -> ShadowEdit | None:
        """The shadow areas if they change anything, else None."""
        return self.shadow if self.shadow is not None and self.shadow.active else None

    def remove_edit(self) -> RemoveEdit | None:
        """The Remove strokes if they change anything, else None."""
        return self.remove if self.remove is not None and self.remove.active else None

    def shown_thumb(self) -> np.ndarray | None:
        """Its thumbnail with the Remove strokes filled when that is there, else the original's: see fill_pending()."""
        edit, filled = self.remove_edit(), self.filled
        return filled[1] if edit is not None and filled is not None and filled[0] == edit else self.thumb

    def fill_pending(self) -> bool:
        """shown_thumb() still shows what the Remove strokes are to take away. The card must say so."""
        edit, filled = self.remove_edit(), self.filled
        return edit is not None and (filled is None or filled[0] != edit)

    def fill_problem(self) -> str:
        """Why the strokes it has now aren't filled; "" when they are, or will be soon."""
        why = self.unfilled
        return why[1] if self.fill_pending() and why is not None and why[0] == self.remove else ""

    def not_filled(self, edit: RemoveEdit, why: BaseException) -> None:
        """These strokes were not filled: `why` is the error, or remove's Cancelled when the user stopped it."""
        self.unfilled = (edit, STOPPED, False) if isinstance(why, Cancelled) else (
            edit, batch.problem_text(why), isinstance(why, NotReady))


class _Emitter(QObject):
    done = Signal(object, object)  # (key, result or Exception)


def without_traceback(e: BaseException) -> BaseException:
    """`e`, to send to the GUI. Its traceback (and that of the errors it came from) holds the frames it went
    through, and with them their pictures and GPU tensors, for as long as the GUI keeps the error."""
    e.__traceback__ = e.__context__ = e.__cause__ = None
    return e


def load_filled(item: ImageItem, edit: RemoveEdit, cancel=None, progress=None) -> np.ndarray:
    """The picture at full size with these Remove strokes of it filled: for all that shows it. Everything that has to do
    with one picture is read here, in one go, as what is filled is kept under the file's bytes. The thumbnail for the
    grid is noted on the item on the way. Raises what imageio.decode() and remove.filled() raise. On a thread only."""
    thumb = item.thumb
    data = imageio.read(item.path)
    img = remove.filled(data, imageio.decode(data, item.path.name), edit, cancel, progress)
    del data
    side = max(thumb.shape[:2]) if thumb is not None else config.THUMB_MAX_SIDE
    small = imageio.to_8bit(imageio.shrink(img, side))
    # One that took long must not take the place of what was filled for newer strokes, nor come from the file as it was
    # before it was loaded again (a new thumbnail)
    if item.remove == edit and (thumb is None or item.thumb is thumb):
        item.filled = edit, small
    return img


class _FillEmitter(QObject):
    progress = Signal(object, int, int)  # key, runs of the model done, runs in all
    done = Signal(object, object)  # key, and (picture, QImage of it) or the exception (Cancelled too)


def make_fill_emitter(parent: QObject | None = None) -> _FillEmitter:
    return _FillEmitter(parent)


class FillLoad(QRunnable):
    """The picture at full size with its Remove strokes filled, for the editor. It reads the file itself (see
    load_filled). `stop` is a threading.Event: set it when the result isn't wanted any more; the job then ends with
    Cancelled after the run of the model it is in (2 to 6 seconds)."""

    def __init__(self, item: ImageItem, edit: RemoveEdit, emitter: _FillEmitter, key, stop: threading.Event):
        super().__init__()
        self.item, self.edit, self.emitter, self.key, self.stop = item, edit, emitter, key, stop

    def run(self):
        item, edit, emitter, key, stop = self.item, self.edit, self.emitter, self.key, self.stop
        self.item = self.emitter = self.key = None  # as in RenderThumb: PySide6 may never free this job
        try:
            if stop.is_set():
                raise Cancelled()
            img = load_filled(item, edit, stop.is_set, lambda n, total: emitter.progress.emit(key, n, total))
            result = img, imageio.to_qimage(img)
            del img
        except Exception as e:  # noqa: BLE001
            result = without_traceback(e)
        emitter.done.emit(key, result)


_ROWS = 256  # of a picture with transparency at a time: all at once took ten times its gray copy's memory


def _fingerprint(img: np.ndarray, thumb: np.ndarray, side: int, width: int, height: int) -> checks.Print | None:
    """The picture's print, made from its thumbnail. One with transparency is laid over gray before it is made smaller,
    or the colors hidden in its clear areas mix into the edges."""
    small = thumb
    if img.ndim == 3 and img.shape[2] == 4 and img.shape != thumb.shape:
        try:
            gray = np.empty(img.shape[:2], np.uint8)
            for y in range(0, len(img), _ROWS):
                gray[y:y + _ROWS] = checks.to_gray(imageio.to_8bit(img[y:y + _ROWS]))
            small = imageio.shrink(gray, side)
        except (MemoryError, cv2.error):  # no print then; its card is fine
            return None
    return checks.fingerprint(small, width, height)


class ThumbLoad(QRunnable):
    """A picture's thumbnail for the grid. Its full size and fingerprint, and whether it is saved as PNG for its
    transparency, are noted on the item on the way, before the thumbnail is sent, so no file is read for them again."""

    def __init__(self, item: ImageItem, emitter: _Emitter, side: int = config.THUMB_MAX_SIDE):
        super().__init__()
        self.item, self.emitter, self.side = item, emitter, side

    def run(self):
        item, emitter = self.item, self.emitter
        self.item = self.emitter = None  # as in RenderThumb: PySide6 may never free this job
        if item.removed:
            return
        stamp = file_stamp(item.path)
        if item.stamp is None:  # one that is known stays: it is what the painted areas were made for
            item.read_stamp = stamp
        try:
            img, (height, width) = imageio.load_sized(item.path, self.side)
            result = imageio.to_8bit(imageio.shrink(img, self.side))
            item.size = width, height
            item.fingerprint = _fingerprint(img, result, self.side, width, height)
            item.as_png = (stamp, batch.becomes_png(item.path, item.path.name, img)) if stamp else None
            del img  # not held while the signal is sent
        except Exception as e:  # noqa: BLE001 - reported on the card
            item.size = item.fingerprint = item.as_png = None  # what an earlier file had
            result = without_traceback(e)
        emitter.done.emit(item, result)


class Unread:
    """The pictures whose thumbnail is still to be read, in that order. The jobs (NextThumb) take them from here and
    not each its own, so that the cards being looked at can go before the thousands added earlier."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: OrderedDict[int, ImageItem] = OrderedDict()  # by id()

    def add(self, item: ImageItem) -> None:
        with self._lock:
            self._items.setdefault(id(item), item)

    def first(self, items) -> None:
        """Those of `items` that are still waiting go before all others, in the order given."""
        with self._lock:
            for item in reversed(items):
                if id(item) in self._items:
                    self._items.move_to_end(id(item), last=False)

    def take(self) -> ImageItem | None:
        with self._lock:
            return self._items.popitem(last=False)[1] if self._items else None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class NextThumb(ThumbLoad):
    """Loads the thumbnail of the picture that is the first in line when the job's turn comes."""

    def __init__(self, unread: Unread, emitter: _Emitter, side: int = config.THUMB_MAX_SIDE):
        super().__init__(None, emitter, side)
        self.unread = unread

    def run(self):
        self.item, self.unread = self.unread.take(), None
        if self.item is None:  # added twice while it waited: the other job read it
            self.emitter = None
            return
        super().run()


class FullLoad(QRunnable):
    """The editor's picture at full size. Emits (picture, QImage of it): the screen copy is made here, not on
    the GUI thread, where it held the window up to 0.3 s for a big 16-bit photo."""

    def __init__(self, item: ImageItem, emitter: _Emitter, key=None):
        super().__init__()
        self.item, self.emitter = item, emitter
        self.key = item if key is None else key

    def run(self):
        item, emitter, key = self.item, self.emitter, self.key
        self.item = self.emitter = self.key = None  # as in RenderThumb: PySide6 may never free this job
        item.read_stamp = file_stamp(item.path)
        try:
            img = imageio.load(item.path)
            result = (img, imageio.to_qimage(img))
            del img
        except Exception as e:  # noqa: BLE001
            result = without_traceback(e)
        emitter.done.emit(key, result)


class Process(QRunnable):
    """The editor's full-size preview. Emits (QImage of the result, cache), with None for the QImage when the settings
    change nothing: the view shows the original's own picture then, instead of a second copy of it (96 MB for a
    24 MP photo, and every photo opened with the sliders at 0 made one). Pass the cache to the next Process
    of the same picture, so moving only the color noise or detail slider skips the JPEG and shadow steps.
    original: img is the original. Not so when its Remove areas are filled: a QImage is always sent then."""

    def __init__(self, key, img: np.ndarray, settings: dict, mode: str, emitter: _Emitter,
                 shadow: ShadowEdit | None = None, cache=None, original: bool = True):
        super().__init__()
        self.key, self.img, self.settings, self.mode, self.emitter = key, img, settings, mode, emitter
        self.shadow, self.cache, self.original = shadow, cache, original

    def run(self):
        img, emitter = self.img, self.emitter
        held = [self.cache]  # popped into the call, so the old cache can go while the new one is made
        self.img = self.cache = self.emitter = None  # as in RenderThumb: PySide6 may never free this job
        try:
            out, cache = process_cached(img, self.settings, self.mode, self.shadow, held.pop())
            result = (None if out is img and self.original else imageio.to_qimage(out), cache)
            del out, cache
        except Exception as e:  # noqa: BLE001 - the cache is gone then, and made again
            result = without_traceback(e)
        del img
        emitter.done.emit(self.key, result)


def problem_list(errors: list[tuple[str, str]]) -> str:
    """The first problems of a batch for its closing message, and how many more there were."""
    text = "\n\nProblems:\n" + "\n".join(f"• {n}: {e}" for n, e in errors[:10])
    return text + (f"\n…and {len(errors) - 10} more" if len(errors) > 10 else "")


# How long closing the window waits for pictures still being read. A read on a drive that has just gone hangs for up to a
# minute, and the window hung with it. One left running is waited for by its pool, when the window is already off the
# screen and freed; what it sends is still received until then.
CLOSE_WAIT_MS = 2000


def make_emitter(parent: QObject | None = None) -> _Emitter:
    return _Emitter(parent)


def path_key(path: Path, folders: dict) -> str:
    """The file's full path, case-folded and resolved (links, junctions, short names), to tell whether two
    paths are the same file. Path.resolve() costs about 2 ms a file on Windows and far more for a file that
    doesn't exist yet (3,000 pictures: over a minute), so it's done once per folder, cached in `folders`:
    each folder is resolved and listed once, and only the files its listing shows to be links (to a file
    somewhere else, maybe a picture in the list) are resolved on their own."""
    # Text, not Path steps: path.parent and folder / name made two new Paths a picture, half the time of adding
    folder, name = os.path.split(str(path))
    known = folders.get(folder)
    if known is None:
        try:
            links = {os.path.normcase(e.name) for e in os.scandir(folder or ".") if e.is_symlink()}
        except OSError:  # not there (yet): nothing in it is a link
            links = set()
        known = folders[folder] = (str(Path(folder).resolve()), links)
    real, links = known
    if links and os.path.normcase(name) in links:
        return os.path.normcase(str(path.resolve()))
    return os.path.normcase(os.path.join(real, name))


def _media_in(folder: Path) -> dict[str, set[str]]:
    """{name without extension: file names} of the pictures and videos in `folder`, all lower case. Listed once."""
    found: dict[str, set[str]] = {}
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                stem, ext = os.path.splitext(e.name)
                if ext.lower() in _TAKES_NAME and not e.is_dir():
                    found.setdefault(stem.lower(), set()).add(e.name.lower())
    except OSError:  # not there (yet): nothing in it
        pass
    return found


def source_keys(items: list[ImageItem], others, folders: dict) -> tuple[set[str], set[str]]:
    """(the keys of every picture in `items` and `others`, those of the ones that aren't there now without their
    extension), for output_paths(), which says what `others` are."""
    sources = {path_key(it.path, folders) for it in items}
    gone = set()
    for o in others:
        if isinstance(o, ImageItem) and o.absent:
            keys = {o.key or plain_key(o.path), plain_key(o.path)}
            sources |= keys
            gone |= {os.path.splitext(k)[0].lower() for k in keys}
        else:
            sources.add(path_key(o.path if isinstance(o, ImageItem) else Path(o), folders))
    return sources, gone


def output_paths(items: list[ImageItem], out_dir: Path, others=(), file_types: str = batch.KEEP,
                 as_png=()) -> list[Path]:
    """Same file names in out_dir, with the extension `file_types` asks for, or .png for those of `as_png` (the
    pictures whose transparency would be lost under their name: see naming.py); never overwrite any picture in the
    batch or in `others` (the rest of the list: paths, or ImageItems).

    An ImageItem in `others` whose file isn't there now may come back, so its name is kept free as if it were. Its disk
    isn't asked, as a dead network drive would hang: the key it was added with says where it is.

    No two of them get the same name without extension, nor one that another picture or video in out_dir has
    (only the very file being replaced may have it): a.txt is the caption of a.jpg and of a.png alike.

    Every source counts, not just the picture's own: with X/a.jpg and Y/a.jpg in the list, saving into X
    must not put Y's result over X's original - also when only Y/a.jpg is being saved. Links count as the
    file they point to, both in the list and in out_dir."""
    folders: dict = {}
    sources, gone = source_keys(items, others, folders)
    there = _media_in(out_dir)
    used: set[str] = set()
    paths = []
    for it in items:
        stem, ext = it.path.stem, ".png" if it in as_png else batch.output_ext(it.path.suffix, file_types)
        new, n = stem, 1
        while new.lower() in used or there.get(new.lower(), set()) - {f"{new}{ext}".lower()} \
                or (key := path_key(dest := out_dir / f"{new}{ext}", folders)) in sources \
                or os.path.splitext(key)[0].lower() in gone:
            new = f"{stem}{'_prepared' if n == 1 else f'_prepared_{n}'}"
            n += 1
        used.add(new.lower())
        paths.append(dest)
    return paths


def _same_bytes(a: Path, b: Path) -> bool:
    try:
        return a.read_bytes() == b.read_bytes()
    except OSError:  # can't tell: taken to differ, so it is asked about
        return False


def plan_captions(items: list[ImageItem], dests: list[Path], out_dir: Path, others=()) -> batch.Captions:
    """The captions that go with `items` to `dests` in out_dir, and what is in the way there. A caption that
    belongs to a picture in the batch or in `others` is never a destination, also through a link."""
    paths = [it.path for it in items]
    captions = batch.find_captions([*paths, *map(Path, others)])
    folders: dict = {}
    sources = {path_key(c, folders) for c in captions.values()}
    there = batch.text_files(out_dir)
    copy, differ, without = {}, set(), set()
    for path, dst in zip(paths, dests):
        caption, old = captions.get(path), there.get(batch.caption_key(dst.stem))
        if caption is None:
            if old is not None:
                without.add(dst)
        elif path_key(dst.with_suffix(".txt"), folders) not in sources:
            copy[dst] = caption
            if old is not None and not _same_bytes(caption, old):
                differ.add(dst)
    return batch.Captions(copy, differ, without)


def _plan_save(data: np.ndarray, name: str, settings: dict, shadow: ShadowEdit | None, dst: Path | None = None,
               removed: RemoveEdit | None = None):
    """batch.plan_save with this module's render_mask (the tests look at what it draws)."""
    return batch.plan_save(data, name, settings, shadow, render_mask, dst, removed)


class SaveAll(QThread):
    progress = Signal(int, str)  # pictures done so far, file name being started ("" at the end)
    finished_all = Signal(int, list)  # saved count, [(name, error)]

    def __init__(self, jobs: list[tuple[Path, Path, dict, ShadowEdit | None]], mode: str,
                 captions: batch.Captions | None = None):
        super().__init__()
        self.jobs = jobs  # (source, destination, settings, shadow areas)
        self.mode = mode
        self.captions = captions or batch.Captions()
        # The destinations chosen for a picture that becomes a PNG for its transparency: one for which that isn't so any
        # more isn't written. None: not checked.
        self.as_png: set[Path] | None = None
        self.removed: dict[Path, RemoveEdit] = {}  # destination -> what is painted on its picture with the Remove brush
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def workers(self) -> int:
        """Pictures saved at the same time. Much of a picture's time is spent in steps that use one CPU core
        (decoding, encoding, parts of the filters), so two at once finish a batch sooner (six 24 MP photos:
        15 s instead of 22 s). Best quality runs on the GPU one picture at a time anyway, but only pictures with
        JPEG artifact removal on use it."""
        uses_ai = self.mode == BEST and any(settings.get("jpeg", 0) > 0 for _, _, settings, _ in self.jobs)
        return 1 if uses_ai else SAVE_WORKERS

    def run(self):
        lock = threading.Lock()
        state = {"done": 0, "saved": 0}
        errors: list[tuple[int, str, str]] = []

        def one(job):
            i, (src, dst, settings, shadow) = job
            if self._cancel:
                return
            with lock:
                self.progress.emit(state["done"], src.name)
            try:
                # Read once for the decoding, the checks and the copy; passed straight in, so save_one can let the
                # bytes go when it is done with them.
                batch.save_one(imageio.read(src), src.name, dst, settings, shadow, self.mode, lambda: self._cancel,
                               _plan_save, None if self.as_png is None else dst in self.as_png, self.removed.get(dst))
                ok = True
            except Cancelled:  # stopped mid-picture (Best quality): not written, and not a problem to list
                return
            except Exception as e:  # noqa: BLE001
                ok = False
                with lock:
                    errors.append((i, src.name, batch.problem_text(e)))
            problem = self.captions.carry(dst) if ok else None  # also after a Cancel: this picture is saved
            with lock:
                if problem:
                    errors.append((i, src.name, problem))
                state["done"] += 1
                state["saved"] += ok

        imageio.sweep_parts(dst for _, dst, _, _ in self.jobs)  # what a save killed mid-way left
        with ThreadPoolExecutor(self.workers()) as ex:
            list(ex.map(one, enumerate(self.jobs)))
        self.progress.emit(len(self.jobs), "")
        self.finished_all.emit(state["saved"], [(name, err) for _, name, err in sorted(errors)])
