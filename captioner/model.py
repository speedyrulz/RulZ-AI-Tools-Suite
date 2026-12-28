"""Image list model, lazy thumbnail loading and caption .txt persistence."""
import copy
import errno
import functools
import os
import re
import stat
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as NotYet
from concurrent.futures import wait
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import (QAbstractListModel, QModelIndex, QObject, QRunnable, QSortFilterProxyModel,
                            Qt, QThreadPool, QTimer, Signal)
from PySide6.QtGui import QImage, QImageReader, QPixmap

from . import check, decode_gate, folder_settings, marks, placeholders, terms, video
from .config import MEDIA_EXTS

PathRole = Qt.UserRole + 1
StatusRole = Qt.UserRole + 2
HasFileRole = Qt.UserRole + 3
ReviewRole = Qt.UserRole + 4  # what the caption check found, in a word or two each; "" when nothing
IsVideoRole = Qt.UserRole + 5  # True for a video clip (the grid draws a "clip" mark on it)
UnsavedRole = Qt.UserRole + 6  # text typed for the caption that could not be saved, else None
CheckedRole = Qt.UserRole + 7  # True when the user marked this very caption as checked
THUMB_GEN = 256
RECHECK_MS = 500   # the caption check runs at most this often while captions change (a job, typing)
LOOK_SLICE = 0.04  # seconds of looking at new captions per pass of the check, then
LOOK_GAP_MS = 15   # this long for the window before the next pass
MANY_RUNS = 200    # changes in more places than this are told to the grid as one (see ImageModel._tell)
MARKS_RETRY_MS = 2000   # another window is using the file with the review marks: try again after this
MARKS_TRIES = 30        # and this often at most, for one batch of added images
MARKS_DIRECT = 200      # marks of this many images are read or written at once, more on a thread
MARKS_SLOW = 0.05       # seconds: when that took longer, everything goes to the thread
MARKS_CLOSE = 5         # seconds closing the window waits for marks that are still being written
UNDO_STEPS = 30    # caption changes that can be undone, oldest dropped first
UNDO_CHANGES = 200_000  # and at most this many captions in all of them (two copies of each are kept)
SAVE_TOGETHER = 25  # captions of a long save that are begun together (SaveAhead)
SAVERS = 8          # caption files it checks and writes at the same time
CUT_OFF_NOTE = "cut off by the token limit"
# Thumbnails kept in memory, by size: 192 MB holds ~770 square 256 px thumbnails (non-square ones are
# smaller), several screens' worth even at the smallest card size on a 4K monitor. A count limit
# let 1500 of them reach ~390 MB.
CACHE_BYTES = 192 * 1024 * 1024

# the orders the grid can be sorted in (FilterProxy.apply_order)
ADDED, NAME, LENGTH, PROBLEM = "added", "name", "length", "problem"

# status values
IDLE, QUEUED, BUSY, ERROR = "idle", "queued", "busy", "error"


def _natural(s):
    # re.split with a group alternates text and digit runs, so odd positions are always digits.
    # str.isdigit() isn't a safe test: it is true for "²", which int() rejects.
    return [int(t) if i % 2 else t.lower() for i, t in enumerate(re.split(r"(\d+)", s))]


@functools.lru_cache(maxsize=4096)
def _folder_key(folder):
    return tuple(tuple(_natural(part)) for part in Path(folder).parts)  # once per folder, not per file


def sort_key(p):
    """Sort key for a path: folder by folder, then the file name, so a folder's subfolders don't
    interleave (b\\1, a\\1, a\\2 became a\\1, a\\2, b\\1)."""
    folder, name = os.path.split(p)
    return _folder_key(folder), tuple(_natural(name))


def _has_text(caption):
    return 1 if caption.strip() else 0


def tidy(text):
    """A caption as it is saved: no line breaks at either end, and empty when it is only blanks."""
    return text.strip("\r\n") if text.strip() else ""


def _runs(rows):
    """Sorted `rows` as (first, last) runs of neighbours, so a change to many rows is a few signals."""
    rows = sorted(rows)
    k = 0
    while k < len(rows):
        lo = hi = rows[k]
        while k + 1 < len(rows) and rows[k + 1] == hi + 1:
            k += 1
            hi = rows[k]
        yield lo, hi
        k += 1


class History:
    """Caption changes made in the app, as steps that are undone together: one edit typed in a box, one
    find and replace, the captions one job wrote. A change is (image path, caption before, whether it
    had a caption file, caption after, whether it has a caption file after)."""

    def __init__(self):
        self.undo, self.redo = [], []
        self._ids = 0

    def group(self, label):
        """A token for changes that belong to one step, e.g. group("find and replace")."""
        self._ids += 1
        return self._ids, label

    def record(self, group, change):
        """Add a change. Returns True when the list of steps changed (not just the newest step's size)."""
        fresh = bool(self.redo)
        self.redo.clear()
        # not only the newest step: an edit made during a run must not split the run
        step = next((s for s in reversed(self.undo) if s["group"] == group), None) if group is not None else None
        if step is not None:
            step["changes"].append(change)
            return self._trim() or fresh
        self.undo.append({"group": group, "label": group[1] if group else "edit", "changes": [change]})
        del self.undo[:-UNDO_STEPS]
        self._trim()
        return True

    def _trim(self):
        """Drop the oldest steps while all of them hold more than UNDO_CHANGES captions (the newest
        step stays, whatever its size). True when one was dropped."""
        if len(self.undo) < 2:
            return False
        total = sum(len(step["changes"]) for step in self.undo)
        dropped = False
        while len(self.undo) > 1 and total > UNDO_CHANGES:
            total -= len(self.undo.pop(0)["changes"])
            dropped = True
        return dropped

    def clear(self):
        self.undo.clear()
        self.redo.clear()


def caption_path(img_path):
    return os.path.splitext(img_path)[0] + ".txt"  # (pathlib took ten times as long, for every image of an add)


def caption_clashes(paths):
    """Groups of files (images and clips) that share one caption file, e.g. photo.png and photo.jpg -> photo.txt."""
    groups = {}
    for p in paths:
        groups.setdefault(os.path.normcase(caption_path(p)), []).append(p)
    return [g for g in groups.values() if len(g) > 1]


def decode_caption(data):
    """UTF-8 (with or without BOM); captions saved by older Windows tools in the ANSI code page
    still read correctly instead of turning into replacement characters, and so do Notepad's
    "Unicode" (UTF-16 with a BOM) files, which cp1252 turned into letters with NULs between them."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def read_caption(img_path):
    """(caption, True), or ("", False) when there is no caption file. A caption file that is there but
    can't be read (locked, no permission, a folder of that name) raises OSError: treating it as
    missing let Caption All with "skip existing" caption the image and overwrite the file."""
    cp = caption_path(img_path)
    try:
        with open(cp, "rb") as f:
            return decode_caption(f.read()), True
    except (FileNotFoundError, NotADirectoryError):
        return "", False


REPLACE_TRIES = 3        # a program reading the caption file (a trainer) blocks replacing it meanwhile
REPLACE_WAIT = 0.05      # (on the UI thread, so short)


class WriteFailed(RuntimeError):
    """A caption file could not be written or removed. Unlike a refusal, it may be empty or cut short now."""


def _write_in_place(path, data):
    with open(path, "wb") as f:
        f.write(data)


def write_caption(img_path, text):
    """Write the caption file as a new file next to it, then swap it in. Writing in place emptied the
    old caption first, so a full disk, a dropped network share or a crash part way left it empty or
    cut short. Where swapping can't work, it is written in place as before: another program keeps the
    file open without allowing that, the folder allows writing but not deleting, or the longer
    temporary name is over Windows' path limit."""
    path = caption_path(img_path)
    if os.path.isfile(path) and not os.access(path, os.W_OK):  # read-only: no point in retrying
        raise PermissionError(13, "The caption file is read-only", path)
    data = text.encode("utf-8")
    tmp = f"{path}.{os.getpid()}.tmp"
    f = None
    try:
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                if data:  # or the swap can reach the disk before the text does (a power cut)
                    f.flush()
                    os.fsync(f.fileno())
        except (PermissionError, FileNotFoundError):  # can't create it (a full disk is raised)
            return _write_in_place(path, data)
        except OSError as e:  # opening it: only its name is over the limit for one name (EINVAL on Windows)
            if f is not None or e.errno not in (errno.ENAMETOOLONG, errno.EINVAL):
                raise
            return _write_in_place(path, data)
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt + 1 < REPLACE_TRIES:
                    time.sleep(REPLACE_WAIT)
        _write_in_place(path, data)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _stamp(img_path):
    """The caption file's (time written, size), or None when that can't be told. Undo uses it to see
    whether a file the app wrote is still as it wrote it. Reading the file back would say so too, but
    opening a file that was just written took 47 ms each on the machine this was measured on (a virus
    scanner looks at new files when they are first opened): four minutes for a job of 5,000 captions."""
    try:
        st = os.stat(caption_path(img_path))
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


class Saved(NamedTuple):
    """What SaveAhead did to the caption file of one image: the file's stamp now, or why it could not be written."""
    stamp: tuple = None
    error: Exception = None


class SaveAhead:
    """The caption files of a save of many. Each one waits for the disk (and a virus scanner), so one after another
    took a minute for thousands. The next few are checked and written side by side instead, each just as it would be
    alone, while the list, the messages and the undo step still follow one by one, in order.

    start() begins the next few and result() waits for one of them. Nothing else may touch those images between the two:
    let no events in before all of them were asked for."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(SAVERS, "save captions")  # it makes no thread before the first file
        self._begun, self._folders = {}, {}

    def start(self, jobs):
        """`jobs`: [(image path, what to do on a thread, or None to leave it to its turn)]."""
        self._begun = {}
        if sum(work is not None for _, work in jobs) < 2:  # one edit: nothing to do side by side
            return
        files = [self._file(path) for path, _ in jobs]
        shared = Counter(files)  # photo.png and photo.jpg: the second must see what became of the first
        for (path, work), file in zip(jobs, files):
            if work is not None and shared[file] == 1:
                self._begun[path] = self._pool.submit(work)

    def result(self, path):
        """Saved, or None: the file was not touched, and everything about it is still to be done."""
        begun = self._begun.pop(path, None)
        return None if begun is None else begun.result()

    def close(self):
        self._pool.shutdown(cancel_futures=True)

    def _file(self, path):
        """The caption file of `path`, the same for two ways to one folder (a junction, a mapped drive)."""
        folder, name = os.path.split(caption_path(path))
        if folder not in self._folders:
            self._folders[folder] = os.path.realpath(folder)
        return os.path.normcase(os.path.join(self._folders[folder], name))


def save_file(path, write, holds):
    """For SaveAhead: write() the caption file of the image `path`, if holds() says that it is still as it was."""
    try:
        if not holds():
            return None
    except RuntimeError:
        return None  # it can't be read: said when its turn comes
    try:
        write()
    except (OSError, UnicodeEncodeError) as e:
        return Saved(error=e)
    return Saved(_stamp(path))


def _remove_caption(img_path):
    try:
        os.remove(caption_path(img_path))
    except FileNotFoundError:
        pass


def _is_media(name):
    """An image or a video clip (2.0.0): what the list holds."""
    return os.path.splitext(name)[1].lower() in MEDIA_EXTS


def _is_junction(entry):
    """True when the folder `entry` (an os.DirEntry) is a Windows junction. Python treats a junction as a plain folder
    (it is not a symlink), so a walk follows it, and has to look out for one that leads back to a parent folder
    (_leads_back). Only folders are asked. Other reparse points (OneDrive placeholders) are not junctions."""
    try:
        return entry.is_junction()  # Python 3.12 and later
    except AttributeError:
        # Before 3.12: the reparse tag comes with the listing on Windows, so no extra look at the disk
        return getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT


def _leads_back(entry, folder, followed):
    """True when the junction `entry` in `folder` must not be walked: it leads to a folder around it or to one that was
    walked already (`followed`, real paths), so the walk would go round until the path is too long. Else its target is
    noted in `followed`."""
    target = os.path.normcase(os.path.realpath(entry.path))
    here = os.path.normcase(os.path.realpath(folder))
    if target in followed or here == target or here.startswith(os.path.join(target, "")):
        return True
    followed.add(target)
    return False


def collect_images(paths, recursive=False, unreadable=None, listing=None):
    """Image and video clip files in `paths` (files, or folders and optionally their subfolders; symlinks to
    folders are not followed, junctions are unless they lead back). Folders that can't
    be listed are skipped and appended to `unreadable` when given. When `listing` is a dict, it gets
    {normcase(folder): normcase'd names of everything in it} for every folder listed, which
    load_entries() uses to skip opening caption files that don't exist."""
    out = []
    folders = []
    for p in paths:
        if os.path.isdir(p):
            folders.append(p)
        elif _is_media(p) and os.path.isfile(p):
            out.append(p)
    followed = {os.path.normcase(os.path.realpath(d)) for d in folders} if recursive else set()
    while folders:
        d = folders.pop()
        names = set()
        try:
            with os.scandir(d) as it:  # on Windows the listing already says file or folder: no stat per file
                for e in it:
                    # every name, folders too: a folder called photo.txt is a caption that can't be read
                    names.add(os.path.normcase(e.name))
                    try:
                        if e.is_file():
                            if _is_media(e.name):
                                out.append(e.path)
                        elif recursive and e.is_dir(follow_symlinks=False) \
                                and not (_is_junction(e) and _leads_back(e, d, followed)):
                            folders.append(e.path)
                    except OSError:
                        pass
        except OSError:
            if unreadable is not None:
                unreadable.append(d)
            continue
        if listing is not None:
            listing[os.path.normcase(os.path.normpath(d))] = names
    return out


def unique_new(paths, known=()):
    """`paths` normalised, without duplicates or paths already in `known` (normcase'd keys). Windows
    paths are case-insensitive: C:\\A\\x.png and c:\\a\\X.PNG are the same file."""
    seen = set(known)
    new = []
    for p in map(os.path.normpath, paths):
        key = os.path.normcase(p)
        if key not in seen:
            seen.add(key)
            new.append(p)
    return new


def load_entries(paths, progress=None, listing=None):
    """List entries for `paths`, sorted, with their captions read. Touches only the disk, so it can
    run off the UI thread; progress(n) is called now and then with the number read so far. With the
    `listing` collect_images() filled in, captions its folders don't have aren't opened at all: a
    failed open costs about as much as reading a caption, and new datasets have none."""
    entries = []
    for i, p in enumerate(sorted(paths, key=sort_key), 1):
        folder, name = os.path.split(caption_path(p))
        names = listing.get(os.path.normcase(folder)) if listing else None
        e = {"path": p, "caption": "", "has_file": False, "status": IDLE}
        if names is None or os.path.normcase(name) in names:
            try:
                e["caption"], e["has_file"] = read_caption(p)
            except OSError as err:
                # there, but unreadable: shown in red, and Caption All leaves it alone
                e.update(has_file=True, status=ERROR, unreadable=str(err))
        entries.append(e)
        if progress and i % 500 == 0:
            progress(i)
    return entries


class _ThumbSignals(QObject):
    done = Signal(str, QImage)

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.running = set()  # paths a pool thread is decoding right now


class _ThumbJob(QRunnable):
    def __init__(self, path, signals):
        super().__init__()
        self.path, self.signals = path, signals

    def run(self):
        with self.signals.lock:
            self.signals.running.add(self.path)
        try:
            img = self._load()
        finally:
            with self.signals.lock:
                self.signals.running.discard(self.path)
        self.signals.done.emit(self.path, img)

    def _load(self):
        if video.is_video(self.path):
            # the clip's middle frame; a null image (no ffmpeg, an unreadable clip) shows a plain placeholder
            try:
                return QImage.fromData(video.middle_frame(self.path, THUMB_GEN))
            except Exception:  # noqa: BLE001
                return QImage()
        r = QImageReader(self.path)
        r.setAutoTransform(True)
        sz = r.size()
        scaled = None
        if sz.isValid() and max(sz.width(), sz.height()) > THUMB_GEN:
            scaled = sz.scaled(THUMB_GEN, THUMB_GEN, Qt.KeepAspectRatio)
            r.setScaledSize(scaled)
        return decode_gate.read(r, sz, scaled)


class _MarkSignals(QObject):
    loaded = Signal(object, object, int)  # what was asked, what was found, tries left (-1: the whole answer is there)
    busy = Signal()                       # marks are waiting: another window is using the file
    problem = Signal(str)


_VISION_KEYS = ("vision", "vision_issue", "vision_code", "not_seen")  # what an item holds about its caption as it is now


# These run one at a time and in the order they were asked for, mostly on the model's marks thread (see _use_store).
def _mark_job(store, sig, work):
    before = store.problem
    work()
    try:
        if store.problem and store.problem != before:
            sig.problem.emit(store.problem)
        if store.pending and not store.memory_only:
            sig.busy.emit()
    except RuntimeError:  # the window is gone
        pass


def _read_marks(store, sig, asked, tries):
    """The stored marks of `asked` ([(image path, caption)]) and what the image check found for them, each with
    whether it fits that caption."""
    def work():
        paths, captions = [p for p, _ in asked], dict(asked)
        found = store.get_many(paths)
        findings = {} if store.busy else store.get_findings(paths)
        left = tries - 1 if store.busy else -1
        answer = tuple({p: (kept, marks.fingerprint(captions[p]) == kept[0]) for p, kept in rows.items()}
                       for rows in (found, findings))
        try:
            sig.loaded.emit(asked, answer, left)
        except RuntimeError:
            pass
    _mark_job(store, sig, work)


def _close_marks(store):
    for _ in range(MARKS_CLOSE * 4):  # each try waits marks.TIMEOUT for another window
        if store.flush() or store.memory_only:
            break
    store.close()


class ImageModel(QAbstractListModel):
    stats_changed = Signal()
    history_changed = Signal()   # there is something else to undo or redo now
    disk_replaced = Signal(str)  # (image path) typed text was saved over a caption another program had written
    marks_problem = Signal(str)  # a sentence for the log and the status bar: the review marks can't be kept as usual

    def __init__(self, store=None):
        super().__init__()
        # dicts: path, caption, has_file, status (+ unreadable: error text; issues: what the caption
        # check found; cut_off: the model's reply hit the token limit; ok: the caption, while the mark
        # "checked" fits it, and ok_codes: the problems that mark hides; mark: the stored mark (fingerprint, codes),
        # also when it is for another caption, None for none, not there while it isn't read yet; rank: the place in
        # the sorted grid; own: the check's cached look at this caption; unsaved: typed text a save failed for;
        # find: what the image check found (fingerprint, vision_check.Finding), kept as mark is; vision: that Finding
        # while it fits the caption, with vision_issue and vision_code (the mark's code for it); not_seen: why the
        # last try to check this caption gave nothing)
        self.items = []
        self.index_of = {}       # path -> row
        self.history = History()
        self._recording = True   # off while undo / redo write captions themselves
        self.review = 0          # images the "Needs review" filter shows
        self.failed = 0          # images whose status was ERROR at the last recheck
        self.problems = {}       # check code -> how many images show it, in check.CODES order, only those that occur
        self._checked = 0        # images whose caption is marked as checked, kept up to date
        self._failed = 0         # images whose status is ERROR now, kept up to date (see _put_status)
        self._next_rank = 0      # for the next image added: after all others, whatever the order
        self._store_marks = store or marks.Marks()
        self._marks_thread = ThreadPoolExecutor(1, "marks")  # Python waits for it at exit: no mark is lost
        self._marks_open = True
        self._marks_last = None  # the newest job given to the thread
        self._marks_slow = False
        self._marks_pruned = False
        self._mark_sig = _MarkSignals()
        self._mark_sig.loaded.connect(self._marks_loaded)
        self._mark_sig.busy.connect(self._marks_busy)
        self._mark_sig.problem.connect(self.marks_problem)
        self._marks_timer = QTimer(self, singleShot=True, interval=MARKS_RETRY_MS)
        self._marks_timer.timeout.connect(self._retry_marks)
        self._marks_again = []   # [(asked, tries left)]: images whose marks could not be read yet
        # flagged words, checks off, caption suffix, prefix, trigger word, required words, banned words,
        # folder settings, token limit
        self._review_opts = ((), frozenset(), "", "", "", (), (), {}, 0)
        self._find_word = check.word_finder(())
        self._find_banned = check.word_finder(())
        self._opts_version = 0
        self._look_from = 0      # where the check's last pass ran out of time
        self._review_timer = QTimer(self, singleShot=True)
        self._review_timer.timeout.connect(lambda: self.recheck(full=False))
        self.captioned = 0       # items with a non-blank caption, kept up to date (counting on every
                                 # save scanned the whole list: clearing 5,000 of 20,000 took 75 s)
        self.clips = 0           # items that are video clips, kept up to date for the same reason
        self.cache = OrderedDict()  # path -> thumbnail QPixmap, least recently drawn first
        self.cache_bytes = 0
        self.pending = set()
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(4)
        self.sig = _ThumbSignals()
        self.sig.done.connect(self._thumb_ready)

    # -- Qt model API
    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def flags(self, index):
        return super().flags(index) | Qt.ItemIsEditable

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        it = self.items[index.row()]
        if role == Qt.DisplayRole:
            return os.path.basename(it["path"])
        if role == Qt.EditRole:
            return it["caption"]
        if role == Qt.ToolTipRole:
            notes = "".join(f"\n • {m}" for _, m in it.get("issues", ()))
            seen = "\n".join(self.vision_notes(index.row()))
            return (it["path"] + (f"\n\nNeeds review:{notes}" if notes else "")
                    + (f"\n\n{seen}" if seen else "")
                    + ("\n\nMarked as checked" if "ok" in it else ""))
        if role == CheckedRole:
            return "ok" in it
        if role == ReviewRole:
            return ", ".join(check.TAGS[c] for c, _ in it.get("issues", ()))
        if role == PathRole:
            return it["path"]
        if role == StatusRole:
            return it["status"]
        if role == HasFileRole:
            return it["has_file"]
        if role == IsVideoRole:
            return video.is_video(it["path"])
        if role == UnsavedRole:
            return it.get("unsaved")
        if role == Qt.DecorationRole:
            p = it["path"]
            pm = self.cache.get(p)
            if pm is not None:
                self.cache.move_to_end(p)
                return pm
            if p not in self.pending:
                self.pending.add(p)
                self.pool.start(_ThumbJob(p, self.sig))
            return None
        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role == Qt.EditRole and index.isValid():
            return self._save_typed(index.row(), str(value))
        return False

    def _save_typed(self, row, text):
        """set_caption for text typed by hand. A caption another program wrote since goes into the list first, so
        that undo brings that one back, not the older one. Text that can't be saved is kept (UnsavedRole)."""
        it = self.items[row]
        unreadable = it.get("unreadable")
        disk = None
        try:
            # nothing to save when the text is the list's caption, or still empty with no file
            if tidy(text) != it["caption"] or (tidy(text) and not it["has_file"]):
                disk = self.changed_on_disk(row)
                if disk and disk.strip():  # (deleted or emptied: undo has the list's caption, the only one left)
                    self.show_caption(row, disk)
                else:
                    disk = None
            saved = self.set_caption(row, text)
        except RuntimeError:
            if not (unreadable and it["caption"]):  # not over a caption that is shown for the first time now
                it["unsaved"] = text
            raise
        it.pop("unsaved", None)
        it.pop("clash", None)
        if saved and disk is not None:
            self.disk_replaced.emit(it["path"])
        return saved

    def forget_unsaved(self, path):
        """The user threw the typed text away (Esc in its box, or closing the preview without saving)."""
        row = self.index_of.get(path)
        if row is not None:
            self.items[row].pop("unsaved", None)
            self.items[row].pop("clash", None)

    # -- thumbnails
    def drop_queued_thumbs(self):
        """Forget thumbnail jobs that haven't started (e.g. for cards scrolled past); the
        cards now on screen ask again when they repaint."""
        self.pool.clear()
        with self.sig.lock:
            self.pending = set(self.sig.running)

    @staticmethod
    def _pixmap_bytes(pm):
        return pm.width() * pm.height() * max(1, pm.depth()) // 8

    def _uncache(self, path):
        pm = self.cache.pop(path, None)
        if pm is not None:
            self.cache_bytes -= self._pixmap_bytes(pm)

    def _thumb_ready(self, path, img):
        self.pending.discard(path)
        if path not in self.index_of:
            return  # removed from the list while it was decoding
        pm = QPixmap.fromImage(img) if not img.isNull() else QPixmap()
        self._uncache(path)
        self.cache[path] = pm
        self.cache_bytes += self._pixmap_bytes(pm)
        while self.cache_bytes > CACHE_BYTES and len(self.cache) > 1:
            self._uncache(next(iter(self.cache)))
        i = self.index(self.index_of[path])
        self.dataChanged.emit(i, i, [Qt.DecorationRole])

    # -- mutation
    def known_keys(self):
        return {os.path.normcase(p) for p in self.index_of}

    def add_entries(self, entries):
        """Append entries from load_entries(), skipping images already in the list. Returns how many."""
        known = self.known_keys()
        fresh = []
        for e in entries:
            key = os.path.normcase(e["path"])
            if key not in known:  # another add may have listed it since this batch was scanned
                known.add(key)
                fresh.append(e)
        entries = fresh
        if not entries:
            return 0
        start = len(self.items)
        self.beginInsertRows(QModelIndex(), start, start + len(entries) - 1)
        for e in entries:
            self.index_of[e["path"]] = len(self.items)
            self.items.append(e)
            e["rank"] = self._next_rank
            self._next_rank += 1
            self.captioned += _has_text(e["caption"])
            self.clips += video.is_video(e["path"])
            self._failed += e["status"] == ERROR
        self.endInsertRows()
        self._read_marks([(e["path"], e["caption"]) for e in entries])
        self._stale()
        self.stats_changed.emit()
        return len(entries)

    def add_paths(self, paths):
        """Add image files now, on this thread (the window scans folders in the background instead)."""
        return self.add_entries(load_entries(unique_new(paths, self.known_keys())))

    def remove_rows(self, rows):
        # contiguous runs, last first, so each run is one removal instead of one per row
        rows = sorted(set(rows), reverse=True)
        k = 0
        while k < len(rows):
            hi = lo = rows[k]
            while k + 1 < len(rows) and rows[k + 1] == lo - 1:
                k += 1
                lo = rows[k]
            self.beginRemoveRows(QModelIndex(), lo, hi)
            for it in self.items[lo:hi + 1]:
                self._uncache(it["path"])
                self.captioned -= _has_text(it["caption"])
                self._checked -= "ok" in it
                self.clips -= video.is_video(it["path"])
                self._failed -= it["status"] == ERROR
            del self.items[lo:hi + 1]
            self.endRemoveRows()
            k += 1
        self.index_of = {it["path"]: i for i, it in enumerate(self.items)}
        self._stale()
        self.stats_changed.emit()

    def clear(self):
        self.beginResetModel()
        self.items, self.index_of, self.captioned, self.review, self.failed = [], {}, 0, 0, 0
        self.clips = self._checked = self._failed = self._next_rank = 0
        self.problems = {}
        self.cache.clear()
        self.cache_bytes = 0
        self.endResetModel()
        self.history.clear()  # its images are off the list: nothing to undo on
        self.history_changed.emit()
        self.stats_changed.emit()

    def set_caption(self, row, text, force=False, stats=True, group=None, saved=None):
        """Save `text` as the caption of `row`. stats=False leaves stats_changed to the caller, for
        many captions at once. Changes given the same `group` (History.group) are undone together.
        `saved`: SaveAhead has been at the file already (save_work), and this is how that went."""
        it = self.items[row]
        text = tidy(text)
        if it.get("unreadable"):
            self._recheck_unreadable(row, text)
        if self._as_it_was(it, text, force):
            return False
        try:
            if saved is None:
                write_caption(it["path"], text)
            elif saved.error is not None:
                raise saved.error
        except OSError as e:
            self._put_status(it, ERROR)
            self._changed(row)
            raise WriteFailed(f"Could not write {caption_path(it['path'])}: {e}")
        before, had_file = it["caption"], it["has_file"]
        self._store(it, text)
        it["stamp"] = _stamp(it["path"]) if saved is None else saved.stamp
        if it["status"] in (BUSY, QUEUED, ERROR):
            self._put_status(it, IDLE)
        self._changed(row)
        if self._recording and (tidy(before) != text or not had_file):
            if self.history.record(group, (it["path"], before, had_file, text, True)):
                self.history_changed.emit()
        if stats:
            self.stats_changed.emit()
        return True

    @staticmethod
    def _as_it_was(it, text, force):
        """Whether there is nothing to save: the file holds `text`, or nothing was typed and an empty file would be made."""
        return text == it["caption"] and (it["has_file"] or not text) and not force

    def save_work(self, path, text, holds, has_file=True, force=False):
        """What SaveAhead can do for set_caption() or _put(): a function for a thread, or None when the caption of `path`
        has to wait for its turn. holds(row) is asked on the thread, just before the file is written."""
        row = self.index_of.get(path)
        if row is None or self.items[row].get("unsaved") is not None or self.items[row].get("unreadable"):
            return None
        text = tidy(text)
        if not (has_file or text):
            write = functools.partial(_remove_caption, path)
        elif self._as_it_was(self.items[row], text, force):
            return None
        else:
            write = functools.partial(write_caption, path, text)
        return functools.partial(save_file, path, write, lambda: holds(row))

    # -- undo / redo
    def undo(self, progress=None, every=SAVE_TOGETHER):
        """Take back the newest step. Returns (what it was, captions put back, captions left alone), or
        None when there is nothing to undo. A caption is left alone when it is no longer what the step
        made it (changed on disk since, or its image is off the list), or when text typed for it could
        not be saved yet: that text would be lost. `progress` is called before each `every` captions with how
        many came before them; it may let events in, so the row is looked up after it."""
        return self._replay(self.history.undo, self.history.redo, True, progress, every)

    def redo(self, progress=None, every=SAVE_TOGETHER):
        return self._replay(self.history.redo, self.history.undo, False, progress, every)

    @staticmethod
    def _step(change, back):
        """(image path, the caption it has now, the one it gets, whether it gets a file) to undo or redo `change`."""
        path, before, had_file, after = change[:4]
        has_file = change[4] if len(change) > 4 else True  # (a change of four: it wrote a caption file)
        return (path, after, before, had_file) if back else (path, before, after, has_file)

    def _step_work(self, path, now, to, has_file):
        row = self.index_of.get(path)
        return path, self.save_work(path, to, lambda row: self._holds(row, now), has_file,
                                    force=row is not None and not self.items[row]["has_file"])  # as in _put

    def _replay(self, src, dst, back, progress, every):
        if not src:
            return None
        step = src.pop()
        done, left = [], 0
        changes = step["changes"][::-1] if back else step["changes"]
        ahead = SaveAhead()
        self._recording = False
        try:
            for n, change in enumerate(changes):
                if n % every == 0:
                    if progress:
                        progress(n)
                    ahead.start([self._step_work(*self._step(c, back)) for c in changes[n:n + every]])
                path, now, to, has_file = self._step(change, back)
                saved = ahead.result(path)
                row = self.index_of.get(path)
                try:
                    if saved is None and (row is None or self.items[row].get("unsaved") is not None
                                          or not self._holds(row, now)):
                        left += 1
                        continue
                    self._put(row, to, has_file, saved)
                    done.append(change)
                except RuntimeError:
                    left += 1
        finally:
            ahead.close()
            self._recording = True
        if done:  # what wasn't changed isn't there to change back
            dst.append(dict(step, changes=done[::-1] if back else done))
        self.history_changed.emit()
        self.stats_changed.emit()
        return step["label"], len(done), left

    def _holds(self, row, text):
        """True when the caption of `row` is `text`, in the list and in its file. A file the app wrote
        is told by its size and time (see _stamp); any other is read."""
        it = self.items[row]
        if it.get("unreadable") or tidy(it["caption"]) != tidy(text):
            return False
        if it.get("stamp") and _stamp(it["path"]) == it["stamp"]:
            return True
        try:
            return tidy(read_caption(it["path"])[0]) == tidy(text)
        except OSError:
            return False

    def changed_on_disk(self, row):
        """The caption file's text when it is no longer what the list holds for `row` (another program
        changed it since it was loaded or last written here), else None. Looked at the way undo does:
        a file the app wrote is told by its size and time, any other is read. A file that is there but
        can't be read raises RuntimeError: what it holds is unknown, so it is not written over."""
        it = self.items[row]
        if it.get("unreadable"):
            return None  # set_caption looks at those itself
        if it.get("stamp") and _stamp(it["path"]) == it["stamp"]:
            return None
        try:
            disk = read_caption(it["path"])[0]
        except OSError as e:
            raise RuntimeError(f"Could not read {caption_path(it['path'])} ({e}), so it was left as it is") from None
        return None if tidy(disk) == tidy(it["caption"]) else disk

    def _put(self, row, text, has_file, saved=None):
        it = self.items[row]
        if has_file or tidy(text):
            self.set_caption(row, text, force=not it["has_file"], stats=False, saved=saved)
            return
        # there was no caption file before: take away the one that was made, rather than leave an
        # empty file a trainer may count as a caption
        try:
            if saved is None:
                _remove_caption(it["path"])
            elif saved.error is not None:
                raise saved.error
        except OSError as e:
            raise WriteFailed(f"Could not remove {caption_path(it['path'])}: {e}")
        self.captioned -= _has_text(it["caption"])
        it["caption"], it["has_file"] = "", False
        for k in ("cut_off", "stamp", "unsaved", "clash"):
            it.pop(k, None)
        self._fit_mark(it)
        self._fit_finding(it)
        if it["status"] == ERROR:
            self._put_status(it, IDLE)
        self._changed(row)
        self._stale()

    def check_put_back(self, row, expect, expect_file):
        """Why put_back() would leave the caption of `row` alone, in plain words; "" when it would not. Writes nothing.
        A list that is behind its file (another program changed it, or a write failed half way) is brought up to date;
        `expect` is what the user was shown, so when the file holds that, putting back goes ahead."""
        it = self.items[row]
        name = os.path.basename(caption_path(it["path"]))
        if it.get("unsaved") is not None:
            return f"{name} was left as it is: text typed for this caption isn't saved yet"
        if it.get("unreadable"):
            return f"{name} was left as it is: it couldn't be read ({it['unreadable']})"
        try:
            disk = self.changed_on_disk(row)
        except RuntimeError as e:
            return str(e)
        exists = os.path.exists(caption_path(it["path"]))
        if disk is not None:
            self.show_caption(row, disk, exists)
            if tidy(disk) != tidy(expect):
                return f"{name} was left as it is: another program changed it"
        if exists != it["has_file"]:  # an empty caption, whose file was made or deleted elsewhere
            self.show_caption(row, it["caption"], exists)
        # "no caption file" is also true of an empty one: neither holds anything
        if tidy(it["caption"]) != tidy(expect) or (expect_file and not exists):
            return f"{name} was left as it is: its caption was changed since"
        return ""

    def put_back_work(self, path, text, has_file, expect, expect_file):
        """save_work() for put_back(): only where check_put_back() would find the list and the file as they should be."""
        row = self.index_of[path]
        it = self.items[row]
        if tidy(it["caption"]) != tidy(expect) or (expect_file and not it["has_file"]):
            return None

        def holds(row):
            return self.changed_on_disk(row) is None and os.path.exists(caption_path(path)) == it["has_file"]
        return self.save_work(path, text, holds, has_file, force=not it["has_file"])

    def put_back(self, row, text, has_file, expect, expect_file, group=None, checked=False, saved=None):
        """Make `text` the caption of `row` again, or with has_file=False take its caption file away, but only while the
        caption is still `expect` (expect_file: it has a file). Returns "" when done, else why not, in plain words. It
        can be undone, together with the other changes of `group`; with a group, stats_changed is left to the caller.
        checked=True: check_put_back() was asked just now, so "why not" is a write that failed, not a refusal. `saved`: as
        in set_caption()."""
        why = "" if checked else self.check_put_back(row, expect, expect_file)
        if why:
            return why
        it = self.items[row]
        before, had_file = it["caption"], it["has_file"]
        has_file = bool(has_file or tidy(text))  # as _put does: text is never thrown away
        recording, self._recording = self._recording, False  # set_caption can't record a file that is taken away
        try:
            self._put(row, text, has_file, saved)
        except RuntimeError as e:
            return str(e)
        except UnicodeEncodeError as e:  # raised before the file is touched
            return f"{os.path.basename(caption_path(it['path']))} has a character that can't be saved: {e}"
        finally:
            self._recording = recording
        if self._recording and (tidy(before) != tidy(text) or had_file != has_file):
            if self.history.record(group, (it["path"], before, had_file, it["caption"], has_file)):
                self.history_changed.emit()
        if group is None:
            self.stats_changed.emit()
        return ""

    def _recheck_unreadable(self, row, text):
        """Before replacing a caption file that couldn't be read: it is shown empty, so the user would
        overwrite a caption they never saw. Raises unless it is gone, empty, or holds `text` already."""
        it = self.items[row]
        cp = caption_path(it["path"])
        try:
            disk, exists = read_caption(it["path"])
        except OSError as e:
            raise RuntimeError(f"Couldn't read {cp}, so it wasn't replaced: {e}")
        if exists and disk.strip() and disk != text:
            self.show_caption(row, disk)
            raise RuntimeError(f"{cp} couldn't be read when it was added, but it can now and it holds a "
                               "caption, which is now shown. Nothing was saved: edit that caption instead.")
        it.pop("unreadable", None)

    def show_caption(self, row, text, has_file=True):
        """Show `text`, read from the caption file, without writing it (the file changed on disk).
        has_file=False: the file is gone (deleted elsewhere), so an undo later removes it instead of
        writing an empty one."""
        it = self.items[row]
        self._store(it, text)
        it["has_file"] = has_file
        self._put_status(it, IDLE)
        self._changed(row)
        self.stats_changed.emit()

    def _store(self, it, text):
        self.captioned += _has_text(text) - _has_text(it["caption"])
        it["caption"], it["has_file"] = text, True
        for k in ("unreadable", "cut_off", "stamp", "unsaved", "clash"):  # those were about the caption it had
            it.pop(k, None)
        self._fit_mark(it)
        self._fit_finding(it)
        self._stale()

    def _put_status(self, it, status):
        """The one way a listed image's status changes, so that the count of failed images stays right."""
        self._failed += (status == ERROR) - (it["status"] == ERROR)
        it["status"] = status

    def set_status(self, path, status):
        row = self.index_of.get(path)
        if row is not None and self.items[row]["status"] != status:
            self._put_status(self.items[row], status)
            self._changed(row)
            self._stale()  # a failed image is one to review

    # -- caption check
    def set_review_options(self, words=(), skip=(), suffix="", prefix="", trigger="", required=(), banned=(),
                           folders=None, limit=0):
        """What the caption check looks for: words to flag, the checks switched off (check.CODES) and
        the fixed texts the app adds to the end and the start of generated captions. `required` and
        `banned` are lists of words; the suffix, prefix and required words may hold placeholders, filled
        for each image with the `trigger` word. Every caption is looked at again, in slices (seconds at
        20,000 long captions). `folders` is the folder_settings table: an image in a folder with its own
        prefix, suffix or trigger word is checked against those (the required words get its trigger word).
        `limit` is the token limit of what is trained for (0: none); a caption that lacks its image's trigger
        word is counted with it."""
        opts = (tuple(words), frozenset(skip), suffix, prefix, trigger, tuple(required), tuple(banned),
                copy.deepcopy(folders) if folders else {}, max(0, int(limit or 0)))
        if opts != self._review_opts:
            self._review_opts = opts
            self._find_word = check.word_finder(opts[0])
            self._find_banned = check.word_finder(opts[6])
            self._opts_version += 1
            self.recheck(full=False)

    def _stale(self):
        if not self._review_timer.isActive():
            self._review_timer.start(RECHECK_MS)

    def _look_all(self, deadline=None):
        """check.inspect() every caption that changed since it was last looked at (or all of them, after
        the options changed); the results are kept on the images. With a `deadline` (time.perf_counter),
        stops there and returns False when captions are left. Every pass looks at one caption at
        least, and goes on from where the last one stopped, so a long list can't hold it up for good."""
        n = len(self.items)
        start = self._look_from if self._look_from < n else 0
        look, looked = self._looker(), 0
        for k in range(n):
            it = self.items[(start + k) % n]
            if self._unseen(it):
                if deadline is not None and looked and time.perf_counter() > deadline:
                    self._look_from = (start + k) % n
                    return False
                look(it)
                looked += 1
        self._look_from = 0
        return True

    def _unseen(self, it):
        own = it.get("own")
        return own is None or own[1] != self._opts_version or own[0] != it["caption"]

    def _looker(self):
        """A function that looks at the caption of one image with the options as they are now."""
        version, find = self._opts_version, self._find_word
        suffix, prefix, trigger, required = self._review_opts[2:6]
        folders, seen = self._review_opts[7], {}
        limit = self._review_opts[8]
        find_banned = self._find_banned

        def look(it):
            path = it["path"]  # the prefix, suffix and required words can differ per image
            trig, pre, suf = trigger, prefix, suffix
            if folders:  # its folder's own prefix, suffix and trigger word
                ov = folder_settings.for_image(path, folders, seen)
                if ov:
                    trig, pre, suf = ov.get("trigger", trig), ov.get("prefix", pre), ov.get("suffix", suf)
            it["own"] = (it["caption"], version, check.inspect(
                it["caption"], find, placeholders.fill(suf, path, trig),
                placeholders.fill(pre, path, trig),
                [placeholders.fill(w, path, trig) for w in required], find_banned, limit, trig))
        return look

    def recheck(self, full=True):
        """Run the caption check over the list and mark what it finds (see check.py). full=False is
        the check that follows changes by itself: looking at 20,000 new captions takes about a second,
        so it does a slice of that at a time and lets the window breathe in between."""
        self._review_timer.stop()
        if not self._look_all(None if full else time.perf_counter() + LOOK_SLICE):
            self._review_timer.start(LOOK_GAP_MS)
            return
        skip = self._review_opts[1]
        found = check.review([it["own"][2] for it in self.items], skip)
        changed, review, failed, counts = [], 0, 0, Counter()
        for row, (it, issues) in enumerate(zip(self.items, found)):
            if it.get("cut_off") and "cut" not in skip and it["caption"].strip():
                issues = (("cut", CUT_OFF_NOTE),) + tuple(i for i in issues if i[0] != "cut")
            if it.get("vision_issue") and "vision" not in skip:
                last = len(issues) - any(c == "toolong" for c, _ in issues)  # the order of check.CHECKS
                issues = issues[:last] + (it["vision_issue"],) + issues[last:]
            if issues and "ok" in it:  # only what was showing when it was marked; anything else is news
                hide = self._hidden(it)
                issues = tuple(i for i in issues if i[0] not in hide)
            if issues != it.get("issues", ()):
                it["issues"] = issues
                changed.append(row)
            if issues:
                counts.update({c for c, _ in issues})
            review += bool(issues) or it["status"] == ERROR
            failed += it["status"] == ERROR
        self.problems = {c: counts[c] for c in check.CODES if counts[c]}
        self._tell(changed, [ReviewRole, Qt.ToolTipRole])
        if changed or review != self.review or failed != self.failed:  # a flagged image that fails is in review already
            self.review, self.failed = review, failed
            self.stats_changed.emit()

    def token_note(self, row, text=None):
        """For the preview: "about 92 of 77 tokens" for the caption of `row`, or for `text` being typed into it,
        counted as the check counts it. "" with no limit set or nothing written."""
        limit, trigger, folders = self._review_opts[8], self._review_opts[4], self._review_opts[7]
        it = self.items[row]
        text = (it["caption"] if text is None else text).strip()
        if not limit or not text:
            return ""
        trigger = folder_settings.for_image(it["path"], folders).get("trigger", trigger)
        return f"about {check.token_count(text, limit, trigger)} of {limit} tokens"

    def only_too_long(self, row):
        """True when the check flags `row` for its length in tokens and nothing else (not a failed image)."""
        it = self.items[row]
        return it["status"] != ERROR and check.only_too_long(it.get("issues", ()))

    def flagged_by_model_only(self, row):
        """True when all that is wrong with `row` is that the model thinks a detail doesn't match the image, or that
        and its length (not a failed image)."""
        it = self.items[row]
        issues = it.get("issues", ())
        return it["status"] != ERROR and any(c == "vision" for c, _ in issues) and not check.sure(issues)

    # -- what the image check found (vision_check.py). Nothing here writes a caption.
    def finding(self, row):
        """The vision_check.Finding for the caption of `row` as it is now, or None: not checked against the image."""
        return self.items[row].get("vision")

    def set_finding(self, path, text, finding):
        """Keep what the check found for the caption `text` of the image, also when nothing was wrong. Returns False,
        with nothing kept, when that is no longer its caption."""
        row = self.index_of.get(path)
        if row is None or self.items[row]["caption"] != text or not text.strip():
            return False
        it = self.items[row]
        it["find"] = marks.fingerprint(text), finding
        self._fit_finding(it)
        self._changed(row)
        self._stale()
        self._use_store(1, _mark_job, functools.partial(self._store_marks.set_findings, [(path, text, finding)]))
        return True

    def quieted(self, row):
        """True when the user's mark hides what the check found about this image."""
        return "vision" in self._hidden(self.items[row])

    def set_not_seen(self, path, text, why):
        """The check of the caption `text` gave nothing: `why` is said with the image until it is checked or its
        caption changes. An earlier finding for it stays."""
        row = self.index_of.get(path)
        if row is not None and self.items[row]["caption"] == text:
            self.items[row]["not_seen"] = why
            self._changed(row)

    @staticmethod
    def _fit_finding(it, fits=None):
        """After the caption or the finding of `it` changed: "vision" is there only while the finding is for this
        caption (`fits`, when that is known already)."""
        for k in _VISION_KEYS:
            it.pop(k, None)
        find = it.get("find")
        if fits is None:
            fits = find and it["caption"].strip() and marks.fingerprint(it["caption"]) == find[0]
        if fits:
            it["vision"], it["vision_code"] = find[1], find[1].mark_code
            it["vision_issue"] = check.vision_issue(find[1].wrong)

    @staticmethod
    def _hidden(it):
        """The codes the user's mark on `it` hides. "vision" is one only for the very details that were showing."""
        hide = it.get("ok_codes") or frozenset()
        return hide | {"vision"} if it.get("vision_code") in hide else hide

    def vision_notes(self, row):
        """What the image check has to say about the caption of `row`, in lines for the tooltip and the preview, besides
        the problem it may have (that is one of the issues). [] when it was never checked."""
        it = self.items[row]
        found, tried = it.get("vision"), it.get("not_seen")
        lines = []
        if found is None:
            return [f"Not checked against the image: {tried}"] if tried else []
        if found.wrong:
            if not any(c == "vision" for c, _ in it.get("issues", ())):  # hidden by the mark or switched off
                lines.append("Checked against the image: the model thinks this may not match: "
                             + ", ".join(check.detail(*e) for e in found.wrong))
        else:
            lines.append("Checked against the image: the model found nothing that doesn't match")
        if found.missing:
            lines.append("The model also sees, and the caption leaves out: " + "; ".join(found.missing))
        if tried:
            lines.append(f"That is from an earlier check. The last one gave nothing: {tried}")
        return lines

    def mark_cut_off(self, path):
        """The caption just saved for `path` was cut off by the token limit."""
        row = self.index_of.get(path)
        if row is not None:
            self.items[row]["cut_off"] = True
            self._stale()

    # -- marks: captions the user looked at and found fine
    def checked(self, row):
        """True when the user marked the caption of `row`, as it is now, as checked."""
        return "ok" in self.items[row]

    def checked_count(self):
        return self._checked

    def mark_checked(self, rows):
        """The user looked at these captions and they are fine, until they change: the problems they have now are no
        longer for review, another one that comes up later is. Images without a caption, and those with typed text
        that isn't saved, are left out. Returns how many were marked."""
        rows = [r for r in sorted(set(rows)) if self.items[r]["caption"].strip()
                and self.items[r].get("unsaved") is None]
        if not rows:
            return 0
        self._let_store_finish(len(rows))
        look = self._looker()
        for row in rows:  # typed a moment ago, say: the check may not have come to it yet
            if self._unseen(self.items[row]):
                look(self.items[row])
        self.recheck(full=False)
        skip, todo = self._review_opts[1], []
        for row in rows:
            it = self.items[row]
            codes = {c for c, _ in it["own"][2][0] if c not in skip}
            codes.update(c for c, _ in it.get("issues", ()) if c in check.SET_CODES)
            if it.get("cut_off") and "cut" not in skip:
                codes.add("cut")
            if it.get("vision_code") and "vision" not in skip:
                codes.add(it["vision_code"])  # these details, not any the check may find later
            codes = frozenset(codes.union(it.get("ok_codes", ())))  # marked before: what it hid stays hidden
            self._checked += "ok" not in it
            it["mark"] = marks.fingerprint(it["caption"]), codes
            it["ok"], it["ok_codes"] = it["caption"], codes
            todo.append((it["path"], it["caption"], codes))
        self._marks_shown(rows)
        # last: two busy threads slow each other down
        self._use_store(len(todo), _mark_job, functools.partial(self._store_marks.set_many, todo))
        return len(rows)

    def unmark_checked(self, rows):
        """Take the mark off these images; what the check finds shows again. Returns how many captions had one."""
        rows = [r for r in sorted(set(rows)) if self.items[r].get("mark", True)]  # (True: not read yet)
        if not rows:
            return 0
        self._let_store_finish(len(rows))
        changed = [r for r in rows if "ok" in self.items[r]]
        for row in rows:
            self.items[row]["mark"] = None
            self._fit_mark(self.items[row])
        paths = [self.items[r]["path"] for r in rows]
        if changed:
            self._marks_shown(changed)
            self.recheck(full=False)
        self._use_store(len(paths), _mark_job, functools.partial(self._store_marks.remove_many, paths))
        return len(changed)

    def _fit_mark(self, it):
        """After the caption or the mark of `it` changed: "ok" is there only while the mark is for this caption."""
        self._checked -= "ok" in it
        it.pop("ok", None)
        it.pop("ok_codes", None)
        mark = it.get("mark")
        if mark and it["caption"].strip() and marks.fingerprint(it["caption"]) == mark[0]:
            it["ok"], it["ok_codes"] = it["caption"], mark[1]
            self._checked += 1

    def _marks_shown(self, rows):
        """The marks of `rows` changed: take the problems they hide off the cards, and tell the views."""
        counts = Counter(self.problems)
        for row in rows:
            it = self.items[row]
            issues, hide = it.get("issues", ()), self._hidden(it)
            if issues and hide:
                left = tuple(i for i in issues if i[0] not in hide)
                counts.subtract({c for c, _ in issues} - {c for c, _ in left})
                if not left and it["status"] != ERROR:
                    self.review -= 1
                it["issues"] = left
        self.problems = {c: counts[c] for c in check.CODES if counts[c] > 0}
        self._tell(rows, [CheckedRole, ReviewRole, Qt.ToolTipRole])
        self.stats_changed.emit()

    def _use_store(self, many, job, *args):
        """Run job(store, signals, *args) on the marks thread, in the order asked. For a few images it is done here at
        once, which takes a few milliseconds; not while the thread is at work or another window has the file, and
        never again once that was slow (a slow disk)."""
        if not self._marks_open:
            return
        if (many <= MARKS_DIRECT and not self._marks_slow and not self._store_marks.busy
                and (self._marks_last is None or self._marks_last.done())):
            start = time.perf_counter()
            job(self._store_marks, self._mark_sig, *args)
            self._marks_slow = time.perf_counter() - start > MARKS_SLOW
        else:
            self._marks_last = self._marks_thread.submit(job, self._store_marks, self._mark_sig, *args)

    def _let_store_finish(self, many):
        """Before work on thousands of images: a moment for marks still being written. Qt asks Python about every image
        then, and with the thread busy at the same time that took ten times as long (5 s for 20,000)."""
        if many > MARKS_DIRECT and self._marks_last is not None:
            wait([self._marks_last], timeout=1)

    def _read_marks(self, asked, tries=MARKS_TRIES):
        if asked:
            self._use_store(len(asked), _read_marks, asked, tries)

    def _marks_loaded(self, asked, found, left):
        """The marks and findings of images added a moment ago. Meanwhile an image may be gone, have another caption, or
        have been marked by the user or checked again, which is the newer one."""
        found, findings = found
        rows, seen = [], False
        for path, caption in asked:
            row = self.index_of.get(path)
            if row is None:
                continue
            it = self.items[row]
            if "find" not in it and (left < 0 or path in findings):
                it["find"], fits = findings.get(path, (None, False))
                if it["find"]:
                    self._fit_finding(it, fits if it["caption"] == caption else None)
                    seen = seen or "vision" in it
            if "mark" in it or (left >= 0 and path not in found):
                continue
            mark, fits = found.get(path, (None, False))
            it["mark"] = mark
            if mark and it["caption"] != caption:
                self._fit_mark(it)
            elif fits:
                it["ok"], it["ok_codes"] = it["caption"], mark[1]
                self._checked += 1
            if "ok" in it:
                rows.append(row)
        if rows:
            self._marks_shown(rows)
        if seen:
            self._stale()
        if left > 0:
            self._marks_again.append(([a for a in asked if a[0] not in found or a[0] not in findings], left))
            self._marks_busy()
        elif left == 0:
            self.marks_problem.emit("The saved review marks could not be read: another window keeps their file busy. "
                                    "Add the images again to see which captions were checked.")
        elif not self._marks_pruned:
            self._marks_pruned = True
            old = time.time() - marks.KEEP_SECONDS
            self._use_store(len(asked), _mark_job, functools.partial(self._store_marks.prune_before, old))

    def _marks_busy(self):
        if self._marks_open and not self._marks_timer.isActive():
            self._marks_timer.start()

    def _retry_marks(self):
        again, self._marks_again = self._marks_again, []
        self._use_store(self._store_marks.pending, _mark_job, self._store_marks.flush)
        for asked, tries in again:
            self._read_marks(asked, tries)

    def close_marks(self):
        """The window closes: write the marks that are still waiting. True when that was done in time. Marks set
        after this last until the app ends."""
        if not self._marks_open:
            return True
        self._marks_open = False
        self._marks_timer.stop()
        if self._marks_last is None:  # the thread was never needed
            _close_marks(self._store_marks)
        else:
            done = self._marks_thread.submit(_close_marks, self._store_marks)
            self._marks_thread.shutdown(wait=False)
            try:
                done.result(MARKS_CLOSE)
            except NotYet:  # Python waits for the thread before it ends
                return False
        return not self._store_marks.pending or self._store_marks.memory_only

    # -- order of the grid
    def rank(self, order, reverse=False):
        """Give every image its place in `order` as things are now. Places stay as they are until the next call, and
        images added later get the ones after all others. `reverse` is for LENGTH: longest first."""
        items = self.items
        self._let_store_finish(len(items))
        if order == PROBLEM:
            self.recheck()  # the check trails captions by a moment
            place = {c: i for i, c in enumerate(check.CODES)}
            last = len(place)

            def key(it):
                return -1 if it["status"] == ERROR else min((place[c] for c, _ in it.get("issues", ())), default=last)
        elif order == NAME:
            def key(it):
                return sort_key(it["path"])
        elif order == LENGTH:
            def key(it):
                return len(it["caption"].strip())
        elif order == ADDED:
            key = None
        else:
            raise ValueError(f"unknown order: {order}")
        ordered = sorted(items, key=key, reverse=reverse and order == LENGTH) if key else items  # equal ones: as added
        for n, it in enumerate(ordered):
            it["rank"] = n
        self._next_rank = len(items)

    def set_statuses(self, rows, status, only=None):
        """set_status for many rows, with one change signal per run of rows instead of one per row
        (0.31 s for 20,000 at the start and again at the end of every big job). With `only`, rows
        whose status isn't in it are left as they are."""
        changed = []
        for row in rows:
            it = self.items[row]
            if it["status"] != status and (only is None or it["status"] in only):
                self._put_status(it, status)
                changed.append(row)
        self._tell(changed, [StatusRole])
        if changed:
            self._stale()

    def _tell(self, rows, roles):
        """Signal a change to many rows: one signal per run of neighbours, or a single one over all of them when they
        are scattered. In a sorted grid each signal takes Qt half a millisecond, however few rows it is about."""
        runs = list(_runs(rows))
        if len(runs) > MANY_RUNS:
            runs = [(runs[0][0], runs[-1][1])]
        for lo, hi in runs:
            self.dataChanged.emit(self.index(lo), self.index(hi), roles)

    def _changed(self, row):
        i = self.index(row)
        self.dataChanged.emit(i, i)

    def captioned_count(self):
        return self.captioned

    def failed_count(self):
        """The images that failed, now. (`failed` is that number at the last recheck.)"""
        return self._failed


class FilterProxy(QSortFilterProxyModel):
    def __init__(self):
        super().__init__()
        self.mode, self.text = "all", ""
        self.reason = ""  # in mode "review": a check code, to show only the images with that problem
        self.order, self.reverse = ADDED, False
        self.term, self._term_match = "", None  # a tag or word the caption must have
        # images whose caption box is open: kept in the grid even when the filter would drop them now
        # (a recheck after another caption changed), because Qt throws a hidden row's editor away
        # unsaved. They go when the box closes.
        self.held = set()

    def hold(self, index):
        src = self.mapToSource(index)
        if src.isValid():
            self.held.add(self.sourceModel().items[src.row()]["path"])
            return self.sourceModel().items[src.row()]["path"]

    def release(self, path):
        if path in self.held:
            self.held.discard(path)
            QTimer.singleShot(0, self.refilter)  # not from inside Qt's closing of the editor

    def refilter(self):
        """Filter again now. The window's "showing N" is told when images left the grid (or came back)."""
        try:
            shown = self.rowCount()
            self.invalidateFilter()
            if self.sourceModel() is not None and self.rowCount() != shown:
                self.sourceModel().stats_changed.emit()
        except RuntimeError:  # the window was closed meanwhile
            pass

    # -- order
    def apply_order(self, order, reverse=False):
        """Sort the grid by ADDED, NAME, LENGTH or PROBLEM, once: cards don't move when captions change afterwards, and
        images added later go to the end. The same order again sorts anew. The rows of the model never change."""
        self.sourceModel().rank(order, reverse)
        self.order, self.reverse = order, bool(reverse and order == LENGTH)
        if order == ADDED:
            self.sort(-1)
        elif self.sortColumn() == 0:  # sort(0) does nothing then, whatever the new ranks are; this does sort
            self.setDynamicSortFilter(False)
            self.setDynamicSortFilter(True)
        else:
            self.sort(0)

    def sort_again(self):
        self.apply_order(self.order, self.reverse)

    def setSourceModel(self, model):
        self._src = model
        super().setSourceModel(model)

    def lessThan(self, left, right):  # 250,000 times to sort 20,000 images, so no more than this
        items = self._src.items
        return items[left.row()]["rank"] < items[right.row()]["rank"]

    def shown_rows(self):
        """The model's rows of all images shown, in the order the grid shows them."""
        return [self.mapToSource(self.index(i, 0)).row() for i in range(self.rowCount())]

    def in_shown_order(self, rows):
        """`rows` of the model as the grid shows them; those not shown come last, in the model's order."""
        n = self.rowCount()
        model = self.sourceModel()

        def place(row):
            i = self.mapFromSource(model.index(row))
            return (i.row() if i.isValid() else n), row
        return sorted(rows, key=place)

    def set_filter(self, mode=None, text=None, reason=None):
        if mode is not None:
            self.mode = mode
        if text is not None:
            self.text = text.lower()
        if reason is not None:
            self.reason = reason
        self.invalidateFilter()

    def set_term(self, term, mode=terms.TAGS):
        """Show only the images whose caption has this tag (or word); "" shows all again."""
        self.term = term
        self._term_match = terms.make_matcher(term, mode) if term.strip() else None  # built once, not per row
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        it = self.sourceModel().items[row]
        if self.held and it["path"] in self.held:
            return True
        if self._term_match is not None and not self._term_match(it["caption"]):
            return False
        has = bool(it["caption"].strip())
        if self.mode == "missing" and has:
            return False
        if self.mode == "captioned" and not has:
            return False
        if self.mode == "failed" and it["status"] != ERROR:
            return False
        if self.mode == "unchecked" and (not has or "ok" in it):
            return False
        if self.mode == "review":
            if self.reason:
                if not any(c == self.reason for c, _ in it.get("issues", ())):
                    return False
            elif not (it.get("issues") or it["status"] == ERROR):
                return False
        if self.text and self.text not in it["caption"].lower() and self.text not in os.path.basename(it["path"]).lower():
            return False
        return True
