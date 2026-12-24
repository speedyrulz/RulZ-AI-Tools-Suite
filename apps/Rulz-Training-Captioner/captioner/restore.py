"""Restore points: what captions were before a run or a bulk change wrote them. No Qt windows here.

A point is a folder <app folder>/restore/<id> with
  log.jsonl   one line per caption, on disk BEFORE that caption is written: its old and its new text
  meta.json   when, what and (once the point is closed) how many captions
  point.lock  held by the window that is writing the point (filelock.py)
The log alone is the restore point. Nothing is copied up front, so nothing freezes, and after a crash every caption
that was written is in the log. A logged caption that was never written does no harm: its file still holds the old
text, so state() says SAME.
"""
import json
import os
import re
import stat
import time
import uuid
from collections import Counter, namedtuple

from . import config, filelock

KEEP_DAYS = 30
KEEP_LAST = 10
RUN, VAST, EDIT, RESTORE = "run", "vast", "edit", "restore"

# what state() finds: the caption is the one the change wrote (can be reverted), it is the old one, it is neither,
# the image is no longer there, the caption can't be read
CHANGED, SAME, OTHER, GONE, UNREADABLE = "changed", "same", "other", "gone", "unreadable"

META, META_TMP, LOG, LOCK = "meta.json", "meta.json.tmp", "log.jsonl", "point.lock"
_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}|vast-[A-Za-z0-9_-]{1,100}")  # any other folder is not ours: never touched
TRIES, WAIT = 5, 0.05  # another window looking at a point blocks it for a moment (on the UI thread, so short)
LOOKS, LOOK_WAIT = 3, 0.01  # and a look finds a point locked by another look, which takes no time
BEING_MADE = 60        # seconds: a folder this new without a meta.json is one another window is making right now

Info = namedtuple("Info", "id created label kind count active")
Change = namedtuple("Change", "path before had_file after has_file")


class PointInUse(OSError):
    """Another open window is writing this point."""


def _root():
    return os.path.join(config.APP_DIR, "restore")  # read at call time: tests change APP_DIR


def _is_link(path):
    """A symlink or a Windows junction (which Python takes for a plain folder)."""
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == 0xA0000003  # IO_REPARSE_TAG_MOUNT_POINT


def _folders():
    """{id: folder} of what may be a point. Links and folders with another kind of name are left out."""
    out = {}
    try:
        names = os.listdir(_root())
    except OSError:
        return out
    for name in names:
        folder = os.path.join(_root(), name)
        try:
            if _ID.fullmatch(name) and os.path.isdir(folder) and not _is_link(folder):
                out[name] = folder
        except OSError:
            pass
    return out


def _remove(path):
    """Delete one file (missing is fine). On Windows another window that has it open blocks that for a moment."""
    for attempt in range(TRIES):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt + 1 == TRIES:
                raise
            time.sleep(WAIT)


# --------------------------------------------------------------------------- meta.json
def _write_meta(folder, meta):
    tmp, path = os.path.join(folder, META_TMP), os.path.join(folder, META)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(TRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # another window is reading it
                if attempt + 1 == TRIES:
                    raise
                time.sleep(WAIT)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _read_meta(folder):
    """The point's meta.json, or None when there is none or it is broken. Raises OSError when it can't be read now."""
    try:
        with open(os.path.join(folder, META), "rb") as f:
            meta = json.loads(f.read().decode("utf-8"))
    except FileNotFoundError:
        return None
    except (ValueError, RecursionError):
        return None
    if not isinstance(meta, dict):
        return None
    created = meta.get("created")
    if isinstance(created, bool) or not isinstance(created, (int, float)) or not 0 <= created < 1e11:
        return None
    if not isinstance(meta.get("label"), str) or not isinstance(meta.get("kind"), str):
        return None
    return meta


# --------------------------------------------------------------------------- log.jsonl
def _key(path):
    return os.path.normcase(path)  # C:\A\x.png and c:\a\X.PNG have the same caption


def _read_log(folder):
    """{key: [Change]}: the lines that count of every path, oldest first; paths in log order. Lines that can't be
    read (the last one, torn by a crash) are passed over. Raises OSError when the log can't be read."""
    with open(os.path.join(folder, LOG), "rb") as f:
        data = f.read()
    lines = {}
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        try:
            d = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("p"), str):
            continue
        if d.get("skip") is True:
            own = lines.get(_key(d["p"]))
            if own:
                own.pop()
        elif (isinstance(d.get("b"), str) and isinstance(d.get("a"), str)
              and isinstance(d.get("bf"), bool) and isinstance(d.get("af"), bool)):
            key = _key(d["p"])
            if not lines.get(key):
                lines.pop(key, None)  # its only line was skipped: its place in the order is the new line's
            lines.setdefault(key, []).append(Change(d["p"], d["b"], d["bf"], d["a"], d["af"]))
    return {key: own for key, own in lines.items() if own}


def _matches(text, has_file, now, exists):
    """True when a caption that reads `now` (exists: it has a file) is the caption (text, has_file). "No caption file"
    also matches an empty file: neither holds anything. An empty caption file only matches an empty file."""
    from .model import tidy
    if has_file or tidy(text):
        return exists and tidy(now) == tidy(text)
    return not tidy(now)


def _chain(own):
    """One Change for all lines of a path. A line that starts from the caption the line before it wrote, or from the
    one it was to replace (that write never came), goes on with it. Any other caption came from elsewhere in between,
    and is the one to go back to."""
    first = last = own[0]
    for c in own[1:]:
        if not (_matches(last.after, last.has_file, c.before, c.had_file)
                or _matches(last.before, last.had_file, c.before, c.had_file)):
            first = c
        last = c
    return Change(last.path, first.before, first.had_file, last.after, last.has_file)


# --------------------------------------------------------------------------- writing a point
class Point:
    """A point that is being written, made by begin(). Close it when the captions are written."""

    def __init__(self, id, folder, fd, meta):
        self.id, self._folder, self._fd, self._meta = id, folder, fd, meta
        self._f = None
        self._lines = Counter()   # key -> lines of that path that count
        self._torn = False        # the log ends in the middle of a line
        self._recount = False     # the log may hold lines that _lines doesn't know of

    def _open(self):
        path = os.path.join(self._folder, LOG)
        self._f = open(path, "ab", buffering=0)
        if os.fstat(self._f.fileno()).st_size:
            self._lines = Counter({key: len(own) for key, own in _read_log(self._folder).items()})
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                self._torn = f.read(1) != b"\n"

    @property
    def count(self):
        """How many captions have a logged change that was not skipped."""
        return len(self._lines)

    def holds_change(self, path):
        """Whether a change of `path` that was not skipped is logged here."""
        return bool(self._lines[_key(str(path))])

    @property
    def info(self):
        """What points() says about it."""
        return Info(self.id, self._meta["created"], self._meta["label"], self._meta["kind"], self.count,
                    self._f is not None)

    def _append(self, records, sync):
        """Write the records as lines, all of them or (raising OSError) none."""
        if self._f is None:
            raise OSError("The restore point is closed")
        data = "".join(json.dumps(r) + "\n" for r in records).encode("ascii")
        if self._torn:
            data = b"\n" + data
        fd = self._f.fileno()
        size = os.fstat(fd).st_size
        try:
            view = memoryview(data)
            while view:
                n = self._f.write(view)
                if not n:
                    raise OSError("The restore point could not be written")
                view = view[n:]
            if sync:
                os.fsync(fd)
        except BaseException:
            try:
                self._f.truncate(size)  # a full disk took part of it: those captions are not going to be written
            except OSError:
                self._torn = self._recount = True
            raise
        self._torn = False

    def log(self, changes):
        """Put changes [(image path, before text, had_file, after text, has_file_after)] on disk. Call it before the
        captions are written, and don't write them when it raises OSError: nothing could bring the old ones back."""
        changes = [(str(p), b, bool(bf), a, bool(af)) for p, b, bf, a, af in changes]
        if not changes:
            return
        self._append([{"p": p, "b": b, "bf": bf, "a": a, "af": af} for p, b, bf, a, af in changes], sync=True)
        for c in changes:
            self._lines[_key(c[0])] += 1

    def skip(self, path):
        """The newest logged change of `path` was not made after all. Not for a write that failed, unless holds() says
        that the old caption is still there: the line may have the only copy of it."""
        key = _key(str(path))
        if not self._lines[key]:  # (a Counter: asking adds nothing)
            return
        try:
            self._append([{"p": str(path), "skip": True}], sync=False)
        except OSError:
            pass  # the line stays: its caption still holds the old text, which state() sees
        self._lines[key] -= 1
        if not self._lines[key]:
            del self._lines[key]

    def close(self):
        """Note how many captions the point has and let go of it. A point without any is deleted."""
        if self._f is None:
            return
        f, self._f = self._f, None
        try:
            f.close()
        except OSError:
            pass
        try:
            if self._recount:
                self._lines = Counter({key: len(own) for key, own in _read_log(self._folder).items()})
            if self._lines:
                _write_meta(self._folder, dict(self._meta, count=len(self._lines)))
            else:
                fd, self._fd = self._fd, None
                _delete_locked(self._folder, fd)
        except Exception:  # noqa: BLE001
            pass  # without a count in meta.json it is counted from the log
        finally:
            fd, self._fd = self._fd, None
            filelock.release(fd)


def begin(kind, label, total=0, run_id=None):
    """A new point (a Point) to log changes to. With the `run_id` of a vast.ai run it goes on with that run's point when
    there is one. Raises OSError when it can't be made (PointInUse: another window has it), leaving nothing behind."""
    if run_id is None:
        id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    else:
        id = f"vast-{run_id}"
    if not _ID.fullmatch(id):
        raise OSError(f"{id} can't be the name of a restore point")
    folder = os.path.join(_root(), id)
    os.makedirs(_root(), exist_ok=True)
    try:
        os.mkdir(folder)
        fresh = True
    except FileExistsError:
        if run_id is None or _is_link(folder) or not os.path.isdir(folder):
            raise
        fresh = False
    fd = point = None
    try:
        for attempt in range(TRIES):
            try:
                fd = filelock.take(os.path.join(folder, LOCK))
                break
            except filelock.Held:  # maybe only a look at whether it is in use
                if attempt + 1 == TRIES:
                    raise PointInUse("Another open window is working on this restore point") from None
                time.sleep(WAIT)
        if fd is None:  # unlocked, another window could delete it while it is written
            raise OSError(f"The restore point could not be locked in {folder}")
        old = None if fresh else _read_meta(folder)
        meta = {"version": 1, "created": time.time(), "label": str(label), "kind": str(kind), "total": int(total)}
        if old:
            meta.update({k: old[k] for k in ("label", "kind", "total") if k in old})
        point = Point(id, folder, fd, meta)
        point._open()
        _write_meta(folder, meta)  # without a count: until close() writes it, the log is counted
        return point
    except BaseException as e:
        if point is not None and point._f is not None:
            point._f.close()
        if not fresh:
            filelock.release(fd)
        elif isinstance(e, PointInUse):  # another window is taking the new folder away
            _rmdir(folder)
        else:
            _delete_locked(folder, fd)
        raise


# --------------------------------------------------------------------------- reading points
def _in_use(folder):
    for attempt in range(LOOKS):
        try:
            filelock.release(filelock.take(os.path.join(folder, LOCK), create=False))
            return False
        except filelock.Held:  # maybe only by another look like this one (the window looks at its start too)
            if attempt + 1 < LOOKS:
                time.sleep(LOOK_WAIT)
    return True


def _look(id, folder):
    """The point's Info, or None for a broken one. Raises OSError when that can't be told now."""
    meta = _read_meta(folder)
    if meta is None:
        return None
    active = _in_use(folder)
    count = meta.get("count")
    try:
        if active or isinstance(count, bool) or not isinstance(count, int) or count < 0:
            count = len(_read_log(folder))  # being written, or the app crashed before close()
        else:
            os.stat(os.path.join(folder, LOG))
    except FileNotFoundError:
        return None
    return Info(id, meta["created"], meta["label"], meta["kind"], count, active)


def _newest_first(infos):
    return sorted(infos, key=lambda i: (i.created, i.id), reverse=True)


def points():
    """The points there are, newest first, without broken ones and ones that hold nothing."""
    out = []
    for id, folder in _folders().items():
        try:
            info = _look(id, folder)
        except OSError:
            continue
        if info and (info.count or info.active):
            out.append(info)
    return _newest_first(out)


def load(id):
    """The point's changes, one Change per image, in log order. [] when the point is no longer there; raises OSError
    when its log is there but can't be read."""
    if not _ID.fullmatch(id):
        return []
    try:
        return [_chain(own) for own in _read_log(os.path.join(_root(), id)).values()]
    except (FileNotFoundError, NotADirectoryError):
        return []


def state(change):
    """(CHANGED, SAME, OTHER, GONE or UNREADABLE; the caption's text now; whether it has a file). Reads its file.
    SAME goes first: a change that made no difference has nothing to revert."""
    from .model import read_caption
    try:
        os.stat(change.path)
    except (FileNotFoundError, NotADirectoryError):
        return GONE, "", False
    except (OSError, ValueError):  # ValueError: a path no file can have
        return UNREADABLE, "", False
    try:
        now, exists = read_caption(change.path)
    except (OSError, ValueError):
        return UNREADABLE, "", True
    if _matches(change.before, change.had_file, now, exists):
        return SAME, now, exists
    if _matches(change.after, change.has_file, now, exists):
        return CHANGED, now, exists
    return OTHER, now, exists


def holds(path, text, has_file):
    """True when the caption file of `path` can be read and still is the caption (text, has_file). Asked after a write
    failed: it may have emptied the file or cut it short first."""
    from .model import read_caption
    try:
        now, exists = read_caption(path)
    except (OSError, ValueError):
        return False
    return _matches(text, has_file, now, exists)


def put_file(path, text, has_file):
    """Write `text` as the caption of the image `path`, or with has_file=False take its caption file away (missing is
    fine). Raises OSError. The caller has checked what the file holds now."""
    from .model import caption_path, tidy, write_caption
    if has_file or tidy(text):  # (text without a file can't be: never throw text away)
        try:
            write_caption(path, text)
        except UnicodeEncodeError as e:  # raised before the file is touched
            raise OSError(f"The caption has a character that can't be saved: {e}") from None
        return
    try:
        os.remove(caption_path(path))
    except FileNotFoundError:
        pass


# --------------------------------------------------------------------------- deleting points
def _rmdir(folder):
    try:
        os.rmdir(folder)  # only when it is empty: a file that isn't ours stays, and its folder with it
    except OSError:
        pass


def _delete_locked(folder, fd):
    """Delete the point whose lock `fd` is, and let go of the lock. True when it is gone. meta.json goes first: what a
    crash or a blocked file leaves after that is no longer shown as a point."""
    try:
        for name in (META, META_TMP, LOG):
            _remove(os.path.join(folder, name))
    except OSError:
        return False
    finally:
        filelock.release(fd)  # Windows doesn't delete an open file
    try:
        _remove(os.path.join(folder, LOCK))
    except OSError:
        pass
    _rmdir(folder)
    return True


ANY = object()


def _delete(folder, created=ANY):
    """Delete a point unless a window is using it. With `created` (None: it had no meta.json), only when that is still
    so: another window may have gone on with it since it was looked at. True when it is gone."""
    try:
        age = abs(time.time() - os.stat(folder).st_mtime)  # asked first: making the lock file changes it
        fd = filelock.take(os.path.join(folder, LOCK))
    except (OSError, filelock.Held):
        return False
    if fd is None:  # can't tell whether it is in use
        return False
    try:
        meta = _read_meta(folder)
        now = meta["created"] if meta else None
        # without a meta.json it may be one that another window is making this moment
        ok = (created is ANY or now == created) and (meta is not None or age > BEING_MADE)
    except OSError:
        ok = False
    if not ok:
        filelock.release(fd)
        return False
    return _delete_locked(folder, fd)


def prune(now=None):
    """Delete points older than KEEP_DAYS, but never the newest KEEP_LAST with changes, nor one in use. Returns how many
    were deleted."""
    now = time.time() if now is None else now
    old, infos, deleted = {}, [], 0
    for id, folder in _folders().items():
        try:
            info = _look(id, folder)
            created = info.created if info else os.stat(folder).st_mtime
        except OSError:
            continue  # can't be looked at now: not old for sure
        if info and info.count:
            infos.append(info)
        if created < now - KEEP_DAYS * 86400 and not (info and info.active):
            old[id] = (folder, info.created if info else None)
    keep = {i.id for i in _newest_first(infos)[:KEEP_LAST]}
    for id, (folder, created) in old.items():
        if id not in keep:
            deleted += _delete(folder, created)
    return deleted


def delete_all():
    """Delete every point that no window is using. Returns (deleted, kept), of the ones points() shows."""
    shown = {i.id for i in points()}
    deleted = kept = 0
    for id, folder in _folders().items():
        gone = _delete(folder)
        if id in shown:
            deleted += gone
            kept += not gone
    return deleted, kept
