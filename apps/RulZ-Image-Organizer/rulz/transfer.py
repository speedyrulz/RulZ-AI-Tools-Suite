"""Copy or move photos to a folder on the PC (no Qt here; ``ui/worker.py`` runs it on a background thread).

Nothing is ever overwritten: a name that is taken gets " (2)", " (3)" ... and the final name is claimed with
a rename, which fails when the target exists. A copy is written under a temporary name first, so a file
at its final name is always complete. The library is only touched after a file operation succeeded.
"""
from __future__ import annotations

import errno
import filecmp
import os
import secrets
import shutil
import sqlite3
import stat
from dataclasses import dataclass, field
from typing import Callable

from . import checks
from .db import Database

Progress = Callable[[int, int, str], None]


class Stopped(Exception):
    """The user stopped the job in the middle of a file; nothing of that file is left behind."""


def photos_and_videos(total: int, videos: int) -> str:
    """"3 photos and 1 video" of 4 files; just "4 photos" without any video."""
    photos = total - videos
    parts = [f"{n:,} {noun}{'s' if n != 1 else ''}"
             for n, noun in ((photos, "photo"), (videos, "video")) if n or (noun == "photo" and not videos)]
    return " and ".join(parts)


@dataclass
class TransferResult:
    copied: int = 0
    moved: int = 0
    skipped: int = 0                # photos left as they were (missing, same folder, failed)
    problems: list[tuple[str, str]] = field(default_factory=list)  # (path, what happened)
    deleted_photos: list[int] = field(default_factory=list)       # moved out of RulZ: ids for ``rewritten``
    deleted_faces: list[int] = field(default_factory=list)
    stopped: bool = False
    total: int = 0
    keep_originals: bool = True
    videos_copied: int = 0          # how many of ``copied`` are videos
    videos_moved: int = 0

    def summary(self) -> str:
        parts = []
        if self.moved:
            parts.append(f"{photos_and_videos(self.moved, self.videos_moved)} moved")
        if self.copied:
            parts.append(f"{photos_and_videos(self.copied, self.videos_copied)} copied")
        if not parts:
            parts.append("No photos copied" if self.keep_originals else "No photos moved")
        if self.skipped:
            parts.append(f"{self.skipped:,} skipped")
        if self.stopped:
            parts.append("stopped early")
        return " · ".join(parts)


def _norm(path: str) -> str:
    """The path with links, junctions and mapped drives resolved where Windows can, and case folded: two spellings
    of one folder compare equal. Can wait on an unreachable network folder: not for the UI thread per keystroke."""
    return os.path.normcase(os.path.realpath(path))


def _same_drive(a: str, b: str) -> bool:
    return os.path.normcase(os.path.splitdrive(os.path.abspath(a))[0]) == \
        os.path.normcase(os.path.splitdrive(os.path.abspath(b))[0])


def _library_folder(db: Database, dest: str):
    """(folder row, [path parts below it]) of the library folder that holds ``dest``, or None. Library
    folders never nest, so there is at most one."""
    norm = _norm(dest)
    for row in db.folders():
        root = _norm(row["path"])
        if norm == root:
            return row, []
        prefix = root.rstrip("\\/") + os.sep
        if norm.startswith(prefix):
            rest = os.path.realpath(dest)[len(os.path.realpath(row["path"]).rstrip("\\/")) + 1:]
            return row, [p for p in rest.replace("/", os.sep).split(os.sep) if p]
    return None


def inside_library(db: Database, dest: str) -> bool:
    """True if ``dest`` is a library folder or inside one (the scan afterwards will see what lands there)."""
    return _library_folder(db, dest) is not None


def contains(folder: str, path: str) -> bool:
    """True if ``path`` is ``folder`` or inside it (links and case resolved as in ``_norm``)."""
    f, p = _norm(folder), _norm(path)
    return p == f or p.startswith(f.rstrip("\\/") + os.sep)


def _scan_view(row, parts: list[str]) -> tuple[int, str] | None:
    """(library folder id, the destination spelled exactly as the scanner will yield it), or None when the
    scan won't look there: a hidden ($ or .) folder, a link, or a folder that isn't there."""
    cur = row["path"]
    for part in parts:
        if part.startswith(".") or part.startswith("$"):
            return None
        real = None
        try:
            with os.scandir(cur) as it:
                for e in it:
                    if e.name.lower() == part.lower() and e.is_dir(follow_symlinks=False):
                        real = e.name
                        break
        except OSError:
            return None
        if real is None:
            return None
        cur = os.path.join(cur, real)
    return row["id"], cur


def _claim(src: str, final: str) -> None:
    """Rename ``src`` to ``final``; raises FileExistsError when ``final`` exists (never overwrites)."""
    if os.name == "nt":
        os.rename(src, final)  # fails if the target exists
    else:  # a POSIX rename would replace it
        os.link(src, final)
        os.unlink(src)


NAME_MAX = 255  # the longest file name: Windows counts UTF-16 units, Linux and macOS count bytes


def _name_length(name: str) -> int:
    """How much of ``NAME_MAX`` the name takes. A lone surrogate counts too (they exist in Windows file names)."""
    if os.name == "nt":
        return len(name.encode("utf-16-le", "surrogatepass")) // 2
    return len(name.encode("utf-8", "surrogatepass"))


def _fit_name(base: str, end: str) -> str:
    """``base + end``; a name longer than a file name can be loses the end of ``base``."""
    if _name_length(base + end) <= NAME_MAX:
        return base + end
    while base and _name_length(base + end) > NAME_MAX:
        base = base[:-1]
    return base.rstrip(" .") + end


def _candidates(name: str):
    yield name
    base, ext = os.path.splitext(name)
    n = 2
    while True:
        yield _fit_name(base, f" ({n}){ext}")
        n += 1


def _open_temp(folder: str, prefix: str, suffix: str) -> tuple[int, str]:
    """(open descriptor, path) of a new, empty file in ``folder``: an exclusive create under a random name. Not
    ``tempfile.mkstemp``: in a folder that can't be written, Python 3.12 and older on Windows takes the "permission
    denied" for a name that is taken, and tries two billion names."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0)
    for _ in range(20):
        path = os.path.join(folder, prefix + secrets.token_urlsafe(6) + suffix)
        try:
            return os.open(path, flags, 0o600), path
        except FileExistsError:
            continue
    raise OSError("no free name for a temporary file")


def _new_temp(dest: str, name: str) -> str:
    """A new, empty temporary file in ``dest`` for this call alone: created exclusively under a random name (no
    existing file or link is ever opened), closed (Windows can't rename an open file). The leading dot keeps the
    scan away from it. Only the call that made it ever removes it."""
    fd, tmp = _open_temp(dest, f".{name[:60]}.", ".rulz-part")
    os.close(fd)
    return tmp


def _remove_quietly(path: str) -> None:
    """Remove a file this job made. A copy of a read-only file is read-only too, and Windows doesn't delete those."""
    try:
        os.remove(path)
    except PermissionError:
        try:
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
            os.remove(path)
        except OSError:
            pass
    except OSError:
        pass


_PIECE = 4 << 20


def _copy_stoppable(src: str, dest: str, should_stop: Callable[[], bool]) -> None:
    """``shutil.copy2`` in pieces, for a video: one can take minutes, and Cancel has to work in between. Stopped."""
    with open(src, "rb") as a, open(dest, "wb") as b:
        while piece := a.read(_PIECE):
            b.write(piece)
            if should_stop():
                raise Stopped
    shutil.copystat(src, dest)


def _same_contents(a: str, b: str, should_stop: Callable[[], bool] | None) -> bool:
    """Both files read back the same byte for byte; with ``should_stop`` (a video) Stopped in between."""
    if should_stop is None:
        return filecmp.cmp(a, b, shallow=False)
    with open(a, "rb") as f, open(b, "rb") as g:
        while True:
            one, two = f.read(_PIECE), g.read(_PIECE)
            if one != two:
                return False
            if not one:
                return True
            if should_stop():
                raise Stopped


def _copy_in(src: str, dest: str, name: str, taken: set[str], sidecars: set[str] | None = None,
             should_stop: Callable[[], bool] | None = None) -> str:
    """Copy ``src`` into ``dest`` under a free name; returns the final path. The copy is complete (same
    size) before it gets its name; on any failure nothing is left behind. ``should_stop``: given for a video, which
    is then copied in pieces (Stopped)."""
    size = os.path.getsize(src)
    tmp = _new_temp(dest, name)
    try:
        if should_stop is None:
            shutil.copy2(src, tmp)
        else:
            _copy_stoppable(src, tmp, should_stop)
        if os.path.getsize(tmp) != size:
            raise OSError("the copy came out a different size than the original")
        return _take_name(tmp, dest, name, taken, sidecars)
    except BaseException:
        _remove_quietly(tmp)
        raise


def _sidecar_name(name: str) -> str:
    """The sidecar a photo called ``name`` would have, in lower case (``A.jpg`` -> ``a.xmp``, as in ``xmp.py``)."""
    return os.path.splitext(name)[0].lower() + ".xmp"


def _take_name(src: str, dest: str, name: str, taken: set[str], sidecars: set[str] | None = None) -> str:
    """Rename ``src`` to the first free name like ``name``; returns the final path. ``sidecars`` (Copy to folder):
    the ``.xmp`` names that are spoken for, by a file in the folder or by a photo this batch put there. A name whose
    sidecar is one of them is not free: the photo would get a sidecar that belongs to another picture."""
    for cand in _candidates(name):
        if cand.lower() in taken:
            continue
        if sidecars is not None and (_sidecar_name(cand) in sidecars or os.path.lexists(
                os.path.join(dest, os.path.splitext(cand)[0] + ".xmp"))):  # on disk: made since the folder was listed
            continue
        final = os.path.join(dest, cand)
        try:
            _claim(src, final)
        except FileExistsError:
            taken.add(cand.lower())
            continue
        taken.add(cand.lower())
        if sidecars is not None:
            sidecars.add(_sidecar_name(cand))
        return final
    raise OSError("no free name")  # unreachable


def transfer_photos(db: Database, photo_ids: list[int], dest_dir: str, keep_originals: bool,
                    progress: Progress | None = None,
                    should_stop: Callable[[], bool] | None = None,
                    expected_paths: dict[int, str] | None = None) -> TransferResult:
    """Copy (``keep_originals``) or move the photos to ``dest_dir``.

    A move into a library folder keeps the photo's row (faces, names, AI tags); a move anywhere else takes
    the photo out of the library. A copy never touches the library: a scan afterwards finds it.
    ``expected_paths`` (photo id -> the path the user saw) skips a photo whose id now names another file:
    a scan can delete photos and hand their ids to new ones while the dialog is open.
    """
    res = TransferResult(keep_originals=keep_originals)
    should_stop = should_stop or (lambda: False)
    ids = list(dict.fromkeys(photo_ids))
    res.total = len(ids)
    dest_dir = os.path.abspath(dest_dir)
    try:
        os.makedirs(dest_dir, exist_ok=True)
        taken = {n.lower() for n in os.listdir(dest_dir)}
    except OSError as e:
        res.skipped = len(ids)
        res.problems.append((dest_dir, f"the folder can't be used ({_why(e)})"))
        return res
    sidecars = {n for n in taken if n.endswith(".xmp")}
    dest_norm = _norm(dest_dir)
    # Names a stale row already has there (a file that was deleted but not scanned yet) must not be reused.
    # Each folder is resolved once (a library has far fewer folders than photos), and Cancel works here too.
    folder_norms: dict[str, str] = {}
    for n, r in enumerate(db.q("SELECT path FROM photos")):
        if n % 200 == 0 and should_stop():
            res.stopped = True
            res.skipped = len(ids)
            return res
        folder = os.path.dirname(r["path"])
        norm = folder_norms.get(folder)
        if norm is None:
            norm = folder_norms[folder] = _norm(folder)
        if norm == dest_norm:
            taken.add(os.path.basename(r["path"]).lower())
    target = None  # where a move keeps the row: (folder id, folder path as scanned)
    if not keep_originals:
        located = _library_folder(db, dest_dir)
        if located is not None:
            target = _scan_view(*located)

    verb = "Copying" if keep_originals else "Moving"
    what = "photos" if db.video_ids().isdisjoint(ids) else "photos and videos"
    for n, pid in enumerate(ids):
        if should_stop():
            res.stopped = True
            res.skipped += len(ids) - n
            break
        if progress is not None:
            progress(n, len(ids), f"{verb} {what}… {n + 1:,} of {len(ids):,}")
        row = db.one("SELECT id, path, size, mtime, kind FROM photos WHERE id=?", (pid,))
        if row is None:
            res.skipped += 1
            res.problems.append((f"photo {pid}", "it is no longer in your library"))
            continue
        src = row["path"]
        name = os.path.basename(src)
        seen = (expected_paths or {}).get(pid)
        if seen is not None and seen != src:
            res.skipped += 1
            res.problems.append((seen, "it changed in your library while you were choosing the folder"))
            continue
        if not os.path.isfile(src):
            res.skipped += 1
            res.problems.append((src, "the file is missing"))
            continue
        if not keep_originals and _norm(os.path.dirname(src)) == dest_norm:
            res.skipped += 1
            res.problems.append((src, "it is already in that folder"))
            continue
        # A file replaced since the last scan: a move that keeps the row would give it the new size and time, and the
        # old faces would look current. Only the file counts here: a photo still waiting for its faces can go
        # anywhere. A copy, or a move out of the library, keeps no row.
        if target is not None and checks.stale_reason(src, row["size"], row["mtime"], 1, None) is not None:
            res.skipped += 1
            res.problems.append((src, "changed since the last scan; scan first"))
            continue
        copied, moved = res.copied, res.moved
        try:
            _one(db, res, row, src, name, dest_dir, keep_originals, target, taken, sidecars,
                 should_stop if row["kind"] else None)
            if row["kind"]:
                res.videos_copied += res.copied - copied
                res.videos_moved += res.moved - moved
        except Stopped:
            res.stopped = True
            res.skipped += len(ids) - n
            break
        except Exception as e:  # this photo stays as it was; the rest carry on
            res.skipped += 1
            res.problems.append((src, _why(e)))
    if progress is not None and not res.stopped:
        progress(len(ids), len(ids), f"{verb} {what}… {len(ids):,} of {len(ids):,}")
    if res.deleted_photos:
        try:
            db.cleanup_people()
        except sqlite3.Error:
            pass  # a busy library; every scan tidies up too, and what was moved must be told
    return res


def _why(e: BaseException) -> str:
    return (getattr(e, "strerror", None) or str(e) or type(e).__name__).rstrip(".")


def _rename_in(src: str, dest: str, name: str, taken: set[str], sidecars: set[str]) -> str | None:
    """Move ``src`` into ``dest`` with a rename; returns the final path. None, with nothing changed, when ``dest`` is
    on another volume after all (a junction, or a disk mounted in a folder, has the same drive letter)."""
    if os.path.islink(src) and not os.path.isabs(os.readlink(src)):
        raise OSError("it is a link that would stop working in another folder; move the file it points to")
    try:
        return _take_name(src, dest, name, taken, sidecars)
    except OSError as e:
        if e.errno == errno.EXDEV or getattr(e, "winerror", None) == 17:  # ERROR_NOT_SAME_DEVICE
            return None
        raise


def _one(db: Database, res: TransferResult, row, src: str, name: str, dest_dir: str, keep: bool,
         target, taken: set[str], sidecars: set[str], should_stop: Callable[[], bool] | None = None) -> None:
    if keep:
        _copy_in(src, dest_dir, name, taken, sidecars, should_stop)
        res.copied += 1
        return
    # A move into a library folder must update the photo's row: the scan only recognizes a move inside one
    # library folder, so a row left on the old path would be dropped with its names. So the file and the
    # row change together, and when the row can't be updated the file goes back (or the copy is removed).
    final = _rename_in(src, dest_dir, name, taken, sidecars) if _same_drive(src, dest_dir) else None
    if final is not None:
        if target is not None:
            try:
                _point_row(db, row, target, final)
            except Exception as e:
                try:
                    _claim(final, src)
                except OSError:
                    res.moved += 1
                    res.problems.append((src, f"moved to {final}, but your library could not be updated "
                                              f"({_why(e)}): the next scan finds it as a new photo"))
                    return
                res.skipped += 1
                res.problems.append((src, f"left where it was: your library could not be updated ({_why(e)})"))
                return
        res.moved += 1
    else:
        final = _copy_in(src, dest_dir, name, taken, sidecars, should_stop)
        # The original goes only once the copy reads back the same byte for byte (a flaky drive can write
        # a copy of the right size with wrong contents). A copy that doesn't match is removed again.
        try:
            same = _same_contents(src, final, should_stop)
            why = "the copy does not match the original"
        except Stopped:
            _remove_quietly(final)
            raise
        except OSError as e:
            same, why = False, f"the copy could not be checked ({_why(e)})"
        if not same:
            _remove_quietly(final)
            res.skipped += 1
            res.problems.append((src, f"not moved: {why}"))
            return
        old = None
        if target is not None:
            try:
                old = _point_row(db, row, target, final)
            except Exception as e:
                _remove_quietly(final)
                res.skipped += 1
                res.problems.append((src, f"left where it was: your library could not be updated ({_why(e)})"))
                return
        try:
            os.remove(src)
        except OSError as e:
            if old is not None:
                try:  # both files stay: the row goes back to the original, the copy is a new photo
                    db.x("UPDATE photos SET path=?, folder_id=?, mtime=?, size=? WHERE id=?", old)
                except Exception:
                    pass  # the row is on the copy, which exists: the original becomes a new photo
            res.copied += 1
            res.problems.append((src, f"copied, but the original could not be removed ({_why(e)})"))
            return
        res.moved += 1
    if target is None:
        # Moved out of the library. If this fails, the row points at a file that's gone and the next scan
        # removes it, which is the same outcome.
        try:
            photos, faces = db.delete_photos([row["id"]])
            res.deleted_photos += photos
            res.deleted_faces += faces
        except Exception as e:
            res.problems.append((src, f"moved, but your library could not be updated yet ({_why(e)}); "
                                      "the next scan removes it"))


def _point_row(db: Database, row, target, final: str) -> tuple:
    """Point the photo's row at ``final``, spelled as the next scan will see it so it counts as unchanged.
    Returns the old values, in the same UPDATE's parameter order, to put them back."""
    old = db.one("SELECT path, folder_id, mtime, size FROM photos WHERE id=?", (row["id"],))
    placed = os.path.join(target[1], os.path.basename(final))
    st = os.stat(final)
    db.x("UPDATE photos SET path=?, folder_id=?, mtime=?, size=? WHERE id=?",
         (placed, target[0], st.st_mtime, st.st_size, row["id"]))
    return (old["path"], old["folder_id"], old["mtime"], old["size"], row["id"])
