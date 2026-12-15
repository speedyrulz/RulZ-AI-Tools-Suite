"""Send one photo to the Windows Recycle Bin, so that it can never be lost on the way (no Qt here).

Windows deletes a file for good, and reports success, when it can't recycle it (a network folder, a bin that is full
or turned off). So RulZ never trusts the answer:

* a photo is only tried when its drive has a Recycle Bin with room for it (``Bins``); anything unsure is refused;
* before Windows is asked, a second name for the file (a hard link, the "guard") is made beside it. Whatever Windows
  does with the photo, the guard keeps its content. The guard starts with a dot, so the scan never sees it;
* Windows is asked through IFileOperation, which says before each delete whether the file will be recycled; if it
  won't, the delete is stopped (``_perform``);
* it counts as done only when the item in the Recycle Bin is the very same file as the guard and the photo is gone
  from its folder. Only then the library is changed, and only after that is saved the guard is removed. In every other
  case the photo gets its name back.

Each guard has a row in ``recycle_guards``, saved before the guard is made. If RulZ or the PC stops halfway, the row
says what to finish: ``recover_guards`` runs before every scan (which would otherwise drop the photo with its names)
and before every job that removes photos. There is no fallback to any other way of deleting a file.
"""
from __future__ import annotations

import os
import secrets
import sqlite3
import stat as statmod
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

from . import transfer
from .db import Database

GUARD_PREFIX = ".rulz-guard-"
MAX_PATH = 260  # longer paths can't go to the Recycle Bin

DONE = "done"          # proven to be in the Recycle Bin, and the library is updated
SKIPPED = "skipped"    # the photo is where it was: go on with the next one
STOPPED = "stopped"    # something went wrong that could happen to the next photo too: the job must end

# file attributes of a photo that is a link, or only a placeholder for a file in the cloud
_REPARSE, _OFFLINE, _RECALL_OPEN, _RECALL_DATA = 0x400, 0x1000, 0x40000, 0x400000
_HARD_LINKS = 0x400000  # FILE_SUPPORTS_HARD_LINKS, of a drive

NO_BIN = "RulZ can't use the Windows Recycle Bin on this PC, so it can't remove photos."


@dataclass
class Recycled:
    status: str            # DONE, SKIPPED or STOPPED
    reason: str = ""       # why not, in plain words
    size: int = 0


# ---- is the Recycle Bin there, and does the photo fit? ---------------------------------------------------------------
_com_lock = threading.Lock()
_com_ok: bool | None = None


def available() -> str | None:
    """None when photos can be sent to the Recycle Bin, else why not (the whole feature is off then)."""
    return None if _load_com() else NO_BIN


def _load_com() -> bool:
    """Import pywin32 once. On a thread of its own: the import leaves COM initialized on the thread that does it."""
    global _com_ok
    with _com_lock:
        if _com_ok is None:
            found: list[bool] = []

            def work():
                try:
                    import pythoncom
                    import pywintypes  # noqa: F401
                    import winerror  # noqa: F401
                    from win32com.server.exception import COMException  # noqa: F401
                    from win32com.server.policy import DesignatedWrapPolicy  # noqa: F401
                    from win32com.shell import shell, shellcon  # noqa: F401

                    pythoncom.CoUninitialize()
                    found.append(True)
                except Exception:  # noqa: BLE001 - not installed, or broken: the feature is off
                    pass

            if os.name == "nt":
                t = threading.Thread(target=work, name="load-pywin32", daemon=True)
                t.start()
                t.join()
            _com_ok = bool(found)
        return _com_ok


@dataclass
class _Volume:
    problem: str | None = None   # why nothing on this drive can be recycled
    capacity: int = 0            # bytes its Recycle Bin may hold
    used: int = 0                # bytes in it now


class Bins:
    """What is known about the Recycle Bin of each drive. Read once per drive, so make a new one for each job."""

    def __init__(self):
        self._volumes: dict[str, _Volume] = {}
        self._folders: dict[str, _Volume] = {}

    def _volume(self, real: str) -> _Volume:
        """The drive that holds the file or folder at the resolved path ``real``."""
        folder = os.path.dirname(real)
        vol = self._folders.get(folder)
        if vol is None:
            try:
                if real.startswith("\\\\"):  # \\server\share, or a path only Windows itself can spell
                    vol = _Volume("it is on a network drive")
                else:
                    root = _volume_root(real)
                    vol = self._volumes.get(root)
                    if vol is None:
                        vol = self._volumes[root] = _read_volume(root)
            except Exception:  # noqa: BLE001 - anything that can't be found out means no
                vol = _Volume("the Recycle Bin of its drive can't be checked")
            self._folders[folder] = vol
        return vol

    def problem(self, path: str) -> str | None:
        """Why the photo at ``path`` can't be sent to the Recycle Bin, or None. Changes nothing."""
        return self.check(path)[2]

    def check(self, path: str) -> tuple[str, int, str | None]:
        """``(resolved path, size, why not)`` for the photo at ``path``."""
        off = available()
        if off:
            return path, 0, "the Windows Recycle Bin can't be used on this PC"
        try:
            st = os.lstat(path)
            if not statmod.S_ISREG(st.st_mode) or os.path.islink(path):
                return path, 0, "it is a link, not a file of its own"
            attrs = getattr(st, "st_file_attributes", 0)
            if attrs & (_OFFLINE | _RECALL_OPEN | _RECALL_DATA):
                return path, 0, "it is in the cloud and not on this PC"
            if attrs & _REPARSE:
                return path, 0, "it is a link, not a file of its own"
            real = os.path.realpath(path, strict=True)
        except OSError:
            return path, 0, "the file can't be read"
        vol = self._volume(real)
        if vol.problem:
            return real, st.st_size, vol.problem
        guard_len = len(os.path.dirname(real)) + 1 + len(GUARD_PREFIX) + 16 + len(os.path.splitext(real)[1])
        if max(len(real), guard_len) >= MAX_PATH:
            return real, st.st_size, "its path is too long for the Recycle Bin"
        if st.st_nlink != 1:
            return real, st.st_size, "the same file has another name on this drive"
        if not st.st_mode & statmod.S_IWRITE:
            return real, st.st_size, "it is read-only"
        if vol.used + st.st_size > vol.capacity:  # Windows would delete older things in the bin for good
            return real, st.st_size, "there isn't enough room left in the Recycle Bin"
        return real, st.st_size, None

    def added(self, real: str, size: int) -> None:
        """A file went into the bin: the next one has that much less room."""
        self._volume(real).used += size


def _volume_root(real: str) -> str:
    """The root of the volume that holds ``real`` (``C:\\``, or the folder a drive is mounted in)."""
    import ctypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    buf = ctypes.create_unicode_buffer(1024)
    if not k.GetVolumePathNameW(ctypes.c_wchar_p(real), buf, 1024):
        raise ctypes.WinError(ctypes.get_last_error())
    return buf.value


def _read_volume(root: str) -> _Volume:
    """Ask Windows about one drive. Raises when something can't be found out (the caller then refuses)."""
    import ctypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    kind = k.GetDriveTypeW(ctypes.c_wchar_p(root))
    if kind == 4:
        return _Volume("it is on a network drive")
    if kind != 3:  # DRIVE_FIXED
        return _Volume("it is on a removable drive, which has no Recycle Bin")
    buf = ctypes.create_unicode_buffer(128)
    if not k.GetVolumeNameForVolumeMountPointW(ctypes.c_wchar_p(root), buf, 128):
        raise ctypes.WinError(ctypes.get_last_error())
    features = ctypes.c_ulong()
    if not k.GetVolumeInformationW(ctypes.c_wchar_p(root), None, 0, None, None, ctypes.byref(features), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    if not features.value & _HARD_LINKS:  # exFAT, FAT32: no guard can be made there
        return _Volume("its drive can't hold the safety copy RulZ needs (it isn't formatted as NTFS)")
    guid = buf.value[buf.value.index("{"):buf.value.index("}") + 1]
    total = ctypes.c_ulonglong()
    if not k.GetDiskFreeSpaceExW(ctypes.c_wchar_p(root), None, ctypes.byref(total), None):
        raise ctypes.WinError(ctypes.get_last_error())

    import winreg

    explorer = r"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume" + "\\" + guid
    policies = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
    off = _Volume("the Recycle Bin is turned off for its drive")
    if _reg_dword(winreg.HKEY_CURRENT_USER, explorer, "NukeOnDelete"):
        return off
    max_mb = _reg_dword(winreg.HKEY_CURRENT_USER, explorer, "MaxCapacity")
    capacity = max_mb * 1024 * 1024 if max_mb is not None else total.value // 20
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        if _reg_dword(hive, policies, "NoRecycleFiles"):
            return off
        percent = _reg_dword(hive, policies, "RecycleBinSize")
        if percent is not None:
            capacity = min(capacity, total.value * percent // 100)

    class Info(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_ulong), ("i64Size", ctypes.c_longlong), ("i64NumItems", ctypes.c_longlong)]

    info = Info(cbSize=ctypes.sizeof(Info))
    if ctypes.WinDLL("shell32").SHQueryRecycleBinW(ctypes.c_wchar_p(root), ctypes.byref(info)) != 0:
        raise OSError("the Recycle Bin didn't answer")
    return _Volume(None, capacity, max(0, info.i64Size))


def _reg_dword(hive, key: str, name: str) -> int | None:
    """A number from the registry, or None when it isn't there. Any other failure raises."""
    import winreg

    try:
        with winreg.OpenKey(hive, key) as k:
            return int(winreg.QueryValueEx(k, name)[0])
    except FileNotFoundError:
        return None


# ---- the call into Windows -------------------------------------------------------------------------------------------
def _shell_recycle(path: str) -> tuple[str | None, str]:
    """Ask Windows to move the file at ``path`` to the Recycle Bin. Returns (where it says the file is in the bin or
    None, what went wrong). Never raises; what really happened is read from the disk afterwards (``recycle``). Tests
    replace this function."""
    try:
        import pythoncom

        pythoncom.CoInitialize()
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    try:
        return _perform(path)  # in a function of its own: every COM object is released before CoUninitialize
    finally:
        pythoncom.CoUninitialize()


_SINK_METHODS = ("StartOperations FinishOperations PreRenameItem PostRenameItem PreMoveItem PostMoveItem PreCopyItem "
                 "PostCopyItem PreDeleteItem PostDeleteItem PreNewItem PostNewItem UpdateProgress ResetTimer "
                 "PauseTimer ResumeTimer").split()
TSF_DELETE_RECYCLE_IF_POSSIBLE = 0x80
# FOF_SILENT | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOFX_RECYCLEONDELETE | FOFX_EARLYFAILURE | FOFX_ADDUNDORECORD
_FLAGS = 0x4 | 0x10 | 0x400 | 0x00080000 | 0x00100000 | 0x20000000


def _perform(path: str) -> tuple[str | None, str]:
    import pythoncom
    import winerror
    from win32com.server.exception import COMException
    from win32com.server.policy import DesignatedWrapPolicy
    from win32com.shell import shell, shellcon

    class Sink(DesignatedWrapPolicy):
        _com_interfaces_ = [shell.IID_IFileOperationProgressSink]
        _public_methods_ = _SINK_METHODS

        def __init__(self):
            self._wrap_(self)
            self.refused = False
            self.new_path: str | None = None

        def PreDeleteItem(self, flags, item):
            if not flags & TSF_DELETE_RECYCLE_IF_POSSIBLE:
                self.refused = True
                # Raised, not returned: Windows ignores an error code returned here and deletes the file.
                raise COMException("this file would not go to the Recycle Bin", scode=winerror.E_ABORT)
            return 0

        def PostDeleteItem(self, flags, item, hr, newly_created):
            # None: deleted for good, not recycled
            self.new_path = newly_created.GetDisplayName(shellcon.SHGDN_FORPARSING) if newly_created else None
            return 0

    sink = None
    try:
        op = pythoncom.CoCreateInstance(shell.CLSID_FileOperation, None, pythoncom.CLSCTX_ALL, shell.IID_IFileOperation)
        op.SetOperationFlags(_FLAGS)
        sink = Sink()
        item = shell.SHCreateItemFromParsingName(path, None, shell.IID_IShellItem)
        op.DeleteItem(item, pythoncom.WrapObject(sink, shell.IID_IFileOperationProgressSink))
        op.PerformOperations()
        why = "Windows stopped it" if op.GetAnyOperationsAborted() else ""
    except Exception as e:  # noqa: BLE001 - pywintypes.com_error and anything a shell extension throws
        why = (getattr(e, "strerror", None) or str(e)).strip().rstrip(".")
    if sink is None:
        return None, why
    if sink.refused:
        why = "Windows would have deleted it for good"
    return sink.new_path, why


# ---- one photo -------------------------------------------------------------------------------------------------------
THERE, GONE, UNKNOWN = "there", "gone", "unknown"


def _probe(path: str) -> str:
    """Is there a file at ``path``? GONE only when its folder can be read: otherwise the drive may just be away."""
    try:
        os.lstat(path)
        return THERE
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        return UNKNOWN
    try:
        with os.scandir(os.path.dirname(path)):
            return GONE
    except OSError:
        return UNKNOWN


def _same(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


@contextmanager
def _durable(db: Database):
    """Every commit reaches the disk before the next step: the library normally leaves that to Windows, and a power cut
    could then lose the guard's row while the photo is already in the Recycle Bin."""
    db.x("PRAGMA synchronous=FULL")
    try:
        yield
    finally:
        try:
            db.x("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            pass


def recycle(db: Database, photo_path: str, on_recycled: Callable[[], None], photo_id: int | None = None,
            keeper_id: int | None = None, bins: Bins | None = None) -> Recycled:
    """Send the photo at ``photo_path`` to the Recycle Bin. ``on_recycled`` changes the library for it; it runs inside
    one transaction with the guard's "done" mark, and only once the photo is proven to be in the bin.

    What can happen:

    ============================  ==============  ==================================================================
    the photo's own name          item in the bin result
    ============================  ==============  ==================================================================
    still this file               any             SKIPPED: the guard is removed, nothing else happened
    gone                          is the guard    the library is updated, then the guard removed: DONE. If the library
                                                  can't be updated the photo gets its name back: STOPPED
    gone, or another file now     not proven      the photo gets its name back (or the next free "name (2)"): STOPPED
    can't be told                 any             nothing is touched; guard and row stay for recover_guards: STOPPED
    ============================  ==============  ==================================================================
    """
    if db.conn.in_transaction:
        raise RuntimeError("recycle() must not be called inside a transaction")
    bins = bins if bins is not None else Bins()
    real, size, why = bins.check(photo_path)
    if why:
        return Recycled(SKIPPED, why)
    with _durable(db):
        result = _guarded(db, photo_path, real, on_recycled, photo_id, keeper_id)
    if result.status == DONE:
        result.size = size
        bins.added(real, size)
    return result


def _guarded(db: Database, photo_path: str, real: str, on_recycled, photo_id, keeper_id) -> Recycled:
    guard = os.path.join(os.path.dirname(real), GUARD_PREFIX + secrets.token_hex(8) + os.path.splitext(real)[1])
    gid = db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, keeper_id, state, at) "
               "VALUES(?,?,?,?,0,?)", (guard, real, photo_id, keeper_id, time.time())).lastrowid
    try:
        os.link(real, guard)
    except OSError:
        if _probe(guard) == GONE:
            _forget(db, gid)
        return Recycled(SKIPPED, "a safety copy can't be made in its folder")

    new_path, why = _shell_recycle(real)

    name = _probe(real)
    kept = _probe(guard)
    if kept == GONE:  # another program took it away in that moment; the row stays, so that nothing is forgotten
        return Recycled(STOPPED, "the safety copy RulZ made beside it disappeared. Look for the photo in its folder "
                                 "and in the Recycle Bin")
    if name == UNKNOWN or kept != THERE:
        return Recycled(STOPPED, f"its folder can't be read any more. A copy is kept as {os.path.basename(guard)} in "
                                 "that folder; RulZ puts it back at the next scan")
    if name == THERE and _same(real, guard):
        if _unlink(guard):
            _forget(db, gid)
        return Recycled(SKIPPED, f"Windows didn't move it to the Recycle Bin ({why or 'no reason given'})")
    proven = name == GONE and bool(new_path) and _same(new_path, guard)
    if not proven:
        back = _put_back(db, gid, guard, real, photo_id, photo_path)
        return Recycled(STOPPED, "it left its folder, but Windows didn't put it in the Recycle Bin "
                                 f"({why or 'it was deleted for good'}). {back}")
    try:
        with db.transaction():
            on_recycled()
            if db.x("UPDATE recycle_guards SET state=1 WHERE id=?", (gid,)).rowcount != 1:
                raise RuntimeError("its safety record is gone")
    except Exception as e:  # noqa: BLE001 - whatever it was, the photo must get its name back
        saved = _saved(db, gid)
        if saved is None:
            return Recycled(STOPPED, f"your library can't be read ({transfer._why(e)}). The photo is in the Recycle "
                                     "Bin; RulZ sorts it out at the next scan")
        if not saved:
            back = _put_back(db, gid, guard, real, photo_id, photo_path)
            return Recycled(STOPPED, f"your library could not be updated ({transfer._why(e)}). {back} A copy is in "
                                     "the Recycle Bin too")
    if _unlink(guard):
        _forget(db, gid)  # else the next scan removes both
    return Recycled(DONE)


def _saved(db: Database, gid: int) -> bool | None:
    """Was the transaction that marks the guard as done saved after all? None: can't be told."""
    try:
        row = db.one("SELECT state FROM recycle_guards WHERE id=?", (gid,))
    except sqlite3.Error:
        return None
    return row is not None and row[0] == 1


def _forget(db: Database, gid: int) -> None:
    try:
        db.x("DELETE FROM recycle_guards WHERE id=?", (gid,))
    except sqlite3.Error:
        pass  # a busy library: recover_guards tidies the row up


def _unlink(guard: str) -> bool:
    try:
        os.unlink(guard)
        return True
    except OSError:
        return _probe(guard) == GONE


def _put_back(db: Database, gid: int, guard: str, real: str, photo_id, photo_path: str) -> str:
    """Give the photo its name back, from the guard. Never over another file: when the name is taken it gets the next
    free one ("name (2)"), and its library row follows it. Returns what happened, for the user."""
    folder, spelled = os.path.dirname(real), os.path.dirname(photo_path)
    for name in transfer._candidates(os.path.basename(real)):
        if name != os.path.basename(real) and db_has_path(db, os.path.join(spelled, name)):
            continue  # a photo that is away right now has that name in the library
        try:
            transfer._claim(guard, os.path.join(folder, name))
        except FileExistsError:
            continue
        except OSError as e:
            return (f"It couldn't get its name back ({transfer._why(e)}): it is kept as {os.path.basename(guard)} in "
                    "its folder, and RulZ puts it back at the next scan.")
        break
    if name != os.path.basename(real) and photo_id is not None:
        try:
            db.x("UPDATE photos SET path=? WHERE id=? AND path=?",
                 (os.path.join(spelled, name), photo_id, photo_path))
        except sqlite3.Error:
            pass  # the next scan finds the file as a new photo
    _forget(db, gid)
    return "RulZ put it back." if name == os.path.basename(real) else f"RulZ put it back as {name}."


def db_has_path(db: Database, path: str) -> bool:
    try:
        return db.one("SELECT 1 FROM photos WHERE path=? COLLATE NOCASE", (path,)) is not None
    except sqlite3.Error:
        return False


# ---- after a crash ---------------------------------------------------------------------------------------------------
def recover_guards(db: Database) -> set[int]:
    """Finish what a stopped RulZ left behind. A photo that was on its way to the Recycle Bin gets its name back; when
    the library was already updated for it, only the left-over guard goes. Returns the ids of photos whose state can't
    be told right now (a drive that is away, another file under the name): the scan must not drop their rows."""
    held: set[int] = set()
    for row in db.q("SELECT id, guard_path, original_path, photo_id, state FROM recycle_guards ORDER BY id"):
        try:
            finished = _recover_one(row["guard_path"], row["original_path"], row["state"])
        except (OSError, ValueError):
            finished = False
        if finished:
            db.x("DELETE FROM recycle_guards WHERE id=?", (row["id"],))
        elif row["state"] != 1 and row["photo_id"] is not None:
            held.add(row["photo_id"])
    return held


def _recover_one(guard: str, original: str, state: int) -> bool:
    """True when the guard is dealt with and its row can go."""
    g = _probe(guard)
    if g == UNKNOWN:
        return False
    if g == GONE:
        return True  # it never existed, or it was renamed back or removed just before RulZ stopped
    if state == 1:
        return _unlink(guard)
    name = _probe(original)
    if name == UNKNOWN:
        return False
    if name == THERE:
        return _same(original, guard) and _unlink(guard)
    transfer._claim(guard, original)  # raises when the name was taken just now: the row stays
    return True


# ---- a check of the built app ----------------------------------------------------------------------------------------
SELF_TEST_PREFIX = "rulz-selftest-"


def self_test(path: str) -> int:
    """``--self-test-recycle <file>``: send one test file through the real Recycle Bin with a temporary library. 0 only
    when it is proven to be in the bin. Refuses any file whose name doesn't start with ``rulz-selftest-``."""
    import shutil
    import tempfile

    def say(text: str) -> None:
        if sys.stdout is not None:
            try:
                print(text, flush=True)
            except (OSError, ValueError):
                pass

    path = os.path.abspath(path)
    if not os.path.basename(path).startswith(SELF_TEST_PREFIX) or not os.path.isfile(path):
        say(f"refused: not a file called {SELF_TEST_PREFIX}…")
        return 2
    off = available()
    if off:
        say(off)
        return 3
    folder = tempfile.mkdtemp(prefix="rulz-selftest-library-")
    before = os.environ.get("RULZ_DATA_DIR")
    os.environ["RULZ_DATA_DIR"] = folder  # never the user's library
    try:
        db = Database(os.path.join(folder, "library.db"))
        try:
            ran: list[int] = []
            res = recycle(db, path, lambda: ran.append(1))
            left = db.one("SELECT COUNT(*) FROM recycle_guards")[0]
        finally:
            db.close()
        ok = res.status == DONE and ran == [1] and not left and not os.path.lexists(path)
        say("recycled" if ok else f"{res.status}: {res.reason}")
        return 0 if ok else 1
    except Exception as e:  # noqa: BLE001 - the exit code is the answer
        say(f"failed: {type(e).__name__}: {e}")
        return 1
    finally:
        if before is None:
            os.environ.pop("RULZ_DATA_DIR", None)
        else:
            os.environ["RULZ_DATA_DIR"] = before
        shutil.rmtree(folder, ignore_errors=True)
