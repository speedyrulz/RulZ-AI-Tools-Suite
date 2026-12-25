"""Send one photo to the Windows Recycle Bin, so that it can never be lost on the way (no Qt here).

Windows deletes a file for good, and reports success, when it can't recycle it (a network folder, a bin that is full
or turned off). So RulZ never trusts the answer:

* a photo is only tried when its drive has a Recycle Bin with room for it (``Bins``); anything unsure is refused;
* before Windows is asked, a second name for the file (a hard link, the "guard") is made beside it. Whatever Windows
  does with the photo, the guard keeps its content. The guard starts with a dot, so the scan never sees it;
* the guard is then held open so that nobody can write to the file, and what must be true of the photo is checked
  through it (``verify``). That fixes the content, not the name: an editor that saves a new file and renames it can
  still put that one under the photo's name. So the name is checked against the guard after ``verify``, and once more
  when Windows is about to act;
* Windows is asked through IFileOperation, which says before each delete whether the file will be recycled; if it
  won't, or the name isn't the photo's any more, the delete is stopped (``_perform``). Only in the moment after that
  another file can still go instead; it is then in the Recycle Bin and the user is told;
* it counts as done only when the item in the Recycle Bin is the very same file as the guard and the photo is gone
  from its folder. Only then the library is changed, and only after that is saved the guard is removed. In every other
  case the photo gets its name back, or the next free "name (2)" when another file has it by now.

Each guard has a row in ``recycle_guards``, saved before the guard is made. If RulZ or the PC stops halfway, the row
says what to finish: ``recover_guards`` runs before every scan (which would otherwise drop the photo with its names)
and before every job that removes photos. There is no fallback to any other way of deleting a file.
"""
from __future__ import annotations

import os
import re
import secrets
import sqlite3
import stat as statmod
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Callable

from . import transfer
from .db import Database

GUARD_PREFIX = ".rulz-guard-"
_GUARD_STEM = re.compile(re.escape(GUARD_PREFIX) + "[0-9a-f]{1,16}")  # see _guarded
MAX_PATH = 260  # longer paths can't go to the Recycle Bin
ROOM = 0.95     # how full RulZ may make a Recycle Bin: when it is over full, Windows deletes the oldest things in it

DONE = "done"          # proven to be in the Recycle Bin, and the library is updated
SKIPPED = "skipped"    # the photo is where it was: go on with the next one
STOPPED = "stopped"    # something went wrong that could happen to the next photo too: the job must end

# file attributes of a photo that is a link, or only a placeholder for a file in the cloud
_REPARSE, _OFFLINE, _RECALL_OPEN, _RECALL_DATA = 0x400, 0x1000, 0x40000, 0x400000
_HARD_LINKS = 0x400000  # FILE_SUPPORTS_HARD_LINKS, of a drive

# Photos on their way to the Recycle Bin that ``recover_guards`` couldn't sort out yet. A scan leaves their rows alone:
# what is under their name now, if anything, isn't known to be the photo.
HELD = "SELECT photo_id FROM recycle_guards WHERE state<>1 AND photo_id IS NOT NULL"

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
    """What is known about the Recycle Bin of each drive. Read once per drive, for a page that asks about thousands of
    photos; right before a photo goes everything is asked again (``fresh``): other programs fill the bin too."""

    def __init__(self):
        self._volumes: dict[str, _Volume] = {}
        self._folders: dict[str, _Volume] = {}
        self._real: dict[str, str] = {}  # folder -> the same, resolved

    def _volume(self, real: str, fresh: bool = False) -> _Volume:
        """The drive that holds the file or folder at the resolved path ``real``."""
        folder = os.path.dirname(real)
        vol = None if fresh else self._folders.get(folder)
        if vol is None:
            try:
                if real.startswith("\\\\"):  # \\server\share, or a path only Windows itself can spell
                    vol = _Volume("it is on a network drive")
                else:
                    root = _volume_root(real)
                    vol = None if fresh else self._volumes.get(root)
                    if vol is None:
                        vol = self._volumes[root] = _read_volume(root)
            except Exception:  # noqa: BLE001 - anything that can't be found out means no
                vol = _Volume("the Recycle Bin of its drive can't be checked")
            self._folders[folder] = vol
        return vol

    def problem(self, path: str) -> str | None:
        """Why the photo at ``path`` can't be sent to the Recycle Bin, or None. Changes nothing."""
        return self.check(path)[2]

    def check(self, path: str, fresh: bool = False) -> tuple[str, int, str | None]:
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
            if fresh:
                real = os.path.realpath(path, strict=True)
            else:  # the photo itself is no link, so only its folder has to be resolved, once
                folder, name = os.path.split(path)
                if folder not in self._real:
                    self._real[folder] = os.path.realpath(folder, strict=True)
                real = os.path.join(self._real[folder], name)
        except OSError:
            return path, 0, "the file can't be read"
        vol = self._volume(real, fresh)
        if vol.problem:
            return real, st.st_size, vol.problem
        guard_len = len(os.path.dirname(real)) + 1 + len(GUARD_PREFIX) + 16 + len(os.path.splitext(real)[1])
        if max(len(real), guard_len) >= MAX_PATH:
            return real, st.st_size, "its path is too long for the Recycle Bin"
        if st.st_nlink != 1:
            return real, st.st_size, "the same file has another name on this drive"
        if not st.st_mode & statmod.S_IWRITE:
            return real, st.st_size, "it is read-only"
        if vol.used + st.st_size > vol.capacity * ROOM:  # Windows would delete older things in the bin for good
            return real, st.st_size, "there isn't enough room left in the Recycle Bin"
        return real, st.st_size, None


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
def _shell_recycle(path: str, guard: str) -> tuple[str | None, str]:
    """Ask Windows to move the file at ``path`` to the Recycle Bin, as long as it is the file ``guard`` names too.
    Returns (where it says the file is in the bin or None, what went wrong: ``MOVED`` when it was another file and
    nothing was done). Never raises; what really happened is read from the disk afterwards (``recycle``). Tests replace
    this function."""
    try:
        import pythoncom

        pythoncom.CoInitialize()
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    try:
        return _perform(path, guard)  # in a function of its own: every COM object is released before CoUninitialize
    finally:
        pythoncom.CoUninitialize()


_SINK_METHODS = ("StartOperations FinishOperations PreRenameItem PostRenameItem PreMoveItem PostMoveItem PreCopyItem "
                 "PostCopyItem PreDeleteItem PostDeleteItem PreNewItem PostNewItem UpdateProgress ResetTimer "
                 "PauseTimer ResumeTimer").split()
TSF_DELETE_RECYCLE_IF_POSSIBLE = 0x80
# FOF_SILENT | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOFX_RECYCLEONDELETE | FOFX_EARLYFAILURE | FOFX_ADDUNDORECORD
_FLAGS = 0x4 | 0x10 | 0x400 | 0x00080000 | 0x00100000 | 0x20000000


def _perform(path: str, guard: str) -> tuple[str | None, str]:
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
            self.refused = ""
            self.new_path: str | None = None

        def PreDeleteItem(self, flags, item):
            if not flags & TSF_DELETE_RECYCLE_IF_POSSIBLE:
                self.refused = "Windows would have deleted it for good"
            elif not _same(path, guard):
                self.refused = MOVED
            if self.refused:
                # Raised, not returned: Windows ignores an error code returned here and deletes the file.
                raise COMException(self.refused, scode=winerror.E_ABORT)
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
    return sink.new_path, sink.refused or why


# ---- one photo -------------------------------------------------------------------------------------------------------
THERE, GONE, UNKNOWN = "there", "gone", "unknown"
MOVED = "another program moved it or put another file in its place while RulZ checked it"
STRAY = "another file that had its name is in the Recycle Bin now, and you can restore it from there"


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


def _same(a: str, b: str) -> bool | None:
    """Are these two names of one file? None: can't be told."""
    try:
        return os.path.samefile(a, b)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return None


def _hold(path: str) -> BinaryIO:
    """Open a file so that nobody can write to it, under any of its names, until it is closed; it can still be renamed
    and deleted (so Windows can recycle it). Raises OSError when a program has it open for writing."""
    return _open_sharing(path, 0x1 | 0x4)  # FILE_SHARE_READ | FILE_SHARE_DELETE


def open_unlocked(path: str) -> BinaryIO:
    """Open a file for reading without keeping anyone from writing to it, renaming it or deleting it meanwhile: a plain
    open() would make Windows refuse to move the photo to the Recycle Bin."""
    return _open_sharing(path, 0x1 | 0x2 | 0x4)  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE


def _open_sharing(path: str, share: int) -> BinaryIO:
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                       wintypes.DWORD, wintypes.HANDLE]
    # GENERIC_READ, OPEN_EXISTING
    handle = create(path, 0x80000000, share, None, 3, 0, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(handle))
        raise
    return os.fdopen(fd, "rb")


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
            keeper_id: int | None = None, bins: Bins | None = None,
            verify: Callable[[BinaryIO], str | None] | None = None) -> Recycled:
    """Send the photo at ``photo_path`` to the Recycle Bin.

    ``verify(file)`` gets the photo's file, open for reading while nobody can write to it, and says why the photo must
    stay, or None. It may raise (a cancelled job): the photo stays, and the error goes on to the caller.
    ``on_recycled`` changes the library; it runs inside one transaction with the guard's "done" mark, and only once the
    photo is proven to be in the bin.

    What can happen:

    ============================  ==============  ==================================================================
    the photo's own name          item in the bin result
    ============================  ==============  ==================================================================
    still this file               any             SKIPPED: the guard is removed, nothing else happened
    not this file before Windows  nothing         the photo gets its name back (or the next free "name (2)"), also when
    acted                                         ``verify`` refused: SKIPPED. ``verify`` raised: STOPPED
    gone                          is the guard    the library is updated, then the guard removed: DONE. If the library
                                                  can't be updated the photo gets its name back: STOPPED
    gone, or another file now     not proven      the photo gets its name back (or the next free "name (2)"): STOPPED
    can't be told                 any             nothing is touched; guard and row stay for recover_guards: STOPPED
    any                           another file    as above, but always STOPPED, and the user is told what is in the bin
    ============================  ==============  ==================================================================
    """
    if db.conn.in_transaction:
        raise RuntimeError("recycle() must not be called inside a transaction")
    bins = bins if bins is not None else Bins()
    real, size, why = bins.check(photo_path, fresh=True)
    if why:
        return Recycled(SKIPPED, why)
    with _durable(db):
        result = _guarded(db, real, on_recycled, photo_id, keeper_id, verify)
    if result.status == DONE:
        result.size = size
    return result


def _guarded(db: Database, real: str, on_recycled, photo_id, keeper_id, verify) -> Recycled:
    guard = os.path.join(os.path.dirname(real), GUARD_PREFIX + secrets.token_hex(8) + os.path.splitext(real)[1])
    gid = db.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id, keeper_id, state, at) "
               "VALUES(?,?,?,?,0,?)", (guard, real, photo_id, keeper_id, time.time())).lastrowid
    try:
        os.link(real, guard)
    except OSError:
        if _probe(guard) == GONE:
            _forget(db, gid)
        return Recycled(SKIPPED, "a safety copy can't be made in its folder")
    try:
        held = _hold(guard)
    except OSError as e:
        return _leave(db, gid, guard, real, photo_id) or Recycled(
            SKIPPED, "another program has it open to change it" if getattr(e, "winerror", None) == 32
            else f"it can't be opened ({transfer._why(e)})")
    with held:
        refused = error = None
        try:
            refused = verify(held) if verify is not None else None
        except Exception as e:  # noqa: BLE001 - raised again below, when the photo is in its place
            error = e
        ask = refused is None and error is None and bool(_same(real, guard))
        if ask:
            new_path, why = _shell_recycle(real, guard)
            # Read while the file is still held: what Windows says is in the bin is the file that was checked.
            name, kept = _probe(real), _probe(guard)
            same = _same(real, guard) if name == THERE else False
            in_bin = _same(new_path, guard) if new_path and _probe(new_path) == THERE else None
            proven = name == GONE and bool(in_bin)
    if not ask:
        left = _leave(db, gid, guard, real, photo_id)
        if left is not None:
            if error is not None:
                left.status = STOPPED
            return left
        if error is not None:
            raise error
        return Recycled(SKIPPED, refused or MOVED)
    if not new_path and why == MOVED:
        return _leave(db, gid, guard, real, photo_id) or Recycled(SKIPPED, MOVED)
    if kept == GONE:
        return Recycled(STOPPED, NO_GUARD)
    stray = f" Also, {STRAY}." if in_bin is False else ""
    if name == UNKNOWN or kept != THERE or same is None:
        return Recycled(STOPPED, _unread(guard) + stray)
    if same:
        _drop(db, gid, guard)
        if stray:
            return Recycled(STOPPED, f"{MOVED}. The photo is in its folder, but {STRAY}")
        return Recycled(SKIPPED, f"Windows didn't move it to the Recycle Bin ({why or 'no reason given'})")
    if not proven:
        _, back = _put_back(db, gid, guard, real, photo_id)
        if stray:
            return Recycled(STOPPED, f"{MOVED}. {back}{stray}")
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
            _, back = _put_back(db, gid, guard, real, photo_id)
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


def _drop(db: Database, gid: int, guard: str) -> bool:
    """The photo stays under its own name, so the guard goes. When it can't be removed yet (another program reads it),
    its row says that it is only a left-over: it must never be put back once the user has changed the photo."""
    if _unlink(guard):
        _forget(db, gid)
        return True
    try:
        db.x("UPDATE recycle_guards SET state=1 WHERE id=?", (gid,))
    except sqlite3.Error:
        pass
    return False


NO_GUARD = ("the safety copy RulZ made beside it disappeared. Look for the photo in its folder and in the Recycle "
            "Bin")  # another program took it away in that moment; the row stays, so that nothing is forgotten


def _unread(guard: str) -> str:
    return (f"its folder can't be read any more. The photo is kept as {os.path.basename(guard)} in that folder; the "
            "next scan that can read the folder puts it right.")


def _leave(db: Database, gid: int, guard: str, real: str, photo_id) -> Recycled | None:
    """The photo stays, and Windows did nothing. None: it is under its own name, so only the guard went. Else another
    program moved or replaced it meanwhile: it gets a name back, and the result says so."""
    name, kept = _probe(real), _probe(guard)
    same = _same(real, guard) if name == THERE else False
    if same:
        _drop(db, gid, guard)
        return None
    if kept == GONE:
        return Recycled(STOPPED, NO_GUARD)
    if name == UNKNOWN or kept != THERE or same is None:
        return Recycled(STOPPED, _unread(guard))
    done, back = _put_back(db, gid, guard, real, photo_id)
    return Recycled(SKIPPED if done else STOPPED, f"{MOVED}. {back}")


def _put_back(db: Database, gid: int, guard: str, original: str, photo_id) -> tuple[bool, str]:
    """Give the photo its name back, from the guard: ``(done, what happened, for the user)``.

    Never over another file: when the name is taken the photo gets the next free one ("name (2)"). Its library row and
    the guard's row are pointed at that name first, in one transaction, and only then the guard takes the name. So a
    stop in between leaves what ``recover_guards`` finishes, and a library that can't be written leaves guard and row
    as they are: the file never gets a name its row doesn't know, which a scan would take for a new photo."""
    folder, first = os.path.split(original)

    def stuck(why: str) -> tuple[bool, str]:
        return False, (f"It couldn't get its name back yet ({why}): it is kept as {os.path.basename(guard)} in its "
                       "folder, and the next scan tries again.")

    for name in transfer._candidates(first):
        target = os.path.join(folder, name)
        try:
            if name != first:
                there = _probe(target)
                if there == UNKNOWN:
                    return stuck("its folder can't be read")
                if there == THERE or not _point_at(db, gid, photo_id, target):
                    continue
            transfer._claim(guard, target)
        except FileExistsError:
            continue
        except (OSError, sqlite3.Error) as e:
            return stuck(transfer._why(e))
        _forget(db, gid)
        return True, "RulZ put it back." if name == first else f"RulZ put it back as {name}."
    raise AssertionError  # there is always a next name


def _point_at(db: Database, gid: int, photo_id, target: str) -> bool:
    """Point the photo's row and the guard's at ``target``, both or neither. False when another photo of the library
    (one that is away right now) has that name."""
    with db.transaction():
        row = db.one("SELECT path FROM photos WHERE id=?", (photo_id,))
        # In the folder as the library spells it: it can be reached through a link.
        path = os.path.join(os.path.dirname(row["path"] if row else target), os.path.basename(target))
        if db.one("SELECT 1 FROM photos WHERE path=? COLLATE NOCASE AND id IS NOT ?", (path, photo_id)):
            return False
        db.x("UPDATE photos SET path=? WHERE id=?", (path, photo_id))
        if db.x("UPDATE recycle_guards SET original_path=? WHERE id=?", (target, gid)).rowcount != 1:
            raise sqlite3.DatabaseError("its safety record is gone")
    return True


# ---- after a crash ---------------------------------------------------------------------------------------------------
FINISHED, LEFT_OVER, UNSURE = "finished", "left over", "unsure"


def is_guard(guard, original) -> bool:
    """Can RulZ have made this row of ``recycle_guards``? The guard has a name only RulZ gives, with the photo's
    extension, and is in the photo's folder. The library may come from a backup somebody else made: a row that names any
    other file must never be acted on, because that file would be deleted or renamed."""
    if not (isinstance(guard, str) and isinstance(original, str)) or "\0" in guard + original:
        return False
    folder, name = os.path.split(guard)
    of_photo, photo = os.path.split(original)
    stem, ext = os.path.splitext(name)
    return (os.path.isabs(guard) and os.path.normcase(folder) == os.path.normcase(of_photo)
            and photo not in ("", ".", "..") and _GUARD_STEM.fullmatch(stem) is not None
            and ext.casefold() == os.path.splitext(photo)[1].casefold())


def recover_guards(db: Database) -> set[int]:
    """Finish what a stopped RulZ left behind. A photo that was on its way to the Recycle Bin gets its name back (or
    "name (2)", when another file has it by now); when the library was already updated for it, only the left-over guard
    goes. Returns the ids of photos whose state can't be told right now (a drive that is away, a folder or a library
    that can't be written): a scan must leave their rows alone (``HELD`` finds them too). A row RulZ can't have made
    (``is_guard``) is dropped, and the files it names are left alone."""
    held: set[int] = set()
    rows = db.q("SELECT id, guard_path, original_path, photo_id, state FROM recycle_guards ORDER BY id")
    if not rows:
        return held
    with _durable(db):
        for row in rows:
            try:
                got = _recover_one(db, row)
            except (OSError, ValueError):
                got = UNSURE
            if got == FINISHED:
                db.x("DELETE FROM recycle_guards WHERE id=?", (row["id"],))
            elif got == UNSURE and row["photo_id"] is not None:
                held.add(row["photo_id"])
    return held


def _recover_one(db: Database, row) -> str:
    """FINISHED: the guard is dealt with and its row can go. LEFT_OVER: only the guard itself is left to remove."""
    guard, original = row["guard_path"], row["original_path"]
    if not is_guard(guard, original):
        return FINISHED
    there = _probe(guard)
    if there == GONE:
        return FINISHED  # it never existed, or it was renamed back or removed just before RulZ stopped
    if row["state"] == 1:
        return FINISHED if there == THERE and _unlink(guard) else LEFT_OVER
    name = _probe(original)
    if there == UNKNOWN or name == UNKNOWN:
        return UNSURE
    if name == THERE:
        same = _same(original, guard)
        if same is None:
            return UNSURE
        if same:
            return FINISHED if _drop(db, row["id"], guard) else LEFT_OVER
    return FINISHED if _put_back(db, row["id"], guard, original, row["photo_id"])[0] else UNSURE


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
