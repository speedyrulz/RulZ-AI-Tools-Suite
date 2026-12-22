"""The run folder's lock: `<job dir>/.run.lock`, held by the trainer for as long as a run or a resume is under way, so
a second trainer never works in the same folder and the WebUI can tell a live run (one started on the command line, for
example) from an interrupted one.

    lock = RunLock(job_dir)
    if not lock.acquire(): ...   # another trainer holds it
    ...
    lock.release()               # or: with RunLock(job_dir) as lock
    is_held(job_dir)             # does a live trainer hold it? changes nothing on disk

The operating system holds the lock (msvcrt.locking on Windows, flock elsewhere) and gives it back when the process
ends, however it ends: there is no stale lock. The file itself stays and is empty; it says nothing about whether the
folder holds a run. Standard library only (the WebUI imports it).
"""
from __future__ import annotations

import errno
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger("rulzllm")

RUN_LOCK_FILE = ".run.lock"
ACQUIRE_SECONDS = 1.0  # is_held() takes the lock for an instant: a trainer that meets it there tries again this long
LOCK_AT = 1 << 30  # Windows locks a byte range and refuses reads inside it: a byte far beyond any content
# what "someone else holds it" looks like (Windows: EACCES, or EDEADLK); anything else: no locking on this file system
HELD_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}


def _lock(fd: int, *, shared: bool = False) -> None:
    """Lock `fd` or raise OSError at once. `shared` (POSIX only): two is_held() at a time do not see each other."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, LOCK_AT, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)


def _unlock_and_close(fd: int, locked: bool = True) -> None:
    try:
        if locked and sys.platform == "win32":
            import msvcrt

            os.lseek(fd, LOCK_AT, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        os.close(fd)  # on POSIX, closing releases the flock


class RunLock:
    """The lock of one run folder (the folder must exist). Not reentrant: a second RunLock of the same folder is
    refused in the same process too."""

    def __init__(self, job_dir) -> None:
        self.path = Path(job_dir) / RUN_LOCK_FILE
        self._fd: int | None = None

    def acquire(self) -> bool:
        """Take the lock. False only when someone else holds it; where it cannot be taken for another reason (a file
        system without locks, a folder that cannot be written) a warning is logged and the answer is True."""
        if self._fd is not None:
            return True
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o666)  # (Python's handles are not inherited by children)
        except OSError as e:
            log.warning("The run folder cannot be locked (%s): nothing keeps a second trainer out of it", e)
            return True
        deadline = time.monotonic() + ACQUIRE_SECONDS
        while True:
            try:
                _lock(fd)
                self._fd = fd
                return True
            except OSError as e:
                if e.errno not in HELD_ERRNOS:
                    _unlock_and_close(fd, locked=False)
                    log.warning("The run folder cannot be locked (%s): nothing keeps a second trainer out of it", e)
                    return True
            if time.monotonic() >= deadline:
                _unlock_and_close(fd, locked=False)
                return False
            time.sleep(0.05)

    def release(self) -> None:
        """Give the lock back; nothing happens when it is not held."""
        fd, self._fd = self._fd, None
        if fd is not None:
            _unlock_and_close(fd)

    def __enter__(self) -> "RunLock":
        """`with` for a caller that needs the lock: BlockingIOError when someone else holds it."""
        if not self.acquire():
            raise BlockingIOError(errno.EAGAIN, "another process holds the run folder's lock", str(self.path))
        return self

    def __exit__(self, *exc) -> bool:
        self.release()
        return False


def is_held(job_dir) -> bool:
    """Whether a live trainer holds the folder's lock. False for a folder or a lock file that is not there and for any
    error. Creates nothing; the lock is taken and given back in passing (a trainer starting just then waits it out)."""
    try:
        fd = os.open(Path(job_dir) / RUN_LOCK_FILE, os.O_RDWR)
    except (OSError, ValueError, TypeError):
        return False
    # on Windows another is_held() looks like a holder for an instant: ask again before saying so
    tries = 4 if sys.platform == "win32" else 1
    locked = held = False
    try:
        for attempt in range(tries):
            try:
                _lock(fd, shared=True)
                locked = True
                break
            except OSError as e:
                if e.errno not in HELD_ERRNOS:
                    break
            if attempt == tries - 1:
                held = True
            else:
                time.sleep(0.02)
    finally:
        _unlock_and_close(fd, locked=locked)
    return held
