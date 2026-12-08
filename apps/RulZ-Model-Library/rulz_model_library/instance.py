"""One running copy per data folder: an exclusive lock that the operating system holds on <data>/app.lock.

The lock lives on the open file handle, so the OS drops it when the process ends, also after a crash. The file itself
is never deleted and its existence means nothing; only the lock on it counts."""
from __future__ import annotations

import errno
import logging
import os
import sys
from pathlib import Path

if sys.platform.startswith('win'):
    import msvcrt
else:
    import fcntl

log = logging.getLogger(__name__)

LOCK_NAME = 'app.lock'
# The errors that mean "another handle holds the lock": msvcrt.locking gives EACCES (EDEADLK after its own retries),
# flock gives EWOULDBLOCK / EAGAIN. Anything else means this file system cannot lock.
HELD_ERRNOS = {e for e in (errno.EACCES, getattr(errno, 'EDEADLK', None), getattr(errno, 'EDEADLOCK', None),
                           errno.EAGAIN, getattr(errno, 'EWOULDBLOCK', None)) if e is not None}


class AlreadyRunning(Exception):
    """Another process (or another handle in this one) holds the lock on this data folder."""


class InstanceLock:
    def __init__(self, fd: int, path: Path) -> None:
        self.fd = fd
        self.path = path

    def close(self) -> None:
        fd, self.fd = self.fd, -1
        if fd < 0:
            return
        try:
            if sys.platform.startswith('win'):
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


_held: InstanceLock | None = None  # kept for the life of the process


def acquire(folder) -> InstanceLock | None:
    """Take the lock on <folder>/app.lock (created if missing). Returns the lock, which stays held until the process
    ends; None when the lock file cannot be opened at all (read-only folder, odd file system): the caller goes on
    without a lock. Raises AlreadyRunning when another copy holds it."""
    global _held
    path = Path(folder) / LOCK_NAME
    # Opening and locking are kept apart: on Windows both fail with PermissionError, and they mean opposite things.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o644)
    except OSError as e:
        log.warning('could not open the lock file %s (%s): going on without a lock', path, e)
        return None
    try:
        if sys.platform.startswith('win'):
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # one byte at offset 0; locking past the end is allowed
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # flock: a second open in this process is refused too
    except OSError as e:
        try:
            os.close(fd)
        except OSError:
            pass
        if e.errno in HELD_ERRNOS:
            raise AlreadyRunning(str(e)) from e
        # the file opened but this file system cannot lock it: go on without a lock, as when it cannot be opened
        log.warning('could not lock %s (%s): going on without a lock', path, e)
        return None
    lock = InstanceLock(fd, path)
    _held = lock
    return lock


def release() -> None:
    """Drop the lock this process holds (tests; the OS does it when the process ends)."""
    global _held
    lock, _held = _held, None
    if lock is not None:
        lock.close()
