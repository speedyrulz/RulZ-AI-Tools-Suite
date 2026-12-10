"""An exclusive lock on the data folder, held by the operating system on an open file handle."""

from __future__ import annotations

import os
from pathlib import Path

from .datadir import LOCK_NAME


class LockHeldError(Exception):
    """Another run holds the data folder lock."""


class DataLock:
    """Context manager: `with DataLock(data_dir): ...`.

    The lock is on a byte of `index.lock` in the data folder, taken with msvcrt on Windows and
    fcntl.flock elsewhere. A process that dies releases it with its handle; the file itself may
    stay on disk and does not block anyone.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.path = Path(data_dir) / LOCK_NAME
        self._fd: int | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise LockHeldError(
                f"another index, remove or prune run is using the data folder "
                f"{self.path.parent} (lock file {self.path}); wait for it to finish"
            ) from None
        self._fd = fd

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            os.close(fd)

    def __enter__(self) -> "DataLock":
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
