"""A lock file that says "a window is working on this folder". The system frees the lock when the app ends or crashes,
so nothing is left locked. Used for vast.ai runs (vast.lock_run) and restore points (restore.py). No Qt here."""
import errno
import os


class Held(Exception):
    """Another open window (or another part of this one) holds the lock."""


def take(path, create=True):
    """Lock the file `path`, made when it isn't there (create=False: not made, None then). Returns what release()
    takes, or None when no lock can be made here (a denied file, a drive without locks): that is not a held lock.
    Raises Held only when it is really held."""
    fd = None
    try:
        fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0))
    except OSError:  # a denied file is not a held lock
        return None
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError as e:
        os.close(fd)
        if e.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK):
            raise Held(str(path)) from None
        return None


def release(fd):
    """Let go of what take() returned (None is fine)."""
    if fd is None:
        return
    try:
        if os.name == "nt":  # at once: after a bare close Windows may take a moment
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass
