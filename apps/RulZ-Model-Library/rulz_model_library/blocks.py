"""Reading a file for hashing, the next blocks ahead of the hash. Standard library only and Python 3.8 compatible: the
app (hashing.py) and the helper inside WSL (wsl_agent.py, one process per file: keep this module small) use it."""
from __future__ import annotations

import queue
import threading

CHUNK = 8 * 1024 * 1024
READ_AHEAD_BUFFERS = 3  # one being hashed, two read (or being read) meanwhile
READ_AHEAD_MIN = 32 * 1024 * 1024  # a smaller file is read without a second thread


def read_blocks(f, size: int):
    """The bytes of the open file f in order, as memoryviews (each one valid until the next is asked for), for hashing
    only. In a file of READ_AHEAD_MIN or more a second thread reads the next blocks while the caller hashes this one: a
    fast drive then does not wait for the CPU, nor the CPU for the drive. size is only a hint: it always reads to the end.

    Use it with contextlib.closing: once it is closed (the end, a cancel, an error) no thread reads f any more, so f can
    be closed and the file renamed. An error of a read is raised here, after the blocks before it."""
    chunk = min(CHUNK, (max(0, size) // (1024 * 1024) + 1) * 1024 * 1024)
    if size < READ_AHEAD_MIN:
        buf = bytearray(chunk)
        view = memoryview(buf)
        while True:
            n = f.readinto(buf)
            if not n:
                return
            yield view[:n]
    free = queue.SimpleQueue()  # buffers to read into; None: stop
    full = queue.SimpleQueue()  # (buffer, bytes read, error) in the order of the file

    def read() -> None:
        while True:
            buf = free.get()
            if buf is None or stop.is_set():
                return
            try:
                n = f.readinto(buf)
            except BaseException as e:  # noqa: BLE001 - raised again in the thread that hashes
                full.put((buf, 0, e))
                return
            full.put((buf, n, None))
            if not n:
                return

    stop = threading.Event()
    for _ in range(READ_AHEAD_BUFFERS):
        free.put(bytearray(chunk))
    reader = threading.Thread(target=read, name='read-ahead', daemon=True)
    try:
        reader.start()
    except RuntimeError:  # no thread can be made now: read and hash in turns
        yield from read_blocks(f, 0)
        return
    try:
        while True:
            buf, n, error = full.get()
            if error is not None:
                raise error
            if not n:
                return
            yield memoryview(buf)[:n]
            free.put(buf)
    finally:
        stop.set()
        free.put(None)
        reader.join()  # it is in one read at most
