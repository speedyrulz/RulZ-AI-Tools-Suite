"""Files written whole or not at all: a crash, a full disk or a killed process during a save leaves the previous file
(or none), never a torn one that loads as garbage. The data goes to <name>.tmp beside the target, which then takes the
target's place in one move."""
from __future__ import annotations

import contextlib
import os
import re
import threading
import time
import uuid
from pathlib import Path

REPLACE_TRIES = 6  # on Windows a reader (the WebUI's poll, a scan) can briefly lock the target


def _replace(tmp: Path, path: Path) -> None:
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


STALE_TMP_SECONDS = 600  # a temporary file this old, of a writer that is gone, was left by a killed save
_TMP_NAME = re.compile(r".+\.(\d+)-[0-9a-f]{8}\.tmp", re.DOTALL)  # writing()'s own names: <name>.<pid>-<hex>.tmp
_swept: dict[str, float] = {}  # folder: when this process last looked for leftovers there (time.monotonic)
_swept_lock = threading.Lock()


def _sweep_due(folder: str) -> bool:
    """True for the first write into `folder` and then for one write every STALE_TMP_SECONDS. Listing the folder for
    every write made caching quadratic: it holds one file per picture and resolution, and every one of them is a
    write (19,000 latents: about 500 s of listing on top of 28 s of writing)."""
    now = time.monotonic()
    with _swept_lock:
        last = _swept.get(folder)
        if last is not None and now - last < STALE_TMP_SECONDS:
            return False
        _swept[folder] = now  # taken before the listing: the other threads that write there do not wait for it
        return True


def _drop_stale(old: str, pid: int | None) -> None:
    """Remove the temporary file `old` of process `pid` (None: not known) if it is old and that process has ended."""
    import psutil

    with contextlib.suppress(OSError, ValueError, OverflowError):  # (OverflowError: a number no system has as a pid)
        if time.time() - os.stat(old).st_mtime < STALE_TMP_SECONDS:
            return
        if pid is not None and (pid == os.getpid() or psutil.pid_exists(pid)):
            return
        os.unlink(old)


def _sweep(path: Path) -> None:
    """Remove the temporary files killed writers left in `path`'s folder (each writer names its own, so the next save
    no longer overwrites one): <name>.<pid>-<hex>.tmp of a process that has ended, once STALE_TMP_SECONDS old. All
    names at once, as the folder is only listed now and then (_sweep_due). The old fixed <name>.tmp could be another
    program's file, so only `path`'s own is looked at. A fine-tune's deltas file can leave several GB this way."""
    try:
        import psutil  # noqa: F401  (_drop_stale asks it)
    except ImportError:
        return
    _drop_stale(f"{path}.tmp", None)
    folder = os.path.abspath(path.parent)
    if not _sweep_due(folder):
        return
    try:
        with os.scandir(folder) as entries:
            found = [m for m in (_TMP_NAME.fullmatch(e.name) for e in entries if e.name.endswith(".tmp")) if m]
    except OSError:
        return
    for m in found:
        _drop_stale(os.path.join(folder, m.group()), int(m.group(1)))


@contextlib.contextmanager
def writing(path):
    """Yields a temporary path beside `path`; what the block writes there becomes `path` when the block ends, and is
    removed if the block fails. The name is this writer's own (<name>.<pid>-<random>.tmp): two processes saving one
    file (the trainer and a WebUI preview writing faces.json) would otherwise move or delete each other's half."""
    path = Path(path)
    _sweep(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        yield tmp
        _replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def save_file(tensors: dict, filename, metadata: dict | None = None) -> None:
    from safetensors.torch import save_file as write  # here, not at the top: it loads PyTorch, and the WebUI answers first

    write(tensors, filename, metadata=metadata)


def save_safetensors(tensors: dict, path, metadata: dict | None = None) -> None:
    with writing(path) as tmp:
        save_file(tensors, str(tmp), metadata=metadata)
