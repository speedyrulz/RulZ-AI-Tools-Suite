"""Run a command, capture its output, and on a timeout kill the whole process tree.

subprocess.run(timeout=...) only kills the direct child. On Windows the AI CLIs (claude, codex) are npm .cmd shims:
cmd.exe starts node, so a timeout killed cmd.exe while node kept the output pipes open and communicate() waited for
node to finish. This module kills the tree (taskkill /T on Windows, a process group on POSIX) and still returns
whatever the command had printed by then.

Call it from a worker thread: it blocks until the command ends or the timeout hits.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from typing import NamedTuple

IS_WINDOWS = sys.platform.startswith("win")
_GRACE = 5  # seconds to wait for the pipes to close after a kill
_NO_TIMEOUT_CAP = 60  # timeout=None: longest wait for a grandchild that still holds the pipes after the command exited


class RunResult(NamedTuple):
    returncode: int | None  # None: the command was killed on the timeout
    stdout: str
    stderr: str
    timed_out: bool


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill proc and everything it started. Call it while proc is still alive: taskkill finds the tree by parent pid."""
    if IS_WINDOWS:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    try:
        proc.kill()  # fallback when the tree kill missed the direct child
    except OSError:
        pass


def own_group(windows: bool) -> dict:
    """The Popen options that put the command in its own process group (a new session on POSIX), so kill_tree reaches
    all of it."""
    if windows:
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def _reader(stream, chunks: list[bytes]) -> None:
    try:
        while True:
            chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
    except (OSError, ValueError):
        pass


def _text(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode("utf-8", "replace").replace("\r\n", "\n")


def run_capture(args: list[str], cwd: str | os.PathLike | None = None, timeout: float | None = None,
                env: dict | None = None) -> RunResult:
    """Run args (no shell, stdin closed), return (returncode, stdout, stderr, timed_out) as UTF-8 text.

    On a timeout the whole process tree is killed, returncode is None and the partial output is returned.
    Raises OSError when the command cannot be started (like subprocess.run).
    """
    proc = subprocess.Popen(args, cwd=None if cwd is None else str(cwd), env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **own_group(IS_WINDOWS))
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    threads = [threading.Thread(target=_reader, args=(proc.stdout, out_chunks), daemon=True),
               threading.Thread(target=_reader, args=(proc.stderr, err_chunks), daemon=True)]
    for t in threads:
        t.start()
    timed_out = False
    started = time.monotonic()
    try:
        proc.wait(timeout=timeout)
        waited = time.monotonic()
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_tree(proc)
        try:
            proc.wait(timeout=_GRACE)
        except subprocess.TimeoutExpired:
            pass
    except BaseException:  # e.g. KeyboardInterrupt: do not leave the tree running
        kill_tree(proc)
        raise
    if timed_out:  # the tree was killed: the pipes close at once, a short grace is enough
        for t in threads:
            t.join(_GRACE)
    else:
        # The direct child exited, but a grandchild that inherited the pipes may still be writing. Keep reading until
        # the overall deadline (start + timeout); with no timeout wait at most _NO_TIMEOUT_CAP seconds after the command
        # exited (a long command still gets its whole drain time). If a reader is still open then, report a timeout.
        # The grandchild is not killed: its parent is gone, so taskkill /T and the process group can no longer find it,
        # and a Windows job object is not used here.
        deadline = started + timeout if timeout is not None else waited + _NO_TIMEOUT_CAP
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        if any(t.is_alive() for t in threads):
            timed_out = True
    return RunResult(None if timed_out else proc.returncode, _text(out_chunks), _text(err_chunks), timed_out)
