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
from typing import NamedTuple

IS_WINDOWS = sys.platform.startswith("win")
_GRACE = 5  # seconds to wait for the pipes to close after a kill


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
    kwargs: dict = {}
    if IS_WINDOWS:
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(args, cwd=None if cwd is None else str(cwd), env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    threads = [threading.Thread(target=_reader, args=(proc.stdout, out_chunks), daemon=True),
               threading.Thread(target=_reader, args=(proc.stderr, err_chunks), daemon=True)]
    for t in threads:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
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
    for t in threads:  # a grandchild that outlives the command may hold the pipes open: give up after the grace time
        t.join(_GRACE)
    return RunResult(None if timed_out else proc.returncode, _text(out_chunks), _text(err_chunks), timed_out)
