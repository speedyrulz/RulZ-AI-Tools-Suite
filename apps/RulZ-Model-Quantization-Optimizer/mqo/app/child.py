"""Entry point of a job the app launched: ``python -m mqo.app.child --job-dir DIR [--entry mod:fn] -- <mqo args>``.

It runs the mqo command in this process, so a vast.ai run keeps its own cleanup (destroy-first ``finally``, the
detached reaper). What it adds:

* a stop request becomes ``KeyboardInterrupt`` in the main thread, the same as Ctrl+C in a terminal. The app sends
  CTRL_BREAK on Windows (SIGINT on Linux) to the job's process group, and also writes ``DIR/stop``; a watcher thread
  turns that file into the same interrupt, for a job the app no longer owns (the app was restarted). Only the first
  request interrupts: later ones are ignored so they cannot break the cleanup that the first one started;
* ``DIR/pid`` holds this process's id (on Windows a venv's python.exe is a launcher, so the app's own child is
  not the process that runs the job);
* ``DIR/exit_code`` holds the exit code when the command returns, so the app knows the outcome after a restart.
"""

from __future__ import annotations

import argparse
import importlib
import os
import signal
import sys
import threading
import time
from pathlib import Path

_interrupted = threading.Event()


def _interrupt(*_args) -> None:
    if _interrupted.is_set():
        return
    _interrupted.set()
    try:
        print("[mqo-app] stop requested: interrupting the job (cleanup runs first)", file=sys.stderr, flush=True)
    finally:  # the interrupt must happen even if the message cannot be written: later stops are ignored
        raise KeyboardInterrupt


def _watch_stop_file(path: Path) -> None:
    """The stop file becomes a real SIGINT. Unlike CTRL_BREAK (or ``_thread.interrupt_main``), SIGINT also wakes a
    main thread that is blocked in ``time.sleep`` on Windows, so a stop lands within about a second."""
    while not _interrupted.is_set():
        if path.exists():
            if not _interrupted.is_set():
                print("[mqo-app] stop file found", file=sys.stderr, flush=True)
                signal.raise_signal(signal.SIGINT)  # runs _interrupt in the main thread
            return
        time.sleep(0.5)


def _install_handlers() -> None:
    signal.signal(signal.SIGINT, _interrupt)
    if hasattr(signal, "SIGBREAK"):  # Windows: CTRL_BREAK_EVENT (and the console closing)
        signal.signal(signal.SIGBREAK, _interrupt)


def _load_entry(spec: str):
    module, _, fn = spec.partition(":")
    return getattr(importlib.import_module(module), fn or "main")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mqo.app.child")
    p.add_argument("--job-dir", required=True)
    p.add_argument("--entry", default="mqo.cli:main")
    p.add_argument("args", nargs=argparse.REMAINDER)
    ns = p.parse_args(argv)
    args = ns.args[1:] if ns.args[:1] == ["--"] else ns.args
    job_dir = Path(ns.job_dir)
    from mqo.cli import end_stdout, utf8_output

    utf8_output()
    _install_handlers()
    threading.Thread(target=_watch_stop_file, args=(job_dir / "stop",), daemon=True, name="mqo-app-stop").start()
    try:  # the real process: a venv's python.exe on Windows is a launcher that starts this one as its child
        from mqo.app.jobs import proc_start  # standard library only

        start = proc_start(os.getpid())
        if start is not None:  # first: the app reads pid, then pid_start, to tell this process from a later one
            (job_dir / "pid_start").write_text(str(start), encoding="utf-8")
        (job_dir / "pid").write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    code = 1
    try:
        print(f"[mqo-app] pid {os.getpid()}: mqo {' '.join(args)}", flush=True)
        code = int(_load_entry(ns.entry)(args) or 0)
    except KeyboardInterrupt:
        code = 130
    except SystemExit as e:  # argparse
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
    except BaseException as e:  # noqa: BLE001 - the app must learn the outcome
        import traceback

        traceback.print_exc()
        print(f"[mqo-app] crashed: {e!r}", file=sys.stderr, flush=True)
        code = 1
    finally:
        try:
            (job_dir / "exit_code").write_text(str(code), encoding="utf-8")
        except OSError:
            pass
    end_stdout()
    return code


if __name__ == "__main__":
    sys.exit(main())
