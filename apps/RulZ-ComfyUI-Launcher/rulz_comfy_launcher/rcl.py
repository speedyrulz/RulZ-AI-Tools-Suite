"""rcl: start, stop and read the state of configurations of a running RulZ ComfyUI Launcher from a terminal or
a script (``rcl.exe`` in the build, next to the launcher).

It talks to the launcher through the local socket the launcher already has for "one launcher per config file"
(a named pipe only the same Windows user can open). No Qt here: rcl is a small console program.

When no launcher is running, ``--start`` and ``--status`` start one, hidden in the tray, and wait for it.
``--stop`` and ``--stop-all`` do not: with no launcher there is nothing to stop, except servers that keep
running when the launcher closes. When its list names one, rcl says so and ends with 5.
"""
from __future__ import annotations

import argparse
import errno
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import ctrlc, pipename

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_UNKNOWN_NAME = 3
EXIT_REFUSED = 4
EXIT_UNAVAILABLE = 5
EXIT_WAIT_FAILED = 6
EXIT_WAIT_TIMEOUT = 7
EXIT_INTERRUPTED = 130    # Ctrl+C, the usual number for it

REPLY_TIMEOUT = 30.0      # the launcher's RAM check before a start can take a few seconds
CONNECT_TIMEOUT = 3.0     # a pipe that is there but busy
SPAWN_TIMEOUT = 20.0      # a launcher just started needs a moment before it listens
POLL_SECONDS = 0.25       # --wait: how often the state is read
MAX_WAIT = 86400.0
ERROR_PIPE_BUSY = 231

DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
CREATE_BREAKAWAY_FROM_JOB = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)

LAUNCHER_EXE = "RulZ ComfyUI Launcher.exe"

EPILOG = """exit codes:
  0  done (with --wait: the configuration is running)
  2  wrong arguments, or a name that matches several configurations (use the id)
  3  no configuration has that name
  4  the start was refused (also while the configuration is still stopping); the reasons are printed
  5  the launcher cannot be reached, is closing, is waiting for an answer in its window, or is too old
     for rcl
  6  --wait: the configuration failed or stopped
  7  --wait: still not running when the time was up
  130  stopped with Ctrl+C; a start that was already sent goes on in the launcher

--status prints a JSON list: name, id, state, port, url, status, responding, checked.
"""

# Seams for the tests.
_open = open
_popen = subprocess.Popen
_sleep = time.sleep
_clock = time.monotonic


class RclError(Exception):
    """Ends rcl with a message and an exit code."""

    def __init__(self, message: str, code: int = EXIT_UNAVAILABLE):
        super().__init__(message)
        self.message = message
        self.code = code


class NoLauncher(RclError):
    """The pipe is not there: no launcher runs for this config file."""


# ---------------------------------------------------------------------- the pipe
def _pipe_busy(exc: OSError) -> bool:
    """True when opening failed because every instance of the pipe is busy (another rcl is talking to the
    launcher). Python's open() goes through the C runtime, which turns ERROR_PIPE_BUSY (231) into errno
    EINVAL and leaves ``winerror`` unset, so both forms count. The path is our own pipe name, so EINVAL
    has no other cause here; a real problem still ends when the connect time runs out."""
    winerror = getattr(exc, "winerror", None)
    if winerror is not None:
        return winerror == ERROR_PIPE_BUSY
    return exc.errno == errno.EINVAL


def open_pipe(path: str, timeout: float, wait_for_pipe: bool = False):
    """Open the launcher's pipe, trying again for up to ``timeout`` while it is busy. A pipe that is not
    there means no launcher runs, at once, unless ``wait_for_pipe`` (a launcher was just started)."""
    deadline = _clock() + timeout
    while True:
        try:
            return _open(path, "r+b", buffering=0)
        except FileNotFoundError:
            if not wait_for_pipe or _clock() >= deadline:
                raise NoLauncher("The launcher is not running.") from None
        except PermissionError:
            raise RclError("The launcher's socket belongs to another Windows user.") from None
        except OSError as exc:
            if not _pipe_busy(exc) or _clock() >= deadline:
                raise RclError(f"The launcher could not be reached: {exc}") from None
        _sleep(0.1)


def _read_line(handle, timeout: float) -> bytes:
    """Read up to the first newline (or the end), for at most ``timeout`` seconds. The read runs in a thread
    so a launcher that never answers cannot hold rcl forever."""
    result: dict = {"data": b"", "error": None}

    def reader():
        data = b""
        try:
            while b"\n" not in data and len(data) <= pipename.MAX_LINE * 16:
                chunk = handle.read(4096)
                if not chunk:
                    break
                data += chunk
        except OSError as exc:   # the launcher hung up (a broken pipe is the end of the answer)
            result["error"] = exc
        result["data"] = data

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise RclError(f"The launcher did not answer within {int(timeout)} s.")
    return result["data"]


def exchange(path: str, request: dict, connect_timeout: float = CONNECT_TIMEOUT,
             reply_timeout: float = REPLY_TIMEOUT, wait_for_pipe: bool = False) -> dict:
    """Send one request and return the launcher's reply."""
    handle = open_pipe(path, connect_timeout, wait_for_pipe)
    finished = False
    try:
        line = pipename.PREFIX + json.dumps(request, ensure_ascii=True).encode("ascii") + b"\n"
        try:
            view = memoryview(line)
            while view:
                written = handle.write(view)
                if not written:
                    raise OSError("nothing was written")
                view = view[written:]
        except OSError:
            data = b""
        else:
            data = _read_line(handle, reply_timeout)
        finished = True
    finally:
        if finished:
            try:
                handle.close()
            except OSError:
                pass
    text = data.split(b"\n", 1)[0].strip()
    if not text:
        raise RclError("The launcher did not answer. It may be a version without rcl support "
                       "(1.5.0 or older); update it.")
    try:
        answer = json.loads(text.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise RclError("The launcher's answer could not be read.") from None
    if not isinstance(answer, dict) or not isinstance(answer.get("code"), int):
        raise RclError("The launcher's answer could not be read.")
    return answer


# ---------------------------------------------------------------------- starting the launcher
def launcher_command(config: Path | None) -> tuple[list[str], str]:
    """The command that starts the launcher hidden in the tray, and its working folder."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).with_name(LAUNCHER_EXE)
        if not exe.is_file():
            raise RclError(f"{LAUNCHER_EXE} was not found next to rcl.exe.")
        command, folder = [str(exe)], exe.parent
    else:
        folder = Path(__file__).resolve().parent.parent
        python = Path(sys.executable)
        windowed = python.with_name("pythonw.exe")
        command = [str(windowed if windowed.is_file() else python), str(folder / "main.pyw")]
    command.append("--minimized")
    if config is not None:
        command += ["--config", str(config)]
    return command, str(folder)


def spawn_launcher(config: Path | None) -> None:
    """Start the launcher on its own: no console, not tied to this terminal or to a job it runs in."""
    command, folder = launcher_command(config)
    kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                  close_fds=True, cwd=folder)
    flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        _popen(command, creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **kwargs)
    except OSError:
        # A job that does not allow breaking away refuses that flag; start inside it then.
        try:
            _popen(command, creationflags=flags, **kwargs)
        except OSError as exc:
            raise RclError(f"The launcher could not be started: {exc}") from None


def request(path: str, data: dict, config: Path | None, may_start: bool) -> dict:
    """Send a request; when no launcher runs and ``may_start``, start one and try for up to 20 s."""
    try:
        return exchange(path, data)
    except NoLauncher:
        if not may_start:
            raise
    spawn_launcher(config)
    try:
        return exchange(path, data, connect_timeout=SPAWN_TIMEOUT, wait_for_pipe=True)
    except NoLauncher:
        # Not "nothing runs": the caller must not mistake this for a launcher that was never there.
        raise RclError(f"The launcher was started but could not be reached within {int(SPAWN_TIMEOUT)} s.") \
            from None


# ---------------------------------------------------------------------- the program
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rcl", description="Start, stop and read the state of configurations of RulZ ComfyUI Launcher.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", metavar="PATH",
                        help="the launcher's config file, when it was started with --config")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--start", metavar="NAME", help="start a configuration (its name or id)")
    what.add_argument("--stop", metavar="NAME", help="stop a configuration (its name or id)")
    what.add_argument("--stop-all", action="store_true", help="stop every configuration")
    what.add_argument("--status", action="store_true", help="print every configuration and its state as JSON")
    parser.add_argument("--wait", metavar="SECONDS", type=float,
                        help="with --start: wait until it is running (exit 0), failed or stopped (6), "
                             "or the time is up (7)")
    return parser


def _say(text: str, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    if stream is not None and text:
        print(text, file=stream)


def _print_reply(answer: dict) -> None:
    ok = answer.get("code") == EXIT_OK
    _say(str(answer.get("message") or ""), error=not ok)
    for reason in answer.get("reasons") or []:
        _say(f"  - {reason}", error=True)


def wait_until_running(path: str, profile_id: str, seconds: float) -> int:
    deadline = _clock() + seconds
    while True:
        answer = exchange(path, {"cmd": "status"})
        if answer.get("code") != EXIT_OK:
            _print_reply(answer)
            return int(answer["code"])
        entry = next((c for c in answer.get("configurations") or [] if c.get("id") == profile_id), None)
        state = entry.get("state") if entry else None
        if state == "running":
            _say("It is running.")
            return EXIT_OK
        if entry is None or state in ("failed", "stopped"):
            _say(f"It did not start (state: {state or 'deleted'}).", error=True)
            return EXIT_WAIT_FAILED
        left = deadline - _clock()
        if left <= 0:
            _say(f"Still not running after {seconds:g} s (state: {state}).", error=True)
            return EXIT_WAIT_TIMEOUT
        _sleep(min(POLL_SECONDS, left))


def servers_left_running(config_path: Path, name: str | None) -> bool:
    """Whether the launcher left a server running that this stop is about (``name`` None: any), going by its
    list of them (detachedrun.py). The list is only read, never changed; one that cannot be read counts."""
    from .detachedrun import records_path
    path = records_path(config_path)
    try:
        servers = json.loads(path.read_text(encoding="utf-8"))["servers"]
        if name is None:
            return bool(servers)
        wanted = name.strip().casefold()
        wanted = wanted.removesuffix(pipename.ORPHAN_SUFFIX)   # a deleted one, as --status lists it
        if any(wanted in (key.casefold(), str(e.get("name")).strip().casefold()) for key, e in servers.items()):
            return True
    except FileNotFoundError:
        return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return True
    try:   # renamed since its server was started: the config file has the new name
        profiles = json.loads(config_path.read_text(encoding="utf-8-sig"))["profiles"]
        return any(str(p.get("name")).strip().casefold() == wanted and p.get("id") in servers for p in profiles)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in[:1] == [ctrlc.OPTION]:
        # Not a command for the launcher: the helper the launcher uses for a clean stop of a ComfyUI that runs
        # on Windows (ctrlc.py). Not in --help.
        return ctrlc.main(args_in)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass
    parser = build_parser()
    args = parser.parse_args(argv)   # wrong arguments exit with 2
    if args.wait is not None:
        if args.start is None:
            parser.error("--wait only goes with --start")
        if not 0 <= args.wait <= MAX_WAIT:
            parser.error(f"--wait must be between 0 and {int(MAX_WAIT)} seconds")

    config = Path(args.config).resolve() if args.config else None
    path = pipename.pipe_path(pipename.server_name(pipename.config_path_from_arg(args.config)))
    if args.start is not None:
        data, may_start = {"cmd": "start", "name": args.start}, True
    elif args.stop is not None:
        data, may_start = {"cmd": "stop", "name": args.stop}, False
    elif args.stop_all:
        data, may_start = {"cmd": "stop-all"}, False
    else:
        data, may_start = {"cmd": "status"}, True

    try:
        try:
            answer = request(path, data, config, may_start)
        except NoLauncher:
            if servers_left_running(pipename.config_path_from_arg(args.config), args.stop):
                _say("The launcher is not running, but it left a server running that may still be up. Start "
                     "the launcher (rcl --status does), then stop it again.", error=True)
                return EXIT_UNAVAILABLE
            _say("The launcher is not running, so nothing runs: nothing to stop.")
            return EXIT_OK
        code = int(answer.get("code", EXIT_UNAVAILABLE))
        if data["cmd"] == "status" and code == EXIT_OK:
            _say(json.dumps(answer.get("configurations") or [], indent=2, ensure_ascii=True))
            return EXIT_OK
        _print_reply(answer)
        if code == EXIT_OK and args.wait is not None and isinstance(answer.get("id"), str):
            return wait_until_running(path, answer["id"], args.wait)
        return code if code in (EXIT_OK, EXIT_USAGE, EXIT_UNKNOWN_NAME, EXIT_REFUSED, EXIT_UNAVAILABLE) \
            else EXIT_UNAVAILABLE
    except RclError as exc:
        _say(exc.message, error=True)
        return exc.code
    except KeyboardInterrupt:
        _say("Interrupted. If the start was already sent, it goes on in the launcher." if data["cmd"] == "start"
             else "Interrupted.", error=True)
        return EXIT_INTERRUPTED
