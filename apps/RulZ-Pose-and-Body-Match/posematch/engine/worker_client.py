"""EngineWorker: the pose engine in its own background process, behind one interface.

The calling program sends image file paths and gets back the people found. A model crash only
ends the worker; ending the worker frees all VRAM; the card is chosen by name. The window of
phase 3 uses this class unchanged. `posematch.engine.runner.InProcessRunner` has the same
methods and exceptions. The protocol is described in docs/worker.md.

Threads: one lock serialises requests. `unload()` and `close()` may be called from any thread at
any time; they end the process at once and a call in flight raises WorkerStopped. The waits are
short timed slices, so Ctrl+C in the main thread is handled at once, and any exception that
leaves a request in flight (KeyboardInterrupt included) kills the worker, so that a half-read
reply is never read by the next request.
"""

from __future__ import annotations

import collections
import itertools
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import posematch
from posematch import gpu
from posematch.contract import Box, validate_person
from posematch.engine import wire
from posematch.engine.errors import (
    EngineAnalyseError,
    EngineLoadError,
    EngineWorkerError,
    VramFailure,
    WorkerCrashed,
    WorkerProtocolError,
    WorkerStopped,
    WorkerTimeout,
    build_vram_error,
    is_cuda_failure,
)
from posematch.engine.registry import create_engine
from posematch.engine.runner import FileAnalysis, _notify
from posematch.imageio import ImageReadError

_SLICE_S = 0.2  # how long one wait lasts before the caller's thread looks around again
_GRACE_S = 3.0  # how long a polite shutdown may take before the process is killed
_STDERR_LINES = 200

__all__ = ["EngineWorker", "FileAnalysis"]


# --------------------------------------------------------------------------------------------
# One child process
# --------------------------------------------------------------------------------------------


class _Eof:
    pass


@dataclass
class _Broken:
    message: str


_EOF = _Eof()


class _Child:
    """A running worker process, its pipes and its reader threads."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.frames: queue.Queue[Any] = queue.Queue()
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=_STDERR_LINES)
        self.stopped = False  # unload() or close() ended it
        self.loaded = False
        self.threads = [
            threading.Thread(target=self._read_frames, name="worker-frames", daemon=True),
            threading.Thread(target=self._drain_stderr, name="worker-stderr", daemon=True),
        ]
        for t in self.threads:
            t.start()

    def _read_frames(self) -> None:
        try:
            while True:
                frame = wire.read_frame(self.proc.stdout)
                if frame is None:
                    break
                self.frames.put(frame)
            self.frames.put(_EOF)
        except wire.ProtocolError as exc:
            self.frames.put(_Broken(str(exc)))
        except (OSError, ValueError):  # the pipe was closed under us
            self.frames.put(_EOF)

    def _drain_stderr(self) -> None:
        try:
            for raw in iter(self.proc.stderr.readline, b""):
                self.stderr_tail.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
        except (OSError, ValueError):
            pass


class _Timeout(Exception):
    pass


class _Died(Exception):
    pass


class _Protocol(Exception):
    pass


@dataclass
class _Phase:
    """Where a request is: "start", "load" (an explicit load) or "analyse"; `loading` is True
    between the worker's `loading` and `loaded` events."""

    name: str
    loading: bool = False

    @property
    def is_load(self) -> bool:
        return self.name in ("start", "load") or self.loading


def _package_parent() -> str:
    return str(Path(posematch.__file__).resolve().parent.parent)


# --------------------------------------------------------------------------------------------
# The parent-side interface
# --------------------------------------------------------------------------------------------


class EngineWorker:
    """A pose engine running in a background process, started on first need."""

    def __init__(
        self,
        engine_name: str,
        device: str,
        *,
        python: str | None = None,
        idle_unload_s: float | None = None,
        start_timeout_s: float = 60,
        load_timeout_s: float = 600,
        analyse_timeout_s: float = 180,
    ) -> None:
        engine = create_engine(engine_name)  # loads nothing
        self.engine_name = engine_name
        self.device = device
        self.engine_id: str = engine.engine_id
        self.has_joint_conf: bool = engine.has_joint_conf
        self.load_s: float | None = None
        self._python = python or sys.executable
        self._explicit_python = python is not None
        self._idle_s = idle_unload_s
        self._start_timeout = start_timeout_s
        self._load_timeout = load_timeout_s
        self._analyse_timeout = analyse_timeout_s
        self._lock = threading.Lock()  # one request at a time
        self._state = threading.Lock()  # guards _child and _closed (held only briefly)
        self._child: _Child | None = None
        self._closed = False
        self._request_generation = 0  # the stop generation when the current request began
        self._stop_generation = 0  # bumped under _state whenever the worker is ended on purpose
        self._closed_event = threading.Event()
        self._load_failure: EngineWorkerError | None = None
        self._resolved: tuple[str, dict[str, str]] | None = None
        self._card: gpu.Card | None = None  # as it was when _resolve looked it up
        self._ids = itertools.count(1)
        self._last_used = time.monotonic()
        self._idle_thread: threading.Thread | None = None
        self._start_idle_thread()

    # -- public ----------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """True when a worker process is alive and has loaded the engine. Best effort: takes no
        lock, never blocks and never starts anything."""
        child = self._child
        return (
            child is not None and child.loaded and not child.stopped
            and child.proc.poll() is None
        )

    def ensure_loaded(self, *, on_event: Callable[[str], None] | None = None) -> None:
        """Start the worker if needed and load the engine (a window's preload).

        `on_event`, if given, is called with "loading" just before a load this call makes and
        with "loaded" after it succeeds (nothing when the engine is already loaded). It runs on
        the calling thread; an exception it raises is ignored.
        """
        with self._request():
            self._raise_if_load_failed()
            child = self._child_for_request()
            if child.loaded:
                return
            phase = _Phase("load")
            _notify(on_event, "loading")
            reply = self._run(
                child, {"type": "load", "engine": self.engine_name, "device": self._device_arg()},
                self._load_timeout, phase,
            )
            self._after_reply(child, reply, phase)
            self._take_loaded(child, reply)
            _notify(on_event, "loaded")

    def analyse_file(
        self,
        path: str | Path,
        *,
        boxes: Sequence[Box] | None = None,
        thumbnail: bool = False,
        on_event: Callable[[str], None] | None = None,
        next_path: str | Path | None = None,
    ) -> FileAnalysis:
        """Analyse one image file. Starts the worker and loads the engine on first need.

        `next_path` is the file the caller will ask for next, if it knows: the worker reads that
        image while the engine works on this one. It changes no answer.

        `on_event`, if given, is called with "loading" and "loaded" as the worker reports them
        (only when this call loads the engine), on the calling thread; an exception it raises
        is ignored.
        """
        with self._request():
            self._raise_if_load_failed()
            child = self._child_for_request()
            req = {
                "type": "analyse", "engine": self.engine_name, "device": self._device_arg(),
                "path": os.fspath(path),
                "boxes": None if boxes is None else [[float(v) for v in b] for b in boxes],
                "thumbnail": bool(thumbnail),
                "next_path": None if next_path is None else os.fspath(next_path),
            }
            phase = _Phase("analyse")
            reply = self._run(child, req, self._analyse_timeout, phase, on_event)
            self._after_reply(child, reply, phase)
            return self._decode_analysis(child, reply)

    def unload(self) -> None:
        """End the process now (a polite shutdown when nothing is in flight, otherwise a kill).
        The next call starts it again. A call in flight raises WorkerStopped."""
        self._end()

    def set_idle_unload(self, seconds: float | None) -> None:
        """Change ``idle_unload_s`` while running; None switches it off. The worker process and
        a request in flight are not touched. Never waits."""
        self._idle_s = seconds
        self._start_idle_thread()

    def close(self) -> None:
        """Unload, and refuse every later call. Safe to call twice."""
        with self._state:
            self._closed = True
        self._closed_event.set()
        self._end()

    def __enter__(self) -> "EngineWorker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- locking ---------------------------------------------------------------------------

    def _request(self) -> "_RequestGuard":
        return _RequestGuard(self)

    def _acquire(self) -> None:
        while not self._lock.acquire(timeout=_SLICE_S):
            if self._closed:
                raise EngineWorkerError("this worker is closed")
        if self._closed:
            self._lock.release()
            raise EngineWorkerError("this worker is closed")
        # Read once per request, with the lock held: a start in this request compares with it.
        self._request_generation = self._stop_generation

    def _raise_if_load_failed(self) -> None:
        if self._load_failure is not None:
            raise self._load_failure

    # -- starting --------------------------------------------------------------------------

    def _device_arg(self) -> str:
        return self._resolve()[0]

    def _resolve(self) -> tuple[str, dict[str, str]]:
        """The device string the engine gets, and the environment that picks the card."""
        if self._resolved is None:
            device = self.device.strip()
            if device.lower() == "cpu":
                self._resolved = ("cpu", {"CUDA_VISIBLE_DEVICES": "-1"})
            else:
                card = self._card = gpu.find_card(device)  # unknown name: GpuError listing the cards
                self._resolved = (
                    card.uuid,
                    {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": card.uuid},
                )
        return self._resolved

    def _child_env(self, extra: dict[str, str]) -> dict[str, str]:
        env = dict(os.environ)
        old = env.get("PYTHONPATH")
        env["PYTHONPATH"] = _package_parent() + (os.pathsep + old if old else "")
        env["PYTHONUTF8"] = "1"
        env.update(extra)
        return env

    def _child_for_request(self) -> _Child:
        """The running child, started (and said hello) if there is none."""
        child = self._child
        if child is not None and child.proc.poll() is None:
            return child
        if child is not None:
            self._kill(child)
        try:
            return self._start()
        except EngineLoadError as exc:
            self._load_failure = exc
            raise

    def _stop_requested(self, generation: int) -> bool:
        """True when unload(), close() or the idle timer ended the worker since `generation`
        was read (or the worker is closed)."""
        return self._closed or self._stop_generation != generation

    def _worker_command(self) -> list[str]:
        """The command that starts the worker process. In a PyInstaller build `sys.executable`
        is the app's exe, so the worker is the console exe `posematch.exe` next to it, run as
        `posematch.exe worker` (a console-subsystem exe has working pipes and no flashing
        window). An explicit `python=` always wins."""
        if not self._explicit_python and getattr(sys, "frozen", False):
            return [str(Path(sys.executable).resolve().parent / "posematch.exe"), "worker"]
        return [self._console_python(), "-m", "posematch.engine.worker"]

    def _console_python(self) -> str:
        """`self._python`, but python.exe when it is pythonw.exe (the window started from source
        by start-windows.bat). The worker talks over its stdin/stdout pipes and writes to stderr,
        and a windowless interpreter has no standard streams of its own; python.exe is started
        with CREATE_NO_WINDOW, so it shows no console either."""
        if not self._explicit_python and os.name == "nt":
            path = Path(self._python)
            if path.name.lower() == "pythonw.exe" and (path.parent / "python.exe").is_file():
                return str(path.parent / "python.exe")
        return self._python

    def _start(self) -> _Child:
        # A stop request (unload, close, idle) that arrives while the worker is being started
        # finds no child to end, so it bumps the generation instead; every step below checks it.
        # The generation was read when this request got the request lock (_acquire), so a stop
        # request during the checks before _start is seen too.
        generation = self._request_generation
        try:
            known = self._resolved is not None
            _device, extra = self._resolve()
            if not known and self._card is not None:  # looked up just now: the worker need not
                extra = {**extra, **gpu.hand_over(self._card)}
        except Exception as exc:  # noqa: BLE001 - GpuError: no such card
            if self._stop_requested(generation):  # not a failure to cache: the call was stopped
                raise WorkerStopped("the worker was ended by unload() or close()") from exc
            raise EngineLoadError(type(exc).__name__, str(exc), self.engine_id) from exc
        if self._stop_requested(generation):
            raise WorkerStopped("the worker was ended by unload() or close()")
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            proc = subprocess.Popen(
                self._worker_command(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=self._child_env(extra), creationflags=flags,
            )
        except OSError as exc:
            if self._stop_requested(generation):
                raise WorkerStopped("the worker was ended by unload() or close()") from exc
            raise EngineLoadError(type(exc).__name__, f"cannot start the worker: {exc}",
                                  self.engine_id) from exc
        child = _Child(proc)
        with self._state:
            stale = self._stop_requested(generation)
            if not stale:
                self._child = child
        if stale:  # a stop request came while the process was being launched
            self._kill(child, by_user=True)
            raise WorkerStopped("the worker was ended by unload() or close()")
        phase = _Phase("start")
        try:
            hello = self._recv(child, time.monotonic() + self._start_timeout)
            if hello.get("type") != "hello" or hello.get("protocol") != wire.PROTOCOL_VERSION:
                raise _Protocol(f"unexpected first frame {hello.get('type')!r} / protocol "
                                f"{hello.get('protocol')!r}")
            if self._stop_requested(generation):  # backstop: the child was published, so
                self._kill(child, by_user=True)  # the stop request normally ended it already
                raise WorkerStopped("the worker was ended by unload() or close()")
        except (_Timeout, _Died, _Protocol) as exc:
            raise self._failure(child, exc, phase, kill=True) from None
        except WorkerStopped:
            raise
        except BaseException:
            self._kill(child)
            raise
        return child

    # -- talking ---------------------------------------------------------------------------

    def _recv(self, child: _Child, deadline: float) -> dict[str, Any]:
        """The next frame from the child, waiting in short slices."""
        while True:
            if child.stopped:
                raise WorkerStopped("the worker was ended by unload() or close()")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _Timeout()
            try:
                item = child.frames.get(timeout=min(_SLICE_S, remaining))
            except queue.Empty:
                continue
            if item is _EOF:
                if child.stopped:
                    raise WorkerStopped("the worker was ended by unload() or close()")
                raise _Died()
            if isinstance(item, _Broken):
                if child.stopped:  # ended on purpose in the middle of a frame
                    raise WorkerStopped("the worker was ended by unload() or close()")
                raise _Protocol(item.message)
            return item

    def _send(self, child: _Child, req: dict[str, Any]) -> None:
        try:
            wire.write_frame(child.proc.stdin, req)
        except (OSError, ValueError):
            if child.stopped:
                raise WorkerStopped("the worker was ended by unload() or close()") from None
            raise _Died() from None

    def _run(self, child: _Child, req: dict[str, Any], timeout: float, phase: _Phase,
             on_event: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Send one request and return its reply or error frame, following the events.

        Any failure ends the worker (except WorkerStopped, which means it was ended already)
        and raises the public exception for the phase the request was in.
        """
        rid = next(self._ids)
        req = dict(req, id=rid)
        try:
            self._send(child, req)
            deadline = time.monotonic() + timeout
            while True:
                frame = self._recv(child, deadline)
                if frame.get("id") != rid:
                    raise _Protocol(f"a frame has id {frame.get('id')!r}, expected {rid}")
                kind = frame.get("type")
                if kind == "event":
                    name = frame.get("name")
                    if name == "loading":
                        phase.loading = True
                        deadline = time.monotonic() + self._load_timeout
                        _notify(on_event, "loading")
                    elif name == "loaded":
                        self._take_loaded(child, frame)
                        phase.loading = False
                        deadline = time.monotonic() + self._analyse_timeout
                        _notify(on_event, "loaded")
                    else:
                        raise _Protocol(f"unknown event {name!r}")
                    continue
                if kind not in ("reply", "error"):
                    raise _Protocol(f"unknown frame type {kind!r}")
                return frame
        except (_Timeout, _Died, _Protocol) as exc:
            raise self._failure(child, exc, phase, kill=True) from None
        except WorkerStopped:
            raise
        except BaseException:
            self._kill(child)  # also KeyboardInterrupt: no half-read reply stays behind
            raise

    def _take_loaded(self, child: _Child, fields: dict[str, Any]) -> None:
        """Record a finished load; the engine id must be the parent's."""
        got = fields.get("engine_id")
        if got != self.engine_id:
            self._kill(child)
            error = EngineLoadError(
                "EngineIdMismatch",
                f"the worker loaded engine {got!r} but this side expects {self.engine_id!r}",
                self.engine_id,
            )
            self._load_failure = error
            raise error
        child.loaded = True
        self.load_s = fields.get("load_s")

    def _failure(self, child: _Child, exc: Exception, phase: _Phase, *, kill: bool
                 ) -> EngineWorkerError:
        """The public exception for a crash, timeout or protocol error in `phase`."""
        if isinstance(exc, _Died):
            try:
                code = child.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = None
            child.threads[1].join(timeout=1)
            text = f"the worker process ended unexpectedly (exit code {code})"
        elif isinstance(exc, _Timeout):
            secs = self._load_timeout if phase.is_load else self._analyse_timeout
            if phase.name == "start":
                secs = self._start_timeout
            text = f"the worker did not answer within {secs:g} s and was killed"
        else:
            text = f"the worker broke the protocol and was killed: {exc}"
        tail = list(child.stderr_tail)
        if kill:
            self._kill(child)
            if isinstance(exc, _Died):
                tail = list(child.stderr_tail)
        if tail:
            text += "; last error output:\n" + "\n".join(tail[-20:])
        if phase.is_load:
            kind = {_Died: "WorkerCrashed", _Timeout: "WorkerTimeout"}.get(
                type(exc), "WorkerProtocolError")
            error: EngineWorkerError = EngineLoadError(kind, text, self.engine_id)
            self._load_failure = error
            return error
        cls = {_Died: WorkerCrashed, _Timeout: WorkerTimeout}.get(type(exc), WorkerProtocolError)
        return cls(cls.__name__, text)

    def _after_reply(self, child: _Child, reply: dict[str, Any], phase: _Phase) -> None:
        """Turn an error frame into its exception. A normal reply returns."""
        if reply.get("type") != "error":
            return
        kind = reply.get("kind")
        try:
            if kind == "unreadable":
                raise ImageReadError(
                    str(reply.get("message")), temporary=bool(reply.get("temporary")))
            if kind == "engine_error":
                failed = EngineAnalyseError(
                    str(reply.get("type_name")), str(reply.get("message")),
                    width=reply.get("width"), height=reply.get("height"),
                    thumbnail_jpeg=wire.bytes_from_b64(reply.get("thumbnail_b64")),
                    stage=str(reply.get("stage") or "engine"),
                )
                if failed.stage == "engine" and is_cuda_failure(failed.message):
                    self._kill(child)  # CUDA stays broken in that process: the next call starts a new one
                raise failed
            if kind == "load_failed":
                error: EngineWorkerError = EngineLoadError(
                    str(reply.get("type_name")), str(reply.get("message")), self.engine_id)
                self._kill(child)
                self._load_failure = error
                raise error
            if kind == "not_enough_vram":
                where = str(reply.get("phase"))
                failure = VramFailure(
                    str(reply.get("message")), reply.get("card_name"), reply.get("free_mib"),
                    reply.get("need_mib"))
                vram = build_vram_error(failure, where, self.engine_id)
                self._kill(child)  # the worker ends after an out-of-memory error
                if where == "load":
                    self._load_failure = vram
                raise vram
        except (ValueError, TypeError) as exc:
            self._kill(child)
            raise self._failure(child, _Protocol(f"a bad error frame: {exc}"), phase, kill=False)
        self._kill(child)
        raise self._failure(child, _Protocol(f"unknown error kind {kind!r}"), phase, kill=False)

    def _decode_analysis(self, child: _Child, reply: dict[str, Any]) -> FileAnalysis:
        try:
            people = [wire.person_from_wire(p) for p in reply["people"]]
            for person in people:
                validate_person(person)
            return FileAnalysis(
                int(reply["width"]), int(reply["height"]), people, float(reply["analyse_s"]),
                wire.bytes_from_b64(reply.get("thumbnail_b64")),
            )
        except (KeyError, ValueError, TypeError) as exc:
            self._kill(child)
            raise self._failure(
                child, _Protocol(f"a bad reply: {type(exc).__name__}: {exc}"),
                _Phase("analyse"), kill=False)

    # -- ending ----------------------------------------------------------------------------

    def _kill(self, child: _Child, *, by_user: bool = False) -> None:
        """Kill the process, wait for it, close the pipes, join the threads."""
        if by_user:
            child.stopped = True
        try:
            child.proc.kill()
        except OSError:
            pass
        try:
            child.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for t in child.threads:
            t.join(timeout=2)
        for stream in (child.proc.stdin, child.proc.stdout, child.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        with self._state:
            if self._child is child:
                self._child = None

    def _end(self, *, only_if_idle: bool = False) -> None:
        """End the process now. With nothing in flight, ask it to shut down first. With
        `only_if_idle`, do nothing unless no request is in flight and the idle time has passed
        (checked under the request lock)."""
        idle_s = self._idle_s  # read once: set_idle_unload may change it at any time
        free = self._lock.acquire(blocking=False)
        try:
            if only_if_idle and (
                not free or idle_s is None
                or time.monotonic() - self._last_used < idle_s
            ):
                return
            with self._state:
                self._stop_generation += 1  # a start in progress sees this and gives up
                child = self._child
            if child is None:
                return
            if free and child.proc.poll() is None:
                try:
                    rid = next(self._ids)
                    wire.write_frame(child.proc.stdin, {"type": "shutdown", "id": rid})
                    self._recv(child, time.monotonic() + _GRACE_S)
                    child.proc.wait(timeout=_GRACE_S)
                except (OSError, ValueError, _Timeout, _Died, _Protocol, WorkerStopped,
                        subprocess.TimeoutExpired):
                    pass
            self._kill(child, by_user=True)
        finally:
            if free:
                self._lock.release()

    def _start_idle_thread(self) -> None:
        """Start the idle timer the first time there is an idle time."""
        with self._state:
            if self._idle_s is None or self._idle_thread is not None or self._closed:
                return
            self._idle_thread = threading.Thread(target=self._idle_loop, name="worker-idle", daemon=True)
        self._idle_thread.start()

    def _idle_loop(self) -> None:
        while True:
            idle_s = self._idle_s  # set_idle_unload may change it at any time
            poll = 1.0 if idle_s is None else min(1.0, max(0.05, idle_s / 5))
            if self._closed_event.wait(poll):
                return
            if idle_s is not None and self._child is not None:
                self._end(only_if_idle=True)


class _RequestGuard:
    """Holds the request lock for one call, taking it in short slices, and stamps the time of
    the last request for the idle timer."""

    def __init__(self, owner: EngineWorker) -> None:
        self._owner = owner

    def __enter__(self) -> None:
        self._owner._acquire()

    def __exit__(self, *exc_info: object) -> None:
        self._owner._last_used = time.monotonic()
        self._owner._lock.release()
