"""Analysing one image file with an engine: the shared steps, and the in-process runner.

`analyse_path` is used by the worker process and by `InProcessRunner`, so both give the same
results and the same errors. `InProcessRunner` has the same methods as
`posematch.engine.worker_client.EngineWorker`; it runs the engine inside the calling process
(debugging, and tests).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from posematch.contract import Box, Person, PoseEngine, validate_person
from posematch.engine.errors import (
    EngineAnalyseError,
    EngineWorkerError,
    build_vram_error,
    classify_vram_failure,
)
from posematch.engine.session import EngineSession
from posematch.imageio import load_image, pixel_count


@dataclass
class FileAnalysis:
    """What a runner returns for one image file."""

    width: int
    height: int
    people: list[Person]  # in the engine's order; callers sort by prominence
    analyse_s: float
    thumbnail_jpeg: bytes | None = field(default=None, repr=False)


def _read(path: str | Path, thumbnail: bool) -> tuple[np.ndarray, bytes | None]:
    """The decoded image and, when asked for, its thumbnail JPEG."""
    # Imported here, not at module level: posematch.library imports this module (index.py), and
    # importing the library package first would otherwise be a cycle.
    from posematch.library.thumbs import thumbnail_jpeg

    rgb = load_image(path)
    if not thumbnail:
        return rgb, None
    try:
        return rgb, thumbnail_jpeg(rgb)
    except Exception as exc:
        # An odd image, not a load problem: an engine error for this image, no thumbnail.
        height, width = rgb.shape[:2]
        raise EngineAnalyseError(
            type(exc).__name__, str(exc), width=width, height=height, thumbnail_jpeg=None,
            stage="thumbnail",
        ) from exc


def _version(path: str | Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return st.st_size, st.st_mtime_ns


# A larger image is not read ahead: two of them in memory at once can be too much for a small PC.
READ_AHEAD_MAX_PIXELS = 50_000_000
# An image nobody asked for (the run was stopped) is let go after this time.
READ_AHEAD_HOLD_S = 30.0


class ReadAhead:
    """The next image of a run, read on another thread while the engine works on this one.

    It holds at most one image, for at most READ_AHEAD_HOLD_S. What it read is used only when the
    file is still the same one (size and modified time from before the reading); any failure is
    dropped, and the image is then read again in the normal way, which gives the normal error.
    """

    def __init__(self) -> None:
        # what was asked for, its result (empty if it failed), "it was read", "nobody needs it"
        self._job: tuple[tuple[str, bool], list, threading.Event, threading.Event] | None = None

    def start(self, path: str | Path, thumbnail: bool) -> None:
        self.clear()
        out: list = []
        done, released = threading.Event(), threading.Event()

        def work() -> None:
            try:
                version = _version(path)
                if version is not None and pixel_count(path) <= READ_AHEAD_MAX_PIXELS:
                    rgb, thumb = _read(path, thumbnail)
                    if not rgb.flags.writeable:
                        rgb = rgb.copy()  # NLF needs its own copy: made here, the model need not wait
                    out.append((version, rgb, thumb))
                    del rgb, thumb
            except BaseException:  # noqa: BLE001 - read again, and reported, when its turn comes
                pass
            done.set()
            released.wait(READ_AHEAD_HOLD_S)
            out.clear()

        self._job = ((os.fspath(path), thumbnail), out, done, released)
        threading.Thread(target=work, name="read-ahead", daemon=True).start()

    def take(self, path: str | Path, thumbnail: bool) -> tuple[np.ndarray, bytes | None] | None:
        """The image if it is the one that was read ahead, else None. Holds nothing afterwards."""
        job, self._job = self._job, None
        if job is None:
            return None
        asked_for, out, done, released = job
        try:
            if asked_for != (os.fspath(path), thumbnail):
                return None
            done.wait()
            version, rgb, thumb = out.pop()
        except IndexError:  # it could not be read, is too large or was held too long
            return None
        finally:
            released.set()
        return (rgb, thumb) if version == _version(path) else None

    def clear(self) -> None:
        job, self._job = self._job, None
        if job is not None:
            job[3].set()


def analyse_path(
    engine: PoseEngine,
    ensure_loaded: Callable[[], None],
    path: str | Path,
    *,
    boxes: Sequence[Box] | None = None,
    thumbnail: bool = False,
    ahead: ReadAhead | None = None,
    next_path: str | Path | None = None,
) -> FileAnalysis:
    """Read the image, make its thumbnail, load the engine, analyse.

    With `ahead`, an image that was read ahead is taken from it, and `next_path` (the image the
    caller will ask for next) is read while the engine works, unless the engine says
    `read_ahead = False`. The answers are the same.

    1. imageio.load_image: an unreadable file raises ImageReadError, and the engine is not
       loaded for it.
    2. The thumbnail JPEG bytes when `thumbnail` is true.
    3. `ensure_loaded()`: its exceptions propagate unchanged.
    4. engine.analyse and validate_person on every person. An exception here is wrapped into
       EngineAnalyseError (the original is its __cause__) carrying the image size and thumbnail.
    """
    found = None if ahead is None else ahead.take(path, thumbnail)
    rgb, thumb = _read(path, thumbnail) if found is None else found
    height, width = rgb.shape[:2]
    del found
    ensure_loaded()
    # Not before the load: an image that ends the process would then count as a failed load, which
    # stops the whole run.
    if ahead is not None and next_path is not None and getattr(engine, "read_ahead", True):
        ahead.start(next_path, thumbnail)
    t0 = time.perf_counter()
    try:
        people = list(engine.analyse(rgb, boxes))
        for person in people:
            validate_person(person)
    except Exception as exc:
        raise EngineAnalyseError(
            type(exc).__name__, str(exc), width=width, height=height, thumbnail_jpeg=thumb
        ) from exc
    return FileAnalysis(width, height, people, time.perf_counter() - t0, thumb)


def _notify(on_event: Callable[[str], None] | None, name: str) -> None:
    """Call a caller's status callback. Its exceptions are ignored (one line on stderr): a
    callback from a window must never end the worker."""
    if on_event is None:
        return
    try:
        on_event(name)
    except Exception as exc:  # noqa: BLE001
        print(f"posematch: on_event({name!r}) raised {type(exc).__name__}: {exc}", file=sys.stderr)


class InProcessRunner:
    """The runner that runs the engine inside this process.

    Same methods and exceptions as EngineWorker. A load error keeps its own type (marked with
    `engine_load_failure`, as EngineSession does) except not-enough-VRAM, which becomes
    NotEnoughVramError. An engine error on an image becomes EngineAnalyseError.
    """

    def __init__(self, engine: PoseEngine, device: str) -> None:
        self._engine = engine
        self._session = EngineSession(engine, device)
        self._ahead = ReadAhead()
        self._closed = False
        self._load_failure: Exception | None = None
        self.engine_id: str = engine.engine_id
        self.has_joint_conf: bool = engine.has_joint_conf

    @property
    def load_s(self) -> float | None:
        return self._session.load_s

    def _check_open(self) -> None:
        if self._closed:
            raise EngineWorkerError("this runner is closed")

    @property
    def is_loaded(self) -> bool:
        """True when the engine is loaded (best effort; never loads anything)."""
        return not self._closed and self._session.is_loaded

    def ensure_loaded(self, *, on_event: Callable[[str], None] | None = None) -> None:
        """Load the engine if needed. `on_event` gets "loading" before a load this call makes and
        "loaded" after it succeeds, nothing when already loaded; its exceptions are ignored."""
        self._check_open()
        if self._load_failure is not None:
            raise self._load_failure  # sticky, as EngineWorker's is: the first failure again
        if self._session.is_loaded:
            return
        _notify(on_event, "loading")
        try:
            self._session.ensure_loaded()
            _notify(on_event, "loaded")
        except Exception as exc:
            failure = classify_vram_failure(exc)
            error = exc if failure is None else build_vram_error(failure, "load", self.engine_id)
            self._load_failure = error  # carries engine_load_failure (session or builder set it)
            if error is exc:
                raise
            raise error from exc

    def analyse_file(
        self, path: str | Path, *, boxes: Sequence[Box] | None = None, thumbnail: bool = False,
        on_event: Callable[[str], None] | None = None, next_path: str | Path | None = None,
    ) -> FileAnalysis:
        self._check_open()
        try:
            return analyse_path(
                self._engine, lambda: self.ensure_loaded(on_event=on_event), path,
                boxes=boxes, thumbnail=thumbnail, ahead=self._ahead, next_path=next_path,
            )
        except EngineAnalyseError as exc:
            # only the engine's own failure can be "not enough VRAM", never a thumbnail's
            failure = classify_vram_failure(exc.__cause__ or exc) if exc.stage == "engine" else None
            if failure is None:
                raise
            raise build_vram_error(failure, "analyse", self.engine_id) from exc.__cause__

    def unload(self) -> None:
        """Unload the engine now; the next call loads it again."""
        self._ahead.clear()
        self._session.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ahead.clear()
            self._session.close()

    def __enter__(self) -> "InProcessRunner":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
