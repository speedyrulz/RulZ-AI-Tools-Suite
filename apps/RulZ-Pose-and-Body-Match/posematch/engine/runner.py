"""Analysing one image file with an engine: the shared steps, and the in-process runner.

`analyse_path` is used by the worker process and by `InProcessRunner`, so both give the same
results and the same errors. `InProcessRunner` has the same methods as
`posematch.engine.worker_client.EngineWorker`; it runs the engine inside the calling process
(debugging, and tests).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from posematch.contract import Box, Person, PoseEngine, validate_person
from posematch.engine.errors import (
    EngineAnalyseError,
    EngineWorkerError,
    build_vram_error,
    classify_vram_failure,
)
from posematch.engine.session import EngineSession
from posematch.imageio import load_image


@dataclass
class FileAnalysis:
    """What a runner returns for one image file."""

    width: int
    height: int
    people: list[Person]  # in the engine's order; callers sort by prominence
    analyse_s: float
    thumbnail_jpeg: bytes | None = field(default=None, repr=False)


def analyse_path(
    engine: PoseEngine,
    ensure_loaded: Callable[[], None],
    path: str | Path,
    *,
    boxes: Sequence[Box] | None = None,
    thumbnail: bool = False,
) -> FileAnalysis:
    """Read the image, make its thumbnail, load the engine, analyse.

    1. imageio.load_image: an unreadable file raises ImageReadError, and the engine is not
       loaded for it.
    2. The thumbnail JPEG bytes when `thumbnail` is true.
    3. `ensure_loaded()`: its exceptions propagate unchanged.
    4. engine.analyse and validate_person on every person. An exception here is wrapped into
       EngineAnalyseError (the original is its __cause__) carrying the image size and thumbnail.
    """
    # Imported here, not at module level: posematch.library imports this module (index.py), and
    # importing the library package first would otherwise be a cycle.
    from posematch.library.thumbs import thumbnail_jpeg

    rgb = load_image(path)
    height, width = rgb.shape[:2]
    thumb = None
    if thumbnail:
        try:
            thumb = thumbnail_jpeg(rgb)
        except Exception as exc:
            # An odd image, not a load problem: an engine error for this image, no thumbnail.
            raise EngineAnalyseError(
                type(exc).__name__, str(exc), width=width, height=height, thumbnail_jpeg=None,
                stage="thumbnail",
            ) from exc
    ensure_loaded()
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
        on_event: Callable[[str], None] | None = None,
    ) -> FileAnalysis:
        self._check_open()
        try:
            return analyse_path(
                self._engine, lambda: self.ensure_loaded(on_event=on_event), path,
                boxes=boxes, thumbnail=thumbnail,
            )
        except EngineAnalyseError as exc:
            # only the engine's own failure can be "not enough VRAM", never a thumbnail's
            failure = classify_vram_failure(exc.__cause__ or exc) if exc.stage == "engine" else None
            if failure is None:
                raise
            raise build_vram_error(failure, "analyse", self.engine_id) from exc.__cause__

    def unload(self) -> None:
        """Unload the engine now; the next call loads it again."""
        self._session.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._session.close()

    def __enter__(self) -> "InProcessRunner":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
