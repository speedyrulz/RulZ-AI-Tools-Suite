"""A pose engine that is loaded at most once, on first need."""

from __future__ import annotations

import time

from posematch.contract import PoseEngine


class EngineSession:
    """Loads an engine at most once, on first need, and unloads it on close()."""

    def __init__(self, engine: PoseEngine, device: str) -> None:
        self.engine = engine
        self.device = device
        # Seconds the last load took; None before the first load finishes, and None again from
        # the start of every later load attempt, so a failed reload never leaves the old time.
        self.load_s: float | None = None
        self._attempted = False
        self._loaded = False
        self._failure: BaseException | None = None  # the first load error since the last close

    @property
    def is_loaded(self) -> bool:
        """True between a successful load and close()."""
        return self._loaded

    def ensure_loaded(self) -> None:
        """Load on the first call and time it. A load error propagates unchanged.

        After a failed load, every later call raises RuntimeError (marked with
        `engine_load_failure`, the first error as its __cause__): the session never hands out an
        engine that did not load. close() clears that, so a later call tries again.
        """
        if self._failure is not None:
            error = RuntimeError(
                f"engine {self.engine.engine_id} failed to load earlier in this session: "
                f"{type(self._failure).__name__}: {self._failure}"
            )
            setattr(error, "engine_load_failure", self.engine.engine_id)
            raise error from self._failure
        if self._loaded:
            return
        self._attempted = True
        self.load_s = None
        t0 = time.perf_counter()
        try:
            self.engine.load(self.device)
        except Exception as exc:
            # Marked, type unchanged, so the command line can report it in one line.
            setattr(exc, "engine_load_failure", self.engine.engine_id)
            self._failure = exc
            raise
        self._loaded = True
        self.load_s = time.perf_counter() - t0

    def close(self) -> None:
        """Call engine.unload() if a load was ever attempted, also a failed one. Safe twice."""
        if self._attempted:
            self._attempted = False
            self._loaded = False
            self._failure = None
            self.engine.unload()
