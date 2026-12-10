"""What went wrong, as the panels show it: a kind, a title and plain sentences.

`HostError.from_exception` is the one place that maps the engine, library and image
exceptions to something a person can read.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from posematch.engine.errors import (
    EngineAnalyseError,
    EngineLoadError,
    EngineWorkerError,
    NotEnoughVramError,
    WorkerStopped,
)
from posematch.imageio import ImageReadError
from posematch.library.lock import LockHeldError
from posematch.library.store import LibraryError

_APP_FOLDER = Path(__file__).resolve().parents[2]  # the folder that holds the posematch package

KINDS = (
    "not_enough_vram", "load_failed", "engine_error", "unreadable", "lock_held",
    "library_error", "stopped", "other",
)


def _setup_step() -> str:
    """The name of the model setup step, for the person who has to run it."""
    if getattr(sys, "frozen", False):
        return "run Setup models.cmd in the app folder"
    if (_APP_FOLDER / "Setup models.bat").is_file():  # a source install from the launcher
        return "run Setup models.bat in the app folder"
    return "run python -m posematch.modelfiles"


@dataclass(frozen=True)
class HostError:
    kind: str
    title: str
    message: str
    detail: str = ""  # the technical text, for a "show details" line or the log
    # not_enough_vram only
    card_name: str | None = None
    free_mib: int | None = None
    need_mib: int | None = None
    cards: tuple[tuple[str, int], ...] | None = field(default=None)  # (name, free MiB) of every card

    @classmethod
    def from_exception(cls, exc: BaseException) -> "HostError":
        detail = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, NotEnoughVramError):
            return cls(
                "not_enough_vram", "Not enough video memory", _vram_message(exc), detail,
                exc.card_name, exc.free_mib, exc.need_mib,
                None if exc.cards is None else tuple((str(n), int(f)) for n, f in exc.cards),
            )
        if isinstance(exc, WorkerStopped):
            return cls("stopped", "Stopped", "The engine was unloaded or changed before it finished.", detail)
        if isinstance(exc, EngineLoadError):
            return cls(
                "load_failed", "The engine could not be loaded",
                "The pose engine did not start, so nothing can be analysed. Check that its model "
                f"files are installed ({_setup_step()} if they are not), then restart the app "
                f"or choose the engine again. ({exc.message})", detail,
            )
        if isinstance(exc, EngineAnalyseError):
            return cls(
                "engine_error", "The engine failed on this image",
                f"The pose engine stopped while it analysed an image. ({exc.message})", detail,
            )
        if isinstance(exc, ImageReadError):
            return cls("unreadable", "This image cannot be read", str(exc), detail)
        if isinstance(exc, LockHeldError):
            return cls(
                "lock_held", "The library is busy",
                "Another run (for example the command line) is using the library data folder. "
                "Wait for it to finish, then try again.", detail,
            )
        if isinstance(exc, LibraryError):
            return cls("library_error", "There is a problem with the library", str(exc), detail)
        if isinstance(exc, EngineWorkerError):
            return cls("engine_error", "The engine reported an error", str(exc), detail)
        return cls("other", "Something went wrong", f"{type(exc).__name__}: {exc}", detail)


def _vram_message(exc: NotEnoughVramError) -> str:
    where = f"The card {exc.card_name}" if exc.card_name else "The graphics card"
    if exc.free_mib is not None and exc.need_mib is not None:
        body = f"{where} has {exc.free_mib} MiB free and the engine needs about {exc.need_mib} MiB."
    elif exc.free_mib is not None:
        body = f"{where} has only {exc.free_mib} MiB free."
    else:
        body = f"{where} ran out of memory."
    others = ""
    if exc.cards:
        others = " Free memory per card: " + ", ".join(f"{n} {f} MiB" for n, f in exc.cards) + "."
    return (
        f"{body}{others} Close other programs that use the card, or choose another card in "
        "Settings. The app does not switch cards by itself."
    )
