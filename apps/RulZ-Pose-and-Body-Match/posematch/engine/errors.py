"""The exceptions of the engine runners (the worker process and the in-process runner), and the
one function that decides whether an error means "not enough VRAM".

Both runners raise these, so a caller handles one set of exceptions whichever runner it has.
Unreadable images raise the existing `posematch.imageio.ImageReadError`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from posematch import gpu


class EngineWorkerError(Exception):
    """Base class of every error a runner raises on its own."""


class EngineLoadError(EngineWorkerError):
    """The engine could not be loaded: the load raised, the worker crashed or timed out while
    loading, or the worker would not start. `engine_load_failure` is the engine id, like the
    mark EngineSession puts on a load error."""

    def __init__(self, type_name: str, message: str, engine_id: str | None = None) -> None:
        super().__init__(f"{type_name}: {message}")
        self.type_name = type_name
        self.message = message
        self.engine_load_failure = engine_id


class NotEnoughVramError(EngineWorkerError):
    """The card ran out of memory, before the load (`phase == "load"`) or during an image.

    card_name, free_mib, need_mib are None where unknown. `cards` is a list of (name, free MiB)
    for every card, or None when the cards could not be listed, so a window can offer the other
    card. `engine_load_failure` is set when the phase is "load".
    """

    def __init__(
        self,
        message: str,
        *,
        phase: str,
        card_name: str | None = None,
        free_mib: int | None = None,
        need_mib: int | None = None,
        cards: list[tuple[str, int]] | None = None,
        engine_id: str | None = None,
    ) -> None:
        super().__init__(f"not enough VRAM ({phase}): {message}")
        self.message = message
        self.phase = phase
        self.card_name = card_name
        self.free_mib = free_mib
        self.need_mib = need_mib
        self.cards = cards
        self.engine_load_failure = engine_id if phase == "load" else None


class EngineAnalyseError(EngineWorkerError):
    """The engine failed on one image (or the worker died or timed out during it). The image
    was read, so `width`, `height` and `thumbnail_jpeg` are there when they were known."""

    def __init__(
        self,
        type_name: str,
        message: str,
        *,
        width: int | None = None,
        height: int | None = None,
        thumbnail_jpeg: bytes | None = None,
        stage: str = "engine",
    ) -> None:
        super().__init__(f"{type_name}: {message}")
        self.type_name = type_name
        self.message = message
        # "engine" (engine.analyse or validate_person) or "thumbnail". Only an "engine" failure
        # may be classified as not enough VRAM: the card is not what broke a thumbnail.
        self.stage = stage
        self.width = width
        self.height = height
        self.thumbnail_jpeg = thumbnail_jpeg


class WorkerCrashed(EngineAnalyseError):
    """The worker process ended during an image. The message has the exit code and the last
    lines the process wrote to its error output."""


class WorkerTimeout(EngineAnalyseError):
    """The worker did not answer an image in time and was killed."""


class WorkerProtocolError(WorkerCrashed):
    """The worker sent a frame that breaks the protocol and was killed."""


class WorkerStopped(EngineWorkerError):
    """unload() or close() ended the worker while this call was in flight."""


# --------------------------------------------------------------------------------------------
# Not enough VRAM
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VramFailure:
    message: str
    card_name: str | None = None
    free_mib: int | None = None
    need_mib: int | None = None


def _torch_oom_types() -> tuple[type, ...]:
    """torch's out-of-memory exception classes, looked up without importing torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return ()
    found = []
    for owner in (getattr(torch, "cuda", None), torch):
        cls = getattr(owner, "OutOfMemoryError", None)
        if isinstance(cls, type):
            found.append(cls)
    return tuple(found)


def classify_vram_failure(exc: BaseException) -> VramFailure | None:
    """Is `exc` (or something it was raised from) a "not enough VRAM" error?

    Yes for gpu.NotEnoughVram (the free-memory check before a load), for torch's
    OutOfMemoryError (looked up through sys.modules, torch is never imported here), and for any
    exception whose message contains "out of memory": inside a TorchScript model the error can
    arrive as a plain RuntimeError or torch.jit.Error. Shared by both runners.
    """
    seen: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in seen and len(seen) < 8:
        seen.append(cur)
        if isinstance(cur, gpu.NotEnoughVram):
            return VramFailure(str(cur), cur.card_name, cur.free_mib, cur.need_mib)
        oom = _torch_oom_types()
        if (oom and isinstance(cur, oom)) or "out of memory" in str(cur).lower():
            return VramFailure(str(cur))
        cur = cur.__cause__ or cur.__context__
    return None


_CUDA_FAILURES = ("cuda error", "cudnn error", "cublas", "cufft error", "device-side assert")


def is_cuda_failure(message: str) -> bool:
    """Does this engine error mean that CUDA failed in the process (a driver reset, a failed kernel)?
    Every later call in that process then fails too. Matched on the text: TorchScript gives a plain
    RuntimeError or torch.jit.Error. "Out of memory" is decided before, by classify_vram_failure."""
    text = message.lower()
    return any(part in text for part in _CUDA_FAILURES)


def build_vram_error(
    failure: VramFailure, phase: str, engine_id: str | None = None
) -> NotEnoughVramError:
    """The NotEnoughVramError for a classified failure, with every card's free MiB when the
    cards can be listed (nvidia-smi only; this loads nothing onto a card)."""
    cards: list[tuple[str, int]] | None
    try:
        cards = [(c.name, c.free_mib) for c in gpu.list_cards()]
    except Exception:  # noqa: BLE001 - listing is a courtesy; never hide the real error
        cards = None
    return NotEnoughVramError(
        failure.message, phase=phase, card_name=failure.card_name, free_mib=failure.free_mib,
        need_mib=failure.need_mib, cards=cards, engine_id=engine_id,
    )


def type_name_of(exc: BaseException) -> str:
    return type(exc).__name__
