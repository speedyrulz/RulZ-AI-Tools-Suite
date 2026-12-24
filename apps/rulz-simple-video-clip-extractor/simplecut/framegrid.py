"""Frame counts video models take: each trains and generates at one frame rate, and only at certain lengths
(4k+1 frames for Wan, 8k+1 for LTX, ...). No Qt here."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class FrameModel:
    key: str         # as stored
    label: str
    fps: str         # ffmpeg rate; "" when the user chooses it
    step: int        # valid counts are step * k + offset, from minimum up
    offset: int
    minimum: int


MODELS = (       # (in the order of the menu)
    FrameModel("wan22_14b", "Wan 2.2 14B", "16", 4, 1, 5),
    FrameModel("wan22_5b", "Wan 2.2 5B / PAN 2", "24", 4, 1, 5),
    FrameModel("ltx", "LTX", "24", 8, 1, 9),
    FrameModel("h3", "MiniMax H3", "24", 17, 5, 5),
    FrameModel("custom", "Custom", "", 1, 0, 1),
)


def model(key: str) -> FrameModel | None:
    return next((m for m in MODELS if m.key == key), None)


def valid(m: FrameModel, n: int) -> bool:
    return n >= m.minimum and (n - m.offset) % m.step == 0


def snap_down(m: FrameModel, n: int) -> int | None:
    """The largest valid count up to n; None below the model's minimum."""
    return n - (n - m.offset) % m.step if n >= m.minimum else None


def snap(m: FrameModel, n: int) -> int:
    """The valid count nearest to n (the higher one when two are as near)."""
    low = snap_down(m, n)
    if low is None:
        return m.minimum
    return low if n - low < low + m.step - n else low + m.step


def seconds(n: int, fps: str) -> float:
    """How long n frames last at an ffmpeg rate ("16", "24000/1001")."""
    return float(n / Fraction(fps))


def frames_that_fit(m: FrameModel, fps: str, duration: float) -> int | None:
    """The largest valid count that `duration` seconds of video hold; None when even the minimum doesn't
    fit. A millisecond of slack: containers round their times to that."""
    return snap_down(m, math.floor(Fraction(max(duration, 0.0) + 0.001) * Fraction(fps)))


def same_rate(info_rate_fps: float, fps: str, duration: float) -> bool:
    """Whether a clip this long has the same frames at both rates: they drift apart by less than a quarter
    frame. So a short clip of a 23.976 fps video counts as 24 fps."""
    return abs(info_rate_fps - float(Fraction(fps))) * duration < 0.25


def rate_text(fps: str) -> str:
    """An ffmpeg rate as people write it: "24000/1001" is 23.976."""
    return f"{float(Fraction(fps)):.3f}".rstrip("0").rstrip(".")
