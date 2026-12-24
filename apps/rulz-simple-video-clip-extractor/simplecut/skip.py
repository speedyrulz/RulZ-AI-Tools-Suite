"""Fill with clips: the stretches it can leave out (black with the fades next to it, and silence), found in what
the scene-cut read and the sound read of a video kept. No widgets here.

black_stretches()    from the brightness of every frame (scenes.SceneScores)
silent_stretches()   from the sound's envelope (waveform.Envelope)
Stretches            one kind of them for one video, in seconds and as places on the clip box's frame grid
minus()              ranges without them: the pieces that are left of each

Times are in seconds on the video frames' clock. A stretch is (start, end), end exclusive: a black one runs from its
first frame to the first frame after it.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from functools import cached_property
from typing import Callable

import numpy as np

from .scenes import SceneScores
from .waveform import RATE, Envelope

BLACK, SILENCE = "black", "silence"   # (also the words for them in "12.4 s of black")

# Black. `bright` is what all but 0.1 % of the picture stays under, 0-100, from thumbnails in which grain and noise
# have averaged out. Black comes out as 0, with heavy noise as up to 5, and as 6.3 to 7 when a file stored it as 16
# without saying so (16 / 255). The brightest spots of a night scene are well above 10.
BLACK_LIMIT = 7.5
BLACK_FRAMES = 2            # a run shorter than this (one black frame) is left alone inside a scene. With a fade beside
                            # it, or at an end of the video, it counts: many fades have just one frame of real black

# Fades: see _fade().
FADE_MOST = 3.0             # seconds next to each end of a black run
FADE_LOOK = 0.1, 0.25       # seconds looked ahead of a frame, at least (and 4 frames) and at most ...
FADE_LOOK_FRAMES = 4
FADE_RISE = 0.03            # ... in which a fade still gets brighter by this share of its level ...
FADE_PACE = 0.25            # ... and by this share of its pace so far: what the scene does by itself is slower
FADE_START = 0.15           # seconds after the first frame that isn't black (and at least 3 frames) ...
FADE_JUMP = 3.0             # ... whose rise a fade's first step isn't more than this many times; a hard cut's is
FADE_DONE = 0.005           # within this share of the level it settles at, a fade is over
FADE_NOISE = 0.05           # changes of the mean brightness (0-100) that mean nothing

# Silence
SILENT_RMS = 10 ** (-50 / 20)    # -50 dBFS
SILENT_PEAK = 10 ** (-38 / 20)   # steady noise peaks up to 12 dB above its RMS (4 sigma); a click goes further
SILENT_LEAST = 1.0          # seconds; a shorter pause belongs to the sound around it
SOUND_EDGE = 0.05           # seconds of a silence that stay with the sound next to it

FRAME_EPS = 2e-5            # seconds: rounding of the frame times (MPEG-TS counts in 1/90000 s)


# ------------------------------------------------------------------ black
def black_stretches(s: SceneScores, end: float | None = None) -> list[tuple[float, float]]:
    """The black runs with the fades next to them, in order and apart from each other. `end`: when the video ends,
    which is how long its last frame is shown. Nothing when the brightness isn't known."""
    n = len(s)
    if not n or not s.has_brightness:
        return []
    step = float(np.median(np.diff(s.times))) if n > 1 else 0.0
    out: list[tuple[float, float]] = []
    # (joined recordings can step back in time: what comes after is looked at by itself)
    parts = [0, *(np.nonzero(np.diff(s.times) < 0)[0] + 1).tolist(), n]
    for lo, hi in zip(parts, parts[1:]):
        t, mean = s.times[lo:hi], s.mean[lo:hi]
        after = float(t[-1]) + max(step, 0.0)
        if hi == n and end is not None:
            after = max(after, end)
        runs = _runs(s.bright[lo:hi] <= BLACK_LIMIT).tolist()
        long = [(a, b) for a, b in runs if b - a >= BLACK_FRAMES]
        starts, ends = [a for a, _b in long], [b for _a, b in long]
        for a, b in runs:
            base = float(mean[a:b].min())   # (what black is in this file)
            # (a lone black frame doesn't end the fade of a longer run: noise can put one in the middle of it)
            before = ends[i - 1] if (i := bisect_right(ends, a)) else 0
            behind = starts[i] if (i := bisect_right(starts, a)) < len(starts) else hi - lo
            # the frames from the run outwards, the run's own last one first, as far as the next run
            j = max(int(np.searchsorted(t, t[a] - FADE_MOST - 1.0)), before)
            first = a - _fade(t[a] - t[j:a + 1][::-1], mean[j:a + 1][::-1] - base)
            j = min(int(np.searchsorted(t, t[b - 1] + FADE_MOST + 1.0)), behind)
            last = b + _fade(t[b - 1:j] - t[b - 1], mean[b - 1:j] - base)
            if b - a < BLACK_FRAMES and (first, last) == (a, b) and lo + a > 0 and lo + b < n:
                continue
            out.append((float(t[first]), float(t[last]) if last < hi - lo else after))
    return union(out)


def _runs(on: np.ndarray) -> np.ndarray:
    """(first, end) of every run of True, one per row."""
    return np.flatnonzero(np.diff(np.concatenate(([False], on, [False])))).reshape(-1, 2)


def _fade(t: np.ndarray, v: np.ndarray) -> int:
    """How many frames next to a black run are part of a fade. v[0] is the brightness of the run's outermost frame
    above its darkest one, v[1:] that of the frames outwards from there; t is how far (seconds) each is from it.

    A fade starts small: a hard cut is at its full brightness at once, and what the scene does after that is its own
    business. It goes on as long as the picture keeps getting brighter (its brightest so far: a small dip doesn't end
    it) at a pace that shows and that suits the fade so far, and is over on the first frame that has reached the level
    it settles at."""
    n = len(v)
    if n < 3:
        return 0
    soon = max(int(np.searchsorted(t, t[1] + FADE_START + FRAME_EPS)), 5)
    if (float(v[2:soon].max()) - float(v[1])) * FADE_JUMP < float(v[1]) - float(v[0]):
        return 0
    top = np.maximum.accumulate(v)
    look = np.clip(t, *FADE_LOOK)
    ahead = np.searchsorted(t, t + look + FRAME_EPS)
    ahead = np.minimum(np.maximum(ahead, np.arange(n) + FADE_LOOK_FRAMES + 1), n)
    pace = (top - top[0]) * np.minimum(look / np.maximum(t, FRAME_EPS), 1.0)   # (a dark scene fades within black too)
    rising = top[ahead - 1] - top > np.maximum(np.maximum(FADE_RISE * top, FADE_PACE * pace), FADE_NOISE)
    i = 1 + int(np.argmin(rising[1:]))   # (the last frame never rises, so there is one that doesn't)
    level = float(np.median(v[i:ahead[i]]))
    i += int(np.argmax(v[i:ahead[i]] >= level * (1 - FADE_DONE)))
    return min(i, int(np.searchsorted(t, FADE_MOST + FRAME_EPS))) - 1


# ------------------------------------------------------------------ silence
def silent_stretches(env: Envelope, start: float, end: float, lag: float = 0.0) -> list[tuple[float, float]]:
    """Where nothing is heard for SILENT_LEAST seconds or more between start and end. Time that the sound track
    doesn't cover is silent. `lag`: how much later than its sound the picture's clock is (export.made_up_lag)."""
    loud = _runs((env.rms >= SILENT_RMS) | (env.peak >= SILENT_PEAK))
    sound = (env.first + loud) / RATE + lag
    # (all in all from before the start to after the end, so the ends need no care)
    a = np.concatenate(([-math.inf], sound[:, 1]))
    b = np.concatenate((sound[:, 0], [math.inf]))
    # (a bucket that is partly silent has the sound's level: up to one is missing)
    long = np.minimum(b, end) - np.maximum(a, start) >= SILENT_LEAST - 1 / RATE - 1e-6
    a, b = np.maximum(a[long] + SOUND_EDGE, start), np.minimum(b[long] - SOUND_EDGE, end)
    return [(x, y) for x, y in zip(a.tolist(), b.tolist()) if y > x]


# ------------------------------------------------------------------ taking them out
def union(stretches: list[tuple]) -> list[tuple]:
    """The same stretches in order, with those that touch or overlap made one."""
    out: list[tuple] = []
    for a, b in sorted(stretches):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def minus(ranges: list[tuple[int, int]], gone: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """For each [first, end) range the pieces that are left of it without `gone` (as union() gives it)."""
    ends = [b for _a, b in gone]
    out = []
    for at, end in ranges:
        pieces = []
        i = bisect_right(ends, at)
        while i < len(gone) and gone[i][0] < end:
            if gone[i][0] > at:
                pieces.append((at, gone[i][0]))
            at = gone[i][1]
            i += 1
        if at < end:
            pieces.append((at, end))
        out.append(pieces)
    return out


class Stretches:
    """The stretches of one kind in one video; found when they are first asked for, and only once."""

    def __init__(self, find: Callable[[], list[tuple[float, float]]], start: float, fps: float,
                 slack: float = 0.0, over: float = 0.0):
        """Place k of the clip box's grid is start + k / fps. A clip can start `slack` places before the end of a
        stretch, and end `over` seconds after the start of one: what a container's rounding of the frame times needs,
        so that a clip can use the frames right up to a stretch and none in it."""
        self._find, self._start, self._fps, self._slack, self._over = find, start, fps, slack, over

    @cached_property
    def seconds(self) -> list[tuple[float, float]]:
        return self._find()

    @cached_property
    def places(self) -> list[tuple[int, int]]:
        """[first, end) places no clip may cover. With a variable frame rate the ends are anywhere between two
        places: then the place around them goes too."""
        out = []
        for a, b in self.seconds:
            first = math.floor((a - self._start + self._over + FRAME_EPS) * self._fps)
            out.append((first, max(math.ceil((b - self._start) * self._fps - self._slack), first + 1)))
        return union(out)

    def within(self, ranges: list[tuple[int, int]]) -> float:
        """How many seconds of these ranges of places they take up."""
        if not self.seconds or not ranges:
            return 0.0
        edges = (np.array(self.seconds) - self._start) * self._fps
        gone = np.cumsum(edges[:, 1] - edges[:, 0])
        up_to = np.interp(np.array(ranges, dtype=np.float64), edges.ravel(),
                          np.column_stack((np.concatenate(([0.0], gone[:-1])), gone)).ravel())
        return float((up_to[:, 1] - up_to[:, 0]).sum()) / self._fps


def left_out_text(seconds: dict[str, float]) -> str:
    """", leaving out 12.4 s of black and 8.0 s of silence": the end of the sentence about the clips, "" when
    nothing is left out. `seconds` is by kind."""
    parts = [f"{max(s, 0.1):.1f} s of {kind}" for kind, s in seconds.items() if s > 1e-3]
    return f", leaving out {' and '.join(parts)}" if parts else ""
