"""When the pictures of a video are shown. What a file says about its frame rate is often wrong (film on a DVD, a recording
made by a browser, a GIF) or only the average (a phone in the dark, a recorded screen), so it is worked out from the times of
the pictures themselves."""
from fractions import Fraction

import numpy as np

USUAL = [Fraction(rate) for rate in (10, 12, 15, 20, 24, 25, 30, 48, 50, 60, 100, 120, 240)] + [Fraction(25, 2)] + \
        [Fraction(rate * 1000, 1001) for rate in (24, 30, 48, 60, 120, 240)]


def rate(fps):
    """A frame rate as ffmpeg takes it, without rounding 23.976."""
    whole = round(fps * 1.001)
    if whole and abs(fps - whole / 1.001) < 0.0005:
        return f"{whole * 1000}/1001"
    return str(Fraction(fps).limit_denominator(1001))


def _straight(times, fps):
    """How far the pictures stray from a steady clock of this rate, in pictures, and when that clock starts."""
    off = times - np.arange(len(times)) / fps
    return float(off.max() - off.min()) * fps, float(off.max() + off.min()) / 2


def _near(fps, stated, within):
    """The usual rates that fit: the one the file names first, then the nearest."""
    fits = [float(usual) for usual in USUAL if abs(float(usual) / fps - 1) < within]
    return sorted(fits, key=lambda usual: (abs(usual - stated) > 0.0055, abs(usual - fps)))  # ffmpeg prints two digits


def clock(times, stated=0.0):
    """times: seconds, one for every picture. -> (frames per second, time of the first picture, steady).
    Steady: every picture is less than half a frame and a tenth of a second away from a steady clock, so each one counts
    once. A video that is not steady is read as if it were: at its usual rate, each picture held or left out so that it stays
    with its sound. A slow one, such as a slide show, is read ten times a second."""
    times = np.maximum.accumulate(np.asarray(times, float))
    count, first = len(times), float(times[0])
    if count < 2 or times[-1] <= first:
        return stated or 24.0, first, True
    slope = float(np.polyfit(np.arange(count), times - first, 1)[0])
    if slope > 0:
        fitted = 1 / slope
        best = _straight(times, fitted)[0]
        for fps in [*_near(fitted, stated, 0.01 if count > 30 else 0.05), fitted]:
            strays, start = _straight(times, fps)
            if strays < 0.9 and strays / fps < 0.2 and strays < best + 0.15:  # a slide show's half a picture is long
                return fps, first if abs(start - first) * fps < 0.1 else start, True
    # The rate it keeps up for a second where it is at its fastest. Not the shortest gap: a stutter is followed by a rush.
    ends = np.minimum(np.searchsorted(times, times[:-1] + 1.0), count - 1)
    spans = times[ends] - times[:-1]
    some = spans > min(0.5, (times[-1] - first) / 2)
    fast = float(np.percentile((ends - np.arange(count - 1))[some] / spans[some], 90))
    fits = _near(fast, stated, 0.04)
    return fits[0] if fits else min(max(fast, 10.0), 60.0), first, False


def held(times, fps, last=0.0):
    """The picture that is shown at every frame of a steady clock, by its number, as ffmpeg's fps filter picks it. Only the
    last one differs: the filter can leave it out, here it always has a frame. last: how long it stays."""
    times = np.maximum.accumulate(np.asarray(times, float))
    exact = float(Fraction(rate(fps)))
    places = np.floor((times - times[0]) * exact + 0.5 + 1e-6).astype(int)
    total = int(places[-1]) + max(int(round(min(last, 60.0) * exact)), 1)
    return np.searchsorted(places, np.arange(total), side="right") - 1
