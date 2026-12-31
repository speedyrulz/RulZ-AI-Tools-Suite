"""Staying true to the clip: a finished picture, made small again, has to look like the clip it was made from.

The model redraws. On calm things that adds detail, but where something moves fast it can draw another face or a smear, and
no setting of it prevents that. So its picture is only taken as far as the clip agrees:

- the coarse picture comes from the clip everywhere (that also takes the model's pulsing out),
- the fine detail comes from the model, and where the two do not show the same, from the clip as well,
- the clip's own grain is no picture: it is neither compared nor given back.

Only the frames next to each other in time are looked at, so a film of any length needs little memory."""
from collections import deque

import cv2
import numpy as np

FINEST = 2           # the clip is asked about nothing finer than this many pixels of the finished picture: detail there is the model's to add
CELL = 4             # the places are kept on a grid of this many pixels of the coarse picture
GRAIN, AROUND = 1.2, 6.0  # blur before the two are compared, and the size of what is compared, in pixels of a picture with 480 lines
AGREES, BROKEN = 0.12, 0.35  # how far apart they may be: up to the first the model is kept, from the second on the clip
GRAINY, CALM = 2.5, 5  # blur (480 lines) that leaves only what is as small as grain, and the calmest part of a picture in %: what differs there is grain
REACH, FADE = 1, 3   # frames: a broken place counts for its neighbours too, and comes and goes over this many
WEIGHTS = np.exp(-0.5 * np.arange(-FADE, FADE + 1) ** 2).astype(np.float32)
WEIGHTS /= WEIGHTS.sum()


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def coarse_size(clip_w, clip_h, width, height):
    """The size at which the clip and the finished picture are compared: the clip's own, or half the finished picture's when
    the clip is larger than that. Otherwise a clip of the same size would leave the model nothing to add."""
    return max(min(clip_w, width // FINEST), 8), max(min(clip_h, height // FINEST), 8)


def difference(made, clip):
    """How far two pictures of one size are apart, for every pixel: 0 is the same, 1 has nothing in common. Both are blurred
    alike first, so sharper or cleaner is no difference, and neither is a little more contrast."""
    scale = min(clip.shape[:2]) / 480
    grain, size = max(GRAIN * scale, 0.6), max(AROUND * scale, 2.0)  # in a very small picture still more than single pixels
    a, b = (_blur(cv2.cvtColor(picture, cv2.COLOR_BGR2LAB).astype(np.float32), grain) for picture in (made, clip))
    mean_a, mean_b = _blur(a, size), _blur(b, size)
    spread_a, spread_b = _blur(a * a, size) - mean_a ** 2, _blur(b * b, size) - mean_b ** 2
    shared = _blur(a * b, size) - mean_a * mean_b
    noise = np.float32([30, 12, 12])  # light and the two colours: so little is not a shape yet
    shape = 1 - (2 * shared + noise) / (spread_a + spread_b + noise)
    level = (mean_a - mean_b) ** 2 / np.float32([400, 150, 150])
    return (shape * np.float32([1, 0.5, 0.5]) + level).max(axis=2)


def broken_places(made, clip):
    """0 to 1 on a small grid: where the finished picture does not show what the clip shows, with a margin around it."""
    share = 480 / min(clip.shape[:2])
    if share < 1:  # more lines show nothing more here and only take time
        size = round(clip.shape[1] * share), round(clip.shape[0] * share)
        made, clip = _fit(made, size), _fit(clip, size)
    height, width = clip.shape[:2]
    apart = cv2.resize(difference(made, clip), (max(width // CELL, 1), max(height // CELL, 1)), interpolation=cv2.INTER_AREA)
    share = np.clip((apart - AGREES) / (BROKEN - AGREES), 0, 1)
    share = share * share * (3 - 2 * share)
    margin = max(int(round(min(width, height) / 480 * 10 / CELL)), 1)
    grown = cv2.dilate(share, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    return _blur(grown, margin * 0.8).clip(0, 1)


def _fit(picture, size):
    if (picture.shape[1], picture.shape[0]) == size:
        return picture
    smaller = size[0] < picture.shape[1] or size[1] < picture.shape[0]
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LANCZOS4)


def _strength(fine):
    """How strong fine differences are around every place, on a grid of at most 480 lines."""
    energy, share = (fine * fine).sum(axis=2), 480 / min(fine.shape[:2])
    if share < 1:
        energy = cv2.resize(energy, (round(fine.shape[1] * share), round(fine.shape[0] * share)), interpolation=cv2.INTER_AREA)
    return _blur(energy, max(AROUND / max(share, 1), 0.6))


class Frame:
    """One finished picture with the picture of the clip it belongs to. made: uint8 or float32."""

    def __init__(self, made, clip):
        self.made, self.clip = made, clip
        self.coarse = coarse_size(clip.shape[1], clip.shape[0], made.shape[1], made.shape[0])
        small = _fit(clip, self.coarse).astype(np.float32)
        if clip.shape[1] <= made.shape[1]:  # made small on the clip's own way, in the same two steps, or it would stay the sharper one
            made = cv2.resize(made, (clip.shape[1], clip.shape[0]), interpolation=cv2.INTER_AREA)
        there = _fit(made, self.coarse).astype(np.float32)
        self.missing = self._without_grain(small - there, small)
        self.broken = broken_places(*(part.round().clip(0, 255).astype(np.uint8) for part in (there, there + self.missing)))

    def _without_grain(self, missing, small):
        """What differs no more than in the calmest places is the clip's grain. When only boxes were redrawn, the calmest places
        do not differ at all, and the boxes get the grain back that the picture around them has."""
        sigma = max(GRAINY * min(self.coarse) / 480, 0.6)
        fine = missing - _blur(missing, sigma)
        here, clips = _strength(fine), _strength(small - _blur(small, sigma))
        lit = cv2.resize(small.max(axis=2), here.shape[::-1], interpolation=cv2.INTER_AREA) > 20  # black bars have no grain to measure
        grain = min(np.percentile(part[lit], CALM) for part in (here, clips)) if lit.any() else 0.0
        if grain <= 0:
            return missing
        share = np.clip(2.5 * grain / np.maximum(here, 1e-3), 0, 1)
        return missing - fine * cv2.resize(share, self.coarse, interpolation=cv2.INTER_LINEAR)[..., None]

    def mended(self, broken):
        """-> (the picture, where it is the clip's: the small grid that was given)"""
        size = (self.made.shape[1], self.made.shape[0])
        kept = cv2.resize(broken, size, interpolation=cv2.INTER_LINEAR)[..., None]
        out = self.made + cv2.resize(self.missing, size, interpolation=cv2.INTER_CUBIC)
        out += (_fit(self.clip, size).astype(np.float32) - out) * kept
        return out.round().clip(0, 255).astype(np.uint8), broken


def picture(made, clip):
    """-> (the picture, where it is the clip's, 0 to 1 on a small grid)"""
    frame = Frame(made, clip)
    return frame.mended(frame.broken)


def film(pairs):
    """pairs: (finished picture, picture of the clip) of every frame of one shot. Yields what `picture` gives, one for one."""
    ahead = REACH + FADE
    waiting, broken, first = deque(), deque(), 0  # broken: from frame `first` on, those that are still needed

    def spread(index, last):
        """The worst of the frames next to it."""
        index = min(max(index, 0), last)
        return np.maximum.reduce([broken[near - first] for near in range(max(index - REACH, 0), min(index + REACH, last) + 1)])

    def ready(index, last):
        nonlocal first
        share = sum(weight * spread(index + step, last) for step, weight in zip(range(-FADE, FADE + 1), WEIGHTS))
        out = waiting.popleft().mended(share.clip(0, 1))
        while first < index + 1 - ahead:
            broken.popleft()
            first += 1
        return out

    count = 0
    for made, clip in pairs:
        frame = Frame(made, clip)
        waiting.append(frame)
        broken.append(frame.broken)
        count += 1
        if count > ahead:
            yield ready(count - 1 - ahead, count - 1)
    for index in range(max(count - ahead, 0), count):
        yield ready(index, count - 1)
