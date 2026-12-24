"""Checks on the pictures of the list, with no window: which are too small to train on, and which look alike.

"Too small" is RulZ Trainer's own rule. "Look alike" is the Image Crawler's method (crawler_app/neardup.py), so
both apps nearly always agree: a 64-bit difference hash plus the picture's shape. Most resized and re-compressed
copies are found, and often lightly edited ones; turned and clearly cropped ones are not. Different pictures with the
same layout (a series of frames, portraits with one pose) can look alike to it too: the user must decide.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

UPSCALE_AREA = 1.25  # as in the Trainer's datacheck.py: a picture enlarged more than this in area is too small
TARGETS = (512, 768, 1024, 1280, 1536, 2048)  # training sizes to choose from: the side of a square of that area


def too_small(width: int, height: int, target: int = 1024) -> bool:
    """True when training at `target` enlarges the picture more than UPSCALE_AREA times in area. Exactly that much
    is still fine, and a picture without a size is not listed: both as the Trainer does it."""
    return width * height > 0 and target * target / (width * height) > UPSCALE_AREA


# ---- look-alikes ---------------------------------------------------------------------------------------------

MAX_DISTANCE = 4  # bits apart: the Crawler's "strict"
ASPECT_TOLERANCE = 0.02  # aspect ratios differing by more than 2% are different pictures
MIN_BITS, MAX_BITS = 8, 56  # outside this the hash is near-flat: it says little, so such a picture has no print
CLEAR_GRAY = 128  # what shows through transparent areas

_PRECISION = 22  # fraction bits of the resize weights, as in Pillow


@dataclass(frozen=True, slots=True)
class Print:
    hash: int  # 64-bit dHash
    width: int  # of the full picture, upright
    height: int


def _lanczos_weights(size: int, out: int) -> np.ndarray:
    """The (out, size) weights of Pillow's LANCZOS resize along one side, in whole numbers. OpenCV's own
    INTER_LANCZOS4 looks at 8 pixels however far it shrinks, so its hashes jump about; this one looks at all of
    them, and is the Crawler's to the bit."""
    scale = size / out
    stretch = max(scale, 1.0)
    weights = np.zeros((out, size), np.int64)
    for i in range(out):
        center = (i + 0.5) * scale
        lo = max(int(center - 3.0 * stretch + 0.5), 0)
        hi = min(int(center + 3.0 * stretch + 0.5), size)
        x = (np.arange(lo, hi) - center + 0.5) / stretch
        k = np.where((x >= -3.0) & (x < 3.0), np.sinc(x) * np.sinc(x / 3.0), 0.0)
        k = k / k.sum() * (1 << _PRECISION)
        weights[i, lo:hi] = np.trunc(k + np.where(k < 0, -0.5, 0.5))
    return weights


def _resize_width(gray: np.ndarray, out: int) -> np.ndarray:
    """`gray` with its width resized to `out`, rounded to 8 bits as Pillow does between its two passes."""
    if gray.shape[1] == out:
        return gray
    total = gray.astype(np.int64) @ _lanczos_weights(gray.shape[1], out).T
    return np.clip((total + (1 << (_PRECISION - 1))) >> _PRECISION, 0, 255).astype(np.uint8)


def _small(gray: np.ndarray) -> np.ndarray:
    """The 8 rows of 9 the hash is made from. Pillow 13, which the Crawler uses, does the height first when that
    shrinks more than twice as many pixels away as the width does; the order changes the rounding."""
    h, w = gray.shape
    if h > 8 and h - 8 > (w - 9) * 2:
        return _resize_width(_resize_width(gray.T, 8).T, 9)
    return _resize_width(_resize_width(gray, 9).T, 8).T


def to_gray(img: np.ndarray) -> np.ndarray | None:
    """An 8-bit BGR, BGRA or gray picture as gray, transparent areas laid over mid gray: else the colors hidden
    in them, which differ from file to file, would decide the hash. None for anything else."""
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.size == 0:
        return None
    if img.ndim == 2:
        return img
    if img.ndim != 3 or img.shape[2] not in (1, 3, 4):
        return None
    if img.shape[2] == 1:
        return img[:, :, 0]
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY).astype(np.uint16)
    alpha = img[:, :, 3].astype(np.uint16)
    return ((gray * alpha + CLEAR_GRAY * (255 - alpha) + 127) // 255).astype(np.uint8)


def fingerprint(img: np.ndarray, width: int, height: int) -> Print | None:
    """The print of a picture, made from a small upright copy of it (the grid's thumbnail, so no file is read
    again); `width` and `height` are the full picture's. None when it can't be made or says nothing (near-flat):
    such a picture is never anyone's look-alike. Never raises.
    The small copy of a picture with transparency must be made from one already laid over CLEAR_GRAY: shrinking mixes
    the hidden colors into the edges."""
    try:
        gray = to_gray(img)
        width, height = int(width), int(height)
        if gray is None or width <= 0 or height <= 0:
            return None
        small = _small(gray)
        bits = small[:, :-1] > small[:, 1:]  # left brighter than right
        if not MIN_BITS <= int(bits.sum()) <= MAX_BITS:
            return None
        return Print(int.from_bytes(np.packbits(bits).tobytes(), "big"), width, height)
    except Exception:  # noqa: BLE001 - any odd picture: no print, never an error
        return None


def _bit_count(a: np.ndarray) -> np.ndarray:
    """The number of bits set in each uint64 of `a`."""
    if hasattr(np, "bitwise_count"):  # NumPy 2
        return np.bitwise_count(a)
    a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
    a = (a & np.uint64(0x3333333333333333)) + ((a >> np.uint64(2)) & np.uint64(0x3333333333333333))
    a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (a * np.uint64(0x0101010101010101)) >> np.uint64(56)


def look_alikes(prints: list[Print | None], max_distance: int = MAX_DISTANCE) -> list[list[int]]:
    """Groups of two or more indexes of `prints` that look alike.

    The largest picture (by area, then the first in the list) leads a group, and only pictures directly near the
    leader join it: A near B and B near C does not make A and C look alike. Each picture is in one group at most. A
    group is its leader, then the others in list order; groups come in the order of their first picture."""
    index = [i for i, p in enumerate(prints) if p is not None]
    if len(index) < 2:
        return []
    hashes = np.array([prints[i].hash for i in index], np.uint64)
    aspects = np.array([prints[i].width / prints[i].height for i in index])
    free = np.ones(len(index), bool)
    groups = []
    # one leader against all the others at a time: fast, and no table of every pair in memory
    for k in sorted(range(len(index)), key=lambda k: -prints[index[k]].width * prints[index[k]].height):
        if not free[k]:
            continue
        near = free & (_bit_count(hashes ^ hashes[k]) <= max_distance)
        near &= np.abs(aspects - aspects[k]) <= ASPECT_TOLERANCE * np.maximum(aspects, aspects[k])
        near[k] = False
        others = np.flatnonzero(near)
        if others.size:
            free[others] = False
            free[k] = False
            groups.append([index[k]] + [index[j] for j in others])
    return sorted(groups, key=min)
