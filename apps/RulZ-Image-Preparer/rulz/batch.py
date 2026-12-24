"""The work on one picture of a batch, with no window and no thread: what Save all and Auto crop's Crop all do for
each picture, and what the app's workflow command does for each as well, so all make the same files.

The pictures come in as bytes (imageio.read), so a caller that has checked or fixed them first can pass them on.
"""
from __future__ import annotations

import errno
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import ai_jpeg, ai_mask, imageio
from .crop import CropSettings, crop_box
from .filters import ADJUSTMENTS, is_gray, process, process_crop
from .shadows import MASK_MAX_SIDE, ShadowEdit, render_mask

COPY_CHECK_SIDE = 64  # a picture copied as it is is decoded this small, just to check that it reads


@dataclass(frozen=True)
class FindSettings:
    prompt: str
    confidence: float = 0.5
    mask_threshold: float = 0.5
    best_only: bool = False


@dataclass
class Found:
    bits: np.ndarray  # the mask (at most ai_mask.MASK_MAX_SIDE), packed 8 pixels to a byte
    shape: tuple[int, int]  # the mask's (height, width)
    scores: list[float]
    size: tuple[int, int]  # full picture (height, width)

    @classmethod
    def of(cls, mask: np.ndarray, scores: list[float], size: tuple[int, int]) -> "Found":
        return cls(np.packbits(mask.astype(bool), axis=None), mask.shape[:2], scores, size)

    @property
    def mask(self) -> np.ndarray:
        """The bool mask."""
        h, w = self.shape
        return np.unpackbits(self.bits, count=h * w).reshape(h, w).view(bool)


def problem_text(e: BaseException) -> str:
    """Why a picture could not be read, cleaned or saved, for the user. Windows' own words come with an error number
    and the name of a temporary file, OpenCV's with C++ details."""
    if isinstance(e, MemoryError) or isinstance(e, cv2.error) and e.code == cv2.Error.StsNoMem:
        return imageio.TOO_BIG
    if isinstance(e, OSError):
        writing = str(e.filename or "").endswith(".part")  # write_atomic()'s side file
        if e.errno == errno.ENOSPC or getattr(e, "winerror", None) == 112:
            return "The drive is full."
        if isinstance(e, FileNotFoundError):
            return "The output folder is not there any more." if writing else "The file is not there any more."
        if isinstance(e, PermissionError):
            if not writing:
                return "The file can't be opened: another program has it open, or you have no permission."
            return ("The file can't be written: another program has it open, or the file or folder is read-only."
                    if e.filename2 else "The output folder can't be written to.")
    return str(e) or type(e).__name__


def plan_save(data: np.ndarray, name: str, settings: dict, shadow: ShadowEdit | None, render=None):
    """(copy, img, shadow) for one picture of Save all: whether its file can be copied as it is, the decoded
    picture (at COPY_CHECK_SIDE when it is only being checked for a copy), and the shadow areas to use.
    `render` is the function that draws a shadow mask (render_mask when not given).

    A copy is right when nothing would change: no slider up (color noise removal doesn't count on a grayscale
    picture, which has none), and no painted area left (one fully erased again doesn't count). Re-encoding
    would only add loss and size."""
    render = render or render_mask
    can = imageio.can_copy_unchanged(data)
    others = any(settings.get(k, 0) > 0 for k in ADJUSTMENTS if k != "color")
    color = settings.get("color", 0) > 0
    painted = shadow is not None and shadow.active
    copy = can and not others
    # Decoded small only when it will surely be copied, as anything else is needed in full right after: a painted
    # picture hardly ever is copied, and with color noise removal on only a grayscale one is, which a JPEG's header
    # tells. Only a JPEG has a small decode: another file is decoded in full once, and that picture used.
    jpeg = imageio._jpeg_info(data) if data[:2].tobytes() == b"\xff\xd8" else None
    small = COPY_CHECK_SIDE if copy and jpeg and not painted and not (color and jpeg[2] != 1) else None
    img = imageio.decode(data, name, small)
    if copy and color and not is_gray(img):
        copy = False
    if painted:
        h, w = imageio._full_size(data, img) or img.shape[:2]
        f = min(1.0, MASK_MAX_SIDE / max(h, w))  # a mask of the picture's shape, small: not a full-size one
        if not render(shadow, max(1, round(h * f)), max(1, round(w * f)), feather=False).any():
            shadow = None
        elif copy:
            copy = False
    if small and not copy:
        img = imageio.decode(data, name)
    return copy, img, shadow


def save_one(data: np.ndarray, name: str, dst: Path, settings: dict, shadow: ShadowEdit | None, mode: str,
             cancel=None, plan=plan_save) -> bool:
    """Clean one picture up and write it to `dst` (what Save all does for each). `data` is the source file's
    bytes (imageio.read) and `name` its file name, for messages. True when the file was copied as it is.
    A picture that can't be read raises ValueError; `cancel` (returns True to stop) ends a Best quality
    picture mid-way with ai_jpeg.Cancelled, and nothing is written.

    To save memory, `data` and the decoded picture are let go as soon as possible: that frees them only when the
    caller keeps no reference (pass imageio.read() straight in)."""
    # Decoded also when it's copied, so a file that can't be read is reported, not copied; for that check a
    # big JPEG is decoded at 1/8 size, several times faster.
    copy, img, shadow = plan(data, name, settings, shadow)
    if copy:
        imageio.write_atomic(dst, data)  # nothing to change: re-encoding would only add loss and size
    else:  # with the color profile and the camera details (no GPS location, thumbnails...)
        icc, exif = imageio.icc_profile(data), imageio.camera_exif(data)  # first, so the file's bytes can go
        del data
        pics = [img]  # popped into the call: process() then holds the only reference and can drop it early
        del img
        imageio.save(dst, process(pics.pop(), settings, mode, shadow=shadow, cancel=cancel), icc, exif)
    return copy


def crop_one(data: np.ndarray, name: str, dst: Path, find: FindSettings, crop: CropSettings, mode: str,
             cleanup: dict | None = None, shadow: ShadowEdit | None = None, found: Found | None = None,
             cancel=None, keep=None) -> bool:
    """Crop one picture to what `find` finds in it (or to `found`, when that was done already) and write it to
    `dst`, cleaned up first when `cleanup` is given (what Crop all does for each). False when nothing was found:
    nothing is written then. Errors and ai_jpeg.Cancelled are raised as in save_one; here `cancel` also counts after
    the search and before writing, as a cancelled crop can outlive its screen: its picture must not come later and
    replace one saved there since. `keep` is called with the Found of a search made here, to pass back as `found`."""
    img = imageio.decode(data, name)
    if found is not None:
        mask = found.mask
    else:
        mask, scores = ai_mask.find(img, find.prompt, find.confidence, find.mask_threshold, find.best_only)
        if keep is not None:
            keep(Found.of(mask, scores, img.shape[:2]))
    if cancel is not None and cancel():
        raise ai_jpeg.Cancelled()
    box = crop_box(mask, crop, *img.shape[:2])
    del mask  # full size: not wanted while the picture is cleaned
    if box is None:
        return False
    icc, exif = imageio.icc_profile(data), imageio.camera_exif(data)  # first, so the file's bytes can go
    del data
    if cleanup is not None:  # only the crop (plus a margin) when that gives the same picture
        pics = [img]  # as in save_one
        del img
        out = process_crop(pics.pop(), box, cleanup, mode, shadow=shadow, cancel=cancel)
    else:
        x0, y0, x1, y1 = box
        out = np.ascontiguousarray(img[y0:y1, x0:x1])
        del img
    if cancel is not None and cancel():
        raise ai_jpeg.Cancelled()
    imageio.save(dst, out, icc, exif)
    return True
