"""The work on one picture of a batch, with no window and no thread: what Save all and Auto crop's Crop all do for
each picture, and what the app's workflow command does for each as well, so all make the same files.

The pictures come in as bytes (imageio.read), so a caller that has checked or fixed them first can pass them on.
"""
from __future__ import annotations

import errno
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import ai_jpeg, ai_mask, heif, imageio, remove
from .crop import CropSettings, crop_box
from .filters import ADJUSTMENTS, is_gray, process, process_crop
from .handbox import HandBox
from .remove import RemoveEdit
from .shadows import MASK_MAX_SIDE, ShadowEdit, render_mask

COPY_CHECK_SIDE = 64  # a picture copied as it is is decoded this small, just to check that it reads

# The "File types" choice: save types RulZ Trainer takes, or give every picture back in its own type.
TRAINING, KEEP = "training", "keep"
# What the Trainer skips -> what it takes. TIFF goes to PNG, which loses nothing; .jpe and .jfif are JPEG already.
TRAINING_EXTS = {".tif": ".png", ".tiff": ".png", ".jpe": ".jpg", ".jfif": ".jpg"}
# Extensions that name one and the same kind of file
_FAMILIES = {".jpeg": ".jpg", ".jpe": ".jpg", ".jfif": ".jpg", ".tiff": ".tif", ".heif": ".heic"}


def output_ext(ext: str, file_types: str = TRAINING, alpha: bool = False) -> str:
    """The extension a picture with extension `ext` is saved with. Unchanged ones keep their letter case. HEIC and AVIF
    become JPEG with either choice, as they can't be written here and a PNG of a photo is several times bigger for no
    gain; `alpha` says that such a picture has transparency (heif.has_alpha()), which JPEG can't hold: then PNG."""
    if ext.lower() in heif.EXTS:
        return ".png" if alpha else ".jpg"
    return TRAINING_EXTS.get(ext.lower(), ext) if file_types == TRAINING else ext


def _family(ext: str) -> str:
    return _FAMILIES.get(ext.lower(), ext.lower())


def _content_family(data: np.ndarray) -> str | None:
    """The kind of file the bytes really are, as an extension, or None."""
    head = data[:12].tobytes()
    if head[:2] == b"\xff\xd8":
        return ".jpg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if head[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
        return ".tif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    return ".bmp" if head[:2] == b"BM" else heif.kind(data)


def _fits(data: np.ndarray, name: str, dst: Path) -> bool:
    """True when the file's bytes may go to `dst` as they are: the type is kept (also .jfif -> .jpg), or the
    content already is what dst's extension says (a PNG named .tif saved as .png)."""
    out = _family(dst.suffix)
    return out == _family(Path(name).suffix) or out == _content_family(data)


OTHER_NOW = "This file changed, or could not be read, when its new name was chosen, so it was not saved. Save it again."


def becomes_png(src: Path | np.ndarray, name: str, img: np.ndarray | None = None) -> bool:
    """Whether the picture (its path or bytes) has see-through parts that would be lost under its name, and is saved as
    PNG whatever that says: the `alpha` of output_ext(). A HEIC or AVIF, by content (phones and chat apps also name a HEIC
    .jpg) or by name (a PNG can be named .heic), or a PNG, WebP or TIFF named like a JPEG, as downloads often are. `img`
    is the picture when it was decoded already. As little as possible is read and decoded otherwise: of most pictures
    the first bytes. One that can't be read raises what imageio.decode() does."""
    if img is not None and (img.ndim != 3 or img.shape[2] != 4):
        return False
    if isinstance(src, np.ndarray):
        head = src[:512]
    else:
        with open(src, "rb") as f:
            head = f.read(512)
    kind = heif.kind(head)
    if not kind and Path(name).suffix.lower() not in heif.EXTS:
        if _family(Path(name).suffix) != ".jpg" or bytes(head[:2]) == b"\xff\xd8" or not imageio.may_have_alpha(src):
            return False
    if img is None:
        if kind and not heif.has_alpha(src):
            return False
        img = imageio.decode(imageio._bytes(src), name, COPY_CHECK_SIDE)
        if img.ndim != 3 or img.shape[2] != 4:
            return False
    return bool(img[:, :, 3].min() < (1.0 if img.dtype.kind == "f" else np.iinfo(img.dtype).max))


def _check_name(data: np.ndarray, name: str, img: np.ndarray, as_png: bool | None) -> None:
    """The name was chosen from what becomes_png() said then (`as_png`). A file that is another one by now is not
    written under it: a JPEG would lose the transparency, and any other name could be taken."""
    if as_png is not None and as_png != becomes_png(data, name, img):
        raise ValueError(OTHER_NOW)


def _without_mask(img: np.ndarray, data: np.ndarray, dst: Path) -> np.ndarray:
    """A TIFF's fourth channel that isn't said to be transparency (a mask saved with the picture, as Photoshop
    does) is left out of a PNG: there it would be transparency, and cut holes in an opaque picture."""
    if _family(dst.suffix) == ".png" and img.ndim == 3 and img.shape[2] == 4 and imageio.has_plain_extra(data):
        return np.ascontiguousarray(img[:, :, :3])
    return img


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


class BoxMisfit(ValueError):
    """The picture has another size than its crop box was made on."""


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


def plan_save(data: np.ndarray, name: str, settings: dict, shadow: ShadowEdit | None, render=None,
              dst: Path | None = None, removed: RemoveEdit | None = None):
    """(copy, img, shadow) for one picture of Save all: whether its file can be copied as it is, the decoded
    picture (at COPY_CHECK_SIDE when it is only being checked for a copy), and the shadow areas to use.
    `render` is the function that draws a shadow mask (render_mask when not given), `dst` where the picture goes
    (when not given, its type is taken to stay as it is), `removed` what is painted with the Remove brush: a picture
    with any of that left is never copied. It isn't filled in here.

    A copy is right when nothing would change: no slider up (color noise removal doesn't count on a grayscale
    picture, which has none), and no painted area left (one fully erased again doesn't count). Re-encoding
    would only add loss and size. A file that becomes another type has to be written again."""
    render = render or render_mask
    can = imageio.can_copy_unchanged(data) and (dst is None or _fits(data, name, dst))
    others = any(settings.get(k, 0) > 0 for k in ADJUSTMENTS if k != "color")
    color = settings.get("color", 0) > 0
    painted = shadow is not None and shadow.active
    removing = removed is not None and removed.active
    copy = can and not others
    # Decoded small only when it will surely be copied, as anything else is needed in full right after: a painted
    # picture hardly ever is copied, and with color noise removal on only a grayscale one is, which a JPEG's header
    # tells. Only a JPEG has a small decode: another file is decoded in full once, and that picture used.
    jpeg = imageio._jpeg_info(data) if data[:2].tobytes() == b"\xff\xd8" else None
    small = COPY_CHECK_SIDE if copy and jpeg and not (painted or removing) and not (color and jpeg[2] != 1) else None
    img = imageio.decode(data, name, small)
    if copy and color and not is_gray(img):
        copy = False
    if copy and removing and remove.painted_area(removed, *img.shape[:2]).any():
        copy = False  # looked at in full size, as the fill does: what it would fill is never copied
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
             cancel=None, plan=plan_save, as_png: bool | None = None, removed: RemoveEdit | None = None) -> bool:
    """Clean one picture up and write it to `dst` (what Save all does for each). `data` is the source file's
    bytes (imageio.read) and `name` its file name, for messages. True when the file was copied as it is.
    A picture that can't be read raises ValueError; `cancel` (returns True to stop) ends a Best quality
    picture mid-way with ai_jpeg.Cancelled, and nothing is written. `as_png` is what becomes_png() said when `dst`
    was chosen: a picture for which that isn't so any more raises ValueError too. What is painted with the Remove brush
    (`removed`) is filled first of all; when it can't be (remove.NotReady, ValueError), nothing is written.

    To save memory, `data` and the decoded picture are let go as soon as possible: that frees them only when the
    caller keeps no reference (pass imageio.read() straight in)."""
    # Decoded also when it's copied, so a file that can't be read is reported, not copied; for that check a
    # big JPEG is decoded at 1/8 size, several times faster.
    copy, img, shadow = plan(data, name, settings, shadow, dst=dst, removed=removed)
    _check_name(data, name, img, as_png)
    if copy:
        imageio.write_atomic(dst, data)  # nothing to change: re-encoding would only add loss and size
    else:  # with the color profile and the camera details (no GPS location, thumbnails...)
        img = remove.filled(data, img, removed, cancel)
        icc, exif = imageio.icc_profile(data), imageio.camera_exif(data)  # first, so the file's bytes can go
        img = _without_mask(img, data, dst)
        del data
        pics = [img]  # popped into the call: process() then holds the only reference and can drop it early
        del img
        imageio.save(dst, process(pics.pop(), settings, mode, shadow=shadow, cancel=cancel), icc, exif)
    return copy


def crop_one(data: np.ndarray, name: str, dst: Path, find: FindSettings, crop: CropSettings, mode: str,
             cleanup: dict | None = None, shadow: ShadowEdit | None = None, found: Found | None = None,
             cancel=None, keep=None, as_png: bool | None = None, box: HandBox | None = None,
             removed: RemoveEdit | None = None) -> bool:
    """Crop one picture to what `find` finds in it (or to `found`, when that was done already) and write it to
    `dst`, cleaned up first when `cleanup` is given (what Crop all does for each). False when nothing was found:
    nothing is written then. Errors (also those of `as_png`) and ai_jpeg.Cancelled are raised as in save_one; here
    `cancel` also counts after the search and before writing, as a cancelled crop can outlive its screen: its picture
    must not come later and replace one saved there since. `keep` is called with the Found of a search made here, to
    pass back as `found`; one of a picture of another size is not used: it is searched again. What is painted with the
    Remove brush (`removed`) is filled as in save_one, with or without a clean-up, and before the search: a watermark
    must not be what is found.

    A `box` set by hand is cropped instead (snapped to Divisible by): nothing is searched then. When the picture has
    another size than the box was made on, ValueError is raised and nothing is written."""
    img = imageio.decode(data, name)
    _check_name(data, name, img, as_png)
    if box is not None:
        if not box.fits(img.shape[:2]):
            raise BoxMisfit(f"{name} now has another size than when its crop box was set. Set the box again.")
        area = box.area(crop.divisible_by)
    img = remove.filled(data, img, removed, cancel)
    if box is None:
        # Of another size: the file was turned or cropped by another program since. The mask, stretched over the picture
        # as it is now, cut out something else.
        if found is not None and tuple(found.size) == img.shape[:2]:
            mask = found.mask
        else:
            mask, scores = ai_mask.find(img, find.prompt, find.confidence, find.mask_threshold, find.best_only)
            if keep is not None:
                keep(Found.of(mask, scores, img.shape[:2]))
    if cancel is not None and cancel():
        raise ai_jpeg.Cancelled()
    if box is None:
        area = crop_box(mask, crop, *img.shape[:2])
        del mask  # full size: not wanted while the picture is cleaned
        if area is None:
            return False
    icc, exif = imageio.icc_profile(data), imageio.camera_exif(data)  # first, so the file's bytes can go
    img = _without_mask(img, data, dst)
    del data
    if cleanup is not None:  # only the crop (plus a margin) when that gives the same picture
        pics = [img]  # as in save_one
        del img
        out = process_crop(pics.pop(), area, cleanup, mode, shadow=shadow, cancel=cancel)
    else:
        x0, y0, x1, y1 = area
        out = np.ascontiguousarray(img[y0:y1, x0:x1])
        del img
    if cancel is not None and cancel():
        raise ai_jpeg.Cancelled()
    imageio.save(dst, out, icc, exif)
    return True


# ---- captions ------------------------------------------------------------------------------------------------

def caption_key(stem: str) -> str:
    """A name without extension as the file system compares it. Not casefold(): Windows keeps "straße" and
    "strasse" apart, and one would get the other's caption."""
    return stem.lower() if sys.platform == "win32" else stem


def text_files(folder: Path) -> dict[str, Path]:
    """The .txt files of a folder, by name without extension (as the file system compares names)."""
    found: dict[str, Path] = {}
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                stem, ext = os.path.splitext(e.name)
                if ext.lower() == ".txt" and e.is_file():
                    key = caption_key(stem)
                    if ext == ".txt" or key not in found:
                        found[key] = Path(e.path)
    except OSError:  # not there (yet), or unreadable: none
        pass
    return found


def find_captions(pictures) -> dict[Path, Path]:
    """{picture: its caption} for those with a .txt of their name beside them. Each folder is listed once: a look
    at the disk for every picture is slow with thousands of them."""
    folders: dict = {}
    found = {}
    for p in pictures:
        texts = folders.get(p.parent)
        if texts is None:
            texts = folders[p.parent] = text_files(p.parent)
        caption = texts.get(caption_key(p.stem))
        if caption is not None:
            found[p] = caption
    return found


def copy_caption(src: Path, dst: Path, replace: bool = True) -> str | None:
    """Copy the caption `src` to `dst` byte for byte: "copied" (also when it already has the same text), "kept" when
    `dst` has other text and `replace` is off, None when both are one file. Looked at here, right before writing: a
    long save leaves time to edit a caption that had the same text when the save was planned."""
    there = os.path.exists(dst)
    if there and os.path.samefile(src, dst):
        return None
    text = src.read_bytes()
    if there and dst.read_bytes() == text:
        return "copied"
    if there and not replace:
        return "kept"
    imageio.write_atomic(dst, text)
    return "copied"


class Captions:
    """What Save all and Crop all do about captions, worked out before they start, and counted as they go."""

    def __init__(self, copy: dict | None = None, differ=(), there=()):
        self.copy = dict(copy or {})  # destination picture -> its source's caption
        self.differ = set(differ)  # those of them where the .txt already there has other text
        self.there = set(there)  # destinations of pictures without a caption, with a .txt of their name there
        self.keep_differing = False  # leave the captions with other text as they are
        self.copied = self.kept = self.left = 0
        self._lock = threading.Lock()  # Save all writes two pictures at once

    def carry(self, dst: Path) -> str | None:
        """Call after the picture `dst` was written: its caption goes with it. The problem to list, or None."""
        source = self.copy.get(dst)
        what = None
        if source is None:
            what = "left" if dst in self.there else None
        else:
            try:  # only a caption the user was asked about is replaced
                what = copy_caption(source, dst.with_suffix(".txt"), dst in self.differ and not self.keep_differing)
            except OSError as e:
                return f"the picture was saved, but its caption could not be copied ({e.strerror or e})"
        if what:
            with self._lock:
                setattr(self, what, getattr(self, what) + 1)
        return None

    def summary(self) -> str:
        """The lines about captions for the message at the end, each starting on a new line."""
        lines = []
        if self.copied:
            lines.append(f"Copied {self.copied} caption file{'' if self.copied == 1 else 's'} too.")
        if self.kept:
            lines.append(f"Kept {self.kept} caption file{'' if self.kept == 1 else 's'} already in the folder.")
        if self.left:
            lines.append("1 picture had no caption of its own; a caption file with its name was already in the "
                         "folder and was left as it is." if self.left == 1 else
                         f"{self.left} pictures had no caption of their own; caption files with their names were "
                         "already in the folder and were left as they are.")
        return "".join("\n" + line for line in lines)


# ---- one crop per match --------------------------------------------------------------------------------------

def crop_each(data: np.ndarray, name: str, targets: list, mode: str, cleanup: dict | None = None,
              shadow: ShadowEdit | None = None, cancel=None, written=None, as_png: bool | None = None,
              size: tuple[int, int] | None = None, removed: RemoveEdit | None = None) -> int:
    """Cut several boxes out of one picture and write each to its own file, the same as crop_one() writes for that
    box. `targets` is [(dst, box)]; the files of one picture are all of one type. The number of files written.

    `written(dst)` is called after each one: when a later one fails or `cancel` stops the work, the error is raised
    and those before it stay. `cancel` counts before each file, and otherwise as in crop_one(). `as_png` is as in
    crop_one(). `size` is the picture's (height, width) the boxes were made on: when it has another one, BoxMisfit is
    raised and nothing is written. `removed` is as in crop_one()."""
    if not targets:
        return 0

    def check():
        if cancel is not None and cancel():
            raise ai_jpeg.Cancelled()

    img = imageio.decode(data, name)
    _check_name(data, name, img, as_png)
    if size is not None and img.shape[:2] != tuple(size):
        raise BoxMisfit(f"{name} now has another size than when its matches were found. Crop it again.")
    check()
    img = remove.filled(data, img, removed, cancel)
    check()
    icc, exif = imageio.icc_profile(data), imageio.camera_exif(data)  # first, so the file's bytes can go
    img = _without_mask(img, data, targets[0][0])
    del data
    left = top = 0  # where img starts in the picture
    color = cleanup is not None and cleanup.get("color", 0) > 0 and not is_gray(img)
    if color or cleanup is not None and shadow is not None and shadow.active:
        # These steps need the whole picture (see process_crop) and take seconds: done once, for the area that has
        # all the boxes in it, and not for every box.
        x0, y0, x1, y1 = zip(*(box for _, box in targets))
        left, top = min(x0), min(y0)
        pics = [img]  # as in save_one
        del img
        img = process_crop(pics.pop(), (left, top, max(x1), max(y1)), cleanup, mode, shadow=shadow, cancel=cancel)
        cleanup = None
    for n, (dst, box) in enumerate(targets, 1):
        check()
        if cleanup is not None:
            out = process_crop(img, box, cleanup, mode, cancel=cancel)
        else:
            x0, y0, x1, y1 = box
            out = np.ascontiguousarray(img[y0 - top:y1 - top, x0 - left:x1 - left])
        if n == len(targets):
            del img  # not wanted while the last one is written
        check()
        imageio.save(dst, out, icc, exif)
        del out  # not beside the next one's
        if written is not None:
            written(dst)
    return len(targets)
