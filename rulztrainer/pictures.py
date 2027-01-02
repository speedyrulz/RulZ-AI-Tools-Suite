"""Pictures as training and scoring read them: transparency laid on white.

PIL's convert("RGB") drops the alpha channel and keeps whatever colour the transparent pixels happen to store (often
black, sometimes left-over junk from an editor), so a cut-out PNG trained and was scored on a background nobody sees.
to_rgb() lays a picture with transparency on white instead, as a viewer or a captioner shows it (after Fizgig 9.0.3,
which does the same for every model but Qwen-Image 2.1's alpha training).

It also turns a picture into the sRGB the models train on: a picture with an embedded colour profile that is not sRGB
(Display P3 from a phone, Adobe RGB, ProPhoto, a CMYK print profile) is converted with littleCMS, so it trains as
bright as it looks, and a 16-bit or 32-bit grey picture is scaled to 8 bits over its range instead of clipped to
white."""
from __future__ import annotations

import io
import logging
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

# AVIF pictures (since 4.154.0, after Fizgig 2026-12): read as any other picture where the installed Pillow decodes
# them (Pillow 11.3 and later ship the codec; the Trainer asks for 13 on Python 3.11+). An older Pillow leaves them
# out, as before, rather than failing on them halfway through a run.
AVIF_EXTS = frozenset({".avif"}) if ".avif" in Image.registered_extensions() else frozenset()

# The one list of the pictures the Trainer reads: every other module takes it from here, so a type added to it trains,
# shows, is copied, scored and sent everywhere at once. .jfif (how some Windows browsers save a JPEG) and .jpe are
# plain JPEG files under another name; beside a picture of the same name they are its original (originals).
ORIGINAL_EXTS = frozenset({".jfif", ".jpe"})
JPEG_EXTS = frozenset({".jpg", ".jpeg"}) | ORIGINAL_EXTS
IMAGE_EXTS = frozenset({".png", ".webp", ".bmp"}) | JPEG_EXTS | AVIF_EXTS
# What a page is told a picture is. Named here because Python's own table does not know every one of them, and a
# browser does not show a picture that is sent as something else.
MEDIA_TYPES = {".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp", ".avif": "image/avif",
               **{ext: "image/jpeg" for ext in JPEG_EXTS}}
# Pictures that are not read: they are left out of a dataset, and the log, the start warnings and the dataset page
# say so (left_out_note), as nothing else tells that a folder of phone photos trains only in part.
UNREAD_EXTS = frozenset({".heic", ".heif", ".jxl", ".tif", ".tiff", ".gif", ".avif"}) - IMAGE_EXTS
PREPARER_EXTS = frozenset({".heic", ".heif", ".tif", ".tiff", ".avif"})  # those RulZ Image Preparer converts
LEFT_OUT_NAMED = 5  # file names left_out_note and originals_note list before "and N more"
SHARED_NAMED = 3  # caption files shared_caption_note lists before "and N more"

log = logging.getLogger("rulztrainer")

# Pillow refuses a picture of more than twice this many pixels as a likely attack. Its own limit (179 million) left a
# phone's 200-megapixel photos out of training; a file that claims 420 million or more is still refused.
Image.MAX_IMAGE_PIXELS = 210_000_000

ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")
WHITE = (255, 255, 255, 255)
SKIP_DIRS = {".rulz_cache", "excluded_by_look"}  # folders inside a dataset that never train (cache, look filter)


def skipped(path: Path, root: Path | None = None) -> bool:
    """True for a file that never trains, below `root` when given: one inside SKIP_DIRS, and any hidden file or
    folder (a name starting with "."): a NAS's .thumbnails or .@__thumb, a tool's own cache, macOS's ._ copies.
    (OneTrainer skips hidden folders too, #1303.) Without a root only SKIP_DIRS count, as the dataset's own parent
    folders may be hidden."""
    if root is None:
        return any(p in SKIP_DIRS for p in path.parts)
    parts, above = path.parts, root.parts
    if above and parts[:len(above)] == above:  # what a walk of `root` yields: relative_to's answer, much sooner
        parts = parts[len(above):]
    else:
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            return any(p in SKIP_DIRS for p in parts)
    return any(p in SKIP_DIRS or p.startswith(".") for p in parts)


def originals(files) -> set[Path]:
    """Of a folder's files (any types), the .jfif and .jpe ones beside a picture of the same name and another type that
    is read: x.jfif beside x.jpg or x.png is what that picture was saved from, not a second picture. The Trainer did not
    read the two types before 5.29.0, so people saved such a file as JPG and left it where it was: read as a picture, the
    photo trains twice, an edit pair has two control pictures and a regularisation picture has no caption. One without
    such a picture beside it is a picture."""
    files = [Path(p) for p in files]
    found = [p for p in files if p.suffix.lower() in ORIGINAL_EXTS]
    if not found:
        return set()
    beside: dict[tuple[Path, str], list[Path]] = {}
    others = IMAGE_EXTS - ORIGINAL_EXTS
    for p in files:
        if p.suffix.lower() in others:
            beside.setdefault((p.parent, p.stem.lower()), []).append(p)
    # (is_file: a walk also yields folders and dead links; only the few files with an original are looked at)
    return {p for p in found if any(q.is_file() for q in beside.get((p.parent, p.stem.lower()), ()))}


def without_originals(files: list[Path]) -> list[Path]:
    """A list of pictures without the originals(files) among them: what trains, is shown and is counted."""
    aside = originals(files)
    return [p for p in files if p not in aside] if aside else files


def originals_note(files) -> str:
    """The log's sentence about `files`, the originals() a folder holds: how many, a few names, what to do. "" for
    none."""
    files = list(files)
    if not files:
        return ""
    named = ", ".join(p.name for p in files[:LEFT_OUT_NAMED])
    more = f" and {len(files) - LEFT_OUT_NAMED} more" if len(files) > LEFT_OUT_NAMED else ""
    return (f"{len(files)} .jfif or .jpe file{' is' if len(files) == 1 else 's are'} left out, as the original of a "
            f"picture with the same name beside it: {named}{more}. Give one its own name to train on it too")


def left_out(files) -> list[Path]:
    """Of a folder's files (any types), the pictures that are not read (UNREAD_EXTS). One that lies beside a picture of
    the same name that is read is not counted: an original kept next to its converted copy is not missing."""
    files = [Path(p) for p in files]
    unread = [p for p in files if p.suffix.lower() in UNREAD_EXTS]
    if not unread:
        return []
    read = {(p.parent, p.stem.lower()) for p in files if p.suffix.lower() in IMAGE_EXTS}
    return [p for p in unread if (p.parent, p.stem.lower()) not in read]


def left_out_note(files) -> str:
    """The sentence about left_out(files): how many of each type, a few names, what to do. "" when there are none."""
    files = left_out(files)
    if not files:
        return ""
    kinds: dict[str, int] = {}
    for p in files:
        kinds[p.suffix.lower()] = kinds.get(p.suffix.lower(), 0) + 1
    counts = ", ".join(f"{n} {ext}" for ext, n in sorted(kinds.items(), key=lambda x: (-x[1], x[0])))
    named = ", ".join(p.name for p in files[:LEFT_OUT_NAMED])
    more = f" and {len(files) - LEFT_OUT_NAMED} more" if len(files) > LEFT_OUT_NAMED else ""
    one = len(files) == 1
    return (f"{len(files)} picture{' is' if one else 's are'} left out, because the Trainer does not read "
            f"{'its type' if one else 'their types'}: {counts} ({named}{more}). Save {'it' if one else 'them'} as JPG "
            f"or PNG to train on {'it' if one else 'them'}"
            + ("; RulZ Image Preparer can do that." if PREPARER_EXTS.issuperset(kinds) else "."))


def shared_captions(files, caption_of) -> list[tuple[Path, list[Path]]]:
    """[(caption file, the pictures that read it), ...] of the pictures in one folder with one name and different
    endings: a.jpg and a.png both read a.txt (after Fizgig, where one of the two also took the other's cache; here the
    caches are named after the whole file name). caption_of(picture): its caption file, there or not. The names alone
    find such pictures, so only their caption file is looked for on the disk; one that is not there is not listed."""
    same: dict[str, list[Path]] = {}
    for p in dict.fromkeys(Path(f) for f in files):
        if p.suffix.lower() in IMAGE_EXTS:  # (normcase: on Windows a.png and A.jpg read one a.txt as well)
            same.setdefault(os.path.normcase(os.path.splitext(p)[0]), []).append(p)
    found = [(Path(caption_of(pics[0])), pics) for pics in same.values() if len(pics) > 1]
    return [(cap, pics) for cap, pics in found if cap.is_file()]


def shared_caption_note(files, caption_of) -> str:
    """The sentences about shared_captions(files, caption_of): how many, a few names, what to do. "" when there are
    none."""
    found = shared_captions(files, caption_of)
    if not found:
        return ""
    named = ", ".join(f"{cap.name} ({', '.join(p.name for p in pics)})" for cap, pics in found[:SHARED_NAMED])
    more = f" and {len(found) - SHARED_NAMED} more" if len(found) > SHARED_NAMED else ""
    return (f"{len(found)} caption file{' is' if len(found) == 1 else 's are'} shared by pictures with the same name: "
            f"{named}{more}. If they are different pictures, give each its own name and caption file. If they are the "
            "same picture, keep one, or it trains twice.")


def has_alpha(im: Image.Image) -> bool:
    """True when the picture can hold transparent pixels: an alpha channel, or a transparent colour (a PNG's tRNS on a
    palette, grey or RGB picture)."""
    return im.mode in ALPHA_MODES or "transparency" in im.info


PROFILE_MODES = {"RGB": "RGB ", "RGBA": "RGB ", "CMYK": "CMYK"}  # modes converted, and the colour space their profile has
GREY_16_MODES = ("I;16", "I;16L", "I;16B", "I;16N", "I")  # grey pictures deeper than 8 bits
_GREY_16_TYPES = {"I;16": "<u2", "I;16L": "<u2", "I;16B": ">u2", "I;16N": "=u2", "I": "=i4"}


@lru_cache(maxsize=16)
def _srgb_transform(icc: bytes, mode: str):
    """The littleCMS transform from an embedded profile to sRGB (RGB/RGBA/CMYK in, RGB/RGBA out); None for a picture
    that needs none: an sRGB profile, one of another colour space than the picture, or one that cannot be read."""
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if src.profile.xcolor_space != PROFILE_MODES[mode]:
            return None
        desc = (src.profile.profile_description or "").lower()
        if "srgb" in desc and not any(w in desc for w in ("linear", "scrgb")):  # (linear sRGB is not sRGB)
            return None
        out_mode = "RGBA" if mode == "RGBA" else "RGB"
        return ImageCms.buildTransform(src, ImageCms.createProfile("sRGB"), mode, out_mode,
                                       renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                       flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
    except Exception as e:  # noqa: BLE001
        log.debug("Colour profile not used: %s", e)
        return None


def _profile_transform(im: Image.Image):
    icc = im.info.get("icc_profile")
    if not icc or im.mode not in PROFILE_MODES:
        return None
    return _srgb_transform(bytes(icc), im.mode)


def colour_tag(im: Image.Image) -> str:
    """What turns this picture's pixels into the ones training sees, for its latent cache name: "" for a picture read
    as it always was (no profile or an sRGB one, ordinary grey), "|icc" for one converted to sRGB, "|grey16" for a grey
    one deeper than 8 bits. Reads the header only."""
    if im.mode in GREY_16_MODES:
        return "|grey16"
    return "|icc" if _profile_transform(im) is not None else ""


def file_colour_tag(path: str | Path) -> str:
    """colour_tag() of a picture file, from its header (nothing is decoded)."""
    with Image.open(path) as im:
        return colour_tag(im)


def pixel_tag(path: str | Path) -> str:
    """What to_rgb() does to a picture file beyond convert("RGB"), for the name of something cached from its pixels:
    "|on-white" for one with transparency, then its colour_tag; "" for every other picture (dataset.latent_key names a
    training picture's latents the same way). Reads the header only."""
    with Image.open(path) as im:
        return ("|on-white" if has_alpha(im) else "") + colour_tag(im)


def _grey_to_8bit(im: Image.Image) -> Image.Image:
    """An 8-bit grey copy of a 16-bit grey picture (v / 257, rounded) or a 32-bit integer one (by its 16-bit range when
    it fits, else by the 31 bits a positive value has)."""
    v = np.frombuffer(im.tobytes(), dtype=_GREY_16_TYPES[im.mode]).reshape(im.size[1], im.size[0]).astype(np.int64)
    v = np.clip(v, 0, None)
    if im.mode == "I" and v.size and int(v.max()) > 65535:
        out = np.rint(v * (255.0 / 2147483647.0))
    else:
        out = np.rint(v / 257.0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "L")


def _to_srgb(im: Image.Image) -> Image.Image:
    """The picture in sRGB when it carries another profile (its old profile dropped), else the picture itself; a
    profile that cannot be applied leaves it as it was."""
    tf = _profile_transform(im)
    if tf is None:
        return im
    try:
        out = ImageCms.applyTransform(im, tf)
    except Exception as e:  # noqa: BLE001
        log.debug("Colour profile not applied: %s", e)
        return im
    out.info = {k: v for k, v in im.info.items() if k != "icc_profile"}
    return out


def to_rgb(im: Image.Image) -> Image.Image:
    """An RGB copy of the picture in sRGB, any transparency laid on white (convert("RGB") for every other picture)."""
    if im.mode in GREY_16_MODES:
        im = _grey_to_8bit(im)
    else:
        im = _to_srgb(im)
    if im.mode == "RGB" and "transparency" not in im.info:
        return im
    if not has_alpha(im):
        return im.convert("RGB")
    rgba = im.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, WHITE), rgba).convert("RGB")


_KEPT = threading.local()


@contextmanager
def keep_last():
    """While the block runs, upright() in this thread keeps the picture it read last, so scorers that look at one file
    in turn (the face, then the pose) decode it once: a phone photo's decode and colour conversion take 0.1-0.4 s."""
    before = getattr(_KEPT, "last", None)
    _KEPT.last = (None, None)
    try:
        yield
    finally:
        _KEPT.last = before


READ_THREADS = 4  # how many pictures on_threads works on at once: each one is in memory at its full size


def on_threads(fn, items) -> list:
    """[fn(item) for item in items], several at once. Pillow decodes, resizes and compresses without holding Python's
    lock, so work that reads many pictures one by one (a report's renders, a finished run's clarity) takes the time of
    its cores instead of one. The answers keep the items' order and the first error is raised, as in the plain loop;
    fn must not touch what the others change."""
    items = list(items)
    n = min(READ_THREADS, len(items), os.cpu_count() or 1)
    if n < 2:
        return [fn(item) for item in items]
    # a few are given out at a time, never all of them: Python works off what a pool holds before it ends, so closing
    # the WebUI would wait for a whole run's pictures
    out, going = [], deque()
    with ThreadPoolExecutor(n, thread_name_prefix="pictures") as pool:
        try:
            for item in items:
                if len(going) == 2 * n:
                    out.append(going.popleft().result())
                try:
                    going.append(pool.submit(fn, item))
                except RuntimeError as e:
                    if "interpreter shutdown" not in str(e):
                        raise
                    out += [f.result() for f in going]  # Python is ending: this thread goes on alone, as a plain loop
                    going.clear()
                    out.append(fn(item))
            while going:
                out.append(going.popleft().result())
        finally:
            for f in going:
                f.cancel()
    return out


def upright(path: str | Path) -> Image.Image:
    """The picture as training and scoring see it: turned by its EXIF orientation, in RGB (to_rgb). The caller may
    change it."""
    last = getattr(_KEPT, "last", None)
    if last is not None:
        st = os.stat(path)
        key = (str(path), st.st_mtime_ns, st.st_size)
        if last[0] == key:
            return last[1].copy()
        _KEPT.last = (None, None)  # one picture in memory at a time
    with Image.open(path) as im:
        im = to_rgb(ImageOps.exif_transpose(im))
    if last is not None:
        _KEPT.last = (key, im)
        return im.copy()
    return im


def file_has_alpha(path: str | Path) -> bool:
    """has_alpha() of a picture file, from its header (nothing is decoded)."""
    with Image.open(path) as im:
        return has_alpha(im)
