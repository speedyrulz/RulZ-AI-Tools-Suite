"""1.13.0: export a run's matches as a training dataset (feature 4).

Each shown match becomes `<stem>.<ext>` plus `<stem>.txt` (a caption written by the crawler's model) in an empty
folder the user picks, the layout RulzTrainer and the Training Captioner read. Optional: a trigger word in front of
every caption, a minimum size, a long-edge resize, a square crop around the subject. The originals (the run
folder) are never changed; nothing is written outside the target folder except the saved options file.

The model is asked twice per picture (see image_detection.prompts): a caption, and only when the crop is on a
box around the main subject. Both go through the engine's slot gate, so an export may run beside a search.

1.20.0: one dataset from several searches. The same, for every picture the searches keep, each once: of identical
pictures and of resized or re-compressed copies (library.group_copies) only the largest is exported. Finding them can
mean decoding older pictures, so it is done inside the export (status "preparing"), and the target folder is only made
once there is something to put in it.

With `record_sources`, dataset-sources.json is written into the target when the export ends, however it ends:

    {"version": 1, "created", "status": "done" | "cancelled" | "failed", "duplicates_left_out": N,
     "searches": [{"folder", "start_url", "started", "descriptions": [{"id", "prompt"}]}],
     "pictures": [{"file", "caption_file", "search", "source_file", "url", "page", "sha256", "confidence", "width",
                   "height", "descriptions": [the ids it passed]}],
     "left_out": [{"search", "source_file", "reason", "kept_as": null | {"search", "source_file", "file"}}]}

`pictures` are the ones written. `reason`: "duplicate" (`kept_as` is the copy that stands for it; its `file` in the
dataset is null when that one was not written either), "removed" (the user removed it from another of the searches, and
asked to leave such pictures out), "small", "refused" (no caption), "failed", or "not_reached" (the export ended
before).

Routes (all under /api):
  POST /history/{name}/export-dataset   start one export (this PC only)  -> {id, total, estimate_s}
  POST /export/estimate                 {run, min_confidence, tag, crop_square} -> {total, estimate_s}
  POST /export-datasets                 start one of several searches (this PC only) -> as GET /export/{id}
  POST /export-datasets/estimate        {runs, leave_out_removed, crop_square}
                                        -> {total, duplicates, removed_elsewhere, unchecked, estimate_s}
  GET  /export/{id}                     progress
  GET  /export/{id}/left-out            the pictures left out so far, and why
  POST /export/{id}/cancel              stop after the pictures in progress (this PC only)
  GET/POST /export-settings             the saved options and caption prompt
"""

from __future__ import annotations

import asyncio
import errno
import io
import json
import logging
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator
from urllib.parse import quote

from fastapi import HTTPException, Request
from image_detection import ImageInput, ModelServerDown
from image_detection.preprocess import _to_8bit  # 16-bit and float grayscale to 8-bit, as the model sees them
from image_detection.prompts import CAPTION_PROMPT
from image_detection.rubrics import TAG_ID_RE
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StrictBool, ValidationError

from .config import REPO_ROOT, AppSettings
from .library import (
    Picture, fill_prints, group_copies, make_print, pictures_of, prints_path, removed_elsewhere, use_known_prints,
)
from .runs import ByteBudget
from .storage import (
    _RESERVED, RUN_FOLDER_RE, RemovedError, RunStorage, _unlink_quietly, contained, entry_tags, is_visible, json_bytes,
    removed_closure, replace_retrying, run_tags,
)

log = logging.getLogger("crawler_app.dataset_export")

# The page's estimate, in seconds per picture at 2 model slots (measured on Qwen3-VL-8B, 2026-12-14: a caption
# call takes about 4 s on one slot; the box call about 0.55 s).
SECONDS_PER_IMAGE = 3.0  # measured 2026-12-14: 3.5 s a picture with crop, Qwen3-VL-8B Q8_0, RTX 5060 Ti, 2 slots
SECONDS_PER_IMAGE_CROP = 0.5  # added per picture when the square crop (the box call) is on
EXPORT_PARALLEL = 2  # pictures in progress at once (the engine's own gate limits the model calls)
JPEG_QUALITY = 95
KEEP_JOBS = 10  # finished exports kept for the progress route
STEM_MAX = 150
MAX_SEARCHES = 200  # in one dataset
RECORD_FILE = "dataset-sources.json"  # never a picture's or a caption's name: those do not end in .json
RECORD_VERSION = 1
MAX_LEFT_OUT = 1000  # left-out pictures the page gets; the record lists all
# types the crawler keeps but RulzTrainer's dataset loader skips: always exported as PNG
_NOT_TRAINABLE = {".gif", ".heic", ".heif"}

# 2.. = a rotation or flip EXIF asks for (1 or none = upright)
_ORIENTATION = 0x0112


# ---- options -------------------------------------------------------------------------------------------


class ExportOptions(BaseModel):
    trigger: str = Field(default="", max_length=200)  # at the start of every caption ("trigger, caption")
    min_side: int = Field(default=0, ge=0, le=20000)  # skip pictures whose short side is smaller (0 = off)
    resize_long_edge: int | None = Field(default=None, ge=64, le=16384)  # shrink bigger pictures (never enlarge)
    crop_square: StrictBool = False
    caption_prompt: str = Field(default=CAPTION_PROMPT, max_length=4000)  # empty = the default
    record_sources: StrictBool = False  # 1.20.0: write dataset-sources.json (it holds the pages' addresses)


class SavedSettings(ExportOptions):
    target: str = Field(default="", max_length=1000)  # the last folder used, to offer again


class ExportStartIn(ExportOptions):
    target: str = Field(max_length=1000)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    tag: str | None = Field(default=None, max_length=64)


class ExportEstimateIn(BaseModel):
    run: str = Field(max_length=200)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    tag: str | None = Field(default=None, max_length=64)
    crop_square: StrictBool = False


class CombinedEstimateIn(BaseModel):
    """Several searches as one dataset: everything they keep, whatever its confidence."""

    runs: list[str]  # the names of their run folders; how many is checked in load_runs, in words for the user
    # leave out what the user removed from one of these searches while another still keeps it
    leave_out_removed: StrictBool = False
    crop_square: StrictBool = False


class CombinedStartIn(ExportOptions):
    runs: list[str]
    leave_out_removed: StrictBool = False
    target: str = Field(max_length=1000)


def estimate_seconds(total: int, crop_square: bool) -> int:
    return int(round(total * (SECONDS_PER_IMAGE + (SECONDS_PER_IMAGE_CROP if crop_square else 0.0))))


def load_saved_settings(path: Path) -> SavedSettings:
    """The saved options; defaults when the file is missing or unreadable, and the default for any one value
    that is not valid (a hand-edited file never stops the page)."""
    current = SavedSettings().model_dump()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return SavedSettings()
    if not isinstance(raw, dict):
        return SavedSettings()
    for key in SavedSettings.model_fields:
        if key not in raw:
            continue
        try:
            SavedSettings.model_validate({**current, key: raw[key]})
        except ValidationError:
            continue
        current[key] = raw[key]
    return SavedSettings.model_validate(current)


_SETTINGS_LOCK = threading.Lock()


def save_settings(path: Path, value: SavedSettings) -> None:
    """Atomic: written beside the file and renamed over it (retried: on Windows a reader can hold it for a moment)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _SETTINGS_LOCK:  # two saves at once would share the .part file
        tmp = path.with_name(path.name + ".part")
        try:
            tmp.write_bytes(json_bytes(value.model_dump(), indent=2))
            replace_retrying(tmp, path)
        except BaseException:
            _unlink_quietly(tmp)
            raise


# ---- which pictures, and where they go -----------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    file: str  # the file's name in the run folder
    path: Path | None  # its real path (inside the run folder); None: missing, or a link leaving the folder
    stem: str  # the exported files' name without extension, unique in this export
    ident: tuple[int, int] | None = None  # (device, file id) of `path` when it was checked: the read must find the same file
    run: str = ""  # the name of its run folder


def shown_matches(st: RunStorage, min_confidence: float, tag: str | None = None) -> list[str]:
    """The file names the run's zip download (RunStorage.iter_zip) would hold, each once: visible matches
    (nothing hidden behind a larger copy, nothing the user removed) that reach min_confidence, for `tag`'s description
    only when given. RemovedError when the list of removed pictures cannot be used: never more than the user kept.
    Written out here again, as the zip's choice is made inside its generator; tests hold the two together."""
    removed = st.removed.usable()
    doc = st.view()
    several = len(run_tags(doc)) > 1
    whole = several and tag is None and doc.get("mode") == "all"
    out: list[str] = []
    for e in doc["matches"]:
        if not is_visible(e) or e["file"] in removed:
            continue
        top = e.get("confidence")
        if whole and not (isinstance(top, (int, float)) and top >= min_confidence):
            continue
        if several:
            tags = e.get("tags") if isinstance(e.get("tags"), dict) else {}
            keep = any(
                (tag is None or tid == tag)
                and isinstance(tid, str) and TAG_ID_RE.fullmatch(tid)
                and isinstance(r, dict) and r.get("passed")
                and (whole or isinstance(r.get("confidence"), (int, float)) and r["confidence"] >= min_confidence)
                for tid, r in tags.items()
            )
        else:
            keep = isinstance(top, (int, float)) and top >= min_confidence
        if keep and isinstance(e.get("file"), str):
            out.append(e["file"])
    return out


def _clean_stem(name: str) -> str:
    stem = Path(name).stem.strip(" .") or "image"
    stem = "".join(ch for ch in stem if ch.isprintable() and ch not in '<>:"/\\|?*')[:STEM_MAX].strip(" .") or "image"
    return f"_{stem}" if stem.lower() in _RESERVED else stem


def unique_stems(names: list[str]) -> list[str]:
    """One stem per file name, none twice (compared without case, as Windows does): a.jpg and a.webp must not
    both become a.png / a.txt."""
    used: set[str] = set()
    out: list[str] = []
    for name in names:
        base = _clean_stem(name)
        stem, n = base, 1
        while stem.lower() in used:
            n += 1
            stem = f"{base}_{n}"
        used.add(stem.lower())
        out.append(stem)
    return out


def select_items(st: RunStorage, min_confidence: float, tag: str | None) -> list[Item]:
    names = shown_matches(st, min_confidence, tag)
    stems = unique_stems(names)
    items = []
    for name, stem in zip(names, stems):
        # None: not one of the run's files, or a link leaving the folder; counted as failed, never read
        path = st.file_path(name)
        items.append(Item(name, path, stem, _ident(path), st.folder.name))
    return items


def _run_folder(output_dir: Path, name: str) -> Path:
    """The real path of a run folder under output_dir. HTTPException 404 for a name that is not one."""
    if not RUN_FOLDER_RE.fullmatch(name) or name.strip(".") == "":
        raise HTTPException(404, "no such run folder")
    real = contained(output_dir / name, output_dir)
    if real is None:
        raise HTTPException(404, "no such run folder")
    return real


def load_run(output_dir: Path, name: str) -> RunStorage:
    """A run folder under output_dir by its name, read from its matches.json (as the history routes do, but
    not through their cache). HTTPException 404 / 500."""
    _run_folder(output_dir, name)
    try:
        return RunStorage.load(output_dir / name)
    except FileNotFoundError:
        raise HTTPException(404, "no such run folder")
    except (OSError, ValueError) as e:
        raise HTTPException(500, f"could not read matches.json: {e}")


def _folder_key(folder: Path | str) -> str:
    """The same for every way to write one folder's path (letter case on Windows, a link)."""
    return os.path.normcase(os.path.realpath(folder))


# ---- several searches as one dataset -------------------------------------------------------------------


def load_runs(output_dir: Path, names: list[str], going: list[Path]) -> list[RunStorage]:
    """The searches to make one dataset of, each once however its name is written, in the order given. `going`: the
    folders of searches still running. HTTPException: a name that is no search 404, an unreadable one 500, fewer than
    two searches or too many 422, one still running 409."""
    if len(names) > MAX_SEARCHES:
        raise HTTPException(422, f"At most {MAX_SEARCHES} searches can be exported as one dataset.")
    root = Path(os.path.realpath(output_dir))
    found: dict[str, str] = {}
    for name in names:
        try:
            real = _run_folder(output_dir, name)
        except HTTPException as e:
            raise HTTPException(e.status_code, f"{_sayable(name)}: {e.detail}")
        # Its real name, not the one asked for: "RUN1" and "run1" are one folder on Windows, and are named alike in the
        # record and the links.
        found.setdefault(_folder_key(real), real.name if real.parent == root else name)
    if len(found) < 2:
        raise HTTPException(422, "Pick at least two different searches.")
    running = {_folder_key(folder) for folder in going}
    for key, name in found.items():
        if key in running:
            raise HTTPException(409, f"{_sayable(name)} is still running. Export it when it has finished.")
    out = []
    for name in found.values():
        try:
            out.append(load_run(output_dir, name))
        except HTTPException as e:
            raise HTTPException(e.status_code, f"{_sayable(name)}: {e.detail}")
    return out


def _sayable(name: str) -> str:
    """A name fit for an error message: half an emoji could not be sent, and the answer would be a bare 500."""
    return name[:200].encode("utf-8", "replace").decode("utf-8")


@dataclass
class Chosen:
    """What several searches hold, before the repeats are looked for."""

    storages: list[RunStorage]
    pictures: list[Picture]  # every picture they keep, search by search
    removed: list[Picture]  # the ones the user removed, with the smaller copies hidden behind them


def choose(storages: list[RunStorage]) -> Chosen:
    """Reads nothing but matches.json's entries, but looks at files on disk: blocking. RemovedError, naming the search,
    when a list of removed pictures cannot be used."""
    out = Chosen(storages, [], [])
    for st in storages:
        try:
            shown, gone = shown_matches(st, 0.0), st.removed.usable()
        except RemovedError as e:
            raise RemovedError(e.status, f"{st.folder.name}: {e.message}")
        # by file name: one that a hand-edited matches.json lists twice is one picture
        out.pictures += {p.file: p for p in pictures_of(st, shown)}.values()
        if gone:
            out.removed += pictures_of(st, removed_closure(st.entries_copy(), gone))
    return out


@dataclass
class LeftOut:
    """A picture that was known to be left out before the export began."""

    run: str
    file: str
    reason: str  # "duplicate" or "removed"
    kept: Item | None = None  # the copy that stands for a duplicate


@dataclass
class Picked:
    """What goes into the dataset. Worked out from fingerprints, so it can change while some are not known yet."""

    pictures: list[Picture]
    copies: list[list[Picture]]  # of each of `pictures`, the ones it stands for
    removed_elsewhere: int  # pictures removed from one search and kept in another: among `pictures`, or left out
    removed: list[Picture]  # those of them that are left out, with their copies

    @property
    def duplicates(self) -> int:
        return sum(len(c) for c in self.copies)


def pick(chosen: Chosen, leave_out_removed: bool) -> Picked:
    pictures = chosen.pictures
    groups = group_copies(pictures)
    twofold = removed_elsewhere(pictures, groups, chosen.removed)
    out = Picked([], [], len(twofold), [])
    for i, copies in groups.items():
        if leave_out_removed and i in twofold:
            out.removed += [pictures[i], *(pictures[k] for k in copies)]
        else:
            out.pictures.append(pictures[i])
            out.copies.append([pictures[k] for k in copies])
    return out


def items_of(chosen: Chosen, picked: Picked) -> tuple[list[Item], list[LeftOut]]:
    """(the pictures to export, their names unique over all searches; the ones left out). Looks at every file:
    blocking."""
    by_run = {st.folder.name: st for st in chosen.storages}
    items, left_out = [], []
    stems = unique_stems([p.file for p in picked.pictures])
    for p, copies, stem in zip(picked.pictures, picked.copies, stems):
        path = by_run[p.run].file_path(p.file)
        item = Item(p.file, path, stem, _ident(path), p.run)
        items.append(item)
        left_out += [LeftOut(c.run, c.file, "duplicate", item) for c in copies]
    return items, left_out + [LeftOut(p.run, p.file, "removed") for p in picked.removed]


# ---- where each picture came from ----------------------------------------------------------------------


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _number(value: object) -> int | float | None:
    """A number a JSON file can hold; matches.json may be edited by hand."""
    return value if type(value) is int or (type(value) is float and math.isfinite(value)) else None


def search_info(st: RunStorage) -> dict[str, Any]:
    return {
        "folder": st.folder.name, "start_url": _text(st.meta.get("start_url")),  # (a folder scan's is its folder)
        "started": _text(st.meta.get("started")),
        "descriptions": [{"id": t["id"], "prompt": _text(t.get("prompt"))} for t in run_tags(st.meta)],
    }


def sources_of(storages: list[RunStorage], items: list[Item]) -> dict[str, dict[str, Any]]:
    """Item.stem -> what the record says about the picture's source."""
    out = {}
    entries = {(st.folder.name, e["file"]): (st, e) for st in storages for e in st.entries_copy()}
    for item in items:
        st, e = entries[item.run, item.file]
        tags = entry_tags(e, st.meta)
        out[item.stem] = {
            "search": item.run, "source_file": item.file, "url": _text(e.get("url")), "page": _text(e.get("page")),
            "sha256": _text(e.get("sha256")), "confidence": _number(e.get("confidence")),
            "width": _number(e.get("width")), "height": _number(e.get("height")),
            "descriptions": [tid for tid, r in tags.items() if isinstance(r, dict) and r.get("passed")],
        }
    return out


# ---- the target folder ---------------------------------------------------------------------------------


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def check_target(raw: str, forbidden: list[Path]) -> tuple[Path, bool]:
    """(the folder to write into, whether it is there already). Changes nothing. Refused (HTTPException): not
    absolute, a drive root, inside the app's own folders, not a folder, not empty, or missing with its parent.
    Touches the disk: call it in a worker thread."""
    text = raw.strip()
    if not text:
        raise HTTPException(422, "Pick a folder to export into.")
    given = Path(text)
    if not given.is_absolute():
        raise HTTPException(422, "The folder must be a full path (such as D:\\datasets\\red).")
    try:
        target = given.resolve()
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(422, f"That folder path cannot be used: {e}")
    if target == Path(target.anchor) or target.parent == target:
        raise HTTPException(422, "Pick a folder, not a whole drive.")
    for root in forbidden:
        if _inside(target, root):
            raise HTTPException(422, "Pick a folder outside the crawler's own folders (its output, sign-ins and program).")
    try:
        exists, is_dir, has_parent = target.exists(), target.is_dir(), target.parent.is_dir()
    except OSError as e:  # no permission to look there, or a name that is too long
        raise HTTPException(422, f"That folder cannot be used: {e}")
    if exists:
        if not is_dir:
            raise HTTPException(422, "That path is a file, not a folder.")
        try:
            if next(target.iterdir(), None) is not None:
                raise HTTPException(409, "Pick an empty folder.")
        except OSError as e:
            raise HTTPException(422, f"That folder cannot be read: {e}")
        return target, True
    if not has_parent:
        raise HTTPException(422, "The folder's parent does not exist.")
    return target, False


def prepare_target(raw: str, forbidden: list[Path]) -> Path:
    """The folder to write into, checked (check_target) and created when it is missing. Blocking."""
    target, there = check_target(raw, forbidden)
    if there:
        return target
    try:
        target.mkdir()
    except FileExistsError:
        raise HTTPException(409, "Pick an empty folder.")
    except OSError as e:
        raise HTTPException(422, f"That folder cannot be created: {e}")
    return target


def this_pc_only(request: Request) -> bool:
    """True for a request from this computer itself (server.request_is_local: a loopback client address, a loopback
    Host name, and none of the proxy or tunnel headers), the same rule as the sign-in routes."""
    from .server import request_is_local  # here: server imports this module

    return request_is_local(request)


# ---- one picture ---------------------------------------------------------------------------------------


class _Undecodable(Exception):
    pass


def inspect_image(data: bytes) -> tuple[int, int, bool]:
    """(width, height as shown upright, whether EXIF asks for a rotation or flip). Reads the header only."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            try:
                orientation = int(im.getexif().get(_ORIENTATION, 1))
            except Exception:  # noqa: BLE001 - damaged EXIF (SyntaxError, struct.error, ...): shown as it is
                orientation = 1
    except Exception as e:  # noqa: BLE001 - PIL raises many kinds (a decompression bomb among them)
        raise _Undecodable(type(e).__name__) from e
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    return w, h, 2 <= orientation <= 8


def crop_rect(w: int, h: int, box: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    """The square crop (left, top, right, bottom): its side is the short side, centred on the box's centre and
    kept inside the picture; the picture's centre when there is no box."""
    side = min(w, h)
    cx, cy = (w / 2, h / 2) if box is None else ((box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h)
    left = min(max(0, round(cx - side / 2)), w - side)
    top = min(max(0, round(cy - side / 2)), h - side)
    return left, top, left + side, top + side


def output_long_edge(w: int, h: int, crop: bool) -> int:
    return min(w, h) if crop else max(w, h)


def needs_rewrite(w: int, h: int, rotated: bool, crop: bool, resize: int | None) -> bool:
    """False when the exported picture would be the original unchanged (so its bytes are copied as they are)."""
    if rotated or (crop and w != h):
        return True
    return resize is not None and output_long_edge(w, h, crop) > resize


def _normal_mode(img: Image.Image) -> Image.Image:
    if img.mode in ("L", "LA", "RGB", "RGBA"):
        return img
    if img.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        return _to_8bit(img)
    if img.mode == "1":
        return img.convert("L")
    if img.mode in ("P", "PA", "RGBa", "La") or "transparency" in img.info:
        return img.convert("RGBA")
    return img.convert("RGB")


def render_image(
    data: bytes, crop: bool, box: tuple[float, float, float, float] | None, resize: int | None
) -> tuple[bytes, str]:
    """(the new file's bytes, its extension): the picture turned upright by its EXIF, cropped square when asked,
    shrunk to `resize` on its long edge when bigger (never enlarged). JPEG stays JPEG (quality 95), anything
    else becomes PNG. The colour profile is kept; EXIF and other metadata are dropped."""
    with Image.open(io.BytesIO(data)) as src:
        src.seek(0)  # the first frame of an animated picture
        src.load()
        fmt = src.format
        # a profile is kept only when the pixels stay in its colour space: a CMYK (or YCbCr, LAB) picture becomes
        # RGB below, and RGB pixels tagged with a CMYK profile show wrong colours
        icc = src.info.get("icc_profile") if src.mode not in ("CMYK", "YCbCr", "LAB", "HSV") else None
        try:
            ImageOps.exif_transpose(src, in_place=True)
        except Exception:  # noqa: BLE001 - damaged EXIF: when only rewriting it failed, the pixels are turned already
            pass
        img = src  # not a copy: that would double the memory
    del src  # so the steps below free the decoded picture once they replace it
    img = _normal_mode(img)
    if crop and img.width != img.height:
        img = img.crop(crop_rect(img.width, img.height, box))
    if resize is not None and max(img.size) > resize:
        scale = resize / max(img.size)
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.LANCZOS, reducing_gap=3.0,
        )
    buf = io.BytesIO()
    extra = {"icc_profile": icc} if icc else {}
    if fmt in ("JPEG", "MPO"):  # MPO: a JPEG with a second picture in it, as many phones and cameras save
        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=JPEG_QUALITY, **extra)
        return buf.getvalue(), ".jpg"
    img.save(buf, format="PNG", **extra)
    return buf.getvalue(), ".png"


def caption_text(trigger: str, caption: str) -> str:
    trigger = " ".join(trigger.split())
    return f"{trigger}, {caption}" if trigger else caption


def write_pair(target: Path, stem: str, ext: str, image: bytes, text: str) -> None:
    """Writes `<stem><ext>` and `<stem>.txt`, each created exclusively (a file already there is never touched:
    FileExistsError). When the caption file fails, the picture this call just wrote is removed again."""
    img_path = target / f"{stem}{ext}"
    _write_new(img_path, image)
    try:
        _write_new(target / f"{stem}.txt", text.encode("utf-8", "replace"))
    except BaseException:
        _remove(img_path)  # a picture without its caption is not left behind
        raise


def _write_new(path: Path, data: bytes) -> None:
    f = open(path, "xb")  # FileExistsError here: nothing of ours to clean up
    try:
        with f:  # a full disk may only show when the file is closed
            f.write(data)
    except BaseException:
        _remove(path)
        raise


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _remove_empty(folder: Path) -> None:
    """Takes back a folder this export just made. rmdir only removes an empty one."""
    with suppress(OSError):
        folder.rmdir()


# ---- the job -------------------------------------------------------------------------------------------


ACTIVE = ("preparing", "running")  # the statuses of an export that has not ended
_REASONS = ("small", "refused", "failed")  # why a picture that was tried is not in the dataset


@dataclass
class Job:
    id: str
    run: str
    target: Path
    items: list[Item]
    options: ExportOptions
    prompt: str
    estimate_s: int
    status: str = "running"  # preparing (several searches: looking for repeats), running, done, cancelled, failed
    done: int = 0
    written: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_REASONS, 0))
    message: str = ""
    cancel_requested: bool = False
    task: asyncio.Task | None = None
    writes: set[asyncio.Future] = field(default_factory=set)  # picture writes in progress
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    # 1.20.0: several searches as one dataset; an export of one search leaves these as they are here.
    runs: list[str] = field(default_factory=list)  # the names of the run folders (`run` is "" then)
    has_target: bool = True  # False: `target` is not made yet, so nothing can be written to it
    duplicates: int = 0  # copies left out, each standing behind a larger (or equal) one
    removed_elsewhere: int = 0  # pictures the user removed from one of the searches that another still keeps
    leave_out_removed: bool = False  # those are left out
    prepared: int = 0  # older pictures looked at while preparing, of `to_prepare`
    to_prepare: int = 0
    left_out: list[LeftOut] = field(default_factory=list)
    # what became of each picture, by Item.stem: the name of its file in the dataset, or why it is not there
    files: dict[str, str] = field(default_factory=dict)
    missed: dict[str, str] = field(default_factory=dict)
    searches: list[dict[str, Any]] = field(default_factory=list)  # for the record, and only when one is asked for
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)  # Item.stem -> where it came from
    notes: list[str] = field(default_factory=list)  # added to the last message

    def miss(self, item: Item, reason: str) -> None:
        self.skipped[reason] += 1
        self.missed[item.stem] = reason

    def left_out_rows(self) -> Iterator[dict[str, Any]]:
        """Every picture that was chosen and is not in the dataset, as the record lists it."""
        for item in self.items:
            if item.stem in self.missed:
                yield {"search": item.run, "source_file": item.file, "reason": self.missed[item.stem], "kept_as": None}
        for x in self.left_out:
            kept = None if x.kept is None else {
                "search": x.kept.run, "source_file": x.kept.file, "file": self.files.get(x.kept.stem)}
            yield {"search": x.run, "source_file": x.file, "reason": x.reason, "kept_as": kept}

    def view(self) -> dict[str, Any]:
        end = self.finished if self.finished is not None else time.monotonic()
        return {
            "id": self.id,
            "run": self.run,
            "target": str(self.target),
            "status": self.status,
            "done": self.done,
            "total": len(self.items),
            "written": self.written,
            "skipped": dict(self.skipped),
            "message": self.message,
            "estimate_s": self.estimate_s,
            "elapsed_s": round(end - self.started, 1),
            "runs": self.runs or [self.run],
            "duplicates": self.duplicates,
            "removed_elsewhere": self.removed_elsewhere,
            "leave_out_removed": self.leave_out_removed,
            "prepared": self.prepared,
            "to_prepare": self.to_prepare,
            "left_out": len(self.missed) + len(self.left_out),
        }


def _ident(path: Path | None) -> tuple[int, int] | None:
    if path is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _read_still_inside(path: Path, ident: tuple[int, int] | None = None) -> bytes:
    """The file's bytes, from the very file the run folder check found: `path` is the real path that check gave and
    `ident` that file's (device, file id) then. The file is opened first and the open handle compared, so a file (or a
    folder above it) swapped for a link to somewhere else, even at the last moment, is refused, never read."""
    if ident is None:  # it could not be looked at when the export started: never read unchecked
        raise OSError("the file could not be checked when the export started")
    if Path(os.path.realpath(path)) != path:
        raise OSError("the file changed into a link since the export started")
    with open(path, "rb") as f:
        st = os.fstat(f.fileno())
        if (st.st_dev, st.st_ino) != ident:
            raise OSError("the file was replaced since the export started")
        return f.read()


class _DiskFull(Exception):
    pass


def _is_disk_full(e: OSError) -> bool:
    full = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
    return e.errno in full or getattr(e, "winerror", None) in (39, 112)


async def _export_one(job: Job, item: Item, svc: Any) -> None:
    """One picture. Counts into the job; raises only ModelServerDown and _DiskFull (the whole export stops)
    and CancelledError."""
    opts = job.options
    if item.path is None:
        job.miss(item, "failed")
        return
    try:
        data = await asyncio.to_thread(_read_still_inside, item.path, item.ident)
        w, h, rotated = await asyncio.to_thread(inspect_image, data)
        if min(w, h) < opts.min_side:
            job.miss(item, "small")
            return
        image = ImageInput(id=item.stem, data=data, shared={})  # prepared once for the caption and the box
        caption = await svc.caption(image, job.prompt)
        if not caption:
            job.miss(item, "refused")  # the model refused, or said nothing: no caption, so no picture either
            return
        box = None
        if opts.crop_square and w != h:
            try:
                box = await svc.subject_box(image)
            except ModelServerDown:
                raise
            except Exception:  # noqa: BLE001 - no box is not fatal: the crop falls back to the centre
                box = None
        if (
            needs_rewrite(w, h, rotated, opts.crop_square, opts.resize_long_edge)
            or item.path.suffix.lower() in _NOT_TRAINABLE
        ):
            out, ext = await asyncio.to_thread(render_image, data, opts.crop_square, box, opts.resize_long_edge)
        else:
            out, ext = data, item.path.suffix  # the original's bytes, as they are

        async def store() -> None:
            await asyncio.to_thread(write_pair, job.target, item.stem, ext, out, caption_text(opts.trigger, caption))
            # counted here, not after the wait below: a cancel ends that wait, but not the write
            job.written += 1
            job.files[item.stem] = f"{item.stem}{ext}"

        # shielded and tracked: a cancel (app shutdown) waits for a write in progress instead of leaving a
        # thread writing after the export says it stopped
        write = asyncio.ensure_future(store())
        job.writes.add(write)
        write.add_done_callback(job.writes.discard)
        try:
            await asyncio.shield(write)
        except OSError as e:
            if _is_disk_full(e):
                raise _DiskFull() from e
            raise
    except (ModelServerDown, _DiskFull, asyncio.CancelledError):
        raise
    except Exception as e:  # noqa: BLE001 - one bad picture is counted, never fatal
        log.warning("export: a picture failed: %s", type(e).__name__)  # no file names, no captions in the log
        job.miss(item, "failed")


async def _export_all(job: Job, svc: Any) -> tuple[str, str]:
    """Every picture of the job; (how it ended, the message)."""
    pending = list(reversed(job.items))
    fatal: list[str] = []

    async def worker() -> None:
        while pending and not job.cancel_requested and not fatal:
            item = pending.pop()
            try:
                await _export_one(job, item, svc)
            except ModelServerDown:
                fatal.append("The model server is down. Start it and export again into a new empty folder.")
                return
            except _DiskFull:  # every further picture would cost a caption and fail too
                fatal.append("The disk of the dataset folder is full. Free some space and export again into a new "
                             "empty folder.")
                job.miss(item, "failed")
            job.done += 1

    try:
        await asyncio.gather(*(worker() for _ in range(EXPORT_PARALLEL)))
    except Exception as e:  # noqa: BLE001
        log.exception("export failed")
        fatal.append(f"The export stopped: {type(e).__name__}")
    s = job.skipped
    counts = f"{job.written} written, {s['small']} too small, {s['refused']} without a caption, {s['failed']} failed."
    if fatal:
        return "failed", f"{fatal[0]} {counts}"
    if job.cancel_requested:
        return "cancelled", f"Cancelled. {counts}"
    return "done", counts


def _several(n: int, one: str, more: str) -> str:
    return one if n == 1 else more.format(n=n)


async def _prepare(
    job: Job, chosen: Chosen, raw_target: str, forbidden: list[Path], settings: AppSettings, svc: Any
) -> str:
    """Several searches: finds the repeats, then makes the target folder and fills in the job. Why there is nothing to
    export, "" when there is (or the export was cancelled: then `has_target` is still False)."""
    gate = getattr(svc, "decode_gate", None)

    async def go() -> bool:
        return not job.cancel_requested

    def progress(done: int, total: int) -> None:
        job.prepared, job.to_prepare = done, total
        if not job.cancel_requested:
            job.message = f"Looking for repeats: {done} of {total} older pictures"

    problem = await fill_prints(
        chosen.pictures + chosen.removed, prints_path(settings), ByteBudget(settings.max_inflight_mb * 1024 * 1024),
        lambda data: make_print(data, gate), go, progress,
    )
    if problem:
        job.notes.append("What was worked out about older pictures could not be kept, so the next export does it "
                         f"again: {problem}.")
    if job.cancel_requested:
        return ""

    def work() -> tuple[Picked, list[Item], list[LeftOut], dict[str, dict[str, Any]]]:
        picked = pick(chosen, job.leave_out_removed)
        items, left_out = items_of(chosen, picked)
        return picked, items, left_out, sources_of(chosen.storages, items) if job.options.record_sources else {}

    picked, items, left_out, sources = await asyncio.to_thread(work)
    if job.cancel_requested:
        return ""
    if items:

        def make_target() -> tuple[Path, bool]:  # checked again: it may have been filled meanwhile
            there = check_target(raw_target, forbidden)[1]
            return prepare_target(raw_target, forbidden), not there

        try:
            job.target, made = await asyncio.to_thread(make_target)
        except HTTPException as e:
            return str(e.detail)
        if job.cancel_requested:  # pressed meanwhile (a slow drive), and answered with "nothing is written"
            if made:
                await asyncio.to_thread(_remove_empty, job.target)
            return ""
    job.items, job.left_out, job.sources = items, left_out, sources
    job.duplicates, job.removed_elsewhere = picked.duplicates, picked.removed_elsewhere
    if not items:
        return "You removed every picture of these searches from one of them, so there is nothing to export."
    job.estimate_s = estimate_seconds(len(items), job.options.crop_square)
    if job.duplicates:
        job.notes.append(_several(job.duplicates, "1 repeat left out.", "{n} repeats left out."))
    if job.removed_elsewhere and job.leave_out_removed:
        job.notes.append(_several(
            job.removed_elsewhere, "1 picture you removed from one of these searches was left out.",
            "{n} pictures you removed from one of these searches were left out."))
    elif job.removed_elsewhere:
        job.notes.append(_several(
            job.removed_elsewhere, "1 picture you removed from one of these searches is still kept in another.",
            "{n} pictures you removed from one of these searches are still kept in another."))
    if not job.cancel_requested:
        job.message = ""
    job.has_target, job.status = True, "running"
    return ""


def record_doc(job: Job, status: str) -> dict[str, Any]:
    return {
        "version": RECORD_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": status,
        "duplicates_left_out": job.duplicates,
        "searches": job.searches,
        "pictures": [
            {"file": job.files[i.stem], "caption_file": f"{i.stem}.txt", **job.sources[i.stem]}
            for i in job.items if i.stem in job.files
        ],
        "left_out": list(job.left_out_rows()),
    }


def _write_record(job: Job, status: str) -> str:
    """Writes dataset-sources.json, never over a file that is there; what went wrong, "" when nothing did. The pictures
    are written and stay, whatever happens here."""
    try:
        _write_new(job.target / RECORD_FILE, json_bytes(record_doc(job, status), indent=2))
    except FileExistsError:
        return f"{RECORD_FILE} was not written: a file with that name is there already."
    except Exception as e:  # noqa: BLE001
        log.warning("export: the record file could not be written: %s", type(e).__name__)
        return f"{RECORD_FILE} could not be written: {getattr(e, 'strerror', None) or type(e).__name__}."
    return ""


async def _finish(job: Job, status: str, message: str) -> None:
    """The end of the job, whichever way. Its status changes last: a page that sees it finds everything in place."""
    if job.has_target:
        for item in job.items:
            if item.stem not in job.files and item.stem not in job.missed:
                job.missed[item.stem] = "not_reached"
    stopped = False
    if job.has_target and job.options.record_sources:
        write = asyncio.ensure_future(asyncio.to_thread(_write_record, job, status))
        while not write.done():
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:  # the app stops: not before the file is whole
                stopped = True
        if problem := write.result():
            job.notes.append(problem)
        job.sources = {}  # only the record needs them
    job.message = " ".join([message, *job.notes])
    job.finished = time.monotonic()
    job.status = status
    if stopped:
        raise asyncio.CancelledError


async def _run_job(job: Job, svc: Any, prepare: Callable[[], Awaitable[str]] | None = None) -> None:
    """`prepare`: what has to happen first (_prepare), while the job's status is "preparing"."""
    try:
        why = await prepare() if prepare is not None else ""
        prepare = None  # it holds the lists of every search
        if why:
            status, message = "failed", f"{why} Nothing was written."
        elif not job.has_target:
            status, message = "cancelled", "Cancelled. Nothing was written."
        else:
            status, message = await _export_all(job, svc)
    except asyncio.CancelledError:
        if job.writes:  # let the writes in progress finish, so nothing appears after the export stopped
            await asyncio.gather(*list(job.writes), return_exceptions=True)
        await _finish(job, "cancelled", "The app is shutting down.")
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("export failed")
        status, message = "failed", f"The export stopped: {type(e).__name__}. Nothing was written."
    await _finish(job, status, message)


def register_export_routes(app: Any, settings: AppSettings) -> None:
    """Adds the training-export routes to `app`."""
    jobs: dict[str, Job] = {}
    state = {"starting": False}
    forbidden = [Path(settings.output_dir).resolve(), Path(REPO_ROOT).resolve(), Path(settings.sessions_dir).resolve()]

    def running() -> Job | None:
        return next((j for j in jobs.values() if j.status in ACTIVE), None)

    def _trim() -> None:
        done = [j for j in jobs.values() if j.status not in ACTIVE]
        for j in done[: max(0, len(done) - KEEP_JOBS)]:
            jobs.pop(j.id, None)

    # an export still running when the app stops is cancelled with the app's other tasks
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(a: Any):
        async with inner(a) as value:
            try:
                yield value
            finally:
                tasks = [j.task for j in jobs.values() if j.task is not None and not j.task.done()]
                for t in tasks:
                    t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

    app.router.lifespan_context = lifespan

    def _load(name: str, tag: str | None) -> RunStorage:
        st = load_run(settings.output_dir, name)
        if tag is not None and (not TAG_ID_RE.fullmatch(tag) or tag not in st.tag_ids()):
            raise HTTPException(422, "that search has no description with this tag name")
        return st

    @app.post("/api/export/estimate")
    async def export_estimate(body: ExportEstimateIn):
        # As many as export_start's select_items gives, without looking up every file on disk.
        total = await asyncio.to_thread(
            lambda: len(shown_matches(_load(body.run, body.tag), body.min_confidence, body.tag))
        )
        return {"total": total, "estimate_s": estimate_seconds(total, body.crop_square)}

    @app.post("/api/history/{name}/export-dataset")
    async def export_start(name: str, body: ExportStartIn, request: Request):
        if not this_pc_only(request):
            raise HTTPException(403, "Exporting writes to this computer's disks: do it from this computer.")
        if running() is not None or state["starting"]:
            raise HTTPException(409, "An export is already running.")
        state["starting"] = True
        try:
            st = await asyncio.to_thread(_load, name, body.tag)
            items = await asyncio.to_thread(select_items, st, body.min_confidence, body.tag)
            if not items:
                raise HTTPException(422, "No pictures match that confidence and description.")
            target = await asyncio.to_thread(prepare_target, body.target, forbidden)
            svc = request.app.state.manager.svc
            options = ExportOptions(**body.model_dump(include=set(ExportOptions.model_fields)))
            job = Job(
                id=uuid.uuid4().hex[:12], run=name, target=target, items=items, options=options,
                prompt=options.caption_prompt.strip() or CAPTION_PROMPT,
                estimate_s=estimate_seconds(len(items), options.crop_square),
            )
            if options.record_sources:
                job.searches, job.sources = [search_info(st)], await asyncio.to_thread(sources_of, [st], items)
            jobs[job.id] = job
            job.task = asyncio.create_task(_run_job(job, svc))
            _trim()
        finally:
            state["starting"] = False
        return {"id": job.id, "total": len(items), "estimate_s": job.estimate_s}

    def _going(request: Request) -> list[Path]:
        return [r.storage.folder for r in request.app.state.manager.runs.values() if r.storage and not r.finished]

    @app.post("/api/export-datasets/estimate")
    async def export_datasets_estimate(body: CombinedEstimateIn, request: Request):
        """What export_datasets_start would export, as far as that can be told without decoding a picture: `unchecked`
        older ones are compared by their content only, and may still turn out to be copies."""
        going = _going(request)

        def work() -> tuple[Picked, int]:
            chosen = choose(load_runs(settings.output_dir, body.runs, going))
            unchecked = use_known_prints(chosen.pictures + chosen.removed, prints_path(settings))
            return pick(chosen, body.leave_out_removed), unchecked

        picked, unchecked = await asyncio.to_thread(work)
        total = len(picked.pictures)
        return {"total": total, "duplicates": picked.duplicates, "removed_elsewhere": picked.removed_elsewhere,
                "unchecked": unchecked, "estimate_s": estimate_seconds(total, body.crop_square)}

    @app.post("/api/export-datasets")
    async def export_datasets_start(body: CombinedStartIn, request: Request):
        """Starts one dataset from several searches. Everything that can be refused at once is refused here; the repeats
        are looked for by the job (_prepare)."""
        if not this_pc_only(request):
            raise HTTPException(403, "Exporting writes to this computer's disks: do it from this computer.")
        if running() is not None or state["starting"]:
            raise HTTPException(409, "An export is already running.")
        state["starting"] = True
        try:
            going = _going(request)
            chosen = await asyncio.to_thread(lambda: choose(load_runs(settings.output_dir, body.runs, going)))
            if not chosen.pictures:
                raise HTTPException(422, "These searches kept no pictures.")
            target, _ = await asyncio.to_thread(check_target, body.target, forbidden)
            svc = request.app.state.manager.svc
            options = ExportOptions(**body.model_dump(include=set(ExportOptions.model_fields)))
            job = Job(
                id=uuid.uuid4().hex[:12], run="", target=target, items=[], options=options,
                prompt=options.caption_prompt.strip() or CAPTION_PROMPT,
                estimate_s=estimate_seconds(len(chosen.pictures), options.crop_square),  # at most; exact once prepared
                status="preparing", message="Looking for repeats", has_target=False,
                runs=[st.folder.name for st in chosen.storages], leave_out_removed=body.leave_out_removed,
            )
            if options.record_sources:
                job.searches = [search_info(st) for st in chosen.storages]
            jobs[job.id] = job
            job.task = asyncio.create_task(
                _run_job(job, svc, lambda: _prepare(job, chosen, body.target, forbidden, settings, svc)))
            _trim()
        finally:
            state["starting"] = False
        return job.view()

    @app.get("/api/export-running")
    async def export_running():
        """The export that is running, if any: a page opened (or reloaded) meanwhile can follow and cancel it."""
        job = running()
        return {"export": job.view() if job is not None else None}

    @app.get("/api/export/{export_id}")
    async def export_progress(export_id: str):
        job = jobs.get(export_id)
        if job is None:
            raise HTTPException(404, "no such export")
        return job.view()

    @app.get("/api/export/{export_id}/left-out")
    async def export_left_out(export_id: str):
        """The first MAX_LEFT_OUT pictures that were chosen and left out, as the record lists them, each with the
        address of its file; `total` counts all. Also without a record."""
        job = jobs.get(export_id)
        if job is None:
            raise HTTPException(404, "no such export")

        def linked(d: dict[str, Any]) -> dict[str, Any]:
            try:
                link = f"/api/history/{quote(d['search'], safe='')}/files/{quote(d['source_file'], safe='')}"
            except UnicodeEncodeError:  # half an emoji in the name has no address
                link = None
            return {**d, "link": link}

        rows = [linked({**row, "kept_as": row["kept_as"] and linked(row["kept_as"])})
                for row in islice(job.left_out_rows(), MAX_LEFT_OUT)]
        return {"total": len(job.missed) + len(job.left_out), "pictures": rows}

    @app.post("/api/export/{export_id}/cancel")
    async def export_cancel(export_id: str, request: Request):
        if not this_pc_only(request):
            raise HTTPException(403, "Do this from the computer the export runs on.")
        job = jobs.get(export_id)
        if job is None:
            raise HTTPException(404, "no such export")
        if job.status == "preparing":
            job.cancel_requested = True
            job.message = "Cancelling: nothing is written."
        elif job.status == "running":
            job.cancel_requested = True  # the pictures in progress finish; files already written stay
            job.message = "Cancelling: the pictures in progress finish, files already written stay."
        return job.view()

    @app.get("/api/export-settings")
    async def export_settings_get():
        saved = await asyncio.to_thread(load_saved_settings, settings.export_settings_path)
        return {**saved.model_dump(), "default_caption_prompt": CAPTION_PROMPT}

    @app.post("/api/export-settings")
    async def export_settings_save(body: SavedSettings, request: Request):
        if not this_pc_only(request):  # the saved target folder and prompt are this PC's to change
            raise HTTPException(403, "Exports can only be set up on this PC itself.")
        if not body.caption_prompt.strip():
            body = body.model_copy(update={"caption_prompt": CAPTION_PROMPT})
        try:
            await asyncio.to_thread(save_settings, settings.export_settings_path, body)
        except OSError as e:
            raise HTTPException(500, f"could not save the settings: {e}")
        return {**body.model_dump(), "default_caption_prompt": CAPTION_PROMPT}
