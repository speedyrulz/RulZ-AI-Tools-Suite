"""1.13.0: export a run's matches as a training dataset (feature 4).

Each shown match becomes `<stem>.<ext>` plus `<stem>.txt` (a caption written by the crawler's model) in an empty
folder the user picks, the layout RulzTrainer and the Training Captioner read. Optional: a trigger word in front of
every caption, a minimum size, a long-edge resize, a square crop around the subject. The originals (the run
folder) are never changed; nothing is written outside the target folder except the saved options file.

The model is asked twice per picture (see image_detection.prompts): a caption, and only when the crop is on a
box around the main subject. Both go through the engine's slot gate, so an export may run beside a search.

Routes (all under /api):
  POST /history/{name}/export-dataset   start one export (this PC only)  -> {id, total, estimate_s}
  POST /export/estimate                 {run, min_confidence, tag, crop_square} -> {total, estimate_s}
  GET  /export/{id}                     progress
  POST /export/{id}/cancel              stop after the pictures in progress (this PC only)
  GET/POST /export-settings             the saved options and caption prompt
"""

from __future__ import annotations

import asyncio
import errno
import io
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from image_detection import ImageInput, ModelServerDown
from image_detection.preprocess import _to_8bit  # 16-bit and float grayscale to 8-bit, as the model sees them
from image_detection.prompts import CAPTION_PROMPT
from image_detection.rubrics import TAG_ID_RE
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StrictBool, ValidationError

from .config import REPO_ROOT, AppSettings
from .storage import (
    _RESERVED, RUN_FOLDER_RE, RunStorage, _unlink_quietly, contained, is_visible, json_bytes, replace_retrying, run_tags,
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
        items.append(Item(name, path, stem, _ident(path)))
    return items


def load_run(output_dir: Path, name: str) -> RunStorage:
    """A run folder under output_dir by its name, read from its matches.json (as the history routes do, but
    not through their cache). HTTPException 404 / 500."""
    if not RUN_FOLDER_RE.fullmatch(name) or name.strip(".") == "":
        raise HTTPException(404, "no such run folder")
    folder = output_dir / name
    if contained(folder, output_dir) is None:
        raise HTTPException(404, "no such run folder")
    try:
        return RunStorage.load(folder)
    except FileNotFoundError:
        raise HTTPException(404, "no such run folder")
    except (OSError, ValueError) as e:
        raise HTTPException(500, f"could not read matches.json: {e}")


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def prepare_target(raw: str, forbidden: list[Path]) -> Path:
    """The folder to write into: an absolute path, created when missing (its parent must exist), empty when it
    exists. Refused (HTTPException): not absolute, a drive root, inside the app's own folders, not a folder,
    not empty. Touches the disk: call it in a worker thread."""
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
        return target
    if not has_parent:
        raise HTTPException(422, "The folder's parent does not exist.")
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


# ---- the job -------------------------------------------------------------------------------------------


@dataclass
class Job:
    id: str
    run: str
    target: Path
    items: list[Item]
    options: ExportOptions
    prompt: str
    estimate_s: int
    status: str = "running"  # running, done, cancelled, failed
    done: int = 0
    written: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: {"small": 0, "refused": 0, "failed": 0})
    message: str = ""
    cancel_requested: bool = False
    task: asyncio.Task | None = None
    writes: set[asyncio.Future] = field(default_factory=set)  # picture writes in progress
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None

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
        job.skipped["failed"] += 1
        return
    try:
        data = await asyncio.to_thread(_read_still_inside, item.path, item.ident)
        w, h, rotated = await asyncio.to_thread(inspect_image, data)
        if min(w, h) < opts.min_side:
            job.skipped["small"] += 1
            return
        image = ImageInput(id=item.stem, data=data, shared={})  # prepared once for the caption and the box
        caption = await svc.caption(image, job.prompt)
        if not caption:
            job.skipped["refused"] += 1  # the model refused, or said nothing: no caption, so no picture either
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
        # shielded and tracked: a cancel (app shutdown) waits for a write in progress instead of leaving a
        # thread writing after the export says it stopped
        write = asyncio.ensure_future(
            asyncio.to_thread(write_pair, job.target, item.stem, ext, out, caption_text(opts.trigger, caption))
        )
        job.writes.add(write)
        write.add_done_callback(job.writes.discard)
        try:
            await asyncio.shield(write)
        except OSError as e:
            if _is_disk_full(e):
                raise _DiskFull() from e
            raise
        job.written += 1
    except (ModelServerDown, _DiskFull, asyncio.CancelledError):
        raise
    except Exception as e:  # noqa: BLE001 - one bad picture is counted, never fatal
        log.warning("export: a picture failed: %s", type(e).__name__)  # no file names, no captions in the log
        job.skipped["failed"] += 1


async def _run_job(job: Job, svc: Any) -> None:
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
                job.skipped["failed"] += 1
            job.done += 1

    try:
        await asyncio.gather(*(worker() for _ in range(EXPORT_PARALLEL)))
    except asyncio.CancelledError:
        if job.writes:  # let the writes in progress finish, so nothing appears after the export stopped
            await asyncio.gather(*list(job.writes), return_exceptions=True)
        job.status, job.message = "cancelled", "The app is shutting down."
        job.finished = time.monotonic()
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("export failed")
        fatal.append(f"The export stopped: {type(e).__name__}")
    s = job.skipped
    counts = f"{job.written} written, {s['small']} too small, {s['refused']} without a caption, {s['failed']} failed."
    if fatal:
        job.status, job.message = "failed", f"{fatal[0]} {counts}"
    elif job.cancel_requested:
        job.status, job.message = "cancelled", f"Cancelled. {counts}"
    else:
        job.status, job.message = "done", counts
    job.finished = time.monotonic()


def register_export_routes(app: Any, settings: AppSettings) -> None:
    """Adds the training-export routes to `app`."""
    jobs: dict[str, Job] = {}
    state = {"starting": False}
    forbidden = [Path(settings.output_dir).resolve(), Path(REPO_ROOT).resolve(), Path(settings.sessions_dir).resolve()]

    def running() -> Job | None:
        return next((j for j in jobs.values() if j.status == "running"), None)

    def _trim() -> None:
        done = [j for j in jobs.values() if j.status != "running"]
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
            items = await asyncio.to_thread(
                lambda: select_items(_load(name, body.tag), body.min_confidence, body.tag)
            )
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
            jobs[job.id] = job
            job.task = asyncio.create_task(_run_job(job, svc))
            _trim()
        finally:
            state["starting"] = False
        return {"id": job.id, "total": len(items), "estimate_s": job.estimate_s}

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

    @app.post("/api/export/{export_id}/cancel")
    async def export_cancel(export_id: str, request: Request):
        if not this_pc_only(request):
            raise HTTPException(403, "Do this from the computer the export runs on.")
        job = jobs.get(export_id)
        if job is None:
            raise HTTPException(404, "no such export")
        if job.status == "running":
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
