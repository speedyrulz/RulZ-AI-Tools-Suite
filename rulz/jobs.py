"""The workflow command of RulZ Image Preparer: `python -m rulz.jobs options|check|run --kind prepare ...`
(docs/job-contract.md, docs/workflow-steps.md). It crops and cleans the pictures of the step before without the
window, with the same code as Save all and Crop all (batch.py), and reads none of the window's saved settings.
Heavy libraries are imported inside the methods: rulz_job.main() puts the graphics card into the environment first."""
from __future__ import annotations

import time
from pathlib import Path

from . import rulz_job as rj
from .config import APP_VERSION as __version__

SAM_VRAM_MB = 3000  # SAM 3.1 takes about 2 GB; the rest is room for the picture
WORDS_MAX = 200
CLEAN_UP = {"none": None, "light": {"color": 20, "jpeg": 20, "detail": 0},
            "strong": {"color": 50, "jpeg": 50, "detail": 25}}
NO_CLEAN_UP = {"color": 0, "jpeg": 0, "detail": 0}
# How much bigger a picture can get when it is written again: quality 97 and lossless WebP take far more room than the
# usual web picture (measured: up to 3.5 times for JPEG, 15 for a lossy WebP; the disk check stops a step, so not more).
# A TIFF is always written again, as PNG, and one with JPEG inside grows about as much as a lossy WebP. So are HEIC
# and AVIF, as JPEG (up to 5.5 and 8.3 times at the usual phone and web qualities), or as PNG with transparency (up to
# 15 and 25 times).
CONVERTED = (".tif", ".tiff", ".heic", ".heif", ".avif")
GROWS = {".jpg": 4, ".jpeg": 4, ".jpe": 4, ".jfif": 4, ".webp": 10, ".tif": 10, ".tiff": 10,
         ".heic": 6, ".heif": 6, ".avif": 9}
GROWS_AS_PNG = {".heic": 15, ".heif": 15, ".avif": 25}
NEEDS_SETUP = "Open Auto crop in RulZ Image Preparer once to set it up."


def _words(request: dict) -> str:
    return " ".join(request["settings"]["cropAround"].split())


def _bad_words(words: str) -> bool:
    return len(words) > WORDS_MAX or any(ord(c) < 32 or ord(c) == 127 for c in words)


def _crop_problems() -> list[tuple[str, str]]:
    """What stops SAM from running, without importing it or writing anything."""
    from . import ai_mask

    if not ai_mask.torch_installed():
        return [("missing", f"Cropping around words needs PyTorch, which is not set up yet. {NEEDS_SETUP}")]
    if not ai_mask.libs_installed():
        return [("missing", f"Cropping around words needs libraries that are not set up yet. {NEEDS_SETUP}")]
    if ai_mask.files_left():
        return [("missing", f"The SAM 3.1 model that finds the words is not downloaded yet. {NEEDS_SETUP}")]
    if ai_mask.cuda_build() is False:
        return [("missing", "The PyTorch of RulZ Image Preparer cannot use a graphics card, and cropping on the "
                            "processor would take hours. Set it up again with a version for graphics cards.")]
    return []


class Prepare(rj.Step):
    kind = "prepare"

    def needs_card(self, request):
        return _words(request) != ""

    def options(self):
        return {}  # nothing is picked from the app: the clean-up and the crop come with the request

    def check(self, request, source):
        words = _words(request)
        problems = []
        if _bad_words(words):
            problems.append(("bad-request", "The words to crop around must be one short line of plain text."))
        elif words:
            problems += _crop_problems()
        disk = 0
        if source is not None:
            from . import heif

            size = 0
            again = bool(words) or CLEAN_UP[request["settings"]["cleanUp"]] is not None  # else copied as they are
            for item in source.items:
                try:
                    ext, path = Path(item.file).suffix.lower(), source.folder / Path(*item.file.split("/"))
                    grows = GROWS.get(ext, 2) if again or ext in CONVERTED else 2
                    if ext in GROWS_AS_PNG and heif.has_alpha(path):
                        grows = GROWS_AS_PNG[ext]
                    size += path.stat().st_size * grows
                except OSError:
                    pass
            disk = -(-size // 2 ** 20)
        return rj.Check(problems, vram_mb=SAM_VRAM_MB if words else 0, disk_mb=disk)

    def run(self, job):
        import cv2
        import numpy as np

        from . import ai_mask, batch
        from .crop import CropSettings
        from .filters import BALANCED

        s = job.settings
        words = _words(job.request)
        if _bad_words(words):
            raise rj.JobError("bad-request", "The words to crop around must be one short line of plain text.")
        find = None
        if words:
            problems = _crop_problems()
            if problems:
                raise rj.JobError(*problems[0])
            job.progress("Looking at the graphics card")
            if not ai_mask.cuda_ready():  # (CUDA_VISIBLE_DEVICES holds the chosen card alone)
                raise rj.JobError("missing", "The crop model cannot run on the graphics card chosen for this step: "
                                             "the PyTorch of RulZ Image Preparer cannot use it.")
            find = batch.FindSettings(words)
        crop, cleanup = CropSettings(), CLEAN_UP[s["cleanUp"]]
        for old in job.work.iterdir():  # what a start that was ended by force left half written
            if old.is_file():
                rj._steady(old.unlink)

        items = job.source.items
        if find is not None and any(item.id not in job.finished for item in items):
            # Before the pictures: a model that cannot be loaded was put down as every picture being unreadable.
            job.progress("Loading the crop model")
            ai_mask.ANSWERS_MAX_BYTES = 0  # every picture is searched once: nothing to keep an answer for
            try:
                ai_mask.load()
            except Exception as e:  # noqa: BLE001 - whatever it is, no picture is to blame
                raise rj.JobError("failed", "The crop model could not be loaded. Open Auto crop in RulZ Image "
                                            f"Preparer to check it. ({type(e).__name__})") from e
            job.check_stop()
        total, started, made = len(items), time.monotonic(), 0
        for n, item in enumerate(items):
            job.check_stop()
            if item.id in job.finished:
                continue
            left = (time.monotonic() - started) / made * (total - n) if made else None
            job.progress(f"Preparing picture {n + 1} of {total}", n, total, left)
            ext = Path(item.file).suffix.lower()
            tmp = None
            try:
                # in a list, to hand the only reference to the last step that reads the file's bytes
                data = [np.frombuffer(job.source.read(item), np.uint8)]
                # Always a type the Captioner and the Trainer take. By content: a HEIC or PNG can be named .jpg.
                name = item.id + (".png" if batch.becomes_png(data[0], item.file) else batch.output_ext(ext))
                tmp = job.work / name
                found = True
                if find is not None:
                    keep = s["notFound"] != "leave-out"  # the bytes are wanted again for the whole picture
                    found = batch.crop_one(data[0] if keep else data.pop(), item.file, tmp, find, crop, BALANCED,
                                           cleanup)
                    if not found and s["notFound"] == "leave-out":
                        job.leave_out(item.id, f"No {words} was found in it.", item)
                        made += 1
                        continue
                if not found or find is None:  # the whole picture, cleaned up (copied as it is when that changes nothing)
                    batch.save_one(data.pop(), item.file, tmp, cleanup or NO_CLEAN_UP, None, BALANCED)
                data.clear()
                job.place(name, tmp)
            except (ValueError, cv2.error, MemoryError) as e:
                job.leave_out(item.id, _reason(e), item)
            else:
                job.done(item.id, name, item)
            finally:
                try:
                    if tmp is not None:
                        tmp.unlink(missing_ok=True)
                except OSError:  # a virus scanner has it open: the picture is placed, and .work is emptied later
                    pass
            made += 1
        job.progress("All pictures are prepared", total, total)
        return {}


def _reason(e: BaseException) -> str:
    from . import heif

    text = str(e)
    if isinstance(e, heif.Missing):
        return e.why
    if isinstance(e, MemoryError) or getattr(e, "code", None) == -4:  # -4: OpenCV had too little memory
        return "This picture is too big for the memory of this PC."
    if text.startswith("Can't encode"):
        return "This picture could not be saved in its own type."
    return "This picture cannot be read."


if __name__ == "__main__":
    rj.main([Prepare], __version__)
