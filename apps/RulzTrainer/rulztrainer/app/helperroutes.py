"""The Train page's helper buttons (parity release 4.105.0, slices E and F; docs/new-ui-contract.md, "Parity release:
Train helpers"): the four previews (Analyse faces and preview crops, Preview reference faces, Check body references,
Preview region maps), Scan dataset, Download / verify model, Download now, and the probe prompt presets. Each button
runs the classic page's own function (reached with Hooks.classic, by fixed names written here) on the settings the
draft holds at the click.

- Every start is this PC only (it writes caches, preview pictures and model files); the reads (the jobs, their
  pictures, the preset list, filling a preset into the prompt) are for any device.
- A start is a job: one running per kind, kept 10 minutes after it ends, found again after a page reload
  (GET /train/checks/jobs). The classic buttons cannot be stopped, so these jobs have no Stop.
- Where a face or body model may run on a GPU, the work first takes the classic Score claim (look_gpu_claim: the start
  lock, the run / queue / tester / reduction refusals), as the Datasets look scan does, and lets it go when the job has
  ended (the model's memory given back first). A model is never loaded here: tests hand in fakes through Hooks.classic.
- Pictures are served by the job's id and number, never by a path: a preview picture only from the app's output
  folder; a scan picture is the dataset's own photo, sent as a small thumbnail made on the way.
- A download's text and errors pass through the classic scrub (no token, no signed address).
Every route is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

import gc
import io
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from rulztrainer import promptcheck
from rulztrainer.pictures import MEDIA_TYPES, to_rgb
from rulztrainer.triggers import run_trigger

from .answers import JSONResponse
from . import configfiles
from .security import ApiError, is_local_viewer, local_only, register_local_only

BASE = "/train/checks"
KINDS = ("crops", "regions", "faces", "body", "scan", "model", "files")
KEEP_SECONDS = 600.0  # a finished job is answered this long after it ended
PICTURE_CAP = 24
FILE_HEADERS = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}
# (the output sub-folder the classic function writes, the picture names it writes there)
PREVIEW_DIRS = {"crops": ("_crops", "crop_*.jpg"), "regions": ("_regions", "region_*.jpg"),
                "faces": ("_face_refs", "ref_*.jpg")}
MY = "my:"  # a preset of your own: "my:<kind>:<name>"
PRESET_KINDS = ("face", "body")
NAME_MAX = 80
# Jobs that cannot run side by side: the previews and the scan write the same face cache / faces.json and report through one
# classic progress dict; the two downloads share the model cache. One running job per slot.
SLOTS = {"crops": "check", "regions": "check", "faces": "check", "body": "check", "scan": "check", "model": "download", "files": "download"}
REPLACED_NOTE = "A newer preview replaced these pictures."
PRESET_LOCK = threading.Lock()  # (one read-modify-write of the presets file at a time, across every request)
NO_GPU_CHECK = ("This server cannot check that the GPU is free, so it does not start work on one. Set the CPU, or use "
                "the classic page.")


class Busy(Exception):
    def __init__(self, job: dict):
        super().__init__("busy")
        self.job = job


class Context:
    """What a job's work is handed: progress(fraction, text), pictures(list) and nothing that can stop it."""

    def __init__(self, job: dict, lock: threading.Lock):
        self._job, self._lock = job, lock

    def progress(self, fraction: float | None = None, text: str | None = None) -> None:
        with self._lock:
            if fraction is not None:
                try:
                    self._job["progress"] = max(0.0, min(1.0, float(fraction)))
                except (TypeError, ValueError):
                    pass
            if text is not None:
                self._job["text"] = str(text)[:400]

    def pictures(self, entries: list[tuple[str, Path | None, str]]) -> list[dict]:
        """Keep the pictures [(mode "preview" | "photo", path or None, caption)] under their numbers; the list the page
        shows: [{"n", "caption", "has"}]."""
        with self._lock:
            self._job["_pics"] = [(mode, path) for mode, path, _ in entries]
        return [{"n": i, "caption": str(cap or "")[:200], "has": path is not None}
                for i, (_, path, cap) in enumerate(entries)]


class HelperJobs:
    """The helper jobs of this process, one store per mounted API; one running job per kind."""

    def __init__(self, keep: float = KEEP_SECONDS, clock: Callable[[], float] = time.monotonic,
                 scrub: Callable[[str], str] | None = None):
        self.keep, self.clock = float(keep), clock
        self.scrub = scrub or (lambda text: str(text))
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _view(self, job: dict) -> dict:
        """What leaves the server: every text through the scrub (no token, no absolute path)."""
        out = {k: job[k] for k in ("id", "kind", "state", "progress", "text")}
        out["text"] = self.scrub(str(out["text"]))
        if "result" in job:
            res = dict(job["result"])
            res["text"] = self.scrub(str(res.get("text", "")))
            res["pictures"] = [{**p, "caption": self.scrub(str(p.get("caption", "")))} for p in res.get("pictures", [])]
            out["result"] = res
        if "error" in job:
            out["error"] = self.scrub(str(job["error"]))
        return out

    def _expire(self) -> None:
        now = self.clock()
        for jid in [j for j, job in self._jobs.items() if job["state"] != "running" and now - job["_ended"] > self.keep]:
            del self._jobs[jid]

    def running(self, kind: str) -> dict | None:
        """The running job that holds kind's slot (a job of another kind of the same slot too), or None."""
        with self._lock:
            return self._holder(kind)

    def _holder(self, kind: str) -> dict | None:
        for j in self._jobs.values():
            if j["state"] == "running" and SLOTS[j["kind"]] == SLOTS[kind]:
                return self._view(j)
        return None

    def start(self, kind: str, work: Callable[[Context], Any], text: str = "") -> dict:
        """Start `work(ctx)` as a job: its dict is the result; an exception ends it "failed" with "Error: <text>"
        (through the scrub). Raises Busy while a job of that kind runs."""
        if kind not in KINDS:
            raise ValueError(f"unknown job kind {kind!r}")
        with self._lock:
            self._expire()
            held = self._holder(kind)
            if held is not None:
                raise Busy(held)
            if kind in PREVIEW_DIRS:  # (the new job writes the same picture names: the older ones no longer show theirs)
                for old in self._jobs.values():
                    if old["kind"] == kind:
                        old["_pics"] = []
                        if old.get("result") and old["result"].get("pictures"):
                            old["result"] = {**old["result"], "pictures": [], "note": REPLACED_NOTE}
            job = {"id": secrets.token_hex(8), "kind": kind, "state": "running", "progress": 0.0,
                   "text": str(text)[:400], "_ended": 0.0, "_pics": []}
            self._jobs[job["id"]] = job
            view = self._view(job)
        ctx = Context(job, self._lock)

        def run() -> None:
            try:
                result = work(ctx)
            except Exception as e:  # noqa: BLE001 - whatever the work raised ends the job, never the server
                self._end(job, "failed", error=f"Error: {self.scrub(str(e) or type(e).__name__)}")
            else:
                self._end(job, "done", result=result)

        threading.Thread(target=run, name=f"rulz-helper-{kind}-{job['id']}", daemon=True).start()
        return view

    def _end(self, job: dict, state: str, result=None, error: str | None = None) -> None:
        with self._lock:
            job["state"] = state
            job["_ended"] = self.clock()
            if state == "done":
                job["progress"] = 1.0
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error
                job["text"] = error

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
            return self._view(job) if job is not None else None

    def listing(self) -> list[dict]:
        """Every job still kept, the running ones first, then the newest finished."""
        with self._lock:
            self._expire()
            jobs = sorted(self._jobs.values(), key=lambda j: (j["state"] != "running", -j["_ended"]))
            return [self._view(j) for j in jobs]

    def picture(self, job_id: str, n: int) -> tuple[str, Path | None] | None:
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
            pics = job["_pics"] if job is not None else []
            return pics[n] if 0 <= n < len(pics) else None

    def wait(self, job_id: str, timeout: float = 10.0) -> dict | None:
        """The job's view once it no longer runs (or after `timeout` seconds): for tests."""
        end = time.monotonic() + timeout
        while True:
            view = self.get(job_id)
            if view is None or view["state"] != "running" or time.monotonic() > end:
                return view
            time.sleep(0.01)


# ---------------------------------------------------------------- what the settings say about a GPU


def face_device(cfg) -> str | None:
    """The GPU the face detector runs on ("cuda" is cuda:0, as facesim.cuda_index reads it), or None on the CPU."""
    provider = str(getattr(cfg, "face_provider", "cpu") or "cpu").strip().lower()
    if not provider.startswith("cuda"):
        return None
    return provider if ":" in provider else "cuda:0"


def body_device(cfg) -> str | None:
    """The GPU the body references' models run on (SAM 3, NLF, DINOv2, SigLIP: classic body_preview's `device`), or
    None when the chosen score and backend run on the CPU (the 3D skeleton, MediaPipe alone) or the device is the CPU."""
    device = str(getattr(cfg, "body_device", "cpu") or "cpu").strip().lower()
    if not device.startswith("cuda"):
        return None
    score, backend = getattr(cfg, "body_score", ""), getattr(cfg, "body_backend", "")
    uses = score in ("smplx", "smplx_ratio", "anchored", "appearance") \
        or (score != "skeleton3d" and backend == "mediapipe+sam3")
    if not uses:
        return None
    return device if ":" in device else "cuda:0"


def shed_frames(err: BaseException) -> BaseException:
    """`err` (and what it was raised from) without its traceback, to be raised again: a traceback's frames keep the
    functions they ran, and the model those loaded, alive past give_memory_back (rulztrainer.lookfilter.shed_frames)."""
    seen: set[int] = set()
    e: BaseException | None = err
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        e.__traceback__ = None
        e = e.__cause__ or e.__context__
    return err


def give_memory_back() -> None:
    """Drop what the work left behind and, when torch is already loaded here, its cached GPU memory (never imports it)."""
    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - a missing CUDA is not an error of the helper
        pass


def clean_previews(folder: Path, pattern: str, keep: set[str]) -> None:
    """The classic functions overwrite crop_0.jpg, crop_1.jpg ...: a later run with fewer pictures leaves the old
    higher numbers behind. Remove those (only this folder's own file names, never anything else)."""
    try:
        for p in folder.glob(pattern):
            if p.is_file() and p.name not in keep:
                try:
                    p.unlink()
                except OSError:
                    pass
    except OSError:
        pass


def thumb_bytes(path: Path, side: int = 256) -> bytes:
    """A small JPEG of a dataset photo, upright and in the colours training sees."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im.draft(None, (2 * side, 2 * side))  # (a large JPEG is decoded at a part of its size, as thumbnail() does)
        im = to_rgb(ImageOps.exif_transpose(im))
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()


# ---------------------------------------------------------------- no absolute paths leave the server

_QUOTED_PATH = re.compile(r"""(["'])(?:[A-Za-z]:[\\/]|\\\\|/)[^"'\r\n]*\1""")
_WIN_PATH = re.compile(r"""(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\r\n"'<>|*?]*""")  # (up to the end of the line: a folder name may hold spaces)
_UNC_PATH = re.compile(r"""\\\\[^\\/\s]+[\\/][^\r\n"'<>|*?]*""")
_POSIX_PATH = re.compile(r"""(?<![\w:/.\\-])/(?:[^\s/"'<>]+/)+[^\s"'<>]*""")  # (two segments or more; not a URL's path)


def scrub_paths(text: str, roots=()) -> str:
    """Text without absolute paths: a path inside the app folder becomes relative to it, any other becomes <path>."""
    out = str(text)
    for root in roots:
        if not root:
            continue
        parts = [re.escape(x) for x in re.split(r"[\\/]+", str(root).rstrip("\\/")) if x]
        if len(parts) < 2:
            continue
        head = r"[\\/]+".join(parts)
        pat = re.compile(r"(?<![\w.-])" + (r"[\\/]*" if str(root).startswith(("/", "\\")) else "") + head, re.IGNORECASE)
        out = re.compile(pat.pattern + r"[\\/]+", re.IGNORECASE).sub("", out)
        out = re.compile(pat.pattern + r"(?![\w-])", re.IGNORECASE).sub(".", out)
    out = _QUOTED_PATH.sub(lambda m: f"{m.group(1)}<path>{m.group(1)}", out)
    out = _UNC_PATH.sub("<path>", out)
    out = _WIN_PATH.sub("<path>", out)
    return _POSIX_PATH.sub("<path>", out)


# ---------------------------------------------------------------- the routes


def register(api, ui, *, json_body, send_file, no_store: dict) -> None:
    hooks = ui.hooks
    store: dict = {"jobs": None}
    made = threading.Lock()

    def cl(name: str):
        """The classic page's module-level name (a fixed name written in this file), or None."""
        return hooks.classic(name) if hooks.classic is not None else None

    def need(name: str, what: str):
        fn = cl(name)
        if fn is None:
            raise ApiError(503, "unavailable", f"{what} is not available here.")
        return fn

    def scrub(text: str) -> str:
        """Every text that leaves the server: the classic scrub (no token, no signed address), then no absolute path."""
        fn = cl("hf_scrub")
        try:
            out = str(fn(text)) if fn is not None else str(text)[:400]
        except Exception:  # noqa: BLE001
            out = str(text)[:400]
        return scrub_paths(out, (app_root_or_none(),))

    def jobs() -> HelperJobs:
        with made:
            if store["jobs"] is None:
                store["jobs"] = HelperJobs(scrub=scrub)
            return store["jobs"]

    ui.helper_jobs = jobs  # (tests reach the jobs through the mounted NewUI)

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def app_root_or_none() -> Path | None:
        try:
            return app_root()
        except Exception:  # noqa: BLE001
            return None

    def app_root() -> Path:
        """The app folder: the hooks' own first (the demo and tests point it into their folder), then webui's ROOT."""
        if getattr(hooks, "app_root", None) is not None:
            return Path(hooks.app_root)
        root = cl("ROOT")
        return Path(root) if root is not None else configfiles.APP_ROOT

    def empty_body(body) -> None:
        if body != {}:
            raise ApiError(400, "bad_request", "The body is empty: {}.")

    def snapshot():
        """The draft's settings as a TrainConfig, at this click (the classic buttons read their form the same way)."""
        try:
            return ui.draft().config()
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001 - what the classic buttons answer for a form that is not valid
            raise ApiError(409, "invalid", f"A setting is invalid: {e}") from e

    def busy_answer(job: dict) -> Response:
        """409 `busy` with the running job, so the page can follow it instead of starting another."""
        what = job.get("kind", "")
        return reply({"error": "busy", "message": f"The {what} check is already running; wait for it to end (the previews and the scan run one at "
                      f"a time, and so do the two downloads).", "job": job}, 409)

    # ---- the GPU, the classic Score claim
    def claim(device: str | None):
        """(token) after look_gpu_claim let the GPU go to this work; None for the CPU. 409 `gpu_busy` with the classic
        text while a run, the queue, a test or a scoring holds it. Waits at most 5 s for the start lock."""
        if not device:
            return None
        take, give = cl("look_gpu_claim"), cl("look_gpu_release")
        if take is None or give is None:
            raise ApiError(503, "unavailable", NO_GPU_CHECK)
        why, token = take(device)
        if why:
            raise ApiError(409, "gpu_busy", str(why))
        return token

    def release(token) -> None:
        if token:
            give = cl("look_gpu_release")
            if give is not None:
                give(token)

    def start(kind: str, fn: Callable[[Context], dict], text: str, device: str | None = None) -> Response:
        """A job of `kind` running `fn`, after the GPU claim when the work needs one; the claim is let go when the job
        ends (the model's memory first), or at once when the job could not start."""
        j = jobs()
        running = j.running(kind)
        if running is not None:  # (before the claim: a refused start never holds the GPU)
            return busy_answer(running)
        token = claim(device)
        poll = cl("_task_progress")

        def work(ctx: Context) -> dict:
            stop = threading.Event()

            def pump() -> None:
                """The classic functions report their step in webui's _task_progress: copy what changed."""
                if not isinstance(poll, dict):
                    return
                first = (poll.get("text"), poll.get("frac"))
                while not stop.wait(0.4):
                    now = (poll.get("text"), poll.get("frac"))
                    if now != first:
                        ctx.progress(now[1], now[0] if now[0] else None)

            t = threading.Thread(target=pump, name=f"rulz-helper-progress-{kind}", daemon=True)
            t.start()
            try:
                return fn(ctx)
            except BaseException as err:
                # Only the text of a failure is shown: without its traceback the frames cannot keep the model alive
                # until after the memory is given back and the claim let go (as the Datasets look scan does).
                raise shed_frames(err)  # noqa: B904
            finally:
                stop.set()
                if token:
                    try:
                        give_memory_back()
                    finally:
                        release(token)

        try:
            view = j.start(kind, work, text)
        except Busy as b:
            release(token)
            return busy_answer(b.job)
        except BaseException:
            release(token)
            raise
        return reply({"job": view})

    # ---- picture results
    def preview_pictures(kind: str, ctx: Context, thumbs) -> list[dict]:
        """The classic function's [(path, caption)]: the pictures inside the output folder get a number; the folder's
        older files of the same names are cleaned away."""
        folder_name, pattern = PREVIEW_DIRS[kind]
        out = (app_root() / "output").resolve()
        keep: set[str] = set()
        entries: list[tuple[str, Path | None, str]] = []
        # (the reference faces list one entry per reference, however many: only crops and regions are capped, by classic)
        listed = list(thumbs or [])
        for path, caption in (listed if kind == "faces" else listed[:PICTURE_CAP]):
            p = None
            if path:
                try:
                    r = Path(path).resolve()
                    if r.is_relative_to(out) and r.is_file() and r.suffix.lower() in MEDIA_TYPES:
                        p = r
                        keep.add(r.name)
                except (OSError, ValueError):
                    p = None
            entries.append(("preview", p, caption))
        clean_previews(out / folder_name, pattern, keep)
        return ctx.pictures(entries)

    # ---- the four previews
    def preview_start(kind: str, body) -> Response:
        empty_body(body)
        cfg = snapshot()
        text = {"crops": "Preparing the face detector...", "regions": "Preparing the face detector...",
                "faces": "Preparing the face model...", "body": "Preparing the body models..."}[kind]
        if kind in ("crops", "regions"):
            fn = need("analyse_and_preview", "The crop and region previews")
            cfg_dict = cfg.to_dict()

            def work(ctx: Context) -> dict:
                info, thumbs = fn(cfg_dict, kind)
                return {"text": str(info), "pictures": preview_pictures(kind, ctx, thumbs), "ok": True}

            return start(kind, work, text, face_device(cfg))
        paths = [str(p).strip() for p in (getattr(cfg, "face_refs" if kind == "faces" else "body_refs", None) or [])
                 if str(p).strip()]
        if not paths:
            raise ApiError(409, "nothing", "No reference images listed." if kind == "faces"
                           else "No body reference images listed.")
        if kind == "faces":
            fn = need("face_preview", "The reference face preview")
            args = (paths, cfg.face_provider, cfg.face_det_size, cfg.face_model)

            def work(ctx: Context) -> dict:
                info, thumbs = fn(*args)
                return {"text": str(info), "pictures": preview_pictures("faces", ctx, thumbs), "ok": True}

            return start("faces", work, text, face_device(cfg))
        fn = need("body_preview", "The body reference check")
        args = (paths, cfg.body_backend, cfg.sam3_model, cfg.body_device, cfg.body_score,
                (cfg.nlf_model or "").strip())

        def work(ctx: Context) -> dict:
            return {"text": str(fn(*args)), "pictures": [], "ok": True}

        return start("body", work, text, body_device(cfg))

    @api.post(BASE + "/previews/{kind}", dependencies=[Depends(local_only)])
    def api_preview(kind: str, body=Depends(json_body)) -> Response:
        """{} : run one preview on the draft's settings as a job. kind: crops, regions, faces or body."""
        if kind not in ("crops", "regions", "faces", "body"):
            raise ApiError(404, "not_found", "No such preview (crops, regions, faces or body).")
        return preview_start(kind, body)

    for _k in ("crops", "regions", "faces", "body"):
        register_local_only("POST", f"/api/v1{BASE}/previews/{_k}")

    # ---- Scan dataset
    @api.post(BASE + "/scan", dependencies=[Depends(local_only)])
    def api_scan(body=Depends(json_body)) -> Response:
        """{} : the classic Scan dataset (image count, buckets, captions missing, the first 24 photos) as a job."""
        empty_body(body)
        cfg = snapshot()
        fn = need("scan_dataset", "The dataset scan")

        def work(ctx: Context) -> dict:
            info, items = fn(cfg)
            pics = ctx.pictures([("photo", Path(p), cap or "(no caption)") for p, cap in list(items or [])[:PICTURE_CAP]])
            return {"text": str(info), "pictures": pics, "ok": True}

        return start("scan", work, "Scanning...")

    register_local_only("POST", f"/api/v1{BASE}/scan")

    # ---- model downloads
    def download_start(kind: str, body) -> Response:
        empty_body(body)
        cfg = snapshot()
        files = getattr(cfg, "model_source", "hf") == "files"
        if kind == "model" and files:
            raise ApiError(409, "source", "Download / verify is for a Hugging Face repo or a diffusers folder. This "
                           "run uses single safetensors files: use Download now.")
        if kind == "files" and not files:
            raise ApiError(409, "source", "Download now is for single safetensors files. This run uses a Hugging Face "
                           "repo or a diffusers folder: use Download / verify model.")
        if kind == "model":
            fn = need("download_model", "The model download")
            model_path, arch = cfg.model_path, cfg.arch_name()

            def work(ctx: Context) -> dict:
                text = scrub(fn(model_path, arch))
                return {"text": text, "pictures": [], "ok": text.startswith("Ready")}

            return start("model", work, "Downloading / verifying... (the first download can be tens of GB)")
        fn = need("download_files", "The model files download")

        def work(ctx: Context) -> dict:
            text = scrub(fn(cfg))
            return {"text": text, "pictures": [], "ok": text.startswith(("Ready", "Nothing to download"))}

        return start("files", work, "Downloading / checking the model files...")

    @api.post(BASE + "/download/model", dependencies=[Depends(local_only)])
    def api_download_model(body=Depends(json_body)) -> Response:
        """{} : the classic Download / verify model, on the draft's model path and family, as a job."""
        return download_start("model", body)

    @api.post(BASE + "/download/files", dependencies=[Depends(local_only)])
    def api_download_files(body=Depends(json_body)) -> Response:
        """{} : the classic Download now (the single files and turbo LoRA the config leaves to Comfy-Org), as a job."""
        return download_start("files", body)

    register_local_only("POST", f"/api/v1{BASE}/download/model")
    register_local_only("POST", f"/api/v1{BASE}/download/files")

    # ---- the jobs and their pictures
    @api.get(BASE + "/jobs")
    def api_jobs(request: Request) -> Response:
        return reply({"jobs": jobs().listing(), "local": is_local_viewer(request)})

    @api.get(BASE + "/jobs/{job_id}")
    def api_job(job_id: str) -> Response:
        job = jobs().get(job_id)
        if job is None:
            raise ApiError(404, "job", "No such job (finished jobs are kept 10 minutes).")
        return reply({"job": job})

    @api.get(BASE + "/jobs/{job_id}/picture/{n}")
    def api_picture(job_id: str, n: int, request: Request) -> Response:
        pic = jobs().picture(job_id, n)
        if pic is None or pic[1] is None:
            raise ApiError(404, "picture", "No such picture (finished jobs are kept 10 minutes).")
        mode, path = pic
        if mode == "preview":
            out = (app_root() / "output").resolve()
            try:
                p = path.resolve()
                ok = p.is_relative_to(out) and p.is_file() and p.suffix.lower() in MEDIA_TYPES
            except (OSError, ValueError):
                ok = False
            if not ok:
                raise ApiError(404, "picture", "That picture is gone.")
            return send_file(p, request, MEDIA_TYPES[p.suffix.lower()], FILE_HEADERS)
        try:
            if path.suffix.lower() not in MEDIA_TYPES or not path.is_file():
                raise OSError("not a picture")
            data = thumb_bytes(path)
        except Exception:  # noqa: BLE001 - a photo that cannot be read has no thumbnail
            raise ApiError(404, "picture", "That picture cannot be read.") from None
        return Response(data, media_type="image/jpeg", headers=FILE_HEADERS)

    # ---- probe prompt presets
    def preset_file_load() -> list[dict]:
        fn = cl("load_probe_presets")
        return list(fn()) if fn is not None else []

    def listing() -> dict:
        mine = preset_file_load()
        out: dict = {}
        for kind in PRESET_KINDS:
            rows = [{"key": p.key, "label": p.label, "mine": False} for p in promptcheck.presets_of(kind)]
            rows += [{"key": f"{MY}{kind}:{p['name']}", "label": f"{p['name']} (yours)", "mine": True}
                     for p in mine if p["kind"] == kind]
            out[kind] = rows
        return {"presets": out}

    def draft_form() -> dict:
        return ui.draft().whole_state().get("form") or {}

    def kind_of(body) -> str:
        kind = body.get("kind") if isinstance(body, dict) else None
        if kind not in PRESET_KINDS:
            raise ApiError(400, "bad_request", 'kind is "face" or "body".')
        return kind

    @api.get(BASE + "/probe-presets")
    def api_presets() -> Response:
        return reply(listing())

    @api.post(BASE + "/probe-presets/apply")
    def api_preset_apply(body=Depends(json_body)) -> Response:
        """{"kind", "key"} : the prompt and what it should show, with the draft's trigger word and subject filled in
        (the page puts them into probe_<kind>_prompt and probe_<kind>_expect)."""
        if not isinstance(body, dict) or set(body) != {"kind", "key"} or not isinstance(body["key"], str):
            raise ApiError(400, "bad_request", 'The body is {"kind": "face" | "body", "key": <a preset>}.')
        kind, key = kind_of(body), body["key"]
        form = draft_form()
        trigger, subject = run_trigger(form), str(form.get("probe_subject") or "")
        if key.startswith(MY):
            mine = next((p for p in preset_file_load() if f"{MY}{p['kind']}:{p['name']}" == key and p["kind"] == kind),
                        None)
            if mine is None:  # deleted from another page meanwhile
                raise ApiError(404, "preset", "That preset is no longer saved.")
            return reply({"prompt": promptcheck.fill(mine["template"], trigger, subject), "expect": mine["expect"]})
        try:
            p = promptcheck.preset(key)
        except ValueError:
            raise ApiError(404, "preset", "No such preset.") from None
        if p.kind != kind:
            raise ApiError(400, "bad_request", f"That preset is for the {p.kind} probe.")
        return reply({"prompt": promptcheck.build(key, trigger, subject), "expect": p.expect})

    @api.post(BASE + "/probe-presets", dependencies=[Depends(local_only)])
    def api_preset_save(body=Depends(json_body)) -> Response:
        """{"kind", "name"} : save the draft's probe prompt of that kind as a preset of your own (the trigger word and
        subject kept as placeholders). A name already used is replaced, as on the classic page."""
        if not isinstance(body, dict) or set(body) != {"kind", "name"} or not isinstance(body["name"], str):
            raise ApiError(400, "bad_request", 'The body is {"kind": "face" | "body", "name": <the preset\'s name>}.')
        kind = kind_of(body)
        name = " ".join(body["name"].split())
        if not name:
            raise ApiError(400, "bad_request", "Give the preset a name.")
        if len(name) > NAME_MAX:
            raise ApiError(400, "bad_request", f"The name is {NAME_MAX} characters at most.")
        form = draft_form()
        prompt = " ".join(str(form.get(f"probe_{kind}_prompt") or "").split())
        if not prompt:
            raise ApiError(409, "empty", f"Write a {kind} probe prompt first, then save it.")
        trigger, subject = run_trigger(form), str(form.get("probe_subject") or "")
        template = promptcheck.templatize(prompt, trigger, subject)
        save = need("save_probe_presets", "The probe presets")
        with PRESET_LOCK:  # (load, change and write as one step: two saves at once keep both)
            load = cl("load_probe_presets_strict") or preset_file_load
            try:
                presets = list(load())
            except ValueError as e:  # (saving over a file that cannot be read would lose the other presets)
                raise ApiError(409, "save", str(e)) from None
            replaced = any(p["kind"] == kind and p["name"] == name for p in presets)
            presets = [p for p in presets if not (p["kind"] == kind and p["name"] == name)]
            presets.append({"name": name, "kind": kind, "template": template,
                            "expect": str(form.get(f"probe_{kind}_expect") or "")})
            if not save(presets):
                raise ApiError(409, "save", "The probe presets file could not be written.")
        return reply({**listing(), "key": f"{MY}{kind}:{name}", "replaced": replaced, "template": template,
                      "message": f"{'Replaced' if replaced else 'Saved'} the {kind} probe preset '{name}'"})

    @api.post(BASE + "/probe-presets/delete", dependencies=[Depends(local_only)])
    def api_preset_delete(body=Depends(json_body)) -> Response:
        """{"kind", "key"} : delete a preset of your own (the prompt it wrote stays in the draft)."""
        if not isinstance(body, dict) or set(body) != {"kind", "key"} or not isinstance(body["key"], str):
            raise ApiError(400, "bad_request", 'The body is {"kind": "face" | "body", "key": <a preset of yours>}.')
        kind, key = kind_of(body), body["key"]
        if not key.startswith(f"{MY}{kind}:"):
            raise ApiError(400, "bad_request", "Only a preset of your own can be deleted.")
        save = need("save_probe_presets", "The probe presets")
        with PRESET_LOCK:
            presets = preset_file_load()
            kept = [p for p in presets if f"{MY}{p['kind']}:{p['name']}" != key]
            if len(kept) != len(presets) and not save(kept):
                raise ApiError(409, "save", "The probe presets file could not be written.")
        return reply({**listing(), "message": f"Deleted the {kind} probe preset '{key.split(':', 2)[2]}'"})

    register_local_only("POST", f"/api/v1{BASE}/probe-presets")
    register_local_only("POST", f"/api/v1{BASE}/probe-presets/delete")
