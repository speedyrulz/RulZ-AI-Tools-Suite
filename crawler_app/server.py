"""FastAPI app for the crawler UI. Bind to 127.0.0.1 only.

The detection engine runs in-process (image_detection.DetectionService); only llama-server is a
separate process.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterable, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from image_detection import DetectionService, ModelError, ModelServerDown
from image_detection.rubrics import TAG_ID_RE
from pydantic import BaseModel, Field, field_validator, model_validator

from .checklists import ChecklistError, ChecklistStore
from .config import AppSettings
from .folder import pick_folder
from .runs import FINAL_STATUSES, MAX_TAGS, Run, RunManager, RunOptions, close_quietly
from .storage import RunStorage, is_visible, json_bytes, run_tags, sweep_zips
from .urls import normalize_page_url

log = logging.getLogger("crawler_app.server")

class SafeJSONResponse(JSONResponse):
    """JSONResponse that cannot fail on a lone surrogate (half an emoji in a Windows file name): it is
    sent as a JSON escape instead of raising UnicodeEncodeError."""

    def render(self, content: Any) -> bytes:
        return json_bytes(content, allow_nan=False, indent=None, separators=(",", ":"))


STATIC_DIR = Path(__file__).resolve().parent / "static"
# Zips being downloaded are built here (inside the output folder, so on the same drive) and deleted once sent.
ZIP_DIR_NAME = ".zips"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# The spec: the model is overconfident on small regions, so body-detail tags default to 0.8.
_BODY_DETAIL = re.compile(
    r"\b(hands?|fingers?|finger ?nails?|nails?|eyes?|eyelashes|eyebrows?|teeth|tooth|lips?|ears?|nose|"
    r"toes?|feet|foot|freckles?|tattoos?|piercings?|wrists?|knuckles?|moles?|scars?)\b",
    re.IGNORECASE,
)


def suggest_threshold(text: str, rubric: str = "") -> float:
    return 0.8 if _BODY_DETAIL.search(text) or _BODY_DETAIL.search(rubric.split("EXCLUDE:")[0]) else 0.7


class RubricIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=300)


class TagIn(BaseModel):
    id: str
    rubric: str = Field(min_length=1, max_length=2000)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)  # None: the run's `threshold`
    prompt: str = Field(default="", max_length=300)  # the description it was written from, for display

    @field_validator("id")
    @classmethod
    def _valid_id(cls, v: str) -> str:
        if not TAG_ID_RE.fullmatch(v):
            raise ValueError("tag id must be snake_case: lowercase letters, digits, underscores (max 64)")
        return v


class ChecklistIn(BaseModel):
    # Lengths are checked by the store (checklists.py), which owns the rules; these only bound the body.
    name: str = Field(max_length=1000)
    prompt: str = Field(max_length=5000)
    tag_id: str = Field(max_length=200)
    rubric: str = Field(max_length=20000)
    overwrite: bool = False


class ChecklistRenameIn(BaseModel):
    name: str = Field(max_length=1000)
    new_name: str = Field(max_length=1000)


class ChecklistNameIn(BaseModel):
    name: str = Field(max_length=1000)


MAX_LINK_PATTERNS = 20
MAX_LINK_PATTERN_LEN = 200


class RunIn(BaseModel):
    url: str | None = Field(default=None, max_length=2000)  # a website, or...
    folder: str | None = Field(default=None, max_length=1000)  # ...a folder on this PC
    recursive: bool = True
    # The descriptions (1 to 8, ids unique); `tag` is the one-description form older pages send.
    tags: list[TagIn] | None = None
    tag: TagIn | None = None
    mode: Literal["any", "all"] = "any"
    near_duplicates: Literal["off", "strict", "loose"] = "strict"
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    max_pages: int = Field(default=10, ge=1, le=1000)
    max_depth: int = Field(default=3, ge=0, le=20)
    max_images: int = Field(default=300, ge=1, le=10000)
    respect_robots: bool = False
    stay_in_path: bool = False
    page_delay_s: float = Field(default=1.0, ge=0.0, le=30.0)
    prefer_originals: bool = True
    min_megapixels: float = Field(default=0.0, ge=0.0, le=200.0)
    # Set from the typed address, never taken from the client: True when no scheme was typed and "https://" was added.
    scheme_guessed: bool = False
    # Which links a website crawl follows (urls.link_allowed); folder scans ignore them.
    follow_include: list[str] = Field(default_factory=list)
    follow_exclude: list[str] = Field(default_factory=list)

    @field_validator("follow_include", "follow_exclude")
    @classmethod
    def _valid_patterns(cls, v: list[str]) -> list[str]:
        out = [p.strip() for p in v]
        out = [p for p in out if p]
        if len(out) > MAX_LINK_PATTERNS:
            raise ValueError(f"give at most {MAX_LINK_PATTERNS} link patterns per box")
        if any(len(p) > MAX_LINK_PATTERN_LEN for p in out):
            raise ValueError(f"a link pattern can be at most {MAX_LINK_PATTERN_LEN} characters")
        return out

    @model_validator(mode="before")
    @classmethod
    def _note_guessed_scheme(cls, data: Any) -> Any:
        if isinstance(data, dict):
            raw = data.get("url")
            data = {**data, "scheme_guessed": isinstance(raw, str) and bool(raw.strip()) and "://" not in raw}
        return data

    @field_validator("url")
    @classmethod
    def _valid_url(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        v = v.strip()
        if "://" not in v:
            v = "https://" + v
        url = normalize_page_url(v)
        if not url:
            raise ValueError("enter an http(s) website address")
        return url

    @field_validator("folder")
    @classmethod
    def _valid_folder(cls, v: str | None) -> str | None:
        # Only tidied here: checking the disk happens in a worker thread (resolve_folder), since a
        # network path to a sleeping NAS would otherwise freeze the whole app while it times out.
        if v is None or not v.strip():
            return None
        return v.strip().strip('"')

    @model_validator(mode="after")
    def _one_source(self) -> RunIn:
        if bool(self.url) == bool(self.folder):
            raise ValueError("give either a website address or a folder")
        return self

    @model_validator(mode="after")
    def _descriptions(self) -> RunIn:
        if (self.tags is None) == (self.tag is None):
            raise ValueError("give either tags (a list of descriptions) or tag (one), not both")
        if self.tags is None:
            self.tags = [self.tag]
        if not 1 <= len(self.tags) <= MAX_TAGS:
            raise ValueError(f"give 1 to {MAX_TAGS} descriptions")
        ids = [t.id for t in self.tags]
        if len(set(ids)) != len(ids):
            raise ValueError("each description needs its own tag name")
        self.tag = self.tags[0]
        return self

    def run_tags(self) -> list[dict[str, Any]]:
        return [
            {"id": t.id, "rubric": t.rubric, "threshold": self.threshold if t.threshold is None else t.threshold,
             "prompt": t.prompt}
            for t in self.tags or []
        ]


def resolve_folder(folder: str) -> str:
    """The folder to scan as an absolute path; ValueError if it isn't one. Touches the disk: call it
    in a worker thread."""
    path = Path(folder).expanduser()
    if not path.is_dir():
        raise ValueError(f"folder not found: {path}")
    return str(path.resolve())


_FOLDER_RE = re.compile(r"^[\w.-]{1,200}$")


def _summary(name: str, doc: dict[str, Any]) -> dict[str, Any]:
    tag = doc.get("tag") or {}
    tags = run_tags(doc)
    return {
        "id": name,
        "started": doc["started"] if isinstance(doc.get("started"), str) else None,
        "finished": doc["finished"] if isinstance(doc.get("finished"), str) else None,
        "start_url": doc.get("start_url"),
        "source": doc.get("source", "web"),
        "tag": tag.get("id"),  # the first description, for pages older than 1.11.0
        "tags": [t["id"] for t in tags],
        "prompts": [t.get("prompt") or "" for t in tags],
        "mode": doc.get("mode", "any"),
        "threshold": doc.get("threshold"),
        "status": doc.get("status", "done"),
        # matches hidden behind a larger copy (near-duplicates) are not counted
        "matches": sum(1 for m in doc.get("matches") or [] if isinstance(m, dict) and is_visible(m)),
        "stats": doc.get("stats"),
    }


def _stamp(manifest: Path) -> tuple[int, int]:
    st = manifest.stat()
    return st.st_mtime_ns, st.st_size


class HistoryIndex:
    """The run folders under output_dir, read from disk and cached until their matches.json changes:
    a past search with thousands of matches is parsed once, not once per thumbnail, and the history
    list only re-reads the runs that changed."""

    def __init__(self, output_dir: Path, keep_runs: int = 16):
        self.output_dir = output_dir
        self.keep_runs = keep_runs
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, tuple[tuple[int, int], RunStorage]] = OrderedDict()
        self._summaries: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

    def storage(self, name: str) -> RunStorage:
        """Raises FileNotFoundError if the folder has no matches.json, ValueError if it is unreadable."""
        folder = self.output_dir / name
        stamp = _stamp(folder / "matches.json")
        with self._lock:
            hit = self._runs.get(name)
            if hit is not None and hit[0] == stamp:
                self._runs.move_to_end(name)
                return hit[1]
        st = RunStorage.load(folder)
        with self._lock:
            self._runs[name] = (stamp, st)
            self._runs.move_to_end(name)
            while len(self._runs) > self.keep_runs:
                self._runs.popitem(last=False)
        return st

    def summaries(self, limit: int = 300) -> list[dict[str, Any]]:
        """One summary per run folder (those with a matches.json), newest first."""
        items: list[dict[str, Any]] = []
        found: set[str] = set()
        if self.output_dir.is_dir():
            for folder in self.output_dir.iterdir():
                manifest = folder / "matches.json"
                try:
                    stamp = _stamp(manifest)
                except OSError:
                    continue
                found.add(folder.name)
                with self._lock:
                    hit = self._summaries.get(folder.name)
                if hit is None or hit[0] != stamp:
                    try:
                        doc = json.loads(manifest.read_text(encoding="utf-8"))
                        if not isinstance(doc, dict):
                            continue
                        summary = _summary(folder.name, doc)
                    except (OSError, ValueError, TypeError, AttributeError) as e:
                        # unreadable, or not shaped like a matches.json ("tag": "x"): that folder is left out
                        if not isinstance(e, OSError):
                            log.warning("history: skipping %s: %s: %s", folder.name, type(e).__name__, e)
                        continue
                    hit = (stamp, summary)
                    with self._lock:
                        self._summaries[folder.name] = hit
                items.append(dict(hit[1]))  # a copy: callers add the live run's state to it
        with self._lock:
            for gone in set(self._summaries) - found:
                del self._summaries[gone]
        items.sort(key=lambda i: (i["started"] or "", i["id"]), reverse=True)
        return items[:limit]


def _host_name(host_header: str) -> str:
    try:
        return (urlsplit("//" + host_header).hostname or "").lower()
    except ValueError:
        return ""


def _attachment(filename: str) -> str:
    """Content-Disposition for a download, with the RFC 5987 form for names that aren't plain ASCII.
    Control characters (a line break could split the header) are dropped."""
    filename = "".join(ch for ch in filename if ch.isprintable()) or "download"
    if filename.isascii() and '"' not in filename and "\\" not in filename:
        return f'attachment; filename="{filename}"'
    return f"attachment; filename*=utf-8''{quote(filename)}"


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json_bytes(event).decode('utf-8')}\n\n"


def create_app(
    settings: AppSettings | None = None,
    service: DetectionService | None = None,
    browser: Any | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> FastAPI:
    """`service` and `browser` can be injected (tests); otherwise the real engine and Chromium are started.
    `allowed_hosts`: host names the app answers to besides this PC's own (127.0.0.1, localhost, ::1);
    "*" allows any. Default: CRAWLER_ALLOWED_HOSTS, comma-separated."""
    settings = settings or AppSettings()
    if allowed_hosts is None:
        allowed_hosts = os.environ.get("CRAWLER_ALLOWED_HOSTS", "").split(",")
    hosts = LOOPBACK_HOSTS | {h.strip().lower() for h in allowed_hosts if h.strip()}
    history = HistoryIndex(settings.output_dir)
    checklists = ChecklistStore(settings.checklists_path)
    zip_dir = settings.output_dir / ZIP_DIR_NAME

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(sweep_zips, zip_dir, 0)  # zips older versions left behind
        svc = service or DetectionService()
        pw = None
        relaunch = None
        b = browser
        if b is None:
            from playwright.async_api import async_playwright

            pw = await async_playwright().start()

            async def launch_chromium():
                return await pw.chromium.launch(headless=settings.headless)

            relaunch = launch_chromium
            b = await relaunch()
        app.state.manager = RunManager(settings, svc, b, relaunch=relaunch)
        try:
            yield
        finally:
            await app.state.manager.shutdown()
            if pw is not None:
                await close_quietly("browser", app.state.manager.browser.close)  # a hung Chromium must not hold up shutdown
                await close_quietly("Playwright driver", pw.stop)
            if service is None:
                await svc.aclose()

    app = FastAPI(title="RulZ Image Crawler", lifespan=lifespan, default_response_class=SafeJSONResponse)

    @app.middleware("http")
    async def _this_pc_only(request: Request, call_next):
        """Only pages served by this app may use it. The Host check stops DNS rebinding (a web page whose
        domain is switched to 127.0.0.1 to read the API and start folder scans); the Origin check stops
        other sites' pages from sending POSTs (starting runs, opening the folder picker)."""
        host = request.headers.get("host", "")
        if "*" not in hosts and _host_name(host) not in hosts:
            return SafeJSONResponse(status_code=403, content={"error": "unknown host"})
        # Also with "*" (any host, e.g. --host 0.0.0.0): the app's own page sends its own address as
        # Origin, another site's page never may.
        origin = request.headers.get("origin")
        if origin is not None and request.method not in ("GET", "HEAD", "OPTIONS"):
            if urlsplit(origin).netloc.lower() != host.lower():
                return SafeJSONResponse(status_code=403, content={"error": "cross-site request refused"})
        return await call_next(request)

    def _manager(request: Request) -> RunManager:
        return request.app.state.manager

    def _run(request: Request, run_id: str) -> Run:
        run = _manager(request).get(run_id)
        if run is None:
            raise HTTPException(404, "no such run")
        return run

    @app.exception_handler(ModelServerDown)
    async def _down(_: Request, exc: ModelServerDown):
        log.warning("model server down: %s", exc)
        return SafeJSONResponse(status_code=503, content={"error": "model server down"})

    @app.get("/api/health")
    async def health(request: Request):
        return await _manager(request).svc.health()

    @app.get("/_rulz/status")
    async def rulz_status(request: Request):
        """What the tray supervisor (rulz_tray.py) asks before it quits the app: {"busy", "what", "urls"}. Busy = a
        search or folder scan that is still going (running or paused; a finished one is saved on disk). Cheap, and
        never raises: whatever cannot be read counts as not busy."""
        count = 0
        try:
            count = sum(1 for r in list(_manager(request).runs.values()) if not r.finished)
        except Exception:  # noqa: BLE001 - e.g. the app is still starting and has no manager yet
            pass
        what = "" if count == 0 else ("A search or folder scan" if count == 1 else f"{count} searches or folder scans")
        return {"busy": count > 0, "what": what, "urls": []}

    @app.post("/_rulz/quit")
    def rulz_quit(request: Request):
        """The tray's Quit: a graceful stop (the lifespan's cleanup runs: runs saved, Chromium closed), see
        rulz_quit_allowed. 503 when this app is not run by main() (nothing to stop it with): the tray then ends it."""
        server = getattr(request.app.state, "uvicorn_server", None)
        if server is None and rulz_quit_allowed(request.client.host if request.client else "", request.headers):
            return SafeJSONResponse(status_code=503, content={"error": "not run by uvicorn.Server"})
        return rulz_quit_answer(request, lambda: setattr(server, "should_exit", True))

    @app.post("/api/rubric")
    async def rubric(body: RubricIn, request: Request):
        try:
            out = await _manager(request).svc.expand_tag(body.prompt)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except ModelError as e:
            raise HTTPException(502, str(e))
        return {**out, "suggested_threshold": suggest_threshold(body.prompt, out["rubric"])}

    # ---- saved checklists ----

    async def _checklist_call(fn, *args):
        """Runs a ChecklistStore call in a worker thread; its refusals become HTTP errors."""
        try:
            return await asyncio.to_thread(fn, *args)
        except ChecklistError as e:
            raise HTTPException(e.status, e.message)

    @app.get("/api/checklists")
    async def checklists_list():
        # suggested_threshold is not stored: it is worked out as for a freshly generated checklist, so
        # picking a saved one fills the page the same way.
        items = await _checklist_call(checklists.list_all)
        return {"checklists": [{**c, "suggested_threshold": suggest_threshold(c["prompt"], c["rubric"])} for c in items]}

    @app.post("/api/checklists")
    async def checklists_save(body: ChecklistIn):
        return await _checklist_call(
            checklists.save, body.name, body.prompt, body.tag_id, body.rubric, body.overwrite
        )

    @app.post("/api/checklists/rename")
    async def checklists_rename(body: ChecklistRenameIn):
        return await _checklist_call(checklists.rename, body.name, body.new_name)

    @app.post("/api/checklists/delete")
    async def checklists_delete(body: ChecklistNameIn):
        await _checklist_call(checklists.delete, body.name)
        return {"deleted": body.name}

    @app.post("/api/runs")
    async def create_run(body: RunIn, request: Request):
        mgr = _manager(request)
        folder = None
        if body.folder:
            try:
                folder = await asyncio.to_thread(resolve_folder, body.folder)
            except (ValueError, OSError) as e:
                raise HTTPException(422, str(e))
        if (await mgr.svc.health())["server"] != "up":
            raise ModelServerDown("health check failed")
        if not folder:
            await mgr.ensure_browser()
        # No await from here to create(): two identical Start clicks cannot both pass. A page reloaded
        # during a slow start would otherwise start a second run on the same GPUs.
        source = os.path.normcase(folder) if folder else body.url
        wanted = sorted((t.id, t.rubric) for t in body.tags)
        for other in mgr.runs.values():
            if (
                other.status not in FINAL_STATUSES
                and (os.path.normcase(other.opts.folder) if other.opts.folder else other.opts.url) == source
                and other.opts.mode == body.mode
                and sorted((t["id"], t["rubric"]) for t in other.opts.tags) == wanted
                # link patterns tell website searches apart; folder scans ignore them
                and (
                    folder is not None
                    or (other.opts.follow_include == body.follow_include and other.opts.follow_exclude == body.follow_exclude)
                )
            ):
                raise HTTPException(409, "This search is already running.")
        run = mgr.create(
            RunOptions(
                url=body.url or "",
                folder=folder,
                recursive=body.recursive,
                tags=body.run_tags(),
                mode=body.mode,
                near_duplicates=body.near_duplicates,
                threshold=body.threshold,
                max_pages=body.max_pages,
                max_depth=body.max_depth,
                max_images=body.max_images,
                respect_robots=body.respect_robots,
                stay_in_path=body.stay_in_path,
                page_delay_s=body.page_delay_s,
                prefer_originals=body.prefer_originals,
                min_megapixels=body.min_megapixels,
                scheme_guessed=body.scheme_guessed,
                follow_include=body.follow_include,
                follow_exclude=body.follow_exclude,
            )
        )
        return {"run_id": run.id}

    @app.post("/api/pick-folder")
    async def pick_folder_dialog():
        try:
            return {"folder": await asyncio.to_thread(pick_folder)}
        except Exception as e:  # noqa: BLE001 - no desktop session, Tk missing, ...
            raise HTTPException(501, f"folder picker unavailable: {e}")

    @app.get("/api/runs")
    async def list_runs(request: Request):
        return [
            {"id": r.id, "status": r.status, "url": r.opts.folder or r.opts.url, "tag": r.opts.tag_id,
             "tags": [t["id"] for t in r.opts.tags], "matches": r.stats["matches"]}
            for r in _manager(request).runs.values()
        ]

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str, request: Request):
        return _run(request, run_id).snapshot()

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request):
        run = _run(request, run_id)

        async def stream():
            q = run.subscribe()  # subscribe before the snapshot so no event is missed
            try:
                yield _sse({"type": "snapshot", "run": run.snapshot()})
                if run.finished:
                    return
                while True:
                    if await request.is_disconnected():
                        return
                    try:
                        # short, so a closed tab is noticed (and unsubscribed) within seconds
                        ev = await asyncio.wait_for(q.get(), 5)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield _sse(ev)
                    if ev["type"] == "status" and ev["status"] in FINAL_STATUSES:
                        # the stats event published with it follows immediately
                        while not q.empty():
                            yield _sse(q.get_nowait())
                        return
            finally:
                run.unsubscribe(q)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.post("/api/runs/{run_id}/pause")
    async def pause(run_id: str, request: Request):
        run = _run(request, run_id)
        run.pause()
        return {"status": run.status}

    @app.post("/api/runs/{run_id}/resume")
    async def resume(run_id: str, request: Request):
        run = _run(request, run_id)
        if run.status == "paused":
            seen = run.control_count
            up = (await run.svc.health())["server"] == "up"
            if run.control_count != seen:
                # Pause, Cancel or another Resume came in while the health check ran: this stale Resume
                # must not undo the user's later choice (nor report an error for it).
                return {"status": run.status}
            if not up:
                raise ModelServerDown("health check failed on resume")
        run.resume()
        return {"status": run.status}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel(run_id: str, request: Request):
        run = _run(request, run_id)
        run.cancel()
        await run.wait_bounded()  # not wait(): a hung browser must not hang this request (the run goes on ending by itself)
        return {"status": run.status}

    def _send_zip(st: RunStorage, min_confidence: float, tag: str | None = None) -> StreamingResponse:
        # Streamed while it is made (see RunStorage.iter_zip); the generator runs in a worker thread.
        if tag is not None and (not TAG_ID_RE.fullmatch(tag) or tag not in st.tag_ids()):
            raise HTTPException(422, "that search has no description with this tag name")
        return StreamingResponse(
            st.iter_zip(min_confidence, tag),
            media_type="application/zip",
            headers={"Content-Disposition": _attachment(f"{st.folder.name}{'' if tag is None else '_' + tag}.zip")},
        )

    @app.get("/api/runs/{run_id}/zip")
    async def download_zip(run_id: str, request: Request, min_confidence: float = 0.0, tag: str | None = None):
        run = _run(request, run_id)
        if run.storage is None:
            raise HTTPException(409, "run has no output yet")
        return _send_zip(run.storage, min_confidence, tag)

    @app.get("/api/runs/{run_id}/files/{name}")
    async def download_file(run_id: str, name: str, request: Request):
        run = _run(request, run_id)
        # Only names this run saved are served, so no path can escape the run folder.
        if run.storage is None or not run.storage.has_file(name):
            raise HTTPException(404, "no such file")
        if not await asyncio.to_thread((run.storage.folder / name).is_file):  # deleted by hand
            raise HTTPException(404, "no such file")
        return FileResponse(run.storage.folder / name)

    # ---- history: every run folder on disk, including ones from before this app was started ----

    def _history_storage(name: str) -> RunStorage:
        if not _FOLDER_RE.fullmatch(name) or name.strip(".") == "":
            raise HTTPException(404, "no such run folder")
        try:
            return history.storage(name)
        except FileNotFoundError:
            raise HTTPException(404, "no such run folder")
        except (OSError, ValueError) as e:
            raise HTTPException(500, f"could not read matches.json: {e}")

    @app.get("/api/history")
    async def history_list(request: Request):
        live = {r.storage.folder.name: r for r in _manager(request).runs.values() if r.storage}
        items = await asyncio.to_thread(history.summaries)
        for item in items:
            run = live.get(item["id"])
            if run is not None:
                item.update(status=run.status, run_id=run.id, matches=run.stats["matches"])
            elif item["status"] in ("running", "paused", "starting"):
                item["status"] = "interrupted"  # the app stopped while it ran; its matches are kept
        return items

    @app.get("/api/history/{name}")
    async def history_run(name: str):
        st = await asyncio.to_thread(_history_storage, name)
        # format-1 runs read as one description; hidden matches (replaced_by) are listed, the page skips them
        return {**st.view(), "id": name, "folder": str(st.folder)}

    @app.get("/api/history/{name}/files/{file}")
    async def history_file(name: str, file: str):
        st = await asyncio.to_thread(_history_storage, name)
        # Only names listed in matches.json, so no path can escape; the listing is cached, so check
        # the file is still there (it may have been deleted by hand since).
        if not st.has_file(file) or not await asyncio.to_thread((st.folder / file).is_file):
            raise HTTPException(404, "no such file")
        return FileResponse(st.folder / file)

    @app.get("/api/history/{name}/zip")
    async def history_zip(name: str, min_confidence: float = 0.0, tag: str | None = None):
        st = await asyncio.to_thread(_history_storage, name)
        return _send_zip(st, min_confidence, tag)

    if (STATIC_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    else:

        @app.get("/")
        async def root():
            return {"app": "prompt-gated image crawler", "ui": "not built yet (Phase 3)", "api": "/docs"}

    return app


RULZ_TRAY_TOKEN_ENV = "RULZ_TRAY_TOKEN"
# taken out of the environment as this module loads, so that the programs this app starts (a console WebUI of
# another app among them) do not get it: only this server answers to it
_RULZ_TRAY_TOKEN = __import__("os").environ.pop(RULZ_TRAY_TOKEN_ENV, "")
_QUIT_LOOPBACK_CLIENTS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_QUIT_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
# a request that came through a proxy or a tunnel (tailscale serve, the vast.ai portal: they connect from 127.0.0.1 too)
_QUIT_PROXY_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded", "x-forwarded-host",
                       "x-forwarded-proto", "cf-connecting-ip", "via")


def rulz_quit_allowed(client_host: str, headers, env=None) -> bool:
    """POST /_rulz/quit is for the tray program (rulz_tray.py) that started this server, only: it put a random token in
    the server's environment (RULZ_TRAY_TOKEN) and sends it back as X-RulZ-Tray-Token. Also from this computer only (a
    loopback address and Host name, no proxy headers). No token in the environment (a console start, a vast.ai
    instance): never."""
    import os
    import secrets

    if env is None:
        token = os.environ.get(RULZ_TRAY_TOKEN_ENV) or _RULZ_TRAY_TOKEN
    else:
        token = env.get(RULZ_TRAY_TOKEN_ENV, "")
    if not token or client_host not in _QUIT_LOOPBACK_CLIENTS or any(h in headers for h in _QUIT_PROXY_HEADERS):
        return False
    host = (headers.get("host") or "").strip().lower()
    if host.startswith("["):  # [::1] or [::1]:port, nothing else
        name, _, rest = host[1:].partition("]")
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    else:
        name, colon, port = host.partition(":")
        if colon and not port.isdigit():
            return False
    if name not in _QUIT_LOOPBACK_NAMES:
        return False
    return secrets.compare_digest((headers.get("x-rulz-tray-token") or "").encode(), token.encode())


def rulz_quit_answer(request, shutdown):
    """The answer to POST /_rulz/quit: 403 unless rulz_quit_allowed; else 202, and `shutdown` (a graceful stop: the
    app's shutdown hooks run) a moment later, once the answer has gone out."""
    import threading

    from starlette.responses import JSONResponse

    if not rulz_quit_allowed(request.client.host if request.client else "", request.headers):
        return JSONResponse({"error": "refused"}, status_code=403)
    timer = threading.Timer(0.3, shutdown)
    timer.daemon = True
    timer.start()
    return JSONResponse({"quitting": True}, status_code=202)


def main() -> None:
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(description="Prompt-gated image crawler (local web app)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default="info")
    args = p.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # The UI polls /api/health every 5 s; don't log every llama-server request that causes.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Listening on another address means the person wants to reach it by that name (or, for 0.0.0.0,
    # from anywhere on the network): let those requests through the host check.
    extra = os.environ.get("CRAWLER_ALLOWED_HOSTS", "").split(",")
    if args.host not in LOOPBACK_HOSTS:
        extra.append("*" if args.host in ("0.0.0.0", "::") else args.host)
    app = create_app(allowed_hosts=extra)
    # uvicorn.Server, not uvicorn.run: POST /_rulz/quit (the tray's Quit) stops it gracefully through this handle
    # timeout_graceful_shutdown: an open tab's progress stream (/api/runs/{id}/events) never ends by itself, and
    # uvicorn would wait for it forever before the lifespan's cleanup (saving runs, closing Chromium) could run
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level=args.log_level,
                                           timeout_graceful_shutdown=5))
    app.state.uvicorn_server = server
    server.run()
    if not server.started:  # (as uvicorn.run: the port was taken, or the start failed)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
