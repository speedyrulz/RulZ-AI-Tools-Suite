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
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from image_detection import DetectionService, ModelError, ModelServerDown
from image_detection.rubrics import TAG_ID_RE
from pydantic import BaseModel, Field, StrictBool, ValidationError, field_validator, model_validator

from .checklists import ChecklistError, ChecklistStore
from .config import AppSettings
from .folder import pick_folder
from .library import already_saved_view, read_already_saved
from .review import (
    CAPPED_MESSAGE, NEAR_MISSES_FILE, REVIEW_DIR, LabelError, LabelStore, export_labels, iter_export_zip, near_miss_path,
    measure_marks, public_near_miss, read_near_misses, scan_root_of, wrong_examples,
)
from .runs import BROWSER_DOWN_MESSAGE, FINAL_STATUSES, MAX_TAGS, Run, RunManager, RunOptions, close_quietly
from .search_queue import QueueError, QueueNotNow, QueueRunner, QueueStore
from .seen import SEEN_FILE
from .storage import (
    RUN_FOLDER_RE, RemovedError, RunStorage, is_visible, joined, json_bytes, read_removed, removed_stamp, run_tags,
    set_removed, sweep_zips,
)
from .urls import normalize_page_url
from . import rulz_sendto, thumbs
from .dataset_export import register_export_routes, select_items
from .signin import LOCAL_ONLY_MESSAGE as SIGNIN_LOCAL_ONLY
from .signin import has_scheme, register_signin_routes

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
    # 1.13.0: crawl with the saved sign-in of the start address's site (signin.py). Only this flag: the site is
    # always worked out from the address, never taken from the client. Folder scans ignore it.
    use_signin: StrictBool = False
    # Follow each page's "next page" link, also past Max link depth. Off unless asked for, so that queued searches and
    # past searches stored without it run as they did; the page always sends it.
    follow_next: bool = False
    # 1.20.0: leave out pictures that any past search already saved (library.py), for websites and folders.
    skip_saved: StrictBool = False
    # 1.22.0: press Load more and collect while scrolling. Never with a saved sign-in, and folder scans have no buttons:
    # stored as false then, whatever was sent.
    load_more: StrictBool = False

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
            data = {**data, "scheme_guessed": isinstance(raw, str) and bool(raw.strip()) and not has_scheme(raw)}
        return data

    @field_validator("url")
    @classmethod
    def _valid_url(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        v = v.strip()
        if not has_scheme(v):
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
        if self.folder:
            self.use_signin = False  # a folder scan has no site to sign in to
        if self.folder or self.use_signin:
            self.load_more = False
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


class LabelIn(BaseModel):
    tag_id: str = Field(max_length=64)
    key: str = Field(min_length=1, max_length=300)  # a match's file name, or "nm:<sha256>" for a near-miss
    value: StrictBool | None  # true = it really matches the description, false = it does not, null = clear the mark


class RemovedIn(BaseModel):
    file: str = Field(min_length=1, max_length=300)  # a match's file name
    removed: StrictBool  # true = take it out of the search's results, false = put it back


class SuggestIn(BaseModel):
    tag_id: str = Field(max_length=64)
    rubric: str | None = Field(default=None, max_length=2000)  # the checklist to improve; default: the run's own


class RecheckIn(BaseModel):
    """A re-check of an earlier search's pictures: the descriptions to use (their checklists replace the old
    ones), and optionally another mode / near-duplicate setting."""

    tags: list[TagIn] = Field(min_length=1, max_length=MAX_TAGS)
    mode: Literal["any", "all"] | None = None
    near_duplicates: Literal["off", "strict", "loose"] | None = None

    @model_validator(mode="after")
    def _unique(self) -> RecheckIn:
        ids = [t.id for t in self.tags]
        if len(set(ids)) != len(ids):
            raise ValueError("each description needs its own tag name")
        return self


class QueueMoveIn(BaseModel):
    id: str = Field(max_length=64)
    direction: Literal["up", "down"]


class QueueIdIn(BaseModel):
    id: str = Field(max_length=64)


def run_options(body: RunIn, folder: str | None, **extra: Any) -> RunOptions:
    return RunOptions(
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
        use_signin=body.use_signin,
        follow_next=body.follow_next,
        skip_saved=body.skip_saved,
        load_more=body.load_more,
        **extra,
    )


def _source_key(o: RunOptions) -> str:
    """What a search reads, for telling apart searches that would do the same work."""
    if o.recheck_from is not None:
        return f"recheck:{o.recheck_from}"
    return os.path.normcase(o.folder) if o.folder else o.url


def run_in_from_meta(meta: dict[str, Any]) -> RunIn:
    """A finished run's own start request, rebuilt from its matches.json (format 1 runs too), for "Run again".
    ValueError when it cannot be: a re-check has no source of its own, and a damaged file may not validate."""
    if meta.get("source") == "recheck":
        raise ValueError("A re-check has nothing of its own to run again; run the original search again instead.")
    opts = meta.get("options") if isinstance(meta.get("options"), dict) else {}
    data: dict[str, Any] = {
        k: opts[k] for k in RunIn.model_fields
        if k in opts and k not in ("url", "folder", "tag", "tags", "mode", "near_duplicates", "scheme_guessed")
    }
    data["tags"] = [
        {"id": t["id"], "rubric": t.get("rubric", ""), "threshold": t.get("threshold"), "prompt": t.get("prompt") or ""}
        for t in run_tags(meta)
    ]
    data["mode"] = meta.get("mode") if meta.get("mode") in ("any", "all") else "any"
    # a run from before 1.11.0 had no near-duplicate filter: "the same settings" means off
    data["near_duplicates"] = meta.get("near_duplicates") if meta.get("near_duplicates") in ("off", "strict", "loose") else "off"
    start = meta.get("start_url")
    if meta.get("source") == "folder":
        data["folder"] = opts.get("folder") or start
    else:
        data["url"] = opts.get("url") or start
    try:
        body = RunIn(**data)
    except ValidationError as e:
        raise ValueError(f"That search's settings cannot be read: {e.errors()[0]['msg']}") from e
    body.scheme_guessed = bool(opts.get("scheme_guessed"))
    return body


def resolve_folder(folder: str) -> str:
    """The folder to scan as an absolute path; ValueError if it isn't one. Touches the disk: call it
    in a worker thread."""
    try:
        path = Path(folder).expanduser()
    except RuntimeError:  # "~name" of a user this PC does not know: a folder that may really be called that
        path = Path(folder)
    if not path.is_dir():
        raise ValueError(f"folder not found: {path}")
    return str(path.resolve())


_FOLDER_RE = RUN_FOLDER_RE


def _summary(name: str, doc: dict[str, Any], removed: frozenset[str] = frozenset()) -> dict[str, Any]:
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
        # matches hidden behind a larger copy (near-duplicates), and those the user removed, are not counted
        "matches": sum(1 for m in doc.get("matches") or [] if isinstance(m, dict) and is_visible(m)
                       and not (isinstance(m.get("file"), str) and m["file"] in removed)),
        "stats": doc.get("stats"),
    }


def _stamp(manifest: Path) -> tuple[int, int]:
    st = manifest.stat()
    return st.st_mtime_ns, st.st_size


NearMisses = tuple[list[dict[str, Any]], bool, dict[str, dict[str, Any]]]
KEEP_ENTRIES = 30_000  # past searches kept in memory hold at most this many matches together (the newest always stays)
KEEP_NEAR = 4  # past searches whose near-misses are kept in memory (at most 1,000 each)


class HistoryIndex:
    """The run folders under output_dir, read from disk and cached until their matches.json (or removed.json) changes:
    a past search with thousands of matches is parsed once, not once per thumbnail, and the history
    list only re-reads the runs that changed."""

    def __init__(self, output_dir: Path, keep_runs: int = 16):
        self.output_dir = output_dir
        self.keep_runs = keep_runs
        self._lock = threading.Lock()
        self._loading: dict[str, threading.Lock] = {}  # one per run folder that was asked for
        self._runs: OrderedDict[str, tuple[tuple[int, int], RunStorage]] = OrderedDict()
        self._summaries: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        self._near: OrderedDict[str, tuple[tuple[int, int], NearMisses]] = OrderedDict()

    def storage(self, name: str) -> RunStorage:
        """Raises FileNotFoundError if the folder has no matches.json, ValueError if it is unreadable. The removed
        pictures are as they were when it was last looked at: see fresh()."""
        folder = self.output_dir / name
        st = self._cached(name, _stamp(folder / "matches.json"))
        if st is not None:
            return st
        with self._lock:
            guard = self._loading.setdefault(name, threading.Lock())
        # A page of thumbnails asks for one run many times at once: one loads it, the others of this name wait.
        with guard:
            stamp = _stamp(folder / "matches.json")  # before reading, so a change meanwhile is read next time
            st = self._cached(name, stamp)
            if st is not None:
                return st
            st = RunStorage.load(folder)
            with self._lock:
                self._runs[name] = (stamp, st)
                self._runs.move_to_end(name)
                total = sum(len(s.entries) for _, s in self._runs.values())
                while len(self._runs) > self.keep_runs or (len(self._runs) > 1 and total > KEEP_ENTRIES):
                    total -= len(self._runs.popitem(last=False)[1][1].entries)
        return st

    def fresh(self, name: str) -> RunStorage:
        """storage(), with the removed pictures as they are on disk now (a hand edit of removed.json is noticed)."""
        st = self.storage(name)
        st.refresh_removed()
        return st

    def _cached(self, name: str, stamp: tuple[int, int]) -> RunStorage | None:
        with self._lock:
            hit = self._runs.get(name)
            if hit is None or hit[0] != stamp:
                return None
            self._runs.move_to_end(name)
            return hit[1]

    def near_misses(self, name: str) -> NearMisses:
        """(the near-misses, capped?, sha256 -> near-miss) of a run folder (see read_near_misses), read again only when
        its near_misses.json changed: the Review tab asks for one picture at a time. Shared: never change them."""
        folder = self.output_dir / name
        try:
            stamp = _stamp(folder / REVIEW_DIR / NEAR_MISSES_FILE)  # before reading, as in storage()
        except OSError:
            return [], False, {}
        with self._lock:
            hit = self._near.get(name)
            if hit is not None and hit[0] == stamp:
                self._near.move_to_end(name)
                return hit[1]
        near, capped = read_near_misses(folder)
        by_sha: dict[str, dict[str, Any]] = {}
        for n in near:
            by_sha.setdefault(n["sha256"], n)
        found = (near, capped, by_sha)
        if near:  # one that could not be read just now is looked at again
            with self._lock:
                self._near[name] = (stamp, found)
                self._near.move_to_end(name)
                while len(self._near) > KEEP_NEAR:
                    self._near.popitem(last=False)
        return found

    def summaries(self) -> list[dict[str, Any]]:
        """One summary per run folder (those with a matches.json), newest first."""
        items: list[dict[str, Any]] = []
        found: set[str] = set()
        if self.output_dir.is_dir():
            for folder in self.output_dir.iterdir():
                manifest = folder / "matches.json"
                try:
                    stamp: tuple[Any, ...] = _stamp(manifest)
                except OSError:
                    continue
                try:
                    stamp += (removed_stamp(folder),)
                except OSError:
                    stamp += ("locked",)
                if not _FOLDER_RE.fullmatch(folder.name):  # no history route would open it (a very long name, say)
                    log.warning("history: skipping %r: rename the folder to open it here", folder.name)
                    continue
                found.add(folder.name)
                with self._lock:
                    hit = self._summaries.get(folder.name)
                if hit is None or hit[0] != stamp:
                    try:
                        doc = json.loads(manifest.read_text(encoding="utf-8"))
                        if not isinstance(doc, dict):
                            continue
                        # a list that cannot be used takes nothing out: the search itself shows every picture then too
                        gone = read_removed(folder)
                        summary = _summary(folder.name, doc, gone.names)
                        json.dumps(summary, allow_nan=False)  # ValueError: a number no answer can hold (1e400, NaN)
                    except (OSError, ValueError, TypeError, AttributeError) as e:
                        # unreadable, or not shaped like a matches.json ("tag": "x"): that folder is left out
                        if not isinstance(e, OSError):
                            log.warning("history: skipping %s: %s: %s", folder.name, type(e).__name__, e)
                        continue
                    hit = (stamp, summary)
                    if gone.state != "locked":  # that one is read again the next time
                        with self._lock:
                            self._summaries[folder.name] = hit
                # a copy: callers add the live run's state to it. has_seen is not cached with the summary: a run's
                # seen.json.gz is written before its matches.json ends, but a stat is cheap and always right.
                items.append({**hit[1], "has_seen": (folder / SEEN_FILE).is_file()})
        with self._lock:
            for gone in set(self._summaries) - found:
                del self._summaries[gone]
        items.sort(key=lambda i: (i["started"] or "", i["id"]), reverse=True)
        return items


def _host_name(host_header: str) -> str:
    try:
        return (urlsplit("//" + host_header).hostname or "").lower()
    except ValueError:
        return ""


def _origin_host(origin: str) -> str:
    """The host[:port] of an Origin header; "" (which matches no Host) for one that cannot be read."""
    try:
        return urlsplit(origin).netloc.lower()
    except ValueError:
        return ""


def _attachment(filename: str) -> str:
    """Content-Disposition for a download, with the RFC 5987 form for names that aren't plain ASCII.
    Control characters (a line break could split the header) are dropped."""
    filename = "".join(ch for ch in filename if ch.isprintable()) or "download"
    if filename.isascii() and '"' not in filename and "\\" not in filename:
        return f'attachment; filename="{filename}"'
    return f"attachment; filename*=utf-8''{quote(filename)}"


def _sse(event: dict[str, Any]) -> bytes:
    return b"".join((b"event: ", event["type"].encode("utf-8"), b"\ndata: ", json_bytes(event), b"\n\n"))


async def _picture(request: Request, path: Path, thumb: str) -> Response:
    """The picture as it is, or for ?thumb=1 (the page's cards) a small copy of a large JPEG made in memory. The browser
    keeps that copy but asks each time (a deleted picture must show as missing), and is told without a decode when the
    one it has is still right."""
    if thumb == "1":
        try:  # looked at before the picture is read: one replaced meanwhile gets another ETag the next time
            etag = thumbs.etag(await asyncio.to_thread(path.stat))
        except OSError:  # deleted since the caller looked
            raise HTTPException(404, "no such file")
        headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
        if etag in (tag.strip().removeprefix("W/") for tag in request.headers.get("if-none-match", "").split(",")):
            return Response(status_code=304, headers=headers)
        data = await asyncio.get_running_loop().run_in_executor(thumbs.POOL, thumbs.make_thumb, path)
        if data is not None:
            # named as what it is: "Save image as" on a card must not pass for the original
            name = _attachment(f"preview-{path.stem}.jpg").replace("attachment", "inline", 1)
            return Response(data, media_type="image/jpeg", headers={**headers, "Content-Disposition": name})
    return FileResponse(path)


def create_app(
    settings: AppSettings | None = None,
    service: DetectionService | None = None,
    browser: Any | None = None,
    allowed_hosts: Iterable[str] | None = None,
    signin_launcher: Any | None = None,
    send_start: Any | None = None,
) -> FastAPI:
    """`service` and `browser` can be injected (tests); otherwise the real engine and Chromium are started.
    `send_start` opens the suite launcher's shortcut for Send to (rulz_sendto.send's `start`; Explorer by default).
    `allowed_hosts`: host names the app answers to besides this PC's own (127.0.0.1, localhost, ::1);
    "*" allows any. Default: CRAWLER_ALLOWED_HOSTS, comma-separated."""
    settings = settings or AppSettings()
    if allowed_hosts is None:
        allowed_hosts = os.environ.get("CRAWLER_ALLOWED_HOSTS", "").split(",")
    hosts = LOOPBACK_HOSTS | {h.strip().lower() for h in allowed_hosts if h.strip()}
    history = HistoryIndex(settings.output_dir)
    checklists = ChecklistStore(settings.checklists_path)
    queue_store = QueueStore(settings.queue_path)
    labels_store = LabelStore()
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

            async def launch_chromium():
                nonlocal pw
                try:
                    if pw is None:
                        pw = await async_playwright().start()
                    return await pw.chromium.launch(headless=settings.headless)
                except Exception as e:  # noqa: BLE001 - perhaps only Playwright's driver process has died
                    log.warning("Chromium did not start (%s); trying with a new Playwright driver", type(e).__name__)
                # The old driver is stopped only once the new one has a browser: when Chromium cannot start at all,
                # nothing that still works is ended.
                fresh = await async_playwright().start()
                try:
                    started = await fresh.chromium.launch(headless=settings.headless)
                except BaseException:
                    await close_quietly("Playwright driver", fresh.stop)
                    raise
                old, pw = pw, fresh
                if old is not None:
                    await close_quietly("old Playwright driver", old.stop)
                return started

            relaunch = launch_chromium
        app.state.manager = RunManager(settings, svc, b, relaunch=relaunch)
        # Not waited for: Chromium takes longer to start than all the rest, and the page needs none.
        first_start = asyncio.create_task(app.state.manager.start_browser()) if relaunch else None

        async def model_up() -> bool:
            return (await app.state.manager.svc.health())["server"] == "up"

        runner = QueueRunner(
            queue_store, start_queue_item, lambda: app.state.manager.runs, tick_s=settings.queue_tick_s, ready=model_up
        )
        app.state.queue_runner = runner
        runner.start_task()
        try:
            yield
        finally:
            # The queue first: a search it started is cancelled by the manager below and must stay "running"
            # in queue.json, so that it waits again after the next start.
            await runner.stop()
            # the sign-in window (if one is open) is closed; nothing is saved by closing it
            signin = getattr(app.state, "signin", None)
            if signin is not None:
                await close_quietly("sign-in window", signin.aclose)
            await app.state.manager.shutdown()
            if first_start is not None:  # closed at once after opening: the browser has to be there to be ended
                await close_quietly("start of Chromium", lambda: first_start)
            if pw is not None:
                if app.state.manager.browser is not None:  # a hung Chromium must not hold up shutdown
                    await close_quietly("browser", app.state.manager.browser.close)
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
            if _origin_host(origin) != host.lower():
                return SafeJSONResponse(status_code=403, content={"error": "cross-site request refused"})
        response = await call_next(request)
        # Never inside another site's page, where a hidden frame could make the user click a button here.
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'self'"
        return response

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

    @app.exception_handler(RemovedError)
    async def _removed_unknown(_: Request, exc: RemovedError):
        """Any route that gives a search's pictures out, or changes what is removed, when removed.json cannot be used."""
        return SafeJSONResponse(status_code=exc.status, content={"detail": exc.message})

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError):
        """FastAPI's own answer repeats the refused value, which cannot be sent when it is NaN or half an emoji: that
        would be a bare 500."""
        detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return SafeJSONResponse(status_code=422, content={"detail": detail})

    @app.get("/api/health")
    async def health(request: Request):
        state = await _manager(request).svc.health()
        # Send to: the page offers it only to a browser on this PC, and only while the launcher's shortcut exists
        # (looked at again on every poll, so the button follows the launcher being set up or removed).
        local = request_is_local(request)
        return {**state, "send_to_preparer": local and await asyncio.to_thread(rulz_sendto.available)}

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

    async def _folder_of(body: RunIn) -> str | None:
        """The folder to scan, checked on disk (422 if it isn't one); None for a website."""
        if not body.folder:
            return None
        try:
            return await asyncio.to_thread(resolve_folder, body.folder)
        except (ValueError, OSError) as e:
            raise HTTPException(422, str(e))

    async def _begin(mgr: RunManager, opts: RunOptions, queue_start: bool = False) -> Run:
        """Starts a search: the model must be up, Chromium running (websites), and no search already running
        the same work (409). Every way of starting one goes through here: Start, Run again, Re-check, the queue.
        A queue start (`queue_start`) is also checked, in the same step that registers the run, for the queue
        not being paused and for no search of any kind running: a manual start that came in during the awaits
        above is seen, and the item waits instead."""
        if (await mgr.svc.health())["server"] != "up":
            raise ModelServerDown("health check failed")
        if not opts.folder and opts.recheck_from is None:
            try:
                await mgr.ensure_browser()
            except Exception as e:  # noqa: BLE001 - Playwright's own text is only for the log
                log.error("Chromium could not be started: %s", e)
                raise HTTPException(500, BROWSER_DOWN_MESSAGE)  # not 503: the page takes that for the model
        # No await from here to create(): two identical Start clicks cannot both pass. A page reloaded
        # during a slow start would otherwise start a second run on the same GPUs.
        if queue_start and (queue_store.paused or any(r.status not in FINAL_STATUSES for r in mgr.runs.values())):
            raise QueueNotNow()
        source = _source_key(opts)
        wanted = sorted((t["id"], t["rubric"]) for t in opts.tags)
        for other in mgr.runs.values():
            if (
                other.status not in FINAL_STATUSES
                and _source_key(other.opts) == source
                and other.opts.sample == opts.sample  # a test and a search of the same website are not the same work
                and other.opts.mode == opts.mode
                and sorted((t["id"], t["rubric"]) for t in other.opts.tags) == wanted
                # link patterns tell website searches apart; folder scans (and re-checks) ignore them
                and (
                    bool(opts.folder) or opts.recheck_from is not None
                    or (other.opts.follow_include == opts.follow_include and other.opts.follow_exclude == opts.follow_exclude)
                )
            ):
                raise HTTPException(409, f"This {'test' if opts.sample else 'search'} is already running.")
        return mgr.create(opts)

    def _signin_from_this_pc(body: RunIn, request: Request) -> None:
        """A search that would use a saved sign-in may only be started or queued on this PC itself (403)."""
        if body.use_signin and not request_is_local(request):
            raise HTTPException(403, SIGNIN_LOCAL_ONLY)

    def _queue_signin_from_this_pc(request: Request) -> None:
        """The queue's Resume and Skip, and a Cancel of any search while the queue is not paused, can make the queue start
        its next search (it starts one whenever nothing runs). When a waiting search would use a saved sign-in, only
        this PC may do that (403): from another device it would start a signed-in crawl nobody there may start
        directly."""
        if request_is_local(request):
            return
        if any(it.get("state") == "waiting" and isinstance(it.get("request"), dict) and it["request"].get("use_signin")
               for it in list(queue_store.items)):
            raise HTTPException(403, "A waiting search uses a saved sign-in: " + SIGNIN_LOCAL_ONLY)

    @app.post("/api/runs")
    async def create_run(body: RunIn, request: Request):
        _signin_from_this_pc(body, request)
        folder = await _folder_of(body)
        run = await _begin(_manager(request), run_options(body, folder))
        return {"run_id": run.id}

    @app.post("/api/test")
    async def create_test(body: RunIn, request: Request):
        """"Test on 20 pictures": the search as it would start, but it stops after 20 and saves nothing
        (RunOptions.sample). The page follows it like any search; each picture comes as a "sample" event, and all of them in the snapshot."""
        _signin_from_this_pc(body, request)
        folder = await _folder_of(body)
        run = await _begin(_manager(request), run_options(body, folder, sample=True))
        run.form_skip_saved = body.skip_saved  # for a page that is reloaded during the test
        return {"run_id": run.id}

    @app.get("/api/runs/{run_id}/samples/{sha256}")
    async def sample_picture(run_id: str, sha256: str, request: Request):
        """The small copy of one of a test's pictures: from memory, never a path."""
        data = _run(request, run_id).thumbs.get(sha256)
        if data is None:
            raise HTTPException(404, "no such picture")
        # no-store: a test leaves nothing on the disk, in the browser's cache either
        return Response(data, media_type="image/jpeg", headers={
            "Content-Disposition": f'inline; filename="preview-{sha256[:12]}.jpg"', "Cache-Control": "no-store",
        })

    @app.post("/api/pick-folder")
    async def pick_folder_dialog():
        try:
            return {"folder": await asyncio.to_thread(pick_folder)}
        except Exception as e:  # noqa: BLE001 - no desktop session, Tk missing, ...
            raise HTTPException(501, f"folder picker unavailable: {e}")

    async def _refresh_removed(*runs: Run) -> None:
        """What the user removed from these runs, read again where removed.json changed (in a worker thread; the answers
        are then made from memory). Only finished ones: nothing can be removed from a search that is still going."""
        done = [r.storage for r in runs if r.finished and r.storage is not None]
        if done:
            await asyncio.to_thread(lambda: [st.refresh_removed() for st in done])

    @app.get("/api/runs")
    async def list_runs(request: Request):
        runs = list(_manager(request).runs.values())
        await _refresh_removed(*runs)
        return SafeJSONResponse([  # see history_run: a message can name a file
            {"id": r.id, "status": r.status, "message": r.message, "paused_by": r.paused_by, "sample": r.opts.sample,
             "url": r.opts.folder or r.opts.url, "tag": r.opts.tag_id,
             "tags": [t["id"] for t in r.opts.tags],
             "matches": r.storage.visible_count() if r.storage is not None else r.stats["matches"]}
            for r in runs
        ])

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str, request: Request):
        run = _run(request, run_id)
        await _refresh_removed(run)
        return SafeJSONResponse(run.snapshot())  # see history_run

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request):
        run = _run(request, run_id)
        await _refresh_removed(run)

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
        if run.opts.use_signin and not run.finished and not request_is_local(request):
            raise HTTPException(403, SIGNIN_LOCAL_ONLY)  # a paused signed-in search goes on only from this PC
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
        if not run.finished and not queue_store.paused:
            _queue_signin_from_this_pc(request)  # with nothing left running, the queue would start its next search
        run.cancel()
        await run.wait_bounded()  # not wait(): a hung browser must not hang this request (the run goes on ending by itself)
        return {"status": run.status}

    def _send_zip(st: RunStorage, min_confidence: float, tag: str | None = None) -> StreamingResponse:
        # Streamed while it is made (see RunStorage.iter_zip); the generator runs in a worker thread.
        if tag is not None and (not TAG_ID_RE.fullmatch(tag) or tag not in st.tag_ids()):
            raise HTTPException(422, "that search has no description with this tag name")
        return StreamingResponse(
            joined(st.iter_zip(min_confidence, tag)),
            media_type="application/zip",
            headers={"Content-Disposition": _attachment(f"{st.folder.name}{'' if tag is None else '_' + tag}.zip")},
        )

    @app.get("/api/runs/{run_id}/zip")
    async def download_zip(run_id: str, request: Request, min_confidence: float = 0.0, tag: str | None = None):
        run = _run(request, run_id)
        if run.storage is None:
            raise HTTPException(409, "run has no output yet")
        await _refresh_removed(run)
        return _send_zip(run.storage, min_confidence, tag)

    @app.get("/api/runs/{run_id}/files/{name}")
    async def download_file(run_id: str, name: str, request: Request, thumb: str = ""):
        run = _run(request, run_id)
        # Only names this run saved are served, so no path can escape the run folder.
        path = run.storage.file_path(name) if run.storage is not None else None  # None also for a link leaving the folder
        if path is None or not await asyncio.to_thread(path.is_file):  # deleted by hand
            raise HTTPException(404, "no such file")
        return await _picture(request, path, thumb)

    # ---- history: every run folder on disk, including ones from before this app was started ----

    def _history_storage(name: str, fresh: bool = True) -> RunStorage:
        """`fresh` False: for serving one picture, which does not depend on what is removed (a page of cards asks for many
        at once, and each would wait for a removed.json that another program holds)."""
        if not _FOLDER_RE.fullmatch(name) or name.strip(".") == "":
            raise HTTPException(404, "no such run folder")
        try:
            return history.fresh(name) if fresh else history.storage(name)
        except FileNotFoundError:
            raise HTTPException(404, "no such run folder")
        except (OSError, ValueError) as e:
            raise HTTPException(500, f"could not read matches.json: {e}")

    @app.get("/api/history")
    async def history_list(request: Request):
        live = {r.storage.folder.name: r for r in _manager(request).runs.values() if r.storage}
        items = await asyncio.to_thread(history.summaries)
        await _refresh_removed(*live.values())
        for item in items:
            run = live.get(item["id"])
            if run is not None:
                item.update(status=run.status, run_id=run.id, matches=run.storage.visible_count())
            elif item["status"] in ("running", "paused", "starting"):
                item["status"] = "interrupted"  # the app stopped while it ran; its matches are kept
        return items

    @app.get("/api/history/{name}")
    async def history_run(name: str):
        def work():
            st = _history_storage(name)
            # format-1 runs read as one description; hidden matches (replaced_by) are listed, the page skips them.
            # The response itself, not a dict: it is plain JSON already, and FastAPI would copy every value of it on
            # the event loop first (0.3 s for 10,000 matches, while a search waits).
            doc = st.view()
            stats = doc.get("stats") if isinstance(doc.get("stats"), dict) else {}
            if "already_saved" not in stats and (n := read_already_saved(st.folder)[0]["total"]):
                # A search the app never ended (it was stopped or crashed) has no counts; its list of skipped pictures
                # was written on the way.
                doc["stats"] = {**stats, "already_saved": n}
            return SafeJSONResponse({**doc, "id": name, "folder": str(st.folder)})

        return await asyncio.to_thread(work)

    @app.get("/api/history/{name}/files/{file}")
    async def history_file(name: str, file: str, request: Request, thumb: str = ""):
        st = await asyncio.to_thread(_history_storage, name, False)
        # Only names listed in matches.json, so no path can escape; the listing is cached, so check
        # the file is still there (it may have been deleted by hand since).
        path = st.file_path(file)
        if path is None or not await asyncio.to_thread(path.is_file):
            raise HTTPException(404, "no such file")
        return await _picture(request, path, thumb)

    @app.get("/api/history/{name}/zip")
    async def history_zip(name: str, min_confidence: float = 0.0, tag: str | None = None):
        st = await asyncio.to_thread(_history_storage, name)
        return _send_zip(st, min_confidence, tag)

    def _run_on(request: Request, name: str) -> Run | None:
        """The search in memory that writes to the run folder `name`, going or finished; 404 for an unusable name. Found
        by its folder, not by the spelling of its name: on Windows "run1." and "RUN1" are the folder run1, and a search
        still going must not be sent half done, or changed, because of that."""
        try:
            target = os.path.normcase(os.path.abspath(settings.output_dir / name))
        except (OSError, ValueError):  # a name with a NUL in it, say
            raise HTTPException(404, "no such run folder")
        return next((r for r in _manager(request).runs.values()
                     if r.storage and os.path.normcase(os.path.abspath(r.storage.folder)) == target), None)

    @app.get("/api/history/{name}/already-saved")
    async def already_saved(name: str, request: Request):
        """The pictures a search skipped because past ones had saved them, each with a link to the saved copy (null when
        that is gone by now). For a search still going too, from memory: its file is a moment behind."""
        run = _run_on(request, name)
        live = run.already_saved.doc() if run is not None and not run.finished else None

        def work():
            if live is not None:
                doc, problem = live, ""
            else:
                doc, problem = read_already_saved(_history_storage(name, fresh=False).folder)
            return SafeJSONResponse(already_saved_view(settings.output_dir, doc, problem))  # see history_run

        return await asyncio.to_thread(work)

    @app.post("/api/history/{name}/removed")
    async def history_remove(name: str, body: RemovedIn, request: Request):
        """Takes a wrong match out of a finished search (all its descriptions), or puts it back. Only removed.json is
        written: the picture and matches.json stay as they are, and "new images only" still knows the picture."""
        run = _run_on(request, name)
        if run is not None and not run.finished:
            raise HTTPException(409, "This search is still running. Remove pictures when it has finished.")

        def work():
            st = _history_storage(name)
            if not any(e["file"] == body.file and is_visible(e) for e in st.entries_copy()):
                raise HTTPException(422, "that picture is not one of this search's matches")
            # the copy in memory of a search finished in this session gets the new list in the same step
            set_removed(st.folder, body.file, body.removed, [st] if run is None else [st, run.storage])
            _, kept, removed = st.state()
            return {"removed": sorted(removed.names), "kept": kept}

        return await asyncio.to_thread(work)

    # ---- Send to (docs/send-to-contract.md): a search's kept pictures to RulZ Image Preparer ----------------------

    def _kept_paths(name: str) -> tuple[list[str], int, str]:
        """(the paths to send, how many kept pictures were left out, the search's status). The server picks the
        pictures, never the page: those the training export keeps with nothing filtered out (every visible match, so
        none hidden behind a larger copy and none removed; the confidence slider and the Review marks play no part), each
        one still a file inside this search's own folder and fit for the contract's path rule."""
        st = _history_storage(name)
        items = select_items(st, 0.0, None)
        if not items:
            raise HTTPException(422, "This search kept no pictures, so there is nothing to send.")
        if len(items) > rulz_sendto.MAX_PICTURES:
            raise HTTPException(422, f"This search kept {len(items):,} pictures. At most {rulz_sendto.MAX_PICTURES:,} "
                                     "can be sent at once.")
        folder = os.path.abspath(st.folder)  # not the resolved path: a mapped drive is allowed, its resolved \\server path is not
        paths: list[str] = []
        skipped, first = 0, ""
        for item in items:
            text = os.path.abspath(os.path.join(folder, item.file))
            if item.path is None or os.path.normcase(os.path.dirname(text)) != os.path.normcase(folder):
                problem = "a picture is not inside the search's folder"
            else:
                problem = rulz_sendto.path_problem("pictures", text) or ("" if os.path.isfile(text) else "a picture is gone")
            if problem:
                skipped += 1
                first = first or problem
            else:
                paths.append(text)
        if not paths:
            raise HTTPException(422, f"None of the kept pictures can be sent: {first}.")
        return paths, skipped, str(st.meta.get("status") or "done")

    @app.post("/api/history/{name}/send-to-preparer")
    async def send_to_preparer(name: str, request: Request):
        """Asks the launcher to open this search's kept pictures in RulZ Image Preparer. The page sends nothing but the
        search's folder name (in the address): this PC only, and not while the search is still running."""
        if not request_is_local(request):
            raise HTTPException(403, "Sending to another app works from this computer only.")
        run = _run_on(request, name)
        if run is not None and not run.finished:
            raise HTTPException(409, "This search is still running. Send its pictures when it has finished.")
        paths, skipped, status = await asyncio.to_thread(_kept_paths, name)

        def hand_over() -> None:
            rulz_sendto.send("rulz-image-crawler", "image-preparer", "pictures", paths, start=send_start)

        try:
            await asyncio.to_thread(hand_over)
        except rulz_sendto.SendError as e:
            raise HTTPException(409, str(e))
        return {"sent": len(paths), "skipped": skipped, "status": status, "incomplete": status != "done"}

    # ---- review and teach (1.12.0): near-misses, marks, a tighter checklist, re-check, export ----------------
    # All of these work on a run folder by its name, through the history, so they serve a run that has just
    # finished and one from last month alike. matches.json is never changed by any of them.

    async def _in_thread(fn, *args):
        """Runs blocking work (disk reads, with HTTPException refusals inside) in a worker thread."""
        return await asyncio.to_thread(fn, *args)

    def _tag_of(st: RunStorage, tag_id: str) -> dict[str, Any]:
        tag = next((t for t in run_tags(st.meta) if t["id"] == tag_id), None)
        if tag is None:
            raise HTTPException(422, "that search has no description with this tag name")
        return tag

    @app.get("/api/history/{name}/review")
    async def review_data(name: str):
        def work():
            st = _history_storage(name)
            near, capped, _ = history.near_misses(name)
            labels, matches = labels_store.read(st.folder), st.entries_copy()
            return SafeJSONResponse({  # see history_run
                "near_misses": [public_near_miss(n) for n in near],
                "near_misses_capped": capped,
                "capped_message": CAPPED_MESSAGE,
                "labels": labels,
                # how well a confidence separates the marked pictures, per description
                "stats": {t["id"]: measure_marks(t["id"], labels, st.meta, matches, near, st.removed.names)
                          for t in run_tags(st.meta)},
            })

        return await _in_thread(work)

    @app.get("/api/history/{name}/near-miss/{sha256}")
    async def near_miss_file(name: str, sha256: str, request: Request, thumb: str = ""):
        def work():
            st = _history_storage(name, fresh=False)
            entry = history.near_misses(name)[2].get(sha256)  # only hashes listed in near_misses.json
            path = near_miss_path(st.folder, entry, scan_root_of(st.meta)) if entry is not None else None
            if path is None or not path.is_file():
                raise HTTPException(404, "no such file")
            return path

        return await _picture(request, await _in_thread(work), thumb)

    @app.post("/api/history/{name}/labels")
    async def review_label(name: str, body: LabelIn):
        def work():
            st = _history_storage(name)
            _tag_of(st, body.tag_id)
            near = history.near_misses(name)[0]
            matches = st.entries_copy()
            keys = {e["file"] for e in matches} | {n["key"] for n in near}
            if body.key not in keys:  # also keeps any made-up key (a path, say) out of labels.json
                raise HTTPException(422, "that picture is not part of this search")
            try:
                marks = labels_store.set(st.folder, body.tag_id, body.key, body.value)
            except LabelError as e:
                raise HTTPException(e.status, e.message)
            stats = measure_marks(body.tag_id, {body.tag_id: marks}, st.meta, matches, near, st.removed.names)
            return {"tag_id": body.tag_id, "marks": marks, "stats": stats}

        return await _in_thread(work)

    @app.post("/api/history/{name}/suggest")
    async def review_suggest(name: str, body: SuggestIn, request: Request):
        def prepare():
            st = _history_storage(name)
            tag = _tag_of(st, body.tag_id)
            near = history.near_misses(name)[0]
            wrong = wrong_examples(body.tag_id, labels_store.read(st.folder), st.meta, st.entries_copy(), near)
            return tag, wrong

        tag, wrong = await _in_thread(prepare)
        if not wrong:
            raise HTTPException(
                400, "Nothing is marked wrong for this description yet: mark a match as Wrong, or a near-miss as Right."
            )
        rubric = (body.rubric if body.rubric is not None else tag.get("rubric")) or ""
        if not rubric.strip():
            raise HTTPException(422, "This description has no checklist to improve.")
        try:
            new = await _manager(request).svc.refine_rubric(
                rubric, [(kind, text) for kind, text, _ in wrong], tag.get("prompt") or ""
            )
        except ValueError as e:
            raise HTTPException(422, str(e))
        except ModelError as e:
            raise HTTPException(502, str(e))
        return {
            "rubric": new[:2000],
            "examples": len(wrong),
            "false_positives": sum(1 for k, _, _ in wrong if k == "false_positive"),
            "missed": sum(1 for k, _, _ in wrong if k == "missed"),
        }

    @app.post("/api/history/{name}/recheck")
    async def review_recheck(name: str, body: RecheckIn, request: Request):
        mgr = _manager(request)

        def prepare():
            st = _history_storage(name)
            st.removed.usable()  # 409 now, not a search that starts and fails: it would judge the removed ones again
            return dict(st.meta), run_tags(st.meta)

        meta, old = await _in_thread(prepare)
        if any(r.storage is not None and r.storage.folder.name == name and not r.finished for r in mgr.runs.values()):
            raise HTTPException(409, "That search is still running; wait until it has finished.")
        old_thr = {t["id"]: t.get("threshold") for t in old}
        default_thr = meta.get("threshold") if isinstance(meta.get("threshold"), (int, float)) else 0.7
        tags = [
            {"id": t.id, "rubric": t.rubric, "prompt": t.prompt,
             "threshold": t.threshold if t.threshold is not None
             else (old_thr.get(t.id) if isinstance(old_thr.get(t.id), (int, float)) else default_thr)}
            for t in body.tags
        ]
        opts = meta.get("options") if isinstance(meta.get("options"), dict) else {}
        mp = opts.get("min_megapixels")
        near_dup = body.near_duplicates or (
            meta.get("near_duplicates") if meta.get("near_duplicates") in ("off", "strict", "loose") else "off"
        )
        mode = body.mode or (meta.get("mode") if meta.get("mode") in ("any", "all") else "any")
        run = await _begin(
            mgr,
            RunOptions(
                url="", folder=None, recheck_from=name, tags=tags, mode=mode, near_duplicates=near_dup,
                threshold=tags[0]["threshold"], max_images=1_000_000,
                min_megapixels=float(mp) if isinstance(mp, (int, float)) and mp >= 0 else 0.0,
            ),
        )
        return {"run_id": run.id}

    @app.get("/api/history/{name}/labels-export")
    async def review_export(name: str, tag: str):
        def work():
            st = _history_storage(name)
            _tag_of(st, tag)
            near = history.near_misses(name)[0]
            spec, files = export_labels(st.folder, st.meta, tag, labels_store.read(st.folder), st.entries_copy(), near)
            if not spec["images"]:
                raise HTTPException(400, "Nothing is marked for this description yet: mark some pictures Right or Wrong first.")
            return st, spec, files

        st, spec, files = await _in_thread(work)
        return StreamingResponse(
            joined(iter_export_zip(spec, files)),
            media_type="application/zip",
            headers={"Content-Disposition": _attachment(f"{st.folder.name}_{tag}_labels.zip")},
        )

    @app.post("/api/history/{name}/rerun-new")
    async def rerun_new(name: str, request: Request):
        """"Run again, new images only": a new search with this one's source, settings, descriptions and
        checklists that skips what this one saw."""
        def prepare():
            st = _history_storage(name)
            return run_in_from_meta(dict(st.meta))

        try:
            body = await _in_thread(prepare)
        except ValueError as e:
            raise HTTPException(422, str(e))
        _signin_from_this_pc(body, request)  # the earlier search's own "Use my saved sign-in" comes along
        folder = await _folder_of(body)
        run = await _begin(_manager(request), run_options(body, folder, skip_seen_from=name))
        return {"run_id": run.id}

    # ---- the search queue (1.12.0) ----------------------------------------------------------------------------

    def _queue_label(body: RunIn, folder: str | None) -> str:
        what = ", ".join((t.prompt or t.id.replace("_", " ")).strip() for t in body.tags or [])
        where = f"folder {folder}" if folder else (urlsplit(body.url or "").netloc or body.url or "?")
        return f"{what} in {where}"

    async def start_queue_item(item: dict[str, Any]) -> Run:
        try:
            body = RunIn.model_validate(item["request"])
        except ValidationError as e:
            raise HTTPException(422, f"The saved search cannot be read: {e.errors()[0]['msg']}")
        body.scheme_guessed = bool(item.get("scheme_guessed"))
        folder = await _folder_of(body)
        return await _begin(app.state.manager, run_options(body, folder), queue_start=True)

    def _queue_view() -> dict[str, Any]:
        runner = getattr(app.state, "queue_runner", None)
        return {**queue_store.snapshot(), "note": runner.note if runner is not None else ""}

    async def _queue_call(fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except QueueError as e:
            raise HTTPException(e.status, e.message)

    @app.get("/api/queue")
    async def queue_list():
        return _queue_view()

    @app.post("/api/queue")
    async def queue_add(body: RunIn, http_request: Request):
        # Checked as starting would (the request model's 422s, the folder, a sign-in from this PC), but not started.
        _signin_from_this_pc(body, http_request)
        folder = await _folder_of(body)
        request = body.model_dump(mode="json", exclude={"tag"})
        if folder:
            request["folder"] = folder
        await _queue_call(queue_store.add, request, body.scheme_guessed, _queue_label(body, folder))
        return _queue_view()

    @app.post("/api/queue/move")
    async def queue_move(body: QueueMoveIn):
        await _queue_call(queue_store.move, body.id, body.direction)
        return _queue_view()

    @app.post("/api/queue/remove")
    async def queue_remove(body: QueueIdIn):
        await _queue_call(queue_store.remove, body.id)
        return _queue_view()

    @app.post("/api/queue/pause")
    async def queue_pause():
        queue_store.paused = True  # the search running now carries on; nothing new starts
        return _queue_view()

    @app.post("/api/queue/resume")
    async def queue_resume(request: Request):
        _queue_signin_from_this_pc(request)
        queue_store.paused = False
        return _queue_view()

    @app.post("/api/queue/skip")
    async def queue_skip(request: Request):
        _queue_signin_from_this_pc(request)
        runner = getattr(request.app.state, "queue_runner", None)
        if runner is None or not await runner.skip_current():
            raise HTTPException(409, "No search from the queue is running.")
        return _queue_view()

    @app.post("/api/queue/clear")
    async def queue_clear():
        await _queue_call(queue_store.clear_finished)
        return _queue_view()

    register_signin_routes(app, settings, launcher=signin_launcher)
    register_export_routes(app, settings)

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
    if not token or not from_this_pc(client_host, headers):
        return False
    return secrets.compare_digest((headers.get("x-rulz-tray-token") or "").encode(), token.encode())


def from_this_pc(client_host: str, headers) -> bool:
    """A request made on this computer itself: a loopback client address, a loopback Host name (with a port at most),
    and none of the headers a proxy or tunnel adds (they connect from 127.0.0.1 too). The tray's Quit and every use
    of a saved sign-in (signin.py) need it."""
    if client_host not in _QUIT_LOOPBACK_CLIENTS or any(h in headers for h in _QUIT_PROXY_HEADERS):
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
    return name in _QUIT_LOOPBACK_NAMES


def request_is_local(request) -> bool:
    """from_this_pc for a Starlette request."""
    return from_this_pc(request.client.host if request.client else "", request.headers)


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
