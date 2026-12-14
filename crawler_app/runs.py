"""One crawl = one Run. Crawl, fetch and classify run concurrently, linked by bounded queues:

    crawl (BFS, 1 page at a time) ──▶ fetch workers (N) ──▶ classifier (one task per image) ──▶ save

Bounded queues give back-pressure: when the model is the bottleneck the crawler waits instead of
racing ahead. If the model server goes down the run pauses (nothing is lost) until resumed.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from image_detection import DetectionService, ImageInput, ModelServerDown, Tag
from image_detection.preprocess import BROWSER_UA
from playwright.async_api import Browser, BrowserContext

from .config import AppSettings
from .crawler import MAX_REDIRECTS, ImageCandidate, PageError, Robots, load_page, redirect_target
from .fetcher import FetchedImage, FetchError, HostGate, check_image_bytes, fetch_image
from .folder import list_image_files
from .neardup import Fingerprint, NearDupIndex, fingerprint
from .review import CAPPED_MESSAGE, NearMissStore, is_near_miss, recheck_items
from .seen import SeenSet, load_seen
from .storage import MATCHES_FORMAT, RUN_FOLDER_RE, RunStorage, make_run_dir, run_dir_tag
from .signin import CONTEXT_VIEWPORT, load_session_state
from .urls import (
    in_path_scope, link_allowed, looks_like_login, looks_like_page, normalize_page_url, page_key, path_scope, risky_link,
    signin_key, site_key,
)

log = logging.getLogger("crawler_app.runs")

FINAL_STATUSES = {"done", "cancelled", "failed"}
ENGINE_DOWN_MESSAGE = "The model server is not responding. Start the model, then press Resume."
DISK_FULL_MESSAGE = "The disk the matches are saved to is full. Free some space, then press Resume."
SIGNED_OUT_MESSAGE = "The site seems to have signed you out; sign in again."
SIGNED_OUT_PAGES = 3  # pages in a row sent to a sign-in page before a signed-in crawl stops
RISKY_START_MESSAGE = (
    "The start address looks like it could sign you out or change your account (log out, delete, remove, "
    "unsubscribe, deactivate), so a search with your saved sign-in does not open it. Start from another page."
)
TICK_S = 0.5  # how often the run publishes its stats and (at most) rewrites matches.json
CLEANUP_TIMEOUT_S = 10.0  # the longest a cancel request, app shutdown or a browser close waits on cleanup
READ_AHEAD = 4  # folder scans: files read in worker threads ahead of the one being judged

def _without_risky(cand: ImageCandidate) -> ImageCandidate | None:
    """A signed-in crawl's picture with every http(s) address that could sign out or change the account
    (risky_link) dropped; None when none is left. data: pictures are kept."""
    kept: list[str] = []
    guesses = 0
    for i, u in enumerate(cand.urls):
        if u.startswith(("http://", "https://")) and risky_link(u):
            continue
        kept.append(u)
        guesses += i < cand.guesses
    if not kept:
        return None
    if len(kept) == len(cand.urls):
        return cand
    return replace(cand, url=kept[0], fallbacks=tuple(kept[1:]), guesses=guesses)


# Requests a page makes in CORS mode (its own fetch(), XHR, EventSource): signed in, one redirected to another site is
# not followed (see Run._guard_route). Pictures, scripts, styles and media are no-cors and may follow such a redirect.
_CORS_TYPES = frozenset({"fetch", "xhr", "eventsource"})


def _origin(url: str) -> tuple[str, str, int | None]:
    p = urlsplit(url)
    return p.scheme, p.hostname or "", p.port


def _duration(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


async def close_quietly(what: str, closer: Callable[[], Awaitable[Any]]) -> None:
    """Awaits `closer()` for at most CLEANUP_TIMEOUT_S; a hung or failed close is logged, never raised, so
    a stuck Chromium cannot hold up a run's end or the app's shutdown. (asyncio.timeout, not wait_for:
    see the comment in crawler.py.)"""
    try:
        async with asyncio.timeout(CLEANUP_TIMEOUT_S):
            await closer()
    except TimeoutError:
        log.warning("closing the %s did not finish within %.0f s; leaving it", what, CLEANUP_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 - already gone
        log.info("closing the %s failed: %s", what, e)


class ByteBudget:
    """A pool of bytes that fetching draws from and classifying gives back, so the images waiting for the
    model cannot add up to more than `total` (the queue alone bounds only their count). Waiters are
    served in order. An image bigger than the whole pool is charged the whole pool, so it still runs,
    alone."""

    def __init__(self, total: int):
        self.total = max(1, total)
        self.free = self.total
        self._waiters: deque[tuple[int, asyncio.Future]] = deque()

    def cost(self, n_bytes: int) -> int:
        return min(max(n_bytes, 0), self.total)

    async def acquire(self, n_bytes: int) -> None:
        n = self.cost(n_bytes)
        if not self._waiters and self.free >= n:
            self.free -= n
            return
        fut = asyncio.get_running_loop().create_future()
        self._waiters.append((n, fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.free += n  # granted in the same moment the wait was cancelled: give it back
            self._wake()
            raise

    def release(self, n_bytes: int) -> None:
        self.free = min(self.total, self.free + self.cost(n_bytes))
        self._wake()

    def _wake(self) -> None:
        while self._waiters:
            n, fut = self._waiters[0]
            if fut.done():  # its waiter was cancelled
                self._waiters.popleft()
                continue
            if n > self.free:
                break
            self._waiters.popleft()
            self.free -= n
            fut.set_result(None)


def _read_local_image(path: Path, root: Path, max_bytes: int) -> FetchedImage:
    """Folder scans: read, type-check and hash one file (in a worker thread)."""
    if path.stat().st_size > max_bytes:
        raise FetchError("image too large")
    return check_image_bytes(str(path), str(root), path.read_bytes(), max_bytes)


def _read_recheck_image(path: Path, url: str, page: str, max_bytes: int) -> FetchedImage:
    """Re-checks: read, type-check and hash one picture a run kept (in a worker thread). It keeps the address and
    page it was first found at, so a match saved again says where it came from."""
    if path.stat().st_size > max_bytes:
        raise FetchError("image too large")
    return check_image_bytes(url or str(path), page, path.read_bytes(), max_bytes)


STAT_KEYS = (
    "pages_crawled", "pages_queued", "pages_failed", "pages_blocked", "images_blocked",
    "images_found", "images_fetched", "fetch_errors", "duplicates", "near_duplicates",
    "classified", "cached", "skipped", "too_small_mp", "originals", "errors", "matches", "links_filtered",
    "near_misses", "seen_before",
)

MAX_TAGS = 8  # descriptions per search
MODES = ("any", "all")


@dataclass
class RunOptions:
    """One search. Its descriptions are `tags` ({id, rubric, threshold, prompt} each, 1 to 8); `tag_id`,
    `rubric` and `threshold` are the first one's, kept for code (and pages open during an update) that
    know a run as one description. Give either `tags` or the three single fields: __post_init__ fills in
    the other shape."""

    url: str  # website to crawl; empty when scanning a folder
    tag_id: str = ""
    rubric: str = ""
    threshold: float = 0.7  # images with model match AND confidence >= this are saved
    max_pages: int = 10
    max_depth: int = 3
    max_images: int = 300
    respect_robots: bool = False
    stay_in_path: bool = False  # only follow links inside the start page's folder (and below)
    page_delay_s: float = 1.0
    prefer_originals: bool = True  # try each image's full-size original before the displayed copy
    min_megapixels: float = 0.0  # images smaller than this are not classified or saved (0 = no limit)
    folder: str | None = None  # scan this local folder instead of crawling `url`
    recursive: bool = True  # include subfolders of `folder`
    scheme_guessed: bool = False  # `url` got "https://" added because none was typed: only then fall back to http
    # Link patterns for a website crawl (see urls.link_allowed): follow only links matching one of
    # `follow_include` (when it has any), never one matching `follow_exclude`. Folder scans ignore them.
    follow_include: list[str] = field(default_factory=list)
    follow_exclude: list[str] = field(default_factory=list)
    tags: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "any"  # "any": saved when one description passes; "all": only when every one does
    # "off" | "strict" | "loose" (neardup.MAX_DISTANCE). Off here so runs built in code are unchanged;
    # the page and the API (RunIn) default to strict.
    near_duplicates: str = "off"
    # 1.12.0. recheck_from: the name of an earlier run's folder: judge the pictures that run kept (its matches
    # and near-misses) again, with these descriptions; nothing is crawled or downloaded (`url` and `folder`
    # stay empty). skip_seen_from: the name of an earlier run's folder: skip the pictures it saw (see seen.py).
    recheck_from: str | None = None
    skip_seen_from: str | None = None
    # 1.13.0: crawl with the saved sign-in of `url`'s site (signin.py), worked out from `url` when the run starts.
    # Only this flag is kept here (and so in matches.json and queue.json), never a site, cookie or state.
    # Folder scans and re-checks ignore it.
    use_signin: bool = False

    def __post_init__(self) -> None:
        if not self.tags:
            self.tags = [{"id": self.tag_id, "rubric": self.rubric, "threshold": self.threshold, "prompt": ""}]
        self.tags = [
            {
                "id": t["id"],
                "rubric": t["rubric"],
                "threshold": self.threshold if t.get("threshold") is None else float(t["threshold"]),
                "prompt": t.get("prompt") or "",
            }
            for t in self.tags
        ]
        first = self.tags[0]
        self.tag_id, self.rubric, self.threshold = first["id"], first["rubric"], first["threshold"]
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")


class Run:
    def __init__(
        self, run_id: str, opts: RunOptions, settings: AppSettings, service: DetectionService, browser: Browser
    ):
        self.id = run_id
        self.opts = opts
        self.s = settings
        self.svc = service
        self.browser = browser
        self.status = "starting"
        self.message = ""
        self.stats: dict[str, int] = dict.fromkeys(STAT_KEYS, 0)
        self.current_page: str | None = None
        self.errors: deque[str] = deque(maxlen=100)
        self.storage: RunStorage | None = None
        self.started_at = time.time()
        self.finished_at: float | None = None

        self._resume = asyncio.Event()
        self._resume.set()
        self._subs: set[asyncio.Queue] = set()
        self._dirty = False
        self._seen_hashes: set[str] = set()
        self.review: NearMissStore | None = None  # near-misses, kept for review (set up with the run folder)
        self._cap_told = False
        self.seen = SeenSet()  # what this run looked at, written to seen.json.gz
        self._prior_urls: set[str] = set()  # what the run named by skip_seen_from saw
        self._prior_sha: set[str] = set()
        self._neardup = NearDupIndex(opts.near_duplicates)
        self._groups: dict[str, int] = {}  # sha256 -> near-duplicate group, for images being judged
        self._fingerprints: dict[str, Fingerprint] = {}  # sha256 -> fingerprint, for images being judged
        # image bytes queued for or being judged by the model (see ByteBudget)
        self._budget = ByteBudget(settings.max_inflight_mb * 1024 * 1024)
        self._gate = HostGate(
            per_host=2,
            on_limited=lambda host, s, held: self._error(
                f"{host} asked us to slow down; waiting {_duration(s)} before downloading more of its images"
                if held
                else f"{host} asked us to slow down; using the page's copies of its images for {_duration(s)}"
            ),
        )
        self._context: BrowserContext | None = None
        self._task: asyncio.Task | None = None
        self._cancelling = False
        self._saves: set[asyncio.Future] = set()  # matched files being written in worker threads
        self.control_count = 0  # bumped by every pause, resume and cancel (see the resume route)
        # 1.13.0: a saved sign-in was loaded into this run's browser context. Then links that could sign the user
        # out or change the account are not followed, and redirects to a sign-in page are watched for.
        self._signed_in = False
        self._refused: set[str] = set()  # signed in: addresses not opened because they could sign out (told once each)

    # ---- control ---------------------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._main(), name=f"run-{self.id}")

    def pause(self, message: str = "Paused.") -> None:
        self.control_count += 1  # even when already paused: a Resume still waiting for its health check must lose
        if self.status in FINAL_STATUSES or self.status == "paused":
            return
        self._resume.clear()
        self._set_status("paused", message)

    def resume(self) -> None:
        if self.status != "paused":
            return
        self.control_count += 1
        self._set_status("running", "")
        self._resume.set()

    def cancel(self) -> None:
        # Not once the run is cleaning up (_main sets _cancelling first thing): a cancel landing there
        # would cut off waiting for saves, writing the last matches.json or closing the browser context,
        # and leave the run "running" for good. Before that, a second Cancel click does no harm.
        self.control_count += 1
        if self._task and not self._task.done() and not self._cancelling:
            self._task.cancel()

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def wait_bounded(self) -> bool:
        """Waits for the run to end, at most CLEANUP_TIMEOUT_S; False if it is still cleaning up. Never
        wait_for(self.wait()): its timeout would cancel the run's task in the middle of its cleanup and
        leave the run "running" for good (see cancel())."""
        if self._task is None or self._task.done():
            return True
        done, _ = await asyncio.wait({self._task}, timeout=CLEANUP_TIMEOUT_S)
        return bool(done)

    @property
    def finished(self) -> bool:
        return self.status in FINAL_STATUSES

    @property
    def matches(self) -> list[dict[str, Any]]:
        """The saved matches (the list copied under the storage's lock; entries are never changed in place)."""
        return self.storage.entries_copy() if self.storage is not None else []

    # ---- events ----------------------------------------------------------------------

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def _publish(self, event: dict[str, Any]) -> None:
        for q in list(self._subs):
            q.put_nowait(event)

    def _bump(self, key: str, n: int = 1) -> None:
        self.stats[key] += n
        self._dirty = True

    def _error(self, text: str) -> None:
        self.errors.append(text)
        log.info("run %s: %s", self.id, text)
        self._publish({"type": "problem", "text": text})  # the page's Problems list updates live

    def _set_status(self, status: str, message: str = "") -> None:
        self.status, self.message = status, message
        self._publish({"type": "status", "status": status, "message": message})
        self._publish(self._stats_event())

    def _mark_running(self) -> None:
        """Starting -> running, unless Pause was pressed meanwhile: then it stays paused until Resume."""
        if self.status == "starting":
            self._set_status("running")

    def _stats_event(self) -> dict[str, Any]:
        self._dirty = False
        return {"type": "stats", "stats": dict(self.stats), "current_page": self.current_page}

    def snapshot(self) -> dict[str, Any]:
        # The entries and their visible count from one read of the storage, so the two always agree
        # (the live stats are updated a moment after a save changes what is visible).
        stats = dict(self.stats)
        matches: list[dict[str, Any]] = []
        if self.storage is not None:
            matches, stats["matches"] = self.storage.state()
        return {
            "id": self.id,
            "status": self.status,
            "message": self.message,
            "options": asdict(self.opts),
            "folder": str(self.storage.folder) if self.storage else None,
            "stats": stats,
            "near_misses_capped": bool(self.review is not None and self.review.capped),
            "current_page": self.current_page,
            "matches": matches,  # saved entries are never changed in place
            "errors": list(self.errors),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    async def _ticker(self) -> None:
        flush_error: str | None = None
        side_error: str | None = None
        next_flush = 0.0  # time.monotonic() before which matches.json is not rewritten
        next_side = 0.0  # the same for near_misses.json and seen.json.gz
        while True:
            await asyncio.sleep(TICK_S)
            if self._dirty:
                self._publish(self._stats_event())
            if self.storage is not None and self.storage.dirty and time.monotonic() >= next_flush:
                began = time.monotonic()
                try:
                    await asyncio.to_thread(self.storage.flush)
                    flush_error = None
                    # The whole list is rewritten each time, so a big run's flush takes longer and longer
                    # (0.2 s for 10,000 matches) while saves wait on it: leave ten times as long between them.
                    next_flush = time.monotonic() + max(TICK_S, 10 * (time.monotonic() - began))
                except Exception as e:  # noqa: BLE001 - still dirty: retried on the next tick
                    if str(e) != flush_error:  # logged once, not twice a second while the disk stays full
                        log.warning("run %s: could not write matches.json: %s", self.id, e)
                    flush_error = str(e)
                    if isinstance(e, OSError) and e.errno == errno.ENOSPC:  # nothing more is saved until there is room again
                        self.pause(DISK_FULL_MESSAGE)
            if (self.seen.dirty or (self.review is not None and self.review.dirty)) and time.monotonic() >= next_side:
                began = time.monotonic()
                try:
                    await asyncio.to_thread(self._flush_sidecars)
                    side_error = None
                    next_side = time.monotonic() + max(TICK_S, 10 * (time.monotonic() - began))
                except Exception as e:  # noqa: BLE001 - extras: retried, never a reason to stop the run
                    if str(e) != side_error:
                        log.warning("run %s: could not write the review or seen files: %s", self.id, e)
                    side_error = str(e)
                    next_side = time.monotonic() + 5.0

    def _flush_sidecars(self, final: bool = False) -> None:
        """Writes _review/near_misses.json and seen.json.gz when they changed (the seen file always on `final`: every
        run has one). Both are tried; the first failure is raised after."""
        first: Exception | None = None
        steps = []
        if self.review is not None:
            steps.append(self.review.flush)
        if self.storage is not None and (final or self.seen.dirty):
            steps.append(lambda: self.seen.write(self.storage.folder))
        for step in steps:
            try:
                step()
            except Exception as e:  # noqa: BLE001
                first = first or e
        if first is not None:
            raise first

    # ---- pipeline --------------------------------------------------------------------

    async def _main(self) -> None:
        ticker = asyncio.create_task(self._ticker())
        try:
            status, message = await self._pipeline()
        except asyncio.CancelledError:
            self._cancelling = True
            status, message = "cancelled", "Cancelled."
        except BaseException as e:  # noqa: BLE001 - surface anything unexpected as a failed run
            self._cancelling = True
            leaf = e
            while isinstance(leaf, BaseExceptionGroup):
                leaf = leaf.exceptions[0]
            log.exception("run %s failed", self.id, exc_info=e)
            status, message = "failed", f"{type(leaf).__name__}: {leaf}"
        # Cleanup can't be cancelled any more (see cancel()), so it always reaches a final status.
        self._cancelling = True
        try:
            ticker.cancel()
            await self._saves_done()
            await self._finish(status, message)
        finally:
            if self._context is not None:
                await close_quietly("browser context", self._context.close)

    async def _pipeline(self) -> tuple[str, str]:
        """The run itself; returns its final (status, message)."""
        o = self.opts
        if o.recheck_from is not None:
            await asyncio.to_thread(self._source_run_folder, o.recheck_from)  # refused here too, not only by the route
            label = "recheck"
        else:
            label = f"folder-{Path(o.folder).name or 'drive'}" if o.folder else None
        if o.skip_seen_from is not None:
            prior = await asyncio.to_thread(self._load_prior_seen, o.skip_seen_from)
            if prior is not None:
                self._prior_urls, self._prior_sha = prior
                # this run's own list is the union of the earlier run's and what it sees itself, so a chain of
                # "new images only" runs never forgets a picture an earlier link of the chain saw
                self.seen.add_urls(self._prior_urls)
                for sha in self._prior_sha:
                    self.seen.add_sha(sha)
        folder = await asyncio.to_thread(
            make_run_dir, self.s.output_dir, o.url, run_dir_tag([t["id"] for t in o.tags]), None, label
        )
        self.review = NearMissStore(folder, copy_files=not o.folder)  # a folder scan keeps references, not copies
        self.storage = RunStorage(
            folder,
            {
                "format": MATCHES_FORMAT,
                "source": "recheck" if o.recheck_from is not None else ("folder" if o.folder else "web"),
                "start_url": o.recheck_from or o.folder or o.url,
                # where a folder scan's near-misses point: references are accepted only inside it
                "scan_root": os.path.realpath(o.folder) if o.folder and o.recheck_from is None else None,
                "mode": o.mode,
                "tags": [dict(t) for t in o.tags],
                # the first description again, for readers older than format 2
                "tag": {"id": self.opts.tag_id, "rubric": self.opts.rubric},
                "threshold": self.opts.threshold,
                "near_duplicates": o.near_duplicates,
                "options": asdict(self.opts),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "status": "running",
            },
        )
        await asyncio.to_thread(self.storage.write_manifest)
        if o.recheck_from is not None:
            return await self._main_recheck()
        if o.folder:
            return await self._main_folder()
        # accept_downloads=False: a link that turns out to be a file download (a "download all" zip
        # behind /gallery/12/download) is refused, instead of streaming into a temp folder until
        # the run ends.
        storage_state = await self._signin_state() if o.use_signin else None
        if storage_state is not None and risky_link(o.url):
            return "done", RISKY_START_MESSAGE
        # Signed in, service workers are blocked: a request a service worker answers never reaches context.route.
        self._context = await self.browser.new_context(
            user_agent=BROWSER_UA, viewport=dict(CONTEXT_VIEWPORT), accept_downloads=False, storage_state=storage_state,
            service_workers="block" if storage_state is not None else "allow",
        )
        self._signed_in = storage_state is not None
        if self._signed_in:
            await self._context.route("**/*", self._guard_route)
        self._mark_running()

        fetch_q: asyncio.Queue[ImageCandidate | None] = asyncio.Queue(maxsize=200)
        classify_q: asyncio.Queue[FetchedImage | None] = asyncio.Queue(maxsize=self._in_flight())
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._crawl(fetch_q))
            tg.create_task(self._fetch_stage(fetch_q, classify_q))
            tg.create_task(self._classify_loop(classify_q))
        if self.stats["pages_crawled"] == 0 and not self.message:
            self.message = self.errors[-1] if self.errors else "No pages could be crawled."
        return "done", self.message

    async def _signin_state(self) -> dict[str, Any] | None:
        """The saved sign-in for the start address's site, as a Playwright storage state (kept only in the browser
        context, never on the run); None, with a note, when there is none. The cookies go only where the browser's
        own domain rules send them: page loads and image downloads (context.request) share that cookie jar."""
        try:
            site = signin_key(self.opts.url)
            state = await asyncio.to_thread(load_session_state, self.s.sessions_dir, self.opts.url)
        except ValueError:
            state, site = None, self.opts.url[:200]
        except OSError as e:
            self._error(f"Could not read the saved sign-in: {e.strerror or type(e).__name__}; searching without it.")
            return None
        if state is None:
            self._error(f"There is no saved sign-in for {site}; searching without one.")
        return state

    def _cross_site(self, url: str, target: str) -> None:
        log.debug("run %s: %s redirected to another site (%s); not followed", self.id, url[:200], target[:200])
        key = "cross:" + url
        if key not in self._refused and len(self._refused) < 200:
            self._refused.add(key)
            self._error(f"not followed: a request of the page ({url[:200]}) redirected to another site ({target[:200]})")

    def _refuse(self, url: str, via: str | None = None) -> None:
        if url not in self._refused and len(self._refused) < 200:
            self._refused.add(url)
            self._bump("links_filtered")
            where = f" (a redirect from {via[:200]})" if via else ""
            self._error(f"not opened: {url[:200]}{where} could sign you out or change your account")

    async def _guard_route(self, route: Any) -> None:
        """Signed in: every request of the browser context (pages, their pictures and scripts, their own fetches,
        meta-refresh and script navigations) comes through here. A risky address (urls.risky_link) is aborted. The
        rest is fetched here with redirects not followed (Chromium does not route redirect hops: measured with
        Playwright 1.62), each hop is checked, and the browser gets the answer, or a redirect straight to the
        chain's last address (which it then loads itself, unrouted: that one address is requested twice)."""
        from playwright.async_api import Error as PlaywrightError

        req = route.request
        url = req.url
        fetched: list[Any] = []  # every answer route.fetch gave: disposed at the end, whichever way this ends
        try:
            if risky_link(url):
                self._refuse(url)
                await route.abort("blockedbyclient")
                return
            if not url.startswith(("http://", "https://")):
                await route.continue_()
                return
            timeout = self.s.page_timeout_s * 1000
            resp = await route.fetch(max_redirects=0, timeout=timeout)
            fetched.append(resp)
            current, target = url, None
            # Headers for the next hops: the first request's, minus its credentials (its Cookie header is for its own
            # address; an empty dict would mean "the first request's headers", cookies included: measured).
            hop_headers = {
                k: v for k, v in req.headers.items()
                if k.lower() not in ("cookie", "authorization", "proxy-authorization", "host", "content-length",
                                     "content-type", "origin")
            } or {"accept": "*/*"}
            method, body = req.method, req.post_data_buffer
            keeps_method = False  # a 307/308 chain: the browser must send the same method and body to the last address
            for _ in range(MAX_REDIRECTS + 1):
                nxt = redirect_target(current, resp.status, resp.headers)
                if nxt is None:
                    break
                if resp.status in (307, 308) and _origin(nxt) == _origin(url):
                    keeps_method = method not in ("GET", "HEAD")
                else:  # (a form's data never follows a redirect to another site: the browser's own rules may refuse it)  # 301/302/303: the next hop is a GET without a body, as browsers do
                    method, body, keeps_method = ("HEAD" if method == "HEAD" else "GET"), None, False
                if risky_link(nxt) or not nxt.startswith(("http://", "https://")):
                    self._refuse(nxt, url)
                    await route.abort("blockedbyclient")
                    return
                if req.resource_type in _CORS_TYPES and _origin(nxt) != _origin(url):
                    # A page's own fetch()/XHR redirected to another site: its answer would be handed over as if from
                    # the first address, out of the browser's cross-site (CORS) checks. Not followed (nor requested).
                    self._cross_site(url, nxt)
                    await route.abort("blockedbyclient")
                    return
                current = target = nxt
                # The next hop without the first request's credentials: cookies come from the context's own jar,
                # for that address only. 307/308 keep the method, the body and its content type.
                headers = dict(hop_headers)
                if body is not None and req.headers.get("content-type"):
                    headers["content-type"] = req.headers["content-type"]
                resp = await route.fetch(
                    url=nxt, method=method, headers=headers, post_data=body, max_redirects=0, timeout=timeout
                )
                fetched.append(resp)
            else:
                await route.abort("failed")
                return
            if target is not None and req.is_navigation_request() and req.method not in ("GET", "HEAD") \
                    and _origin(target) != _origin(url):
                # A form sent to one site and redirected to another: never shown under the first site's address (the
                # other site's page would run as the first site). A 303 sends the browser there with a plain GET; the
                # form itself is not sent again (a cross-site hop always drops it, see above).
                await route.fulfill(status=303, headers={"location": target}, body="")
            elif target is None or not req.is_navigation_request() or req.method not in ("GET", "HEAD"):
                # Pictures, scripts, the page's own fetches, and any request that is not a GET or HEAD (a form sent by
                # POST: the guard has sent it already, the browser must never send it again): the checked answer
                # itself, so nothing is asked twice. A page sent this way keeps its first address.
                await route.fulfill(response=resp)
            else:
                # A page load is sent on to the chain's last address so that the page knows its real address (its
                # links, the signed-out check). The browser asks for that address again, unrouted: a site that answers
                # it differently the second time (a redirect to a risky address) is the one case this cannot stop.
                await route.fulfill(status=307 if keeps_method else 302, headers={"location": target}, body="")
        except PlaywrightError as e:
            log.info("run %s: signed-in request failed: %s", self.id, str(e).splitlines()[0] if str(e) else e)
            try:
                await route.abort("failed")
            except PlaywrightError:
                pass  # the page or context is already gone
        finally:
            for resp in fetched:  # fulfill() has sent the body on by now
                try:
                    await resp.dispose()
                except PlaywrightError:
                    pass

    async def _main_folder(self) -> tuple[str, str]:
        self._mark_running()
        classify_q: asyncio.Queue[FetchedImage | None] = asyncio.Queue(maxsize=self._in_flight())
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._scan_folder(classify_q))
            tg.create_task(self._classify_loop(classify_q))
        if self.stats["images_found"] == 0 and not self.message:
            self.message = self.errors[-1] if self.errors else "No images found in that folder."
        return "done", self.message

    def _source_run_folder(self, name: str) -> Path:
        """The folder of an earlier run, by its name: plain names only, and only directly under the output
        folder. Touches the disk: call it in a worker thread."""
        out = self.s.output_dir.resolve()
        folder = (out / name).resolve() if RUN_FOLDER_RE.fullmatch(name) and name.strip(".") else None
        if folder is None or folder.parent != out or not (folder / "matches.json").is_file():
            raise ValueError(f"no such search to read from: {name!r}")
        return folder

    def _load_prior_seen(self, name: str) -> tuple[set[str], set[str]] | None:
        """What the run `name` saw; None for a run from before 1.12.0 (everything is then downloaded again)."""
        return load_seen(self._source_run_folder(name))

    async def _main_recheck(self) -> tuple[str, str]:
        self._mark_running()
        classify_q: asyncio.Queue[FetchedImage | None] = asyncio.Queue(maxsize=self._in_flight())
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._scan_recheck(classify_q))
            tg.create_task(self._classify_loop(classify_q))
        if self.stats["images_found"] == 0 and not self.message:
            self.message = self.errors[-1] if self.errors else "That search kept no pictures to check again."
        return "done", self.message

    async def _scan_recheck(self, classify_q: asyncio.Queue) -> None:
        """The pictures an earlier run kept (matches, hidden copies, near-misses), read from disk like a folder
        scan; a file that is gone is skipped and counted as an error."""
        s = self.s
        items = await asyncio.to_thread(lambda: recheck_items(self._source_run_folder(self.opts.recheck_from)))
        for item in items:
            if item["path"] is None:  # points outside the search: nothing is read, it is counted as an error
                self._bump("images_found")
                self._bump("fetch_errors")
                self._error(f"file {item['name']}: not inside this search's folder; skipped")
        items = [item for item in items if item["path"] is not None]
        where = {item["path"]: (item["url"], item["page"]) for item in items}
        await self._read_ahead(
            [item["path"] for item in items],
            lambda path: asyncio.to_thread(_read_recheck_image, path, *where[path], s.max_image_bytes),
            classify_q,
        )

    async def _scan_folder(self, classify_q: asyncio.Queue) -> None:
        o, s = self.opts, self.s
        root = Path(o.folder)
        files = await asyncio.to_thread(list_image_files, root, o.recursive, s.output_dir, o.max_images)
        await self._read_ahead(
            files, lambda path: asyncio.to_thread(_read_local_image, path, root, s.max_image_bytes), classify_q
        )

    async def _read_ahead(
        self, paths: list[Path], read_one: Callable[[Path], Awaitable[FetchedImage]], classify_q: asyncio.Queue
    ) -> None:
        o = self.opts
        # Files are read in worker threads up to READ_AHEAD ahead of the one being handled, but handled
        # strictly in file order: a rescan whose verdicts are all cached is otherwise bound by reading
        # one file at a time.
        reading: deque[tuple[Path, asyncio.Future]] = deque()
        try:
            files = iter(paths)
            self.stats["pages_queued"] = 0
            more = True
            while True:
                await self._resume.wait()  # paused: no new reads (those already started finish)
                while more and len(reading) < READ_AHEAD and self.stats["images_found"] + len(reading) < o.max_images:
                    path = next(files, None)
                    if path is None:
                        more = False
                        break
                    read = asyncio.ensure_future(read_one(path))
                    reading.append((path, read))
                if not reading:
                    break
                path, read = reading.popleft()
                self.current_page = str(path)
                self._bump("images_found")
                try:
                    img = await read
                except (OSError, FetchError) as e:
                    self._bump("fetch_errors")
                    self._error(f"file {path}: {e}")
                    continue
                await self._accept(img, classify_q)
        finally:
            # Cancelled or failed: reads not yet used are dropped (a thread can't be stopped, it just ends),
            # and a failed one is looked at so asyncio doesn't warn about an exception nobody retrieved.
            for _, read in reading:
                read.cancel()
            await asyncio.gather(*(read for _, read in reading), return_exceptions=True)
            self.current_page = None
            self._dirty = True
        await classify_q.put(None)

    async def _finish(self, status: str, message: str) -> None:
        self.current_page = None
        self.finished_at = time.time()
        if self.storage is not None:  # recorded for the history list
            # Saves that finished after a Cancel never reached _bump (the task waiting on them was cancelled).
            # Matches hidden behind a larger copy (replaced_by) are not counted.
            self.stats["matches"] = self.storage.visible_count()
            if self.review is not None:
                self.stats["near_misses"] = len(self.review)
            try:
                # near_misses.json and seen.json.gz (a cancelled run has them too), before matches.json: a reader
                # that sees the finished manifest finds the rest in place
                await asyncio.to_thread(self._flush_sidecars, True)
            except Exception as e:  # noqa: BLE001 - extras: the run still finishes
                log.warning("run %s: could not write the review or seen files: %s", self.id, e)
                self._error(f"could not write the review or seen files: {e}")
            self.storage.update_meta(
                status=status, message=message, stats=dict(self.stats), finished=time.strftime("%Y-%m-%dT%H:%M:%S")
            )
            try:
                # In a worker thread: it can wait out a reader holding the file (write_manifest's retries).
                await asyncio.to_thread(self.storage.write_manifest)
            except Exception as e:  # noqa: BLE001 - whatever it is, the run must still reach its final status
                # (an OSError: the matches are still listed on the page; say why Past searches won't have them)
                log.warning("run %s: could not write matches.json: %s", self.id, e)
                self._error(f"could not write matches.json: {e}")
                message = f"{message} The list of matches (matches.json) could not be written: {e}".strip()
        self._set_status(status, message)

    async def _saves_done(self) -> None:
        """Waits for saves still running in worker threads (a cancel doesn't stop a thread), so the final
        matches.json lists every file that ends up in the run folder."""
        if self._saves:
            await asyncio.gather(*list(self._saves), return_exceptions=True)

    async def _crawl(self, fetch_q: asyncio.Queue) -> None:
        o, s = self.opts, self.s
        start = normalize_page_url(o.url)
        guard = risky_link if self._signed_in else None
        robots = Robots(self._context, s.fetch_timeout_s, self._error, guard) if o.respect_robots else None
        queue: deque[tuple[str, int]] = deque([(start, 0)]) if start else deque()
        # Page keys (see urls.page_key: www and http/https variants are one page) of everything queued
        # or read, and of the pages actually read, under the address they ended up at after redirects.
        seen_pages = {page_key(start)} if start else set()
        crawled: set[str] = set()
        seen_images: set[str] = set()
        blocked_origins: set[str] = set()  # sites whose robots.txt blocked a picture: told once each
        site: str | None = None
        scope = "/"
        http_tried = False
        next_load_at = 0.0  # time.monotonic() before which the next page isn't loaded
        # Every page that loads counts toward Max pages, kept or not: a gallery of 200 links that all
        # redirect to other sites must not mean 200 page loads on a 10-page search.
        loaded = 0
        links_followed = 0  # links that passed the link patterns and were queued
        filtered_links: set[str] = set()  # links the link patterns left out
        sent_to_login = 0  # signed in: pages in a row that were redirected to a sign-in page

        def in_crawl(u: str) -> bool:
            """Inside the site (and the folder, with Stay in this folder); anything before the start page
            has defined the site."""
            return site is None or (site_key(u) == site and in_path_scope(u, scope))

        try:
            while queue and loaded < o.max_pages and self.stats["images_found"] < o.max_images:
                await self._resume.wait()
                url, depth = queue.popleft()
                self.stats["pages_queued"] = len(queue)
                if page_key(url) in crawled:  # already read: an earlier link redirected there
                    continue
                if robots and not await robots.allowed(url):
                    self._bump("pages_blocked")
                    self._error(f"blocked by robots.txt: {url}")
                    continue

                # The page delay is kept between any two page loads (failed or redirected ones too),
                # and nothing is waited for after the last one.
                delay = o.page_delay_s
                if robots:
                    delay = max(delay, min(10.0, await robots.crawl_delay(url)))
                if (wait := next_load_at - time.monotonic()) > 0:
                    await asyncio.sleep(wait)
                    await self._resume.wait()  # Pause pressed during the delay holds this page too
                self.current_page = url
                self._dirty = True
                try:
                    page = await load_page(
                        self._context, url, s.page_timeout_s, s.max_scroll_steps, o.prefer_originals, keep=in_crawl
                    )
                except PageError as e:
                    next_load_at = time.monotonic() + delay
                    if site is None and o.scheme_guessed and url.startswith("https://") and not http_tried:
                        # Start page failed over https, which we only guessed (no scheme was typed): try http once.
                        # A typed https:// is never downgraded.
                        http_tried = True
                        queue.appendleft(("http://" + url[len("https://"):], depth))
                        self._error(f"page {url}: {e}; retrying over http")
                        continue
                    self._bump("pages_failed")
                    self._error(f"page {url}: {e}")
                    continue

                next_load_at = time.monotonic() + delay
                loaded += 1

                if self._signed_in:
                    # Before the checks below: a second redirect to the same /login, or one to a sign-in provider's
                    # site, must count too. A redirect only from http to https or to www does not.
                    if page_key(page.url) != page_key(url) and looks_like_login(page.url):
                        sent_to_login += 1
                        seen_pages.add(page_key(page.url))
                        self._error(f"page {url[:200]} sent the crawl to a sign-in page ({page.url[:200]})")
                        if sent_to_login >= SIGNED_OUT_PAGES:
                            self.message = SIGNED_OUT_MESSAGE
                            break
                        continue
                    sent_to_login = 0

                # The checks above were for the link; a redirect can land anywhere, so check where the
                # page really is before taking its images and links. (load_page already skipped the
                # scrolling on a page outside the crawl.)
                final = page_key(page.url)
                if final in crawled:
                    continue
                if not in_crawl(page.url):
                    # e.g. /out.php?id=3 or a login that sends you to another site; its robots.txt
                    # is none of this search's business
                    self._bump("pages_blocked")
                    log.info("run %s: %s redirected out of the crawl to %s", self.id, url, page.url)
                    seen_pages.add(final)
                    continue
                if robots and page.url != url and not await robots.allowed(page.url):
                    self._bump("pages_blocked")
                    self._error(f"blocked by robots.txt: {page.url} (redirected from {url})")
                    seen_pages.add(final)
                    continue
                crawled.add(final)
                seen_pages.add(final)
                self._bump("pages_crawled")
                if site is None:
                    site = site_key(page.url)  # the start page after redirects defines the site
                    if o.stay_in_path:
                        scope = path_scope(page.url)

                for cand in page.images:
                    if any(u in seen_images for u in cand.ids):
                        continue
                    seen_images.update(cand.ids)
                    if self._prior_urls and any(u in self._prior_urls for u in cand.ids):
                        # An earlier search saw it ("only new images"): not downloaded, and not counted toward
                        # Max images, or a re-run would use its whole limit on pictures it already has.
                        self.seen.add_urls(cand.ids)
                        self._bump("seen_before")
                        continue
                    if cand.short_edge is not None and cand.short_edge < s.min_short_edge:
                        self.seen.add_urls(cand.ids)
                        self._bump("skipped")
                        continue
                    if self.stats["images_found"] >= o.max_images:
                        break
                    if self._signed_in:
                        # an <a href="/delete/5.jpg"> is fetched as a guessed original, with the cookies: never
                        # an address that could sign out or change the account, picture or not
                        cand = _without_risky(cand)
                        if cand is None:
                            self._bump("images_blocked")
                            continue
                    if robots:
                        cand = await self._robots_filter(robots, cand, blocked_origins)
                        if cand is None:
                            self._bump("images_blocked")
                            continue
                    self.seen.add_urls(cand.ids)
                    self._bump("images_found")
                    await fetch_q.put(cand)

                if depth < o.max_depth:
                    for link in page.links:
                        key = page_key(link)
                        if (
                            key not in seen_pages
                            and site_key(link) == site
                            and in_path_scope(link, scope)
                            and looks_like_page(link)
                        ):
                            # signed in: never a link that could sign out or change the account (counted as filtered)
                            if link_allowed(link, o.follow_include, o.follow_exclude) and not (
                                self._signed_in and risky_link(link)
                            ):
                                seen_pages.add(key)
                                queue.append((link, depth + 1))
                                links_followed += 1
                            elif link not in filtered_links:
                                # Not in seen_pages: another form of the same page (http/https, www) may
                                # still pass the patterns. Each distinct link is counted once.
                                filtered_links.add(link)
                                self._bump("links_filtered")
                self.stats["pages_queued"] = len(queue)
            if self.stats["pages_crawled"] == 1 and self.stats["links_filtered"] > 0 and links_followed == 0:
                self._error("No links on the start page matched your link patterns, so only the start page was read.")
        finally:
            self.current_page = None
            self._dirty = True
        for _ in range(self.s.fetch_concurrency):
            await fetch_q.put(None)

    async def _robots_filter(
        self, robots: Robots, cand: ImageCandidate, blocked_origins: set[str]
    ) -> ImageCandidate | None:
        """With Respect robots.txt on, picture downloads follow robots.txt too: each address the download
        would try (guessed originals, the page's own, the backup) is checked against the robots.txt of
        the site that serves it, which may be another site than the page's (a CDN). Blocked addresses are
        dropped; None when none is left. data: pictures are part of the page and always kept."""
        kept: list[str] = []
        guesses = 0
        for i, u in enumerate(cand.urls):
            if not u.startswith(("http://", "https://")) or await robots.allowed(u):
                kept.append(u)
                guesses += i < cand.guesses
                continue
            p = urlsplit(u)
            origin = f"{p.scheme}://{p.netloc}"
            if origin not in blocked_origins:
                blocked_origins.add(origin)
                self._error(f"pictures on {origin} blocked by robots.txt (first: {u[:200]})")
        if not kept:
            return None
        if len(kept) == len(cand.urls):
            return cand
        return replace(cand, url=kept[0], fallbacks=tuple(kept[1:]), guesses=guesses)

    async def _fetch_stage(self, fetch_q: asyncio.Queue, classify_q: asyncio.Queue) -> None:
        async with asyncio.TaskGroup() as tg:
            for _ in range(self.s.fetch_concurrency):
                tg.create_task(self._fetch_worker(fetch_q, classify_q))
        await classify_q.put(None)

    async def _fetch_worker(self, fetch_q: asyncio.Queue, classify_q: asyncio.Queue) -> None:
        while (cand := await fetch_q.get()) is not None:
            await self._resume.wait()
            try:
                img = await fetch_image(
                    self._context, cand, self.s.fetch_timeout_s, self.s.max_image_bytes, self._gate,
                    risky_link if self._signed_in else None,
                )
            except FetchError as e:
                self._bump("fetch_errors")
                self._error(f"image {cand.url[:200]}: {e}")
                continue
            await self._accept(img, classify_q)

    async def _accept(self, img: FetchedImage, classify_q: asyncio.Queue) -> None:
        """Dedupe by content and apply the size limit and the near-duplicate filter, then queue for the
        model."""
        self.seen.add_sha(img.sha256)  # also what is skipped below: a chain of re-runs keeps working
        if img.sha256 in self._seen_hashes:
            self._bump("duplicates")
            return
        self._seen_hashes.add(img.sha256)
        self._bump("images_fetched")
        if img.sha256 in self._prior_sha:  # an earlier search checked this very picture ("only new images")
            self._bump("seen_before")
            return
        if img.is_original:
            self._bump("originals")
        mp = img.megapixels
        if self.opts.min_megapixels > 0 and mp is not None and mp < self.opts.min_megapixels:
            self._bump("too_small_mp")
            return
        if img.width and img.height and min(img.width, img.height) < self.s.min_short_edge:
            self._bump("skipped")  # icons and thumbnails; the engine would skip them anyway
            return
        # Taken here, given back when the image's classification ends (_classify_loop), or when it is
        # skipped as a near-duplicate below. An image still in the queue when the run ends keeps its share,
        # which no longer matters. The fingerprint (a full decode for PNG or WebP) is made inside it.
        await self._budget.acquire(len(img.data))
        if self._neardup.enabled:
            try:
                fp = await asyncio.to_thread(fingerprint, img.data)
                while True:
                    # Lookup and insert with no await between them: two copies arriving together can't
                    # both pass. A copy at least as large still being judged: wait for its verdict (the
                    # model call it is in never needs this image's budget share), then look again; if it
                    # failed it has left the index and this copy is judged instead.
                    action, group, wait_for = self._neardup.check(img.sha256, fp)
                    if action != "wait":
                        break
                    await wait_for.wait()
            except BaseException:  # cancelled while fingerprinting or waiting: give the share back
                self._budget.release(len(img.data))
                raise
            if action == "skip":
                self._budget.release(len(img.data))
                self._bump("near_duplicates")
                return
            if group is not None:
                self._groups[img.sha256] = group
                self._fingerprints[img.sha256] = fp
        await classify_q.put(img)

    def _in_flight(self) -> int:
        """Images being prepared or judged at once: CLASSIFY_IN_FLIGHT, else three per model slot, so
        every slot (on every GPU) always has the next image decoded and waiting."""
        if self.s.classify_in_flight > 0:
            return self.s.classify_in_flight
        pool = getattr(self.svc, "pool", None)
        slots = len(pool.clients) * pool.parallel if pool is not None else 2
        return max(4, 3 * slots)

    async def _classify_loop(self, q: asyncio.Queue) -> None:
        """One task per image: each result shows as soon as it's ready, and a slow or broken image holds
        up nothing else.

        In-flight accounting: `in_flight` admits whole images (as before: it bounds the images held in
        memory, together with the byte budget); within an image each description is its own model call,
        and `calls` bounds those calls across all images to the same number, so every model slot has
        work waiting without one image's eight descriptions decoding it eight times at once on top of
        everything else."""
        tags = [Tag(t["id"], t["rubric"]) for t in self.opts.tags]
        n = self._in_flight()
        in_flight = asyncio.Semaphore(n)
        calls = asyncio.Semaphore(n)

        async def one(img: FetchedImage) -> None:
            try:
                await self._classify_one(img, tags, calls)
            finally:
                in_flight.release()
                self._budget.release(len(img.data))

        async with asyncio.TaskGroup() as tg:
            while (img := await q.get()) is not None:
                await in_flight.acquire()
                tg.create_task(one(img))

    async def _classify_tag(self, inp: ImageInput, tag: Tag, calls: asyncio.Semaphore) -> dict[str, Any]:
        """One description for one image, in its own model call: several descriptions packed into one
        call change each other's answers (measured on the real model). The engine's result for this image;
        a model server that is down pauses the run and this call is tried again on Resume."""
        while True:
            await self._resume.wait()
            try:
                async with calls:
                    if not self._resume.is_set():
                        continue  # paused while this waited for a slot: no new model call (the slot is freed)
                    # threshold=0 returns the raw model answer; this run applies its own thresholds.
                    return (await self.svc.classify([inp], [tag], threshold=0.0))[inp.id]
            except ModelServerDown:
                # Several calls fail together when the server goes: the run is paused once. Not pause()
                # again while paused, which would also drop a Resume the user pressed meanwhile.
                if self.status != "paused":
                    self.pause(ENGINE_DOWN_MESSAGE)
            except Exception as e:  # noqa: BLE001 - one image's failure must not end the run
                log.exception("run %s: classifying %s for %s failed", self.id, inp.id[:12], tag.id)
                return {"status": "error", "message": f"internal error: {type(e).__name__}: {e}"}

    def _verdict(self, results: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any], float, str]:
        """(save?, per-tag results, top-level confidence, top-level evidence). A description passes when
        the model said yes (`match`) with at least its threshold; a confident no never counts."""
        per_tag: dict[str, Any] = {}
        for t in self.opts.tags:
            r = results[t["id"]]
            per_tag[t["id"]] = {
                "match": bool(r["match"]),
                "confidence": r["confidence"],
                "evidence": r["evidence"],
                "passed": bool(r["match"]) and r["confidence"] >= t["threshold"],
            }
        passed = [r for r in per_tag.values() if r["passed"]]
        if self.opts.mode == "all":
            if len(passed) != len(per_tag):
                return False, per_tag, 0.0, ""
            top = min(passed, key=lambda r: r["confidence"])  # as sure as its least sure description
        else:
            if not passed:
                return False, per_tag, 0.0, ""
            top = max(passed, key=lambda r: r["confidence"])
        return True, per_tag, top["confidence"], top["evidence"]

    async def _classify_one(self, img: FetchedImage, tags: list[Tag], calls: asyncio.Semaphore) -> None:
        try:
            await self._judge(img, tags, calls)
        finally:
            self._groups.pop(img.sha256, None)
            self._fingerprints.pop(img.sha256, None)
            self._neardup.settle(img.sha256)  # still pending (cancelled, or an unexpected error): it failed

    async def _judge(self, img: FetchedImage, tags: list[Tag], calls: asyncio.Semaphore) -> None:
        # The hash is already known: the engine doesn't hash the bytes again.
        inp = ImageInput(img.sha256, mime=img.mime, data=img.data, sha256=img.sha256)
        outs = await asyncio.gather(*(self._classify_tag(inp, tag, calls) for tag in tags))
        # Counted once per image whatever the number of descriptions: an error in any one of them makes
        # the image an error, and the engine skips (too small) for all of them alike.
        bad = next((r for r in outs if r.get("status") not in ("ok", "skipped")), None)
        if bad is not None:
            self._neardup.failed(img.sha256)  # not judged: a later copy of it is
            self._bump("errors")
            self._error(f"classify {img.url[:200]}: {bad.get('message', 'error')}")
            return
        if any(r.get("status") == "skipped" for r in outs):
            self._neardup.judged(img.sha256)
            self._bump("skipped")
            return
        self._bump("classified")
        if all(r.get("cached") for r in outs):
            self._bump("cached")
        save_it, per_tag, confidence, evidence = self._verdict(
            {tag.id: r["tags"][tag.id] for tag, r in zip(tags, outs)}
        )
        if not save_it:
            self._neardup.judged(img.sha256)
            await self._keep_near_miss(img, per_tag)
            return
        group, fp = self._groups.get(img.sha256), self._fingerprints.get(img.sha256)
        if save_it:
            while True:
                save = asyncio.ensure_future(asyncio.to_thread(
                    self.storage.save_match, img, confidence, evidence, per_tag, group, fp,
                    self._neardup.max_distance,
                ))
                self._saves.add(save)
                save.add_done_callback(self._saves.discard)
                try:
                    # shield: a cancel leaves the save running (its thread can't be stopped) for _saves_done
                    entry, hidden = await asyncio.shield(save)
                    break
                except OSError as e:
                    if e.errno == errno.ENOSPC:  # the run waits (keeping this match) until there is room
                        self.pause(DISK_FULL_MESSAGE)
                        await self._resume.wait()
                        continue
                    # A file that can't be written (a path too long, a scanner holding it) loses only
                    # this match, never the run. A copy of it found later is judged and saved instead.
                    self._neardup.failed(img.sha256)
                    self._bump("errors")
                    self._error(f"could not save {img.url[:200]}: {e}")
                    return
            # Judged only once saved: a copy waiting on this one is skipped only if this one really counts.
            self._neardup.judged(img.sha256)
            self.stats["matches"] = self.storage.visible  # visible matches, as the storage counts them
            self._dirty = True
            # Event order: two saves finish in worker threads and their tasks resume in any order, so a
            # later save may already have hidden this entry: a "match" goes out only for an entry still
            # visible now (once hidden, an entry never shows again). A "replaced" goes out for every entry
            # a save hid, even one whose "match" was not sent yet: the page may have its card from a
            # snapshot, and ignores a "replaced" for a card it does not have. Either way no hidden card
            # stays on the page once both events are in.
            if not entry.get("replaced_by") and not self.storage.is_hidden(entry["sha256"]):
                self._publish({"type": "match", "match": entry})
            for h in hidden:  # smaller copies a larger one now stands for: their cards go
                self._publish({"type": "replaced", "sha256": h["sha256"], "file": h["file"],
                               "replaced_by": h["replaced_by"]})


    async def _keep_near_miss(self, img: FetchedImage, per_tag: dict[str, Any]) -> None:
        """A picture that was judged and not saved, but where some description's chance of "yes" was at least
        0.2, is kept for review (_review/): a copy for a website run, a reference for a folder scan. Up to the
        run's cap; whatever goes wrong here costs only this one near-miss."""
        if self.review is None or self.review.capped or not is_near_miss(per_tag):
            return
        keep = asyncio.ensure_future(asyncio.to_thread(self.review.add, img, per_tag))
        self._saves.add(keep)
        keep.add_done_callback(self._saves.discard)
        try:
            outcome = await asyncio.shield(keep)  # a cancel leaves it running, for _saves_done
        except OSError as e:
            self._error(f"could not keep {img.url[:200]} for review: {e}")
            return
        if outcome == "added":
            self._bump("near_misses")
        elif not self._cap_told:
            self._cap_told = True
            self.storage.update_meta(near_misses_capped=True)
            self._error(CAPPED_MESSAGE)


class RunManager:
    # Finished runs stay readable from disk (Past searches); only the newest few are kept in memory.
    KEEP_FINISHED = 10

    def __init__(
        self,
        settings: AppSettings,
        service: DetectionService,
        browser: Browser,
        relaunch: Callable[[], Awaitable[Browser]] | None = None,
    ):
        self.s = settings
        self.svc = service
        self.browser = browser
        self.runs: dict[str, Run] = {}
        self._relaunch = relaunch
        self._relaunch_lock = asyncio.Lock()

    async def ensure_browser(self) -> None:
        """Starts Chromium again if it has stopped (crashed, or closed by hand), so the next run
        works instead of every run failing until the app is restarted. Runs already going keep the
        browser they have."""
        if self._relaunch is None:
            return
        async with self._relaunch_lock:
            connected = getattr(self.browser, "is_connected", None)
            if connected is None or connected():
                return
            log.warning("Chromium has stopped; starting it again")
            self.browser = await self._relaunch()

    def _prune(self) -> None:
        finished = [r for r in self.runs.values() if r.finished]  # oldest first
        for r in finished[: max(0, len(finished) - self.KEEP_FINISHED)]:
            del self.runs[r.id]

    def create(self, opts: RunOptions) -> Run:
        self._prune()
        run = Run(uuid.uuid4().hex[:12], opts, self.s, self.svc, self.browser)
        self.runs[run.id] = run
        run.start()
        return run

    def get(self, run_id: str) -> Run | None:
        return self.runs.get(run_id)

    async def shutdown(self) -> None:
        for run in self.runs.values():
            run.cancel()
        # No timeout: what is left of a run's cleanup is disk work (saves, the last matches.json), which must
        # finish before the app goes on to close the browser and the engine. A hung Chromium can't hold it
        # up: _main bounds the context close with close_quietly.
        await asyncio.gather(*(r.wait() for r in self.runs.values()), return_exceptions=True)
