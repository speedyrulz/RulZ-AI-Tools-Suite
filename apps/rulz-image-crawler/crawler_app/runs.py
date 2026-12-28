"""One crawl = one Run. Crawl, fetch and classify run concurrently, linked by bounded queues:

    crawl (BFS, 1 page at a time) ──▶ fetch workers (N) ──▶ classifier (one task per image) ──▶ save

Bounded queues give back-pressure: when the model is the bottleneck the crawler waits instead of
racing ahead. If the model server goes down the run pauses (nothing is lost) until resumed.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import math
import os
import re
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

from image_detection import DetectionService, ImageInput, ModelServerDown, Tag
from image_detection.decode_gate import decode_pixels
from image_detection.preprocess import BROWSER_UA
from playwright.async_api import Browser, BrowserContext
from playwright.async_api import Error as PlaywrightError

from .config import AppSettings
from .crawler import ImageCandidate, LoadMore, PageError, Robots, load_page
from .fetcher import FetchBlocked, FetchedImage, FetchError, FetchLine, HostGate, check_image_bytes, fetch_image
from .folder import list_image_files
from .library import (
    AlreadySaved, Picture, SavedIndex, fill_prints, make_print, past_runs, prints_path, saved_pictures,
)
from .neardup import Fingerprint, NearDupIndex, fingerprint
from .review import CAPPED_MESSAGE, NearMissStore, is_near_miss, recheck_items
from .seen import SeenSet, load_seen
from .storage import MATCHES_FORMAT, RUN_FOLDER_RE, Removed, RunStorage, make_run_dir, run_dir_tag
from .signin import CONTEXT_VIEWPORT, load_session_state
from .thumbs import sample_thumb
from .urls import (
    in_path_scope, link_allowed, looks_like_login, looks_like_page, normalize_page_url, page_key, path_scope, risky_link,
    signin_key, site_key, url_origin,
)

log = logging.getLogger("crawler_app.runs")

FINAL_STATUSES = {"done", "cancelled", "failed"}
USER_PAUSE_MESSAGE = "Paused."  # Pause was pressed; every other message of a pause says why the app paused by itself
ENGINE_DOWN_MESSAGE = "The model server is not responding. Start the model, then press Resume."
DISK_FULL_MESSAGE = "The disk the matches are saved to is full. Free some space, then press Resume."
SIGNED_OUT_MESSAGE = "The site seems to have signed you out; sign in again."
BROWSER_DOWN_MESSAGE = (
    "Chromium, the browser that searches websites, could not be started. Try again. If it still does not start, use "
    "Repair (run setup again) for the Image Crawler in the launcher."
)
BROWSER_STOPPED_MESSAGE = "Chromium, the browser that searches websites, stopped in the middle of the search."
SIGNED_OUT_PAGES = 3  # pages in a row sent to a sign-in page before a signed-in crawl stops
RISKY_START_MESSAGE = (
    "The start address looks like it could sign you out or change your account (log out, delete, remove, "
    "unsubscribe, deactivate), so a search with your saved sign-in does not open it. Start from another page."
)
TICK_S = 0.5  # how often the run publishes its stats and (at most) rewrites matches.json
CLEANUP_TIMEOUT_S = 10.0  # the longest a cancel request, app shutdown or a browser close waits on cleanup
READ_AHEAD = 4  # folder scans: files read (and fingerprinted) in worker threads ahead of the one being judged
SAMPLE_SIZE = 20  # pictures a test (RunOptions.sample) shows to the model
SAMPLE_PAGE_PICTURES = 3 * SAMPLE_SIZE  # with Load more: a test stops loading a page that has this many
TOO_SMALL_MESSAGE = "too small to check"  # on a test's card, for a picture the model step left out
# The time left goes by the pace of the last PACE_WINDOW_S seconds, and is given once there are this many to go by.
PACE_WINDOW_S = 60.0
PACE_MIN_S = 10.0
PACE_MIN_PICTURES = 5
AHEAD_MAX_MP = 25.0  # bigger ones are fingerprinted one at a time: READ_AHEAD decoded together hold no more than one of 100 MP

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


# Signed in, this script runs in every page and frame before the page's own scripts (init scripts also run in an iframe
# a script has just appended: measured). Plain replacements (writable, configurable): a site's own instrumentation
# that wraps fetch (Sentry, Datadog, OpenTelemetry) must still be able to.
# - window.open does nothing. Other new windows (target=_blank forms and links, <base target>) are left alone: their
#   page is not the crawler's own, so _guard_net aborts its every request and _on_context_page closes it, while the
#   crawl's page stays where it is (measured, 5 runs each on Playwright 1.62 and 1.64.1: the page, its cross-site
#   frame and its pictures all load).
# - fetch() never sends keepalive: each request is rebuilt with the Request constructor captured here (a Request from
#   another frame is one too), so it cannot outlive the page and be redirected after its guard is gone (measured: a held
#   302 to /logout was followed 4 s after page.close()). fetchLater is removed. Beacons and <a ping> are "Ping"
#   requests, failed by the guard itself (Run._guard_page, _guard_net).
# - Workers never start: each reports an error a moment after it is made, as a worker blocked by a site's policy does,
#   so a page's onerror fallback runs and a page without one carries on (nothing is thrown). A shared
#   worker's requests and a dedicated worker's WebSockets are seen by neither the page's guard nor context.route /
#   route_web_socket (measured). WebSocketStream is removed: route_web_socket does not see it (measured, Chromium 151
#   and 156: new WebSocketStream('ws://.../logout') reached the server).
SIGNED_IN_JS = """(() => {
  try { window.open = function open() { return null; }; } catch (e) {}
  const NativeRequest = window.Request, nativeFetch = window.fetch;
  if (NativeRequest && nativeFetch) {
    try {
      window.fetch = function fetch(input, init) {
        let request;
        try {
          request = new NativeRequest(new NativeRequest(input, init), { keepalive: false });
        } catch (e) {
          return Promise.reject(e);
        }
        return nativeFetch.call(window, request);
      };
    } catch (e) {}
  }
  for (const name of ['fetchLater', 'WebSocketStream']) {
    try { delete window[name]; } catch (e) {}
    try { delete Window.prototype[name]; } catch (e) {}
  }
  // A worker is made but never starts: it reports an error a moment later, as a worker blocked by a site's policy
  // does, so a page's onerror fallback runs and a page without one carries on (nothing is thrown).
  const blocked = function (shared) {
    const w = new EventTarget();
    w.onerror = null; w.onmessage = null; w.onmessageerror = null;
    w.postMessage = function () {}; w.terminate = function () {};
    if (shared) w.port = { postMessage() {}, start() {}, close() {}, addEventListener() {}, removeEventListener() {},
                           onmessage: null };
    setTimeout(() => {
      const ev = new Event('error');
      try { if (typeof w.onerror === 'function') w.onerror(ev); } catch (e) {}
      w.dispatchEvent(ev);
    }, 0);
    return w;
  };
  try { window.Worker = function Worker() { return blocked(false); }; } catch (e) {}
  try { window.SharedWorker = function SharedWorker() { return blocked(true); }; } catch (e) {}
})();"""

# Not signed in: only the popups are off, as a browser's popup blocker does (Chromium run by Playwright has none).
# window.open(url, "_self") is no popup: it moves the page itself on, which some start pages do.
NO_POPUPS_JS = r"""(() => {
  try {
    const native = window.open;
    window.open = function open(url, target) {
      return /^_(self|top|parent)$/i.test(target) ? native.apply(window, arguments) : null;
    };
  } catch (e) {}
})();"""



def _linked_alone(cand: ImageCandidate, seen: set[str]) -> ImageCandidate | None:
    """For a picture whose address is in `seen` while the picture file it links to is not: that file alone. Pictures
    that share one address (an icon, a lazy loader's spacer) can each lead to another full-size one. None when there
    is nothing new."""
    if cand.linked is None or cand.linked in seen or cand.urls[cand.guesses] not in seen:
        return None
    return replace(cand, url=cand.linked, short_edge=None, fallbacks=(), guesses=0)


def _unwatched(e: BaseException) -> str:
    why = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
    return f"could not watch the page's requests ({why}); not loaded with your sign-in"


def _duration(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


# In Playwright's error for what is asked of a browser context once Chromium, or Playwright's own driver, has stopped,
# and for a download that was under way.
_CONTEXT_GONE = re.compile("context or browser has been closed|Request context disposed")


class BrowserStopped(Exception):
    """Chromium has stopped in the middle of a website search. What is left of it would fail one by one."""


BROWSER_PROBE_S = 5.0  # how long a new search waits to hear whether the browser still works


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

    def take_now(self, n_bytes: int) -> bool:
        """acquire() that never waits: False, and nothing taken, when the share is not free right now."""
        if self._waiters or self.free < self.cost(n_bytes):
            return False
        self.free -= self.cost(n_bytes)
        return True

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
    "near_misses", "seen_before", "next_pages", "already_saved",
    # 1.21.0, for Run.progress. images_done: how many of images_found are finished with, for whatever reason.
    # files_listed: the files of a folder scan or the pictures of a re-check, once listed. reading_done: 1 once no more
    # pictures come (the website is read, every file was looked at).
    "images_done", "files_listed", "reading_done",
    "load_more_clicks",  # 1.22.0: how often a Load more button was pressed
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
    # 1.18.0: follow each page's "next page" link at that page's own link depth. Off here (and in RunIn) so that runs
    # built in code, old runs and old queue items behave as before; the page's box is ticked and sends it.
    follow_next: bool = False
    # 1.20.0: leave out the pictures any past search in the output folder already saved, whatever it searched for
    # (library.py).
    skip_saved: bool = False
    # 1.22.0: press Load more and collect while scrolling (crawler.LoadMore). Websites only, and never with use_signin:
    # a press can do anything the page's own script does.
    load_more: bool = False
    # 1.21.0: "Test on 20 pictures": stops after SAMPLE_SIZE pictures, keeps every answer in memory (Run.samples) and
    # writes nothing to disk. Not a field of RunIn, so Run again, the queue and matches.json never start one.
    sample: bool = False

    def __post_init__(self) -> None:
        if self.sample:  # a test shows what the checklist makes of the pictures there, seen or saved before or not
            self.skip_saved = False
            self.skip_seen_from = None
        if self.recheck_from is not None:
            self.skip_saved = False  # it judges saved pictures again: all of them would be left out
        if self.use_signin or self.folder or self.recheck_from is not None:
            self.load_more = False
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


@dataclass
class _Unfinished:
    """Picture bytes that are not finished with: being checked or saved, or that failed."""

    ids: set[str] = field(default_factory=set)  # the addresses they came from: seen once the bytes are finished with
    copy: FetchedImage | None = None  # an identical copy found meanwhile (without its data): tried if this one fails
    pending: bool = True
    failures: int = 0


def estimate_seconds(window: Sequence[tuple[float, int]], remaining: int) -> int | None:
    """The seconds `remaining` pictures take at the pace of `window` ((time in seconds, pictures done by then), oldest
    first); None while it holds too little to go by."""
    if len(window) < 2:
        return None
    (began, before), (now, done) = window[0], window[-1]
    if now - began < PACE_MIN_S or done - before < PACE_MIN_PICTURES:
        return None
    return math.ceil(max(0, remaining) * (now - began) / (done - before))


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
        self.message = ""  # the live one (paused, why) while the run goes, the final one after
        self._end_message = ""  # what the run says once it is done, whatever is paused and resumed until then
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
        self._unfinished: dict[str, _Unfinished] = {}  # sha256 -> the ones of _seen_hashes not finished with
        self._guess_of: dict[str, str] = {}  # sha256 -> the guessed address it first came from (see _repeated)
        self.review: NearMissStore | None = None  # near-misses, kept for review (set up with the run folder)
        self._cap_told = False
        # A test (opts.sample). `samples` and `thumbs` stay once it has ended: they are all there is of it.
        self.samples: dict[str, dict[str, Any]] = {}  # sha256 -> what its card shows (see _record_sample)
        self.form_skip_saved = opts.skip_saved  # as the form had it: a test's options never have it on (create_test)
        self.thumbs: dict[str, bytes] = {}  # sha256 -> a small JPEG of it; missing when none could be made
        self._places: dict[str, int] = {}  # sha256 -> its place among the SAMPLE_SIZE, from 1, taken in _accept
        self._queued_places: set[str] = set()  # the ones of them that are queued for the model, or were
        self._sample_full = asyncio.Event()  # set once every place's picture is queued for the model
        self.seen = SeenSet()  # what this run is finished with, written to seen.json.gz
        self._prior_urls: set[str] = set()  # what the run named by skip_seen_from saw
        self._prior_sha: set[str] = set()
        self._library = SavedIndex()  # skip_saved: what past searches saved, as it was when this run started
        self.already_saved = AlreadySaved()  # the pictures skipped because of it, written to already_saved.json
        self._set_aside: set[str] = set()  # their sha256
        self._told_at = 0.0  # time.monotonic() of the last _tell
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
        self._classify_q: asyncio.Queue[FetchedImage | None] | None = None  # see _new_classify_queue
        self._context: BrowserContext | None = None
        self._task: asyncio.Task | None = None
        self._cancelling = False
        self._saves: set[asyncio.Future] = set()  # matched files being written in worker threads
        self.control_count = 0  # bumped by every pause, resume and cancel (see the resume route)
        self._paused_by = ""  # who made the last pause: "user" or "app" (see paused_by)
        self._pace: deque[tuple[float, int]] = deque()  # (time.monotonic(), pictures done), for the time left
        self._old_files = 0  # folder scans, "only new images": files an earlier search saw, taken out of images_found
        # 1.13.0: a saved sign-in was loaded into this run's browser context. Then links that could sign the user
        # out or change the account are not followed, and redirects to a sign-in page are watched for.
        self._signed_in = False
        # Respect robots.txt: asked about each address a picture download is redirected to (set by _crawl).
        self._redirect_allowed: Callable[[str], Awaitable[bool]] | None = None
        self._refused: set[str] = set()  # signed in: addresses not opened because they could sign out (told once each)
        self._own_pages: set[Any] = set()  # the pages the crawler opened (any other one is closed)
        self._expect_own_page = False  # load_page is opening the crawler's next page
        self._closing_pages: set[asyncio.Task] = set()  # signed in: pages being closed in the background

    # ---- control ---------------------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._main(), name=f"run-{self.id}")

    def pause(self, message: str = USER_PAUSE_MESSAGE) -> None:
        self.control_count += 1  # even when already paused: a Resume still waiting for its health check must lose
        if self.status in FINAL_STATUSES or self.status == "paused":
            return
        self._resume.clear()
        self._paused_by = "user" if message == USER_PAUSE_MESSAGE else "app"
        self._set_status("paused", message)

    def resume(self) -> None:
        if self.status != "paused":
            return
        self.control_count += 1
        self._pace.clear()  # the time it was paused is not part of its pace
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
    def paused_by(self) -> str:
        """While paused: "user" (Pause was pressed) or "app" (the model is down, the disk is full); "" otherwise."""
        return self._paused_by if self.status == "paused" else ""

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

    def _done_with(self, n: int = 1) -> None:
        """`n` pictures counted in images_found are finished with, for whatever reason. The only place images_done goes
        up: it equals images_found when a run ends by itself. Called once for every picture found: where it fails before
        _accept, by _accept when it is not queued for the model, and when it has been judged (_classify_loop)."""
        self._bump("images_done", n)

    def _error(self, text: str) -> None:
        self.errors.append(text)
        log.info("run %s: %s", self.id, text)
        self._publish({"type": "problem", "text": text})  # the page's Problems list updates live

    def _set_status(self, status: str, message: str = "") -> None:
        self.status, self.message = status, message
        self._publish({"type": "status", "status": status, "message": message, "paused_by": self.paused_by})
        self._publish(self._stats_event())

    def _tell(self, text: str, now: bool = False) -> None:
        """How far the work before the search itself is, in the status line: at most twice a second (`now`: at once),
        and never over a pause."""
        if self.status in ("starting", "running") and (now or time.monotonic() - self._told_at >= TICK_S):
            self._told_at = time.monotonic()
            self._set_status(self.status, text)

    def _mark_running(self) -> None:
        """Starting -> running, unless Pause was pressed meanwhile: then it stays paused until Resume."""
        if self.status == "starting":
            self._set_status("running")

    def _stats_event(self) -> dict[str, Any]:
        self._dirty = False
        return {"type": "stats", "stats": dict(self.stats), "current_page": self.current_page,
                "progress": self.progress()}

    def _pictures_done(self) -> int:
        """A test counts the cards it shows, any other run the pictures it is finished with."""
        return len(self.samples) if self.opts.sample else self.stats["images_done"]

    def progress(self, now: float | None = None) -> dict[str, Any]:
        """How far the run is, for the page's bar and time left. `total` is None while it is not known: a website is
        still being read, or a folder is not listed yet. It can go down (files seen before, copies in a test) but never
        below `done`, which never goes down itself."""
        s, o = self.stats, self.opts
        found, done = s["images_found"], s["images_done"]
        total: int | None = None
        if s["files_listed"] and not s["reading_done"]:
            # `found` is the larger one only for a re-check: its entries outside the search count whatever the limit is
            total = max(found, min(s["files_listed"] - self._old_files, o.max_images))
        elif s["reading_done"] or self.finished:
            total = found
        waiting = found - done
        if o.sample:
            cards = len(self.samples)
            free = max(0, SAMPLE_SIZE - cards)
            if total is not None:  # each picture not finished with gives one more card at most
                total = cards + min(free, total - done)
            done, waiting = cards, min(waiting, free)
        # "Only new images" in a folder: whether a file is an old one shows when it is read, so until then `total` counts
        # files that may leave it again. The time left takes as many of them for new as there were so far.
        up_to = bool(self._prior_sha and s["files_listed"] and not s["reading_done"])
        eta = None
        if total is not None and self.status == "running":
            left = total - done
            if up_to:
                unread = max(0, s["files_listed"] - self._old_files - found)
                share = found / max(1, found + self._old_files)
                left = min(left, waiting + math.ceil(unread * share))
            now = time.monotonic() if now is None else now
            eta = estimate_seconds([*self._pace, (now, done)], left)
        web = not o.folder and o.recheck_from is None
        return {
            "done": done, "waiting": waiting, "total": total, "up_to": up_to,
            "pages": s["pages_crawled"], "max_pages": o.max_pages if web else 0, "eta_s": eta,
        }

    def _note_pace(self, now: float | None = None) -> None:
        """Remembers how many pictures are done by now (each tick). Kept: the last PACE_WINDOW_S seconds, and further
        back while fewer than PACE_MIN_PICTURES were done in them, or a slow search would never show a time."""
        if self.status != "running" or not self.stats["images_found"]:  # before the first picture there is no pace
            return
        now, done, pace = time.monotonic() if now is None else now, self._pictures_done(), self._pace
        if not pace or pace[-1][1] != done:
            pace.append((now, done))
        while len(pace) > 2 and pace[1][0] <= now - PACE_WINDOW_S and done - pace[1][1] >= PACE_MIN_PICTURES:
            pace.popleft()

    def snapshot(self) -> dict[str, Any]:
        # The entries, the removed ones and their count from one read of the storage, so they always agree
        # (the live stats are updated a moment after a save changes what is visible).
        stats = dict(self.stats)
        matches: list[dict[str, Any]] = []
        removed = Removed()
        if self.storage is not None:
            matches, stats["matches"], removed = self.storage.state()
        return {
            "id": self.id,
            "status": self.status,
            "message": self.message,
            "paused_by": self.paused_by,
            "options": asdict(self.opts),
            "form_skip_saved": self.form_skip_saved,
            "folder": str(self.storage.folder) if self.storage else None,
            "stats": stats,
            "progress": self.progress(),
            "near_misses_capped": bool(self.review is not None and self.review.capped),
            "current_page": self.current_page,
            "matches": matches,  # saved entries are never changed in place
            "removed": sorted(removed.names),  # as in RunStorage.view; nothing while the run goes on
            "removed_problem": removed.problem,
            "samples": sorted(self.samples.values(), key=lambda r: r["n"]),  # a test's pictures; [] for a search
            "errors": list(self.errors),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    async def _ticker(self) -> None:
        flush_error: str | None = None
        side_error: str | None = None
        next_flush = 0.0  # time.monotonic() before which matches.json is not rewritten
        next_side = 0.0  # the same for near_misses.json, seen.json.gz and already_saved.json
        while True:
            await asyncio.sleep(TICK_S)
            self._note_pace()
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
            side = self.seen.dirty or self.already_saved.dirty or (self.review is not None and self.review.dirty)
            if side and self.storage is not None and time.monotonic() >= next_side:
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
        """Writes _review/near_misses.json, already_saved.json and seen.json.gz when they changed (the seen file always
        on `final`: every run has one). All are tried; the first failure is raised after."""
        first: Exception | None = None
        steps = []
        # these, also when the run ends (_release) while a write is under way
        seen, already = self.seen, self.already_saved
        if self.review is not None:
            steps.append(self.review.flush)
        if self.storage is not None and already.dirty:
            steps.append(lambda: already.write(self.storage.folder))
        if self.storage is not None and (final or seen.dirty):
            steps.append(lambda: seen.write(self.storage.folder))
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
            if isinstance(leaf, BrowserStopped) or isinstance(leaf, PlaywrightError) and _CONTEXT_GONE.search(message):
                message = BROWSER_STOPPED_MESSAGE + (
                    " Start the test again." if self.opts.sample else
                    ' What was saved so far is kept. "Run again, new images only" under Past searches looks for the rest.'
                )
        # Cleanup can't be cancelled any more (see cancel()), so it always reaches a final status.
        self._cancelling = True
        try:
            ticker.cancel()
            self._empty_classify_queue()
            await self._saves_done()
            await self._finish(status, message)
        finally:
            if self._context is not None:
                await close_quietly("browser context", self._context.close)
            self._release()

    def _release(self) -> None:
        """Lets go of what only a run in progress needs. RunManager keeps the last finished runs for the page, and
        these lists hold every address and picture hash seen (with "new images only", the earlier searches' too).
        New objects, never cleared in place: a file being written in a worker thread may still read the old ones."""
        self._seen_hashes, self._prior_urls, self._prior_sha = set(), set(), set()
        self._unfinished, self._guess_of = {}, {}
        self._neardup = NearDupIndex(self.opts.near_duplicates)
        self._library, self.already_saved, self._set_aside = SavedIndex(), AlreadySaved(), set()
        self.seen = SeenSet()
        self._context = None
        self._redirect_allowed = None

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
        if o.skip_saved:  # before the run folder is made: it is not in its own list, and a Cancel here leaves none
            await self._load_library()
        if not o.sample:  # a test has no folder: `storage` and `review` stay None
            await self._open_folder(label)
        if o.recheck_from is not None:
            return await self._main_recheck()
        if o.folder:
            return await self._main_folder()
        return await self._main_web()

    async def _open_folder(self, label: str | None) -> None:
        """Makes the run folder, with its first matches.json."""
        o = self.opts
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
        # A page that opened before now (looking through past searches can take minutes) was told of no folder yet.
        self._publish({"type": "folder", "folder": str(folder)})

    async def _main_web(self) -> tuple[str, str]:
        o = self.opts
        # accept_downloads=False: a link that turns out to be a file download (a "download all" zip
        # behind /gallery/12/download) is refused, instead of streaming into a temp folder until
        # the run ends.
        storage_state = await self._signin_state() if o.use_signin else None
        if storage_state is not None and risky_link(o.url):
            return "done", RISKY_START_MESSAGE
        # Signed in, service workers are blocked: a request a service worker answers never reaches context.route. With
        # Load more too, for what stands between a press and the network (crawler.PressGuard).
        self._context = await self.browser.new_context(
            user_agent=BROWSER_UA, viewport=dict(CONTEXT_VIEWPORT), accept_downloads=False, storage_state=storage_state,
            service_workers="block" if storage_state is not None or o.load_more else "allow",
        )
        self._signed_in = storage_state is not None
        if self._signed_in:
            await self._install_guard()
        else:  # popups would stay open, and running, until the search ends
            await self._context.add_init_script(NO_POPUPS_JS)
            self._context.on("page", self._on_context_page)
        self._mark_running()

        fetch_q = FetchLine(200, self._gate)
        classify_q = self._new_classify_queue()
        async with asyncio.TaskGroup() as tg:
            crawl = tg.create_task(self._crawl(fetch_q))
            fetch = tg.create_task(self._fetch_stage(fetch_q, classify_q))
            tg.create_task(self._classify_loop(classify_q))
            if o.sample:
                tg.create_task(self._stop_when_full(crawl, fetch, classify_q))
        if self._sample_full.is_set():  # the pictures a full test never got to, still in line or being downloaded
            self._done_with(self.stats["images_found"] - self.stats["images_done"])
        if self.stats["pages_crawled"] == 0 and not self._end_message:
            self._end_message = self.errors[-1] if self.errors else "No pages could be crawled."
        return "done", self._end_message or self._nothing_new()

    def _new_classify_queue(self) -> asyncio.Queue[FetchedImage | None]:
        self._classify_q = asyncio.Queue(maxsize=self._in_flight())
        return self._classify_q

    def _empty_classify_queue(self) -> None:
        """The run has ended: pictures still waiting for the model (after a Cancel, say) give their share of the byte
        budget back."""
        while self._classify_q is not None and not self._classify_q.empty():
            if (img := self._classify_q.get_nowait()) is not None:
                self._budget.release(len(img.data))

    async def _stop_when_full(self, crawl: asyncio.Task, fetch: asyncio.Task, classify_q: asyncio.Queue) -> None:
        """A test of a website: once the last of its pictures is queued for the model, reading pages and downloading
        stop where they are. Left to end by themselves, a page still scrolling or a site that asked us to wait (up to 15
        minutes) would keep a test going whose answers are all there."""
        full = asyncio.ensure_future(self._sample_full.wait())
        try:
            await asyncio.wait((full, fetch), return_when=asyncio.FIRST_COMPLETED)
        finally:
            full.cancel()
        if fetch.done():  # the website, or a limit, ran out first
            return
        crawl.cancel()
        fetch.cancel()
        await asyncio.wait((crawl, fetch))
        self.stats["reading_done"] = 1
        if fetch.cancelled():  # so it did not get to say that no more pictures come
            await classify_q.put(None)

    async def _load_library(self) -> None:
        """What past searches saved (skip_saved), read once. Their folders are only read; fingerprints they do not have
        are made from their pictures, which can take a while the first time (library.py keeps them)."""
        out = self.s.output_dir
        pictures: list[Picture] = []
        unread: list[str] = []
        names = await asyncio.to_thread(past_runs, out)
        for n, name in enumerate(names, 1):
            await self._resume.wait()
            self._tell(f"Looking through past searches: {n} of {len(names)}")
            try:
                pictures += await asyncio.to_thread(saved_pictures, out, name)
            except ValueError as e:
                log.warning("run %s: a past search could not be read: %s", self.id, e)
                unread.append(name)
        if unread:
            what = "A past search" if len(unread) == 1 else f"{len(unread)} past searches"
            self._error(f"{what} could not be read, so what was saved there is not skipped: {', '.join(unread[:5])}")

        async def go() -> bool:
            await self._resume.wait()
            return True

        problem = await fill_prints(
            pictures, prints_path(self.s), self._budget,
            # not _fingerprint: running out of memory must not be kept as "has no fingerprint"
            lambda data: make_print(data, getattr(self.svc, "decode_gate", None), fingerprint), go,
            lambda done, total: self._tell(f"Looking at pictures saved earlier: {done} of {total}", now=done == 0),
        )
        if problem:
            self._error("What was worked out about older pictures could not be kept, so the next search does it again: "
                        f"{problem}")
        self._library = await asyncio.to_thread(SavedIndex, pictures)
        if self.message:
            self._tell("", now=True)

    def _nothing_new(self) -> str:
        """The end message of a search that judged nothing because past ones have the pictures (skip_saved), else ""."""
        s = self.stats
        n = s["already_saved"]
        if not n or s["classified"] or s["errors"]:
            return ""
        if n == s["images_fetched"] and not s["fetch_errors"] and not s["images_blocked"]:
            text = "Nothing new: every picture was already saved by past searches."
        else:
            what = "1 picture was" if n == 1 else f"{n} pictures were"
            text = f"Nothing new to check: {what} already saved by past searches."
        if s["images_found"] >= self.opts.max_images:
            text += f" Max images ({self.opts.max_images}) was reached; raise it to look further."
        return text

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

    def _refuse(self, url: str, via: str | None = None) -> None:
        if url not in self._refused and len(self._refused) < 200:
            self._refused.add(url)
            self._bump("links_filtered")
            where = f" (a redirect from {via[:200]})" if via else ""
            self._error(f"not opened: {url[:200]}{where} could sign you out or change your account")

    # ---- signed in: the request guard ---------------------------------------------------------------------------
    # Two layers, so that no request of a signed-in crawl's browser ever goes to a risky address (urls.risky_link),
    # not even as a redirect hop:
    # 1. Every page the crawler opens gets a CDP session with Fetch interception (_guard_page) before it loads
    #    anything. Chromium pauses every request of the page, its frames (cross-site ones too) and its dedicated
    #    workers, and every redirect hop of each: a risky one is failed, every other one continued untouched, so
    #    redirects, CORS and cookies stay Chromium's own (measured with Playwright 1.62 and 1.64).
    # 2. context.route is a net for what the page's session does not see: every request of a page that is not the
    #    crawler's own (a popup) is aborted, and so are pings and risky addresses; everything else is continued
    #    untouched. Any page the crawler did not open is closed at once (_on_context_page).

    async def _install_guard(self) -> None:
        """The context-wide parts of the guard (layer 2, and popups off); each page gets its own in _guard_page."""
        await self._context.add_init_script(SIGNED_IN_JS)
        self._context.on("page", self._on_context_page)
        await self._context.route("**/*", self._guard_net)
        # WebSocket handshakes go past both context.route and the CDP Fetch guard (measured). A page's own
        # route_web_socket (set in _guard_page) wins over this one; any other page's WebSockets are closed here.
        await self._context.route_web_socket("**/*", self._close_web_socket)

    async def _close_web_socket(self, ws: Any) -> None:
        log.info("run %s: closed a WebSocket of a window the crawler did not open (%s)", self.id, ws.url[:200])
        try:
            await ws.close()
        except Exception:  # noqa: BLE001 - the page is already gone
            pass

    async def _guard_web_socket(self, ws: Any) -> None:
        """An own page's WebSocket: a risky address is closed before it connects; any other goes to the server
        untouched."""
        try:
            if not risky_link(ws.url):
                ws.connect_to_server()
                return
            self._refuse(ws.url)
        except Exception:  # noqa: BLE001 - the check failed: never connected
            log.exception("run %s: the WebSocket guard failed on %s", self.id, ws.url[:200])
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass

    async def _guard_net(self, route: Any) -> None:
        url = route.request.url
        try:
            # Fail closed: only requests of the crawler's own (guarded) pages go out, a dedicated worker's included
            # (they come with the page: measured). A popup's, or one that cannot be placed, is aborted: a popup never
            # gets as far as a redirect step.
            try:
                page = route.request.frame.page
            except Exception:  # noqa: BLE001
                page = None
            if page is None or page not in self._own_pages:
                log.info("run %s: blocked a request of a window the crawler did not open (%s)", self.id, url[:200])
                await route.abort("blockedbyclient")
            elif route.request.resource_type == "ping":  # sendBeacon, <a ping>: see _guard_page
                await route.abort("blockedbyclient")
            elif risky_link(url):
                self._refuse(url)
                await route.abort("blockedbyclient")
            else:
                await route.continue_()
        except PlaywrightError:
            pass  # the page or context is already gone
        except Exception:  # noqa: BLE001 - the check itself failed: never leave the request hanging, never let it out
            log.exception("run %s: the request guard failed on %s", self.id, url[:200])
            try:
                await route.abort("blockedbyclient")
            except Exception:  # noqa: BLE001
                pass

    async def _on_context_page(self, page: Any) -> None:
        """Any page the crawler did not open itself (a popup: a target=_blank form or link) is closed at once. Only
        _guard_page makes a page the crawler's own. While load_page is opening one (_expect_own_page) a new page is
        left alone here: _guard_page then closes every page that is not its own. Its requests are blocked meanwhile
        (_guard_net)."""
        if page in self._own_pages or self._expect_own_page:
            return
        await self._close_foreign(page)

    async def _close_foreign(self, page: Any) -> None:
        log.info("run %s: closing a window the page opened by itself", self.id)
        await close_quietly("popup", page.close)

    def _close_later(self, page: Any) -> None:
        """Closes a page in the background (one whose close may hang must not hold up the next page)."""
        task = asyncio.ensure_future(self._close_foreign(page))
        self._closing_pages.add(task)
        task.add_done_callback(self._closing_pages.discard)

    async def _guard_page(self, page: Any) -> None:
        """load_page's on_page hook: the page's WebSocket route and CDP Fetch interception, set up before its first
        request (load_page calls goto only after this; a new page is about:blank and asks for nothing). Fails closed:
        when they cannot be set up, the page is not loaded. Only once all is set up does the page become the crawler's
        own, and the only one: every other page (a popup, or the last page when its close hung) loses that and is
        closed, so its requests are aborted by _guard_net from then on. Not signed in, no request is watched: only the
        page is made the crawler's own and the others are closed."""
        try:
            if self._signed_in:
                await self._watch_page(page)
            page.on("close", lambda p: self._own_pages.discard(p))
            stale = [p for p in self._context.pages if p is not page]
            self._own_pages.clear()
            self._own_pages.add(page)
        finally:
            self._expect_own_page = False
        for other in stale:
            self._close_later(other)

    async def _watch_page(self, page: Any) -> None:
        try:
            await page.route_web_socket("**/*", self._guard_web_socket)
            cdp = await self._context.new_cdp_session(page)
        except Exception as e:  # noqa: BLE001
            raise PageError(_unwatched(e)) from e
        tasks: set[asyncio.Task] = set()
        hops: dict[str, str] = {}  # request id -> its address, to say which redirect led to a refused one

        async def decide(ev: dict[str, Any]) -> None:
            rid = ev.get("requestId", "")
            url = (ev.get("request") or {}).get("url", "")
            try:
                via = hops.get(ev.get("redirectedRequestId") or "")
                if len(hops) < 5000:
                    hops[rid] = url
                # Chromium pauses only network requests: data:, blob: and about: pages, pictures and fetches are never
                # paused (measured), so they keep working. A paused address of any other scheme than http(s) or
                # ws(s) is failed.
                web = url.startswith(("http://", "https://", "ws://", "wss://"))
                if ev.get("resourceType") == "Ping":
                    # sendBeacon and <a ping> (shadow DOM ones too) never go out: one can be answered after the page
                    # is gone, when no guard is left to stop its redirect.
                    await cdp.send("Fetch.failRequest", {"requestId": rid, "errorReason": "BlockedByClient"})
                elif risky_link(url) or not web:
                    if web:
                        self._refuse(url, via)
                    await cdp.send("Fetch.failRequest", {"requestId": rid, "errorReason": "BlockedByClient"})
                else:
                    await cdp.send("Fetch.continueRequest", {"requestId": rid})
            except Exception as e:  # noqa: BLE001 - never let a request out unchecked, never leave it hanging
                log.info("run %s: the request guard failed on %s: %s", self.id, url[:200], type(e).__name__)
                try:
                    await cdp.send("Fetch.failRequest", {"requestId": rid, "errorReason": "BlockedByClient"})
                except Exception:  # noqa: BLE001 - the page or the session is already gone
                    pass

        def paused(ev: dict[str, Any]) -> None:
            task = asyncio.ensure_future(decide(ev))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        cdp.on("Fetch.requestPaused", paused)
        try:
            await cdp.send("Fetch.enable", {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})
        except Exception as e:  # noqa: BLE001
            try:
                await cdp.detach()
            except Exception:  # noqa: BLE001
                pass
            raise PageError(_unwatched(e)) from e

        async def detach(_: Any) -> None:
            try:
                await cdp.detach()
            except Exception:  # noqa: BLE001 - closed with the page
                pass

        page.on("close", detach)

    async def _main_folder(self) -> tuple[str, str]:
        self._mark_running()
        classify_q = self._new_classify_queue()
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._scan_folder(classify_q))
            tg.create_task(self._classify_loop(classify_q))
        if self.stats["images_found"] == 0 and self.stats["seen_before"] == 0 and not self._end_message:
            self._end_message = self.errors[-1] if self.errors else "No images found in that folder."
        return "done", self._end_message or self._nothing_new()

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
        classify_q = self._new_classify_queue()
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._scan_recheck(classify_q))
            tg.create_task(self._classify_loop(classify_q))
        if self.stats["images_found"] == 0 and not self._end_message:
            self._end_message = self.errors[-1] if self.errors else "That search kept no pictures to check again."
        return "done", self._end_message

    async def _scan_recheck(self, classify_q: asyncio.Queue) -> None:
        """The pictures an earlier run kept (matches not removed, hidden copies, near-misses), read from disk like a folder
        scan; a file that is gone is skipped and counted as an error."""
        s = self.s
        items = await asyncio.to_thread(lambda: recheck_items(self._source_run_folder(self.opts.recheck_from)))
        self.stats["files_listed"] = len(items)
        for item in items:
            if item["path"] is None:  # points outside the search: nothing is read, it is counted as an error
                self._bump("images_found")
                self._bump("fetch_errors")
                self._done_with()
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
        # "Only new images": files seen before are not counted toward Max images (_accept), so all are listed.
        limit = None if self._prior_sha else o.max_images
        files = await asyncio.to_thread(list_image_files, root, o.recursive, s.output_dir, limit)
        self.stats["files_listed"] = len(files)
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

        async def read_and_print(path: Path) -> tuple[FetchedImage, Fingerprint | None, bool]:
            """The file, its fingerprint, and whether that was made. The fingerprint decodes the picture, which takes far
            longer than reading it: made here, several at a time, not one after another in _accept."""
            img = await read_one(path)
            known = (img.sha256 in self._prior_sha or img.sha256 in self._seen_hashes
                     or self._library.same(img.sha256) is not None)
            big = img.megapixels is None or img.megapixels > AHEAD_MAX_MP
            if not self._needs_print or known or big or self._too_small(img):
                return img, None, False
            # Inside the byte budget, as in _accept, but never waiting for a share: the picture being handled may need
            # it, and the ones behind it are not handled before it. None free: made in _accept.
            if not self._budget.take_now(len(img.data)):
                return img, None, False
            try:
                return img, await asyncio.to_thread(fingerprint, img.data), True
            finally:
                self._budget.release(len(img.data))

        try:
            files = iter(paths)
            self.stats["pages_queued"] = 0
            more = True
            while not self._sample_full.is_set():
                await self._resume.wait()  # paused: no new reads (those already started finish)
                while more and len(reading) < READ_AHEAD and self.stats["images_found"] + len(reading) < o.max_images:
                    path = next(files, None)
                    if path is None:
                        more = False
                        break
                    read = asyncio.ensure_future(read_and_print(path))
                    reading.append((path, read))
                if not reading:
                    break
                path, read = reading.popleft()
                self.current_page = str(path)
                self._bump("images_found")
                try:
                    img, fp, printed = await read
                except (OSError, FetchError) as e:
                    self._bump("fetch_errors")
                    self._done_with()
                    self._error(f"file {path}: {e}")
                    continue
                await self._accept(img, classify_q, printed=(fp,) if printed else None)
        finally:
            # Cancelled, failed, or a test that has all its pictures: reads not yet used are dropped (a thread can't be
            # stopped, it just ends), and a failed one is looked at so asyncio doesn't warn about an exception nobody
            # retrieved.
            for _, read in reading:
                read.cancel()
            await asyncio.gather(*(read for _, read in reading), return_exceptions=True)
            self.current_page = None
            self._dirty = True
        self.stats["reading_done"] = 1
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
            for m in self.matches:  # the same saves: their pictures are finished with too
                self._finished_with(m["sha256"])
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

    async def _crawl(self, fetch_q: FetchLine) -> None:
        o, s = self.opts, self.s
        start = normalize_page_url(o.url)
        guard = risky_link if self._signed_in else None
        robots = Robots(self._context, s.fetch_timeout_s, self._error, guard) if o.respect_robots else None
        # Two waiting lines of (address, link depth): ordinary links, and the chain of "next page" links that begins at
        # the start page (only the start page itself without Follow Next page links). While both have pages waiting they
        # take turns, so that a small Max pages reads the listing's later pages and what they link to, not just one kind.
        queue: deque[tuple[str, int]] = deque()
        chain: deque[tuple[str, int]] = deque([(start, 0)]) if start else deque()
        chain_turn = True
        # Page keys (see urls.page_key: www and http/https variants are one page) of everything queued
        # or read, and of the pages actually read, under the address they ended up at after redirects.
        seen_pages = {page_key(start)} if start else set()
        crawled: set[str] = set()
        seen_images: set[str] = set()
        links_alone: set[str] = set()  # linked picture files queued without an image of their own
        blocked_origins: set[str] = set()  # sites whose robots.txt blocked a picture: told once each
        if robots:

            async def redirect_allowed(u: str) -> bool:
                if await robots.allowed(u):
                    return True
                self._note_blocked(u, blocked_origins)
                return False

            self._redirect_allowed = redirect_allowed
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
        asking: asyncio.Future | None = None  # the robots.txt of the page's picture hosts, asked for ahead

        def in_crawl(u: str) -> bool:
            """Inside the site (and the folder, with Stay in this folder); anything before the start page
            has defined the site."""
            return site is None or (site_key(u) == site and in_path_scope(u, scope))

        def may_follow(link: str) -> bool:
            """Passes the link patterns and, signed in, could not sign out or change the account. A link that doesn't
            is counted as filtered, once."""
            if link_allowed(link, o.follow_include, o.follow_exclude) and not (self._signed_in and risky_link(link)):
                return True
            if link not in filtered_links:
                # Not in seen_pages: another form of the same page (http/https, www) may still pass the patterns.
                filtered_links.add(link)
                self._bump("links_filtered")
            return False

        def in_reach(link: str) -> bool:
            return site_key(link) == site and in_path_scope(link, scope) and looks_like_page(link)

        def would_take(images: list[ImageCandidate]) -> list[ImageCandidate]:
            """The ones of a page's pictures that the loop below would queue: not seen on an earlier page or by an
            earlier search ("only new images"), and not known to be too small. Changes nothing."""
            new = []
            for c in images:
                for known in (seen_images, self._prior_urls):
                    if c is not None and any(u in known for u in c.ids):
                        c = _linked_alone(c, known)
                if c is not None and (c.short_edge is None or c.short_edge >= s.min_short_edge):
                    new.append(c)
            return new

        async def enough(images: list[ImageCandidate]) -> bool:
            """Load more: a page has as many pictures as there is room for under Max images (a test: as it can use, with
            some to spare). Counted as they would be downloaded: a page that begins with pictures seen before, or that
            robots.txt rules out, is loaded further."""
            room = o.max_images - self.stats["images_found"]
            if o.sample:
                room = min(room, SAMPLE_PAGE_PICTURES)
            new = [c for c in would_take(images) if not (c.link_alone and c.url in links_alone)]
            if len(new) < room or robots is None:
                return len(new) >= room
            web = [[u for u in c.urls if u.startswith(("http://", "https://"))] for c in new]
            await robots.ask_ahead(u for urls in web for u in urls)
            n = 0
            for c, urls in zip(new, web):
                if len(urls) < len(c.urls) or any([await robots.allowed(u) for u in urls]):
                    n += 1
            return n >= room

        refused: list[str] = []  # what pages asked for after a press and robots.txt ruled out: told once

        def refuse_fetch(u: str) -> None:
            if not refused:
                refused.append(u)
                self._error("robots.txt rules out some of what a page asks for once Load more is pressed; not loaded "
                            f"(first: {u[:200]})")

        # Asked here again, whatever the options say: nothing is ever pressed with a saved sign-in.
        load_more = None
        if o.load_more and not o.use_signin and not self._signed_in:
            load_more = LoadMore(enough, robots.allowed if robots else None, refuse_fetch)

        def worth_reading(u: str) -> bool:
            """in_crawl, and with Load more not a page read before either (a link redirected to it): the loop below
            leaves it out anyway, and loading all of it again takes long."""
            return in_crawl(u) and (load_more is None or page_key(u) not in crawled)

        # Follow Next page links: what each page read led to, {page key: (its links, its "next page" link)}.
        led_to: dict[str, tuple[list[str], str | None]] = {}

        def queue_links(links: list[str], depth: int) -> int:
            """Queues the links of a page at `depth` that are new and in the crawl; how many."""
            n = 0
            for link in links if depth < o.max_depth else ():
                key = page_key(link)
                if key not in seen_pages and in_reach(link) and may_follow(link):
                    seen_pages.add(key)
                    queue.append((link, depth + 1))
                    n += 1
            return n

        def follow_chain(link: str | None, depth: int) -> int:
            """The chain's next page: queues it, or, when a numbered link had it read already as an ordinary page
            (one level deeper, so perhaps without its links), takes it as read at the chain's depth and goes on to its
            own next page. How many links that queued or brought nearer."""
            n = 0
            passed: set[str] = set()
            while link:
                key = page_key(link)
                if key in passed:  # pages that lead to each other in a ring
                    break
                passed.add(key)
                if follow_next(link, depth, True):
                    self._bump("next_pages")
                    return n + 1
                if key not in led_to or not in_reach(link) or not may_follow(link):
                    break
                links, link = led_to[key]
                n += queue_links(links, depth)
            return n

        def follow_next(link: str, depth: int, in_chain: bool) -> bool:
            """Queues a page's "next page" link at that page's own depth. True when that queued it or brought it
            nearer."""
            if not in_reach(link) or not may_follow(link):
                return False
            key = page_key(link)
            line = chain if in_chain else queue
            if key not in seen_pages:
                seen_pages.add(key)
                line.append((link, depth))
                return True
            # Numbered page links have often queued it already, one level deeper. Not waiting there: already read, or
            # already next in the chain.
            for i, (waiting, d) in enumerate(queue):
                if page_key(waiting) != key:
                    continue
                if in_chain:
                    del queue[i]
                    chain.append((waiting, min(d, depth)))
                elif d > depth:
                    queue[i] = (waiting, depth)
                else:
                    return False
                return True
            return False

        try:
            while (queue or chain) and loaded < o.max_pages and self.stats["images_found"] < o.max_images:
                await self._resume.wait()
                in_chain = bool(chain) and (chain_turn or not queue)
                url, depth = (chain if in_chain else queue).popleft()
                self.stats["pages_queued"] = len(queue) + len(chain)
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
                # Only a page that is loaded uses up its line's turn. After the start page the chain goes first.
                chain_turn = not in_chain if loaded else True
                try:
                    self._expect_own_page = True
                    page = await load_page(
                        self._context, url, s.page_timeout_s, s.max_scroll_steps, o.prefer_originals,
                        keep=worth_reading, on_page=self._guard_page, load_more=load_more,
                    )
                except PageError as e:
                    if await self._context_closed():  # after the last page the search would be "done"
                        raise BrowserStopped from e
                    next_load_at = time.monotonic() + delay
                    if site is None and o.scheme_guessed and url.startswith("https://") and not http_tried:
                        # Start page failed over https, which we only guessed (no scheme was typed): try http once.
                        # A typed https:// is never downgraded.
                        http_tried = True
                        chain.appendleft(("http://" + url[len("https://"):], depth))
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
                            self._end_message = SIGNED_OUT_MESSAGE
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
                self._bump("load_more_clicks", page.clicks)
                if site is None:
                    site = site_key(page.url)  # the start page after redirects defines the site
                    if o.stay_in_path:
                        scope = path_scope(page.url)

                if robots:
                    # The loop below waits for the answers it needs, picture by picture; the others come in meanwhile.
                    room = o.max_images - self.stats["images_found"]
                    asking = asyncio.ensure_future(robots.ask_ahead([
                        u for c in would_take(page.images)[:room] for u in c.urls
                        if u.startswith(("http://", "https://")) and not (self._signed_in and risky_link(u))
                    ]))
                for cand in page.images:
                    if any(u in seen_images for u in cand.ids):
                        cand = _linked_alone(cand, seen_images)
                        if cand is None:
                            continue
                    if cand.link_alone:
                        # Not in seen_images: a later page's thumbnail of it has its own copy to fall back on.
                        if cand.url in links_alone:
                            continue
                        links_alone.add(cand.url)
                    else:
                        seen_images.update(cand.ids)
                    if self._prior_urls and any(u in self._prior_urls for u in cand.ids):
                        linked = _linked_alone(cand, self._prior_urls)
                        if linked is None:
                            # An earlier search saw it ("only new images"): not downloaded, and not counted toward
                            # Max images, or a re-run would use its whole limit on pictures it already has.
                            self.seen.add_urls(cand.ids)
                            self._bump("seen_before")
                            continue
                        cand = linked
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
                    self._bump("images_found")
                    await fetch_q.put(cand)
                if asking is not None:
                    asking.cancel()  # what is still unanswered was not needed (Max images)

                links, next_page = page.links, page.next
                if o.follow_next and page.next_loaded and depth < o.max_depth:
                    # Pressing Load more most likely loaded what the next page shows: no share of Max pages for it, but
                    # still a link of this page, the first one in case it does not. At the depth limit, where links are
                    # not followed, it stays the next page, or it would never be read.
                    links, next_page = [next_page, *links], None
                links_followed += queue_links(links, depth)
                if o.follow_next:
                    led_to[final] = led_to[page_key(url)] = (links, next_page)
                    if in_chain:
                        links_followed += follow_chain(next_page, depth)
                    elif next_page and follow_next(next_page, depth, False):
                        links_followed += 1
                        self._bump("next_pages")
                self.stats["pages_queued"] = len(queue) + len(chain)
            if self.stats["pages_crawled"] == 1 and self.stats["links_filtered"] > 0 and links_followed == 0:
                self._error("No links on the start page matched your link patterns, so only the start page was read.")
        finally:
            if asking is not None:
                asking.cancel()
            self.current_page = None
            self._dirty = True
        self.stats["reading_done"] = 1
        await fetch_q.put(None)

    def _note_blocked(self, url: str, blocked_origins: set[str]) -> None:
        """Under Problems, once per site: its robots.txt rules out a picture."""
        origin = url_origin(url)
        if origin not in blocked_origins:
            blocked_origins.add(origin)
            self._error(f"pictures on {origin} blocked by robots.txt (first: {url[:200]})")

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
            self._note_blocked(u, blocked_origins)
        if not kept:
            return None
        if len(kept) == len(cand.urls):
            return cand
        return replace(cand, url=kept[0], fallbacks=tuple(kept[1:]), guesses=guesses)

    async def _context_closed(self) -> bool:
        """Whether Chromium has stopped, asked when a page failed: its error can be the same as for a page alone."""
        try:
            async with asyncio.timeout(BROWSER_PROBE_S):
                await self._context.cookies()
        except PlaywrightError:
            return True
        except Exception:  # noqa: BLE001 - no answer in time, say: the next page will tell
            pass
        return False

    async def _fetch_stage(self, fetch_q: FetchLine, classify_q: asyncio.Queue) -> None:
        async with asyncio.TaskGroup() as tg:
            for _ in range(self.s.fetch_concurrency):
                tg.create_task(self._fetch_worker(fetch_q, classify_q))
        await classify_q.put(None)

    async def _fetch_worker(self, fetch_q: FetchLine, classify_q: asyncio.Queue) -> None:
        while (got := await fetch_q.get()) is not None:
            host, cand = got
            await self._resume.wait()
            try:
                img = await fetch_image(
                    self._context, cand, self.s.fetch_timeout_s, self.s.max_image_bytes, self._gate,
                    risky_link if self._signed_in else None, self._redirect_allowed, self._repeated,
                )
            except FetchBlocked:  # through a redirect; already under Problems (_note_blocked)
                self._bump("images_blocked")  # not in the seen list, as a picture blocked before its download
                self._done_with()
                continue
            except FetchError as e:
                if _CONTEXT_GONE.search(str(e)):  # all the others would fail too, and the search be "done"
                    raise BrowserStopped from e
                self._bump("fetch_errors")
                self._done_with()
                self._error(f"image {cand.url[:200]}: {e}")
                if not e.temporary:  # one that may work next time (a timeout, a 503) is left for "new images only"
                    self.seen.add_urls(cand.ids)
                continue
            finally:
                fetch_q.done(host)  # the download only: _accept may wait for the model
            await self._accept(img, classify_q, cand.ids)
            del img  # not held while the next one downloads

    def _repeated(self, sha256: str, url: str) -> bool:
        """fetch_image's `repeated`: True when another guessed address already gave these bytes (a "not available"
        picture sent for every original), in this run or an earlier one ("only new images"). One step, no await: the
        fetch workers share the list."""
        return self._guess_of.setdefault(sha256, url) != url or sha256 in self._prior_sha

    def _finished_with(self, sha256: str) -> None:
        """A picture was skipped, judged or saved: its content and addresses go into the seen list. One whose
        download, check or save failed, or that a Cancel cut off, never gets here, so "Run again, new images
        only" tries it."""
        self.seen.add_sha(sha256)
        rec = self._unfinished.pop(sha256, None)
        if rec is not None:
            self.seen.add_urls(rec.ids)

    def _skip_saved(self, img: FetchedImage, saved: Picture, same: bool) -> None:
        """A past search saved this picture (`same` content, or a copy at least as large). It does not go into the seen
        list: this search never judged it, and once the past one is deleted "Run again, new images only" must."""
        self._bump("already_saved")
        self.already_saved.add(img, saved, same)
        self._set_aside.add(img.sha256)
        self._unfinished.pop(img.sha256, None)

    def _too_small(self, img: FetchedImage) -> str | None:
        """The counter of the size limit this picture is under, None when it is under none."""
        mp = img.megapixels
        if self.opts.min_megapixels > 0 and mp is not None and mp < self.opts.min_megapixels:
            return "too_small_mp"
        if img.width and img.height and min(img.width, img.height) < self.s.min_short_edge:
            return "skipped"  # icons and thumbnails; the engine would skip them anyway
        return None

    @property
    def _needs_print(self) -> bool:
        """Whether a picture's fingerprint is compared with anything."""
        return self._neardup.enabled or self._library.has_prints

    async def _fingerprint(self, data: bytes) -> Fingerprint | None:
        """fingerprint() in a worker thread, within the service's limit on pictures decoded at once. No memory for it now:
        None, the picture counts as unique."""
        try:
            return await make_print(data, getattr(self.svc, "decode_gate", None), fingerprint)
        except MemoryError:
            return None

    async def _accept(
        self, img: FetchedImage, classify_q: asyncio.Queue, ids: tuple[str, ...] = (),
        printed: tuple[Fingerprint | None] | None = None,
    ) -> None:
        """Queues a picture for the model, or counts it as done when there is nothing to ask about it. `ids`: its
        addresses, for the seen list (a folder scan has none). `printed`: its fingerprint when it was made already (a
        folder scan), None when it was not."""
        old = img.sha256 in self._prior_sha  # an earlier search checked this very picture ("only new images")
        if old and self.opts.folder:
            # As for a website (_crawl): not counted toward Max images. Only here is it known that it is an old one.
            self._bump("images_found", -1)
            self._old_files += 1
            await self._queue_if_new(img, classify_q, ids, printed, old)  # it never queues an old one
        elif not await self._queue_if_new(img, classify_q, ids, printed, old):
            self._done_with()

    async def _queue_if_new(
        self, img: FetchedImage, classify_q: asyncio.Queue, ids: tuple[str, ...],
        printed: tuple[Fingerprint | None] | None, old: bool,
    ) -> bool:
        """Dedupe by content and apply the size limit, what past searches saved (skip_saved) and the near-duplicate
        filter, then queue for the model. True only when it was queued: whatever else it returns, _accept counts the
        picture as done, so no way out can be forgotten."""
        rec = self._unfinished.get(img.sha256)
        if rec is not None:
            rec.ids.update(ids)
        # Known already, unless it failed once and nothing is trying it now: then this copy is judged instead.
        if img.sha256 in self._seen_hashes and (rec is None or rec.pending or rec.failures > 1):
            self._bump("duplicates")
            if rec is None:
                if img.sha256 not in self._set_aside:  # (see _skip_saved)
                    self.seen.add_urls(ids)  # that picture is finished with
            elif rec.copy is None:
                rec.copy = replace(img, data=b"")  # see _another_try
            return False
        self._seen_hashes.add(img.sha256)
        if rec is None:
            rec = self._unfinished[img.sha256] = _Unfinished(set(ids))
        rec.pending = True
        self._bump("images_fetched")
        if old:
            self._bump("seen_before")
            self._finished_with(img.sha256)
            return False
        if img.is_original:
            self._bump("originals")
        if (small := self._too_small(img)) is not None:
            self._bump(small)
            self._finished_with(img.sha256)
            return False
        if (saved := self._library.same(img.sha256)) is not None:
            self._skip_saved(img, saved, True)
            return False
        # Taken here, given back when the image's classification ends (_classify_loop), when it is
        # skipped as a copy below, or, still in the queue when the run ends, by _empty_classify_queue.
        # The fingerprint (a full decode for PNG or WebP) is made inside it.
        await self._budget.acquire(len(img.data))
        if self._needs_print:
            action, group = "", None
            try:
                fp = printed[0] if printed is not None else await self._fingerprint(img.data)
                saved = self._library.copy_of(fp)
                while saved is None:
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
            if saved is not None:
                self._budget.release(len(img.data))
                self._skip_saved(img, saved, False)
                return False
            if action == "skip":
                self._budget.release(len(img.data))
                self._bump("near_duplicates")
                self._finished_with(img.sha256)
                return False
            if group is not None:
                self._groups[img.sha256] = group
            if fp is not None:  # also with near-duplicates off: kept with the match, no later search has to make it
                self._fingerprints[img.sha256] = fp
        # A test: looking for a free place and taking it is one step (no await), so however many workers there are, no
        # more than SAMPLE_SIZE pictures get past here.
        if self.opts.sample and not self._take_place(img.sha256):
            self._let_go(img)
            return False
        try:
            await classify_q.put(img)
        except BaseException:  # cancelled while the queue was full
            self._let_go(img)
            raise
        if self.opts.sample:
            self._queued_places.add(img.sha256)
            if len(self._queued_places) >= SAMPLE_SIZE:
                self._sample_full.set()
        return True

    def _take_place(self, sha256: str) -> bool:
        """A test: gives the picture one of the SAMPLE_SIZE places; False when all are taken. One that failed keeps its
        place for a later copy of the same content."""
        if sha256 not in self._places:
            if len(self._places) >= SAMPLE_SIZE:
                return False
            self._places[sha256] = len(self._places) + 1
        return True

    def _let_go(self, img: FetchedImage) -> None:
        """A picture that was about to be queued is not: it gives back its share of the byte budget and leaves the
        near-duplicate index, so that a copy waiting for its verdict goes on."""
        self._budget.release(len(img.data))
        self._groups.pop(img.sha256, None)
        self._fingerprints.pop(img.sha256, None)
        self._neardup.settle(img.sha256)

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
        memory, together with the byte budget). Within an image each description is its own model call;
        all of them wait in the engine's LlamaPool, which gives a slot the next question about the picture
        it still holds, so the model reads a picture about once instead of once per slot."""
        tags = [Tag(t["id"], t["rubric"]) for t in self.opts.tags]
        n = self._in_flight()
        in_flight = asyncio.Semaphore(n)

        def ended(task: asyncio.Task, n_bytes: int) -> None:
            in_flight.release()
            self._budget.release(n_bytes)
            if not task.cancelled() and task.exception() is None:  # cut off by a Cancel: not finished with
                self._done_with()

        async with asyncio.TaskGroup() as tg:
            while (img := await q.get()) is not None:
                n_bytes = len(img.data)
                try:
                    await in_flight.acquire()
                    task = tg.create_task(self._classify_one(img, tags))
                except BaseException:  # cancelled while waiting: this image is in no task yet
                    self._budget.release(n_bytes)
                    raise
                # Not a `finally` in the task itself: a task cancelled before its first step never gets to one.
                task.add_done_callback(lambda task, n=n_bytes: ended(task, n))

    async def _classify_tag(self, inp: ImageInput, tag: Tag) -> dict[str, Any]:
        """One description for one image, in its own model call: several descriptions packed into one
        call change each other's answers (measured on the real model). The engine's result for this image;
        a model server that is down pauses the run and this call is tried again on Resume."""
        while True:
            await self._resume.wait()
            try:
                # threshold=0 returns the raw model answer; this run applies its own thresholds. A call still
                # waiting for a slot when the run is paused does not start (`go` in _judge).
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

    async def _classify_one(self, img: FetchedImage, tags: list[Tag]) -> None:
        try:
            again: FetchedImage | None = img
            while again is not None and not await self._judge(again, tags):
                again = self._another_try(img)
        finally:
            self._groups.pop(img.sha256, None)
            self._fingerprints.pop(img.sha256, None)
            # Still pending (an error, or cancelled): it failed, and a later copy of it, or one waiting, is judged.
            self._neardup.settle(img.sha256)

    def _another_try(self, img: FetchedImage) -> FetchedImage | None:
        """After a failed check or save of `img`: the identical copy found meanwhile, to be tried in its place, or
        None. The same bytes are tried twice at most in a run. The copy takes over all that `img` holds (its slot,
        its share of the byte budget, its place in the near-duplicate index), so it waits for nothing."""
        rec = self._unfinished.get(img.sha256)
        if rec is None:
            return None
        rec.failures += 1
        copy, rec.copy = rec.copy, None
        if copy is None or rec.failures > 1:
            rec.pending = False
            return None
        self._bump("duplicates", -1)  # it was counted as one when it came in
        self._bump("images_fetched")
        return replace(copy, data=img.data)

    async def _judge(self, img: FetchedImage, tags: list[Tag]) -> bool:
        """Checks one image and saves it if it matches; False when the check or the save failed."""
        # The hash is already known: the engine doesn't hash the bytes again.
        # `shared`: the descriptions' calls decode and resize the picture once between them.
        inp = ImageInput(img.sha256, mime=img.mime, data=img.data, sha256=img.sha256, shared={}, go=self._resume)
        outs = await asyncio.gather(*(self._classify_tag(inp, tag) for tag in tags))
        # Counted once per image whatever the number of descriptions: an error in any one of them makes
        # the image an error, and the engine skips (too small) for all of them alike.
        bad = next((r for r in outs if r.get("status") not in ("ok", "skipped")), None)
        if bad is not None:
            self._bump("errors")
            self._error(f"classify {img.url[:200]}: {bad.get('message', 'error')}")
            if self.opts.sample:
                await self._record_sample(img, {}, str(bad.get("message") or "error"))
            return False  # not judged: a copy of it is
        if any(r.get("status") == "skipped" for r in outs):
            self._neardup.judged(img.sha256)
            self._finished_with(img.sha256)
            self._bump("skipped")
            if self.opts.sample:
                await self._record_sample(img, {}, TOO_SMALL_MESSAGE)
            return True
        self._bump("classified")
        if all(r.get("cached") for r in outs):
            self._bump("cached")
        save_it, per_tag, confidence, evidence = self._verdict(
            {tag.id: r["tags"][tag.id] for tag, r in zip(tags, outs)}
        )
        if self.opts.sample:  # yes or no: shown, never saved
            self._neardup.judged(img.sha256)
            self._finished_with(img.sha256)
            await self._record_sample(img, per_tag)
            return True
        if not save_it:
            self._neardup.judged(img.sha256)
            self._finished_with(img.sha256)
            await self._keep_near_miss(img, per_tag)
            return True
        group, fp = self._groups.get(img.sha256), self._fingerprints.get(img.sha256)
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
                # this match, never the run. A copy of it is judged and saved instead.
                self._bump("errors")
                self._error(f"could not save {img.url[:200]}: {e}")
                return False
        # Judged only once saved: a copy waiting on this one is skipped only if this one really counts.
        self._neardup.judged(img.sha256)
        self._finished_with(img.sha256)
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
        return True

    async def _record_sample(self, img: FetchedImage, per_tag: dict[str, Any], error: str = "") -> None:
        """A test: the card of a picture that has one of the places, with its answers or why there are none. A second
        try with an identical copy (_another_try) takes the place of the first one's card."""
        try:
            if img.sha256 not in self.thumbs:
                # Within the service's limit on pictures decoded at once, as _fingerprint is, and while the picture
                # still holds its share of the byte budget.
                gate = getattr(self.svc, "decode_gate", None)
                if gate is None:
                    thumb = await asyncio.to_thread(sample_thumb, img.data)
                else:
                    thumb = await gate.run(decode_pixels(img.data), sample_thumb, img.data)
                if thumb is not None:
                    self.thumbs[img.sha256] = thumb
        except Exception as e:  # noqa: BLE001 - the answer is what counts: a card without a picture
            log.info("run %s: no small copy of %s: %s", self.id, img.url[:200], type(e).__name__)
        finally:  # also when Cancel comes in just now: the answer is there
            item = {
                "n": self._places.get(img.sha256, 0),
                "sha256": img.sha256,
                "url": "" if img.url[:5].lower() == "data:" else img.url,  # a whole picture, written out as text
                "page": img.page,
                "width": img.width,
                "height": img.height,
                "error": error,
                "tags": per_tag,
                "thumb": img.sha256 in self.thumbs,
            }
            self.samples[img.sha256] = item
            self._publish({"type": "sample", "item": item})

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
        browser: Browser | None,  # None: Chromium is not there yet (start_browser) or did not start
        relaunch: Callable[[], Awaitable[Browser]] | None = None,
    ):
        self.s = settings
        self.svc = service
        self.browser = browser
        self.runs: dict[str, Run] = {}
        self._tests: set[str] = set()  # the ids of the ones that are tests (RunOptions.sample)
        self._relaunch = relaunch
        self._relaunch_lock = asyncio.Lock()

    async def start_browser(self) -> None:
        """The first start of Chromium, while the page already answers. A website search that comes meanwhile waits for
        it in ensure_browser, and tries again if it failed."""
        async with self._relaunch_lock:
            try:
                self.browser = await self._relaunch()
            except Exception as e:  # noqa: BLE001 - folder scans, past searches and exports need no browser
                log.error("Chromium could not be started; the next website search tries again: %s", e)

    async def ensure_browser(self) -> None:
        """Starts Chromium again if it has stopped (crashed, or closed by hand) or never started, so the next run
        works instead of every run failing until the app is restarted. Runs already going keep the
        browser they have. is_connected() stays True when Playwright's own driver process has died, so the browser is
        also asked to do something."""
        if self._relaunch is None:
            return
        async with self._relaunch_lock:
            connected = getattr(self.browser, "is_connected", None)
            if self.browser is not None and (connected is None or (connected() and await self._browser_answers())):
                return
            log.warning("Chromium is not running; starting it")
            self.browser = await self._relaunch()

    async def _browser_answers(self) -> bool:
        """False only when the browser refuses at once, as it does when the driver is gone. One that is merely slow
        (another search is using it) counts as working: starting it again would end that search."""
        try:
            async with asyncio.timeout(BROWSER_PROBE_S):
                context = await self.browser.new_context()
        except TimeoutError:
            return True
        except Exception as e:  # noqa: BLE001 - Playwright raises a plain Exception when its driver is gone
            log.warning("the browser does not answer: %s", str(e).splitlines()[0] if str(e) else type(e).__name__)
            return False
        await close_quietly("test context", context.close)
        return True

    def _prune(self) -> None:
        finished = [r for r in self.runs.values() if r.finished]  # oldest first
        # Only the last finished test stays, and tests do not count among the searches: none pushes a search out.
        tests = [r for r in finished if r.id in self._tests]
        searches = [r for r in finished if r.id not in self._tests]
        for r in searches[: max(0, len(searches) - self.KEEP_FINISHED)] + tests[:-1]:
            del self.runs[r.id]
        self._tests &= self.runs.keys()

    def create(self, opts: RunOptions) -> Run:
        self._prune()
        run = Run(uuid.uuid4().hex[:12], opts, self.s, self.svc, self.browser)
        self.runs[run.id] = run
        if opts.sample:
            self._tests.add(run.id)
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
