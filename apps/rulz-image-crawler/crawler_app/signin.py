"""1.13.0: sign-ins to sites that need one (feature 9).

The user signs in to a site in a separate, visible Chromium window; the app never sees the password. Save keeps
only that site's cookies and localStorage (see urls.cookie_domain_ok: the site, its subdomains, and parent domains
that are not public suffixes; a sign-in provider's cookies are left out) and writes them to one file per site in
`settings.sessions_dir`. A crawl with "Use my saved sign-in" (RunOptions.use_signin) loads that file into its
browser context (runs.Run._pipeline).

Rules this module keeps:
- One file per site, named by a hash of the site key (never by the host name), written atomically.
- The sessions folder may never be inside the output folder (the history routes serve files from there).
- Cookie values and the storage state are never logged, never in an API answer, a zip, an export, matches.json or
  queue.json: only counts, the site key and times leave this module.
- Closing the window by hand writes nothing: the last snapshot (taken every ~2 s while it was open) waits in
  memory for Save or Discard. A saved sign-in is only ever replaced by an explicit Save.
- Every route here is for this PC only (server.request_is_local): with --host 0.0.0.0 nobody on the network may
  use or create a sign-in.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .storage import _unlink_quietly, json_bytes, replace_retrying
from .urls import cookie_domain_ok, origin_ok, signin_host, signin_key

log = logging.getLogger("crawler_app.signin")

SESSION_VERSION = 1
SNAPSHOT_EVERY_S = 2.0  # how often the open window's cookies are read (kept in memory only)
PAGE_READ_TIMEOUT_S = 2.0  # the longest one open page's localStorage is waited for in such a snapshot
STEP_TIMEOUT_S = 10.0  # the longest one browser step (a snapshot, opening the page) is waited for
# The crawl contexts' viewport (runs.Run._pipeline uses this too), so a site sees the same browser either way.
CONTEXT_VIEWPORT = {"width": 1366, "height": 900}
# An open page's localStorage, in the shape of a storage state's origin.
_READ_LOCAL_STORAGE = """() => ({
  origin: location.origin,
  localStorage: Object.keys(localStorage).map(name => ({ name, value: localStorage.getItem(name) })),
})"""
LOCAL_ONLY_MESSAGE = "Saved sign-ins can only be used on this PC itself, not from another device."

Launcher = Callable[[Any], Awaitable[Any]]  # (Playwright) -> Browser


async def _headed(pw: Any) -> Any:
    """The default launcher: a visible Chromium the user signs in with."""
    return await pw.chromium.launch(headless=False)


class _ShutDown(Exception):
    pass


class SigninError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# ---- the sessions folder ------------------------------------------------------------------------------------------


def check_sessions_dir(sessions_dir: Path, output_dir: Path) -> None:
    """Refuses (RuntimeError) a sessions folder inside the output folder, or the output folder itself: the history
    routes serve files from there, and its run folders are zipped."""
    sessions = Path(sessions_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if sessions == output or sessions.is_relative_to(output):
        raise RuntimeError(
            f"The sign-ins folder ({sessions}) is inside the output folder ({output}), whose files the app serves. "
            "Set CRAWLER_SESSIONS to a folder outside it."
        )


def session_file(sessions_dir: Path, key: str) -> Path:
    """The file of the sign-in for `key`: a hash, so no host name (a port, CON, an IDN, "..") ever names a file."""
    return Path(sessions_dir) / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:40]}.json"


def filter_state(state: Any, host: str) -> dict[str, list[dict[str, Any]]]:
    """The part of a Playwright storage state that belongs to the sign-in made at `host` (see
    urls.cookie_domain_ok): its cookies and localStorage origins. Anything not shaped right is dropped."""
    state = state if isinstance(state, dict) else {}
    cookies = [
        c for c in state.get("cookies") or []
        if isinstance(c, dict) and isinstance(c.get("domain"), str) and cookie_domain_ok(c["domain"], host)
    ]
    origins = [
        o for o in state.get("origins") or []
        if isinstance(o, dict) and isinstance(o.get("origin"), str) and origin_ok(o["origin"], host)
    ]
    return {"cookies": cookies, "origins": origins}


def write_session(sessions_dir: Path, key: str, state: dict[str, Any]) -> Path:
    """Writes the sign-in for `key` atomically: a temporary file beside it, then put in place (retried while a
    reader holds it). The temporary file holds cookies too: it is removed when anything fails."""
    folder = Path(sessions_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = session_file(folder, key)
    tmp = folder / f".{path.stem}.{uuid.uuid4().hex[:8]}.part"
    doc = {"version": SESSION_VERSION, "site": key, "saved": time.strftime("%Y-%m-%dT%H:%M:%S"), "state": state}
    try:
        tmp.write_bytes(json_bytes(doc, indent=1))
        try:
            os.chmod(tmp, 0o600)  # this user only, where the file system has such modes
        except OSError:
            pass
        replace_retrying(tmp, path)
    finally:
        _unlink_quietly(tmp)  # gone already once replaced
    return path


def read_session(path: Path) -> dict[str, Any] | None:
    """A sign-in file, or None when it is missing, unreadable or not shaped like one."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("site"), str)
        or not isinstance(doc.get("state"), dict)
        or not isinstance(doc["state"].get("cookies", []), list)
    ):
        return None
    return doc


def load_session_state(sessions_dir: Path, url: str) -> dict[str, Any] | None:
    """The saved storage state for the site of `url` (a crawl's start address), filtered again for its host; None
    when there is none (or it holds no cookie of this site). ValueError for an address that is not a website."""
    key = signin_key(url)
    doc = read_session(session_file(sessions_dir, key))
    if doc is None or doc["site"] != key:  # a hash that matched another key: never used
        return None
    state = filter_state(doc["state"], signin_host(url))
    return state if state["cookies"] else None


def _earliest_expiry(cookies: list[Any]) -> str | None:
    times = [
        c["expires"] for c in cookies
        if isinstance(c, dict) and isinstance(c.get("expires"), (int, float)) and c["expires"] > 0
    ]
    if not times:
        return None  # session cookies only: they last until the site ends the session
    try:
        return datetime.fromtimestamp(min(times), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return None


def _session_files(sessions_dir: Path) -> list[Path]:
    folder = Path(sessions_dir)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.json") if p.is_file())


def list_sessions(sessions_dir: Path) -> list[dict[str, Any]]:
    """The saved sign-ins: {site, saved, cookies (count), expires (the earliest cookie expiry, UTC, or None)}.
    Never a cookie or its value."""
    out = []
    for path in _session_files(sessions_dir):
        doc = read_session(path)
        if doc is None:
            continue
        cookies = doc["state"].get("cookies") or []
        out.append({
            "site": doc["site"],
            "saved": doc.get("saved") if isinstance(doc.get("saved"), str) else None,
            "cookies": len(cookies),
            "expires": _earliest_expiry(cookies),
        })
    out.sort(key=lambda s: s["site"])
    return out


def forget_session(sessions_dir: Path, site: str) -> bool:
    """Deletes the saved sign-in whose stored key is `site`. Found by reading the folder, never by building a path
    from `site`, so no value of it can reach a file outside the folder. False when there is none."""
    found = False
    for path in _session_files(sessions_dir):
        doc = read_session(path)
        if doc is not None and doc["site"] == site:
            path.unlink(missing_ok=True)
            found = True
    return found


def has_session(sessions_dir: Path, url: str) -> bool:
    try:
        return load_session_state(sessions_dir, url) is not None
    except ValueError:
        return False


def has_scheme(url: str) -> bool:
    """Whether an address was typed with a scheme. Only its start counts: another address can stand further on
    (web.archive.org/web/2020/https://example.com/)."""
    return re.match(r"[a-z][a-z0-9+.-]*://", url.strip(), re.IGNORECASE) is not None


def _with_scheme(url: str) -> str:
    url = (url or "").strip()
    return url if has_scheme(url) else "https://" + url


# ---- the sign-in window -------------------------------------------------------------------------------------------


class SigninManager:
    """The one sign-in window there can be at a time, and its last cookie snapshot.

    `launcher(playwright)` returns the Browser to open the window in (tests pass a headless one); the manager
    starts Playwright itself for a sign-in and stops it when that one is saved or discarded, or in aclose()."""

    def __init__(self, sessions_dir: Path, launcher: Launcher | None = None):
        self.sessions_dir = Path(sessions_dir)
        self._launcher = launcher or _headed
        self._lock = asyncio.Lock()
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._site: str | None = None
        self._host = ""
        self._url = ""
        self._open = False  # the window is still open
        self._snapshot: dict[str, Any] | None = None  # filtered: this site's cookies and origins only
        self._origins: dict[str, dict[str, Any]] = {}  # each origin's localStorage as last read from an open page
        self._poller: asyncio.Task | None = None
        self._watchers: set[asyncio.Task] = set()
        self._gen = 0  # bumped by every start and reset: a late snapshot or close of an earlier window is ignored
        self._snap_seq = 0  # snapshots in the order they were begun: a slow older one never replaces a newer one
        self._snap_kept = 0
        self._closing: set[Any] = set()  # browsers of windows closed by hand, while their close() runs
        self._shut = False  # aclose() has begun: no new window
        self.note = ""

    # -- what the page sees

    def state(self) -> dict[str, Any]:
        active = self._site is not None
        return {
            "active": active,  # a sign-in is under way (window open, or closed and waiting for Save or Discard)
            "site": self._site,
            "url": self._url if active else None,
            "open": active and self._open,
            "closed": active and not self._open,
            "cookies": len(self._snapshot["cookies"]) if active and self._snapshot else 0,
            "note": self.note if active else "",
        }

    # -- actions

    async def start(self, url: str) -> dict[str, Any]:
        url = _with_scheme(url)
        try:
            key, host = signin_key(url), signin_host(url)
        except ValueError as e:
            raise SigninError(422, f"Cannot sign in there: {e}")
        if self._shut:
            raise SigninError(503, "The app is shutting down.")
        async with self._lock:
            if self._site is not None:
                what = "open" if self._open else "waiting for Save or Discard"
                raise SigninError(409, f"A sign-in to {self._site} is already {what}; finish that one first.")
            self._gen += 1
            gen = self._gen
            browser = context = None
            try:
                if self._pw is None:
                    from playwright.async_api import async_playwright

                    self._pw = await async_playwright().start()
                browser = await self._launcher(self._pw)
                from image_detection.preprocess import BROWSER_UA

                context = await browser.new_context(user_agent=BROWSER_UA, viewport=dict(CONTEXT_VIEWPORT))
                page = await context.new_page()
                if self._shut:  # aclose() gave up waiting for this start: it must not leave a window behind
                    raise _ShutDown()
            except BaseException as e:  # also a cancel (shutdown) in the middle: the browser is never left running
                if browser is not None:
                    await _close_quietly("sign-in browser", browser.close)
                if self._shut:
                    await self._stop_driver()
                if not isinstance(e, Exception):
                    raise
                if self._shut:  # also a launch that failed because shutdown stopped Playwright under it
                    raise SigninError(503, "The app is shutting down.")
                log.warning("could not open the sign-in window: %s", type(e).__name__)
                raise SigninError(500, f"Could not open the sign-in window: {str(e).splitlines()[0] if str(e) else type(e).__name__}")
            self._browser, self._context = browser, context
            self._site, self._host, self._url = key, host, url
            self._open, self._snapshot, self.note = True, {"cookies": [], "origins": []}, ""
            self._origins = {}
            browser.on("disconnected", lambda *_: self._watch(gen))
            context.on("page", lambda p: p.on("close", lambda *_: self._watch(gen)))
            page.on("close", lambda *_: self._watch(gen))
            self._poller = asyncio.create_task(self._poll(gen), name="signin-snapshots")
        log.info("sign-in window opened for %s", key)
        try:
            await page.goto(url, wait_until="commit", timeout=STEP_TIMEOUT_S * 3000)
        except Exception as e:  # noqa: BLE001 - the window stays: the user can type the address there
            if gen == self._gen:
                self.note = f"The page did not load ({str(e).splitlines()[0][:200] if str(e) else 'error'}); " \
                            "you can type the address in the window."
        return self.state()

    async def save(self) -> dict[str, Any]:
        async with self._lock:
            if self._site is None:
                raise SigninError(409, "No sign-in window is open.")
            snap = self._snapshot
            if self._open:
                live = await self._take(full=True)
                if live is not None:
                    snap = live
            site = self._site
            if not snap or not snap["cookies"]:
                raise SigninError(
                    400,
                    f"No cookies of {site} were found, so there is nothing to save. Sign in to the site in the "
                    "window first, then press Save (or Discard).",
                )
            try:
                await asyncio.to_thread(write_session, self.sessions_dir, site, snap)
            except OSError as e:
                raise SigninError(500, f"Could not save the sign-in: {e.strerror or type(e).__name__}")
            count = len(snap["cookies"])
            await self._reset()
            await self._stop_driver()
        log.info("sign-in saved for %s (%d cookies)", site, count)
        return {"saved": site, "cookies": count}

    async def cancel(self) -> dict[str, Any]:
        async with self._lock:
            had = self._site
            await self._reset()
            await self._stop_driver()
        if had:
            log.info("sign-in to %s discarded", had)
        return {"discarded": had}

    async def aclose(self) -> None:
        """App shutdown: closes the window and Playwright, writes nothing. Waits (a while) for a start() under way, so
        the window it opens is closed too; one still starting after that closes itself (see start())."""
        self._shut = True
        locked = False
        try:
            async with asyncio.timeout(STEP_TIMEOUT_S):
                await self._lock.acquire()
                locked = True
        except TimeoutError:
            log.warning("a sign-in window was still opening at shutdown; it closes itself")
        try:
            await self._reset()
        finally:
            if locked:
                self._lock.release()
        await self._stop_driver()

    # -- internals

    async def _stop_driver(self) -> None:
        """Ends this module's own Playwright (a process of about 145 MB); the next start() makes a new one. Forgotten
        before the wait: one whose stop hangs is never used again."""
        pw, self._pw = self._pw, None
        if pw is not None:
            await _close_quietly("sign-in Playwright driver", pw.stop)

    async def _take(self, full: bool = False) -> dict[str, Any] | None:
        """A filtered snapshot of the open window's context; None when it cannot be read (closed, hung).

        `full` (Save, and the last look at a window closed by hand) asks Playwright's storage_state(), which opens an
        extra page for every origin visited before that no page shows now. While the user is typing that would flicker
        and swallow keys, so the other snapshots read the cookies and only the pages that are open, and keep what
        was read from the origins seen earlier. The localStorage of an origin passed through between two looks is only in
        a full snapshot, so it is missing when the whole browser is ended at once (its cookies are not)."""
        context, origins = self._context, self._origins
        if context is None:
            return None
        try:
            async with asyncio.timeout(STEP_TIMEOUT_S):
                if full:
                    state = await context.storage_state()
                else:
                    cookies = await context.cookies()
                    for entry in await asyncio.gather(*(self._read_page(p) for p in context.pages)):
                        if entry is None:
                            continue
                        origins.pop(entry["origin"], None)
                        if entry["localStorage"]:
                            origins[entry["origin"]] = entry
                    state = {"cookies": cookies, "origins": list(origins.values())}
        except Exception as e:  # noqa: BLE001 - never its text: it is the browser's, not the cookies', but keep it short
            log.info("sign-in snapshot failed: %s", type(e).__name__)
            return None
        return filter_state(state, self._host)

    @staticmethod
    async def _read_page(page: Any) -> dict[str, Any] | None:
        """An open page's {origin, localStorage}; None when it cannot be read now (navigating, hung, no storage)."""
        try:
            async with asyncio.timeout(PAGE_READ_TIMEOUT_S):
                return await page.evaluate(_READ_LOCAL_STORAGE)
        except Exception:  # noqa: BLE001 - the cookies count more, and the next look tries again
            return None

    def _is_closed(self) -> bool:
        try:
            return not self._browser.is_connected() or not self._context.pages
        except Exception:  # noqa: BLE001
            return True

    def _watch(self, gen: int) -> None:
        """A page closed or the browser went away: look at once whether the whole window is gone, so the last
        snapshot is taken while the context can still be read."""
        if gen != self._gen:
            return
        try:
            task = asyncio.get_running_loop().create_task(self._check(gen))
        except RuntimeError:
            return
        self._watchers.add(task)
        task.add_done_callback(self._watchers.discard)

    def _keep(self, gen: int, seq: int, snap: dict[str, Any] | None) -> None:
        """Stores snapshot number `seq` unless a newer one is already stored (or the sign-in has changed)."""
        if snap is not None and gen == self._gen and seq > self._snap_kept:
            self._snapshot, self._snap_kept = snap, seq

    async def _take_numbered(self, gen: int, full: bool = False) -> None:
        self._snap_seq += 1
        seq = self._snap_seq
        self._keep(gen, seq, await self._take(full))

    async def _check(self, gen: int) -> None:
        if gen != self._gen or not self._open:
            return
        if not self._is_closed():
            await self._take_numbered(gen)
            return
        async with self._lock:
            if gen != self._gen or not self._open:
                return
            # Closed by hand. The context may still be readable (the browser still runs with no window): one last
            # snapshot. Nothing is written: the page offers Save or Discard.
            try:
                connected = self._browser.is_connected()
            except Exception:  # noqa: BLE001
                connected = False
            if connected:
                await self._take_numbered(gen, full=True)
            self._open = False
            browser, self._browser, self._context = self._browser, None, None
            if browser is not None:
                self._closing.add(browser)  # _reset closes it too if this task is cancelled first
        log.info("sign-in window for %s was closed; waiting for Save or Discard", self._site)
        if browser is not None:
            try:
                await _close_quietly("sign-in browser", browser.close)
            finally:
                self._closing.discard(browser)

    async def _poll(self, gen: int) -> None:
        while gen == self._gen and self._open:
            await asyncio.sleep(SNAPSHOT_EVERY_S)
            try:
                await self._check(gen)
            except Exception as e:  # noqa: BLE001 - the next tick tries again
                log.info("sign-in snapshot failed: %s", type(e).__name__)

    async def _reset(self) -> None:
        """Closes the window (if open) and forgets the sign-in under way and its snapshot. Writes nothing."""
        self._gen += 1
        poller, self._poller = self._poller, None
        current = asyncio.current_task()
        for task in [poller, *self._watchers]:
            if task is not None and task is not current and not task.done():
                task.cancel()
        browsers = [b for b in (self._browser, *self._closing) if b is not None]
        self._browser = self._context = None
        self._closing.clear()
        self._site, self._host, self._url = None, "", ""
        self._open, self._snapshot, self.note = False, None, ""
        self._origins = {}
        self._snap_kept = self._snap_seq
        for browser in browsers:  # closing one twice (a hand-closed window's close was under way) does no harm
            await _close_quietly("sign-in browser", browser.close)


async def _close_quietly(what: str, closer: Callable[[], Awaitable[Any]]) -> None:
    from .runs import close_quietly  # not at the top: runs imports this module

    await close_quietly(what, closer)


# ---- routes -------------------------------------------------------------------------------------------------------


class SigninStartIn(BaseModel):
    url: str = Field(min_length=1, max_length=2000)


class SigninForgetIn(BaseModel):
    site: str = Field(min_length=1, max_length=300)


def register_signin_routes(app: Any, settings: Any, launcher: Launcher | None = None) -> None:
    """Adds the sign-in routes to `app` and the manager as app.state.signin (the lifespan closes it). `launcher`:
    an injectable browser launcher, (Playwright) -> Browser (tests run it headless). Raises RuntimeError when the
    sessions folder is inside the output folder."""
    from .server import request_is_local  # not at the top: server imports this module

    check_sessions_dir(settings.sessions_dir, settings.output_dir)
    manager = SigninManager(settings.sessions_dir, launcher)
    app.state.signin = manager
    sessions_dir = Path(settings.sessions_dir)

    def local_only(request: Request) -> None:
        if not request_is_local(request):
            raise HTTPException(403, LOCAL_ONLY_MESSAGE)

    async def call(coro):
        try:
            return await coro
        except SigninError as e:
            raise HTTPException(e.status, e.message)

    local = [Depends(local_only)]

    @app.post("/api/signin/start", dependencies=local)
    async def signin_start(body: SigninStartIn):
        return await call(manager.start(body.url))

    @app.get("/api/signin/state", dependencies=local)
    async def signin_state():
        return manager.state()

    @app.post("/api/signin/save", dependencies=local)
    async def signin_save():
        return await call(manager.save())

    @app.post("/api/signin/cancel", dependencies=local)
    async def signin_cancel():
        return await call(manager.cancel())

    @app.get("/api/signins", dependencies=local)
    async def signins_list():
        return {"signins": await asyncio.to_thread(list_sessions, sessions_dir)}

    @app.get("/api/signins/check", dependencies=local)
    async def signins_check(url: str):
        """Whether the search address `url` has a saved sign-in: {site, saved}. The key is worked out here, the
        same way a crawl does."""
        full = _with_scheme(url[:2000])
        try:
            key = signin_key(full)
        except ValueError as e:
            raise HTTPException(422, f"Cannot sign in there: {e}")
        return {"site": key, "saved": await asyncio.to_thread(has_session, sessions_dir, full)}

    @app.post("/api/signins/forget", dependencies=local)
    async def signins_forget(body: SigninForgetIn):
        if not await asyncio.to_thread(forget_session, sessions_dir, body.site):
            raise HTTPException(404, "There is no saved sign-in for that site.")
        log.info("saved sign-in for %s forgotten", body.site[:100])
        return {"forgotten": body.site}
