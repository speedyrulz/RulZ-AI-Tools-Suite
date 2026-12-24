"""Page loading with Playwright: render, scroll for lazy images, then collect image candidates and links."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable
from urllib.parse import quote, urlsplit

from playwright.async_api import BrowserContext
from playwright.async_api import Error as PlaywrightError

from .urls import (
    best_from_srcsets,
    browser_url,
    css_urls,
    is_svg_url,
    looks_like_image_file,
    normalize_image_url,
    normalize_page_url,
    original_candidates,
    parse_srcset,
    remove_dot_segments,
    resolve_url,
    url_origin,
    whatwg_clean,
)

log = logging.getLogger("crawler_app.crawler")

# Scrolls one viewport at a time so lazy loaders fire. At the bottom it gives infinite-scroll pages
# up to 600 ms to append more; when the page stops growing it stops, then returns to the top. 'instant':
# with the page's own scroll-behavior: smooth each step would be cut short by the next.
SCROLL_JS = """async (maxSteps) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const height = () => document.documentElement.scrollHeight;
  for (let i = 0; i < maxSteps; i++) {
    window.scrollBy({top: window.innerHeight, behavior: 'instant'});
    await sleep(150);
    if (window.scrollY + window.innerHeight < height() - 2) continue;
    const before = height();
    let grew = false;
    for (let t = 0; t < 6 && !grew; t++) {
      await sleep(100);
      grew = height() > before;
    }
    if (!grew) break;
  }
  window.scrollTo({top: 0, behavior: 'instant'});
}"""

# Waits (up to `ms`) until every <img> has loaded or failed, instead of for network idle, which pages
# with analytics or long polling never reach. (Not document.images: an element named "images" hides it.) A lazy <img>
# in a closed menu or gallery is never loaded, so such a page takes all of `ms`. Leaving early for it was tried: it loses
# pictures that scripts add or a gallery shows in that time, and the copy of one hidden while it was loading.
IMAGES_DONE_JS = """async (ms) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if ([...document.querySelectorAll('img')].every(i => i.complete)) return true;
    await new Promise(r => setTimeout(r, 100));
  }
  return false;
}"""
IMAGES_WAIT_MS = 1500
PAGE_CLOSE_TIMEOUT_S = 10.0  # the longest page.close() is waited for
ROBOTS_MAX_BYTES = 500 * 1024  # robots.txt is read up to here
ROBOTS_AT_ONCE = 8  # how many sites are asked for theirs at the same time

EXTRACT_JS = r"""() => {
  // The href of a link inside an <svg> is an object, not a string.
  const href = a => {
    try { return typeof a.href === 'string' ? a.href : new URL(a.getAttribute('href'), document.baseURI).href; }
    catch { return null; }
  };
  const imgs = [...document.querySelectorAll('img')].map(i => {
    const sources = i.parentElement && i.parentElement.tagName === 'PICTURE'
      ? [...i.parentElement.querySelectorAll('source')] : [];
    const pic = sources.map(s => s.getAttribute('srcset') || s.getAttribute('data-srcset')).filter(Boolean);
    const wider = sources.filter(s => /^\s*(?:(?:only\s+)?screen\s+and\s+)?\(\s*min-width\s*:[^()]*\)\s*$/i.test(s.media)
      && !matchMedia(s.media).matches).map(s => s.getAttribute('srcset')).filter(Boolean);
    return {
      src: i.getAttribute('src'),
      current: i.currentSrc || null,
      srcset: i.getAttribute('srcset'),
      dsrc: ['data-src', 'data-lazy-src', 'data-original', 'data-lazy'].map(n => i.getAttribute(n)).filter(Boolean),
      dsrcset: i.getAttribute('data-srcset') || i.getAttribute('data-lazy-srcset') || null,
      nw: i.naturalWidth, nh: i.naturalHeight, pic, wider,
      lazypic: sources.some(s => !s.getAttribute('srcset') && s.getAttribute('data-srcset')),
      link: i.closest('a[href]') ? href(i.closest('a[href]')) : null,
    };
  });
  const bgs = new Set();  // each once: a page's icons can all share one long inline picture
  for (const el of document.querySelectorAll('body *')) {
    const bg = getComputedStyle(el).backgroundImage;
    if (bg && bg !== 'none') bgs.add(bg);
  }
  const og = [...document.querySelectorAll('meta[property="og:image"], meta[name="og:image"]')]
    .map(m => m.getAttribute('content')).filter(Boolean);
  const links = [...document.querySelectorAll('a[href]')].map(href).filter(Boolean);
  return {base: document.baseURI, imgs, bgs: [...bgs], og, links: [...new Set(links)]};
}"""


class PageError(Exception):
    """The page could not be loaded. Fails only that page."""


class RiskyAddress(Exception):
    """A signed-in request would have gone (straight or through a redirect) to an address that could sign the user
    out or change the account (urls.risky_link). `url` is that address."""

    def __init__(self, url: str):
        super().__init__(f"it leads to {url[:200]}, which could sign you out or change your account; not opened")
        self.url = url


class RobotsBlocked(Exception):
    """With Respect robots.txt on, a redirect led to an address the robots.txt there rules out. `url` is that address."""

    def __init__(self, url: str):
        super().__init__(f"it redirects to {url[:200]}, which robots.txt rules out; not downloaded")
        self.url = url


MAX_REDIRECTS = 20  # as Playwright's own default for context.request


def redirect_target(url: str, status: int, headers: dict[str, str]) -> str | None:
    """Where a 3xx answer sends the request (absolute), or None when it is not a redirect. The Location header is read
    as a browser reads it (urls.whatwg_clean: `\\logout` is `/logout`). ValueError for one that cannot be read."""
    loc = headers.get("location")
    if not (300 <= status < 400) or status == 304 or not loc:
        return None
    try:
        loc = loc.encode("latin-1").decode("utf-8")  # header bytes arrive as Latin-1; browsers read them as UTF-8
    except UnicodeError:
        pass
    loc = whatwg_clean(loc)
    if not loc:  # only spaces or control characters: not a redirect to the same address over and over
        raise ValueError("an empty Location")
    target = resolve_url(url, loc)
    p = urlsplit(target)
    p.port  # noqa: B018 - raises ValueError for a port that is not a number
    return target


async def guarded_get(
    api: Any, url: str, guard: Callable[[str], bool] | None, allowed: Callable[[str], Awaitable[bool]] | None = None,
    **kwargs: Any,
) -> Any:
    """api.get(url) (context.request), with redirects followed here instead of by Playwright, so that no hop goes to
    an address `guard` refuses (RiskyAddress), nor is redirected to one `allowed` (robots.txt) says no to
    (RobotsBlocked; the caller has checked `url` itself). Other errors are Playwright's. The caller disposes the
    answer. `timeout` (ms) is for all hops together, as Playwright's own is; asking `allowed` doesn't count."""
    left = kwargs.pop("timeout", None)
    out_of_time = False
    for hop in range(MAX_REDIRECTS + 1):
        if guard is not None and guard(url):
            raise RiskyAddress(url)
        if hop and allowed is not None and not await allowed(url):
            raise RobotsBlocked(url)
        if left:
            kwargs["timeout"] = left
        asked_at = time.monotonic()
        resp = await api.get(url, max_redirects=0, **kwargs)
        if left:
            left -= (time.monotonic() - asked_at) * 1000
            out_of_time = left <= 0
        try:
            target = redirect_target(url, resp.status, resp.headers)
        except ValueError:  # a Location nobody can read: a failed fetch, never an exception past the caller
            target = ""
        if target is None:
            return resp
        try:
            await resp.dispose()
        except PlaywrightError:  # pragma: no cover - the context is closing
            pass
        if not target:
            raise PlaywrightError("redirected to an address that cannot be read")
        if not target.startswith(("http://", "https://")):
            raise PlaywrightError(f"redirected to an unsupported address: {target[:200]}")
        if out_of_time:
            raise PlaywrightError("the redirects took longer than the download timeout")
        url = target
    raise PlaywrightError(f"more than {MAX_REDIRECTS} redirects")


@dataclass(frozen=True)
class ImageCandidate:
    """`urls` is tried in order: guessed full-size originals first (`guesses` of them), then the address
    the page uses, then possibly the copy the browser actually showed, as a backup."""

    url: str  # absolute http(s) or data: URL
    page: str  # page it was found on (used as Referer)
    short_edge: int | None = None  # rendered natural size if known, for skipping tiny images early
    fallbacks: tuple[str, ...] = ()  # tried in order if `url` fails
    guesses: int = 0  # how many of `urls`, from the front, are guessed originals the page never used
    # The picture file the page links the image to, when that is one of its guesses; `url` itself on a linked file
    # that is a candidate alone (`link_alone`: its image is an icon other links share).
    linked: str | None = None

    @property
    def urls(self) -> tuple[str, ...]:
        return (self.url, *self.fallbacks)

    @property
    def ids(self) -> tuple[str, ...]:
        """The guesses and the page's own address: what makes two candidates the same image. The backup
        is left out, since unrelated images can share one (a lazy loader's placeholder)."""
        return self.urls[: self.guesses + 1]

    @property
    def link_alone(self) -> bool:
        return not self.guesses and self.linked == self.url


@dataclass
class PageResult:
    url: str  # final URL after redirects
    images: list[ImageCandidate]
    links: list[str]  # normalized absolute page URLs, not yet filtered for site/robots


# A lazy-load attribute that is only a switch (data-lazy="true", data-original="1"), not an address.
_FLAG = re.compile(
    r"\s*(?:true|false|yes|no|on|off|lazy|lazyload|lazyloaded|loaded|auto|none|null|undefined|\d+)?\s*", re.IGNORECASE
)
_W_SET = re.compile(r"\s\d+w\s*(?:,|$)", re.IGNORECASE)  # a srcset with widths


def _better_than_shown(i: dict, sets: list[str], shown: str, base: str) -> str | None:
    """The largest copy of an image the browser really loaded. Widths (`w`) compare across all sources, but `1x` or
    no descriptor doesn't: a phone's <source> says 1x like the desktop's. So such entries count only when they are in
    the set the browser picked from, or belong to a wider screen than ours."""
    wide = [s for s in sets if _W_SET.search(s)]
    wider = [s for s in i.get("wider", []) if s not in wide][:1]  # what the widest screen would show
    own: list[str] = []
    density = 1000.0  # of the shown entry, as parse_srcset scores it
    for s in sets:
        for u, score in parse_srcset(s):
            if normalize_image_url(u, base) == shown:
                own.append(s)
                density = score
                break
    if any(s in wide for s in own):
        return best_from_srcsets(wide + wider)
    if wider:
        return best_from_srcsets(wider)
    if not own and i.get("srcset"):  # shown is the plain src, which is the 1x entry of the img's own srcset
        own = [i["srcset"]]
    best = max(((s, u) for o in own for u, s in parse_srcset(o) if not is_svg_url(u)), default=(0.0, shown))
    if best[0] <= density:
        best = (density, shown)
    if density <= 0:  # the page says "0x": it tells nothing about the size
        return best[1]
    pixels = i["nw"] * best[0] / density  # naturalWidth is already divided by the shown entry's density
    if any(score > pixels for s in wide for _, score in parse_srcset(s)):
        return best_from_srcsets(wide)
    return best[1]


def _pick_img(i: dict, base: str) -> tuple[str | None, int | None, str | None]:
    """(url, size hint, backup): the largest srcset candidate, else the lazy-load attribute, else what
    the browser shows. An image the browser loaded without a lazy loader goes through _better_than_shown.
    The natural size is only a reliable hint when the shown image is the one we picked. When it isn't, the shown
    copy is the backup if the browser really loaded it (bigger than a 1x1 placeholder), in case the picked URL
    turns out to be broken or in a format we can't read."""
    shown = normalize_image_url(i.get("current") or i.get("src") or "", base)
    dsrcs = i.get("dsrc") or []
    dsrc = next((d for d in ([dsrcs] if isinstance(dsrcs, str) else dsrcs) if not _FLAG.fullmatch(d)), None)
    dsrcset = i.get("dsrcset")
    if dsrcset and _FLAG.fullmatch(dsrcset):
        dsrcset = None
    sets = [s for s in (dsrcset, i.get("srcset"), *i.get("pic", [])) if s]
    best = best_from_srcsets(sets)
    # A data: picture in srcset next to a lazy-load address is the loader's placeholder.
    picked = dsrc if dsrc and best and best[:5].lower() == "data:" else best or dsrc
    url = normalize_image_url(picked, base) if picked else None
    if not url:
        hint = min(i["nw"], i["nh"]) if i.get("nw") and i.get("nh") else None
        return shown, hint, None
    loaded = (i.get("nw") or 0) > 1 and (i.get("nh") or 0) > 1
    if (
        loaded and shown and sets and not (dsrc or dsrcset or i.get("lazypic"))
        and not shown.startswith("data:") and not is_svg_url(shown)
    ):
        better = normalize_image_url(_better_than_shown(i, sets, shown, base) or "", base)
        if better == shown:
            return shown, None, url if url != shown and not url.startswith("data:") else None
        url = better or url
    backup = shown if shown and shown != url and loaded and not shown.startswith("data:") else None
    return url, None, backup


def extract_candidates(
    raw: dict, page_url: str, prefer_originals: bool = True
) -> tuple[list[ImageCandidate], list[str]]:
    """With prefer_originals, each image is first tried at its full-size original: the image file its
    <a> links to, or the URL with the site's resize markers removed (see urls.original_candidates)."""
    base = raw.get("base") or page_url
    seen: set[str] = set()
    images: list[ImageCandidate] = []
    # Links of images that share an address already taken (an icon, a spacer): each still leads to its own picture.
    # Added last: a thumbnail further down with the same link is the better candidate (it has a copy to fall back on).
    shared_links: dict[str, None] = {}

    def add(url: str | None, hint: int | None = None, link: str | None = None, backup: str | None = None) -> None:
        if backup and is_svg_url(url) and not is_svg_url(backup):
            url, backup = backup, None  # the picked copy is a vector image: use the raster one the browser showed
        if not url or is_svg_url(url):
            return
        if is_svg_url(backup):
            backup = None
        if not prefer_originals or is_svg_url(link) or (link and not looks_like_image_file(link)):
            link = None

        if url in seen:
            if link:
                shared_links[link] = None
            return
        guesses: list[str] = []
        if prefer_originals:
            # Known resize patterns first: a linked ".jpg" can also be a page (e.g. Wikipedia's File: pages).
            guesses = original_candidates(url)
            if link and link != url and link not in guesses:
                guesses.append(link)
        backups = (backup,) if backup and backup != url and backup not in guesses else ()
        if guesses:
            # The displayed size says nothing about the original's, so don't skip on it.
            cand = ImageCandidate(guesses[0], page_url, None, (*guesses[1:], url, *backups), len(guesses),
                                  link if link in guesses else None)
        else:
            cand = ImageCandidate(url, page_url, hint, backups)
        if cand.url in seen:
            if link:
                shared_links[link] = None
            return
        seen.update(cand.ids)
        images.append(cand)

    for i in raw.get("imgs", []):
        url, hint, backup = _pick_img(i, base)
        add(url, hint, normalize_image_url(i["link"], base) if i.get("link") else None, backup)
    for bg in raw.get("bgs", []):
        for u in css_urls(bg):
            add(normalize_image_url(u, base))
    for u in raw.get("og", []):
        add(normalize_image_url(u, base))

    for link in shared_links:
        if link not in seen:
            seen.add(link)
            images.append(ImageCandidate(link, page_url, linked=link))

    links: list[str] = []
    seen_links: set[str] = set()
    for href in raw.get("links", []):
        u = normalize_page_url(href, base)
        if u and u not in seen_links:
            seen_links.add(u)
            links.append(u)
    return images, links


_MOVED_ON = "context was destroyed"  # in Playwright's error when the page navigates while a script runs in it


async def _address_now(page: Any) -> str:
    """The address of the page after it moved on. For a few milliseconds the old page can still be the one that
    answers, with the same error; the caller limits how long this may take."""
    while True:
        try:
            return await page.evaluate("location.href")
        except PlaywrightError as e:
            if _MOVED_ON not in str(e):
                raise
        await asyncio.sleep(0.1)


async def load_page(
    context: BrowserContext,
    url: str,
    timeout_s: float,
    max_scroll_steps: int,
    prefer_originals: bool = True,
    keep: Callable[[str], bool] | None = None,
    on_page: Callable[[Any], Awaitable[None]] | None = None,
) -> PageResult:
    """`keep(final_url)` False (a redirect left the crawl): the page is returned empty, without the
    scrolling and waiting, which are the slow part. `on_page(page)` (a signed-in crawl's
    request guard) is awaited before the page loads anything; when it raises, the page is closed and not
    loaded (PageError)."""
    page = await context.new_page()
    try:
        if on_page is not None:
            await on_page(page)
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_s * 1000)
        except PlaywrightError as e:
            raise PageError(f"load failed: {str(e).splitlines()[0]}") from e
        if resp is not None:
            if resp.status >= 400:
                raise PageError(f"HTTP {resp.status}")
            try:
                ctype = (await resp.all_headers()).get("content-type", "").lower()
            except PlaywrightError as e:  # the tab went away
                raise PageError(f"load failed: {str(e).splitlines()[0]}") from e
            if ctype and "html" not in ctype:
                raise PageError(f"not a web page ({ctype.split(';')[0]})")
        final = normalize_page_url(page.url) or url
        if keep is not None and not keep(final):
            return PageResult(final, [], [])

        # evaluate() has no timeout of its own: a page whose script never yields would hold the crawl
        # forever. The scroll takes at most ~0.75 s a step, the image wait 1.5 s. (asyncio.timeout, not
        # wait_for: on Python 3.11 wait_for can swallow a Cancel that arrives as the script finishes.)
        budget = timeout_s + 0.75 * max_scroll_steps + IMAGES_WAIT_MS / 1000
        try:
            async with asyncio.timeout(budget):
                for attempt in (1, 2, 3):
                    try:
                        if attempt > 1:
                            # The page moved on by itself (a meta refresh, a delayed script): read the page it went
                            # to. Its address is asked of the page: page.url may still be the old one here.
                            final = normalize_page_url(await _address_now(page)) or url
                            if keep is not None and not keep(final):
                                return PageResult(final, [], [])
                            await page.wait_for_load_state("domcontentloaded")
                        await page.evaluate(SCROLL_JS, max_scroll_steps)
                        await page.evaluate(IMAGES_DONE_JS, IMAGES_WAIT_MS)
                        raw = await page.evaluate(EXTRACT_JS)
                        break
                    except PlaywrightError as e:
                        if attempt == 3 or _MOVED_ON not in str(e):
                            raise
        except TimeoutError as e:
            raise PageError(f"page scripts did not finish within {budget:.0f} s") from e
        except PlaywrightError as e:
            raise PageError(f"page script failed: {str(e).splitlines()[0]}") from e
        final = normalize_page_url(page.url) or url  # scripts can change the address (history.pushState)
        try:
            images, links = extract_candidates(raw, final, prefer_originals)
        except Exception as e:  # noqa: BLE001 - markup nobody thought of: it costs this page, never the whole search
            log.exception("could not read the pictures and links of %s", final[:200])
            raise PageError(f"could not read the page's pictures and links ({type(e).__name__})") from e
        return PageResult(final, images, links)
    finally:
        # Bounded like the context and browser closes (runs.close_quietly): a hung renderer must not hang the run.
        try:
            async with asyncio.timeout(PAGE_CLOSE_TIMEOUT_S):
                await page.close()
        except TimeoutError:
            log.warning("closing a page did not finish within %.0f s; leaving it", PAGE_CLOSE_TIMEOUT_S)
        except PlaywrightError as e:  # already gone
            log.info("closing a page failed: %s", str(e).splitlines()[0] if str(e) else e)


_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def _normalize_pct(s: str) -> str:
    """RFC 9309 matching form: non-ASCII characters percent-encoded, %XX in upper case, and %XX of an
    unreserved character turned back into the character (so /%7Efoo and /~foo are one path)."""
    s = quote(s, safe="%" + "".join(_UNRESERVED) + ":/?#[]@!$&()*+,;=")  # ' is sent as %27

    def one(m: re.Match) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()

    return _PCT.sub(one, s)


def _wild_match(compiled: tuple[list[str], bool], target: str) -> bool:
    """Does `target` start with the pattern (its literal parts in order, `*` between them), and end with it
    when anchored? Each part is found leftmost after the previous one, which is enough for `*`-only
    patterns and never backtracks: at most one str.find per part."""
    parts, anchored = compiled
    first, *rest = parts
    if not rest:  # no `*`
        return target == first if anchored else target.startswith(first)
    if not target.startswith(first):
        return False
    pos = len(first)
    *middle, last = rest
    for part in middle:
        i = target.find(part, pos)
        if i < 0:
            return False
        pos = i + len(part)
    if anchored:
        return len(target) - len(last) >= pos and target.endswith(last)
    return target.find(last, pos) >= 0


class RobotsRules:
    """The "*" group of one robots.txt, matched the way RFC 9309 says: the longest matching pattern wins,
    Allow wins a tie, `*` matches any run of characters, a final `$` anchors the end. Patterns are compared
    with the URL's path plus query. (Python's RobotFileParser has no wildcards and takes the first match.)"""

    def __init__(self, text: str = "", *, disallow_all: bool = False):
        self.disallow_all = disallow_all
        self._rules: list[tuple[bool, int, tuple[list[str], bool]]] = []  # (allow, pattern length, compiled)
        self._delay: float | None = None
        if text:
            self._parse(text)

    def _parse(self, text: str) -> None:
        in_star = False  # inside a group that names "*"
        group_open = False  # the last line was a User-agent line, so the next one joins that group
        for line in text.lstrip("\ufeff").splitlines():
            line = line.split("#", 1)[0].strip()
            field, sep, value = line.partition(":")
            if not sep:
                continue
            field, value = field.strip().lower(), value.strip()
            if field == "user-agent":
                if not group_open:
                    in_star = False
                group_open = True
                in_star = in_star or value == "*"
                continue
            group_open = False
            if not in_star:
                continue
            if field in ("allow", "disallow"):
                if value:  # an empty Disallow allows everything: no rule
                    # Specificity is the length of the normalized pattern, so /%61 and /a weigh the same.
                    self._rules.append((field == "allow", len(_normalize_pct(value)), self._compile(value)))
            elif field == "crawl-delay":
                try:
                    self._delay = float(value)
                except ValueError:
                    pass

    @staticmethod
    def _compile(pattern: str) -> tuple[list[str], bool]:
        """(the literal parts between the `*`s, anchored at the end). Matched by _wild_match, not a regex:
        a site's robots.txt is untrusted, and a pattern like /a*a*a*a*...$ makes a regex backtrack for minutes."""
        anchored = pattern.endswith("$")
        if anchored:
            pattern = pattern[:-1]
        return _normalize_pct(pattern).split("*"), anchored

    def can_fetch(self, url: str) -> bool:
        if self.disallow_all:
            return False
        p = urlsplit(browser_url(url))
        target = _normalize_pct(remove_dot_segments(p.path) + ("?" + p.query if p.query else ""))
        best_len, allow = -1, True
        for is_allow, length, pat in self._rules:
            if (length > best_len or (length == best_len and is_allow)) and _wild_match(pat, target):
                best_len, allow = length, is_allow
        return allow

    def crawl_delay(self) -> float | None:
        return self._delay


class Robots:
    """robots.txt per origin, fetched through the run's browser context. A missing robots.txt (4xx) or
    one that can't be fetched means everything is allowed. A server error (5xx) means nothing is, as
    RFC 9309 asks; `on_note` is told so once per site."""

    def __init__(
        self, context: BrowserContext, timeout_s: float, on_note: Callable[[str], None] | None = None,
        guard: Callable[[str], bool] | None = None,
    ):
        self._context = context
        self._guard = guard  # signed in: redirects are followed by guarded_get, never to a refused address
        self._timeout_ms = timeout_s * 1000
        self._on_note = on_note
        self._parsers: dict[str, RobotsRules | None] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _parser(self, url: str) -> RobotsRules | None:
        origin = url_origin(url)
        if origin in self._parsers:
            return self._parsers[origin]
        # The crawl and the picture downloads (redirects) ask at the same time: one fetch, one note per site.
        async with self._locks.setdefault(origin, asyncio.Lock()):
            return await self._load(origin)

    async def _load(self, origin: str) -> RobotsRules | None:
        if origin not in self._parsers:
            parser: RobotsRules | None = None
            try:
                if self._guard is not None:
                    resp = await guarded_get(
                        self._context.request, f"{origin}/robots.txt", self._guard, timeout=self._timeout_ms
                    )
                else:
                    resp = await self._context.request.get(f"{origin}/robots.txt", timeout=self._timeout_ms)
                try:
                    if resp.ok:
                        # Not resp.text(): it decodes strictly, and one Latin-1 comment ("# Café") would
                        # raise and end the whole run.
                        # Only the first 500 KiB is read, as RFC 9309 allows (and Google does).
                        body = await resp.body()
                        if len(body) > ROBOTS_MAX_BYTES:  # and not the cut-off half of a rule
                            end = body.rfind(b"\n", 0, ROBOTS_MAX_BYTES)
                            body = body[: end + 1 if end >= 0 else ROBOTS_MAX_BYTES]
                        text = body.decode("utf-8", "replace")
                        parser = RobotsRules(text)
                    elif resp.status >= 500:
                        parser = RobotsRules(disallow_all=True)
                        if self._on_note:
                            self._on_note(
                                f"robots.txt on {origin} answered HTTP {resp.status}, so the site counts as closed "
                                "to crawlers; turn off Respect robots.txt to crawl it anyway"
                            )
                finally:
                    try:
                        await resp.dispose()
                    except PlaywrightError:  # pragma: no cover - the context is already closing
                        pass
            except PlaywrightError as e:
                log.info("robots.txt unavailable for %s: %s", origin, str(e).splitlines()[0])
            except Exception as e:  # noqa: BLE001 - an unreadable robots.txt is a missing one, never a failed run
                log.info("robots.txt unreadable for %s: %s: %s", origin, type(e).__name__, e)
                parser = None
            self._parsers[origin] = parser
        return self._parsers[origin]

    async def ask_ahead(self, urls: Iterable[str]) -> None:
        """Reads the robots.txt of every site in `urls` not read yet, several at once: allowed() then answers at once,
        instead of a page's picture hosts being asked one after another."""
        ask: dict[str, str] = {}
        for u in urls:
            try:
                ask.setdefault(url_origin(u), u)
            except ValueError:
                pass  # an address nobody can read: allowed() deals with it
        few = asyncio.Semaphore(ROBOTS_AT_ONCE)

        async def one(url: str) -> None:
            async with few:
                await self._parser(url)

        await asyncio.gather(*(one(u) for origin, u in ask.items() if origin not in self._parsers))

    async def allowed(self, url: str) -> bool:
        parser = await self._parser(url)
        return parser is None or parser.can_fetch(url)

    async def crawl_delay(self, url: str) -> float:
        parser = await self._parser(url)
        delay = parser.crawl_delay() if parser else None
        return float(delay) if delay else 0.0
