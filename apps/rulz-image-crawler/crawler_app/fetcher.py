"""Fetch image bytes through the run's browser context, so requests carry the site's cookies and referer."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import dataclasses
import email.utils
import hashlib
import io
import re
import time
import warnings
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import AsyncIterator, Awaitable, Callable
from urllib.parse import unquote, urlsplit

from PIL import Image, features

from playwright.async_api import BrowserContext
from playwright.async_api import Error as PlaywrightError

from .crawler import ImageCandidate, RiskyAddress, RobotsBlocked, guarded_get
from .neardup import MAX_DISTANCE, fingerprint, near
from .urls import sniff_image

try:
    import pillow_heif  # noqa: F401  (the engine registers it with Pillow if present)

    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False


def _pillow_reads_avif() -> bool:
    # Pillow 11.2+ reads AVIF by itself; an older one only warns that the feature is unknown.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return bool(features.check("avif"))
        except Exception:  # noqa: BLE001 - pragma: no cover
            return False


AVIF_OK = _pillow_reads_avif()
# Only ask servers for AVIF when the engine can read it: CDNs that pick the format from this header
# would otherwise send every image in a format that is then thrown away.
ACCEPT = ("image/avif," if AVIF_OK else "") + "image/webp,image/*,*/*;q=0.8"


class FetchError(Exception):
    """The image could not be fetched or is not a type the engine can read. Fails only that image.
    `temporary`: the network or the server failed, so the same address may work another time."""

    def __init__(self, message: str = "", temporary: bool = False):
        super().__init__(message)
        self.temporary = temporary


class FetchBlocked(FetchError):
    """Not downloaded because a redirect led to an address robots.txt rules out."""


class RateLimited(FetchError):
    def __init__(self, retry_after_s: float):
        super().__init__(f"fetch failed: HTTP 429 (rate limited for {retry_after_s:.0f}s)", temporary=True)
        self.retry_after_s = retry_after_s


def _host(url: str) -> str:
    try:
        return "" if url[:5].lower() == "data:" else urlsplit(url).hostname or ""
    except ValueError:  # an address nobody can read: the download says so
        return ""


class HostGate:
    """Per-host politeness for image downloads: at most `per_host` requests at once. After a 429 on a
    guessed original, that host's guesses are skipped (the page's own copy is fetched instead) until
    its Retry-After has passed. After a 429 on a page's own copy, every download from that host waits
    that long and the copy is tried once more, instead of hammering a site that asked us to slow down.
    `on_limited(host, seconds, held)` is told once per cool-down (`held`: downloads are waiting)."""

    def __init__(self, per_host: int = 2, on_limited: Callable[[str, float, bool], None] | None = None):
        self.per_host = per_host
        self.on_limited = on_limited
        self._slots: dict[str, asyncio.Semaphore] = {}
        self._cool_until: dict[str, float] = {}  # guesses are skipped until then
        self._hold_until: dict[str, float] = {}  # every download waits until then

    def slot(self, host: str) -> asyncio.Semaphore:
        if host not in self._slots:
            self._slots[host] = asyncio.Semaphore(self.per_host)
        return self._slots[host]

    def cooling(self, host: str) -> bool:
        return self._cool_until.get(host, 0.0) > time.monotonic()

    def holding(self, host: str) -> bool:
        return self._hold_until.get(host, 0.0) > time.monotonic()

    def limited(self, host: str, retry_after_s: float, hold: bool = False) -> None:
        first = not (self.holding(host) if hold else self.cooling(host))
        until = time.monotonic() + retry_after_s
        self._cool_until[host] = max(self._cool_until.get(host, 0.0), until)
        if hold:
            self._hold_until[host] = max(self._hold_until.get(host, 0.0), until)
        if first and self.on_limited:
            self.on_limited(host, retry_after_s, hold)

    def hold_left(self, host: str) -> float:
        """The seconds until `host` may be asked again (0 or less: it may be now)."""
        return self._hold_until.get(host, 0.0) - time.monotonic()

    async def wait_hold(self, host: str) -> None:
        while (left := self.hold_left(host)) > 0:
            await asyncio.sleep(left)

    @contextlib.asynccontextmanager
    async def slot_after_hold(self, host: str) -> AsyncIterator[None]:
        """A download slot for `host`, taken only when the host is not on hold. The hold is checked
        again once the slot is ours: requests queued behind a full host would otherwise all go out
        the moment a 429 started the hold, and each get another 429."""
        while True:
            await self.wait_hold(host)
            async with self.slot(host):
                if not self.holding(host):
                    yield
                    return


class FetchLine:
    """The pictures waiting to be downloaded, at most `size` of them (put waits then). get() gives the oldest one whose
    host has a download slot free and is not on hold, so a slow, dead or rate-limited host keeps `per_host` workers
    busy, not all of them; the pictures of one host stay in order. The gate still does the actual limiting: a picture's
    later addresses can be on another host. Event-loop only: nothing is awaited between a look and the change after it."""

    def __init__(self, size: int, gate: HostGate):
        self._size = size
        self._gate = gate
        self._waiting: deque[tuple[tuple[str, ...], ImageCandidate]] = deque()  # (the hosts of its addresses, it)
        self._busy: Counter[str] = Counter()  # host -> workers on its pictures
        self._ended = False
        self._changed = asyncio.Event()

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()  # who waits from now on waits for the next change

    async def put(self, cand: ImageCandidate | None) -> None:
        """None: no more will come."""
        if cand is None:
            self._ended = True
        else:
            hosts = tuple(_host(u) for u in cand.urls)
            while len(self._waiting) >= self._size:
                await self._changed.wait()
            self._waiting.append((hosts, cand))
        self._wake()

    async def get(self) -> tuple[str, ImageCandidate] | None:
        """(host, picture), or None once there are no more. Give the host back with done(host) after the download."""
        while True:
            soonest: float | None = None  # when the first hold of a host that has pictures waiting ends
            for i, (hosts, cand) in enumerate(self._waiting):
                # The address fetch_image starts with: it leaves out guesses on a host that asked to slow down.
                host = next((h for n, h in enumerate(hosts) if n >= cand.guesses or not self._gate.cooling(h)), hosts[0])
                if (left := self._gate.hold_left(host)) > 0:
                    soonest = left if soonest is None else min(soonest, left)
                elif self._busy[host] < self._gate.per_host:
                    del self._waiting[i]
                    self._busy[host] += 1
                    self._wake()  # room for one more
                    return host, cand
            if self._ended and not self._waiting:
                return None
            try:
                async with asyncio.timeout(soonest):  # not wait_for: on Python 3.11 it can swallow a Cancel
                    await self._changed.wait()
            except TimeoutError:
                pass  # a hold ended

    def done(self, host: str) -> None:
        self._busy[host] -= 1
        self._wake()


def _retry_after(value: str | None) -> float:
    """Seconds to wait from a Retry-After header: delay-seconds or an HTTP date, kept within 5 s - 15 min."""
    try:
        seconds = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        try:
            when = email.utils.parsedate_to_datetime(value)  # type: ignore[arg-type]
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, IndexError, OverflowError):
            return 60.0
    if seconds != seconds:  # NaN
        return 60.0
    return min(900.0, max(5.0, seconds))


@dataclass(frozen=True)
class FetchedImage:
    url: str
    page: str
    data: bytes  # original bytes, exactly as served
    ext: str
    mime: str
    sha256: str
    width: int | None = None
    height: int | None = None
    is_original: bool = False  # a guessed full-size original was fetched, not the displayed URL

    @property
    def megapixels(self) -> float | None:
        return self.width * self.height / 1e6 if self.width and self.height else None


def _decode_data_url(url: str) -> bytes:
    header, _, payload = url.partition(",")
    if ";base64" not in header.lower():
        raise FetchError("inline image is not base64")
    # As a browser reads it: the payload may be percent-encoded and its closing "=" may be missing.
    payload = re.sub(r"[^A-Za-z0-9+/]", "", unquote(payload))
    try:
        return base64.b64decode(payload + "=" * (-len(payload) % 4), validate=False)
    except (binascii.Error, ValueError) as e:
        raise FetchError(f"invalid inline image: {e}") from e


def _dimensions(data: bytes) -> tuple[int | None, int | None]:
    """Width and height from the file header (no full decode)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Image.DecompressionBombError as e:
        # Pillow refuses to open it at all, so the engine couldn't check it either.
        limit = f" (over {2 * Image.MAX_IMAGE_PIXELS / 1e6:.0f} megapixels)" if Image.MAX_IMAGE_PIXELS else ""
        raise FetchError(f"image too large to check{limit}") from e
    except Exception:  # noqa: BLE001 - unknown size just means no megapixel check
        return None, None


def check_image_bytes(url: str, page: str, data: bytes, max_bytes: int) -> FetchedImage:
    """Type, size and hash of downloaded bytes. CPU-bound for big files: call it in a worker thread."""
    if len(data) > max_bytes:
        raise FetchError("image too large")
    kind = sniff_image(data, HEIF_OK, AVIF_OK)
    if kind is None:
        raise FetchError("unsupported image type (SVG, ICO or not an image)")
    ext, mime = kind
    w, h = _dimensions(data)
    return FetchedImage(url, page, data, ext, mime, hashlib.sha256(data).hexdigest(), w, h)


def check_data_url(url: str, page: str, max_bytes: int) -> FetchedImage:
    return check_image_bytes(url, page, _decode_data_url(url), max_bytes)


# Playwright errors that asking again won't change.
_LASTING = re.compile(r"redirected to an |more than \d+ redirects|max redirect count|invalid url", re.IGNORECASE)


def _failed(e: PlaywrightError) -> FetchError:
    first = (str(e).splitlines() or [""])[0]
    return FetchError(f"fetch failed: {first}", temporary=not _LASTING.search(first))


def _same_picture(a: FetchedImage, b: FetchedImage) -> bool:
    """One picture in two sizes (the strict near-duplicate rule). Decodes both: call it in a worker thread."""
    try:
        fa, fb = fingerprint(a.data), fingerprint(b.data)
    except MemoryError:
        return False
    return fa is not None and fb is not None and near(fa, fb, MAX_DISTANCE["strict"])


TINY_GUESS_EDGE = 32  # px: a guessed original with a shorter edge is a placeholder, not the full-size picture


async def fetch_image(
    context: BrowserContext, cand: ImageCandidate, timeout_s: float, max_bytes: int, gate: HostGate | None = None,
    guard: Callable[[str], bool] | None = None, allowed: Callable[[str], Awaitable[bool]] | None = None,
    repeated: Callable[[str, str], bool] | None = None,
) -> FetchedImage:
    """Tries each of cand.urls in turn; the error reported is the last one's. `guard` (a signed-in crawl): redirects
    are followed by guarded_get, and an address it refuses is never requested, straight or through a redirect.
    `allowed` (Respect robots.txt) is asked about each address a redirect leads to, before it is requested; the
    caller has already checked cand.urls. Some sites answer an address they don't know with a "not available"
    picture: a guess is put aside when `repeated(sha256, address)` says that these bytes already came from another
    guessed address, or when it is tiny and the page has its own copy. It is returned only if the rest fails for good,
    or turns out to be the same picture. The error raised is `temporary` when any address may work another time."""
    gate = gate or HostGate()
    err: FetchError | None = None
    aside: FetchedImage | None = None
    later = False  # an address failed for now, or was left out because its site asked us to slow down
    for n, url in enumerate(cand.urls):
        guess = n < cand.guesses
        host = urlsplit(url).hostname or ""
        if guess and gate.cooling(host):
            later = True
            continue
        for attempt in (1, 2):
            try:
                async with gate.slot_after_hold(host):
                    if guess and gate.cooling(host):  # a 429 arrived while this waited for a slot
                        later = True
                        break
                    img = await _fetch_one(context, url, cand.page, timeout_s, max_bytes, guard, allowed)
            except RateLimited as e:
                gate.limited(host, e.retry_after_s, hold=not guess)
                err = e
                if guess or attempt == 2:
                    later = True
                    break
                continue  # the page's own copy: wait out Retry-After, then one more try
            except FetchError as e:
                err = e
                later = later or e.temporary
                break
            if not guess:
                if aside is not None and await asyncio.to_thread(_same_picture, aside, img):
                    return aside  # no placeholder: the same original at two addresses
                return img
            img = dataclasses.replace(img, is_original=True)
            again = repeated is not None and repeated(img.sha256, url)
            tiny = bool(img.width and img.height) and min(img.width, img.height) < TINY_GUESS_EDGE
            if again or (tiny and len(cand.urls) > cand.guesses):
                aside = aside or img
                break
            return img
    if aside is not None and not later:
        return aside
    err = err or FetchError("no address to fetch")
    err.temporary = err.temporary or later
    raise err


async def _fetch_one(
    context: BrowserContext, url: str, page: str, timeout_s: float, max_bytes: int,
    guard: Callable[[str], bool] | None = None, allowed: Callable[[str], Awaitable[bool]] | None = None,
) -> FetchedImage:
    if url[:5].lower() == "data:":
        return await asyncio.to_thread(check_data_url, url, page, max_bytes)
    kwargs = dict(headers={"Referer": page, "Accept": ACCEPT}, timeout=timeout_s * 1000, fail_on_status_code=False)
    try:
        if guard is not None or allowed is not None:
            resp = await guarded_get(context.request, url, guard, allowed, **kwargs)
        else:
            resp = await context.request.get(url, **kwargs)
    except RiskyAddress as e:
        raise FetchError(f"refused: {e}") from e
    except RobotsBlocked as e:
        raise FetchBlocked(f"blocked by robots.txt: {e}") from e
    except PlaywrightError as e:
        raise _failed(e) from e
    try:
        if resp.status == 429:
            raise RateLimited(_retry_after(resp.headers.get("retry-after")))
        if resp.status >= 400:
            raise FetchError(
                f"fetch failed: HTTP {resp.status}", temporary=resp.status in (408, 425) or resp.status >= 500
            )
        length = resp.headers.get("content-length")
        if length and length.isdigit() and int(length) > max_bytes:
            raise FetchError("image too large")
        ctype = resp.headers.get("content-type", "").lower()
        unsupported = f"unsupported image type ({ctype.split(';')[0]})"
        if "svg" in ctype:
            raise FetchError(unsupported)
        try:
            data = await resp.body()
        except PlaywrightError as e:
            raise _failed(e) from e
        # Image scripts often forget their type and send text/html: only the bytes tell them from a web page.
        if "html" in ctype and sniff_image(data, HEIF_OK, AVIF_OK) is None:
            raise FetchError(unsupported)
    finally:
        try:
            await resp.dispose()
        except PlaywrightError:  # pragma: no cover - the context is already closing
            pass
    # Hashing and reading the header of a large file takes a while: keep it off the event loop.
    return await asyncio.to_thread(check_image_bytes, url, page, data, max_bytes)
