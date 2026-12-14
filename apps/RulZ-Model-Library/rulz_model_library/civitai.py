"""Civitai lookup by SHA-256. Only the hash is sent: no token, no file name, no path."""
from __future__ import annotations

import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__

log = logging.getLogger(__name__)

URL = 'https://civitai.com/api/v1/model-versions/by-hash/%s'
TIMEOUT = 15
MIN_INTERVAL = 1.0  # seconds between two requests
CACHE_DAYS = 30
MAX_BODY = 1024 * 1024  # an answer larger than this is refused
MODEL_URL = 'https://civitai.com/api/v1/models/%d'  # 0.8.0: the versions of one model
MODEL_MAX_BODY = 8 * 1024 * 1024  # a models answer carries every version, so it may be larger
MAX_REDIRECTS = 3
_NSFW_NAMES = {'none': 1, 'soft': 2, 'mature': 4, 'x': 8}  # the older API's words for nsfwLevel

_lock = threading.Lock()
_last_request = 0.0


class CivitaiError(Exception):
    """The lookup failed (network, server). Nothing is cached for it. code: the HTTP status, None when there is
    none; retry_after: seconds the server asked us to wait (429 and 503, from a numeric Retry-After), else None."""

    def __init__(self, message: str, code: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


def _retry_after(e: urllib.error.HTTPError) -> float | None:
    try:
        raw = e.headers.get('Retry-After') if e.headers is not None else None
        value = float(str(raw).strip()) if raw is not None else None
    except (ValueError, TypeError, AttributeError):
        return None
    return value if value is not None and value >= 0 else None


def _wait_turn() -> None:
    global _last_request
    with _lock:
        wait = _last_request + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def fresh(entry: dict | None, now: float | None = None) -> bool:
    """A cached answer is reused for 30 days."""
    if not entry:
        return False
    checked = entry.get('checked_at')
    return isinstance(checked, (int, float)) and (now or time.time()) - checked < CACHE_DAYS * 86400


def _civitai_host(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or '').lower()
        return parts.scheme == 'https' and (host == 'civitai.com' or host.endswith('.civitai.com'))
    except ValueError:
        return False


class _SameSiteRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to https on civitai.com or a subdomain (the answer is not read from anywhere else)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _civitai_host(urllib.parse.urljoin(req.full_url, newurl)):
            raise urllib.error.URLError('Civitai redirected to another site')
        return super().redirect_request(req, fp, code, msg, headers, newurl)

    max_redirections = MAX_REDIRECTS


def _preview(images) -> tuple[str, int | float | bool | None]:
    """(url, nsfw) of the first entry of the answer's images list that is a picture (type 'image' or no type) with a
    URL; nsfw is its nsfwLevel (else nsfw) as given, None when there is none. ('', None) when there is no picture."""
    if not isinstance(images, list):
        return '', None
    for img in images:
        if not isinstance(img, dict):
            continue
        kind = img.get('type')
        url = img.get('url')
        if (kind is not None and kind != 'image') or not isinstance(url, str) or not url:
            continue
        for key in ('nsfwLevel', 'nsfw'):
            value = img.get(key)
            if isinstance(value, (bool, int, float)):
                return url, value
            if isinstance(value, str) and value.strip().lower() in _NSFW_NAMES:
                return url, _NSFW_NAMES[value.strip().lower()]
        return url, None
    return '', None


def parse(data: dict, now: float | None = None) -> dict:
    model = data.get('model') if isinstance(data.get('model'), dict) else {}
    model_id, version_id = data.get('modelId'), data.get('id')
    ids = {k: v for k, v in (('model_id', model_id), ('version_id', version_id))
           if isinstance(v, int) and not isinstance(v, bool) and v > 0}
    url = ''
    if model_id:
        url = 'https://civitai.com/models/%s' % model_id
        if version_id:
            url += '?modelVersionId=%s' % version_id
    words = data.get('trainedWords')
    preview_url, preview_nsfw = _preview(data.get('images'))
    return {
        'model': str(model.get('name') or ''),
        'version': str(data.get('name') or ''),
        'base_model': str(data.get('baseModel') or ''),
        'url': url,
        'type': str(model.get('type') or ''),
        'trained_words': [str(w) for w in words] if isinstance(words, list) else [],
        'preview_url': preview_url,
        'preview_nsfw': preview_nsfw,
        'checked_at': now or time.time(),
        **ids,
    }


def _read_capped(resp, limit: int = MAX_BODY) -> bytes:
    """The answer, at most `limit` bytes: CivitaiError when there is more."""
    try:
        body = resp.read(limit + 1)
    except TypeError:  # a reader that cannot be given a size
        body = resp.read()
    if len(body) > limit:
        raise CivitaiError('Civitai sent an answer that is too large')
    return body


_STOCK_URLOPEN = urllib.request.urlopen


def _open(req):
    """Open the request; redirects are followed only within civitai.com. (When urllib's urlopen has been replaced, as
    tests do, that replacement is used as it is.)"""
    if urllib.request.urlopen is not _STOCK_URLOPEN:
        return urllib.request.urlopen(req, timeout=TIMEOUT)
    return urllib.request.build_opener(_SameSiteRedirect).open(req, timeout=TIMEOUT)


def fetch(sha256: str) -> dict:
    """One request. Returns the parsed answer or {'not_found': True, 'checked_at': ...}; raises CivitaiError."""
    _wait_turn()
    req = urllib.request.Request(URL % sha256.lower(),
                                 headers={'User-Agent': 'RulZ-Model-Library/%s' % __version__,
                                          'Accept': 'application/json'})
    try:
        with _open(req) as resp:
            body = _read_capped(resp)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {'not_found': True, 'checked_at': time.time()}
        raise CivitaiError('Civitai answered %s' % e.code, code=e.code,
                           retry_after=_retry_after(e) if e.code in (429, 503) else None)
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:
        raise CivitaiError('could not reach Civitai: %s' % getattr(e, 'reason', e))
    try:
        data = json.loads(body.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise CivitaiError('Civitai sent something that is not JSON')
    if not isinstance(data, dict):
        raise CivitaiError('Civitai sent an unexpected answer')
    return parse(data)


def fetch_model(model_id: int) -> dict:
    """0.8.0: the models answer for one Civitai model number (every version in it). Returns the answer as parsed JSON,
    or {'not_found': True} for a 404; raises CivitaiError. Same User-Agent, spacing, redirect rule and timeout as
    fetch(); the body may be up to MODEL_MAX_BODY."""
    if not isinstance(model_id, int) or isinstance(model_id, bool) or model_id <= 0:
        raise ValueError('a Civitai model number is needed')
    _wait_turn()
    req = urllib.request.Request(MODEL_URL % model_id,
                                 headers={'User-Agent': 'RulZ-Model-Library/%s' % __version__,
                                          'Accept': 'application/json'})
    try:
        with _open(req) as resp:
            body = _read_capped(resp, MODEL_MAX_BODY)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {'not_found': True}
        raise CivitaiError('Civitai answered %s' % e.code, code=e.code,
                           retry_after=_retry_after(e) if e.code in (429, 503) else None)
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:
        raise CivitaiError('could not reach Civitai: %s' % getattr(e, 'reason', e))
    try:
        data = json.loads(body.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise CivitaiError('Civitai sent something that is not JSON')
    if not isinstance(data, dict):
        raise CivitaiError('Civitai sent an unexpected answer')
    return data


def lookup(sha256: str, index=None, force: bool = False) -> dict:
    """The Civitai answer for a hash, from the index cache when it is under 30 days old."""
    if not sha256 or len(sha256) != 64:
        raise ValueError('a SHA-256 is needed')
    sha256 = sha256.lower()
    if index is not None and not force:
        cached = index.get_civitai(sha256)
        if fresh(cached):
            return cached
    result = fetch(sha256)
    if index is not None:
        index.put_civitai(sha256, result)
    return result
