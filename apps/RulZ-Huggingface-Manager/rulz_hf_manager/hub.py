"""Friendly layer over ``huggingface_hub`` for repos (model / dataset / space) and storage buckets.

Everything in here is blocking I/O and is meant to be called from a worker thread
(``nicegui.run.io_bound``) or from a background job (see ``jobs.py``).
"""

from __future__ import annotations

import contextlib
import fnmatch
import glob
import hashlib
import io
import itertools
import json
import logging
import ntpath
import os
import posixpath
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Iterator
from urllib.parse import quote, unquote, urlparse

import httpx2
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, get_token, hf_hub_url
from huggingface_hub import constants as hf_constants
from huggingface_hub import errors as hf_errors
from huggingface_hub import set_client_factory
from huggingface_hub.utils._http import default_client_factory
from huggingface_hub.hf_api import DEFAULT_IGNORE_PATTERNS, RepoFolder
from huggingface_hub.utils import build_hf_headers, filter_repo_objects, get_session, hf_raise_for_status, \
    http_stream_backoff, paginate, parse_datetime, parse_hf_uri
from huggingface_hub.utils import tqdm as hf_tqdm

from . import __version__, config, platform_utils, repo_guard

if TYPE_CHECKING:
    from .jobs import Job

log = logging.getLogger('rulz_hf_manager')

KINDS = ('model', 'dataset', 'space', 'bucket')
KIND_LABEL = {'model': 'Model', 'dataset': 'Dataset', 'space': 'Space', 'bucket': 'Bucket'}
KIND_ICON = {'model': 'view_in_ar', 'dataset': 'dataset', 'space': 'rocket_launch', 'bucket': 'inventory_2'}
SPACE_SDKS = ['gradio', 'docker', 'static']
_URI_PREFIX = {'model': '', 'dataset': 'datasets/', 'space': 'spaces/', 'bucket': 'buckets/'}
_URL_PREFIX_TO_KIND = {'datasets': 'dataset', 'spaces': 'space', 'buckets': 'bucket', 'models': 'model'}

# Files we never upload when walking a local folder.
_SKIP_DIRS = {'.git', '__pycache__', '.ipynb_checkpoints'}  # and .cache/huggingface (see local_items_to_uploads)


# --------------------------------------------------------------------------------------------------
# Time limits on Hub requests
# --------------------------------------------------------------------------------------------------

# huggingface_hub's shared web client has no time limit, so a silent server made a listing wait for ever.
# Seconds. connect and pool: nothing has been sent yet when they run out, so they are safe on every request.
HTTP_CONNECT_LIMIT = 15
HTTP_POOL_LIMIT = 60
HTTP_READ_LIMIT = 30  # waiting for an answer: only for requests that change nothing (see make_limits_hook)
HTTP_CHANGE_LIMIT = 120  # and for the changes inside only_this_repo, whose outcome is looked up afterwards


def make_limits_hook(connect: float = HTTP_CONNECT_LIMIT, read: float = HTTP_READ_LIMIT,
                     pool: float = HTTP_POOL_LIMIT) -> Callable[[httpx2.Request], None]:
    """A request hook that fills in the time limits a call left as None (many library calls pass timeout=None,
    which switches a client-wide default off). Limits a call set itself, like the downloads' 10 s, stay.

    A read limit only for GET, HEAD and the paths-info POST (a read in POST form): a commit POST is sent once without
    retry and may land although its answer is lost, and bucket batch and LFS calls are retried, so a time-out on
    those could repeat a write. No write limit at all: uploads send for as long as they need."""

    def hook(request: httpx2.Request) -> None:
        limits = dict(request.extensions.get('timeout') or {})
        reads = request.method in ('GET', 'HEAD') or (request.method == 'POST' and '/paths-info/' in request.url.path)
        wait = read if reads else HTTP_CHANGE_LIMIT if _exact.on else None
        for key, value in (('connect', connect), ('pool', pool), ('read', wait)):
            if limits.get(key) is None and value is not None:
                limits[key] = value
        request.extensions['timeout'] = limits

    return hook


class OtherRepo(Exception):
    """The Hub answered a change with a redirect: the repo has another name now, and nothing was changed."""
    clear_no = True  # see repo_guard


class _Exact(threading.local):
    on = False


_exact = _Exact()


@contextlib.contextmanager
def only_this_repo() -> Iterator[None]:
    """What this thread changes inside it reaches the repo with exactly the given name, or nothing. After a rename the
    Hub answers requests for the old name with a redirect (307, which keeps the method and the body), and the library
    follows it: "make public" sent to an old name would publish the repo that has the new one."""
    before, _exact.on = _exact.on, True
    try:
        yield
    finally:
        _exact.on = before


def _refuse_redirect(response: httpx2.Response) -> None:
    if _exact.on and response.request.method not in ('GET', 'HEAD') and response.has_redirect_location:
        raise OtherRepo('It has another name on the Hub now.')


_hub_clock: float | None = None  # what the Hub's clock showed when time.monotonic() was 0, from its last answer


def _read_clock(response: httpx2.Response) -> None:
    global _hub_clock
    if '/api/' in response.request.url.path:  # (files come from other servers)
        with contextlib.suppress(KeyError, TypeError, ValueError):
            _hub_clock = parsedate_to_datetime(response.headers['date']).timestamp() - time.monotonic()


def hub_time(at: float) -> float:
    """What the Hub's clock showed at ``at`` (of time.monotonic()), or up to a second or two less. For comparing with
    the Hub's own times: the clock of this PC can be minutes off."""
    return at + (time.time() - time.monotonic() if _hub_clock is None else _hub_clock)


def install_http_limits(connect: float = HTTP_CONNECT_LIMIT, read: float = HTTP_READ_LIMIT,
                        pool: float = HTTP_POOL_LIMIT) -> None:
    """Make huggingface_hub's shared client the library's own default one plus the limits hook (tests pass tiny
    limits, then call this again without arguments), the one for ``only_this_repo`` and the one for ``hub_time``."""
    hook = make_limits_hook(connect, read, pool)

    def factory() -> httpx2.Client:
        client = default_client_factory()  # keeps the library's own request hook
        client.event_hooks['request'] = [*client.event_hooks.get('request', []), hook]
        client.event_hooks['response'] = [*client.event_hooks.get('response', []), _read_clock,
                                          _refuse_redirect]
        return client

    set_client_factory(factory)


install_http_limits()


def each(fn: Callable[[Any], Any], items: Any, workers: int = 8) -> list:
    """``[fn(x) for x in items]`` with several Hub requests on their way at a time. The order is kept, and the first
    error in that order is raised (calls not started yet are dropped then). One item runs right here."""
    items = list(items)
    if len(items) < 2:
        return [fn(x) for x in items]
    pool = ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix='hf-each')
    try:
        return list(pool.map(fn, items))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def chunks(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


# --------------------------------------------------------------------------------------------------
# API client & identity
# --------------------------------------------------------------------------------------------------

_api_lock = threading.Lock()
_api_cache: tuple[str | None, HfApi] | None = None
_fixed_api: HfApi | None = None  # only in a transfer's own process


def use_api(fixed: HfApi) -> None:
    """In a transfer's own process: every call goes through ``fixed``, and the settings file is never read."""
    global _fixed_api
    _fixed_api = fixed


def configured_token() -> str | None:
    return config.get().token.strip() or None


def api() -> HfApi:
    """Return an HfApi bound to the token from settings (falls back to HF_TOKEN / `hf auth login`)."""
    global _api_cache
    if _fixed_api is not None:
        return _fixed_api
    token = configured_token()
    with _api_lock:
        if _api_cache is None or _api_cache[0] != token:
            _api_cache = (token, HfApi(token=token, library_name='rulz-hf-manager', library_version=__version__))
        return _api_cache[1]


def token_source() -> str:
    """Where the active token comes from: 'app', 'env', 'cli' or 'none'."""
    if configured_token():
        return 'app'
    if os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'):
        return 'env'
    try:
        return 'cli' if get_token() else 'none'
    except Exception:
        return 'none'


def external_token() -> str | None:
    """Token from HF_TOKEN or the HF CLI login, if any (used for the 'import' button)."""
    try:
        return get_token()
    except Exception:
        return None


def current_token() -> str | None:
    """The token ``api()`` works with right now, itself (may refresh a browser login, so call it in a worker thread).
    With HF_HUB_DISABLE_IMPLICIT_TOKEN=1 the library uses no token but the one it is given: the app's."""
    return configured_token() or (None if hf_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN else external_token())


@dataclass
class Identity:
    name: str
    fullname: str = ''
    avatar: str = ''
    orgs: list[str] = field(default_factory=list)
    token_name: str = ''
    token_role: str = ''  # 'read' | 'write' | 'fineGrained' ('' for OAuth logins)
    auth_type: str = ''  # 'access_token' | 'oauth' | ...
    expires: datetime | None = None  # OAuth logins (e.g. from "hf auth login" in a browser) expire

    @property
    def is_oauth(self) -> bool:
        return self.auth_type == 'oauth'

    @property
    def namespaces(self) -> list[str]:
        return [self.name, *self.orgs]


_who_cache: dict[str | None, tuple[float, Identity | None]] = {}
_who_lock = threading.Lock()
_who_asking: dict[str | None, Future] = {}  # token -> the request running now, shared by everyone who asks meanwhile


def whoami(force: bool = False) -> Identity | None:
    """Return who the token belongs to, or None when no (valid) token is available. A page's frame and the page itself
    ask at the same moment, and the Hub limits this request heavily: callers that come while one runs share its answer
    (or its error). ``force`` always asks anew."""
    token = configured_token()
    cached = _who_cache.get(token)
    if cached and not force and time.time() - cached[0] < 300:
        return cached[1]
    if token_source() == 'none':
        _who_cache[token] = (time.time(), None)
        return None
    if force:
        ident = _ask_identity()
        _who_cache[token] = (time.time(), ident)
        return ident
    mine: Future = Future()
    with _who_lock:
        asking = _who_asking.setdefault(token, mine)
    if asking is not mine:
        return asking.result()
    try:
        ident = _ask_identity()
    except BaseException as e:
        mine.set_exception(e)
        raise
    else:
        with _who_lock:
            if _who_asking.get(token) is mine:  # not after forget_identity(): this answer may be the old login's
                _who_cache[token] = (time.time(), ident)
        mine.set_result(ident)
        return ident
    finally:
        with _who_lock:
            if _who_asking.get(token) is mine:
                del _who_asking[token]


_names: dict[str, str] = {}  # token -> its user name, which stays the same
_names_lock = threading.Lock()


def account(token: str | None) -> str | None:
    """The user name ``token`` belongs to: '' without a token, None when the Hub does not say. One request per token and
    run of the app (the Hub limits it heavily). Call it off the event loop."""
    if not token:
        return ''
    with _names_lock:  # callers for the same token wait for one answer
        if token not in _names:
            try:
                _names[token] = str(api().whoami(token=token)['name'])
            except Exception as e:  # noqa: BLE001
                log.info('Account not known: %s', friendly_error(e))
                return None
        return _names[token]


def _ask_identity() -> Identity:
    a = api()
    # Named here: with HF_TOKEN or a CLI login ``a`` has none of its own, and the library would look one up unseen.
    token = a.token or current_token()
    info = a.whoami(token=token)
    if token and info.get('name'):
        _names[token] = info['name']  # known from here on, also when the Hub cannot be reached later (see account)
    auth = info.get('auth') or {}
    access = auth.get('accessToken') or {}
    expires = None
    if auth.get('expiresAt'):
        try:
            expires = datetime.fromisoformat(str(auth['expiresAt']).replace('Z', '+00:00'))
        except ValueError:
            pass
    ident = Identity(
        name=info.get('name', ''),
        fullname=info.get('fullname', '') or '',
        avatar=info.get('avatarUrl', '') or '',
        orgs=[o.get('name') for o in info.get('orgs', []) if o.get('name')],
        token_name=access.get('displayName', '') or '',
        token_role=access.get('role', '') or '',
        auth_type=auth.get('type', '') or '',
        expires=expires,
    )
    if ident.avatar.startswith('/'):
        ident.avatar = 'https://huggingface.co' + ident.avatar
    return ident


def forget_identity() -> None:
    with _who_lock:
        _who_cache.clear()
        _who_asking.clear()
    with _listing_lock:
        global _early_listing
        _early_listing = None


# A request that ran out of time (see make_limits_hook): huggingface_hub's own client is httpx2; httpx where installed.
try:
    import httpx as _httpx  # type: ignore[import-not-found]
    HTTP_TIMEOUTS: tuple[type[BaseException], ...] = (httpx2.TimeoutException, _httpx.TimeoutException)
    # The request never got an answer: refused, cut off, a proxy in the way (timeouts are among them).
    HTTP_TRANSPORT: tuple[type[BaseException], ...] = (httpx2.TransportError, _httpx.TransportError)
    _HTTP_CONNECT: tuple[type[BaseException], ...] = (httpx2.ConnectError, _httpx.ConnectError)
    _HTTP_NETWORK: tuple[type[BaseException], ...] = (httpx2.NetworkError, httpx2.RemoteProtocolError,
                                                      _httpx.NetworkError, _httpx.RemoteProtocolError)
except ImportError:
    HTTP_TIMEOUTS = (httpx2.TimeoutException,)
    HTTP_TRANSPORT = (httpx2.TransportError,)
    _HTTP_CONNECT = (httpx2.ConnectError,)
    _HTTP_NETWORK = (httpx2.NetworkError, httpx2.RemoteProtocolError)


def is_gone(e: BaseException) -> bool:
    """Whether this error means that what was asked for is not there, or is not for this token: not found, no access
    or gated. Anything else (network, a busy or failing Hub, a rejected token) can pass and must not look like a loss.
    """
    if isinstance(e, hf_errors.LocalEntryNotFoundError):  # the Hub could not be asked
        return False
    status = getattr(getattr(e, 'response', None), 'status_code', None)
    if status == 401 and (configured_token() or external_token()):
        # The library calls most 401s "repository not found". With a token the Hub answers 404 for a repo it does not
        # show, so this one is about the token (expired, revoked). Without a token it is about the repo.
        return False
    if isinstance(e, (hf_errors.RepositoryNotFoundError, hf_errors.BucketNotFoundError,
                      hf_errors.RevisionNotFoundError, hf_errors.EntryNotFoundError)):
        return True
    return isinstance(e, hf_errors.HfHubHTTPError) and status in (403, 404)


class FriendlyError(Exception):
    """Its text came out of ``friendly_error`` already, in a transfer's own process."""


def friendly_error(e: BaseException) -> str:
    """Turn huggingface_hub exceptions into short, human-readable messages."""
    if isinstance(e, FriendlyError):
        return str(e)
    if isinstance(e, hf_errors.GatedRepoError):
        return 'This repository is gated. Accept its terms on huggingface.co first.'
    if isinstance(e, hf_errors.RepositoryNotFoundError):
        return 'Repository not found, or your token cannot access it.'
    if isinstance(e, hf_errors.BucketNotFoundError):
        return 'Bucket not found, or your token cannot access it.'
    if isinstance(e, hf_errors.RevisionNotFoundError):
        return 'Branch / revision not found.'
    if isinstance(e, hf_errors.LocalEntryNotFoundError):
        # A subclass of EntryNotFoundError, but it says the Hub could not be asked (offline, or an outage), not that
        # the file is gone. Its cause holds the real problem.
        cause = e.__cause__
        if isinstance(cause, (hf_errors.HfHubHTTPError, *HTTP_TIMEOUTS)):
            return friendly_error(cause)
        return 'Could not reach the Hugging Face Hub. Check your connection and try again.'
    if isinstance(e, (hf_errors.EntryNotFoundError, hf_errors.RemoteEntryNotFoundError)):
        return 'File not found on the Hub.'
    if isinstance(e, hf_errors.LocalTokenNotFoundError):
        return 'No Hugging Face token configured. Add one in Settings.'
    if isinstance(e, hf_errors.BucketBatchError):
        return f'Some bucket operations failed: {e}'
    if isinstance(e, hf_errors.HfHubHTTPError):
        status = getattr(getattr(e, 'response', None), 'status_code', None)
        server_msg = (getattr(e, 'server_message', None) or '').strip()
        if status == 401:
            return 'Your token was rejected (401). Check it in Settings.'
        if status == 403:
            return 'Permission denied (403). Your token may be read-only or lack access to this namespace.'
        if status == 412:
            # huggingface_hub 2.5 has no dedicated class for this: a stale parentCommit comes back as
            # HfHubHTTPError with HTTP 412 (see hf_raise_for_status).
            return 'This file changed on the Hub since it was opened. Reopen it.'
        if status == 429:
            return 'Rate limited by the Hub (429). Wait a minute and try again.'
        first = (server_msg or str(e)).strip().splitlines()[0] if (server_msg or str(e)).strip() else ''
        return f'Hub error {status or ""}: {first}'.strip()
    if isinstance(e, HTTP_TIMEOUTS):  # its own text is only "timed out"
        return 'The Hugging Face Hub did not answer in time. Check your connection and try again.'
    if isinstance(e, _HTTP_CONNECT):  # offline, no DNS, a proxy or a certificate: the detail says which
        detail = str(e).strip()
        return ('Could not reach the Hugging Face Hub. Check your connection and try again.'
                + (f' ({detail[:200]})' if detail else ''))
    if isinstance(e, (ConnectionError, TimeoutError, *_HTTP_NETWORK)):  # not ConnectionErrors, and often without text
        return f'Network problem: {str(e).strip() or type(e).__name__}'
    text = str(e).strip() or type(e).__name__
    # Up to three lines: a failed transfer says "Stopped after 2/5 files." first and names the file on the next line.
    text = ' '.join([ln.strip() for ln in text.splitlines() if ln.strip()][:3])
    return text if len(text) <= 400 else text[:400] + '...'


# --------------------------------------------------------------------------------------------------
# URLs, URIs, parsing user input
# --------------------------------------------------------------------------------------------------

def endpoint() -> str:
    return api().endpoint.rstrip('/')


def web_url(kind: str, repo_id: str, path: str = '', revision: str | None = None, is_dir: bool = False) -> str:
    base = f'{endpoint()}/{_URI_PREFIX[kind]}{repo_id}'
    if kind == 'bucket' or not path:
        if kind != 'bucket' and revision and revision != 'main':
            return f'{base}/tree/{quote(revision, safe="")}'
        return base
    rev = quote(revision or 'main', safe='')
    return f'{base}/{"tree" if is_dir else "blob"}/{rev}/{quote(path)}'


def hf_uri(kind: str, repo_id: str, path: str = '', revision: str | None = None) -> str:
    rev = f'@{quote(revision, safe="")}' if revision and kind != 'bucket' else ''
    uri = f'hf://{_URI_PREFIX[kind]}{repo_id}{rev}'
    return f'{uri}/{path}' if path else uri


_ID_RE = re.compile(r'^[\w.\-]+/[\w.\-]+$')
_HF_HOSTS = {'huggingface.co', 'www.huggingface.co', 'hf.co'}


# The special refs the Hub writes with plain slashes, also in its own web links (.../tree/refs/pr/3/folder).
_SLASH_REF_RE = re.compile(r'(refs/(?:convert/[\w.\-]+|pr/\d+))(?:/|$)')
_BUCKET_ROUTES = {'tree', 'blob', 'resolve'}
FILE_ROUTES = {'blob', 'resolve', 'raw', 'blame'}  # links to one file ("tree" is a folder in a repo)


def _split_revision(segments: list[str]) -> tuple[str, str]:
    """(revision, path) from the parts of a link behind tree / blob / resolve or an "@"."""
    joined = '/'.join(segments)
    if m := _SLASH_REF_RE.match(joined):
        return m.group(1), joined[m.end():]
    return unquote(segments[0]), '/'.join(segments[1:])


def _parse(text: str) -> tuple[str | None, str, str, str | None]:
    """(kind or None, repo_id, path, revision or None) from a URL / hf:// path / id typed by the user."""
    return _parse_link(text)[:4]


def link_route(text: str) -> str:
    """The kind of page a link names right after the repo id ("tree", "blob", "resolve", "raw", "blame"), '' for none.
    Never a folder or an owner that happens to be called "tree" or "blob"."""
    return _parse_link(text)[4]


def _parse_link(text: str) -> tuple[str | None, str, str, str | None, str]:
    text = text.strip().strip('"').strip("'")
    route = ''
    if not text:
        raise ValueError('Nothing to open.')
    if text.startswith('hf://'):
        # huggingface_hub's own parser knows the special refs written out with slashes
        # (hf://datasets/u/d@refs/convert/parquet/default/...), which no simple split can tell from the path.
        try:
            uri = parse_hf_uri(text)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f'"{text}" is not a valid hf:// path.') from e
        kind, repo_id, path, rev = uri.type, uri.id, (uri.path_in_repo or '').strip('/'), uri.revision
        if kind not in KINDS:
            raise ValueError(f'This app cannot open {kind} repos.')
    else:
        if '://' not in text and text.split('/', 1)[0].lower() in _HF_HOSTS:
            text = 'https://' + text  # "huggingface.co/user/model" typed without https
        is_url = '://' in text
        parts = [p for p in (urlparse(text).path if is_url else text).split('/') if p]
        kind = _URL_PREFIX_TO_KIND[parts.pop(0)] if parts and parts[0] in _URL_PREFIX_TO_KIND else None
        if len(parts) < 2:
            raise ValueError('Expected something like "username/name" or a huggingface.co link.')
        name, _, at_rev = parts[1].partition('@')
        repo_id = f'{parts[0]}/{name}'
        # A browser's link is percent-encoded ("my%20file"); a typed path is taken as it is.
        rest, path, rev = [unquote(p) if is_url else p for p in parts[2:]], '', None
        # Only right after the repo id: an owner or repo that happens to be called "tree" names no branch.
        if kind == 'bucket':
            if rest and rest[0] in _BUCKET_ROUTES:  # a bucket has no branches: /tree/<path>, files too
                route, rest = rest[0], rest[1:]
            path = '/'.join(rest)
        elif len(rest) >= 2 and rest[0] in {'tree', *FILE_ROUTES}:
            route = rest[0]
            rev, path = _split_revision(rest[1:])
        elif at_rev:  # user/name@branch, as in hf:// paths
            rev, path = _split_revision([at_rev, *rest])
        if kind is None and is_url:
            kind = 'model'  # huggingface.co/<user>/<name> is a model
    if not _ID_RE.match(repo_id):
        raise ValueError(f'"{repo_id}" does not look like a valid repo id.')
    if kind == 'bucket' or rev in (None, '', 'main'):
        rev = None  # buckets have no revisions; main is the default anyway
    return kind, repo_id, path, rev, route


def parse_location(text: str) -> tuple[str | None, str, str]:
    """Parse a URL / hf:// URI / id typed by the user into (kind or None, repo_id, path)."""
    return _parse(text)[:3]


def parse_revision(text: str, kind: str | None = None) -> str | None:
    """The branch / revision a link or hf:// path names (``.../tree/dev/...``, ``hf://user/name@dev``); None for
    main or when it names none. Buckets have no revisions."""
    try:
        rev = _parse(text)[3]
    except ValueError:
        return None
    return None if kind == 'bucket' else rev


def bucket_path_is_folder(bucket_id: str, path: str) -> bool | None:
    """Ask the Hub once whether a bucket path is a file: False for a file, True otherwise (a folder; a path that is not
    there lists no files), None when the Hub could not be asked. A name says nothing: "v1.5" can be a folder and
    "README" a file."""
    try:
        infos = list(api().get_bucket_paths_info(bucket_id, [path]))
    except Exception:  # noqa: BLE001
        return None
    for x in infos:
        if str(getattr(x, 'path', '')).rstrip('/') == path:
            return getattr(x, 'type', 'file') != 'file'
    return True


def detect_kind(repo_id: str) -> str:
    """Find out whether an id is a model, dataset, space or bucket (first match wins)."""
    a = api()
    if a.repo_exists(repo_id, repo_type='model'):
        return 'model'

    def bucket_exists() -> bool:
        try:
            a.bucket_info(repo_id)
            return True
        except hf_errors.HfHubHTTPError:
            return False
    # Not a model: the other three are asked together (one wait instead of up to three), and read in this order.
    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix='hf-kind')
    try:
        asked = [('dataset', pool.submit(a.repo_exists, repo_id, repo_type='dataset')),
                 ('space', pool.submit(a.repo_exists, repo_id, repo_type='space')),
                 ('bucket', pool.submit(bucket_exists))]
        for kind, answer in asked:
            if answer.result():
                return kind
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    raise ValueError(f'Could not find a model, dataset, space or bucket named "{repo_id}".')


# --------------------------------------------------------------------------------------------------
# Namespace-level listing & management
# --------------------------------------------------------------------------------------------------

@dataclass(slots=True)
class RepoRow:
    kind: str
    id: str
    visibility: str = 'public'  # public | private | protected
    updated: datetime | None = None
    size: int | None = None
    downloads: int | None = None
    likes: int | None = None
    files: int | None = None


class Listing(list):
    """The rows of a namespace, and when the Hub was asked for them (by its own clock)."""
    read_at: float | None = None


_listing_lock = threading.Lock()
_listing_changes = 0  # counts the repos this app created, deleted, renamed...: a listing from before one is out of date
_early_listing: tuple[str | None, int, float, Future] | None = None  # (token, changes, when, the listing)
_seen_rows: dict[tuple, list[RepoRow]] = {}  # the listings My Hub showed last (see listing_key)


def _listings_changed() -> None:
    """This app changed a repo: no listing from before is shown again."""
    global _listing_changes, _early_listing
    with _listing_lock:
        _listing_changes += 1
        _early_listing = None
        _seen_rows.clear()


def listing_key(namespace: str) -> tuple:
    """What a remembered listing belongs to: the login, the namespace, and the repos as they were. Taken before the Hub
    is asked, so an answer from before a change or another login is never shown after it."""
    return configured_token() or external_token(), _listing_changes, namespace


def seen_rows(key: tuple) -> list[RepoRow] | None:
    return _seen_rows.get(key)


def remember_rows(key: tuple, rows: list[RepoRow]) -> None:
    with _listing_lock:
        if key[1] != _listing_changes:
            return
        _seen_rows.pop(key, None)
        _seen_rows[key] = rows
        while len(_seen_rows) > 8:
            del _seen_rows[next(iter(_seen_rows))]


def prefetch() -> None:
    """At the start, while the browser still opens: ask who the token belongs to and for the user's own repos, the two
    things the first page waits for. The page uses these answers (or asks again when they failed). Never blocks."""
    global _early_listing
    if token_source() == 'none':
        return
    mine: Future = Future()
    with _listing_lock:
        _early_listing = (configured_token(), _listing_changes, time.monotonic(), mine)

    def listing() -> None:
        try:
            mine.set_result(list(api().list_user_repos(namespace=None)))
        except BaseException as e:  # noqa: BLE001  (raised where the listing is used)
            mine.set_exception(e)

    def who() -> None:
        with contextlib.suppress(Exception):  # the page asks again and reports it
            whoami()
    for fn in (listing, who):
        threading.Thread(target=fn, name='hf-prefetch', daemon=True).start()


def _take_early_listing() -> tuple[Future, float] | None:
    """The listing asked for at the start and when that was, once, while it is fresh, for the same token and before any
    change."""
    global _early_listing
    with _listing_lock:
        early, _early_listing = _early_listing, None
        if early is None or early[:2] != (configured_token(), _listing_changes) or time.monotonic() - early[2] > 30:
            return None
    asked, future = early[2:]
    return None if future.done() and future.exception() is not None else (future, asked)


def _bucket_updated(bucket: Any) -> datetime | None:
    """When a bucket last changed. The library keeps the Hub's "updatedAt" only as the raw text; unknown stays unknown
    (the creation date would look like a change date)."""
    try:
        return parse_datetime(getattr(bucket, 'updatedAt', None))
    except (AttributeError, TypeError, ValueError):
        return None


def list_namespace(namespace: str, kinds: tuple[str, ...] = KINDS) -> list[RepoRow]:
    """List repos and buckets in a user/org namespace."""
    a, asked = api(), time.monotonic()

    def listing(rows: list[RepoRow], asked: float = asked) -> Listing:
        out = Listing(rows)
        out.read_at = hub_time(asked)
        return out
    ident = None
    try:
        ident = whoami()
    except Exception:
        pass
    # Fast path: the "settings/repositories" endpoint returns everything incl. storage for your own namespaces.
    if ident and (namespace == ident.name or namespace in ident.orgs):
        early = _take_early_listing() if namespace == ident.name else None
        try:
            found = early[0].result() if early else a.list_user_repos(
                namespace=None if namespace == ident.name else namespace)
            return listing([
                RepoRow(kind=r.type, id=r.id, visibility=r.visibility, updated=r.updated_at, size=r.storage)
                for r in found
                if r.type in kinds
            ], early[1] if early else asked)
        except hf_errors.HfHubHTTPError:
            pass  # e.g. org member without admin rights -> fall back to the public listing APIs

    # Note: the list endpoints do not accept the "usedStorage" expand field (only single-repo info does).
    def models() -> list[RepoRow]:
        return [RepoRow('model', m.id, 'private' if m.private else 'public', m.last_modified, None,
                        m.downloads, m.likes)
                for m in a.list_models(author=namespace, limit=2000,
                                       expand=['private', 'lastModified', 'downloads', 'likes'])]

    def datasets() -> list[RepoRow]:
        return [RepoRow('dataset', d.id, 'private' if d.private else 'public', d.last_modified, None,
                        d.downloads, d.likes)
                for d in a.list_datasets(author=namespace, limit=2000,
                                         expand=['private', 'lastModified', 'downloads', 'likes'])]

    def spaces() -> list[RepoRow]:
        return [RepoRow('space', s.id, 'private' if s.private else 'public', s.last_modified, None, None, s.likes)
                for s in a.list_spaces(author=namespace, limit=2000, expand=['private', 'lastModified', 'likes'])]

    def buckets() -> list[RepoRow]:
        return [RepoRow('bucket', b.id, 'private' if b.private else 'public', _bucket_updated(b), b.size,
                        files=b.total_files)
                for b in a.list_buckets(namespace=namespace)]

    rows: list[RepoRow] = []
    errors: list[Exception] = []
    listers = {'model': models, 'dataset': datasets, 'space': spaces, 'bucket': buckets}
    # All at once: the wait is the slowest listing, not the sum of the four. Collected in the order of ``kinds``.
    with ThreadPoolExecutor(max_workers=len(listers), thread_name_prefix='hf-list') as pool:
        for answer in [pool.submit(listers[kind]) for kind in kinds]:
            try:
                rows.extend(answer.result())
            except Exception as e:  # noqa: BLE001  (one failing type must not hide the others)
                errors.append(e)
    if errors and not rows:
        raise errors[0]
    return listing(rows)


def repo_summary(kind: str, repo_id: str) -> dict[str, Any]:
    a = api()
    if kind == 'bucket':
        b = a.bucket_info(repo_id)
        return {'private': b.private, 'size': b.size, 'files': b.total_files, 'created': b.created_at}
    getter = {'model': a.model_info, 'dataset': a.dataset_info, 'space': a.space_info}[kind]
    expand = ['private', 'lastModified', 'createdAt', 'usedStorage', 'likes', 'sha']
    if kind != 'space':  # the Hub answers 400 to "gated" or "downloads" for a Space
        expand += ['downloads', 'gated']
    info = getter(repo_id, expand=expand)
    return {
        'private': bool(info.private), 'size': getattr(info, 'used_storage', None), 'likes': info.likes,
        'downloads': getattr(info, 'downloads', None), 'updated': info.last_modified,
        'created': getattr(info, 'created_at', None), 'sha': info.sha,
        'gated': getattr(info, 'gated', None),
    }


@dataclass(frozen=True)
class Seen:
    """One repo as the Hub has it now."""
    id: str  # its name now: another one than was asked for after a rename
    uid: str  # the Hub's own id: a repo that was deleted and made anew has another one
    visibility: str  # public | private | protected, '' when the Hub does not say clearly
    created: datetime | None = None
    size: int | None = None


def look_at(kind: str, repo_id: str) -> Seen:
    """Look one repo up. The listing of a namespace has neither the uid nor news of a rename."""
    a = api()
    if kind == 'bucket':
        info = a.bucket_info(repo_id)
        size = info.size
    else:
        getter = {'model': a.model_info, 'dataset': a.dataset_info, 'space': a.space_info}[kind]
        # Only Spaces can be "protected" (the code is private, the app is open), and only they are asked for it.
        info = getter(repo_id, expand=['private', 'createdAt', 'usedStorage',
                                       *(['visibility'] if kind == 'space' else [])])
        size = getattr(info, 'used_storage', None)
    private, visibility = getattr(info, 'private', None), getattr(info, 'visibility', None)
    if visibility not in ('public', 'private', 'protected'):
        # "private" is also what a protected Space may say of itself: without the word it stays open which one it is.
        visibility = 'public' if private is False else 'private' if private is True and kind != 'space' else ''
    return Seen(info.id, str(getattr(info, '_id', None) or ''), visibility, getattr(info, 'created_at', None), size)


@contextlib.contextmanager
def _changes_listings():
    try:
        yield
    finally:  # also after an error: the Hub may have made the change although its answer was lost
        _listings_changed()


def create_repo(kind: str, repo_id: str, private: bool, space_sdk: str | None = None) -> str:
    a = api()
    with _changes_listings():
        if kind == 'bucket':
            return a.create_bucket(repo_id, private=private).url
        url = a.create_repo(repo_id, repo_type=kind, private=private,
                            space_sdk=space_sdk if kind == 'space' else None)
        return str(url)


def delete_repo(kind: str, repo_id: str) -> None:
    with repo_guard.writing(kind, repo_id), _changes_listings():
        if kind == 'bucket':
            api().delete_bucket(repo_id)
        else:
            api().delete_repo(repo_id, repo_type=kind)
    with contextlib.suppress(OSError):  # a locked settings file must not make a finished delete look failed
        config.get().drop_ref(kind, repo_id)


def rename_repo(kind: str, from_id: str, to_id: str) -> None:
    with repo_guard.writing(kind, from_id), _changes_listings():
        if kind == 'bucket':
            api().move_bucket(from_id, to_id)
        else:
            api().move_repo(from_id, to_id, repo_type=kind)
    with contextlib.suppress(OSError):
        config.get().rename_ref(kind, from_id, to_id)
    from . import kits  # not at the top: kits needs vast, and vast imports this module
    with contextlib.suppress(OSError):
        kits.rename_ref(kind, from_id, to_id)


def set_private(kind: str, repo_id: str, private: bool) -> None:
    with _changes_listings():
        if kind == 'bucket':
            api().update_bucket_settings(repo_id, private=private)
        else:
            api().update_repo_settings(repo_id, private=private, repo_type=kind)


def duplicate_repo(kind: str, from_id: str, to_id: str, private: bool) -> tuple[str, bool]:
    """(url of the copy, whether the Hub is still copying the large files in the background)."""
    with _changes_listings():
        url = api().duplicate_repo(from_id, to_id, repo_type=kind, private=private)
    return str(url), bool(getattr(url, 'files_copy_pending', False))


# --------------------------------------------------------------------------------------------------
# File-system abstraction
# --------------------------------------------------------------------------------------------------

DATES_LIMIT = 3000  # items per folder whose last-commit date is fetched (about 9 s per 1000)


@dataclass(slots=True)  # a big dataset lists 100,000 of these
class Entry:
    path: str
    is_dir: bool
    size: int | None = None
    modified: datetime | None = None  # repo: last commit touching it; bucket: the file's own date (or its upload)
    uploaded: datetime | None = None  # bucket only: when this version was uploaded
    lfs: bool = False
    xet_hash: str | None = None
    raw: Any = None  # None: a "new" folder the Hub does not have yet. Never the Hub's own object (see _entry)
    sha256: str | None = None  # repo files in LFS / Xet: the content's sha256
    blob_id: str | None = None  # plain git files: the git blob id, sha1(b'blob <size>\0' + content)

    @property
    def name(self) -> str:
        return self.path.rsplit('/', 1)[-1]

    @property
    def parent(self) -> str:
        return posixpath.dirname(self.path)


def join(folder: str, name: str) -> str:
    folder = folder.strip('/')
    name = name.strip('/')
    return f'{folder}/{name}' if folder else name


def local_target(root: Path, remote_path: str) -> Path:
    """Where a remote file goes under ``root`` on this computer. Refuses paths that would land outside it
    (``../x``, ``/etc/x``, ``C:\\x``): a download must never write anywhere but the folder it was given."""
    windows = _on_windows()  # there "\" separates folders too, and "C:x" would switch drives
    parts = (remote_path.replace('\\', '/') if windows else remote_path).split('/')
    if not remote_path or any(p in {'', '.', '..'} or (windows and ':' in p) for p in parts):
        raise ValueError(f'Refusing to download "{remote_path}": that path would leave the download folder.')
    if windows and (problem := windows_name_problem(remote_path)):
        raise ValueError(f'Windows cannot store "{remote_path}": {problem}.')
    return root.joinpath(*parts)


def _has_size(path: Path, size: int | None) -> bool:
    path = Path(long_path(path))
    try:
        return size is not None and path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def _on_windows() -> bool:
    return os.name == 'nt'


def long_path(path: str | Path, limit: int = 247) -> str:
    """On Windows, for a path longer than ``limit``: the form that is allowed to be (``\\\\?\\C:\\...``). Without it a
    file's path ends at 259 characters and a folder's at 247. Any other path comes back as it is."""
    text = os.fspath(path)
    if not _on_windows() or text.startswith('\\\\?\\'):
        return text
    full = ntpath.abspath(text)
    if len(full) <= limit:
        return text
    return '\\\\?\\UNC\\' + full[2:] if full.startswith('\\\\') else '\\\\?\\' + full


def remove_folder(folder: Path) -> None:
    """Delete one of this app's own folders as far as possible, also what lies deeper in it than ``folder``'s plain name
    can reach on Windows."""
    shutil.rmtree(long_path(folder, 0), ignore_errors=True)


_WINDOWS_BAD_CHARS = set('<>:"|?*')


def refuse_same_names(paths: list[str]) -> None:
    """To Windows "Lora/x" and "lora/x" are one file, so the second would overwrite the first without a word."""
    if not _on_windows():
        return
    first: dict[str, str] = {}
    for path in paths:
        if (other := first.setdefault(path.lower(), path)) != path:
            raise ValueError(f'Nothing was downloaded: "{other}" and "{path}" differ only in upper and lower case, and '
                             'Windows would keep only one of them. Take only one of the two.')


def windows_name_problem(remote_path: str) -> str | None:
    """Why Windows cannot store a remote path under its own name, or None when it can. Parts that end in "." or a space
    are stored without it (two remote files can collide); < > : " | ? * and control characters are refused.
    Reserved device names (aux, con, nul...) are stored as they are, so they are no problem."""
    for part in remote_path.replace('\\', '/').split('/'):
        if part.endswith(('.', ' ')) and part not in ('.', '..'):
            return f'the name "{part}" ends in a dot or a space'
        bad = next((c for c in part if c in _WINDOWS_BAD_CHARS or ord(c) < 32), None)
        if bad is not None:
            return f'the name contains the character {bad!r}, which Windows does not allow'
    return None


def validate_name(name: str) -> str:
    name = name.strip().strip('/')
    if not name:
        raise ValueError('Name cannot be empty.')
    if any(part in {'', '.', '..'} for part in name.split('/')):
        raise ValueError('Name contains an invalid path segment.')
    if '\\' in name:
        raise ValueError('Use "/" to separate folders, not "\\".')
    return name


def full_path(path: str | Path) -> str:
    """``path`` as a full path with "." and ".." collapsed, meaning the folder the system really opens.
    Windows reads "link\\..\\x" by its text, so collapsing the text is exact there. Linux and WSL follow a link first
    ("/work/link/../models" with link -> /data/job is /data/models), so a path with ".." is resolved on the disk
    there; a path without ".." only loses "." and doubled slashes, which changes nothing. realpath is not strict
    ("/data/missing/../models" becomes /data/models), so callers that need an existing folder check that on the path
    as given first."""
    text = os.fspath(path)
    if platform_utils.IS_WINDOWS or '..' not in text.split('/'):
        return os.path.abspath(text)
    return os.path.realpath(text)


# Folders Windows and Linux keep on every drive and let nobody read: a whole drive can still be picked.
_SYSTEM_DIRS = {'system volume information', '$recycle.bin', 'lost+found'}


def _left_out_of_sync(rel: str, include: list[str] | None, exclude: list[str] | None) -> bool:
    """Whether a bucket sync's patterns leave out everything in the folder ``rel``, whatever is in it (matched like
    huggingface_hub does: ``*`` matches "/" too, and "logs/" means "logs/*"). False when that is not certain."""
    folder = f'{rel}/'

    def patterns(given: list[str] | None) -> list[str]:
        return [f'{p}*' if p.endswith('/') else p for p in (g.replace('\\', '/') for g in given or [])]
    if any(p.endswith('*') and fnmatch.fnmatchcase(folder, p) for p in patterns(exclude)):
        return True
    starts = [re.split(r'[*?[]', p, maxsplit=1)[0] for p in patterns(include)]
    return bool(starts) and not any(folder.startswith(s) or s.startswith(folder) for s in starts)


def _unreadable_folder(e: OSError) -> None:
    """For os.walk(onerror=...), which otherwise leaves out a folder it cannot list without a word: a Mirror push then
    deleted its files from the repo as "gone", and an upload reported success without them."""
    path = str(e.filename or '')
    if any(part.lower() in _SYSTEM_DIRS for part in Path(path).parts):
        return
    if isinstance(e, FileNotFoundError) and os.path.isdir(os.path.dirname(path)):
        return  # deleted while the walk ran (a training run dropping an old checkpoint): really gone
    try:  # a Windows junction ("Documents\\My Music") is a locked link to a folder that is elsewhere
        if getattr(os.lstat(path), 'st_reparse_tag', 0) == 0xA0000003:  # IO_REPARSE_TAG_MOUNT_POINT
            return
    except (OSError, ValueError):
        pass
    raise RuntimeError(f'Cannot read the folder "{path}" ({e.strerror or e}). Nothing was uploaded.') from e


# The unfinished files of a bucket download (see part_suffix). When the app itself is killed they stay, and are not the
# user's files: a folder is uploaded without them, and no sync deletes them (one may be written right now).
PART_FILES = f'*.rulz-{"[0-9a-f]" * 8}.part'


def local_items_to_uploads(local_paths: list[str | Path], dest_folder: str) -> list[tuple[Path, str]]:
    """Expand local files/folders into (local file, remote path) pairs under dest_folder."""
    pairs: list[tuple[Path, str]] = []
    for raw in local_paths:
        p = Path(raw)
        if p.is_file():
            pairs.append((p, join(dest_folder, p.name)))
        elif p.is_dir():
            # A drive root (C:\, /) has no name of its own to keep: its contents go straight into dest_folder.
            base = p.parent if p.name else p
            for root, dirs, files in os.walk(p, onerror=_unreadable_folder):
                # Skipped folders are pruned here, so os.walk never descends into them (a big
                # .cache/huggingface download cache used to be walked file by file, then thrown away).
                dirs[:] = [d for d in dirs if d not in _SKIP_DIRS
                           and not (d == 'huggingface' and os.path.basename(root) == '.cache')]
                rel_root = Path(root).relative_to(base).as_posix()
                for f in files:
                    if fnmatch.fnmatchcase(f, PART_FILES):
                        continue
                    pairs.append((Path(root) / f, join(dest_folder, f if rel_root == '.' else f'{rel_root}/{f}')))
    return pairs


# ---------------------------------------------------------------- RulZ AI Trainer model cards
# A card is a folder named "card" that the trainer builds next to a run's LoRAs: card.json (the manifest), README.md,
# the LoRA copy, images/, civitai.txt. The manifest's "upload" list is exactly what goes to the repo root.

CARD_FORMAT = 'rulz-model-card'
CARD_NEVER_UPLOADED = ('card.json', 'civitai.txt')


def _card_dir_of(p: Path) -> Path | None:
    """The card folder ``p`` belongs to: p itself or one of its parents is a folder named "card" with a card.json."""
    for cand in [p, *p.parents]:
        if cand.name == 'card' and (cand / 'card.json').is_file():
            return cand
    return None


def find_model_card(paths: list[str | Path]) -> Path | None:
    """The card folder when what was picked is one RulZ AI Trainer model card, else None: the card folder itself,
    a file inside it, or a .safetensors file whose folder has card/card.json naming that file as source_lora.
    A pick that mixes a card with anything else is not a card pick (the normal upload applies)."""
    found: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        card: Path | None = None
        if p.is_dir() or p.is_file():
            card = _card_dir_of(p)
        if card is None and p.is_file() and p.suffix.lower() == '.safetensors':
            cand = p.parent / 'card'
            try:
                data = json.loads((cand / 'card.json').read_text(encoding='utf-8'))
                if isinstance(data, dict) and data.get('source_lora') == p.name:
                    card = cand
            except (OSError, ValueError):
                card = None
        if card is None:
            return None
        found.add(card.resolve())
    return next(iter(found)) if len(found) == 1 else None


def read_card_manifest(card_dir: str | Path) -> dict[str, Any]:
    """The validated card.json of ``card_dir``. Raises ValueError (plain message) when the card must not be uploaded."""
    card = Path(card_dir)
    try:
        data = json.loads((card / 'card.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise ValueError(f'card.json is missing or unreadable ({e}).') from e
    if not isinstance(data, dict) or data.get('format') != CARD_FORMAT:
        raise ValueError(f'card.json is not a RulZ model card (format must be "{CARD_FORMAT}").')
    if data.get('version') != 1 or isinstance(data.get('version'), bool):
        raise ValueError(f'This model card has version {data.get("version")!r}; this app only reads version 1.')
    listed = data.get('upload')
    if not isinstance(listed, list) or not listed or not all(isinstance(x, str) and x for x in listed):
        raise ValueError('card.json has no list of files to upload.')
    root = card.resolve()
    for rel in listed:
        if '\\' in rel:
            raise ValueError(f'"{rel}" in card.json contains a backslash.')
        parts = rel.split('/')
        if rel.startswith('/') or ':' in parts[0] or PureWindowsPath(rel).is_absolute():
            raise ValueError(f'"{rel}" in card.json is an absolute path.')
        if any(part in {'', '.', '..'} for part in parts):
            raise ValueError(f'"{rel}" in card.json is not a plain path inside the card folder.')
        if not _CARD_ALLOWED.fullmatch(rel):
            raise ValueError(f'"{rel}" in card.json is not a file a model card may contain (only README.md, one '
                             '.safetensors file and images/sample_NN.png).')
        target = card.joinpath(*parts)
        if not target.is_file():
            raise ValueError(f'"{rel}" is listed in card.json but is not in the card folder.')
        try:
            target.resolve().relative_to(root)
        except ValueError as e:
            raise ValueError(f'"{rel}" in card.json points outside the card folder.') from e
    if sum(1 for rel in listed if rel.lower().endswith('.safetensors')) != 1:
        raise ValueError('card.json must list exactly one .safetensors file.')
    return data


_CARD_ALLOWED = re.compile(r'README\.md|[^/]+\.safetensors|images/sample_\d{2,}\.png')
_CARD_TEXT_CHECKS = (
    ('a file path on this computer (drive letter or network path)',
     re.compile(r'(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\s\\]')),
    ('a folder path on a computer (/home/, /workspace/, /data/ ...)',
     re.compile(r'(?<![\w.:-])/(?:home|Users|mnt|root|workspace|data|tmp|opt|content|srv|var|media|Volumes)/', re.I)),
    ('an e-mail address', re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')),
    ('a Hugging Face token (hf_...)', re.compile(r'(?<![A-Za-z0-9])hf_[A-Za-z0-9]{8,}')),
)
_PNG_METADATA_CHUNKS = {b'tEXt', b'iTXt', b'zTXt', b'eXIf'}
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _is_png(path: Path) -> bool:
    try:
        with open(path, 'rb') as f:
            return f.read(8) == _PNG_SIGNATURE
    except OSError:
        return False


def png_metadata_chunks(path: Path) -> list[str]:
    """Names of the text / EXIF chunks a PNG file carries (empty for a clean PNG or a file that is not a PNG)."""
    found: list[str] = []
    try:
        with open(path, 'rb') as f:
            if f.read(8) != _PNG_SIGNATURE:
                return found
            while True:
                head = f.read(8)
                if len(head) < 8:
                    break
                length, kind = int.from_bytes(head[:4], 'big'), head[4:]
                if kind in _PNG_METADATA_CHUNKS:
                    found.append(kind.decode('ascii'))
                f.seek(length + 4, 1)  # data + CRC
    except OSError:
        pass
    return found


def card_warnings(card_dir: str | Path, manifest: dict[str, Any]) -> list[str]:
    """Plain-language warnings about private details left in a card's README.md or sample images."""
    card = Path(card_dir)
    warnings: list[str] = []
    readme = card / 'README.md'
    if 'README.md' in manifest.get('upload', []) and readme.is_file():
        text = readme.read_text(encoding='utf-8', errors='replace')
        for label, pattern in _CARD_TEXT_CHECKS:
            if pattern.search(text):
                warnings.append(f'README.md contains {label}.')
    for rel in manifest.get('upload', []):
        if rel.startswith('images/') and (card / rel).is_file():
            if not _is_png(card / rel):
                warnings.append(f'{rel} is not a real PNG file, so its hidden metadata could not be checked.')
                continue
            chunks = png_metadata_chunks(card / rel)
            if chunks:
                warnings.append(f'{rel} carries hidden metadata ({", ".join(sorted(set(chunks)))}).')
    return warnings


def card_upload_pairs(card_dir: str | Path, manifest: dict[str, Any]) -> list[tuple[Path, str]]:
    """(local file, repo path) for a validated card: each listed file from the card folder to the same path at the
    repo root, whatever folder is open. card.json and civitai.txt are never included."""
    card = Path(card_dir)
    pairs: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for rel in manifest['upload']:
        if rel in CARD_NEVER_UPLOADED or rel in seen:
            continue
        seen.add(rel)
        pairs.append((card.joinpath(*rel.split('/')), rel))
    return pairs


# The card's helper files (card.json, civitai.txt) never leave this computer, on any route: a card.json holds the
# original LoRA file name, which can be a person's or a job's name. One rule for every route:
# - a card.json is a helper file when its folder is named "card" or its content says "format": "rulz-model-card"
#   (only a file of up to CARD_SCAN_LIMIT bytes is read; a bigger one counts by its folder name only);
# - a civitai.txt is a helper file when a helper card.json sits in the same folder.
# File names and the "card" folder name are compared case-insensitively.
CARD_SCAN_LIMIT = 1024 * 1024


def _says_rulz_card(path: Path) -> bool:
    try:
        with open(path, 'rb') as f:
            raw = f.read(CARD_SCAN_LIMIT + 1)
        if len(raw) > CARD_SCAN_LIMIT:
            return False
        data = json.loads(raw.decode('utf-8-sig'))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(data, dict) and data.get('format') == CARD_FORMAT


def is_card_manifest_file(path: Path) -> bool:
    """Whether ``path`` is a model card's card.json (a helper file that is never uploaded)."""
    if path.name.lower() != 'card.json' or not path.is_file():
        return False
    # The folder name from the normalised full path: "card/images/../card.json" or a bare "card.json" has no
    # usable parent name of its own.
    folder = os.path.basename(os.path.dirname(full_path(path)))
    return folder.lower() == 'card' or _says_rulz_card(path)


def card_helper_files(files: list[Path]) -> set[Path]:
    """Of these local files, the model-card helper files. A civitai.txt counts when a helper card.json is in its
    folder on disk, picked or not. Reads files: call it off the event loop."""
    folders: dict[Path, bool] = {}

    def has_card(folder: Path) -> bool:
        if folder not in folders:
            try:
                names = [e.path for e in os.scandir(folder) if e.name.lower() == 'card.json']
            except OSError:
                names = []
            folders[folder] = any(is_card_manifest_file(Path(n)) for n in names)
        return folders[folder]

    found: set[Path] = set()
    for f in files:
        name = f.name.lower()
        if (name == 'card.json' and is_card_manifest_file(f)) or (name == 'civitai.txt' and has_card(f.parent)):
            found.add(f)
    return found


def drop_card_helpers(pairs: list[tuple[Path, str]]) -> tuple[list[tuple[Path, str]], list[str]]:
    """For an upload from this computer: the pairs without any model-card helper file, and the repo paths left out."""
    helpers = card_helper_files([Path(s) for s, _ in pairs if isinstance(s, (str, Path))])
    if not helpers:
        return pairs, []
    kept = [(s, d) for s, d in pairs if not (isinstance(s, (str, Path)) and Path(s) in helpers)]
    dropped = [d for s, d in pairs if isinstance(s, (str, Path)) and Path(s) in helpers]
    return kept, dropped


def staged_card_helpers(files: list[Path]) -> set[Path]:
    """For an upload through the browser, which gives no folder: a card.json whose content says it is a RulZ model
    card, and a civitai.txt dropped in the same batch with it. Reads files: call it off the event loop."""
    cards = {f for f in files if f.name.lower() == 'card.json' and f.is_file() and _says_rulz_card(f)}
    if not cards:
        return set()
    return cards | {f for f in files if f.name.lower() == 'civitai.txt'}


def card_helper_patterns(folder: Path, skip_ignored: bool = True,
                         onerror: Callable[[OSError], None] | None = None) -> list[str]:
    """The helper files under ``folder`` as exact, glob-escaped relative paths, for ignore / exclude patterns.
    ``skip_ignored``: do not look into the folders a folder push leaves out anyway (.git, .cache/huggingface).
    ``onerror``: for a caller that has no checked walk of its own, what to do about a folder that cannot be read."""
    folder = Path(full_path(folder))
    if not folder.is_dir():
        return []
    candidates: list[Path] = []
    for root, dirs, files in os.walk(folder, onerror=onerror):
        if skip_ignored:
            dirs[:] = [d for d in dirs if d != '.git'
                       and not (d == 'huggingface' and os.path.basename(root) == '.cache')]
        candidates += [Path(root) / f for f in files if f.lower() in CARD_NEVER_UPLOADED]
    return sorted(glob.escape(p.relative_to(folder).as_posix()) for p in card_helper_files(candidates))


def push_ignore_patterns(folder: Path) -> list[str]:
    """Everything "Push a whole folder" leaves out of ``folder``: the same rules go to the upload, the Mirror plan
    and the count in the confirmation. Built from the folder as it is now (the upload builds it again right before
    it starts). Walks the folder: call it off the event loop."""
    return [*RepoFS._PUSH_IGNORE, *card_helper_patterns(folder)]


def push_state(folder: Path) -> tuple[list[str], int, str]:
    """(files, total bytes, digest) of ``folder``, counted with the same ignore rules the push uses. Files added or
    changed after the count are not in it (the push looks for model-card helper files again before it uploads). The
    digest is of every file's name, size and time: another one means that something changed."""
    folder = Path(folder)
    files = sorted(local_relative_files(folder, push_ignore_patterns(folder)))
    total, digest = 0, hashlib.sha256()
    for rel in files:
        size, changed = file_state(folder / rel)
        total += size or 0
        digest.update(f'{rel}\0{size}\0{changed}\n'.encode('utf-8', 'surrogatepass'))
    return files, total, digest.hexdigest()


def sync_state(plan: Any) -> tuple[int, int, str]:
    """(number of files, total bytes, digest) of the local folder of a sync up, as the plan saw it: its filters left out
    what does not count."""
    local = [op for op in plan.operations if getattr(op, 'local_mtime', None) is not None]
    digest = hashlib.sha256()
    for op in local:
        digest.update(f'{op.path}\0{op.size}\0{op.local_mtime}\n'.encode('utf-8', 'surrogatepass'))
    return len(local), sum(op.size or 0 for op in local), digest.hexdigest()


def file_state(path: str | Path) -> tuple[int | None, int | None]:
    """(size, time of the last change in ns) of a local file; (None, None) when it is not there or not a file."""
    try:
        st = os.stat(long_path(path))
    except (OSError, ValueError):
        return None, None
    return (st.st_size, st.st_mtime_ns) if stat.S_ISREG(st.st_mode) else (None, None)


def local_relative_files(folder: Path, ignore_patterns: list[str]) -> set[str]:
    """The files an upload_folder of ``folder`` sends, as paths relative to it (same filter as huggingface_hub)."""
    # Walked with pruning: a git checkout's .git tree and a download cache are ignored by DEFAULT_IGNORE_PATTERNS
    # anyway, and globbing through tens of thousands of their files took seconds. Anything else is listed like
    # folder.glob('**/*') with is_file() does it: a link to a file counts, a symbolic link to a folder is not walked,
    # a Windows junction is (os.walk does not follow symbolic links either, so only the junction needs care).
    rel: list[str] = []
    for root, dirs, files in os.walk(folder, onerror=_unreadable_folder):
        dirs[:] = [d for d in dirs if d != '.git' and not (d == 'huggingface' and os.path.basename(root) == '.cache')]
        rel_root = Path(root).relative_to(folder).as_posix()
        rel += [f if rel_root == '.' else f'{rel_root}/{f}' for f in files if os.path.isfile(os.path.join(root, f))]
    return set(filter_repo_objects(rel, ignore_patterns=[*ignore_patterns, *DEFAULT_IGNORE_PATTERNS]))


def job_tqdm(job: Job, file_size: int):
    """A tqdm class for a single file's download that reports into a Job instead of the console: the file's byte bar is
    the whole job's progress. ``file_size``: 0 when unknown."""

    class JobTqdm(hf_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._job_desc = str(kwargs.get('desc') or '')
            self._job_unit = kwargs.get('unit', 'it')
            kwargs['disable'] = True
            super().__init__(*args, **kwargs)
            self._job_n = kwargs.get('initial') or 0

        def update(self, n: float | None = 1) -> None:  # type: ignore[override]
            self._job_n += n or 0
            self._job_report()

        def _job_report(self) -> None:
            # hf_hub_download: an http bar named after the file, or xet's pair "<file>: reconstructing file"
            # (file bytes written) and "<file>: downloading bytes" (network bytes: compressed and deduplicated,
            # so fewer than the file's). Only file bytes count, or a finished download read "376.0 KB of
            # 527.6 KB".
            if self._job_unit != 'B' or self._job_desc.endswith(': downloading bytes'):
                return
            done = min(self._job_n, file_size) if file_size else self._job_n
            job.written_bytes = int(done)
            job.set(progress=min(1.0, done / file_size) if file_size else None,
                    detail=f'{human_size(done)} of {human_size(file_size)}')

    return JobTqdm


def plural(n: int, one: str, many: str = '') -> str:
    """'1 file', '2 files', '1,200 matches' (``many``: when adding "s" is not the plural)."""
    return f'{n:,} {one if n == 1 else many or one + "s"}'


def human_size(n: float | None) -> str:
    if n is None:
        return ''
    n = float(n)
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if abs(n) < 1024 or unit == 'TB':
            return f'{int(n)} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} PB'


# --------------------------------------------------------------------------------------------------
# Small git files: one request each, several at a time
# --------------------------------------------------------------------------------------------------

SMALL_FILE = 10 * 1024 * 1024  # git files are small (the Hub wants bigger ones in LFS / Xet); above this, the library


def _is_small_git_file(e: Any) -> bool:
    """A plain git file (its content is in git itself, not in LFS / Xet) whose content can be checked by its blob id."""
    return bool(e.blob_id) and not e.is_dir and not e.lfs and not e.xet_hash and e.size is not None \
        and e.size <= SMALL_FILE


def _file_request(a: HfApi, kind: str, repo_id: str, path: str, revision: str | None) -> dict:
    """One GET for a repo file (hf_hub_download sends a HEAD first)."""
    return {'url': hf_hub_url(repo_id, path, repo_type=kind, revision=revision or 'main', endpoint=a.endpoint),
            'headers': build_hf_headers(token=a.token, library_name=a.library_name,
                                        library_version=a.library_version)}


def _git_file_content(a: HfApi, kind: str, repo_id: str, e: Any, revision: str | None, retries: int = 0,
                      stop: threading.Event | None = None) -> bytes | None:
    """A small git file's content in memory, or None (see ``_read_git_file``)."""
    out = io.BytesIO()
    return out.getvalue() if _read_git_file(a, kind, repo_id, e, revision, out, retries, stop) else None


def _read_git_file(a: HfApi, kind: str, repo_id: str, e: Any, revision: str | None, out: BinaryIO, retries: int = 0,
                   stop: threading.Event | None = None) -> bool:
    """Write a small git file's content to ``out`` as it arrives. False when it is not (or no longer) exactly the file
    ``e`` describes, or could not be read (``out`` then holds nothing of use): the caller then leaves the file to
    huggingface_hub, whose errors stay as they are. ``retries`` is for a busy Hub (its rate limit is waited out, as
    huggingface_hub does for downloads) and for a lost connection. ``stop`` is set when the Hub still refuses after
    that, and skips the rest: no more requests it would refuse too."""
    request = _file_request(a, kind, repo_id, e.path, revision)
    for left in range(retries, -1, -1):
        if stop is not None and stop.is_set():
            return False
        out.seek(0)
        out.truncate()
        size, sha1 = 0, hashlib.sha1(b'blob %d\0' % e.size)
        try:
            # Not for a lost connection: the helper would close the connections of every other thread and job.
            with http_stream_backoff('GET', max_retries=retries, retry_on_exceptions=(), **request) as r:
                hf_raise_for_status(r)
                for part in r.iter_bytes():
                    size += len(part)
                    if size > e.size:  # replaced since it was listed, maybe by a model of many GB
                        return False
                    sha1.update(part)
                    out.write(part)
        except httpx2.TransportError:
            if left:
                time.sleep(0.5)
            continue
        except Exception as err:  # noqa: BLE001
            if stop is not None and getattr(getattr(err, 'response', None), 'status_code', None) in (401, 403, 429):
                stop.set()
            return False
        return size == e.size and sha1.hexdigest() == e.blob_id
    return False


def copy_operations(a: HfApi, src: RemoteFS, plan: list[tuple[Any, str]], dest: RemoteFS,
                    cross_repo: bool = False) -> list:
    """The commit operations that copy ``plan`` (file, new path) from ``src`` to ``dest``. A commit copies LFS / Xet
    files by their hash, but needs the content of every plain git file, and huggingface_hub fetches those one after
    the other: 500 captions took 25 s or more. Here they are fetched 8 at a time and go in as additions, the same line
    in the commit. A file whose content is not the listed one stays a copy operation, done by huggingface_hub."""
    extra = {'src_repo_id': src.repo_id, 'src_repo_type': src.kind} if cross_repo else {}
    ops: list = [CommitOperationCopy(src_path_in_repo=f.path, path_in_repo=d, src_revision=src.revision, **extra)
                 for f, d in plan]
    # README.md stays with the library: as an addition its metadata would be checked, as a copy it is not.
    small = [i for i, (f, d) in enumerate(plan) if d != 'README.md' and _is_small_git_file(f)]
    probe = CommitOperationAdd('x', b'')
    if len(small) < 2 or not all(hasattr(probe, n) for n in ('_upload_mode', '_should_ignore', '_remote_oid')):
        return ops
    try:
        there: dict[str, str] = {}  # what is at the new paths now: a file that is the same already is left out
        for found in each(lambda c: list(a.get_paths_info(dest.repo_id, c, repo_type=dest.kind, revision=dest.revision)),
                          chunks([plan[i][1] for i in small], 500), workers=4):
            there.update({x.path: x.blob_id for x in found if not isinstance(x, RepoFolder)})
    except Exception:  # noqa: BLE001  (the library asks again and reports it)
        return ops

    stop = threading.Event()
    for i, data in zip(small, each(lambda i: _git_file_content(a, src.kind, src.repo_id, plan[i][0], src.revision,
                                                               retries=5, stop=stop), small)):
        if data is None:
            continue
        op = CommitOperationAdd(path_in_repo=plan[i][1], path_or_fileobj=data)
        # Set here, so the library does not ask the Hub how to upload it: a copied file is never dropped by the repo's
        # .gitignore, and it stays the plain git file it was.
        op._upload_mode, op._should_ignore, op._remote_oid = 'regular', False, there.get(plan[i][1])
        ops[i] = op
    return ops


@dataclass
class Deleted:
    """What ``delete_as_listed`` did."""
    files: list[Entry]  # deleted
    changed: list[Entry]  # other content than when they were listed: left
    gone: list[Entry]  # not there any more

    @classmethod
    def sort(cls, entries: list[Entry], now: dict[str, Any], listed: Callable[[Entry], Any]) -> Deleted:
        """``now``: what each path that is there holds. ``listed``: what the entry held then, None when not known."""
        gone = [e for e in entries if e.path not in now]
        changed = [e for e in entries if e.path in now and listed(e) is not None and now[e.path] != listed(e)]
        left = {e.path for e in (*gone, *changed)}
        return cls([e for e in entries if e.path not in left], changed, gone)


class RemoteFS:
    """Common interface for browsing and editing files in a repo or a bucket."""

    kind: str

    def __init__(self, kind: str, repo_id: str, revision: str | None = None) -> None:
        self.kind = kind
        self.repo_id = repo_id
        self.revision = revision if kind != 'bucket' else None

    @property
    def api(self) -> HfApi:
        return api()

    @property
    def is_bucket(self) -> bool:
        return self.kind == 'bucket'

    def uri(self, path: str = '') -> str:
        return hf_uri(self.kind, self.repo_id, path, self.revision)

    # ---- listing -----------------------------------------------------------------------------
    def list_dir(self, folder: str) -> list[Entry]:
        raise NotImplementedError

    def iter_files(self, folder: str = '') -> Iterator[Entry]:
        """Every file below ``folder``, page by page as the Hub sends them: whoever stops asking stops the requests."""
        raise NotImplementedError

    def list_files(self, folder: str = '') -> list[Entry]:
        return list(self.iter_files(folder))

    def list_folders(self, folder: str) -> list[str]:
        return sorted(e.path for e in self.list_dir(folder) if e.is_dir)

    def existing(self, paths: list[str]) -> set[str]:
        raise NotImplementedError

    def expand(self, entries: list[Entry]) -> list[Entry]:
        listed = self._list_folders(entries)
        files: list[Entry] = []
        for i, e in enumerate(entries):
            files.extend(listed[i] if e.is_dir else [e])
        return files

    def _infos(self, paths: list[str]) -> list:
        """What the Hub says now about ``paths``; one that is not there is left out."""
        raise NotImplementedError

    def chosen_now(self, paths: list[str]) -> tuple[list[Entry], list[Entry], list[str]]:
        """What paths kept by a Retry (a folder ends in "/") are on the Hub now: the entries that are still there, all
        files of these, and the paths that are gone. A folder without files is gone: neither a repo nor a bucket has
        such a thing."""
        def listing(folder: str) -> list[Entry]:
            try:
                return self.list_files(folder[:-1])
            except hf_errors.LocalEntryNotFoundError:  # (a subclass, but it means that the Hub cannot be reached)
                raise
            except hf_errors.EntryNotFoundError:  # a repo says it like this, a bucket has an empty list
                return []
        single = [p for p in paths if not p.endswith('/')]
        folders = [p for p in paths if p.endswith('/')]
        now = {e.path: [e] for e in (self._entry(i) for i in self._infos(single)) if not e.is_dir} if single else {}
        now.update(zip(folders, each(listing, folders)))
        there = [p for p in paths if now.get(p)]
        entries = [Entry(p[:-1], True, raw=True) if p.endswith('/') else now[p][0] for p in there]
        files = {f.path: f for p in there for f in now[p]}
        return entries, list(files.values()), [p for p in paths if not now.get(p)]

    def copy_targets(self, entries: list[Entry], files: list[Entry], dest_kind: str, dest_folder: str) -> list[str]:
        """Where ``copy_to`` puts ``files``, the ones ``entries`` stand for."""
        git = {'.gitattributes'} if dest_kind == 'bucket' and not self.is_bucket else set()
        return [join(dest_folder, rel) for f, rel in zip(files, _rel_to_selection(files, entries)) if f.name not in git]

    def _list_folders(self, entries: list[Entry]) -> dict[int, list[Entry]]:
        """The files in each folder of ``entries``, by its position: several folders are listed at a time."""
        dirs = [i for i, e in enumerate(entries) if e.is_dir]
        return dict(zip(dirs, each(lambda i: self.list_files(entries[i].path), dirs)))

    def plan_moves(self, pairs: list[tuple[Entry, str]]) -> list[tuple[Entry, str]]:
        """Expand (entry, new path) pairs into per-file (file, new file path) pairs."""
        plan: list[tuple[Entry, str]] = []
        pairs = [(entry, new_path.strip('/')) for entry, new_path in pairs]
        pairs = [(entry, new_path) for entry, new_path in pairs if new_path != entry.path]
        for entry, new_path in pairs:
            if entry.is_dir and new_path.startswith(entry.path + '/'):
                raise ValueError(f'Cannot move folder "{entry.path}" into itself.')
        listed = self._list_folders([entry for entry, _ in pairs])
        for i, (entry, new_path) in enumerate(pairs):
            if entry.is_dir:
                for f in listed[i]:
                    plan.append((f, new_path + f.path[len(entry.path):]))
            else:
                plan.append((entry, new_path))
        dests = [d for _, d in plan]
        if len(dests) != len(set(dests)):
            raise ValueError('Two files would end up at the same destination path.')
        return plan

    # ---- mutations ---------------------------------------------------------------------------
    def upload(self, items: list[tuple[str | Path | bytes, str]], message: str, create_pr: bool = False) -> Any:
        raise NotImplementedError

    def delete(self, entries: list[Entry], message: str, create_pr: bool = False) -> Any:
        raise NotImplementedError

    def delete_as_listed(self, entries: list[Entry], message: str, create_pr: bool = False) -> Deleted:
        """Delete those of these files that are still as they were listed, which can be a while ago. One with other
        content by now stays: nobody has seen that."""
        raise NotImplementedError

    def move(self, plan: list[tuple[Entry, str]], message: str, create_pr: bool = False) -> Any:
        raise NotImplementedError

    def copy(self, plan: list[tuple[Entry, str]], message: str, create_pr: bool = False) -> Any:
        raise NotImplementedError

    def download(self, entries: list[Entry], local_dir: Path, job: Job | None = None) -> Path:
        raise NotImplementedError

    def files_for_download(self, entries: list[Entry]) -> list[Entry]:
        """The files ``download`` would fetch, with their sizes."""
        raise NotImplementedError

    def read_bytes(self, path: str) -> bytes:
        raise NotImplementedError

    def revision_sha(self) -> str | None:
        """Commit this revision points at now. None for a bucket, which has no commits."""
        return None

    def write_bytes(self, path: str, data: bytes, message: str, create_pr: bool = False,
                    parent_commit: str | None = None) -> Any:
        # Buckets have no commits: parent_commit is accepted and ignored. Repos override this.
        return self.upload([(data, path)], message, create_pr)

    def copy_to(self, entries: list[Entry], dest_kind: str, dest_id: str, dest_folder: str,
                dest_revision: str | None = None, message: str = '', job: Job | None = None,
                tmp: Path | None = None) -> None:
        """Copy entries (files or folders) into another repo or bucket. ``tmp``: an empty folder for a bucket's files on
        their way to a repo, which the caller removes (by default one of its own)."""
        dest_folder = dest_folder.strip('/')
        if dest_kind == 'bucket' and self.kind == 'bucket':
            files = self.expand(entries)
            if not files:
                raise ValueError(NOTHING_TO_COPY)
            missing = [f.path for f in files if not f.xet_hash]
            if missing:  # same refusal as BucketFS._server_copy
                raise ValueError(f'Missing content hash for {plural(len(missing), "file")}; refresh and try again.')
            hashes = _bucket_hashes_now(self.api, self.repo_id, [f.path for f in files])
            self.api.batch_bucket_files(dest_id, copy=[
                ('bucket', self.repo_id, hashes[f.path], join(dest_folder, rel))
                for f, rel in zip(files, _rel_to_selection(files, entries))])
        elif dest_kind == 'bucket':
            # git's own metadata, which copy_files never copies to a bucket: asked for alone it is an error.
            entries = [e for e in entries if e.is_dir or e.name != '.gitattributes']
            if not entries:
                raise ValueError('Nothing to copy: .gitattributes is git metadata, which a bucket does not hold.')
            if dest_folder and any(not e.is_dir for e in entries) \
                    and bucket_path_is_folder(dest_id, dest_folder) is False:
                # copy_files would take the file as the target and write every selected file over it.
                raise ValueError(f'"{dest_folder}" is a file in {dest_id}, not a folder. Choose another folder.')
            total = len(entries)
            ticked = [e.path for e in entries if not e.is_dir]
            if len(ticked) > 1:  # copy_files makes four to eight requests for each file: many go in one batch instead
                if job:
                    job.set(message=f'{len(ticked)} files')
                copied = self._copy_files_to_bucket(ticked, dest_id, dest_folder)
                entries = [e for e in entries if e.is_dir or e.path not in copied]
            for i, e in enumerate(entries, total - len(entries)):
                if job:
                    job.set(progress=i / total, message=e.path)
                # Name the destination folder explicitly ("sel/x.bin" -> "<dest>/sel/x.bin", like the other copy
                # paths) and copy the folder's *contents* into it (source ends in "/"). Without that slash,
                # copy_files nests the folder when the destination already exists: a second copy went to
                # "<dest>/sel/sel/x.bin".
                target = join(dest_folder, e.name) if e.is_dir else dest_folder
                source = self.uri(e.path) + ('/' if e.is_dir else '')
                try:
                    self.api.copy_files(source, hf_uri('bucket', dest_id, target) + '/')
                except hf_errors.EntryNotFoundError:
                    # Also raised for a folder that holds nothing but .gitattributes: that one is only skipped.
                    held = self.list_files(e.path) if e.is_dir else []
                    if not held or any(f.name != '.gitattributes' for f in held):
                        raise
        elif self.kind == 'bucket':
            # The Hub cannot copy bucket -> repo server-side: download to a temp folder then commit.
            files = self.expand(entries)
            if not files:
                raise ValueError(NOTHING_TO_COPY)
            with contextlib.nullcontext(tmp) if tmp else \
                    tempfile.TemporaryDirectory(prefix='rulz-hf-', ignore_cleanup_errors=True) as tmp:
                if job:
                    job.set(message='Downloading from bucket...')
                refuse_same_names([f.path for f in files])
                # Paths, not the BucketFile from the listing: huggingface_hub 2.5 applies
                # raise_on_missing_files only to string paths, and a saved object is downloaded by its old hash.
                local = [Path(long_path(local_target(Path(tmp), f.path))) for f in files]
                self.api.download_bucket_files(self.repo_id, files=[(f.path, p) for f, p in zip(files, local)],
                                               raise_on_missing_files=True)
                if job:
                    job.set(message='Committing to repository...')
                ops = [CommitOperationAdd(join(dest_folder, rel), str(p))
                       for p, rel in zip(local, _rel_to_selection(files, entries))]
                with repo_guard.writing(dest_kind, dest_id):
                    self.api.create_commit(
                        dest_id, ops, repo_type=dest_kind, revision=dest_revision,
                        commit_message=message or f'Copy {plural(len(files), "file")} from bucket {self.repo_id}')
        else:
            files = self.expand(entries)
            plan = [(f, join(dest_folder, rel)) for f, rel in zip(files, _rel_to_selection(files, entries))]
            ops = copy_operations(self.api, self, plan, RepoFS(dest_kind, dest_id, dest_revision), cross_repo=True)
            with repo_guard.writing(dest_kind, dest_id):
                self.api.create_commit(dest_id, ops, repo_type=dest_kind, revision=dest_revision,
                                       commit_message=message or f'Copy {plural(len(files), "file")} from {self.repo_id}')

    def _copy_files_to_bucket(self, paths: list[str], dest_id: str, dest_folder: str) -> set[str]:
        """Copy single repo files into a bucket folder in one batch each for the two kinds, with the operations
        copy_files sends one by one: files with a Xet hash server-side, small git files (which have none) by download
        and upload, as copy_files does it too. Returns the paths copied; the others (a big LFS file without a Xet hash,
        one that is gone or could not be read) are left to copy_files."""
        a = self.api
        hashes: dict[str, str] = {}
        small: list[str] = []
        for found in each(lambda c: list(a.get_paths_info(self.repo_id, c, repo_type=self.kind,
                                                          revision=self.revision)), chunks(paths, 500), workers=4):
            for item in found:
                if getattr(item, 'xet_hash', None):
                    hashes[item.path] = item.xet_hash
                elif not isinstance(item, RepoFolder) and getattr(item, 'lfs', True) is None \
                        and (getattr(item, 'size', None) or 0) <= SMALL_FILE:
                    small.append(item.path)
        if hashes:
            self.api.batch_bucket_files(dest_id, copy=[
                (self.kind, self.repo_id, xet_hash, join(dest_folder, posixpath.basename(path)))
                for path, xet_hash in hashes.items()])

        def fetch(path: str) -> tuple[str, str] | None:
            try:  # into the Hugging Face cache, where copy_files puts it too
                return path, a.hf_hub_download(self.repo_id, path, repo_type=self.kind, revision=self.revision)
            except Exception:  # noqa: BLE001  (copy_files tries again and reports it)
                return None
        got = [x for x in each(fetch, small) if x] if len(small) > 1 else []
        if got:
            a.batch_bucket_files(dest_id, add=[(local, join(dest_folder, posixpath.basename(path)))
                                               for path, local in got])
        return {*hashes, *(path for path, _ in got)}

    def download_to_temp(self, entries: list[Entry], job: Job | None = None,
                         tmp: Path | None = None) -> tuple[Path, str]:
        """Download entries for the browser: a single file as-is, otherwise a .zip. Returns (path, filename). ``tmp``:
        an empty folder to do it in (named like the one made here: see cleanup_temp)."""
        tmp = tmp or Path(tempfile.mkdtemp(prefix=DOWNLOAD_PREFIX))
        try:
            self.download(entries, tmp / 'files', job)
            # The long form, for all that is in it: what is too long for Windows was left out of the zip without a word.
            root = Path(long_path(tmp / 'files', 0))
            if len(entries) == 1 and not entries[0].is_dir:
                return Path(long_path(tmp / 'files' / entries[0].path)), entries[0].name
            # The folder they all have in common: files found in several folders keep theirs.
            base = posixpath.commonpath([e.parent for e in entries]) if entries else ''
            name = (entries[0].name if len(entries) == 1 else self.repo_id.split('/')[-1]) + '.zip'
            zip_path = tmp / name
            if job:
                job.set(message='Creating zip...')
            # Level 1: five times as fast as the default for text about a sixth bigger, and it only goes to a browser.
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=1) as zf:
                for f in root.rglob('*'):
                    rel = f.relative_to(root).as_posix()
                    # .cache/huggingface: a repo download's notes. A bucket download writes none: there it is the user's.
                    if f.is_file() and (self.kind == 'bucket' or not rel.startswith('.cache/huggingface/')):
                        arc = rel[len(base) + 1:] if base and rel.startswith(base + '/') else rel
                        zf.write(f, arc, compress_type=zip_method(f))
            remove_folder(root)  # only the zip is served: the files would double the space it takes
            return zip_path, name
        except BaseException:
            # A failed download (a file gone, the network, disk full) leaves a partial folder that nothing else
            # records: the app only cleans the folders of downloads that came back.
            remove_folder(tmp)
            raise


NOTHING_TO_COPY = 'Nothing to copy: the selection holds no files. Refresh the list and try again.'


def copy_to_conflicts(fs: RemoteFS, entries: list[Entry], dest_kind: str, dest_id: str, dest_folder: str,
                      dest_revision: str | None = None) -> list[str]:
    """The files ``fs.copy_to`` would overwrite at the destination. Empty also when the destination does not exist: the
    copy itself says that. Raises when the Hub could not be asked."""
    entries = [e for e in entries if e.raw is not None or not e.is_dir]  # a "New folder" is not on the Hub yet
    files = fs.expand(entries) if entries else []
    paths = [join(dest_folder.strip('/'), rel) for f, rel in zip(files, _rel_to_selection(files, entries))
             # git's own metadata never goes from a repo to a bucket (see copy_to)
             if not (dest_kind == 'bucket' and fs.kind != 'bucket' and f.name == '.gitattributes')]
    if not paths:
        return []
    try:
        return sorted(open_fs(dest_kind, dest_id, None if dest_kind == 'bucket' else dest_revision).existing(paths))
    except (hf_errors.RepositoryNotFoundError, hf_errors.BucketNotFoundError, hf_errors.RevisionNotFoundError):
        return []


# Already compressed, or model weights that deflate barely shrinks: stored as they are. Deflating a 10 GB checkpoint
# costs minutes of one CPU core for a few percent.
_STORED_EXT = {'.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.gguf', '.ggml', '.onnx', '.h5', '.msgpack', '.npz',
               '.zip', '.gz', '.tgz', '.xz', '.zst', '.7z', '.bz2', '.parquet', '.arrow', '.png', '.jpg', '.jpeg',
               '.webp', '.gif', '.mp4', '.webm', '.mkv', '.mov', '.mp3', '.flac', '.ogg', '.m4a', '.avif', '.heic',
               '.heif', '.jxl', '.opus', '.aac', '.m4v', '.lz4', '.br', '.rar', '.sft'}
_STORE_ABOVE = 64 * 1024 * 1024


def zip_method(path: Path) -> int:
    if path.suffix.lower() in _STORED_EXT or path.stat().st_size > _STORE_ABOVE:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


def sources_to_delete(plan: list[tuple[Entry, str]]) -> list[str]:
    """The originals a move removes: every source, except one that another file of the same move is copied onto.

    Flattening ``x/x`` into ``x`` moves ``x/x/a`` to ``x/a`` *and* ``x/x/x/a`` to ``x/x/a``: deleting the source
    ``x/x/a`` as well would delete the file that was just copied there."""
    dests = {d for _, d in plan}
    return [f.path for f, _ in plan if f.path not in dests]


def _bucket_infos(a: HfApi, bucket_id: str, paths: list[str]) -> list:
    """get_bucket_paths_info, which asks 1,000 paths at a time one after the other, with four of those together."""
    return [x for found in each(lambda c: list(a.get_bucket_paths_info(bucket_id, c)), chunks(paths, 1000), workers=4)
            for x in found]


def _bucket_hashes_now(a: HfApi, bucket_id: str, paths: list[str], strict: bool = True) -> dict[str, str]:
    """The content hash each of these bucket files has at this moment. A listing on screen can be older: a copy made
    by its hash brings back the old version of a file that was overwritten since. ``strict``: a missing file raises."""
    now = {x.path: x.xet_hash for x in _bucket_infos(a, bucket_id, paths)
           if getattr(x, 'type', 'file') == 'file' and getattr(x, 'xet_hash', None)}
    missing = [p for p in paths if p not in now]
    if strict and missing:
        raise ValueError(f'"{missing[0]}" is no longer in the bucket ({len(missing)} of {plural(len(paths), "file")} missing). '
                         'Refresh the list and try again.')
    return now


def _rel_to_selection(files: list[Entry], selection: list[Entry]) -> list[str]:
    """Each file's path relative to the parent folder of the selected entry it belongs to (the first one in
    ``selection`` that is the file or a folder above it). Looked up by path: comparing every file with every selected
    entry took 0.36 s for 5,000 ticked files, and four times as long for twice as many."""
    exact: dict[str, int] = {}
    folders: dict[str, int] = {}
    for i, e in enumerate(selection):
        exact.setdefault(e.path, i)
        if e.is_dir:
            folders.setdefault(e.path, i)
    out: list[str] = []
    for f in files:
        hits = [exact[f.path]] if f.path in exact else []
        above = posixpath.dirname(f.path)
        while above and folders:
            if above in folders:
                hits.append(folders[above])
            above = posixpath.dirname(above)
        parent = selection[min(hits)].parent if hits else f.parent
        out.append(f.path[len(parent) + 1:] if parent else f.path)
    return out


def repo_file_checksums(item: Any) -> tuple[str | None, str | None]:
    """(sha256, blob_id) of a repo file, to tell a copy elsewhere apart from a different file of the same size: the
    content's sha256 for an LFS / Xet file, the git blob id for a plain git file. An LFS file's blob id is its
    pointer's, not the content's, so it is left out; so is the blob id of a Xet file without LFS info."""
    lfs = getattr(item, 'lfs', None)
    if lfs is not None:
        sha = getattr(lfs, 'sha256', None) or (lfs.get('sha256') if isinstance(lfs, dict) else None)
        return (str(sha) if sha else None), None
    if getattr(item, 'xet_hash', None):
        return None, None
    blob = getattr(item, 'blob_id', None)
    return None, (str(blob) if blob else None)


def _fingerprint(e: Entry) -> tuple:
    """What tells a repo file's content from another one's: (sha256, blob id, Xet hash). All None when unknown."""
    return e.sha256, e.blob_id, e.xet_hash


_FULL_COMMIT = re.compile(r'[0-9a-f]{40}')


@contextlib.contextmanager
def _known_to_library(files: list[Entry], revision: str | None, local_dir: Path):
    """While a download runs, let huggingface_hub know what this app just listed: it then skips the HEAD request it
    sends for every Xet file (snapshot_download gives it the same listing). In memory only. When the library works
    differently, nothing happens and it asks as before."""
    cache = lock = key = mine = None
    try:
        from huggingface_hub import _tree_cache as tc
        from huggingface_hub.utils._paths import as_extended_path
        mine = {f.path: tc.TreeCacheEntry(size=f.size, blob_id='', lfs_sha256=f.sha256, lfs_size=f.size,
                                          xet_hash=f.xet_hash)
                for f in files if f.xet_hash and f.sha256 and f.size is not None}
        if len(mine) > 1 and revision and _FULL_COMMIT.fullmatch(revision):
            folder = tc.tree_cache_folder_for_local_dir(str(as_extended_path(local_dir)))
            key, cache, lock = tc._tree_cache_path(folder, revision), tc._IN_MEMORY_TREE_CACHE, \
                tc._IN_MEMORY_TREE_CACHE_LOCK
            with lock:
                cache.setdefault(key, mine)
    except Exception:  # noqa: BLE001
        cache = None
    try:
        yield
    finally:
        if cache is not None:
            with lock:
                if cache.get(key) is mine:
                    del cache[key]


class RepoFS(RemoteFS):
    """Model / dataset / space repository (git based: every change is a commit)."""

    def _entry(self, item: Any) -> Entry:
        # raw=True, not the item: keeping huggingface_hub's object tripled the memory of every listing.
        last = getattr(item, 'last_commit', None)
        modified = getattr(last, 'date', None) if last else None
        if isinstance(item, RepoFolder):
            return Entry(item.path, True, modified=modified, raw=True)
        sha256, blob_id = repo_file_checksums(item)
        return Entry(item.path, False, size=item.size, modified=modified, lfs=item.lfs is not None,
                     xet_hash=item.xet_hash, raw=True, sha256=sha256, blob_id=blob_id)

    def list_dir(self, folder: str) -> list[Entry]:
        # Without expand: asking for every file's last commit is about 10x slower (2.6 s against 0.3 s for 300 files),
        # so the file list comes first and last_commit_dates() fills the dates in afterwards.
        items = self.api.list_repo_tree(self.repo_id, path_in_repo=folder or None, recursive=False,
                                        expand=False, repo_type=self.kind, revision=self.revision)
        return [self._entry(i) for i in items]

    def last_commit_dates(self, folder: str, limit: int = DATES_LIMIT,
                          should_stop: Callable[[], bool] | None = None) -> dict[str, datetime]:
        """Date of the last commit that changed each file / folder directly in ``folder`` (at most ``limit`` items).

        The Hub has no per-file history, so this is the "updated" date only; when a file was first added is not
        available without walking every commit. ``should_stop`` (checked per item) ends a fetch nobody waits for any
        more, so quick clicks through big folders do not leave several slow listings running."""
        items = self.api.list_repo_tree(self.repo_id, path_in_repo=folder or None, recursive=False, expand=True,
                                        repo_type=self.kind, revision=self.revision)
        out: dict[str, datetime] = {}
        for item in itertools.islice(items, limit):  # lazy pages: stops asking once the limit is reached
            if should_stop and should_stop():
                break
            e = self._entry(item)
            if e.modified:
                out[e.path] = e.modified
        return out

    DATES_BATCH = 500  # paths per get_paths_info call (1,000 gives HTTP 413)

    def paths_dates(self, paths: list[str]) -> dict[str, datetime]:
        """Last-commit date of each of ``paths`` (files and folders), at most 500 per call. Far faster than
        last_commit_dates for a big folder: 3,000 items took 3 s instead of 25 s."""
        if len(paths) > self.DATES_BATCH:
            raise ValueError(f'paths_dates takes at most {self.DATES_BATCH} paths at a time.')
        if not paths:
            return {}
        infos = self.api.get_paths_info(self.repo_id, paths, expand=True, repo_type=self.kind, revision=self.revision)
        out: dict[str, datetime] = {}
        for item in infos:
            e = self._entry(item)
            if e.modified:
                out[e.path] = e.modified
        return out

    def iter_files(self, folder=''):
        items = self.api.list_repo_tree(self.repo_id, path_in_repo=folder or None, recursive=True,
                                        repo_type=self.kind, revision=self.revision)
        return (self._entry(i) for i in items if not isinstance(i, RepoFolder))

    def existing(self, paths: list[str]) -> set[str]:
        if not paths:
            return set()
        return {x.path for x in self._paths_info(paths, self.revision)}

    def _infos(self, paths):
        return self._paths_info(paths, self.revision)

    def _paths_info(self, paths: list[str], revision: str | None) -> list:
        """get_paths_info for any number of paths: 500 per call, four calls at a time."""
        a = self.api
        return [x for found in each(lambda c: list(a.get_paths_info(self.repo_id, c, repo_type=self.kind,
                                                                    revision=revision)), chunks(paths, 500), workers=4)
                for x in found]

    def _commit(self, ops: list, message: str, create_pr: bool, parent_commit: str | None = None) -> Any:
        # Only a save that names the commit it was opened against sends parent_commit. Other commits stay as they were.
        extra = {'parent_commit': parent_commit} if parent_commit is not None else {}
        with repo_guard.writing(self.kind, self.repo_id):
            return self.api.create_commit(self.repo_id, ops, commit_message=message, repo_type=self.kind,
                                          revision=self.revision, create_pr=create_pr, **extra)

    def upload(self, items, message, create_pr=False):
        ops = [CommitOperationAdd(path_in_repo=dest, path_or_fileobj=src if isinstance(src, bytes) else str(src))
               for src, dest in items]
        return self._commit(ops, message, create_pr)

    def write_bytes(self, path: str, data: bytes, message: str, create_pr: bool = False,
                    parent_commit: str | None = None) -> Any:
        ops = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=data)]
        return self._commit(ops, message, create_pr, parent_commit)

    _PUSH_IGNORE = ['.git/*', '.cache/huggingface/*', PART_FILES]

    def upload_folder(self, local_dir: Path, dest_folder: str, message: str, mirror: bool,
                      create_pr: bool = False) -> Any:
        """Upload a local folder. With hf_xet installed huggingface_hub commits a big folder in several parts, and it
        puts a mirror's deletions into the *first* part: a push that broke off halfway left the repo with files
        deleted and the new ones only partly there. So the deletions go last here, in a commit of their own, once
        every upload has gone through.

        ``local_dir`` must be the full path of an existing folder: an empty box once became Path(''), which is the
        app's own folder, and a Mirror push then deleted the repo files that were not in it. The model card's helper
        files (card.json, civitai.txt) are left out, also from the Mirror plan."""
        local_dir = Path(local_dir)
        if not local_dir.is_absolute() or not local_dir.is_dir():
            raise ValueError(f'Push needs the full path of an existing local folder, not "{local_dir}".')
        local_dir = Path(full_path(local_dir))  # "card/images/.." -> "card": the helper files' folder name counts
        ignore = push_ignore_patterns(local_dir)
        dest_folder = dest_folder.strip('/')
        local = local_relative_files(local_dir, ignore)  # refuses a folder that cannot be read, before any change
        doomed: list[str] = []
        planned: dict[str, tuple] = {}  # doomed path -> its checksums in the planning listing
        if mirror:
            # Planned before the upload, from the branch as it is now (main for a pull request, like
            # huggingface_hub does): a file someone else adds to the folder while the upload runs is not deleted.
            base = RepoFS(self.kind, self.repo_id, None if create_pr else self.revision)
            try:
                remote_files = base.list_files(dest_folder)
            except (hf_errors.EntryNotFoundError, hf_errors.RemoteEntryNotFoundError):
                remote_files = []  # the folder is new: nothing to mirror away
            remote = [f.path for f in remote_files]
            prefix = dest_folder + '/' if dest_folder else ''
            doomed = [p for p in remote if p[len(prefix):] not in local and p != '.gitattributes']
            wanted = set(doomed)
            planned = {f.path: _fingerprint(f) for f in remote_files if f.path in wanted}
            del remote_files, remote, wanted  # an upload can run for hours: keep only what the deletions need
        del local
        with repo_guard.writing(self.kind, self.repo_id, repeats=True):
            info = self.api.upload_folder(repo_id=self.repo_id, folder_path=local_dir, path_in_repo=dest_folder or None,
                                          commit_message=message, repo_type=self.kind, revision=self.revision,
                                          create_pr=create_pr, ignore_patterns=list(ignore))
        if doomed:
            # Into the pull request the upload opened, not a second one. When the upload changed nothing,
            # huggingface_hub opens no pull request at all: then the deletions open it, never land on the branch.
            pr = getattr(info, 'pr_revision', None)
            target = RepoFS(self.kind, self.repo_id, pr or self.revision)
            # Someone may have changed a file on the Hub while the upload ran: look again, delete only the ones that
            # are as they were when the plan was made. A file that is gone already needs no deletion.
            # Every look is at one commit, and the deletion names it as its parent: a change made after the look
            # makes the Hub refuse the deletion (the friendly "changed meanwhile" error) instead of deleting it.
            head, now = target._look_at_head(doomed)
            changed = {p for p in doomed if p in now and any(planned.get(p, ())) and now[p] != planned[p]}
            kept = len(changed)
            doomed = [p for p in doomed if p in now and p not in changed]  # one gone already needs no deletion
            if doomed:
                note = f'; {kept} kept, changed on the Hub meanwhile' if kept else ''
                target._commit([CommitOperationDelete(path_in_repo=p) for p in doomed],
                               f'{message} (remove {plural(len(doomed), "file")} gone from the local folder{note})',
                               create_pr and not pr, parent_commit=head or None)
        return info

    def _look_at_head(self, paths: list[str]) -> tuple[str | None, dict[str, tuple]]:
        """The commit this revision points at now, and the checksums (``_fingerprint``) of those of ``paths`` that
        exist at exactly that commit (500 per call)."""
        head = self.revision_sha()
        now = {item.path: _fingerprint(self._entry(item)) for item in self._paths_info(paths, head or self.revision)
               if not isinstance(item, RepoFolder)}
        return head, now

    def delete(self, entries, message, create_pr=False):
        ops = [CommitOperationDelete(path_in_repo=e.path + '/' if e.is_dir else e.path, is_folder=e.is_dir)
               for e in entries]
        return self._commit(ops, message, create_pr)

    def delete_as_listed(self, entries, message, create_pr=False):
        # As a mirror push deletes: looked at in one commit, which the deletion names as its parent. When somebody
        # commits in between, the Hub refuses all of it.
        head, now = self._look_at_head([e.path for e in entries])
        out = Deleted.sort(entries, now, lambda e: _fingerprint(e) if any(_fingerprint(e)) else None)
        if out.files:
            try:
                self._commit([CommitOperationDelete(path_in_repo=e.path) for e in out.files], message, create_pr,
                             parent_commit=head or None)
            except hf_errors.HfHubHTTPError as e:
                if getattr(e.response, 'status_code', None) != 412:
                    raise
                raise ValueError('The repo got a new commit meanwhile, so nothing was deleted. '
                                 'Press Delete again.') from e
        return out

    def move(self, plan, message, create_pr=False):
        ops = copy_operations(self.api, self, plan, self)
        ops += [CommitOperationDelete(path_in_repo=p) for p in sources_to_delete(plan)]
        return self._commit(ops, message, create_pr)

    def copy(self, plan, message, create_pr=False):
        return self._commit(copy_operations(self.api, self, plan, self), message, create_pr)

    def files_for_download(self, entries):
        return self._files_at(self.revision_sha() or self.revision, entries)

    def download(self, entries, local_dir, job=None):
        local_dir.mkdir(parents=True, exist_ok=True)
        # Ask the Hub for the commit first. When the Hub cannot be reached, snapshot_download quietly returns
        # whatever is already in local_dir: an earlier download there turned an outage into "Saved to ...".
        sha = self.revision_sha()
        revision = sha or self.revision
        # What there is to download at that commit (not the browser's rows, whose sizes may be from an older one).
        # snapshot_download with a sha lists the repo again, and when that listing fails it returns whatever is in
        # local_dir: so everything is checked against this list afterwards.
        files = self._files_at(revision, entries)
        if not files:
            raise ValueError('Nothing to download: the selection holds no files at this revision.')
        if _on_windows():
            bad = [(f.path, windows_name_problem(f.path)) for f in files if windows_name_problem(f.path)]
            if bad:
                raise ValueError(f'Nothing was downloaded: {len(bad)} of {plural(len(files), "file")} {"has a name" if len(bad) == 1 else "have names"} Windows '
                                 f'cannot store. First: "{bad[0][0]}": {bad[0][1]}.')
        refuse_same_names([f.path for f in files])
        if len(entries) == 1 and not entries[0].is_dir:
            # One file: fetch just it. snapshot_download lists the whole repo first, which on a big dataset takes
            # longer than the file itself (and a browser download always starts in a fresh folder).
            e = files[0]
            self.api.hf_hub_download(self.repo_id, e.path, repo_type=self.kind, revision=revision, local_dir=local_dir,
                                     tqdm_class=job_tqdm(job, file_size=e.size or 0) if job else None)
        else:
            # Several files or a folder: the exact files are known, so fetch them one by one. snapshot_download would
            # list the whole repo recursively at the commit before filtering (3 s for a 15 file folder of a big dataset).
            self._download_files(files, revision, local_dir, job)
        failed = []
        for f in files:
            # huggingface_hub saves a file whose path is too long for Windows all the same: look for it as it was saved.
            target = Path(long_path(local_dir.joinpath(*f.path.split('/'))))
            try:
                ok = target.is_file() and (f.size is None or target.stat().st_size == f.size)
            except OSError:
                ok = False
            if not ok:
                failed.append(f.path)
        if failed:
            raise RuntimeError(f'{len(failed)} of {plural(len(files), "file")} {"was" if len(failed) == 1 else "were"} not downloaded (first: {failed[0]}).')
        if job and len(entries) == 1 and not entries[0].is_dir and files[0].size:
            # The whole file is there: say so, also when no bar counted it (a cached copy, Xet's network bar only).
            size = human_size(files[0].size)
            job.files_done = 1
            job.set(progress=1.0, detail=f'{size} of {size}')
        return local_dir

    def _download_files(self, files: list[Entry], revision: str | None, local_dir: Path, job: Job | None) -> None:
        """Fetch ``files`` at ``revision`` into ``local_dir`` with up to 8 workers (snapshot_download's default). The
        first failure stops the files nobody has started and is raised; the caller checks what arrived."""
        total = len(files)
        known = all(f.size is not None for f in files)
        total_bytes = sum(f.size or 0 for f in files)
        state = {'files': 0, 'bytes': 0}
        lock = threading.Lock()
        stop = threading.Event()

        class Quiet(hf_tqdm):  # no console bars from the workers: the job shows the count
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs['disable'] = True
                super().__init__(*args, **kwargs)

        def one(f: Entry) -> None:
            if stop.is_set():
                return
            there = job is not None and _has_size(local_target(local_dir, f.path), f.size)
            try:
                if not self._download_small(f, revision, local_dir):
                    self.api.hf_hub_download(self.repo_id, f.path, repo_type=self.kind, revision=revision,
                                             local_dir=local_dir, tqdm_class=Quiet)
            except BaseException:
                stop.set()  # at once, here: this worker must not pick up the next queued file first
                raise
            if job:
                with lock:
                    state['files'] += 1
                    state['bytes'] += f.size or 0
                    if not there:  # new on the disk: the free-space check of the next download counts on it
                        job.written_bytes += f.size or 0
                    job.files_done = state['files']
                    detail = f'{human_size(state["bytes"])} of {human_size(total_bytes)}' if known else None
                    job.set(progress=state['files'] / total, message=f'{state["files"]}/{total} files', detail=detail)

        pool = ThreadPoolExecutor(max_workers=min(8, total), thread_name_prefix='hf-dl')
        try:
            with _known_to_library(files, revision, local_dir):
                futures = [pool.submit(one, f) for f in files]
                for future in as_completed(futures):
                    future.result()  # the first failure
        except BaseException:
            stop.set()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _download_small(self, f: Entry, revision: str | None, local_dir: Path) -> bool:
        """Fetch a small git file with one GET (huggingface_hub sends a HEAD first, half the wait for a folder of
        captions) and leave the same note next to it, so a later download knows it. False when that is not possible
        for any reason: huggingface_hub then downloads the file as before."""
        if not revision or not _FULL_COMMIT.fullmatch(revision) or not _is_small_git_file(f):
            return False
        part = None
        try:
            target = local_target(local_dir, f.path)
            if os.path.lexists(target):
                return False  # the library knows whether it is up to date
            from huggingface_hub._local_folder import write_download_metadata
            notes = local_dir / '.cache' / 'huggingface' / 'download'
            notes.mkdir(parents=True, exist_ok=True)
            part = notes / f'{uuid.uuid4().hex}.incomplete'
            with open(part, 'wb') as out:  # straight to disk: 8 files at a time, up to 10 MB each
                complete = _read_git_file(self.api, self.kind, self.repo_id, f, revision, out)
            if not complete:
                part.unlink(missing_ok=True)
                return False
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, target)
        except Exception:  # noqa: BLE001
            if part is not None:
                with contextlib.suppress(OSError):
                    part.unlink(missing_ok=True)
            return False
        with contextlib.suppress(Exception):  # without the note a later download only checks the file once more
            write_download_metadata(local_dir, f.path, revision, f.blob_id)
        return True

    def _files_at(self, revision: str | None, entries: list[Entry]) -> list[Entry]:
        """The files the selection means at ``revision``: folders listed recursively, files looked up by path (500 per
        call). A selected file that is not there is an error naming it."""
        a = self.api
        found: dict[str, Entry] = {}

        def listing(e: Entry) -> list[Entry]:  # converted as the pages arrive, not after the whole listing
            items = a.list_repo_tree(self.repo_id, path_in_repo=e.path, recursive=True, repo_type=self.kind,
                                     revision=revision)
            return [self._entry(item) for item in items if not isinstance(item, RepoFolder)]
        for files in each(listing, [e for e in entries if e.is_dir]):
            found.update({f.path: f for f in files})
        wanted = [e.path for e in entries if not e.is_dir]
        listed = {item.path: self._entry(item) for item in self._paths_info(wanted, revision)
                  if not isinstance(item, RepoFolder)}
        missing = [p for p in wanted if p not in listed]
        if missing:
            raise ValueError(f'"{missing[0]}" is no longer on the Hub at this revision ({len(missing)} of '
                             f'{plural(len(wanted), "selected file")} missing). Refresh the list and try again.')
        found.update(listed)
        return list(found.values())

    def revision_sha(self) -> str:
        """Commit sha this revision points at now. A preview passes it back as ``parent_commit`` on save."""
        return self.api.repo_info(self.repo_id, repo_type=self.kind, revision=self.revision, expand=['sha']).sha

    def read_bytes(self, path):
        with tempfile.TemporaryDirectory(prefix='rulz-hf-', ignore_cleanup_errors=True) as tmp:
            local = self.api.hf_hub_download(self.repo_id, path, repo_type=self.kind, revision=self.revision,
                                             local_dir=tmp)
            return Path(local).read_bytes()

    def read_with_sha(self, entry: Entry) -> tuple[bytes, str] | None:
        """A small git file's content now and the commit it came from, out of one answer (three requests otherwise).
        None when that is not possible: the caller then asks for the commit first and reads the file after it."""
        if not _is_small_git_file(entry):
            return None
        try:
            r = get_session().get(**_file_request(self.api, self.kind, self.repo_id, entry.path, self.revision))
            hf_raise_for_status(r)
        except Exception:  # noqa: BLE001
            return None
        # The first answer names the commit (it redirects to the content at exactly that commit).
        sha = next((h for x in (*r.history, r) if (h := x.headers.get('x-repo-commit'))), '')
        return (r.content, sha) if _FULL_COMMIT.fullmatch(sha) else None

    # ---- git specifics -----------------------------------------------------------------------
    def branches(self) -> list[str]:
        refs = self.api.list_repo_refs(self.repo_id, repo_type=self.kind)
        names = [b.name for b in refs.branches]
        return sorted(names, key=lambda n: (n != 'main', n))

    def create_branch(self, name: str, from_revision: str | None) -> None:
        with repo_guard.writing(self.kind, self.repo_id):  # (a branch puts the files of its commit in use)
            self.api.create_branch(self.repo_id, branch=name, revision=from_revision, repo_type=self.kind)

    def history(self, limit: int = 200) -> list[dict]:
        """The newest ``limit`` commits. Reads only the pages it needs: ``list_repo_commits`` fetches the whole
        history first, page by page, which takes long on repos with thousands of commits."""
        a = self.api
        rev = quote(self.revision or 'main', safe='')
        headers = build_hf_headers(token=a.token, library_name=a.library_name, library_version=a.library_version)
        items = paginate(f'{a.endpoint}/api/{self.kind}s/{self.repo_id}/commits/{rev}', params={}, headers=headers)
        out = []
        for c in itertools.islice(items, limit):
            try:
                date = parse_datetime(c['date']) if c.get('date') else None
            except ValueError:
                date = None
            out.append({'id': c['id'], 'short': c['id'][:8], 'title': c.get('title') or '',
                        'authors': ', '.join(au.get('user') or '' for au in c.get('authors') or []), 'date': date})
        return out


# A bucket download goes to files beside the targets, a group at a time, and each finished group is moved into place.
# Xet may write into the path it is given: cut off there, a download would leave a broken file under its real name.
GROUP_FILES = 100
GROUP_BYTES = 1024 ** 3


def download_groups(files: list[Entry]) -> list[list[Entry]]:
    """``files`` in their order, in groups of at most GROUP_FILES files or GROUP_BYTES; a bigger file goes alone."""
    groups: list[list[Entry]] = []
    room = 0
    for f in files:
        size = f.size or 0
        if not groups or len(groups[-1]) >= GROUP_FILES or size > room:
            groups.append([])
            room = GROUP_BYTES
        groups[-1].append(f)
        room -= size
    return groups


def part_suffix(mark: str) -> str:
    """How the name of every unfinished file of one download ends (``Job.mark``). PART_FILES matches them all."""
    return f'.rulz-{mark}.part'


def _part_paths(targets: list[Path], mark: str) -> list[Path]:
    """Where each target is written until it is whole: beside it, "<name>.rulz-<mark>.part"."""
    parts: list[Path] = []
    used: set[str] = set()
    for i, target in enumerate(targets):
        part = target.with_name(target.name + part_suffix(mark))
        # A name of 255 bytes has no room for more, and Windows has one file for "A.txt" and "a.txt".
        if len(os.fsencode(part.name)) > 255 or str(part).lower() in used:
            part = target.with_name(f'{i}{part_suffix(mark)}')
        used.add(str(part).lower())
        parts.append(Path(long_path(part)))
    return parts


def by_folder(parts: list[Path], mark: str) -> dict[str, list[str]]:
    """The paths of ``_part_paths`` in short: {folder: [names without the ending]}."""
    out: dict[str, list[str]] = {}
    cut = len(part_suffix(mark))
    for part in parts:
        out.setdefault(str(part.parent), []).append(part.name[:-cut])
    return out


def _real_target(target: Path) -> Path:
    """The file to write for ``target``. A link stays one, and what it points to gets the new content: a model that was
    moved to another drive. Its unfinished file goes beside the real one, as a move into place cannot change drives."""
    if not os.path.islink(long_path(target)):
        return target
    real = os.path.realpath(long_path(target))
    if os.path.islink(long_path(real)) or not os.path.isdir(long_path(os.path.dirname(real))):
        raise ValueError(f'"{target}" is a link to "{real}", and that folder is not there. Nothing was downloaded.')
    return Path(real)


def _put_in_place(part: Path, target: Path) -> None:
    target = Path(long_path(target))  # also when only the longer name of the part needed it
    for attempt in range(5):  # a virus scanner may hold a file that was just written for a moment
        try:
            os.replace(part, target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.25)


class BucketFS(RemoteFS):
    """Storage bucket (S3-like, no git history: changes apply immediately)."""

    def _entry(self, item: Any) -> Entry:
        if item.type == 'file':
            return Entry(item.path, False, size=item.size, modified=item.mtime or item.uploaded_at,
                         uploaded=item.uploaded_at, xet_hash=item.xet_hash, raw=True)
        return Entry(item.path.rstrip('/'), True, modified=getattr(item, 'uploaded_at', None), raw=True)

    def list_dir(self, folder: str) -> list[Entry]:
        folder = folder.strip('/')
        items = self.api.list_bucket_tree(self.repo_id, prefix=folder or None, recursive=False)
        prefix = folder + '/' if folder else ''
        out: list[Entry] = []
        for item in items:
            e = self._entry(item)
            rest = e.path[len(prefix):] if e.path.startswith(prefix) else None
            if rest and '/' not in rest:  # direct children only
                out.append(e)
        return out

    def iter_files(self, folder=''):
        folder = folder.strip('/')
        items = self.api.list_bucket_tree(self.repo_id, prefix=folder or None, recursive=True)
        prefix = folder + '/' if folder else ''
        return (e for e in (self._entry(i) for i in items) if not e.is_dir and e.path.startswith(prefix))

    def existing(self, paths: list[str]) -> set[str]:
        if not paths:
            return set()
        return {x.path for x in self._infos(paths)}

    def _infos(self, paths):
        return _bucket_infos(self.api, self.repo_id, paths)

    def upload(self, items, message='', create_pr=False):
        add = [(src if isinstance(src, bytes) else str(src), dest) for src, dest in items]
        return self.api.batch_bucket_files(self.repo_id, add=add)

    def delete(self, entries, message='', create_pr=False):
        files = self.expand(entries)
        if files:
            self.api.batch_bucket_files(self.repo_id, delete=[f.path for f in files])
        return len(files)

    def delete_as_listed(self, entries, message='', create_pr=False):
        now = {x.path: x.xet_hash for x in self._infos([e.path for e in entries])}
        out = Deleted.sort(entries, now, lambda e: e.xet_hash)
        if out.files:
            self.api.batch_bucket_files(self.repo_id, delete=[e.path for e in out.files])
        return out

    def _server_copy(self, plan: list[tuple[Entry, str]]) -> dict[str, str]:
        """Copy inside the bucket; returns the content hash each source was copied at."""
        missing = [f.path for f, _ in plan if not f.xet_hash]
        if missing:
            raise ValueError(f'Missing content hash for {plural(len(missing), "file")}; refresh and try again.')
        hashes = _bucket_hashes_now(self.api, self.repo_id, list(dict.fromkeys(f.path for f, _ in plan)))
        self.api.batch_bucket_files(self.repo_id, copy=[('bucket', self.repo_id, hashes[f.path], d) for f, d in plan])
        return hashes

    def move(self, plan, message='', create_pr=False):
        if not plan:
            return None
        copied = self._server_copy(plan)  # copy first; only delete the originals once every copy succeeded
        if sources := sources_to_delete(plan):
            # A bucket has no history: an original written again while the copy ran holds content that exists nowhere
            # else, so it stays.
            now = _bucket_hashes_now(self.api, self.repo_id, sources, strict=False)
            if doomed := [p for p in sources if now.get(p) == copied[p]]:
                self.api.batch_bucket_files(self.repo_id, delete=doomed)
            if kept := [p for p in sources if p in now and now[p] != copied[p]]:
                raise RuntimeError(f'{plural(len(kept), "file")} changed in the bucket during the move (first: {kept[0]}). The '
                                   'version from before was copied; the new one was kept at the old place.')
        return None

    def copy(self, plan, message='', create_pr=False):
        if plan:
            self._server_copy(plan)

    def files_for_download(self, entries):
        return self.expand(entries)

    def download(self, entries, local_dir, job=None):
        files = list({f.path: f for f in self.expand(entries)}.values())
        if not files:
            raise ValueError('Nothing to download: the selection holds no files. Refresh the list and try again.')
        refuse_same_names([f.path for f in files])
        targets = {f.path: _real_target(local_target(local_dir, f.path)) for f in files}
        local_dir.mkdir(parents=True, exist_ok=True)
        total = sum(f.size or 0 for f in files)
        if job:
            job.set(message=f'{plural(len(files), "file")}, {human_size(total)}')
        groups = download_groups(files)
        if len(groups) > 1:  # each is checked when its turn comes: here all of them, before the first is written
            there = {x.path for x in _bucket_infos(self.api, self.repo_id, [f.path for f in files])}
            if missing := [f.path for f in files if f.path not in there]:
                raise ValueError(f'"{missing[0]}" is no longer in the bucket ({len(missing)} of {plural(len(files), "file")} '
                                 'missing). Refresh the list and try again.')
        mark = job.mark if job else uuid.uuid4().hex[:8]
        parts = [_part_paths([targets[f.path] for f in group], mark) for group in groups]
        if job:  # all of them, once: whoever finds them after a crash knows them by this list only
            job.will_write(by_folder([p for group in parts for p in group], mark))
        count = done = 0
        for group, beside in zip(groups, parts):
            new = self._download_group(group, [targets[f.path] for f in group], beside, job)
            count, done = count + len(group), done + sum(f.size or 0 for f in group)
            if job:
                job.written_bytes += new
                job.set(progress=done / total if total else 1.0,
                        detail=f'{count}/{len(files)} files, {human_size(done)} of {human_size(total)}')
        return local_dir

    def _download_group(self, files: list[Entry], targets: list[Path], parts: list[Path], job: Job | None) -> int:
        """Download ``files`` into ``parts``, then move them all into place. Returns the bytes that are new on the disk:
        a file of the same size was there already (as ``space.bucket_need`` counts it)."""
        if job:
            job.writing([str(part) for part in parts])
        try:
            # Paths, not the BucketFile from the listing: raise_on_missing_files only checks string paths.
            self.api.download_bucket_files(self.repo_id, files=[(f.path, part) for f, part in zip(files, parts)],
                                           raise_on_missing_files=True)
            new = sum(f.size or 0 for f, target in zip(files, targets) if not _has_size(target, f.size))
            for part, target in zip(parts, targets):
                _put_in_place(part, target)
                if job:  # each one: a cancel between two of them must know that files stay
                    job.files_done += 1
                    job.set()
        except BaseException:
            for part in parts:
                with contextlib.suppress(OSError):
                    part.unlink(missing_ok=True)
            raise
        return new

    def read_bytes(self, path):
        with tempfile.TemporaryDirectory(prefix='rulz-hf-', ignore_cleanup_errors=True) as tmp:
            dest = Path(tmp) / 'file'
            self.api.download_bucket_files(self.repo_id, files=[(path, dest)], raise_on_missing_files=True)
            return dest.read_bytes()

    def sync(self, local_dir: str, remote_folder: str, direction: str, delete: bool,
             include: list[str] | None, exclude: list[str] | None, plan_file: str | None = None,
             apply_file: str | None = None) -> Any:
        """direction: 'up' (local -> bucket) or 'down' (bucket -> local). Going up, the model card's helper files
        (card.json, civitai.txt) are excluded: exclude wins over include, and with delete on an excluded file already in
        the bucket is neither uploaded nor deleted. The same goes for unfinished files, in both directions."""
        if apply_file:  # the plan was built (with the excludes) by an earlier call: nothing to walk here
            return self.api.sync_bucket(apply=apply_file, quiet=True)
        # Like Push: "", "." or ".." once meant the app's own folder (synced up, or with delete, emptied going down).
        if not local_dir or not Path(local_dir).is_absolute():
            raise ValueError(f'Sync needs the full path of a local folder, not "{local_dir}".')
        if direction == 'up' and not Path(local_dir).is_dir():  # on the path as given, before full_path
            raise ValueError(f'Local folder not found: {local_dir}')
        local_dir = full_path(local_dir)
        exclude = [*(exclude or []), PART_FILES]
        if direction == 'up':
            # sync_bucket walks every folder (.git too), so nothing is skipped while looking for helper files. It leaves
            # out a folder it cannot read without a word, and with delete planned to delete that folder's files from
            # the bucket, which has no history: so this walk stops there, as a push does.
            # A folder that the patterns leave out anyway is neither uploaded nor deleted: that one may be unreadable.
            def unreadable(e: OSError) -> None:
                rel = os.path.relpath(str(e.filename or local_dir), local_dir).replace(os.sep, '/')
                if rel == '.' or not _left_out_of_sync(rel, include, exclude):
                    _unreadable_folder(e)
            helpers = card_helper_patterns(Path(local_dir), skip_ignored=False, onerror=unreadable)
            exclude += helpers
        remote = self.uri(remote_folder.strip('/'))
        src, dst = (local_dir, remote) if direction == 'up' else (remote, local_dir)
        plan = self.api.sync_bucket(src, dst, delete=delete, include=include or None, exclude=exclude,
                                    plan=plan_file, quiet=True)
        if direction == 'down':
            # What stays or is deleted here counts too: a download would write over the one, and go with the other.
            refuse_same_names([op.path for op in plan.operations])
        if direction == 'down' and _on_windows():  # the plan, not the bucket's list: an excluded name does no harm
            paths = [op.path for op in getattr(plan, 'operations', None) or [] if op.action == 'download']
            bad = [(p, problem) for p in paths if (problem := windows_name_problem(p))]
            if bad:
                raise ValueError(f'Nothing was downloaded: {len(bad)} of {plural(len(paths), "file")} {"has a name" if len(bad) == 1 else "have names"} Windows cannot '
                                 f'store. First: "{bad[0][0]}": {bad[0][1]}. Exclude them to sync the rest.')
        return plan


def open_fs(kind: str, repo_id: str, revision: str | None = None) -> RemoteFS:
    return BucketFS(kind, repo_id) if kind == 'bucket' else RepoFS(kind, repo_id, revision)


TEMP_PREFIX = 'rulz-hf-'  # every temp folder this app makes: rulz-hf-dl-, rulz-hf-up-, rulz-hf-plan-...
DOWNLOAD_PREFIX = f'{TEMP_PREFIX}dl-'  # the ones cleanup_temp removes


def _touched_since(folder: Path, cutoff: float) -> bool:
    """Whether anything in ``folder`` (the folder itself, or any file or folder inside) changed after ``cutoff``.
    A folder's own time does not move when a file deep inside it is written, so every entry is looked at."""
    if folder.stat().st_mtime >= cutoff:
        return True
    for root, dirs, files in os.walk(folder):
        for name in (*dirs, *files):
            try:
                if os.lstat(os.path.join(root, name)).st_mtime >= cutoff:
                    return True
            except OSError:
                continue
    return False


def sweep_stale_temp(max_age_hours: float = 72, folder: str | Path | None = None) -> int:
    """Remove this app's temp folders that an earlier run left behind: nothing in them changed for
    ``max_age_hours`` (a transfer still writing into one keeps it fresh)."""
    root = Path(folder or tempfile.gettempdir())
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    try:
        candidates = [p for p in root.iterdir() if p.name.startswith(TEMP_PREFIX)]
    except OSError:
        return 0
    for p in candidates:
        try:
            if p.is_dir() and not p.is_symlink() and not _touched_since(Path(long_path(p, 0)), cutoff):
                remove_folder(p)
                removed += 1
        except OSError:
            continue
    return removed


def cleanup_temp(path: Path) -> None:
    """Remove a temp folder created by download_to_temp (best effort)."""
    try:
        root = path if path.name.startswith(DOWNLOAD_PREFIX) else next(
            (p for p in path.parents if p.name.startswith(DOWNLOAD_PREFIX)), None)
        if root:
            remove_folder(root)
    except Exception:
        pass
