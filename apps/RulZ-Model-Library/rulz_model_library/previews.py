"""Preview pictures for model files: next to the file, from a RulZ Trainer run, or (only when the owner has switched it
on in the service) downloaded from Civitai into the app's data folder.

Guarantees:
- Nothing here writes next to a model file or into a holding folder. The only thing written is the Civitai cache,
  <data folder>/previews/<sha256>.<ext>, and only by download_civitai_preview().
- A file is served only when its first bytes say PNG, JPEG, WebP or GIF (not when only its name says so) and it is at
  most 20 MiB. Anything else is skipped silently.
- A folder that is missing or cannot be listed gives an empty list, never an exception.
- Links are not followed: a picture that is a symlink or junction, or whose real path is outside the folder it was
  found in (the model's folder, the run's samples/ or probes/), is skipped; linked folders are not entered. The cache
  folder <data folder>/previews is not used (nothing is read, written or removed there) when it is a link or its real
  path is outside the data folder.
- Downloads: https only, host civitai.com or *.civitai.com (also for every redirect, at most 3), at most 10 MiB,
  20 s timeout, the bytes must be a picture. No network is touched when the file is already cached.

Public API:
    local_candidates(model_path) -> list[str]
        Pictures beside the model with the same stem, in this order: <stem>.preview.png, .preview.jpg,
        .preview.jpeg, .preview.webp, <stem>.png, .jpg, .jpeg, .webp, .gif. Only existing regular files. The case of
        the name is ignored on Windows (also for \\\\wsl.localhost\\ paths). Pictures are not byte-checked here; check
        with servable() before serving.
    run_samples(run_record, limit=12) -> list[str]
        Sample and probe pictures of a RulZ Trainer run, newest first. run_record is a dict as runs.load_runs()
        returns it (only 'job_dir' is used). The trainer writes them to <job_dir>/samples/*.png (sample prompts) and
        <job_dir>/probes/ (likeness probes; its files may sit one folder deeper); both are listed, png/jpg/jpeg/webp
        only, byte-checked, newest first by modification time, at most `limit` (default 12, MAX_RUN_SAMPLES).
        job_dir must be a path this process can open (the service converts WSL paths first).
    is_image(path) -> str | None
        Reads at most 64 bytes; 'image/png', 'image/jpeg', 'image/webp' or 'image/gif', else None (also for a file
        that cannot be read).
    sniff(head: bytes) -> str | None        The same check on bytes.
    servable(path) -> str | None
        The media type when the file is a real picture of at most MAX_SERVE (20 MiB) bytes, else None.
    read_picture(path) -> (bytes, media type) | None
        Opens the file ONCE, checks its size (at most MAX_SERVE) and its first bytes on that open handle and reads it
        whole, so the file cannot be swapped between the check and the send. None for anything else, a vanished file
        included.
    cache_dir_ok(folder) -> bool        False when <folder>/previews is a link or leads outside folder.
    civitai_preview_path(folder, sha256) -> Path
        The cached picture <folder>/previews/<sha256>.<ext> when one exists, else the path where a .jpg would go (it
        does not exist: check .exists()). folder is the app's data folder. ValueError when sha256 is not 64 hex
        characters.
    download_civitai_preview(url, folder, sha256, opener=None) -> Path
        Downloads one picture into the cache and returns its path; returns the cached file at once when there is one.
        When the URL has a width segment such as /width=450/ (or width=1024 in a comma list) it is changed to
        width=450 so only a small picture is fetched. opener: anything with .open(request, timeout=...) that behaves
        like urllib's opener (for tests). guard: a callable returning a context manager whose value says whether the
        picture may be saved now; it is held while the file is written, and a False value raises PreviewCancelled
        (the bytes are dropped). The default never follows redirects itself, this function does, checking
        each target. Raises PreviewError (a ValueError with a sentence for the user) for a refused URL, a failed
        download, a picture that is too large or bytes that are not a picture; nothing is kept then.
"""
from __future__ import annotations

import contextlib
import http.client
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__, config

log = logging.getLogger(__name__)

MAX_SERVE = 20 * 1024 * 1024
MAX_DOWNLOAD = 10 * 1024 * 1024
MAX_REDIRECTS = 3
MAX_RUN_SAMPLES = 12
TIMEOUT = 20
FOLD_CASE = os.name == 'nt'  # file names are matched without regard to case on Windows
PREVIEW_WIDTH = 450
CACHE_DIR = 'previews'
_SHA = re.compile(r'^[0-9a-f]{64}$')
_WIDTH = re.compile(r'(?<=[/,])width=\d+(?=[/,])')
_EXT = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/webp': '.webp', 'image/gif': '.gif'}
_RUN_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp')
_REDIRECTS = (301, 302, 303, 307, 308)
_CANDIDATE_TAILS = ('.preview.png', '.preview.jpg', '.preview.jpeg', '.preview.webp',
                    '.png', '.jpg', '.jpeg', '.webp', '.gif')


class PreviewError(ValueError):
    """A preview could not be fetched; the message is a sentence for the user."""


class PreviewCancelled(PreviewError):
    """The guard said the picture must not be saved any more (the cache was cleared or the app is closing)."""


def sniff(head: bytes) -> str | None:
    if head[:8] == b'\x89PNG\r\n\x1a\n':
        return 'image/png'
    if head[:3] == b'\xff\xd8\xff':
        return 'image/jpeg'
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':
        return 'image/webp'
    if head[:6] in (b'GIF87a', b'GIF89a'):
        return 'image/gif'
    return None


def is_image(path) -> str | None:
    try:
        with open(path, 'rb') as f:
            return sniff(f.read(64))
    except OSError:
        return None


def servable(path) -> str | None:
    try:
        if os.path.getsize(path) > MAX_SERVE:
            return None
    except OSError:
        return None
    return is_image(path)


def read_picture(path) -> tuple[bytes, str] | None:
    try:
        with open(path, 'rb') as f:
            if os.fstat(f.fileno()).st_size > MAX_SERVE:
                return None
            data = f.read(MAX_SERVE + 1)
    except (OSError, ValueError):
        return None
    if len(data) > MAX_SERVE:
        return None
    media = sniff(data[:64])
    return (data, media) if media else None


def _is_link(path) -> bool:
    try:
        if os.path.islink(path):
            return True
        isjunction = getattr(os.path, 'isjunction', None)
        return bool(isjunction(path)) if isjunction else False
    except OSError:
        return True


def _inside(path, folder) -> bool:
    """True when the real path of `path` is inside the real path of `folder`."""
    try:
        real, base = os.path.realpath(path), os.path.realpath(folder)
        return os.path.commonpath([os.path.normcase(real), os.path.normcase(base)]) == os.path.normcase(base)
    except (OSError, ValueError):
        return False


def _plain_in(path, folder) -> bool:
    """True when `path` is not a link and really lies inside `folder`."""
    return not _is_link(path) and _inside(path, folder)


def cache_dir_ok(folder) -> bool:
    d = Path(folder) / CACHE_DIR
    try:
        if not os.path.lexists(d):
            return True
    except OSError:
        return False
    return _plain_in(d, folder)


def folder_names(folder) -> dict[str, str]:
    """The names in a folder, by the form local_candidates looks them up in ({} when it cannot be listed)."""
    by_name: dict[str, str] = {}
    try:
        names = os.listdir(folder)
    except (OSError, ValueError):
        return by_name
    for n in sorted(names):
        by_name.setdefault(n.casefold() if FOLD_CASE else n, n)
    return by_name


def local_candidates(model_path, by_name: dict[str, str] | None = None) -> list[str]:
    """by_name: folder_names() of the model's folder, when the caller asks for several files of one folder."""
    try:
        p = Path(str(model_path))
        stem = p.stem
    except (OSError, ValueError):
        return []
    fold = FOLD_CASE
    if by_name is None:
        by_name = folder_names(p.parent)
    out: list[str] = []
    for tail in _CANDIDATE_TAILS:
        want = stem + tail
        real = by_name.get(want.casefold() if fold else want)
        if real is None:
            continue
        full = str(p.parent / real)
        try:
            if os.path.isfile(full) and _plain_in(full, p.parent):
                out.append(full)
        except OSError:
            continue
    return out


def _pictures_in(folder: Path, depth: int, root: Path | None = None) -> list[tuple[float, str]]:
    """(mtime, path) of the picture-named files under folder, from one scandir per folder. Links and paths outside
    `root` are NOT checked for the files here (that costs a realpath each: run_samples checks the newest few only);
    sub-folders are checked before they are entered."""
    found: list[tuple[float, str]] = []
    root = root or folder
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return found
    for e in entries:
        try:
            if e.is_symlink():
                continue  # links are not followed
            if e.is_file():
                if e.name.lower().endswith(_RUN_SUFFIXES):
                    found.append((e.stat().st_mtime, e.path))
            elif depth > 0 and e.is_dir() and _plain_in(e.path, root):
                found.extend(_pictures_in(Path(e.path), depth - 1, root))
        except OSError:
            continue
    return found


def _inside_real(path, real_base) -> bool:
    """_inside() with the real path of the folder already worked out."""
    try:
        real = os.path.realpath(path)
        return os.path.commonpath([os.path.normcase(real), real_base]) == real_base
    except (OSError, ValueError):
        return False


def run_samples(run_record, limit: int = MAX_RUN_SAMPLES) -> list[str]:
    job_dir = run_record.get('job_dir') if isinstance(run_record, dict) else None
    if not isinstance(job_dir, str) or not job_dir:
        return []
    limit = max(0, min(int(limit), MAX_RUN_SAMPLES))
    base = Path(job_dir)
    found: list[tuple[float, str, str]] = []  # (mtime, path, real path of the folder it was found in)
    for sub, depth in (('samples', 0), ('probes', 1)):
        folder = base / sub
        if _plain_in(folder, base):  # the folder itself may not be a link to somewhere else
            real_folder = os.path.normcase(os.path.realpath(folder))  # once per folder, not once per picture
            found.extend((m, p, real_folder) for m, p in _pictures_in(folder, depth))
    found.sort(key=lambda t: (-t[0], t[1]))
    out: list[str] = []
    for _mtime, path, real_folder in found:  # the link and realpath checks run on the newest candidates only
        if len(out) >= limit:
            break
        if not _is_link(path) and _inside_real(path, real_folder) and servable(path):
            out.append(path)
    return out


# ---- Civitai cache

def _clean_sha(sha256) -> str:
    sha = sha256.strip().lower() if isinstance(sha256, str) else ''
    if not _SHA.match(sha):
        raise ValueError('a SHA-256 is needed')
    return sha


def _cached(folder, sha: str) -> Path | None:
    if not cache_dir_ok(folder):
        return None
    for ext in _EXT.values():
        p = Path(folder) / CACHE_DIR / (sha + ext)
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def civitai_preview_path(folder, sha256) -> Path:
    sha = _clean_sha(sha256)
    return _cached(folder, sha) or Path(folder) / CACHE_DIR / (sha + '.jpg')


def _check_url(url: str) -> str:
    """The URL when it is https on civitai.com or a subdomain (no user info, no odd port), else PreviewError."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or '').lower()
        port = parts.port
    except ValueError:
        raise PreviewError('That is not a picture address Civitai owns.')
    if (parts.scheme != 'https' or parts.username is not None or parts.password is not None
            or port not in (None, 443) or not (host == 'civitai.com' or host.endswith('.civitai.com'))):
        raise PreviewError('Only https pictures from civitai.com are downloaded.')
    return url


def small_url(url: str) -> str:
    """url with a width=NNN segment changed to width=450 (unchanged when there is none)."""
    return _WIDTH.sub('width=%d' % PREVIEW_WIDTH, url, count=1)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def download_civitai_preview(url, folder, sha256, opener=None, guard=None) -> Path:
    sha = _clean_sha(sha256)
    have = _cached(folder, sha)
    if have is not None:
        return have
    if not cache_dir_ok(folder):
        raise PreviewError('The previews folder is a link to somewhere else, so nothing was saved.')
    if not isinstance(url, str):
        raise PreviewError('Only https pictures from civitai.com are downloaded.')
    url = _check_url(small_url(url.strip()))
    if opener is None:
        opener = urllib.request.build_opener(_NoRedirect)
    data = _fetch(url, opener)
    media = sniff(data[:64])
    if media is None:
        raise PreviewError('Civitai sent something that is not a picture.')
    target = Path(folder) / CACHE_DIR / (sha + _EXT[media])
    with (guard() if guard is not None else contextlib.nullcontext(True)) as allowed:
        if not allowed:
            raise PreviewCancelled('The picture was not saved: the previews were removed or the app is closing.')
        if not cache_dir_ok(folder):
            raise PreviewError('The previews folder is a link to somewhere else, so nothing was saved.')
        try:
            config._write_atomic(target, data)
        except OSError as e:
            log.warning('could not save a preview: %s', e)
            raise PreviewError('The picture could not be saved (%s).' % (e.strerror or e))
    return target


def _fetch(url: str, opener) -> bytes:
    for _hop in range(MAX_REDIRECTS + 1):
        req = urllib.request.Request(url, headers={'User-Agent': 'RulZ-Model-Library/%s' % __version__,
                                                   'Accept': 'image/*'})
        try:
            resp = opener.open(req, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            if e.code not in _REDIRECTS:
                raise PreviewError('Civitai answered %s for the picture.' % e.code)
            resp = e
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:
            raise PreviewError('Could not reach Civitai for the picture: %s' % getattr(e, 'reason', e))
        try:
            code = getattr(resp, 'status', None) or resp.getcode()
            if code in _REDIRECTS:
                loc = resp.headers.get('Location') if resp.headers is not None else None
                if not loc:
                    raise PreviewError('Civitai sent a redirect without a target.')
                url = _check_url(urllib.parse.urljoin(url, loc))
                continue
            if code != 200:
                raise PreviewError('Civitai answered %s for the picture.' % code)
            return _read_limited(resp)
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass
    raise PreviewError('Civitai redirected the picture too many times.')


def _read_limited(resp) -> bytes:
    try:
        size = int(resp.headers.get('Content-Length')) if resp.headers is not None else 0
    except (ValueError, TypeError):
        size = 0
    if size > MAX_DOWNLOAD:
        raise PreviewError('The picture is larger than %d MiB.' % (MAX_DOWNLOAD // (1024 * 1024)))
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = resp.read(min(65536, MAX_DOWNLOAD + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise PreviewError('The picture is larger than %d MiB.' % (MAX_DOWNLOAD // (1024 * 1024)))
            chunks.append(chunk)
    except (OSError, http.client.HTTPException) as e:
        raise PreviewError('The picture download stopped: %s' % (getattr(e, 'reason', None) or e))
    if 0 < total < size:  # http.client's read(n) gives no error when the connection closes early
        raise PreviewError('The picture download stopped: %d of %d bytes arrived.' % (total, size))
    return b''.join(chunks)
