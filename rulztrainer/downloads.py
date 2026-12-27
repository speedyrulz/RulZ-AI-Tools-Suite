"""Model downloads with progress reporting (used by the face/body scorers and the WebUI).

A progress callback has the signature progress(text: str, fraction: float | None); fraction is None when the
size is unknown or the step is not a download (e.g. "loading weights").
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

log = logging.getLogger("rulztrainer")
ProgressFn = Callable[[str, "float | None"], None]
READ_TIMEOUT = 60.0  # seconds a download waits for the next bytes
BLOCK_SIZE = 8192  # as urlretrieve reads
RETRY_WAITS = (2.0, 5.0, 10.0)  # seconds before each further attempt; its length + 1 = the attempts
_RETRY_HTTP = frozenset((408, 425, 429))  # (and every 5xx) worth another try; 404, 403 and the rest are not
CURL_POLL = 1.0  # seconds between looks at the .part file while curl runs
CURL_REPORT_EVERY = 3.0  # seconds between its size lines


def _report(progress: ProgressFn | None, text: str, frac: float | None = None) -> None:
    if progress is not None:
        try:
            progress(text, frac)
        except Exception:  # noqa: BLE001
            pass
    log.info("%s%s", text, "" if frac is None else f" ({frac * 100:.0f}%)")


class _LocalFileError(Exception):
    """An error of opening or writing the .part file: the disk or the folder, not the network. Never retried."""

    def __init__(self, orig: OSError) -> None:
        super().__init__(str(orig))
        self.orig = orig


class _ShortBody(OSError):
    """A body that ended before its Content-Length: the connection broke, so another try may work."""


def _short_reason(exc: BaseException) -> str:
    """One readable line for an error (an SSL error's text is long and repeats the URL's host)."""
    if isinstance(exc, urllib.error.HTTPError):
        text = f"HTTP {exc.code} {exc.reason}"
    elif isinstance(exc, urllib.error.URLError):
        text = str(exc.reason)
    else:
        text = str(exc) or type(exc).__name__
    text = " ".join(text.split())
    return text if len(text) <= 160 else text[:157] + "..."


def _retry_reason(exc: BaseException) -> str | None:
    """Why a failed attempt is worth another try (a short reason), or None when it is not: other HTTP errors (404,
    403), a bad URL, and the errors of the local file."""
    if not isinstance(exc, Exception) or isinstance(exc, (_LocalFileError, ValueError)):
        return None
    if isinstance(exc, urllib.error.HTTPError):  # first: an HTTPError is also a URLError
        return _short_reason(exc) if exc.code in _RETRY_HTTP or exc.code >= 500 else None
    # URLError, timeouts, ssl and connection errors, a short body
    if isinstance(exc, (OSError, http.client.HTTPException)):
        return _short_reason(exc)
    return None


class _CurlFailed(Exception):
    """curl ended with an error: `retry` says whether another attempt can help."""

    def __init__(self, text: str, retry: bool) -> None:
        super().__init__(text)
        self.retry = retry


def _urllib_fetch(url: str, tmp: Path, label: str, progress: ProgressFn | None) -> None:
    last = {"pct": -1}

    def hook(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(total, blocks * block_size)
            pct = int(done * 100 / total)
            if pct != last["pct"] and (pct % 2 == 0 or pct == 100):
                last["pct"] = pct
                _report(progress, f"Downloading {label}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", done / total)
        elif blocks % 200 == 0:
            _report(progress, f"Downloading {label}: {blocks * block_size / 1e6:.0f} MB", None)

    # a read timeout (not for the whole file): a server that goes quiet must not hold the download for ever
    with urllib.request.urlopen(url, timeout=READ_TIMEOUT) as response:
        try:
            total = int(response.headers.get("Content-Length") or 0)
        except ValueError:
            total = 0
        try:
            out = open(tmp, "wb")
        except OSError as e:
            raise _LocalFileError(e) from e
        try:
            blocks = 0
            received = 0
            while True:
                block = response.read(BLOCK_SIZE)
                if not block:
                    break
                try:
                    out.write(block)
                except OSError as e:
                    raise _LocalFileError(e) from e
                received += len(block)
                blocks += 1
                hook(blocks, BLOCK_SIZE, total)
        except BaseException:
            try:
                out.close()
            except OSError:
                pass
            raise
        try:
            out.close()
        except OSError as e:
            raise _LocalFileError(e) from e
    if total and received != total:  # a body that came short must not take a good earlier file's place
        raise _ShortBody(f"Download of {label} ended after {received} of {total} bytes")


def _curl_fetch(curl: str, url: str, tmp: Path, label: str, progress: ProgressFn | None) -> None:
    """The same download through curl (its own TLS stack and connection code): an argv list, never a shell. The
    progress is the .part file's size, polled."""
    argv = [curl, "-q", "-f", "-sS", "-L", "--proto", "=https,http", "--proto-redir", "=https,http",
            "--connect-timeout", "30", "--speed-limit", "1", "--speed-time", str(max(1, int(READ_TIMEOUT))),
            "-w", "%{http_code}", "-o", str(tmp), "--url", url]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=flags)
    except OSError as e:  # curl cannot be started: this attempt failed
        raise _CurlFailed(f"curl could not be started ({e})", True) from e
    box: dict = {}

    def collect() -> None:  # reads both pipes to the end, so a full stderr pipe cannot stop curl
        try:
            box["out"], box["err"] = proc.communicate()
        except Exception as e:  # noqa: BLE001
            box["error"] = e

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    try:
        shown, shown_at = -1, time.monotonic()
        while reader.is_alive():
            reader.join(CURL_POLL)
            try:
                mb = int(tmp.stat().st_size / 1e6)
            except OSError:
                continue
            if mb != shown and time.monotonic() - shown_at >= CURL_REPORT_EVERY:
                shown, shown_at = mb, time.monotonic()
                _report(progress, f"Downloading {label}: {mb} MB", None)
    except BaseException:  # an interrupt, a cancel: no curl left running
        proc.kill()
        proc.wait()
        reader.join(5.0)
        raise
    if "error" in box:
        raise _CurlFailed(f"curl could not be read ({box['error']})", True)
    code = proc.returncode
    if code == 0:
        return
    http = (box.get("out") or b"").decode("ascii", "replace").strip()
    said = " ".join((box.get("err") or b"").decode("utf-8", "replace").split())[:160]
    if code == 23:  # curl's own write error: the disk or the folder
        raise _LocalFileError(OSError(said or "curl could not write the file"))
    if http.isdigit() and int(http) >= 400:
        status = int(http)
        raise _CurlFailed(f"HTTP {status}", status in _RETRY_HTTP or status >= 500)
    raise _CurlFailed(f"curl exit {code}: {said}" if said else f"curl exit {code}", code not in (1, 3))  # 1/3: bad URL


def download_url(url: str, dest: Path, label: str, progress: ProgressFn | None = None) -> Path:
    """Download `url` to `dest` with progress. A bad connection is tried again, up to len(RETRY_WAITS) + 1 attempts,
    urllib and curl alternating (a connection urllib cannot make is sometimes one curl can); other HTTP errors and
    local file errors are not retried. A failed attempt leaves no .part file and never touches a good earlier dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    curl = shutil.which("curl")
    attempts = len(RETRY_WAITS) + 1
    _report(progress, f"Downloading {label}...", 0.0)
    why, err = "", None
    for n in range(attempts):
        if n:
            note = f"Downloading {label}: attempt {n + 1} of {attempts} ({why})"
            log.warning("%s", note)
            _report(progress, note, None)  # the Stage tile must not look hung while this waits
            time.sleep(RETRY_WAITS[n - 1])
        try:
            if curl and n % 2 == 1:
                _curl_fetch(curl, url, tmp, label, progress)
            else:
                _urllib_fetch(url, tmp, label, progress)
            break
        except BaseException as e:
            tmp.unlink(missing_ok=True)
            if isinstance(e, _LocalFileError):
                raise e.orig from None
            if isinstance(e, _CurlFailed):
                if not e.retry:
                    raise OSError(f"{label} could not be downloaded: {e}") from e
                why = str(e)
            else:
                why = _retry_reason(e)
                if why is None:
                    raise
            err = e
    else:
        times = f"{attempts} attempts" if attempts != 1 else "1 attempt"
        raise OSError(f"{label} could not be downloaded after {times}: {why}") from err
    tmp.replace(dest)  # (a whole download whose rename fails, a locked file on Windows, stays as .part)
    _report(progress, f"Downloaded {label}", 1.0)
    return dest


def component_ready(folder: Path) -> bool:
    """A model component folder (transformer/, text_encoder/, ...) is wholly downloaded: its config.json, and every
    shard its *.safetensors.index.json names (or a .safetensors file when it is not sharded). snapshot_download fetches
    the small files first, so an interrupted download leaves the configs and indexes without some shards; the hub
    moves each file into place only once it is complete."""
    folder = Path(folder)
    if not (folder / "config.json").is_file():
        return False
    indexes = list(folder.glob("*.safetensors.index.json"))
    if not indexes:
        return any(folder.glob("*.safetensors"))
    for index in indexes:
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False
        if not shards or any(not (folder / s).is_file() for s in shards):
            return False
    return True


def ensure_insightface_pack(name: str = "buffalo_l", root: str = "~/.insightface",
                            progress: ProgressFn | None = None) -> Path:
    """Fetch the InsightFace model pack (about 300 MB for buffalo_l) the same way insightface does, with progress."""
    root_dir = Path(os.path.expanduser(root))
    pack_dir = root_dir / "models" / name
    if pack_dir.is_dir() and any(pack_dir.glob("*.onnx")):
        return pack_dir
    from insightface.utils import storage

    url = storage.model_zoo_download_url(f"{name}.zip")
    zip_path = root_dir / "models" / f"{name}.zip"
    download_url(url, zip_path, f"InsightFace model pack {name}", progress)
    _report(progress, f"Extracting {name}...", None)
    # into a side folder first, renamed when whole: an interrupted extraction must not leave a pack that looks
    # installed (some .onnx files) and fails later on a missing detection or recognition model
    tmp = pack_dir.with_name(pack_dir.name + ".extracting")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)
    inner = tmp / name  # (a pack zipped with its folder inside)
    src = inner if inner.is_dir() and not any(tmp.glob("*.onnx")) else tmp
    shutil.rmtree(pack_dir, ignore_errors=True)
    src.replace(pack_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    return pack_dir


class LoginRefused(PermissionError):
    """The Hub refused the saved login and the download cannot be made without one."""


_login_noted = False  # the refused login is said once per process


def _status(err: BaseException) -> int | None:
    return getattr(getattr(err, "response", None), "status_code", None)


def _is_gate(err: BaseException) -> bool:
    try:
        from huggingface_hub.errors import GatedRepoError
    except ImportError:  # older huggingface_hub
        from huggingface_hub.utils import GatedRepoError
    return isinstance(err, GatedRepoError)


def login_error(err: BaseException) -> bool:
    """The Hub answered 401 and it is not a repo's own gate. Looks through the errors it was raised from: the library
    and transformers put errors of their own around the Hub's answer."""
    seen: set[int] = set()
    e: BaseException | None = err
    while e is not None and id(e) not in seen:
        if _is_gate(e):
            return False
        if _status(e) == 401:
            return True
        seen.add(id(e))
        e = e.__cause__ or e.__context__
    return False


def _sends_login(token=None) -> bool:
    """Whether huggingface_hub sends a login with a request made with this `token` argument (None: the saved one)."""
    try:
        from huggingface_hub.utils import build_hf_headers

        return any(name.lower() == "authorization" for name in build_hf_headers(token=token))
    except Exception:  # noqa: BLE001 - cannot be told: one more try without a login does no harm
        return token is not False


def with_login_retry(repo: str, fn, *args, **kwargs):
    """fn(*args, **kwargs), a huggingface_hub or from_pretrained download of `repo`, tried once more without the login
    when the Hub refuses the login itself. The library sends the saved login with every request, and the Hub answers an
    expired or revoked one with 401 for a public repo as well, which reads as "Repository Not Found" (after Fizgig).
    Never for a real gate (GatedRepoError), an error of the network, or a request that carried no login. When the repo
    cannot be read without a login either: LoginRefused, which says what to do."""
    global _login_noted
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        if not login_error(e) or not _sends_login(kwargs.get("token")):
            raise
        refused = e
    if not _login_noted:
        _login_noted = True
        log.warning("Hugging Face refused the saved login (expired or revoked) for %s: trying without it, which is "
                    "enough for a public repo. Log in again with hf auth login, or forget the old login with hf auth "
                    "logout (a token in the HF_TOKEN environment variable has to be changed there).", repo)
    try:
        return fn(*args, **{**kwargs, "token": False})
    except Exception as e:  # noqa: BLE001
        gate = _is_gate(e)
        if not gate and not login_error(e) and _status(e) != 403:
            raise
        why = "is gated" if gate else "cannot be read without one (it is private, or there is no such repo)"
        text = (f"Hugging Face refused the saved login (expired or revoked), and {repo} {why}. Log in again with hf "
                "auth login, or put a new token into the HF_TOKEN environment variable if it comes from there")
        if gate:
            text += f"; accept its licence on https://huggingface.co/{repo} with that account if you have not yet"
        raise LoginRefused(text) from refused


def hf_snapshot(repo_id: str, **kwargs) -> str:
    """huggingface_hub.snapshot_download through with_login_retry. The login is asked for first: with some of the repo
    on disk already (an interrupted download, another file of it), snapshot_download answers a refused login with that
    folder as it is and no error, and the run would go on with half a model."""
    from huggingface_hub import HfApi, snapshot_download

    def fetch(**kw):
        if _sends_login(kw.get("token")):
            try:
                HfApi().repo_info(repo_id, repo_type=kw.get("repo_type"), revision=kw.get("revision"),
                                  token=kw.get("token"), timeout=10.0)
            except Exception as e:  # noqa: BLE001 - offline and the rest: snapshot_download deals with it
                if login_error(e):
                    raise
        return snapshot_download(repo_id, **kw)

    return with_login_retry(f"datasets/{repo_id}" if kwargs.get("repo_type") == "dataset" else repo_id, fetch, **kwargs)


def hf_file(repo_id: str, filename: str, **kwargs) -> str:
    """huggingface_hub.hf_hub_download through with_login_retry."""
    from huggingface_hub import hf_hub_download

    return with_login_retry(repo_id, hf_hub_download, repo_id, filename, **kwargs)


def ensure_hf_file(repo_id: str, filename: str, label: str, progress: ProgressFn | None = None) -> Path:
    """One file of a Hugging Face repo, from the local cache or downloaded with progress (a cached snapshot of the
    repo does not mean this file is in it)."""
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id, filename, local_files_only=True))
    except Exception:  # noqa: BLE001 - not cached yet
        pass
    _snapshot_download(repo_id, label, progress, [filename])
    return Path(hf_hub_download(repo_id, filename, local_files_only=True))


def ensure_hf_snapshot(repo_id: str, label: str, progress: ProgressFn | None = None,
                       allow_patterns: list[str] | None = None, **kwargs) -> str:
    """Return the local snapshot path of a Hugging Face repo, downloading with progress if needed."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_id, allow_patterns=allow_patterns, local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001 - not cached (or incomplete): download below
        pass
    return _snapshot_download(repo_id, label, progress, allow_patterns, **kwargs)


class _NullFile:
    def write(self, s):
        return len(s)

    def flush(self):
        pass


REPORT_EVERY_PCT = 2  # a progress line per this many percent of the bytes...
REPORT_EVERY_S = 15.0  # ...or at least this often while bytes arrive


def _reporting_tqdm(label: str, progress: ProgressFn | None):
    """A tqdm class for snapshot_download that reports byte progress through the callback and the log.

    huggingface_hub builds its bars with disable=None, which tqdm turns into "off" when stderr is no terminal (a
    training run writing train.log): a disabled bar never advances n and has no unit, so nothing was reported and the
    log sat at the opening 0%. This bar is always on and draws nothing. Since huggingface_hub 1.0 the bytes come as two
    aggregate bars: "Downloading bytes" (network, its total a growing guess: skipped) and "Reconstructing" (bytes
    written, against the summed file sizes: reported)."""
    import time

    from huggingface_hub.utils import tqdm as hf_tqdm

    class ReportingTqdm(hf_tqdm):
        def __init__(self, *a, **k):
            k["disable"], k["file"] = False, _NullFile()
            super().__init__(*a, **k)
            self._last_pct, self._last_t = -REPORT_EVERY_PCT, 0.0

        def display(self, *a, **k):  # silent: reported through the callback instead of the console
            return None

        def update(self, n=1):
            super().update(n)
            total, done = getattr(self, "total", 0) or 0, getattr(self, "n", 0) or 0
            if getattr(self, "unit", "") != "B" or str(getattr(self, "desc", "")).startswith("Downloading bytes"):
                return
            if total <= 50e6:  # configs and tokenizers: only weights are worth a line
                return
            done = min(done, total)
            pct, now = int(done * 100 / total), time.monotonic()
            if pct - self._last_pct < REPORT_EVERY_PCT and now - self._last_t < REPORT_EVERY_S and done < total:
                return
            self._last_pct, self._last_t = pct, now
            _report(progress, f"Downloading {label}: {done / 1e9:.2f} / {total / 1e9:.2f} GB", done / total)

    return ReportingTqdm


def _snapshot_download(repo_id: str, label: str, progress: ProgressFn | None = None,
                       allow_patterns: list[str] | None = None, **kwargs) -> str:
    """Download (the allowed files of) a repo with progress through the callback."""
    _report(progress, f"Downloading {label} from Hugging Face ({repo_id})...", 0.0)
    path = hf_snapshot(repo_id, allow_patterns=allow_patterns, tqdm_class=_reporting_tqdm(label, progress), **kwargs)
    _report(progress, f"Downloaded {label}", 1.0)
    return path


def ensure_mediapipe_pose(models_dir: str | Path, url: str, name: str, progress: ProgressFn | None = None) -> Path:
    p = Path(models_dir) / name
    if not p.exists():
        download_url(url, p, "MediaPipe pose model", progress)
    return p
