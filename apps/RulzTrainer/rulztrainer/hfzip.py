"""Datasets that come from a password-protected .zip or .7z in a (usually private) Hugging Face repo, one dataset per
archive. A .7z (told apart by its first bytes) is read with py7zr under the same rules (`extract_7z`).

The user pastes a link and the zip's password. The source (repo, file, revision, and what Hugging Face said about the
file: size, sha256, commit) is kept in `datasets/.rulz_hf_zips.json`; the password only in
`~/.rulztrainer/zip_passwords.json`, keyed by "{repo_type}:{repo_id}:{path}", never anywhere else (no run config, queue,
send state, note, log or error text). `fetch_here` downloads and unpacks it on this machine; the vast.ai Send flow
(scripts/vast/rulz_send.py) lets an instance download it itself (docs/vast-send-contract.md, section 11).

Hugging Face: `HEAD https://huggingface.co/{datasets/}{repo}/resolve/{rev}/{path}` with the token and without following
the redirect answers 302 with the short-lived signed CDN address (Location), X-Linked-ETag (the file's sha256),
X-Linked-Size and X-Repo-Commit. A file not stored with LFS/Xet answers 307 to a relative /api/resolve-cache/ address:
refused. The token (HF_TOKEN, else huggingface_hub.get_token()) is sent only to huggingface.co, never to the CDN,
never printed, logged or put into an error.

Unpacking (`extract_zip`) refuses absolute paths, drive letters, `..`, symbolic links and names Windows cannot hold;
backslashes count as folder separators; `__MACOSX` is skipped; a single top folder is stripped; the uncompressed size
is checked against the free disk first. It unpacks into `datasets/.rulz_incoming/<name>-<random>` and only a whole,
checked copy is renamed to `datasets/<name>`; any failure (a wrong password, a CRC error, a cancel) leaves nothing of
it behind and the old `datasets/<name>` as it was. A ZipCrypto zip (7-Zip's default for .zip) goes through the
system's own unzip where there is one, since Python decrypts ZipCrypto at about 1 MB/s: Info-ZIP's unzip through a
pseudo-terminal on Linux, 7-Zip with the password on its standard input on Windows (never on a command line); the
progress text says so when Python has to do it (`unpack`, `zip_encryption`). scripts/vast/rulz_agent.py carries a copy
of the same code (UNZIP_PROGRAM: an instance may have an older checkout); tests run both on the same zips.

Standard library at import time; pyzipper (AES and ZipCrypto), py7zr (7z) and huggingface_hub (the saved token) are
optional."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path

DATASETS_ROOT = Path(__file__).resolve().parents[1] / "datasets"  # as webui.DATASETS_ROOT
SOURCES_FILE = ".rulz_hf_zips.json"  # in the datasets folder (hidden: it starts with a dot)
PASSWORDS = Path.home() / ".rulztrainer" / "zip_passwords.json"  # tests point this elsewhere
INCOMING = ".rulz_incoming"  # datasets/.rulz_incoming: downloads and unpacking before the rename into place
UPLOAD_MARK = ".rulz_upload"  # as scripts/vast/rulz_remote.UPLOAD_MARK: "hfzip:<sha256>" in a folder unpacked here
HF = "https://huggingface.co"
TIMEOUT = 60.0
BLOCK = 1024 * 1024
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_lock = threading.RLock()
_password_locks: dict = {}  # path of the password file -> its QueueLock: password_lock()
_busy: set[str] = set()  # dataset names being fetched, and "zip:<.part path>" of the downloads under way
_fetching: set[tuple[str, str]] = set()  # (datasets folder's _path_key, name) of each fetch_here under way: fetching()


class ChangedHere(ValueError):
    """fetch_here without overwrite_changes on a folder whose files changed since it was unpacked."""


class NotFound(ValueError):
    """check_remote: Hugging Face answered 404 (the file is not in the repository at that revision)."""


def _opener_default(request, timeout=TIMEOUT):
    """urlopen that does not follow redirects (a 3xx comes back as HTTPError)."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    return urllib.request.build_opener(NoRedirect).open(request, timeout=timeout)


OPENER = _opener_default  # tests replace it: OPENER(request, timeout=...) -> response, or raises HTTPError


# ---------------------------------------------------------------- text that is safe to show

def scrub(text) -> str:
    """text without anything shaped like a token or an address (as scripts/vast/rulz_files.scrub)."""
    text = re.sub(r"https?://\S+", "<address>", str(text))
    text = re.sub(r"hf_[A-Za-z0-9]{10,}", "<token>", text)
    return re.sub(r"(?i)bearer\s+\S+", "Bearer <token>", text)[:400]


def hf_token() -> str | None:
    """HF_TOKEN, else the token huggingface_hub saved (None when there is none). Stays on this machine."""
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if token:
        return token
    try:
        from huggingface_hub import get_token

        return get_token() or None
    except Exception:  # noqa: BLE001  (not installed, or no store)
        return None


# ---------------------------------------------------------------- links

_LINK_HTTP = re.compile(r"^https?://(?:www\.)?huggingface\.co/(datasets/)?([^/?#]+)/([^/?#]+)/(?:resolve|blob)/(.+)$")
_LINK_HF = re.compile(r"^hf://(datasets/)?([^/?#]+)/([^/?#]+)/(.+)$")
_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ARCHIVE_ENDINGS = (".zip", ".7z")  # what a link may point to (the archive's kind is then read from its first bytes)


def parse_link(link: str) -> dict:
    """{"repo_type": "dataset" | "model", "repo_id": "owner/name", "revision", "path"} of a Hugging Face link to a .zip
    or .7z archive:
    https://huggingface.co/datasets/<o>/<r>/resolve|blob/<rev>/<path> (without datasets/: a model repo), an optional
    ?download=true, or hf://datasets/<o>/<r>/<path> / hf://<o>/<r>/<path> (revision main). ValueError otherwise."""
    text = (link or "").strip()
    if not text:
        raise ValueError("Paste a Hugging Face link to the .zip or .7z file.")
    text = text.split("#", 1)[0]
    base, _, query = text.partition("?")
    if query and any(k != "download" for k, _ in urllib.parse.parse_qsl(query, keep_blank_values=True)):
        raise ValueError("That link has extra parts after the file name: paste the file's own link.")
    m = _LINK_HTTP.match(base)
    if m:
        kind, owner, repo, rest = m.groups()
        rest = urllib.parse.unquote(rest)
        if rest.startswith("refs/pr/") or rest.startswith("refs/convert/"):
            bits = rest.split("/")
            revision, path = "/".join(bits[:3]), "/".join(bits[3:])
        else:
            revision, _, path = rest.partition("/")
    else:
        m = _LINK_HF.match(base)
        if not m:
            raise ValueError("Not a Hugging Face file link. Use https://huggingface.co/datasets/<owner>/<repo>/"
                             "resolve/main/<file>.zip (or the file's blob link, or hf://datasets/<owner>/<repo>/<file>.zip).")
        kind, owner, repo, rest = m.groups()
        revision, path = "main", urllib.parse.unquote(rest)
        if "@" in repo:
            repo, _, revision = repo.partition("@")
    if not (_PART.match(owner) and _PART.match(repo)):
        raise ValueError("The link's repository name looks wrong.")
    if not revision or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", revision) or ".." in revision:
        raise ValueError("The link's revision (branch, tag or commit) looks wrong.")
    parts = path.split("/")
    if not path or any(p in ("", ".", "..") for p in parts) or "\\" in path or "\0" in path:
        raise ValueError("The link does not name a file in the repository.")
    if not path.lower().endswith(ARCHIVE_ENDINGS):
        raise ValueError("The link must point to a .zip or .7z file.")
    return {"repo_type": "dataset" if kind else "model", "repo_id": f"{owner}/{repo}", "revision": revision,
            "path": path}


def resolve_url(repo_type: str, repo_id: str, revision: str, path: str) -> str:
    prefix = "datasets/" if repo_type == "dataset" else ""
    return (f"{HF}/{prefix}{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/"
            f"{urllib.parse.quote(path, safe='/')}")


def link_of(info: dict) -> str:
    return resolve_url(info["repo_type"], info["repo_id"], info["revision"], info["path"])


def password_key(repo_type: str, repo_id: str, path: str) -> str:
    return f"{repo_type}:{repo_id}:{path}"


# ---------------------------------------------------------------- asking Hugging Face

def _cdn_ok(url: str) -> bool:
    """A signed address the file may be fetched from: https on a CDN host of Hugging Face (*.hf.co, or a subdomain of
    huggingface.co), never huggingface.co itself (that is where a file that is not on LFS/Xet would be served)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host.endswith(".hf.co") or host.endswith(".huggingface.co"))


def check_remote(info: dict, token: str | None = None, *, revision: str | None = None, opener=None) -> dict:
    """HEAD the file at `revision` (default info["revision"]) on huggingface.co with the token, redirects not
    followed. Returns {"size", "sha256", "commit", "address"} (address: the signed CDN address, short-lived; do not
    keep it). ValueError with a readable message (no token, no address) otherwise. A token refused with 401 is left out
    of one more try: an expired login is refused for a public file too."""
    token = token if token is not None else hf_token()
    opener = opener or OPENER
    url = resolve_url(info["repo_type"], info["repo_id"], revision or info["revision"], info["path"])
    name = info["path"].rsplit("/", 1)[-1]
    refused = False
    for _hop in range(5):
        request = urllib.request.Request(url, method="HEAD",
                                         headers={"Authorization": f"Bearer {token}"} if token else {})
        try:
            response = opener(request, timeout=30)
        except urllib.error.HTTPError as e:
            code, headers = e.code, e.headers
            e.close()
        except (urllib.error.URLError, OSError) as e:
            raise ValueError(f"Hugging Face could not be reached ({type(e).__name__}).") from None
        else:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass
            raise ValueError(f"Hugging Face sent {name} itself instead of its download address: it is not stored "
                             "with Git LFS/Xet. Upload the zip with the Hub's upload, which does.")
        where = (headers.get("Location") if headers else None) or ""
        if code in (301, 302, 303, 307, 308) and where:
            if not urllib.parse.urlsplit(where).scheme:
                if where.startswith("/api/resolve-cache/") or "/resolve-cache/" in where:
                    raise ValueError(f"{name} is not stored with Git LFS/Xet on Hugging Face; upload the zip with the "
                                     "Hub's upload, which does.")
                url = urllib.parse.urljoin(url, where)  # a renamed repository: same host, asked again
                if urllib.parse.urlsplit(url).hostname != "huggingface.co":
                    raise ValueError("Hugging Face pointed to a host that is not allowed.")
                continue
            if not _cdn_ok(where):
                raise ValueError("Hugging Face sent the file to a host that is not allowed.")
            sha = (headers.get("X-Linked-ETag") or headers.get("ETag") or "").strip().strip('"').lower()
            if sha.startswith("w/"):
                sha = sha[2:].strip('"')
            size = headers.get("X-Linked-Size") or headers.get("Content-Length") or ""
            commit = (headers.get("X-Repo-Commit") or "").strip()
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError(f"Hugging Face did not give {name}'s checksum: it is not stored with Git LFS/Xet. "
                                 "Upload the zip with the Hub's upload, which does.")
            if not str(size).isdigit() or not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ValueError("Hugging Face's answer lacks the file's size or commit.")
            return {"size": int(size), "sha256": sha, "commit": commit, "address": where}
        if code == 401 and token:
            token, refused = None, True
            continue
        if code == 401 and refused:
            raise ValueError("Hugging Face refused the saved login (expired or revoked), and without one the repository "
                             "is private or does not exist. Sign in to Hugging Face again (or set HF_TOKEN) with a "
                             "token that can read it.")
        if code == 401:
            raise ValueError("Hugging Face refused access: the repository is private or does not exist. Sign in to "
                             "Hugging Face (or set HF_TOKEN) with a token that can read it.")
        if code == 403:
            raise ValueError("Hugging Face refused the token for that repository (it may be gated: accept its terms "
                             "on the website first, or use a token that can read it).")
        if code == 404:
            raise NotFound(f"{name} is not in that repository at that revision.")
        raise ValueError(f"Hugging Face answered HTTP {code}.")
    raise ValueError("Hugging Face kept redirecting.")


# ---------------------------------------------------------------- the two files

def _root(root) -> Path:
    return DATASETS_ROOT if root is None else Path(root)


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _for_write(path: Path, tries: int = 1) -> dict:
    """_read for a change that is written back: ValueError when the file is there and cannot be read now (writing then
    would lose every other entry). A damaged file is kept aside first (train_queue.read_for_write)."""
    from .train_queue import read_for_write  # (standard library only, as this module)

    for left in range(tries - 1, -1, -1):
        try:
            return read_for_write(path)[0]
        except OSError as e:
            if not left:
                raise ValueError(f"{path.name} cannot be read now ({e.strerror or type(e).__name__}), so it was not "
                                 "changed. Try again.") from None


def _write(path: Path, data: dict, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if private and os.name != "nt":
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(tmp, flags, 0o600 if private else 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
        if private and os.name != "nt":
            os.chmod(path, 0o600)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _sources(root: Path) -> dict:
    data = _read(root / SOURCES_FILE).get("sources")
    return data if isinstance(data, dict) else {}


def sources_problem(root: Path | None = None) -> str:
    """Why the list of zip datasets cannot be read ("" when it can, or there is none): list_sources and
    source_containing find nothing then, which is not the same as no zip datasets."""
    path = _root(root) / SOURCES_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    except OSError as e:
        return (f"The list of Hugging Face zip datasets ({path}) cannot be read now ({e.strerror or type(e).__name__}). "
                "Close the program that holds it and try again.")
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("sources", {}), dict):
        return ""
    return (f"The list of Hugging Face zip datasets ({path}) is damaged, so its datasets are not shown. Their folders "
            "are still there. Put a backup of the file back, or add the zip datasets again: the damaged file is then "
            "kept under another name.")


def _sources_for_write(root: Path, tries: int = 1) -> dict:
    data = _for_write(root / SOURCES_FILE, tries).get("sources")
    return data if isinstance(data, dict) else {}


def _save_sources(root: Path, sources: dict) -> None:
    for entry in sources.values():  # a password can never get in here
        entry.pop("password", None)
    _write(root / SOURCES_FILE, {"version": 1, "sources": sources})


def _passwords() -> dict:
    data = _read(PASSWORDS).get("passwords")
    return data if isinstance(data, dict) else {}


def _passwords_for_write() -> dict:
    data = _for_write(PASSWORDS).get("passwords")
    return data if isinstance(data, dict) else {}


def _save_passwords(passwords: dict) -> None:
    _write(PASSWORDS, {"version": 1, "passwords": {str(k): str(v) for k, v in passwords.items() if v}}, private=True)


def password_lock():
    """Held around a change of the password file, by one program on this PC at a time: it is read, changed and written
    whole, so two at once would lose a password. Taken after _lock."""
    from .train_queue import QueueLock  # (standard library only, as this module)

    with _lock:
        path = Path(PASSWORDS)
        return _password_locks.setdefault(str(path), QueueLock(path.with_suffix(".lock")))


@contextlib.contextmanager
def edit_passwords():
    """The saved passwords ({key: password}), written back when the block ends without an error and changed them."""
    with _lock, password_lock():
        passwords = _passwords_for_write()
        before = dict(passwords)
        yield passwords
        if passwords != before:
            _save_passwords(passwords)


def password_for(repo_type: str, repo_id: str, path: str) -> str | None:
    """The saved password of that zip, or None. Read it at the moment it is used; keep it nowhere."""
    value = _passwords().get(password_key(repo_type, repo_id, path))
    return value if isinstance(value, str) and value else None


# ---------------------------------------------------------------- what a folder holds

def folder_digest(path) -> str:
    """The same digest as scripts/vast/rulz_remote.dataset_digest: each file below the folder by path, size and time,
    hidden files and folders left out. Recorded when the zip is unpacked; a different one later = changed here."""
    root = Path(path)
    rows = []
    if root.is_file():
        st = root.stat()
        rows.append(f"{root.name}\t{st.st_size}\t{int(st.st_mtime)}")
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if name.startswith("."):
                continue
            file = Path(folder) / name
            try:
                st = file.stat()
            except OSError:
                continue
            rows.append(f"{file.relative_to(root).as_posix()}\t{st.st_size}\t{int(st.st_mtime)}")
    return hashlib.sha1("\n".join(rows).encode("utf-8")).hexdigest()[:16]


def _changed_here(folder: Path, entry: dict) -> bool:
    """datasets/<name> exists, was unpacked by this source, and its files changed since (a folder walk)."""
    rec = entry.get("unzipped") if isinstance(entry.get("unzipped"), dict) else None
    return bool(folder.is_dir() and rec and folder_digest(folder) != rec.get("digest"))


def _view(name: str, entry: dict, root: Path, passwords: dict, digests: bool = True) -> dict:
    folder = root / name
    rec = entry.get("unzipped") if isinstance(entry.get("unzipped"), dict) else None
    here = changed = False
    if folder.is_dir() and rec and not digests:  # quick: no folder walk, so nothing is said about changes
        here = True
    elif folder.is_dir() and rec:
        changed = folder_digest(folder) != rec.get("digest")
        sha = entry.get("sha256") or ""
        here = not changed and bool(rec.get("sha256")) and (not sha or rec.get("sha256") == sha)
    key = password_key(entry.get("repo_type", ""), entry.get("repo_id", ""), entry.get("path", ""))
    return {"name": name, "repo_type": entry.get("repo_type", ""), "repo_id": entry.get("repo_id", ""),
            "path": entry.get("path", ""), "revision": entry.get("revision", "main"), "link": entry.get("link", ""),
            "size": entry.get("size") or 0, "sha256": entry.get("sha256") or "", "commit": entry.get("commit") or "",
            "here": here, "changed_here": changed, "has_password": bool(passwords.get(key)),
            "save_cache": bool(entry.get("save_cache")), "cache": _cache_view(entry.get("cache"))}


def list_sources(root: Path | None = None, digests: bool = True) -> list[dict]:
    """Every saved source (no password): name, repo_type, repo_id, path, revision, link, size, sha256, commit (the last
    three empty until checked), here (datasets/<name> was unpacked from this sha256 and is unchanged since),
    changed_here (the folder's files changed since it was unpacked), has_password, save_cache (its dataset cache is
    saved to Hugging Face after a vast.ai run) and cache (the saved cache pack: {"path", "sha256", "size", "commit",
    "saved"}, or None). digests=False skips the folder walk: here then only says the folder exists and was unpacked by
    this source, and changed_here is always False."""
    root = _root(root)
    passwords = _passwords()
    return [_view(n, e, root, passwords, digests)
            for n, e in sorted(_sources(root).items(), key=lambda kv: kv[0].casefold()) if isinstance(e, dict)]


def _get(name: str, root: Path) -> dict:
    entry = _sources(root).get(name)
    if not isinstance(entry, dict):
        raise ValueError(f"There is no Hugging Face zip called {name}.")
    return entry


def source_for_path(path: str, root: Path | None = None) -> dict | None:
    """The source whose dataset folder is that path (datasets/<name>: relative to the WebUI folder, or absolute),
    else None."""
    root = _root(root)
    if not path:
        return None
    p = Path(str(path)).expanduser()
    if not p.is_absolute():
        p = root.parent / p
    want = os.path.normcase(os.path.abspath(p)).rstrip("\\/")
    sources = _sources(root)
    for name, entry in sources.items():
        if isinstance(entry, dict) and os.path.normcase(os.path.abspath(root / name)).rstrip("\\/") == want:
            return _view(name, entry, root, _passwords())
    return None


def _path_key(path) -> str:
    """One spelling of a path for comparing: absolute, links resolved, case-folded where the file system is (Windows)."""
    return os.path.normcase(os.path.realpath(os.path.expanduser(str(path)))).rstrip("\\/")


def holds(folder, path) -> bool:
    """folder is path or contains it (a subfolder, a file in it); neither has to exist. The one containment rule of
    source_containing and the Send planner (scripts/vast/rulz_plan.py)."""
    f, p = _path_key(folder), _path_key(path)
    return p == f or p.startswith(f + os.sep)


def source_containing(path: str, root: Path | None = None) -> dict | None:
    """The saved source whose dataset folder (datasets/<name>) is that path or contains it (a subfolder, a reference
    file inside it): relative to the WebUI folder, or absolute; case-insensitive on Windows. Else None. The quick view
    of list_sources (digests=False: no folder walk). source_for_path matches the folder itself only."""
    root = _root(root)
    sources = _sources(root)
    name = containing((n for n, e in sources.items() if isinstance(e, dict)), path, root)
    return None if name is None else _view(name, sources[name], root, _passwords(), digests=False)


def containing(names, path: str, root: Path) -> str | None:
    """Which of these names is the dataset folder (root/<name>) that is that path or contains it, else None."""
    if not path:
        return None
    p = Path(str(path)).expanduser()
    if not p.is_absolute():
        p = root.parent / p
    return next((name for name in names if holds(root / name, p)), None)


def fetching(root: Path | None = None) -> set[str]:
    """The names of the sources of this datasets folder whose download or unpacking runs in this process now
    (fetch_here's busy guard). No disk walk."""
    key = _path_key(_root(root))
    with _lock:
        return {name for r, name in _fetching if r == key}


# ---------------------------------------------------------------- adding and removing

def name_error(name: str, root: Path | None = None) -> str | None:
    """Why a source cannot take this dataset name (webui.dataset_name_error's rules), or None."""
    name = (name or "").strip()
    if not name:
        return "Give the dataset a name."
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}", name) or name.endswith(".")
            or name.split(".")[0].lower() in _RESERVED):
        return "Use letters, digits, spaces, - _ and . (starting with a letter or digit), up to 64 characters."
    return None


def add_source(link: str, name: str, password: str, root: Path | None = None, check: bool = True) -> dict:
    """Save a source and its password. The name follows webui.dataset_name_error's rules; one used by another source
    or by an ordinary dataset folder is refused, as is one of a Google Drive zip (drivezip.py). With check, Hugging
    Face is asked for the file's size, sha256 and commit first (ValueError on 401/403/404 or a file not on LFS/Xet).
    Returns the source as list_sources shows it."""
    root = _root(root)
    name = (name or "").strip()
    err = name_error(name, root)
    if err:
        raise ValueError(err)
    info = parse_link(link)
    remote = check_remote(info) if check else {}
    from . import drivezip  # (it imports this module)

    with drivezip.not_in_drive(name, root), _lock, password_lock():
        sources = _sources_for_write(root)
        old = sources.get(name)
        same = isinstance(old, dict) and (old.get("repo_type"), old.get("repo_id"), old.get("path")) == (
            info["repo_type"], info["repo_id"], info["path"])
        for other in sources:
            if other != name and other.casefold() == name.casefold():
                raise ValueError(f"There is already a dataset called {other}.")
        if isinstance(old, dict) and not same:
            raise ValueError(f"The name {name} is already used by another Hugging Face zip.")
        if not old and (root / name).exists():
            raise ValueError(f"There is already a dataset called {name}.")
        entry = dict(old) if same else {}
        entry.update({"repo_type": info["repo_type"], "repo_id": info["repo_id"], "path": info["path"],
                      "revision": info["revision"], "link": link_of(info), "added": entry.get("added") or time.time()})
        if remote:
            entry.update(size=remote["size"], sha256=remote["sha256"], commit=remote["commit"], checked=time.time())
        else:
            entry.setdefault("size", 0)
            entry.setdefault("sha256", "")
            entry.setdefault("commit", "")
        sources[name] = entry
        passwords = _passwords_for_write() if password else {}  # (before the first write: a refusal leaves both files)
        _save_sources(root, sources)
        if password:
            passwords[password_key(info["repo_type"], info["repo_id"], info["path"])] = password
            _save_passwords(passwords)
    return _view(name, entry, root, _passwords())


def set_password(name: str, password: str, root: Path | None = None) -> None:
    """Replace the saved password of that source's zip (an empty one forgets it)."""
    root = _root(root)
    with _lock, password_lock():
        entry = _get(name, root)
        passwords = _passwords_for_write()
        key = password_key(entry["repo_type"], entry["repo_id"], entry["path"])
        if password:
            passwords[key] = password
        else:
            passwords.pop(key, None)
        _save_passwords(passwords)


def remove_source(name: str, root: Path | None = None, delete_folder: bool = False) -> bool:
    """Forget the source and its password (the password stays while another source uses the same zip). With
    delete_folder also delete datasets/<name>, only when it was unpacked by this source (it has the source's unpack
    record). Returns whether a folder was deleted."""
    root = _root(root)
    with _lock, password_lock():
        sources = _sources_for_write(root)
        entry = sources.pop(name, None)
        if not isinstance(entry, dict):
            raise ValueError(f"There is no Hugging Face zip called {name}.")
        passwords = _passwords_for_write()
        _save_sources(root, sources)
        key = password_key(entry["repo_type"], entry["repo_id"], entry["path"])
        if not any(password_key(e.get("repo_type"), e.get("repo_id"), e.get("path")) == key
                   for e in sources.values() if isinstance(e, dict)):
            if passwords.pop(key, None) is not None:
                _save_passwords(passwords)
    folder = root / name
    if delete_folder and entry.get("unzipped") and folder.is_dir() and not folder.is_symlink():
        shutil.rmtree(folder)
        return True
    return False


def _update(root: Path, name: str, **fields) -> None:
    with _lock:
        sources = _sources_for_write(root, tries=4)  # (longer: this also records an unpacking that is done)
        if isinstance(sources.get(name), dict):
            sources[name].update(fields)
            _save_sources(root, sources)


def refresh_source(name: str, root: Path | None = None) -> dict:
    """Ask Hugging Face again (HEAD at the source's saved revision) for the zip's size, sha256 and commit and save them
    when they changed (a zip replaced on Hugging Face is then seen as new). A saved cache pack is asked about too (HEAD
    on CACHE_REVISION): gone (404) drops its record, a different file there (another PC saved a newer one) replaces
    it, any other answer leaves it as it is. Returns the source as list_sources shows it. ValueError (readable,
    scrubbed) when Hugging Face cannot be asked about the zip; the saved record stays as it was then."""
    root = _root(root)
    entry = _get(name, root)
    try:
        remote = check_remote(entry)
    except ValueError as e:
        raise ValueError(scrub(e)) from None
    fresh = {"size": remote["size"], "sha256": remote["sha256"], "commit": remote["commit"]}
    if any(entry.get(k) != v for k, v in fresh.items()):
        _update(root, name, checked=time.time(), **fresh)
    cache = _cache_record(entry.get("cache"))
    if cache is not None:
        try:
            head = check_remote({**entry, "path": cache["path"]}, revision=CACHE_REVISION)
        except NotFound:
            set_cache(name, None, root=root)
        except ValueError:
            pass  # not reachable now, or refused: the record stays as it was
        else:
            if (head["sha256"], head["size"]) != (cache["sha256"], cache["size"]):
                set_cache(name, {"path": cache["path"], "sha256": head["sha256"], "size": head["size"],
                                 "commit": head["commit"]}, root=root)
    return _view(name, _get(name, root), root, _passwords())


# ---------------------------------------------------------------- saved dataset caches (docs/vast-send-contract.md 13)

CACHE_SUFFIX = ".rulzcache.zip"
CACHE_REVISION = "main"  # the branch a cache pack is uploaded to and looked for (a repository's default branch)


def cache_path_for(source: dict) -> str:
    """Where a source's cache pack lives in its repository: the dataset zip's path with its .zip / .7z ending replaced
    by .rulzcache.zip (folder/anna.zip -> folder/anna.rulzcache.zip)."""
    path = str(source.get("path") or "")
    for ending in ARCHIVE_ENDINGS:
        if path.lower().endswith(ending):
            path = path[: -len(ending)]
            break
    return path + CACHE_SUFFIX


def _cache_record(info) -> dict | None:
    """A cache record as it may be kept: {"path", "sha256", "size", "commit"} (+ "saved"), else None."""
    if not isinstance(info, dict):
        return None
    path, sha, size, commit = info.get("path"), info.get("sha256"), info.get("size"), info.get("commit")
    if (not isinstance(path, str) or not path.endswith(CACHE_SUFFIX) or not isinstance(sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", sha) or isinstance(size, bool) or not isinstance(size, int)
            or size <= 0 or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        return None
    out = {"path": path, "sha256": sha, "size": size, "commit": commit}
    if isinstance(info.get("saved"), (int, float)) and not isinstance(info.get("saved"), bool):
        out["saved"] = info["saved"]
    return out


def _cache_view(info) -> dict | None:
    rec = _cache_record(info)
    return None if rec is None else {**rec, "saved": rec.get("saved")}


def set_save_cache(name: str, on: bool, root: Path | None = None) -> dict:
    """Turn "Save cache for reuse" on or off for a source (ValueError: no such source). Off keeps a pack already
    saved (it is still put back on the next Send). Returns the source as list_sources shows it."""
    root = _root(root)
    with _lock:
        _get(name, root)
        _update(root, name, save_cache=bool(on))
    return _view(name, _get(name, root), root, _passwords(), digests=False)


def set_cache(name: str, info: dict | None, root: Path | None = None) -> dict:
    """Record the cache pack uploaded for a source ({"path", "sha256", "size", "commit"}; "saved" is set to now when
    it is not given), or forget it (None). ValueError: no such source, or a record that is not one."""
    root = _root(root)
    rec = None
    if info is not None:
        rec = _cache_record(info)
        if rec is None:
            raise ValueError("That is not a saved cache record.")
        rec.setdefault("saved", time.time())
    with _lock:
        sources = _sources_for_write(root)
        entry = sources.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"There is no Hugging Face zip called {name}.")
        if rec is None:
            entry.pop("cache", None)
        else:
            entry["cache"] = rec
        _save_sources(root, sources)
    return _view(name, _get(name, root), root, _passwords(), digests=False)


# ---------------------------------------------------------------- safe unzip (rulz_agent.UNZIP_PROGRAM has a copy)
# --- copy begins (keep the copy in scripts/vast/rulz_agent.py the same) ---

class ZipRefused(ValueError):
    """A zip that cannot be unpacked; the message is safe to show. kind: zip, password, disk, cancelled, aes, 7z."""

    def __init__(self, message, kind="zip"):
        super().__init__(message)
        self.kind = kind


AES_METHOD = 99
MACOSX = "__MACOSX"
WIN_RESERVED = {"con", "prn", "aux", "nul"} | {"com%d" % i for i in range(1, 10)} | {"lpt%d" % i for i in range(1, 10)}
DISK_MARGIN = 256 * 1024 * 1024
EXTRACT_BLOCK = 1024 * 1024


def member_parts(name, windows=None):
    """The parts of a zip entry's path, [] for one to skip, or ZipRefused for one that could leave the folder."""
    windows = (os.name == "nt") if windows is None else windows
    shown = repr(name[:80])
    if "\0" in name:
        raise ZipRefused("The zip holds a file name with a NUL character (%s): nothing was unpacked." % shown)
    norm = name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ZipRefused("The zip holds an absolute path (%s): nothing was unpacked." % shown)
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    for p in parts:
        if p == "..":
            raise ZipRefused("The zip holds a path that leads out of its folder (%s): nothing was unpacked." % shown)
        if ":" in p or any(ord(c) < 32 for c in p):
            raise ZipRefused("The zip holds a file name that is not allowed (%s): nothing was unpacked." % shown)
        if windows and (p.split(".")[0].strip().lower() in WIN_RESERVED or p.endswith((" ", "."))
                        or any(c in '<>"|?*' for c in p)):
            raise ZipRefused("The zip holds a file name Windows cannot use (%s): nothing was unpacked." % shown)
    return parts


def plan_members(infos, windows=None):
    """[(info, parts, is_dir)] of the entries to write: __MACOSX skipped, a single top folder (dotfiles and __MACOSX
    not counted) stripped. ZipRefused for any entry that is not allowed (checked before anything is written)."""
    rows = []
    for info in infos:
        parts = member_parts(info.filename, windows)
        if not parts or parts[0] == MACOSX:
            continue
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise ZipRefused("The zip holds a symbolic link (%r): nothing was unpacked." % info.filename[:80])
        is_dir = info.filename.endswith(("/", "\\")) or mode == 0o040000
        rows.append((info, parts, is_dir))
    tops = set(parts[0] for _, parts, _ in rows if not parts[0].startswith("."))
    if len(tops) == 1:
        top = tops.pop()
        under = [(i, parts, d) for i, parts, d in rows if parts[0] == top]
        if under and all(len(parts) > 1 or d for _, parts, d in under):
            rows = [(i, parts[1:] if parts[0] == top else parts, d) for i, parts, d in rows
                    if not (parts[0] == top and len(parts) == 1)]
    return rows


def open_zip(path):
    """pyzipper's AESZipFile (AES and ZipCrypto) when it is installed, else the standard library's ZipFile."""
    try:
        import pyzipper
        return pyzipper.AESZipFile(path)
    except ImportError:
        return zipfile.ZipFile(path)


def needs_aes(path):
    """True when the zip has AES entries and pyzipper is not installed (the standard library cannot read them)."""
    try:
        import pyzipper  # noqa: F401
        return False
    except ImportError:
        pass
    if is_7z(path):
        return False
    with zipfile.ZipFile(path) as zf:
        return any(i.compress_type == AES_METHOD for i in zf.infolist())


def extract_zip(zip_path, stage, password=None, progress=None, cancel=None, windows=None):
    """Unpack zip_path into the new folder `stage` (it must not exist; its parent must). Every entry is checked before
    anything is written; then the uncompressed size against the free disk; then file by file in 1 MB blocks,
    progress(done_bytes, total_bytes), cancel() -> True stops it. On any failure `stage` is removed and ZipRefused is
    raised (a wrong password: kind "password"). Returns {"files", "bytes"}."""
    stage = str(stage)
    pwd = password.encode("utf-8") if password else None
    try:
        zf = open_zip(zip_path)
    except Exception as e:  # the standard library and pyzipper each have their own BadZipFile
        raise ZipRefused("The file is not a readable zip (%s)." % type(e).__name__)
    made = encrypted = False
    try:
        with zf:
            rows = plan_members(zf.infolist(), windows)
            files = [(i, p) for i, p, d in rows if not d]
            total = sum(i.file_size for i, _ in files)
            encrypted = any(i.flag_bits & 1 for i, _ in files)
            if encrypted and not pwd:
                raise ZipRefused("The zip is password-protected: enter its password.", "password")
            if any(i.compress_type == AES_METHOD for i, _ in files) and zf.__class__ is zipfile.ZipFile:
                raise ZipRefused("The zip uses AES encryption, which needs the pyzipper package (pip install "
                                 "pyzipper).", "aes")
            parent = os.path.dirname(os.path.abspath(stage))
            free = shutil.disk_usage(parent).free
            if total + DISK_MARGIN + total // 50 > free:
                raise ZipRefused("There is not enough disk to unpack it: %.1f GB unpacked, %.1f GB free."
                                 % (total / 1e9, free / 1e9), "disk")
            os.mkdir(stage)
            made = True
            done, touched = 0, time.time()
            for info, parts, is_dir in rows:
                if cancel is not None and cancel():
                    raise ZipRefused("Cancelled.", "cancelled")
                target = os.path.join(stage, *parts)
                if is_dir:
                    os.makedirs(target, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info, pwd=pwd) as src, open(target, "wb") as out:
                    while True:
                        block = src.read(EXTRACT_BLOCK)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(done, total)
                        if cancel is not None and cancel():
                            raise ZipRefused("Cancelled.", "cancelled")
                        if time.time() - touched > 60:  # a stage folder untouched for hours counts as left over
                            touched = time.time()
                            os.utime(stage)
            return {"files": len(files), "bytes": done}
    except ZipRefused:
        if made:
            shutil.rmtree(stage, ignore_errors=True)
        raise
    except BaseException as e:
        if made:
            shutil.rmtree(stage, ignore_errors=True)
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        text = str(e)
        if isinstance(e, RuntimeError) and "password" in text.lower():
            if "required" in text.lower():
                raise ZipRefused("The zip is password-protected: enter its password.", "password")
            raise ZipRefused("The password is wrong.", "password")
        if isinstance(e, (zipfile.BadZipFile, zlib.error, EOFError)) or type(e).__name__ in ("BadZipFile", "BadZipfile"):
            if encrypted:
                raise ZipRefused("The password is wrong, or the zip is damaged (its check failed).", "password")
            raise ZipRefused("The zip is damaged (%s)." % type(e).__name__)
        if isinstance(e, NotImplementedError):
            raise ZipRefused("The zip uses a compression or encryption this program cannot read.")
        if isinstance(e, OSError):
            kind = "disk" if getattr(e, "errno", None) == errno.ENOSPC else "zip"
            raise ZipRefused("A file could not be written (%s)." % (e.strerror or type(e).__name__), kind)
        raise ZipRefused("The zip could not be unpacked (%s)." % type(e).__name__)


# 7z archives (py7zr): the same rules as extract_zip. py7zr writes nothing to disk itself: each file's bytes come to a
# writer of ours (its `factory`), which writes them to the file's checked place in the stage folder.

SEVEN_MAGIC = b"7z\xbc\xaf\x27\x1c"


def is_7z(path):
    """True for a 7z archive (by its first bytes, whatever the file's name)."""
    try:
        with open(path, "rb") as f:
            return f.read(len(SEVEN_MAGIC)) == SEVEN_MAGIC
    except OSError:
        return False


def needs_py7zr(path):
    """True when path is a 7z archive and py7zr is not installed."""
    if not is_7z(path):
        return False
    try:
        import py7zr  # noqa: F401
        return False
    except ImportError:
        return True


class _Member(object):
    """A 7z entry in the shape plan_members reads (filename, external_attr) plus its size and py7zr's own name."""

    def __init__(self, entry, key):
        self.filename = entry.filename
        self.file_size = 0 if entry.is_directory else int(entry.uncompressed or 0)
        mode = 0o040000 if entry.is_directory else 0o100000
        if entry.is_symlink or getattr(entry, "is_junction", False):
            mode = 0o120000
        self.external_attr = mode << 16
        self.key = key


def _seven_key(name):
    """The name py7zr hands its writer factory for an entry (extracting with no path): its own sanitized form."""
    from py7zr.helpers import get_sanitized_output_path
    return get_sanitized_output_path(name, None).as_posix()


def extract_7z(path, stage, password=None, progress=None, cancel=None, windows=None):
    """extract_zip's contract for a 7z archive (py7zr): every entry is checked before anything is written (the same
    names refused, symbolic links refused, a single top folder stripped, __MACOSX skipped), then the disk; each file is
    written to its checked place in 1 MB blocks with progress and cancel; afterwards every planned file must be there at
    its size. On any failure `stage` is removed and ZipRefused is raised (a wrong password: kind "password")."""
    stage = str(stage)
    try:
        import py7zr
        from py7zr.io import Py7zIO, WriterFactory
    except ImportError:
        raise ZipRefused("The archive is a 7z file, which needs the py7zr package (pip install py7zr).", "7z")
    pwd = password or None
    made = encrypted = False
    fh, opened = None, []  # the archive, and the files being written
    try:
        fh = open(path, "rb")  # a file object: py7zr then unpacks in this thread, so our exceptions reach us
        try:
            zf = py7zr.SevenZipFile(fh, password=pwd)
        except py7zr.exceptions.PasswordRequired:
            raise ZipRefused("The 7z archive is password-protected: enter its password.", "password")
        except Exception as e:
            if pwd:  # names encrypted too: a wrong password shows here
                raise ZipRefused("The password is wrong, or the 7z archive is damaged (%s)." % type(e).__name__,
                                 "password")
            raise ZipRefused("The file is not a readable 7z archive (%s)." % type(e).__name__)
        with zf:
            encrypted = bool(getattr(zf, "password_protected", False))
            members, keys = [], set()
            for entry in zf.files:
                if getattr(entry, "is_socket", False):
                    raise ZipRefused("The archive holds a special file (%r): nothing was unpacked."
                                     % entry.filename[:80])
                member_parts(entry.filename, windows)  # its own message first, before py7zr's check of the name
                try:
                    key = _seven_key(entry.filename)
                except Exception:
                    raise ZipRefused("The archive holds a path that is not allowed (%r): nothing was unpacked."
                                     % entry.filename[:80])
                if key in keys and not entry.is_directory:
                    raise ZipRefused("The archive holds the same file name twice (%r): nothing was unpacked."
                                     % entry.filename[:80])
                keys.add(key)
                members.append(_Member(entry, key))
            rows = plan_members(members, windows)
            files = [(i, p) for i, p, d in rows if not d]
            places = dict((i.key, (os.path.join(stage, *p), i.file_size)) for i, p in files)
            total = sum(i.file_size for i, _ in files)
            if encrypted and not pwd:
                raise ZipRefused("The 7z archive is password-protected: enter its password.", "password")
            parent = os.path.dirname(os.path.abspath(stage))
            free = shutil.disk_usage(parent).free
            if total + DISK_MARGIN + total // 50 > free:
                raise ZipRefused("There is not enough disk to unpack it: %.1f GB unpacked, %.1f GB free."
                                 % (total / 1e9, free / 1e9), "disk")
            os.mkdir(stage)
            made = True
            for info, parts, is_dir in rows:
                if is_dir:
                    os.makedirs(os.path.join(stage, *parts), exist_ok=True)
            count = {"done": 0, "touched": time.time()}

            class Writer(Py7zIO):
                """One file's bytes: to its place (None: an entry that is skipped, its bytes dropped)."""

                def __init__(self, place):
                    self.place, self.written, self.out = place, 0, None
                    if place is not None:
                        os.makedirs(os.path.dirname(place[0]), exist_ok=True)
                        self.out = open(place[0], "wb")
                        opened.append(self.out)

                def write(self, data):
                    n = len(data)
                    self.written += n
                    if self.out is not None:
                        if self.written > self.place[1]:
                            raise ZipRefused("The archive is damaged (a file came out larger than it says).")
                        self.out.write(data)
                        count["done"] += n
                        if progress is not None:
                            progress(count["done"], total)
                    if cancel is not None and cancel():
                        raise ZipRefused("Cancelled.", "cancelled")
                    if time.time() - count["touched"] > 60:  # a stage folder untouched for hours counts as left over
                        count["touched"] = time.time()
                        os.utime(stage)
                    return n

                def read(self, size=None):
                    return b""

                def seek(self, offset, whence=0):
                    return 0

                def flush(self):
                    pass

                def size(self):
                    return self.written

                def close(self):
                    if self.out is not None and not self.out.closed:
                        self.out.close()

            class Factory(WriterFactory):
                def create(self, filename):
                    for f in opened:  # py7zr writes the files one after another: the earlier ones are done
                        if not f.closed:
                            f.close()
                    return Writer(places.get(filename))

            zf.extractall(factory=Factory())
            for f in opened:
                f.close()
            for target, size in places.values():
                if not os.path.isfile(target):
                    if size:
                        raise ZipRefused("The archive is damaged (a file did not come out of it).")
                    open(target, "wb").close()  # an empty file: py7zr may have nothing to write for it
                elif os.path.getsize(target) != size:
                    raise ZipRefused("The archive is damaged (a file came out of another size).")
            if progress is not None:
                progress(total, total)
            return {"files": len(files), "bytes": count["done"]}
    except ZipRefused:
        _close_all(fh, opened)
        if made:
            _remove(stage)
        raise
    except BaseException as e:
        _close_all(fh, opened)
        if made:
            _remove(stage)
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        name = type(e).__name__
        if name == "PasswordRequired":
            raise ZipRefused("The 7z archive is password-protected: enter its password.", "password")
        if name == "UnsupportedCompressionMethodError":
            raise ZipRefused("The 7z archive uses a compression or filter this program cannot read (7-Zip's LZMA2, "
                             "LZMA, Deflate, BZip2 and AES-256 work).")
        if isinstance(e, OSError):
            kind = "disk" if getattr(e, "errno", None) == errno.ENOSPC else "zip"
            raise ZipRefused("A file could not be written (%s)." % (e.strerror or name), kind)
        if encrypted:
            raise ZipRefused("The password is wrong, or the 7z archive is damaged (%s)." % name, "password")
        raise ZipRefused("The 7z archive is damaged (%s)." % name)
    finally:
        if fh is not None:
            fh.close()


def _close_all(fh, opened):
    for f in list(opened or ()) + [fh]:
        try:
            if f is not None:
                f.close()
        except Exception:
            pass


# The system's own unzip for ZipCrypto (Python decrypts it at about 1 MB/s; Info-ZIP's unzip and 7-Zip at disk speed).

STALL = 300.0  # seconds the system unzip may go without output or a growing folder before Python takes over
ZIPCRYPTO_RATE = 1.0e6  # bytes per second: Python decrypting ZipCrypto (measured at about 0.8 MB/s)
SEVEN_ZIP_PLACES = ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")  # environment names of 7-Zip's usual folders


class Fallback(Exception):
    """The system unzip could not be used for this zip: unpack it with Python instead."""


def zip_encryption(path):
    """"aes", "zipcrypto" or "none", from the zip's headers (AES when any entry uses it). ZipRefused for a file that
    is not a readable zip."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
    except Exception as e:
        raise ZipRefused("The file is not a readable zip (%s)." % type(e).__name__)
    if any(i.compress_type == AES_METHOD for i in infos):
        return "aes"
    if any(i.flag_bits & 1 for i in infos):
        return "zipcrypto"
    return "none"


def zipcrypto_only(zip_path):
    """True for a zip with ZipCrypto entries, no AES, only stored or deflated data and no backslash in a name: one
    the system unzip can take."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
    except Exception:
        return False
    return (any(i.flag_bits & 1 for i in infos) and all(i.compress_type in (0, 8) for i in infos)
            and not any("\\" in i.filename for i in infos))


def encrypted_bytes(zip_path):
    """The compressed bytes of the zip's encrypted entries: what Python has to decrypt."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return sum(i.compress_size for i in zf.infolist() if i.flag_bits & 1)
    except Exception:
        return 0


def slow_text(size):
    """What to tell the user when Python has to decrypt `size` bytes of ZipCrypto."""
    seconds = size / ZIPCRYPTO_RATE
    if seconds >= 3600:
        minutes = int(round(seconds / 600.0)) * 10
        took = "%d h %d min" % (minutes // 60, minutes % 60) if minutes % 60 else "%d h" % (minutes // 60)
    elif seconds >= 60:
        took = "%d min" % int(round(seconds / 60.0))
    else:
        took = "under a minute"
    return ("old ZipCrypto encryption, unpacking runs at about 1 MB/s (about %s for %.1f GB); AES-256 zips unpack "
            "about 40x faster" % (took, size / 1e9))


def folder_bytes(folder):
    total = 0
    for base, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


def _remove(folder):
    """shutil.rmtree that also takes read-only files (7-Zip and unzip give a file the zip's read-only flag)."""
    def again(fn, path, _exc):
        try:
            os.chmod(path, 0o700 if os.path.isdir(path) else 0o600)
            fn(path)
        except OSError:
            pass
    if sys.version_info >= (3, 12):
        shutil.rmtree(folder, onexc=again)
    else:
        shutil.rmtree(folder, onerror=again)


def _system_prepare(zip_path, stage):
    """The planned rows and the bytes they hold; Fallback when the whole archive (which the system unzip writes,
    __MACOSX and skipped entries too) does not fit on the disk: Python then writes the planned files only and gives
    the disk verdict."""
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
    rows = plan_members(infos)
    total = sum(i.file_size for i, _, d in rows if not d)
    whole = sum(i.file_size for i in infos if not i.filename.endswith(("/", "\\")))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(stage))).free
    if whole + DISK_MARGIN + whole // 50 > free:
        raise Fallback()
    return rows, total


def _system_place(rows, raw, stage, total, progress):
    """Each planned file that the system unzip wrote into raw, checked (a regular file of its size) and moved to its
    place in stage. Fallback when one is missing or not a regular file (it names its files differently)."""
    files = 0
    for info, parts, is_dir in rows:
        target = os.path.join(stage, *parts)
        if is_dir:
            os.makedirs(target, exist_ok=True)
            continue
        src = os.path.join(raw, *member_parts(info.filename))
        if os.path.islink(src) or not os.path.isfile(src):
            raise Fallback()
        if os.path.getsize(src) != info.file_size:
            raise ZipRefused("The zip is damaged (a file came out of another size).")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.replace(src, target)
        try:  # as Python's route leaves it: writable (a later unpack, delete or caption edit must not fail)
            os.chmod(target, os.stat(target).st_mode | 0o200)
        except OSError:
            pass
        files += 1
    if progress is not None:
        progress(total, total)
    return {"files": files, "bytes": total}


def _echo_off(fd, limit=5.0):
    """Waits until the program on this pseudo-terminal reads a password (echo off), at most `limit` seconds. unzip
    prints its prompt first and then turns echo off, which throws away what was already typed: a password sent in
    between was lost, and unzip waited for it until STALL."""
    import termios
    end = time.time() + limit
    while time.time() < end:
        try:
            if not termios.tcgetattr(fd)[3] & termios.ECHO:
                return
        except termios.error:  # it ended: the next read says so
            return
        time.sleep(0.005)


def system_unzip(zip_path, stage, password, progress=None, unzip="unzip", cancel=None):
    """ZipCrypto through Info-ZIP's unzip (Linux). The password goes to unzip's own prompt through a pseudo-terminal:
    never on a command line, in the environment or on disk. Same rules as extract_zip: every entry is checked first
    (the central directory), then the disk; unzip unpacks into <stage>.raw; each planned file is then checked and moved
    to its place in `stage`. Any failure removes both folders. Fallback (Python unpacks it then, slowly but with the
    final word) when unzip cannot be run, ends with an error of its own, asks for the password again (a wrong one),
    stalls, or names its files differently. cancel() -> True kills it: ZipRefused kind "cancelled"."""
    rows, total = _system_prepare(zip_path, stage)
    import pty
    import select
    raw = stage + ".raw"
    os.mkdir(raw)
    os.mkdir(stage)
    secret = (password or "").encode("utf-8") + b"\n"
    password = None
    try:
        try:
            pid, fd = pty.fork()
        except OSError:
            raise Fallback()
        if pid == 0:  # the child: unzip, quiet, nothing on its command line but the zip and the folder
            try:
                os.execvp(unzip, [unzip, "-q", "-o", zip_path, "-d", raw])
            finally:
                os._exit(127)
        prompts, wrong, stalled, stopped, seen, last = 0, False, False, False, b"", 0.0
        grown, size_seen = time.time(), -1
        try:
            while True:
                if cancel is not None and cancel():
                    stopped = True
                    os.kill(pid, signal.SIGKILL)
                    break
                ready, _, _ = select.select([fd], [], [], 2.0)
                if ready:
                    try:
                        data = os.read(fd, 4096)
                    except OSError:  # EIO: unzip ended and closed the terminal
                        data = b""
                    if not data:
                        break
                    seen = (seen + data)[-512:]
                    low = seen.lower()
                    if low.rstrip().endswith(b"password:") or low.rstrip().endswith(b"reenter:"):
                        prompts += 1
                        seen = b""
                        if prompts > 1:  # asked again: the password is wrong
                            wrong = True
                            os.kill(pid, signal.SIGKILL)
                            break
                        _echo_off(fd)
                        os.write(fd, secret)
                    grown = time.time()
                if time.time() - last > 10.0:
                    last = time.time()
                    now = folder_bytes(raw)
                    if now != size_seen:
                        size_seen, grown = now, time.time()
                    elif time.time() - grown > STALL:  # waiting for something it was never given
                        stalled = True
                        os.kill(pid, signal.SIGKILL)
                        break
                    if progress is not None:
                        progress(min(now, total), total)
        except BaseException:  # (a progress callback that raised, an interrupt): unzip must not live on, waitpid
            try:  # below would wait for it forever (it may be waiting for the password, or blocked on a full pty)
                os.killpg(pid, signal.SIGKILL)  # pty.fork's child leads its own session and process group
            except OSError:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            raise
        finally:
            secret = b""
            try:
                _, status = os.waitpid(pid, 0)
            finally:
                os.close(fd)
        if stopped:
            raise ZipRefused("Cancelled.", "cancelled")
        code = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else (status >> 8)
        if wrong or stalled or code != 0:  # Python gives the verdict (a wrong password fails its check at once)
            raise Fallback()
        return _system_place(rows, raw, stage, total, progress)
    except BaseException:
        _remove(stage)
        raise
    finally:
        _remove(raw)
        password = None


def seven_zip_unzip(zip_path, stage, password, progress=None, seven="7z", cancel=None):
    """ZipCrypto through 7-Zip (Windows). The password goes to 7-Zip's own prompt on its standard input (a pipe that
    is closed after one line: it cannot ask twice): never on a command line, in the environment or on disk. The same
    discipline as system_unzip: checks first, 7-Zip unpacks into <stage>.raw, each planned file is checked and moved,
    any failure removes both folders, and Fallback (Python gives the verdict) when 7-Zip ends with an error (a wrong
    password: exit code 2), stalls or names its files differently. cancel() -> True kills it."""
    rows, total = _system_prepare(zip_path, stage)
    raw = stage + ".raw"
    os.mkdir(raw)
    os.mkdir(stage)
    secret = (password or "").encode("ascii") + b"\n"
    password = None
    try:
        try:
            proc = subprocess.Popen([seven, "x", "-tzip", "-y", "-bso0", "-bse0", "-bsp0", "-o" + raw, "--", zip_path],
                                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, ValueError):
            raise Fallback()
        stopped = stalled = False
        try:
            try:
                proc.stdin.write(secret)
                proc.stdin.close()
            except OSError:
                pass
            secret = b""
            last, grown, size_seen = 0.0, time.time(), -1
            while proc.poll() is None:
                if cancel is not None and cancel():
                    stopped = True
                    break
                time.sleep(0.5)
                if time.time() - last > 10.0:
                    last = time.time()
                    now = folder_bytes(raw)
                    if now != size_seen:
                        size_seen, grown = now, time.time()
                    elif time.time() - grown > STALL:
                        stalled = True
                        break
                    if progress is not None:
                        progress(min(now, total), total)
        finally:
            secret = b""
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if stopped:
            raise ZipRefused("Cancelled.", "cancelled")
        if stalled or proc.returncode != 0:
            raise Fallback()
        return _system_place(rows, raw, stage, total, progress)
    except BaseException:
        _remove(stage)
        raise
    finally:
        _remove(raw)
        password = None


def fast_unzipper(password):
    """(function, program) of the system unzip this machine has for ZipCrypto, else None: Info-ZIP's unzip where
    there is fork and a pseudo-terminal (Linux, macOS), 7-Zip on Windows for a password of plain ASCII characters
    (the code page 7-Zip reads its standard input in is not known)."""
    if hasattr(os, "fork"):
        unzip = shutil.which("unzip")
        return (system_unzip, unzip) if unzip else None
    if os.name != "nt" or not password or not all(32 <= ord(c) < 127 for c in password):
        return None
    seven = None
    for key in SEVEN_ZIP_PLACES:  # 7-Zip's own install first, then whatever PATH has
        base = os.environ.get(key)
        if base and os.path.isfile(os.path.join(base, "7-Zip", "7z.exe")):
            seven = os.path.join(base, "7-Zip", "7z.exe")
            break
    seven = seven or shutil.which("7z")
    return (seven_zip_unzip, seven) if seven else None


def unpack(zip_path, stage, password=None, progress=None, cancel=None, slow=None):
    """extract_zip's contract, faster for ZipCrypto: the system's own unzip where there is one (fast_unzipper), else
    (or after its Fallback) Python. slow(text) is called once when Python is about to decrypt ZipCrypto (about 1 MB/s),
    with the text to show."""
    zip_path, stage = str(zip_path), str(stage)
    if is_7z(zip_path):
        return extract_7z(zip_path, stage, password, progress=progress, cancel=cancel)
    if password and zipcrypto_only(zip_path):
        tool = fast_unzipper(password)
        if tool is not None:
            try:
                return tool[0](zip_path, stage, password, progress, tool[1], cancel=cancel)
            except Fallback:
                pass
    if password and slow is not None:
        try:
            kind = zip_encryption(zip_path)
        except ZipRefused:
            kind = "none"  # extract_zip says what is wrong with it
        if kind == "zipcrypto":
            slow(slow_text(encrypted_bytes(zip_path)))
    return extract_zip(zip_path, stage, password, progress=progress, cancel=cancel)

# --- copy ends ---


# ---------------------------------------------------------------- download and unpack here

def _report(progress, text: str, frac) -> None:
    if progress is not None:
        try:
            progress(text, frac)
        except Exception:  # noqa: BLE001
            pass


def _cancelled(cancel) -> bool:
    try:
        return bool(cancel and cancel())
    except Exception:  # noqa: BLE001
        return False


def _download(address_fn, part: Path, size: int, sha256: str, label: str, progress, cancel) -> None:
    """GET the signed address into part (resumed when part has some of it), then check size and sha256. The token is
    never sent here: the address is signed. address_fn() gives a fresh address when one expires."""
    h = hashlib.sha256()
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have:
        with open(part, "rb") as f:
            while True:
                block = f.read(8 * BLOCK)
                if not block:
                    break
                h.update(block)
    address = address_fn()
    tries, mark = 0, have
    while have < size:
        if have > mark:  # bytes arrived since the last failure: the count starts again
            tries, mark = 0, have
        if _cancelled(cancel):
            raise ZipRefused("Cancelled.", "cancelled")
        if not _cdn_ok(address):
            raise ValueError("Hugging Face sent the file to a host that is not allowed.")
        request = urllib.request.Request(address, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            response = OPENER(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            code = e.code
            where = (e.headers.get("Location") if e.headers else None) or ""
            e.close()
            tries += 1
            if code in (301, 302, 303, 307, 308) and where and tries <= 8:
                address = urllib.parse.urljoin(address, where)  # a hop on the CDN: checked like the first address
                continue
            if code in (401, 403) and tries <= 4:
                address = address_fn()  # expired: a fresh one
                continue
            raise ValueError(f"The download was refused (HTTP {code}).") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            tries += 1
            if tries > 6:
                raise ValueError(f"The download kept failing ({type(e).__name__}).") from None
            time.sleep(min(30, 2 ** tries))
            continue
        with response:
            status = getattr(response, "status", 200)
            if have and status != 206:  # the server sent the whole file: start again
                have = 0
                h = hashlib.sha256()
                mode = "wb"
            else:
                mode = "ab" if have else "wb"
            try:
                with open(part, mode) as out:
                    while True:
                        block = response.read(BLOCK)
                        if not block:
                            break
                        out.write(block)
                        h.update(block)
                        have += len(block)
                        _report(progress, f"Downloading {label}: {have / 1e6:.0f} / {size / 1e6:.0f} MB",
                                0.7 * min(have, size) / max(1, size))
                        if _cancelled(cancel):
                            raise ZipRefused("Cancelled.", "cancelled")
                        if have > size:
                            break
            except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as e:
                if isinstance(e, OSError) and getattr(e, "errno", None) == errno.ENOSPC:
                    raise ValueError("The disk is full.") from None
                tries += 1
                if tries > 6:
                    raise ValueError(f"The download kept failing ({type(e).__name__}).") from None
                continue
        if have < size:  # the server ended early without an error: a failed try, so it cannot loop for ever
            tries += 1
            if tries > 6:
                raise ValueError("The download kept ending early.")
            time.sleep(min(30, 2 ** tries))
    if have != size or h.hexdigest() != sha256:
        try:
            part.unlink()
        except OSError:
            pass
        raise ValueError(f"{label} arrived damaged (its size or checksum differs): try again.")


def _swap_in(stage: Path, folder: Path, aside: Path) -> None:
    """Rename the unpacked stage to folder; an old folder goes aside first and comes back if that fails."""
    def retry(fn):
        for attempt in range(20):
            try:
                return fn()
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.1)
    moved = False
    if folder.exists():
        retry(lambda: os.replace(folder, aside))
        moved = True
    try:
        retry(lambda: os.replace(stage, folder))
    except OSError:
        if moved:
            os.replace(aside, folder)
        raise
    if moved:
        shutil.rmtree(aside, ignore_errors=True)


def fetch_here(name: str, root: Path | None = None, progress=None, cancel=None,
               overwrite_changes: bool = False) -> Path:
    """Download the source's zip and unpack it into datasets/<name> on this machine; when the folder there was
    unpacked from the same sha256 and is unchanged, nothing is downloaded. When its files changed since it was unpacked
    and overwrite_changes is False: ChangedHere (a ValueError), before anything is asked or downloaded.
    progress(text, fraction) like rulztrainer/downloads.py; cancel() -> True stops it. ValueError (wrong password, bad
    zip, no disk, refused by Hugging Face, the same zip already downloading under another name) with a readable
    message; nothing half-unpacked is left in datasets/<name>."""
    root = _root(root)
    mine = (_path_key(root), name)
    with _lock:
        if name in _busy:
            raise ValueError(f"{name} is already being fetched.")
        _busy.add(name)
        _fetching.add(mine)
    try:
        return _fetch(name, root, progress, cancel, overwrite_changes)
    except ZipRefused as e:
        raise ValueError(str(e)) from None
    finally:
        with _lock:
            _busy.discard(name)
            _fetching.discard(mine)


def _tidy(name: str, root: Path) -> None:
    """What an earlier fetch of this name left in datasets/.rulz_incoming when the app was closed while it unpacked:
    its half-unpacked copies go. The dataset it had moved aside (_swap_in) goes back when nothing took its place,
    else it goes too. Called while this name is held, so no fetch of this app uses them."""
    if name.endswith("-old"):  # its copies are named as the folders "<the name without -old>" moved aside: left alone
        return
    try:
        found = [p for p in (root / INCOMING).iterdir() if p.is_dir() and not p.is_symlink()]
    except OSError:
        return
    # (a source without an unpack record was added anew: what was moved aside is of the one removed, and put back it
    # would stand in the way of this fetch as a dataset that did not come from the zip)
    sources = _sources(root)
    aside = [] if f"{name}-old" in sources or not (sources.get(name) or {}).get("unzipped") else \
        [p for p in found if re.fullmatch(re.escape(name) + r"-old-[0-9a-f]{8}", p.name)]
    if aside and not (root / name).exists():
        newest = max(aside, key=lambda p: p.stat().st_mtime)
        try:
            os.replace(newest, root / name)
        except OSError:  # held by another program: the only copy stays where it is
            return
        aside.remove(newest)
    for p in aside + [p for p in found if re.fullmatch(re.escape(name) + r"-[0-9a-f]{8}(\.raw)?", p.name)]:
        shutil.rmtree(p, ignore_errors=True)


def _fetch(name: str, root: Path, progress, cancel, overwrite_changes: bool = False) -> Path:
    entry = _get(name, root)
    folder = root / name
    _tidy(name, root)
    if not overwrite_changes and _changed_here(folder, entry):
        raise ChangedHere(f"{name} has files changed on this PC since it was unzipped; downloading again replaces "
                          "them.")
    label = entry["path"].rsplit("/", 1)[-1]
    _report(progress, f"Asking Hugging Face about {label}...", 0.0)
    remote = check_remote(entry)
    rec = entry.get("unzipped") if isinstance(entry.get("unzipped"), dict) else None
    if folder.is_dir() and rec and rec.get("sha256") == remote["sha256"] and folder_digest(folder) == rec.get("digest"):
        _update(root, name, size=remote["size"], sha256=remote["sha256"], commit=remote["commit"], checked=time.time())
        _report(progress, f"{name} is up to date.", 1.0)
        return folder
    if folder.exists() and not rec:
        raise ValueError(f"There is already a dataset called {name} that did not come from this zip.")
    _update(root, name, size=remote["size"], sha256=remote["sha256"], commit=remote["commit"], checked=time.time())
    size, sha = remote["size"], remote["sha256"]
    incoming = root / INCOMING
    incoming.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(incoming).free
    part = incoming / f"dl-{sha[:16]}.zip.part"
    here = min(size, part.stat().st_size) if part.is_file() else 0  # of a download that broke: it is carried on
    need = size * 2 - here
    if need + DISK_MARGIN > free:
        raise ValueError(f"There is not enough disk: the zip ({size / 1e9:.1f} GB) and its unpacked copy need about "
                         f"{need / 1e9:.1f} GB{' more' if here else ''}, {free / 1e9:.1f} GB are free.")
    key = "zip:" + os.path.normcase(os.path.abspath(part))  # two names of one zip would share the .part file
    with _lock:
        if key in _busy:
            raise ValueError(f"The zip of {name} is already being downloaded for another dataset: try again when that "
                             "is done.")
        _busy.add(key)
    try:
        return _fetch_zip(name, root, entry, remote, part, label, progress, cancel)
    finally:
        with _lock:
            _busy.discard(key)


PIP_TIMEOUT = 900


def _ensure_package(module: str, why: str, progress=None) -> None:
    """Import `module`; an install that predates it gets it once with this Python's pip (as the instance does).
    ValueError saying what to run when that fails."""
    try:
        importlib.import_module(module)
        return
    except ImportError:
        pass
    _report(progress, f"{why}: installing {module} (once)...", 0.75)
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", module], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=PIP_TIMEOUT,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        pass
    importlib.invalidate_caches()
    for loaded in [m for m in sys.modules if m == module or m.startswith(module + ".")]:
        sys.modules.pop(loaded, None)
    try:
        importlib.import_module(module)
    except ImportError:
        raise ValueError(f"{why}, which needs the {module} package, and it could not be installed here. Run "
                         f"install.bat again, or run: \"{sys.executable}\" -m pip install {module}") from None


def ensure_pyzipper(progress=None) -> None:
    """AES zips need pyzipper (requirements.txt; install.bat, and the launcher's update, install it)."""
    _ensure_package("pyzipper", "The zip uses AES encryption", progress)


def ensure_py7zr(progress=None) -> None:
    """7z archives need py7zr (requirements.txt; install.bat, and the launcher's update, install it)."""
    _ensure_package("py7zr", "The archive is a 7z file", progress)


def _fetch_zip(name: str, root: Path, entry: dict, remote: dict, part: Path, label: str, progress, cancel) -> Path:
    """_fetch's download and unpack, while it holds the guard of `part`."""
    folder, incoming = root / name, part.parent
    size, sha = remote["size"], remote["sha256"]
    pinned = dict(entry, revision=remote["commit"])  # a moving branch cannot pair this sha256 with other bytes
    first = [remote["address"]]

    def address():
        if first:
            return first.pop()
        fresh = check_remote(pinned)
        if fresh["sha256"] != sha:
            raise ValueError("The zip on Hugging Face changed while it was downloaded: try again.")
        return fresh["address"]

    try:
        _download(address, part, size, sha, label, progress, cancel)
    except ZipRefused:
        try:
            part.unlink()  # a cancel: the part goes
        except OSError:
            pass
        raise
    try:
        aes = needs_aes(part)
    except Exception:  # noqa: BLE001  (not a readable zip: unpack says so)
        aes = False
    if aes:
        ensure_pyzipper(progress)
    if needs_py7zr(part):
        ensure_py7zr(progress)
    password = password_for(entry["repo_type"], entry["repo_id"], entry["path"])
    stage = incoming / f"{name}-{secrets.token_hex(4)}"
    said = [""]  # an old ZipCrypto zip that Python decrypts: how slow that is, shown with the progress

    def unpacking(done, total):
        _report(progress, f"Unpacking {name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                + (f"; {said[0]}" if said[0] else ""), 0.75 + 0.25 * done / max(1, total))

    def slow(text):
        said[0] = text
        _report(progress, f"{name}: {text}", 0.75)

    _report(progress, f"Unpacking {name}...", 0.75)
    try:
        unpack(part, stage, password, progress=unpacking, cancel=lambda: _cancelled(cancel), slow=slow)
    except ZipRefused as e:
        if e.kind == "cancelled":
            try:
                part.unlink()
            except OSError:
                pass
        raise
    finally:
        password = None
    try:
        (stage / UPLOAD_MARK).write_text(f"hfzip:{sha}", encoding="utf-8")
        _swap_in(stage, folder, incoming / f"{name}-old-{secrets.token_hex(4)}")
    except OSError as e:
        shutil.rmtree(stage, ignore_errors=True)
        raise ValueError(f"The unpacked dataset could not be moved into place ({e.strerror or type(e).__name__}): "
                         "is a file of it open?") from None
    _update(root, name, unzipped={"sha256": sha, "commit": remote["commit"], "digest": folder_digest(folder),
                                  "at": time.time()})
    try:
        part.unlink()
    except OSError:
        pass
    _report(progress, f"{name} is ready.", 1.0)
    return folder
