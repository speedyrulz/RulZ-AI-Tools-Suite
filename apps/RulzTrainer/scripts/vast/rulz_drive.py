#!/usr/bin/env python3
"""Google Drive for the Fleet's downloads (docs/fleet-drive-contract.md, sections 2 and 3) and for files that go to a
rental (docs/drive-to-rentals-contract.md, sections 2 and 4): the sign-in, the folders, an upload session for each file,
what Google says it holds, and the temporary copy a rental downloads. A run's files go straight from the rented machine
to Drive, and a kept file straight from Drive to the machine; this module is the part on this PC.

What the callers use:

- Drive(path): one connection to the user's Drive; every program on this PC shares its file (~/.rulztrainer/
  google_drive.json). set_client, sign_in, disconnect and status are the settings; begin, confirm, remove and room the
  files; put and get move a file between this PC and Drive, marked lists the kept ones.
- Drive.lend(entry): the only way a file is shared. lent_address builds the address, lent_address_ok knows its form;
  sweep_lent deletes copies that were left behind, lent names those that are there.
- hash_files, send_file and send_small: `drive-hash`, `drive-put` and `drive-state` of rulz_agent.py on an instance (a
  rulz_remote.Remote), driven from here.
- problem(entry, seen): whether what Google holds is the file of a record.
- DriveError: everything that goes wrong, with a kind and a text that is safe to show.

A rented machine belongs to a stranger. It gets one of two things: the address of an upload session, which can write one
new file and nothing else, or the address of a copy of one file, which is deleted when the download ends. Its answers
are data: checked for shape, never repeated in a text, never proof. That a file is on Drive is only ever said by Google,
asked by this PC with its own token.

The refresh token and the client secret are in the file and go only to Google's token and revoke addresses; access
tokens, session addresses and the ids of lent copies are in memory only. None of them is logged, returned by status(),
or part of a text or a repr. Errors are raised `from None`, because urllib's hold the address and the headers. No
redirect is ever followed: urllib would send the Authorization header along.

Standard library only at the top level: the daemon, the WebUI and the probe (drive_probe.py) import it."""
from __future__ import annotations

import atexit
import base64
import calendar
import contextlib
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

CONFIG = Path.home() / ".rulztrainer" / "google_drive.json"  # tests point this elsewhere
SCOPE = "https://www.googleapis.com/auth/drive.file"  # only files this app made
ROOT_NAME = "RulZ AI Trainer"  # the app's folder in My Drive
ROOT_MARK = {"rulz": "trainer-root"}  # on that folder (appProperties: seen by this app only), so it is found again
FOLDER = "application/vnd.google-apps.folder"
SIGN_IN_LIMIT = 300.0  # seconds the listener of one sign-in lives
TIMEOUT = 60  # seconds for one answer of Google
TRIES = 3  # for one call: a dropped connection, a 5xx or "too many requests" is asked again
ANSWER_MAX = 32 * 1024 * 1024
FOLDER_CHECK = 300.0  # seconds a folder seen in Drive counts as still there
LOCK_WAIT = 120.0  # seconds to wait for another program that is making folders
PAGE = 1000  # files per page of a listing: Google's most
PAGES = 200
SIZE_MAX = 5120 * 1024 ** 3  # Google's largest file
CHECKSUM_WAIT = 60.0  # seconds Google may take to say a new file's checksum
CALL_TIMEOUT = 120  # seconds for drive-put and drive-state over ssh
HASH_TIMEOUT = 3600  # seconds for drive-hash: it reads every byte of the files
SSH_FAILED = (255, 124)  # rulz_remote's SSH_FAILED and TIMED_OUT
MAX_DROPS = 10  # unanswered calls in a row before an upload gives the instance up
MAX_SESSIONS = 4  # upload sessions for one file in one call
MAX_STARTS = 12  # drive-put calls for one file in one call
SLOWEST = 100_000  # bytes a second: an upload slower than this over its whole length is given up (after QUIET more)
QUIET = 2400.0  # seconds without a byte more before this PC stops waiting (the instance itself stops after 1800)
SMALL_FILES, SMALL_BYTES = 50, 64 * 1024 * 1024  # files, and their bytes, that send_small takes in one go
LENT_NAME = "Lent"  # the folder, below the app's, of the copies that rentals download
LENT = "lent"  # the mark (appProperties "rulz") of such a copy: only a file that has it is ever swept
LENT_AT = "https://drive.usercontent.google.com/download"
LEND_LEAST, LEND_MOST = 15 * 60, 12 * 3600  # seconds a copy may be there: for a small file, and for any
LEND_SPEED = 2_000_000  # bytes a second a rental is given time for
OPEN_WAIT = 30.0  # seconds Google may take to open a copy to its link
LOOK_TIMEOUT = 15  # seconds for one look at that link
KEPT = ("dataset", "lora", "cache")  # the marks of kept files
PIECE = 8 * 1024 * 1024  # bytes in one PUT of this PC (Google wants a multiple of 256 KiB)
PIECE_TIMEOUT = 600  # seconds for one of them: a slow line
BLOCK = 256 * 1024
MOVE_FAILS = 10  # errors in a row, with nothing more moved between them, before put or get gives up
EXIT_TIMEOUT = 10  # seconds for one answer of Google while the program is ending

ID = re.compile(r"[A-Za-z0-9_-]{8,200}")
SHA = re.compile(r"[0-9a-f]{64}")
FIELDS = "id,name,parents,size,sha256Checksum,trashed,mimeType"  # what _seen reads
WAIT_KINDS = ("signed_out", "quota", "rate", "offline")

QUOTA_WORDS = {"storageQuotaExceeded", "activeItemCreationLimitExceeded"}
RATE_WORDS = {"rateLimitExceeded", "userRateLimitExceeded", "dailyLimitExceeded", "sharingRateLimitExceeded"}
CLIENT_WORDS = {"invalid_client", "unauthorized_client", "deleted_client", "disabled_client"}
# the reason words a text may name: these and no others, because an instance sends one too
KNOWN_WORDS = QUOTA_WORDS | RATE_WORDS | {
    "accessNotConfigured", "appNotAuthorizedToFile", "authError", "badRequest", "domainPolicy", "forbidden",
    "insufficientFilePermissions", "insufficientPermissions", "myDriveHierarchyDepthLimitExceeded", "notFound",
    "numChildrenInNonRootLimitExceeded", "teamDriveFileLimitExceeded"}

AGAIN = "Google no longer accepts the sign-in: connect Google Drive again."
NOT_CONNECTED = "Google Drive is not connected."
DAMAGED = ("The Google Drive settings of this PC are damaged, so the sign-in cannot be used or ended here. "
           "Delete google_drive.json in the folder .rulztrainer of your user folder, then set up Google Drive again. "
           "To end the earlier sign-in, remove the app's access in your Google Account.")


class DriveError(Exception):
    """Something that could not be done; the message is safe to show (no token, no address, nothing an instance said).

    kind, from Google: signed_out (connect again), quota (Drive is full), rate (too many requests), offline (no usable
    answer), gone (a file or folder is not there, or in the trash), refused. The first four are "Google could not take
    it now" (waits is true) and come only from this PC's own calls: an instance that claims a full Drive is "instance".
    kind, from a transfer: changed (the file is no longer the one that was hashed: hash it again), instance (the upload
    failed there, or its answers cannot be used), ssh (it could not be reached), cancelled.
    kind "local": this PC's own settings (a client that is not one, a file that cannot be written).
    kind "lent": the sign-in was not ended, because copies that rentals may download could not be deleted first; names
    has their names (none when Google could not even say which there are). kind "expired": a lend's time is over.
    conflict: Google already has a file with that id (HTTP 409)."""

    def __init__(self, kind: str, message: str, conflict: bool = False, names=()):
        super().__init__(message)
        self.kind, self.message, self.conflict, self.names = kind, message, conflict, list(names)

    @property
    def waits(self) -> bool:
        return self.kind in WAIT_KINDS


class Google(NamedTuple):
    """Where Google is. Tests give a local server; nothing else does."""
    sign_in: str = "https://accounts.google.com/o/oauth2/v2/auth"
    token: str = "https://oauth2.googleapis.com/token"
    revoke: str = "https://oauth2.googleapis.com/revoke"
    api: str = "https://www.googleapis.com/drive/v3"
    upload: str = "https://www.googleapis.com/upload/drive/v3/files"
    lent: str = LENT_AT  # (only for this PC's own look: a rental always gets lent_address)


# ---------------------------------------------------------------- the file with the sign-in

def _make_folder(folder: Path) -> None:
    """The folder and those above it, owner-only where this call made them."""
    missing = []
    probe = folder
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    folder.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        for made in missing:
            try:
                os.chmod(made, 0o700)
            except OSError:
                pass


def write_secret(path: Path, text: str) -> None:
    """Write `text` to `path` whole and owner-only (rulztrainer.app.keystores.write_secret, which this module cannot
    import: a new 0600 file beside it, then replaced over it; a link is written through)."""
    target = Path(os.path.realpath(Path(path)))
    _make_folder(target.parent)
    tmp = target.with_name(f".{target.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        for attempt in range(40):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:  # Windows: another program is reading the file, gone in a moment
                if os.name != "nt" or attempt == 39:
                    raise
                time.sleep(0.025)
        if os.name != "nt":
            os.chmod(target, 0o600)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


class _Lock:
    """An OS lock on a file, held by one holder on this PC at a time (threads and other programs alike)."""

    def __init__(self, path: Path, wait: float):
        self.path, self.wait, self.file = path, wait, None

    def _take(self) -> bool:
        f = open(self.path, "a+b")  # noqa: SIM115
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self.file = f
        return True

    def __enter__(self):
        end = time.monotonic() + self.wait
        try:
            _make_folder(self.path.parent)
            while not self._take():
                if time.monotonic() > end:
                    raise DriveError("rate", "Another program on this PC is busy with Google Drive: try again.")
                time.sleep(0.05)
        except OSError:
            raise DriveError("local", "The Google Drive settings of this PC cannot be written.") from None
        return self

    def __exit__(self, *exc):
        self.file.close()  # releases the lock
        self.file = None


# ---------------------------------------------------------------- the programs of this PC

def _windows_process(pid: int) -> tuple[bool, str]:
    """_process on Windows, where os.kill(pid, 0) would press Ctrl+C."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() != 87, ""  # ERROR_INVALID_PARAMETER: no such process; else one of another user
    try:
        code, times = wintypes.DWORD(), [wintypes.FILETIME() for _ in range(4)]
        if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != 259:  # STILL_ACTIVE
            return False, ""
        if not kernel.GetProcessTimes(handle, *map(ctypes.byref, times)):
            return True, ""
        return True, str(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def _process(pid: int) -> tuple[bool, str]:
    """Whether a process with this pid runs, and when it started: a word that is only ever compared, "" when it cannot
    be told. The system's own number and not psutil's time, so that a program without psutil says the same as one with
    it, and a clock that is set does not change it. In doubt it runs."""
    if not 0 < pid < 1 << 31:
        return False, ""
    if os.name == "nt":
        try:
            return _windows_process(pid)
        except (OSError, AttributeError, ValueError):
            return True, ""
    if os.path.isdir("/proc/self"):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
            return fields[0] not in ("Z", "X"), fields[19]
        except (FileNotFoundError, ProcessLookupError):
            return False, ""
        except (OSError, IndexError):
            return True, ""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, ""
    except OSError:
        pass
    try:
        import psutil

        return True, str(int(psutil.Process(pid).create_time()))
    except Exception:  # noqa: BLE001 - not there, or it cannot tell
        return True, ""


def _runs(pid: str, began: str) -> bool:
    """Whether the program of a lend's marks still runs: its pid, and its start where both are known (pids are used
    again). Marks that name no pid: true, their `until` ends it."""
    if not re.fullmatch(r"[0-9]{1,10}", pid):
        return True
    alive, start = _process(int(pid))
    return alive and (not start or not began or start == began)


# ---------------------------------------------------------------- names, records, answers

def path_parts(path) -> tuple[str, ...]:
    """The parts of a posix path below the app's folder. The names come from an instance: a path that could mean
    another place, a control character or a name longer than 255 characters is refused."""
    parts = tuple(path.split("/")) if isinstance(path, str) else ()
    ok = 0 < len(parts) <= 30 and all(p.strip() and p not in (".", "..") and len(p) <= 255 for p in parts)
    if ok and "\\" not in path and not any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) < 0xE000 for c in path):
        return parts
    raise DriveError("refused", "A file's name cannot be used in Google Drive.")


def _word(raw: bytes) -> str:
    """Google's reason word in an error answer, when it is one this module knows."""
    try:
        word = json.loads(raw.decode("utf-8"))["error"]["errors"][0]["reason"]
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        return ""
    return word if isinstance(word, str) and word in KNOWN_WORDS else ""


def _json(raw: bytes) -> dict | None:
    try:
        data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _seen(data) -> dict | None:
    """A file of an answer of Google: {"id", "name", "parent", "size", "sha256", "trashed", "folder"}. size and sha256
    are None when Google did not say them; trashed is true unless Google said it is not."""
    if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not ID.fullmatch(data["id"]):
        return None
    size, sha, parents = data.get("size"), data.get("sha256Checksum"), data.get("parents")
    sha = sha.lower() if isinstance(sha, str) else ""
    return {"id": data["id"], "name": data.get("name") if isinstance(data.get("name"), str) else "",
            "parent": parents[0] if isinstance(parents, list) and len(parents) == 1 and isinstance(parents[0], str) else "",
            "size": int(size) if isinstance(size, str) and re.fullmatch(r"[0-9]{1,19}", size) else None,
            "sha256": sha if SHA.fullmatch(sha) else None, "trashed": data.get("trashed") is not False,
            "folder": data.get("mimeType") == FOLDER}


def problem(entry: dict, seen: dict | None) -> str:
    """Whether what Google holds (one value of Drive.confirm) is the file of a record ({"id", "name", "parent", "size",
    "sha256"}): "" when all of it is the same and it is not in the trash. Else "missing" (Google has no such file),
    "trashed", "moved" (another name or folder), "unsure" (the checksum is not there yet) or "differs" (other bytes)."""
    if seen is None or seen["id"] != entry["id"]:
        return "missing"
    if seen["trashed"]:
        return "trashed"
    if seen["name"] != entry["name"] or seen["parent"] != entry["parent"] or seen["folder"]:
        return "moved"
    if seen["size"] is not None and seen["size"] != entry["size"]:
        return "differs"
    if seen["size"] is None or seen["sha256"] is None:
        return "unsure"
    return "" if seen["sha256"] == entry["sha256"] else "differs"


def _marks(row) -> dict[str, str]:
    """The appProperties of a file of an answer of Google (only this app sees and sets them)."""
    found = row.get("appProperties") if isinstance(row, dict) else None
    return {k: v for k, v in found.items() if isinstance(v, str)} if isinstance(found, dict) else {}


def _entry(entry) -> dict:
    """The record of a file, only its five keys; DriveError when one cannot be used."""
    row = {k: entry.get(k) for k in ("id", "name", "parent", "size", "sha256")} if isinstance(entry, dict) else {}
    if (not row or not all(isinstance(row[k], str) for k in ("id", "name", "parent", "sha256"))
            or not _whole(row["size"]) or not ID.fullmatch(row["id"]) or not SHA.fullmatch(row["sha256"])):
        raise DriveError("refused", "The record of a file in Google Drive cannot be used.")
    return row


def _when(text) -> int | None:
    """Seconds since the epoch of Google's "2026-12-26T10:11:12.345Z", or None."""
    try:
        return calendar.timegm(time.strptime(text[:19], "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return None


def lent_address(fid: str) -> str:
    """The address a rental downloads a lent copy from: the one place where it is built. As good as the file while the
    copy is shared, so it goes to the rental and nowhere else."""
    if not isinstance(fid, str) or not ID.fullmatch(fid):
        raise DriveError("refused", "That is not a Google Drive file id.")
    return f"{LENT_AT}?id={fid}&export=download&confirm=t"  # (confirm: without it a large file is a warning page)


def lent_address_ok(url) -> bool:
    """Whether url is such an address: exactly the form of lent_address, port 443 allowed; nothing else at Google."""
    return isinstance(url, str) and bool(re.fullmatch(
        r"https://drive\.usercontent\.google\.com(:443)?/download"
        r"\?id=[A-Za-z0-9_-]{8,200}&export=download&confirm=t", url))


def lend_seconds(size: int) -> int:
    """How long a file of that size is lent at most: 15 minutes and its bytes at 2 MB/s, 12 hours for any."""
    return min(LEND_MOST, LEND_LEAST + -(-size // LEND_SPEED))


def _gigabytes(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{size / 1e6:.1f} MB"


class Upload:
    """A begun upload: a file Google does not have yet. id, name, parent (a folder id), size and sha256 are for the
    record; address is the upload session, for the instance only, and never shown."""
    __slots__ = ("id", "name", "parent", "size", "sha256", "address")

    def __init__(self, id: str, name: str, parent: str, size: int, sha256: str, address: str):
        self.id, self.name, self.parent, self.size, self.sha256 = id, name, parent, size, sha256
        self.address = address

    def __repr__(self) -> str:
        return f"<Upload {self.id}>"

    def entry(self) -> dict:
        """The record of it, without the address."""
        return {"id": self.id, "name": self.name, "parent": self.parent, "size": self.size, "sha256": self.sha256}


# ---------------------------------------------------------------- Google

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def client_from_file(path) -> tuple[str, str]:
    """(client id, client secret) of the JSON file Google lets the user download for an OAuth client of the type
    "Desktop app"."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError:
        raise DriveError("local", "The client file could not be read.") from None
    except (ValueError, RecursionError):
        raise DriveError("local", "That is not the client file Google gives for download (JSON).") from None
    if isinstance(data, dict) and "web" in data:
        raise DriveError("local", 'That client is of the type "Web application": create one of the type "Desktop app".')
    row = data.get("installed") if isinstance(data, dict) else None
    if not isinstance(row, dict):
        raise DriveError("local", "That is not the client file Google gives for download (JSON).")
    return str(row.get("client_id") or ""), str(row.get("client_secret") or "")


class Drive:
    """The user's Google Drive, as far as this app may see it. Safe to use from several threads."""

    def __init__(self, path=None, *, google: Google = Google(), sleep: Callable[[float], None] = time.sleep):
        """path: the file of the sign-in (default CONFIG). google and sleep: tests."""
        self.path = Path(path) if path is not None else CONFIG
        self.google, self.sleep = google, sleep
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._token_lock = threading.Lock()
        self._access: tuple[str, str, float] | None = None  # (the refresh token it came from, access token, its end)
        self._fresh: dict[str, tuple[str, float]] = {}  # folder path -> (id, when it was seen)
        self._signing: SignIn | None = None
        self._swept = False  # copies left by an ended program were looked for (at the first use, and after a sign-in)

    def __repr__(self) -> str:
        return "<Drive>"

    # ------------------------------------------------ the file

    def _read(self) -> dict:
        for attempt in range(20):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("not an object")
                return data
            except PermissionError:  # Windows: it is being replaced right now
                if os.name != "nt" or attempt == 19:
                    raise DriveError("local", "The Google Drive settings of this PC cannot be read.") from None
                time.sleep(0.025)
            except FileNotFoundError:
                return {}
            except OSError:
                raise DriveError("local", "The Google Drive settings of this PC cannot be read.") from None
            except (ValueError, RecursionError):  # never taken for "not connected": that would be written over it
                raise DriveError("local", DAMAGED) from None
        return {}

    def _change(self, change: Callable[[dict], object]) -> None:
        """Read the file, change(data), write it back, with no other program between; change() returning False: leave
        it as it is."""
        with _Lock(self.path.with_name("google_drive.lock"), 30.0):
            data = self._read()
            if change(data) is False:
                return
            try:
                write_secret(self.path, json.dumps(data, indent=1))
            except OSError:
                raise DriveError("local", "The Google Drive settings of this PC cannot be written.") from None

    @staticmethod
    def _signed(data: dict) -> tuple[str, str, str] | None:
        values = tuple(data.get(k) for k in ("client_id", "client_secret", "refresh_token"))
        return values if all(isinstance(v, str) and v for v in values) else None

    # ------------------------------------------------ settings

    def set_client(self, client_id: str, client_secret: str, leave: bool = False) -> None:
        """Keep the user's own OAuth client (type "Desktop app"). Another client than before ends the sign-in made with
        the earlier one, and that one's lent copies first, as disconnect does (leave: see there)."""
        client_id, client_secret = str(client_id).strip(), str(client_secret).strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{6,200}\.apps\.googleusercontent\.com", client_id):
            raise DriveError("local", "That is not a client ID: one ends in .apps.googleusercontent.com.")
        if not re.fullmatch(r"[!-~]{8,200}", client_secret):
            raise DriveError("local", "That is not a client secret.")

        def change(data):
            if data.get("client_id") != client_id:
                for key in ("refresh_token", "folders", "again", "account"):
                    data.pop(key, None)
            data.update(client_id=client_id, client_secret=client_secret)

        now = self._read()
        with self._ending(leave) if self._signed(now) and now["client_id"] != client_id else contextlib.nullcontext():
            self._change(change)

    def status(self) -> dict:
        """{"state": "off" | "waiting" (a sign-in of this object goes on) | "ready" | "again" (Google ended the
        sign-in), "client": whether a client is kept, "folder_url": the app's folder in the browser, or ""}. Asks
        nothing of Google and holds no secret."""
        data = self._read()
        signing = self._signing
        state = ("waiting" if signing is not None and signing.state == "waiting" else "off" if not self._signed(data)
                 else "again" if data.get("again") else "ready")
        root = self._saved_folders(data).get("", "")
        return {"state": state, "client": bool(data.get("client_id") and data.get("client_secret")),
                "folder_url": f"https://drive.google.com/drive/folders/{root}" if root and self._signed(data) else ""}

    def sign_in(self) -> "SignIn":
        """Start a sign-in: open its .address in a browser on this PC, then .wait(). An earlier one still open is
        ended."""
        if self._signing is not None:
            self._signing.close()
        data = self._read()
        if not data.get("client_id") or not data.get("client_secret"):
            raise DriveError("local", "Google Drive needs your client ID and secret first.")
        self._signing = SignIn(self, str(data["client_id"]), str(data["client_secret"]))
        return self._signing

    def disconnect(self, leave: bool = False) -> bool:
        """End the sign-in: the refresh token is withdrawn at Google and forgotten here, whether Google could be asked
        or not (the answer: whether it was). The client is kept; no kept file in Drive is touched.

        Every lent copy is deleted first, because nobody could do it afterwards. When that cannot be done nothing is
        changed: DriveError "lent". leave: the user's second, explicit choice, to go on with those copies still
        shared."""
        if self._signing is not None:
            self._signing.close()
        signed, told = self._signed(self._read()), False

        def change(data):
            for key in ("refresh_token", "folders", "again", "account"):
                data.pop(key, None)

        with self._ending(leave) if signed else contextlib.nullcontext():
            self._change(change)
        self._access, self._fresh, self._swept = None, {}, False
        if signed:
            try:
                told = self._form(self.google.revoke, {"token": signed[2]})[0] == 200
            except DriveError:
                pass
        return told

    # ------------------------------------------------ talking to Google

    def _http(self, method: str, url: str, headers: dict, body,
              timeout: float | None = None) -> tuple[int, dict, bytes]:
        """One request: (status, headers in small letters, body). DriveError "offline" when there was no answer. body:
        bytes, None, or the blocks of a piece whose length is in the headers."""
        if timeout is None:
            timeout = EXIT_TIMEOUT if _EXIT.is_set() else TIMEOUT
        try:
            request = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                answer = self._opener.open(request, timeout=timeout)
            except urllib.error.HTTPError as e:
                answer = e
            with answer:
                raw = answer.read(ANSWER_MAX + 1)
                if len(raw) > ANSWER_MAX:
                    raise DriveError("offline", "Google's answer could not be used.")
                return answer.status, {k.lower(): v for k, v in answer.headers.items()}, raw
        except (OSError, http.client.HTTPException, ValueError) as e:
            why = type(getattr(e, "reason", None) or e).__name__
            raise DriveError("offline", f"Google could not be reached ({why}).") from None

    def _again(self, once: Callable[[], tuple[int, dict, bytes]]) -> tuple[int, dict, bytes]:
        """once() until it gets a plain answer: a dropped connection, a 5xx and "too many requests" are asked again."""
        for attempt in range(TRIES):
            last = attempt == TRIES - 1 or _EXIT.is_set()
            try:
                status, head, raw = once()
            except DriveError as e:
                if e.kind != "offline" or last:
                    raise
            else:
                passing = self._passing(status, raw)
                if passing is None:
                    return status, head, raw
                if last:
                    raise passing
            self.sleep(2 ** attempt + secrets.randbelow(1000) / 1000)
        raise AssertionError("unreachable")

    @staticmethod
    def _passing(status: int, raw: bytes) -> DriveError | None:
        """The error of an answer that may be another one in a moment, else None."""
        if status == 429 or (status == 403 and _word(raw) in RATE_WORDS):
            return DriveError("rate", "Google asks for fewer requests: try again later.")
        if status >= 500 or status == 408:
            return DriveError("offline", f"Google has a problem now (HTTP {status}).")
        return None

    @staticmethod
    def _refused(status: int, raw: bytes) -> DriveError:
        """The error of any other answer that is not a good one."""
        word = _word(raw)
        if status == 401:
            return DriveError("signed_out", AGAIN)
        if status in (404, 410):
            return DriveError("gone", "Google Drive has no such file or folder.")
        if word in QUOTA_WORDS:
            return DriveError("quota", "Google Drive is full.")
        if word == "accessNotConfigured":
            return DriveError("refused", "The Google Drive API is not turned on in your Google project.")
        return DriveError("refused", f"Google refused it (HTTP {status}{', ' + word if word else ''}).", status == 409)

    def _form(self, url: str, fields: dict) -> tuple[int, dict]:
        """POST to the token or revoke address: (status, the answer's object)."""
        body = urllib.parse.urlencode(fields).encode("ascii")
        status, _, raw = self._again(lambda: self._http("POST", url, {
            "Content-Type": "application/x-www-form-urlencoded"}, body))
        return status, _json(raw) or {}

    def _token_error(self, status: int, answer: dict) -> DriveError:
        word = answer.get("error")
        if word == "invalid_grant":
            return DriveError("signed_out", AGAIN)
        if word in CLIENT_WORDS:
            return DriveError("signed_out", "Google does not know the client ID and secret any more: check them and "
                                            "connect Google Drive again.")
        if word in ("admin_policy_enforced", "org_internal"):
            return DriveError("refused", "The Google account's organization does not allow this app.")
        return DriveError("refused", f"Google refused the sign-in (HTTP {status}).")

    def token(self, not_this: str = "") -> str:
        """An access token, for this PC's own calls to Google: never written down, shown or sent anywhere else.
        not_this: one Google has just refused."""
        with self._token_lock:
            signed = self._signed(self._read())  # each time: another program may have signed in anew, or out
            if signed is None:
                raise DriveError("signed_out", NOT_CONNECTED)
            client_id, client_secret, refresh = signed
            if self._access and self._access[0] == refresh and self._access[1] != not_this \
                    and time.monotonic() < self._access[2]:
                return self._access[1]
            self._access = None
            status, answer = self._form(self.google.token, {
                "client_id": client_id, "client_secret": client_secret, "refresh_token": refresh,
                "grant_type": "refresh_token"})
            if status != 200:
                error = self._token_error(status, answer)
                if error.kind == "signed_out":
                    self._mark_again(refresh)
                raise error
            return self._keep_access(refresh, answer)

    def _keep_access(self, refresh: str, answer: dict) -> str:
        access, lives = answer.get("access_token"), answer.get("expires_in")
        if not isinstance(access, str) or not re.fullmatch(r"[!-~]{1,8192}", access):
            raise DriveError("offline", "Google's answer could not be used.")
        lives = lives if isinstance(lives, int) and not isinstance(lives, bool) else 0
        self._access = (refresh, access, time.monotonic() + max(0, min(lives, 86400) - 120))
        return access

    def _mark_again(self, refresh: str) -> None:
        """Keep that Google ended this sign-in, for status() in every program; not when a newer one is there."""
        def change(data):
            if data.get("refresh_token") != refresh or data.get("again"):
                return False
            data["again"] = True

        try:
            self._change(change)
        except DriveError:
            pass

    def call(self, method: str, url: str, query: dict | None = None, body: dict | None = None,
             headers: dict | None = None) -> tuple[dict, dict]:
        """One call of the Drive API with this PC's token: (the answer's object, its headers). For this module and the
        probe. url: below google.api or google.upload. DriveError by Google's status and reason word."""
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        data = json.dumps(body).encode("ascii") if body is not None else (b"" if method == "POST" else None)
        used = bad = ""

        def once():
            nonlocal used
            used = self.token(not_this=bad)
            head = {"Authorization": f"Bearer {used}", **(headers or {})}
            if body is not None:
                head["Content-Type"] = "application/json; charset=UTF-8"
            return self._http(method, url, head, data)

        status, head, raw = self._again(once)
        if status == 401:  # ended early: once more with a new one
            bad = used
            status, head, raw = self._again(once)
        if 200 <= status < 300:
            answer = _json(raw)
            if answer is None:
                raise DriveError("offline", "Google's answer could not be used.")
            self._sweep_once()
            return answer, head
        raise self._refused(status, raw)

    # ------------------------------------------------ folders

    @staticmethod
    def _saved_folders(data: dict) -> dict[str, str]:
        rows = data.get("folders")
        return {k: v for k, v in rows.items() if isinstance(v, str) and ID.fullmatch(v)} if isinstance(rows, dict) else {}

    def new_ids(self, count: int) -> list[str]:
        """File ids Google keeps for this account (files.generateIds), all of them different."""
        answer, _ = self.call("GET", f"{self.google.api}/files/generateIds", {"count": count, "space": "drive",
                                                                              "fields": "ids"})
        ids = answer.get("ids")
        if (not isinstance(ids, list) or not all(isinstance(i, str) and ID.fullmatch(i) for i in ids[:count])
                or len(set(ids[:count])) != count):
            raise DriveError("offline", "Google's answer could not be used.")
        return ids[:count]

    def new_id(self) -> str:
        """One file id Google keeps for this account."""
        return self.new_ids(1)[0]

    def make_folder(self, name: str, parent: str = "", marks: dict | None = None) -> str:
        """A new folder's id. The id is asked for first, so a call that is asked twice makes one folder."""
        fid = self.new_id()
        row = {"id": fid, "name": name, "mimeType": FOLDER, **({"parents": [parent]} if parent else {}),
               **({"appProperties": marks} if marks else {})}
        try:
            self.call("POST", f"{self.google.api}/files", {"fields": "id"}, row)
        except DriveError as e:
            if not e.conflict:  # (the first try had made it)
                raise
        return fid

    def _find_folder(self, name: str, parent: str) -> str:
        """The id of the app's folder of that name in parent (parent "": the app's own folder), or "". One made before
        a new sign-in, or by another PC, is used again."""
        quoted = name.replace("\\", "\\\\").replace("'", "\\'")
        where = f"'{parent}' in parents" if parent else " and ".join(
            f"appProperties has {{ key='{k}' and value='{v}' }}" for k, v in ROOT_MARK.items())
        answer, _ = self.call("GET", f"{self.google.api}/files", {
            "q": f"name = '{quoted}' and mimeType = '{FOLDER}' and trashed = false and {where}" if parent else
                 f"mimeType = '{FOLDER}' and trashed = false and {where}",
            "orderBy": "createdTime", "pageSize": 10, "fields": "files(id,name,parents,mimeType,trashed)"})
        for row in answer.get("files") if isinstance(answer.get("files"), list) else []:
            seen = _seen(row)
            if seen and seen["folder"] and not seen["trashed"] and (not parent or (seen["name"], seen["parent"])
                                                                    == (name, parent)):
                return seen["id"]
        return ""

    def folder(self, path: str = "") -> str:
        """The id of a folder below the app's folder ("" is that folder), made where it is missing. An id kept from
        before is looked at first: a folder in the trash, or deleted, is made again, and all below it."""
        parts = path_parts(path) if path else ()
        keys = ["/".join(parts[:i]) for i in range(len(parts) + 1)]
        now = time.monotonic()
        fresh = [self._fresh.get(k) for k in keys]
        if all(f and now - f[1] < FOLDER_CHECK for f in fresh):
            return fresh[-1][0]
        with _Lock(self.path.with_name("google_drive.folders.lock"), LOCK_WAIT):
            saved = self._saved_folders(self._read())
            parent = ""
            for key, name in zip(keys, (ROOT_NAME, *parts)):
                known = self._fresh.get(key)
                fid = saved.get(key, "")
                if not (known and fid == known[0] and time.monotonic() - known[1] < FOLDER_CHECK):
                    seen = self._get(fid) if fid else None
                    if seen is None or seen["trashed"] or not seen["folder"]:
                        fid = self._find_folder(name, parent) or self.make_folder(
                            name, parent, ROOT_MARK if not key else None)
                        below = f"{key}/" if key else ""
                        saved = {k: v for k, v in saved.items() if k != key and not k.startswith(below)}
                        saved[key] = fid
                        self._fresh = {k: v for k, v in self._fresh.items() if k in saved and saved[k] == v[0]}
                        self._change(lambda data: data.update(folders=dict(saved)))
                    self._fresh[key] = (fid, time.monotonic())
                parent = fid
            return parent

    # ------------------------------------------------ files

    def address_ok(self, address) -> bool:
        """An upload session's address: at Google's upload address (https, that host), nowhere else."""
        if not isinstance(address, str) or not re.fullmatch(r"[!-~]{1,8192}", address):
            return False
        ours = urllib.parse.urlsplit(self.google.upload)
        try:
            parts = urllib.parse.urlsplit(address)
            port = parts.port
        except ValueError:
            return False
        default = 443 if ours.scheme == "https" else 80
        return (parts.scheme == ours.scheme and (parts.hostname or "").lower() == ours.hostname
                and (port or default) == (ours.port or default) and "@" not in parts.netloc and not parts.fragment
                and (parts.path == ours.path or parts.path.startswith(ours.path + "/"))
                and not any(bad in parts.path for bad in ("\\", "%", "//", "..")))

    def open_session(self, fid: str, name: str, parent: str, size: int, marks: dict | None = None) -> str:
        """The address of a new upload session for a file with that id (asked for first with new_id)."""
        row = {"id": fid, "name": name, "parents": [parent], **({"appProperties": marks} if marks else {})}
        _, head = self.call("POST", self.google.upload, {"uploadType": "resumable"}, row,
                            {"X-Upload-Content-Length": str(size)})
        address = head.get("location")
        if not self.address_ok(address):
            raise DriveError("offline", "Google's answer could not be used.")
        return address

    @staticmethod
    def _kept_marks(marks) -> dict[str, str]:
        """The marks of a kept file, checked. Never LENT: the sweep deletes what has that."""
        if (not isinstance(marks, dict) or set(marks) != {"rulz", "uid"} or marks["rulz"] not in KEPT
                or not isinstance(marks["uid"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", marks["uid"])):
            raise DriveError("refused", "The marks of a file for Google Drive cannot be used.")
        return dict(marks)

    def begin(self, path: str, size: int, sha256: str, marks: dict | None = None, fid: str = "") -> Upload:
        """An upload session for one new file at path below the app's folder (<instance>/<job>/<path below the job>):
        always a new file with an id asked for first, also when one of that name is there. Nothing is in Drive until all
        of its bytes are. Keep .entry() before .address leaves this PC. marks: {"rulz": one of KEPT, "uid"} for a file
        that the library keeps; marked() finds it by them. fid: an id of new_ids() that nothing else uses."""
        parts = path_parts(path)
        marks = self._kept_marks(marks) if marks is not None else None
        if type(size) is not int or not 0 <= size <= SIZE_MAX or not SHA.fullmatch(str(sha256)):
            raise DriveError("refused", "A file's size or checksum cannot be used.")
        for attempt in range(2):
            parent = self.folder("/".join(parts[:-1]))
            fid = fid or self.new_id()
            try:
                address = self.open_session(fid, parts[-1], parent, size, marks)
                return Upload(fid, parts[-1], parent, size, sha256, address)
            except DriveError as e:
                if e.kind != "gone" or attempt:
                    raise
                self._fresh = {}  # the folder was deleted since it was looked at
        raise AssertionError("unreachable")

    def _row(self, fid: str, more: str = "") -> dict | None:
        """Google's answer about one id, asked now, or None when it has no such file. more: ",<field>"."""
        try:
            answer, _ = self.call("GET", f"{self.google.api}/files/{urllib.parse.quote(fid, safe='')}", {
                "fields": FIELDS + more})
        except DriveError as e:
            if e.kind == "gone":
                return None
            raise
        seen = _seen(answer)
        if seen is None or seen["id"] != fid:
            raise DriveError("offline", "Google's answer could not be used.")
        return answer

    def _get(self, fid: str) -> dict | None:
        row = self._row(fid)
        return None if row is None else _seen(row)

    def _rows(self, query: str, more: str = "") -> Iterator[dict]:
        """The rows of a listing that are files, page by page."""
        page = ""
        for _ in range(PAGES):
            answer, _ = self.call("GET", f"{self.google.api}/files", {
                "q": query, "pageSize": PAGE, **({"pageToken": page} if page else {}),
                "fields": f"nextPageToken,files({FIELDS}{more})"})
            rows = answer.get("files")
            yield from (row for row in (rows if isinstance(rows, list) else []) if _seen(row))
            page = answer.get("nextPageToken")
            if not isinstance(page, str) or not page:
                break

    def _list(self, folder: str) -> dict[str, dict]:
        """The files directly in a folder, those in the trash too: {id: file}."""
        return {row["id"]: _seen(row) for row in self._rows(f"'{folder}' in parents")}

    def confirm(self, ids, folder: str | None = None) -> dict[str, dict | None]:
        """What Google holds under each of these ids, asked now: {id: None (no such file) or {"id", "name", "parent",
        "size", "sha256", "trashed", "folder"}}; problem() compares it with a record. folder: the id of the folder most
        of them are in; it is listed once, and only a file that is not in the listing is asked for on its own, so None
        is always Google's answer about that one id. DriveError when Google cannot be asked: never "not there"."""
        ids = list(dict.fromkeys(ids))
        if not all(isinstance(i, str) and ID.fullmatch(i) for i in [*ids, *([folder] if folder else [])]):
            raise DriveError("refused", "That is not a Google Drive file id.")
        listed = {}
        if folder and len(ids) > 1:
            try:
                listed = self._list(folder)
            except DriveError as e:
                if e.kind != "gone":
                    raise
        out = {i: listed.get(i) or self._get(i) for i in ids}
        if any(seen and seen["trashed"] for seen in out.values()):
            self._fresh = {}  # perhaps with its folder: the folders are looked at again before the next upload
        return out

    def remove(self, fid: str, name: str, parent: str) -> bool:
        """Delete one file for good (the trash would still fill the Drive), after Google's answer shows that name and
        parent. False: it was not there any more. Refused: another name or folder, and a folder (Google deletes all
        below one)."""
        seen = self.confirm([fid])[fid]
        if seen is None:
            return False
        if seen["folder"] or (seen["name"], seen["parent"]) != (name, parent):
            raise DriveError("refused", "The file in Google Drive was renamed or moved: it was not deleted.")
        try:
            self.call("DELETE", f"{self.google.api}/files/{fid}")
        except DriveError as e:
            if e.kind != "gone":
                raise
        return True

    def room(self) -> int | None:
        """The bytes left in the account; None when it has no limit."""
        answer, _ = self.call("GET", f"{self.google.api}/about", {"fields": "storageQuota(limit,usage)"})
        quota = answer.get("storageQuota")
        try:
            return None if quota.get("limit") is None else max(0, int(quota["limit"]) - int(quota.get("usage") or 0))
        except (AttributeError, TypeError, ValueError):
            raise DriveError("offline", "Google's answer could not be used.") from None

    def _account(self) -> str:
        """Google's id of the account that this PC is signed in to, as kept in the file; "" when it is not known."""
        found = self._read().get("account")
        return found if isinstance(found, str) else ""

    def _account_of(self, access: str) -> str:
        """The account an access token is for; "" when Google does not say it."""
        try:
            status, _, raw = self._again(lambda: self._http(
                "GET", f"{self.google.api}/about?fields=user(permissionId)", {"Authorization": f"Bearer {access}"}, None))
        except DriveError:
            return ""
        user = (_json(raw) or {}).get("user") if status == 200 else None
        found = user.get("permissionId") if isinstance(user, dict) else None
        return found if isinstance(found, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", found) else ""

    def _known_account(self) -> str:
        """_account(), asked of Google when the sign-in is one from before it was kept. A lend needs it: a copy is only
        ever taken for deleted by the account that has it."""
        found = self._account()
        if found:
            return found
        access = self.token()
        refresh, found = self._read().get("refresh_token"), self._account_of(access)
        if not found:
            raise DriveError("offline", "Google did not say which account this is: try again.")

        def change(data):
            if data.get("refresh_token") != refresh:
                return False
            data["account"] = found

        self._change(change)
        return found

    def _need_room(self, size: int, what: str) -> None:
        left = self.room()
        if left is not None and left < size:
            raise DriveError("quota", f"Google Drive has too little room for {what}: it needs {_gigabytes(size)}, "
                                      f"{_gigabytes(left)} are free.")

    # ------------------------------------------------ kept files, and this PC's own transfers

    def marked(self, kind: str | None = None) -> list[dict]:
        """The files in Drive that begin or put gave marks (kind: one of KEPT, None for all), asked now: their records
        with "marks". Not those in the trash, nor one whose size and checksum Google does not say yet."""
        if kind is not None and kind not in KEPT:
            raise DriveError("refused", "There are no kept files of that kind.")
        kinds = KEPT if kind is None else (kind,)
        where = " or ".join(f"appProperties has {{ key='rulz' and value='{k}' }}" for k in kinds)
        out = {}
        for row in self._rows(f"trashed = false and ({where})", ",appProperties"):
            seen, marks = _seen(row), _marks(row)
            if (marks.get("rulz") in kinds and not seen["trashed"] and not seen["folder"]
                    and seen["size"] is not None and seen["sha256"]):
                out[seen["id"]] = {**_entry(seen), "marks": marks}
        return list(out.values())

    def _pause(self, seconds: float, cancel) -> None:
        """Sleep, but notice a cancel within a second."""
        while seconds > 0:
            _stopped(cancel)
            self.sleep(min(1.0, seconds))
            seconds -= 1.0
        _stopped(cancel)

    def put(self, path, to: str, *, size: int, sha256: str, marks: dict, pending: Callable[[dict], None],
            began: dict | None = None, progress: Callable[[int, int], None] | None = None, cancel=None) -> dict:
        """Upload one file of this PC to `to` below the app's folder, and return its record with "at" once Google has
        confirmed its size and checksum.

        size and sha256: of the file, from its owner; a file that is another one by the time it is read is DriveError
        "changed", and nothing of it is in Drive. marks: see begin. pending(record): called with {"id", "name",
        "parent", "size", "sha256", "began"} before the first byte; it must write the record down, and an error of its
        own ends the call with nothing sent. began: the last such record, after a restart: a file that Google has whole
        is taken, else the upload starts again (the session's address is in memory only). progress(done, total) never
        goes back. cancel: a threading.Event; it is noticed between two blocks. After any error the record of pending
        stays true: hand it in as began."""
        _stopped(cancel)
        marks = self._kept_marks(marks)
        if began and all(began.get(k) == v for k, v in (("size", size), ("sha256", sha256))):
            entry = _entry(began)
            try:
                if _settle(self, entry, self.sleep, patient=False):
                    return {**entry, "at": round(time.time())}
            except DriveError as e:
                if e.kind not in ("gone", "changed"):
                    raise
        with _Source(path, size, sha256) as source:
            self._need_room(size, "this file")
            tell = _forward(progress, size)
            for _ in range(MAX_SESSIONS):
                _stopped(cancel)
                upload = self.begin(to, size, sha256, marks)
                entry = upload.entry()
                pending({**entry, "began": round(time.time())})
                whole = self._send(upload.address, source, tell, cancel)
                if _settle(self, entry, self.sleep, patient=whole):  # (asked after a session that ended, too)
                    tell(size)
                    return {**entry, "at": round(time.time())}
                if whole:
                    raise DriveError("offline", "Google took the file, but does not show it yet: try again.")
        raise DriveError("offline", "Google kept ending the upload early: try again.")

    def _send(self, address: str, source: "_Source", tell: Callable[[int], None], cancel) -> bool:
        """The bytes of source into an upload session: true when Google has them all, false when the session ended.
        After every error Google is asked where it got to."""
        size, at, most, fails, ask = source.size, 0, 0, 0, False
        while True:
            _stopped(cancel)
            trouble = DriveError("offline", "Google did not take the upload: try again.")
            try:
                if ask and size:
                    status, head, raw = self._http("PUT", address, {"Content-Range": f"bytes */{size}",
                                                                    "Content-Length": "0"}, b"")
                else:
                    data = source.read(at, min(PIECE, size - at))
                    most = max(most, at + len(data))
                    head = {"Content-Length": str(len(data)), "Content-Type": "application/octet-stream",
                            **({"Content-Range": f"bytes {at}-{at + len(data) - 1}/{size}"} if size else {})}
                    body = _Blocks(data, at, tell, cancel) if data else b""
                    status, head, raw = self._http("PUT", address, head, body, PIECE_TIMEOUT)
            except DriveError as e:
                if e.kind != "offline":
                    raise
                trouble, ask = e, True
            else:
                if status in (200, 201):
                    return True
                if status in (404, 410):
                    return False
                if status == 308:
                    got = re.fullmatch(r"bytes=0-([0-9]{1,15})", head.get("range") or "")
                    got = int(got.group(1)) + 1 if got else 0
                    if got > most:
                        raise DriveError("offline", "Google's answer could not be used.")
                    ahead, was_asked, at, ask = got > at, ask, got, got >= size
                    if ahead:
                        fails = 0
                    if ahead or was_asked and not ask:
                        continue
                else:
                    trouble, ask = self._passing(status, raw), True
                    if trouble is None:
                        if _word(raw) in QUOTA_WORDS:
                            raise DriveError("quota", "Google Drive is full.")
                        raise DriveError("refused", f"Google refused the upload (HTTP {status}).")
            fails += 1
            if fails > MOVE_FAILS:
                raise trouble
            self._pause(min(60, 2 ** fails), cancel)

    def get(self, entry: dict, path, *, progress: Callable[[int, int], None] | None = None, cancel=None,
            over: bool = True) -> None:
        """Download a kept file to `path` on this PC, with this PC's own sign-in; nothing is shared for it. The bytes go
        to a file of this call's own beside it, <name>.<pid>-<random>.part, which takes the place of `path` once its
        size and checksum are the record's, and is deleted on every other way out. progress and cancel: as for put.
        over False: a file that has come to `path` meanwhile stays as it is (DriveError "local")."""
        entry, path = _entry(entry), Path(path)
        _stopped(cancel)
        found = problem(entry, self._get(entry["id"]))
        if found in ("missing", "trashed"):
            raise DriveError("gone", "The file is no longer in Google Drive.")
        if found == "differs":
            raise DriveError("changed", OTHER_FILE)
        part = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.part")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            _clear_parts(path)
            if shutil.disk_usage(path.parent).free < entry["size"]:
                raise DriveError("local", f"There is too little free space on this PC: the file has "
                                          f"{_gigabytes(entry['size'])}.")
            with open(part, "xb") as f:
                self._fetch(entry, f, _forward(progress, entry["size"]), cancel)
                f.flush()
                os.fsync(f.fileno())
            if over:
                os.replace(part, path)
            elif os.name == "nt":
                os.rename(part, path)  # (refused by Windows when there is a file)
            else:
                os.link(part, path)  # (the same; the .part name goes below)
        except FileExistsError:
            raise DriveError("local", f"Another file called {path.name} came there meanwhile: try again.") from None
        except OSError as e:
            raise DriveError("local", f"The file could not be written on this PC ({type(e).__name__}).") from None
        finally:
            try:
                part.unlink()
            except OSError:
                pass

    def _fetch(self, entry: dict, f, tell: Callable[[int], None], cancel) -> None:
        """The bytes of a file in Drive into f, checked. A dropped connection goes on where it was."""
        size, at, fails, digest, bad = entry["size"], 0, 0, hashlib.sha256(), ""
        while at < size:
            _stopped(cancel)
            used, was = self.token(not_this=bad), at
            status, trouble = 0, DriveError("offline", "Google sent only a part of the file: try again.")
            try:
                with self._media(entry["id"], used, at) as answer:
                    status = answer.status
                    if status not in (200, 206):
                        raw = answer.read(65536)
                        trouble = self._passing(status, raw)
                        if trouble is None and (status != 401 or bad):
                            raise self._refused(status, raw)
                    else:
                        if status == 200 and at:  # from the start again
                            at, digest = 0, hashlib.sha256()
                            f.seek(0)
                            f.truncate()
                        start = (answer.headers.get("Content-Range") or "").split("-")[0]
                        if status == 206 and start != f"bytes {at}":
                            raise DriveError("offline", "Google's answer could not be used.")
                        while data := answer.read(BLOCK):
                            _stopped(cancel)
                            if at + len(data) > size:
                                raise DriveError("changed", OTHER_FILE)
                            _write(f, data)
                            digest.update(data)
                            at += len(data)
                            tell(at)
            except (OSError, http.client.HTTPException) as e:
                trouble = DriveError("offline", f"Google could not be reached ({type(e).__name__}).")
            if status == 401:
                bad = used  # ended early: at once with a new one
                continue
            bad = ""
            if at >= size:
                break
            fails = 1 if at > was else fails + 1
            if fails > MOVE_FAILS:
                raise trouble
            self._pause(min(60, 2 ** fails), cancel)
        if digest.hexdigest() != entry["sha256"]:
            raise DriveError("changed", OTHER_FILE)

    def _media(self, fid: str, token: str, at: int):
        """The open answer to a download of a file from byte `at`, whatever its status."""
        request = urllib.request.Request(f"{self.google.api}/files/{fid}?alt=media", headers={
            "Authorization": f"Bearer {token}", **({"Range": f"bytes={at}-"} if at else {})})
        try:
            return self._opener.open(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            return e

    # ------------------------------------------------ lending a file to a rental

    @contextlib.contextmanager
    def lend(self, entry: dict, seconds: int | None = None) -> Iterator[Callable[[], str]]:
        """Share one kept file for one download, the only way a file is ever shared: with drive.lend(entry) as address.

        address() makes a copy of the file, shares that by link, sees that it opens and returns its address, for the
        rental only. Called again it returns the same address while the copy is there, else that of a new copy. Its
        DriveErrors: "rate" and "offline" may be asked again; "expired": the time is over (lend_seconds, or seconds,
        12 hours at most, counted from here); "quota", "gone", "changed" and the others end the download.

        Leaving the block deletes the copy, on every way out. When Google cannot be asked at that moment, the sweep
        does it, or the end of this program."""
        entry = _entry(entry)
        if not entry["size"]:
            raise DriveError("refused", "An empty file cannot be sent from Google Drive.")
        seconds = lend_seconds(entry["size"]) if seconds is None else int(seconds)
        loan = _Loan(self, entry, min(LEND_MOST, max(1, seconds)))
        try:
            yield loan.address
        finally:
            loan.close()

    def lending(self) -> bool:
        """Whether this program has a lend open, or a copy it could not delete yet: the sweep then belongs in every
        minute. Asks nothing of Google."""
        account = self._account()
        with _LOANS_LOCK:  # (a copy left in an account that was signed out cannot be deleted by asking more often)
            return any(loan.drive.path == self.path and (not loan.left.is_set() or loan.account == account)
                       for loan in _LOANS)

    def lent(self) -> list[dict]:
        """The copies that are in Drive now, oldest first: [{"name", "since" (None when Google does not say it),
        "until", "here" (lent by a program on this PC)}], times in seconds since the epoch."""
        pc = self._this_pc(make=False)
        rows = [{"name": _seen(row)["name"], "since": _when(row.get("createdTime")), "until": _until(marks),
                 "here": bool(pc) and marks.get("pc") == pc} for row, marks in self._lent_rows()]
        return sorted(rows, key=lambda r: (r["since"] or 0, r["until"], r["name"]))

    def lent_of(self, entries) -> set[str]:
        """The ids of these kept files ({"id", "name", ...}, with "sha256" when it is known) that are being lent now: by
        this program, or by another one, whose copies are told by the name and the bytes. One that cannot be told
        apart counts as lent."""
        entries = list(entries)
        with _LOANS_LOCK:
            mine = {loan.entry["id"] for loan in _LOANS if loan.drive.path == self.path and not loan.left.is_set()}
        out = {e["id"] for e in entries if e["id"] in mine}
        if len(out) < len(entries):
            pc = self._this_pc(make=False)
            copies = [_seen(row) for row, marks in self._lent_rows() if not _lend_over(row["id"], marks, pc)]
            out |= {e["id"] for e in entries for c in copies
                    if c["name"] == e["name"] and (not (c["sha256"] and e.get("sha256")) or c["sha256"] == e["sha256"])}
        return out

    def sweep_lent(self) -> int:
        """Delete the copies whose time is over or whose program on this PC has ended, and say how many. Google is the
        only record of them. Another PC's are left alone until their time is over. Every copy is tried before the first
        error is raised."""
        self._swept = True
        pc, count, trouble = self._this_pc(make=False), 0, None
        for row, marks in self._lent_rows():
            if not _lend_over(row["id"], marks, pc):
                continue
            try:
                count += self._delete_lent(row["id"], lambda fid, now: _lend_over(fid, now, pc))
            except DriveError as e:
                trouble = trouble or e
        if trouble:
            raise trouble
        return count

    def _sweep_once(self) -> None:
        """The sweep of this object's first use of Drive, after the first good answer. Its own trouble is no one's: the
        Fleet's loop asks again."""
        if not self._swept:
            self._swept = True
            try:
                self.sweep_lent()
            except DriveError:
                pass

    def _lent_rows(self) -> Iterator[tuple[dict, dict]]:
        """(Google's row, its marks) of every file whose mark is LENT, those in the trash too."""
        for row in self._rows(f"appProperties has {{ key='rulz' and value='{LENT}' }}", ",appProperties,createdTime"):
            marks = _marks(row)
            if marks.get("rulz") == LENT and not _seen(row)["folder"]:
                yield row, marks

    def _delete_lent(self, fid: str, when: Callable[[str, dict], bool] = lambda fid, marks: True) -> bool:
        """Delete one copy for good: only when Google, asked again about this id, says that its mark is LENT, and
        when(fid, its marks). False: it was not there, or is not to be deleted. "Not there" is only believed of the
        account that made the copy: any other one never sees it."""
        account = self._account()
        row = self._row(fid, ",appProperties")
        if row is not None:
            marks = _marks(row)
            if marks.get("rulz") != LENT or _seen(row)["folder"] or not when(fid, marks):
                return False
            try:
                self.call("DELETE", f"{self.google.api}/files/{fid}")
            except DriveError as e:
                if e.kind != "gone":
                    raise
        same = account == self._account()
        with _LOANS_LOCK:
            for loan in list(_LOANS):
                if row is not None or (same and loan.account == account):
                    loan.forget(fid)
        return row is not None

    def _this_pc(self, make: bool = True) -> str:
        """The random id of this PC in the file with the sign-in; made at the first lend ("" before that)."""
        found = self._read().get("pc")
        if isinstance(found, str) and re.fullmatch(r"[0-9a-f]{16}", found):
            return found
        if not make:
            return ""

        def change(data):
            nonlocal found
            found = data.get("pc")
            if isinstance(found, str) and re.fullmatch(r"[0-9a-f]{16}", found):  # another program was first
                return False
            found = data["pc"] = secrets.token_hex(8)

        self._change(change)
        return found

    def _lend_lock(self) -> _Lock:
        """Held while a copy is made, and while the copies are deleted because the sign-in ends: by one program on this
        PC at a time, so that no copy comes into being that nobody could delete any more."""
        return _Lock(self.path.with_name("google_drive.lent.lock"), LOCK_WAIT)

    @contextlib.contextmanager
    def _ending(self, leave: bool) -> Iterator[None]:
        """Around the end of a sign-in: every lent copy is deleted first, else DriveError "lent"; leave: as many as can
        be, and on in any case."""
        with contextlib.ExitStack() as held:
            try:
                held.enter_context(self._lend_lock())
                self._delete_all_lent()
            except DriveError as e:
                if not leave:
                    if e.kind in ("lent", "local"):
                        raise
                    raise DriveError("lent", "It could not be seen whether a file is still shared with a rental: "
                                             f"{e.message}") from None
            yield

    def _delete_all_lent(self) -> None:
        """Delete every copy, a running download's and another PC's too. DriveError "lent" with the names of those that
        are left. A PC that never lent a file does not depend on Google's list here: none of its own can be there."""
        self._swept = True
        account = self._account()
        with _LOANS_LOCK:  # (known by id: a listing may not show a copy that was made a moment ago)
            names = {fid: loan.entry["name"] for loan in _LOANS
                     if loan.drive.path == self.path and loan.account == account for fid in loan.copies}
        left, trouble = [], None
        try:
            names.update({row["id"]: _seen(row)["name"] for row, _ in self._lent_rows()})
        except DriveError as e:
            if names or self._this_pc(make=False):
                trouble = e
        for fid, name in names.items():
            try:
                self._delete_lent(fid)
            except DriveError as e:
                left.append(name)
                trouble = trouble or e
        if left:
            shown = ", ".join(left[:5]) + (f" and {len(left) - 5} more" if len(left) > 5 else "")
            raise DriveError("lent", f"Still shared with a rental by link, and not deleted: {shown}. {trouble.message}",
                             names=left)
        if trouble:
            raise trouble


# ---------------------------------------------------------------- one lend

_LOANS: set["_Loan"] = set()  # the lends of this program that are open, or have a copy that could not be deleted
_LOANS_LOCK = threading.RLock()
_EXIT = threading.Event()  # the program is ending: no new copy, and Google is asked once


def _until(marks: dict) -> int:
    """The end of a lend by its marks; 0 (long over) when they do not say one."""
    text = marks.get("until", "")
    return int(text) if re.fullmatch(r"[0-9]{1,12}", text) else 0


def _lend_over(fid: str, marks: dict, pc: str) -> bool:
    """Whether a copy with these marks is to be swept: past its end (an end later than any lend's was written by a clock
    that was wrong), or lent by a program on this PC (pc: its id) that has ended, or by this one, which no longer knows
    it."""
    now = time.time()
    if not now < _until(marks) <= now + LEND_MOST + 3600:
        return True
    if not pc or marks.get("pc") != pc:
        return False
    pid, began = marks.get("pid", ""), marks.get("began", "")
    if (pid, began) == (str(os.getpid()), _process(os.getpid())[1]):
        with _LOANS_LOCK:
            return not any(fid in loan.copies for loan in _LOANS if not loan.left.is_set())
    return not _runs(pid, began)


class _Loan:
    """One lend: the copy of one file, from the first address() to close(). Safe to use from several threads."""

    def __init__(self, drive: Drive, entry: dict, seconds: int):
        self.drive, self.entry = drive, entry
        self.until, self.deadline = int(time.time()) + seconds, time.monotonic() + seconds
        self.lock = threading.RLock()  # held while a copy is made, opened or deleted
        self.left = threading.Event()  # the block was left
        self.copies: set[str] = set()  # every id that may be a copy in Drive, from before it is asked for
        self.account = ""  # the Google account they are in, from before the first is made
        self.copy, self.shared, self.watched = "", False, False
        with _LOANS_LOCK:
            _LOANS.add(self)

    def __repr__(self) -> str:
        return "<_Loan>"

    def over(self) -> bool:
        return time.time() >= self.until or time.monotonic() >= self.deadline  # (a clock that is set back ends it too)

    def check(self) -> None:
        if self.left.is_set() or _EXIT.is_set():
            raise DriveError("cancelled", "The download from Google Drive is over.")
        if self.over():
            raise DriveError("expired", "The time for this download from Google Drive is over: send it again.")

    def address(self) -> str:
        """See Drive.lend."""
        with self.lock:
            self.check()
            self.same_account()
            if self.copy:
                row = self.drive._row(self.copy)
                if row is None or _seen(row)["trashed"]:
                    self.copy = ""
            if not self.copy:
                self.copy, self.shared = self.make(), False
            self.open()
            self.check()
            return lent_address(self.copy)

    def same_account(self) -> None:
        """DriveError when this PC is no longer signed in to the account that this lend began in."""
        now = self.drive._account()
        if self.account and now != self.account:
            raise DriveError("signed_out", "Google Drive was connected to another account during the download."
                             if now else NOT_CONNECTED)

    def make(self) -> str:
        """A new copy's id: private, marked, and its size and checksum the file's."""
        drive, entry = self.drive, self.entry
        self.clear()  # (what an earlier try left; when that cannot be deleted no other is made)
        if not self.watched:
            threading.Thread(target=self.watch, name="google-drive-lend", daemon=True).start()
            self.watched = True
        drive.token()  # (not connected: said before anything is written on this PC)
        marks = {"rulz": LENT, "until": str(self.until), "pc": drive._this_pc(), "pid": str(os.getpid()),
                 "began": _process(os.getpid())[1]}
        try:
            with drive._lend_lock():  # (no sign-in ends or changes while it is held)
                self.check()
                self.account = self.account or drive._known_account()
                self.same_account()
                drive._need_room(entry["size"], "the temporary copy a rental downloads")
                for attempt in range(2):
                    parent = drive.folder(LENT_NAME)
                    try:
                        fid = self.ask_copy(parent, marks)
                        break
                    except DriveError as e:
                        if e.kind != "gone":
                            raise
                        if attempt:
                            raise DriveError("gone", "The file is no longer in Google Drive.") from None
                        drive._fresh = {}  # perhaps the folder was deleted, not the file
                self.settle(fid, parent, marks)
            return fid
        except BaseException:
            self.clear(quiet=True)
            raise

    def ask_copy(self, parent: str, marks: dict) -> str:
        """files.copy with an id asked for first: a call that is asked twice makes one copy, and one whose answer is
        lost can be deleted."""
        drive, entry = self.drive, self.entry
        fid = drive.new_id()
        self.expect(fid)
        try:
            answer, _ = drive.call("POST", f"{drive.google.api}/files/{entry['id']}/copy", {"fields": "id"}, {
                "id": fid, "name": entry["name"], "parents": [parent], "appProperties": marks})
        except DriveError as e:
            if e.kind == "gone":
                self.forget(fid)
            if not e.conflict:
                raise
            return fid  # (the first try had made it)
        made = answer.get("id")
        if not isinstance(made, str) or not ID.fullmatch(made) or made == entry["id"]:
            raise DriveError("offline", "Google's answer could not be used.")
        self.expect(made)
        return made

    def settle(self, fid: str, parent: str, marks: dict) -> None:
        """Wait until Google shows the copy with its checksum, and see that it is the file and has its marks."""
        want, waited, pause = {**self.entry, "id": fid, "parent": parent}, 0.0, 0.5
        while True:
            row = self.drive._row(fid, ",appProperties")
            found = problem(want, _seen(row) if row else None)
            if row and any(_marks(row).get(k) != v for k, v in marks.items()):
                # without its marks no sweep would find it: deleted by its name and folder, which no kept file has
                self.drive.remove(fid, want["name"], parent)
                raise DriveError("offline", "Google did not mark the temporary copy: it was deleted again.")
            if not found:
                return
            if found == "differs":
                raise DriveError("changed", OTHER_FILE)
            if found in ("trashed", "moved"):
                raise DriveError("offline", "The temporary copy in Google Drive was moved: try again.")
            if waited >= CHECKSUM_WAIT:
                raise DriveError("offline", "Google has not finished the temporary copy yet: try again.")
            self.check()
            self.drive.sleep(pause)
            waited, pause = waited + pause, min(10.0, pause * 2)

    def open(self) -> None:
        """Share the copy by link, and see from this PC that it opens."""
        if self.shared and self.look():
            return
        self.drive.call("POST", f"{self.drive.google.api}/files/{self.copy}/permissions", {"fields": "id"}, {
            "type": "anyone", "role": "reader", "allowFileDiscovery": False})
        self.shared = True
        waited, pause = 0.0, 0.5
        while not self.look():
            if waited >= OPEN_WAIT:
                raise DriveError("rate", "Google does not hand out the file by its link yet: try again later.")
            self.check()
            self.drive.sleep(pause)
            waited, pause = waited + pause, min(5.0, pause * 2)

    def look(self) -> bool:
        """Whether the link gives one byte of a file of the right size, without a sign-in."""
        address = self.drive.google.lent + lent_address(self.copy)[len(LENT_AT):]
        try:
            with self.drive._opener.open(urllib.request.Request(address, headers={"Range": "bytes=0-0"}),
                                         timeout=LOOK_TIMEOUT) as answer:
                return (answer.status == 206
                        and answer.headers.get("Content-Range") == f"bytes 0-0/{self.entry['size']}"
                        and not (answer.headers.get("Content-Type") or "").lower().startswith("text/html"))
        except urllib.error.HTTPError as e:
            e.close()
            return False
        except (OSError, http.client.HTTPException, ValueError):
            return False

    def clear(self, quiet: bool = False) -> bool:
        """Delete what this lend has in Drive: true when nothing is left. quiet: without a DriveError."""
        with _LOANS_LOCK:
            copies, trouble = list(self.copies), None
        for fid in copies:
            try:
                self.same_account()
                self.drive._delete_lent(fid)
                self.same_account()  # (it changed meanwhile: "not there" said nothing)
                self.forget(fid)
            except DriveError as e:
                trouble = e
        if trouble and not quiet:
            raise trouble
        return trouble is None

    def expect(self, fid: str) -> None:
        with _LOANS_LOCK:
            self.copies.add(fid)

    def forget(self, fid: str) -> None:
        """That id is no copy any more. A closed lend without any is off this program's list."""
        with _LOANS_LOCK:
            self.copies.discard(fid)
            if self.left.is_set() and not self.copies:
                _LOANS.discard(self)

    def watch(self) -> None:
        """The hard end: delete the copy when the time is over, also when nobody asks for the address any more. Looked
        at every minute, because a PC that slept does not count the time."""
        while not self.left.wait(min(60.0, max(0.05, self.deadline - time.monotonic()))):
            if self.over():
                with self.lock:
                    if self.clear(quiet=True) and not self.left.is_set():
                        return  # (address() makes no other: the time is over)
                self.left.wait(60)

    def close(self, wait: float = -1) -> None:
        """The block was left: delete the copy. Quiet, because the download's own end is what counts; what cannot be
        deleted stays on this program's list, for the sweep and for the end of the program. wait: seconds to wait for
        another thread's address() (-1: to its end, which now comes soon)."""
        self.left.set()
        held = self.lock.acquire(timeout=wait)
        try:
            self.clear(quiet=True)
        finally:
            if held:
                self.lock.release()
            with _LOANS_LOCK:
                if not self.copies:
                    _LOANS.discard(self)


@atexit.register
def _end_loans() -> None:
    """The program ends normally: threads that are not waited for would leave their copies behind."""
    _EXIT.set()
    with _LOANS_LOCK:
        loans = list(_LOANS)
    for loan in loans:
        loan.close(wait=5.0)


# ---------------------------------------------------------------- this PC's own transfers

OTHER_FILE = "The file in Google Drive is not the one on record."


def _stopped(cancel) -> None:
    """DriveError "cancelled" once the threading.Event is set."""
    _cancelled(cancel.is_set if cancel is not None else None)


def _forward(progress: Callable[[int, int], None] | None, size: int) -> Callable[[int], None]:
    """tell(done) for progress(done, total): only ever forward, a piece that is sent again is not told again."""
    most = -1

    def tell(done: int) -> None:
        nonlocal most
        if done > most:
            most = done
            if progress is not None:
                progress(done, size)

    return tell


def _write(f, data: bytes) -> None:
    """Write to a file on this PC; its trouble is "local", not taken for the connection's."""
    try:
        f.write(data)
    except OSError as e:
        raise DriveError("local", f"The file could not be written on this PC ({type(e).__name__}).") from None


def _clear_parts(path: Path) -> None:
    """Delete the .part files for path that programs left which no longer run."""
    form = re.compile(re.escape(path.name) + r"\.([0-9]{1,10})-[0-9a-f]{8}\.part")
    for found in path.parent.iterdir():
        name = form.fullmatch(found.name)
        if name and not _runs(name.group(1), ""):
            try:
                found.unlink()
            except OSError:
                pass


class _Source:
    """The file of an upload, open once. Its bytes are hashed as they are read the first time, and the last of them are
    only given out when the whole is the file that was hashed before: nothing is in Drive until it has every byte."""

    def __init__(self, path, size: int, sha256: str):
        self.size, self.sha256, self.hashed, self.digest = size, sha256, 0, hashlib.sha256()
        try:
            self.file = open(path, "rb")  # noqa: SIM115
        except OSError as e:
            raise self.unreadable(e) from None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    @staticmethod
    def unreadable(e: OSError) -> DriveError:
        return DriveError("local", f"The file could not be read on this PC ({type(e).__name__}).")

    def read(self, at: int, length: int) -> bytes:
        try:
            self.file.seek(at)
            data = self.file.read(length)
            whole = os.fstat(self.file.fileno()).st_size == self.size
        except OSError as e:
            raise self.unreadable(e) from None
        if at <= self.hashed < at + len(data):
            self.digest.update(data[self.hashed - at:])
            self.hashed = at + len(data)
        if not whole or len(data) != length or (at + length == self.size and self.digest.hexdigest() != self.sha256):
            raise DriveError("changed", "The file changed while it was read.")
        return data


class _Blocks:
    """The body of one PUT, block by block: progress and a cancel do not wait for a whole piece on a slow line."""

    def __init__(self, data: bytes, at: int, tell: Callable[[int], None], cancel):
        self.data, self.at, self.tell, self.cancel = data, at, tell, cancel

    def __iter__(self) -> Iterator[memoryview]:
        view, end = memoryview(self.data), time.monotonic() + PIECE_TIMEOUT
        for start in range(0, len(view), BLOCK):
            _stopped(self.cancel)
            if time.monotonic() > end:
                raise TimeoutError
            self.tell(self.at + start)
            yield view[start:start + BLOCK]


# ---------------------------------------------------------------- the sign-in

class _Listener(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows it would let another program take the port over

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        self.socket.bind(self.server_address)  # (HTTPServer's own also looks up this PC's name, which can take seconds)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]

    def handle_error(self, request, client_address):
        pass  # (the default prints a traceback)


MAY_BE_SHARED = ("Connected. The sign-in before this one was for another Google account, or it cannot be told, and Google no "
                 "longer accepts it. If a rental was downloading from Google Drive when it ended, a temporary copy may "
                 f"still be open to anyone with its link: delete what is in the folder {ROOT_NAME} > {LENT_NAME} in "
                 "that account.")


class SignIn:
    """One sign-in in the user's browser: Google sends the browser back to a listener on 127.0.0.1 that lives for this
    one answer (PKCE S256, a random state). address: Google's page, to open. state: "waiting", "done" or "failed"
    (error: why, safe to show). note: what the user has to know about a sign-in that is done, or "". It ends by itself after SIGN_IN_LIMIT seconds; close() ends it now."""

    def __init__(self, drive: Drive, client_id: str, client_secret: str, limit: float | None = None):
        self.state, self.error, self.note = "waiting", "", ""
        self._drive, self._client = drive, (client_id, client_secret)
        self._limit = SIGN_IN_LIMIT if limit is None else limit
        self._verifier, self._state = secrets.token_urlsafe(64), secrets.token_urlsafe(32)
        self._lock, self._claimed, self._closed = threading.Lock(), False, False
        self._over, self._ended = threading.Event(), threading.Event()
        signing = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 15  # a browser opens connections it may never use

            def do_GET(self):
                signing._answer(self)

            def log_message(self, *args):  # the request line holds the code
                pass

        try:
            self._server = _Listener(("127.0.0.1", 0), Handler)
        except OSError:
            raise DriveError("local", "This PC could not wait for the browser's answer (no free port).") from None
        self._redirect = f"http://127.0.0.1:{self._server.server_port}"
        challenge = base64.urlsafe_b64encode(hashlib.sha256(self._verifier.encode("ascii")).digest()).rstrip(b"=")
        self.address = drive.google.sign_in + "?" + urllib.parse.urlencode({
            "client_id": client_id, "redirect_uri": self._redirect, "response_type": "code", "scope": SCOPE,
            "code_challenge": challenge.decode("ascii"), "code_challenge_method": "S256", "state": self._state,
            "access_type": "offline", "prompt": "consent"})  # consent: Google gives a refresh token each time
        threading.Thread(target=self._run, name="google-drive-sign-in", daemon=True).start()

    def __repr__(self) -> str:
        return f"<SignIn {self.state}>"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _run(self) -> None:
        serving = threading.Thread(target=self._server.serve_forever, args=(0.1,), daemon=True)
        serving.start()
        try:
            if not self._over.wait(self._limit) and self._claimed:
                self._over.wait(TRIES * (TIMEOUT + 5))  # the answer came at the last moment: Google is being asked
        finally:
            self._server.shutdown()
            self._server.server_close()
            self._end("failed", "The sign-in took too long: try again.")
            self._ended.set()

    def _end(self, state: str, error: str = "") -> None:
        with self._lock:
            if self.state == "waiting":
                self.state, self.error = state, error

    def close(self) -> None:
        """End it; the listener is closed when this returns. Nothing changes when it has ended already."""
        with self._lock:
            self._closed = True
        self._end("failed", "The sign-in was cancelled.")
        self._over.set()
        self._ended.wait(10)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the end: true when signed in, false when it is still waiting after timeout seconds. DriveError when
        it failed."""
        if not self._ended.wait(timeout):
            return False
        if self.state != "done":
            raise DriveError("signed_out", self.error)
        return True

    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        parts = urllib.parse.urlsplit(request.path)
        if parts.path != "/" or not parts.query:  # the browser asks for an icon too
            return self._page(request, 404, "Nothing here.")
        query = urllib.parse.parse_qs(parts.query)
        state = query.get("state", [""])[0]
        if not hmac.compare_digest(state.encode("utf-8", "replace"), self._state.encode("ascii")):
            return self._page(request, 400, "This is not the answer to the sign-in RulZ AI Trainer is waiting for.")
        with self._lock:
            if self._claimed or self._closed:
                late = True
            else:
                late, self._claimed = False, True
        if late:
            return self._page(request, 400, "This sign-in is over. Start it again in RulZ AI Trainer.")
        try:
            if query.get("error"):
                raise DriveError("refused", "Access to Google Drive was not allowed in the browser.")
            self._exchange(query.get("code", [""])[0])
            self._end("done")
            self._page(request, 200, f"{self.note or 'RulZ AI Trainer is connected to Google Drive.'} "
                                     "You can close this tab.")
            self._drive._sweep_once()  # copies of a program that ended while nobody was signed in
        except DriveError as e:
            self._end("failed", e.message)
            self._page(request, 200, f"{e.message} You can close this tab.")
        except Exception as e:  # noqa: BLE001 - its text could hold the code
            self._end("failed", f"The sign-in failed ({type(e).__name__}).")
        finally:
            self._over.set()

    def _exchange(self, code: str) -> None:
        """The code for tokens; the refresh token is kept in the file. What is lent in another account is deleted first,
        with the sign-in that can still do it; in the same account the downloads go on."""
        if not code:
            raise DriveError("refused", "Google's answer could not be used.")
        client_id, client_secret = self._client
        status, answer = self._drive._form(self._drive.google.token, {
            "client_id": client_id, "client_secret": client_secret, "code": code, "code_verifier": self._verifier,
            "grant_type": "authorization_code", "redirect_uri": self._redirect})
        if status != 200:
            if answer.get("error") == "invalid_grant":
                raise DriveError("refused", "Google did not accept the sign-in: try again.")
            raise self._drive._token_error(status, answer)
        refresh = answer.get("refresh_token")
        if not isinstance(refresh, str) or not re.fullmatch(r"[!-~]{1,4096}", refresh):
            raise DriveError("refused", "Google gave no lasting sign-in: try again.")
        if SCOPE not in str(answer.get("scope") or "").split():
            raise DriveError("refused", "The box for Google Drive was not ticked in the browser: try again and tick it.")

        drive, access = self._drive, answer.get("access_token")
        account = drive._account_of(access) if isinstance(access, str) and re.fullmatch(r"[!-~]{1,8192}", access) else ""

        def change(data):
            if self._closed or data.get("client_id") != client_id:
                return False
            data.update(client_id=client_id, client_secret=client_secret, refresh_token=refresh, folders={},
                        account=account)
            data.pop("again", None)

        with drive._lend_lock():
            before, note = drive._read(), ""
            signed = drive._signed(before)
            if signed and signed[2] != refresh and not (account and before.get("account") == account):
                try:
                    drive._delete_all_lent()
                except DriveError as e:
                    if not drive._read().get("again"):  # the earlier sign-in still works: it is not given up
                        raise DriveError("lent", "Still connected as before, because a file may be shared with a rental "
                                                 f"from there. {e.message} Try again, or press Disconnect first.") from None
                    note = MAY_BE_SHARED
            drive._change(change)
        if drive._read().get("refresh_token") != refresh:
            raise DriveError("refused", "The sign-in was cancelled.")
        self.note = note
        with self._drive._token_lock:
            self._drive._fresh, self._drive._swept = {}, False
            self._drive._keep_access(refresh, answer)

    def _page(self, request: BaseHTTPRequestHandler, status: int, text: str) -> None:
        """A page of one sentence (one of this module's own: nothing of the request is in it)."""
        body = ("<!doctype html><html lang=en><meta charset=utf-8><title>RulZ AI Trainer</title><p>"
                + text.replace("&", "&amp;").replace("<", "&lt;") + "</p></html>").encode("utf-8")
        try:
            request.send_response(status)
            for name, value in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body))),
                                ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"),
                                ("Content-Security-Policy", "default-src 'none'"), ("Connection", "close")):
                request.send_header(name, value)
            request.end_headers()
            request.wfile.write(body)
            request.close_connection = True
        except OSError:  # the tab was closed
            pass


# ---------------------------------------------------------------- an instance's files to Drive

LIVE = ("starting", "running")
STATES = {"none", "starting", "running", "done", "expired", "refused", "changed", "stalled", "failed", "interrupted"}
UNUSABLE = "The instance's answer is not one this computer can use."


class CachePack(str):
    """As the `job` of hash_files and send_file: not a job but a dataset's name, whose cache pack is meant (the agent's
    --cachepack: the one file cache-pack-state names, nothing else)."""


def _whole(value, most: int = SIZE_MAX) -> bool:
    return type(value) is int and 0 <= value <= most


def _row(data) -> dict:
    """A file of the instance {"path", "size", "mtime", "sha256"}, checked."""
    if (not isinstance(data, dict) or not isinstance(data.get("path"), str) or not _whole(data.get("size"))
            or type(data.get("mtime")) is not int or abs(data["mtime"]) > 1 << 40
            or not isinstance(data.get("sha256"), str) or not SHA.fullmatch(data["sha256"])):
        raise DriveError("instance", UNUSABLE)
    return {k: data[k] for k in ("path", "size", "mtime", "sha256")}


def _cancelled(cancel) -> None:
    if cancel is not None and cancel():
        raise DriveError("cancelled", "Cancelled.")


def _ask(remote, command: str, job: str, config: dict, *, timeout: float, sleep, cancel) -> dict:
    """One agent command's answer. A dropped or hung ssh, and an answer that is none, are asked again (each command can
    be asked twice); a refusal is DriveError "instance", without the instance's text: it can say anything, the address
    it was given too. job: a job's name, or a CachePack. rulz_remote.Unreachable (no such instance, or no way in) is let
    through, as in rulz_files."""
    sent, answered = json.dumps(config).encode("ascii"), False
    whose = ("--cachepack", str(job)) if isinstance(job, CachePack) else (job,)
    for drop in range(MAX_DROPS + 1):
        _cancelled(cancel)
        if drop:
            sleep(min(60, 2 ** drop))
            _cancelled(cancel)
        done = remote.agent(command, *whose, config=sent, timeout=timeout)
        if done.returncode in SSH_FAILED:
            answered = False
            continue
        if done.returncode != 0:
            raise DriveError("instance", f"The instance refused {command}.")
        answered = True
        try:
            data = json.loads((done.stdout or b"").decode("utf-8", "replace"))
        except (ValueError, RecursionError):
            continue
        if not isinstance(data, dict):
            raise DriveError("instance", UNUSABLE)
        return data
    raise DriveError("instance", UNUSABLE) if answered else DriveError("ssh", "The instance could not be reached.")


def hash_files(remote, job: str, paths, *, timeout: float = HASH_TIMEOUT, cancel=None, sleep=time.sleep) -> dict:
    """The size, time and SHA-256 of files of a job on an instance (drive-hash). paths: <job>/<path>, as `files` gives
    them; with a CachePack as job, that pack's own path. Returns {"files": {path: {"path", "size", "mtime", "sha256"}},
    "missing": [paths], "changed": [paths written while they were read]}: every path is in exactly one. For large files
    ask for one or a few at a time."""
    paths = list(dict.fromkeys(paths))
    if not paths:
        return {"files": {}, "missing": [], "changed": []}
    answer = _ask(remote, "drive-hash", job, {"paths": paths}, timeout=timeout, sleep=sleep, cancel=cancel)
    lists = [answer.get(k) for k in ("files", "missing", "changed")]
    if not all(isinstance(rows, list) for rows in lists):
        raise DriveError("instance", UNUSABLE)
    files = [_row(r) for r in lists[0]]
    named = [f["path"] for f in files] + lists[1] + lists[2]
    if not all(isinstance(p, str) for p in named) or sorted(named) != sorted(paths):
        raise DriveError("instance", UNUSABLE)
    return {"files": {f["path"]: f for f in files}, "missing": lists[1], "changed": lists[2]}


def _put_state(data: dict, path: str, size: int) -> dict:
    """drive-put's or drive-state's answer, checked: {"id", "state", "done", "reason"}."""
    fid, state, done = data.get("id"), data.get("state"), data.get("done", 0)
    if (data.get("path") != path or not isinstance(state, str) or state not in STATES or not _whole(done)
            or not (fid is None or isinstance(fid, str))):
        raise DriveError("instance", UNUSABLE)
    reason = data.get("reason")
    return {"id": fid, "state": state, "done": min(done, size),
            "reason": reason if isinstance(reason, str) and reason in KNOWN_WORDS else ""}


def _settle(drive: Drive, entry: dict, sleep, patient: bool) -> bool:
    """Ask Google whether the file of entry is there whole: true, or false when Google does not have it. patient: the
    instance says it is done, so a file that is not there yet is waited for a moment. A checksum that is not there yet
    is waited for (CHECKSUM_WAIT). Other bytes than the hashed ones are removed again: DriveError "changed"."""
    waited, pause = 0.0, 1.0
    while True:
        found = problem(entry, drive.confirm([entry["id"]])[entry["id"]])
        if not found:
            return True
        if found == "missing" and (not patient or waited >= 5):
            return False
        if found == "differs":
            try:
                drive.remove(entry["id"], entry["name"], entry["parent"])
            except DriveError:
                pass  # it stays as a file no record names
            raise DriveError("changed", "What arrived in Google Drive is not the file that was hashed.")
        if found in ("trashed", "moved"):
            raise DriveError("gone", "The new file was moved or put in the trash in Google Drive.")
        if waited >= CHECKSUM_WAIT:
            raise DriveError("offline", "Google has not said the new file's checksum yet.")
        sleep(pause)
        waited, pause = waited + pause, min(10.0, pause * 2)


def _failed(ended: dict) -> DriveError:
    """The error of an upload that ended on the instance as refused, stalled or failed."""
    what = {"refused": "was refused", "stalled": "got no further", "failed": "failed"}[ended["state"]]
    return DriveError("instance", f"The upload on the instance {what}"
                                  f"{' (' + ended['reason'] + ')' if ended['reason'] else ''}.")


def send_file(drive: Drive, remote, job: str, file: dict, to: str, *, pending: Callable[[dict], None],
              began: dict | None = None, progress: Callable[[int, int], None] | None = None, cancel=None,
              sleep=time.sleep, poll: float = 5.0, clock=time.monotonic, marks: dict | None = None) -> dict:
    """Have an instance send one file of a job to Drive, and return its record once Google has confirmed it.

    job: the job's name, or a CachePack: its dataset's cache pack. file: {"path", "size", "mtime", "sha256"} from
    hash_files. to: where it goes below the app's folder (<instance>/<job>/<path below the job>). marks: what the file
    in Drive is marked with, {"rulz": one of KEPT, "uid"} (None: nothing). pending(record): called with {"id", "name",
    "parent", "size", "mtime", "sha256", "began"} before that upload's address leaves this PC; it must write the record
    down, and an error of its own ends the call with nothing sent. A session that ended gets a new one, with a new id,
    and pending again.
    began: the last such record, after a restart: Google is asked about it first, then an upload of it that still goes
    on is followed; one for other bytes than `file` is left to the caller. progress(bytes, size): the instance's word.

    Returns the record with "at" (when it was confirmed). The instance's "done" is only the hint to ask: after every end
    of an upload Google is asked, before anything is sent again. DriveError: see its kinds. Cancelling stops the waiting
    here, not the upload there: the record of pending stays true, and the next call finds what became of it."""
    file = _row(file)
    path, size = file["path"], file["size"]
    ask = {"timeout": CALL_TIMEOUT, "sleep": sleep, "cancel": cancel}

    def look() -> dict:
        return _put_state(_ask(remote, "drive-state", job, {"path": path}, **ask), path, size)

    entry, upload, state = None, None, None
    if began and all(began.get(k) == file[k] for k in ("size", "sha256")) and all(
            isinstance(began.get(k), str) for k in ("id", "name", "parent")):
        entry = dict(began)
        try:
            if _settle(drive, entry, sleep, patient=False):
                return {**entry, "at": round(time.time())}
            state = look()
            if state["id"] == entry["id"] and state["state"] == "done" and _settle(drive, entry, sleep, patient=True):
                return {**entry, "at": round(time.time())}  # it ended between the two questions
        except DriveError as e:
            if e.kind not in ("gone", "changed"):
                raise
        if state is not None and (state["id"] != entry["id"] or state["state"] not in LIVE):
            state = None  # what became of that one is known: a new upload
    sessions, spent = 0, 0.0
    for _ in range(MAX_STARTS):
        if state is None:
            if upload is None:
                if sessions == MAX_SESSIONS:
                    break
                _cancelled(cancel)
                upload = drive.begin(to, size, file["sha256"], marks=marks)
                sessions += 1
                entry = {**upload.entry(), "mtime": file["mtime"], "began": round(time.time())}
                pending(dict(entry))
            state = _put_state(_ask(remote, "drive-put", job, {**file, "id": upload.id, "address": upload.address},
                                    **ask), path, size)
        most, quiet, pause = -1, 0.0, min(poll, 0.5)
        while state["state"] in LIVE:
            if state["done"] > most:
                most, quiet = state["done"], 0.0
            elif quiet > QUIET:
                raise DriveError("instance", "The upload on the instance stands still.")
            if spent > QUIET + size / SLOWEST:  # (a machine may say "one byte more" for ever)
                raise DriveError("instance", "The upload on the instance takes far too long.")
            if progress and state["id"] == entry["id"]:
                progress(state["done"], size)
            sleep(pause)
            asked = clock()
            state = look()
            took = pause + max(0.0, clock() - asked)  # (a slow answer is time too)
            quiet, spent, pause = quiet + took, spent + took, min(poll, pause * 2)
        ended, state = state, None
        if ended["id"] != entry["id"]:  # an upload of this file from before, which no record names: now it is over
            continue
        if _settle(drive, entry, sleep, patient=ended["state"] == "done"):
            if progress:
                progress(size, size)
            return {**entry, "at": round(time.time())}
        if ended["state"] == "done":
            raise DriveError("instance", "The instance says a file is in Google Drive, but it is not there.")
        if ended["state"] == "expired":
            upload = None
        elif ended["state"] == "changed":
            raise DriveError("changed", "The file changed after it was hashed.")
        elif ended["state"] == "refused" and ended["reason"] in QUOTA_WORDS:
            left = drive.room()  # the instance's word is not enough: a full Drive is waited for, a lie is not
            if left is not None and left < size:
                raise DriveError("quota", "Google Drive is full.")
            raise DriveError("instance", "The upload on the instance was refused.")
        elif ended["state"] in ("refused", "stalled", "failed"):
            raise _failed(ended)
        # interrupted or none: its program is gone (a reboot): the same address goes on where Google has got to
    raise DriveError("instance", "The upload on the instance kept ending early.")


def send_small(drive: Drive, remote, job: str, files: list[dict], *, pending: Callable[[dict[str, dict]], None],
               progress: Callable[[int], None] | None = None, cancel=None, sleep=time.sleep, poll: float = 5.0,
               clock=time.monotonic) -> dict[str, dict | DriveError]:
    """Have an instance send several small files of a job to Drive in one go. Google is asked once for their ids and once
    for what it holds of each folder, and the instance gets all addresses in one call: a run has hundreds of samples,
    and a finished rental bills while they are saved. send_file stays the one that settles whatever is not simply done.

    files: {"path", "size", "mtime", "sha256"} from hash_files, with "to" and "marks" as send_file takes them; at most
    SMALL_FILES and SMALL_BYTES, none with a record of an upload that may still go on. pending(records): called once,
    with {path: record as for send_file's pending}, before the first address leaves this PC; it must write all of them
    down, and an error of its own ends the call with nothing sent. progress(bytes): the instance's word.

    Returns {path: the record with "at", only when Google has just said that it holds that file with its name, folder,
    size and checksum; or the DriveError "instance" of an upload that failed there}. Every other file is missing from it
    and nothing is known of it: give it to send_file, with its record of pending (if it got one) as began. DriveError
    when Google or the instance cannot be asked, or cancelled: then no file counts as sent, and the records of pending
    stay true."""
    ask = {"timeout": CALL_TIMEOUT, "sleep": sleep, "cancel": cancel}
    rows, uploads = {f["path"]: _row(f) for f in files}, {}
    _cancelled(cancel)
    ids = drive.new_ids(len(files))
    for f in files:
        _cancelled(cancel)
        row = rows[f["path"]]
        try:
            uploads[f["path"]] = drive.begin(f["to"], row["size"], row["sha256"], marks=f.get("marks"), fid=ids.pop())
        except DriveError as e:
            if e.kind in ("cancelled", "local"):
                raise
            if e.waits:  # those that have a session are sent; send_file meets this again with the next one
                break
            # (else it is about this one file, and for send_file to say)
    if not uploads:
        return {}
    entries = {p: {**up.entry(), "mtime": rows[p]["mtime"], "began": round(time.time())} for p, up in uploads.items()}
    pending({p: dict(e) for p, e in entries.items()})

    def states(answer: dict) -> dict[str, dict]:
        said = answer.get("files")
        if not isinstance(said, list) or len(said) != len(entries) or not all(isinstance(s, dict) for s in said):
            raise DriveError("instance", UNUSABLE)
        return {p: _put_state(s, p, rows[p]["size"]) for p, s in zip(entries, said)}

    trouble, total = None, sum(rows[p]["size"] for p in entries)
    most, quiet, spent, pause = -len(entries) - 1, 0.0, 0.0, min(poll, 0.5)
    try:
        now = states(_ask(remote, "drive-put", job, {"files": [
            {**rows[p], "id": up.id, "address": up.address} for p, up in uploads.items()]}, **ask))
        while True:
            going = [p for p, s in now.items() if s["state"] in LIVE and s["id"] == entries[p]["id"]]
            done = sum(s["done"] for s in now.values())
            if progress:
                progress(done)
            if not going:
                break
            if done - len(going) > most:  # (an empty file has no byte to come)
                most, quiet = done - len(going), 0.0
            elif quiet > QUIET:
                trouble = DriveError("instance", "The upload on the instance stands still.")
                break
            if spent > QUIET + total / SLOWEST:
                trouble = DriveError("instance", "The upload on the instance takes far too long.")
                break
            sleep(pause)
            asked = clock()
            now = states(_ask(remote, "drive-state", job, {"paths": list(entries)}, **ask))
            took = pause + max(0.0, clock() - asked)
            quiet, spent, pause = quiet + took, spent + took, min(poll, pause * 2)
    except DriveError as e:
        if e.kind != "instance":
            raise
        return {}  # it refused one of them, or its answer cannot be used

    folders: dict[str, list[str]] = {}
    for entry in entries.values():
        folders.setdefault(entry["parent"], []).append(entry["id"])
    seen: dict = {}
    for folder, held in folders.items():
        seen.update(drive.confirm(held, folder=folder))
    out: dict[str, dict | DriveError] = {}
    for path, entry in entries.items():
        state = now[path]
        if not problem(entry, seen.get(entry["id"])):
            out[path] = {**entry, "at": round(time.time())}
        elif path in going:
            out[path] = trouble
        elif (state["id"] == entry["id"] and state["state"] in ("refused", "stalled", "failed")
              and state["reason"] not in QUOTA_WORDS):  # (a Drive said to be full is send_file's question to Google)
            out[path] = _failed(state)
    return out
