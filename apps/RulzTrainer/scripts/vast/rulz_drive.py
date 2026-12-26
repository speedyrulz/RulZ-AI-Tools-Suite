#!/usr/bin/env python3
"""Google Drive for the Fleet's downloads (docs/fleet-drive-contract.md, sections 2 and 3): the sign-in, the folders, an
upload session for each file, and what Google says it holds. A run's files go straight from the rented machine to Drive;
this module is the part on this PC.

What the callers use:

- Drive(path): one connection to the user's Drive; every program on this PC shares its file (~/.rulztrainer/
  google_drive.json). set_client, sign_in, disconnect and status are the settings; begin, confirm, remove and room the
  files.
- hash_files and send_file: `drive-hash`, `drive-put` and `drive-state` of rulz_agent.py on an instance (a
  rulz_remote.Remote), driven from here.
- problem(entry, seen): whether what Google holds is the file of a record.
- DriveError: everything that goes wrong, with a kind and a text that is safe to show.

A rented machine belongs to a stranger. It gets one thing: the address of an upload session, which can write one new
file and nothing else. Its answers are data: checked for shape, never repeated in a text, never proof. That a file is on
Drive is only ever said by Google, asked by this PC with its own token.

The refresh token and the client secret are in the file and go only to Google's token and revoke addresses; access
tokens and session addresses are in memory only. None of them is logged, returned by status(), or part of a text or a
repr. Errors are raised `from None`, because urllib's hold the address and the headers. No redirect is ever followed:
urllib would send the Authorization header along.

Standard library only at the top level: the daemon, the WebUI and the probe (drive_probe.py) import it."""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, NamedTuple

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

ID = re.compile(r"[A-Za-z0-9_-]{8,200}")
SHA = re.compile(r"[0-9a-f]{64}")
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


class DriveError(Exception):
    """Something that could not be done; the message is safe to show (no token, no address, nothing an instance said).

    kind, from Google: signed_out (connect again), quota (Drive is full), rate (too many requests), offline (no usable
    answer), gone (a file or folder is not there, or in the trash), refused. The first four are "Google could not take
    it now" (waits is true) and come only from this PC's own calls: an instance that claims a full Drive is "instance".
    kind, from a transfer: changed (the file is no longer the one that was hashed: hash it again), instance (the upload
    failed there, or its answers cannot be used), ssh (it could not be reached), cancelled.
    kind "local": this PC's own settings (a client that is not one, a file that cannot be written).
    conflict: Google already has a file with that id (HTTP 409)."""

    def __init__(self, kind: str, message: str, conflict: bool = False):
        super().__init__(message)
        self.kind, self.message, self.conflict = kind, message, conflict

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

    def __repr__(self) -> str:
        return "<Drive>"

    # ------------------------------------------------ the file

    def _read(self) -> dict:
        for attempt in range(20):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except PermissionError:  # Windows: it is being replaced right now
                if os.name != "nt" or attempt == 19:
                    raise DriveError("local", "The Google Drive settings of this PC cannot be read.") from None
                time.sleep(0.025)
            except FileNotFoundError:
                return {}
            except OSError:
                raise DriveError("local", "The Google Drive settings of this PC cannot be read.") from None
            except (ValueError, RecursionError):
                return {}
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

    def set_client(self, client_id: str, client_secret: str) -> None:
        """Keep the user's own OAuth client (type "Desktop app"). Another client than before ends the sign-in made with
        the earlier one."""
        client_id, client_secret = str(client_id).strip(), str(client_secret).strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{6,200}\.apps\.googleusercontent\.com", client_id):
            raise DriveError("local", "That is not a client ID: one ends in .apps.googleusercontent.com.")
        if not re.fullmatch(r"[!-~]{8,200}", client_secret):
            raise DriveError("local", "That is not a client secret.")

        def change(data):
            if data.get("client_id") != client_id:
                for key in ("refresh_token", "folders", "again"):
                    data.pop(key, None)
            data.update(client_id=client_id, client_secret=client_secret)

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

    def disconnect(self) -> bool:
        """End the sign-in: the refresh token is withdrawn at Google and forgotten here, whether Google could be asked
        or not (the answer: whether it was). The client is kept; no file in Drive is touched."""
        if self._signing is not None:
            self._signing.close()
        signed, told = self._signed(self._read()), False

        def change(data):
            for key in ("refresh_token", "folders", "again"):
                data.pop(key, None)

        self._change(change)
        self._access, self._fresh = None, {}
        if signed:
            try:
                told = self._form(self.google.revoke, {"token": signed[2]})[0] == 200
            except DriveError:
                pass
        return told

    # ------------------------------------------------ talking to Google

    def _http(self, method: str, url: str, headers: dict, body: bytes | None) -> tuple[int, dict, bytes]:
        """One request: (status, headers in small letters, body). DriveError "offline" when there was no answer."""
        try:
            request = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                answer = self._opener.open(request, timeout=TIMEOUT)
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
            last = attempt == TRIES - 1
            try:
                status, head, raw = once()
            except DriveError as e:
                if e.kind != "offline" or last:
                    raise
            else:
                slow = status == 429 or (status == 403 and _word(raw) in RATE_WORDS)
                if not slow and status < 500 and status != 408:
                    return status, head, raw
                if last:
                    raise DriveError("rate", "Google asks for fewer requests: try again later.") if slow else \
                        DriveError("offline", f"Google has a problem now (HTTP {status}).")
            self.sleep(2 ** attempt + secrets.randbelow(1000) / 1000)
        raise AssertionError("unreachable")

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
            return answer, head
        word = _word(raw)
        if status == 401:
            raise DriveError("signed_out", AGAIN)
        if status in (404, 410):
            raise DriveError("gone", "Google Drive has no such file or folder.")
        if word in QUOTA_WORDS:
            raise DriveError("quota", "Google Drive is full.")
        if word == "accessNotConfigured":
            raise DriveError("refused", "The Google Drive API is not turned on in your Google project.")
        raise DriveError("refused", f"Google refused it (HTTP {status}{', ' + word if word else ''}).", status == 409)

    # ------------------------------------------------ folders

    @staticmethod
    def _saved_folders(data: dict) -> dict[str, str]:
        rows = data.get("folders")
        return {k: v for k, v in rows.items() if isinstance(v, str) and ID.fullmatch(v)} if isinstance(rows, dict) else {}

    def new_id(self) -> str:
        """A file id Google keeps for this account (files.generateIds)."""
        answer, _ = self.call("GET", f"{self.google.api}/files/generateIds", {"count": 1, "space": "drive",
                                                                              "fields": "ids"})
        ids = answer.get("ids")
        if not isinstance(ids, list) or not ids or not isinstance(ids[0], str) or not ID.fullmatch(ids[0]):
            raise DriveError("offline", "Google's answer could not be used.")
        return ids[0]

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

    def open_session(self, fid: str, name: str, parent: str, size: int) -> str:
        """The address of a new upload session for a file with that id (asked for first with new_id)."""
        _, head = self.call("POST", self.google.upload, {"uploadType": "resumable"},
                            {"id": fid, "name": name, "parents": [parent]}, {"X-Upload-Content-Length": str(size)})
        address = head.get("location")
        if not self.address_ok(address):
            raise DriveError("offline", "Google's answer could not be used.")
        return address

    def begin(self, path: str, size: int, sha256: str) -> Upload:
        """An upload session for one new file at path below the app's folder (<instance>/<job>/<path below the job>):
        always a new file with an id asked for first, also when one of that name is there. Nothing is in Drive until all
        of its bytes are. Keep .entry() before .address leaves this PC."""
        parts = path_parts(path)
        if type(size) is not int or not 0 <= size <= SIZE_MAX or not SHA.fullmatch(str(sha256)):
            raise DriveError("refused", "A file's size or checksum cannot be used.")
        for attempt in range(2):
            parent = self.folder("/".join(parts[:-1]))
            fid = self.new_id()
            try:
                return Upload(fid, parts[-1], parent, size, sha256, self.open_session(fid, parts[-1], parent, size))
            except DriveError as e:
                if e.kind != "gone" or attempt:
                    raise
                self._fresh = {}  # the folder was deleted since it was looked at
        raise AssertionError("unreachable")

    def _get(self, fid: str) -> dict | None:
        try:
            answer, _ = self.call("GET", f"{self.google.api}/files/{urllib.parse.quote(fid, safe='')}", {
                "fields": "id,name,parents,size,sha256Checksum,trashed,mimeType"})
        except DriveError as e:
            if e.kind == "gone":
                return None
            raise
        seen = _seen(answer)
        if seen is None or seen["id"] != fid:
            raise DriveError("offline", "Google's answer could not be used.")
        return seen

    def _list(self, folder: str) -> dict[str, dict]:
        """The files directly in a folder, those in the trash too: {id: file}."""
        out, page = {}, ""
        for _ in range(PAGES):
            answer, _ = self.call("GET", f"{self.google.api}/files", {
                "q": f"'{folder}' in parents", "pageSize": PAGE, **({"pageToken": page} if page else {}),
                "fields": "nextPageToken,files(id,name,parents,size,sha256Checksum,trashed,mimeType)"})
            rows = answer.get("files")
            for row in rows if isinstance(rows, list) else []:
                seen = _seen(row)
                if seen:
                    out[seen["id"]] = seen
            page = answer.get("nextPageToken")
            if not isinstance(page, str) or not page:
                break
        return out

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


class SignIn:
    """One sign-in in the user's browser: Google sends the browser back to a listener on 127.0.0.1 that lives for this
    one answer (PKCE S256, a random state). address: Google's page, to open. state: "waiting", "done" or "failed"
    (error: why, safe to show). It ends by itself after SIGN_IN_LIMIT seconds; close() ends it now."""

    def __init__(self, drive: Drive, client_id: str, client_secret: str, limit: float | None = None):
        self.state, self.error = "waiting", ""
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
            self._page(request, 200, "RulZ AI Trainer is connected to Google Drive. You can close this tab.")
        except DriveError as e:
            self._end("failed", e.message)
            self._page(request, 200, f"{e.message} You can close this tab.")
        except Exception as e:  # noqa: BLE001 - its text could hold the code
            self._end("failed", f"The sign-in failed ({type(e).__name__}).")
        finally:
            self._over.set()

    def _exchange(self, code: str) -> None:
        """The code for tokens; the refresh token is kept in the file."""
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

        def change(data):
            if self._closed or data.get("client_id") != client_id:
                return False
            data.update(client_id=client_id, client_secret=client_secret, refresh_token=refresh, folders={})
            data.pop("again", None)

        self._drive._change(change)
        if self._drive._read().get("refresh_token") != refresh:
            raise DriveError("refused", "The sign-in was cancelled.")
        with self._drive._token_lock:
            self._drive._fresh = {}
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
    it was given too. rulz_remote.Unreachable (no such instance, or no way in) is let through, as in rulz_files."""
    sent, answered = json.dumps(config).encode("ascii"), False
    for drop in range(MAX_DROPS + 1):
        _cancelled(cancel)
        if drop:
            sleep(min(60, 2 ** drop))
            _cancelled(cancel)
        done = remote.agent(command, job, config=sent, timeout=timeout)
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
    them. Returns {"files": {path: {"path", "size", "mtime", "sha256"}}, "missing": [paths], "changed": [paths written
    while they were read]}: every path is in exactly one. For large files ask for one or a few at a time."""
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


def send_file(drive: Drive, remote, job: str, file: dict, to: str, *, pending: Callable[[dict], None],
              began: dict | None = None, progress: Callable[[int, int], None] | None = None, cancel=None,
              sleep=time.sleep, poll: float = 5.0, clock=time.monotonic) -> dict:
    """Have an instance send one file of a job to Drive, and return its record once Google has confirmed it.

    file: {"path", "size", "mtime", "sha256"} from hash_files. to: where it goes below the app's folder
    (<instance>/<job>/<path below the job>). pending(record): called with {"id", "name", "parent", "size", "mtime",
    "sha256", "began"} before that upload's address leaves this PC; it must write the record down, and an error of its
    own ends the call with nothing sent. A session that ended gets a new one, with a new id, and pending again.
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
                upload = drive.begin(to, size, file["sha256"])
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
            what = {"refused": "was refused", "stalled": "got no further", "failed": "failed"}[ended["state"]]
            raise DriveError("instance", f"The upload on the instance {what}"
                                         f"{' (' + ended['reason'] + ')' if ended['reason'] else ''}.")
        # interrupted or none: its program is gone (a reboot): the same address goes on where Google has got to
    raise DriveError("instance", "The upload on the instance kept ending early.")
