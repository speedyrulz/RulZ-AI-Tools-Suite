"""Send to for the RulZ AI Tools Suite launcher: hand pictures, a dataset folder or a LoRA to the next app
(docs/send-to-contract.md in the suite repository).

Standard library only, Python 3.10. The same file is in every app that sends or receives: change all copies together
(the launcher's tests compare them). Nothing here creates a shared folder or starts an app: only the launcher makes
the folders, and a sender only asks Windows to open the launcher's shortcut. Paths are checked on their text, before
the file system is asked, so the checks give the same answer on every system. Messages are plain words for the user,
never a traceback."""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

VERSION = 1
MAX_BYTES = 8 * 1024 * 1024  # a request or hand-over file
MAX_PICTURES = 20000
MAX_PATH = 1024  # characters
MAX_LORA_NAME = 400
STALE_MS = 10 * 60 * 1000  # a hand-over file older than this is deleted unread
PICTURE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif", ".avif", ".jxl")
LORA_TYPE = ".safetensors"
KINDS = ("folder", "pictures", "lora")

# sender -> receiver -> the kinds that pair may send. The launcher accepts exactly these and refuses every other one.
PAIRS: dict[str, dict[str, tuple[str, ...]]] = {
    "rulz-image-crawler": {"image-preparer": ("pictures",)},
    "image-organizer": {"image-preparer": ("pictures", "folder")},
    "image-tournament": {"image-preparer": ("pictures",)},
    "image-preparer": {"training-captioner": ("folder",)},
    "training-captioner": {"rulz-trainer": ("folder",)},
    "rulz-trainer": {"rulz-studio": ("lora",)},
}
NAMES = {
    "rulz-image-crawler": "RulZ Image Crawler",
    "image-organizer": "RulZ Image Organizer",
    "image-tournament": "RulZ Image Tournament",
    "image-preparer": "RulZ Image Preparer",
    "training-captioner": "RulZ Training Captioner",
    "rulz-trainer": "RulZ AI Trainer",
    "rulz-studio": "RulZ Studio",
}

_DRIVE = re.compile(r"^[A-Za-z]:\\")
_BAD_CHARS = re.compile(r'[<>:"|?*]')
_DEVICE = re.compile(r"^(?:con|prn|aux|nul|com[0-9]|lpt[0-9])$", re.IGNORECASE)
_APP_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_NAME = re.compile(r"^(\d{13})-([a-z0-9][a-z0-9-]{0,63})-[0-9a-f]{8}\.json$")


def display_name(app_id: str) -> str:
    return NAMES.get(app_id, app_id) if isinstance(app_id, str) else "another app"


# ---- where ----------------------------------------------------------------------------------------------------------


def send_dir() -> Path | None:
    """The folder shared with the launcher, or None when this process has none. RULZ_SEND_DIR names it; set and blank
    means none (tests, demos). Otherwise it is %APPDATA%\\RulZ AI Tools Suite\\send on Windows, and none elsewhere. It
    may not exist: only the launcher makes it."""
    override = os.environ.get("RULZ_SEND_DIR")
    if override is not None:
        return Path(override) if override.strip() else None
    base = os.environ.get("APPDATA")
    if sys.platform != "win32" or not base:
        return None
    return Path(base) / "RulZ AI Tools Suite" / "send"


def launcher_link() -> Path | None:
    folder = send_dir()
    return None if folder is None else folder / "launcher.lnk"


def available() -> bool:
    """True when there is a launcher to ask: its shortcut exists. Looked at again on every call."""
    try:
        link = launcher_link()
        return link is not None and link.is_file()
    except (OSError, ValueError):
        return False


def can_receive() -> bool:
    """True when this process has a send folder at all, so looking in its inbox can ever find something."""
    return send_dir() is not None


# ---- the rules --------------------------------------------------------------------------------------------------------


class Refused(Exception):
    """A request or path that breaks the contract; the text says why in plain words (it fits "because ...")."""


def _control(text: str) -> bool:
    return any(ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F for c in text)


def path_problem(kind: str, text: object) -> str | None:
    """None when `text` is a path the contract accepts for `kind`, else why not. Looks at the text only."""
    if not isinstance(text, str) or not text:
        return "the path is empty"
    if len(text) > MAX_PATH:
        return f"the path is longer than {MAX_PATH} characters"
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return "the path has a character that cannot be saved"
    if _control(text):
        return "the path has a control character"
    if text.startswith("\\\\"):
        return "it is a device path" if text[2:3] in ("?", ".") else "it is on the network, not on a drive of this PC"
    if "/" in text:
        return "the path uses / instead of \\"
    if not _DRIVE.match(text):
        return "it is not a full path that starts with a drive letter"
    rest = text[3:]
    if not rest:
        return "it is a whole drive"
    if _BAD_CHARS.search(rest):
        return "the path has a character that is not allowed in a name"
    for part in rest.split("\\"):
        if not part:
            return "the path has an empty part or ends in a backslash"
        if part in (".", ".."):
            return "the path has a . or .. part"
        if part[-1] in ". ":
            return "a name in the path ends with a dot or a space"
        if _DEVICE.match(part.split(".", 1)[0].rstrip(" ")):
            return "a name in the path is a Windows device name"
    lower = text.lower()
    if kind == "pictures" and not lower.endswith(PICTURE_TYPES):
        return "it is not a picture file"
    if kind == "lora" and not lower.endswith(LORA_TYPE):
        return "it is not a .safetensors file"
    return None


def valid_path(kind: str, text: object) -> bool:
    return path_problem(kind, text) is None


def lora_name_problem(name: object) -> str | None:
    """None when `name` is a LoRA name ComfyUI could list (relative, with /), else why not."""
    if not isinstance(name, str) or not name or len(name) > MAX_LORA_NAME:
        return "the LoRA name is empty or longer than 400 characters"
    if not name.lower().endswith(LORA_TYPE):
        return "the LoRA name does not end in .safetensors"
    if name.startswith("/") or "\\" in name or ":" in name or _control(name):
        return "the LoRA name has a character that is not allowed"
    if any(part in ("", ".", "..") for part in name.split("/")):
        return "the LoRA name has an empty or . or .. part"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "the LoRA name has a character that cannot be saved"
    return None


def valid_lora_name(name: object) -> bool:
    return lora_name_problem(name) is None


def _is_int(value: object) -> bool:
    return type(value) is int  # not a bool, not a float


def background_mode(environ=None) -> bool:
    """RULZ_BACKGROUND is 1, true, yes or on (any case): a coding agent started this app to test it. What it sends then
    says so (`background`), and the app that gets it does not come in front of the user's work."""
    env = os.environ if environ is None else environ
    return str(env.get("RULZ_BACKGROUND", "")).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Request:
    sender: str
    to: str
    kind: str
    paths: tuple[str, ...]
    at: int
    lora: str | None = None
    background: bool = False  # sent by an app a coding agent is testing: the receiver must not come forward


def parse_request(data: object) -> Request:
    """The request or hand-over file's content as a Request, or Refused. Unknown extra fields are ignored."""
    if not isinstance(data, dict):
        raise Refused("it is not a request")
    if not _is_int(data.get("version")) or data["version"] != VERSION:
        raise Refused("it is from a version of the suite this app does not know")
    sender, to, kind = data.get("from"), data.get("to"), data.get("kind")
    if not isinstance(sender, str) or not isinstance(to, str) or not isinstance(kind, str):
        raise Refused("who sends it, who gets it or what it is is missing")
    allowed = PAIRS.get(sender, {}).get(to)
    if allowed is None:
        raise Refused("these two apps do not hand things over")
    if kind not in allowed:
        raise Refused("that kind of thing is not handed over between these two apps")
    paths = data.get("paths")
    if not isinstance(paths, list) or not paths:
        raise Refused("it names nothing")
    if kind != "pictures" and len(paths) != 1:
        raise Refused("it names more than one " + kind)
    if len(paths) > MAX_PICTURES:
        raise Refused(f"it names more than {MAX_PICTURES} pictures")
    for item in paths:
        why = path_problem(kind, item)
        if why:
            raise Refused(why)
    at = data.get("at")
    if not _is_int(at) or not 0 <= at <= 2 ** 53:
        raise Refused("it has no time")
    lora = None
    if kind == "lora":
        lora = data.get("lora")
        why = lora_name_problem(lora)
        if why:
            raise Refused(why)
    return Request(sender, to, kind, tuple(paths), at, lora, data.get("background") is True)


def is_valid_request(data: object) -> bool:
    try:
        parse_request(data)
    except Refused:
        return False
    return True


# ---- sending ------------------------------------------------------------------------------------------------------


class SendError(Exception):
    """Why a send did not happen, in plain words for the user."""


def _start_explorer(link: Path) -> None:
    """Open the launcher's shortcut through Explorer, never the launcher itself: a launcher started by the app would be
    the app's child, and quitting the app could end the launcher and everything the launcher started."""
    if sys.platform != "win32":
        raise OSError("not Windows")
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or ""
    explorer = Path(root) / "explorer.exe"
    if not root or not explorer.is_file():
        raise OSError("explorer.exe not found")
    flags = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW
    subprocess.Popen([str(explorer), str(link)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True, creationflags=flags)


def send(app_id: str, to: str, kind: str, paths: Iterable[object], lora: str | None = None, *,
         start: Callable[[Path], object] | None = None, now_ms: int | None = None) -> str:
    """Leave a request for the launcher and open its shortcut. Returns the request file's name. `start` opens the
    shortcut (it gets the shortcut's path; Explorer by default): tests give their own and never start anything. When it
    fails, the request is removed again. Raises SendError."""
    folder = send_dir()
    link = None if folder is None else folder / "launcher.lnk"
    if folder is None or link is None or not available():
        raise SendError("The RulZ AI Tools Suite launcher is not set up on this PC, so there is nothing to send to. "
                        "Open the launcher once, then try again.")
    at = int(time.time() * 1000) if now_ms is None else now_ms
    data: dict = {"version": VERSION, "from": app_id, "to": to, "kind": kind, "paths": [str(p) for p in paths],
                  "at": at}
    if lora is not None:
        data["lora"] = lora
    if background_mode():
        data["background"] = True
    try:
        parse_request(data)
    except Refused as e:
        raise SendError(f"This cannot be sent: {e}.") from None
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_BYTES:
        raise SendError("The list is too long to send in one go. Send fewer pictures.")
    requests = folder / "requests"
    if not requests.is_dir():
        raise SendError("The launcher has not set up its folders yet. Open the launcher once, then try again.")
    name = f"{at:013d}-{app_id}-{secrets.token_hex(4)}.json"
    target, tmp = requests / name, requests / f"{name}.tmp"
    try:
        with open(tmp, "xb") as f:
            f.write(body)
        os.replace(tmp, target)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise SendError("Could not leave the request for the launcher. Try again.") from None
    try:
        (start or _start_explorer)(link)
    except Exception:  # noqa: BLE001  (whatever went wrong, the request must not stay behind)
        with contextlib.suppress(OSError):
            target.unlink()
        raise SendError("Could not open the launcher. Open it yourself, then try again.") from None
    return name


# ---- receiving ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Arrival:
    """One hand-over file taken from the inbox: the request, or why it cannot be used (a sentence for the user).
    `missing` counts the listed pictures that are gone; the request holds only those that are still there."""
    sender: str
    request: Request | None = None
    problem: str | None = None
    missing: int = 0


def inbox_dir(app_id: str) -> Path | None:
    folder = send_dir()
    if folder is None or not isinstance(app_id, str) or not _APP_ID.match(app_id):
        return None
    return folder / "inbox" / app_id


def _now_ms() -> int:
    return int(time.time() * 1000)


def _unlink(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def _take(inbox: Path, name: str, app_id: str, sender: str) -> Arrival:
    path = os.path.join(inbox, name)
    taken = path + ".taken"
    # The new name is claimed first, by creating it: only one caller can. A rename alone is not enough, because on Windows
    # several renames of one file that start together can all succeed.
    try:
        os.close(os.open(taken, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except OSError:
        return Arrival(sender)  # not ours: another copy is taking it (an Arrival with nothing in it is dropped)
    try:
        os.replace(path, taken)
    except OSError:
        _unlink(taken)
        return Arrival(sender)  # gone: taken already, or withdrawn by the launcher
    who = display_name(sender)
    try:
        with open(taken, "rb") as f:
            raw = f.read(MAX_BYTES + 1)
    except OSError:
        _unlink(taken)
        return Arrival(sender, problem=f"{who} sent something, but it could not be read.")
    _unlink(taken)
    try:
        if len(raw) > MAX_BYTES:
            raise Refused("it is too big")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise Refused("it is damaged") from None
        request = parse_request(data)
        if request.to != app_id:
            raise Refused("it was meant for another app")
        sender = request.sender
        who = display_name(sender)
        present = [p for p in request.paths if (os.path.isdir(p) if request.kind == "folder" else os.path.isfile(p))]
        if not present:
            raise Refused("the folder is not there any more" if request.kind == "folder" else "the pictures are not there any more")
        return Arrival(sender, Request(request.sender, request.to, request.kind, tuple(present), request.at,
                                       request.lora, request.background), None, len(request.paths) - len(present))
    except Refused as e:
        return Arrival(sender, problem=f"{who} sent something that cannot be used: {e}.")
    except Exception:  # noqa: BLE001  (poll never raises)
        return Arrival(sender, problem=f"{who} sent something that cannot be used.")


def poll(app_id: str, now_ms: int | None = None) -> list[Arrival]:
    """Take everything waiting for `app_id` at once, even when the app is busy: each file is renamed to <name>.json.taken
    (one caller wins), read and deleted, then checked again (version, receiver, kind, path rule, paths still there).
    Files older than 10 minutes are deleted unread. Returns what arrived, oldest first. Never raises, and does disk
    work: call it off the GUI thread."""
    out: list[Arrival] = []
    try:
        inbox = inbox_dir(app_id)
        if inbox is None:
            return out
        try:
            names = sorted(os.listdir(inbox))
        except OSError:
            return out
        now = _now_ms() if now_ms is None else now_ms
        for name in names:
            try:
                taken_leftover = name.endswith(".json.taken")
                m = _NAME.match(name[: -len(".taken")] if taken_leftover else name)
                if m is None:
                    continue  # a .tmp file being written, or not a hand-over file at all
                if now - int(m.group(1)) > STALE_MS:
                    _unlink(os.path.join(inbox, name))  # too old to still be wanted, whatever state it was left in
                    continue
                if taken_leftover:
                    continue  # another copy is reading it right now
                arrival = _take(inbox, name, app_id, m.group(2))
                if arrival.request is not None or arrival.problem:
                    out.append(arrival)
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    return out
