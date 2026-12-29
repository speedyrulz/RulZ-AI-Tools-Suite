"""Job commands for the workflows of the RulZ AI Tools Suite: everything an app's command does the same way
(docs/job-contract.md and docs/workflow-steps.md in the suite repository).

Standard library only, Python 3.10. The same file is in every app with a job command: change all copies together (the
launcher's tests compare them). It knows the contract and nothing about any app. An app adds one Step class for each
kind and starts main() from its jobs module:

    class Caption(Step):
        kind = "caption"
        def needs_card(self, request): return True
        def options(self): return {"prompt": [{"name": "Short", "value": {...}}]}
        def check(self, request, source): return Check([], vram_mb=9000)
        def run(self, job):
            for item in job.source.items:
                job.check_stop()
                ...
                job.done(item.id, job_file, item)
            return {}

    if __name__ == "__main__":
        main([Caption], __version__)

main() takes stdout, the request, the card, the lock, STOP, stdin, items.jsonl, result.json, the last line and the exit
code. Import heavy libraries inside the methods: main puts the card into CUDA_VISIBLE_DEVICES first. Texts for the user
are one plain sentence, without a path of the program, a key or a token. `run` works on Windows only; on other systems
the module imports, and its checks, `options` and `check` work."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn
from urllib.parse import urlsplit

from .rulz_sendto import path_problem

CONTRACT = 1
LINE_MAX = 64 * 1024  # bytes of one line, without its end
REQUEST_MAX = 8 * 1024 * 1024
LOCK_SECONDS = 60.0  # how long a second command waits for job.lock (tests shorten it)
POLL = 0.5  # seconds between two looks at STOP and stdin
PREFIX = "@rulz-job "
KINDS = ("crawl", "prepare", "caption", "dataset-check", "train", "lora-test", "rental-end")
ERRORS = ("bad-request", "missing", "nothing-left", "busy", "no-offer", "over-limit", "rental-unclear", "rental-left",
          "files-missing", "job-lost", "failed")
RENTAL_STATES = ("asked", "unclear", "none", "starting", "running", "stopped", "deleted")
RENTALS_MAX = 20  # in one job.json
RESERVED = ("items.jsonl", "job.json", "job.lock", "result.json", "stop", ".work")
_NO_INPUT = ("crawl", "rental-end")
_NO_SOURCE = ("crawl", "train", "lora-test")
_ON_VAST = ("caption", "train", "lora-test")
_RENTAL = ("key", "label", "state", "instance", "gpu", "pricePerHour", "diskPerDay", "mostTraffic", "startedAt", "timerEndsAt",
           "held")
_WIN = sys.platform == "win32"


class JobError(Exception):
    """Ends the command with an `error` line and exit 2. `code` is one of ERRORS; `message` one plain sentence for the
    user. `retry`: the same command may work later without a change."""

    def __init__(self, code: str, message: str, retry: bool = False):
        super().__init__(message)
        self.code, self.message, self.retry = code, message, retry


class Stopped(Exception):
    """Raised by Job.check_stop() when STOP is there or the runner is gone. Let it pass: main() ends the command."""


# ---- the contract's checks, the same answers as src/shared/flow/contract.ts ------------------------------------------

_MISSING = object()
# JavaScript's trim(): its white space and line ends, U+FEFF too
_TRIM = "".join(map(chr, [9, 10, 11, 12, 13, 32, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F,
                          0x3000, 0xFEFF]))
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_KEY = re.compile(r"rulz-flow-[0-9a-f]{16}")
_SHA = re.compile(r"[0-9a-f]{64}")
_UUID = re.compile(r"GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def _units(s: str) -> int:  # the length JavaScript sees: UTF-16 units
    return len(s) + sum(1 for c in s if ord(c) > 0xFFFF)


def _num(v, lo, hi) -> bool:
    return type(v) in (int, float) and lo <= v <= hi  # (not a bool; NaN and infinity fail the comparison)


def _int(v, lo, hi) -> bool:
    return _num(v, lo, hi) and float(v).is_integer()


def _is_one(v) -> bool:
    return _int(v, 1, 1)


def _text(v, most=2000) -> bool:
    return isinstance(v, str) and _units(v) <= most and v.strip(_TRIM) != ""


def _one(v, of) -> bool:
    return isinstance(v, str) and v in of


def _list(v, lo, hi, each) -> bool:
    return isinstance(v, list) and lo <= len(v) <= hi and all(each(x) for x in v)


def _only(v: dict, fields) -> bool:
    return set(v) == set(fields)


def _match(rx: re.Pattern, v) -> bool:
    return isinstance(v, str) and rx.fullmatch(v) is not None  # fullmatch: `$` would allow a line break at the end


def _control(s: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in s)


def _folder(v) -> bool:
    return isinstance(v, str) and path_problem("folder", v) is None


def _trigger(v) -> bool:
    return _text(v, 100) and not _control(v)


def _saved(v) -> bool:
    return isinstance(v, dict) and _only(v, ("name", "value")) and _text(v["name"], 200) and v["value"] is not None


def out_name_ok(v) -> bool:
    """A name inside `--out`: relative, with /, the path rule applied as if it lay in a plain folder."""
    return isinstance(v, str) and "\\" not in v and path_problem("folder", "D:\\out\\" + v.replace("/", "\\")) is None


def _website(v) -> bool:
    if not _text(v):
        return False
    try:
        u = urlsplit(v.strip(_TRIM))
        u.port  # noqa: B018  (raises for a port that is not one)
    except ValueError:
        return False
    host = u.hostname or ""
    return (u.scheme in ("http", "https") and host != "" and not u.username and not u.password
            and not re.search(r"[\s<>^|\\\"]", host))


def _get(d: dict, k):
    return d.get(k, _MISSING)


_SETTINGS = {
    "crawl": (("source", "keep", "most", "signIn"), lambda s: isinstance(s["source"], dict) and (
        (_only(s["source"], ("website",)) and _website(s["source"]["website"]))
        or (_only(s["source"], ("folder",)) and _folder(s["source"]["folder"])))
        and isinstance(s["keep"], str) and _int(s["most"], 1, 5000) and isinstance(s["signIn"], bool)),
    "prepare": (("cropAround", "notFound", "cleanUp"), lambda s: isinstance(s["cropAround"], str)
                and _one(s["notFound"], ("leave-out", "keep-whole")) and _one(s["cleanUp"], ("none", "light", "strong"))),
    "caption": (("prompt", "trigger"), lambda s: _saved(s["prompt"]) and _trigger(s["trigger"])),
    "dataset-check": (("fewest", "flaggedPercent", "trigger"), lambda s: _int(s["fewest"], 1, 5000)
                      and _num(s["flaggedPercent"], 0, 100) and _trigger(s["trigger"])),
    "train": (("config", "name", "trigger"), lambda s: _saved(s["config"]) and _match(_NAME, s["name"])
              and _trigger(s["trigger"])),
    "lora-test": (("prompts", "strengths", "references", "trigger"), lambda s: _saved(s["prompts"])
                  and _list(s["strengths"], 1, 10, lambda x: _num(x, 0, 2) and x > 0)
                  and _list(s["references"], 0, 100, _folder) and _trigger(s["trigger"])),
    "rental-end": (("rentals", "then"), lambda s: _list(s["rentals"], 1, 20, lambda x: isinstance(x, dict)
                   and _only(x, ("key", "steps")) and _match(_KEY, x["key"]) and _list(x["steps"], 1, 20, _folder))
                   and _one(s["then"], ("stop", "delete", "delete-anyway", "dismiss"))),
}


def _where_ok(verb: str, kind: str, w) -> bool:
    if not isinstance(w, dict):
        return False
    if _get(w, "place") == "this-pc":
        return _only(w, ("place", "gpu")) and (w["gpu"] is None or _match(_UUID, w["gpu"]))
    r = _get(w, "rental")
    if _get(w, "place") != "vast" or kind not in _ON_VAST or not _only(w, ("place", "rental")) or not isinstance(r, dict):
        return False
    if "use" in r:  # (by its start key; "later" while nothing is rented yet; the "step:<id>" of a workflow is the runner's)
        return (kind == "lora-test" and _only(r, ("use", "then")) and (verb == "check" if r["use"] == "later" else _match(_KEY, r["use"]))
                and _one(r["then"], ("delete", "stop")))
    fields = ("gpus", "pricePerHour", "hours", "diskGb", "mostTraffic", "lookHours", "mostCost", "then")
    # (which model is downloaded there: a model on this PC is of no use to a rented machine)
    return (_only(r, (*fields, "model") if kind == "caption" else fields) and (kind != "caption" or _saved(r["model"]))
            and _list(r["gpus"], 1, 20, lambda g: _text(g, 60)) and _num(r["pricePerHour"], 0, 100) and r["pricePerHour"] > 0
            and _num(r["hours"], 0, 168) and r["hours"] > 0 and _int(r["diskGb"], 1, 10000) and _num(r["lookHours"], 0, 168)
            and _num(r["mostTraffic"], 0, 1000) and _num(r["mostCost"], 0, 100000)
            and _one(r["then"], ("delete", "stop", "hold") if kind == "train" else ("delete", "stop")))


def _input_ok(verb: str, kind: str, i) -> bool:
    if kind in _NO_INPUT:
        return i is None
    if i == "later":
        return verb == "check"
    return (isinstance(i, dict) and _only(i, ("folder", "leaveOut", "captions")) and _folder(i["folder"])
            and _list(i["leaveOut"], 0, 100000, lambda x: _match(_ID, x)) and isinstance(i["captions"], dict)
            and all(_match(_ID, k) and isinstance(v, str) for k, v in i["captions"].items()))


def request_ok(verb: str, r) -> bool:
    """A request the runner may send for `verb` (check or run)."""
    if not isinstance(r, dict) or not _only(r, ("contract", "kind", "workflow", "input", "where", "settings")):
        return False
    if not _is_one(r["contract"]) or not _one(r["kind"], KINDS) or not _match(_NAME, r["workflow"]):
        return False
    s = r["settings"]
    fields, ok = _SETTINGS[r["kind"]]
    return (isinstance(s, dict) and _only(s, fields) and ok(s) and _input_ok(verb, r["kind"], r["input"])
            and _where_ok(verb, r["kind"], r["where"]))


def _maybe(e: dict, k, ok) -> bool:
    return k not in e or ok(e[k])


def _count(v) -> bool:
    return _int(v, 0, 1e9)


def _rental_ok(r: dict) -> bool:
    exists = not _one(_get(r, "state"), ("asked", "unclear", "none"))
    disk, began, timer = _get(r, "diskPerDay"), _get(r, "startedAt"), _get(r, "timerEndsAt")
    return (_match(_KEY, _get(r, "key")) and _text(_get(r, "label"), 100) and _one(_get(r, "state"), RENTAL_STATES)
            and (_int(_get(r, "instance"), 1, 1e15) if exists else _get(r, "instance") is None)
            and _text(_get(r, "gpu"), 60) and _num(_get(r, "pricePerHour"), 0, 100) and r["pricePerHour"] > 0
            and (disk is None or _num(disk, 0, 1000)) and _num(_get(r, "mostTraffic"), 0, 1000)
            and (r["state"] == "none" if began is None else _int(began, 1e12, 1e14))
            and (r["state"] != "running" if timer is None else _int(timer, 1e12, 1e14))
            and _maybe(r, "held", lambda h: h is True and r["state"] == "running"))


def _progress_ok(e: dict) -> bool:
    return (_text(_get(e, "text")) and _maybe(e, "done", _count) and _maybe(e, "total", _count)
            and _maybe(e, "secondsLeft", _count) and ("total" not in e or ("done" in e and e["done"] <= e["total"])))


_EVENTS = {
    "options": lambda e: isinstance(_get(e, "lists"), dict) and all(_list(v, 0, 10000, _saved) for v in e["lists"].values()),
    "check": lambda e: (_is_one(_get(e, "contract")) and _text(_get(e, "version"), 50) and _list(_get(e, "problems"), 0, 100,
                        lambda p: isinstance(p, dict) and _one(_get(p, "code"), ERRORS) and _text(_get(p, "message")))
                        and isinstance(_get(e, "needs"), dict) and _count(_get(e["needs"], "vramMb"))
                        and _count(_get(e["needs"], "diskMb"))),
    "progress": _progress_ok,
    "item": lambda e: _match(_ID, _get(e, "id")) and ((_get(e, "state") == "done" and out_name_ok(_get(e, "file")))
                                                     or (_get(e, "state") == "left-out" and _text(_get(e, "reason")))),
    "rental": _rental_ok,
    "note": lambda e: _one(_get(e, "level"), ("info", "warning", "waiting")) and _text(_get(e, "message")),
    "error": lambda e: _one(_get(e, "code"), ERRORS) and _text(_get(e, "message")) and isinstance(_get(e, "retry"), bool),
    "done": lambda e: True,
}


def _no_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _float(s: str):
    f = float(s)
    return int(f) if f.is_integer() and abs(f) < 2 ** 53 else f  # as JavaScript reads it: 1.0 is the integer 1


def loads(text: str | bytes):
    """JSON as JavaScript reads it: no NaN or Infinity, 1.0 is 1, of two equal keys the last counts. Raises ValueError."""
    try:
        if isinstance(text, (bytes, bytearray)):
            text = bytes(text).decode("utf-8")
        return json.loads(text, parse_constant=_no_constant, parse_float=_float,
                          parse_int=lambda s: int(s) if len(s) <= 300 else float(s))
    except RecursionError:
        raise ValueError("nested too deep") from None


def line_ok(line: str | bytes) -> dict | None:
    """The event in one line of a command; None for a line of the log or one that is not valid."""
    raw = line.encode("utf-8", "surrogatepass") if isinstance(line, str) else bytes(line)
    if not raw.startswith(PREFIX.encode()) or len(raw) > LINE_MAX:
        return None
    try:
        e = loads(raw[len(PREFIX):].decode("utf-8", "surrogatepass"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(e, dict) or not isinstance(_get(e, "event"), str):
        return None
    check = _EVENTS.get(e["event"])
    return e if check is None or check(e) else None


def _item_ok(kind: str, i: dict) -> bool:
    if not (_get(i, "from") is None if kind in _NO_SOURCE else _match(_ID, _get(i, "from"))):
        return False
    if _get(i, "state") == "left-out":
        return _text(_get(i, "reason"))
    if _get(i, "state") != "done" or not out_name_ok(_get(i, "file")) or not _match(_SHA, _get(i, "sha256")):
        return False
    c = _get(i, "caption")
    if kind in ("caption", "dataset-check") and not (
            isinstance(c, dict) and out_name_ok(_get(c, "file")) and _match(_SHA, _get(c, "sha256"))
            and _list(_get(c, "problems"), 0, 20, lambda p: _text(p, 200))):
        return False
    if kind == "lora-test" and not (_match(_ID, _get(i, "save")) and _num(_get(i, "strength"), 0, 2) and _text(_get(i, "prompt"))):
        return False
    return True


def result_ok(r) -> bool:
    """A result.json the runner accepts (the files themselves aside)."""
    if not (isinstance(r, dict) and _is_one(_get(r, "contract")) and _one(_get(r, "kind"), KINDS)
            and _text(_get(r, "version"), 50) and isinstance(_get(r, "items"), list) and isinstance(_get(r, "summary"), dict)):
        return False
    kind, items, s = r["kind"], r["items"], r["summary"]
    ids = set()
    for i in items:
        if not isinstance(i, dict) or not _match(_ID, _get(i, "id")) or i["id"] in ids or not _item_ok(kind, i):
            return False
        ids.add(i["id"])
    done = {i["id"] for i in items if i["state"] == "done"}
    if kind == "dataset-check":
        return (_one(_get(s, "verdict"), ("ok", "look", "stop")) and _list(_get(s, "reasons"), 0, 100, _text)
                and (s["verdict"] == "ok" or len(s["reasons"]) > 0))
    if kind == "train":
        c, best = _get(s, "config"), _get(s, "best")
        return ((best is None or (isinstance(best, str) and best in done)) and (c is _MISSING or (
            isinstance(c, dict) and out_name_ok(_get(c, "file")) and _match(_SHA, _get(c, "sha256")))))
    if kind == "lora-test":
        b = _get(s, "best")
        return b is None or (isinstance(b, dict) and _match(_ID, _get(b, "save")) and _num(_get(b, "strength"), 0, 2)
                             and b["strength"] > 0 and _num(_get(b, "score"), 0, 100))
    if kind == "rental-end":
        return len(items) == 0 and _list(_get(s, "rentals"), 1, 20, lambda x: isinstance(x, dict) and _match(_KEY, _get(x, "key"))
                                         and _one(_get(x, "state"), RENTAL_STATES) and _list(_get(x, "missing"), 0, 100000, _text))
    return len(s) == 0


def _may_hold(by) -> bool:
    """The request was approved to leave its machine for the next step. False for what is no request."""
    w = _get(by, "where") if isinstance(by, dict) else None
    r = _get(w, "rental") if isinstance(w, dict) else None
    return isinstance(r, dict) and by.get("kind") == "train" and _get(w, "place") == "vast" and _get(r, "then") == "hold"


def job_ok(j, by: dict | None = None) -> bool:
    """A job.json: the truth about a long job and its rentals. `by` is the request it was started with; without it, or
    with anything else, no rental may be held."""
    return (isinstance(j, dict) and _is_one(_get(j, "contract")) and _match(_KEY, _get(j, "key"))
            and _one(_get(j, "state"), ("asked", "started", "ended"))
            and _list(_get(j, "programs"), 0, 20, lambda p: isinstance(p, dict) and _int(_get(p, "pid"), 1, 2 ** 32)
                      and _int(_get(p, "startedAt"), 1e12, 1e14) and out_name_ok(_get(p, "exe")))
            and _list(_get(j, "rentals"), 0, RENTALS_MAX, lambda r: isinstance(r, dict) and _rental_ok(r))
            and len({r["key"] for r in j["rentals"]}) == len(j["rentals"])
            and all("held" not in r or (r["key"] == j["key"] and _may_hold(by)) for r in j["rentals"])
            and (j["state"] != "ended" or all("held" in r or r["state"] in ("stopped", "deleted", "none") for r in j["rentals"])))


def _line_item(kind: str, line: str):
    try:
        i = loads(line)
    except ValueError:
        return None
    ok = (isinstance(i, dict) and _match(_ID, _get(i, "id")) and _item_ok(kind, i)
          and (_get(i, "source") is None or _match(_SHA, _get(i, "source"))))
    return i if ok else None


def finished_items(kind: str, work: str, lines: list[str]) -> list[dict] | None:
    """The finished items in the lines of items.jsonl, each id once, in the order they first appear; of two lines with
    the same id the last counts. None when the file belongs to other work or is damaged."""
    try:
        first = loads(lines[0]) if lines else None
    except ValueError:
        first = None
    if not isinstance(first, dict) or not _is_one(_get(first, "contract")) or _get(first, "work") != work:
        return None
    found: dict[str, dict] = {}
    for n, line in enumerate(lines[1:]):
        i = _line_item(kind, line)
        if i is None and n < len(lines) - 2:  # only the last line may be cut off
            return None
        if i is not None:
            found[i["id"]] = i
    return list(found.values())


# ---- output -----------------------------------------------------------------------------------------------------

_out_fd: int | None = None  # the private copy of stdout, once main() has begun
_in_fd: int | None = None
_out_lock = threading.Lock()
_over = False  # the last line is written: nothing comes after it
_LONE = re.compile("[" + chr(0xD800) + "-" + chr(0xDFFF) + "]")


def _dump(data) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return _LONE.sub(lambda m: "\\u%04x" % ord(m.group()), text)  # half a character cannot be written as UTF-8


def _write(raw: bytes) -> None:
    fd = 1 if _out_fd is None else _out_fd
    try:
        while raw:
            raw = raw[os.write(fd, raw):]
    except OSError:
        pass  # the runner is gone; stdin tells the rest


def _say(event: str, **fields) -> bool:
    """Prints one event line, after the contract's check. False when it was not valid or came too late."""
    line = (PREFIX + _dump({"event": event, **fields})).encode("utf-8")
    if line_ok(line) is None:
        print(f"rulz_job: an invalid {event} line was left out: {line[:300]!r}", file=sys.stderr)
        return False
    with _out_lock:
        if _over:
            return False
        _write(line + b"\n")
    return True


def _clean(text, most=2000, empty="No details.") -> str:
    """One line of plain text, at most `most` UTF-16 units."""
    text = " ".join("".join(" " if ord(c) < 32 or 127 <= ord(c) < 160 else c for c in str(text)).split()).strip(_TRIM)
    text = text[:most]
    while _units(text) > most:
        text = text[:-1]
    return text.strip(_TRIM) or empty


def _end(exit_code: int, event: str | None = None, **fields) -> NoReturn:
    """The last line, then the exit: nothing that hangs in a library can keep the command alive."""
    global _over
    if event:
        _say(event, **fields)
    with _out_lock:
        _over = True
    for f in (sys.stdout, sys.stderr, sys.__stderr__):
        try:
            f.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(exit_code)


def _fail(e: BaseException) -> NoReturn:
    if isinstance(e, JobError):
        code = e.code if e.code in ERRORS else "failed"
        _end(2, "error", code=code, message=_clean(e.message, empty="This step failed."), retry=bool(e.retry))
    traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
    if isinstance(e, MemoryError):
        message = "This PC ran out of memory during this step."
    elif isinstance(e, OSError) and (e.errno == 28 or getattr(e, "winerror", None) in (39, 112)):
        message = "The drive is full."
    else:
        message = "This step failed unexpectedly. Its log says more."
    _end(2, "error", code="failed", message=message, retry=False)


# ---- files ------------------------------------------------------------------------------------------------------


def _steady(act, tries=10):
    """Does it again a few times while another program (a virus scanner, a sync tool) holds the file."""
    for n in range(1, tries + 1):
        try:
            return act()
        except PermissionError:
            if n == tries:
                raise
            time.sleep(0.05 * n)


def _write_file(target: Path, data) -> str:
    """Writes `<name>.part`, flushes it to the disk and renames it. `data` is bytes or the path of a file to copy.
    Answers the SHA-256 of what was written."""
    part = target.with_name(target.name + ".part")
    h = hashlib.sha256()
    with _steady(lambda: open(part, "wb")) as f:
        if isinstance(data, (bytes, bytearray, memoryview)):
            h.update(data)
            f.write(data)
        else:
            with _steady(lambda: open(data, "rb")) as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    h.update(chunk)
                    f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    _steady(lambda: os.replace(part, target))
    return h.hexdigest()


def _hash(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with _steady(lambda: open(path, "rb")) as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _read_json(path: Path, most: int):
    """The JSON value of a file; raises OSError or ValueError."""
    with _steady(lambda: open(path, "rb")) as f:
        raw = f.read(most + 1)
    if len(raw) > most:
        raise ValueError("too large")
    return loads(raw)


def _result_name(name) -> bool:
    """A name a result file may have: not one of the command's own files."""
    if not out_name_ok(name):
        return False
    low = name.casefold()
    return low.split("/")[0] not in RESERVED and not low.endswith(".part")


# ---- programs (Windows) -----------------------------------------------------------------------------------------

CREATE_NO_WINDOW = 0x08000000
_BREAKAWAY = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
_GROUP = 0x00000200  # CREATE_NEW_PROCESS_GROUP

if _WIN:
    import ctypes
    import msvcrt
    from ctypes import wintypes as _w

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    def _fn(dll, name, res, *args):
        f = getattr(dll, name)
        f.restype, f.argtypes = res, list(args)
        return f

    class _Basic(ctypes.Structure):
        _fields_ = [("user", ctypes.c_int64), ("job_user", ctypes.c_int64), ("LimitFlags", _w.DWORD),
                    ("min_ws", ctypes.c_size_t), ("max_ws", ctypes.c_size_t), ("processes", _w.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", _w.DWORD), ("scheduling", _w.DWORD)]

    class _Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("Basic", _Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t),
                    ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    class _Entry(ctypes.Structure):  # PROCESSENTRY32W
        _fields_ = [("dwSize", _w.DWORD), ("usage", _w.DWORD), ("pid", _w.DWORD), ("heap", ctypes.c_size_t),
                    ("module", _w.DWORD), ("threads", _w.DWORD), ("ppid", _w.DWORD), ("base", _w.LONG),
                    ("flags", _w.DWORD), ("exe", _w.WCHAR * 260)]

    class _UString(ctypes.Structure):
        _fields_ = [("Length", _w.USHORT), ("MaximumLength", _w.USHORT), ("Buffer", ctypes.c_void_p)]

    _P = ctypes.POINTER
    _OpenProcess = _fn(_k32, "OpenProcess", _w.HANDLE, _w.DWORD, _w.BOOL, _w.DWORD)
    _CloseHandle = _fn(_k32, "CloseHandle", _w.BOOL, _w.HANDLE)
    _GetProcessTimes = _fn(_k32, "GetProcessTimes", _w.BOOL, _w.HANDLE, *[_P(_w.FILETIME)] * 4)
    _QueryImage = _fn(_k32, "QueryFullProcessImageNameW", _w.BOOL, _w.HANDLE, _w.DWORD, _w.LPWSTR, _P(_w.DWORD))
    _GetExitCode = _fn(_k32, "GetExitCodeProcess", _w.BOOL, _w.HANDLE, _P(_w.DWORD))
    _Terminate = _fn(_k32, "TerminateProcess", _w.BOOL, _w.HANDLE, _w.UINT)
    _WaitFor = _fn(_k32, "WaitForSingleObject", _w.DWORD, _w.HANDLE, _w.DWORD)
    _Snapshot = _fn(_k32, "CreateToolhelp32Snapshot", _w.HANDLE, _w.DWORD, _w.DWORD)
    _First = _fn(_k32, "Process32FirstW", _w.BOOL, _w.HANDLE, _P(_Entry))
    _Next = _fn(_k32, "Process32NextW", _w.BOOL, _w.HANDLE, _P(_Entry))
    _NtQuery = _fn(_ntdll, "NtQueryInformationProcess", ctypes.c_long, _w.HANDLE, ctypes.c_int, ctypes.c_void_p,
                   _w.ULONG, _P(_w.ULONG))
    _CreateJob = _fn(_k32, "CreateJobObjectW", _w.HANDLE, ctypes.c_void_p, _w.LPCWSTR)
    _SetJob = _fn(_k32, "SetInformationJobObject", _w.BOOL, _w.HANDLE, ctypes.c_int, ctypes.c_void_p, _w.DWORD)
    _Assign = _fn(_k32, "AssignProcessToJobObject", _w.BOOL, _w.HANDLE, _w.HANDLE)
    _Current = _fn(_k32, "GetCurrentProcess", _w.HANDLE)
    _Peek = _fn(_k32, "PeekNamedPipe", _w.BOOL, _w.HANDLE, ctypes.c_void_p, _w.DWORD, ctypes.c_void_p, _P(_w.DWORD),
                ctypes.c_void_p)
    _SetStd = _fn(_k32, "SetStdHandle", _w.BOOL, _w.DWORD, _w.HANDLE)

_QUERY, _KILL, _SYNC = 0x1000, 0x0001, 0x00100000
_job = None  # the job object of `run`, never closed: Windows closes it when this process ends, and so ends the rest
_job_lock = threading.Lock()


def _need_windows() -> None:
    if not _WIN:
        raise JobError("failed", "The steps of a workflow run on Windows only.")


@dataclass(frozen=True)
class Program:
    """A running program as Windows knows it. `started_at` is its start time in ms since 1970; `command` its command
    line, "" when Windows does not say. It is the same program only when pid, start time and exe fit."""
    pid: int
    started_at: int
    exe: str
    command: str = ""

    @property
    def entry(self) -> dict:
        """As job.json lists it."""
        return {"pid": self.pid, "startedAt": self.started_at, "exe": self.exe}

    def same(self, other: Program) -> bool:
        return (self.pid == other.pid and abs(self.started_at - other.started_at) <= 1000
                and self.exe.casefold() == other.exe.casefold())


def _facts(h, pid: int) -> Program | None:
    code = _w.DWORD()
    if not _GetExitCode(h, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
        return None
    t = [_w.FILETIME() for _ in range(4)]
    if not _GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
        return None
    started = ((t[0].dwHighDateTime << 32 | t[0].dwLowDateTime) - 116444736000000000) // 10000
    size = _w.DWORD(32768)
    buf = ctypes.create_unicode_buffer(size.value)
    exe = os.path.basename(buf.value) if _QueryImage(h, 0, buf, ctypes.byref(size)) else ""
    need = _w.ULONG(0)
    command = ""
    _NtQuery(h, 60, None, 0, ctypes.byref(need))  # ProcessCommandLineInformation, Windows 8.1 and later
    if need.value:
        raw = ctypes.create_string_buffer(need.value)
        if _NtQuery(h, 60, raw, need, ctypes.byref(need)) == 0:
            s = _UString.from_buffer(raw)
            command = ctypes.wstring_at(s.Buffer, s.Length // 2) if s.Buffer else ""
    return Program(pid, started, exe, command) if exe else None


def program(pid: int) -> Program | None:
    """The program that runs with this process id now, or None."""
    _need_windows()
    h = _OpenProcess(_QUERY, False, int(pid))
    if not h:
        return None
    try:
        return _facts(h, int(pid))
    finally:
        _CloseHandle(h)


def _table() -> list[tuple[int, int]]:
    """(pid, parent pid) of every process."""
    snap = _Snapshot(2, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        raise JobError("failed", "The programs of this PC cannot be listed.")
    try:
        e, rows = _Entry(), []
        e.dwSize = ctypes.sizeof(_Entry)
        ok = _First(snap, ctypes.byref(e))
        while ok:
            rows.append((e.pid, e.ppid))
            ok = _Next(snap, ctypes.byref(e))
        return rows
    finally:
        _CloseHandle(snap)


def find_programs(*marks: str) -> list[Program]:
    """The running programs whose command line holds every mark (case does not matter), oldest first. A venv's
    python.exe is a starter: it and the real Python behind it have the same command line, the starter comes first."""
    _need_windows()
    want = [m.casefold() for m in marks]
    found = [p for pid, _ in _table() if pid != os.getpid() and (p := program(pid)) is not None
             and p.command and all(m in p.command.casefold() for m in want)]
    return sorted(found, key=lambda p: p.started_at)


def end_program(p: Program | dict, wait: float = 10.0) -> bool:
    """Ends a program with everything it started, only once its identity was checked (pid, start time, exe, and the
    command line when `p` has one). True when nothing of it runs any more; also when it had ended before."""
    _need_windows()
    if isinstance(p, dict):
        p = Program(int(p["pid"]), int(p["startedAt"]), str(p["exe"]))
    now = program(p.pid)
    if now is None or not now.same(p) or (p.command and now.command != p.command):
        return True
    tree = {p.pid: now.started_at}  # pid -> start time of everything that belongs to it
    for _ in range(20):
        rows = _table()
        alive = {pid: q for pid, _ in rows if (q := program(pid)) is not None}
        grew = True
        while grew:  # a child counts when it started after its parent (Windows hands out ids again)
            grew = False
            for pid, ppid in rows:
                if (pid not in tree and ppid in tree and pid in alive and alive[pid].started_at >= tree[ppid]
                        and not (ppid in alive and alive[ppid].started_at != tree[ppid])):
                    tree[pid] = alive[pid].started_at
                    grew = True
        if os.getpid() in tree:
            return False  # never this command itself
        left = [pid for pid, at in tree.items() if pid in alive and alive[pid].started_at == at]
        if not left:
            return True
        handles = []
        for pid in left:
            h = _OpenProcess(_QUERY | _KILL | _SYNC, False, pid)
            q = _facts(h, pid) if h else None
            if q is not None and q.started_at == tree[pid] and q.exe.casefold() != "conhost.exe":
                _Terminate(h, 1)
                handles.append(h)
            elif h:
                _CloseHandle(h)
        for h in handles:
            _WaitFor(h, int(wait * 1000))
            _CloseHandle(h)
        time.sleep(0.05)
    return False


def _job_flags(breakaway: bool) -> bool:
    info = _Limits()
    info.Basic.LimitFlags = 0x2000 | (0x800 if breakaway else 0)  # kill on close, breakaway allowed
    return bool(_SetJob(_job, 9, ctypes.byref(info), ctypes.sizeof(info)))


def _tie() -> None:
    """Puts this process into a job object that ends everything in it when the process ends, also by force."""
    global _job
    _need_windows()
    _job = _CreateJob(None, None)
    if not _job or not _job_flags(False) or not _Assign(_job, _Current()):
        raise JobError("failed", "Windows does not let this step tie its helpers to itself, so it was not started.")


def spawn(args, **kw) -> subprocess.Popen:
    """Starts an ordinary helper without a window. Its output goes to the log, its input is empty. In `run` it ends
    with the command, also when that is ended by force."""
    kw.setdefault("stdin", subprocess.DEVNULL)
    kw.setdefault("stdout", 2)
    kw.setdefault("stderr", 2)
    if _WIN:
        kw["creationflags"] = kw.get("creationflags", 0) | CREATE_NO_WINDOW
    return subprocess.Popen(args, **kw)


def spawn_detached(args, *, cwd=None, env=None, log: str | os.PathLike | None = None) -> Program:
    """Starts what must outlive the command (the training), broken away from its job object, without a window. Its
    output goes to `log` (a file, appended to) or nowhere. List it in job.json at once: job.long.started(program).
    Raises JobError when Windows refuses."""
    _need_windows()
    out = open(log, "ab") if log is not None else subprocess.DEVNULL
    try:
        with _job_lock:  # (only this start may break away: a browser that tries it by itself cannot)
            if _job is not None and not _job_flags(True):
                raise JobError("failed", "Windows does not let this step start a program that outlives it.")
            try:
                child = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                         creationflags=CREATE_NO_WINDOW | _GROUP | (_BREAKAWAY if _job is not None else 0))
            except OSError:
                raise JobError("failed", "Windows did not let this step start a program that outlives it.") from None
            finally:
                if _job is not None:
                    _job_flags(False)
    finally:
        if log is not None:
            out.close()
    found = program(child.pid)  # (the Popen object holds a handle, so the id is not another program's yet)
    if found is None:
        raise JobError("failed", "A program this step started ended at once.")
    return found


def free_port() -> int:
    """A TCP port on 127.0.0.1 that is free now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass(frozen=True)
class Card:
    name: str
    total_mb: int
    free_mb: int


def cards() -> dict[str, Card]:
    """This PC's NVIDIA cards by UUID ("GPU-..."), from nvidia-smi; it only reads. Raises JobError when it cannot."""
    args = ["--query-gpu=uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    old = os.path.join(os.environ.get("ProgramFiles", "C:\\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")
    for exe in ("nvidia-smi", old):
        try:
            text = subprocess.run([exe, *args], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL,
                                  creationflags=CREATE_NO_WINDOW if _WIN else 0).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        found = {}
        for line in text.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4 and parts[0].upper().startswith("GPU-") and all(x.isdigit() for x in parts[-2:]):
                found["GPU-" + parts[0][4:].lower()] = Card(", ".join(parts[1:-2]), int(parts[-2]), int(parts[-1]))
        if found:
            return found
    raise JobError("failed", "The graphics cards of this PC cannot be read at the moment.", retry=True)


# ---- what a step works with ---------------------------------------------------------------------------------------


@dataclass
class Check:
    """What `check` answers: (code, message) problems, and what the step will need."""
    problems: list[tuple[str, str]] = field(default_factory=list)
    vram_mb: int = 0
    disk_mb: int = 0


@dataclass(frozen=True)
class Item:
    """One finished item of the step before. `correction`: the caption the user wrote, or None."""
    id: str
    file: str
    sha256: str
    data: dict  # its entry in that result.json (save, strength, caption, ...)
    correction: str | None = None


class Source:
    """The result of the step before: `items` are its finished items that the user did not untick, in order. Every
    file is checked against its SHA-256 before it is given out; one that changed is `failed`, with its name."""

    def __init__(self, request: dict):
        i = request["input"]
        self.folder = Path(i["folder"])
        try:
            r = _read_json(self.folder / "result.json", 128 * 1024 * 1024)
        except (OSError, ValueError):
            r = None
        if not result_ok(r):
            raise JobError("failed", "The result of the step before cannot be read.")
        self.kind: str = r["kind"]
        self.summary: dict = r["summary"]
        self.unticked = set(i["leaveOut"])
        self.all: list[dict] = r["items"]  # every item, left out ones too
        self.items = [Item(x["id"], x["file"], x["sha256"], x, i["captions"].get(x["id"]))
                      for x in self.all if x["state"] == "done" and x["id"] not in self.unticked]
        self.by_id = {x.id: x for x in self.items}
        self.ids = {x["id"] for x in self.all}

    def file(self, name: str, sha256: str) -> Path:
        """The path of a file of the step before, once it was checked."""
        path = self.folder.joinpath(*name.split("/"))
        if _hash(path) != sha256:
            raise JobError("failed", f"The file {name} of the step before is missing or has changed.")
        return path

    def path(self, item: Item) -> Path:
        return self.file(item.file, item.sha256)

    def read(self, item: Item) -> bytes:
        try:
            data = _steady(self.folder.joinpath(*item.file.split("/")).read_bytes)
        except OSError:
            data = b""
        if hashlib.sha256(data).hexdigest() != item.sha256:
            raise JobError("failed", f"The file {item.file} of the step before is missing or has changed.")
        return data

    def caption(self, item: Item) -> str | None:
        """Its caption: the user's correction, else the caption file of the step before, else None."""
        if item.correction is not None:
            return item.correction
        c = item.data.get("caption")
        if not c:
            return None
        try:
            return self.file(c["file"], c["sha256"]).read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            raise JobError("failed", f"The caption {c['file']} of the step before cannot be read.") from None


class Long:
    """job.json, the truth about a long job (docs/job-contract.md, Long jobs). Before anything is started: ask(),
    which saves a new key and the state `asked`; once the job is seen: started(programs); at its end: ended(). A
    machine it rents: Job.rental(). `request` is the one the job was started with: it says whether a rental may be held."""

    def __init__(self, out: Path, request: dict | None = None):
        self._file, self._request = out / "job.json", request
        self._lock = threading.Lock()
        self.data: dict | None = None
        self.reload()

    def reload(self) -> None:
        try:
            data = _read_json(self._file, 8 * 1024 * 1024)
        except FileNotFoundError:
            data = None
        except (OSError, ValueError):
            data = False
        if data is not None and not job_ok(data, self._request):
            raise JobError("failed", "It cannot be read whether a long job of this step still runs.")
        self.data = data

    key = property(lambda self: self.data["key"] if self.data else None)
    state = property(lambda self: self.data["state"] if self.data else None)
    open = property(lambda self: self.state in ("asked", "started"))
    app = property(lambda self: (self.data or {}).get("app", {}), doc="What the app saved with ask().")

    @property
    def programs(self) -> list[Program]:
        return [Program(p["pid"], p["startedAt"], p["exe"]) for p in (self.data or {}).get("programs", [])]

    @property
    def rentals(self) -> list[dict]:
        """Every rental of the step, those of its earlier jobs too."""
        return [dict(r) for r in (self.data or {}).get("rentals", [])]

    def _save(self, data: dict) -> None:
        if not job_ok(data, self._request):
            raise ValueError(f"not a valid job.json: {data!r}")
        _write_file(self._file, (_dump(data) + "\n").encode("utf-8"))
        self.data = data

    def ask(self, **app) -> str:
        """A new long job: a new key and the state `asked`, saved before anything is started. `app` is kept for the
        app (the run's folder) and comes back as `long.app`. The rentals of the job before stay listed: they cost
        money, and a stopped one still does. JobError when they leave no room for one more. Answers the key."""
        with self._lock:
            if self.open:
                raise RuntimeError("job.json names an open job: follow it, do not start a second one")
            rentals = self.rentals
            if any("held" in r for r in rentals):
                raise RuntimeError("job.json names a machine that is held for the next step: this step is over")
            if len(rentals) >= RENTALS_MAX:  # (before the new job is saved: it would stay open and could never rent)
                raise JobError("failed", f"This step has rented {RENTALS_MAX} machines already and cannot rent another one. "
                                         "Make the step again.")
            key = "rulz-flow-" + secrets.token_hex(8)
            self._save({"contract": 1, "key": key, "state": "asked", "programs": [], "rentals": rentals,
                        **({"app": app} if app else {})})
            return key

    def started(self, *programs: Program) -> None:
        """The job was seen running; `programs` are those that outlive the command (spawn_detached)."""
        with self._lock:
            if not self.open:
                raise RuntimeError("ask() first")
            known = self.data["programs"] + [p.entry for p in programs if p.entry not in self.data["programs"]]
            self._save({**self.data, "state": "started", "programs": known})

    def rental(self, key: str, **changes) -> dict:
        """Saves a new rental, or what changed of the one with this key. Steps call Job.rental(), which prints it too."""
        with self._lock:
            if not self.data:
                raise RuntimeError("ask() first")
            unknown = set(changes) - set(_RENTAL)
            if unknown:
                raise ValueError(f"a rental has no {sorted(unknown)}")
            rentals = self.rentals
            old = next((r for r in rentals if r["key"] == key), None)
            new = {**(old or {}), "key": key, **changes}
            # A machine is held only while it runs: without a word about it, one that stopped is not held any more.
            if new.get("held") is False or ("held" not in changes and new.get("state") != "running"):
                new.pop("held", None)
            # Another machine under the same key would hide the first one, which still costs money.
            if old and (new["label"] != old["label"] or (old["instance"] is not None and new["instance"] != old["instance"])):
                raise ValueError(f"the rental {key} is another machine already")
            self._save({**self.data, "rentals": [new if r is old else r for r in rentals] + ([] if old else [new])})
            return dict(new)

    def ended(self) -> None:
        """Nothing of the job runs any more (or it was let be on purpose, as a WebUI another run uses). Raises while a
        rental may still run or is not settled, but for a machine that is held."""
        with self._lock:
            if self.data:
                self._save({**self.data, "state": "ended"})

    def running(self) -> list[Program]:
        """The programs of job.json that still run: pid, start time and exe fit."""
        return [now for p in self.programs if (now := program(p.pid)) is not None and now.same(p)]


class _Watch(threading.Thread):
    """The one thread that notices STOP and the end of stdin. On Windows it never waits in a read: it asks the pipe
    with PeekNamedPipe (apps/RulzTrainer/docs/score-contract.md says why)."""

    def __init__(self, out: Path, stdin: bool):
        super().__init__(name="rulz-job-watch", daemon=True)
        self.stop, self.gone = threading.Event(), threading.Event()
        self._out, self._handle = out, None
        if stdin and _WIN and _in_fd is not None:
            try:
                self._handle = msvcrt.get_osfhandle(_in_fd)
            except OSError:
                pass

    def run(self) -> None:
        while True:
            if os.path.exists(self._out / "STOP"):
                self.stop.set()
            if self._handle is not None and not self.gone.is_set():
                waiting = _w.DWORD(0)
                if _Peek(self._handle, None, 0, None, ctypes.byref(waiting), None):
                    if waiting.value:
                        try:
                            os.read(_in_fd, waiting.value)  # (it is there, so this does not wait)
                        except OSError:
                            self.gone.set()
                elif ctypes.get_last_error() in (109, 232):  # the pipe has ended, or is being closed
                    self.gone.set()
                else:
                    self._handle = None  # not a pipe: not watched
            time.sleep(POLL)


class Job:
    """What `run` hands a step. `finished` holds the items of an earlier start of this step whose files and source are
    still right, by id: do not make them again. done(), leave_out(), progress() and note() may be called from any
    thread."""

    def __init__(self, request: dict, out: Path, watch: _Watch | None):
        self.request = request
        self.kind: str = request["kind"]
        self.settings: dict = request["settings"]
        self.out = out
        self.gpu: str | None = request["where"].get("gpu")
        self.source: Source | None = None
        self.finished: dict[str, dict] = {}
        self.long = Long(out, request)
        self._watch = watch
        self._ending = False
        self._lock = threading.RLock()
        self._items: dict[str, dict] = {}
        self._files: dict[str, tuple[str, str]] = {}  # name.casefold() -> (name, sha256) of what is in --out

    # -- stop
    @property
    def stopping(self) -> bool:
        """STOP is there: finish the item in hand, then end."""
        return self._watch is not None and self._watch.stop.is_set()

    @property
    def let_go(self) -> bool:
        """The runner is gone and no STOP: short work ends as for a stop, a long job carries on."""
        return self._watch is not None and self._watch.gone.is_set() and not self.stopping

    def check_stop(self) -> None:
        """Raises Stopped when STOP is there or the runner is gone. Call it between two items. Never raises in end()."""
        if not self._ending and self._watch is not None and (self._watch.stop.is_set() or self._watch.gone.is_set()):
            raise Stopped()

    def wait(self, seconds: float) -> None:
        """Sleeps, and raises Stopped as soon as check_stop() would."""
        until = time.monotonic() + seconds
        while True:
            self.check_stop()
            left = until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, POLL / 2))

    # -- news
    def progress(self, text: str, done: int | None = None, total: int | None = None, seconds_left: float | None = None):
        def count(v):
            return None if v is None or not _num(v, 0, 1e9) else int(v)
        fields = {"text": _clean(text, empty="Working")}
        done, total, left = count(done), count(total), count(seconds_left)
        if total is not None:
            fields.update(done=min(done or 0, total), total=total)
        elif done is not None:
            fields["done"] = done
        if left is not None:
            fields["secondsLeft"] = left
        _say("progress", **fields)

    def note(self, message: str, level: str = "info") -> None:
        """`info`, `warning`, or `waiting` (says what it waits for; the next progress() ends the wait)."""
        _say("note", level=level if level in ("info", "warning", "waiting") else "info", message=_clean(message))

    def rental(self, key: str, **changes) -> dict:
        """A rental of the long job began or changed: first into job.json, then the `rental` line. Call it before the rent
        is sent (state="asked", with every field) and at every change (only the fields that changed). The fields have the
        contract's names; `held=True` leaves the machine for the next step, `held=False` takes that back. Only the machine
        rented under this job's own key (job.long.key) can be held. Raises, and
        prints nothing, when it does not fit the contract or cannot be saved: then do not rent. Answers the whole rental."""
        rental = self.long.rental(key, **changes)
        _say("rental", **{k: v for k, v in rental.items() if k in _RENTAL})
        return rental

    # -- files
    @property
    def work(self) -> Path:
        """A private folder `.work` in --out for half-done work that Resume needs; removed when the step is done."""
        path = self.out / ".work"
        path.mkdir(exist_ok=True)
        return path

    def place(self, name: str, data: bytes | os.PathLike) -> str:
        """Writes a file of the result into --out (name relative, with /), as `<name>.part`, flushed and renamed.
        `data`: bytes, or the Path of a file to copy (text: encode it first). Answers its SHA-256."""
        if isinstance(data, str) or not isinstance(data, (bytes, bytearray, memoryview, os.PathLike)):
            raise TypeError("place() takes bytes or a Path; encode text first")
        if not _result_name(name):
            raise ValueError(f"{name!r} cannot be the name of a result file")
        target = self.out.joinpath(*name.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        sha = _write_file(target, data)
        with self._lock:
            self._files[name.casefold()] = (name, sha)
        return sha

    # -- items
    def done(self, id: str, file: str, item: Item | None = None, *, caption: str | None = None,
             problems=(), **more) -> None:
        """One item is finished. `file` (and `caption`, the name of its caption file) were written with place(), now
        or by an earlier start. `item` is the picture of the step before it was made from (not for crawl, train and
        lora-test). `problems`: what the caption check found. `more`: the kind's own fields (lora-test: save,
        strength, prompt)."""
        entry = {"id": id, "state": "done", "file": file, "sha256": self._sha(file), **more}
        if caption is not None:
            entry["caption"] = {"file": caption, "sha256": self._sha(caption), "problems": [_clean(p, 200) for p in problems]}
        self._record(entry, item)
        _say("item", id=id, state="done", file=file)

    def leave_out(self, id: str, reason: str, item: Item | None = None, **more) -> None:
        """One item is left out, with one plain sentence that says why."""
        self._record({"id": id, "state": "left-out", "reason": _clean(reason), **more}, item)
        _say("item", id=id, state="left-out", reason=_clean(reason))

    def _sha(self, name: str) -> str:
        with self._lock:
            known = self._files.get(str(name).casefold())
        if known is None or known[0] != name:
            raise ValueError(f"{name!r} was not written with place()")
        return known[1]

    def _record(self, entry: dict, item: Item | None) -> None:
        if self.kind in _NO_SOURCE:
            if item is not None:
                raise ValueError(f"a {self.kind} item comes from no picture of the step before")
            entry.update({"from": None, "source": None})
        else:
            if self.source is None or item is None or self.source.by_id.get(item.id) != item:
                raise ValueError("give the item of the step before that it was made from")
            iid = entry["id"]
            if not (iid == item.id or iid.startswith(item.id + "-")) or (iid != item.id and iid in self.source.ids):
                raise ValueError(f"the id {iid!r} must be {item.id!r} or begin with {item.id + '-'!r}, and be no other picture's")
            entry.update({"from": item.id, "source": item.sha256})
        if not _match(_ID, entry["id"]) or not _item_ok(self.kind, entry):
            raise ValueError(f"not a valid {self.kind} item: {entry!r}")
        line = (_dump(entry) + "\n").encode("utf-8")
        with self._lock:
            if _over:
                raise Stopped()
            with _steady(lambda: open(self.out / "items.jsonl", "ab")) as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self._items[entry["id"]] = entry

    def _open(self) -> None:
        """Reads items.jsonl, repairs a cut last line, and works out what is finished."""
        if self.request["input"] is not None:
            self.source = Source(self.request)
        work = hashlib.sha256(json.dumps([self.request["input"], self.settings], sort_keys=True, ensure_ascii=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        path = self.out / "items.jsonl"
        if not path.exists():
            _write_file(path, (_dump({"contract": CONTRACT, "work": work}) + "\n").encode())
        raw = _steady(path.read_bytes)
        lines = raw.split(b"\n")
        if lines[-1] == b"":
            lines.pop()
        texts = [x.decode("utf-8", "replace") for x in lines]
        found = finished_items(self.kind, work, texts)
        if found is None:
            raise JobError("bad-request", "The result folder of this step belongs to other work.")
        last_ok = len(texts) == 1 or _line_item(self.kind, texts[-1]) is not None
        if not last_ok:  # (cut off while it was written: else the next line would be glued to it)
            keep = len(raw) - len(lines[-1]) - (1 if raw.endswith(b"\n") else 0)
            with open(path, "r+b") as f:
                f.truncate(keep)
        elif not raw.endswith(b"\n"):
            with open(path, "ab") as f:
                f.write(b"\n")
        inputs = {x.id: x for x in self.source.items} if self.source else {}
        for i in found:
            if self.kind not in _NO_SOURCE and (i["from"] not in inputs or inputs[i["from"]].sha256 != i.get("source")):
                continue
            files = ([(i["file"], i["sha256"])] + ([(i["caption"]["file"], i["caption"]["sha256"])] if "caption" in i else [])
                     if i["state"] == "done" else [])  # a left-out item has no file
            if i["state"] == "done" and any(_hash(self.out.joinpath(*f.split("/"))) != s for f, s in files):
                continue
            self.finished[i["id"]] = i
            self._items[i["id"]] = i
            for f, s in files if i["state"] == "done" else []:
                self._files[f.casefold()] = (f, s)

    def _result(self, version: str, summary) -> dict:
        if not isinstance(summary, dict):
            raise TypeError("run() answers the summary, a dict")
        with self._lock:
            made = list(self._items.values())
        if self.source is not None and self.kind not in _NO_SOURCE:
            by_from: dict[str, list] = {}
            for i in made:
                by_from.setdefault(i["from"], []).append(i)
            items, silent = [], 0
            for x in self.source.all:
                if x["id"] in by_from:
                    items += by_from[x["id"]]
                elif x["id"] in self.source.unticked:
                    items.append({"id": x["id"], "state": "left-out", "from": x["id"], "reason": "left out by you"})
                elif x["state"] == "left-out":
                    items.append({"id": x["id"], "state": "left-out", "from": x["id"], "reason": x["reason"]})
                else:
                    silent += 1
            if silent:
                raise JobError("failed", f"The step said nothing about {silent} of the pictures it was given.")
            made = items
        items = [{k: v for k, v in i.items() if k != "source"} for i in made]
        if self.kind != "rental-end" and not any(i["state"] == "done" for i in items):
            raise JobError("nothing-left", "Nothing was made: no picture was left to work on.")
        result = {"contract": CONTRACT, "kind": self.kind, "version": version, "items": items, "summary": summary}
        if not result_ok(result):
            print(f"rulz_job: the result does not fit the contract: {_dump(result)[:4000]}", file=sys.stderr)
            raise JobError("failed", "The result of this step is not valid.")
        return result


class Step:
    """One kind of one app. Subclass it, set `kind`, and give options, check and run; end only for a kind with a long
    job. Import heavy libraries inside the methods."""
    kind = ""

    def needs_card(self, request: dict) -> bool:
        """True when these settings need a graphics card. main() then refuses a request without one (a problem in
        check, bad-request in run), and check() is told when the card is not in this PC. Not asked on a rented machine."""
        return False

    def can_rent(self, request: dict) -> bool:
        """True when the step can do this request on a rented machine. main() refuses every request for one otherwise."""
        return False

    def options(self) -> dict[str, list[dict]]:
        """What the user saved in the app and may pick: list name -> [{"name", "value"}], `value` the whole content,
        never a key or token. Reads only."""
        return {}

    def check(self, request: dict, source: Source | None) -> Check:
        """What is missing and what the step will need, within 60 seconds, without a model, a GPU or the network.
        `source` is None for "later" and for kinds without input."""
        return Check()

    def run(self, job: Job) -> dict:
        """Does the step and answers the summary of the result ({} for most kinds). Call job.check_stop() between
        items; account for every item of job.source with job.done() or job.leave_out()."""
        raise NotImplementedError

    def end(self, job: Job) -> None:
        """Ends the open long job of job.long, with everything it started, and calls job.long.ended(). Called after
        STOP, also when STOP was there at the start (then job.source is None and job.finished is empty)."""
        raise JobError("failed", "This step cannot end its long job.")


# ---- the command ------------------------------------------------------------------------------------------------


def _take_stdio() -> None:
    """A private copy of stdout for the lines; fd 1 points at stderr, so nothing a library or a child prints can mix
    in. stdin likewise: children get an empty one, and only the watch thread looks at the runner's pipe."""
    global _out_fd, _in_fd
    try:
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass
    try:
        _out_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    except OSError:
        pass
    try:
        _in_fd = os.dup(0)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    except OSError:
        _in_fd = None
    if _WIN:
        for fd in (_out_fd, _in_fd):
            if fd is not None:
                msvcrt.setmode(fd, os.O_BINARY)
        _SetStd(ctypes.c_ulong(-11).value, msvcrt.get_osfhandle(1))
        _SetStd(ctypes.c_ulong(-10).value, msvcrt.get_osfhandle(0))


def _args(argv: list[str]) -> tuple[str, dict]:
    if not argv or argv[0] not in ("options", "check", "run"):
        raise JobError("bad-request", "The command was not asked for options, a check or a run.")
    flags, rest = {}, argv[1:]
    while rest:
        flag = rest.pop(0)
        if flag == "--watch-stdin":
            flags[flag] = True
        elif flag in ("--kind", "--request", "--out") and rest and flag not in flags:
            flags[flag] = rest.pop(0)
        else:
            raise JobError("bad-request", "The command was started with an argument it does not know.")
    need = {"options": ("--kind",), "check": ("--kind", "--request"), "run": ("--kind", "--request", "--out")}[argv[0]]
    if any(n not in flags for n in need) or set(flags) - set(need) - ({"--watch-stdin"} if argv[0] == "run" else set()):
        raise JobError("bad-request", "The command was started without what it needs.")
    return argv[0], flags


def _request(path: str, verb: str, kind: str) -> dict:
    try:
        r = _read_json(Path(path), REQUEST_MAX)
    except (OSError, ValueError):
        raise JobError("bad-request", "The request for this step cannot be read.") from None
    if not request_ok(verb, r) or r["kind"] != kind:
        raise JobError("bad-request", "The request for this step does not fit the contract or this app.")
    return r


def _place(step: Step, request: dict) -> None:
    """Refuses a rented machine unless the step opted in with can_rent()."""
    if request["where"]["place"] != "this-pc" and not step.can_rent(request):
        raise JobError("bad-request", "This step cannot be done on a rented machine yet.")


def _card_problem(step: Step, request: dict) -> tuple[str, str] | None:
    if request["where"]["place"] != "this-pc" or not step.needs_card(request):
        return None
    gpu = request["where"]["gpu"]
    if gpu is None:
        return ("bad-request", "This step needs a graphics card, and none was chosen for it.")
    try:
        found = cards()
    except JobError as e:
        return ("missing", e.message)
    return None if gpu in found else ("missing", "The graphics card this step was set to is not in this PC.")


def _options(step: Step) -> NoReturn:
    for name, entries in (step.options() or {}).items():
        line, size, printed = [], 0, False
        base = len((PREFIX + _dump({"event": "options", "lists": {name: []}})).encode()) + 1
        for e in entries:
            ok = isinstance(e, dict) and _text(e.get("name"), 200) and e.get("value") is not None
            entry = {"name": e["name"], "value": e["value"]} if ok else None
            n = len(_dump(entry).encode()) + 1 if ok else 0
            if not ok or base + n > LINE_MAX:
                _say("note", level="warning", message=_clean(f"A saved {name} cannot be offered: it is too long or has no name."))
                continue
            if base + size + n > LINE_MAX or len(line) >= 10000:
                printed = _say("options", lists={name: line})
                line, size = [], 0
            line.append(entry)
            size += n
        if line or not printed:
            _say("options", lists={name: line})
    _end(0, "done")


def _check(step: Step, request: dict, version: str) -> NoReturn:
    i = request["input"]
    source = Source(request) if isinstance(i, dict) else None
    problems = [p for p in (_card_problem(step, request),) if p]
    if source is not None and not source.items:
        problems.append(("nothing-left", "No picture is left to work on: every one was left out."))
    c = step.check(request, source)
    problems += list(c.problems)
    clean = [{"code": code if code in ERRORS else "failed", "message": _clean(m)} for code, m in problems][:100]
    needs = {"vramMb": max(0, min(int(c.vram_mb or 0), 10 ** 9)), "diskMb": max(0, min(int(c.disk_mb or 0), 10 ** 9))}
    while not _say("check", contract=CONTRACT, version=_clean(version, 50), problems=clean, needs=needs) and clean:
        clean.pop()
    _end(0, "done")


def _lock(out: Path, watch: _Watch) -> int:
    """Takes job.lock: waits while another command holds it, then `busy`. The lock goes with this process."""
    fd = os.open(out / "job.lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0))
    until = time.monotonic() + LOCK_SECONDS
    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return fd
        except OSError:
            pass
        if watch.gone.is_set() and not watch.stop.is_set():
            _end(3)  # nothing was started
        if time.monotonic() > until:
            raise JobError("busy", "Another command still works in the result folder of this step.", retry=True)
        time.sleep(POLL / 2)


def _clear(out: Path, parts: bool) -> None:
    """Removes an old result.json and, with `parts`, what an earlier start left half written."""
    for root, dirs, files in os.walk(out) if parts else ():
        dirs[:] = [d for d in dirs if not (Path(root) == out and d.casefold() == ".work")]
        for f in files:
            if f.casefold().endswith(".part"):
                _steady(lambda: os.remove(os.path.join(root, f)))
    if (out / "result.json").exists():
        _steady(lambda: os.remove(out / "result.json"))


def _run(step: Step, request: dict, version: str, out_text: str, stdin: bool) -> NoReturn:
    _tie()
    if path_problem("folder", out_text) is not None:
        raise JobError("bad-request", "The result folder of this step is not a full path this app can use.")
    out = Path(out_text)
    i = request["input"]
    if isinstance(i, dict) and os.path.normcase(os.path.abspath(i["folder"])) == os.path.normcase(os.path.abspath(out)):
        raise JobError("bad-request", "A step cannot write into the folder of the step before.")
    out.mkdir(parents=True, exist_ok=True)
    watch = _Watch(out, stdin)
    watch.start()
    _lock(out, watch)
    job = Job(request, out, watch)
    if (out / "STOP").exists():
        _stop(step, job, True)
    problem = _card_problem(step, request)
    if problem and problem[0] == "bad-request":
        raise JobError(*problem)
    _clear(out, not job.long.open)  # (an open long job may be writing .part files of its own)
    job._open()
    if job.source is not None and not job.source.items:
        raise JobError("nothing-left", "No picture is left to work on: every one was left out.")
    try:
        summary = step.run(job)
    except Stopped:
        _stop(step, job, (out / "STOP").exists() or watch.stop.is_set())
    result = job._result(version, summary)
    job.long.reload()
    if job.long.open:
        raise JobError("failed", "This step says it is done, but its long job may still run.")
    _write_file(out / "result.json", (_dump(result) + "\n").encode("utf-8"))
    try:
        shutil.rmtree(out / ".work")
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"rulz_job: .work could not be removed: {e}", file=sys.stderr)
    _end(0, "done")


def _stop(step: Step, job: Job, stop: bool) -> NoReturn:
    """Exit 3. After STOP an open long job is ended first; when the runner is gone it is let go."""
    job.long.reload()
    if job.long.open and (stop or not job.let_go):
        job._ending = True
        step.end(job)
        job.long.reload()
        if job.long.open:
            raise JobError("failed", "The long job of this step could not be ended for certain.")
    _end(3)


def main(steps: list[type[Step]], version: str, argv: list[str] | None = None) -> NoReturn:
    """The job command of an app: `options`, `check` or `run`, as docs/job-contract.md says. Never returns."""
    _take_stdio()
    os.environ["RULZ_BACKGROUND"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # ("" would not hide the cards on Windows)
    try:
        verb, flags = _args(sys.argv[1:] if argv is None else list(argv))
        by_kind = {s.kind: s for s in steps}
        if flags["--kind"] not in by_kind:
            raise JobError("bad-request", "This version of the app cannot do this kind of step.")
        step = by_kind[flags["--kind"]]()  # (a step's own code sees no card before the request names one)
        if verb == "options":
            _options(step)
        request = _request(flags["--request"], verb, flags["--kind"])
        _place(step, request)
        gpu = request["where"].get("gpu")  # (a rented machine has none here: this PC's cards stay hidden)
        if gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        if verb == "check":
            _check(step, request, version)
        _run(step, request, version, flags["--out"], "--watch-stdin" in flags)
    except Stopped:
        _end(3)
    except BaseException as e:  # noqa: BLE001  (a library's sys.exit(0) too: never an exit 0 without done)
        _fail(e)
