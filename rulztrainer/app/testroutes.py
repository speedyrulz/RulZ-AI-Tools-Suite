"""Test LoRAs for the new UI (docs/new-ui-contract.md, "Phase 4, release 4c").

Set up a test from the runs on the Compare page, check it, start it on This PC or a Fleet instance, follow it, stop it,
read its grid, export it, blind-compare two of its columns and Pick a tested file. Every action goes through the same
webui.py functions as the classic Test LoRAs tab (Hooks.tester = webui.lt_api(): lt_form_spec, lt_validate,
lt_start_local, lt_start_remote, lt_stop_test, lt_remote_poll, lt_pull_once, lt_confined_file, lt_grid_model ...), so
the refusals and the files are the classic's.

Answers carry labels and opaque keys, never a config body, a token or an absolute path. A test downloaded from an
instance is the instance's data: its spec.json and results.json are read through one validating loader (ids, strengths,
prompt indexes and seeds checked against the spec; picture paths made again here, never taken from the file), and the
run ids and LoRA files of its contestants come from remote.json, which this PC wrote when it started the test.

Every route is a plain def (the worker pool): the start holds the model cleanup guard and the start lock, the checks
read configs and an instance is asked over ssh. An instance test's GET never waits on the instance: it answers what is
on disk and starts one background check of that test (RemoteFollower) at most every POLL_EVERY seconds."""
from __future__ import annotations

import json
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from rulztrainer import hfzip, loratest, promptcheck, testmeasures
from rulztrainer.triggers import run_trigger

from .answers import JSONResponse
from . import actions, blindpairs
from .blind import BlindError
from .runs import FolderRun, contained
from .security import ApiError

PC = "pc"
INSTANCE_RE = re.compile(r"^\d{1,12}$")
CID_RE = re.compile(r"^[cs]\d{1,3}$")
START_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
REMOTE_LORA_RE = re.compile(r"^output/([^/\\:*?\"<>|]+)/([^/\\:*?\"<>|]+\.safetensors)$", re.IGNORECASE)
DRIVE_KEY_RE = re.compile(r"^drive:([0-9a-f]{16})$")  # a pick of a LoRA in Google Drive: its uid (drivelib)
DRIVE_NAME_RE = re.compile(r"^[^/\\\x00-\x1f]+\.safetensors$")
COMPARE_MAX = 12
LIST_MAX = 300
TEXT_MAX = 200
PROMPT_MAX = 2000
POLL_EVERY = 10.0  # seconds between two checks of one instance test
BACKOFF_MAX = 120.0  # seconds: the longest wait after the instance did not answer
STARTS_KEPT = 200
ANSWERS_KEPT_FOR = 24 * 3600.0  # seconds a kept start / upload answer is never dropped (STARTS_KEPT bounds older ones)
ANSWERS_LIMIT = 10_000  # kept answers at most, whatever their age (memory only: never reached by hand)
DOWNLOADS_KEPT = 50
DRIVE_PAUSES = (15.0, 30.0, 60.0, 120.0)  # seconds between two tries of a LoRA that Google could not hand out just now
LISTING_TTL = 30.0  # seconds an instance's job list and file listings are reused by the options and the checks
INSTANCE_DEADLINE = 60.0  # seconds one options, check or start request may spend asking an instance
LOST_GRACE = 600.0  # seconds an instance may answer "No test named" for a test it had before the test counts as lost
UNCONFIRMED_GRACE_EXTRA = 300.0  # an unconfirmed start: the start's own timeout plus this before "it never started"
FOLLOWED_KEPT = 500  # tests the follower keeps notes on
JSON_MAX = 16 * 1024 * 1024  # bytes: a test file larger than this is not read
IDS_MAX = 64  # contestants and soups a test's answer shows at most
LIST_ITEMS_MAX = 256  # prompts, seeds, strengths, devices at most
EXPORT_DIR = "export"  # a test of this PC: the classic tab's own exports
EXPORT_CHECKED_DIR = "export-checked"  # a test from an instance: exports made here from the checked data only
DEFAULTS = {"name": "LoRA test", "seeds": [1, 2], "strengths": [0.8, 1.0, 1.2]}
DRIVE_ONLY_THERE = "LoRAs in Google Drive are tested on an instance only: choose one under Run on."
EXPORT_KINDS = {"grid": "grid", "scores": "xlsx", "report": "pdf"}
NO_TEST = "No such test."
NO_TESTER = "Test LoRAs is not available here."
SCORES = ("face", "body", "gold", "combined")
URL = "/api/v1/tests"


# ---------------------------------------------------------------- small helpers


_HEX = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_AMZ = re.compile(r"(?i)(x-amz-[a-z-]+=)[^&\s]+")
_AUTH = re.compile(r"(?i)\b(authorization\s*[:=]\s*)(?:(?:bearer|basic|token)\s+)?\S+")
_SECRET = re.compile(r"(?i)\b((?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|secret|password|passwd|"
                     r"pwd|key)\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s&,;]+)")
_USER_HOST = re.compile(r"\b[\w.+-]+@[A-Za-z0-9][\w.-]*\b")
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?![\w.])")
_UNC = re.compile(r"\\\\[^\s'\"<>|]+")
_WIN = re.compile(r"(?<![\w])[A-Za-z]:[\\/][^\s'\"<>|,;)]*")
_POSIX = re.compile(r"(?<![\w.:/~-])/(?:[^\s/'\"<>|,;)]+/)+[^\s/'\"<>|,;)]*")


def redact(text, limit: int = 400) -> str | None:
    """A text an answer may carry (an error, a refusal, a label or a status line from an instance), with these taken
    out: web addresses (http/https, as hfzip.scrub), hf_ tokens and Bearer values (hfzip.scrub), `Authorization:`
    values, the value after api_key, apikey, access_token, auth_token, token, secret, password, passwd, pwd or key and
    `=` or `:` (any length), X-Amz-* values ("<signature>"), hex strings of 32 or more characters ("<token>"),
    user@host and IPv4 addresses with or without a port ("<address>"), and Windows, UNC and POSIX absolute paths
    ("<path>"). Cut to `limit` characters. None stays None."""
    if text is None:
        return None
    out = []
    for line in str(text).splitlines() or [""]:
        line = hfzip.scrub(line)
        line = _AMZ.sub(r"\1<signature>", line)
        line = _AUTH.sub(r"\1<token>", line)
        line = _SECRET.sub(r"\1<token>", line)
        line = _HEX.sub("<token>", line)
        line = _USER_HOST.sub("<address>", line)
        line = _IPV4.sub("<address>", line)
        line = _UNC.sub("<path>", line)
        line = _WIN.sub("<path>", line)
        line = _POSIX.sub("<path>", line)
        out.append(line)
    return "\n".join(out)[:limit]


def _text(value, limit: int = TEXT_MAX) -> str:
    return " ".join(str(value)[:limit * 4].split())[:limit] if isinstance(value, (str, int, float)) and \
        not isinstance(value, bool) else ""


def _label(value, limit: int = TEXT_MAX) -> str:
    """A name or label from a test's files (an instance's, for a pulled test): one line, cut, redacted."""
    return redact(_text(value, limit), limit) or ""


def _id(value, pattern=None) -> str | None:
    """A string id (None for anything else: a list or a dict from a hostile file is never compared or hashed)."""
    return value if isinstance(value, str) and (pattern is None or pattern.match(value)) else None


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except OverflowError:  # (a whole number no float holds)
        return None
    return f if math.isfinite(f) else None


def _int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def skey(strength) -> str:
    return blindpairs.test_strength_key(strength)


def _read(path: Path, max_bytes: int = JSON_MAX):
    try:
        if Path(path).stat().st_size > max_bytes:
            return None
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def step_of(label) -> int | None:
    """A LoRA file's step from its short label (a step save "000500" or "500"); None for final, best and others."""
    return int(label) if isinstance(label, str) and label.isdecimal() else None  # ("²".isdigit() is True)


def default_file(files: list[dict], want: int | None, final_step: int | None) -> str | None:
    """The file a test of a Compare run starts with at slider step `want`: the step save with the largest step at or
    below it (the final file counts as saved at `final_step`, the run's last step, when that is known), else the final
    file, else the best one, else the newest file."""
    if not files:
        return None
    steps = []
    for f in files:
        s = f.get("step")
        if s is None and f.get("label") == "final":
            s = final_step
        if s is not None and (want is None or s <= want):
            steps.append((s, f["label"] == "final", f["key"]))
    if steps:
        return max(steps)[2]
    for label in ("final", "best"):
        hit = next((f for f in files if f.get("label") == label), None)
        if hit is not None:
            return hit["key"]
    return files[-1]["key"]


# ---------------------------------------------------------------- reading a test (instance data checked here)


def _companions(raw, key: str = "name") -> list[dict]:
    """A test's Also load files as the answers carry them: names (never a folder of this or another computer) and
    strengths, with how much of each matched when results say so. key: what holds the file in raw (a spec's "path")."""
    lo, hi = loratest.STRENGTH_RANGE
    out = []
    for c in (raw if isinstance(raw, list) else [])[:loratest.MAX_COMPANIONS]:
        name = _file_name(c.get(key)) if isinstance(c, dict) else None
        s = _num(c.get("strength")) if isinstance(c, dict) else None
        if name is None or s is None or not lo <= s <= hi:
            continue
        item = {"name": name, "strength": s}
        if key == "name":
            item.update({k: _count(c.get(k)) for k in ("matched", "missed", "unread")},
                        warning=redact(_text(c.get("warning"), 400)) or None)
        out.append(item)
    return out


def clean_spec(raw) -> dict:
    """A test's spec as the answers use it, checked: contestants [{id, label, kind, run_id?, lora?}], soups [{id,
    label, of}], prompts [text], prompt_kinds, seeds (whole numbers), strengths (in loratest.STRENGTH_RANGE), devices
    (cuda:N), name. Entries that do not pass are left out (a pulled spec came from an instance)."""
    raw = raw if isinstance(raw, dict) else {}

    def items(key: str) -> list:
        v = raw.get(key)
        return v[:LIST_ITEMS_MAX * 4] if isinstance(v, list) else []

    contestants, seen = [], set()
    for c in items("contestants"):
        cid = _id(c.get("id"), CID_RE) if isinstance(c, dict) else None
        if cid and cid.startswith("c") and cid not in seen and len(seen) < IDS_MAX:
            seen.add(cid)
            contestants.append({"id": cid, "label": _label(c.get("label")) or cid, "kind": "file",
                                "run_id": _id(c.get("run_id")), "lora": _id(c.get("lora"))})
    soups = []
    for s in items("soups"):
        sid = _id(s.get("id"), CID_RE) if isinstance(s, dict) else None
        of = list(dict.fromkeys(o for o in (s.get("of") if isinstance(s, dict) and isinstance(s.get("of"), list)
                                            else [])[:IDS_MAX] if _id(o) in seen and o.startswith("c")))
        if sid and sid.startswith("s") and sid not in seen and len(of) >= 2 and len(seen) < IDS_MAX:
            seen.add(sid)
            soups.append({"id": sid, "label": _label(s.get("label")) or sid, "kind": "soup", "of": of})
    prompts = [" ".join(p[:PROMPT_MAX * 2].split())[:PROMPT_MAX] for p in items("prompts")
               if isinstance(p, str)][:LIST_ITEMS_MAX]
    kinds = [k if isinstance(k, str) and k in loratest.KINDS else "both" for k in items("prompt_kinds")][:len(prompts)]
    kinds += ["both"] * (len(prompts) - len(kinds))
    seeds = list(dict.fromkeys(s for s in items("seeds") if _int(s) is not None))[:LIST_ITEMS_MAX]
    lo, hi = loratest.STRENGTH_RANGE
    strengths, keys = [], set()
    for s in items("strengths"):
        f = _num(s)
        if f is not None and lo <= f <= hi and skey(f) not in keys and len(strengths) < LIST_ITEMS_MAX:
            keys.add(skey(f))
            strengths.append(f)
    devices = list(dict.fromkeys(d for d in items("devices") if _id(d, loratest.DEVICE_RE)))[:LIST_ITEMS_MAX]
    once = loratest.without_once(raw, strengths)
    if loratest.picture_count(len(seen), strengths, len(prompts), len(seeds), once) > loratest.MAX_CELLS:
        # more pictures than any test may render: a broken or hostile file; shown without its grid
        contestants, soups, prompts, kinds, seeds, strengths = [], [], [], [], [], []
    return {"name": _label(raw.get("name")) or "LoRA test", "contestants": contestants, "soups": soups,
            "prompts": prompts, "prompt_kinds": kinds, "seeds": seeds, "strengths": strengths, "devices": devices,
            "without_once": raw.get("without_once") is True, "created": _text(raw.get("created"), 40) or None,
            "companions": _companions(raw.get("companions"), "path")}


def clean_results(raw, spec: dict) -> dict | None:
    """A test's results.json checked against its (checked) spec: only cells, columns, best strengths and the winner
    of contestants, strengths, prompt indexes and seeds the spec has; picture paths made here (loratest.image_rel),
    scores numbers or null. None when there is no results file."""
    if not isinstance(raw, dict):
        return None
    ids = [c["id"] for c in spec["contestants"]] + [s["id"] for s in spec["soups"]]
    strengths = {skey(s): s for s in spec["strengths"]}
    seeds = set(spec["seeds"])
    n_prompts = len(spec["prompts"])
    labels = {c["id"]: c["label"] for c in spec["contestants"] + spec["soups"]}
    kinds = {c["id"]: c["kind"] for c in spec["contestants"] + spec["soups"]}

    def items(key: str, cap: int) -> list:
        v = raw.get(key)
        return v[:cap] if isinstance(v, list) else []

    for c in items("contestants", IDS_MAX * 4):
        cid = _id(c.get("id")) if isinstance(c, dict) else None
        if cid in labels and _label(c.get("label")):
            labels[cid] = _label(c.get("label"))

    def strength(v):
        f = _num(v)
        return strengths.get(skey(f)) if f is not None else None

    cells, seen = [], set()
    for c in items("cells", loratest.MAX_CELLS * 4):
        if not isinstance(c, dict):
            continue
        cid, s, pi, seed = _id(c.get("contestant")), strength(c.get("strength")), _int(c.get("prompt")), \
            _int(c.get("seed"))
        if cid not in labels or s is None or pi is None or not 0 <= pi < n_prompts or seed not in seeds:
            continue
        k = (cid, skey(s), pi, seed)
        if k in seen:
            continue
        seen.add(k)
        cells.append({"contestant": cid, "strength": s, "prompt": pi, "seed": seed,
                      "image": loratest.image_rel(cid, s, pi, seed), **{n: _num(c.get(n)) for n in SCORES},
                      **_measured(c, CELL_MEASURES)})
    columns, col_seen = [], set()
    for c in items("columns", IDS_MAX * LIST_ITEMS_MAX):
        if not isinstance(c, dict) or _id(c.get("contestant")) not in labels or strength(c.get("strength")) is None:
            continue
        k = (c["contestant"], skey(strength(c.get("strength"))))
        if k in col_seen:
            continue
        col_seen.add(k)
        columns.append({"contestant": c["contestant"], "strength": strength(c.get("strength")),
                        **{n: _num(c.get(n)) for n in SCORES}, "n": max(0, _int(c.get("n")) or 0),
                        **_measured(c, COLUMN_MEASURES)})
    best_raw = raw.get("best_strength") if isinstance(raw.get("best_strength"), dict) else {}
    best = {cid: strength(best_raw.get(cid)) for cid in ids}
    win_raw = raw.get("winner") if isinstance(raw.get("winner"), dict) else None
    winner = None
    if win_raw and _id(win_raw.get("contestant")) in labels and strength(win_raw.get("strength")) is not None:
        winner = {"contestant": win_raw["contestant"], "strength": strength(win_raw.get("strength")),
                  "combined": _num(win_raw.get("combined"))}
    render_raw = raw.get("render") if isinstance(raw.get("render"), dict) else {}
    gpus = render_raw.get("gpus")
    render = {k: _num(render_raw.get(k)) for k in ("width", "height", "steps", "cfg", "seconds")}
    for k in ("width", "height", "steps"):
        render[k] = int(render[k]) if render[k] is not None and render[k].is_integer() else render[k]
    render["gpus"] = len(gpus) if isinstance(gpus, list) else None
    measures = None  # (None: a test without the extra measures, from an older Trainer)
    if isinstance(raw.get("measures"), dict):
        measures = {}
        for name in ("clarity", "framing", "copy"):
            m = raw["measures"].get(name) if isinstance(raw["measures"].get(name), dict) else {}
            measures[name] = {"ok": m.get("ok") is True, "note": redact(m.get("note"))}
            if name == "copy":
                measures[name].update(limit=_num(m.get("limit")), baseline=_num(m.get("baseline")))
    suggested = None
    sug = raw.get("suggested") if isinstance(raw.get("suggested"), dict) else None
    if sug is not None:
        cid, s = _id(sug.get("contestant")), strength(sug.get("strength"))
        picked = cid in labels and s is not None and not testmeasures.is_base(s)
        left = sug.get("not_checked") if isinstance(sug.get("not_checked"), list) else []
        suggested = {"contestant": cid if picked else None, "strength": s if picked else None,
                     "why": redact(sug.get("why")) or "", "not_checked": [_text(x, 80) for x in left[:8]
                                                                          if isinstance(x, str)]}
    return {"complete": raw.get("complete") is True, "scale": raw.get("scale") if raw.get("scale") in
            ("run", "references") else None, "scale_note": redact(raw.get("scale_note")) or "",
            "contestants": [{"id": i, "label": labels[i], "kind": kinds[i]} for i in ids],
            "cells": cells, "columns": columns, "best_strength": best, "winner": winner, "render": render,
            "measures": measures, "suggested": suggested, "companions": _companions(raw.get("companions"))}


def _flag(v):
    return v if isinstance(v, bool) else None


def _count(v) -> int | None:
    n = _int(v)
    return None if n is None or n < 0 else n


def _framing(v) -> dict | None:
    if not isinstance(v, dict):
        return None
    out = {k: _count(v.get(k)) for k in ("kept", "counted", "base_miss")}
    return out if None not in out.values() and out["kept"] <= out["counted"] else None


def _file_name(v) -> str | None:
    """A training photo's file name, never a folder of this or another computer."""
    return (_label(v.replace("\\", "/").rsplit("/", 1)[-1]) or None) if isinstance(v, str) else None


# the extra keys a test's measures add to its cells and columns (testmeasures.py), each with how it is checked
CELL_MEASURES = {"clarity": _num, "frame": lambda v: v if v in promptcheck.EXPECTS else None, "kept": _flag,
                 "copy": _num, "copy_of": _file_name}
COLUMN_MEASURES = {"clarity": _num, "soft": _flag, "framing": _framing, "copy": _num, "copied": _count,
                   "copy_limit": _num}


def _measured(entry: dict, keys: dict) -> dict:
    """An entry's measure keys, checked; only those it has, so an old test's cells and columns stay as they were."""
    return {k: check(entry[k]) for k, check in keys.items() if k in entry}


class TestFolder:
    """One test folder, read and checked: where ("pc" or an instance id), id, dir, spec (clean_spec), status, results
    (clean_results or None), mark (remote.json, for an instance test)."""

    def __init__(self, where: str, tid: str, d: Path, root: Path, raw_spec, status, raw_results, mark):
        self.where, self.id, self.dir, self.root = where, tid, d, root
        self.instance = None if where == PC else where
        self.spec = clean_spec(raw_spec)
        self.status = status if isinstance(status, dict) else None
        self.results = clean_results(raw_results, self.spec)
        self.mark = mark if isinstance(mark, dict) else {}
        self.state = "unknown"  # (open_test sets it: state_of)

    @property
    def url(self) -> str:
        return f"{URL}/{self.where}/{self.id}"

    def run_ids(self) -> dict:
        """{contestant: Previous Runs record id}: a test of this PC its spec's, an instance test only what remote.json
        kept (what this PC sent), never the downloaded spec's."""
        if self.instance is None:
            return {c["id"]: c["run_id"] for c in self.spec["contestants"]}
        kept = self.mark.get("run_ids") if isinstance(self.mark.get("run_ids"), dict) else {}
        return {c["id"]: kept.get(c["id"]) if isinstance(kept.get(c["id"]), str) else None
                for c in self.spec["contestants"]}


def vote_test_labeler(T):
    """For Your votes: a function item -> readable name of a Test LoRAs column ("<test name> · <LoRA label> at
    strength 1.00"), read from the test's folder on this PC or from a test downloaded from an instance (its checked
    spec), or None when the test is not here any more (the table then shows the classic text). None without a
    tester. Each test folder is read once per call of the summary."""
    if T is None:
        return None
    specs: dict[str, dict | None] = {}

    def find(tid: str) -> dict | None:
        if tid in specs:
            return specs[tid]
        got = None
        try:
            roots = [T.tests_root(None)]
            pulls = T.pulls()
            if pulls is not None and Path(pulls).is_dir():
                roots += [p / "_tests" for p in sorted(Path(pulls).iterdir())[:500]
                          if p.is_dir() and INSTANCE_RE.match(p.name)]
            for root in roots:
                d = Path(root) / tid if root is not None else None
                if d is not None and not d.is_symlink() and d.is_dir() and (d / "spec.json").is_file():
                    got = clean_spec(_read(d / "spec.json"))
                    break
        except OSError:
            got = None
        specs[tid] = got
        return got

    def label(item: dict) -> str | None:
        tid, cid = _id(item.get("test"), loratest.TEST_ID_RE), _id(item.get("contestant"))
        s = _num(item.get("strength"))
        if tid is None or cid is None or s is None:
            return None
        spec = find(tid)
        if spec is None:
            return None
        who = next((c["label"] for c in spec["contestants"] + spec["soups"] if c["id"] == cid), cid)
        return f"{spec['name']} · {who} at strength {s:.2f}"

    return label


def parse_where(where) -> str:
    if where == PC or (isinstance(where, str) and INSTANCE_RE.match(where)):
        return where
    raise ApiError(404, "test", NO_TEST)


def open_test(T, where, tid) -> TestFolder:
    """The test folder of where/id (404 for anything else: a bad id, a link, a folder not directly in the tests
    folder)."""
    where = parse_where(where)
    if not isinstance(tid, str) or not loratest.TEST_ID_RE.match(tid):
        raise ApiError(404, "test", NO_TEST)
    root = T.tests_root(None if where == PC else where)
    if root is None:
        raise ApiError(404, "test", NO_TEST)
    d = Path(root) / tid
    try:
        if d.is_symlink() or not d.is_dir() or d.resolve().parent != Path(root).resolve():
            raise ApiError(404, "test", NO_TEST)
    except OSError:
        raise ApiError(404, "test", NO_TEST) from None
    mark = _read(d / T.remote_mark) if where != PC else None
    t = TestFolder(where, tid, d, Path(root), _read(d / "spec.json"), _read(d / "status.json"),
                   _read(d / "results.json"), mark)
    t.state = state_of(T, d, t.status, where != PC)
    return t


def state_of(T, d: Path, status, remote: bool) -> str:
    """The state a test shows, always one of T.state_words' words ("unknown" for anything else). An instance test's
    (remote: a folder under the Fleet downloads folder, with or without remote.json) is the one in its status.json,
    never one made from a pid, which is not a process of this PC."""
    try:
        st = T.state(d, status if isinstance(status, dict) else None, remote)
    except Exception:  # noqa: BLE001  (a hostile or broken status.json)
        st = "unknown"
    return st if isinstance(st, str) and st in T.state_words else "unknown"


# ---------------------------------------------------------------- start keys, the instance follower, downloads


class StartKeys:
    """POST /tests is idempotent by its start_key, and a key belongs to one draft (its fingerprint): the first request
    starts; a repeat gets the first answer (its status code too); a repeat while the first is still on its way is
    refused (BUSY); the same key with another draft is refused (MISMATCH). Every answer after which a test may run
    (started, may have started, a local launch that failed with its test saved, a start whose folder here could not be
    made) is kept, the last `cap` of them; a clean refusal is not kept, so the same key may try again. keep_for: an
    answer younger than this many seconds is never dropped for the cap (the routes pass ANSWERS_KEPT_FOR, so a retry
    of a press within a day never starts a second run or upload); `limit` bounds the kept answers whatever their age."""

    BUSY = object()
    MISMATCH = object()

    def __init__(self, cap: int = STARTS_KEPT, keep_for: float = 0.0, clock=time.time, limit: int = ANSWERS_LIMIT):
        self._lock = threading.Lock()
        self._done: OrderedDict[str, tuple[str, int, dict, float]] = OrderedDict()
        self._busy: dict[str, str] = {}
        self.cap, self.keep_for, self.clock, self.limit = cap, keep_for, clock, max(cap, limit)

    def begin(self, key: str, fingerprint: str = ""):
        """None: go ahead (finish() must follow); BUSY; MISMATCH; or the kept (status, answer)."""
        with self._lock:
            if key in self._done:
                fp, status, answer, _ = self._done[key]
                return (status, answer) if fp == fingerprint else self.MISMATCH
            if key in self._busy:
                return self.BUSY if self._busy[key] == fingerprint else self.MISMATCH
            self._busy[key] = fingerprint
            return None

    def forget(self, key: str, start_id: str) -> None:
        """Free a key whose kept answer is that of this Google Drive start (DriveStarts): it started nothing."""
        with self._lock:
            if key in self._done and (self._done[key][2].get("start") or {}).get("id") == start_id:
                del self._done[key]

    def finish(self, key: str, answer: dict | None, status: int = 200) -> None:
        with self._lock:
            fp = self._busy.pop(key, "")
            if answer is not None:
                now = self.clock()
                self._done[key] = (fp, status, answer, now)
                while len(self._done) > self.cap:
                    oldest = next(iter(self._done.values()))
                    if now - oldest[3] < self.keep_for and len(self._done) <= self.limit:
                        break
                    self._done.popitem(last=False)


def fingerprint(draft) -> str:
    import hashlib

    try:
        text = json.dumps(draft, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        text = repr(draft)
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _spawn(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="rulz-tests").start()


class RemoteFollower:
    """Follows tests on instances off the request path: kick() starts at most one check per test at a time and at
    most every `every` seconds (longer after the instance did not answer, up to BACKOFF_MAX); a check asks
    test-status (tester.poll writes status.json) and, once the test has ended, downloads it once (tester.pull:
    lt_pull_once, which shares the classic tab's lock). info() is what the test's answer shows as `contact`."""

    def __init__(self, tester, clock=time.time, spawn=_spawn, every: float = POLL_EVERY):
        self.t, self.clock, self.spawn, self.every = tester, clock, spawn, every
        self._lock = threading.Lock()
        self._info: dict[tuple[str, str], dict] = {}

    def _entry(self, key) -> dict:
        e = self._info.get(key)
        if e is None:
            while len(self._info) >= FOLLOWED_KEPT:  # the oldest note that is not in a check goes
                old = next((k for k, v in self._info.items() if not v["busy"]), None)
                if old is None:
                    break
                del self._info[old]
            e = self._info[key] = {"busy": False, "next_at": 0.0, "last_answer": None, "last_try": None,
                                   "error": None, "fails": 0, "pull_error": None, "pull_given_up": False,
                                   "missing_since": None, "note": None}
        return e

    def info(self, iid: str, tid: str) -> dict:
        with self._lock:
            e = dict(self._entry((str(iid), str(tid))))
        now = self.clock()
        state = "checking" if e["busy"] else "no_answer" if e["fails"] else "ok" if e["last_answer"] else "waiting"
        return {"state": state, "last_answer": e["last_answer"], "last_try": e["last_try"], "error": e["error"],
                "retry_in": max(0, round(e["next_at"] - now)) if e["fails"] else None,
                "pull_error": e["pull_error"], "note": e["note"]}

    def given_up(self, iid: str, tid: str) -> bool:
        """True when the download of this ended test was refused for good (nothing more to check)."""
        with self._lock:
            e = self._info.get((str(iid), str(tid)))
            return bool(e and e["pull_given_up"])

    def _missing(self, key, dest: Path, mark: dict, now: float) -> None:
        """The instance answered that it has no such test. An unconfirmed start may still be on its way (the instance
        checks the spec before it makes the test): failed only once the start's own timeout and a margin have passed
        since the start (spec.json's time). A test it had (confirmed) counts as lost after LOST_GRACE seconds of such
        answers (state "lost": not active, nothing to stop)."""
        iid, tid = key
        if mark.get("unconfirmed"):
            try:
                since = (dest / "spec.json").stat().st_mtime
            except OSError:
                since = now
            grace = float(getattr(self.t, "start_timeout", 600)) + UNCONFIRMED_GRACE_EXTRA
            if now - since >= grace:
                loratest.write_json(dest / "status.json", {
                    "state": "failed", "test_id": tid, "pid": None,
                    "error": "The instance has no such test: the start did not reach it. Start the test again."})
                self.t.mark(dest, iid, tid, pulled=bool(mark.get("pulled")), unconfirmed=False)
                note = None
            else:
                note = "The instance does not have this test yet; its start may still be on its way."
            with self._lock:
                self._entry(key).update(error=None, fails=0, last_answer=now, last_try=now, next_at=now + self.every,
                                        note=note)
            return
        on_disk = (_read(dest / "status.json") or {}).get("state")
        if on_disk in loratest.FINAL_STATES:  # it ended here already: never rewritten; its download cannot come
            with self._lock:
                self._entry(key).update(error=None, fails=0, last_answer=now, last_try=now, pull_given_up=True,
                                        next_at=now + self.every, note="The instance does not have this test any more.",
                                        pull_error="The instance no longer has this test's files to download.")
            return
        with self._lock:
            e = self._entry(key)
            if e["missing_since"] is None:
                e["missing_since"] = now
            lost = now - e["missing_since"] >= LOST_GRACE
            e.update(error=None, fails=0, last_answer=now, last_try=now, next_at=now + self.every,
                     note=None if lost else "The instance does not have this test any more.")
        if lost:
            loratest.write_json(dest / "status.json", {
                "state": getattr(self.t, "lost_state", "lost"), "test_id": tid, "pid": None,
                "error": f"Instance {iid} no longer has this test (it may have been restarted or its files removed)."})

    def kick(self, iid: str, tid: str, dest: Path) -> bool:
        key = (str(iid), str(tid))
        with self._lock:
            e = self._entry(key)
            if e["busy"] or self.clock() < e["next_at"]:
                return False
            e["busy"] = True
        try:
            self.spawn(lambda: self._run(key, Path(dest)))
        except Exception:  # noqa: BLE001  (no thread: try again on the next kick)
            with self._lock:
                self._entry(key)["busy"] = False
            return False
        return True

    def _run(self, key, dest: Path) -> None:
        iid, tid = key
        try:
            try:
                status, err = self.t.poll(iid, dest, tid)
            except (Exception, SystemExit) as ex:  # noqa: BLE001  (ssh down, the instance gone)
                status, err = None, str(ex) or type(ex).__name__
            mark = _read(dest / self.t.remote_mark) or {}
            now = self.clock()
            if status is None:
                if isinstance(err, str) and "No test named" in err:  # an answer: the instance lacks the test
                    self._missing(key, dest, mark, now)
                    return
                with self._lock:
                    e = self._entry(key)
                    e["fails"] += 1
                    e.update(error=redact(err), last_try=now,
                             next_at=now + min(BACKOFF_MAX, self.every * (2 ** min(e["fails"], 6))))
                return
            if mark.get("unconfirmed"):  # (lt_remote_poll clears it too, for the classic tab's checks)
                self.t.mark(dest, iid, tid, pulled=bool(mark.get("pulled")), unconfirmed=False)
            with self._lock:
                self._entry(key).update(error=None, fails=0, last_answer=now, last_try=now, next_at=now + self.every,
                                        missing_since=None, note=None)
            if isinstance(status, dict) and status.get("state") in loratest.FINAL_STATES and not mark.get("pulled"):
                with self._lock:
                    given_up = self._entry(key)["pull_given_up"]
                if not given_up:
                    self._pull(key, dest)
        finally:
            with self._lock:
                self._entry(key)["busy"] = False

    def _pull(self, key, dest: Path) -> None:
        iid, tid = key
        refused = getattr(self.t, "pull_refused", None) or ()
        try:
            self.t.pull(iid, dest, tid)
            err, permanent = None, False
        except (Exception, SystemExit) as ex:  # noqa: BLE001
            # webui.LtPullRefused (a link, a folder outside, a listing entry that would leave the test folder, a bad
            # id): not tried again. Anything else (the copy broke, a folder move): tried again on the next check.
            err, permanent = str(ex) or type(ex).__name__, bool(refused) and isinstance(ex, refused)
        with self._lock:
            self._entry(key).update(pull_error=redact(err), pull_given_up=permanent)


class Downloads:
    """Pick's "Download from instance N": one background copy per (instance, job, file) at a time
    (tester.fetch_lora: webui.lt_fetch_lora, or the fetch start() is given), with its progress; the last
    DOWNLOADS_KEPT are kept."""

    def __init__(self, tester, clock=time.time, spawn=_spawn):
        self.t, self.clock, self.spawn = tester, clock, spawn
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()

    def start(self, iid: str, job: str, name: str, fetch=None) -> dict:
        """fetch(progress=, on_size=): how the file comes to <downloads>/<instance>/<job>/<file> when not from there."""
        fetch = fetch or (lambda **k: self.t.fetch_lora(iid, job, name, **k))
        with self._lock:
            for did, j in self._jobs.items():
                if (j["instance"], j["job"], j["file"]) == (iid, job, name) and j["state"] == "running":
                    return self._view(did, j)
            did = secrets.token_urlsafe(12)
            j = {"instance": iid, "job": job, "file": name, "state": "running", "bytes": 0, "size": None,
                 "error": None, "started": self.clock(), "ended": None}
            self._jobs[did] = j
            while len(self._jobs) > DOWNLOADS_KEPT:
                old = next(iter(self._jobs))
                if self._jobs[old]["state"] == "running":
                    break
                self._jobs.popitem(last=False)
        self.spawn(lambda: self._run(did, fetch))
        with self._lock:
            return self._view(did, self._jobs[did])

    def _run(self, did: str, fetch) -> None:
        with self._lock:
            j = self._jobs[did]

        def progress(nbytes, _files=0):
            with self._lock:
                j["bytes"] += int(nbytes or 0)

        def on_size(size):
            with self._lock:
                j["size"] = size

        try:
            fetch(progress=progress, on_size=on_size)
            state, err = "done", None
        except (Exception, SystemExit) as ex:  # noqa: BLE001
            state, err = "failed", redact(str(ex) or type(ex).__name__)
        with self._lock:
            j.update(state=state, error=err, ended=self.clock())
            if state == "done" and j["size"] is not None:
                j["bytes"] = j["size"]

    @staticmethod
    def _view(did: str, j: dict) -> dict:
        frac = None
        if j["size"]:
            frac = min(1.0, j["bytes"] / j["size"])
        return {"id": did, "state": j["state"], "instance": j["instance"], "job": j["job"], "file": j["file"],
                "bytes": j["bytes"], "size": j["size"], "frac": frac, "error": j["error"],
                "fetched": fetched_urls(j["instance"], j["job"], j["file"]) if j["state"] == "done" else None}

    def get(self, did: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(str(did))
            return self._view(str(did), j) if j is not None else None

    def running(self, iid: str, job: str, name: str) -> bool:
        """True while a copy of that file is going on (its file is not offered as here until it is done)."""
        with self._lock:
            return any((j["instance"], j["job"], j["file"]) == (str(iid), job, name) and j["state"] == "running"
                       for j in self._jobs.values())


class DriveStarts:
    """The starts whose LoRAs an instance first fetches from Google Drive: one background job for each, which has them
    fetched (tester.send_drive_lora) and then starts the test (tester.start_remote). States: fetching, starting (the
    test is being sent: no cancel any more), and at the end started, unknown (it may have started), failed or cancelled
    (nothing was started). Kept in memory only: a Trainer that is closed on the way starts nothing, and what the
    instance has of a file is used by the next start.

    One job at a time for an instance. A press (key) has one job; begin() gives another one only after it failed."""

    ENDED = ("started", "unknown", "failed", "cancelled")

    def __init__(self, tester, clock=time.time, spawn=_spawn, wait=None):
        """wait(event, seconds) -> whether the event came (tests)."""
        self.t, self.clock, self.spawn = tester, clock, spawn
        self.wait = wait or (lambda event, seconds: event.wait(seconds))
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()

    def begin(self, key: str, iid: str, spec: dict, loras: list[dict], pictures: int, on_started=None) -> dict | None:
        """The view of the new job; None when another one is on its way to that instance. loras: [{"cid", "uid",
        "name", "size", "settings"}]. on_started(test id): called once the test has a folder here."""
        with self._lock:
            if any(j["instance"] == iid and j["state"] not in self.ENDED for j in self._jobs.values()):
                return None
            sid = secrets.token_urlsafe(12)
            files = {(f["uid"], f["name"], f["settings"]): f for f in loras}
            j = {"id": sid, "key": key, "instance": iid, "spec": spec, "loras": loras, "files": list(files.values()),
                 "state": "fetching", "done": 0, "at": 0, "note": None, "error": None, "test_id": None, "message": None,
                 "folder": False, "pictures": pictures, "created": self.clock(), "ended": None,
                 "cancel": threading.Event(), "on_started": on_started}
            self._jobs[sid] = j
            for old in list(self._jobs):
                if len(self._jobs) <= DOWNLOADS_KEPT:
                    break
                if self._jobs[old]["state"] in self.ENDED:
                    del self._jobs[old]
            view = self._view(j)
        self.spawn(lambda: self._run(j))
        return view

    def _set(self, j: dict, **changes) -> None:
        with self._lock:
            j.update(changes)

    def _run(self, j: dict) -> None:
        try:
            for i, lora in enumerate(j["files"]):
                self._set(j, at=i)
                self._fetch(j, lora)
                with self._lock:
                    j["done"] = sum(f["size"] for f in j["files"][:i + 1])
            with self._lock:  # (a cancel comes before this, or not at all)
                if j["cancel"].is_set():
                    raise InterruptedError
                j.update(state="starting", note=None)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            if j["cancel"].is_set():
                self._set(j, state="cancelled", note=None, ended=self.clock())
            else:
                self._set(j, state="failed", note=None, ended=self.clock(), error=self._words(e))
            return
        try:
            got = self.t.start_remote(j["instance"], j["spec"], {f["cid"]: {"uid": f["uid"], "name": f["name"]}
                                                                 for f in j["loras"]})
        except (Exception, SystemExit) as e:  # noqa: BLE001  (it may have been sent: never a second time)
            got = {"test_id": j["spec"]["test_id"], "started": None, "folder": False,
                   "message": f"The test may have started: {self._words(e)}"}
        if got.get("test_id") is None:  # not sent, or refused
            self._set(j, state="failed", error=redact(got["message"]), ended=self.clock())
            return
        self._set(j, state="started" if got["started"] else "unknown", test_id=got["test_id"], ended=self.clock(),
                  message=redact(got["message"]), folder=bool(got.get("folder", True)))
        if j["folder"] and j["on_started"] is not None:
            j["on_started"](got["test_id"])

    def _fetch(self, j: dict, lora: dict) -> None:
        """One LoRA and its settings onto the instance. Google's passing troubles (rate, offline) are waited out."""
        before = sum(f["size"] for f in j["files"][:j["at"]])

        def progress(done, _total=0):
            with self._lock:
                j["done"], j["note"] = before + min(lora["size"], int(done or 0)), None

        for pause in (*DRIVE_PAUSES, None):
            try:
                return self.t.send_drive_lora(j["instance"], lora["uid"], lora["name"], lora["settings"],
                                              progress=progress, cancel=j["cancel"].is_set)
            except Exception as e:  # noqa: BLE001
                if pause is None or getattr(e, "kind", "") not in ("rate", "offline") or not getattr(e, "waits", False):
                    raise
                self._set(j, note=f"{self._words(e)} Trying again in {pause:g} seconds.")
                if self.wait(j["cancel"], pause):
                    raise

    @staticmethod
    def _words(e: BaseException) -> str:
        """An error's own text when it was written to be shown (DriveError, FilesError, a plain OSError, a refusal of
        rulz_remote), else its kind: any other could name a file's id or address."""
        said = getattr(e, "message", "") or (str(e) if type(e) is OSError or isinstance(e, SystemExit) else "")
        return redact(str(said)) if said else type(e).__name__

    def cancel(self, sid: str) -> bool:
        """End a job before its test is sent; False when it is past that. It is "cancelled" once it has let go."""
        with self._lock:
            j = self._jobs[sid]
            if j["state"] == "fetching":
                j["cancel"].set()
            return j["state"] in ("fetching", "failed", "cancelled")  # (the last two started nothing)

    def failed(self, key: str) -> str | None:
        """The id of a press's newest job when that failed (nothing was started), else None."""
        with self._lock:
            j = next((j for j in reversed(self._jobs.values()) if j["key"] == key), None)
            return j["id"] if j is not None and j["state"] == "failed" else None

    def get(self, sid) -> dict | None:
        with self._lock:
            j = self._jobs.get(str(sid))
            return self._view(j) if j is not None else None

    def list(self) -> list[dict]:
        """Newest first."""
        with self._lock:
            return [self._view(j) for j in reversed(self._jobs.values())]

    def _view(self, j: dict) -> dict:
        size, state_ = sum(f["size"] for f in j["files"]), j["state"]
        cancelling = state_ == "fetching" and j["cancel"].is_set()
        return {"id": j["id"], "state": state_, "cancelling": cancelling,
                "can_cancel": state_ == "fetching" and not cancelling, "instance": j["instance"],
                "name": _text(j["spec"].get("name")), "pictures": j["pictures"], "created": j["created"],
                "bytes": j["done"], "size": size,
                "frac": min(1.0, j["done"] / size) if size else None, "file": _text(j["files"][j["at"]]["name"]),
                "file_number": j["at"] + 1, "files": len(j["files"]), "note": j["note"], "error": j["error"],
                "message": j["message"], "test_id": j["test_id"],
                "url": f"{URL}/{j['instance']}/{j['test_id']}" if j["folder"] else None}


def fetched_urls(iid: str, job: str, name: str) -> dict:
    from urllib.parse import quote

    base = f"{URL}/fetched/{iid}/{quote(job, safe='')}/{quote(name, safe='')}"
    return {"download": base, "comfyui": base + "/comfyui"}


# ---------------------------------------------------------------- the answers


def status_view(T, t: TestFolder, follower: RemoteFollower | None) -> dict:
    st = t.status or {}
    state = t.state
    active = state in T.active_states
    eta = _num(st.get("eta_s"))
    try:
        eta_text = T.eta(eta) if active and eta is not None else ""
    except Exception:  # noqa: BLE001
        eta_text = ""

    def line(key: str, limit: int = 400):
        return redact(_text(st.get(key), limit), limit) or None

    out = {"state": state, "state_text": T.state_words.get(state, "Unknown"), "active": active,
           "done": max(0, _int(st.get("done")) or 0), "total": max(0, _int(st.get("total")) or 0),
           "eta_text": eta_text, "current": line("current", TEXT_MAX), "error": line("error"),
           "reason": line("reason")}
    notes = st.get("notes") if isinstance(st.get("notes"), list) else []
    notes = [redact(_text(n, 400)) for n in notes[:12] if isinstance(n, str) and n.strip()]
    if notes:  # warnings the test runs with (a partial Also load match, merged LoRAs that differ)
        out["notes"] = notes
    if t.instance is not None:
        out["unconfirmed"] = t.mark.get("unconfirmed") is True
        out["pulled"] = t.mark.get("pulled") is True
        out["contact"] = follower.info(t.instance, t.id) if follower is not None else None
    return out


def disk_cells(t: TestFolder) -> list[dict]:
    """While a test of this PC has no results.json yet: a cell (no scores) per picture already on disk."""
    cells = []
    if t.instance is not None:
        return cells
    ids = [c["id"] for c in t.spec["contestants"]] + [s["id"] for s in t.spec["soups"]]
    for cid in ids:
        if not (t.dir / "images" / cid).is_dir():
            continue
        for s in t.spec["strengths"]:
            for pi in range(len(t.spec["prompts"])):
                for seed in t.spec["seeds"]:
                    rel = loratest.image_rel(cid, s, pi, seed)
                    if (t.dir / rel).is_file():
                        cells.append({"contestant": cid, "strength": s, "prompt": pi, "seed": seed, "image": rel,
                                      **{n: None for n in SCORES}})
    return cells


def grid_view(T, t: TestFolder) -> dict:
    """The results grid (webui.lt_grid_model) with picture addresses: columns [{contestant, label, kind, strength,
    face, body, gold, combined, n, winner, best}] and rows [{prompt_index, prompt, kind, seed, cells: [null | {face,
    body, gold, combined, img}]}]."""
    res = t.results
    if res is None:
        res = {"contestants": [{"id": c["id"], "label": c["label"], "kind": c["kind"]}
                               for c in t.spec["contestants"] + t.spec["soups"]],
               "cells": disk_cells(t), "columns": [], "best_strength": {}, "winner": None}
    model = T.grid({"strengths": t.spec["strengths"], "prompts": t.spec["prompts"],
                    "prompt_kinds": t.spec["prompt_kinds"], "seeds": t.spec["seeds"],
                    "without_once": t.spec["without_once"]}, res)
    columns = []
    for col in model["columns"]:
        stats = col.get("stats") or {}
        columns.append({"contestant": col["contestant"], "label": col["label"], "kind": col["kind"],
                        "strength": col["strength"], **{n: stats.get(n) for n in SCORES}, "n": stats.get("n") or 0,
                        "winner": bool(col["winner"]), "best": bool(col["best"]),
                        **{n: stats[n] for n in COLUMN_MEASURES if n in stats}})
    rows = []
    for row in model["rows"]:
        cells = []
        for cell in row["cells"]:
            if cell is None:
                cells.append(None)
                continue
            cells.append({**{n: cell.get(n) for n in SCORES}, **{n: cell[n] for n in CELL_MEASURES if n in cell},
                          "img": f"{t.url}/img/{cell['image']}"})
        rows.append({"prompt_index": row["prompt_index"], "prompt": row["prompt"], "kind": row["kind"],
                     "seed": row["seed"], "cells": cells})
    return {"columns": columns, "rows": rows}


def drive_mark(t: TestFolder, cid: str) -> tuple[str, str] | None:
    """(uid, file name) of a column whose LoRA came from Google Drive, as this PC noted it when it sent the test."""
    kept = t.mark.get("drive") if t.instance is not None and isinstance(t.mark.get("drive"), dict) else {}
    row = kept.get(cid) if isinstance(kept.get(cid), dict) else {}
    uid, name = row.get("uid"), row.get("name")
    if not isinstance(uid, str) or not DRIVE_KEY_RE.match(f"drive:{uid}") or not isinstance(name, str) \
            or not DRIVE_NAME_RE.match(name) or ".." in name:
        return None
    return uid, name


def test_view(T, t: TestFolder, follower) -> dict:
    spec = t.spec
    run_ids = t.run_ids()
    res = t.results
    labels = {c["id"]: c["label"] for c in spec["contestants"] + spec["soups"]}
    summary = None
    if res is not None:
        win = res["winner"]
        sug = res.get("suggested")
        summary = {"complete": res["complete"], "scale": res["scale"], "scale_note": res["scale_note"],
                   "companions": res.get("companions") or [],
                   "measures": res.get("measures"),
                   "suggested": None if sug is None else {**sug, "label": labels.get(sug["contestant"])},
                   "best_strength": res["best_strength"], "render": res["render"],
                   "winner": None if win is None else {**win, "label": labels.get(win["contestant"],
                                                                                  win["contestant"])}}
    exports = {"grid": [], "scores": False, "report": False}
    ex = t.dir / export_dir_of(t)
    if ex.is_dir():
        try:
            names = sorted(p.name for p in ex.iterdir() if p.is_file())
        except OSError:
            names = []
        exports = {"grid": [n for n in names if T.export_name.match(n) and n.startswith("grid")],
                   "scores": "scores.xlsx" in names, "report": "report.pdf" in names}
    n = len(spec["contestants"]) + len(spec["soups"])
    return {"id": t.id, "where": t.where, "instance": t.instance, "url": t.url, "name": spec["name"],
            "created": spec["created"], **status_view(T, t, follower),
            "spec": {"contestants": [{"id": c["id"], "label": c["label"], "kind": "file",
                                      "run_id": run_ids.get(c["id"]),
                                      **({"source": "drive"} if drive_mark(t, c["id"]) else {})}
                                     for c in spec["contestants"]] +
                     [{"id": s["id"], "label": s["label"], "kind": "soup", "of": s["of"], "run_id": None}
                      for s in spec["soups"]],
                     "prompts": [{"index": i, "text": p, "kind": spec["prompt_kinds"][i]}
                                 for i, p in enumerate(spec["prompts"])],
                     "seeds": spec["seeds"], "strengths": spec["strengths"], "devices": spec["devices"],
                     "companions": spec.get("companions") or [],
                     "pictures": loratest.picture_count(n, spec["strengths"], len(spec["prompts"]), len(spec["seeds"]),
                                                        loratest.without_once(spec, spec["strengths"]))},
            "results": summary, "grid": grid_view(T, t), "exports": exports,
            "can_stop": status_view(T, t, None)["active"]}


# ---------------------------------------------------------------- the routes


def register(api, ui, *, json_body, error, send_file, inline_types: dict, file_headers: dict,
             no_store: dict) -> None:
    hooks = ui.hooks
    state = {"follower": None, "downloads": None, "starts": None}
    keys = StartKeys(keep_for=ANSWERS_KEPT_FOR)
    listing_cache: dict = {}
    listing_lock = threading.Lock()
    export_locks: dict = {}
    export_guard = threading.Lock()
    ui.test_keys = keys
    ui.test_state = state  # (tests put their own RemoteFollower / Downloads here before the first request)

    singletons = threading.Lock()

    def tester():
        T = hooks.tester
        if T is None:
            raise ApiError(503, "tester", NO_TESTER)
        with singletons:  # (two first requests at once must share one follower and one downloader)
            if state["follower"] is None:
                state["follower"] = RemoteFollower(T)
            if state["downloads"] is None:
                state["downloads"] = Downloads(T)
            if state["starts"] is None:
                state["starts"] = DriveStarts(T)
        return T

    class InstanceDown(Exception):
        """An instance did not answer (or took too long) while a draft was read: the check and the start say so."""

    class Deadline:
        """INSTANCE_DEADLINE seconds for the instance calls of one request."""

        def __init__(self):
            self.end = time.monotonic() + INSTANCE_DEADLINE

        def left(self) -> bool:
            return time.monotonic() < self.end

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return body

    def need_confirm(body: dict, what: str) -> None:
        if body.get("confirm") is not True:
            raise ApiError(400, "bad_request", f"Send {{\"confirm\": true}} to {what}.")

    def target_of(T, target) -> str | None:
        """None for This PC, else an instance id this PC can send a test to (400 for anything else)."""
        if target in (None, "", PC):
            return None
        target = str(target)
        if not INSTANCE_RE.match(target) or target not in {i for i, _ in T.targets()}:
            raise ApiError(400, "bad_request", "That instance is not one this PC can send a test to.")
        return target

    def follow(T, t: TestFolder) -> None:
        if t.instance is None or t.state == getattr(T, "lost_state", "lost"):
            return
        if t.state in loratest.FINAL_STATES and (t.mark.get("pulled") is True or
                                                 state["follower"].given_up(t.instance, t.id)):
            return
        state["follower"].kick(t.instance, t.id, t.dir)

    # ---- the options a new test offers

    def cached(key, fetch, fresh: bool = False, deadline: Deadline | None = None):
        """fetch() reused for LISTING_TTL seconds under `key` (an instance's job list, a job's file listing). With a
        deadline that has run out, InstanceDown instead of another call to the instance."""
        now = time.time()
        with listing_lock:
            hit = listing_cache.get(key)
            if hit is not None and not fresh and now - hit[0] < LISTING_TTL:
                return hit[1]
        if deadline is not None and not deadline.left():
            raise InstanceDown(f"Instance {key[1]} took too long to answer; try again.")
        info = fetch()
        with listing_lock:
            listing_cache[key] = (now, info)
            while len(listing_cache) > 100:
                listing_cache.pop(next(iter(listing_cache)))
        return info

    def job_files(T, iid: str, job: str, fresh: bool = False, deadline: Deadline | None = None) -> dict:
        """An instance job's LoRA files (tester.remote_job_files), reused for LISTING_TTL seconds."""
        return cached(("files", iid, job), lambda: T.remote_job_files(iid, job), fresh, deadline)

    def local_files(T, opt: dict) -> list[dict]:
        out = []
        for f in opt.get("files") or []:
            try:
                size = Path(f["path"]).stat().st_size
            except OSError:
                size = None
            out.append({"key": f"{opt['key']}::{f['name']}", "label": f["label"], "name": f["name"],
                        "step": step_of(f["label"]), "size": size, "unavailable": None})
        return out

    def remote_files(iid: str, job: str, info: dict) -> list[dict]:
        return [{"key": f"job:{job}::{f['name']}", "label": _label(f["label"]), "name": f["name"],
                 "step": step_of(f["label"]), "size": f.get("size"), "unavailable": None}
                for f in info.get("files") or []]

    def drive_loras(T, fresh: bool = False) -> list[dict]:
        """T.drive_loras (it reads every run record of the Fleet), reused for LISTING_TTL seconds."""
        return [dict(r) for r in cached(("drive", PC), T.drive_loras, fresh)]

    def drive_rows(T, iid: str, uids=None, deadline: Deadline | None = None, fresh: bool = False) -> list[dict]:
        """The LoRAs of Google Drive, or those of these uids: T.drive_loras's rows with "key", "label", "reason" (why it
        cannot be tested on this instance), "note" and, without a reason, "settings" (its config). The two files of a
        high / low noise pair are left out. The instance is asked once, for the files the settings name; Google is
        not."""
        rows = [r for r in drive_loras(T, fresh) if not r["pair"] and DRIVE_NAME_RE.match(r["name"]) and
                (uids is None or r["uid"] in uids)][:LIST_MAX]
        found, problem = {}, T.drive_problems()[1] if rows else ""
        for r in rows:
            stem, job = r["name"][:-len(".safetensors")], r["job"]
            r.update(key=f"drive:{r['uid']}", reason=problem or None, note=None, settings=None,
                     label=f"{job} · {T.file_label(stem, job)}" if job and stem.startswith(job) else stem)
            try:
                found[r["uid"]] = loratest.moved_settings(r["about"], r["name"])
            except loratest.SpecError as e:
                r["reason"] = str(e)
        paths = tuple(sorted({p for f in found.values() for p in (*f.needs, *f.wants)}))
        there, down = set(), ""
        if paths:
            try:
                there = cached(("there", iid, paths), lambda: T.there(iid, paths), deadline=deadline)
            except InstanceDown as e:
                down = str(e)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                down = f"Instance {iid} did not answer: {e}"
        for r in rows:
            f = found.get(r["uid"])
            if f is None:
                continue
            if down and (f.needs or f.wants):
                r["reason"] = down
                continue
            try:
                r["settings"], note = loratest.settings_there(f, there)
                r["note"] = note or None
            except loratest.SpecError as e:
                r["reason"] = str(e)
        return rows

    def drive_options(T, iid: str | None, deadline: Deadline | None) -> dict:
        """The options' part about Google Drive. Never a reason for the options to fail."""
        out = {"loras": [], "error": None, "note": None}
        try:
            if iid is None:
                out["note"] = DRIVE_ONLY_THERE if any(not r["pair"] for r in drive_loras(T)) else None
                return out
            rows = drive_rows(T, iid, deadline=deadline)
            lacks, cannot = T.drive_problems()
        except (Exception, SystemExit) as e:  # noqa: BLE001
            return {**out, "error": f"The LoRAs in Google Drive could not be listed ({type(e).__name__})."}
        out["loras"] = [{"key": r["key"], "label": _text(r["label"]), "name": _text(r["name"]),
                         "job": _text(r["job"]) or None, "size": r["size"], "at": r["at"] or None,
                         "ok": r["reason"] is None, "reason": redact(r["reason"]), "note": r["note"]} for r in rows]
        out["error"] = redact(lacks or (cannot if rows else "")) or None  # (who has none there is told nothing)
        return out

    def parse_steps(text: str) -> dict:
        out = {}
        for part in str(text or "").split(","):
            part = part.strip()
            if ":" not in part:
                continue
            rid, _, step = part.rpartition(":")
            if step.isdecimal() and len(step) <= 9:  # (int() refuses more than 4,300 digits)
                out[rid] = int(step)
        return out

    def compare_runs(runs: str) -> list[tuple[str, object]]:
        ids = list(dict.fromkeys(p.strip() for p in str(runs or "").split(",") if p.strip()))
        if len(ids) > COMPARE_MAX:
            raise ApiError(400, "bad_request", f"At most {COMPARE_MAX} runs.")
        # (release 4e: a race configuration column offers its own LoRA files only: config_option)
        return [(rid, ui.resolver.resolve_any(rid)) for rid in ids]

    # ---- a race configuration's files (release 4e)
    # The option of a race configuration is the race's option (run:<id>, or job:<job> on an instance) with "cfg:<name>|"
    # in front: its files are only those subruns attributes to it (own_file), checked again when a test starts, and
    # its config is the configuration's own settings written beside the tests (RaceConfigRun.write_settings), since a
    # race row may change the LoRA's rank, layers or network type. The test's contestant run is <race id>~<name>.

    CFG_PREFIX = "cfg:"

    def split_cfg(key: str) -> tuple[str | None, str]:
        """("<name>", the race's option key) of a configuration's option key, else (None, key)."""
        if key.startswith(CFG_PREFIX) and "|" in key:
            name, _, rest = key[len(CFG_PREFIX):].partition("|")
            return name, rest
        return None, key

    def config_run(parent_id, name: str, canonical: str | None = None):
        """The race configuration <race record id>~<name> (or <canonical>~<name>: a race's job folder without a
        record yet, the race training now) as a view, re-resolved (fails closed: None)."""
        from .subruns import name_ok

        if isinstance(parent_id, str) and parent_id:
            canonical = f"history:{parent_id}"
        if not isinstance(canonical, str) or not canonical or not name_ok(name):
            return None
        run = ui.resolver.resolve_any(f"{canonical}~{name}")
        return run if getattr(run, "subrun", False) else None

    def option_canonical(opt: dict) -> str | None:
        """The id a local option's run goes by: history:<record id>, else its job folder's id (local:<token>, or the
        record that holds it). A run training now is offered by its job folder (dir:<job>), with no record yet: Test
        LoRAs takes its saved files as it does any ordinary run's, so a configuration of a race training now is
        re-resolved by its job folder too (release 4e, fix s2-2)."""
        if opt.get("run_id"):
            return f"history:{opt['run_id']}"
        try:
            return ui.resolver.local_id(opt.get("job_dir")) if opt.get("job_dir") is not None else None
        except Exception:  # noqa: BLE001
            return None

    def config_settings_file(T, run, write: bool = True) -> Path | None:
        """The configuration's settings file beside the tests (content-named); written only when `write` (a check or
        start), a listing only names it (a GET writes nothing)."""
        root = T.tests_root(None)
        if root is None:
            return None
        dest = Path(root) / "_race_configs"
        if write:
            return run.write_settings(dest)
        got = run.settings_path(dest)
        return got[0] if got is not None else None

    def config_option(T, run, opt: dict, write: bool = False) -> dict:
        """The race's local option narrowed to one configuration: its own files, its own settings file."""
        out = {**opt, "key": f"{CFG_PREFIX}{run.name}|{opt['key']}", "label": run_label(run, ""),
               "run_id": f"{opt.get('run_id')}~{run.name}" if opt.get("run_id") else None,
               "files": [f for f in opt.get("files") or [] if run.own_file(f["name"])]}
        if opt.get("problem"):
            return out
        if not out["files"]:
            out["problem"] = "This race configuration has no LoRA files of its own on this PC."
            return out
        try:
            cfg = config_settings_file(T, run, write)
        except Exception as e:  # noqa: BLE001
            cfg, out["problem"] = None, f"Its settings file could not be written: {e}"
        if cfg is None and not out.get("problem"):
            out["problem"] = "This race configuration's settings cannot be made, so its files cannot be loaded."
        out["config"] = cfg
        # (its likeness scale is the race's likeness.jsonl, in the race's folder, not beside the settings: fix s2-6)
        out["scale_dir"] = opt.get("job_dir")
        return out

    def remote_config_problem(run) -> str | None:
        """Why a race configuration's files cannot be tested on its instance: the instance's test reads the race's job
        config (config.yaml there), never the configuration's own settings, so the configuration may differ from the
        race only in what a test never reads (TRAINING_ONLY: its rates, loss, data, seed ...). Any other difference,
        known or not, refuses (fails closed): its files are tested on this PC (fix s2-3)."""
        got = run.settings_view()
        if not got:
            return "This race configuration's settings cannot be made, so its files cannot be loaded."
        from .subruns import _train_config, test_ignores

        mine = got["config"]
        rec = run.facts.record if isinstance(run.facts.record, dict) else {}
        try:  # (the race's settings read the same way: every field filled in)
            race = _train_config(rec["config_all"]).to_dict()
        except Exception:  # noqa: BLE001
            race = None
        if race is None or any(mine.get(k) != race.get(k) for k in set(mine) | set(race)
                               if not test_ignores(k)):
            return ("This race configuration changes settings a test reads (the model, the LoRA's layout or how it "
                    "loads), and the instance's settings are the race's: test its files on this PC (Fleet downloads "
                    "them).")
        return None

    def run_label(run, rid: str) -> str:
        try:
            from .comparescale import history_label

            if run is not None and isinstance(run.record, dict):
                return history_label(run.record)
            if run is not None:
                return str(run.summary().get("job") or rid)
        except Exception:  # noqa: BLE001
            pass
        return rid

    def final_step(run) -> int | None:
        rec = run.record if run is not None and isinstance(run.record, dict) else None
        if rec is not None:
            return _int(rec.get("total")) or _int(rec.get("step"))
        try:
            st = run.status() if run is not None else None
        except Exception:  # noqa: BLE001
            st = None
        return _int((st or {}).get("total")) if isinstance(st, dict) else None

    def presets_for(T, cfg_path) -> tuple[list[dict], bool]:
        trigger = subject = ""
        found = False
        if cfg_path is not None:
            try:
                cfg = cfg_path if isinstance(cfg_path, dict) else T.read_config(cfg_path)  # (a dict: settings in memory)
                trigger, subject = run_trigger(cfg), str(cfg.get("probe_subject") or "")
                found = True
            except Exception:  # noqa: BLE001
                pass
        out = []
        for key, label in T.presets().items():
            got = T.preset(key, trigger, subject)
            if got is None:
                continue
            text, kind = got
            out.append({"key": key, "label": label, "kind": kind, "text": " ".join(str(text).split())})
        return out, found

    def gpu_rows(T, names_labels, busy: dict) -> list[dict]:
        return [{"id": g, "label": label, "busy": busy.get(g)} for g, label in names_labels]

    @api.get("/tests/options")
    def api_test_options(runs: str = "", steps: str = "", target: str = PC) -> Response:
        """What a new test of the Compare page's runs can use (docs/new-ui-contract.md, "Phase 4, release 4c")."""
        T = tester()
        iid = target_of(T, target)
        want = parse_steps(steps)
        compared = compare_runs(runs)
        targets = [{"id": PC, "label": "This PC"}] + [{"id": i, "label": label} for i, label in T.targets()]
        out_runs, others, contact = [], [], None
        first_cfg = None
        if iid is None:
            options = T.run_options()
            by_run = {o["run_id"]: o for o in options if o.get("run_id")}
            used = set()
            for rid, run in compared:
                opt = None
                if run is not None and isinstance(run.record, dict):
                    opt = by_run.get(run.record.get("id"))
                if opt is None and run is not None:
                    folder = run.disk_folder()
                    if folder is not None:
                        try:
                            real = Path(folder).resolve()
                            opt = next((o for o in options if o.get("job_dir") is not None
                                        and Path(o["job_dir"]).resolve() == real), None)
                        except OSError:
                            opt = None
                row = {"id": rid, "run_id": run.record.get("id") if run is not None and isinstance(run.record, dict)
                       else None, "label": run_label(run, rid), "ok": False, "reason": None, "files": [],
                       "default": None}
                sub = getattr(run, "subrun", False)
                if sub:  # (a race configuration: the race's option narrowed to its own files and settings)
                    row["run_id"] = f"{row['run_id']}~{run.name}" if row["run_id"] else None
                    if opt is not None:
                        opt = config_option(T, run, opt)
                if run is None:
                    row["reason"] = "No such run."
                elif opt is None:
                    row["reason"] = "No LoRA files of this run on this PC."
                elif opt.get("problem"):
                    row["reason"] = redact(opt["problem"])
                    used.add(opt["key"])
                else:
                    used.add(opt["key"])
                    row.update(ok=True, files=local_files(T, opt), label=_text(opt["label"]) or row["label"])
                    row["default"] = default_file(row["files"], want.get(rid), final_step(run))
                    if first_cfg is None:
                        first_cfg = opt.get("config")
                out_runs.append(row)
            for o in options:
                if o["key"] in used:
                    continue
                others.append({"key": o["key"], "label": _text(o["label"]), "run_id": o.get("run_id"),
                               "reason": redact(o["problem"]) if o.get("problem") else None,
                               "files": [] if o.get("problem") else local_files(T, o)})
            names = T.gpus()
            busy = T.busy([g for g, _ in names])
            live = T.live_test()
            gpus = gpu_rows(T, names, busy)
            drive = drive_options(T, None, None)
        else:
            live = None
            deadline = Deadline()
            try:
                listing = cached(("jobs", iid), lambda: T.remote_listing(iid), deadline=deadline)
                contact = {"ok": True, "error": None}
            except (Exception, SystemExit) as e:  # noqa: BLE001
                listing = {"jobs": [], "gpus": [], "run_ids": {}}
                contact = {"ok": False, "error": redact(f"Instance {iid} did not answer: {e}")}
            jobs = {j["job"]: j for j in listing.get("jobs") or []}
            mapped = set()
            for rid, run in compared:
                rec = run.record if run is not None and isinstance(run.record, dict) else None
                src = (rec or {}).get("source") if isinstance((rec or {}).get("source"), dict) else {}
                fleet_rec = run.fleet_record() if run is not None and hasattr(run, "fleet_record") else {}
                inst = src.get("instance") if src.get("kind") == "vast" else fleet_rec.get("instance")
                job = (rec or {}).get("job") or fleet_rec.get("job")
                row = {"id": rid, "run_id": rec.get("id") if rec else None, "label": run_label(run, rid), "ok": False,
                       "reason": None, "files": [], "default": None}
                sub = getattr(run, "subrun", False)
                if sub and row["run_id"]:
                    row["run_id"] = f"{row['run_id']}~{run.name}"
                if run is None:
                    row["reason"] = "No such run."
                elif str(inst) != iid or not job or job not in jobs:
                    row["reason"] = f"Not on instance {iid}."
                elif sub and remote_config_problem(run):
                    row["reason"] = remote_config_problem(run)
                else:
                    try:
                        info = job_files(T, iid, job, deadline=deadline)
                    except InstanceDown as e:
                        info = {"files": [], "problem": str(e)}
                    except (Exception, SystemExit) as e:  # noqa: BLE001
                        info = {"files": [], "problem": f"Instance {iid} did not answer: {e}"}
                    mapped.add(job)
                    row["job"] = job
                    if info.get("problem"):
                        row["reason"] = redact(info["problem"])
                    elif sub:  # (its own files only, keyed cfg:<name>|job:<job>::<file>)
                        files = [{**f, "key": f"{CFG_PREFIX}{run.name}|{f['key']}"}
                                 for f in remote_files(iid, job, info) if run.own_file(f["name"])]
                        if not files:
                            row["reason"] = "This race configuration has no LoRA files of its own on the instance."
                        else:
                            row.update(ok=True, files=files)
                            row["default"] = default_file(files, want.get(rid), final_step(run))
                    else:
                        row.update(ok=True, files=remote_files(iid, job, info))
                        row["default"] = default_file(row["files"], want.get(rid), final_step(run))
                out_runs.append(row)
            for job, j in jobs.items():
                if job not in mapped:
                    others.append({"key": f"job:{job}", "job": job, "label": _label(j["label"]),
                                   "run_id": (listing.get("run_ids") or {}).get(job), "running": j["running"],
                                   "reason": None, "files": None})
            gpus = gpu_rows(T, listing.get("gpus") or [], {})
            drive = drive_options(T, iid, deadline)
            for rid, run in compared:  # trigger and subject for the presets: the first local config there is
                if first_cfg is not None:
                    break
                if getattr(run, "subrun", False):  # (a configuration's own settings, in memory: a GET writes nothing)
                    try:
                        got = run.settings_view()
                    except Exception:  # noqa: BLE001
                        got = None
                    first_cfg = dict(got["config"]) if got else None
                    continue
                folder = run.disk_folder() if run is not None else None
                if folder is not None and (Path(folder) / "config.yaml").is_file():
                    first_cfg = Path(folder) / "config.yaml"
        presets, found = presets_for(T, first_cfg)
        free = next((g["id"] for g in gpus if not g["busy"]), None)
        return reply({"target": iid or PC, "targets": targets, "runs": out_runs, "others": others,
                      "presets": presets, "trigger_found": found,
                      "defaults": {**DEFAULTS, "devices": [free] if free else []}, "gpus": gpus,
                      "live": live, "contact": contact, "on_instance": bool(T.on_instance()), "drive": drive})

    @api.get("/tests/options/files")
    def api_test_option_files(target: str = "", job: str = "") -> Response:
        """One instance job's LoRA files (the `others` rows of an instance target come without them)."""
        T = tester()
        iid = target_of(T, target)
        if iid is None or not isinstance(job, str) or not job or "/" in job or "\\" in job or ".." in job:
            raise ApiError(400, "bad_request", "Give target=<instance> and job=<job>.")
        try:
            info = job_files(T, iid, job, deadline=Deadline())
        except InstanceDown as e:
            return reply({"job": job, "files": [], "reason": redact(str(e))})
        except (Exception, SystemExit) as e:  # noqa: BLE001
            return reply({"job": job, "files": [], "reason": redact(f"Instance {iid} did not answer: {e}")})
        return reply({"job": job, "files": remote_files(iid, job, info), "reason": redact(info.get("problem"))})

    # ---- check and start

    def drive_pick(T, r: dict) -> dict:
        """The pick of a drive_rows row, for lt_form_spec: the paths its files will have on the instance. "drive" is
        what DriveStarts needs, "cfg" its settings (None when it cannot be tested)."""
        settings = loratest.settings_file(r["settings"]) if r["settings"] is not None else b""
        lora, config = T.drive_dests(r["uid"], r["name"], settings)
        return {"path": lora, "config": config, "spec_lora": lora, "spec_config": config, "run_id": r["run_id"],
                "label": r["label"], "cfg": r["settings"],
                "drive": {"uid": r["uid"], "name": r["name"], "size": r["size"], "settings": settings}}

    def draft_picks(T, draft: dict, iid: str | None, fresh: bool = False) -> tuple[list[dict], list[dict]]:
        """(the picks for lt_form_spec, [{key, label, reason}]) from the draft's pick keys (400 for an unknown key).
        fresh: the list of Google Drive's LoRAs is read again (a start)."""
        raw = draft.get("picks")
        if not isinstance(raw, list):
            raise ApiError(400, "bad_request", "picks: a list of file keys.")
        keys_ = [p.get("key") if isinstance(p, dict) else p for p in raw]
        if (not all(isinstance(k, str) and ("::" in k or DRIVE_KEY_RE.match(k)) for k in keys_)
                or len(set(keys_)) != len(keys_)):
            raise ApiError(400, "bad_request", "picks: each a file key from /tests/options, once.")
        uids = {m[1] for m in map(DRIVE_KEY_RE.match, keys_) if m}
        if uids and iid is None:
            raise ApiError(400, "bad_request", DRIVE_ONLY_THERE)
        picks, rows = [], []
        if iid is None:
            options = {o["key"]: o for o in T.run_options()}
            for k in keys_:
                okey, _, name = k.rpartition("::")
                cname, okey = split_cfg(okey)
                o = options.get(okey)
                if cname is not None and o is not None:  # (a race configuration's: re-resolved, its file checked again)
                    run = config_run(o.get("run_id"), cname, option_canonical(o))
                    if run is None:
                        raise ApiError(400, "bad_request", "A picked race configuration is not there any more.")
                    o = config_option(T, run, o, write=True)  # (check / start: the settings file is written now)
                f = next((x for x in (o or {}).get("files") or [] if x["name"] == name), None)
                if o is None or f is None or o.get("problem"):
                    raise ApiError(400, "bad_request", "A picked file is no longer there: open the options again.")
                label = f"{o['label']} · {f['label']}"
                picks.append({"path": f["path"], "config": o["config"], "run_id": o["run_id"], "label": label,
                              **({"scale_dir": o["scale_dir"]} if o.get("scale_dir") is not None else {})})
                rows.append({"key": k, "label": _text(label), "reason": None})
        else:
            run_ids = None
            deadline = Deadline()
            in_drive = {r["key"]: r for r in drive_rows(T, iid, uids, deadline, fresh)} if uids else {}
            for k in keys_:
                if DRIVE_KEY_RE.match(k):
                    if k not in in_drive:
                        raise ApiError(400, "bad_request", "A picked LoRA is no longer in the list of files in Google "
                                                           "Drive: open the options again.")
                    r = in_drive[k]
                    picks.append(drive_pick(T, r))
                    rows.append({"key": k, "label": _text(r["label"]), "reason": redact(r["reason"]),
                                 "note": r["note"]})
                    continue
                jkey, _, name = k.rpartition("::")
                cname, jkey = split_cfg(jkey)
                if not jkey.startswith("job:"):
                    raise ApiError(400, "bad_request", "A picked file is not one of this instance's.")
                job = jkey[4:]
                try:
                    info = job_files(T, iid, job, deadline=deadline)
                except InstanceDown:
                    raise
                except (Exception, SystemExit) as e:  # noqa: BLE001  (ssh down, no route, the instance gone)
                    raise InstanceDown(f"Instance {iid} did not answer: {e}") from None
                f = next((x for x in info.get("files") or [] if x["name"] == name), None)
                if f is None or info.get("problem"):
                    raise ApiError(400, "bad_request", "A picked file is no longer there: open the options again.")
                if run_ids is None:
                    try:
                        run_ids = {}
                        for rec in T.records():
                            src = rec.get("source") or {}
                            if src.get("kind") == "vast" and str(src.get("instance")) == iid and rec.get("job"):
                                run_ids.setdefault(rec["job"], rec["id"])  # (newest first: the job folder holds it)
                    except Exception:  # noqa: BLE001
                        run_ids = {}
                rid = run_ids.get(job)
                label = f"{job} · {f['label']}"
                if cname is not None:  # (a race configuration's: re-resolved, its file and layout checked again)
                    run = config_run(rid, cname)
                    why = None if run is None else (None if run.own_file(name) else
                                                    "That file is not one of that race configuration's.")
                    why = why or (remote_config_problem(run) if run is not None else
                                  "A picked race configuration is not there any more.")
                    if why:
                        raise ApiError(400, "bad_request", why)
                    rid, label = f"{rid}~{cname}", f"{job} · {cname} · {f['label']}"
                picks.append({"path": f["spec"], "config": info["config"], "spec_lora": f["spec"],
                              "spec_config": info["config"], "run_id": rid, "label": label})
                rows.append({"key": k, "label": _text(label), "reason": None})
        return picks, rows

    def draft_spec(T, body: dict, fresh: bool = False):
        """(target instance or None, spec or None, refusal, pictures, pick rows, devices) for a draft, by the classic
        form's rules (lt_form_spec), without the full validation."""
        draft = body.get("draft")
        if not isinstance(draft, dict):
            raise ApiError(400, "bad_request", "Give the draft: {\"draft\": {...}}.")
        iid = target_of(T, draft.get("target"))
        picks, rows = draft_picks(T, draft, iid, fresh)
        soups = draft.get("soups") or []
        if not isinstance(soups, list) or not all(isinstance(s, list) and all(_int(i) is not None and
                                                                               0 <= i < len(picks) for i in s)
                                                  for s in soups):
            raise ApiError(400, "bad_request", "soups: lists of pick indexes (0 = the first pick).")
        prompts = draft.get("prompts") or []
        if not isinstance(prompts, list) or not all(isinstance(p, dict) and isinstance(p.get("text"), str)
                                                    and p.get("kind") in loratest.KINDS for p in prompts):
            raise ApiError(400, "bad_request", "prompts: [{text, kind (face, body or both)}].")
        prompts = [{"text": p["text"][:PROMPT_MAX], "kind": p["kind"]} for p in prompts]
        devices = draft.get("devices") or []
        if not isinstance(devices, list) or not all(isinstance(d, str) and loratest.DEVICE_RE.match(d)
                                                    for d in devices):
            raise ApiError(400, "bad_request", "devices: a list of cuda:N names.")
        devices = list(dict.fromkeys(devices))
        if iid is None:  # as the classic form: a GPU a training job or an intruder run holds does not count
            held = T.busy(list(dict.fromkeys([g for g, _ in T.gpus()] + devices)))
            devices = [d for d in devices if d not in held]
        seeds = draft.get("seeds", DEFAULTS["seeds"])
        strengths = draft.get("strengths", DEFAULTS["strengths"])
        if not isinstance(seeds, (str, list)) or not isinstance(strengths, (str, list)):
            raise ApiError(400, "bad_request", "seeds and strengths: text (\"1, 2\") or lists of numbers.")
        name = draft.get("name") if isinstance(draft.get("name"), str) else ""
        base = draft.get("base", False)  # "Also render without the LoRA" (the page ticks it for a new test)
        if not isinstance(base, bool):
            raise ApiError(400, "bad_request", "base: true or false.")
        extra = draft.get("companions") or []  # "Also load": [{path, strength}]; lt_form_spec skips empty paths
        if not isinstance(extra, list) or len(extra) > LIST_ITEMS_MAX or not all(
                isinstance(c, dict) and isinstance(c.get("path"), str) and isinstance(c.get("strength"), (int, float, str))
                and not isinstance(c.get("strength"), bool) for c in extra):
            raise ApiError(400, "bad_request", "companions: [{path, strength}].")
        extra = [{"path": c["path"][:4000], "strength": c["strength"]} for c in extra]
        spec, why, n = T.form_spec(name[:TEXT_MAX], picks, prompts, seeds, strengths, soups, devices, no_lora=base,
                                   **({"companions": extra} if extra else {}))
        return iid, spec, why, n, rows, devices, picks

    def drive_reasons(picks: list[dict], rows: list[dict]) -> str:
        """Why the picks from Google Drive cannot be tested, or not together ("" when they can): said here, before
        anything is fetched. Whether they go with the instance's own files, the instance checks at the start."""
        first = None
        for i, (p, row) in enumerate(zip(picks, rows)):
            if p.get("drive") is None:
                continue
            if row["reason"] is None and first is not None:
                for keyset, what in ((loratest.BASE_KEYS, "another base model than the first LoRA of Google Drive"),
                                     (loratest.LAYOUT_KEYS, "another LoRA layout than the first LoRA of Google Drive")):
                    try:
                        loratest._same([(f"c{first + 1}", picks[first]["cfg"]), (f"c{i + 1}", p["cfg"])], keyset, what)
                    except loratest.SpecError as e:
                        row["reason"] = redact(str(e))
                        break
            first = i if first is None and p["cfg"] is not None else first
        return next((f"{row['label']}: {row['reason']}" for p, row in zip(picks, rows)
                     if p.get("drive") is not None and row["reason"]), "")

    def pick_reasons(T, picks: list[dict], rows: list[dict]) -> None:
        """Per pick: why it cannot share one renderer with the first pick (another base model or LoRA layout)."""
        cfgs = []
        for p in picks:
            try:
                cfgs.append(T.read_config(p["config"]))
            except Exception as e:  # noqa: BLE001
                cfgs.append(None)
                rows[len(cfgs) - 1]["reason"] = redact(f"Its config.yaml could not be read: {e}")
        if not cfgs or cfgs[0] is None:
            return
        for i in range(1, len(cfgs)):
            if cfgs[i] is None:
                continue
            for keyset, what in ((loratest.BASE_KEYS, "another base model than the first LoRA"),
                                 (loratest.LAYOUT_KEYS, "another LoRA layout than the first LoRA")):
                try:
                    loratest._same([("c1", cfgs[0]), (f"c{i + 1}", cfgs[i])], keyset, what)
                except loratest.SpecError as e:
                    rows[i]["reason"] = redact(str(e))
                    break
                except Exception:  # noqa: BLE001
                    break

    def driver(T, picks: list[dict], iid: str | None) -> dict | None:
        """What the first pick decides for the whole test: its model, its sample settings and its references."""
        if not picks:
            return None
        out = {"contestant": "c1", "label": _text(picks[0]["label"]), "model": None, "render": None,
               "references": None, "note": "The first LoRA's run decides the model, the render settings and the "
                                           "references for every picture."}
        cfg = picks[0].get("cfg")  # (a LoRA of Google Drive: its settings are made here)
        if iid is not None and cfg is None:
            out["note"] += " The instance reads them when it starts the test."
            return out
        try:
            cfg = T.read_config(picks[0]["config"]) if cfg is None else cfg
        except Exception:  # noqa: BLE001
            return out
        model = Path(str(cfg.get("transformer_file") or cfg.get("model_path") or cfg.get("model_file") or "")).name
        out["model"] = _text(" · ".join(x for x in (str(cfg.get("model_arch") or ""), model) if x)) or None
        try:
            out["render"] = {k: loratest._cfg_get(cfg, ck) for k, ck in
                             (("width", "sample_width"), ("height", "sample_height"), ("steps", "sample_steps"),
                              ("cfg", "sample_cfg"))}
            out["render"] = {k: (v if _num(v) is not None else None) for k, v in out["render"].items()}
        except Exception:  # noqa: BLE001
            out["render"] = None
        out["references"] = {"face": len(cfg.get("face_refs") or []), "body": len(cfg.get("body_refs") or [])}
        return out

    def check(T, body: dict, for_start: bool = False) -> tuple:
        """(the check's answer, the spec or None, the target instance or None, the picks). for_start: a live test is
        left to the start itself (lt_start refuses it inside the start lock, in the classic words)."""
        try:
            iid, spec, why, n, rows, devices, picks = draft_spec(T, body, for_start)
        except InstanceDown as e:
            target = (body.get("draft") or {}).get("target") if isinstance(body.get("draft"), dict) else None
            return {"ok": False, "target": str(target or PC), "pictures": 0, "estimate": "",
                    "refusal": redact(str(e)), "picks": [], "driver": None, "devices": [], "live": None}, None, None, []
        live = None
        if spec is not None:
            if iid is None:
                why = T.validate(spec) or ""
                live = T.live_test()
                if not why and live and not for_start:
                    why = f"Test {live} is still running; wait for it or stop it first."
            else:
                why = T.precheck(spec) or drive_reasons(picks, rows)
        if iid is None:
            pick_reasons(T, picks, rows)
        return {"ok": spec is not None and not why, "target": iid or PC, "pictures": n,
                "estimate": T.estimate(n, max(1, len(devices))) if n else "", "refusal": redact(why) or None,
                "picks": rows, "driver": driver(T, picks, iid), "devices": devices, "live": live}, spec, iid, picks

    @api.post("/tests/check")
    def api_test_check(body=Depends(json_body)) -> Response:
        """Check a draft without a GPU: the classic form's checks and the full validation (an instance: the checks that
        need no files there). Nothing is written."""
        T = tester()
        answer, *_ = check(T, as_dict(body))
        return reply(answer)

    def followed(T, iid: str, tid: str) -> None:
        try:
            follow(T, open_test(T, iid, tid))
        except ApiError:
            pass

    def start_answer(view: dict) -> dict:
        """POST /tests's answer for a start that fetches from Google Drive first: as for every other one (started: False
        while nothing is, None when it may have started), with the job."""
        n = view["files"]
        said = {"cancelled": "Cancelled: the test was not started.", "failed": f"Not started: {view['error']}"}
        return {"started": {"started": True, "unknown": None}.get(view["state"], False), "test_id": view["test_id"],
                "where": view["instance"], "url": view["url"], "repeat": False, "start": view,
                "message": view["message"] or said.get(view["state"]) or
                f"Instance {view['instance']} fetches {'a LoRA' if n == 1 else f'{n} LoRAs'} from Google Drive; the "
                "test starts when that is done."}

    @api.post("/tests")
    def api_test_start(body=Depends(json_body)) -> Response:
        """Start a test (the classic Start test). Idempotent by start_key. With a LoRA from Google Drive the answer is
        a job (202, "start"): the instance fetches the files first, GET /tests/starts/{id} follows it, and a repeat
        gets the same job as it is now, never a second one unless it failed."""
        T = tester()
        b = as_dict(body)
        need_confirm(b, "start the test")
        key = b.get("start_key")
        if not isinstance(key, str) or not START_KEY_RE.match(key):
            raise ApiError(400, "bad_request", "start_key: 8 to 80 letters, digits, - or _ (one per Start press).")
        failed = state["starts"].failed(key)
        if failed is not None:  # its files did not arrive, or the instance refused: nothing runs, the key may try again
            keys.forget(key, failed)
        got = keys.begin(key, fingerprint(b.get("draft")))
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This start is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for another test; make a new "
                                                    "one for each Start press.")
        if got is not None:
            status, kept = got
            if "start" in kept:
                kept = start_answer(state["starts"].get(kept["start"]["id"]) or kept["start"])
            return reply({**kept, "repeat": True}, status)
        answer, status = None, 200
        try:
            checked, spec, iid, picks = check(T, b, for_start=True)
            if not checked["ok"]:
                return reply({"error": "not_started", "message": checked["refusal"] or "The test is not ready.",
                              "check": checked}, 409)
            if iid is None:
                tid, msg = T.start_local(spec, [g for g, _ in T.gpus()])
                started = bool(tid) and msg.startswith("Started")
                if tid is None:
                    return reply({"error": "not_started", "message": redact(msg)}, 409)
                answer = {"started": started, "test_id": tid, "where": PC, "message": redact(msg),
                          "url": f"{URL}/{PC}/{tid}", "repeat": False}
            elif any(p.get("drive") for p in picks):
                spec["test_id"] = loratest.new_test_id()  # (made before anything is sent: a lost answer has a name)
                loras = [{"cid": c["id"], **p["drive"]} for c, p in zip(spec["contestants"], picks) if p.get("drive")]
                view = state["starts"].begin(key, iid, spec, loras, checked["pictures"],
                                             on_started=lambda tid: followed(T, iid, tid))
                if view is None:
                    return reply({"error": "not_started", "message": f"Another test is on its way to instance {iid}: "
                                  "wait until it has started, or cancel it."}, 409)
                answer, status = start_answer(view), 202
            else:
                got = T.start_remote(iid, spec)
                tid = got.get("test_id")
                if tid is None:  # not sent, or refused: nothing runs, the same key may try again
                    return reply({"error": "not_started", "message": redact(got["message"])}, 409)
                if not got.get("folder", True):  # it started (or may have) but there is no folder here to follow
                    answer, status = {"error": "unknown", "started": got["started"], "test_id": tid, "where": iid,
                                      "message": redact(got["message"]), "url": None, "repeat": False}, 502
                    return reply(answer, status)
                answer = {"started": got["started"], "test_id": tid, "where": iid,
                          "message": redact(got["message"]), "url": f"{URL}/{iid}/{tid}", "repeat": False}
                followed(T, iid, tid)
            return reply(answer, status)
        finally:
            keys.finish(key, answer, status)

    # ---- the tests

    @api.get("/tests")
    def api_tests(limit: int = 100) -> Response:
        T = tester()
        limit = max(1, min(LIST_MAX, int(limit)))
        out = []
        for t in T.list_tests(limit):
            tid = _id(t.get("id"), loratest.TEST_ID_RE)
            inst = t.get("instance")
            if tid is None or (inst is not None and not INSTANCE_RE.match(str(inst))):
                continue
            where = PC if inst is None else str(inst)
            st = t.get("state")
            st = st if isinstance(st, str) and st in T.state_words else "unknown"
            out.append({"id": tid, "where": where, "instance": None if inst is None else where,
                        "name": _label(t.get("name")) or "LoRA test", "state": st,
                        "state_text": T.state_words.get(st, "Unknown"),
                        "created": _text(t.get("created"), 40) or None, "url": f"{URL}/{where}/{tid}"})
        return reply({"tests": out, "live": T.live_test()})

    # (the fixed paths come before /tests/{where}/{id})

    def drive_start(sid: str) -> dict:
        tester()
        view = state["starts"].get(sid)
        if view is None:
            raise ApiError(404, "start", "No such start (it ended long ago, or the Trainer restarted meanwhile). If "
                                         "its test is not in the list, start it again: what has arrived is used.")
        return view

    @api.get("/tests/starts")
    def api_test_starts() -> Response:
        """The starts that fetch from Google Drive first, newest first (a page that was reloaded finds its own)."""
        tester()
        return reply({"starts": state["starts"].list()})

    @api.get("/tests/starts/{sid}")
    def api_test_start_state(sid: str) -> Response:
        return reply(drive_start(sid))

    @api.post("/tests/starts/{sid}/cancel")
    def api_test_start_cancel(sid: str, body=Depends(json_body)) -> Response:
        """Cancel: no test is started. 409 once the test is being sent, or the job has ended."""
        need_confirm(as_dict(body), "cancel the start")
        drive_start(sid)
        if not state["starts"].cancel(sid):
            raise ApiError(409, "too_late", "It is too late to cancel this start: follow the test, and stop it there.")
        return reply(drive_start(sid))

    @api.get("/tests/downloads/{did}")
    def api_test_download_state(did: str) -> Response:
        tester()
        got = state["downloads"].get(did)
        if got is None:
            raise ApiError(404, "download", "No such download (it ended long ago, or the Trainer restarted).")
        return reply(got)

    def fetched_run(T, iid: str, job: str, name: str) -> tuple[FolderRun, Path]:
        """A file Pick downloaded: <Fleet downloads>/<instance>/<job>/<name>, as a FolderRun of that folder (links
        followed, nothing outside the downloads folder)."""
        if not INSTANCE_RE.match(str(iid)) or not isinstance(job, str) or not job or job.startswith((".", "_")) \
                or not isinstance(name, str) or not name.lower().endswith(".safetensors"):
            raise ApiError(404, "file", "No such file.")
        if state["downloads"].running(str(iid), job, name):
            raise ApiError(409, "downloading", "That file is still being downloaded from the instance.")
        pulls = T.pulls()
        folder = contained(pulls, f"{iid}/{job}", want_dir=True) if pulls is not None else None
        f = contained(folder, name) if folder is not None else None
        if f is None:
            raise ApiError(404, "file", "No such file.")
        return FolderRun(f"fetched:{iid}/{job}", folder), f

    @api.get("/tests/fetched/{iid}/{job}/{name}")
    def api_test_fetched(iid: str, job: str, name: str, request: Request) -> Response:
        """Download a LoRA file Pick copied from an instance."""
        T = tester()
        _, f = fetched_run(T, iid, job, name)
        return send_file(f, request, "application/octet-stream", file_headers, download=True)

    @api.post("/tests/fetched/{iid}/{job}/{name}/comfyui")
    def api_test_fetched_comfyui(iid: str, job: str, name: str, body=Depends(json_body)) -> Response:
        """Copy to ComfyUI for a file Pick copied from an instance: as POST /runs/{id}/comfyui ({how}: null,
        "replace" or "both"; 409 `exists` asks which)."""
        T = tester()
        run, f = fetched_run(T, iid, job, name)
        b = as_dict(body)
        return reply(actions.comfyui(run, hooks, f.name, b.get("how")))

    @api.get("/tests/{where}/{tid}")
    def api_test(where: str, tid: str) -> Response:
        T = tester()
        t = open_test(T, where, tid)
        follow(T, t)
        return reply(test_view(T, t, state["follower"]))

    @api.post("/tests/{where}/{tid}/stop")
    def api_test_stop(where: str, tid: str, body=Depends(json_body)) -> Response:
        T = tester()
        need_confirm(as_dict(body), "stop the test")
        t = open_test(T, where, tid)
        ok, text = T.stop(t.instance, t.id)
        if not ok:
            return reply({"error": "not_stopped", "message": redact(text)}, 409)
        follow(T, t)
        return reply({"stopping": True, "message": redact(text)})

    @api.get("/tests/{where}/{tid}/img/{rel:path}")
    def api_test_img(where: str, tid: str, rel: str, request: Request) -> Response:
        T = tester()
        where = parse_where(where)
        root = T.tests_root(None if where == PC else where)
        f = T.confined(tid, rel, T.image_exts, root=root, prefix="images") if root is not None else None
        media = inline_types.get(f.suffix.lower()) if f is not None else None
        if f is None or media is None or not media.startswith("image/"):
            return error(404, "not_found", "No such picture.")
        return send_file(f, request, media, file_headers)

    @api.get("/tests/{where}/{tid}/file/{kind}")
    def api_test_file(where: str, tid: str, kind: str, request: Request, page: int = 1) -> Response:
        """An export of a finished test: grid (JPEG; ?page=N when it has several pages), scores (xlsx) or report
        (PDF). Made on demand the first time (off the event loop), then served from the test's export/ folder."""
        T = tester()
        if kind not in EXPORT_KINDS:
            raise ApiError(404, "not_found", "No such export.")
        t = open_test(T, where, tid)
        if t.results is None:
            raise ApiError(409, "no_results", "This test has no results yet.")
        folder = export_dir_of(t)
        with export_guard:
            lock = export_locks.setdefault((t.where, t.id), threading.Lock())
            while len(export_locks) > 200:
                export_locks.pop(next(iter(export_locks)))
        with lock:
            names = _existing_exports(t.dir / folder, kind, T)
            if not names:
                try:
                    if t.instance is None:  # this PC's own test: the classic tab's export, from its files
                        names = T.export(EXPORT_KINDS[kind], t.dir)
                    else:  # an instance's: from the checked spec and results only, into export-checked/
                        names = T.export(EXPORT_KINDS[kind], t.dir, data=export_data(t), out_dir=t.dir / folder)
                except Exception as e:  # noqa: BLE001
                    raise ApiError(500, "export", redact(f"The export could not be made: {e}")) from e
        names = sorted(n for n in names if T.export_name.match(str(n)))
        if not names or not 1 <= page <= len(names):
            raise ApiError(404, "not_found", "No such page.")
        name = names[page - 1]
        ext = Path(name).suffix.lower()
        f = T.confined(t.id, f"{folder}/{name}", {ext}, root=t.root, prefix=folder)
        if f is None:
            raise ApiError(404, "not_found", "No such export.")
        return send_file(f, request, T.export_mime[ext], {**file_headers, "X-Pages": str(len(names))},
                         download=kind != "grid")

    # ---- Pick

    def copy_of(T, t: TestFolder, job: str, name: str, best) -> dict:
        """pick_info of an instance's file: <Fleet downloads>/<instance>/<job>/<name>, whether it is here or not."""
        pulls = T.pulls()
        folder = contained(pulls, f"{t.instance}/{job}", want_dir=True) if pulls is not None else None
        here = (folder is not None and contained(folder, name) is not None
                and not state["downloads"].running(t.instance, job, name))
        label = T.file_label(name[:-len(".safetensors")], job)
        return {"file": name, "label": label, "step": step_of(label), "strength": best, "where": t.instance,
                "local": here, "instance": t.instance, "job": job,
                "fetched": fetched_urls(t.instance, job, name) if here else None}

    def drive_settings(T, uid: str, name: str) -> bytes | None:
        """The settings of a LoRA of Google Drive, for the config.yaml beside Pick's copy; None when there are none."""
        about = next((r["about"] for r in T.drive_loras() if r["uid"] == uid), None)
        try:
            return loratest.settings_file(loratest.moved_settings(about, name).cfg)
        except loratest.SpecError:
            return None

    def pick_info(T, t: TestFolder, cid: str) -> dict:
        c = next((x for x in t.spec["contestants"] if x["id"] == cid), None)
        soup = next((x for x in t.spec["soups"] if x["id"] == cid), None)
        if soup is not None:
            raise ApiError(409, "cannot_pick", "A soup is mixed during the test and is not saved as a file, so it "
                                               "cannot be picked.")
        if c is None:
            raise ApiError(404, "contestant", "No such LoRA in this test.")
        if t.instance is not None and not t.mark:
            raise ApiError(409, "cannot_pick", "This test has no notes from this PC (remote.json), so which file it "
                                               "tested is not known here.")
        run_id = t.run_ids().get(cid)
        in_drive = drive_mark(t, cid)
        if not run_id and in_drive is None:
            raise ApiError(409, "cannot_pick", "Only a LoRA from a saved run can be picked (a loose folder has no "
                                               "run to pick it in).")
        best = (t.results or {}).get("best_strength", {}).get(cid)
        if best is not None and testmeasures.is_base(best):
            best = None  # the base model beat every strength: no strength to recommend for the file
        if t.instance is None:
            lora = c.get("lora") or ""
            p = Path(lora) if Path(lora).is_absolute() else Path(T.base()) / lora
            name, job = p.name, p.parent.name
            return {"run_id": run_id, "file": name, "label": T.file_label(p.stem, job), "step": step_of(
                T.file_label(p.stem, job)), "strength": best, "where": PC, "local": p.is_file(), "instance": None,
                "job": job, "fetched": None}
        if in_drive is not None:
            uid, name = in_drive
            return {"run_id": run_id, "source": "drive", **copy_of(T, t, f"{T.drive_folder}{uid}", name, best),
                    "label": next((x["label"] for x in t.spec["contestants"] if x["id"] == cid), "") or name}
        # only what this PC noted when it sent the test (remote.json), never the downloaded spec.json
        kept = t.mark.get("loras") if isinstance(t.mark.get("loras"), dict) else {}
        lora = kept.get(cid) if isinstance(kept.get(cid), str) else None
        if lora is None:
            raise ApiError(409, "cannot_pick", "This test's notes do not say which file of the instance it tested "
                                               "(a test started by an older Trainer, or downloaded without them).")
        m = REMOTE_LORA_RE.match(lora)
        if m is None or m.group(1).startswith((".", "_")) or ".." in lora:
            raise ApiError(409, "cannot_pick", "This test's notes do not say which file of the instance it tested.")
        return {"run_id": run_id, **copy_of(T, t, m.group(1), m.group(2), best)}

    @api.get("/tests/{where}/{tid}/pick/{cid}")
    def api_test_pick(where: str, tid: str, cid: str) -> Response:
        T = tester()
        t = open_test(T, where, tid)
        return reply(pick_info(T, t, cid))

    @api.post("/tests/{where}/{tid}/pick/{cid}/download")
    def api_test_pick_download(where: str, tid: str, cid: str, body=Depends(json_body)) -> Response:
        """Download from instance N: copy the picked file into <Fleet downloads>/<instance>/<job>/ in the background;
        GET /tests/downloads/{id} follows it. A LoRA of Google Drive comes from there, into a folder of its own."""
        T = tester()
        need_confirm(as_dict(body), "download the file")
        t = open_test(T, where, tid)
        if t.instance is None:
            raise ApiError(400, "bad_request", "This test ran on this PC; its files are here.")
        info = pick_info(T, t, cid)
        in_drive = drive_mark(t, cid)

        def from_drive(**k):
            return T.fetch_drive_lora(t.instance, *in_drive, drive_settings(T, *in_drive), **k)

        return reply(state["downloads"].start(t.instance, info["job"], info["file"], from_drive if in_drive else None))

    @api.post("/tests/{where}/{tid}/pick/{cid}")
    def api_test_pick_remember(where: str, tid: str, cid: str, body=Depends(json_body)) -> Response:
        """{strength}: the file the test used was taken (Copy to ComfyUI or Download in Pick this file). Remembered
        by the file's SHA-256 for its ComfyUI info card (comfycard.py); refused when the file here is another one."""
        from rulztrainer import comfycard

        T = tester()
        b = as_dict(body)
        t = open_test(T, where, tid)
        info = pick_info(T, t, cid)
        strength = _num(b.get("strength"))
        if strength is None or skey(strength) not in {skey(s) for s in t.spec["strengths"]} \
                or testmeasures.is_base(strength):
            raise ApiError(400, "bad_request", "strength: one of the test's strengths above 0.")
        if not info["local"]:
            raise ApiError(409, "cannot_pick", "The file the test used is not on this PC.")
        if t.instance is None:
            lora = next((c.get("lora") or "" for c in t.spec["contestants"] if c["id"] == cid), "")
            f = Path(lora) if Path(lora).is_absolute() else Path(T.base()) / lora
        else:
            f = Path(T.pulls()) / t.instance / info["job"] / info["file"]
        try:
            kept = comfycard.remember_pick(t.dir, cid, strength, tests_root=T.tests_root(None), base=T.base(),
                                           where=t.where, file=f)
        except comfycard.PickError as e:
            raise ApiError(409, "cannot_pick", str(e)) from None
        return reply({"remembered": True, "strength": kept})

    # ---- blind compare of two columns (the sessions of blind.py)

    @api.post("/tests/{where}/{tid}/blind")
    def api_test_blind(where: str, tid: str, body=Depends(json_body)) -> Response:
        """{x: {contestant, strength}, y: {...}}: a Blind compare session over the two columns (blind.py's routes
        serve it from then on)."""
        T = tester()
        b = as_dict(body)
        t = open_test(T, where, tid)
        if t.results is None:
            raise ApiError(409, "no_results", "This test has no results yet.")
        cols = {}
        ids = {c["id"] for c in t.spec["contestants"] + t.spec["soups"]}
        strengths = {skey(s): s for s in t.spec["strengths"]}
        for side in ("x", "y"):
            s = b.get(side)
            if not isinstance(s, dict) or s.get("contestant") not in ids or _num(s.get("strength")) is None \
                    or skey(s["strength"]) not in strengths:
                raise ApiError(400, "bad_request", f"{side}: {{contestant, strength}} of a column of this test.")
            cols[side] = {"contestant": s["contestant"], "strength": strengths[skey(s["strength"])]}
        root = t.root

        def resolve(rel):
            return T.confined(t.id, rel, T.image_exts, root=root, prefix="images")

        try:
            return reply(ui.blind.create_test(t.results, cols["x"], cols["y"], t.dir, t.id, resolve))
        except BlindError as e:
            return reply({"error": e.code, "message": e.message, **e.extra}, e.status)


def export_dir_of(t: TestFolder) -> str:
    """The folder of a test's exports the routes serve: export/ for a test of this PC (the classic tab's), export-
    checked/ for a test from an instance (made here from the checked data; an export/ the instance made, or the classic
    tab made from the raw files, is never served)."""
    return EXPORT_DIR if t.instance is None else EXPORT_CHECKED_DIR


def export_data(t: TestFolder) -> tuple[dict, dict]:
    """(spec, results) in loratest's file shapes, made from the checked TestFolder: what loratest_export reads for a
    test from an instance (labels cleaned, picture paths made here, no lora or config path of the instance)."""
    s = t.spec
    spec = {"test_id": t.id, "name": s["name"], "created": s["created"],
            "contestants": [{"id": c["id"], "label": c["label"], "run_id": t.run_ids().get(c["id"])}
                            for c in s["contestants"]],
            "soups": [{"id": x["id"], "label": x["label"], "of": x["of"], "weights": None} for x in s["soups"]],
            "prompts": s["prompts"], "prompt_kinds": s["prompt_kinds"], "seeds": s["seeds"],
            "strengths": s["strengths"], "devices": s["devices"], "without_once": s["without_once"],
            "companions": s.get("companions") or []}
    r = t.results or {}
    render = {k: v for k, v in (r.get("render") or {}).items() if k != "gpus" and v is not None}
    results = {"test_id": t.id, "complete": r.get("complete", False), "scale": r.get("scale"),
               "scale_note": r.get("scale_note") or "", "contestants": r.get("contestants") or [],
               "cells": r.get("cells") or [], "columns": r.get("columns") or [],
               "best_strength": r.get("best_strength") or {}, "winner": r.get("winner"), "render": render,
               "measures": r.get("measures"), "suggested": r.get("suggested"),
               "companions": r.get("companions") or []}
    return spec, results


def _existing_exports(d: Path, kind: str, T) -> list[str]:
    """The export files already in folder d (a test's export/ or export-checked/)."""
    ex = d
    try:
        names = [p.name for p in ex.iterdir() if p.is_file()] if ex.is_dir() else []
    except OSError:
        return []
    if kind == "grid":
        return [n for n in names if n.startswith("grid") and T.export_name.match(n)]
    want = {"scores": "scores.xlsx", "report": "report.pdf"}[kind]
    return [want] if want in names else []
