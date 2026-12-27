"""Phase 6, slice S4 (docs/new-ui-contract-p6-send.md): Send to vast.ai from the new UI's Train page, over the classic
SendManager (scripts/vast/rulz_send.py) the classic send dialog uses (rulztrainer/vastui.py SendDialog / SendView).
register(api, ui, ...) adds the routes under /api/v1/sends; api.mount calls it after vastroutes (its offer cache is
where a rent-and-send takes its offer from).

Nothing here re-implements the send: the plan is SendManager.preview (rulz_plan.plan_send), the send is
SendManager.create, its progress is SendManager.sends / get (the persistent state machine in sends.json), and cancel,
retry, keep, set_after and dismiss are the manager's own. The manager's beat (vastui.sends_loop) is started by webui's
startup with the Fleet's ticker, whichever page is open; the routes never tick it. What this module adds:

- Preview, then send. POST /sends/preview reads the settings draft at its id / rev (one run: a seeds run set is sent
  one run at a time), asks Hugging Face about its zip datasets (vastui.refresh_hf_zips), plans it, and keeps the
  config snapshot with a hash of what goes up (datasets, files, sizes). A send names that preview: the snapshot is
  planned again, a moved hash is 409 `changed`, and with anything to upload the hash must be echoed with
  confirm_uploads true. The model files' choices are validated against the plan (vastui.send_state's rules); a bucket
  route needs the bucket confirmed and is read again from Hugging Face here.
- Local only (security.local_only, registered for the walk): rent-and-send (/sends/rent), start-and-send
  (/sends/start), Hugging Face sign-in and bucket creation, and choosing destroy after the run (/sends/{sid}/after/
  destroy). The any-device POST /sends takes only a running instance and refuses destroy from another device.
- Destroy after the run is fixed by the origin of the request that made the send: it is recorded (this PC or another
  device) in app_send_origins.json beside sends.json when the send is made; a send of unknown origin (the classic
  page's, or a crash between the send and the record) counts as another device's, so no later change can upgrade
  stop to destroy from anywhere but a send made on this PC, and then only from this PC.
- Every send press carries a start_key, kept hashed in app_send_keys.json (vastroutes.RentKeys' format and writer:
  atomic, fsynced) before SendManager.create is called: a repeat, also after a restart of the app, gets the first
  answer and never sends (or rents, or starts) again. A press that began and never answered is looked up by the press
  id it stored on its send (SendManager.create's `press`), never by job name or time; not found -> 502 unknown, never
  sent again, and no origin is given to any send it cannot prove is its own. A preview acts once (the press that sends
  takes it) and expires after PREVIEW_KEEP_FOR; create gets the preview's pinned model-link sources. A
  rent goes through Market.rent inside create (its fsynced rent intent, one rent at a time, settled by the sends loop)
  with the server's copy of the offer from vastroutes' last search, never the browser's.
- Answers carry allow-listed fields only. Texts from an instance or vast.ai (steps, errors, warnings, results) pass
  vastmodel.safe_text; this PC's own paths (datasets, model files) keep their paths but lose any address or token; a
  model link is shown by its source (repo, version), never as its address; no API key or Hugging Face token ever
  reaches an answer (the sign-in state is a yes / no).
- Progress is polled: GET /sends (and /sends/{sid}) every 2 s as the classic sends card does (no live topic: the
  topic list is live.py's).

Not mounted on a vast.ai instance (Hooks.instance): the PC sends, an instance does not. Every route is a plain def
(FastAPI's worker pool): the plan walks the disk, the manager reads vast.ai and the Fleet."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .. import ignoremask
from rulztrainer.train_queue import read_for_write

from .answers import JSONResponse
from . import state as app_state
from . import vastmodel as V
from .fleetroutes import scrub
from .runs import split_id
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import START_KEY_RE, StartKeys
from .vastroutes import ANSWERS_KEPT_FOR, INSTANCE_ID_RE, RentKeys, boot_module, fingerprint, instance_changed, key_hash

log = logging.getLogger(__name__)

BASE = "/sends"
SEND_KEYS_FILE = "app_send_keys.json"
ORIGINS_FILE = "app_send_origins.json"
ORIGINS_KEPT = 2000
PREVIEWS_KEPT = 16
PREVIEW_KEEP_FOR = 1800.0  # seconds a preview may wait for its send (it acts once: the send that uses it takes it)
PREVIEW_GONE = ("That preview is no longer here (it was used by a send, waited too long, or the app restarted). Preview "
                "the send again.")
SENDS_SHOWN = 50
SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
FILE_KEY_RE = re.compile(r"^f\d{1,4}$")
BUCKET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
AFTERS = ("stop", "destroy", "leave")
HOWS = ("upload", "bucket", "standard")
ENDED = ("done", "failed", "cancelled")
NOT_AVAILABLE = "Sending to vast.ai is not available in this install."
NO_KEY = "Connect your vast.ai account first: this PC has no vast.ai API key."
LOCAL_ONLY = "Only from a browser on this PC."
SEND_UNKNOWN = ("The send may have been made: look at the sends list before sending again. Nothing is sent again for "
                "this press.")
DESTROY_WHY_ORIGIN = "Destroy is chosen only for a send made from a browser on this PC."
DESTROY_WHY_RENTED = "Destroy is only for instances this app rented."
HOW_LABELS = {"upload": "Upload to the instance", "bucket": "Via a Hugging Face bucket",
              "standard": "Use the standard file", "link": "The instance downloads it from the link"}
DRIVE_FILE_LABEL = "The instance downloads it from Google Drive"  # (vastui's words)
DRIVE_ZIP_LABEL = "Google Drive zip, downloaded by the instance"
AFTER_LABELS = {"stop": "Stop it", "destroy": "Destroy it", "leave": "Leave it running"}
ASSUMED_UPLOAD_MBPS = 100.0  # vastui.ASSUMED_UPLOAD_MBPS: this PC's upload speed is not known
LINK_SOURCE_FIELDS = ("kind", "name", "size", "repo_id", "path", "commit", "version", "file", "model", "base_model")
ZIP_SOURCE_FIELDS = ("repo_type", "repo_id", "path", "commit", "size")
TIMER_MARK = 987654321  # the one number covered_text is called with: the page puts the minutes where it stands
TIMER_UNCHECKED = "The start-up timer of this template could not be checked."


@dataclass
class SendHooks:
    """What the routes use (webui gives the real ones through from_services(vastui.SERVICES, vastui.WATCH); tests give
    fakes). manager(): rulz_send.SendManager or None; market(): rulz_market.Market or None; has_key(): whether the PC
    has a vast.ai API key (never the key); watch: vastui.AccountWatch (snapshot, request); files(): the rulz_files
    module (check_bucket_id, bucket_state, buckets, create_bucket, hf_login) or None; hf_signed_in(): whether a Hugging
    Face token is on this PC (a yes / no: the token never leaves rulz_files); refresh_zips(config) -> [notes]:
    vastui.refresh_hf_zips; step_seconds(config) -> seconds per step on the instance or None (the classic page has
    none yet: the run's cost then stays unknown); version: this app's RulZ AI Trainer version; warnings(cfg) -> [text]:
    webui.start_warnings (what the classic send_job lists in its dialog, never a block); rent_warnings: vastui's
    (offer, disk, bid, upload_bytes, models_gb) -> [text] (a disk too small for the models and the uploads)."""
    manager: Callable[[], Any]
    market: Callable[[], Any]
    has_key: Callable[[], bool] = lambda: False
    watch: Any = None
    files: Callable[[], Any] | None = None
    hf_signed_in: Callable[[], bool] | None = None
    refresh_zips: Callable[[dict], list] | None = None
    step_seconds: Callable[[dict], Any] | None = None
    version: str | None = None
    warnings: Callable[[Any], list] | None = None
    rent_warnings: Callable[..., list] | None = None
    now: Callable[[], float] = time.time


# What the after-run choice downloads (rulz_fleet: the newest training state comes too, by the Fleet's "Training
# state" rule: at the end on an on-demand rental, as it goes on an interruptible one, never for a race or a full
# fine-tune; older states stay on the instance, and the destroy check skips state_* folders)
AFTER_NOTE = ("Every result is downloaded to this PC first, with the newest resume state (unless the Fleet's Training "
              "state download is off; races and full fine-tunes keep none); older resume states stay on the instance. "
              "Destroy happens only when every file of the run is here, else it stops instead and says why.")


def from_services(services, watch, version: str | None = None, warnings=None) -> SendHooks:
    """The real hooks from vastui's Services and AccountWatch (webui.new_ui_hooks; not on an instance). warnings:
    webui.start_warnings."""
    from rulztrainer import vastui

    def files():
        return services.module("rulz_files")

    def signed_in() -> bool:
        mod = files()
        return bool(mod is not None and mod.hf_token())  # (only whether there is one: the token stays here)

    return SendHooks(manager=services.get_manager, market=services.get_market, has_key=services.has_key, watch=watch,
                     files=files, hf_signed_in=signed_in, refresh_zips=vastui.refresh_hf_zips, version=version,
                     warnings=warnings, rent_warnings=vastui.rent_warnings)


# ---------------------------------------------------------------- small stores


class SendKeys(RentKeys):
    """app_send_keys.json in the SendManager's folder, in RentKeys' format: {key hash: {"fp", "at", "state": "begun" |
    "done", "status", "answer", "local", "job"}}, written (fsynced) before SendManager.create is called."""

    def _path(self) -> Path | None:
        home = self.home_of()
        return Path(home) / SEND_KEYS_FILE if home else None

    def begin(self, khash: str, fp: str, extra: dict | None = None) -> None:  # (extra: the press's origin and job)
        with self._lock:
            data = self._load()
            data[khash] = {"fp": fp, "at": self.clock(), "state": "begun", **(extra or {})}
            self._save(data)


class Origins:
    """app_send_origins.json in the SendManager's folder: {send id: {"local": bool, "at"}}: where the request that made
    each send came from. A send with no entry counts as another device's."""

    _lock = threading.Lock()

    def __init__(self, home_of: Callable[[], Path | None], clock=time.time):
        self.home_of, self.clock = home_of, clock
        self._memory: dict = {}

    def _path(self) -> Path | None:
        home = self.home_of()
        return Path(home) / ORIGINS_FILE if home else None

    def _load(self) -> dict:
        p = self._path()
        if p is None:
            return self._memory
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}  # (unreadable: every send counts as another device's)
        return data if isinstance(data, dict) else {}

    def local(self, sid) -> bool:
        """True only for a send recorded as made from a browser on this PC."""
        with self._lock:
            got = self._load().get(sid) if isinstance(sid, str) else None
        return isinstance(got, dict) and got.get("local") is True

    def known(self, sid) -> bool:
        with self._lock:
            return isinstance(sid, str) and isinstance(self._load().get(sid), dict)

    def snapshot(self) -> dict:
        """{send id: True (this PC) | False (another device)}, read once (a list answer reads the file once)."""
        with self._lock:
            data = self._load()
        return {k: v.get("local") is True for k, v in data.items() if isinstance(v, dict)}

    def put(self, sid: str, local: bool) -> None:
        with self._lock:
            p = self._path()
            try:
                data = self._memory if p is None else read_for_write(p)[0]
            except OSError as e:  # (never raised: the send is made. Writing now would forget every earlier send's origin)
                log.warning("Where a send was made could not be saved: %s cannot be read (%s)", ORIGINS_FILE, e)
                return
            if isinstance(data.get(sid), dict):
                return  # (fixed at creation: never changed afterwards)
            data[sid] = {"local": bool(local), "at": self.clock()}
            items = sorted(((k, v) for k, v in data.items() if isinstance(v, dict)),
                           key=lambda kv: kv[1].get("at") or 0)[-ORIGINS_KEPT:]
            data = dict(items)
            if p is None:
                self._memory = data
                return
            V.mk()._save_json(p, data)


class Previews:
    """The previews a send may name: id -> {config, job, root, links, hash, files, gpus, at}. Memory only."""

    def __init__(self, clock=time.time):
        self._lock = threading.Lock()
        self._items: OrderedDict[str, dict] = OrderedDict()
        self.clock = clock

    def put(self, item: dict) -> str:
        pid = secrets.token_hex(8)
        with self._lock:
            self._items[pid] = {**item, "at": self.clock()}
            while len(self._items) > PREVIEWS_KEPT:
                self._items.popitem(last=False)
        return pid

    def get(self, pid) -> dict | None:
        if not isinstance(pid, str):
            return None
        with self._lock:
            got = self._items.get(pid)
        if got is None or self.clock() - got["at"] > PREVIEW_KEEP_FOR:
            return None
        return got

    def take(self, pid) -> dict | None:
        """Remove and answer the preview (None when gone or expired): a preview acts once. The pop is atomic, so of two
        presses that name one preview at the same time only one gets it."""
        if not isinstance(pid, str):
            return None
        with self._lock:
            got = self._items.pop(pid, None)
        if got is None or self.clock() - got["at"] > PREVIEW_KEEP_FOR:
            return None
        return got

    def give_back(self, pid: str, item: dict) -> None:
        """Put a taken preview back (its age kept) after a send that was refused before anything was sent."""
        with self._lock:
            if pid not in self._items:
                self._items[pid] = item
                while len(self._items) > PREVIEWS_KEPT:
                    self._items.popitem(last=False)


# ---------------------------------------------------------------- plain functions


def stamp(path) -> list:
    """[size, mtime_ns] of one file ([-1, -1] when it cannot be read)."""
    try:
        st = os.stat(path)
        return [int(st.st_size), int(st.st_mtime_ns)]
    except (OSError, ValueError, TypeError):
        return [-1, -1]


def folder_files(path) -> list:
    """[[relative name, size, mtime_ns]] of every visible file under a dataset folder (hidden files and folders left
    out, as rulz_plan's inventory does), sorted; a single file is [["", size, mtime_ns]]."""
    root = Path(path)
    if root.is_file():
        return [["", *stamp(root)]]
    out = []

    def fail(exc):
        out.append(["?unreadable", str(getattr(exc, "filename", "") or ""), -1])

    for base, dirs, names in os.walk(root, onerror=fail):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in names:
            if name.startswith("."):
                continue
            item = Path(base) / name
            out.append([item.relative_to(root).as_posix(), *stamp(item)])
    return sorted(out)


def inventory_hash(plan) -> str:
    """What goes up, as a hash, in the plan's order: every dataset (path, name, size, kind, a zip's checked sha256, and
    each file's relative name, size and mtime: a folder's files walked, a reference set's member paths) and every model
    file (path, size, mtime, kind, whether it has a standard file). A file swapped for one of the same size, or added,
    after the preview changes the hash."""
    ds = []
    for d in plan.datasets:
        kind = str(d.get("kind") or "")
        row = [str(d.get("path") or ""), str(d.get("name") or ""), int(V.num(d.get("bytes")) or 0), kind,
               str((d.get("source") or {}).get("sha256") or "") if isinstance(d.get("source"), dict) else ""]
        if kind == "files" and isinstance(d.get("files"), list):
            row.append([[str(f.get("path") or ""), str(f.get("name") or ""), *stamp(f.get("path"))]
                        for f in d["files"] if isinstance(f, dict)])
        elif kind == "folder" and d.get("path"):
            row.append(folder_files(d["path"]))
        ds.append(row)
    fs = [[str(e.get("path") or ""), int(V.num(e.get("bytes")) or 0), str(e.get("kind") or ""), bool(e.get("standard")),
           stamp(e.get("path")) if e.get("kind") != "link" and e.get("path") else None]
          for e in plan.files]
    return hashlib.sha256(json.dumps([ds, fs], sort_keys=True).encode("utf-8")).hexdigest()


def press_id(khash: str) -> str:
    """The id a press stores on its send (SendManager.create's `press`), from its key hash: a press that lost its
    answer finds exactly its own send by it, never another page's send of the same job."""
    return "app:" + str(khash)[:32]


def is_zip(d: dict) -> bool:
    """A zip that the instance downloads itself, from Hugging Face or from Google Drive."""
    return (d or {}).get("kind") == "hf_zip"


def from_drive(entry: dict) -> bool:
    """vastui.from_drive: the planned dataset's or file's source is the user's Google Drive."""
    source = (entry or {}).get("source")
    return isinstance(source, dict) and source.get("store") == "drive"


def drive_source_view(src: dict) -> dict:
    """What an answer says of a file in Google Drive: its uid in the library, never a Drive file id."""
    path = str(src.get("name") or src.get("path") or "")
    return {"store": "drive", "uid": V.safe_text(src.get("uid") or "", 16), "size": int(V.num(src.get("size")) or 0),
            "name": scrub(path.rsplit("/", 1)[-1], 200),
            **({"encrypted": src["encrypted"] is True, "cache": isinstance(src.get("cache"), dict)}
               if "encrypted" in src else {})}


def size_text(n) -> str:
    v = V.num(n) or 0.0
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or unit == "TB":
            return f"{v:.0f} {unit}" if unit == "B" else f"{v:.1f} {unit}"
        v /= 1024
    return f"{v:.1f} TB"


def file_options(entry: dict) -> list[str]:
    """vastui.file_options: both uploads and the standard file when there is one; a model link has one way."""
    if entry.get("kind") == "link":
        return ["link"]
    return ["upload", "bucket"] + (["standard"] if entry.get("standard") else [])


def default_choice(entry: dict) -> str | None:
    """vastui.default_choice: the standard file when there is one, the link for a link, else the user chooses."""
    if entry.get("kind") == "link":
        return "link"
    return "standard" if entry.get("standard") else None


def source_view(src, fields) -> dict | None:
    if not isinstance(src, dict):
        return None
    out = {}
    for k in fields:
        v = src.get(k)
        if isinstance(v, bool) or v is None:
            continue
        out[k] = v if isinstance(v, (int, float)) else V.safe_text(v, 200)
    return out


def file_view(i: int, e: dict) -> dict:
    link = e.get("kind") == "link"
    std = e.get("standard") if isinstance(e.get("standard"), dict) else None
    name = e.get("name") or ("" if link else Path(str(e.get("path") or "")).name)
    return {"key": f"f{i}", "name": scrub(name, 200), "path": None if link else scrub(e.get("path"), 1000),
            "keys": [scrub(k, 80) for k in (e.get("keys") or [e.get("key")]) if isinstance(k, str)],
            "bytes": int(V.num(e.get("bytes")) or 0), "kind": V.safe_text(e.get("kind") or "file", 20),
            "standard": None if std is None else {"file": scrub(std.get("file") or "", 200),
                                                  "repo": scrub(std.get("repo") or "", 200)},
            "source": None if not link else drive_source_view(e["source"]) if from_drive(e) else
            source_view(e.get("source"), LINK_SOURCE_FIELDS),
            "options": [{"key": k, "label": DRIVE_FILE_LABEL if k == "link" and from_drive(e) else HOW_LABELS[k]}
                        for k in file_options(e)], "default": default_choice(e)}


def dataset_view(d: dict) -> dict:
    files = d.get("files")
    count = len(files) if isinstance(files, list) else int(V.num(files) or 0)
    zipped = is_zip(d)
    return {"name": scrub(d.get("name") or "", 200), "path": scrub(d.get("path"), 1000) or None, "files": count,
            "bytes": int(V.num(d.get("bytes")) or 0), "kind": "hf_zip" if zipped else "folder",
            "source": None if not zipped else drive_source_view(d["source"]) if from_drive(d) else
            source_view(d.get("source"), ZIP_SOURCE_FIELDS),
            "uploads": not zipped, **({"label": DRIVE_ZIP_LABEL} if zipped and from_drive(d) else {})}


def plan_view(plan) -> dict:
    """The plan as an answer (paths of this PC kept, addresses and tokens taken out, links by their source)."""
    datasets = [dataset_view(d) for d in plan.datasets]
    files = [file_view(i, e) for i, e in enumerate(plan.files)]
    ds_up = sum(int(V.num(d.get("bytes")) or 0) for d in plan.datasets if not is_zip(d))
    ds_disk = sum(int(V.num(d.get("bytes")) or 0) * (2 if is_zip(d) else 1) for d in plan.datasets)
    return {"datasets": datasets, "files": files,
            "changes": [{"key": scrub(c.get("key"), 80), "old": scrub(c.get("old"), 300),
                         "new": scrub(c.get("new"), 300), "reason": scrub(c.get("reason"), 300)}
                        for c in plan.changes if isinstance(c, dict)],
            "blockers": [{"key": scrub(b.get("key"), 80), "path": scrub(b.get("path"), 1000),
                          "reason": scrub(b.get("reason") or "A problem", 300)} for b in plan.blockers
                         if isinstance(b, dict)],
            "notes": [scrub(n, 500) for n in plan.notes if isinstance(n, str)],
            "datasets_upload_bytes": ds_up, "datasets_disk_bytes": ds_disk,
            "files_bytes": sum(f["bytes"] for f in files if f["kind"] != "link"),
            "link_bytes": sum(f["bytes"] for f in files if f["kind"] == "link")}


def upload_text(nbytes, mbps=ASSUMED_UPLOAD_MBPS) -> str:
    """vastui.upload_text: the bytes and the time they take at the assumed speed."""
    b, m = V.num(nbytes), V.num(mbps)
    if not b or not m or m <= 0:
        return ""
    seconds = b * 8 / (m * 1e6)
    t = f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{max(1, round(seconds / 60))} min"
    return f"{size_text(b)} to send: about {t} at {m:g} Mbit/s (your connection's real speed decides)."


def can_cancel(send: dict) -> bool:
    """vastui.send_can_cancel: until the run is queued; after that only through the Fleet (Stop)."""
    if send.get("state") in ENDED:
        return False
    return not any(s.get("key") in ("queue", "run", "download", "after") and s.get("state") in ("going", "done", "failed")
                   for s in send.get("steps") or [])


def run_link(key) -> str | None:
    """The new UI's run id of the send's run on the instance (`fleet:<record key>`), when the key makes a valid id."""
    if not isinstance(key, str) or not key:
        return None
    rid = f"fleet:{key}"
    return rid if split_id(rid) is not None else None


def send_view(s: dict, origins: dict, local: bool) -> dict:
    """One send of SendManager.sends() / get() as an answer: allow-listed, texts made safe, the run link, the origin
    and what this browser may do with it. origins: Origins.snapshot()."""
    sid = s.get("id") if isinstance(s.get("id"), str) else ""
    steps = []
    for st in s.get("steps") or []:
        if not isinstance(st, dict):
            continue
        steps.append({"key": V.safe_text(st.get("key") or "", 20), "label": V.safe_text(st.get("label") or "", 80),
                      "state": V.safe_text(st.get("state") or "", 20), "text": V.safe_text(st.get("text") or "", 300),
                      "frac": V.num(st.get("frac")), "started": V.num(st.get("started")),
                      "ended": V.num(st.get("ended"))})
    state = V.safe_text(s.get("state") or "", 20)
    rented = bool(s.get("rented"))
    origin_local = origins.get(sid) is True
    countdown = V.num(s.get("countdown"))
    action = s.get("action") if s.get("action") in ("stop", "destroy") else None
    after = s.get("after") if s.get("after") in AFTERS else None
    view = {"id": sid, "job": V.safe_text(s.get("job") or "", 160), "created": V.num(s.get("created")),
            "instance": s.get("instance") if isinstance(s.get("instance"), int) else None,
            "label": V.safe_text(s.get("label") or "", 60), "after": after,
            "idle_minutes": V.num(s.get("idle_minutes")), "state": state, "step": V.safe_text(s.get("step") or "", 20),
            "steps": steps, "error": V.safe_text(s.get("error"), 500) or None,
            "warnings": [V.safe_text(w, 500) for w in s.get("warnings") or [] if w],
            "per_hour": V.money(s.get("per_hour")), "rented": rented, "started": bool(s.get("started")),
            "run_id": run_link(s.get("run")), "entry": V.safe_text(s.get("entry"), 60) or None,
            "countdown": countdown, "action": action, "result": V.safe_text(s.get("result") or "", 500) or None,
            "origin": "this_pc" if origin_local else ("other_device" if sid in origins else "unknown")}
    live = state not in ENDED
    view["actions"] = {
        "cancel": can_cancel({"state": state, "steps": steps}),
        "retry": state == "failed",
        "keep": countdown is not None and action is not None,
        "dismiss": not live,
        "after": live and after is not None,
        "destroy": live and rented and origin_local and local and after != "destroy"}
    if live and rented and after != "destroy" and not (origin_local and local):
        view["destroy_why"] = DESTROY_WHY_ORIGIN if not origin_local else LOCAL_ONLY
    return view


# ---------------------------------------------------------------- the routes


def register(api, ui, *, json_body, no_store: dict, send: SendHooks | None = None) -> None:
    """Add the /api/v1/sends routes. `send` (else ui.hooks.send, set by webui.new_ui_hooks) gives the services; with
    none every route answers 503 (local-only routes still refuse a remote browser first). Register it after
    vastroutes: a rent-and-send takes its offer from vastroutes' offer cache (ui.vast_state["offers"]). On a vast.ai
    instance nothing is added."""
    hooks = ui.hooks
    if app_state.instance_view(hooks) is not None:
        return
    given = send if send is not None else getattr(hooks, "send", None)
    clock = given.now if given is not None else time.time
    previews = Previews(clock)
    memory = StartKeys(keep_for=ANSWERS_KEPT_FOR, clock=clock)  # a press in flight (the file keeps its answer)
    ui.send_state = {"previews": previews, "memory": memory}

    # ---- helpers

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return body

    def services() -> SendHooks:
        if given is None:
            raise ApiError(503, "unavailable", NOT_AVAILABLE)
        return given

    def manager():
        try:
            mgr = services().manager()
        except ApiError:
            raise
        except Exception:  # noqa: BLE001
            mgr = None
        if mgr is None:
            raise ApiError(503, "unavailable", NOT_AVAILABLE)
        return mgr

    def market():
        try:
            m = services().market()
        except ApiError:
            raise
        except Exception:  # noqa: BLE001
            m = None
        if m is None:
            raise ApiError(503, "unavailable", NOT_AVAILABLE)
        return m

    def has_key() -> bool:
        try:
            return bool(services().has_key())
        except ApiError:
            raise
        except Exception:  # noqa: BLE001
            return False

    def need_key() -> None:
        if not has_key():
            raise ApiError(409, "no_key", NO_KEY)

    def home_of():
        try:
            mgr = services().manager()
        except Exception:  # noqa: BLE001
            return None
        return getattr(mgr, "home", None)

    origins = Origins(home_of, clock)

    def snapshot() -> dict:
        w = services().watch if given is not None else None
        try:
            snap = w.snapshot() if w is not None else None
        except Exception:  # noqa: BLE001
            snap = None
        return snap if isinstance(snap, dict) else {}

    def look_again() -> None:
        w = given.watch if given is not None else None
        if w is not None:
            try:
                w.request()
            except Exception:  # noqa: BLE001
                pass

    def files_mod():
        s = services()
        mod = None
        if s.files is not None:
            try:
                mod = s.files()
            except Exception:  # noqa: BLE001
                mod = None
        if mod is None:
            raise ApiError(503, "unavailable", "The Hugging Face bucket route is not available in this install.")
        return mod

    def fail(e: BaseException, fallback: str, status: int = 409) -> ApiError:
        kind = getattr(e, "kind", None)
        code = kind if isinstance(kind, str) and re.fullmatch(r"[a-z_-]{1,20}", kind) else "refused"
        if code in ("network", "server", "unreadable", "rate"):
            status = 502
        return ApiError(status, code, V.error_text(e, fallback))

    def files_error(e: BaseException, fallback: str) -> str:
        """rulz_files' own sentence (a FilesError, already scrubbed there) made safe, else the fallback."""
        if type(e).__name__ == "FilesError" and str(e).strip():
            return V.safe_text(str(e).strip(), 300) or fallback
        return V.error_text(e, fallback)

    def sid_of(text) -> str:
        if not isinstance(text, str) or not SID_RE.match(text):
            raise ApiError(404, "send", "No such send.")
        return text

    def get_send(mgr, sid: str) -> dict:
        try:
            got = mgr.get(sid)
        except Exception:  # noqa: BLE001  (SendError: no such send)
            raise ApiError(404, "send", "No such send.") from None
        if not isinstance(got, dict):
            raise ApiError(404, "send", "No such send.")
        return got

    def check_key(b: dict) -> str:
        key = b.get("start_key")
        if not isinstance(key, str) or not START_KEY_RE.match(key):
            raise ApiError(400, "bad_request", "start_key: 8 to 80 letters, digits, - or _ (one per press).")
        return key

    def iid_of(value) -> int:
        text = str(value) if isinstance(value, int) and not isinstance(value, bool) else value
        if not isinstance(text, str) or not INSTANCE_ID_RE.match(text) or int(text) <= 0:
            raise ApiError(400, "bad_request", "That instance id is not valid.")
        return int(text)

    def app_root() -> Path:
        if hooks.app_root is not None:
            return Path(hooks.app_root)
        from .configfiles import APP_ROOT

        return APP_ROOT

    def instance_rows(mgr) -> list[dict]:
        try:
            rows = mgr.instances()
        except Exception as e:  # noqa: BLE001
            raise fail(e, "Your vast.ai instances could not be read.", 502) from None
        return [r for r in rows or [] if isinstance(r, dict) and isinstance(r.get("id"), int)]

    def stopped(row: dict) -> bool:
        return (row.get("status") or "").lower() in ("stopped", "exited")

    def instance_target_view(row: dict, local: bool) -> dict:
        job = row.get("job")
        name = job.get("job") if isinstance(job, dict) else job
        start = bool(row.get("selectable")) and stopped(row)
        ok = bool(row.get("selectable")) and (not start or local)
        why = LOCAL_ONLY if start and not local else V.safe_text(row.get("reason") or "", 200) or (
            "" if ok else "Not available")
        return {"id": row["id"], "gpu_name": V.safe_text(row.get("gpu_name") or "", 80),
                "num_gpus": int(V.num(row.get("num_gpus")) or 1), "gpu_ram_mb": V.num(row.get("gpu_ram_mb")),
                "per_hour": V.money(row.get("per_hour")), "dph_total": V.money(row.get("dph_total")),
                "storage_per_hour": V.money(row.get("storage_per_hour")),
                "status": V.safe_text(row.get("status") or "", 40), "label": V.safe_text(row.get("label") or "", 60),
                "ours": bool(row.get("ours")), "is_rulz": bool(row.get("is_rulz")), "free_gb": V.num(row.get("free_gb")),
                "version": V.safe_text(row.get("version") or "", 40) or None,
                "job": V.safe_text(name or "", 160) or None, "waiting": int(V.num(row.get("waiting")) or 0),
                "sends": [V.safe_text(x, 40) for x in row.get("sends") or []],
                "selectable": ok, "needs_start": start, "why": why or None,
                "route": "/api/v1/sends/start" if start else "/api/v1/sends"}

    def offers_cache():
        return (getattr(ui, "vast_state", None) or {}).get("offers")

    def cached_offer(offer_id):
        if not isinstance(offer_id, int) or isinstance(offer_id, bool) or offer_id <= 0:
            raise ApiError(400, "bad_request", "offer_id: the id of an offer from the last search.")
        cache = offers_cache()
        got = cache.get(offer_id) if cache is not None else None
        if got is None:
            raise ApiError(409, "search_again", "That offer is not from a recent search here: search again.")
        return got

    def bid_of(o, b: dict):
        if getattr(o, "type", "ask") != "bid":
            return None
        bid = V.num(b.get("bid"))
        if bid is None or bid <= 0:
            raise ApiError(400, "bad_request", "An interruptible offer needs a bid (dollars per hour for the GPU).")
        return bid

    def resolve_target(t, mgr, local: bool) -> dict:
        """{"kind": "instance", "row"} or {"kind": "rent", "offer", "filters", "template", "bid", "price"} from the
        body's target ({"kind": "instance", "id"} | {"kind": "rent", "offer_id", "bid"?})."""
        if not isinstance(t, dict):
            raise ApiError(400, "bad_request", 'target: {"kind": "instance", "id"} or {"kind": "rent", "offer_id"}.')
        if t.get("kind") == "instance":
            n = iid_of(t.get("id"))
            row = next((r for r in instance_rows(mgr) if r["id"] == n), None)
            if row is None:
                raise ApiError(404, "instance", f"Instance {n} is not on your vast.ai account (any more).")
            return {"kind": "instance", "row": row}
        if t.get("kind") == "rent":
            o, filters, template, _ = cached_offer(t.get("offer_id"))
            bid = V.num(t.get("bid")) if getattr(o, "type", "ask") == "bid" else None
            return {"kind": "rent", "offer": o, "filters": filters, "template": template, "bid": bid,
                    "price": V.offer_price(o, bid), "disk": int(filters["disk"])}
        raise ApiError(400, "bad_request", 'target: {"kind": "instance", "id"} or {"kind": "rent", "offer_id"}.')

    def gpus_of(target) -> int:
        if target is None:
            return 1
        if target["kind"] == "rent":
            return int(V.num(getattr(target["offer"], "num_gpus", None)) or 1)
        return int(V.num(target["row"].get("num_gpus")) or 1)

    def ours_of(target) -> bool:
        return True if target is None or target["kind"] == "rent" else bool(target["row"].get("ours"))

    def prices(target) -> tuple[float | None, float | None]:
        if target is None:
            return None, None
        if target["kind"] == "rent":
            return target["price"], V.num(getattr(target["offer"], "storage_dph", None))
        row = target["row"]
        return V.num(row.get("dph_total")), V.num(row.get("storage_per_hour"))

    def extra_per_hour(target) -> float:
        """vastui.SendDialog.extra_per_hour: all of it for a new rental, the GPU part for a stopped instance, nothing
        for one that runs already."""
        if target is None:
            return 0.0
        gpu, disk = prices(target)
        if target["kind"] == "rent":
            return gpu or 0.0
        return max(0.0, (gpu or 0.0) - (disk or 0.0)) if stopped(target["row"]) else 0.0

    def cost_view(target, config: dict) -> dict:
        acct = snapshot().get("account") or {}
        acct = acct if isinstance(acct, dict) else {}
        credit = V.num(acct.get("credit"))
        burn = V.num((acct.get("burn") or {}).get("per_hour") if isinstance(acct.get("burn"), dict) else None) or 0.0
        gpu, disk = prices(target)
        add = extra_per_hour(target)
        run_hours = None
        s = services()
        if s.step_seconds is not None:
            try:
                seconds, steps = V.num(s.step_seconds(config)), V.num(config.get("steps"))
                run_hours = seconds * steps / 3600 if seconds and steps else None
            except Exception:  # noqa: BLE001
                run_hours = None
        return {"per_hour": V.money(gpu), "disk_per_hour": V.money(disk), "adds_per_hour": V.money(add),
                "credit": V.money(credit), "burn_per_hour": V.money(burn),
                "hours_now": V.lasts(credit, burn), "hours_after": V.lasts(credit, burn + add),
                "run_hours": round(run_hours, 2) if run_hours else None,
                "run_cost": V.money(run_hours * add) if run_hours and add > 0 else None,
                "note": "Traffic is not counted; the run's cost is shown only when its step time is known."}

    def timer_view(target) -> dict | None:
        """What the dialog says about the machine's own start-up timer (docs/vast-send-contract.md section 14; the
        sentences are rulz_boot's, never copied): {"floor": minutes, "leave": the sentence for "leave it running",
        "armed": the line for stop / destroy or None}. armed: {"text", "warn", "follows_idle"}: a text with
        "{minutes}" in it follows the idle minutes (the page puts max(floor, idle minutes) there, as
        rulz_boot.wait_minutes does); a text without it is final. Only the template's name could ever be a template's;
        its start command and environment are given to Market.boot_timer_problem and go no further."""
        boot = boot_module()
        if boot is None or target is None:
            return None
        armed = None
        try:
            if target["kind"] == "rent":
                fn = getattr(market(), "boot_timer_problem", None)
                try:
                    problem = fn(target.get("template")) if fn is not None else None
                    text = None if not isinstance(problem, str) else problem
                except Exception:  # noqa: BLE001
                    text = None
                if text == "":
                    armed = {"text": boot.covered_text(TIMER_MARK).replace(str(TIMER_MARK), "{minutes}"),
                             "warn": False, "follows_idle": True}
                else:
                    armed = {"text": boot.uncovered_text(V.safe_text(text, 300) if text else TIMER_UNCHECKED),
                             "warn": True, "follows_idle": False}
            elif stopped(target["row"]):
                fn = getattr(market(), "boot_timer_of", None)
                try:
                    info = fn(target["row"]["id"]) if fn is not None else None
                    minutes = int(info["minutes"]) if isinstance(info, dict) and info.get("state") == "set" else None
                except Exception:  # noqa: BLE001
                    minutes = None
                armed = ({"text": boot.covered_text(minutes), "warn": False, "follows_idle": False}
                         if minutes is not None else {"text": boot.NO_TIMER_TEXT, "warn": True, "follows_idle": False})
        except Exception:  # noqa: BLE001  (the dialog works without the line)
            armed = None
        return {"floor": int(boot.WAIT_FLOOR), "leave": boot.LEAVE_TEXT, "armed": armed}

    def after_view(target, local: bool, prefs: dict) -> dict:
        ours = ours_of(target)
        options = []
        for k in AFTERS:
            why = None
            if k == "destroy" and not ours:
                why = DESTROY_WHY_RENTED
            elif k == "destroy" and not local:
                why = LOCAL_ONLY
            options.append({"key": k, "label": AFTER_LABELS[k], "available": why is None, "why": why})
        saved = prefs.get("after") if prefs.get("after") in AFTERS else "stop"
        default = "leave" if not ours else saved  # (vastui.after_default)
        if default == "destroy" and not local:
            default = "stop"
        idle = V.num(prefs.get("idle_minutes"))
        return {"options": options, "default": default,
                "idle_minutes": int(min(1440, max(10, idle))) if idle else 60, "timer": timer_view(target),
                "note": AFTER_NOTE
                        + ("" if ours or target is None else " This instance was not rented by this app, so it is "
                                                             "left running unless you pick Stop.")}

    def prefs_of() -> dict:
        try:
            p = market().prefs()
        except Exception:  # noqa: BLE001
            return {}
        return p if isinstance(p, dict) else {}

    def draft_config(b: dict) -> tuple[dict, str, list]:
        """The draft at {"id", "rev"}: (config dict, job name, warnings). One run only."""
        i, rev = b.get("id"), b.get("rev")
        if not isinstance(i, str):
            raise ApiError(400, "bad_request", "id is the id of the draft the run was set up on (text).")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise ApiError(400, "bad_request", "rev is the rev of the draft the run was set up on (a whole number).")
        make = getattr(ui, "draft", None)
        if make is None:
            raise ApiError(503, "draft", "The settings draft is not available here.")
        try:
            status, out = make().run_set_config_checked(i, rev)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001 - what the classic page refuses on Send: "A setting is invalid"
            text = str(e) if isinstance(e, (TypeError, ValueError)) else type(e).__name__
            raise ApiError(400, "invalid", f"A setting is invalid: {scrub(text, 300)}") from None
        if status != 200:
            raise ApiError(409, "changed", "The draft changed since you looked: look at it again.")
        cfg, _emptied, run_as = out
        if (run_as or {}).get("mode") == "seeds":
            raise ApiError(409, "seeds", "Send sends one run: set Run as to one run (a run set of several seeds is "
                                         "sent one run at a time).")
        warnings = []
        s = services()
        if s.warnings is not None:  # (webui.send_job: start_warnings are listed in the dialog, they do not block)
            try:
                warnings = [scrub(w, 400) for w in s.warnings(cfg) or [] if isinstance(w, str)]
            except Exception:  # noqa: BLE001
                warnings = []
        return cfg.to_dict(), str(getattr(cfg, "job_name", "") or ""), warnings

    def plan_of(mgr, config: dict, gpus: int, links=None):
        try:
            return mgr.preview(config, app_root(), gpus, links=links) if links is not None else \
                mgr.preview(config, app_root(), gpus)
        except Exception as e:  # noqa: BLE001
            raise fail(e, "The run's files could not be looked at.") from None

    def drive_zips_gone(plan) -> tuple[list[dict], list[str]]:
        """(blockers, notes) for the plan's zips in Google Drive, asked now: a zip that Google does not hold as recorded,
        or a Drive that is not connected, is a blocker; a Google that does not answer says nothing about the file."""
        zips = {str(d["source"].get("uid")): d for d in plan.datasets if is_zip(d) and from_drive(d)}
        fleet = ui.hooks.fleet() if zips and ui.hooks.fleet is not None else None
        if fleet is None:
            return [], []

        def blocked(d: dict, why: str) -> dict:
            return {"key": "datasets", "path": str(d.get("name") or ""), "reason": why}

        try:
            library, drive = fleet.library, fleet.drive
            if drive.status()["state"] != "ready":
                return [blocked(d, "its zip is in Google Drive, which is not connected") for d in zips.values()], []
            items = library.items()
            said = {uid: "it is not in the list of files in Google Drive" for uid in zips if uid not in items}
            said.update(library.check({uid: items[uid] for uid in zips if uid in items}, drive))
        except Exception as e:  # noqa: BLE001  (its text may name an address)
            print(f"[new ui] sends: asking Google about a zip: {type(e).__name__}", flush=True)
            return [], ["Google Drive could not be asked whether the datasets' zips are still there."]
        return [blocked(zips[uid], f"the zip in Google Drive cannot be used ({V.safe_text(why, 200)}): save the dataset "
                                   "there again, or remove the zip on the dataset's page")
                for uid, why in said.items() if why], []

    # ---- read: the sends and their progress

    @api.get(BASE)
    def api_sends(request: Request, active: int = 0) -> Response:
        """The sends, newest first ({"sends": [send], "local", "runs_here"}), each with its steps (rent, boot, reach,
        setup, update, files, datasets, check, queue, run, download, after), its run's id once it has one and what this
        browser may do. Polled (every 2 s while a send is on its way, as the classic sends card does)."""
        local = is_local_viewer(request)
        try:
            mgr = manager()
        except ApiError as e:
            return reply({"available": False, "why": e.message, "local": local, "sends": []})
        try:
            items = mgr.sends(active=bool(active))
        except Exception as e:  # noqa: BLE001
            raise fail(e, "The sends could not be read.", 502) from None
        omap = origins.snapshot()
        return reply({"available": True, "local": local, "runs_here": getattr(mgr, "holder", None) is not None,
                      "sends": [send_view(s, omap, local) for s in list(items or [])[:SENDS_SHOWN]
                                if isinstance(s, dict)]})

    @api.get(BASE + "/targets")
    def api_targets(request: Request) -> Response:
        """Where a run can go: the account's instances joined with the Fleet's last look (SendManager.instances: free
        disk, version, what runs there), each selectable or with why not, plus renting one that fits (the offers of
        POST /api/v1/vast/offers mode "fit"; this PC only)."""
        local = is_local_viewer(request)
        mgr = manager()
        rows = instance_rows(mgr)
        key = has_key()
        rent_why = None if local and key else (LOCAL_ONLY if not local else NO_KEY)
        return reply({"local": local, "key": key, "instances": [instance_target_view(r, local) for r in rows],
                      "rent": {"available": rent_why is None, "why": rent_why,
                               "offers_route": "/api/v1/vast/offers", "mode": "fit", "route": "/api/v1/sends/rent"},
                      "version_here": services().version})

    @api.get(BASE + "/{sid}")
    def api_send(request: Request, sid: str) -> Response:
        """One send ({"send"}), as in the list."""
        mgr = manager()
        return reply({"send": send_view(get_send(mgr, sid_of(sid)), origins.snapshot(), is_local_viewer(request))})

    # ---- preview

    @api.post(BASE + "/preview")
    def api_preview(request: Request, body=Depends(json_body)) -> Response:
        """{"id", "rev" (the draft), "target"?: {"kind": "instance", "id"} | {"kind": "rent", "offer_id", "bid"?}} ->
        what the send would do: the run's job, datasets and model files with sizes and choices, settings that change
        on the instance, blockers, notes, warnings (what matters only on this PC's GPUs), the after-run choices, the
        cost with the target, the Hugging Face bucket state, and `preview` + `uploads_hash` for the send. Nothing is
        sent, rented or written (Hugging Face is asked about the run's zip datasets, as the classic dialog does, and
        Google about a LoRA in Google Drive that the run continues from)."""
        b = as_dict(body)
        local = is_local_viewer(request)
        mgr = manager()
        config, job, warnings = draft_config(b)
        target = resolve_target(b["target"], mgr, local) if b.get("target") is not None else None
        zip_notes = []
        s = services()
        if s.refresh_zips is not None:
            try:
                zip_notes = [V.safe_text(n, 400) for n in s.refresh_zips(config) or []]
            except Exception:  # noqa: BLE001  (the last checked versions stand)
                zip_notes = []
        gpus = gpus_of(target)
        plan = plan_of(mgr, config, gpus)
        digest = inventory_hash(plan)
        gone, asked = drive_zips_gone(plan)  # (before a machine is rented for a run that cannot get its dataset)
        plan.blockers = [*plan.blockers, *gone]
        zip_notes += asked
        pid = previews.put({"config": config, "job": job, "links": dict(plan.links or {}), "hash": digest,
                            "gpus": gpus, "gone": gone})
        view = plan_view(plan)
        if target is not None and target["kind"] == "instance":
            painted = ignoremask.send_warning(
                ignoremask.painted_datasets(plan.datasets, config.get("reg_dir")), target["row"])
            if painted:  # (a rented one gets the newest release)
                warnings = [*warnings, V.safe_text(painted, 400)]
        prefs = prefs_of()
        mbps = ASSUMED_UPLOAD_MBPS
        if target is not None and target["kind"] == "rent":
            mbps = min(mbps, V.num(getattr(target["offer"], "inet_down", None)) or mbps)
        default_up = view["datasets_upload_bytes"] + sum(
            f["bytes"] for f in view["files"] if f["default"] in ("upload", "bucket"))
        uploads = bool(view["datasets_upload_bytes"] or view["files_bytes"])
        signed = None
        if s.hf_signed_in is not None and any("bucket" in [o["key"] for o in f["options"]] for f in view["files"]):
            try:
                signed = bool(s.hf_signed_in())
            except Exception:  # noqa: BLE001
                signed = None
        target_view = None
        if target is not None:
            target_view = instance_target_view(target["row"], local) if target["kind"] == "instance" else {
                "kind": "rent", "offer": V.offer_view(target["offer"], target["disk"]), "bid": target["bid"],
                "price_per_hour": V.money(target["price"]), "disk_gb": target["disk"], "can_send": local,
                "why": None if local else LOCAL_ONLY, "route": "/api/v1/sends/rent", "warnings": []}
            if target["kind"] == "rent" and s.rent_warnings is not None:
                need = view["files_bytes"] + view["link_bytes"] + view["datasets_disk_bytes"]
                try:
                    target_view["warnings"] = [V.safe_text(w, 400) for w in s.rent_warnings(
                        target["offer"], target["disk"], target["bid"], need, V.MODELS_GB) or []]
                except Exception:  # noqa: BLE001
                    target_view["warnings"] = []
        return reply({"preview": pid, "expires_in": int(PREVIEW_KEEP_FOR), "job": V.safe_text(job, 160),
                      "uploads_hash": digest, "needs_confirm": uploads, **view, "warnings": warnings,
                      "zip_notes": zip_notes, "gpus": gpus, "target": target_view,
                      "upload_text": upload_text(default_up, mbps), "assumed_mbps": mbps,
                      "after": after_view(target, local, prefs), "cost": cost_view(target, config),
                      "bucket": {"default": V.safe_text(prefs.get("bucket") or "", 200) or None,
                                 "signed_in": signed},
                      "update": {"version_here": s.version},
                      "can_send": not view["blockers"], "local": local})

    # ---- send (three routes: a running instance from any device; start-and-send and rent-and-send this PC only)

    def choices_of(b: dict, plan) -> tuple[dict, bool]:
        """SendManager.create's choices ({path: {"how", "bucket"?}}) from the body's {"f<n>": how}, checked against
        the plan as vastui.send_state does; and whether a bucket is needed."""
        raw = b.get("choices", {})
        if not isinstance(raw, dict) or not all(isinstance(k, str) and FILE_KEY_RE.match(k) for k in raw):
            raise ApiError(400, "bad_request", 'choices: {"f0": "upload" | "bucket" | "standard", ...} by the '
                                               "preview's file keys.")
        out, bucket_needed = {}, False
        known = {f"f{i}" for i in range(len(plan.files))}
        extra = sorted(set(raw) - known)
        if extra:
            raise ApiError(400, "bad_request", f"No such file in the preview: {', '.join(extra)}.")
        for i, entry in enumerate(plan.files):
            if entry.get("kind") == "link":
                continue
            how = raw.get(f"f{i}") or default_choice(entry)
            name = Path(str(entry.get("path") or "")).name
            if how not in HOWS or (how == "standard" and not entry.get("standard")):
                raise ApiError(409, "choose", f"Choose how to send {scrub(name, 200)}.")
            if how == "bucket":
                bucket_needed = True
            out[entry["path"]] = {"how": how}
        return out, bucket_needed

    def checked_bucket(b: dict) -> str:
        bucket = b.get("bucket")
        if not isinstance(bucket, str) or not BUCKET_RE.match(bucket.strip()):
            raise ApiError(400, "bad_request", "bucket: the Hugging Face bucket as owner/name.")
        if b.get("bucket_confirmed") is not True:
            raise ApiError(409, "confirm_bucket", "Confirm the Hugging Face bucket (bucket_confirmed true).")
        bucket = bucket.strip()
        mod = files_mod()
        try:
            st = mod.bucket_state(bucket)
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "bucket", files_error(e, "That bucket name is not valid.")) from None
        if not isinstance(st, dict) or st.get("error"):
            raise ApiError(409, "bucket", f"Hugging Face could not tell if {bucket} exists.")
        if not st.get("exists"):
            raise ApiError(409, "bucket", f"{bucket} does not exist yet: create it first.")
        return bucket

    def find_sent(mgr, press: str) -> dict | None:
        """The send this press made, proven by the press id stored on it (None when there is none: a send of the same
        job made by another page or device is never taken for this press's)."""
        if not isinstance(press, str) or not press:
            return None
        try:
            items = mgr.sends()
        except Exception:  # noqa: BLE001
            return None
        return next((s for s in items or [] if isinstance(s, dict) and s.get("press") == press), None)

    def sent_answer(s: dict, local: bool, state: str = "sent", message: str = "") -> dict:
        return {"state": state, "send": send_view(s, origins.snapshot(), local),
                "message": message or f"{V.safe_text(s.get('job') or '', 160)} is on its way to vast.ai. It goes on "
                                      "in the background; its progress is in the sends list."}

    def press(request: Request, body, kind: str) -> Response:
        """One send press (kind "send" | "start" | "rent"); see the three routes."""
        b = as_dict(body)
        local = is_local_viewer(request)
        if b.get("confirm") is not True:
            raise ApiError(400, "bad_request", 'Send {"confirm": true} to send the run.')
        key = check_key(b)
        khash = key_hash("send:" + key)
        fp = fingerprint("send", kind, b.get("preview"), b.get("uploads_hash"), b.get("choices"), b.get("bucket"),
                         b.get("after"), b.get("idle_minutes"), b.get("update"), b.get("target"), b.get("price"),
                         b.get("bid"), b.get("shown"), b.get("template"))
        mgr = manager()
        keys = SendKeys(home_of, clock)
        got = memory.begin(key, fp)
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This send is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for something else; make a new "
                                                    "one for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer, status, keep = None, 200, False
        try:
            status, answer, keep = press_once(mgr, keys, khash, fp, b, kind, local)
            return reply({**answer, "repeat": answer.get("repeat", False)}, status)
        finally:
            memory.finish(key, answer if keep and answer is not None else None, status)

    def press_once(mgr, keys: SendKeys, khash: str, fp: str, b: dict, kind: str, local: bool):
        """(status, answer, keep). The record of earlier presses is read first: a repeat is answered before anything
        else is looked at, and a press that began and never answered is never sent again."""
        before = keys.get(khash)
        if before is not None:
            if before.get("fp") != fp:
                raise ApiError(409, "start_key_reused", "This start_key was already used for something else; make a "
                                                        "new one for each press.")
            if before.get("state") == "done" and isinstance(before.get("answer"), dict):
                return int(before.get("status") or 200), {**before["answer"], "repeat": True}, True
            found = find_sent(mgr, str(before.get("press") or ""))
            if found is not None:
                if isinstance(found.get("id"), str):
                    origins.put(found["id"], before.get("local") is True)
                ans = {**sent_answer(found, local), "repeat": True}
                keys.finish(khash, 200, ans)
                return 200, ans, True
            return 502, {"state": "unknown", "error": "unknown", "message": SEND_UNKNOWN, "repeat": True}, True

        pv = previews.get(b.get("preview"))
        if pv is None:
            raise ApiError(409, "preview_gone", PREVIEW_GONE)
        after = b.get("after", "stop")
        if after not in AFTERS:
            raise ApiError(400, "bad_request", 'after: "stop", "destroy" or "leave".')
        if after == "destroy" and not local:
            raise ApiError(403, "local_only", "Destroy after the run is chosen only from a browser on this PC.")
        idle = b.get("idle_minutes", 60)
        if isinstance(idle, bool) or not isinstance(idle, int) or not 10 <= idle <= 1440:
            raise ApiError(400, "bad_request", "idle_minutes: a whole number from 10 to 1440.")
        update = b.get("update", False)
        if not isinstance(update, bool):
            raise ApiError(400, "bad_request", "update: true or false.")
        need_key()
        kw: dict = {"after": after, "idle_minutes": idle, "update": update}
        if kind == "rent":
            t = b.get("target")
            if not isinstance(t, dict) or t.get("kind") != "rent":
                raise ApiError(400, "bad_request", 'target: {"kind": "rent", "offer_id", "bid"?}.')
            o, filters, template, _ = cached_offer(t.get("offer_id"))
            bid = bid_of(o, t)
            price = V.offer_price(o, bid)
            shown = V.num(b.get("price"))
            if shown is None or price is None or abs(price - shown) > 0.0005:
                return 409, {"error": "price_changed", "message": "The price is not the one this offer has here: look "
                                                                  "at the offer again.",
                             "price_per_hour": V.money(price)}, False
            tkey = b.get("template")
            if tkey is not None:
                if not isinstance(tkey, str) or not tkey or len(tkey) > 80:
                    raise ApiError(400, "bad_request", 'template: "builtin" or a template key.')
                if tkey == "builtin":
                    template = None
                else:
                    try:
                        items = list(market().templates())
                    except Exception as e:  # noqa: BLE001
                        raise fail(e, "The templates could not be read.", 502) from None
                    template = next((x for x in items if isinstance(x, dict) and x.get("hash_id") == tkey), None)
                    if template is None:
                        return 409, {"error": "template", "message": "That template is not on your vast.ai account "
                                                                     "(any more)."}, False
            kw["rent"] = {"offer": o, "filters": filters, "template": template, "disk": int(filters["disk"]),
                          "bid": bid}
            gpus = int(V.num(getattr(o, "num_gpus", None)) or 1)
        else:
            t = b.get("target")
            if not isinstance(t, dict) or t.get("kind") != "instance":
                raise ApiError(400, "bad_request", 'target: {"kind": "instance", "id"}.')
            n = iid_of(t.get("id"))
            row = next((r for r in instance_rows(mgr) if r["id"] == n), None)
            if row is None:
                raise ApiError(404, "instance", f"Instance {n} is not on your vast.ai account (any more).")
            if kind == "send":
                if stopped(row):
                    raise ApiError(403, "local_only", f"Instance {n} is stopped: starting it bills, so it is started "
                                                      "only from a browser on this PC (Start and send).")
                if (row.get("status") or "") != "running" or not row.get("selectable"):
                    raise ApiError(409, "not_selectable", V.safe_text(row.get("reason") or "", 200) or
                                   f"Instance {n} cannot take this run.")
            else:  # start
                if not stopped(row) or not row.get("selectable"):
                    raise ApiError(409, "not_stopped", f"Instance {n} is not stopped: send to it without starting.")
                shown = b.get("shown") if isinstance(b.get("shown"), dict) else None
                if shown is None:
                    raise ApiError(400, "bad_request", "shown: the instance's status and dph_total as the confirm "
                                                       "showed them.")
                change = instance_changed({**shown, "id": n}, row)
                if change:
                    look_again()
                    return 409, {"error": "changed", "message": change + " Nothing was started: look at it and press "
                                                                         "again."}, False
                kw["start"] = True
                kw["shown"] = V.num(row.get("dph_total"))
            if after == "destroy" and not row.get("ours"):
                raise ApiError(409, "destroy", DESTROY_WHY_RENTED)
            kw["instance"] = n
            gpus = int(V.num(row.get("num_gpus")) or 1)
        plan = plan_of(mgr, pv["config"], gpus, links=pv["links"])
        digest = inventory_hash(plan)
        if digest != pv["hash"] or b.get("uploads_hash") != pv["hash"]:
            return 409, {"error": "changed", "message": "What goes up changed since the preview (or the hash is not "
                                                        "the preview's): preview the send again."}, False
        if plan.blockers or pv["gone"]:
            first = [*plan.blockers, *pv["gone"]][0]
            return 409, {"error": "blocked", "message": scrub(f"{first.get('reason') or 'A problem'}: "
                                                              f"{first.get('path') or first.get('key') or ''}", 500)}, \
                False
        choices, bucket_needed = choices_of(b, plan)
        uploads = any(not is_zip(d) and V.num(d.get("bytes")) for d in plan.datasets) or any(
            c["how"] in ("upload", "bucket") for c in choices.values())
        if uploads and b.get("confirm_uploads") is not True:
            return 409, {"error": "confirm_uploads", "message": "Confirm the files of this PC that go up (send "
                                                                "confirm_uploads true with the preview's "
                                                                "uploads_hash)."}, False
        if bucket_needed:
            bucket = checked_bucket(b)
            for c in choices.values():
                if c["how"] == "bucket":
                    c["bucket"] = bucket
        kw["choices"] = choices
        kw["links"] = dict(pv["links"] or {})  # exactly the model-link sources the confirm showed, never asked again
        job = pv["job"]
        pid = b.get("preview")
        if previews.take(pid) is None:  # a preview acts once: a replay with a new key, or a second press, stops here
            raise ApiError(409, "preview_gone", PREVIEW_GONE)
        press = press_id(khash)
        kw["press"] = press
        keys.begin(khash, fp, {"local": local, "job": job, "press": press})  # fsynced before anything is sent
        try:
            made = mgr.create(job, pv["config"], app_root(), **kw)
        except Exception as e:  # noqa: BLE001
            name = type(e).__name__
            if name == "MarketError" and getattr(e, "kind", None) == "pending":
                found = find_sent(mgr, press)
                if found is not None and isinstance(found.get("id"), str):
                    origins.put(found["id"], local)
                ans = sent_answer(found, local, "pending", V.error_text(e, SEND_UNKNOWN)) if found is not None else \
                    {"state": "pending", "message": V.error_text(e, SEND_UNKNOWN)}
                keys.finish(khash, 202, ans)
                look_again()
                return 202, ans, True
            late = find_sent(mgr, press) if name == "SendError" else None
            if late is not None and late.get("state") not in ENDED:
                # the send was saved (and may have rented or started) before the error: never "nothing was sent"
                ans = {**sent_answer(late, local, "uncertain", V.error_text(e, SEND_UNKNOWN)), "error": "uncertain"}
                keys.finish(khash, 409, ans)
                look_again()
                return 409, ans, True
            if name == "SendError" or (name == "MarketError" and getattr(e, "definite", False)):
                keys.drop(khash)  # nothing was sent, started or rented: the same press may try again
                previews.give_back(pid, pv)
                err = fail(e, "The send could not be made.")
                ans = {"error": err.code, "state": "refused", "message": err.message}
                data = getattr(e, "data", None) or {}
                if V.num(data.get("new_price")) is not None:
                    ans["new_price"] = V.money(data["new_price"])
                if V.num(data.get("min_bid")) is not None:
                    ans["min_bid"] = V.money(data["min_bid"])
                return err.status, ans, False
            print(f"[vast app] send: {name}", flush=True)
            ans = {"state": "unknown", "error": "unknown", "message": SEND_UNKNOWN}
            keys.finish(khash, 502, ans)
            look_again()
            return 502, ans, True
        if isinstance(made, dict) and isinstance(made.get("id"), str):
            origins.put(made["id"], local)
        try:
            market().set_prefs(after=after, idle_minutes=idle)  # (remembered, as the classic dialog does)
        except Exception:  # noqa: BLE001
            pass
        ans = sent_answer(made if isinstance(made, dict) else {}, local)
        keys.finish(khash, 200, ans)
        look_again()
        return 200, ans, True

    @api.post(BASE)
    def api_send_create(request: Request, body=Depends(json_body)) -> Response:
        """Send the previewed run to a running instance (any device). {"confirm": true, "start_key", "preview",
        "uploads_hash", "confirm_uploads"?: true (with anything to upload), "target": {"kind": "instance", "id"},
        "choices"?: {"f<n>": "upload" | "bucket" | "standard"}, "bucket"?, "bucket_confirmed"?: true, "after"?: "stop" |
        "leave" | "destroy" (this PC only, an instance this app rented), "idle_minutes"?: 10..1440, "update"?: bool}.
        200 {"state": "sent", "send"}; 409 a refusal (nothing sent: `changed`, `confirm_uploads`, `choose`,
        `confirm_bucket`, `bucket`, `preview_gone`, a SendError); 502 {"state": "unknown"}. A stopped instance is 403
        local_only (it bills: /sends/start). A repeat of the start_key, also after a restart, gets the first answer."""
        return press(request, body, "send")

    register_local_only("POST", "/api/v1" + BASE + "/start")

    @api.post(BASE + "/start", dependencies=[Depends(local_only)])
    def api_send_start(request: Request, body=Depends(json_body)) -> Response:
        """Start a stopped instance and send the previewed run there (this PC only): as POST /sends, plus "shown":
        {"status", "dph_total"} as the confirm showed them; the instance is read again and nothing starts when its
        status or price moved (SendManager.create also refuses a price more than 0.5% above it)."""
        return press(request, body, "start")

    register_local_only("POST", "/api/v1" + BASE + "/rent")

    @api.post(BASE + "/rent", dependencies=[Depends(local_only)])
    def api_send_rent(request: Request, body=Depends(json_body)) -> Response:
        """Rent an offer of the last vast.ai search and send the previewed run there (this PC only): as POST /sends
        with "target": {"kind": "rent", "offer_id", "bid"?}, "price": the price per hour the confirm showed (the
        server's copy of the offer must have it), "template"?: "builtin" | a template key (default: the search's).
        The rent is Market.rent inside SendManager.create: its rent intent is written (fsynced) before the request and
        settled by the sends loop; 202 {"state": "pending"} when vast.ai gave no clear answer (the send waits)."""
        return press(request, body, "rent")

    # ---- what can change on a send

    def act(sid: str, name: str, *args, **kwargs) -> dict:
        mgr = manager()
        get_send(mgr, sid)
        try:
            getattr(mgr, name)(sid, *args, **kwargs)
        except Exception as e:  # noqa: BLE001
            raise fail(e, "That did not work.") from None
        look_again()
        return get_send(mgr, sid)

    @api.post(BASE + "/{sid}/cancel")
    def api_cancel(request: Request, sid: str, body=Depends(json_body)) -> Response:
        """{"confirm": true, "instance_action": "keep" | "stop"}: end a send that has not queued its run (its files
        stay; SendManager.cancel; any device). After the run is queued only the Fleet's Stop does it (409)."""
        b = as_dict(body)
        if b.get("confirm") is not True:
            raise ApiError(400, "bad_request", 'Send {"confirm": true} to cancel the send.')
        action = b.get("instance_action", "keep")
        if action not in ("keep", "stop"):
            raise ApiError(400, "bad_request", 'instance_action: "keep" or "stop".')
        s = act(sid_of(sid), "cancel", instance_action=action)
        return reply({"send": send_view(s, origins.snapshot(), is_local_viewer(request))})

    @api.post(BASE + "/{sid}/retry")
    def api_retry(request: Request, sid: str) -> Response:
        """Try a failed send again from the step that failed (SendManager.retry: renting and starting are never
        tried again)."""
        s = act(sid_of(sid), "retry")
        return reply({"send": send_view(s, origins.snapshot(), is_local_viewer(request))})

    @api.post(BASE + "/{sid}/keep")
    def api_keep(request: Request, sid: str) -> Response:
        """Keep running: the after-run action becomes leave running and the watchdog there is switched off."""
        s = act(sid_of(sid), "keep")
        return reply({"send": send_view(s, origins.snapshot(), is_local_viewer(request))})

    @api.post(BASE + "/{sid}/after")
    def api_after(request: Request, sid: str, body=Depends(json_body)) -> Response:
        """{"after": "stop" | "leave"}: change what happens after the run (any device). Destroy is
        /sends/{sid}/after/destroy (this PC only, a send made on this PC)."""
        b = as_dict(body)
        after = b.get("after")
        if after == "destroy":
            raise ApiError(400, "bad_request", "Destroy after the run is POST /sends/{id}/after/destroy.")
        if after not in ("stop", "leave"):
            raise ApiError(400, "bad_request", 'after: "stop" or "leave".')
        s = act(sid_of(sid), "set_after", after)
        return reply({"send": send_view(s, origins.snapshot(), is_local_viewer(request))})

    register_local_only("POST", "/api/v1" + BASE + "/{sid}/after/destroy")

    @api.post(BASE + "/{sid}/after/destroy", dependencies=[Depends(local_only)])
    def api_after_destroy(request: Request, sid: str, body=Depends(json_body)) -> Response:
        """{"confirm": true}: destroy the instance after the run instead (this PC only), only for a send made from a
        browser on this PC (its recorded origin) on an instance this app rented; SendManager's own checks before a
        destroy stay (every file downloaded, else it stops instead)."""
        b = as_dict(body)
        if b.get("confirm") is not True:
            raise ApiError(400, "bad_request", 'Send {"confirm": true} to destroy the instance after the run.')
        n = sid_of(sid)
        if not origins.local(n):
            raise ApiError(403, "origin", DESTROY_WHY_ORIGIN)
        s = act(n, "set_after", "destroy")
        return reply({"send": send_view(s, origins.snapshot(), is_local_viewer(request))})

    @api.post(BASE + "/{sid}/dismiss")
    def api_dismiss(sid: str) -> Response:
        """Take an ended send off the list."""
        n = sid_of(sid)
        mgr = manager()
        get_send(mgr, n)
        try:
            mgr.dismiss(n)
        except Exception as e:  # noqa: BLE001
            raise fail(e, "That did not work.") from None
        return reply({"ok": True, "id": n})

    # ---- the Hugging Face bucket (sign-in and bucket creation this PC only, as on the classic page)

    @api.get(BASE + "/hf/state")
    def api_hf_state(request: Request, buckets: int = 0) -> Response:
        """{"signed_in": bool, "default": the saved default bucket, "buckets": [{"id", "private"}] (with ?buckets=1,
        when signed in), "error"?}. Never the token."""
        s = services()
        signed = None
        if s.hf_signed_in is not None:
            try:
                signed = bool(s.hf_signed_in())
            except Exception:  # noqa: BLE001
                signed = None
        out = {"signed_in": signed, "default": V.safe_text(prefs_of().get("bucket") or "", 200) or None,
               "buckets": [], "local": is_local_viewer(request), "error": None}
        if buckets and signed:
            try:
                rows = files_mod().buckets()
                out["buckets"] = [{"id": V.safe_text(r.get("id"), 200), "private": r.get("private")
                                   if isinstance(r.get("private"), bool) else None}
                                  for r in rows or [] if isinstance(r, dict) and r.get("id")]
            except ApiError:
                raise
            except Exception as e:  # noqa: BLE001
                out["error"] = files_error(e, "Your buckets could not be listed.")
        return reply(out)

    @api.post(BASE + "/hf/bucket")
    def api_hf_bucket(body=Depends(json_body)) -> Response:
        """{"bucket": "owner/name", "save_default"?: bool}: whether the bucket exists on Hugging Face and is private
        (the confirm the send's bucket route needs; the send reads it again). save_default remembers it (market.json,
        shared with the classic dialog) once it exists."""
        b = as_dict(body)
        bucket = b.get("bucket")
        if not isinstance(bucket, str) or not BUCKET_RE.match(bucket.strip()):
            raise ApiError(400, "bad_request", "bucket: the Hugging Face bucket as owner/name.")
        bucket = bucket.strip()
        mod = files_mod()
        try:
            st = mod.bucket_state(bucket)
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "bucket", files_error(e, "That bucket name is not valid.")) from None
        st = st if isinstance(st, dict) else {}
        exists = bool(st.get("exists")) and not st.get("error")
        saved = False
        if exists and b.get("save_default") is True:
            try:
                market().set_prefs(bucket=bucket)
                saved = True
            except Exception:  # noqa: BLE001  (not remembered; this send still uses it)
                saved = False
        private = st.get("private") if isinstance(st.get("private"), bool) else None
        return reply({"bucket": bucket, "exists": exists, "private": private, "saved_default": saved,
                      "error": "Hugging Face could not tell if it exists." if st.get("error") else None,
                      "warning": "It is a public bucket: anyone with the link can download your model files."
                      if private is False else None})

    register_local_only("POST", "/api/v1" + BASE + "/hf/login")

    @api.post(BASE + "/hf/login", dependencies=[Depends(local_only)])
    def api_hf_login(body=Depends(json_body)) -> Response:
        """{"token"}: sign in to Hugging Face on this PC (this PC only; rulz_files.hf_login, saved by huggingface_hub).
        The token is used once and never answered, kept or logged: {"signed_in": true, "user"}."""
        b = as_dict(body)
        token = b.pop("token", None)
        if not isinstance(token, str) or not token.strip() or len(token) > 400:
            raise ApiError(400, "bad_request", "token: a Hugging Face access token.")
        mod = files_mod()
        try:
            who = mod.hf_login(token)
        except Exception:  # noqa: BLE001  (its text could quote the request: a fixed sentence instead)
            raise ApiError(409, "hf", "Hugging Face did not accept that token.") from None
        finally:
            token = ""
        user = who.get("user") if isinstance(who, dict) else None
        return reply({"signed_in": True, "user": V.safe_text(user, 100) or None})

    register_local_only("POST", "/api/v1" + BASE + "/hf/buckets")

    @api.post(BASE + "/hf/buckets", dependencies=[Depends(local_only)])
    def api_hf_create(body=Depends(json_body)) -> Response:
        """{"bucket": "owner/name", "confirm": true}: create a private bucket on Hugging Face (this PC only)."""
        b = as_dict(body)
        if b.get("confirm") is not True:
            raise ApiError(400, "bad_request", 'Send {"confirm": true} to create the bucket.')
        bucket = b.get("bucket")
        if not isinstance(bucket, str) or not BUCKET_RE.match(bucket.strip()):
            raise ApiError(400, "bad_request", "bucket: the Hugging Face bucket as owner/name.")
        bucket = bucket.strip()
        try:
            files_mod().create_bucket(bucket, True)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "hf", files_error(e, "The bucket could not be created.")) from None
        return reply({"bucket": bucket, "created": True, "private": True,
                      "message": f"Created the private bucket {bucket}."})
