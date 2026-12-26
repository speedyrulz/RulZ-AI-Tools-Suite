"""Phase 6, slice S3 (docs/new-ui-contract-p6-fleet.md): the Fleet queue and its automation in the new UI, over the
Fleet object the classic Fleet tab uses (scripts/vast/rulz_fleet.py; Hooks.fleet). Nothing here re-implements the
Fleet: every route reads a Fleet snapshot (files only) or calls one Fleet method (queue_edit, plan, check_entries,
enqueue, set_instance, set_download, add_watch, remove_watch, events, pull_now, forget_run, delete_run). The API never
holds the Fleet's ticker (webui.fleet_loop, started on startup, advances the queue, downloads and watches whichever
page is open); it never rents, stops or destroys an instance and never spends money.

Rules kept here (docs/new-ui-contract-p6-fleet.md has the list):
- Adding a run is plan, then add. plan writes nothing: Fleet.plan makes the entries and rulz_fleet.uploads_of the
  inventory of this PC's files that would go up. add queues exactly the planned entries (never planned again), only
  after the inventory was confirmed (confirm_uploads true plus the inventory's hash) when there is one, and after
  rulz_fleet.check_entries, as the classic Add does.
- Past runs are named by their Fleet record key, always read with Fleet.load_run first (Fleet.find_run also takes a job
  name, which could pick another run). "Remove with downloaded files" is Fleet.delete_run unchanged, after a plan that
  the server reads again at the confirm (a hash of the runs, their folders and why one is skipped).
- A route that adds or removes (queue add / move / remove / clear, watches, forget, remove with files, a download, a
  report) carries a start_key: a repeat within 24 hours gets the first answer, a repeat while it is on its way 409
  in_progress, the same key for something else 409 start_key_reused.
- Text from an instance or from vast.ai (an event's error, a refusal that carries an instance's message) is redacted
  before it leaves (web addresses, tokens and keys, addresses, absolute paths); a Fleet refusal about this PC's own
  files keeps its paths.
- Nothing from an instance is trusted: record keys, entry ids and watch ids are checked against a pattern, a report is
  served only from the run's own folder (inside the downloads root) as a download with nosniff, never as a page.
- Not mounted on a vast.ai instance (Hooks.instance): there is no fleet there, and the requests fall to the API's 404.
No route here is local-only: the classic Fleet tab has none either (docs: "Local-only today"). One checks the browser in
its body (not registered in security.LOCAL_ONLY_ROUTES): POST /fleet/instances/{iid}/webui, whose answer holds the
Instance Portal's token inside the address.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import FileResponse, Response

from rulztrainer import hfzip, storage

from .answers import JSONResponse
from . import state
from .fleet import ROOT
from .remoterun import pull_outcome
from .security import ApiError, is_local_viewer
from .testroutes import _AMZ, _AUTH, _HEX, _SECRET, ANSWERS_KEPT_FOR, START_KEY_RE, StartKeys, fingerprint, redact

KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,200}$")  # a Fleet record key (rulz_fleet.run_key)
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")  # a queue entry id or a watch id
URL_RE = re.compile(r"(?i)\b(?:https?|wss?|ssh)://\S+")
QUANTS = ["auto", "none", "int8", "int8_convrot", "nvfp4"]  # webui.QUANTS (the sampling model's)
PLAN_KEPT = 16  # planned adds kept at most
PLAN_KEEP_FOR = 1800.0  # seconds a plan may wait for its confirm
JOBS_KEPT = 50
SETS_MAX = 50
TEXT_MAX = 500
PUSH_MAX = 8
KEYS_MAX = 50
EVENTS_MAX = 200
RUNS_MAX = 500
REPORT_TYPES = {"image": ("png", "image/png"), "pdf": ("pdf", "application/pdf")}
FILE_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"}
EVENT_NUMBERS = ("seq", "time", "instance", "step", "total", "best", "avg_loss", "value", "actual")
EVENT_TEXTS = ("kind", "job", "run", "group", "metric", "op", "note", "error", "status", "text", "was", "version")


def rf():
    """scripts/vast/rulz_fleet.py (on sys.path as app/fleet.py puts it there), imported at the first use."""
    vast = str(ROOT / "scripts" / "vast")
    if vast not in sys.path:
        sys.path.insert(0, vast)
    import rulz_fleet

    return rulz_fleet


def scrub(text, limit: int = TEXT_MAX) -> str:
    """A Fleet refusal as an answer may carry it: web addresses, tokens and keys out, this PC's own paths kept."""
    if text is None:
        return ""
    out = []
    for line in str(text).splitlines() or [""]:
        line = hfzip.scrub(line)
        line = URL_RE.sub("<address>", line)
        line = _AMZ.sub(r"\1<signature>", line)
        line = _AUTH.sub(r"\1<token>", line)
        line = _SECRET.sub(r"\1<token>", line)
        out.append(_HEX.sub("<token>", line))
    return "\n".join(out)[:limit]


def bad(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def as_dict(body) -> dict:
    if not isinstance(body, dict):
        raise bad("The body must be a JSON object.")
    return body


def only(body: dict, allowed: set) -> None:
    extra = sorted(set(body) - allowed)
    if extra:
        raise bad(f"The body does not take: {', '.join(extra)}.")


def whole(value, what: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise bad(f"{what} is a whole number from {low} to {high}.")
    return value


def text_of(value, what: str, limit: int = TEXT_MAX, empty: bool = True) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise bad(f"{what} is text.")
    if len(value) > limit:
        raise bad(f"{what} is longer than {limit} characters.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as e:
        raise bad(f"{what} is not valid text ({e.reason}).") from e
    return value


def start_key_of(body: dict) -> str:
    key = body.get("start_key")
    if not isinstance(key, str) or not START_KEY_RE.match(key):
        raise bad("start_key: 8 to 80 letters, digits, - or _ (one per press).")
    return key


def finite(value, what: str) -> float:
    if number_or_none(value) is None:
        raise bad(f"{what} is a number.")
    return float(value)


def number_or_none(value):
    try:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        ok = False
    return value if ok else None


# ---------------------------------------------------------------- planned adds and background jobs


class Plans:
    """The entries a plan made, kept for the confirm: add queues exactly these. Bounded in number and age."""

    def __init__(self, cap: int = PLAN_KEPT, keep_for: float = PLAN_KEEP_FOR, clock=time.time):
        self._lock = threading.Lock()
        self._plans: OrderedDict[str, dict] = OrderedDict()
        self.cap, self.keep_for, self.clock = cap, keep_for, clock

    def _expire(self) -> None:
        now = self.clock()
        for pid in [p for p, v in self._plans.items() if now - v["at"] > self.keep_for]:
            del self._plans[pid]

    def put(self, entries: list[dict], uploads: list[dict]) -> tuple[str, str]:
        pid = uuid.uuid4().hex[:16]
        digest = hashlib.sha256(json.dumps([[e.get("id"), e.get("job")] for e in entries]
                                           + [[u["path"], u["size"], u["kind"]] for u in uploads],
                                           sort_keys=True).encode("utf-8", "replace")).hexdigest()
        with self._lock:
            self._expire()
            self._plans[pid] = {"entries": entries, "uploads": uploads, "hash": digest, "at": self.clock()}
            while len(self._plans) > self.cap:
                self._plans.popitem(last=False)
        return pid, digest

    def get(self, pid) -> dict | None:
        with self._lock:
            self._expire()
            return self._plans.get(pid) if isinstance(pid, str) else None

    def drop(self, pid) -> None:
        with self._lock:
            self._plans.pop(pid, None)


class Jobs:
    """What a download or a report is doing (they take minutes: the request answers with a job id at once)."""

    def __init__(self, cap: int = JOBS_KEPT):
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self.cap = cap

    def new(self, kind: str, run: str) -> str:
        jid = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[jid] = {"id": jid, "kind": kind, "run": run, "state": "going", "message": "", "result": None,
                               "started": time.time(), "ended": None}
            while len(self._jobs) > self.cap:
                old = next((j for j, v in self._jobs.items() if v["state"] != "going"), None)
                if old is None:
                    break
                del self._jobs[old]
        return jid

    def finish(self, jid: str, state_: str, message: str = "", result=None) -> None:
        with self._lock:
            job = self._jobs.get(jid)
            if job is not None:
                job.update(state=state_, message=message, result=result, ended=time.time())

    def get(self, jid) -> dict | None:
        with self._lock:
            job = self._jobs.get(jid) if isinstance(jid, str) else None
            return dict(job) if job is not None else None

    def listing(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in reversed(self._jobs.values())]


def _spawn(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="rulz-fleet-job").start()


def make_report(folder) -> dict:
    """rulztrainer.runreport.generate(folder): {"image": Path, "pdf": Path} (tests replace this)."""
    from rulztrainer import runreport

    return runreport.generate(folder)


# ---------------------------------------------------------------- what a report needs (the classic Fleet tab's rule)

_REPORT_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}


def _maps_expected(folder, rec: dict | None) -> bool:
    cfg = (rec or {}).get("config")
    if isinstance(cfg, dict) and cfg.get("training_maps"):
        return True
    for name in ("config.yaml", "status.json"):
        try:
            text = (Path(folder) / name).read_text(encoding="utf-8")
            if name == "status.json":
                data = json.loads(text)
            else:
                import yaml

                data = yaml.safe_load(text)
        except Exception:  # noqa: BLE001 - no file, no PyYAML, an unreadable file: it says nothing
            continue
        if isinstance(data, dict) and data.get("training_maps"):
            return True
    return False


def report_missing(folder, rec: dict | None = None) -> list[str]:
    """Download kinds a run's report needs that its folder does not hold (webui.fleet_report_missing)."""
    path = Path(folder) if folder else None
    if path is None or not path.is_dir():
        return ["logs", "probes"] + (["maps"] if _maps_expected(None, rec) else [])
    out = []
    if not (path / "config.yaml").is_file() or not (path / "status.json").is_file():
        out.append("logs")
    try:
        has_probes = any(p.suffix.lower() in _REPORT_IMAGES for p in (path / "probes").iterdir())
    except OSError:
        has_probes = False
    if not has_probes:
        out.append("probes")
    if _maps_expected(path, rec) and not (path / "training_maps" / "maps.jsonl").is_file():
        out.append("maps")
    return out


def report_kinds(folder, rec: dict | None = None) -> list[str]:
    """Logs always (a run still going has newer ones), plus what is missing (webui.fleet_report_kinds)."""
    return ["logs"] + [k for k in report_missing(folder, rec) if k != "logs"]


# ---------------------------------------------------------------- routes


def register(api, ui, *, json_body=None, no_store: dict | None = None) -> None:
    """api: the /api/v1 router. ui: api.NewUI (its .hooks and .draft()) or a Hooks alone (then no draft source). Not
    mounted on a vast.ai instance."""
    hooks = getattr(ui, "hooks", ui)
    if state.instance_view(hooks) is not None:
        return
    if json_body is None or no_store is None:
        from .api import NO_STORE, json_body as default_body

        json_body = json_body or default_body
        no_store = NO_STORE if no_store is None else no_store
    keys = StartKeys(keep_for=ANSWERS_KEPT_FOR)
    plans = Plans()
    jobs = Jobs()
    reports_going: set[str] = set()
    guard = threading.Lock()
    render_busy: set[str] = set()

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def fleet_():
        found = hooks.fleet() if hooks.fleet is not None else None
        if found is None:
            raise ApiError(503, "unavailable", "The vast.ai fleet is not available here.")
        return found

    def call(fn, *args, **kwargs):
        """A Fleet call: its refusal is 409 refused (this PC's own words), a lost instance 502 unreachable (redacted)."""
        mod = rf()
        try:
            return fn(*args, **kwargs)
        except mod.Refused as e:
            raise ApiError(409, "refused", scrub(e) or "That did not work.") from None
        except (mod.remote.Unreachable, SystemExit) as e:
            text = str(e)
            raise ApiError(502, "unreachable", (redact(text) if text and not text.isdigit() else "")
                           or "The instance did not answer.") from None
        except OSError as e:
            raise ApiError(409, "failed", redact(str(e)) or "That did not work.") from None

    def once(body: dict, route: str, args: dict, work) -> Response:
        """Idempotent by body["start_key"]: work() returns the answer (a clean refusal raises and is not kept)."""
        key = start_key_of(body)
        got = keys.begin(key, fingerprint({"route": route, **args}))
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for something else; make a new "
                                                    "one for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer = None
        try:
            answer = work()
            return reply(answer)
        finally:
            keys.finish(key, answer)

    def key_of(value: str) -> str:
        if not KEY_RE.match(value):
            raise ApiError(404, "run", "No such run on record.")
        return value

    def record(f, value: str) -> dict:
        """A run's record by its key only (Fleet.find_run would also take a job name)."""
        rec = f.load_run(key_of(value))
        if rec is None or str(rec.get("key")) != value:
            raise ApiError(404, "run", "No such run on record.")
        return rec

    def entry_id(value: str) -> str:
        if not ID_RE.match(value):
            raise ApiError(404, "entry", "No such waiting run.")
        return value

    def instance_id(value) -> int:
        try:
            iid = int(value)
        except (TypeError, ValueError):
            raise ApiError(404, "instance", "No such instance.") from None
        if iid <= 0 or str(iid) != str(value):
            raise ApiError(404, "instance", "No such instance.")
        return iid

    # ---------------------------------------------------------------- the queue

    def entry_line(e: dict) -> dict:
        cfg = e.get("config") or {}
        line = {"id": e.get("id"), "job": e.get("job"), "instance": e.get("instance"), "group": e.get("group"),
                "race_rows": e.get("race_rows") or None, "steps": cfg.get("steps"), "preset": cfg.get("preset"),
                "set": e.get("set") or None, "push": e.get("push") or None, "label": e.get("label") or None,
                "refused_by": e.get("refused_by") or None, "sent_to": e.get("sent_to"),
                "uncertain_on": e.get("uncertain"), "send": e.get("send"),
                "uploads": len(e.get("files") or []) or None}
        return {k: v for k, v in line.items() if v is not None}

    def queue_answer(f) -> dict:
        view = f.overview()  # (the files the ticker wrote: nothing is asked of an instance)
        q = view["queue"]
        waiting = [{**e, "position": i + 1} for i, e in enumerate(q["waiting"])]  # (Fleet.queue_view's lines)
        instances = [{"id": i["id"], "label": i.get("label"), "gpu": i.get("gpu"), "dph": i.get("dph"),
                      "state": i["state"], "accept": bool(i.get("accept", True)), "own_queue": i.get("queue")}
                     for i in view["instances"]]
        by: dict[str, list] = {"any": [e["id"] for e in waiting if not e.get("instance")]}
        for i in instances:
            by[str(i["id"])] = [e["id"] for e in waiting if e.get("instance") == i["id"]]
        recent = [{k: (redact(v, 300) if k == "error" else v) for k, v in r.items()} for r in q.get("recent") or []]
        return {"paused": bool(q["paused"]), "waiting": waiting,
                "starting": list(q.get("starting") or []), "recent": recent,
                "instances": instances, "by_instance": by, "looking": bool(view.get("looking")),
                "looked": view.get("looked")}

    @api.get("/fleet/queue")
    def api_queue() -> Response:
        """{"paused", "waiting": [{"id", "job", "instance" (pinned), "group", "race_rows", "steps", "set", "push",
        "uploads", "refused_by", "position"}], "starting", "recent", "instances": [{"id", "label", "gpu", "state",
        "accept", "own_queue"}], "by_instance": {"any": [ids], "<instance>": [ids]}, "looking", "looked"}."""
        return reply(queue_answer(fleet_()))

    @api.post("/fleet/queue/pause")
    def api_queue_pause() -> Response:
        f = fleet_()
        call(f.queue_edit, "pause")
        return reply(queue_answer(f))

    @api.post("/fleet/queue/resume")
    def api_queue_resume() -> Response:
        f = fleet_()
        call(f.queue_edit, "resume")
        return reply(queue_answer(f))

    @api.post("/fleet/queue/clear")
    def api_queue_clear(body=Depends(json_body)) -> Response:
        """{"confirm": true, "expect": <how many waiting runs the person saw>, "start_key"}: Fleet.queue_edit("clear").
        409 `changed` when the queue holds another number now (nothing cleared). Runs already sent keep going."""
        b = as_dict(body)
        only(b, {"confirm", "expect", "start_key"})
        if b.get("confirm") is not True:
            raise bad('Send {"confirm": true} to clear the queue.')
        expect = whole(b.get("expect"), "expect (the number of waiting runs you saw)", 0, 100000)
        f = fleet_()

        def work():
            now = len(f.read()["queue"]["waiting"])
            if now != expect:
                raise ApiError(409, "changed", f"The queue holds {now} waiting run{'s' if now != 1 else ''} now, not "
                                               f"{expect}. Look at it again.")
            call(f.queue_edit, "clear")
            return {"cleared": now, **queue_answer(f)}

        return once(b, "queue.clear", {"expect": expect}, work)

    @api.post("/fleet/queue/entries/{eid}/move")
    def api_queue_move(eid: str, body=Depends(json_body)) -> Response:
        """{"delta": -1 (earlier) | 1 (later) | any whole number but 0, "start_key"}: Fleet.queue_edit("move")."""
        eid = entry_id(eid)
        b = as_dict(body)
        only(b, {"delta", "start_key"})
        delta = whole(b.get("delta"), "delta", -1000, 1000)
        if delta == 0:
            raise bad("delta is not 0.")
        f = fleet_()
        return once(b, "queue.move", {"id": eid, "delta": delta},
                    lambda: (call(f.queue_edit, "move", eid, delta), queue_answer(f))[1])

    @api.post("/fleet/queue/entries/{eid}/remove")
    def api_queue_remove(eid: str, body=Depends(json_body)) -> Response:
        """{"start_key"}: Fleet.queue_edit("remove"); 409 `refused` when the run left the queue meanwhile."""
        eid = entry_id(eid)
        b = as_dict(body)
        only(b, {"start_key"})
        f = fleet_()
        return once(b, "queue.remove", {"id": eid},
                    lambda: (call(f.queue_edit, "remove", eid), {"removed": eid, **queue_answer(f)})[1])

    # ---- adding a run: plan, then add

    def draft_config(b: dict) -> tuple[dict, str]:
        i, rev = b.get("id"), b.get("rev")
        if not isinstance(i, str):
            raise bad("id is the id of the draft the run was set up on (text).")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise bad("rev is the rev of the draft the run was set up on (a whole number, 0 or more).")
        make = getattr(ui, "draft", None)
        if make is None:
            raise ApiError(503, "draft", "The settings draft is not available here.")
        try:
            status, out = make().config_checked(i, rev)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001 - what the classic page refuses on Add: "A setting is invalid"
            text = str(e) if isinstance(e, (TypeError, ValueError)) else type(e).__name__
            raise ApiError(400, "invalid", f"A setting is invalid: {scrub(text)}") from e
        if status != 200:
            raise ApiError(409, "changed", "The draft changed since you looked: look at it again.")
        return out.to_dict(), str(getattr(out, "job_name", "") or "")

    def path_guard(kind: str, path: str) -> None:
        """Hooks.config_path_guard (the demo keeps files in its folder); none in production: as the classic page."""
        if hooks.config_path_guard is None:
            return
        try:
            where = Path(path).resolve()
        except (OSError, ValueError) as e:
            raise bad(f"{path} is not a path a file can have.") from e
        refusal = hooks.config_path_guard(kind, where)
        if refusal:
            raise bad(refusal)

    def sets_of(value) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = value.split()
        elif isinstance(value, list):
            items = [text_of(v, "A change", 500, empty=False).strip() for v in value]
        else:
            raise bad('"set" is a list of KEY=VALUE texts (or one text of them parted by spaces).')
        if len(items) > SETS_MAX:
            raise bad(f"At most {SETS_MAX} changes.")
        for item in items:
            text_of(item, "A change", 500, empty=False)
            if "=" not in item:
                raise bad(f"{item!r} is not KEY=VALUE.")
        return items

    def upload_rows(uploads: list[dict]) -> dict:
        total = sum(u["size"] for u in uploads)
        n = len(uploads)
        return {"uploads": [{"path": u["path"], "size": u["size"], "kind": u["kind"]} for u in uploads],
                "upload_bytes": total, "upload_text": f"{n} item{'s' if n != 1 else ''}, {storage.human_size(total)} in all"}

    @api.post("/fleet/queue/plan")
    def api_queue_plan(body=Depends(json_body)) -> Response:
        """{"source": "draft" ({"id", "rev"}) | "run" ({"run": <record key>}) | "file" ({"path"}), "job"?, "set"?
        (KEY=VALUE changes), "instance"? (pin to one), "push"? (dataset folders of this PC to send first), "split"?
        (a race's parts), "parts"? (0: one per instance)} -> {"plan", "entries", "uploads": [{"path", "size",
        "kind"}], "upload_bytes", "upload_text", "needs_confirm", "uploads_hash"}. Nothing is queued or written. The
        draft's and a file's settings may upload files of this PC (listed, to confirm); a past run's settings were
        written by an instance, so a path of this PC in them is refused (type it under "set")."""
        b = as_dict(body)
        only(b, {"source", "id", "rev", "run", "path", "job", "set", "instance", "push", "split", "parts"})
        source = b.get("source")
        f = fleet_()
        if source == "draft":
            config, name = draft_config(b)
        elif source == "run":
            rec = record(f, text_of(b.get("run"), "run (a record key)", 200, empty=False))
            if not isinstance(rec.get("config"), dict) or not rec["config"]:
                raise ApiError(409, "refused", "Pick a past run whose settings are on record.")
            config, name = copy.deepcopy(rec["config"]), ""
        elif source == "file":
            path = text_of(b.get("path"), "path (a config file)", 1000, empty=False).strip()
            path_guard("load", path)
            try:
                config = rf().load_config(path)
            except rf().Refused as e:
                raise ApiError(400, "config", scrub(e)) from None
            except (OSError, ValueError) as e:
                raise ApiError(400, "config", f"Could not read {Path(path).name}: {scrub(e, 200)}") from None
            except Exception as e:  # noqa: BLE001 - a YAML error
                raise ApiError(400, "config", f"Could not read {Path(path).name}: {type(e).__name__}") from None
            name = str(config.get("job_name") or "") if isinstance(config, dict) else ""
        else:
            raise bad('"source" is "draft", "run" or "file".')
        job = (text_of(b["job"], "job", 120).strip() if "job" in b else "") or name.strip()
        sets = sets_of(b.get("set"))
        pinned = None
        if b.get("instance") not in (None, 0):
            pinned = instance_id(b["instance"])
            call(f.instance, pinned)
        push_in = b.get("push", [])
        if not isinstance(push_in, list) or len(push_in) > PUSH_MAX:
            raise bad(f"push is a list of at most {PUSH_MAX} folders of this PC.")
        push = [text_of(p, "A push folder", 1000, empty=False).strip() for p in push_in]
        for p in push:
            path_guard("dataset", p)
        split = 0
        if b.get("split") not in (None, False):
            if b["split"] is not True:
                raise bad("split is true or false.")
            split = whole(b.get("parts", 0), "parts", 0, 32)
            if not split:  # (the classic Add: one part per instance in the fleet)
                split = len([i for i in f.read()["instances"].values() if i.get("enabled", True) and not i.get("gone")])
        elif "parts" in b:
            raise bad("parts goes with split.")
        local = "refuse" if source == "run" else "upload"
        entries = call(f.plan, job, config, sets=sets, instance=pinned, push=push, split=split, local=local,
                       take_known=True)
        uploads = call(rf().uploads_of, entries, push)
        pid, digest = plans.put(entries, uploads)
        return reply({"plan": pid, "entries": [entry_line(e) for e in entries], **upload_rows(uploads),
                      "needs_confirm": bool(uploads), "uploads_hash": digest})

    @api.post("/fleet/queue/add")
    def api_queue_add(body=Depends(json_body)) -> Response:
        """{"plan", "uploads_hash"?, "confirm_uploads"?: true, "start_key"}: queues the planned entries after
        rulz_fleet.check_entries (the instance's own dry run). With files of this PC to upload, confirm_uploads true and
        the plan's uploads_hash are needed (409 `confirm_uploads`). 409 `plan_gone` for a plan that expired or was used
        (plan again). {"queued": [ids], "entries", "notes", queue...}."""
        b = as_dict(body)
        only(b, {"plan", "uploads_hash", "confirm_uploads", "start_key"})
        pid = text_of(b.get("plan"), "plan", 64, empty=False)
        f = fleet_()

        def work():
            planned = plans.get(pid)
            if planned is None:
                raise ApiError(409, "plan_gone", "That plan is no longer here (it was used or it waited too long). "
                                                 "Plan the run again.")
            uploads, entries = planned["uploads"], planned["entries"]
            if uploads and (b.get("confirm_uploads") is not True or b.get("uploads_hash") != planned["hash"]):
                raise ApiError(409, "confirm_uploads", "Confirm the files of this PC that go up to the instance "
                                                       "(send confirm_uploads true with the plan's uploads_hash).")
            mod = rf()
            checks = call(mod.check_entries, f, entries)
            call(f.enqueue, entries=entries)
            plans.drop(pid)
            notes = [redact(c.get("note"), 300) for c in checks if c.get("note")]
            if uploads:
                notes.append(f"uploads {len(uploads)} item{'s' if len(uploads) != 1 else ''} from this PC "
                             f"({storage.human_size(sum(u['size'] for u in uploads))}) before it starts")
            return {"queued": [e["id"] for e in entries], "entries": [entry_line(e) for e in entries],
                    "notes": notes, **queue_answer(f)}

        return once(b, "queue.add", {"plan": pid, "hash": b.get("uploads_hash"), "ok": b.get("confirm_uploads")}, work)

    # ---------------------------------------------------------------- instances: accept queued runs, render helper

    @api.post("/fleet/instances/{iid}/accept")
    def api_instance_accept(iid: str, body=Depends(json_body)) -> Response:
        """{"accept": true | false}: whether the fleet queue may send runs to this instance (Fleet.set_instance)."""
        n = instance_id(iid)
        b = as_dict(body)
        only(b, {"accept"})
        if not isinstance(b.get("accept"), bool):
            raise bad("accept is true or false.")
        f = fleet_()
        inst = call(f.set_instance, n, accept=b["accept"])
        return reply({"id": n, "accept": bool(inst.get("accept", True))})

    @api.post("/fleet/instances/{iid}/webui")
    def api_instance_webui(request: Request, iid: str) -> Response:
        """Open the instance's own WebUI (the classic Fleet card's "Open WebUI"): {"instance", "url", "signed_in",
        "https", "webui_running"}. The address is asked of the instance at each press (Fleet.webui_link) and carries the
        Instance Portal's token so the new tab is signed in, exactly as the classic button's link does; it is answered
        to this press only (no-store), never kept, listed or logged here. Only from a browser on this PC (the token is
        a key to the instance), checked in the route; a text from the instance is redacted (its address and tokens)."""
        if not is_local_viewer(request):
            raise ApiError(403, "local_only", "Only from a browser on this PC.")
        n = instance_id(iid)
        link = call(fleet_().webui_link, n)
        url = link.get("url") if isinstance(link, dict) else None
        if not isinstance(url, str) or not re.match(r"^https?://[^\s]+$", url):
            raise ApiError(409, "refused", f"Instance {n} did not say where its WebUI is.")
        return reply({"instance": n, "url": url, "signed_in": bool(link.get("signed_in")),
                      "https": bool(link.get("https")),
                      "webui_running": link.get("webui_running") if isinstance(link.get("webui_running"), bool)
                      else None})

    def helpers_():
        make = getattr(hooks, "render_helpers", None)
        found = make() if make is not None else None
        if found is None:
            raise ApiError(503, "unavailable", "Rendering on this PC is not available here.")
        return found

    def render_view(h, iid) -> dict:
        v = h.view(iid)
        return {"running": bool(v.get("running")), "word": str(v.get("word") or ""), "icon": str(v.get("icon") or ""),
                "level": str(v.get("level") or ""), "text": scrub(v.get("text"), 300),
                "gpu_name": str(v.get("gpu_name") or ""), "gpus": v.get("gpus") or []}

    @api.get("/fleet/render")
    def api_render() -> Response:
        """{"gpus": [{"index", "name", "total_gb", "free_gb"}] (the last listing: nothing is run here), "quants",
        "instances": {"<id>": {"running", "word", "icon", "level", "text", "gpu_name", "gpus"}}}."""
        h, f = helpers_(), fleet_()
        ids = [i for i, v in f.read()["instances"].items() if not v.get("gone")]
        return reply({"gpus": h.cached_gpus(), "quants": QUANTS, "instances": {i: render_view(h, i) for i in ids}})

    @api.post("/fleet/render/gpus")
    def api_render_gpus() -> Response:
        """The GPU picker's list, asked of this PC again (the helper's own --list-gpus in a child process; no model
        is loaded): {"gpus", "error"}."""
        gpus, err = helpers_().list_gpus(True)
        return reply({"gpus": gpus, "error": scrub(err, 300)})

    @api.post("/fleet/instances/{iid}/render")
    def api_instance_render(iid: str, body=Depends(json_body)) -> Response:
        """{"on": false} or {"on": true, "confirm": true, "gpus": [index...], "model"?, "quant"?}: the Render on this
        PC switch. On renders this instance's samples and likeness probes on the picked GPUs of this PC until it is
        turned off or the WebUI ends (confirm: the person knows it uses the GPU). 409 `no_gpu` / `refused`."""
        n = instance_id(iid)
        b = as_dict(body)
        only(b, {"on", "confirm", "gpus", "model", "quant"})
        if not isinstance(b.get("on"), bool):
            raise bad("on is true or false.")
        h, f = helpers_(), fleet_()
        call(f.instance, n)
        sid = str(n)
        with guard:
            if sid in render_busy:
                raise ApiError(409, "busy", "The helper of this instance is being switched.")
            render_busy.add(sid)
        try:
            if not b["on"]:
                h.stop(n)
                return reply({"id": n, **render_view(h, n)})
            if b.get("confirm") is not True:
                raise bad('Send {"confirm": true}: rendering uses the GPUs you pick on this PC until you turn it off.')
            wanted = b.get("gpus")
            if not isinstance(wanted, list) or not wanted or len(wanted) > 16 \
                    or any(isinstance(g, bool) or not isinstance(g, int) for g in wanted):
                raise bad("gpus is a list of GPU numbers from the GPU list.")
            model = text_of(b.get("model", ""), "model", 1000).strip()
            # (it becomes an argv item of the helper, never a shell line; but start() looks the path up, so: no
            # control characters, no leading "-" (an option), no network path (a lookup would reach the host over SMB))
            if model and (any(ord(c) < 32 for c in model) or model.startswith("-") or rf().network_path(model)):
                raise bad("model is a model file on this PC (not a network path, and no control characters).")
            quant = b.get("quant", "auto")
            if quant not in QUANTS:
                raise bad(f"quant is one of {', '.join(QUANTS)}.")
            if h.running(n):
                return reply({"id": n, **render_view(h, n)})
            gpus, err = h.list_gpus()
            picked = [g for g in gpus if g["index"] in wanted]
            if not picked:
                raise ApiError(409, "no_gpu", scrub(err, 300) or "Pick the GPU(s) to render on first.")
            from rulztrainer import renderhelper_ctl

            try:
                h.start(n, picked, model, quant)
            except renderhelper_ctl.Refused as e:
                raise ApiError(409, "refused", scrub(e, 300)) from None
            return reply({"id": n, **render_view(h, n)})
        finally:
            with guard:
                render_busy.discard(sid)

    # ---------------------------------------------------------------- automatic downloads

    def downloads_answer(f) -> dict:
        mod = rf()
        view = f.read()["settings"]
        going = []
        for e in f.downloads():
            going.append({"run": e.get("run"), "job": e.get("job"), "instance": e.get("instance"),
                          "kinds": e.get("kinds") or [], "state": e.get("state"), "manual": bool(e.get("manual")),
                          "files_done": number_or_none(e.get("files_done")),
                          "files_total": number_or_none(e.get("files_total")),
                          "bytes_done": number_or_none(e.get("bytes_done")),
                          "bytes_total": number_or_none(e.get("bytes_total")), "speed": number_or_none(e.get("speed")),
                          "error": redact(e.get("error"), 300) if e.get("error") else None,
                          "to": "drive" if e.get("to") == "drive" else "pc", "of": e.get("of")})
        to = view.get("download_to") or {}
        return {"download": view.get("download") or {}, "every": view.get("download_every"),
                "kinds": dict(mod.DOWNLOAD_KINDS), "modes": dict(mod.DOWNLOAD_MODES),
                "states_modes": dict(mod.STATES_MODES), "folder": str(f.pulls), "going": going,
                "to": {k: to.get(k) if to.get(k) in mod.DESTINATIONS else "pc" for k in mod.DRIVE_KINDS},
                "drive_kinds": list(mod.DRIVE_KINDS), "destinations": dict(mod.DESTINATIONS)}

    @api.get("/fleet/downloads")
    def api_downloads() -> Response:
        """{"download": {kind: mode}, "every", "kinds", "modes", "states_modes", "folder", "going": [downloads going
        or just finished, each with "to" ("pc" | "drive") and, for Drive, "of" (the run's key)], "to": {kind: "pc" |
        "drive" | "both"} for the "drive_kinds", "destinations": {value: label}}."""
        return reply(downloads_answer(fleet_()))

    @api.put("/fleet/downloads")
    def api_downloads_put(body=Depends(json_body)) -> Response:
        """{"modes"?: {kind: "off" | "end" | "during" (states also "auto")}, "to"?: {kind: "pc" | "drive" | "both"},
        "every"?: seconds (30 or more), "run"?: <record key>: that run's own rules}: Fleet.set_download. 409 `refused`
        for a kind that stays on this PC and for Drive while it is not connected. The answer is /fleet/downloads
        again."""
        b = as_dict(body)
        only(b, {"modes", "every", "run", "to"})
        modes = b.get("modes", {})
        if not isinstance(modes, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in modes.items()):
            raise bad('modes is {kind: "off" | "end" | "during"}.')
        to = b.get("to", {})
        if not isinstance(to, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in to.items()):
            raise bad('to is {kind: "pc" | "drive" | "both"}.')
        every = whole(b["every"], "every", 30, 86400) if "every" in b else None
        if not modes and not to and every is None:
            raise bad("Send modes, to, every, or more than one of them.")
        f = fleet_()
        run = record(f, text_of(b["run"], "run", 200, empty=False))["key"] if "run" in b else None
        if run and every is not None:
            raise bad("every is for every run: leave it out with run.")
        call(f.set_download, modes, every=every, run=run, **({"to": to} if to else {}))
        return reply(downloads_answer(f))

    # ---------------------------------------------------------------- watches and events

    def watch_line(w: dict) -> dict:
        return {k: (redact(v, 200) if k in ("note", "by") and v else v) for k, v in w.items() if k != "seen"
                and v is not None}

    def watches_answer(f) -> dict:
        mod = rf()
        return {"watches": [watch_line(w) for w in f.read()["watches"]],
                "metrics": {"run": list(mod.RUN_METRICS), "probe": list(mod.PROBE_METRICS),
                            "machine": list(mod.MACHINE_METRICS)}}

    @api.get("/fleet/watches")
    def api_watches() -> Response:
        """{"watches": [{"id", "metric", "op", "value", "job", "instance", "repeat", "note", "by", "fired"}],
        "metrics": {"run", "probe", "machine"}}."""
        return reply(watches_answer(fleet_()))

    @api.post("/fleet/watches")
    def api_watch_add(body=Depends(json_body)) -> Response:
        """{"metric", "op": "above" | "below", "value", "job"? (* allowed), "instance"?, "repeat"?, "note"?,
        "start_key"}: Fleet.add_watch (set by "new UI")."""
        b = as_dict(body)
        only(b, {"metric", "op", "value", "job", "instance", "repeat", "note", "start_key"})
        metric = text_of(b.get("metric"), "metric", 60, empty=False)
        op = b.get("op")
        if op not in ("above", "below"):
            raise bad('op is "above" or "below".')
        value = finite(b.get("value"), "value")
        job = text_of(b.get("job", ""), "job", 120).strip()
        note = text_of(b.get("note", ""), "note", 200).strip()
        repeat = b.get("repeat", False)
        if not isinstance(repeat, bool):
            raise bad("repeat is true or false.")
        f = fleet_()
        inst = None
        if b.get("instance") not in (None, 0):
            inst = instance_id(b["instance"])
            call(f.instance, inst)

        def work():
            w = call(f.add_watch, metric, op, value, job=job, instance=inst, repeat=repeat, note=note, by="new UI")
            return {"watch": watch_line(w), **watches_answer(f)}

        return once(b, "watch.add", {"metric": metric, "op": op, "value": value, "job": job, "instance": inst,
                                     "repeat": repeat, "note": note}, work)

    @api.post("/fleet/watches/{wid}/remove")
    def api_watch_remove(wid: str, body=Depends(json_body)) -> Response:
        """{"start_key"}: Fleet.remove_watch of this one watch (never "all")."""
        if not ID_RE.match(wid) or wid == "all":
            raise ApiError(404, "watch", "No such watch.")
        b = as_dict(body)
        only(b, {"start_key"})
        f = fleet_()
        return once(b, "watch.remove", {"id": wid},
                    lambda: (call(f.remove_watch, wid), {"removed": wid, **watches_answer(f)})[1])

    def event_line(e: dict) -> dict:
        out: dict = {}
        for k in EVENT_NUMBERS:
            if k in e and number_or_none(e[k]) is not None:
                out[k] = e[k]
        for k in EVENT_TEXTS:
            if k in e and isinstance(e[k], (str, int, float)) and not isinstance(e[k], bool):
                out[k] = redact(str(e[k]), 300)
        return out

    @api.get("/fleet/events")
    def api_events(request: Request) -> Response:
        """?after=<seq>&last=<n, at most 200>: the Fleet's recent events, oldest first, [{"seq", "time", "kind",
        "instance", "job", "run", "metric", "op", "value", "actual", "error", ...}] with texts redacted."""
        q = request.query_params
        try:
            after = max(0, int(q.get("after", "0")))
            last = max(1, min(EVENTS_MAX, int(q.get("last", "50"))))
        except ValueError:
            raise bad("after and last are whole numbers.") from None
        events = [event_line(e) for e in fleet_().events(after=after, last=last)]
        return reply({"events": events, "last_seq": events[-1]["seq"] if events and "seq" in events[-1] else after})

    # ---------------------------------------------------------------- past runs

    def run_row(f, rec: dict, going: set, roots: list) -> dict:
        from .draft import json_safe

        line = f.run_line(rec)
        line.pop("folder", None)
        folder = f.run_folder(rec, roots)
        line["key"] = rec["key"]
        line["has_files"] = bool(folder is not None and folder.is_dir())
        line["downloading"] = rec["key"] in going
        for k in ("step", "total", "avg_loss", "best", "best_step", "elapsed", "cost", "ended"):
            if k in line and number_or_none(line[k]) is None:  # one odd number must not take the whole list down
                del line[k]
        for k in ("preset", "optimizer", "learning_rate", "network_type", "lora_rank"):
            if k in line:
                line[k] = json_safe(line[k])  # (from the run's settings: a number that is not finite as text)
        for k in ("error", "job", "gpu"):
            if k in line and not isinstance(line[k], str):
                del line[k]
            elif k in line:
                line[k] = redact(line[k], 300)
        return line

    @api.get("/fleet/runs")
    def api_runs(request: Request) -> Response:
        """?limit=<n, at most 500>&instance=<id>&state=<state>: every run the Fleet has seen, newest first:
        [{"key", "job", "instance", "gpu", "state", "group", "step", "total", "avg_loss", "best", "elapsed", "cost",
        "ended", "downloaded" (kinds), "has_files", "downloading"}]. The one thing this read may write: a run on
        record as running whose instance is not in the Fleet any more, or is marked gone, is closed as lost first
        (Fleet.settle_orphans), or it would say running for good and Forget and Remove would refuse it."""
        q = request.query_params
        try:
            limit = max(1, min(RUNS_MAX, int(q.get("limit", "100"))))
            instance = int(q["instance"]) if "instance" in q else None
        except ValueError:
            raise bad("limit and instance are whole numbers.") from None
        f = fleet_()
        wanted = {"instance": instance, "state": q.get("state") or None}
        found = f.runs(**wanted)
        try:  # (a run on record as running whose instance left the Fleet: closed, or it could never be removed)
            known = {str(i) for i, inst in f.read()["instances"].items() if not inst.get("gone")}
            if any(r.get("state") == "running" and str(r.get("instance")) not in known for r in found) \
                    and f.settle_orphans():
                found = f.runs(**wanted)
        except Exception:  # noqa: BLE001  (a state file that cannot be read: the records as they are)
            pass
        found = found[:limit]
        going = {e.get("of") or e.get("run") for e in f.downloads() if e.get("state") == "going"}
        roots = f.resolved_roots()  # (once for every row, not again for each)
        return reply({"runs": [run_row(f, r, going, roots) for r in found]})

    @api.post("/fleet/runs/{key}/forget")
    def api_run_forget(key: str, body=Depends(json_body)) -> Response:
        """{"start_key"}: Fleet.forget_run: drops the run from the list; its downloaded files stay. 409 for a run
        that is still going."""
        b = as_dict(body)
        only(b, {"start_key"})
        f = fleet_()
        key_of(key)

        def work():
            rec = record(f, key)  # (read inside: a repeat of a press that worked gets its first answer)
            call(f.forget_run, rec["key"])
            return {"forgot": rec["key"], "job": redact(rec.get("job"), 200)}

        return once(b, "run.forget", {"key": key}, work)

    def hide_from_runs(keys: list[str]) -> None:
        """Remove on Runs: the forgotten runs also go on the run records' hidden list (history.delete_runs, which
        takes a downloaded record of them too), so the Fleet recording one again from an instance that is still up
        does not bring it back to the Runs list. Nothing when this server has no records folder."""
        res = getattr(ui, "resolver", None)
        if not keys or res is None or res.history_root is None:
            return
        from rulztrainer import history as H

        try:
            H.delete_runs([H.VAST_PREFIX + re.sub(r"[^A-Za-z0-9._-]+", "_", k) for k in keys], Path(res.history_root()))
        except OSError:
            pass

    @api.post("/fleet/runs/forget")
    def api_runs_forget(body=Depends(json_body)) -> Response:
        """{"keys": [1 to KEYS_MAX record keys], "start_key"}: Fleet.forget_run for each (Remove from the list on Runs,
        many at once): the records go, their downloaded files stay. A run still going, or not on record, is left and
        said. {"forgot": [keys], "failed": [text]}."""
        b = as_dict(body)
        only(b, {"keys", "start_key"})
        wanted = wanted_keys(b)
        f = fleet_()

        def work():
            forgot, failed = [], []
            for k in wanted:
                rec = f.load_run(k)
                if rec is None or str(rec.get("key")) != k:
                    failed.append(f"{k}: not on record")
                    continue
                try:  # (each run on its own: one that cannot be forgotten never costs the others their answer)
                    call(f.forget_run, k)
                except ApiError as e:
                    failed.append(f"{redact(rec.get('job'), 200) or k}: {e.message}")
                    continue
                forgot.append(k)
            hide_from_runs(forgot)
            return {"forgot": forgot, "failed": failed}

        return once(b, "runs.forget", {"keys": wanted}, work)

    def remove_plan(f, wanted: list[str]) -> list[dict]:
        """What Remove would do, read now: per run the folder, the MB and why it is skipped (webui.fleet_remove_plan)."""
        mod = rf()
        rows = []
        roots = f.resolved_roots()
        for k in wanted:
            rec = f.load_run(k)
            if rec is None or str(rec.get("key")) != k:
                rows.append({"key": k, "job": None, "instance": None, "folder": None, "mb": 0.0, "skip": "not on record"})
                continue
            folder = f.run_folder(rec, roots)
            there = folder is not None and folder.is_dir()
            skip = "still going" if rec.get("state") == "running" else \
                "a download of it is going" if f.downloading(rec["key"]) else ""
            rows.append({"key": k, "job": redact(rec.get("job"), 200), "instance": rec.get("instance"),
                         "folder": str(folder) if there else None, "mb": 0.0 if skip or not there
                         else round(float(mod.folder_mb(folder)), 1), "skip": skip})
        return rows

    def plan_hash(rows: list[dict]) -> str:
        return hashlib.sha256(json.dumps([[r["key"], r["folder"], r["skip"]] for r in rows]).encode("utf-8", "replace")
                              ).hexdigest()

    def wanted_keys(b: dict) -> list[str]:
        found = b.get("keys")
        if not isinstance(found, list) or not 1 <= len(found) <= KEYS_MAX:
            raise bad(f"keys is a list of 1 to {KEYS_MAX} record keys.")
        out = []
        for k in found:
            if not isinstance(k, str) or not KEY_RE.match(k):
                raise bad("keys holds record keys (text).")
            if k not in out:
                out.append(k)
        return out

    @api.post("/fleet/runs/remove-plan")
    def api_runs_remove_plan(body=Depends(json_body)) -> Response:
        """{"keys": [record keys]} -> {"runs": [{"key", "job", "instance", "folder", "mb", "skip"}], "total_mb",
        "plan_hash"}: what "Remove and delete files" would do, for its confirm. Nothing is changed."""
        b = as_dict(body)
        only(b, {"keys"})
        rows = remove_plan(fleet_(), wanted_keys(b))
        return reply({"runs": rows, "total_mb": round(sum(r["mb"] for r in rows), 1), "plan_hash": plan_hash(rows)})

    @api.post("/fleet/runs/remove")
    def api_runs_remove(body=Depends(json_body)) -> Response:
        """{"keys", "confirm": true, "plan_hash", "start_key"}: for each run not skipped, Fleet.delete_run unchanged
        (drops the record and moves its downloaded folder to the Recycle Bin; refused while it goes or downloads).
        The plan is read again here: another hash (a run began going, a folder changed) is 409 `changed` and nothing
        is removed. {"removed": [{"key", "job", "mb", "binned"}], "failed": [text], "binned_mb", "deleted_mb"}."""
        b = as_dict(body)
        only(b, {"keys", "confirm", "plan_hash", "start_key"})
        wanted = wanted_keys(b)
        if b.get("confirm") is not True:
            raise bad('Send {"confirm": true} to remove the runs and delete their files.')
        shown = text_of(b.get("plan_hash"), "plan_hash", 64, empty=False)
        f = fleet_()

        def work():
            rows = remove_plan(f, wanted)
            if plan_hash(rows) != shown:
                raise ApiError(409, "changed", "The runs changed since you looked (one began going or downloading, or "
                                               "its folder changed). Nothing was removed: look at them again.")
            removed, failed = [], [f"{r['job'] or r['key']}: {r['skip']}" for r in rows if r["skip"]]
            for r in rows:
                if r["skip"]:
                    continue
                try:
                    # (delete_run re-reads the folder right before the move and refuses unless it is the confirmed one)
                    done = f.delete_run(r["key"], expect_folder=r["folder"])
                except (rf().Refused, OSError) as e:
                    failed.append(scrub(e, 300) or r["key"])
                    continue
                removed.append({"key": r["key"], "job": r["job"], "mb": float(done.get("mb") or 0.0),
                                "binned": bool(done.get("binned")), "had_files": done.get("folder") is not None})
            return {"removed": removed, "failed": failed,
                    "binned_mb": round(sum(d["mb"] for d in removed if d["binned"]), 1),
                    "deleted_mb": round(sum(d["mb"] for d in removed if d["had_files"] and not d["binned"]), 1)}

        return once(b, "runs.remove", {"keys": wanted, "hash": shown}, work)

    # ---- downloads and reports of a past run, as background jobs

    def job_answer(jid: str) -> dict:
        return {"job": jid}

    @api.post("/fleet/runs/{key}/download")
    def api_run_download(key: str, body=Depends(json_body)) -> Response:
        """{"kinds": [logs, probes, samples, maps, best, loras, states], "to"?: "pc" (default) | "drive" | "both",
        "start_key"}: Fleet.pull_now in the background (training state alone; Drive and both not for logs and probes).
        {"job"}: read /fleet/jobs/<job>; the download's progress is in /fleet/downloads."""
        b = as_dict(body)
        only(b, {"kinds", "start_key", "to"})
        kinds = b.get("kinds")
        mod = rf()
        if not isinstance(kinds, list) or not 1 <= len(kinds) <= len(mod.DOWNLOAD_KINDS) \
                or any(k not in mod.DOWNLOAD_KINDS for k in kinds) or len(set(kinds)) != len(kinds):
            raise bad(f"kinds is a list of: {', '.join(mod.DOWNLOAD_KINDS)}.")
        if "states" in kinds and len(kinds) != 1:
            raise ApiError(409, "refused", "Download training states separately from other kinds.")
        to = b.get("to", "pc")
        if not isinstance(to, str) or ("to" in b and to not in mod.DESTINATIONS):
            raise bad('to is "pc", "drive" or "both".')
        if to != "pc" and any(k not in mod.DRIVE_KINDS for k in kinds):
            raise ApiError(409, "refused", "Logs and probe images always stay on this PC.")
        f = fleet_()
        rec = record(f, key)
        inst = f.read()["instances"].get(str(rec.get("instance")))
        if inst is None or inst.get("gone"):
            raise ApiError(409, "refused", f"Instance {rec.get('instance')} is gone: its files can no longer be "
                                           "downloaded.")

        def work():
            jid = jobs.new("download", rec["key"])

            def go():
                try:
                    result = f.pull_now(rec["key"], list(kinds)) if to == "pc" else \
                        f.pull_now(rec["key"], list(kinds), to=to)
                except (mod.Refused, mod.remote.Unreachable, SystemExit, OSError) as e:
                    jobs.finish(jid, "failed", redact(str(e), 300) or "The download did not work.")
                    return
                except Exception as e:  # noqa: BLE001 - a job must always end
                    jobs.finish(jid, "failed", type(e).__name__)
                    return
                error, moved = pull_outcome(result, to)
                if error:
                    jobs.finish(jid, "failed", redact(error, 300))
                else:
                    jobs.finish(jid, "done", "", moved)

            _spawn(go)
            return job_answer(jid)

        return once(b, "run.download", {"key": rec["key"], "kinds": kinds, "to": to}, work)

    @api.post("/fleet/runs/{key}/report")
    def api_run_report(key: str, body=Depends(json_body)) -> Response:
        """{"start_key"}: downloads what the run's folder lacks for a report (Fleet.pull_now; a gone instance or a
        failed download does not stop it) and writes the report (rulztrainer.runreport) from the folder, in the
        background. {"job"}; the finished job's result is {"files": ["image", "pdf"], "note"}, fetched from
        /fleet/runs/<key>/report/image or /pdf. 409 `busy` while that run's report is being made."""
        b = as_dict(body)
        only(b, {"start_key"})
        f = fleet_()
        rec = record(f, key)
        mod = rf()

        def work():
            with guard:
                if rec["key"] in reports_going:
                    raise ApiError(409, "busy", "This run's report is already being made.")
                reports_going.add(rec["key"])
            jid = jobs.new("report", rec["key"])

            def folder_of(r):
                found = f.run_folder(r)
                if found is not None:
                    return found
                default = f.pull_folder(r)  # (the usual place under the current root)
                return default if default.is_dir() and f.root_of(default) is not None else None

            def go():
                try:
                    folder = folder_of(rec)
                    first = report_kinds(folder, rec)
                    why = ""
                    try:
                        result = f.pull_now(rec["key"], first)
                        why = redact(result.get("error"), 300) if isinstance(result, dict) and result.get("error") else ""
                    except (mod.Refused, mod.remote.Unreachable, SystemExit, OSError) as e:
                        why = redact(str(e), 300) or "the download did not work"
                    fresh = f.load_run(rec["key"]) or rec
                    folder = folder_of(fresh)
                    if not why and folder is not None:  # (the downloaded settings can name more: fetch once more)
                        more = [k for k in report_missing(folder, fresh) if k not in first]
                        if more:
                            try:
                                f.pull_now(rec["key"], more)
                            except (mod.Refused, mod.remote.Unreachable, SystemExit, OSError):
                                pass
                            folder = folder_of(f.load_run(rec["key"]) or fresh)
                    if folder is None or not folder.is_dir():
                        jobs.finish(jid, "failed", "No downloaded folder and nothing could be downloaded"
                                    + (f" ({why})" if why else "") + ", so there is nothing to make a report from.")
                        return
                    missing = report_missing(folder, f.load_run(rec["key"]) or rec)
                    try:
                        done = make_report(folder)
                    except Exception as e:  # noqa: BLE001 - a ReportError or anything else: the job says why
                        jobs.finish(jid, "failed", f"No report ({scrub(e, 300)})" + (f". {why}" if why else ""))
                        return
                    note = (f"Made from what is there; missing: {', '.join(missing)}" + (f" ({why})" if why else "")
                            if missing else f"Made from the files here; the download failed: {why}" if why else "")
                    jobs.finish(jid, "done", note, {"files": sorted(k for k in done if k in REPORT_TYPES),
                                                    "note": note})
                except Exception as e:  # noqa: BLE001 - a job must always end
                    jobs.finish(jid, "failed", type(e).__name__)
                finally:
                    with guard:
                        reports_going.discard(rec["key"])

            _spawn(go)
            return job_answer(jid)

        return once(b, "run.report", {"key": rec["key"]}, work)

    @api.get("/fleet/runs/{key}/report/{kind}")
    def api_run_report_file(key: str, kind: str) -> Response:
        """The run's newest report file, "image" (PNG) or "pdf", as a download. Only from the report folder inside
        the run's own downloaded folder."""
        if kind not in REPORT_TYPES:
            raise ApiError(404, "report", "No such report file.")
        f = fleet_()
        rec = record(f, key)
        folder = f.run_folder(rec)
        if folder is None:
            raise ApiError(404, "report", "This run has no downloaded folder here.")
        ext, media = REPORT_TYPES[kind]
        try:
            base = (folder / "report").resolve()
            if not base.is_relative_to(folder.resolve()):
                raise ValueError
            found = [p for p in base.glob(f"*_report.{ext}") if p.is_file() and p.resolve().parent == base]
        except (OSError, ValueError):
            found = []
        if not found:
            raise ApiError(404, "report", "No report was made for this run yet.")
        path = max(found, key=lambda p: p.stat().st_mtime)
        return FileResponse(path, media_type=media, headers=dict(FILE_HEADERS), filename=path.name,
                            content_disposition_type="attachment")

    @api.get("/fleet/jobs")
    def api_jobs() -> Response:
        return reply({"jobs": jobs.listing()})

    @api.get("/fleet/jobs/{jid}")
    def api_job(jid: str) -> Response:
        """{"id", "kind": "download" | "report", "run", "state": "going" | "done" | "failed", "message", "result",
        "started", "ended"}."""
        job = jobs.get(jid)
        if job is None:
            raise ApiError(404, "job", "No such job.")
        return reply(job)
