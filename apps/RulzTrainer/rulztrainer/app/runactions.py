"""The stage 3c routes of the new UI (docs/new-ui-contract.md, "From an old run"): a run's settings into the draft (Run
again, Continue) and Queue again on this PC's queue. api.mount calls register() before its catch-all. The classic
logic comes through the hooks (webui.run_again_config, webui.continue_here_config, webui.queue_again_here: the
functions the classic History and Fleet buttons call too); this module never imports webui. Every route is a plain
def (the worker pool, never the event loop); the token applies as to every changing route, and none is local-only.

What each run offers (the `actions` of a run row and of GET /runs/{id}) is RunLister.actions / run_actions.

Parity release 4.105.0 adds two things here, both reaching the classic page's functions through `hooks.classic(name)`
(fixed names; None is "not available here", never a name from a request):
- Queue again on the Fleet: plan (every run's entries and the files of this PC each would upload, nothing queued or
  written), then commit exactly that plan after the person confirmed the uploads (the classic queue_again's Fleet
  choice, whose per-run confirm is one confirm of the whole plan here). Local-only, as it may upload files of this PC.
- Import old runs: webui's import_old as a background job under the same lock as the start-up import. Local-only."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from rulztrainer import storage

from .answers import JSONResponse
from . import trainroutes
from .runs import Run
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import ANSWERS_KEPT_FOR, StartKeys, fingerprint

NO_SETTINGS = "This run has no settings on record."  # (webui.NO_SETTINGS, the classic text)
NO_STATE = "This run has no training state downloaded here."  # (the classic Continue dialog's text)
NO_RUN = "No such run."
MODES = ("again", "continue")
PLANS_KEPT = 16  # Fleet plans kept at most
PLAN_KEEP_FOR = 1800.0  # seconds a plan may wait for its confirm
IMPORT_JOBS_KEPT = 20
IMPORT_BUSY = "The earlier runs are being imported already; they show up here when it is done."  # (classic text)
IMPORT_NOTHING = ("Nothing new to import: every job folder with scores already has a saved run, and so does every "
                  "run of the Fleet.")  # (classic text; "the Fleet tab" is the Fleet here)
NO_FLEET = "The Fleet is not available here."


def import_message(local: int, fleet: int) -> str:
    """webui.import_old's closing notice."""
    if not (local or fleet):
        return IMPORT_NOTHING
    return f"Imported {local} earlier run(s) from the output folder" + (f" and {fleet} from vast.ai" if fleet else "")


def _spawn(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="rulz-import-old").start()


class FleetPlans:
    """The Queue again plans made for the Fleet, kept for their confirm: the commit queues exactly these entries.
    Bounded in number and age; a plan is used once."""

    def __init__(self, cap: int = PLANS_KEPT, keep_for: float = PLAN_KEEP_FOR, clock=time.time):
        self._lock = threading.Lock()
        self._plans: OrderedDict[str, dict] = OrderedDict()
        self.cap, self.keep_for, self.clock = cap, keep_for, clock

    def _expire(self) -> None:
        now = self.clock()
        for pid in [p for p, v in self._plans.items() if now - v["at"] > self.keep_for]:
            del self._plans[pid]

    def put(self, runs: list[dict], refused: list[dict]) -> tuple[str, str]:
        digest = plan_hash(runs)
        pid = uuid.uuid4().hex[:16]
        with self._lock:
            self._expire()
            self._plans[pid] = {"runs": runs, "refused": refused, "hash": digest, "at": self.clock()}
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


def plan_hash(runs: list[dict]) -> str:
    """What the person confirms: each run's job and entries, and every upload (path, size, kind) of each."""
    rows = [[r["job"], [e.get("id") for e in r["entries"]], [[u["path"], u["size"], u["kind"]] for u in r["uploads"]]]
            for r in runs]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8", "replace")).hexdigest()


class ImportJobs:
    """The Import old runs jobs this process ran (the last IMPORT_JOBS_KEPT): {"id", "state": running | done | failed,
    "message", "result": {"local", "fleet"} | None, "started", "ended"}."""

    def __init__(self, spawn=None, clock=time.time):
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self.spawn, self.clock = spawn, clock

    def start(self, work) -> dict:
        """work() -> (local, fleet) runs imported; raises for a failure. The caller holds the import lock and the job's
        thread releases it inside work (the lock is the caller's)."""
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "state": "running", "message": "Importing the earlier runs...", "result": None,
               "started": self.clock(), "ended": None}
        with self._lock:
            self._jobs[jid] = job
            while len(self._jobs) > IMPORT_JOBS_KEPT:
                old = next((j for j, v in self._jobs.items() if v["state"] != "running"), None)
                if old is None:
                    break
                del self._jobs[old]

        def go():
            try:
                local, fleet = work()
                with self._lock:
                    job.update(state="done", message=import_message(local, fleet),
                               result={"local": local, "fleet": fleet}, ended=self.clock())
            except Exception as e:  # noqa: BLE001 - the importer's own failure, in plain words
                from .testroutes import redact

                with self._lock:
                    job.update(state="failed", message=redact(f"The earlier runs could not be imported: {e}", 300)
                               or "The earlier runs could not be imported.", ended=self.clock())

        (self.spawn or _spawn)(go)
        return self.view(jid)

    def view(self, jid) -> dict | None:
        with self._lock:
            job = self._jobs.get(jid) if isinstance(jid, str) else None
            return dict(job) if job is not None else None

    def recent(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in reversed(self._jobs.values())]


def bad(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def refusal(e: Exception) -> ApiError:
    """A hook's refusal (webui.RunRefused: its code and the classic text) as a 409; anything else the hook raised
    as 409 `refused` with its text."""
    code = getattr(e, "code", None)
    message = getattr(e, "message", None) or str(e) or type(e).__name__
    return ApiError(409, code if code in ("state", "refused") else "refused", message)


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def need(hook, what: str):
        if hook is None:
            raise ApiError(503, "unavailable", f"{what} is not available here.")
        return hook

    def records() -> list[dict]:
        return ui.resolver.history_index().records

    def fleet_record_of(run: Run) -> dict | None:
        """The fleet's record behind a run, for Continue: a `fleet:` run's own, or a vast.ai run's Previous Runs
        record's (its source key). None: not a vast.ai run, or no fleet here (an instance)."""
        if run.kind == "fleet":
            return run.fleet_record() if not ui.lister.on_instance() else None
        rec = run.record
        src = rec.get("source") if isinstance(rec, dict) and isinstance(rec.get("source"), dict) else {}
        if src.get("kind") != "vast":
            return None
        return ui.lister.fleet_record(str(src.get("key") or ""))

    def local_plan_of(run: Run):
        """The Continue hook for a run trained here: a record that is not a vast.ai run's, with a job folder. 409 `state`
        for anything else (a queue entry, a run without a record or folder, a live run)."""
        rec = run.record
        src = rec.get("source") if isinstance(rec, dict) and isinstance(rec.get("source"), dict) else {}
        if rec is None or src.get("kind") == "vast" or run.disk_folder() is None or hooks.continue_local is None:
            raise ApiError(409, "state", NO_STATE)
        if run.live():
            raise ApiError(409, "state", "This run is still running: continue it when it has ended.")
        return hooks.continue_local

    @api.post("/runs/{run_id}/to-draft")
    def api_run_to_draft(run_id: str, body=Depends(json_body)) -> Response:
        """{"id", "rev", "mode": "again" | "continue"}: the run's settings in place of the draft (one Undo), base
        {"source": "run", "name": the run's name}. again: the classic Open in Train tab (a free job name, the classic
        notes as warnings); continue: the classic Continue on this PC (the newest downloaded training state of a
        vast.ai run, the job name kept), or for a run trained here its job folder's newest complete training state
        (webui.continue_local_config; the job name and output folder kept, Run as back at One run). 409 `state` when there is nothing to take, 409 `refused` with the classic
        text, 400 `config` when the draft cannot take the settings (the draft as it was), 409 `rev`."""
        i, rev = trainroutes.ident(body, {"mode"})
        mode = body.get("mode")
        if mode not in MODES:
            raise bad('mode is "again" or "continue".')
        run = ui.resolver.resolve(run_id)
        if run is None:
            if ui.resolver.refuses(run_id):  # a race configuration: open the race itself (release 4e)
                from .subruns import REFUSAL

                raise ApiError(409, "race_config", REFUSAL)
            raise ApiError(404, "run", NO_RUN)
        if mode == "again":
            if run.record is None:
                raise ApiError(409, "state", NO_SETTINGS)
            plan_of = need(hooks.run_again, "Run again")
            try:
                plan = plan_of(run.record, records())
            except Exception as e:  # noqa: BLE001 - the classic refusal, as a 409
                raise refusal(e) from e
            what = f"Run again: {plan['label']}"
        else:
            fleet_rec = fleet_record_of(run)
            if fleet_rec is not None:
                plan_of = need(hooks.continue_config, "Continue")
                try:
                    plan = plan_of(fleet_rec)
                except Exception as e:  # noqa: BLE001
                    raise refusal(e) from e
            else:  # a run trained on this PC (or on the instance this is): its job folder's newest complete state
                local_of = local_plan_of(run)
                try:
                    plan = local_of(run.record, run.disk_folder())
                except Exception as e:  # noqa: BLE001
                    raise refusal(e) from e
            what = f"Continue: {plan['label']}"
        try:
            status, out = ui.draft().replace_checked(i, rev, config=plan["config"], source="run", name=plan["label"],
                                                     what=what)
        except Exception as e:  # noqa: BLE001 - one the form cannot take: the draft as it was (replace rolled back)
            raise ApiError(400, "config", f"Could not open the settings: {e}") from e
        if status != 200:
            return reply(out, status)
        return reply({"draft": out, "message": plan["message"],
                      "warnings": [{"level": "warning", "message": n} for n in plan["notes"]]})

    def again_body(body, extra_keys: tuple = ()) -> tuple[list, str, str]:
        """The body of a Queue again call: (ids, seeds, experiment). 400 for one that is not."""
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        extra = sorted(set(body) - {"ids", "seeds", "experiment", *extra_keys})
        if extra:
            raise bad(f"The body does not take: {', '.join(extra)}.")
        ids = body.get("ids")
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
            raise bad("ids is a list of run ids.")
        if not ids:
            raise bad("Tick the runs to queue again.")
        seeds, experiment = body.get("seeds", ""), body.get("experiment", "")
        if not isinstance(seeds, str) or not isinstance(experiment, str):
            raise bad("seeds and experiment are texts.")
        return ids, seeds, experiment

    def pick_records(ids: list) -> tuple[list, list, dict]:
        """(records, refusals before, {id(record): the id the page sent}) of the ids a Queue again was asked for: a run
        with no record is refused with its words, one run ticked twice (by two of its ids) is taken once."""
        picked, before, seen, of = [], [], set(), {}
        for rid in ids:
            run = ui.resolver.resolve(rid)
            rec = run.record if run is not None else None
            if rec is None:
                from .subruns import REFUSAL

                why = REFUSAL if run is None and ui.resolver.refuses(rid) else NO_RUN if run is None else NO_SETTINGS
                before.append((rid, f"{rid}: {why}"))
                continue
            if rec.get("id") in seen:  # (one run ticked twice, by two of its ids)
                continue
            seen.add(rec.get("id"))
            picked.append(rec)
            of[id(rec)] = rid  # (the id the page sent: a `local:` run's own, not its canonical `history:`)
        return picked, before, of

    @api.post("/runs/queue-again")
    def api_runs_queue_again(body=Depends(json_body)) -> Response:
        """{"ids": [run ids], "seeds": "", "experiment": ""}: the classic Queue again on this PC's queue (each run's
        recorded settings, one entry per seed, tagged with the experiment), its adds through the classic Add to queue
        (the name check and the add under the start lock and the queue's lock). {"queued": n, "refused": [{"id",
        "message"}], "message": the classic notice}; 400 for a body or Seeds text that is not one."""
        ids, seeds, experiment = again_body(body)
        add = need(hooks.queue_again, "Queue again")
        picked, before, of = pick_records(ids)
        try:
            done = add(picked, records(), seeds, experiment, before=before)
        except ValueError as e:
            if getattr(e, "code", None) != "seeds":  # (anything else, maybe after some runs were queued: the
                raise  # server's own error, never a 400 that says the body was wrong)
            raise bad(getattr(e, "message", None) or str(e)) from e  # (the Seeds text: parse_again_seeds's words)
        refused = [{"id": key if isinstance(key, str) else of.get(id(key)), "message": text}
                   for key, text in done["refused"]]
        return reply({"queued": done["queued"], "refused": refused, "message": done["message"]})

    # ---- parity 4.105.0: Queue again on the Fleet (plan, then commit exactly that plan)

    fleet_plans = FleetPlans()
    answers = StartKeys(keep_for=ANSWERS_KEPT_FOR)
    commit_lock = threading.Lock()  # (one commit at a time: a plan is used once)
    for path in ("/runs/queue-again/plan", "/runs/queue-again/fleet", "/runs/import-old"):
        register_local_only("POST", "/api/v1" + path)

    def classic_fn(name: str, what: str):
        """The classic page's module-level function `name` (a fixed name written here), or 503."""
        got = hooks.classic(name) if hooks.classic is not None else None
        if got is None:
            raise ApiError(503, "unavailable", f"{what} is not available here.")
        return got

    def fleet_() -> object:
        found = hooks.fleet() if hooks.fleet is not None else None
        if found is None:
            raise ApiError(503, "unavailable", NO_FLEET)
        return found

    def fail_text(e: BaseException) -> str:
        """A refusal of the Fleet or an instance as plain words: the Fleet's own refusal keeps this PC's paths, anything
        else (an unreachable instance, a failed check) has its addresses and keys taken out."""
        from .fleetroutes import rf, scrub
        from .testroutes import redact

        try:
            refused = isinstance(e, rf().Refused)
        except Exception:  # noqa: BLE001
            refused = False
        text = scrub(e) if refused else (redact(str(e)) if str(e) and not str(e).isdigit() else "")
        return text or type(e).__name__

    def upload_text(uploads: list[dict]) -> str:
        n, total = len(uploads), sum(u["size"] for u in uploads)
        return f"{n} item{'s' if n != 1 else ''}, {storage.human_size(total)} in all"

    def distinct_uploads(runs: list[dict]) -> list[dict]:
        """Every upload of the plan, each path once (two runs may name the same dataset)."""
        seen, out = set(), []
        for r in runs:
            for u in r["uploads"]:
                if u["path"] not in seen:
                    seen.add(u["path"])
                    out.append(u)
        return out

    @api.get("/runs/queue-again/targets")
    def api_again_targets(request: Request) -> Response:
        """{"fleet": whether a Fleet with instances is here (the classic dialog's This PC / Fleet choice), "local":
        whether this browser is on this PC (the Fleet choice needs it)}."""
        has = False
        if hooks.fleet is not None:
            try:
                has = bool(hooks.fleet().read()["instances"])
            except Exception:  # noqa: BLE001 - no fleet file or an unreadable one: This PC only (as the classic dialog)
                has = False
        return reply({"fleet": has, "local": is_local_viewer(request)})

    @api.post("/runs/queue-again/plan", dependencies=[Depends(local_only)])
    def api_again_plan(body=Depends(json_body)) -> Response:
        """{"ids", "seeds", "experiment"}: the classic Queue again for the Fleet, planned and nothing queued or written:
        per run and seed the Fleet entries (local="refuse": a path of this PC in a past run's settings is refused; a file
        this PC sent for it before is an optional upload) and the files of this PC each would upload. {"plan": id | null
        (nothing to queue), "uploads_hash", "runs": [{"id", "name", "job", "uploads": [{"path", "size", "kind"}],
        "upload_text"}], "refused": [{"id", "message"}], "upload_bytes", "upload_text", "needs_confirm": uploads
        to confirm}. 400 for a body or Seeds text that is not one; 503 with no Fleet."""
        ids, seeds, experiment = again_body(body)
        picked, before, of = pick_records(ids)  # (first: a race configuration or a gone run is refused with its words)
        refused = [{"id": key, "message": text} for key, text in before]
        if not picked:  # nothing left to plan: say why, with or without a Fleet here
            return reply({"plan": None, "uploads_hash": None, "runs": [], "refused": refused, "upload_bytes": 0,
                          "upload_text": "", "needs_confirm": False})
        fl = fleet_()
        parse = classic_fn("parse_again_seeds", "Queue again")
        again_runs = classic_fn("again_runs", "Queue again")
        again_variant = classic_fn("again_variant", "Queue again")
        busy_names = classic_fn("busy_job_names", "Queue again")
        try:
            parse(seeds)
        except ValueError as e:
            raise bad(getattr(e, "message", None) or str(e)) from e  # (the Seeds text: parse_again_seeds's words)
        from .fleetroutes import rf

        mod = rf()
        busy = set(busy_names())
        queue = fl.read()["queue"]
        busy |= {e["job"] for e in queue["waiting"] + queue["active"]}
        runs: list[dict] = []
        for rec, who, job, config in again_runs(picked, records(), seeds, experiment):
            rid = of.get(id(rec))
            if job is None:  # (settings not all recorded: the classic text)
                refused.append({"id": rid, "message": config})
                continue
            try:
                job, config, _cfg = again_variant(rec, job, config, busy, fleet=True)
                entries = fl.plan(job, config, local="refuse", take_known=True)
                uploads = mod.uploads_of(entries)
            except (Exception, SystemExit) as e:  # noqa: BLE001 - a refusal, an unreachable instance, an invalid setting
                refused.append({"id": rid, "message": f"{who} ({job}): {fail_text(e)}"})
                continue
            busy.add(job)  # (as the classic loop adds a queued one: a second run of this name gets the next free one)
            runs.append({"id": rid, "name": who, "job": job, "entries": entries,
                         "uploads": [{"path": u["path"], "size": u["size"], "kind": u["kind"]} for u in uploads]})
        every = distinct_uploads(runs)
        pid, digest = fleet_plans.put(runs, refused) if runs else (None, None)
        return reply({"plan": pid, "uploads_hash": digest,
                      "runs": [{"id": r["id"], "name": r["name"], "job": r["job"], "uploads": r["uploads"],
                                "upload_text": upload_text(r["uploads"]) if r["uploads"] else ""} for r in runs],
                      "refused": refused, "upload_bytes": sum(u["size"] for u in every),
                      "upload_text": upload_text(every) if every else "", "needs_confirm": bool(every)})

    @api.post("/runs/queue-again/fleet", dependencies=[Depends(local_only)])
    def api_again_fleet(body=Depends(json_body)) -> Response:
        """{"plan", "uploads_hash"?, "confirm_uploads"?: true, "start_key"}: queues exactly the planned entries on the
        Fleet, each run after the instance's own checks (rulz_fleet.check_entries; a refused run does not stop the
        others). With files of this PC to upload, confirm_uploads true and the plan's uploads_hash are needed (409
        `confirm_uploads`), and the files must still be what the plan listed (409 `plan_changed`: plan again). 409
        `plan_gone` for a plan that expired or was used. {"queued": n, "refused": [{"id", "message"}], "message"}."""
        from .fleetroutes import as_dict, only, rf, start_key_of, text_of

        b = as_dict(body)
        only(b, {"plan", "uploads_hash", "confirm_uploads", "start_key"})
        pid = text_of(b.get("plan"), "plan", 64, empty=False)
        key = start_key_of(b)
        summary = classic_fn("again_summary", "Queue again")
        fl = fleet_()
        mod = rf()

        def work() -> dict:
            with commit_lock:
                planned = fleet_plans.get(pid)
                if planned is None:
                    raise ApiError(409, "plan_gone", "That plan is no longer here (it was used or it waited too long). "
                                                     "Plan the runs again.")
                runs = planned["runs"]
                every = distinct_uploads(runs)
                if b.get("uploads_hash") not in (None, planned["hash"]):
                    raise ApiError(409, "plan_changed", "That is not the plan you were shown: plan the runs again.")
                if every and (b.get("confirm_uploads") is not True or b.get("uploads_hash") != planned["hash"]):
                    raise ApiError(409, "confirm_uploads", "Confirm the files of this PC that go up to the instance "
                                                           "(send confirm_uploads true with the plan's uploads_hash).")
                if every and not same_uploads(mod, runs):
                    fleet_plans.drop(pid)
                    raise ApiError(409, "plan_changed", "The files of this PC changed since the plan was made: plan "
                                                        "the runs again.")
                queued, refused = 0, list(planned["refused"])
                for r in runs:
                    try:
                        mod.check_entries(fl, r["entries"])
                        fl.enqueue(entries=r["entries"])
                        queued += 1
                    except (Exception, SystemExit) as e:  # noqa: BLE001 - a refusal, an unreachable instance
                        refused.append({"id": r["id"], "message": f"{r['name']} ({r['job']}): {fail_text(e)}"})
                fleet_plans.drop(pid)
                return {"queued": queued, "refused": refused,
                        "message": summary(queued, [x["message"] for x in refused], fleet=True)}

        got = answers.begin(key, fingerprint({"route": "queue-again.fleet", "plan": pid, "hash": b.get("uploads_hash"),
                                              "ok": b.get("confirm_uploads")}))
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
            answers.finish(key, answer)

    def same_uploads(mod, runs: list[dict]) -> bool:
        """Do the files of this PC each run would upload still look as the plan listed them (path, size, kind)?"""
        try:
            for r in runs:
                now = []
                for u in mod.uploads_of(r["entries"]):
                    size = u["size"]
                    if u["kind"] == "file":  # uploads_of only echoes the size recorded at plan time: stat it now
                        size = os.stat(u["path"]).st_size  # missing -> OSError -> changed
                    now.append({"path": u["path"], "size": size, "kind": u["kind"]})
                if now != r["uploads"]:
                    return False
        except (Exception, SystemExit):  # noqa: BLE001 - a file gone or unreadable: not what was shown
            return False
        return True

    # ---- parity 4.105.0: Import old runs (webui.import_old as a background job)

    jobs = ImportJobs()

    @api.post("/runs/import-old", dependencies=[Depends(local_only)])
    def api_import_old() -> Response:
        """The classic Import old runs: history.import_jobs, then the Fleet's runs into the history, in the background
        under webui's `_history_importing` lock (the start-up import's too: the two never overlap). 202 {"job": {"id",
        "state": running | done | failed, "message", "result": {"local", "fleet"}}}; 200 with state `busy` and the classic
        words when an import runs already (a job of this one is returned as it is); 503 without the classic page."""
        lock = classic_fn("_history_importing", "Import old runs")
        past = classic_fn("history", "Import old runs")
        if not lock.acquire(blocking=False):
            going = next((j for j in jobs.recent() if j["state"] == "running"), None)
            if going is not None:
                return reply({"job": going}, 202)
            return reply({"job": {"id": None, "state": "busy", "message": IMPORT_BUSY, "result": None}})

        def work() -> tuple[int, int]:
            try:
                past.unhide_folders()  # (asked for by hand: the job folders removed from the list count again)
                local = past.import_jobs()
            finally:
                lock.release()
            try:  # (the classic sync_fleet(True): a broken file never breaks it)
                fleet = past.import_fleet_runs()
            except Exception:  # noqa: BLE001
                fleet = 0
            return int(local or 0), int(fleet or 0)

        try:
            view = jobs.start(work)
        except BaseException:
            lock.release()
            raise
        return reply({"job": view}, 202)

    @api.get("/runs/import-old/jobs")
    def api_import_jobs() -> Response:
        """{"busy": an import is running (the start-up one too), "jobs": the last ones, newest first}: what a reloaded page
        looks at to find the job it started."""
        lock = hooks.classic("_history_importing") if hooks.classic is not None else None
        return reply({"busy": bool(lock is not None and lock.locked()), "jobs": jobs.recent()})

    @api.get("/runs/import-old/jobs/{jid}")
    def api_import_job(jid: str) -> Response:
        view = jobs.view(jid)
        if view is None:
            raise ApiError(404, "job", "No such import (the server keeps the last 20).")
        return reply({"job": view})
