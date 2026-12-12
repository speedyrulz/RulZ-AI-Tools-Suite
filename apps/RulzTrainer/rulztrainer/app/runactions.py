"""The stage 3c routes of the new UI (docs/new-ui-contract.md, "From an old run"): a run's settings into the draft (Run
again, Continue) and Queue again on this PC's queue. api.mount calls register() before its catch-all. The classic
logic comes through the hooks (webui.run_again_config, webui.continue_here_config, webui.queue_again_here: the
functions the classic History and Fleet buttons call too); this module never imports webui. Every route is a plain
def (the worker pool, never the event loop); the token applies as to every changing route, and none is local-only.

What each run offers (the `actions` of a run row and of GET /runs/{id}) is RunLister.actions / run_actions."""
from __future__ import annotations

from fastapi import Depends
from starlette.responses import JSONResponse, Response

from . import trainroutes
from .runs import Run
from .security import ApiError

NO_SETTINGS = "This run has no settings on record."  # (webui.NO_SETTINGS, the classic text)
NO_STATE = "This run has no training state downloaded here."  # (the classic Continue dialog's text)
NO_RUN = "No such run."
MODES = ("again", "continue")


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

    @api.post("/runs/queue-again")
    def api_runs_queue_again(body=Depends(json_body)) -> Response:
        """{"ids": [run ids], "seeds": "", "experiment": ""}: the classic Queue again on this PC's queue (each run's
        recorded settings, one entry per seed, tagged with the experiment), its adds through the classic Add to queue
        (the name check and the add under the start lock and the queue's lock). {"queued": n, "refused": [{"id",
        "message"}], "message": the classic notice}; 400 for a body or Seeds text that is not one."""
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        extra = sorted(set(body) - {"ids", "seeds", "experiment"})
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
        add = need(hooks.queue_again, "Queue again")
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
        try:
            done = add(picked, records(), seeds, experiment, before=before)
        except ValueError as e:
            if getattr(e, "code", None) != "seeds":  # (anything else, maybe after some runs were queued: the
                raise  # server's own error, never a 400 that says the body was wrong)
            raise bad(getattr(e, "message", None) or str(e)) from e  # (the Seeds text: parse_again_seeds's words)
        refused = [{"id": key if isinstance(key, str) else of.get(id(key)), "message": text}
                   for key, text in done["refused"]]
        return reply({"queued": done["queued"], "refused": refused, "message": done["message"]})
