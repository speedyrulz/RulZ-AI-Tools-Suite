"""The phase 2 routes of the new UI (docs/new-ui-contract.md, "Phase 2: Runs"): the run list, the run page's data, the
writes on a run and the queue, and the Settings page. api.mount calls register(); the helpers it owns (errors, the
JSON body, sending a file) are handed in so this module never imports api. Every handler that reads files or does
something is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from rulztrainer import clarity

from .answers import JSONResponse
from . import actions, runremove, runview, security, settings
from .common import as_dict
from .runs import Run
from .security import ApiError, is_local_viewer, local_only

ZIP_KINDS = ("loras", "logs", "probes", "samples")
COMPARE_MAX = 12  # runs one Compare page shows (and the scale route takes)


def clarity_records(run) -> list[dict]:
    """The probe rows of a run that carry clarity (clarity.py), for Compare: its status.json's probes with the sidecar's
    numbers merged in (a finished run measured later), else the record's raw probe rows (a run whose folder is gone).
    [] for a race (its configurations are runs of their own) and for a run that was never measured."""
    rec = run.record if isinstance(run.record, dict) else None
    raw = (rec or {}).get("probe_raw") if isinstance((rec or {}).get("probe_raw"), dict) else {}
    if raw.get("names") and not getattr(run, "subrun", False):
        return []
    try:
        folder = run.disk_folder()
        status = run.status() if folder is not None else None
    except Exception:  # noqa: BLE001  (a run whose files cannot be read: its record's numbers)
        folder = status = None
    if folder is not None and isinstance(status, dict) and (rec is None or clarity.record_holds(rec, status)):
        if (status.get("race") or {}).get("names") and not getattr(run, "subrun", False):
            return []  # (a race the record does not know yet: its configurations are runs of their own)
        probes = [p for p in status.get("probes") or [] if isinstance(p, dict)]
        merged = clarity.merged_records(folder, probes)
        if any(p.get("face_clarity") is not None or p.get("body_clarity") is not None for p in merged):
            return merged
    return [r for r in raw.get("records") or [] if isinstance(r, dict)]


def comparescale_answer(resolver, runs: str) -> dict:
    """GET /api/v1/compare/scale?runs=id1,id2,...: the likeness probe series of those runs rebuilt on one common scale
    (comparescale: the classic Compare on one scale). Ids only: each is resolved like any run id, so no path is ever
    read from the query. {"scale": the values used, "runs": {id: {"probes": {face, body, combined[, racers]}}} for
    the runs rebuilt, "own": [{"id", "label"}] the runs left on their own scale (no raw scores), "unknown": [ids no run
    answers to]}. 400 for no id or more than COMPARE_MAX."""
    from . import comparescale

    ids = list(dict.fromkeys(p.strip() for p in str(runs).split(",") if p.strip()))
    if not ids:
        raise ApiError(400, "bad_request", "Give the runs to compare: ?runs=id1,id2.")
    if len(ids) > COMPARE_MAX:
        raise ApiError(400, "bad_request", f"Compare takes at most {COMPARE_MAX} runs.")
    scale = comparescale.default_scale()
    out: dict = {}
    own: list[dict] = []
    unknown: list[str] = []
    sharp: dict[str, list] = {}
    for rid in ids:
        run = resolver.resolve_any(rid)  # (a race configuration: its own raw scores, subruns.py)
        if run is None:
            unknown.append(rid)
            continue
        found = clarity_records(run)
        if found:
            sharp[rid] = found
        rec = run.record
        series = None
        if rec is not None:
            try:
                (view,), left = comparescale.rescaled_runs([rec], scale)
                series = None if left else view["probes"]
            except (ValueError, TypeError, KeyError, ZeroDivisionError):  # an odd record: it stays on its own scale
                series = None
        if series is None:
            label = comparescale.history_label(rec) if rec is not None else str(run.summary().get("job") or rid)
            own.append({"id": rid, "label": label})
        else:
            out[rid] = {"probes": series}
    return {"scale": scale, "runs": out, "own": own, "unknown": unknown, "clarity": clarity_answer(sharp)}


def clarity_answer(per_run: dict) -> dict:
    """The clarity part of the Compare answers: {"runs": {id: {"face_clarity": [[step, index]], "body_clarity": [...],
    "clarity_area": {"face": [[step, area]], "body": [...]}}}, "soft": {kind: {"<step>": {id: percent below the
    crispest}}}, "mixed": {kind: [steps whose runs were measured at different areas: not comparable]}}. Only runs that
    have a measured value are in "runs"; "soft" and "mixed" look at steps two or more runs share."""
    runs = {}
    for rid, recs in per_run.items():
        series = clarity.series_of(recs)
        if series["face_clarity"] or series["body_clarity"]:
            runs[rid] = series
    sets = clarity.compare_sets({rid: per_run[rid] for rid in runs})
    return {"runs": runs, "soft": sets["soft"], "mixed": sets["mixed"]}


def register(api, ui, *, json_body, error, send_file, send_media, inline_types: dict, file_headers: dict,
             no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def get_run(run_id: str, allow_subrun: bool = False) -> Run:
        """The run, 404; a race configuration's id only where the route opts in (allow_subrun), else 409
        `race_config` (release 4e)."""
        return ui.resolver.get(run_id, allow_subrun=allow_subrun)

    def local_route(method: str, path: str) -> None:
        security.register_local_only(method, "/api/v1" + path)

    # ---- the list and the pages' data

    @api.get("/runs")
    def api_runs(request: Request) -> Response:
        return reply(ui.lister.build(local=is_local_viewer(request)))

    @api.get("/runs/{run_id}")
    def api_run(run_id: str) -> Response:
        run = get_run(run_id, allow_subrun=True)
        # (a race configuration does nothing of its own: no Run again, Continue or Queue again)
        acts = ui.lister.actions(None) if getattr(run, "subrun", False) else ui.lister.run_actions(run)
        return reply({**run.summary(), "canonical": run.canonical, "actions": acts})

    @api.get("/runs/{run_id}/race-configs")
    def api_run_race_configs(run_id: str) -> Response:
        """Release 4e: the race's configurations as Compare columns (subruns.race_configs_answer); 404 `not_race`
        for a run that is not a race."""
        from . import subruns

        run = get_run(run_id)
        facts = subruns.race_facts(run)
        if facts is None:
            raise ApiError(404, "not_race", "This run is not a race.")
        return reply(subruns.race_configs_answer(run, facts))

    @api.get("/compare/race-parts")
    def api_compare_race_parts(run: str = "") -> Response:
        """Release 4e: the parts of a Fleet split race (subruns.race_parts_answer); 404 `not_split` for a run that is
        not a part of one."""
        from . import subruns

        got = get_run(run.strip(), allow_subrun=True)
        got = getattr(got, "parent", got)  # (a configuration of a two-row part: its race is the part)
        answer = subruns.race_parts_answer(ui.resolver, got)
        if answer is None:
            raise ApiError(404, "not_split", "This run is not a part of a Fleet split race.")
        return reply(answer)

    @api.get("/runs/{run_id}/status")
    def api_run_status(run_id: str) -> Response:
        return reply(runview.status_answer(get_run(run_id, allow_subrun=True), hooks))

    @api.get("/runs/{run_id}/pictures")
    def api_run_pictures(run_id: str) -> Response:
        run = get_run(run_id, allow_subrun=True)
        rev = runview.images_rev(run, hooks)  # (taken before the read: a picture made meanwhile gives the topic another)
        return reply({**runview.pictures_answer(run, hooks), "images_rev": rev})

    @api.get("/runs/{run_id}/maps")
    def api_run_maps(run_id: str, step: int | None = None) -> Response:
        return reply(runview.maps_answer(get_run(run_id), step))

    @api.get("/runs/{run_id}/log")
    def api_run_log(run_id: str, lines: int = runview.LOG_DEFAULT) -> Response:
        return reply(runview.log_answer(get_run(run_id), hooks, lines))

    @api.get("/runs/{run_id}/saved")
    def api_run_saved(run_id: str, request: Request) -> Response:
        answer = runview.saved_answer(get_run(run_id, allow_subrun=True), hooks)
        # Send to RulZ Render: offered to a page on this PC only, and while the launcher's shortcut is there
        answer["send_studio"] = bool(answer.get("comfyui") and is_local_viewer(request)
                                     and getattr(hooks, "sendto", None) is not None and hooks.sendto.can_send())
        return reply(answer)

    @api.get("/runs/{run_id}/config")
    def api_run_config(run_id: str) -> Response:
        data = runview.config_answer(get_run(run_id, allow_subrun=True))
        if data is None:
            raise ApiError(404, "run", "This run has no settings here.")
        return reply(data)

    @api.get("/compare/scale")
    def api_compare_scale(runs: str = "") -> Response:
        return reply(comparescale_answer(ui.resolver, runs))

    @api.get("/runs/{run_id}/kept/{path:path}")
    def api_run_kept(run_id: str, path: str, request: Request) -> Response:
        run = ui.resolver.resolve_any(run_id)  # (a configuration: its own kept pictures only)
        f = run.open_kept(path) if run is not None else None
        if f is None:
            return error(404, "run", "No such file kept for this run.")
        media = inline_types.get(Path(f.name).suffix.lower())
        if media is None:
            return send_file(f.path, request, "application/octet-stream", file_headers, download=True)
        return send_media(f.path, request, media, None)  # (kept pictures are small copies already)

    def packed(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    def hook_file(call, *args):
        """A hook that answers like a route of webui: a FileResponse, or an HTTPException for a refusal."""
        try:
            return packed(call(*args))
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "status_code", None)
            if code in (404, 400):
                raise ApiError(404, "run", str(getattr(e, "detail", "") or "Nothing to send.")) from e
            raise ApiError(500, "export", f"Could not make the file: {getattr(e, 'detail', None) or e}") from e

    @api.get("/runs/{run_id}/zip/{kind}")
    def api_run_zip(run_id: str, kind: str) -> Response:
        run = get_run(run_id)
        folder = run.disk_folder()
        if kind not in ZIP_KINDS or folder is None or hooks.job_zip is None:
            raise ApiError(404, "run", "Nothing to pack.")
        return hook_file(hooks.job_zip, str(folder), kind)

    @api.get("/runs/{run_id}/likeness.xlsx")
    def api_run_likeness(run_id: str) -> Response:
        run = get_run(run_id)
        folder = run.disk_folder()
        if folder is not None and (Path(folder) / "likeness.jsonl").is_file() and hooks.likeness_xlsx is not None \
                and (run.live() or run.record is None or runview._holds(run, run.status() or {})):
            return hook_file(hooks.likeness_xlsx, str(folder))
        if run.record is not None and (run.record.get("probe_raw") or {}).get("records") \
                and hooks.history_xlsx is not None:
            return hook_file(hooks.history_xlsx, run.record["id"])
        raise ApiError(404, "run", "No likeness probes in this run.")

    # ---- writes on a run

    @api.post("/runs/{run_id}/stop")
    def api_run_stop(run_id: str) -> Response:
        return reply(actions.stop(get_run(run_id), hooks))

    @api.post("/runs/{run_id}/kill")
    def api_run_kill(run_id: str) -> Response:
        return reply(actions.kill(get_run(run_id), hooks))

    @api.post("/runs/{run_id}/save-now")
    def api_run_save_now(run_id: str) -> Response:
        return reply(actions.ask(get_run(run_id), hooks, "save"))

    @api.post("/runs/{run_id}/sample-now")
    def api_run_sample_now(run_id: str) -> Response:
        return reply(actions.ask(get_run(run_id), hooks, "sample"))

    @api.post("/runs/{run_id}/race/drop")
    def api_race_drop(run_id: str, body=Depends(json_body)) -> Response:
        return reply(actions.race_drop(get_run(run_id), hooks, as_dict(body).get("name")))

    @api.post("/runs/{run_id}/race/pick")
    def api_race_pick(run_id: str, body=Depends(json_body)) -> Response:
        return reply(actions.race_pick(get_run(run_id), hooks, as_dict(body).get("name")))

    @api.patch("/runs/{run_id}")
    def api_run_rename(run_id: str, body=Depends(json_body)) -> Response:
        return reply(actions.rename(get_run(run_id), ui.resolver, as_dict(body).get("label")))

    @api.post("/runs/remove-plan")
    def api_runs_remove_plan(body=Depends(json_body)) -> Response:
        """{"ids"}: what Remove with the files would do to each run (runremove.plan). Nothing is changed."""
        return reply(runremove.plan(ui.resolver, hooks, as_dict(body).get("ids"), actions.REMOVE_MAX))

    @api.post("/runs/remove")
    def api_runs_remove(body=Depends(json_body)) -> Response:
        b = as_dict(body)
        files = b.get("files", False)
        if not isinstance(files, bool):
            raise ApiError(400, "bad_request", "files: true or false.")
        if files:  # the job folders too, as the plan said (runremove.py)
            return reply(runremove.remove_with_files(ui.resolver, hooks, b.get("ids"), b.get("plan"),
                                                     actions.REMOVE_MAX))
        return reply(actions.remove(ui.resolver, b.get("ids")))

    @api.post("/runs/{run_id}/trim")
    def api_run_trim(run_id: str, body=Depends(json_body)) -> Response:
        b = as_dict(body)
        return reply(actions.trim(get_run(run_id), hooks, b.get("keep"), b.get("apply", False)))

    @api.post("/runs/{run_id}/report")
    def api_run_report(run_id: str) -> Response:
        return reply(actions.report(get_run(run_id), hooks))

    @api.post("/runs/{run_id}/clarity")
    def api_run_clarity(run_id: str) -> Response:
        return reply(actions.clarity(get_run(run_id), hooks))

    @api.post("/runs/{run_id}/comfyui")
    def api_run_comfyui(run_id: str, body=Depends(json_body)) -> Response:
        b = as_dict(body)
        return reply(actions.comfyui(get_run(run_id, allow_subrun=True), hooks, b.get("name"), b.get("how")))

    local_route("POST", "/runs/{run_id}/send-to-studio")

    @api.post("/runs/{run_id}/send-to-studio", dependencies=[Depends(local_only)])
    def api_run_send_to_studio(run_id: str, body=Depends(json_body)) -> Response:
        """Send to RulZ Render: the same copy as /comfyui ({name, how}, the same 409 `exists` and `comfyui_folder`), then
        the launcher is asked to open the copy in Studio. This PC only."""
        b = as_dict(body)
        return reply(actions.send_to_studio(get_run(run_id, allow_subrun=True), hooks, b.get("name"), b.get("how")))

    # ---- the queue

    @api.post("/queue/pause")
    def api_queue_pause(body=Depends(json_body)) -> Response:
        return reply(actions.queue_pause(hooks, as_dict(body).get("paused")))

    @api.post("/queue/clear")
    def api_queue_clear() -> Response:
        return reply(actions.queue_clear(hooks))

    @api.delete("/queue/{entry}")
    def api_queue_remove(entry: str) -> Response:
        return reply(actions.queue_remove(hooks, entry))

    @api.post("/queue/{entry}/move")
    def api_queue_move(entry: str, body=Depends(json_body)) -> Response:
        return reply(actions.queue_move(hooks, entry, as_dict(body).get("to")))

    # ---- settings

    @api.get("/settings")
    def api_settings(request: Request) -> Response:
        return reply(settings.overview(ui.lister, hooks, is_local_viewer(request)))

    @api.get("/settings/notify", dependencies=[Depends(local_only)])
    def api_notify_get() -> Response:
        return reply(settings.notify_get(hooks))

    @api.put("/settings/notify", dependencies=[Depends(local_only)])
    def api_notify_put(body=Depends(json_body)) -> Response:
        return reply(settings.notify_put(hooks, body))

    @api.post("/settings/notify/test", dependencies=[Depends(local_only)])
    def api_notify_test(body=Depends(json_body)) -> Response:
        return reply(settings.notify_test(hooks, as_dict(body).get("channel")))

    @api.put("/settings/after", dependencies=[Depends(local_only)])
    def api_after_put(body=Depends(json_body)) -> Response:
        return reply(settings.after_put(hooks, body))

    @api.post("/settings/after/cancel", dependencies=[Depends(local_only)])
    def api_after_cancel() -> Response:
        return reply(settings.after_cancel(hooks))

    @api.put("/settings/pc", dependencies=[Depends(local_only)])
    def api_pc_put(body=Depends(json_body)) -> Response:
        return reply(settings.pc_put(hooks, body))

    @api.post("/settings/pick-folder", dependencies=[Depends(local_only)])
    def api_pick_folder(body=Depends(json_body)) -> Response:
        return reply(settings.pick_folder(hooks, as_dict(body).get("initial")))

    for method, path in (("GET", "/settings/notify"), ("PUT", "/settings/notify"), ("POST", "/settings/notify/test"),
                         ("PUT", "/settings/after"), ("POST", "/settings/after/cancel"),
                         ("PUT", "/settings/pc"), ("POST", "/settings/pick-folder")):
        local_route(method, path)

    @api.get("/settings/comfyui")
    def api_comfy_get() -> Response:
        return reply(settings.comfy_get(hooks))

    @api.put("/settings/comfyui")
    def api_comfy_put(body=Depends(json_body)) -> Response:
        return reply(settings.comfy_put(hooks, body))

    @api.post("/settings/comfyui/detect")
    def api_comfy_detect() -> Response:
        return reply(settings.comfy_detect(hooks))

    @api.put("/settings/history")
    def api_history_put(body=Depends(json_body)) -> Response:
        return reply(settings.history_put(hooks, body))

    @api.post("/settings/history/resume")
    def api_history_resume() -> Response:
        return reply(settings.history_move("resume"))

    @api.post("/settings/history/cancel")
    def api_history_cancel() -> Response:
        return reply(settings.history_move("cancel"))

    @api.put("/settings/autostop")
    def api_autostop_put(body=Depends(json_body)) -> Response:
        return reply(settings.autostop_put(hooks, as_dict(body).get("armed")))

    @api.post("/settings/autostop/stop-now")
    def api_autostop_stop() -> Response:
        return reply(settings.autostop_stop_now(hooks))
