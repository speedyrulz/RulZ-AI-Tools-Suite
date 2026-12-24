"""Google Colab from the new UI's Train page (rulztrainer/colab.py does the work): pack the draft's run into a folder of
Google Drive, and copy a run the notebook saved there into this PC's output folder. api.mount calls register() before
its catch-all; a vast.ai instance gets none of it.

- GET /colab: {"folder", "on_drive", "drive_found", "notebook", "runs", "results", "task"}.
- POST /colab/preview {"id", "rev"}: what goes into the package; nothing is written.
- POST /colab/pack {"id", "rev", "folder", "choices"?: {"f0": "include" | "standard"}}: starts packing (202).
- GET /colab/task: the packing or copying that goes or ended last; POST /colab/cancel ends it.
- POST /colab/results {"folder"}: the runs saved in that folder; POST /colab/bring {"folder", "job"}: copies one (202).

Every route is for a browser on this PC only: they take and answer folders of this PC and write to them."""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends
from starlette.responses import Response

from .answers import JSONResponse
from .. import colab
from . import state as app_state
from .security import ApiError, local_only, register_local_only
from .sendroutes import dataset_view, file_view, is_zip, scrub

BASE = "/colab"
LABELS = {"include": "Put it in the package", "standard": "Use the standard file"}


def plan_view(config: dict, p, job: str) -> dict:
    files = []
    for i, e in enumerate(p.files):
        row = file_view(i, e)
        hows = ["include"] + (["standard"] if e.get("standard") else [])
        row["options"] = [{"key": h, "label": LABELS[h]} for h in hows]
        row["default"] = colab.default_choice(e)
        files.append(row)
    passwords = [scrub(d["name"], 200) for d in p.datasets if is_zip(d)]
    return {"job": scrub(job, 160), "datasets": [dataset_view(d) for d in p.datasets], "files": files,
            "changes": [{k: scrub(c.get(k), 300) for k in ("key", "old", "new", "reason")} for c in p.changes],
            "blockers": [{"key": scrub(b.get("key"), 80), "path": scrub(b.get("path"), 1000),
                          "reason": scrub(b.get("reason") or "A problem", 300)} for b in p.blockers],
            "notes": [scrub(n, 500) for n in p.notes], "warnings": colab.warnings(config, p), "zips": passwords,
            "datasets_bytes": sum(int(d["bytes"]) for d in p.datasets if not is_zip(d)),
            "resumable": colab.resumable(config), "can_pack": not p.blockers}


def register(api, ui, *, json_body, no_store: dict, task: colab.Task | None = None) -> None:
    hooks = ui.hooks
    if app_state.instance_view(hooks) is not None:
        return
    task = task or colab.TASK

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def app_root() -> Path:
        if hooks.app_root is not None:
            return Path(hooks.app_root)
        from .configfiles import APP_ROOT

        return APP_ROOT

    def fields(body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return body

    def folder_of(b: dict) -> Path:
        text = b.get("folder")
        if not isinstance(text, str) or len(text) > 1024 or "\x00" in text:
            raise ApiError(400, "bad_request", "folder: the path of a folder on this PC.")
        try:
            # the Browse button writes a folder inside the app's own one relative to it
            inside = app_root() / text if text and not Path(text).is_absolute() and ".." not in Path(text).parts else None
            return colab.check_folder(str(inside) if inside is not None and inside.is_dir() else text)
        except (colab.ColabError, OSError, RuntimeError) as e:
            raise ApiError(409, "folder", scrub(e, 400)) from None

    def draft_config(b: dict) -> tuple[dict, str]:
        i, rev = b.get("id"), b.get("rev")
        if not isinstance(i, str) or isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise ApiError(400, "bad_request", "id and rev: the draft the run was set up on.")
        make = getattr(ui, "draft", None)
        if make is None:
            raise ApiError(503, "draft", "The settings draft is not available here.")
        try:
            status, out = make().run_set_config_checked(i, rev)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            text = str(e) if isinstance(e, (TypeError, ValueError)) else type(e).__name__
            raise ApiError(400, "invalid", f"A setting is invalid: {scrub(text, 300)}") from None
        if status != 200:
            raise ApiError(409, "changed", "The draft changed since you looked: look at it again.")
        cfg, _emptied, run_as = out
        if (run_as or {}).get("mode") == "seeds":
            raise ApiError(409, "seeds", "Google Colab takes one run: set Run as to one run.")
        return cfg.to_dict(), str(getattr(cfg, "job_name", "") or "")

    def output() -> Path:
        return app_root() / "output"

    def look(folder: Path) -> dict:
        return {"folder": str(folder), "on_drive": colab.on_drive(folder), "runs": str(folder / "runs"),
                "results": colab.results(folder, output())}

    def route(method: str, path: str):
        register_local_only(method, "/api/v1" + path)
        return getattr(api, method.lower())(path, dependencies=[Depends(local_only)])

    @route("GET", BASE)
    def api_colab() -> Response:
        folder, _ = colab.default_folder(app_root())
        return reply({**look(folder), "drive_found": bool(colab.drive_folders()), "notebook": colab.NOTEBOOK,
                      "task": task.view()})

    @route("POST", BASE + "/preview")
    def api_preview(body=Depends(json_body)) -> Response:
        config, job = draft_config(fields(body))
        try:
            p = colab.plan(config, app_root())
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "plan", f"The run's files could not be looked at ({type(e).__name__}).") from None
        return reply(plan_view(config, p, job))

    @route("POST", BASE + "/pack")
    def api_pack(body=Depends(json_body)) -> Response:
        b = fields(body)
        choices = b.get("choices", {})
        if not isinstance(choices, dict) or not all(v in LABELS for v in choices.values()):
            raise ApiError(400, "bad_request", 'choices: {"f0": "include" | "standard", ...}.')
        folder = folder_of(b)
        config, job = draft_config(b)
        root, version = app_root(), str(getattr(hooks, "version", "") or "")

        def work(progress, cancel):
            made = colab.pack(config, root, folder, choices, version, progress=progress, cancel=cancel)
            colab.save_folder(folder)
            return {"job": made["job"], "path": made["path"], "bytes": made["bytes"],
                    "on_drive": colab.on_drive(folder)}
        if not task.start("pack", job, work):
            raise ApiError(409, "busy", "Another run is being packed or copied right now.")
        return reply(task.view(), 202)

    @route("GET", BASE + "/task")
    def api_task() -> Response:
        return reply(task.view())

    @route("POST", BASE + "/cancel")
    def api_cancel() -> Response:
        task.cancel()
        return reply(task.view())

    @route("POST", BASE + "/results")
    def api_results(body=Depends(json_body)) -> Response:
        return reply(look(folder_of(fields(body))))

    @route("POST", BASE + "/bring")
    def api_bring(body=Depends(json_body)) -> Response:
        b = fields(body)
        folder, job = folder_of(b), b.get("job")
        # only a run of the list: a name can never lead out of the folder
        row = next((r for r in colab.results(folder, output()) if r["job"] == job), None)
        if row is None:
            raise ApiError(404, "run", "There is no such run in that folder.")
        if row["blocked"]:
            raise ApiError(409, "taken", f"Another run on this PC is already called {scrub(job, 160)}.")

        def work(progress, cancel):
            dest = colab.bring_back(folder, row["job"], output(), progress=progress, cancel=cancel)
            return {"path": str(dest)}
        if not task.start("bring", row["job"], work):
            raise ApiError(409, "busy", "Another run is being packed or copied right now.")
        return reply(task.view(), 202)
