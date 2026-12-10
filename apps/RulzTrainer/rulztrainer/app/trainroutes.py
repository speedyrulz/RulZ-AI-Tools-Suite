"""The stage 3 routes of the new UI's Train page (docs/new-ui-contract.md, "What this machine offers" and "Config
files"): load, save and download a config, Reset, Undo, the classic page's settings each way, this machine's options
and the dataset list. api.mount calls register() before its catch-all; the helpers it owns are handed in, so this
module never imports api (nor webui: the classic logic comes through the hooks and rulztrainer/app/configfiles.py).

Every route is a plain def (the worker pool, never the event loop). A changing draft route carries {"id", "rev"}: a
pair that is not the draft's is 409 `rev` with the draft, decided under the draft's lock together with the change
(Draft.replace_checked and the other *_checked methods); the answer's issues are worked out after the lock is
released, as GET and PATCH do. A file is read (and a config parsed) before the lock is taken; the lines a Load
appends to its file are written after the draft took the config (a load that fails, or whose rev is stale, appends
nothing). Every path from the browser goes through configfiles.path_gate, the classic page's buttons too."""
from __future__ import annotations

import copy
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from rulztrainer.config import TrainConfig

from . import configfiles
from .security import ApiError

LOAD_BODY_MAX = 5 * 1024 * 1024  # bytes of draft/load's JSON body: an upload of 2,000,000 bytes, escaped, fits
NAME_MAX = 255  # characters of an upload's file name (a file name on every system the browser could pick it on)
RESET_WHAT = "Reset every setting to its default"
RESET_DONE = "Settings reset to their defaults"
CLASSIC_WHAT = "Brought the settings from the classic page"
TO_CLASSIC_DONE = "The classic page now holds these settings. Reload it if it is open."
NOTHING_TO_UNDO = "There is nothing to undo."
BOM = chr(0xFEFF)


def bad(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def text_field(body: dict, key: str, what: str, empty: bool = False) -> str:
    """body[key] as text a JSON answer can quote back (no lone surrogate), else 400."""
    value = body.get(key)
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise bad(what)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as e:
        raise bad(f"{key} is not valid text ({e.reason}).") from e
    return value


def ident(body, allowed: set) -> tuple[str, int]:
    """The body's {"id", "rev"} (the draft the person acted on); 400 for a body that is not an object, a key it does
    not take, or an id or rev of the wrong type (PATCH's texts)."""
    if not isinstance(body, dict):
        raise bad("The body must be a JSON object.")
    extra = sorted(set(body) - set(allowed) - {"id", "rev"})
    if extra:
        raise bad(f"The body does not take: {', '.join(extra)}.")
    ident_, rev = body.get("id"), body.get("rev")
    if not isinstance(ident_, str):
        raise bad("id is the id of the draft the change was made on (text).")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
        raise bad("rev is the rev of the draft the change was made on (a whole number, 0 or more).")
    return ident_, rev


def gate(kind: str, path: str) -> None:
    """configfiles.path_gate, its refusal as 400 with its code."""
    ok, code, text = configfiles.path_gate(kind, path)
    if not ok:
        raise ApiError(400, code or "path", text)


def attachment(name: str) -> str:
    """A Content-Disposition for a download named `name` (configfiles.config_file_name: no quote, backslash or control
    character): plain when it is ASCII, else as filename*=utf-8'' (RFC 6266) so the header stays Latin-1."""
    if name.isascii():
        return f'attachment; filename="{name}"'
    return f"attachment; filename*=utf-8''{quote(name)}"


class DiskMemo:
    """The summary's cache of what it reads from the disk (GET /draft/summary only: Start, Add to queue and the classic
    page read afresh): an answer is kept per (name, key) and given again while the key and each path's size and change
    time are the same (a folder: only its own entry, so the caller puts what it reads inside a folder in the key:
    webui.train_summary keys the dataset reads by every file's size and change time). The newest `limit` answers are
    kept."""

    def __init__(self, limit: int = 64):
        self.limit = limit
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def stamp(path: str) -> tuple:
        try:
            st = os.stat(path)
        except (OSError, ValueError):
            return (path, None, None)
        return (path, st.st_size, st.st_mtime_ns)

    def __call__(self, name: str, key, paths, compute):
        slot = (name, key)
        stamps = tuple(self.stamp(str(p)) for p in paths)
        with self._lock:
            kept = self._items.get(slot)
            if kept is not None and kept[0] == stamps:
                self._items.move_to_end(slot)
                return copy.deepcopy(kept[1])
        value = compute()
        with self._lock:
            self._items[slot] = (stamps, copy.deepcopy(value))
            self._items.move_to_end(slot)
            while len(self._items) > self.limit:
                self._items.popitem(last=False)
        return value


def register(api, ui, *, json_body, read_json, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def need(hook, what: str):
        if hook is None:
            raise ApiError(503, "unavailable", f"{what} is not available here.")
        return hook

    def app_root() -> Path:
        return Path(hooks.app_root) if hooks.app_root is not None else configfiles.APP_ROOT

    def guard(kind: str, path: str) -> None:
        """Hooks.config_path_guard on the file the path names (resolved as the read or write opens it: from the
        working folder); its refusal is 400 bad_request. No guard (production): nothing checked here."""
        if hooks.config_path_guard is None:
            return
        try:
            where = Path(path).resolve()
        except (OSError, ValueError) as e:
            raise bad(f"{path} is not a path a file can have.") from e
        refusal = hooks.config_path_guard(kind, where)
        if refusal:
            raise bad(refusal)

    async def load_body(request: Request):
        return await read_json(request, LOAD_BODY_MAX)

    # ---- config files
    @api.post("/draft/load")
    def api_draft_load(body=Depends(load_body)) -> Response:
        """{"id", "rev", "path"} or {"id", "rev", "name", "text"}: the classic Load (a file of this machine; the newer
        options a .yaml / .yml file lacks are appended after the draft took it) or the classic upload (never
        appended)."""
        i, rev = ident(body, {"path", "name", "text"})
        if "path" in body:
            if "name" in body or "text" in body:
                raise bad('Give either "path" or "name" and "text", not both.')
            path = text_field(body, "path", "path is the config file to load (text).").strip()
            gate("load", path)
            guard("load", path)
            kind, where, fail = "path", path, "Could not load config"
            try:
                cfg, missing, unknown = TrainConfig.load_report(path)
            except Exception as e:  # noqa: BLE001 - a file that cannot be read or is not a config: nothing changed
                raise ApiError(400, "config", f"{fail}: {e}") from e
        else:
            shape = 'An upload is {"name": <the file name>, "text": <its text>}.'
            name = text_field(body, "name", shape)
            if len(name) > NAME_MAX:
                raise bad(f"The file name is longer than {NAME_MAX} characters.")
            text = text_field(body, "text", shape, empty=True)
            if len(text.encode("utf-8")) > configfiles.UPLOAD_MAX:
                raise ApiError(413, "too_large", f"{name} is larger than {configfiles.UPLOAD_MAX:,} bytes.")
            text = text.removeprefix(BOM)  # (the classic page reads an upload as utf-8-sig)
            kind, where, fail = "upload", name, f"Could not load {name}"
            try:
                cfg, missing, unknown = TrainConfig.parse_report(text, name)
            except Exception as e:  # noqa: BLE001
                raise ApiError(400, "config", f"{fail}: {e}") from e
        try:
            status, out = ui.draft().replace_checked(i, rev, config=cfg, source="file" if kind == "path" else "upload",
                                                     name=where, what=f"Loaded {where}")
        except Exception as e:  # noqa: BLE001 - one the form cannot take: the draft as it was (replace rolled back)
            raise ApiError(400, "config", f"{fail}: {e}") from e
        if status != 200:
            return reply(out, status)
        done = configfiles.loaded_message(kind, where, cfg, missing, unknown,
                                          is_example=kind == "path" and bool(missing)
                                          and configfiles.is_repo_example(where, app_root()))
        return reply({"draft": out, "loaded": {k: done[k] for k in ("message", "appended", "defaults", "ignored",
                                                                     "note")}})

    @api.post("/draft/save")
    def api_draft_save(body=Depends(json_body)) -> Response:
        """{"id", "rev", "path", "replace"?}: the draft's settings written as YAML (path "": configs/<job>.yaml), as
        the classic Save: configs/example.yaml refused, then a name other than .yaml / .yml, then a file that is there
        (409 `exists` unless `replace`)."""
        i, rev = ident(body, {"path", "replace"})
        path = text_field(body, "path", "path is where to save (text; empty: configs/<job name>.yaml).",
                          empty=True) if "path" in body else ""
        replace = body.get("replace", False)
        if not isinstance(replace, bool):
            raise bad("replace is true or false.")
        try:
            status, cfg = ui.draft().config_checked(i, rev)
        except (TypeError, ValueError) as e:
            raise ApiError(400, "invalid", f"A setting is invalid: {e}") from e
        if status != 200:
            return reply(cfg, status)
        path = path.strip() or f"configs/{cfg.job_name}.yaml"
        try:  # (ValueError: a path no file can have, a NUL in it; the classic page's own checks are left as they are)
            example = configfiles.is_repo_example(path, app_root())
        except ValueError as e:
            raise ApiError(400, "save", str(e)) from e
        if example:
            raise ApiError(400, "example", configfiles.EXAMPLE_REFUSAL)
        gate("save", path)
        guard("save", path)
        try:
            done = configfiles.save_config(cfg, path, replace=replace)
        except (OSError, ValueError) as e:
            raise ApiError(400, "save", str(e)) from e
        if not done["ok"] and done["code"] == "exists":
            return reply({"error": "exists", "message": f"Replace {path}?",
                          "detail": f"{path} already exists. Saving replaces the settings in it with the ones on "
                                    "this page.", "path": path}, 409)
        if not done["ok"]:  # (path_gate above refused it already)
            raise ApiError(400, done["code"] or "save", done.get("message") or "")
        return reply({"saved": True, "path": path, "message": f"Saved {path}"})

    @api.get("/draft/config.yaml")
    def api_draft_yaml() -> Response:
        """The draft's settings as the classic Download gives them (named by the job)."""
        try:
            cfg = ui.draft().config()
        except (TypeError, ValueError) as e:
            raise ApiError(409, "invalid", f"A setting is invalid: {e}") from e
        return Response(cfg.to_yaml(), media_type="application/x-yaml",
                        headers={**no_store,
                                 "Content-Disposition": attachment(configfiles.config_file_name(cfg.job_name))})

    @api.post("/draft/reset")
    def api_draft_reset(body=Depends(json_body)) -> Response:
        """Every setting back to its default, the loaded config forgotten, every value the app's (one Undo)."""
        i, rev = ident(body, set())
        try:
            status, out = ui.draft().reset_checked(i, rev, RESET_WHAT)
        except ValueError as e:
            raise ApiError(409, "state", str(e)) from e
        if status != 200:
            return reply(out, status)
        return reply({"draft": out, "message": RESET_DONE})

    @api.post("/draft/undo")
    def api_draft_undo(body=Depends(json_body)) -> Response:
        """The draft as it was before the last whole replacement (one step)."""
        i, rev = ident(body, set())
        try:
            status, out = ui.draft().undo_checked(i, rev)
        except ValueError as e:  # ("The settings from before could not be put back: ...")
            raise ApiError(409, "state", str(e)) from e
        if status != 200:
            return reply(out, status)
        if out is None:
            raise ApiError(409, "state", NOTHING_TO_UNDO)
        return reply({"draft": out})

    # ---- the classic page's saved settings
    def classic_path() -> Path:
        return Path(need(hooks.classic_file, "The classic page's settings")())

    @api.post("/draft/from-classic")
    def api_draft_from_classic(body=Depends(json_body)) -> Response:
        """The classic page's saved settings (its values, its loaded config, the engine's state) into the draft; whose
        each value is as Draft.from_classic_checked decides (the classic file keeps no record of it)."""
        i, rev = ident(body, set())
        path = classic_path()
        if not path.is_file():
            raise ApiError(404, "classic", "The classic page has no saved settings yet: open it once.")
        try:
            state = configfiles.classic_to_draft(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            raise ApiError(400, "classic", f"The classic page's settings could not be read: {e}") from e
        try:
            status, out = ui.draft().from_classic_checked(i, rev, state, CLASSIC_WHAT)
        except ValueError as e:  # a state this version cannot put back: the draft as it was
            raise ApiError(400, "classic", f"The classic page's settings could not be put in: {e}") from e
        if status != 200:
            return reply(out, status)
        return reply({"draft": out})

    @api.post("/draft/to-classic")
    def api_draft_to_classic(body=Depends(json_body)) -> Response:
        """The draft written as the classic page's saved settings (its Wizard's set-up, goal and Advanced switch kept,
        no record of the Wizard's family values: the classic Wizard applies nothing on its reload)."""
        i, rev = ident(body, set())
        write = need(hooks.classic_write, "The classic page's settings")
        path = classic_path()
        status, state = ui.draft().state_checked(i, rev)
        if status != 200:
            return reply(state, status)
        try:
            existing = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except (OSError, ValueError):
            existing = None  # (a file that cannot be read: written anew, as the classic page itself would)
        if not write(configfiles.classic_text(state, existing)):
            raise ApiError(409, "save", "The classic page's settings file could not be written; try again.")
        return reply({"message": TO_CLASSIC_DONE})

    # ---- what this machine offers
    @api.get("/train/options")
    def api_train_options() -> Response:
        gpus = list(hooks.gpus()) if hooks.gpus is not None else []
        return reply(need(hooks.train_options, "This machine's options")(gpus))

    def draft_rows() -> tuple[list[str], dict[str, str]]:
        """The draft's dataset rows: (their folders, {folder: control folder} for the rows that have one, as the
        classic picker's control_dirs gives them)."""
        rows = [r for r in ui.draft().whole_state()["form"].get("datasets") or []
                if isinstance(r, dict) and str(r.get("path") or "").strip()]
        cdirs = {str(r["path"]): str(r.get("control_dir") or "").strip() for r in rows}
        return [str(r["path"]) for r in rows], {k: v for k, v in cdirs.items() if v}

    @api.get("/train/datasets")
    def api_train_datasets() -> Response:
        """The dataset folders the classic picker lists (the draft's own rows with them), with their counts."""
        listing = need(hooks.dataset_list, "The dataset list")
        return reply({"datasets": listing(*draft_rows())})

    @api.post("/train/datasets")
    def api_train_add_dataset(body=Depends(json_body)) -> Response:
        """{"path"}: a folder that is there, added to the list (the "add a folder" buttons' work once a folder is
        picked); 400 `dataset` with the classic text."""
        add = need(hooks.add_dataset_folder, "Adding a dataset folder")
        listing = need(hooks.dataset_list, "The dataset list")
        if not isinstance(body, dict) or set(body) != {"path"}:
            raise bad('The body is {"path": <a folder>}.')
        path = text_field(body, "path", 'The body is {"path": <a folder>}.').strip()
        gate("dataset", path)
        ok, why, rel = add(path)
        if not ok:
            raise ApiError(400, "dataset", why)
        return reply({"added": rel, "datasets": listing(*draft_rows())})

    # ---- stage 3b: the summary, Start and Add to queue
    memo = DiskMemo()

    def gpu_count() -> int:
        return max(1, len(list(hooks.gpus()))) if hooks.gpus is not None else 1

    @api.get("/draft/summary")
    def api_draft_summary() -> Response:
        """What the right-hand panel shows: the classic review's rows, the notes, the issues (what blocks first), the
        owner's changes, whether Start and Add to queue can go, and the line on what only the click checks. Worked out
        on a copy of the config, outside the draft's lock; the disk reads cached (DiskMemo), the job and queue state
        read every time. Never a 500: what goes wrong while working it out is itself the blocking issue."""
        summarize = need(hooks.train_summary, "The summary")
        draft = ui.draft()
        try:
            st = draft.summary_state()
        except Exception as e:  # noqa: BLE001 - the draft's state not read (the form, what is shown): it blocks
            st = {"id": draft.id, "rev": draft.rev, "changes": [], "config": None,
                  "invalid": f"The summary could not be worked out: {type(e).__name__}: {e}"}
        base = {"id": st["id"], "rev": st["rev"], "changes": st["changes"]}

        def blocked(text: str) -> Response:
            return reply({**base, "rows": [], "notes": {"steps": "", "race": "", "noise": ""},
                          "issues": [{"level": "error", "message": text, "blocks": ["start", "queue"]}],
                          "start": {"can": False, "why": text}, "queue": {"can": False, "why": text}, "later": ""})

        if st["config"] is None:  # what the classic Start refuses first: "A setting is invalid: ..."
            return blocked(st["invalid"])
        try:
            found = summarize(st["config"], gpu_count(), memo)
        except Exception as e:  # noqa: BLE001 - whatever goes wrong while checking is itself the issue
            return blocked(f"The summary could not be worked out: {type(e).__name__}: {e}")
        return reply({**base, **found})

    def run_config(body) -> tuple[int, object]:
        """The body's {"id", "rev"} checked under the draft's lock with the config read in the same request: (200,
        (config, the emptied boxes' notice list)) or (409, the rev answer); 400 `invalid` when the form cannot be
        read."""
        i, rev = ident(body, set())
        try:
            status, out = ui.draft().run_config_checked(i, rev)
        except Exception as e:  # noqa: BLE001 - what the classic page refuses on Start: "A setting is invalid"
            text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
            raise ApiError(400, "invalid", f"A setting is invalid: {text}") from e
        if status != 200:
            return status, out
        cfg, emptied = out
        notice = hooks.emptied_notice(cfg, emptied) if hooks.emptied_notice is not None and emptied else ""
        return 200, (cfg, [{"level": "warning", "message": notice}] if notice else [])

    def refused(message: str) -> ApiError:
        return ApiError(409, "refused", message)

    def broke(e: Exception) -> str:
        return str(e) if isinstance(e, (OSError, TypeError, ValueError)) else f"{type(e).__name__}: {e}"

    @api.post("/draft/start")
    def api_draft_start(body=Depends(json_body)) -> Response:
        """{"id", "rev"}: blocking's Start list, then the classic Start (start_training's checks once more under the
        start lock, then the run). {"started": true, "run": <run id>, "message", "notices"}; 409 `refused` with the
        classic text, or "Not started: <what failed>" when the start itself raised (a folder or file that cannot be
        written, the process not started). Once the process runs the answer is "started", whatever fails after it
        (recording the job, working out the run id: "run" null and a notice)."""
        check = need(hooks.blocking, "Starting a run")
        start = need(hooks.start_run, "Starting a run")
        status, out = run_config(body)
        if status != 200:
            return reply(out, status)
        cfg, notices = out
        found = check(cfg)
        if found["start"]:
            raise refused(found["start"][0])
        try:
            done = start(cfg)
        except Exception as e:  # noqa: BLE001 - the start broke before the run went: say why, as a refusal
            raise refused(f"Not started: {broke(e)}") from e
        if not done["ok"]:
            raise refused(done["message"])
        notices = list(notices)
        if done.get("notice"):
            notices.append({"level": "warning", "message": done["notice"]})
        run, why = None, ""
        try:
            run = ui.resolver.local_id(done["job_dir"]) if done.get("job_dir") is not None else None
        except Exception as e:  # noqa: BLE001 - the run is going: no id is a notice, not an error
            why = f": {type(e).__name__}: {e}"
        if run is None and not done.get("notice"):
            notices.append({"level": "warning", "message": f"The run started, but its id could not be worked out"
                                                           f"{why or '.'}"})
        return reply({"started": True, "run": run, "message": done["message"], "notices": notices})

    @api.post("/draft/queue")
    def api_draft_queue(body=Depends(json_body)) -> Response:
        """{"id", "rev"}: blocking's Add to queue list, then the classic Add to queue (its checks and the add under the
        start lock and the queue's lock). {"queued": true, "entry": "queue:<id>", "message", "notices"}; 409 `refused`
        with the classic text, or "Not queued: <what failed>" when the add itself raised (the queue file not
        written)."""
        check = need(hooks.blocking, "Adding to the queue")
        add = need(hooks.queue_add, "Adding to the queue")
        status, out = run_config(body)
        if status != 200:
            return reply(out, status)
        cfg, notices = out
        found = check(cfg)
        if found["queue"]:
            raise refused(found["queue"][0])
        try:
            done = add(cfg)
        except Exception as e:  # noqa: BLE001 - the add broke: say why, as a refusal
            raise refused(f"Not queued: {broke(e)}") from e
        if not done["ok"]:
            raise refused(done["message"])
        if done.get("notice"):  # (the entry is written: what failed after it is a notice)
            notices = [*notices, {"level": "warning", "message": done["notice"]}]
        return reply({"queued": True, "entry": f"queue:{done['entry']['id']}", "message": done["message"],
                      "notices": notices})
