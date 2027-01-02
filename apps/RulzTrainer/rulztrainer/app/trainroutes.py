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
from starlette.responses import Response

from rulztrainer.config import TrainConfig
from rulztrainer.triggers import run_trigger

from .answers import JSONResponse
from . import configfiles, estimates, recipes, schema
from . import draft as drafts
from . import seeds as S
from . import guide as G
from .security import ApiError

LOAD_BODY_MAX = 5 * 1024 * 1024  # bytes of draft/load's JSON body: an upload of 2,000,000 bytes, escaped, fits
NAME_MAX = 255  # characters of an upload's file name (a file name on every system the browser could pick it on)
RESET_WHAT = "Reset every setting to its default"
RESET_DONE = "Settings reset to their defaults"
CLASSIC_WHAT = "Brought the settings from the classic page"
TO_CLASSIC_DONE = "The classic page now holds these settings. Reload it if it is open."
TO_CLASSIC_SEEDS = " The several seeds stay in the new UI: the classic page runs one run."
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
        run_as, run_note = dict(S.ONE), ""  # (an upload has no run-set file: one run)
        if "path" in body:
            if "name" in body or "text" in body:
                raise bad('Give either "path" or "name" and "text", not both.')
            path = text_field(body, "path", "path is the config file to load (text).").strip()
            gate("load", path)
            guard("load", path)
            kind, where, fail = "path", path, "Could not load config"
            try:
                cfg, missing, unknown = TrainConfig.load_report(path)
            except FileNotFoundError as e:
                raise ApiError(400, "config", f"There is no file {path}. Check the path, or pick one from the "
                                              "list.") from e
            except Exception as e:  # noqa: BLE001 - a file that cannot be read or is not a config: nothing changed
                raise ApiError(400, "config", f"{fail}: {e}") from e
            run_as, run_note = configfiles.read_run_set(path)  # (the run-set file beside it: part of this one Load)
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
                                                     name=where, what=f"Loaded {where}", run_as=run_as,
                                                     run_as_notice=run_note)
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
            status, got = ui.draft().config_run_as_checked(i, rev)
        except (TypeError, ValueError) as e:
            raise ApiError(400, "invalid", f"A setting is invalid: {e}") from e
        if status != 200:
            return reply(got, status)
        cfg, run_as = got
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
        out = {"saved": True, "path": path, "message": f"Saved {path}"}
        # the run-set file beside it follows the draft's run set, only now that the config is written (a refused or
        # cancelled save touched nothing); what goes wrong with it is a notice, the config is saved
        # (release 3b: the seeds box holds any text; text that does not parse writes no file and leaves one beside it
        # as it is)
        note = ""
        if run_as.get("mode") == "seeds":
            try:
                S.parse_again_seeds(run_as.get("seeds") or "")
            except ValueError:
                note = "The seeds text does not parse, so no run-set file was written."
                if configfiles.run_set_path(path).is_file():
                    note += (f" The run-set file already beside it ({configfiles.run_set_path(path).name}) was left as"
                             " it is: Load brings back its seeds.")
        if not note:
            note = configfiles.write_run_set(path, run_as)
        if note:
            out["notice"] = note
        return reply(out)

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
        several = (state.get("run_as") or {}).get("mode") == "seeds"
        return reply({"message": TO_CLASSIC_DONE + (TO_CLASSIC_SEEDS if several else "")})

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
        found = dict(found)
        run_as = st.get("run_as") or S.ONE
        try:  # release 3b: what stops a run set joins the issues and blocks Start and Add to queue
            problems = S.set_problems(st["config"].to_dict(), run_as)
        except Exception as e:  # noqa: BLE001
            problems = [f"The run set could not be checked: {type(e).__name__}: {e}"]
        if problems:
            found["issues"] = [{"level": "error", "message": m, "blocks": ["start", "queue"]} for m in problems] \
                + list(found.get("issues") or [])
            found["start"] = {"can": False, "why": problems[0]}
            found["queue"] = {"can": False, "why": problems[0]}
        return reply({**base, **found})

    @api.get("/train/conflicts")
    def api_train_conflicts(request: Request) -> Response:
        """?id=&rev=: which controls and choices of the draft cannot be picked now, and why: {"id", "rev", "conflicts":
        {<key>: {"kind", "by", "by_label", "text", "why"}}, "option_conflicts": {<key>: [{"value", ...the same}]}}
        (rulztrainer/app/conflicts.py), with "pending": true and both maps empty while a model layout the checks need is
        still being built (ask again). Worked out on scratch forms outside the draft's lock, once per settled rev; 409 `rev`
        with the draft when (id, rev) is not the draft's, 400 for a missing or malformed id or rev. Never a 500: what
        goes wrong while working it out leaves that item open."""
        query = request.query_params
        ident_, rev = query.get("id"), query.get("rev")
        if not ident_ or rev is None or not (rev.isascii() and rev.isdigit() and len(rev) <= 18):
            # ("²".isdigit() is True, and int() refuses a text of thousands of digits)
            raise bad("id is the draft's id and rev its rev (a whole number, 0 or more), both in the query.")
        status, out = ui.draft().conflicts_checked(ident_, int(rev))
        return reply(out, status)

    def run_config(body, sets: bool = False) -> tuple[int, object]:
        """The body's {"id", "rev"} checked under the draft's lock with the config read in the same request: (200,
        (config, the emptied boxes' notice list)) or (409, the rev answer); 400 `invalid` when the form cannot be
        read. With `sets`, (config, notices, run_as): the draft's run set read in the same hold of the lock."""
        i, rev = ident(body, set())
        try:
            status, out = (ui.draft().run_set_config_checked if sets else ui.draft().run_config_checked)(i, rev)
        except Exception as e:  # noqa: BLE001 - what the classic page refuses on Start: "A setting is invalid"
            text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
            raise ApiError(400, "invalid", f"A setting is invalid: {text}") from e
        if status != 200:
            return status, out
        cfg, emptied = out[0], out[1]
        notice = hooks.emptied_notice(cfg, emptied) if hooks.emptied_notice is not None and emptied else ""
        notes = [{"level": "warning", "message": notice}] if notice else []
        return 200, (cfg, notes, out[2]) if sets else (cfg, notes)

    def seeds_gate(cfg, run_as: dict) -> str | None:
        """The text for a refused run set (a race, a resume state, bad seeds), None when it can go. One run: None."""
        problems = S.set_problems(cfg.to_dict(), run_as)
        return problems[0] if problems else None

    def refused(message: str) -> ApiError:
        return ApiError(409, "refused", message)

    def broke(e: Exception) -> str:
        return str(e) if isinstance(e, (OSError, TypeError, ValueError)) else f"{type(e).__name__}: {e}"

    def noise_config(body) -> tuple[int, object]:
        """run_config for the noise check's one-off Start (plan A9): the config read with noise_run on, the draft left
        as it is; 409 `refused` where the classic page hides the noise check or no LoRA file is listed."""
        i, rev = ident(body, {"noise_check"})
        try:
            status, out = ui.draft().noise_config_checked(i, rev)
        except drafts.NoiseRefused as e:
            raise refused(str(e)) from e
        except Exception as e:  # noqa: BLE001 - what the classic page refuses on Start: "A setting is invalid"
            text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
            raise ApiError(400, "invalid", f"A setting is invalid: {text}") from e
        if status != 200:
            return status, out
        cfg, emptied = out
        notice = hooks.emptied_notice(cfg, emptied) if hooks.emptied_notice is not None and emptied else ""
        return 200, (cfg, [{"level": "warning", "message": notice}] if notice else [])

    @api.post("/draft/start")
    def api_draft_start(body=Depends(json_body)) -> Response:
        """{"id", "rev", "noise_check"?}: blocking's Start list, then the classic Start (start_training's checks once
        more under the start lock, then the run). {"started": true, "run": <run id>, "message", "notices"}; 409
        `refused` with the classic text, or "Not started: <what failed>" when the start itself raised (a folder or file
        that cannot be written, the process not started). Once the process runs the answer is "started", whatever
        fails after it (recording the job, working out the run id: "run" null and a notice). With "noise_check": true
        the run is the probe noise check of the listed LoRA files (noise_run on for this Start only)."""
        check = need(hooks.blocking, "Starting a run")
        start = need(hooks.start_run, "Starting a run")
        noise = False
        if isinstance(body, dict) and "noise_check" in body:
            if not isinstance(body["noise_check"], bool):
                raise bad("noise_check is true or false.")
            noise = body["noise_check"]
            status, out = noise_config(body) if noise else run_config(
                {k: v for k, v in body.items() if k != "noise_check"}, sets=True)
        else:
            status, out = run_config(body, sets=True)
        if status != 200:
            return reply(out, status)
        run_as = dict(S.ONE) if noise else out[2]  # (the noise check is one run whatever the set says)
        cfg, notices = out[0], out[1]
        several = run_as.get("mode") == "seeds"
        if several:  # release 3b: the whole set, all or nothing (webui.start_run_set)
            set_start = need(hooks.start_run_set, "Starting a run set")
            why = seeds_gate(cfg, run_as)
            if why:
                raise refused(why)
            try:
                done = set_start(cfg, run_as.get("seeds") or "", check=check)
            except Exception as e:  # noqa: BLE001 - the set broke: nothing is kept (start_run_set takes the queued back)
                raise refused(f"Not started: {broke(e)}") from e
            if not done["ok"]:
                raise refused(done["message"])
        else:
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
        out = {"started": True, "run": run, "message": done["message"], "notices": notices}
        if several:
            out["queued"] = [f"queue:{e['id']}" for e in done.get("entries") or []]
        return reply(out)

    @api.post("/draft/queue")
    def api_draft_queue(body=Depends(json_body)) -> Response:
        """{"id", "rev"}: blocking's Add to queue list, then the classic Add to queue (its checks and the add under the
        start lock and the queue's lock). {"queued": true, "entry": "queue:<id>", "message", "notices"}; 409 `refused`
        with the classic text, or "Not queued: <what failed>" when the add itself raised (the queue file not
        written)."""
        check = need(hooks.blocking, "Adding to the queue")
        add = need(hooks.queue_add, "Adding to the queue")
        status, out = run_config(body, sets=True)
        if status != 200:
            return reply(out, status)
        cfg, notices, run_as = out
        if run_as.get("mode") == "seeds":  # release 3b: every run of the set, in order, all or nothing
            set_queue = need(hooks.queue_run_set, "Adding a run set to the queue")
            why = seeds_gate(cfg, run_as)
            if why:
                raise refused(why)
            try:
                done = set_queue(cfg, run_as.get("seeds") or "", check=check)
            except Exception as e:  # noqa: BLE001
                raise refused(f"Not queued: {broke(e)}") from e
            if not done["ok"]:
                raise refused(done["message"])
            ents = [f"queue:{e['id']}" for e in done["entries"]]
            return reply({"queued": True, "entry": ents[0] if ents else None, "entries": ents,
                          "message": done["message"], "notices": notices})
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

    # ---- release 3b: the estimates (Run as is two keys of PATCH /draft: run_as_mode, run_as_seeds)
    estimator = estimates.Estimator()

    @api.get("/draft/estimates")
    def api_draft_estimates() -> Response:
        """Three rough lines for the summary: {"id", "rev", "vram", "time", "disk"}, each {"text", "level": "ok" |
        "warn" | "unknown", "basis"}. Worked out outside the draft's lock from the history, this PC's GPU rows and the
        drive's free space; time and disk cover the whole run set. Never a 500: a line that cannot be worked out says
        so (unknown)."""
        draft = ui.draft()
        try:
            st = draft.estimate_state()
        except Exception as e:  # noqa: BLE001
            st = {"id": draft.id, "rev": draft.rev, "config": None, "run_as": dict(S.ONE),
                  "invalid": f"The estimates could not be worked out: {type(e).__name__}: {e}"}
        base = {"id": st["id"], "rev": st["rev"]}
        if st["config"] is None:
            why = estimates.line(st["invalid"], "unknown", "")
            return reply({**base, "vram": why, "time": why, "disk": why})
        index = None
        try:
            index = ui.resolver.history_index()  # (the same object while the history files are unchanged)
            records = index.records
        except Exception:  # noqa: BLE001 - no history: the lines say no run is like this one
            records = []
        try:
            rows = hooks.gpu_stats() if hooks.gpu_stats is not None else []
        except Exception:  # noqa: BLE001
            rows = []
        got = estimator.estimate(st["config"], st["run_as"], records=records, job_dir_of=hooks.history_job_dir,
                                 gpu_rows=rows, history_key=index)
        return reply({**base, **got})

    # ---- release 3a: the Guided view (the Guide over the draft) and recipes
    def guided(call) -> Response:
        """A Guide request's answer: the draft (200), the rev answer (409 `rev`), 409 with the refusal's code, 500
        `draft` when it raised while writing (the draft put back)."""
        try:
            status, out = call()
        except drafts.GuideRefused as e:
            return reply({"error": e.code, "message": e.message, "keys": e.keys}, 409)
        except drafts.GuideFailed as e:
            return reply({"error": "draft", "message": str(e)}, 500)
        if status != 200:
            return reply(out, status)
        return reply({"draft": out})

    def choice(body: dict, key: str, allowed, what: str):
        value = body.get(key)
        if not isinstance(value, str) or value not in allowed:
            raise bad(f"{key} is one of: {', '.join(allowed)} ({what}).")
        return value

    @api.post("/draft/guide/setup")
    def api_guide_setup(body=Depends(json_body)) -> Response:
        """{"id", "rev", "goal", "focus"?}: the set-up for the goal (not set up yet: the classic first set-up, which
        keeps a form that has the Identity preset; set up: the goal's recommended setup over the keys it writes, whoever
        set them, as Reset), then the focus (character only). One Undo."""
        i, rev = ident(body, {"goal", "focus"})
        goal = choice(body, "goal", drafts.GOALS, "the goal")
        focus = choice(body, "focus", drafts.FOCUSES, "the focus") if body.get("focus") is not None else None
        title = G.WIZARD_GOALS[goal][1]
        return guided(lambda: ui.draft().guide_setup_checked(i, rev, goal, focus, what=f"Set up: {title}"))

    @api.post("/draft/guide/focus")
    def api_guide_focus(body=Depends(json_body)) -> Response:
        """{"id", "rev", "focus"}: one of the five focuses; 409 `not_set_up` / `goal` when the draft is not set up or
        not for a character. One Undo."""
        i, rev = ident(body, {"focus"})
        focus = choice(body, "focus", drafts.FOCUSES, "the focus")
        return guided(lambda: ui.draft().guide_focus_checked(i, rev, focus))

    @api.post("/draft/guide/use")
    def api_guide_use(body=Depends(json_body)) -> Response:
        """{"id", "rev", "keys": [...]}: each key's recommendation taken (the classic Use, or an Apply recommended
        bar for several), one Undo; 409 `no_offer` (with "keys") when a key has no recommendation now."""
        i, rev = ident(body, {"keys"})
        keys = body.get("keys")
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
            raise bad("keys is a list of one or more setting keys.")
        return guided(lambda: ui.draft().guide_use_checked(i, rev, list(dict.fromkeys(keys))))

    @api.post("/draft/guide/extras")
    def api_guide_extras(body=Depends(json_body)) -> Response:
        """{"id", "rev", "yes"}: the Extras page's answer (no: every extra off, whoever set it; one Undo)."""
        i, rev = ident(body, {"yes"})
        if not isinstance(body.get("yes"), bool):
            raise bad("yes is true or false.")
        return guided(lambda: ui.draft().guide_extras_checked(i, rev, body["yes"]))

    @api.post("/draft/guide/refresh")
    def api_guide_refresh(body=Depends(json_body)) -> Response:
        """{"id", "rev"}: this machine's GPU rows and the ticked folders' scan read again (a new scan after the set-up
        applies its steps, resolutions and look warm-up over the app's values; new GPU rows are offers only)."""
        i, rev = ident(body, set())
        return guided(lambda: ui.draft().guide_refresh_checked(i, rev))

    def recipe_refused(e: recipes.RecipeError) -> ApiError:
        status = {"exists": 409, "not_found": 404}.get(e.code, 400)
        return ApiError(status, e.code, e.message)

    def bound() -> frozenset:
        return recipes.run_bound({k: c.get("kind") for k, c in schema.controls().items()})

    @api.get("/recipes")
    def api_recipes() -> Response:
        return reply(recipes.listing())

    @api.post("/recipes")
    def api_recipe_save(body=Depends(json_body)) -> Response:
        """{"name", "replace"?, "id"?, "rev"?}: the draft's settings saved as a recipe (its differences from a fresh
        draft, less the run-bound keys); 409 `exists` unless `replace`; with id and rev, 409 `rev` when the draft
        changed."""
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        extra = sorted(set(body) - {"name", "replace", "id", "rev"})
        if extra:
            raise bad(f"The body does not take: {', '.join(extra)}.")
        name = text_field(body, "name", "name is the recipe's name (text).")
        replace = body.get("replace", False)
        if not isinstance(replace, bool):
            raise bad("replace is true or false.")
        i = rev = None
        if "id" in body or "rev" in body:
            i, rev = ident({k: body.get(k) for k in ("id", "rev")}, set())
        try:
            recipes.slug_of(name)
        except recipes.RecipeError as e:
            raise recipe_refused(e) from e
        status, out = ui.draft().recipe_values(i, rev)
        if status != 200:
            return reply(out, status)
        values, fresh = out
        try:
            saved = recipes.save(name, recipes.settings_of(values, fresh, bound()), replace=replace,
                                 word=run_trigger(values))
        except recipes.RecipeError as e:
            raise recipe_refused(e) from e
        except OSError as e:
            raise ApiError(400, "save", f"The recipe could not be saved: {e}") from e
        return reply({"recipe": saved, "message": f"Saved the recipe {saved['name']}"})

    @api.post("/draft/recipe/apply")
    def api_recipe_apply(body=Depends(json_body)) -> Response:
        """{"id", "rev", "recipe"}: a built-in recipe (a goal: its set-up, Reset over the keys it writes) or one of the
        owner's (its settings in place of the draft's, the run-bound keys kept, the rest the app's values; the
        recipe's values the owner's). One Undo."""
        i, rev = ident(body, {"recipe"})
        rid = body.get("recipe")
        if not isinstance(rid, str) or not rid:
            raise bad("recipe is a recipe's id (text).")
        if rid in recipes.BUILTIN:
            title = G.WIZARD_GOALS[rid][1]
            return guided(lambda: ui.draft().guide_setup_checked(i, rev, rid, None, what=f"Recipe: {title}",
                                                                 builtin=True))
        try:
            r = recipes.read(rid)
        except recipes.RecipeError as e:
            raise recipe_refused(e) from e
        try:
            settings, unsure = recipes.for_next_run(r)
            status, out = ui.draft().apply_recipe_checked(i, rev, settings, set(bound()), r["name"],
                                                          f"Recipe: {r['name']}", unsure)
        except ValueError as e:
            raise ApiError(400, "recipe", f"The recipe could not be applied: {e}") from e
        if status != 200:
            return reply(out, status)
        return reply({"draft": out})

    @api.delete("/recipes/{rid}")
    def api_recipe_delete(rid: str) -> Response:
        try:
            recipes.delete(rid)
        except recipes.RecipeError as e:
            raise recipe_refused(e) from e
        except OSError as e:
            raise ApiError(400, "delete", f"The recipe could not be deleted: {e}") from e
        return reply({"deleted": rid})
