"""What the new UI's buttons do on a run, the queue and the settings (docs/new-ui-contract.md, "Phase 2: Runs"). Each
function checks the state on the server first and raises ApiError(409, "state", ...) when the action does not fit; the
real work is webui's own functions through `Hooks`. They block (disk, processes): call them off the event loop."""
from __future__ import annotations

import contextlib
from pathlib import Path

from .. import livereq
from .runs import SALAD_KEY, Resolver, Run
from .security import ApiError
from .state import Hooks

LABEL_MAX = 200
KEEP_MAX = 10000


def state_error(message: str) -> ApiError:
    return ApiError(409, "state", message)


def bad(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def _need(fn, what: str):
    if fn is None:
        raise ApiError(503, "unavailable", f"{what} is not available in this server.")
    return fn


def _live_run(run: Run, what: str) -> None:
    if not run.live():
        raise state_error(f"{what}: this run is not running now.")


def _job_lock(hooks: Hooks):
    """The job's start lock (an RLock the classic stop/kill take again in this thread): held around the check that the
    run is live and the hook that acts on "the live job", so the queue cannot start the next job in between."""
    lock = getattr(hooks.job, "start_lock", None)
    return lock if lock is not None else contextlib.nullcontext()


def _status(run: Run) -> dict:
    st = run.status()
    return st if isinstance(st, dict) else {}


# ---------------------------------------------------------------- the live job


def stop(run: Run, hooks: Hooks) -> dict:
    with _job_lock(hooks):
        _live_run(run, "Stop")
        return {"ok": True, "message": _need(hooks.stop_training, "Stop")()}


def kill(run: Run, hooks: Hooks) -> dict:
    with _job_lock(hooks):
        _live_run(run, "Kill")
        return {"ok": True, "message": _need(hooks.kill_training, "Kill")()}


def ask(run: Run, hooks: Hooks, what: str) -> dict:
    """Save now ("save") or Sample now ("sample"): done once, after the trainer's current step (livereq.py)."""
    name = f"{what.capitalize()} now"
    with _job_lock(hooks):
        _live_run(run, name)
        status, folder = _status(run), run.disk_folder()
        why = livereq.refusal(status, what, stopping=folder is not None and (Path(folder) / "STOP").exists())
        if why:
            raise state_error(f"{name}: {why}")
        _need(hooks.request_now, name)(folder, what)
    return {"ok": True, "message": livereq.answer(status, what)}


def race_names(status: dict) -> list[str]:
    return [str(n) for n in ((status.get("race") or {}).get("names") or [])]


def race_drop(run: Run, hooks: Hooks, name) -> dict:
    """The classic Drop button's rule: running, the name is a racer not dropped yet, no winner, not waiting for a pick."""
    if not isinstance(name, str) or not name.strip():
        raise bad("name: the configuration to drop.")
    with _job_lock(hooks):
        _live_run(run, "Drop")
        rc = _status(run).get("race") or {}
        if name not in race_names({"race": rc}):
            raise bad(f"{name} is not a configuration of this race.")
        if name in (rc.get("dropped") or {}) or rc.get("winner") or rc.get("awaiting"):
            raise state_error(f"{name} cannot be dropped now (already out, the race is decided, or it waits for a pick).")
        _need(hooks.request_race_drop, "Drop")(run.disk_folder(), name)
    return {"ok": True, "message": f"{name} will be dropped after the current step."}


def race_pick(run: Run, hooks: Hooks, name) -> dict:
    """A relay race waiting for your pick (the classic Continue from button)."""
    if not isinstance(name, str) or not name.strip():
        raise bad("name: the configuration to go on from.")
    with _job_lock(hooks):
        _live_run(run, "Continue from")
        rc = _status(run).get("race") or {}
        if not rc.get("awaiting"):
            raise state_error("This race is not waiting for a pick.")
        if name not in (rc.get("alive") or []):
            raise bad(f"{name} is not one of the configurations still in the race.")
        _need(hooks.request_race_pick, "Continue from")(run.disk_folder(), name)
    return {"ok": True, "message": f"Everyone continues from {name}."}


# ---------------------------------------------------------------- the records


def _history_root(res: Resolver) -> Path:
    if res.history_root is None:
        raise ApiError(503, "unavailable", "There is no run records folder in this server.")
    return Path(res.history_root())


def rename(run: Run, res: Resolver, label) -> dict:
    """PATCH /runs/{id} {"label"}: a record only; "" gives the job and date back."""
    from rulztrainer import history as H

    if run.kind != "history" or run.record is None:
        raise state_error("Only a run with a run record can be renamed.")
    if not isinstance(label, str) or len(label) > LABEL_MAX or any(ord(c) < 32 for c in label):
        raise bad(f"label: text of at most {LABEL_MAX} characters.")
    if not H.set_label(run.record["id"], label, _history_root(res)):
        raise state_error("The label could not be saved now (the save folder is missing or being moved).")
    return {"ok": True, "label": label.strip()}


REMOVE_MAX = 2000  # ids in one Remove (a long list ticked whole; the body stays far under draft.MAX_BODY)


def remove(res: Resolver, ids) -> dict:
    """POST /runs/remove {"ids"}: each run leaves the list; the files stay. A run with a record loses the record
    (history.delete_runs) and the job folder that still holds it goes on the hidden list; a job folder with no record
    (a `local:` row) goes on the hidden list (history.hide_folders): the list leaves a hidden folder out and the
    import of old runs makes no record of it, until a new run is trained in it or Import old runs is pressed.

    Answered per run: {"ok", "removed": how many left the list, "skipped": [{"id", "why"}]} (a run that is running
    now, an id that is not in the list any more). Refused whole, before anything is changed: a body that is not a
    list of 1 to REMOVE_MAX ids (400), a race configuration (409 `race_config`), a vast.ai or queue row (409)."""
    from rulztrainer import history as H

    from .runs import record_folder_unsafe
    from .saladruns import ON_THEIR_WAY

    if not isinstance(ids, list) or not ids or len(ids) > REMOVE_MAX or not all(isinstance(i, str) for i in ids):
        raise bad(f"ids: a list of 1 to {REMOVE_MAX} run ids.")
    rids: list[str] = []
    folders: list[Path] = []
    plain = 0  # folder rows (no record) that go on the hidden list
    skipped: list[dict] = []
    for i in dict.fromkeys(ids):
        run = res.resolve(i)
        if run is None:
            if res.refuses(i):  # a race configuration: the race is removed, never one of its configurations
                from .subruns import REFUSAL

                raise ApiError(409, "race_config", f"{i}: {REFUSAL}")
            skipped.append({"id": i, "why": "It is not in the list any more."})
            continue
        if run.kind == "fleet" and run.id.startswith("fleet:" + SALAD_KEY):  # (soon after its end it is a saved run)
            key = run.fleet_record()["key"]
            if run.summary()["state"] == "running":
                skipped.append({"id": i, "why": "It is running now."})
            elif run.relay().going(key):
                skipped.append({"id": i, "why": ON_THEIR_WAY})
            else:
                rids.append(H.VAST_PREFIX + key)
                plain += 1
            continue
        if run.kind not in ("history", "local"):
            raise state_error("A vast.ai run is removed from its own menu (Forget, or Remove with downloaded "
                              "files), and a waiting run from the queue.")
        if run.live():
            skipped.append({"id": i, "why": "It is running now."})
            continue
        rec, folder = run.record, run.disk_folder()
        if rec is None and folder is None:
            skipped.append({"id": i, "why": "It is not in the list any more."})
            continue
        if rec is not None:
            rids.append(rec["id"])
            src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
            if src.get("kind") == "vast":
                folder = None  # (its files are the Fleet's download; history.delete_runs hides the vast.ai run itself)
            elif not record_folder_unsafe(rec):
                made_from = H.imported_from(rec)
                if made_from is not None:
                    folders.append(made_from)
        else:
            plain += 1
        if folder is not None:
            folders.append(folder)
    root = _history_root(res)
    if (rids or folders) and not H._can_write(root):
        raise state_error("The save folder is missing or being moved: nothing was removed.")
    try:
        H.check_hidden_lists(root)
        H.hide_folders(folders, root)  # first: an import that runs at this moment makes no record of them again
        n = H.delete_runs(list(dict.fromkeys(rids)), root)
    except H.HiddenHeld as e:
        raise state_error(str(e)) from None
    return {"ok": True, "removed": n + plain, "skipped": skipped}


# ---------------------------------------------------------------- files


def _files_run(run: Run, what: str) -> Path:
    """The run's job folder while it holds this run's files. A run downloaded from vast.ai holds its own folder though
    its status.json carries the instance's run id (clarity.record_holds)."""
    from rulztrainer import clarity as C

    folder = run.disk_folder()
    if folder is None or not Path(folder).is_dir():
        raise state_error(f"{what}: this run's job folder is gone or holds a later run.")
    if run.record is not None and not C.record_holds(run.record, run.status()):
        raise state_error(f"{what}: this run's job folder holds a later run.")
    return Path(folder)


class QueueUnread(Exception):
    """The run queue cannot be read now: which folders its waiting runs use is not known."""


def names_in_use(hooks: Hooks) -> set[str]:
    """The job names a running or waiting run uses, for a caller that deletes or moves files. webui.busy_job_names
    takes a queue file that is locked or damaged for an empty one; here that raises QueueUnread."""
    waiting: list = []
    if hooks.queue is not None:
        try:
            waiting = hooks.queue().snapshot(strict=True)["waiting"]
        except (OSError, ValueError) as e:
            raise QueueUnread(str(e)) from e
    names = set(hooks.busy_job_names()) if hooks.busy_job_names is not None else set()
    return names | {str(e["job"]) for e in waiting if e.get("job")}


def trim_plan_view(plan) -> dict:
    return {"refused": plan.refused or None, "keep": plan.keep, "count": plan.count, "bytes": plan.bytes,
            "gb": round(plan.gb, 3), "target": plan.target.name if plan.target else None,
            "files": [p.name for p in plan.move][:200], "kept_steps": plan.kept_steps, "moved": bool(plan.moved),
            "summary": plan.summary()}


def trim(run: Run, hooks: Hooks, keep, apply) -> dict:
    from rulztrainer import trim as T

    if isinstance(keep, bool) or not isinstance(keep, int) or not 1 <= keep <= KEEP_MAX:
        raise bad(f"keep: a whole number from 1 to {KEEP_MAX}.")
    if not isinstance(apply, bool):
        raise bad("apply: true or false.")
    if run.live():
        raise state_error("Keep newest: this run is running now.")
    folder = _files_run(run, "Keep newest")
    _need(hooks.busy_job_names, "Keep newest")
    try:
        busy = names_in_use(hooks)
    except QueueUnread:
        raise state_error("Keep newest: the run queue cannot be read, so a waiting run may need these files. Nothing "
                          "was moved. Try again in a minute.") from None
    plan = T.trim_checkpoints(folder, keep, busy, not apply)
    if apply and plan.refused and not plan.moved and not plan.move:
        raise state_error(plan.refused)
    return trim_plan_view(plan)


def report(run: Run, hooks: Hooks) -> dict:
    from urllib.parse import quote

    from rulztrainer import runreport

    if run.live():
        raise state_error("Report: this run is running now.")
    folder = _files_run(run, "Report")
    try:
        done = runreport.generate(folder)
    except runreport.ReportError as e:
        raise state_error(f"No report: {e}") from e
    except Exception as e:  # noqa: BLE001
        raise ApiError(500, "report", f"No report ({e})") from e
    files = []
    for kind, path in done.items():
        try:
            rel = Path(path).relative_to(folder).as_posix()
        except ValueError:
            continue
        files.append({"kind": kind, "name": Path(path).name,
                      "url": f"/api/v1/runs/{quote(run.canonical, safe=':')}/files/{quote(rel)}"})
    return {"ok": True, "files": files}


def clarity(run: Run, hooks: Hooks) -> dict:
    """POST /runs/{id}/clarity ("Measure clarity"): the sharpness of the probe pictures still on disk of a finished run,
    written to its clarity.jsonl (rulztrainer.clarity.measure_run; the run's own files are not touched)."""
    from rulztrainer import clarity as C

    if run.live():
        raise state_error("Measure clarity: this run is running now.")
    folder = _files_run(run, "Measure clarity")
    try:
        done = C.measure_run(folder)
    except OSError as e:
        raise ApiError(500, "clarity", f"Could not measure: {e}") from e
    return {"ok": True, **done}


def _comfy_row(run: Run, hooks: Hooks, name, how, what: str) -> tuple[Path, list[Path]]:
    """The run's folder and the files of the row `name` names (a file's name or a pair's stem), for Copy to ComfyUI and
    Send to RulZ Render, which copy the same files the same way."""
    if hooks.instance is not None and hooks.instance():
        raise state_error("There is no ComfyUI beside a vast.ai instance.")
    if not isinstance(name, str) or not name:
        raise bad("name: the file to copy.")
    if how not in (None, "replace", "both"):
        raise bad("how: replace or both.")
    folder = _files_run(run, what)
    loras = _need(hooks.job_loras, what)(folder)
    rows = _need(hooks.group_job_loras, what)(loras)
    row = next((r for r in rows if Path(str(r["key"])).name == name or any(Path(f).name == name for f in r["files"])),
               None)
    # a race configuration (release 4e): only a row whose every file is attributed to it (subruns.own_file), checked
    # here at copy time, not only in the listing; its folder is the race's, so any guard keyed by the folder sees it
    if row is not None and getattr(run, "subrun", False) and not all(run.own_file(Path(f).name) for f in row["files"]):
        row = None
    if row is None:
        raise ApiError(404, "run", "No such LoRA file in this run.")
    return folder, [Path(f) for f in row["files"]]


def _job_arch(folder: Path) -> str:
    """The model family of a job folder's config.yaml ("" when it cannot be read)."""
    try:
        from rulztrainer.config import TrainConfig

        return TrainConfig.load(folder / "config.yaml").arch_name()
    except Exception:  # noqa: BLE001
        return ""


def comfyui(run: Run, hooks: Hooks, name, how) -> dict:
    """Copy to ComfyUI, as the classic Files box does (rulztrainer.comfycopy). name: a file's name or a pair's stem.
    how: None (a conflict answers 409 `exists`), "replace" or "both"."""
    folder, files = _comfy_row(run, hooks, name, how, "Copy to ComfyUI")
    return _copy_to_comfyui(folder, files, hooks, how)[0]


def _copy_to_comfyui(folder: Path, files: list[Path], hooks: Hooks, how) -> tuple[dict, str]:
    """The copy itself, for the row's `files`: (the answer of comfyui(), the ComfyUI LoRA folder this copy really used).
    The folder is not a field of the public answer: Send to RulZ Render names the copy by it, so the name cannot come
    from settings that were read again after the copy."""
    from rulztrainer import comfycopy

    settings_file = _need(lambda: hooks.comfy_settings_path, "ComfyUI settings")() or ""
    settings = comfycopy.load_settings(settings_file)
    target_folder = settings["comfy_loras"].strip()
    if not target_folder:
        raise ApiError(409, "comfyui_folder", "Set the ComfyUI LoRA folder first (Settings > ComfyUI).")
    if not Path(target_folder).is_dir():
        raise ApiError(409, "comfyui_folder", f"Not a folder: {target_folder}. Set the ComfyUI LoRA folder again.")
    arch = _job_arch(folder)
    pairs = [(src, comfycopy.target_path(target_folder, arch, src.name, settings["comfy_subfolders"]))
             for src in files]
    results: list[tuple[str, Path]] = []
    try:
        if len(pairs) == 1:
            src, target = pairs[0]
            if how == "both":
                target = comfycopy.free_name(target)
            try:
                results.append((comfycopy.copy_lora(src, target, how == "replace"), target))
            except FileExistsError:
                raise ApiError(409, "exists", f"{target.name} is already in {target.parent} with other contents: "
                               "replace it or keep both.") from None
        else:
            differ, same = _need(hooks.pair_conflicts, "Copy to ComfyUI")(pairs)
            if differ and how is None:
                raise ApiError(409, "exists", ", ".join(t.name for t in differ) +
                               f" already exist in {differ[0].parent} with other contents: replace them or keep both.")
            if how == "replace":
                results, _left = _need(hooks.replace_pair, "Copy to ComfyUI")(pairs)
            else:
                targets = _need(hooks.keep_both_pair_targets, "Copy to ComfyUI")(pairs) if how == "both" else pairs
                created = []
                try:
                    for src, dst in targets:
                        existed = dst.exists()
                        res = comfycopy.copy_lora(src, dst, False)
                        results.append((res, dst))
                        if res == "copied" and not existed:
                            created.append(dst)
                except OSError:
                    for p in created:
                        try:
                            p.unlink()
                        except OSError:
                            pass
                    raise
    except ApiError:
        raise
    except OSError as e:
        raise ApiError(500, "copy", f"Could not copy: {e}") from e
    copied = [t for r, t in results if r != "same"]
    answer = {"ok": True, "result": "copied" if copied else "same", "targets": [str(t) for _, t in results],
              "copied": [str(t) for t in copied], "note": comfycopy.family_note(arch)}
    card = _info_card(hooks, settings_file, files, [t for _, t in results])
    if card is not None:
        answer["card"] = card
    return answer, target_folder


def _info_card(hooks: Hooks, settings_file, sources: list[Path], targets: list[Path]) -> dict | None:
    """The info card beside a finished copy (comfycard.py): {written, note}, None when it is switched off and there
    is nothing to say. Never fails the copy."""
    from rulztrainer import comfycopy

    try:
        from rulztrainer import comfycard

        if not comfycopy.card_enabled(settings_file):
            note = comfycard.stale_note(targets)
            return {"written": False, "note": note} if note else None
        tester = getattr(hooks, "tester", None)
        root = tester.tests_root(None) if tester is not None else None
        return comfycard.write_card(sources, targets, comfycard.picks_path(root))
    except Exception as e:  # noqa: BLE001
        return {"written": False, "note": f"The info card could not be written: {e}"}


def studio_service(hooks: Hooks):
    """The Send to service (rulztrainer.sendto.SendTo) when this server can hand a LoRA to RulZ Render: on this PC with
    the suite launcher set up. 409 `send_to` otherwise."""
    svc = getattr(hooks, "sendto", None)
    if svc is None or not svc.can_send():
        raise ApiError(409, "send_to", "Send to needs the RulZ AI Tools Suite launcher on this PC. Open the launcher "
                       "once, then try again.")
    return svc


def send_to_studio(run: Run, hooks: Hooks, name, how) -> dict:
    """Send to RulZ Render (docs/send-to-contract.md): the same copy as Copy to ComfyUI (the same settings, the same
    `exists` question and `how` answers), then a request that names the run's own file and the name ComfyUI lists the
    copy by. What ComfyUI cannot load as saved, an expert pair and a file that is not on this PC are refused before
    anything is copied. A failed send after a good copy says so: the file is in ComfyUI either way."""
    svc = studio_service(hooks)
    from rulztrainer.sendto import SendToError  # (only where Send to is on: never imported on a vast.ai instance)

    folder, files = _comfy_row(run, hooks, name, how, "Send to RulZ Render")
    why = svc.studio_refusal(files, _job_arch(folder))
    if why is None and len(files) == 1:
        why = svc.path_problem(files[0])
    if why is not None:
        raise ApiError(409, "refused", why)
    # (its 409s, `exists` and `comfyui_folder`, are the UI's questions too; the files are the ones checked above)
    copied, used_folder = _copy_to_comfyui(folder, files, hooks, how)
    src = files[0]
    try:
        lora = svc.lora_name(used_folder, copied["targets"][0])
        svc.send_lora(src, lora)
    except SendToError as e:
        raise ApiError(409, "send_to", f"{Path(copied['targets'][0]).name} was copied to ComfyUI, but it was not sent "
                       f"to RulZ Render. {e.text}") from None
    return {**copied, "sent": True, "lora": lora, "message": svc.asked_text()}


# ---------------------------------------------------------------- the queue


def _queue(hooks: Hooks):
    return _need(hooks.queue, "The queue")()


def queue_pause(hooks: Hooks, paused) -> dict:
    if not isinstance(paused, bool):
        raise bad("paused: true or false.")
    _queue(hooks).set_paused(paused)
    return {"ok": True, "paused": paused}


def queue_clear(hooks: Hooks) -> dict:
    _queue(hooks).clear()
    return {"ok": True}


def queue_remove(hooks: Hooks, entry: str) -> dict:
    if not _queue(hooks).remove(entry):
        raise ApiError(404, "run", "No such waiting run.")
    return {"ok": True}


def queue_move(hooks: Hooks, entry: str, to) -> dict:
    q = _queue(hooks)
    if isinstance(to, bool) or not isinstance(to, int) or to < 0:
        raise bad("to: a position, 0 for first.")
    ids = [e.get("id") for e in q.snapshot().get("waiting", [])]
    if entry not in ids:
        raise ApiError(404, "run", "No such waiting run.")
    q.move_to(entry, to)
    return {"ok": True}
