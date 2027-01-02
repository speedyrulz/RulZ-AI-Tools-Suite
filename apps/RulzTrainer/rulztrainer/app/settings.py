"""The first Settings page's routes' work (docs/new-ui-contract.md, "Settings"): notifications, the after-queue action,
this PC's settings, the Previous Runs save folder, the instance's autostop, and the native folder dialog. What the
classic page lets only a browser on this PC do (notifications, the after-queue action, this PC's settings, the native
dialog) is local-only in runroutes.py. webui's own
objects come through `Hooks`. Blocking: call from plain def handlers."""
from __future__ import annotations

from pathlib import Path

from .actions import bad, state_error
from .security import ApiError
from .state import Hooks

URL_MAX = 2048


def _instance(hooks: Hooks):
    return hooks.instance() if hooks.instance else None


def _notify_saved(hooks: Hooks) -> dict:
    from rulztrainer import notify

    return notify.load(hooks.settings_file) if hooks.settings_file is not None else notify.normalize(None)


def overview(lister, hooks: Hooks, local: bool) -> dict:
    """GET /api/v1/settings. No notification address is in it."""
    saved = _notify_saved(hooks)
    queue = lister.queue_view(local) or {}
    return {"local": bool(local), "history": lister.history_info(),
            "notify": {"configured": any(c.get("url") for c in saved["channels"]),
                       "channels": len([c for c in saved["channels"] if c.get("url")])},
            "after": queue.get("after"), "autostop": queue.get("autostop"), "pc": _pc_view(hooks),
            "native_dialog": bool(hooks.native_dialogs and hooks.tk_dialog is not None)}


# ---------------------------------------------------------------- notifications (local only)


def notify_get(hooks: Hooks) -> dict:
    """The settings as the classic dialog shows them: a channel's address is masked (it is a secret, the server keeps
    it); an empty URL on a later save keeps the saved one."""
    from rulztrainer import notify

    saved = _notify_saved(hooks)
    channels = [{"id": c["id"], "kind": c["kind"], "url_masked": notify.mask(c["url"]), "has_url": bool(c["url"]),
                 "enabled": c["enabled"], "events": c["events"], "send_pictures": c["send_pictures"], "link": c["link"]}
                for c in saved["channels"]]
    errors = {}
    if hooks.notifier is not None:
        try:
            errors = hooks.notifier().last_errors()
        except Exception:  # noqa: BLE001
            errors = {}
    return {"channels": channels, "kinds": dict(notify.CHANNEL_KINDS),
            "events": {"local": dict(notify.LOCAL_KINDS), "fleet": dict(notify.FLEET_KINDS),
                       "spend": dict(notify.SPEND_KINDS)}, "defaults": list(notify.DEFAULT_EVENTS), "errors": errors}


def _merge_channel(raw, saved_by_id: dict) -> dict:
    from rulztrainer import notify

    if not isinstance(raw, dict):
        raise bad("channels: a list of channels.")
    url = raw.get("url")
    if url is not None and not isinstance(url, str):
        raise bad("url: text.")
    url = (url or "").strip()
    ident, kind, events = raw.get("id"), raw.get("kind"), raw.get("events")
    if ident is not None and not isinstance(ident, str):
        raise bad("id: text.")
    if isinstance(events, list) and not all(isinstance(e, str) for e in events):
        raise bad("events: a list of texts.")
    keep = saved_by_id.get(ident)
    if not url and keep is not None:
        url = keep["url"]  # (empty keeps the saved one, as the classic box)
    if len(url) > URL_MAX:
        raise bad("url: too long.")
    if not isinstance(kind, str) or kind not in notify.CHANNEL_KINDS:
        raise bad("kind: ntfy, discord or webhook.")
    ch = notify._clean_channel({**raw, "url": url})
    if ch is None:
        raise bad("channels: a list of channels.")
    return ch


def notify_put(hooks: Hooks, body) -> dict:
    from rulztrainer import notify

    if not isinstance(body, dict) or not isinstance(body.get("channels"), list) or len(body["channels"]) > 50:
        raise bad('Send {"channels": [...]}.')
    saved = _notify_saved(hooks)
    by_id = {c["id"]: c for c in saved["channels"]}
    channels = [_merge_channel(c, by_id) for c in body["channels"]]
    for c in channels:
        if c["url"] and not c["url"].lower().startswith(("http://", "https://")):
            raise bad("A channel's URL must start with http:// or https://.")
    if hooks.settings_file is None:
        raise ApiError(503, "unavailable", "There is no settings file in this server.")
    try:
        notify.save(hooks.settings_file, {"channels": [c for c in channels if c["url"]],
                                          "fleet_cursor_owner": saved["fleet_cursor_owner"]})
    except OSError as e:
        raise ApiError(500, "save", f"Could not save the settings: {e}") from e
    return notify_get(hooks)


def notify_test(hooks: Hooks, channel) -> dict:
    """A test message to a saved channel (its id) or to the one the page is editing (the channel as an object)."""
    saved_by_id = {c["id"]: c for c in _notify_saved(hooks)["channels"]}
    if isinstance(channel, str):
        ch = saved_by_id.get(channel)
        if ch is None:
            raise ApiError(404, "run", "No such channel.")
    else:
        ch = _merge_channel(channel, saved_by_id)
    if not ch["url"] or not ch["url"].lower().startswith(("http://", "https://")):
        raise bad("The channel needs a URL that starts with http:// or https://.")
    if hooks.notifier is None:
        raise ApiError(503, "unavailable", "Notifications are not available in this server.")
    ok, err = hooks.notifier().send_test(ch)
    return {"ok": bool(ok), "error": "" if ok else str(err)}


# ---------------------------------------------------------------- when the queue ends (local only)


def after_put(hooks: Hooks, body) -> dict:
    from rulztrainer import power

    if _instance(hooks) is not None:
        raise state_error("A vast.ai instance stops itself instead (autostop).")
    if not isinstance(body, dict) or body.get("action") not in power.ACTIONS:
        raise bad(f"action: one of {', '.join(power.ACTIONS)}.")
    command = body.get("command") or ""
    if not isinstance(command, str) or len(command) > 4096:
        raise bad("command: text.")
    if body["action"] == "command" and not command.strip():
        raise bad("Type the command first.")
    after = hooks.after_queue() if hooks.after_queue is not None else None
    if after is None or hooks.settings_file is None:
        raise ApiError(503, "unavailable", "The after-queue action is not available in this server.")
    try:  # (saved first: an action whose save failed must not put the PC to sleep)
        power.save(hooks.settings_file, {"action": body["action"], "command": command})
    except OSError as e:
        raise ApiError(500, "save", f"Could not save the setting: {e}") from e
    after.configure(body["action"], command)
    return {"ok": True, "action": after.action, "command": after.command}


def after_cancel(hooks: Hooks) -> dict:
    after = hooks.after_queue() if hooks.after_queue is not None else None
    if after is None:
        raise ApiError(503, "unavailable", "The after-queue action is not available in this server.")
    return {"ok": True, "cancelled": bool(after.cancel("Cancelled: the PC will stay on"))}


# ---------------------------------------------------------------- this PC (local only)


def _pc_view(hooks: Hooks) -> dict:
    """The "This PC" settings; `windows`: whether keep_awake does anything here (the page shows its box only then).
    auto_test: null where there is none (a vast.ai instance); auto_test_last: {"note", "state"} of the last one."""
    from rulztrainer import autotest, awake, gpubusy

    saved = awake.load(hooks.settings_file) if hooks.settings_file is not None else dict(awake.DEFAULTS)
    warn = gpubusy.load(hooks.settings_file) if hooks.settings_file is not None else gpubusy.DEFAULT_GB
    here = _instance(hooks) is None
    tests = here and hooks.settings_file is not None and autotest.load(hooks.settings_file)
    last = hooks.auto_test() if here and hooks.auto_test is not None else None
    return {**saved, "gpu_busy_warn_gb": warn, "windows": awake.supported() and here,
            "auto_test": tests if here else None, "auto_test_last": last or {"note": "", "state": ""}}


def pc_put(hooks: Hooks, body) -> dict:
    """Any of the settings; all are checked before anything is saved."""
    from rulztrainer import autotest, awake, gpubusy

    what = "keep_awake, auto_test: true or false. gpu_busy_warn_gb: a number from 0 to 64. Send one or more."
    if not isinstance(body, dict) or not any(k in body for k in ("keep_awake", "gpu_busy_warn_gb", "auto_test")):
        raise bad(what)
    if any(k in body and not isinstance(body[k], bool) for k in ("keep_awake", "auto_test")):
        raise bad(what)
    if "gpu_busy_warn_gb" in body and not gpubusy.valid(body["gpu_busy_warn_gb"]):
        raise bad(what)
    if _instance(hooks) is not None:  # (the GPU warning does work on a rental)
        if "keep_awake" in body:
            raise state_error("A vast.ai instance has no setting for keeping awake.")
        if "auto_test" in body:
            raise state_error("A vast.ai instance does not test LoRAs by itself yet.")
    if hooks.settings_file is None:
        raise ApiError(503, "unavailable", "There is no settings file in this server.")
    try:
        if "keep_awake" in body:
            awake.save(hooks.settings_file, {"keep_awake": body["keep_awake"]})
        if "auto_test" in body:
            autotest.save(hooks.settings_file, body["auto_test"])
        if "gpu_busy_warn_gb" in body:
            gpubusy.save(hooks.settings_file, body["gpu_busy_warn_gb"])
    except OSError as e:
        raise ApiError(500, "save", f"Could not save the setting: {e}") from e
    return {"ok": True, **_pc_view(hooks)}


# ---------------------------------------------------------------- the Previous Runs save folder


def _plan_view(plan: dict) -> dict:
    return {"path": str(plan["path"]).replace("\\", "/"), "old": str(plan["old"]).replace("\\", "/"),
            "files": plan["files"], "bytes": plan["bytes"], "has_old": bool(plan["has_old"]),
            "warnings": list(plan["warnings"])}


def history_put(hooks: Hooks, body) -> dict:
    """{"folder"} answers the plan (nothing is changed); {"folder", "mode": "move"|"fresh"} does it."""
    from rulztrainer import history, storage

    if not isinstance(body, dict) or not isinstance(body.get("folder"), str) or not body["folder"].strip() \
            or len(body["folder"]) > 1024 or "\x00" in body["folder"]:
        raise bad("folder: the full path of a folder on the computer that runs this WebUI.")
    mode = body.get("mode")
    if mode not in (None, "move", "fresh"):
        raise bad("mode: move or fresh.")
    blocked = hooks.history_blocked or (lambda: "")
    why = blocked()
    if why:
        raise state_error(why)
    try:
        plan = history.plan_save_folder(body["folder"])
        if mode is None:
            return {"plan": _plan_view(plan)}
        result = history.apply_save_folder(str(plan["path"]), mode, blocked=blocked)
    except storage.StorageError as e:
        raise bad(str(e)) from e
    except OSError as e:
        raise ApiError(500, "save", f"Could not change the save folder: {e}") from e
    return {"ok": True, "result": {"path": str(result.get("path", "")).replace("\\", "/"),
                                   "method": result.get("method"), "files": result.get("files", 0),
                                   "bytes": result.get("bytes", 0), "leftovers": list(result.get("leftovers") or [])}}


def history_move(action: str) -> dict:
    """Resume or cancel a move of the history folder that was cut off."""
    from rulztrainer import history, storage

    try:
        result = history.resume_save_move() if action == "resume" else history.cancel_save_move()
    except storage.StorageError as e:
        raise state_error(str(e)) from e
    except OSError as e:
        raise ApiError(500, "save", f"The move failed: {e}") from e
    return {"ok": True, "result": {k: (str(v) if isinstance(v, Path) else v) for k, v in result.items()}}


# ---------------------------------------------------------------- a vast.ai instance's autostop


def _instance_stop(hooks: Hooks):
    inst = _instance(hooks)
    if not isinstance(inst, dict) or not inst.get("can_stop") or hooks.autostop is None:
        raise state_error("This is not a vast.ai instance that can stop itself.")
    return hooks.autostop()


def autostop_put(hooks: Hooks, armed) -> dict:
    from . import jobs

    if not isinstance(armed, bool):
        raise bad("armed: true or false.")
    stop = _instance_stop(hooks)
    if armed:
        stop.arm(jobs.running(hooks.job))
    else:
        stop.disarm()
    return {"ok": True, "armed": bool(stop.armed)}


def autostop_stop_now(hooks: Hooks) -> dict:
    from rulztrainer import machine

    stop = _instance_stop(hooks)
    stop.disarm("stopped from the Monitor")
    ok, message = machine.stop_instance()
    return {"ok": bool(ok), "message": str(message)}


# ---------------------------------------------------------------- the ComfyUI LoRA folder


def _comfy_path(hooks: Hooks):
    if _instance(hooks) is not None:
        raise state_error("There is no ComfyUI beside a vast.ai instance.")
    if hooks.comfy_settings_path is None:
        raise ApiError(503, "unavailable", "There is no settings file in this server.")
    return hooks.comfy_settings_path


def comfy_get(hooks: Hooks) -> dict:
    from rulztrainer import comfycopy

    path = _comfy_path(hooks)
    s = comfycopy.load_settings(path)
    return {"folder": str(s["comfy_loras"]), "subfolders": bool(s["comfy_subfolders"]),
            "card": comfycopy.card_enabled(path), "available": True}


def comfy_put(hooks: Hooks, body) -> dict:
    """The classic dialog's Save: an empty folder clears the setting, anything else must be a folder."""
    from rulztrainer import comfycopy

    path = _comfy_path(hooks)
    if not isinstance(body, dict) or not isinstance(body.get("folder"), str) \
            or not isinstance(body.get("subfolders"), bool) or len(body["folder"]) > 1024 or "\x00" in body["folder"] \
            or not isinstance(body.get("card", True), bool):
        raise bad('Send {"folder": text, "subfolders": true or false}, "card": true or false if it changes.')
    folder = body["folder"].strip()
    if folder and not Path(folder).is_dir():
        raise ApiError(400, "bad_request", f"Not a folder: {folder}. Nothing was saved.")
    try:
        comfycopy.save_settings(path, {"comfy_loras": folder, "comfy_subfolders": body["subfolders"],
                                       **({"comfy_card": body["card"]} if "card" in body else {})})
    except OSError as e:
        raise ApiError(500, "save", f"Could not save the settings: {e}") from e
    return {"ok": True, "message": "ComfyUI LoRA folder saved"}


def comfy_detect(hooks: Hooks) -> dict:
    """The ComfyUI folders the RulZ ComfyUI Launcher knows (it may run `wsl`: seconds)."""
    _comfy_path(hooks)
    try:
        found = hooks.comfy_detect() if hooks.comfy_detect is not None else []
    except Exception:  # noqa: BLE001  (no launcher, no wsl: nothing found)
        found = []
    return {"found": [str(f) for f in found or []]}


# ---------------------------------------------------------------- the native folder dialog (local only)


def pick_folder(hooks: Hooks, initial) -> dict:
    if not hooks.native_dialogs or hooks.tk_dialog is None:
        raise ApiError(503, "no_dialog", "This computer has no desktop to open a folder dialog on.")
    if initial is not None and (not isinstance(initial, str) or len(initial) > 1024):
        raise bad("initial: a folder path.")
    try:
        picked = hooks.tk_dialog("dir", initial or "")
    except Exception as e:  # noqa: BLE001  (no tkinter, no display)
        raise ApiError(503, "no_dialog", f"The folder dialog did not open: {e}") from e
    return {"path": str(picked or "").replace("\\", "/")}
