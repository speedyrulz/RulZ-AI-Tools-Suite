"""Monitor: the live view of a run from its status.json (read every second), and the list of earlier runs."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path, PureWindowsPath

from nicegui import background_tasks, run, ui

from . import formstore, state, vastui
from .continue_dialog import open_continue_dialog
from .frame import STATUS, StatusBadge, confirm, frame, notify_error, notify_ok, open_folder, request_is_local
from ..resume import can_continue
from ..runfolder import has_settings
from ..status import finetune_lines  # noqa: F401  (also the Monitor card's text)
from .jobs import safe_relative  # noqa: E402  (a path from status.json is checked as text before any file access)
from .jobs import (ACTIVE_STATES, LOG_FILE, RACE_FILE, STATUS_FILE, display_state, list_remote_races, list_runs,
                   read_remote_race, read_status, request_stop, run_folder_target, tail_lines)
from .player import audio_player
from .queue_card import build_queue_card
from .theme import button
from .widgets import card, page_title


REMOTE_FILE = "remote.json"
RUNS_SCAN_SECONDS = 5.0  # the run list is scanned (off the event loop) at most this often
RACE_RESCAN_SECONDS = 15.0  # the folders next to a run are searched for its race at most this often
CHART_POINTS_PER_SECOND = 200  # how much of a running run's loss curve is sent to the browser, on average
SAMPLE_FILE_TRIES = 5  # a sample listed in status.json whose file is not there is looked for this many times
SCORES_HINT = ("Small changes are normal: compare by ear. A step is worth keeping when drift rises clearly above its "
               "spread and nothing is flagged.")
HELD_LOSS_HINT = ("The loss on songs the run does not train on, measured the same way each time. When it stops falling and "
                  "starts to rise, the LoRA is probably memorizing your songs. A rough aid only: decide by ear.")
EXPORT_KEYS = ("delta", "lora", "peft_folder", "sa3_lora", "notice", "license", "workflow")
EXPORT_LABELS = {
    "lora": "LoRA",
    "workflow": "ComfyUI workflow",
    "peft_folder": "PEFT folder",
    "sa3_lora": "Stable Audio 3 LoRA",
    "notice": "Notice",
    "license": "Licence",
    "delta": "Fine-tune delta",
}
RACE_RUN_STATUS = {
    "pending": ("Pending", "schedule", "info"),
    "running": ("Running", "play_circle", "ok"),
    "done": ("Done", "check_circle", "ok"),
    "stopped": ("Stopped", "stop_circle", "warn"),
    "failed": ("Failed", "error", "danger"),
}


REMOTE_ONLY_NOTE = "Power actions can be set only from a browser on this computer."
NO_WATCHERS_NOTE = "Not available in this version"
try:  # MT 0.11: the quiet time watchers.py waits for ("settling"); shown in the card's text
    from .watchers import SETTLE_SECONDS
except ImportError:  # pragma: no cover
    SETTLE_SECONDS = 90


def _watchers():
    """MT 0.11: the watchers module (waiting, settling, countdown, blockers), or None when it cannot be imported."""
    try:
        from . import watchers
    except Exception:  # noqa: BLE001
        return None
    return watchers


def after_queue_lines(view: dict | None) -> list[str]:
    """MT 0.11: the lines of the "When all work is done" card's live part, from watchers.after_queue_view()."""
    from ..power import VERBS

    view = view or {}
    lines: list[str] = []
    state_name = str(view.get("state") or "idle")
    blockers = [str(b) for b in (view.get("blockers") or []) if str(b).strip()]
    if not view.get("armed") or state_name == "idle":
        lines.append("Not armed.")
    elif state_name == "waiting":
        if blockers:
            lines.append("Waiting for: " + "; ".join(blockers))
        else:
            lines.append("Nothing is running; the action waits for the next work to finish.")
    elif state_name == "settling":
        lines.append(f"All work looks done. Checking it stays done for {SETTLE_SECONDS} seconds.")
    elif state_name == "counting":
        verb = VERBS.get(str(view.get("action") or ""), "start")
        left = view.get("seconds_left")
        lines.append(f"{verb[:1].upper()}{verb[1:]} in {int(left) if left is not None else 0} s")
    rented = view.get("rented") or (0, 0.0)
    try:
        count, per_hour = int(rented[0]), float(rented[1])
    except (TypeError, ValueError, IndexError):
        count, per_hour = 0, 0.0
    if count > 0:
        lines.append(f"{count} of this app's vast.ai instances are still rented (${per_hour:.2f}/h). "
                     "They are not stopped by this.")
    return lines


def _power_call(name: str, *args, local: bool | None = None) -> tuple[bool, str]:
    """MT 0.11: one call into watchers, after the server-side local-viewer check. Returns (ok, message)."""
    if not (request_is_local() if local is None else local):
        return False, REMOTE_ONLY_NOTE
    watchers = _watchers()
    fn = getattr(watchers, name, None) if watchers is not None else None
    if not callable(fn):
        return False, NO_WATCHERS_NOTE
    try:
        fn(*args)
    except Exception as e:  # noqa: BLE001
        return False, vastui.sentence(e)
    return True, ""


def power_arm(action: str, command: str = "", local: bool | None = None) -> tuple[bool, str]:
    from ..power import ACTIONS

    if action not in ACTIONS or action == "nothing":
        return False, "Choose what the PC should do first."
    if action == "command" and not str(command or "").strip():
        return False, "Type the command to run first."
    ok, msg = _power_call("after_queue_arm", action, str(command or "").strip() if action == "command" else "",
                          local=local)
    return ok, (f"Armed: {_label(action)}." if ok else msg)


def power_disarm(local: bool | None = None) -> tuple[bool, str]:
    ok, msg = _power_call("after_queue_disarm", local=local)
    return ok, ("Disarmed." if ok else msg)


def power_cancel(local: bool | None = None) -> tuple[bool, str]:
    ok, msg = _power_call("after_queue_cancel", local=local)
    return ok, ("Cancelled." if ok else msg)


def _label(action: str) -> str:
    from ..power import LABELS

    return LABELS.get(action, action)


def _load_race():
    import importlib

    return importlib.import_module("rulzmusic.race")


def _read_race(folder: Path | None) -> dict | None:
    if folder is None:
        return None
    try:
        return _load_race().read_race(Path(folder))
    except Exception:  # noqa: BLE001
        return None


def _race_setting_label(setting: str) -> str:
    try:
        settings = getattr(_load_race(), "RACE_SETTINGS", None)
        if isinstance(settings, dict):
            info = settings.get(setting)
            if isinstance(info, dict) and info.get("label"):
                return str(info["label"])
    except Exception:  # noqa: BLE001
        pass
    labels = {"rank": "Rank", "lr": "Learning rate", "max_seconds": "Crop length (seconds)",
              "timestep_mode": "Timestep mode", "steps": "Steps"}
    return labels.get(setting, setting)


def fmt_eta(seconds) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {(seconds % 3600) // 60:02d} min"


def fmt_loss(value) -> str:
    return "-" if value is None else f"{float(value):.4f}"


def fmt_score(value) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def fmt_pm(value, spread) -> str:
    if value is None:
        return "-"
    if spread is None:
        return f"{float(value):.3f}"
    return f"{float(value):.3f} \u00b1 {float(spread):.3f}"


def chart_options(losses: list, palette: dict[str, str]) -> dict:
    """The loss chart: a thin line in chart-1 (data lines are never red), grid lines in the border colour."""
    axis = {"axisLine": {"lineStyle": {"color": palette["border"]}}, "axisLabel": {"color": palette["faint"]},
            "splitLine": {"lineStyle": {"color": palette["border"]}}, "nameTextStyle": {"color": palette["muted"]}}
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 52, "right": 16, "top": 16, "bottom": 28},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "value", "name": "step", "nameLocation": "middle", "nameGap": 22, "min": 0, **axis},
        "yAxis": {"type": "value", "scale": True, **axis},
        "series": [{"type": "line", "showSymbol": False, "data": losses, "lineStyle": {"width": 1.5, "color": palette["chart1"]},
                    "itemStyle": {"color": palette["chart1"]}}],
    }


def held_loss_chart_options(points: list, palette: dict[str, str]) -> dict:
    """The held-out loss chart: the loss chart with a symbol at each of its few points."""
    options = chart_options(points, palette)
    options["series"][0]["showSymbol"] = True
    return options


def drift_chart_options(summary: list, palette: dict[str, str]) -> dict:
    """The style drift chart: a chart-1 line per probe step, with the seed spread as a subtle band."""
    axis = {"axisLine": {"lineStyle": {"color": palette["border"]}}, "axisLabel": {"color": palette["faint"]},
            "splitLine": {"lineStyle": {"color": palette["border"]}}, "nameTextStyle": {"color": palette["muted"]}}
    line: list = []
    low: list = []
    band: list = []  # the band's height (2 * spread), stacked on `low`, so the filled area runs low..high
    for row in summary or []:
        if not isinstance(row, dict) or row.get("drift") is None:
            continue
        step = int(row.get("step") or 0)
        drift = float(row["drift"])
        spread = float(row.get("drift_spread") or 0.0)
        line.append([step, drift])
        low.append([step, drift - spread])
        band.append([step, 2 * spread])
    hidden = {"opacity": 0}
    # "all": by default ECharts stacks only values of the same sign, so a `low` below 0 would not carry the band.
    stack = {"stack": "band", "stackStrategy": "all"}
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 52, "right": 16, "top": 12, "bottom": 28},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "value", "name": "step", "nameLocation": "middle", "nameGap": 22, "min": 0, **axis},
        "yAxis": {"type": "value", "scale": True, **axis},
        "series": [
            {"type": "line", "name": "Style drift", "showSymbol": True, "data": line,
             "lineStyle": {"width": 1.5, "color": palette["chart1"]}, "itemStyle": {"color": palette["chart1"]}},
            {"type": "line", "name": "Spread low", "showSymbol": False, **stack, "data": low,
             "lineStyle": hidden, "itemStyle": {"color": palette["border"]}},
            {"type": "line", "name": "Spread band", "showSymbol": False, **stack, "data": band,
             "lineStyle": hidden, "itemStyle": {"color": palette["border"]},
             "areaStyle": {"color": palette["border"], "opacity": 0.35}},
        ],
    }


def resumed_text(status: dict | None) -> str:
    """"Continued from step 500 of my-style" from status.json's `resumed_from`, or "" for a run from scratch. The
    checkpoint's path is only read as text (a PureWindowsPath splits at both kinds of slash)."""
    info = (status or {}).get("resumed_from")
    if not isinstance(info, dict) or not isinstance(info.get("step"), int):
        return ""
    parts = PureWindowsPath(str(info.get("checkpoint") or "")).parts  # <run>/checkpoints/checkpoint-000500
    return f"Continued from step {info['step']}" + (f" of {parts[-3]}" if len(parts) > 3 else "")


def fmt_when(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def read_remote(job_dir: str | Path | None) -> dict | None:
    """The run folder's remote.json (`{"instance", "job", "entry", "send", "label"}`), or None for a local run."""
    if job_dir is None:
        return None
    try:
        data = json.loads((Path(job_dir) / REMOTE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def exports_present(job_dir: Path, status: dict) -> set[str]:
    """The export entries of status.json whose file exists. Only plain relative paths are looked up on disk: an
    exists() on a share named in status.json would contact that server (see jobs.safe_relative). Blocks on a slow disk:
    call it from a worker thread."""
    raw = status.get("exports") if isinstance(status.get("exports"), dict) else {}
    out: set[str] = set()
    for k, v in raw.items():
        rel = v.strip() if isinstance(v, str) else ""
        if rel and safe_relative(rel) and (Path(job_dir) / rel).exists():
            out.add(str(k))
    return out


def remote_tag(remote: dict | None) -> str:
    """'on vast.ai <instance>' for a sent run folder with remote.json, '' for a local run."""
    if not isinstance(remote, dict):
        return ""
    inst = remote.get("instance")
    if inst is not None and str(inst).strip():
        return f"on vast.ai {inst}"
    label = str(remote.get("label") or "").strip()
    return f"on vast.ai ({label})" if label else "on vast.ai"


def remote_run_record(remote: dict | None) -> dict | None:
    """The Fleet's run record of a sent run (matched by the entry id in remote.json, never by job name), or None."""
    if not isinstance(remote, dict):
        return None
    entry = remote.get("entry") or remote.get("send")
    if not entry:
        return None
    manager = vastui.SERVICES.manager
    fleet = getattr(manager, "fleet", None) if manager is not None else None
    fleet = fleet or getattr(vastui.SERVICES, "fleet", None)
    runs = getattr(fleet, "runs", None)
    if not callable(runs):
        return None
    try:
        return next((r for r in runs() or [] if isinstance(r, dict) and r.get("entry") == entry), None)
    except Exception:  # noqa: BLE001
        return None


def remote_stoppable(remote: dict | None) -> bool:
    """The Stop button of a sent run: only while the Fleet's record of that run (by its entry) says it runs."""
    rec = remote_run_record(remote)
    return bool(rec and rec.get("state") == "running")


def is_remote_running(job_dir: Path | None, remote: dict | None = None, status: dict | None = None) -> bool:
    """Whether a run folder with remote.json is currently active on vast.ai."""
    if remote is None:
        remote = read_remote(job_dir)
    if remote is None:
        return False
    if status is None and job_dir is not None:
        status = read_status(job_dir)
    state_str = str((status or {}).get("state") or "")
    if state_str in ("done", "stopped", "failed"):
        return False
    manager = vastui.SERVICES.manager
    if manager is not None and callable(getattr(manager, "sends", None)):
        try:
            for s in manager.sends() or []:
                if not isinstance(s, dict):
                    continue
                if ((remote.get("send") and s.get("id") == remote.get("send"))
                        or (remote.get("entry") and s.get("entry") == remote.get("entry"))
                        or (job_dir is not None and s.get("job") == job_dir.name)):
                    if s.get("state") in ("going", "waiting", "running"):
                        return True
                    if s.get("state") in ("done", "failed", "cancelled") and state_str not in ACTIVE_STATES:
                        return False
        except Exception:  # noqa: BLE001
            pass
    return state_str in ACTIVE_STATES


def run_badge(r: dict, training: Path | None) -> str:
    """The badge of a row of Earlier runs: an active state with nothing running behind it is "interrupted"."""
    rem, state_str = r.get("remote"), r["state"]
    if state_str not in ACTIVE_STATES:
        return state_str or "none"
    live = Path(r["path"]) == training if rem is None else is_remote_running(Path(r["path"]), rem, {"state": state_str})
    return state_str if live else "interrupted"


def stop_remote_run(remote: dict, job_dir: Path | None = None):
    """Stop a run with remote.json: a send that has not queued its run is cancelled; otherwise the Fleet stops that
    run only (Fleet.stop_entry: the run record of this entry, the agent's stop with --job). A refusal is raised as it
    is: never a second, wider stop (an instance-wide stop would hit whatever other paid run goes there)."""
    send_id = str(remote.get("send") or remote.get("entry") or "")
    entry = str(remote.get("entry") or remote.get("send") or "")
    manager = vastui.SERVICES.get_manager()
    if manager is not None and send_id and callable(getattr(manager, "get", None)) \
            and callable(getattr(manager, "cancel", None)):
        try:
            send = manager.get(send_id)
        except Exception:  # noqa: BLE001
            send = None
        if isinstance(send, dict) and vastui.send_can_cancel(send):
            return manager.cancel(send_id)
    fleet = getattr(manager, "fleet", None) if manager is not None else None
    fleet = fleet or vastui.SERVICES.get_fleet()
    fn = getattr(fleet, "stop_entry", None) if fleet is not None else None
    if not entry or not callable(fn):
        raise RuntimeError("Could not reach the vast.ai fleet to stop this run.")
    return fn(entry)


REMOTE_RACE_FINAL = ("done", "ended", "stopped", "error", "lost", "removed", "failed")
REMOTE_RACE_DISPLAY = {"queued": "starting", "pending": "starting", "running": "training", "done": "done",
                       "ended": "stopped", "stopped": "stopped", "error": "failed", "failed": "failed",
                       "lost": "interrupted", "removed": "stopped"}  # MT 0.9.0: a race record's state as a status word


def remote_race_state(info: dict | None) -> str:
    """A remote race's state (remote_race.json) as one of the Monitor's status words."""
    return REMOTE_RACE_DISPLAY.get(str((info or {}).get("state") or ""), "starting")


def remote_race_for(job_dir: str | Path | None, output_root: str | Path | None = None) -> tuple[Path | None, dict | None]:
    """`(race folder, remote_race.json)` when `job_dir` is a remote race's folder, or a run folder whose remote.json
    names a race (the race folder is its sibling under the output folder); else `(None, None)`."""
    if job_dir is None:
        return None, None
    job_dir = Path(job_dir)
    info = read_remote_race(job_dir)
    if info is not None:
        return job_dir, info
    remote = read_remote(job_dir)
    race = str((remote or {}).get("race") or "")
    if race and safe_relative(race):
        folder = (Path(output_root) if output_root else job_dir.parent) / race
        info = read_remote_race(folder)
        if info is not None:
            return folder, info
    return None, None


def remote_race_progress(info: dict | None) -> tuple[int, int, str]:
    """`(runs over, runs in all, current run's name)` of a remote race. A run that ended any way counts as over."""
    runs = [r for r in ((info or {}).get("runs") or []) if isinstance(r, dict)]
    over = sum(1 for r in runs if str(r.get("state") or "") in ("done", "stopped", "failed"))
    current = next((str(r.get("name") or "") for r in runs if r.get("state") == "running"), "")
    return over, len(runs), current


def remote_race_stoppable(info: dict | None) -> bool:
    return bool(info) and str(info.get("state") or "pending") not in REMOTE_RACE_FINAL


def stop_remote_race(info: dict):
    """Stop a whole remote race: a send that has not queued it is cancelled, else the Fleet stops the race's entry
    (`Fleet.stop_entry`: the agent's stop --race, which ends the current run cleanly and cancels the rest). A split
    race has one entry per run: each is stopped (a run that does not run is refused and skipped). A refusal is raised
    as it is: never an instance-wide stop."""
    if not info.get("split"):
        entry = str(info.get("entry") or "")
        if not entry:
            raise RuntimeError("The race has no Fleet entry on record, so nothing was stopped.")
        return stop_remote_run({"send": info.get("send") or entry, "entry": entry})
    manager = vastui.SERVICES.get_manager()
    fleet = getattr(manager, "fleet", None) if manager is not None else None
    fleet = fleet or vastui.SERVICES.get_fleet()
    fn = getattr(fleet, "stop_entry", None) if fleet is not None else None
    entries = [str(e) for e in (info.get("entries") or []) if e]
    if not entries or not callable(fn):
        raise RuntimeError("Could not reach the vast.ai fleet to stop this race.")
    stopped, why = [], ""
    for entry in entries:
        try:
            stopped.append(fn(entry))
        except Exception as e:  # noqa: BLE001  (a run that is not running is refused: the others go on)
            why = why or vastui.sentence(e)
    if not stopped:
        raise RuntimeError(why or "No run of the race is running, so nothing was stopped.")
    return stopped


def list_monitor_runs(output_root: str | Path) -> list[dict]:
    """Run folders with a status.json or remote.json under output_root, newest first, and the races on vast.ai
    (remote_race.json: `"race": True`, step / steps = runs over / runs in all)."""
    runs = list_runs(output_root)
    seen = {Path(r["path"]).name for r in runs}
    for r in runs:
        r["remote"] = read_remote(r["path"])
    root = Path(output_root)
    try:
        entries = sorted(root.iterdir())
    except OSError:
        entries = []
    for d in entries:
        if not d.is_dir() or d.name.startswith(".") or d.name in seen or (d / RACE_FILE).exists():
            continue
        rem = read_remote(d)
        if rem is None:
            continue
        try:
            mtime = (d / REMOTE_FILE).stat().st_mtime
        except OSError:
            mtime = 0.0
        runs.append({
            "name": d.name, "path": str(d), "state": "starting" if is_remote_running(d, rem, None) else "none",
            "step": 0, "steps": 0, "updated": mtime, "started": mtime, "remote": rem,
        })
    for race in list_remote_races(output_root):  # MT 0.9.0: races on vast.ai (read only; no local race action)
        over, total, _cur = remote_race_progress(race)
        runs.append({
            "name": race["name"], "path": race["path"], "state": remote_race_state(race), "step": over, "steps": total,
            "updated": race["updated"], "started": race["updated"], "race": True,
            "remote": {"instance": race.get("instance"), "send": None, "entry": None, "label": "race"},
        })
    runs.sort(key=lambda r: r["updated"], reverse=True)
    return runs


async def sync_samples(job_dir: Path, status: dict, view: dict | None = None, samples_box=None,
                       samples_hint=None) -> list[Path]:
    """Build players for any new sample WAVs in status.json whose path passes safe_relative BEFORE any file access."""
    job_dir = Path(job_dir)
    built = view["samples_built"] if view is not None else set()
    cards = view["step_cards"] if view is not None else {}
    gen = view["samples_gen"] if view is not None else 0
    samples = [s for s in (status.get("samples") or []) if isinstance(s, dict)]
    accepted: list[Path] = []
    for s in sorted(samples, key=lambda s: (s.get("step", 0), str(s.get("name", "")))):
        if view is not None and view["samples_gen"] != gen:  # the view was reset (another run): stop adding cards
            return accepted
        key = (s.get("step"), s.get("name"))
        if key in built:
            continue
        rel = s.get("path")
        if not rel or not isinstance(rel, str) or not safe_relative(rel):
            built.add(key)  # an unsafe path stays unsafe: handled, never looked at again
            continue
        wav = job_dir / rel
        try:
            wav.resolve().relative_to(job_dir.resolve())
        except (OSError, ValueError):
            built.add(key)  # outside the run folder: handled
            continue
        if not wav.is_file():
            if view is not None:  # the file may still be on its way: look a few more times, then give up on it
                missing = view.setdefault("samples_missing", {})
                missing[key] = missing.get(key, 0) + 1
                if missing[key] >= SAMPLE_FILE_TRIES:
                    built.add(key)
            continue
        built.add(key)
        accepted.append(wav)
        if samples_box is None:
            continue
        if samples_hint is not None:
            samples_hint.set_visibility(False)
        step = s.get("step")
        card_el = cards.get(step)
        if card_el is None:
            with samples_box:
                card_el = ui.column().classes("rz-step-card gap-2")
                with card_el:
                    ui.label(f"Step {step}" + (" (before training)" if step == 0 else "")).classes("rz-card-title rz-num")
            card_el.move(samples_box, target_index=0)
            cards[step] = card_el
        with card_el:
            with ui.row().classes("w-full items-center no-wrap gap-3"):
                ui.label(str(s.get("name"))).classes("rz-sample-name rulz-mono")
                with ui.element("div").classes("flex-1"):
                    await audio_player(job_dir, wav)
    return accepted


def build_power_card() -> None:
    """MT 0.11: the "When all work is done" card. Only a viewer on this computer gets the controls; the handlers check
    again. The live part reads watchers.after_queue_view() about every 2 seconds and updates its elements in place."""
    from ..power import ACTIONS, LABELS

    with card("When all work is done", "power_settings_new",
              "What this PC does once every run, send and download is over."):
        if not request_is_local():
            ui.label(REMOTE_ONLY_NOTE).classes("rz-hint").mark("power-remote-note")
            return
        watchers = _watchers()
        if watchers is None or not callable(getattr(watchers, "after_queue_view", None)):
            ui.label(NO_WATCHERS_NOTE).classes("rz-hint").mark("power-unavailable")
            return
        options = {a: LABELS[a] for a in ACTIONS}
        with ui.row().classes("w-full items-center gap-3"):
            choice = ui.select(options, value="nothing", label="Action").classes("w-56").mark("power-action")
            command = ui.input("Command to run", placeholder="For example: C:\\tools\\backup.bat").props("stack-label") \
                .classes("flex-1").mark("power-command")
            command.set_visibility(False)
            choice.on_value_change(lambda e: command.set_visibility(e.value == "command"))

            def arm() -> None:
                ok, msg = power_arm(str(choice.value), str(command.value or ""))
                (notify_ok if ok else notify_error)(msg)
                refresh()

            def disarm() -> None:
                ok, msg = power_disarm()
                (notify_ok if ok else notify_error)(msg)
                refresh()

            button("Arm", icon="bolt", on_click=arm).mark("power-arm")  # the view's one primary is the Stop button
            button("Disarm", icon="block", on_click=disarm).mark("power-disarm")
        lines_box = ui.column().classes("w-full gap-1").mark("power-lines")
        cancel_box = ui.row().classes("w-full items-center")  # the Cancel button exists only while counting
        seen: dict = {"key": None, "synced": False, "counting": False}

        def cancel() -> None:
            ok, msg = power_cancel()
            (notify_ok if ok else notify_error)(msg)
            refresh()

        def refresh() -> None:
            try:
                view = watchers.after_queue_view()
            except Exception as e:  # noqa: BLE001 - shown as a line; the next refresh tries again
                view = None
                lines = [vastui.sentence(e)]
            else:
                lines = after_queue_lines(view)
            if view and view.get("armed") and not seen["synced"]:  # show what is already armed, once
                seen["synced"] = True
                if view.get("action") in ACTIONS:
                    choice.set_value(view["action"])
                if view.get("action") == "command":
                    command.set_value(str(view.get("command") or ""))
            counting = bool(view and view.get("armed") and view.get("state") == "counting")
            if counting != seen["counting"]:
                seen["counting"] = counting
                cancel_box.clear()
                if counting:
                    with cancel_box:
                        button("Cancel", icon="close", on_click=cancel).mark("power-cancel")
            if lines != seen["key"]:
                seen["key"] = lines
                lines_box.clear()
                with lines_box:
                    for line in lines:
                        ui.label(line).classes("text-sm")

        refresh()
        ui.timer(2.0, refresh)


def build() -> None:
    st = state.get()
    view: dict = {"dir": None, "samples_built": set(), "step_cards": {}, "chart_key": None, "chart_at": 0.0,
                  "cp_key": None,
                  "runs_key": None, "runs_seen": None, "runs_labels": [], "log": None, "samples_busy": False, "runs": None, "runs_at": float("-inf"),
                  "runs_busy": False, "scores_key": None, "scores_list": [], "probe_summary": [], "score_step": None,
                  "race_key": None, "samples_gen": 0, "samples_missing": {}, "tick_busy": False, "tick_again": False,
                  "race_scan": {"job": None, "stamp": None, "at": float("-inf"), "dir": None}}

    def current_active_run() -> tuple[Path | None, bool]:
        if hasattr(state, "active_run"):
            folder, running = state.active_run(st)
            return (Path(folder) if folder is not None else None), bool(running)
        return st.jobs.current_job_dir(), st.jobs.is_running()

    def selected() -> Path | None:
        if st.monitor_job:
            return Path(st.monitor_job)
        current, _ = current_active_run()
        if current is not None:
            return current
        runs = view["runs"]  # no job of this install: the newest run folder (from the last scan)
        return Path(runs[0]["path"]) if runs else None

    with frame("monitor") as look:
        vast_ui = getattr(look, "vast_ui", None)
        with ui.row().classes("w-full items-center gap-3"):
            ui.label("Monitor").classes("rz-page-title")
            job_name = ui.label("").classes("rz-title rulz-mono")
            remote_label = ui.label("").classes("rz-hint rulz-mono").mark("remote-instance")
            remote_label.set_visibility(False)
            badge = StatusBadge("none")
            ui.space()
            back_btn = button("Back to the current run", icon="arrow_back")
            open_btn = button("Open folder", icon="folder_open")
            continue_btn = button("Continue", icon="play_arrow").mark("continue-run")
            continue_btn.set_visibility(False)
            use_btn = button("Use these settings", icon="tune").mark("use-settings")
            use_btn.set_visibility(False)
            stop_btn = button("Stop", icon="stop", kind="primary")
            stop_btn.set_visibility(False)

        if vast_ui is not None:
            vast_ui.build_sends_card()
            build_queue_card(st)  # not on a vast.ai instance: nothing advances the queue there

        build_power_card()  # MT 0.11: "When all work is done"

        remote_race_card = ui.column().classes("w-full").mark("remote-race-card")  # MT 0.9.0: a race on vast.ai
        with remote_race_card:
            with card("Race on vast.ai", "flag"):
                remote_race_box = ui.column().classes("w-full gap-2")
        remote_race_card.set_visibility(False)

        empty = ui.column().classes("w-full")
        with empty:
            with card("No run yet", "insights", "Start one on the Train page, or use the Wizard."):
                with ui.row().classes("gap-2"):
                    button("Open the Wizard", icon="auto_fix_high", on_click=lambda: ui.navigate.to("/wizard"))
                    button("Open Train", icon="tune", on_click=lambda: ui.navigate.to("/train"))

        live = ui.column().classes("w-full gap-4")
        with live:
            error_box = ui.row().classes("rz-banner items-center gap-2 no-wrap w-full").style(
                "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)")
            with error_box:
                ui.icon("error").classes("rz-err")
                error_label = ui.label("").classes("text-sm rz-err")
            error_box.set_visibility(False)

            race_card = ui.column().classes("w-full").mark("race-card")
            with race_card:
                with card("Race", "flag"):
                    race_box = ui.column().classes("w-full gap-2")
            race_card.set_visibility(False)

            with card("Progress", "timeline"):
                step_label = ui.label("").classes("text-sm rz-num")
                resumed_label = ui.label("").classes("rz-hint rz-num").mark("resumed-from")
                resumed_label.set_visibility(False)
                bar = ui.linear_progress(value=0, show_value=False).props('rounded size=8px aria-label="Training progress"')
                with ui.row().classes("w-full gap-3"):
                    metrics = {}
                    for key, label in (("loss", "Loss"), ("avg", "Average loss"), ("lr", "Learning rate"),
                                       ("eta", "Time left"), ("vram", "Peak VRAM")):
                        with ui.column().classes("rz-metric gap-0"):
                            ui.label(label).classes("k")
                            metrics[key] = ui.label("-").classes("v")

            ft_card = ui.column().classes("w-full").mark("finetune-card")
            with ft_card:
                with card("Full fine-tune", "tune", "The model's own weights are trained a window at a time."):
                    ft_lines_box = ui.column().classes("w-full gap-1")
            ft_card.set_visibility(False)

            with card("Loss", "show_chart"):
                chart = ui.echart(chart_options([], look.palette)).classes("w-full").style("height: 260px")
                look.on_change(lambda _: (chart.options.update(chart_options(chart.options["series"][0]["data"], look.palette)),
                                          chart.update()))

            held_loss_card = ui.column().classes("w-full").mark("held-loss-card")
            with held_loss_card:
                with card("Held-out loss", "show_chart", HELD_LOSS_HINT):
                    held_loss_line = ui.label("").classes("rz-hint")
                    held_loss_note = ui.label("").classes("rz-hint")
                    held_loss_chart = ui.echart(held_loss_chart_options([], look.palette)).classes("w-full") \
                        .style("height: 260px")
                    look.on_change(lambda _: (held_loss_chart.options.update(held_loss_chart_options(
                        held_loss_chart.options["series"][0]["data"], look.palette)), held_loss_chart.update()))
            held_loss_card.set_visibility(False)

            scores_card = ui.column().classes("w-full")
            with scores_card:
                with card("Scores", "analytics", SCORES_HINT):
                    held_out_line = ui.label("").classes("rz-hint")
                    held_out_line.set_visibility(False)
                    drift_chart = ui.echart(drift_chart_options([], look.palette)).classes("w-full") \
                        .style("height: 180px")
                    look.on_change(lambda _: (drift_chart.options.update(
                        drift_chart_options(view["probe_summary"], look.palette)), drift_chart.update()))
                    scores_table = ui.column().classes("w-full gap-0")
                    scores_detail = ui.column().classes("w-full gap-2")
            scores_card.set_visibility(False)

            with card("Samples", "music_note", "Renders during the run, newest step first."):
                samples_box = ui.column().classes("w-full gap-3")
                samples_hint = ui.label("No samples yet.").classes("rz-hint")

            with card("Checkpoints and exports", "inventory_2"):
                files_box = ui.column().classes("w-full gap-1")

            with card("Log", "terminal", "The last 200 lines of train.log."):
                log_box = ui.element("div").classes("rz-well w-full").style("max-height: 320px; overflow: auto")
                with log_box:
                    log_label = ui.label("")

        with card("Earlier runs", "history", "Run folders with a status.json in the output folder. Open one to look at it (read-only)."):
            runs_box = ui.column().classes("w-full gap-1")

        # ------------------------------------------------------------------------------------------------------
        def reset_view(job_dir: Path | None) -> None:
            view.update(dir=job_dir, samples_built=set(), step_cards={}, chart_key=None, cp_key=None, log=None,
                        scores_key=None, scores_list=[], probe_summary=[], score_step=None, ft_key=None,
                        samples_gen=view["samples_gen"] + 1, samples_missing={})  # a running sample builder stops
            ft_card.set_visibility(False)
            samples_box.clear()
            samples_hint.set_visibility(True)
            scores_card.set_visibility(False)
            scores_table.clear()
            scores_detail.clear()
            held_out_line.set_text("")
            held_out_line.set_visibility(False)
            files_box.clear()
            log_label.set_text("")
            error_box.set_visibility(False)
            error_label.set_text("")
            step_label.set_text("")
            resumed_label.set_visibility(False)
            bar.set_value(0)
            for metric in metrics.values():
                metric.set_text("-")
            chart.options["series"][0]["data"] = []
            chart.update()
            held_loss_card.set_visibility(False)
            drift_chart.options.update(drift_chart_options([], look.palette))
            drift_chart.update()

        async def show_step(step: int) -> None:
            view["score_step"] = step
            scores_detail.clear()
            job_dir = view["dir"]
            renders = [r for r in (view.get("scores_list") or [])
                       if isinstance(r, dict) and int(r.get("step") or 0) == int(step)]
            player_slots: list[tuple[ui.element, Path]] = []
            with scores_detail:
                ui.label(f"Step {step} renders" + (" (before training)" if step == 0 else "")) \
                    .classes("rz-card-title rz-num")
                if not renders:
                    ui.label("No probe renders for this step.").classes("rz-hint")
                    return
                for r in sorted(renders, key=lambda r: (str(r.get("probe") or ""), int(r.get("seed") or 0))):
                    probe = str(r.get("probe") or "")
                    seed = r.get("seed")
                    title = f"{probe} (seed {seed})" if seed is not None else probe
                    with ui.column().classes("rz-step-card gap-2").mark(f"render-{step}-{probe}-{seed}"):
                        with ui.row().classes("w-full items-center gap-3"):
                            ui.label(title).classes("rulz-mono text-sm rz-num")
                            if r.get("flagged"):
                                track = r.get("melody_track") or r.get("lyrics_track")
                                with ui.row().classes("rz-status warn items-center gap-1 no-wrap rz-warn") \
                                        .mark(f"flagged-render-{step}-{probe}-{seed}"):
                                    ui.icon("warning").classes("text-base")
                                    ui.label(f"Flagged: {track}" if track else "Flagged")
                        parts = [
                            f"Style (train): {fmt_score(r.get('style_train'))}",
                            f"Held-out: {fmt_score(r.get('style_held_out'))}",
                            f"Prompt match: {fmt_score(r.get('prompt_match'))}",
                            f"From start: {fmt_score(r.get('from_start'))}",
                            f"WER: {fmt_score(r.get('wer'))}",
                        ]
                        aes = r.get("aesthetics")
                        if isinstance(aes, dict):
                            aes_text = ", ".join(f"{k} {float(v):.2f}" for k, v in aes.items() if v is not None)
                            parts.append(f"Aesthetics: {aes_text or '-'}")
                        if r.get("melody") is not None:
                            m_track = f" ({r['melody_track']})" if r.get("melody_track") else ""
                            parts.append(f"Melody copy: {fmt_score(r.get('melody'))}{m_track}")
                        if r.get("lyrics") is not None:
                            l_track = f" ({r['lyrics_track']})" if r.get("lyrics_track") else ""
                            parts.append(f"Lyric overlap: {fmt_score(r.get('lyrics'))}{l_track}")
                        with ui.row().classes("w-full items-center gap-4"):
                            for part in parts:
                                ui.label(part).classes("text-xs rulz-muted rz-num")
                        if job_dir is not None and r.get("path") and safe_relative(str(r.get("path"))):
                            wav = job_dir / str(r.get("path"))
                            try:
                                wav.resolve().relative_to(job_dir.resolve())
                            except (OSError, ValueError):
                                wav = None
                            if wav is not None and wav.is_file():
                                holder = ui.element("div").classes("w-full")
                                player_slots.append((holder, wav))
            for holder, wav in player_slots:
                if job_dir is not None:
                    with holder:
                        await audio_player(job_dir, wav)

        def sync_scores(status: dict) -> None:
            raw_scores = status.get("scores")
            if not isinstance(raw_scores, list) or not raw_scores:
                scores_card.set_visibility(False)
                return
            scores = [r for r in raw_scores if isinstance(r, dict)]
            if not scores:
                scores_card.set_visibility(False)
                return
            scores_card.set_visibility(True)
            raw_summary = status.get("probe_summary")
            summary = [s for s in (raw_summary or []) if isinstance(s, dict)]
            if not summary:
                steps_seen = sorted({int(r.get("step") or 0) for r in scores})
                summary = [{"step": stp, "drift": None, "drift_spread": None, "held_out": None, "held_out_spread": None,
                            "wer_change": None, "wer_change_spread": None, "pq": None, "pq_spread": None,
                            "flagged": [{"probe": r.get("probe"), "seed": r.get("seed"),
                                         "track": r.get("melody_track") or r.get("lyrics_track")}
                                        for r in scores if int(r.get("step") or 0) == stp and r.get("flagged")]}
                           for stp in steps_seen]
            held_out = [str(p) for p in (status.get("held_out") or []) if isinstance(p, str)]
            key = (len(scores), len(summary), tuple(held_out),
                   tuple((s.get("step"), s.get("drift"), s.get("held_out"), s.get("wer_change"), s.get("pq"),
                          len(s.get("flagged") or [])) for s in summary))
            if key == view["scores_key"]:
                return
            view["scores_key"] = key
            view["scores_list"] = scores
            view["probe_summary"] = summary
            if isinstance(status.get("held_out"), list):
                held_out_line.set_text("Held-out songs: " + (", ".join(held_out) if held_out else "none"))
                held_out_line.set_visibility(True)
            else:
                held_out_line.set_visibility(False)
            drift_chart.options.update(drift_chart_options(summary, look.palette))
            drift_chart.update()
            scores_table.clear()
            with scores_table:
                with ui.element("div").classes("q-table__container q-table--bordered q-table__card w-full"):
                    with ui.element("table").classes("q-table q-table--horizontal-separator q-table--flat w-full") \
                            .style("font-size: 13px"):
                        with ui.element("thead"):
                            with ui.element("tr"):
                                for head in ("Step", "Style drift", "Held-out similarity", "WER change", "PQ",
                                             "Memorization"):
                                    with ui.element("th").classes("text-left"):
                                        ui.label(head)
                        with ui.element("tbody"):
                            for s in summary:
                                stp = int(s.get("step") or 0)
                                tr = ui.element("tr").classes("cursor-pointer").mark(f"score-step-{stp}")
                                tr.on("click", lambda _, step_val=stp: show_step(step_val))
                                with tr:
                                    with ui.element("td"):
                                        button(f"Step {stp}", on_click=lambda step_val=stp: show_step(step_val),
                                               kind="ghost").props("dense").classes("rz-num").mark(f"step-{stp}")
                                    with ui.element("td"):
                                        ui.label(fmt_pm(s.get("drift"), s.get("drift_spread"))).classes("rz-num")
                                    with ui.element("td"):
                                        ui.label(fmt_pm(s.get("held_out"), s.get("held_out_spread"))).classes("rz-num")
                                    with ui.element("td"):
                                        ui.label(fmt_pm(s.get("wer_change"), s.get("wer_change_spread"))) \
                                            .classes("rz-num")
                                    with ui.element("td"):
                                        ui.label(fmt_pm(s.get("pq"), s.get("pq_spread"))).classes("rz-num")
                                    with ui.element("td"):
                                        flagged = [f for f in (s.get("flagged") or []) if isinstance(f, dict)]
                                        if flagged:
                                            tracks = list(dict.fromkeys(
                                                str(f.get("track")) for f in flagged if f.get("track")))
                                            text = f"Flagged: {', '.join(tracks)}" if tracks else "Flagged"
                                            with ui.row().classes("rz-status warn items-center gap-1 no-wrap rz-warn") \
                                                    .mark(f"flagged-step-{stp}"):
                                                ui.icon("warning").classes("text-base")
                                                ui.label(text)
                                        else:
                                            ui.label("Clear").classes("rulz-muted")

        def is_current(job_dir: Path | None) -> bool:
            cur, running = current_active_run()
            return bool(job_dir and cur and Path(job_dir).resolve() == Path(cur).resolve() and running)

        def _run_matches(run_entry: dict, target: Path) -> bool:
            r_dir = run_entry.get("job_dir")
            if r_dir:
                try:
                    if Path(str(r_dir)).resolve() == Path(target).resolve():
                        return True
                except OSError:
                    pass
            return bool(run_entry.get("name") and str(run_entry.get("name")) == target.name)

        def current_race(job_dir: Path | None) -> tuple[Path | None, dict | None]:
            race_mgr = getattr(st, "race", None)
            race_dir: Path | None = None
            if race_mgr is not None:
                if callable(getattr(race_mgr, "current_job_dir", None)):
                    d = race_mgr.current_job_dir()
                    race_dir = Path(d) if d is not None else None
                elif getattr(race_mgr, "race_dir", None) is not None:
                    race_dir = Path(race_mgr.race_dir)
                elif getattr(race_mgr, "job_dir", None) is not None:
                    race_dir = Path(race_mgr.job_dir)
            if race_dir is not None:
                info = _read_race(race_dir)
                if info is not None:
                    race_running = bool(race_mgr is not None and callable(getattr(race_mgr, "is_running", None))
                                        and race_mgr.is_running())
                    runs = [r for r in (info.get("runs") or []) if isinstance(r, dict)]
                    if (race_running or job_dir is None or Path(job_dir).resolve() == Path(race_dir).resolve()
                            or any(_run_matches(r, job_dir) for r in runs)):
                        return race_dir, info
            if job_dir is not None:
                direct = _read_race(job_dir)
                if direct is not None:
                    return job_dir, direct
                d = sibling_race_dir(job_dir)
                if d is not None:
                    info = _read_race(d)  # the race's own file is read fresh; only which folder it is, is remembered
                    runs = [r for r in ((info or {}).get("runs") or []) if isinstance(r, dict)]
                    if info is not None and any(_run_matches(r, job_dir) for r in runs):
                        return d, info
                    view["race_scan"]["at"] = float("-inf")  # it is gone or no longer lists this run: search again
            return None, None

        def sibling_race_dir(job_dir: Path) -> Path | None:
            """The race folder next to `job_dir` that lists it as one of its runs. Reading every sibling's race.json
            costs a lot with hundreds of run folders (and more on a network drive), so the answer is kept for the
            run and searched again only when the output folder's listing changed or RACE_RESCAN_SECONDS passed."""
            cache = view["race_scan"]
            try:
                stamp = job_dir.parent.stat().st_mtime_ns
            except OSError:
                stamp = None
            if (cache["job"] == str(job_dir) and cache["stamp"] == stamp
                    and time.monotonic() - cache["at"] < RACE_RESCAN_SECONDS):
                return cache["dir"]
            found = None
            try:
                siblings = sorted(job_dir.parent.iterdir())
            except OSError:
                siblings = []
            for d in siblings:
                if not d.is_dir() or d.name.startswith("."):
                    continue
                info = _read_race(d)
                if info is not None:
                    runs = [r for r in (info.get("runs") or []) if isinstance(r, dict)]
                    if any(_run_matches(r, job_dir) for r in runs):
                        found = d
                        break
            cache.update(job=str(job_dir), stamp=stamp, at=time.monotonic(), dir=found)
            return found

        def sync_race(job_dir: Path | None, info: dict | None) -> dict | None:
            if info is None:
                race_card.set_visibility(False)
                view["race_key"] = None
                return None
            race_card.set_visibility(True)
            runs = [r for r in (info.get("runs") or []) if isinstance(r, dict)]
            setting = str(info.get("setting") or "")
            current_name = ""
            for r in runs:
                if r.get("state") == "running":
                    current_name = str(r.get("name") or "")
                    break
            if not current_name and job_dir is not None:
                for r in runs:
                    if _run_matches(r, job_dir):
                        current_name = str(r.get("name") or "")
                        break
            key = (info.get("name"), setting, info.get("state"), current_name, str(job_dir),
                   tuple((r.get("name"), r.get("value"), r.get("state"), r.get("job_dir")) for r in runs))
            if key == view.get("race_key"):
                return info
            view["race_key"] = key
            setting_label = _race_setting_label(setting)
            race_box.clear()
            with race_box:
                with ui.row().classes("w-full items-center gap-3"):
                    ui.label(f"Setting: {setting_label}").classes("text-sm").mark("race-setting-label")
                    if setting and setting.lower() != setting_label.lower():
                        ui.label(setting).classes("rulz-mono text-xs rulz-muted")
                    if current_name:
                        ui.space()
                        ui.label(f"Current run: {current_name}").classes("text-sm rulz-mono").mark("race-current-run")
                for r in runs:
                    r_name = str(r.get("name") or "")
                    r_val = r.get("value")
                    r_state = str(r.get("state") or "pending")
                    word, icon, tone = RACE_RUN_STATUS.get(r_state, STATUS.get(r_state, STATUS["none"]))
                    is_cur = bool(current_name and r_name == current_name)
                    with ui.row().classes("w-full items-center gap-3 no-wrap").mark(f"race-run-{r_name}"):
                        ui.label(r_name).classes("rulz-mono text-sm w-56 ellipsis")
                        ui.label(str(r_val if r_val is not None else "")).classes("rz-num rulz-mono text-sm w-24")
                        with ui.row().classes(f"rz-status {tone} items-center gap-1 no-wrap"):
                            ui.icon(icon).classes("text-base")
                            ui.label(word)
                        if is_cur:
                            with ui.row().classes("rz-status ok items-center gap-1 no-wrap"):
                                ui.icon("arrow_forward").classes("text-base")
                                ui.label("Current")
                with ui.row().classes("w-full items-center pt-1"):
                    ui.link("Compare the runs", "/compare").classes("rz-link text-sm").mark("compare-runs-link")
            return info

        def sync_finetune(status: dict) -> None:
            lines = finetune_lines(status.get("finetune"), int(status.get("step") or 0))
            key = tuple(lines)
            ft_card.set_visibility(bool(lines))
            if key == view.get("ft_key"):
                return
            view["ft_key"] = key
            ft_lines_box.clear()
            with ft_lines_box:
                for line in lines:
                    ui.label(line).classes("text-sm")

        def sync_files(job_dir: Path, status: dict, present: set) -> None:
            """`present`: which export entries exist on disk (looked up in the worker thread, see exports_present)."""
            cps = [str(c) for c in (status.get("checkpoints") or []) if c]
            raw_exports = status.get("exports") if isinstance(status.get("exports"), dict) else {}
            candidates = {str(k): str(v).strip() for k, v in raw_exports.items()
                          if isinstance(v, str) and v.strip()}
            if present:
                exports = {k: rel for k, rel in candidates.items() if k in present or not safe_relative(rel)}
            else:
                exports = candidates
            key = (tuple(cps), tuple(sorted(exports.items())))
            if key == view["cp_key"]:
                return
            view["cp_key"] = key
            files_box.clear()
            with files_box:
                if not cps and not exports:
                    ui.label("None yet.").classes("rz-hint")
                for rel in cps:
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.icon("save").classes("rz-ic-muted")
                        ui.label(rel).classes("rulz-mono text-sm flex-1")
                        button("Open folder", icon="folder_open",
                               on_click=lambda r=rel: open_path(job_dir, r)).props("dense")
                ordered_kinds = ([k for k in EXPORT_KEYS if k in exports]
                                 + [k for k in exports if k not in EXPORT_KEYS])
                for kind in ordered_kinds:
                    rel = exports[kind]
                    target = str(rel)  # MT: checked as text in open_path before any file access
                    with ui.row().classes("w-full items-center gap-2 no-wrap").mark(f"export-{kind}"):
                        ui.icon("inventory_2").classes("rz-ic-muted")
                        ui.label(f"{EXPORT_LABELS.get(kind, kind)}: {rel}") \
                            .classes("rulz-mono text-sm flex-1")
                        button("Open folder", icon="folder_open",
                               on_click=lambda t=target: open_path(job_dir, t)).props("dense")

        def open_path(job_dir: Path, rel: str | None) -> None:
            """Open a folder of the run in the file manager. The paths in status.json come from the run folder, which
            anyone can have planted: only a folder inside the run folder is opened (a file opens its folder). `rel`
            (None: the run folder itself) is checked as text (safe_relative) before anything resolves it."""
            if rel is not None and not safe_relative(str(rel)):
                ui.notify("Could not open the folder.")
                return
            target = run_folder_target(job_dir, job_dir if rel is None else job_dir / str(rel))
            if target is None or not open_folder(target):
                ui.notify("Could not open the folder.")

        async def scan_runs(root: Path) -> None:
            try:
                view["runs"] = await run.io_bound(list_monitor_runs, root)
            except Exception:  # noqa: BLE001 - the next scan tries again
                pass
            finally:
                view["runs_busy"] = False
                view["runs_at"] = time.monotonic()
            try:
                await tick()  # show the result now rather than at the next second
            except Exception:  # noqa: BLE001 - the client may be gone
                pass

        def sync_runs(active: tuple[Path | None, bool]) -> None:
            """The Earlier runs list; `active` is current_active_run()'s answer (that run is not interrupted)."""
            if not view["runs_busy"] and time.monotonic() - view["runs_at"] >= RUNS_SCAN_SECONDS:
                view["runs_busy"] = True
                background_tasks.create(scan_runs(st.output_root()), name="monitor-runs")
            runs = view["runs"]
            if runs is None:  # the first scan has not come back yet
                return
            training = Path(active[0]) if active[0] is not None and active[1] else None
            seen = (view["runs_at"], str(view["dir"]), str(training))
            if seen == view["runs_seen"]:  # only after a new scan: a remote run's badge reads the record of the sends
                return
            view["runs_seen"] = seen
            badges = [run_badge(r, training) for r in runs]
            texts = [(f"{r['step']} / {r['steps']}" if r["steps"] else "", fmt_when(r["updated"])) for r in runs]
            key = tuple((r["path"], b, remote_tag(r.get("remote"))) for r, b in zip(runs, badges)) + seen[1:]
            if key == view["runs_key"]:  # the same rows: a training run's new step changes two texts, not the list
                for labels, row_texts in zip(view["runs_labels"], texts):
                    for label, text in zip(labels, row_texts):
                        label.set_text(text)
                return
            view["runs_key"] = key
            view["runs_labels"] = []
            runs_box.clear()
            with runs_box:
                if not runs:
                    ui.label("No earlier runs in " + str(st.output_root())).classes("rz-hint")
                for r, r_badge, (step_text, when_text) in zip(runs, badges, texts):
                    rem = r.get("remote")
                    with ui.row().classes("w-full items-center gap-3 no-wrap"):
                        ui.label(r["name"]).classes("rulz-mono text-sm w-56 ellipsis")
                        StatusBadge(r_badge)
                        if rem is not None:
                            ui.label(remote_tag(rem)).classes("rz-hint rulz-mono text-xs")
                        view["runs_labels"].append((
                            ui.label(step_text).classes("rz-num rulz-muted text-sm w-24"),
                            ui.label(when_text).classes("rz-num rulz-muted text-sm flex-1")))
                        if str(Path(r["path"])) != str(view["dir"]):
                            button("Open", icon="visibility", on_click=lambda p=r["path"]: open_run(p)).props("dense")

        async def open_run(path: str) -> None:
            st.monitor_job = path
            await tick()

        async def back_to_current() -> None:
            st.monitor_job = ""
            await tick()

        async def _confirm_stop_run(job_dir: Path) -> None:
            try:
                queued = await run.io_bound(st.queue.is_running, job_dir)
            except OSError:
                queued = False
            if await confirm("Stop this run?", "The trainer saves a checkpoint and exports the LoRA first, then ends. "
                             "That can take a minute." + (" The run queue is paused." if queued else ""),
                             ok_label="Stop and save"):
                remote = read_remote(job_dir)
                if remote is not None:
                    try:
                        await run.io_bound(stop_remote_run, remote, job_dir)
                    except Exception as e:  # noqa: BLE001
                        notify_error(vastui.sentence(e))
                        return
                    notify_ok("Stop requested: the trainer saves a checkpoint and exports first.")
                    return
                if not is_current(job_dir):  # it ended while the dialog was open
                    notify_error("The run has already ended: nothing was stopped.")
                    return
                try:
                    request_stop(job_dir)
                except OSError as e:
                    notify_error(f"Could not ask the run to stop: {e.strerror or e}")
                    return
                notify_ok("Stop requested: the trainer saves a checkpoint and exports first.")

        async def _confirm_stop_local_race(race_mgr, was_running: bool) -> None:
            if not await confirm("Stop the race?", "The current run saves and exports; the runs not started yet are "
                                 "cancelled.", ok_label="Stop the race"):
                return
            still = callable(getattr(race_mgr, "is_running", None)) and race_mgr.is_running()
            if was_running and not still:  # it ended while the dialog was open
                notify_error("The race has already ended: nothing was stopped.")
                return
            try:
                race_mgr.request_stop()
            except OSError as e:
                notify_error(f"Could not ask the race to stop: {e.strerror or e}")
                return
            notify_ok("Stop requested: the current run saves and ends, and the rest of the race is stopped.")

        async def _confirm_stop_remote_race(info: dict) -> None:
            if await confirm("Stop the whole race?", "The run that is training saves a checkpoint and exports the LoRA "
                             "first, then the rest of the race is cancelled. That can take a minute.",
                             ok_label="Stop the race"):
                try:
                    await run.io_bound(stop_remote_race, info)
                except Exception as e:  # noqa: BLE001
                    notify_error(vastui.sentence(e))
                    return
                notify_ok("Stop requested: the current run saves and ends, and the rest of the race is cancelled.")

        async def continue_run() -> None:
            if view["dir"] is None:
                return
            new_dir = await open_continue_dialog(st, view["dir"])
            if new_dir is not None:
                await open_run(str(new_dir))

        async def use_settings() -> None:
            if view["dir"] is None:
                return
            try:
                loaded = await run.io_bound(formstore.read_run, view["dir"], dict(st.form), st.settings.hf_cache_dir)
            except (OSError, ValueError) as e:
                notify_error(e)
                return
            st.loaded_note = formstore.use_run(st.form, loaded)
            ui.navigate.to("/train")

        def compare_group(name: str) -> None:
            st.compare_group = name  # the Compare page opens with this race's runs together
            ui.navigate.to("/compare")

        def stop_remote_race_view():
            _, info = remote_race_for(view["dir"], st.output_root())
            if info is None or not remote_race_stoppable(info):
                return None
            return _confirm_stop_remote_race(info)

        def sync_remote_race(folder: Path | None, info: dict | None, job_dir: Path | None) -> None:
            if info is None or folder is None:
                remote_race_card.set_visibility(False)
                view["remote_race_key"] = None
                return
            remote_race_card.set_visibility(True)
            runs = [r for r in (info.get("runs") or []) if isinstance(r, dict)]
            key = (str(folder), info.get("state"), info.get("instance"), str(job_dir),
                   tuple((r.get("name"), r.get("state"), r.get("instance")) for r in runs))
            if key == view.get("remote_race_key"):
                return
            view["remote_race_key"] = key
            over, total, current = remote_race_progress(info)
            setting = str(info.get("setting") or "")
            label = _race_setting_label(setting)
            values = ", ".join(str(v) for v in (info.get("values") or []))
            own_folder = job_dir is not None and Path(job_dir) == folder
            remote_race_box.clear()
            with remote_race_box:
                with ui.row().classes("w-full items-center gap-3"):
                    ui.label(f"Setting: {label}" + (f" = {values}" if values else "")).classes("text-sm") \
                        .mark("remote-race-setting")
                    ui.label("split over the instances" if info.get("split") else "one after another on one instance") \
                        .classes("rz-hint")
                    ui.space()
                    if not own_folder and remote_race_stoppable(info):  # a run of the race is open: the race's own Stop
                        button("Stop the whole race", icon="stop",
                               on_click=lambda: stop_remote_race_view()).mark("stop-remote-race")
                ui.label(f"Runs over: {over} of {total}").classes("text-sm rz-num").mark("remote-race-progress")
                if current:
                    ui.label(f"Current run: {current}").classes("text-sm rulz-mono").mark("remote-race-current")
                for r in runs:
                    r_name = str(r.get("name") or "")
                    r_state = str(r.get("state") or "pending")
                    word, icon, tone = RACE_RUN_STATUS.get(r_state, STATUS.get(r_state, STATUS["none"]))
                    with ui.row().classes("w-full items-center gap-3 no-wrap").mark(f"remote-race-run-{r_name}"):
                        ui.label(r_name).classes("rulz-mono text-sm w-56 ellipsis")
                        if r.get("instance") is not None:
                            ui.label(f"on vast.ai {r['instance']}").classes("rz-hint rulz-mono text-xs")
                        with ui.row().classes(f"rz-status {tone} items-center gap-1 no-wrap"):
                            ui.icon(icon).classes("text-base")
                            ui.label(word)
                        if (folder.parent / r_name).is_dir() and (not job_dir or Path(job_dir) != folder.parent / r_name):
                            button("Open", icon="visibility",
                                   on_click=lambda p=str(folder.parent / r_name): open_run(p)).props("dense")
                with ui.row().classes("w-full items-center pt-1"):
                    button("Compare the runs", icon="compare", on_click=lambda n=folder.name: compare_group(n)) \
                        .props("dense").mark("compare-remote-runs-link")

        def stop():
            job_dir = view["dir"]
            rr_folder, rr_info = remote_race_for(job_dir, st.output_root())
            if rr_info is not None and rr_folder is not None and Path(job_dir) == rr_folder:
                return stop_remote_race_view()  # a remote race is never a local race: no RaceJob action on it
            remote = read_remote(job_dir)
            if remote is not None and (st.monitor_job or remote_stoppable(remote)):  # never a local race's Stop
                return _confirm_stop_run(job_dir) if remote_stoppable(remote) else None
            race_mgr = getattr(st, "race", None)
            _, race_info = current_race(job_dir)
            race_running = bool(race_mgr is not None and callable(getattr(race_mgr, "is_running", None))
                                and race_mgr.is_running())
            if race_mgr is not None and (race_running or (race_info is not None and is_current(job_dir))):
                return _confirm_stop_local_race(race_mgr, race_running)
            if remote is not None or not is_current(job_dir):
                return None
            return _confirm_stop_run(job_dir)

        # ------------------------------------------------------------------------------------------------------
        def gather() -> dict:
            """Everything one tick reads from disk (status.json, remote.json, race files, the log, the exports), in one
            go, in a worker thread: with many run folders or a slow drive these reads take long enough to freeze every
            page if they run on the event loop."""
            job_dir = selected()
            snap: dict = {"job_dir": job_dir, "active": current_active_run(), "race": (None, None),
                          "remote_race": (None, None), "remote": None, "status": None, "running": False,
                          "stoppable": False, "log": "", "present": set(), "is_current": False,
                          "can_continue": False, "can_reuse": False}
            snap["race"] = current_race(job_dir)  # also with no run chosen: a race that runs is shown through its run
            if job_dir is None:
                return snap
            snap["remote_race"] = remote_race_for(job_dir, st.output_root())  # MT 0.9.0: a race on vast.ai
            rr_folder, rr_info = snap["remote_race"]
            if rr_info is not None and rr_folder is not None and Path(job_dir) == rr_folder:
                return snap  # the race's own folder: its card is the view (no run to read)
            cur, running_now = snap["active"]
            snap["is_current"] = bool(cur and Path(job_dir).resolve() == Path(cur).resolve() and running_now)
            remote = read_remote(job_dir)
            status = read_status(job_dir)
            snap.update(remote=remote, status=status,
                        running=snap["is_current"] or is_remote_running(job_dir, remote, status),
                        stoppable=remote_stoppable(remote) if remote is not None else False,
                        log=tail_lines(job_dir / LOG_FILE, 200))
            snap["can_continue"] = remote is None and not snap["running"] and can_continue(job_dir)
            snap["can_reuse"] = has_settings(job_dir)
            if status:
                snap["present"] = exports_present(job_dir, status)
            return snap

        async def tick() -> None:
            """Read (worker thread), then draw. One tick runs at a time; a call that arrives meanwhile (a click on Open,
            a finished scan) makes one more round run, so the page never shows an older read than the newest request."""
            if view["tick_busy"]:
                view["tick_again"] = True
                return
            view["tick_busy"] = True
            try:
                while True:
                    view["tick_again"] = False
                    chosen = st.monitor_job
                    snap = await run.io_bound(gather)
                    if chosen != st.monitor_job:  # another run was chosen while reading: read that one
                        continue
                    apply_tick(snap)
                    if not view["tick_again"]:
                        break
            finally:
                view["tick_busy"] = False

        def apply_tick(snap: dict) -> None:
            job_dir = snap["job_dir"]
            if job_dir != view["dir"]:
                reset_view(job_dir)
            continue_btn.set_visibility(snap["can_continue"])
            use_btn.set_visibility(snap["can_reuse"])
            race_info = sync_race(job_dir, snap["race"][1])
            rr_folder, rr_info = snap["remote_race"]
            sync_remote_race(rr_folder, rr_info, job_dir)
            if rr_info is not None and rr_folder is not None and Path(job_dir) == rr_folder:
                empty.set_visibility(False)  # the race's own folder: its card is the view (no run, no local race action)
                live.set_visibility(False)
                open_btn.set_visibility(True)
                current_dir, _ = snap["active"]
                back_btn.set_visibility(bool(st.monitor_job and current_dir and Path(st.monitor_job) != Path(current_dir)))
                job_name.set_text(rr_folder.name)
                tag = remote_tag({"instance": rr_info.get("instance"), "label": "race"})
                remote_label.set_text(tag)
                remote_label.set_visibility(True)
                badge.set(remote_race_state(rr_info))
                stop_btn.set_visibility(remote_race_stoppable(rr_info))
                sync_runs(snap["active"])
                return
            has = job_dir is not None or race_info is not None
            empty.set_visibility(not has)
            live.set_visibility(has)
            open_btn.set_visibility(job_dir is not None)
            current_dir, _ = snap["active"]
            back_btn.set_visibility(bool(st.monitor_job and current_dir and Path(st.monitor_job) != Path(current_dir)))
            race_mgr = getattr(st, "race", None)
            race_running = bool(race_info is not None and race_mgr is not None
                                and callable(getattr(race_mgr, "is_running", None)) and race_mgr.is_running())
            if job_dir is not None:
                job_name.set_text(job_dir.name)
                remote = snap["remote"]
                tag = remote_tag(remote)
                remote_label.set_text(tag)
                remote_label.set_visibility(bool(tag))
                status = snap["status"]
                running = snap["running"]
                name = display_state(status, running)
                badge.set(name)
                # a sent run's Stop shows only while the Fleet's record of it (by its entry) runs
                can_stop = snap["stoppable"] if remote is not None else (running and name in ACTIVE_STATES)
                stop_btn.set_visibility(can_stop or (race_running and not st.monitor_job))
                if status:
                    update_progress(status, name)
                    sync_finetune(status)
                    sync_chart(status, name)
                    sync_held_loss(status)
                    sync_scores(status)
                    if not view["samples_busy"] and len(view["samples_built"]) < len(status.get("samples") or []):
                        view["samples_busy"] = True
                        background_tasks.create(run_samples(job_dir, status), name="monitor-samples")
                    sync_files(job_dir, status, snap["present"])
                else:
                    step_label.set_text("Waiting for the trainer to write its first status...")
                    bar.set_value(0)
                text = snap["log"]
                if text != view["log"]:
                    view["log"] = text
                    log_label.set_text(text)
                    if ui.context.client.has_socket_connection:
                        ui.run_javascript(f"const e = getHtmlElement({log_box.id}); if (e) e.scrollTop = e.scrollHeight;")
            else:
                remote_label.set_visibility(False)
                stop_btn.set_visibility(race_running and not st.monitor_job)
            sync_runs(snap["active"])

        async def run_samples(job_dir: Path, status: dict) -> None:
            try:
                await sync_samples(job_dir, status, view, samples_box, samples_hint)
            except Exception:  # noqa: BLE001 - a deleted client or a vanished file must not kill the timer
                pass
            finally:
                view["samples_busy"] = False

        def update_progress(status: dict, name: str) -> None:
            step, steps = int(status.get("step") or 0), int(status.get("steps") or 0)
            enc = status.get("encode") if isinstance(status.get("encode"), dict) else {}
            if name == "encoding" and enc.get("total"):
                step_label.set_text(f"Encoding songs: {enc.get('done', 0)} of {enc['total']}")
                bar.set_value(min(1.0, enc.get("done", 0) / enc["total"]))
            else:
                step_label.set_text(f"Step {step} of {steps}" if steps else "Step -")
                bar.set_value(min(1.0, step / steps) if steps else 0)
            resumed = resumed_text(status)
            resumed_label.set_text(resumed)
            resumed_label.set_visibility(bool(resumed))
            metrics["loss"].set_text(fmt_loss(status.get("loss")))
            metrics["avg"].set_text(fmt_loss(status.get("avg_loss")))
            lr = status.get("lr")
            metrics["lr"].set_text("-" if lr is None else f"{float(lr):.2e}")
            metrics["eta"].set_text(fmt_eta(status.get("eta_seconds")) if name in ACTIVE_STATES else "-")
            vram = status.get("peak_vram_gb")
            metrics["vram"].set_text("-" if vram is None else f"{float(vram):.1f} GB")
            error = status.get("error")
            error_box.set_visibility(bool(error))
            if error:
                error_label.set_text(str(error))

        def sync_chart(status: dict, name: str) -> None:
            """Draw the losses. Each drawing sends the whole curve to the browser, so while the run goes on a long one
            is drawn less often (1500 points: every 7.5 seconds): a few more points hardly change it."""
            losses = status.get("losses") if isinstance(status.get("losses"), list) else []
            key = (len(losses), losses[-1] if losses else None)
            drawn = view["chart_key"]
            if key == drawn:
                return
            now = time.monotonic()
            if drawn is not None and name in ACTIVE_STATES and len(losses) >= drawn[0] \
                    and now - view["chart_at"] < len(losses) / CHART_POINTS_PER_SECOND:
                return
            view.update(chart_key=key, chart_at=now)
            chart.options["series"][0]["data"] = losses
            chart.update()

        def sync_held_loss(status: dict) -> None:
            info = status.get("held_loss") if isinstance(status.get("held_loss"), dict) else {}
            points = info.get("points") if isinstance(info.get("points"), list) else []
            note = str(info.get("note") or "")
            held_loss_card.set_visibility(bool(points or note))
            held_loss_line.set_text("Measured on: " + ", ".join(str(s) for s in info.get("songs") or []))
            held_loss_note.set_text(note)
            held_loss_note.set_visibility(bool(note))
            if points != held_loss_chart.options["series"][0]["data"]:
                held_loss_chart.options["series"][0]["data"] = points
                held_loss_chart.update()

        back_btn.on_click(back_to_current)
        open_btn.on_click(lambda: open_path(view["dir"], None) if view["dir"] else None)
        stop_btn.on_click(stop)
        continue_btn.on_click(continue_run)
        use_btn.on_click(use_settings)
        ui.timer(0.05, tick, once=True)  # the first look, as soon as the page is up
        ui.timer(1.0, tick)
