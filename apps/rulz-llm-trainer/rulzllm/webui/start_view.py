"""A run that continues from an earlier one (config `start`, rulzllm.starting), as the pages show it: the Train page's
"Starting point" card and the words the other pages use. The helpers at the top are pure; no torch.

The earlier run is only read here. (The run queue pins the checkpoint a queued run starts from: train_queue.)
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import ui

from rulzllm import config as rcfg
from rulzllm import keep, starting

from . import runconfig
from .jobs import CONSOLE_FILE, safe_job_name, tail_lines
from .runconfig import config_of, start_problem as problem
from .runconfig import plain_start as plain
from .theme import button
from .widgets import card

# starting.StartUnknown's way out, which only "Continue without this check" offers (tests/test_webui_start.py holds
# the trainer's message to it)
UNCHECKED_MARK = "Set start.unchecked to true"
DATA_HINTS = {
    "all": "Every row in your data files except the held-out ones, also those the earlier run already trained. That "
           "protects against forgetting, so keep the old files on the Data page.",
    "new": "Rows that an earlier run already trained are left out, so the run is shorter but can forget some of what "
           "was learned. A long session counts as trained even if only its start was.",
}


def run_name(folder: Any) -> str:
    return Path(str(folder or "")).name


def zero_label(start: dict | None) -> str:
    """Step 0 in a list of steps: "base (step 0)", or for a continued run what it started from."""
    if not (isinstance(start, dict) and start.get("run")):
        return "base (step 0)"
    return f"step 0 ({keep.zero_name({'start': start})})"


def can_continue(folder: str | Path) -> bool:
    """Whether a new run can start from the run in `folder`: it has a complete checkpoint."""
    return bool(starting.complete_steps(folder))


def checkpoints(parent: str | Path) -> tuple[dict[int, str], int | None]:
    """The checkpoint picker's labels, and the step a run continues from when none is chosen (starting.pick's: the
    lowest held-out loss of those on disk, else the newest)."""
    steps = starting.complete_steps(parent)
    if not steps:
        return {}, None
    try:  # the newest checkpoint holds the whole history of the held-out loss
        held = starting._state(parent, steps[-1]).get("held_out")  # noqa: SLF001
    except (OSError, ValueError):
        held = None
    best = keep.best_of(held, steps)
    labels = {}
    for step in steps:
        own = keep.best_of(held, [step])
        text = f"Step {step}, " + (f"held-out loss {own[1]:.4f}" if own else "held-out loss not measured")
        labels[step] = text + (" (best)" if best and step == best[0] else "")
    return labels, best[0] if best else steps[-1]


def locked_values(parent: str | Path) -> dict[str, Any] | None:
    """The earlier run's values of the fields a continued run cannot change (runconfig.START_LOCKED), or None."""
    cfg = config_of(parent)
    if cfg is None:
        return None
    values = runconfig.form_from_dict(rcfg.to_dict(cfg))
    return {k: values[k] for k in runconfig.START_LOCKED}


def held_out_differs(form: dict[str, Any], parent: str | Path) -> str | None:
    """A warning when "Keep chats together" is not as the earlier run had it, else None."""
    cfg = config_of(parent)
    if cfg is None or bool(form.get("held_out_stable")) == bool(cfg.data.held_out.stable):
        return None
    name = run_name(parent)
    if form.get("held_out_stable"):
        return (f"Keep chats together (Data page) is on, but {name} was trained with it off. Chats that {name} had on "
                "both sides of its held-out split are then left out. Turn it off to use them.")
    return (f"Keep chats together (Data page) is off, but {name} was trained with it on. New chats are then split row by "
            f"row. Turn it on to split them as {name} did.")


def _same_folder(a: str, b: str) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, ValueError, RuntimeError):
        return False


def _refusal_in(folder: str | Path | None, log_name: str, parent: str) -> str | None:
    """The unknown-history refusal in the log of the job in `folder`, when it was about `parent`."""
    if not folder:
        return None
    lines = [ln for ln in tail_lines(Path(folder) / log_name, 40).splitlines() if UNCHECKED_MARK in ln]
    if not lines:
        return None
    cfg = config_of(folder)
    if cfg is None or not cfg.start.run or not _same_folder(cfg.start.run, parent):
        return None
    line = lines[-1]
    at = line.find("What ")
    return line[at:] if at >= 0 else line


def unknown_refusal(st: Any, parent: str) -> str | None:
    """Why a start, a data check or a fit check from `parent` was refused for not knowing what it trained, or None.
    Only then is "Continue without this check" offered."""
    jobs = [(st.jobs, CONSOLE_FILE), (st.prep, st.prep.log_name), (st.fit, st.fit.log_name)]
    for job, log_name in jobs:
        if not job.is_running() and (found := _refusal_in(job.current_job_dir(), log_name, parent)):
            return found
    for row in st.queue.peek().get("recent") or []:
        if row.get("result") == "failed" and UNCHECKED_MARK in str(row.get("text") or ""):
            if found := _refusal_in(row.get("job_dir"), CONSOLE_FILE, parent):
                return found
    return None


def about(status: dict | None) -> list[str]:
    """The Monitor's lines under a continued run's name."""
    start = (status or {}).get("start")
    if not isinstance(start, dict) or not start.get("run"):
        return []
    try:
        return starting.about(start, measures=not status.get("held_out_note"))
    except (KeyError, TypeError, ValueError):
        return []


def data_lines(report: dict | None) -> tuple[list[str], str]:
    """(what the data of a continued run is made of, why nothing is held out or "") from a data check's report."""
    report = report or {}
    start, split = report.get("start"), report.get("held_out")
    if not isinstance(start, dict) or not isinstance(split, dict) or not isinstance(split.get("start"), dict):
        return [], ""
    try:
        lines = starting.lines(start, split)
        why = starting.nothing_held_out(split) or ""
    except (KeyError, TypeError, ValueError):  # a report of another version
        return [], ""
    if start.get("unknown"):
        lines.append(f"What the earlier runs trained is not fully known. {starting.UNKNOWN}")
    return lines, why


# ------------------------------------------------------------------------------------------------------------------
# The Train page's card
# ------------------------------------------------------------------------------------------------------------------

def _warn(text: str, mark: str) -> None:
    with ui.row().classes("items-start gap-2 no-wrap w-full"):
        ui.icon("warning").classes("text-base rz-warn")
        ui.label(text).classes("text-sm rz-warn min-w-0").style("overflow-wrap: anywhere").mark(mark)


def starting_card(st: Any, form: dict[str, Any], registry: dict[str, ui.element],
                  reload_with: Callable[..., None]) -> Callable[[], None]:
    """Build the "Starting point" card where the caller is; returns the function that brings it up to date (cheap when
    nothing changed)."""
    with card("Starting point", "restart_alt", "What the LoRA is before the first step: a new one on the base model, "
                                              "or the one an earlier run trained."):
        body = ui.column().classes("w-full gap-2").mark("start-card")
    seen: dict[str, Any] = {"key": None}

    def set_value(key: str, value: Any) -> None:
        form[key] = value
        st.save_form()
        refresh()

    def stop_continuing() -> None:
        name = run_name(form.get("start_run"))
        form.update(start_run="", start_step=None, start_data="all", start_unchecked=False)
        reload_with(f"The run starts from the base model now. The LoRA settings stay as {name} had them.")

    def take_locked(parent: str) -> None:
        values = locked_values(parent)
        if values:
            form.update(values)
            reload_with(f"Took the LoRA settings and Base weights of {run_name(parent)}.")

    def refresh() -> None:
        parent = str(form.get("start_run") or "").strip()
        if not parent:
            key: tuple = ("base",)
            why = refusal = differs = None
            choices, best = {}, None
        else:
            job_dir = st.output_root() / safe_job_name(str(form.get("name") or ""))
            why = problem(form, job_dir)
            choices, best = checkpoints(parent)
            refusal = None if form.get("start_unchecked") else unknown_refusal(st, parent)
            differs = held_out_differs(form, parent)
            key = (parent, form.get("start_step"), form.get("start_data"), bool(form.get("start_unchecked")), why,
                   tuple(choices.items()), refusal, differs)
        if seen["key"] == key:
            return
        seen["key"] = key
        body.clear()
        registry.pop("start_step", None)
        with body:
            if not parent:
                ui.label("Base model").classes("text-sm font-medium")
                ui.label("To go on from an earlier run instead, press Continue from this run next to it on the Monitor "
                         "page.").classes("rz-hint")
                return
            name = run_name(parent)
            with ui.row().classes("w-full items-center gap-3"):
                with ui.column().classes("gap-0 flex-1 min-w-[14rem]"):
                    ui.label(f"Continue from {name}").classes("text-sm font-medium").mark("start-from")
                    ui.label(parent).classes("rz-hint rulz-mono").style("overflow-wrap: anywhere")
                button("Start from the base model instead", icon="undo", on_click=stop_continuing) \
                    .mark("start-base")
            ui.label(f"This run starts with the LoRA that {name} had at the checkpoint below, instead of from the base "
                     f"model. {name} is only read and nothing in it changes. Once the new run has started it keeps its "
                     f"own copy of what it needs, so {name} can be deleted later.").classes("text-sm")
            if why:
                _warn(plain(why), "start-problem")
                if ("lora." in why or "model.base_format" in why) and locked_values(parent):
                    button(f"Use the settings of {name}", icon="settings_backup_restore",
                           on_click=lambda: take_locked(parent)).mark("start-take-locked")
            step = form.get("start_step")
            options = dict(choices)
            if step is not None and step not in options:
                options[step] = f"Step {step}, not there any more"
            with ui.row().classes("w-full gap-6 items-start"):
                if options:
                    select = ui.select(options, label="Checkpoint", value=best if step is None else step,
                                       on_change=lambda e: set_value("start_step", e.value)) \
                        .props("outlined dense").classes("w-80").mark("start-step")
                    registry["start_step"] = select
                with ui.column().classes("gap-0 flex-1 min-w-[16rem]"):
                    ui.label("Rows to train").classes("rz-hint")
                    value = form.get("start_data")
                    ui.radio(runconfig.START_DATA_CHOICES, value=value,
                             on_change=lambda e: set_value("start_data", e.value)).props("inline").mark("start-data")
                    ui.label(DATA_HINTS.get(value, "")).classes("rz-hint")
            ui.label(f"Either way, rows that {name} held out stay held out and are never trained, and rows it trained "
                     "are never held out. Only new rows are split.").classes("rz-hint")
            ui.label(f"Rank, Alpha, rsLoRA, Layers, Leave out and Base weights are locked to what {name} used, because "
                     "the new run goes on training that same LoRA. The model can still be changed, for example when "
                     "the same model is now in another folder.").classes("rz-hint")
            if differs:
                _warn(differs, "start-held-out")
            if form.get("start_unchecked"):
                _warn(f"Continuing without the check of what {name} was trained on. {starting.UNKNOWN}",
                      "start-unchecked")
                button("Turn the check back on", icon="rule",
                       on_click=lambda: set_value("start_unchecked", False)).mark("start-check-again")
            elif refusal:
                _warn(plain(refusal), "start-unknown")
                button("Continue without this check", icon="warning",
                       on_click=lambda: set_value("start_unchecked", True)).mark("start-uncheck")

    refresh()
    return refresh
