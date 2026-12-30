"""The Monitor's Continue dialog: finish a run that ended early, or train a finished one further, in a new run folder
(rulzmusic.resume has the rules)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import run, ui

from .. import resume
from . import state
from .frame import ask, notify_error
from .jobs import JobError, read_status
from .runconfig import to_yaml
from .theme import button, named

KEEP = "keep"
CONSTANT = "constant"


def rate_text(source: resume.Source, cfg: dict[str, Any], checkpoint: int | None = None) -> str:
    """The learning rate the new run starts at and, when that is above where the old run was, why."""
    start, before = resume.start_lr(source, cfg, checkpoint)
    loop = resume.new_loop(cfg)
    base = loop.lr
    text = f"It starts at a learning rate of {start:.2e} ({start / base:.0%} of {base:.2e})."
    if source.finetune:
        return text + " A fine-tune goes on with a new schedule and a fresh optimizer: it is not an exact resume."
    if start > before * 1.001:
        was = "almost 0" if before < base / 100 else f"{before:.2e}"
        text += f" The old run was at {was} there, so the rate goes up again."
        if loop.lr_scheduler != CONSTANT:
            text += (f" The {loop.lr_scheduler} schedule now covers the new total. To train on gently, choose the constant "
                     "schedule and a low rate.")
    return text


def finish_text(source: resume.Source, reached: int = 0) -> str:
    """What Finish it does; `reached`: the last step status.json saw, which a crash can leave above the checkpoint."""
    text = f"Goes on from step {source.newest} to step {source.loop.steps} with the settings it was started with."
    if reached > source.newest:
        text += (f" The run had reached step {reached}, but its last checkpoint is from step {source.newest}: the "
                 "steps in between are trained again.")
    return text


async def open_continue_dialog(st: state.AppState, run_dir: Path) -> Path | None:
    """Ask how to go on from the run in `run_dir` and start it. Returns the new run's folder once the trainer was
    started, None when the user cancelled or the run cannot be continued (the reason is shown)."""
    def look() -> tuple[resume.Source, Path, int]:
        source = resume.find(run_dir)
        root = st.output_root()
        return source, root / resume.new_name(source, root), int((read_status(run_dir) or {}).get("step") or 0)

    try:
        source, new_dir, reached = await run.io_bound(look)
    except (ValueError, OSError) as e:
        notify_error(e)
        return None

    with ui.dialog() as dialog, ui.card().classes("rulz-card w-[560px] max-w-[95vw] gap-3 p-5").mark("continue-dialog"):
        named(dialog, ui.label(f"Continue {source.run.name}").classes("text-lg font-semibold"))
        modes = {"finish": "Finish it", "more": "Train more"} if source.can_finish else {"more": "Train more"}
        mode = ui.toggle(modes, value=next(iter(modes))).props("no-caps").mark("continue-mode")
        mode.set_visibility(len(modes) > 1)
        finish_label = ui.label(finish_text(source, reached)).classes("text-sm").mark("continue-finish-text")
        more_box = ui.column().classes("w-full gap-3")
        with more_box:
            if source.finetune:
                ui.label("Trains on from the fine-tune's saved delta file.").classes("text-sm")
            checkpoint = ui.select({s: f"Step {s}" + (" (newest)" if s == source.newest else "")
                                    for s in reversed(source.steps)} or {0: "-"},
                                   label="Go on from checkpoint", value=source.newest) \
                .props("outlined").classes("w-full").mark("continue-checkpoint")
            checkpoint.set_visibility(len(source.steps) > 1)
            steps = ui.number("Steps to add" if source.finetune else "New total number of steps",
                              value=source.more_steps, min=1, precision=0) \
                .props("outlined").classes("w-full rz-num").mark("continue-steps")
            lr = ui.number("Learning rate", value=source.loop.lr, format="%.2e").props("outlined step=any") \
                .classes("w-full rz-num").mark("continue-lr")
            old = source.loop.lr_scheduler
            scheduler = ui.select({KEEP: f"As before ({old})", CONSTANT: "Constant"}, label="Scheduler", value=KEEP) \
                .props("outlined").classes("w-full").mark("continue-scheduler")
            scheduler.set_visibility(old != CONSTANT)
        rate_label = ui.label("").classes("text-sm rz-num").mark("continue-rate")
        ui.label(f"New run: {new_dir.name}. {source.run.name} is not changed.").classes("text-sm") \
            .mark("continue-name")
        ui.label("The songs and their texts are read as they are now: if you changed them since, the new run trains on "
                 "the changed ones. " + (
                     "This run has a fixed list of excluded and trimmed songs, and the new run keeps it."
                     if source.config.exclude is not None or source.config.trim is not None else
                     "The same goes for the Exclude ticks and trims on the Dataset page.")).classes("rz-hint")
        error_label = ui.label("").classes("text-sm rz-err").mark("continue-error")
        with ui.row().classes("w-full justify-end gap-2"):
            button("Cancel", on_click=lambda: dialog.submit(None)).mark("continue-cancel")
            start_btn = button("Start", icon="play_arrow", kind="primary").mark("continue-start")

    def choices() -> dict[str, Any]:
        out: dict[str, Any] = {"hf_cache_dir": st.settings.hf_cache_dir}
        if mode.value == "finish":
            return out
        if steps.value is None or lr.value is None:
            raise ValueError("Give the number of steps and the learning rate.")
        out.update(steps=int(steps.value), scheduler=CONSTANT if scheduler.value == CONSTANT else None)
        if float(lr.value) != float(f"{source.loop.lr:.2e}"):  # the field shows it rounded: left alone, it stays exact
            out["lr"] = float(lr.value)
        if not source.finetune:
            out["checkpoint"] = int(checkpoint.value)
        return out

    def show_error(text: str) -> None:
        error_label.set_text(text)
        error_label.set_visibility(bool(text))

    def refresh() -> None:
        finish = mode.value == "finish"
        finish_label.set_visibility(finish)
        more_box.set_visibility(not finish)
        try:
            chosen = choices()
            cfg = resume.continuation(source, new_dir, **chosen)
            text, error = rate_text(source, cfg, chosen.get("checkpoint")), ""
        except (ValueError, TypeError, OSError) as e:
            text, error = "", str(e)
        rate_label.set_text(text)
        show_error(error)
        start_btn.set_enabled(not error and not starting["on"])

    fields = (mode, checkpoint, steps, lr, scheduler)
    starting = {"on": False}

    def set_starting(on: bool) -> None:
        """While Start reads the dataset, only Cancel (or closing the dialog) works."""
        starting["on"] = on
        for item in (*fields, start_btn):
            item.set_enabled(not on)

    def closed() -> bool:
        return dialog.is_deleted or not dialog.value or dialog.submitted.is_set()

    async def go() -> None:
        set_starting(True)
        try:
            cfg = await run.io_bound(resume.prepare, source, new_dir, **choices())
            if closed():  # cancelled while the dataset was read: nothing may start any more
                return
            st.jobs.start(new_dir, to_yaml(cfg))
        except (ValueError, TypeError, JobError) as e:
            error = str(e)
        except OSError as e:
            error = f"Could not start the trainer: {e}"
        else:
            dialog.submit(new_dir)
            return
        if not closed():
            set_starting(False)
            show_error(error)

    for field in fields:
        field.on_value_change(refresh)
    start_btn.on_click(go)
    refresh()
    return await ask(dialog)
