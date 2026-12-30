# Adapted from apps/RulZ-Huggingface-Manager/rulz_hf_manager/ui/common.py (the page frame, confirm dialog, notify helpers)
"""Page frame (48 px top bar with the RulZ mark, the app name and the page links), status badge, dialogs."""
from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from nicegui import ui

from . import APP_NAME, state
from .jobs import ACTIVE_STATES, display_state
from .theme import LOGO_DARK, LOGO_LIGHT, PageLook, button, named

PAGES = (("Data", "dataset", "/data", "data"), ("Train", "tune", "/train", "train"),
         ("Monitor", "insights", "/monitor", "monitor"), ("Compare", "compare", "/compare", "compare"),
         ("Export", "inventory_2", "/export", "export"), ("Settings", "settings", "/settings", "settings"))

# state -> (word, icon, tone). Status is always a word plus an icon, never colour alone.
STATUS = {
    "starting": ("Starting", "hourglass_top", "ok"), "preparing": ("Preparing data", "fact_check", "ok"),
    "downloading": ("Downloading", "download", "ok"), "loading": ("Loading model", "memory", "ok"),
    "calibrating": ("Measuring memory", "speed", "ok"), "training": ("Training", "play_circle", "ok"),
    "evaluating": ("Evaluating", "analytics", "ok"), "exporting": ("Exporting", "inventory_2", "ok"),
    "done": ("Done", "check_circle", "ok"), "stopped": ("Stopped", "stop_circle", "warn"),
    "interrupted": ("Interrupted", "warning", "warn"), "failed": ("Failed", "error", "danger"),
    "none": ("No run", "radio_button_unchecked", "info"),
}


class StatusBadge:
    """A status as a word plus an icon, coloured by tone (ok green, warn amber, danger red)."""

    def __init__(self, status: str = "none") -> None:
        self.row = ui.row().classes("rz-status items-center gap-1 no-wrap")
        with self.row:
            self.icon = ui.icon("radio_button_unchecked").classes("text-base")
            self.label = ui.label("")
        self.set(status)

    def set(self, status: str) -> None:
        word, icon, tone = STATUS.get(status, STATUS["none"])
        self.icon.props(f'name="{icon}"')
        self.label.set_text(word)
        for t in ("ok", "warn", "danger", "info"):
            self.row.classes(remove=t)
        self.row.classes(add=tone)


def open_folder(path: str | Path) -> bool:
    """Show a folder in the system file manager (os.startfile on Windows, xdg-open elsewhere). Only ever a directory:
    opening a file would run it."""
    path = Path(path)
    if not path.is_dir():
        return False
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True


def notify_error(message: object) -> None:
    ui.notify(str(message), type="negative", multi_line=True)


def notify_ok(message: str) -> None:
    ui.notify(message, type="positive")


async def confirm(title: str, message: str = "", *, ok_label: str = "OK", primary: bool = True,
                  cancel_label: str = "Cancel") -> bool:
    with ui.dialog() as dialog, ui.card().classes("rulz-card w-[520px] max-w-[95vw] gap-3 p-5"):
        named(dialog, ui.label(title).classes("text-lg font-semibold"))
        if message:
            ui.label(message).classes("whitespace-pre-line text-sm rulz-muted")
        with ui.row().classes("w-full justify-end gap-2"):
            button(cancel_label, on_click=lambda: dialog.submit(False)).props("autofocus").mark("confirm-cancel")
            button(ok_label, on_click=lambda: dialog.submit(True), kind="primary" if primary else "secondary") \
                .mark("confirm-ok")
    return bool(await dialog)


async def choose(title: str, message: str, options: list[tuple[str, str]]) -> str | None:
    """A question with more than one way on, as [(value, label)]: the first is the recommended one (solid, and last in
    the row, as in `confirm`). Returns the value picked, None for Cancel or Esc."""
    with ui.dialog() as dialog, ui.card().classes("rulz-card w-[520px] max-w-[95vw] gap-3 p-5"):
        named(dialog, ui.label(title).classes("text-lg font-semibold"))
        if message:
            ui.label(message).classes("whitespace-pre-line text-sm rulz-muted")
        with ui.row().classes("w-full justify-end gap-2"):
            button("Cancel", on_click=lambda: dialog.submit(None))
            for i, (value, label) in reversed(list(enumerate(options))):
                button(label, on_click=lambda v=value: dialog.submit(v), kind="secondary" if i else "primary")
    return await dialog


def running_badge_state() -> str:
    """The top bar's badge: the state of the training job, "none" while nothing trains."""
    st = state.get()
    running = st.jobs.is_running()
    job_dir = st.jobs.current_job_dir()
    if not running or job_dir is None:
        return "none"
    from .jobs import read_status

    rec = st.jobs.record() or {}
    value = display_state(read_status(job_dir), True, rec.get("started"))
    return value if value in ACTIVE_STATES else "starting"


@contextmanager
def frame(active: str = "") -> Iterator[PageLook]:
    """The top bar and the content column of one page. Yields the tab's look (dark or light)."""
    look = PageLook()
    ui.page_title(APP_NAME)
    with ui.header().classes("rz-header"):
        with ui.row().classes("rz-header-row items-center gap-2 no-wrap"):
            with ui.link(target="/").props(f'aria-label="{APP_NAME}"') \
                    .classes("rz-brand row items-center gap-3 no-wrap") as brand:
                ui.element("img").props(f'src="{LOGO_DARK}" alt="RulZ"').classes("rz-logo rz-dark-only")
                ui.element("img").props(f'src="{LOGO_LIGHT}" alt="RulZ"').classes("rz-logo rz-light-only")
                ui.label("LLM TRAINER").classes("rz-wordmark gt-xs")
            # asks first on a page with unsaved changes; Ctrl+click still opens a new tab
            brand.on("click.exact.prevent", lambda: look.go("/"))
            ui.element("div").classes("w-3")
            for label, icon, target, key in PAGES:
                btn = ui.button(label, icon=icon, on_click=lambda t=target: look.go(t), color=None) \
                    .props("flat no-caps dense").classes("rz-nav-btn")
                if key == active:
                    btn.classes("rz-on")
            ui.space()
            badge_holder = ui.row().classes("items-center")
            with badge_holder:
                badge = StatusBadge("none")

            def refresh_badge() -> None:
                current = running_badge_state()
                badge_holder.set_visibility(current != "none")
                badge.set(current)

            refresh_badge()
            ui.timer(2.0, refresh_badge)
            toggle = ui.button(icon="light_mode", on_click=lambda: look.toggle(), color=None) \
                .props('flat round dense aria-label="Switch between the dark and the light look"') \
                .classes("rz-icon-btn")
            toggle.tooltip("Switch between the dark and the light look")

            def sync_icon(light: bool) -> None:
                toggle.props(f'icon="{"dark_mode" if light else "light_mode"}"')

            look.on_change(sync_icon)
            sync_icon(look.light)
    with ui.column().classes("rz-page"):
        yield look
