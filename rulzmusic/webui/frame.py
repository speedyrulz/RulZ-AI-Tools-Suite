# Adapted from apps/RulZ-Huggingface-Manager/rulz_hf_manager/ui/common.py (the page frame, confirm dialog, notify helpers)
"""Page frame (48 px top bar with the RulZ mark, the app name and the page links), status badge, dialogs."""
from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from nicegui import ui

from . import APP_NAME, state, vastui
from . import settings as settings_mod
from .app import make_vast_ui
from .jobs import ACTIVE_STATES, display_state
from .theme import LOGO_DARK, LOGO_LIGHT, PageLook, button, named

PAGES = (("Wizard", "auto_fix_high", "/wizard", "wizard"), ("Dataset", "library_music", "/dataset", "dataset"),
         ("Train", "tune", "/train", "train"), ("Monitor", "insights", "/monitor", "monitor"),
         ("Compare", "compare", "/compare", "compare"), ("Try it", "music_note", "/tryit", "tryit"), ("Rent GPUs", "cloud_queue", "/rent", "rent"),
         ("Fleet", "dns", "/fleet", "fleet"), ("Settings", "settings", "/settings", "settings"))

# state -> (word, icon, tone). Status is always a word plus an icon, never colour alone.
STATUS = {
    "starting": ("Starting", "hourglass_top", "ok"), "downloading": ("Downloading", "download", "ok"),
    "encoding": ("Encoding", "graphic_eq", "ok"), "training": ("Training", "play_circle", "ok"),
    "analysing": ("Analysing", "equalizer", "ok"), "transcribing": ("Transcribing", "lyrics", "ok"),
    "timing": ("Timing lyrics", "timer", "ok"),
    "captioning": ("Captioning", "subtitles", "ok"), "separating": ("Separating", "call_split", "ok"),
    "comparing": ("Comparing", "compare_arrows", "ok"),
    "sampling": ("Sampling", "music_note", "ok"), "scoring": ("Scoring", "analytics", "ok"), "exporting": ("Exporting", "inventory_2", "ok"),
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
        self._shown: tuple | None = None
        self.set(status)

    def set(self, status: str) -> None:
        look = STATUS.get(status, STATUS["none"])
        if look == self._shown:  # the pages call this every second or two: an unchanged badge is not sent again
            return
        self._shown = look
        word, icon, tone = look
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


def request_is_local() -> bool:
    """Whether the browser that sent this page's request is on this computer (every handler checks again). No request
    counts as remote; a test client counts as local, as in app.build_kit."""
    try:
        req = ui.context.client.request
    except (AttributeError, RuntimeError):
        return False
    if req is None:
        return False
    if getattr(getattr(req, "client", None), "host", "") == "testclient":
        return True
    return bool(vastui.is_local_viewer(req))


async def ask(dialog: ui.dialog) -> Any:
    """Open a dialog made for one question, wait for its answer and delete it (a closed dialog stays on the page)."""
    try:
        return await dialog
    finally:
        if not dialog.is_deleted:  # it goes by itself with its page
            dialog.delete()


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
    return bool(await ask(dialog))


def running_badge_state() -> str:
    st = state.get()
    running = st.jobs.is_running()
    job_dir = st.jobs.current_job_dir()
    if not running or job_dir is None:
        return "none"
    from .jobs import read_status

    status = read_status(job_dir)
    value = display_state(status, True)
    return value if value in ACTIVE_STATES else "starting"


@contextmanager
def frame(active: str = "") -> Iterator[PageLook]:
    """The top bar and the content column of one page. Yields the tab's look (dark or light)."""
    look = PageLook()
    damaged = settings_mod.take_warning()  # a damaged settings file was kept aside: tell the user once
    if damaged:
        ui.notify(damaged, type="warning", multi_line=True, timeout=0, close_button=True)
    vast_ui = make_vast_ui(active)
    look.vast_ui = vast_ui  # type: ignore[attr-defined]
    ui.page_title(APP_NAME)
    with ui.header().classes("rz-header"):
        with ui.row().classes("rz-header-row items-center gap-2 no-wrap"):
            with ui.link(target="/").props(f'aria-label="{APP_NAME}"') \
                    .classes("rz-brand row items-center gap-3 no-wrap") as brand:
                ui.element("img").props(f'src="{LOGO_DARK}" alt="RulZ"').classes("rz-logo rz-dark-only")
                ui.element("img").props(f'src="{LOGO_LIGHT}" alt="RulZ"').classes("rz-logo rz-light-only")
                ui.label("MUSIC TRAINER").classes("rz-wordmark gt-xs")
            # asks first on a page with unsaved changes; Ctrl+click still opens a new tab
            brand.on("click.exact.prevent", lambda: look.go("/"))
            ui.element("div").classes("w-3")
            with ui.row().classes("rz-nav items-center gap-2 no-wrap"):
                for label, icon, target, key in PAGES:
                    if key in ("rent", "fleet") and vast_ui is None:  # MT 0.9.0: the Fleet tab hides like Rent GPUs
                        continue
                    btn = ui.button(label, icon=icon, on_click=lambda t=target: look.go(t), color=None) \
                        .props("flat no-caps dense").classes("rz-nav-btn")
                    if key == active:
                        btn.classes("rz-on")
            ui.space()
            if vast_ui is not None:
                vast_ui.build_chip()
                vast_ui.paint_chip(vast_ui.watch.snapshot())
                ui.timer(1.0, vast_ui.kit.while_connected(vast_ui.tick))
                ui.timer(0.05, vast_ui.restore_run_on, once=True)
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
