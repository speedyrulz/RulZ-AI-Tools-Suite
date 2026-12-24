"""The "Ready to train?" summary on the Recommend tab, above the three checks of the Dataset card (readiness.py says
what is in it)."""
from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

from .. import readiness
from . import common

FILES_SHOWN = 5  # file names in view before the rest is folded
HINT = "A summary of the checks on this page. It blocks nothing."
_LOOK = {readiness.FIX: ("error", "rz-err"), readiness.LOOK: ("warning", "rz-warn")}


class ReadyCard:
    """draw(report) redraws only when the report changed, so an opened file list stays open. draw(None) empties it."""

    def __init__(self, use_trigger: Callable[[str], Any], detect: Callable[[], Any]) -> None:
        self.box = ui.column().classes("w-full gap-1")
        self.use_trigger, self.detect = use_trigger, detect
        self.shown: Any = None

    def draw(self, report: readiness.Report | None) -> None:
        if self.box.is_deleted or report == self.shown:
            return
        self.shown = report
        self.box.clear()
        if report is None:
            return
        icon, tone = _LOOK.get(report.level, ("check_circle", "rz-ok") if report.complete
                               else ("help_outline", "rulz-muted"))
        with self.box:
            ui.label("Ready to train?").classes("text-sm font-semibold")
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon(icon).classes(tone)
                ui.label(report.level).classes(f"text-sm font-semibold {tone}")
            if report.line:
                ui.label(report.line).classes("text-xs rulz-muted")
            for item in report.items:
                if item.covered and not item.files:
                    continue
                self.draw_item(item)
            if report.elsewhere:
                ui.label("See also the warnings under Recommended settings.").classes("text-xs rulz-muted")
            ui.label(HINT).classes("text-xs rulz-faint")

    async def detect_here(self) -> None:
        with self.box:  # the button is redrawn when the number arrives: its own slot would be gone
            await self.detect()

    def draw_item(self, item: readiness.Item) -> None:
        icon, tone = _LOOK[item.level]
        # covered: the sentence is under Recommended settings; only the file names are new here
        text = f"{item.level}: {item.short if item.covered else item.text}"
        with ui.row().classes("items-start gap-2 no-wrap w-full"):
            ui.icon(icon).classes(tone)
            with ui.column().classes("gap-0 min-w-0"):
                ui.label(text).classes("text-sm")
                if item.files:
                    ui.label("Files: " + ", ".join(item.files[:FILES_SHOWN])).classes("text-xs rulz-muted rulz-mono")
                rest = item.files[FILES_SHOWN:]
                if rest:
                    with ui.expansion(f"{len(rest) + item.more} more", icon="folder_open").classes("w-full text-sm"):
                        ui.label("Also: " + ", ".join(rest)).classes("text-xs rulz-muted rulz-mono")
                        if item.more:
                            ui.label(f"and {item.more} more not listed").classes("text-xs rulz-muted")
                if item.fix:
                    common.secondary_button(f'Use "{item.fix}" as the trigger', "edit",
                                            lambda word=item.fix: self.use_trigger(word), small=True)
                if item.vram:
                    common.secondary_button("Detect", "memory", self.detect_here, small=True)
