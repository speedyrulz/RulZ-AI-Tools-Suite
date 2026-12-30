"""The "Saved people" card of the Recommend tab: pick, rename, delete (people.py keeps them)."""
from __future__ import annotations

from typing import Any, Callable

from nicegui import background_tasks, ui

from .. import people
from . import common

HINT = ("A person is saved when you press Recommend settings with dataset folders. Picking a person clears this page, "
        "fills it for them and scans their folders.")
DELETE_DETAIL = "Only the saved entry is removed. No photos or files of this person are deleted."


def _warning_row() -> tuple[ui.row, ui.label]:
    with ui.row().classes("items-start gap-2 no-wrap") as row:
        ui.icon("warning").classes("rz-warn")
        label = ui.label("").classes("text-sm rz-warn min-w-0")
    return row, label


class PeopleCard:
    """pick(entry) is awaited when the user picks a person. The card is hidden until there is one to show."""

    def __init__(self, pick: Callable[[dict], Any]) -> None:
        self.pick = pick
        self.data: dict = {}
        self.quiet = False  # the page sets the select itself: not a pick
        self.card = common.section("Saved people", "group", "Fill the page for someone you trained before.")
        with self.card:
            self.problem_row, self.problem = _warning_row()
            self.select = ui.select({}, label="Person", value=None).props("outlined dense") \
                .classes("w-full max-w-xl")
            with ui.row().classes("gap-2"):
                self.rename_btn = common.secondary_button("Rename", "edit", self.rename, small=True)
                self.delete_btn = common.secondary_button("Delete", "delete", self.delete, small=True)
            self.note_row, self.note = _warning_row()
            ui.label(HINT).classes("text-xs rulz-muted")
        self.card.set_visibility(False)
        self.say("")
        self.select.on_value_change(lambda _: self.picked())
        self.buttons()

    def say(self, text: str) -> None:
        """A line about the picked person (a missing folder, a model that is gone); "" hides it."""
        if not self.note.is_deleted:
            self.note.set_text(text)
            self.note_row.set_visibility(bool(text))

    def buttons(self) -> None:
        for btn in (self.rename_btn, self.delete_btn):
            btn.set_enabled(self.select.value is not None)

    def picked(self) -> None:
        self.buttons()
        if self.quiet:
            return
        self.say("")
        entry = self.data.get(self.select.value)
        if entry is not None:
            background_tasks.create(self.pick(dict(entry)))

    def show(self, key: str | None) -> None:
        """Set the select without picking."""
        self.quiet = True
        try:
            self.select.set_value(key if key in self.data else None)
        finally:
            self.quiet = False
        self.buttons()

    def follow(self, folders: list, trigger: str) -> None:
        """The page's folders or trigger were changed by hand: the picked name no longer stands for the page."""
        entry = self.data.get(self.select.value)
        if entry is not None and (people.norm_set(folders) != people.norm_set(entry["folders"])
                                  or (entry["trigger"] and trigger.strip() != entry["trigger"])):
            self.say("")
            self.show(None)

    async def load(self) -> None:
        try:
            data, problem = await common.io(people.read)
        except Exception as e:  # noqa: BLE001 - the page works without it
            data, problem = {}, f"Could not read the saved people: {e}"
        if self.card.is_deleted:
            return
        key = self.select.value
        self.data = data
        self.quiet = True
        try:
            self.select.set_options(people.options(data), value=key if key in data else None)
        finally:
            self.quiet = False
        self.problem.set_text(problem)
        self.problem_row.set_visibility(bool(problem))
        self.card.set_visibility(bool(data) or bool(problem))
        self.buttons()

    async def change(self, fn: Callable, *args: Any) -> None:
        try:
            await common.io(fn, *args)
        except OSError as e:
            ui.notify(f"The saved people could not be written: {e}", type="warning")
        await self.load()

    async def rename(self) -> None:
        key, entry = self.select.value, self.data.get(self.select.value)
        if entry is None:
            return
        with self.card:
            with common.named_dialog("Rename this person") as dialog, ui.card().classes("rulz-card gap-3 p-4"):
                ui.label("Rename this person").classes("rz-dialog-title")
                name = ui.input(label="Name", value=entry["name"]).props("outlined dense autofocus").classes("w-80")
                with ui.row().classes("w-full justify-end gap-2"):
                    common.secondary_button("Cancel", on_click=lambda: dialog.submit(None))
                    common.secondary_button("Save name", on_click=lambda: dialog.submit(name.value))
            new = await common.answer_of(dialog)
        if new and new.strip():
            await self.change(people.rename, key, new)

    async def delete(self) -> None:
        key, entry = self.select.value, self.data.get(self.select.value)
        if entry is None:
            return
        with self.card:
            if not await common.confirm(f"Delete {entry['name']}?", "Delete entry", DELETE_DETAIL):
                return
        self.say("")
        await self.change(people.delete, key)
