"""Small building blocks the pages share: cards, folder and file fields, form fields bound to a dict."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from nicegui import ui

from .pickers import pick_file, pick_folder
from .theme import button


def set_hint(element: ui.element, hint: str) -> None:
    """Set a Quasar `hint` prop. Not through `.props("hint=...")`: that string is parsed as Python and a path with
    backslashes in it fails."""
    element._props["hint"] = hint  # noqa: SLF001
    element.update()


@contextmanager
def card(title: str = "", icon: str = "", hint: str = "", classes: str = "") -> Iterator[ui.card]:
    """A `panel` card: 1 px border, radius 12."""
    with ui.card().classes(f"rulz-card w-full gap-3 p-4 {classes}").props("flat") as c:
        if title:
            with ui.row().classes("items-center gap-2 no-wrap w-full"):
                if icon:
                    ui.icon(icon).classes("rz-sec-icon")
                with ui.column().classes("gap-0"):
                    ui.label(title).classes("rz-card-title")
                    if hint:
                        ui.label(hint).classes("rz-hint")
        yield c


def page_title(title: str, subtitle: str = "") -> None:
    ui.label(title).classes("rz-page-title")
    if subtitle:
        ui.label(subtitle).classes("text-sm rulz-muted")


def folder_input(label: str, value: str = "", *, title: str = "Choose a folder", hint: str = "",
                 on_pick: Callable[[], Any] | None = None) -> ui.input:
    """A text field with a Browse button that opens the server-side folder picker."""
    with ui.row().classes("w-full items-center no-wrap gap-2"):
        field = ui.input(label, value=value).props("outlined dense input-class=rulz-mono").classes("flex-1 min-w-0")
        if hint:
            set_hint(field, hint)

        async def browse() -> None:
            chosen = await pick_folder(title, field.value)
            if chosen:
                field.set_value(chosen)
                if on_pick is not None:
                    result = on_pick()
                    if hasattr(result, "__await__"):
                        await result

        button("Browse", icon="folder_open", on_click=browse)
    return field


def show_error(el: ui.element, message: str | None) -> None:
    """Show `message` under a field as Quasar's error state (None clears it). Not through `.props(...)`: see set_hint."""
    if message:
        el._props["error"] = True  # noqa: SLF001
        el._props["error-message"] = message  # noqa: SLF001
    else:
        el._props["error"] = False  # noqa: SLF001
        el._props.pop("error-message", None)  # noqa: SLF001
    el.update()


def bound_fields(form: dict[str, Any], on_change: Callable[[], None], registry: dict[str, ui.element] | None = None):
    """Field makers that write into `form[key]` and call `on_change` after every edit. Each field is also put into
    `registry[key]` (when given) so a config error can be shown next to the field it names."""

    def put(key: str):
        def handler(e) -> None:
            form[key] = e.value
            on_change()
        return handler

    def reg(key: str, el: ui.element) -> None:
        if registry is not None:
            registry[key] = el

    def text(label: str, key: str, hint: str = "", mono: bool = False) -> ui.input:
        el = ui.input(label, value=form.get(key, ""), on_change=put(key)).props("outlined dense").classes("w-full")
        if mono:  # the value only: the label and the hint are words
            el.props("input-class=rulz-mono")
        if hint:
            set_hint(el, hint)
        reg(key, el)
        return el

    def number(label: str, key: str, *, minimum: float | None = None, maximum: float | None = None,
               integer: bool = False, hint: str = "", fmt: str | None = None) -> ui.number:
        el = ui.number(label, value=form.get(key), min=minimum, max=maximum, precision=0 if integer else None,
                       format=fmt, on_change=put(key)).props("outlined dense step=any").classes("w-full rz-num")
        if hint:
            set_hint(el, hint)
        reg(key, el)
        return el

    def select(label: str, key: str, options: list | dict, hint: str = "") -> ui.select:
        el = ui.select(options, label=label, value=form.get(key), on_change=put(key)).props("outlined dense") \
            .classes("w-full")
        if hint:
            set_hint(el, hint)
        reg(key, el)
        return el

    def switch(label: str, key: str) -> ui.switch:
        el = ui.switch(label, value=bool(form.get(key)), on_change=put(key))
        reg(key, el)
        return el

    return text, number, select, switch


def file_input(label: str, value: str = "", *, title: str = "Choose a file or folder", hint: str = "",
               on_pick: Callable[[], Any] | None = None) -> ui.input:
    """A text field with a Browse button that opens the server-side picker (a data file, or a folder of them)."""
    with ui.row().classes("w-full items-center no-wrap gap-2"):
        field = ui.input(label, value=value).props("outlined dense input-class=rulz-mono").classes("flex-1 min-w-0")
        if hint:
            set_hint(field, hint)

        async def browse() -> None:
            chosen = await pick_file(title, field.value)
            if chosen:
                field.set_value(chosen)
                if on_pick is not None:
                    result = on_pick()
                    if hasattr(result, "__await__"):
                        await result

        button("Browse", icon="folder_open", on_click=browse)
    return field
