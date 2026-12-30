# Adapted from apps/RulZ-Huggingface-Manager/rulz_hf_manager/ui/pickers.py (the local folder picker)
"""A server-side folder and file picker: the WebUI runs on the computer whose folders you pick, so the browser's own
file dialog (which only hands over file names) cannot be used."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from nicegui import run, ui

from .frame import notify_error
from .theme import button, named

_WIN_HIDDEN = 0x2 | 0x4  # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
DATA_EXTS = (".jsonl", ".json", ".txt", ".md", ".csv")
_last_dir: Path | None = None


def list_folder(path: str | Path, exts: tuple[str, ...] | None = None) -> dict:
    """`{"folders": [names], "files": [names with one of `exts` (all files when None)]}` of a folder; hidden entries
    are left out. Raises NotADirectoryError."""
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(f"Not a folder: {path}")
    folders: list[str] = []
    files: list[str] = []
    with os.scandir(path) as it:
        for entry in it:
            if entry.name.startswith("."):
                continue
            try:
                hidden = getattr(entry.stat(), "st_file_attributes", 0) & _WIN_HIDDEN
                if entry.is_dir():
                    if not hidden:
                        folders.append(entry.name)
                elif not hidden and (exts is None or entry.name.lower().endswith(tuple(exts))):
                    files.append(entry.name)
            except OSError:
                continue
    folders.sort(key=str.lower)
    files.sort(key=str.lower)
    return {"folders": folders, "files": files}


def quick_places() -> list[tuple[str, str, str]]:
    """`(label, icon, path)` of the places the picker offers: home folders and, on Windows, the drives."""
    home = Path.home()
    places = [("Home", "home", home)]
    for name, icon in (("Documents", "description"), ("Desktop", "desktop_windows"), ("Downloads", "download")):
        if (home / name).is_dir():
            places.append((name, icon, home / name))
    if sys.platform == "win32":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = Path(f"{letter}:/")
            try:
                if drive.exists():
                    places.append((f"{letter}:", "storage", drive))
            except OSError:
                continue
    else:
        places.append(("Computer", "storage", Path("/")))
    return [(a, b, str(c)) for a, b, c in places]


def files_line(count: int) -> str:
    """What the file picker says about the folder it shows."""
    return f"{count} matching file{'' if count == 1 else 's'} in this folder"


SHOWN_ROWS = 500  # folders, and files, listed in the dialog: each row is five elements the browser must build


async def _pick(title: str, start: str | Path | None, files: bool, exts: tuple[str, ...] | None,
                folder_ok: bool) -> str | None:
    """The dialog. `files`: files are listed and a click on one chooses it; `folder_ok`: "Use this folder" is offered."""
    global _last_dir
    start_path = Path(os.path.expanduser(str(start))) if start and str(start).strip() else None
    if start_path is not None and not start_path.is_absolute():
        # a relative path that exists is made absolute (Up needs its parents); anything else is a repo id like gpt2
        there = await run.io_bound(start_path.exists)
        start_path = Path(os.path.abspath(start_path)) if there else None
    if start_path is not None and not await run.io_bound(start_path.is_dir):
        start_path = start_path.parent if await run.io_bound(start_path.parent.is_dir) else None
    if start_path is None:
        start_path = _last_dir if _last_dir and _last_dir.is_dir() else Path.home()
    cwd = {"path": start_path}
    places = await run.io_bound(quick_places)  # probes every drive letter: a sleeping network drive must not stall the UI

    with ui.dialog().props("maximized-mobile") as dialog, \
            ui.card().classes("rulz-card w-[820px] max-w-[96vw] h-[70vh] p-0 gap-0 column no-wrap"):
        with ui.row().classes("w-full items-center px-4 py-3 gap-2 no-wrap"):
            ui.icon("folder_open", size="sm").classes("rz-ic-dir")
            named(dialog, ui.label(title).classes("text-lg font-semibold"))
            ui.space()
            ui.button(icon="close", on_click=lambda: dialog.submit(None), color=None) \
                .props('flat round dense aria-label="Close"').classes("rz-icon-btn").tooltip("Close")
        ui.separator()
        with ui.row().classes("w-full flex-1 no-wrap gap-0 overflow-hidden items-stretch min-h-0"):
            with ui.column().classes("w-40 p-2 gap-0 overflow-auto gt-xs"):
                ui.label("Places").classes("text-xs rulz-muted px-2 pt-1")
                for label, icon, place in places:
                    ui.button(label, icon=icon, on_click=lambda p=place: go(Path(p)), color=None) \
                        .props("flat no-caps align=left dense").classes("w-full")
            ui.separator().props("vertical")
            with ui.column().classes("flex-1 p-3 gap-2 overflow-hidden no-wrap min-h-0"):
                with ui.row().classes("w-full items-center no-wrap gap-1"):
                    ui.button(icon="arrow_upward", on_click=lambda: go(cwd["path"].parent), color=None) \
                        .props('flat round dense aria-label="Parent folder"').classes("rz-icon-btn") \
                        .tooltip("Parent folder")
                    path_input = ui.input().props('dense outlined aria-label="Folder path"').classes("flex-1 rulz-mono")
                    path_input.on("keydown.enter", lambda: go(Path(path_input.value or "")))
                    ui.button(icon="refresh", on_click=lambda: go(cwd["path"]), color=None) \
                        .props('flat round dense aria-label="Refresh"').classes("rz-icon-btn").tooltip("Refresh")
                listing = ui.scroll_area().classes("w-full flex-1 rz-box min-h-0")
        ui.separator()
        with ui.row().classes("w-full items-center px-4 py-3 gap-2 no-wrap"):
            status = ui.label().classes("text-sm rulz-muted ellipsis flex-1 min-w-0")
            button("Cancel", on_click=lambda: dialog.submit(None))
            if folder_ok:
                button("Use this folder", icon="check", on_click=lambda: dialog.submit(str(cwd["path"])),
                       kind="primary")

    async def go(path: Path) -> None:
        global _last_dir
        try:
            path = Path(os.path.abspath(path.expanduser()))  # a typed relative path: "." has no parent to go up to
            info = await run.io_bound(list_folder, path, exts if files else ())
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return
        cwd["path"] = path
        _last_dir = cwd["path"]
        path_input.value = str(cwd["path"])
        if files:
            status.set_text(files_line(len(info['files'])))
        listing.clear()
        with listing:
            if not info["folders"] and not info["files"]:
                ui.label("Nothing to choose here.").classes("rulz-muted text-sm p-3")
            for name in info["folders"][:SHOWN_ROWS]:
                with ui.item(on_click=lambda n=name: go(cwd["path"] / n)).classes("rounded"):
                    with ui.item_section().props("avatar"):
                        ui.icon("folder").classes("rz-ic-dir")
                    with ui.item_section():
                        ui.item_label(name)
            _more_row(len(info["folders"]) - SHOWN_ROWS, "folders")
            for name in info["files"][:SHOWN_ROWS]:
                with ui.item(on_click=lambda n=name: dialog.submit(str(cwd["path"] / n))).classes("rounded"):
                    with ui.item_section().props("avatar"):
                        ui.icon("description").classes("rz-ic-file")
                    with ui.item_section():
                        ui.item_label(name)
            _more_row(len(info["files"]) - SHOWN_ROWS, "files")

    await go(cwd["path"])
    return await dialog


def _more_row(n: int, what: str) -> None:
    if n > 0:
        ui.label(f"... and {n:,} more {what}. To choose one of them, close this and type its path in the field."
                 ).classes("rulz-muted text-sm p-3")


async def pick_folder(title: str = "Choose a folder", start: str | Path | None = None) -> str | None:
    """Navigate this computer's folders and return the chosen one, or None when cancelled."""
    return await _pick(title, start, files=False, exts=None, folder_ok=True)


async def pick_file(title: str = "Choose a file", start: str | Path | None = None,
                    exts: tuple[str, ...] | None = DATA_EXTS, folder_ok: bool = True) -> str | None:
    """Navigate this computer's folders and return the chosen file (a click on it) or, with `folder_ok`, the folder
    ("Use this folder"); None when cancelled. `exts`: the file types listed (None: all)."""
    return await _pick(title, start, files=True, exts=exts, folder_ok=folder_ok)
