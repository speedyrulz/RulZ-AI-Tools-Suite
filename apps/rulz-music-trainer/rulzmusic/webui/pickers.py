# Adapted from apps/RulZ-Huggingface-Manager/rulz_hf_manager/ui/pickers.py (the local folder picker)
"""A server-side folder picker: the WebUI runs on the computer whose folders you pick, so the browser's own file
dialog (which only hands over file names) cannot be used."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from nicegui import run, ui

from ..runsettings import AUDIO_EXTS
from .frame import ask, notify_error
from .theme import button, named

_WIN_HIDDEN = 0x2 | 0x4  # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
_last_dir: Path | None = None


def list_folder(path: str | Path) -> dict:
    """`{"folders": [names], "audio": count}` of a folder; hidden entries are left out. Raises NotADirectoryError."""
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(f"Not a folder: {path}")
    folders: list[str] = []
    audio = 0
    with os.scandir(path) as it:
        for entry in it:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    if getattr(entry.stat(), "st_file_attributes", 0) & _WIN_HIDDEN:
                        continue
                    folders.append(entry.name)
                elif entry.name.lower().endswith(AUDIO_EXTS):
                    audio += 1
            except OSError:
                continue
    folders.sort(key=str.lower)
    return {"folders": folders, "audio": audio}


def audio_line(count: int) -> str:
    """What the folder picker says about the folder it shows."""
    if not count:
        return "No audio files directly in this folder"
    return f"{count} audio file{'' if count == 1 else 's'} in this folder"


def _drive_letters() -> list[str]:
    """The drive letters Windows has mounted, read from the drive bitmask: no drive is touched, so an offline mapped
    or sleeping drive cannot stall the list."""
    import ctypes

    mask = ctypes.windll.kernel32.GetLogicalDrives()  # type: ignore[attr-defined]
    return [chr(ord("A") + i) for i in range(26) if mask & (1 << i)]


def quick_places() -> list[tuple[str, str, str]]:
    """`(label, icon, path)` of the places the picker offers: home folders and, on Windows, the drives.
    The home folders are checked on disk, so call this from a worker thread (`run.io_bound`)."""
    home = Path.home()
    places = [("Home", "home", home)]
    for name, icon in (("Music", "library_music"), ("Documents", "description"), ("Desktop", "desktop_windows"),
                       ("Downloads", "download")):
        if (home / name).is_dir():
            places.append((name, icon, home / name))
    if sys.platform == "win32":
        try:
            letters = _drive_letters()
        except Exception:  # noqa: BLE001
            letters = []
        for letter in letters:
            if letter not in "AB":  # floppy letters
                places.append((f"{letter}:", "storage", Path(f"{letter}:/")))
    else:
        places.append(("Computer", "storage", Path("/")))
    return [(a, b, str(c)) for a, b, c in places]


async def pick_folder(title: str = "Choose a folder", start: str | Path | None = None) -> str | None:
    """Navigate this computer's folders and return the chosen one, or None when cancelled."""
    global _last_dir
    start_path = Path(start).expanduser() if start and str(start).strip() else None
    if start_path is None or not await run.io_bound(start_path.is_dir):
        start_path = _last_dir if _last_dir and _last_dir.is_dir() else Path.home()
    cwd = {"path": start_path}
    places = await run.io_bound(quick_places)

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
                    path_input.on("keydown.enter", lambda: go(Path(path_input.value.strip())) if (path_input.value or "").strip()
                                   else None)  # an empty field would mean the process's working folder
                    ui.button(icon="refresh", on_click=lambda: go(cwd["path"]), color=None) \
                        .props('flat round dense aria-label="Refresh"').classes("rz-icon-btn").tooltip("Refresh")
                listing = ui.scroll_area().classes("w-full flex-1 rz-box min-h-0")
        ui.separator()
        with ui.row().classes("w-full items-center px-4 py-3 gap-2 no-wrap"):
            status = ui.label().classes("text-sm rulz-muted ellipsis flex-1 min-w-0")
            button("Cancel", on_click=lambda: dialog.submit(None))
            button("Use this folder", icon="check", on_click=lambda: dialog.submit(str(cwd["path"])), kind="primary")

    async def go(path: Path) -> None:
        global _last_dir
        try:
            info = await run.io_bound(list_folder, path.expanduser())
        except Exception as e:  # noqa: BLE001
            if not dialog.is_deleted:
                notify_error(e)
            return
        if dialog.is_deleted:  # closed while the folder was read
            return
        cwd["path"] = path.expanduser()
        _last_dir = cwd["path"]
        path_input.value = str(cwd["path"])
        status.set_text(audio_line(info["audio"]))
        listing.clear()
        with listing:
            if not info["folders"]:
                ui.label("No subfolders here.").classes("rulz-muted text-sm p-3")
            for name in info["folders"]:
                with ui.item(on_click=lambda n=name: go(cwd["path"] / n)).classes("rounded"):
                    with ui.item_section().props("avatar"):
                        ui.icon("folder").classes("rz-ic-dir")
                    with ui.item_section():
                        ui.item_label(name)

    await go(cwd["path"])
    return await ask(dialog)
