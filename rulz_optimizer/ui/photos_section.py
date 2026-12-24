"""Under the "memorized" finding: the training photos behind it (photos.py), and the route their pictures come from."""

from __future__ import annotations

from typing import Any, Callable

from nicegui import app, background_tasks, ui
from starlette.responses import Response

from .. import people, photos, settings
from . import common

TITLE = "Photos behind this"
INTRO = ("Each probe above the copy limit names one training photo: the one closest to its most similar render. "
         "Pictures are matched by file name only.")
LOOKING = "Looking for the photos on this PC..."
NOT_CHECKED = "Copying was not checked in this run, so no photo can be named."
NONE_OVER = "No probe was above the copy limit, so no photo is named."
NONE_NAMED = "The probes above the copy limit do not say which photo was closest."
NO_PAIRS = "The run records no near-duplicate pairs: none were found, or they were not checked."
NO_LOSS = {"absent": "This run has no per-image loss results.",
           "race": "Per-image loss is not shown for a race: its rows share one file.",
           "unreadable": "The per-image loss results could not be read."}
LOSS_NOTE = "A low loss alone does not show that a photo was copied."
NO_PICTURE = {
    "no_folder": "No picture: this dataset's folder was not found on this PC.",
    "unplaced": "No picture: the run gives this dataset's folder as a relative path, and the app cannot tell which "
                "folder on this PC that is.",
    "unlisted": "No picture: the run's dataset folder is on this PC, but it was not scanned or saved in this app.",
    "common": "No picture: this folder name is too common to tell whose photos it holds.",
    "not_found": "No picture: no file with this name in the folders looked in.",
    "twice": "No picture: this file name is in more than one place, so the app cannot tell which one it is.",
    "outside": "No picture: the file under this name is not an image inside the dataset folder.",
    "incomplete": "No picture: not all of the folder could be read, so the app cannot be sure which file it is.",
    "shared": "No picture: two datasets of this run have this name, so the app cannot tell which folder is meant.",
}
SHOWN_ONLY = "Only the photos listed here are shown; nothing there is changed."
FOLDER_HINT = f"Kept for datasets with this name. {SHOWN_ONLY}"
RUN_FOLDER_HINT = f"Kept for this run only, because the folder name is a common one. {SHOWN_ONLY}"
STEPS_SHOWN = 12


def register_routes() -> None:
    @app.get("/run-photo/{key}")
    def run_photo(key: str):
        data = photos.picture(key)
        if data is None:
            return Response(status_code=404)
        return Response(data, media_type="image/webp", headers={"Cache-Control": "no-store"})


def _status(text: str, icon: str, css: str) -> None:
    with ui.row().classes("items-start gap-2 no-wrap w-full"):
        ui.icon(icon).classes(css)
        ui.label(text).classes(f"text-sm min-w-0 {css}")


def _steps(steps: list[int]) -> str:
    text = ", ".join(str(s) for s in steps[:STEPS_SHOWN])
    if len(steps) > STEPS_SHOWN:
        text += f" and {len(steps) - STEPS_SHOWN} more"
    return ("step " if len(steps) == 1 else "steps ") + text


def _look_up(run: Any, scanned: list[str]) -> tuple:
    """(report, where each photo is, the folders the user gave). Blocking."""
    report = photos.build(run)
    picked = photos.picked_store.load() if report.photos else {}
    saved = [*(settings.get().last.get("folders") or []), *(f for p in people.read()[0].values() for f in p["folders"])]
    return report, photos.locate(report, list(dict.fromkeys(scanned + saved)), picked), picked


class PhotoList:
    def __init__(self, run: Any, scanned: list, served: photos.Served, alive: Callable[[], bool]) -> None:
        self.run, self.served, self.alive = run, served, alive
        self.scanned = [str(f) for f in scanned]
        self.newest = 0
        self.box = ui.column().classes("w-full gap-2 pl-8")
        with self.box:
            ui.label(LOOKING).classes("text-sm rulz-muted")
        background_tasks.create(self.load())

    async def load(self) -> None:
        self.newest += 1
        number = self.newest
        try:
            data = await common.io(_look_up, self.run, self.scanned)
        except Exception as e:  # noqa: BLE001  (an odd run file: the rest of the page still works)
            if not self.box.is_deleted and self.alive():
                self.box.clear()
                with self.box:
                    ui.label(f"Could not list the photos: {e}").classes("text-sm rulz-muted")
            return
        if number == self.newest and not self.box.is_deleted and self.alive():
            self.draw(*data)

    def draw(self, report: photos.Report, places: list, picked: dict) -> None:
        self.served.drop()
        self.box.clear()
        with self.box:
            ui.label(TITLE).classes("text-sm font-semibold")
            if not report.photos:
                text = NONE_NAMED if report.over else NONE_OVER if report.measured else NOT_CHECKED
                ui.label(text).classes("text-sm rulz-muted")
                return
            ui.label(INTRO).classes("text-xs rulz-faint")
            if report.unnamed:
                ui.label(f"Probes above the limit that name no photo: {report.unnamed}.").classes("text-xs rulz-muted")
            if report.pairs == "absent":
                ui.label(NO_PAIRS).classes("text-xs rulz-muted")
            if report.loss in NO_LOSS:
                ui.label(NO_LOSS[report.loss]).classes("text-xs rulz-muted")
            else:
                ui.label(LOSS_NOTE).classes("text-xs rulz-muted")
            for photo, place in zip(report.photos, places):
                self.draw_photo(report, photo, place)
            wanted = {(p.dataset, p.key, p.common_name) for p, f in zip(report.photos, places)
                      if p.dataset and not p.shared_name and (f.state != "found" or p.key in picked)}
            for name, key, common_name in sorted(wanted):
                self.folder_field(name, key, picked.get(key, ""), RUN_FOLDER_HINT if common_name else FOLDER_HINT)

    def draw_photo(self, report: photos.Report, photo: photos.Photo, place: photos.Found) -> None:
        with ui.column().classes("gap-1 w-full"):
            title = photo.name + (f" (dataset {photo.dataset})" if photo.dataset else "")
            ui.label((f"Race row {photo.racer}: " if photo.racer else "") + title).classes("text-sm font-semibold")
            count = len(photo.steps)
            ui.label(f"Closest match in {count} probe{'s' if count != 1 else ''} above the copy limit: "
                     f"{_steps(photo.steps)}.").classes("text-sm")
            if place.state == "found":
                url = f"/run-photo/{self.served.add(place.path, place.folder)}"
                with ui.element("div").classes("rz-probe-grid"):
                    common.image_element(url, photo.name, loading="lazy").style("cursor: default")
                ui.label(f"Picture from {place.folder}").classes("text-xs rulz-muted rulz-mono")
            else:
                _status(NO_PICTURE["unplaced" if place.unplaced else place.state], "image_not_supported",
                        "rulz-muted")
            for other, score in photo.partners:
                value = "" if score is None else f", match {score:.2f}"
                _status(f"Near-duplicate: the trainer paired a photo of this file name with {other}{value}.",
                        "warning", "rz-warn")
            if not photo.partners and report.pairs == "partial":
                _status(f"Near-duplicate not known: the trainer listed only the first {report.listed} of "
                        f"{report.count} pairs.", "help_outline", "rulz-muted")
            elif not photo.partners and report.pairs == "full":
                _status("Not in a near-duplicate pair the trainer listed.", "info", "rulz-muted")
            for text in photo.loss:
                ui.label(text).classes("text-sm")
            if report.loss == "ok" and not photo.loss:
                ui.label("Loss watch: no result for this photo.").classes("text-sm rulz-muted")

    def folder_field(self, name: str, key: str, current: str, hint: str) -> None:
        with ui.column().classes("gap-1 w-full"):
            field = ui.input(label=f"Folder of dataset {name} on this PC", value=current) \
                .props("outlined dense").classes("w-full max-w-3xl")
            ui.label(hint).classes("text-xs rulz-faint")
            with ui.row().classes("items-center gap-2"):
                use = common.secondary_button("Use this folder", "folder_open", small=True)
                forget = common.ghost_button("Forget folder", "close", small=True) if current else None
            problem = ui.label("").classes("text-xs rz-warn")

        async def keep(text: str) -> None:
            why = await common.io(photos.keep_folder, key, text)
            if problem.is_deleted or not self.alive():
                return
            if why:
                problem.set_text(why)
                return
            await self.load()

        async def use_it() -> None:
            if (field.value or "").strip():
                await keep(field.value)
            else:
                problem.set_text("Type the folder's full path first.")

        use.on_click(use_it)
        if forget is not None:
            forget.on_click(lambda: keep(""))
