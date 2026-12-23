"""The classic page's Google Colab dialog (rulztrainer/colab.py does the work; the new UI has its own over
app/colabroutes.py): pack the run into a folder of Google Drive, open the notebook, copy a saved run back. Shown to a
browser on this PC only, as it reads and writes folders of this PC."""
from __future__ import annotations

from pathlib import Path

from nicegui import run, ui

from . import colab

LABELS = {"include": "Put it in the package", "standard": "Use the standard file"}
STATES = {"done": "finished", "error": "ended with an error", "unfinished": "not finished"}


def _hint(text: str, warn: bool = False):
    return ui.label(text).classes("rz-hint" + (" rz-warn" if warn else ""))


def result_line(row: dict) -> str:
    text = f"{row['job']}: {STATES[row['state']]}"
    if row["total"]:
        text += f", step {row['step']} of {row['total']}"
    return text + (", already on this PC" if row["here"] else "")


def blocker_line(b: dict) -> str:
    if b.get("reason") == "empty path" and b.get("key") == "dataset_dir":
        return "No dataset is picked. Pick one on the Train tab first."
    path = f" ({b['path']})" if b.get("path") else ""
    return f"{b.get('key') or 'A setting'}: {b.get('reason') or 'a problem'}{path}"


async def open_dialog(config: dict | None, job: str, root: Path, version: str, path_field, task: colab.Task = colab.TASK) -> None:
    """config: the form's settings (None: they are invalid, so only the results can be brought back). path_field:
    webui.path_field, for the folder with its Browse button."""
    output = Path(root) / "output"
    folder, _ = await run.io_bound(colab.default_folder, root)
    try:
        plan = await run.io_bound(colab.plan, config, root) if config is not None else None
    except Exception as e:  # noqa: BLE001
        ui.notify(f"The run's files could not be looked at ({type(e).__name__}).", type="negative")
        plan = None
    choices: dict[str, str] = {}

    def where() -> Path | None:
        """The folder in the box, or None after saying what is wrong with it."""
        text = (box.value or "").strip()
        try:
            inside = Path(root) / text if text and not Path(text).is_absolute() else None  # Browse writes these
            return colab.check_folder(str(inside) if inside is not None and inside.is_dir() else text)
        except (colab.ColabError, OSError, RuntimeError) as e:
            ui.notify(str(e), type="warning")
            return None

    def pack() -> None:
        to = where()
        if to is None:
            return

        def work(progress, cancel):
            made = colab.pack(config, root, to, dict(choices), version, progress=progress, cancel=cancel)
            colab.save_folder(to)
            return {"job": made["job"], "path": made["path"], "on_drive": colab.on_drive(to)}
        begin("pack", job, work)

    def bring(name: str) -> None:
        to = where()
        if to is not None:
            begin("bring", name, lambda progress, cancel: {
                "path": str(colab.bring_back(to, name, output, progress=progress, cancel=cancel))})

    def begin(kind: str, name: str, work) -> None:
        if not task.start(kind, name, work):
            ui.notify("Another run is being packed or copied right now.", type="warning")
            return
        mine["on"] = True
        tick()

    async def look() -> None:
        asked = box.value
        to = where()
        if to is None:
            return
        rows = await run.io_bound(colab.results, to, output)
        drive = colab.on_drive(to)
        if results.is_deleted or box.value != asked:  # another folder was picked meanwhile: its own look answers
            return
        if box.value != str(to):  # My Drive itself was picked
            box.value = str(to)
        place.text = "Google Drive for desktop uploads what is put here." if drive else \
            "The notebook reads My Drive, RulzTrainer. If this folder is not that o" \
            "ne, upload the package there at drive.google.com, into runs."
        by_hand.visible = not drive
        by_hand.text = f"Without Google Drive for desktop: download RulzTrainer/output/<run> at drive.google.com, unpack it " \
                       f"into {to / 'output'}, then press Look again."
        results.clear()
        with results:
            if not rows:
                _hint("No run is saved in this folder yet.")
            for row in rows:
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    ui.label(result_line(row)).classes("flex-1 min-w-0")
                    b = ui.button("Copy again" if row["here"] else "Copy to this PC", color=None,
                                  on_click=lambda _, n=row["job"]: bring(n)).props("outline dense no-caps")
                    if row["blocked"]:
                        b.disable()
                        b.tooltip("Another run on this PC already has this name.")

    def tick() -> None:
        view = task.view()
        going = view["state"] == "going"
        if going:
            mine["on"] = True
        pack_btn.set_enabled(plan is not None and not plan.blockers and not going)
        cancel_btn.visible = bar.visible = going
        if not mine["on"]:
            return
        name = view.get("job", "")
        if going:
            total = view.get("total") or 0
            bar.value = round(view.get("done", 0) / total, 2) if total else 0
            said.text = f"{'Packing' if view['kind'] == 'pack' else 'Copying'} {name}"
        elif view["state"] == "done" and view["kind"] == "pack":
            said.text = f"Packed {name}: {view['path']}. " + (
                "Wait until Google Drive has uploaded it, then open the notebook." if view.get("on_drive")
                else "When it is in My Drive, RulzTrainer, runs, open the notebook.")
        elif view["state"] == "done":
            said.text = f"{name} is on this PC: {view['path']}"
        else:
            said.text = view.get("error") or "Cancelled."
        if mine["was"] and not going:
            ui.timer(0.01, look, once=True)
        mine["was"] = going

    mine = {"on": False, "was": False}
    with ui.dialog() as dlg, ui.card().classes("w-[42rem] max-w-full gap-3"):
        ui.label("Train on Google Colab").classes("text-base font-medium")
        _hint("This PC packs the run into your Google Drive, and a notebook in your browser trains it on a Google GPU.")
        ui.label("1. A folder in Google Drive").classes("font-medium")
        box = path_field("Folder", "dir", str(folder), "w-full", on_pick=look)
        box.on("blur", look)
        place = _hint("")
        ui.label(f"2. Pack {job or 'the run'}").classes("font-medium")
        if plan is None:
            _hint("A setting is invalid, so there is nothing to pack. Saved runs can still be brought back.", True)
        else:
            for b in plan.blockers:
                ui.label(blocker_line(b)).classes("rz-banner error")
            for text in colab.warnings(config, plan):
                ui.label(text).classes("rz-banner warning")
            for text in plan.notes:
                _hint(text)
            for i, entry in enumerate(plan.files):
                key = f"f{i}"
                choices[key] = colab.default_choice(entry)
                if entry.get("standard"):
                    ui.select(LABELS, value=choices[key], label=Path(entry["path"]).name,
                              on_change=lambda e, k=key: choices.__setitem__(k, e.value)).classes("w-full")
            _hint(f"{len(plan.datasets)} dataset(s) and {len(plan.files)} own model file(s), about "
                  f"{plan.total_bytes / 1e6:,.0f} MB. Tokens and passwords are never put in: private Hugging Face or "
                  "Civitai files need Colab secrets, as the notebook explains.")
        with ui.row().classes("items-center gap-2"):
            pack_btn = ui.button("Pack the run", icon="archive", on_click=pack).props("unelevated no-caps")
            cancel_btn = ui.button("Cancel", on_click=task.cancel, color=None).props("flat no-caps")
        bar = ui.linear_progress(value=0, show_value=False, size="6px").props("rounded")
        said = ui.label("").classes("text-sm break-all")
        ui.label("3. Train in the notebook").classes("font-medium")
        _hint("Pick a GPU under Runtime, Change runtime type, then press Runtime, Run all. It trains the newest package "
              "in the folder and saves to Drive as it goes. If Colab ends the session, press Run all again: it goes on "
              "from the last saved state.")
        ui.link("Open the notebook", colab.NOTEBOOK, new_tab=True)
        ui.label("4. Bring the results back").classes("font-medium")
        by_hand = _hint("")
        by_hand.visible = False
        results = ui.column().classes("w-full gap-1")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Look again", on_click=look, color=None).props("flat no-caps")
            ui.button("Close", on_click=dlg.close, color=None).props("flat no-caps")
        timer = ui.timer(0.7, tick)
        ui.timer(0.01, look, once=True)  # not awaited: awaiting the dialog opens it, also after an early Close
    tick()
    await dlg
    timer.deactivate()
    dlg.delete()
