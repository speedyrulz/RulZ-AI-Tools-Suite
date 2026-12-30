"""Settings tab: the RulZ AI Trainer folder, the AI helper, export folder and extra run folders (the look is the
sun / moon button in the header)."""

from __future__ import annotations

from pathlib import Path

from nicegui import background_tasks, ui

from .. import advisor, bridge, settings
from . import common
from .common import AppState


NOT_SAVED = ("settings.json is damaged and could not be kept aside, so your changes were not saved. Close other "
             "programs that use it and save again.")


# The new look's tiles at the top of Settings: (anchor, name, Lucide icon)
TILES = (("rz-set-trainer", "RulZ AI Trainer", "server"), ("rz-set-ai", "AI helper", "brain"),
         ("rz-set-folders", "Folders", "folder"), ("rz-set-knowledge", "Knowledge base", "book-open"),
         ("rz-set-look", "Appearance", "sun"))


def build(state: AppState) -> None:
    cfg = settings.get()

    def build_head() -> None:
        from .new.frame import head as page_head
        from .new.icons import svg
        page_head("Settings", "Saved for every browser tab and the next start; Appearance applies at once.")
        with ui.element("div").classes("rz-tiles"):
            for name, title, icon in TILES:
                with ui.element("button").classes("rz-tile").props("type=button") as tile:
                    ui.html(svg(icon), sanitize=False)
                    ui.label(title)
                tile.on("click", lambda _=None, n=name: common.scroll_to(n))

    common.new_part(state, build_head)

    if settings.is_protected():
        common.banner(NOT_SAVED, "warning", "info")

    with common.section("RulZ AI Trainer", "dns", "The install this app validates and queues configs in.",
                        anchor="rz-set-trainer"):
        trainer_in = common.hinted(ui.input(label="RulZ AI Trainer folder", value=cfg.trainer_dir)
                                   .props("outlined dense clearable").classes("w-full max-w-3xl"),
                                   "Leave it empty to look next to this app.")
        trainer_label = ui.label("").classes("text-sm")

        def show_trainer() -> None:
            hint = common.clean_path(trainer_in.value or "")
            inst = bridge.find_trainer(Path(hint) if hint else None)
            if inst:
                trainer_label.set_text(f"Found: {inst.root} | version {inst.version or '?'} | python {inst.python}")
                trainer_label.classes(remove="rz-err", add="rz-ok")
            else:
                trainer_label.set_text("No RulZ AI Trainer found here (needs rulztrainer/config.py).")
                trainer_label.classes(remove="rz-ok", add="rz-err")

        show_trainer()
        common.secondary_button("Check", "search", show_trainer, small=True)

    with common.section("AI helper", "psychology", "Which assistant the Ask AI tab uses by default.",
                        anchor="rz-set-ai"):
        found = advisor.available()
        provider = ui.select({**{p: advisor.PROVIDER_LABELS[p] for p in advisor.PROVIDERS}, "none": "None"},
                             value=cfg.advisor, label="Default provider").props("outlined dense").classes("w-64")
        models: dict[str, ui.input] = {}
        for p in advisor.PROVIDERS:
            row = ui.row().classes("items-center gap-3")
            with row:
                models[p] = ui.input(label=f"{advisor.PROVIDER_LABELS[p]}: model (optional)", value=cfg.model_for(p)) \
                    .props("outlined dense clearable").classes("w-72")
                ui.label(str(found[p]) if found[p] else "not installed").classes(
                    "text-xs " + ("rulz-muted" if found[p] else "rz-warn"))

    with common.section("Folders", "folder", "Where configs are saved and where runs are searched.",
                        anchor="rz-set-folders"):
        export_in = common.hinted(ui.input(label="Export folder", value=cfg.export_dir)
                                  .props("outlined dense clearable").classes("w-full max-w-3xl"),
                                  "Leave it empty for the trainer's configs folder, or Documents without a trainer.")
        export_now = ui.label(f"Currently: {common.export_dir()}").classes("text-xs rulz-muted")
        roots_in = common.hinted(ui.textarea(label="Extra folders to search for runs", value="\n".join(cfg.run_roots))
                                 .props("outlined autogrow").classes("w-full max-w-3xl"), "One folder per line.")
        ui.label("The Runs tab always searches the trainer's output folder and the downloaded vast.ai runs (the folder "
                 "chosen on the trainer's Fleet page, ~/.rulz_vast/runs and ~/.rulz_vast/fleet/runs).").classes("text-xs rulz-muted")

    with common.section("Knowledge base", "menu_book", anchor="rz-set-knowledge"):
        k, err = common.get_knowledge()
        ui.label(err if err else f"Loaded {common.plural(len(k.models), 'model file')}.").classes("text-sm")

        async def reload_knowledge() -> None:
            reload_btn.disable()
            try:
                _k, e = await common.io(common.get_knowledge, reload=True)  # reads many files: not on the UI thread
            finally:
                reload_btn.enable()
            ui.notify(e or "Knowledge base reloaded. Reload the page to see it.", type="warning" if e else "positive")

        reload_btn = common.secondary_button("Reload knowledge", "refresh", reload_knowledge, small=True)

    def save() -> None:
        cfg.trainer_dir = common.clean_path(trainer_in.value or "")
        cfg.advisor = provider.value or "claude"
        cfg.advisor_model = {p: (models[p].value or "").strip() for p in advisor.PROVIDERS}
        cfg.export_dir = common.clean_path(export_in.value or "")
        cfg.run_roots = [common.clean_path(x) for x in (roots_in.value or "").splitlines() if common.clean_path(x)]
        try:
            saved = settings.save()
        except OSError as e:
            ui.notify(f"Could not save the settings: {e}", type="negative")
            return
        if not saved:  # settings.json is damaged and could not be set aside: nothing was written
            ui.notify(NOT_SAVED, type="negative")
            return
        show_trainer()
        export_now.set_text(f"Currently: {common.export_dir()}")
        for listener in state.on_settings_saved:
            listener()
        if state.frame is not None:  # the rail's trainer card follows a new trainer folder
            background_tasks.create(state.frame.refresh_trainer())
        ui.notify("Settings saved.", type="positive")

    common.primary_button("Save settings", "save", save)
    ui.label(f"Settings file: {settings.settings_path()}").classes("text-xs rulz-muted")

    def build_appearance() -> None:
        with common.section("Appearance", "visibility", "Applies at once, without Save settings.",
                            anchor="rz-set-look"):
            if state.frame is not None:
                state.frame.appearance()

    common.new_part(state, build_appearance)  # under Save settings, which does not save it
