"""Settings: look, the output folder, keeping the PC awake, the llama.cpp folder (and what was found there), LLM
Suite's models folder."""
from __future__ import annotations

import dataclasses

from nicegui import run, ui

from . import settings as settings_mod
from . import state
from .frame import confirm, frame, notify_error, notify_ok
from .theme import button, set_unsaved
from .widgets import card, folder_input, page_title


def llama_report(configured: str | None) -> str:
    """What `rulzllm.export.find_llama_cpp(...).report()` says about the converter scripts and llama-perplexity."""
    try:
        from rulzllm.export import find_llama_cpp

        return find_llama_cpp(configured or None).report()
    except Exception as e:  # noqa: BLE001
        return f"Could not look for llama.cpp: {type(e).__name__}: {e}"


def build() -> None:
    st = state.get()
    cfg = st.settings
    with frame("settings") as look:
        page_title("Settings", f"Saved in {settings_mod.app_dir() / settings_mod.SETTINGS_FILE}.")

        with card("Look", "contrast"):
            toggle = ui.toggle({"dark": "Dark", "light": "Light"}, value="light" if look.light else "dark") \
                .props("no-caps unelevated")
            toggle.on_value_change(lambda e: look.set(e.value == "light"))
            look.on_change(lambda light: toggle.set_value("light" if light else "dark"))

        with card("Folders", "folder"):
            output = folder_input("Output folder", cfg.output_dir, title="Choose the output folder",
                                  hint=f"Run folders go here. Empty: {settings_mod.app_dir() / 'output'}")

        with card("Jobs", "coffee"):
            awake = ui.switch("Keep the PC awake while a job runs", value=cfg.keep_awake != "off")
            ui.label("Windows only, for jobs started after you save. The screen may still turn off; closing a laptop "
                     "lid or choosing Sleep still puts the PC to sleep.").classes("rz-hint")

        with card("GGUF export", "inventory_2", "The GGUF adapter is made with llama.cpp's convert_lora_to_gguf.py."):
            llama = folder_input("llama.cpp folder", cfg.llama_cpp_dir, title="Choose the llama.cpp folder",
                                 hint=f"Empty: {settings_mod.app_dir() / 'llama.cpp'} (made by the installer), then "
                                      "LLM Suite's engine folder, then C:/coding/llama.cpp.")
            report = ui.label("").classes("rz-well w-full rulz-mono text-sm").style("white-space: pre-wrap")

            async def check() -> None:
                # what the runs would be told with the field as it is now: an empty one, or a path with ~, included
                typed = dataclasses.replace(st.settings, llama_cpp_dir=(llama.value or "").strip())
                configured = typed.effective_llama_cpp_dir()
                report.set_text(await run.io_bound(llama_report, configured))

            button("Check this folder", icon="search", on_click=check)

        with card("LLM Suite", "apps", "Where the Export page's Copy GGUF to folder starts."):
            found = settings_mod.suite_models_dir()
            models = folder_input("Models folder", cfg.models_dir, title="Choose the models folder",
                                  hint=("Empty: LLM Suite's own models folder" + (f" ({found})" if found else
                                                                               " (none found: choose one here)")))

        with card("This server", "dns"):
            ui.input("Host", value=st.host).props("outlined dense readonly").classes("w-64")
            ui.input("Port", value=str(st.port)).props("outlined dense readonly").classes("w-64")
            ui.label("The port is set when the WebUI is started: run_webui.bat 8000 (Windows) or ./run_webui.sh 8000 "
                     "(Linux).").classes("rz-hint")

        def typed() -> list:
            return [(f.value or "").strip() for f in (output, llama, models)] + [awake.value]

        kept = typed()  # as saved (the look is saved as soon as it is picked)

        def paint_unsaved() -> None:
            changed = typed() != kept
            unsaved.set_visibility(changed)
            set_unsaved(changed)

        async def leave() -> bool:
            if typed() == kept:
                return True
            discard = await confirm("Discard your changes?", "The changes on this page are not saved.",
                                    ok_label="Discard", cancel_label="Keep editing", primary=False)
            if discard:
                set_unsaved(False)  # asked once: the browser does not ask again
            return discard

        def save() -> None:
            # a copy: values that could not be written must not be used until the next restart either
            new = dataclasses.replace(cfg, output_dir=(output.value or "").strip(),
                                      llama_cpp_dir=(llama.value or "").strip(),
                                      models_dir=(models.value or "").strip(),
                                      theme="light" if look.light else "dark",
                                      keep_awake="on" if awake.value else "off")
            try:
                settings_mod.save(new)  # (updates the live settings, `cfg`, after the write)
            except OSError as e:
                notify_error(f"Could not save the settings: {e}")
                return
            st.form["output_root"] = str(cfg.effective_output_dir())
            kept[:] = typed()
            paint_unsaved()
            notify_ok("Settings saved.")

        with ui.row().classes("items-center gap-3"):
            button("Save", icon="save", kind="primary", on_click=save)
            with ui.row().classes("rz-status warn items-center gap-1 no-wrap") as unsaved:
                ui.icon("edit").classes("text-base")
                ui.label("Unsaved changes")
        for field in (output, llama, models, awake):
            field.on_value_change(paint_unsaved)
        paint_unsaved()
        look.leave = leave
        ui.context.client.on_connect(paint_unsaved)  # again after a lost connection
        ui.timer(0.1, check, once=True)
