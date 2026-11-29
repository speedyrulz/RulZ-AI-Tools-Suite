"""Settings: look, default folders, Hugging Face cache, host and port (read-only), the model licence line."""
from __future__ import annotations

from nicegui import ui

from . import settings as settings_mod
from . import state
from .frame import frame, notify_error, notify_ok
from .theme import button
from .widgets import card, folder_input, page_title

LICENCE_LINE = "ACE-Step 1.5: model weights MIT; model code Apache-2.0."


def readme_path():
    return settings_mod.package_root() / "README.md"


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
                                  hint=f"Empty: {settings_mod.app_dir() / 'output'}")
            dataset_dir = folder_input("Default dataset folder", cfg.dataset_dir, title="Choose the default dataset folder")
            hf_cache = folder_input("Hugging Face cache folder", cfg.hf_cache_dir, title="Choose the Hugging Face cache folder",
                                    hint="Passed to runs as model.hf_cache_dir. Empty: Hugging Face's default.")

        with card("This server", "dns"):
            ui.input("Host", value=st.host).props("outlined dense readonly").classes("w-64")
            ui.input("Port", value=str(st.port)).props("outlined dense readonly").classes("w-64")
            ui.label("Set with --host and --port when starting the WebUI.").classes("rz-hint")

        with card("Model licence", "gavel"):
            ui.label(LICENCE_LINE).classes("text-sm")
            ui.link("Open the README", "/readme").classes("rz-link text-sm")

        def save() -> None:
            cfg.output_dir = (output.value or "").strip()
            cfg.dataset_dir = (dataset_dir.value or "").strip()
            cfg.hf_cache_dir = (hf_cache.value or "").strip()
            cfg.theme = "light" if look.light else "dark"
            try:
                st.save_settings()
            except OSError as e:
                notify_error(f"Could not save the settings: {e}")
                return
            if cfg.output_dir:
                st.form["output_root"] = str(cfg.effective_output_dir())
            st.dataset_dir = cfg.dataset_dir or st.dataset_dir
            notify_ok("Settings saved.")

        button("Save", icon="save", kind="primary", on_click=save)


def build_readme() -> None:
    with frame("settings"):
        try:
            text = readme_path().read_text(encoding="utf-8")
        except OSError:
            text = "The README was not found."
        with ui.card().classes("rulz-card w-full p-5").props("flat"):
            ui.markdown(text)
