"""Licence summary dialog for Stable Audio 3, shown the first time Stable Audio 3 is chosen."""
from __future__ import annotations

import importlib
from datetime import date
from typing import Any

from nicegui import ui

from . import settings as settings_mod
from . import state
from .theme import button, named

DEFAULT_LICENSE_NAME = "Stability AI Community License"
DEFAULT_LICENSE_URL = "https://stability.ai/license"
DEFAULT_REGISTER_URL = "https://stability.ai/community-license"
DEFAULT_GEMMA_URL = "https://ai.google.dev/gemma/terms"


def license_info() -> dict[str, str]:
    """Read the Stable Audio 3 licence constants lazily from `rulzmusic.families.stableaudio3.settings`."""
    name = DEFAULT_LICENSE_NAME
    license_url = DEFAULT_LICENSE_URL
    register_url = DEFAULT_REGISTER_URL
    gemma_url = DEFAULT_GEMMA_URL
    notice_text = ""
    try:
        fam = importlib.import_module("rulzmusic.families.stableaudio3.settings")
        name = str(getattr(fam, "LICENSE_NAME", name) or name)
        license_url = str(getattr(fam, "LICENSE_URL", license_url) or license_url)
        register_url = str(getattr(fam, "REGISTER_URL", register_url) or register_url)
        gemma_url = str(getattr(fam, "GEMMA_URL", gemma_url) or gemma_url)
        notice_text = str(getattr(fam, "NOTICE_TEXT", "") or "")
    except Exception:  # noqa: BLE001
        pass
    return {
        "name": name,
        "license_url": license_url,
        "register_url": register_url,
        "gemma_url": gemma_url,
        "notice_text": notice_text,
    }


def accept_sa3_license(st: Any = None, when: str | None = None) -> str:
    """Save `sa3_license_accepted = True` with today's ISO date in the WebUI settings."""
    st = st or state.get()
    accepted_date = str(when or date.today().isoformat())
    # only the two licence fields, through update()'s lock: a save from another tab is neither lost nor undone
    settings_mod.update(sa3_license_accepted=True, sa3_license_accepted_at=accepted_date)
    st.settings.sa3_license_accepted = True
    st.settings.sa3_license_accepted_at = accepted_date
    _mark_form(st)
    return accepted_date


def _mark_form(st: Any) -> None:
    """The form's flag, unless the form is on YuE2: there the same flag is YuE2's own acceptance."""
    if st.form.get("family") != "yue2":
        st.form["license_accepted"] = True


async def open_license_dialog(st: Any = None) -> bool:
    """Show the Stable Audio 3 licence summary dialog. Returns True when accepted, False when cancelled."""
    st = st or state.get()
    info = license_info()
    with ui.dialog() as dialog, ui.card().classes("rulz-card w-[560px] max-w-[95vw] gap-3 p-5") \
            .mark("sa3-license-dialog"):
        named(dialog, ui.label("Stable Audio 3 licence summary").classes("text-lg font-semibold"))
        ui.label("This is a summary of the model licences. Read the full texts at the links below before continuing.") \
            .classes("rz-hint")
        with ui.column().classes("w-full gap-2"):
            ui.label(
                f"Stable Audio 3 is under the {info['name']}. It is free for research and non-commercial use, and "
                "for commercial use below US$1M annual revenue after registering with Stability."
            ).classes("text-sm")
            with ui.row().classes("items-center gap-4"):
                ui.link(info["name"], info["license_url"], new_tab=True) \
                    .classes("rz-link text-sm").mark("sa3-license-link")
                ui.link("Register with Stability", info["register_url"], new_tab=True) \
                    .classes("rz-link text-sm").mark("sa3-register-link")
            ui.label(
                'A LoRA you share counts as a derivative: it must carry the Notice file and the licence copy that '
                'the app writes beside it, and "Powered by Stability AI".'
            ).classes("text-sm")
            with ui.row().classes("items-center gap-2"):
                ui.label("The text encoder is under the Gemma Terms of Use.").classes("text-sm")
                ui.link("Gemma Terms of Use", info["gemma_url"], new_tab=True) \
                    .classes("rz-link text-sm").mark("sa3-gemma-link")
        with ui.row().classes("w-full justify-end gap-2"):
            button("Cancel", on_click=lambda: dialog.submit(False), kind="secondary").mark("sa3-license-cancel")
            button("I accept", on_click=lambda: dialog.submit(True), kind="primary").mark("sa3-license-accept")
    try:
        accepted = bool(await dialog)
    finally:
        try:
            dialog.delete()
        except Exception:  # noqa: BLE001
            pass
    if accepted:
        accept_sa3_license(st)
        return True
    if st.form.get("family") != "yue2":  # with YuE2 chosen the flag is YuE2's own licence, which was not asked about
        st.form["license_accepted"] = False
    return False


async def ensure_sa3_license(st: Any = None) -> bool:
    """True when the Stable Audio 3 licence has already been accepted or the user accepts it now."""
    st = st or state.get()
    if bool(st.settings.sa3_license_accepted):
        _mark_form(st)
        return True
    return await open_license_dialog(st)


__all__ = [
    "DEFAULT_GEMMA_URL",
    "DEFAULT_LICENSE_NAME",
    "DEFAULT_LICENSE_URL",
    "DEFAULT_REGISTER_URL",
    "accept_sa3_license",
    "ensure_sa3_license",
    "license_info",
    "open_license_dialog",
]
