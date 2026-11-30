"""Rent GPUs: vast.ai credit strip, your instances (Open on vast.ai, Start, Stop, Destroy), search filters and offers."""
from __future__ import annotations

from . import vastui
from .frame import frame
from .widgets import page_title


def build() -> None:
    if vastui.on_vast_instance():
        with frame("rent"):
            return
    with frame("rent") as look:
        page_title("Rent GPUs", "Check your vast.ai credit, manage your instances and rent a GPU.")
        vast_ui = getattr(look, "vast_ui", None)
        if vast_ui is None:
            return
        vast_ui.build_tab()
        vast_ui.tab_shown()
