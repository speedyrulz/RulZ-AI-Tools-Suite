"""What a look gives the main window: the frame around the four panels.

The window keeps the search flow and the four panels (input, library, controls, results); a
layout builds the frame they sit in and the frame's own controls. The window then finds the
frame's controls under fixed names, whichever look built them: ``note`` (what a hand-over did),
``engine_badge``, ``unload_button``, ``theme_button`` and ``settings_button``.

Two layouts: ``old.layout.OldLayout`` (the top bar of 0.1) and ``new.layout.NewLayout`` (the
rail, the page header and the side panels). Switching builds the other one around the same
panels, so nothing the panels hold is lost. When the old look is removed, ``old/`` goes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from .main_window import MainWindow


class UiLayout:
    """The frame of one look. ``build`` makes it; ``teardown`` lets go of the panels first."""

    new_look = False

    def __init__(self, window: "MainWindow") -> None:
        self.window = window
        self.root: QWidget | None = None

    def build(self) -> QWidget:
        raise NotImplementedError

    def panels(self) -> list[QWidget]:
        w = self.window
        return [w.input_panel, w.library_panel, w.controls, w.results]

    def teardown(self) -> None:
        """Take the panels out of this frame, so deleting the frame does not delete them."""
        for panel in self.panels():
            panel.setParent(None)

    # -- what the window tells the frame (each look shows what it has room for) -------------------
    def note_changed(self, text: str) -> None:
        """The note was set (``text``) or cleared (``""``)."""

    def header_changed(self) -> None:
        """The input, the library or the results changed."""

    def index_changed(self, running: bool, done: int = 0, total: int = 0, library: str = "") -> None:
        """An analysis started, moved on or ended."""

    def open_side(self, which: str) -> bool:
        """Open the settings or help panel; False when this look has none (the old look's dialog)."""
        return False

    def close_side(self) -> None:
        """Close an open side panel."""
