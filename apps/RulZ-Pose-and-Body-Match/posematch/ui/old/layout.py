"""The old look's frame, as in 0.1: the top bar over the input and library column and the
controls and results column. **Try the new UI** in the top bar switches to the new look."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from .. import theme
from ..layout import UiLayout
from ..widgets import Badge, BrandMark, Button, IconButton, Label

APP_NAME = "Pose and Body Match"  # the user confirmed this top bar title (2026-12-07)
LEFT_COLUMN_WIDTH = 400
NOTE_WIDTH = 420  # the top bar's note for hand-over results


class OldLayout(UiLayout):
    new_look = False

    def build(self) -> QWidget:
        root = QWidget()
        root.setObjectName("page")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_top_bar())
        outer.addWidget(self._build_body(), 1)
        self.root = root
        return root

    def _build_top_bar(self) -> QWidget:
        w = self.window
        bar = QWidget()
        bar.setObjectName("topBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setFixedHeight(theme.TOPBAR_HEIGHT)
        row = QHBoxLayout(bar)
        row.setContentsMargins(int(theme.SPACE["space-4"]), 0, int(theme.SPACE["space-4"]), 0)
        row.setSpacing(int(theme.SPACE["space-4"]))

        w.mark = BrandMark(24)
        w.title_label = Label(APP_NAME, "card-title")
        row.addWidget(w.mark)
        row.addSpacing(int(theme.SPACE["space-2.5"]) - int(theme.SPACE["space-4"]))
        row.addWidget(w.title_label)
        row.addStretch(1)

        w.note = Label("", "caption", "muted")  # what a hand-over action did
        w.note.setMaximumWidth(NOTE_WIDTH)
        row.addWidget(w.note)

        # The preview of the new look: one click switches, and its Settings has the way back.
        w.try_new_button = Button("Try the new UI", "secondary", "sm")
        w.try_new_button.setToolTip("Switch to the new RulZ look (a preview). Back to the old UI is in its Settings.")
        w.try_new_button.clicked.connect(lambda _checked=False: w.switch_look(True))
        row.addWidget(w.try_new_button)

        w.engine_badge = Badge(w._engine_text(), "neutral", "cpu")
        w.unload_button = IconButton("power", "Unload now")
        w.theme_button = IconButton("sun", "Switch theme")
        w.settings_button = IconButton("settings", "Settings")
        w.unload_button.setEnabled(False)  # enabled while the engine is loaded
        for widget in (w.engine_badge, w.unload_button, w.theme_button, w.settings_button):
            row.addWidget(widget)
        w.unload_button.clicked.connect(w.host.unload_now)
        w.theme_button.clicked.connect(w.toggle_theme)
        w.settings_button.clicked.connect(w.open_settings)
        return bar

    def _build_body(self) -> QWidget:
        w = self.window
        body = QWidget()
        row = QHBoxLayout(body)
        pad = int(theme.SPACE["space-4"])
        row.setContentsMargins(pad, pad, pad, pad)
        row.setSpacing(pad)

        left = QWidget()
        left.setFixedWidth(LEFT_COLUMN_WIDTH)
        left_col = QVBoxLayout(left)
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(pad)
        left_col.addWidget(w.input_panel, 3)
        left_col.addWidget(w.library_panel, 2)

        main = QWidget()
        main_col = QVBoxLayout(main)
        main_col.setContentsMargins(0, 0, 0, 0)
        main_col.setSpacing(pad)
        main_col.addWidget(w.controls)
        main_col.addWidget(w.results, 1)

        row.addWidget(left)
        row.addWidget(main, 1)
        return body
