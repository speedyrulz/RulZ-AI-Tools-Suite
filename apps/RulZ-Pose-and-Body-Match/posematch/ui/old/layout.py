"""The old look's frame, as in 0.1: the top bar over the input and library column and the
controls and results column. **Try the new UI** in the top bar switches to the new look."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from .. import theme
from ..layout import UiLayout
from ..widgets import Badge, BrandMark, Button, IconButton, Label

APP_NAME = "Pose and Body Match"  # the user confirmed this top bar title (2026-12-07)
LEFT_COLUMN_WIDTH = 400
NOTE_WIDTH = 420  # the top bar's note for hand-over results
DROP_HEIGHT, DROP_HEIGHT_LEAST = 230, 170  # the input picture's least height, and in a short window


class _Column(QScrollArea):
    """A column that scrolls only when its panels no longer fit at their smallest. (A resizable
    scroll area would ask for their preferred height and scroll where they still fit.) In a short
    window the input picture (``zone``) gives up some height first."""

    def __init__(self, zone: QWidget) -> None:
        super().__init__()
        self.zone = zone

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.fit()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            watched.layout().activate()
            self.fit()
        return super().eventFilter(watched, event)

    def fit(self) -> None:
        body = self.widget()
        if body is None or not body.isAncestorOf(self.zone):
            return  # the look was switched: the picture is in the other frame now, which sizes it
        height = self.height()
        width = self.width()
        full = self._need(width) + DROP_HEIGHT - self.zone.minimumHeight()
        lower = max(DROP_HEIGHT_LEAST, min(DROP_HEIGHT, DROP_HEIGHT - (full - height)))
        need = full - (DROP_HEIGHT - lower)
        if lower != self.zone.minimumHeight():
            self.zone.setMinimumHeight(lower)
        if need > height:  # the scroll bar takes its room, and the text wraps in what is left
            width -= self.verticalScrollBar().sizeHint().width()
            need = self._need(width)
        body.resize(width, max(need, height))

    def _need(self, width: int) -> int:
        """The smallest height of the panels at this width, their wrapped texts included."""
        column = self.widget().layout()
        total = column.spacing() * (column.count() - 1)
        for index in range(column.count()):
            panel = column.itemAt(index).widget()
            total += max(panel.minimumSizeHint().height(), panel.layout().totalMinimumHeightForWidth(width))
        return total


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

        # The input and the library; in a small window the column scrolls rather than squeezing
        # them into each other.
        self.left = _Column(w.input_panel.drop_zone)
        self.left.setObjectName("leftColumn")
        self.left.setFrameShape(QFrame.Shape.NoFrame)
        self.left.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Tab goes to the controls, which scroll into view
        self.left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left.setFixedWidth(LEFT_COLUMN_WIDTH)
        left = QWidget()
        left.setObjectName("sideBody")  # transparent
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

        self.left.setWidget(left)
        self.left.viewport().setAutoFillBackground(False)
        row.addWidget(self.left)
        row.addWidget(main, 1)
        return body
