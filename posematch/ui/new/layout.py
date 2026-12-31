"""The new look's frame: the guide's one-screen app.

The 72 px rail on the left (the mark, the analysis ring while a library is being analysed, and
Help, the theme and Settings at its foot), the page header (the title, what the results show, the
engine badge and Unload), the input and library column, and one card with the controls bar over
the results. Notes come up as a toast at the bottom right. Settings and Help open as side panels
on the right; Esc or the close button shuts them.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QFontMetrics, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget
from shiboken6 import isValid

from .. import theme
from ..layout import UiLayout
from ..widgets import Badge, BrandMark, Button, CutLabel, IconButton, IconLabel, Label
from .side import HelpSection, SettingsSection

APP_NAME = "Pose and Body Match"
RAIL_WIDTH = 72
HEADER_HEIGHT = 72
LEFT_WIDTH, LEFT_WIDTH_NARROW, NARROW_BELOW = 380, 340, 1456  # the left column, and when it narrows
SIDE_WIDTH = 440  # a side panel (the guide: up to 480 px)
TOAST_WIDTH = 420


class RunRing(QWidget):
    """The rail's running slot: a ring that fills as a library is analysed, with the count."""

    SIZE = 44

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._done = self._total = 0
        self.restyle()
        self.setVisible(False)
        self.setAccessibleName("Analysis progress")

    def restyle(self) -> None:
        self.setFixedSize(theme.px(self.SIZE), theme.px(self.SIZE))
        self.setFont(theme.font("caption", weight=600))

    def retheme(self) -> None:
        self.update()

    def set_progress(self, done: int, total: int) -> None:
        self._done, self._total = done, total
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = theme.px(4)
        rect = QRectF(self.rect()).adjusted(width, width, -width, -width)
        p.setPen(QPen(theme.colour("track"), width))
        p.drawEllipse(rect)
        if self._total > 0:
            pen = QPen(theme.colour("accent"), width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawArc(rect, 90 * 16, -round(360 * 16 * min(1.0, self._done / self._total)))
            percent = f"{100 * self._done // self._total}"
        else:
            percent = "…"
        p.setPen(theme.colour("text"))
        p.setFont(self.font())
        p.drawText(QRectF(self.rect()), int(Qt.AlignmentFlag.AlignCenter), percent)


class _Root(QWidget):
    """The frame's top widget: it narrows the left column on a small window and keeps the toast
    in the bottom right corner."""

    def __init__(self, frame: "NewLayout") -> None:
        super().__init__()
        self._frame = frame

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._frame.fit()

    def restyle(self) -> None:  # called by theme.restyle after a page-size switch
        self._frame.restyle()


class _SidePanel(QFrame):
    """A side panel lies over the page, so Tab stays among its own controls until it is closed."""

    scroll: QScrollArea | None = None

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: N802, A002
        stops = self._tab_stops()
        if not stops:
            return super().focusNextPrevChild(next)
        current = self.window().focusWidget()
        if current in stops:
            at = (stops.index(current) + (1 if next else -1)) % len(stops)
        else:
            at = 0 if next else -1
        target = stops[at]
        target.setFocus(Qt.FocusReason.TabFocusReason if next else Qt.FocusReason.BacktabFocusReason)
        body = None if self.scroll is None else self.scroll.widget()
        if body is not None and body.isAncestorOf(target):
            self.scroll.ensureWidgetVisible(target)
        return True

    def _tab_stops(self) -> list[QWidget]:
        stops, widget = [], self.nextInFocusChain()
        while widget is not None and widget is not self:
            if (self.isAncestorOf(widget) and widget.isVisibleTo(self) and widget.isEnabled()
                    and widget.focusProxy() is None and widget.focusPolicy() & Qt.FocusPolicy.TabFocus):
                stops.append(widget)
            widget = widget.nextInFocusChain()
        return stops


class NewLayout(UiLayout):
    new_look = True

    def __init__(self, window) -> None:
        super().__init__(window)
        self.side_kind: str | None = None  # "settings" or "help" while a side panel is open
        self.side_section: QWidget | None = None
        self._side_opener: QWidget | None = None  # has the keyboard again when the panel closes

    # -- building ---------------------------------------------------------------------------
    def build(self) -> QWidget:
        w = self.window
        root = _Root(self)
        root.setObjectName("page")
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._build_rail())

        main = QWidget()
        col = QVBoxLayout(main)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self._build_header())
        col.addWidget(self._build_body(), 1)
        row.addWidget(main, 1)

        self._build_side(root)  # over the right of the window, not beside it: the page keeps its width
        self._build_toast(root)
        self.root = root
        w.title_label = self.title
        return root

    def _build_rail(self) -> QWidget:
        w = self.window
        rail = QWidget()
        rail.setObjectName("rail")
        rail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        rail.setFixedWidth(theme.px(RAIL_WIDTH))
        self.rail = rail
        col = QVBoxLayout(rail)
        theme.set_margins(col, 0, 19, 0, 16, 8)
        w.mark = BrandMark(34)
        w.mark.setToolTip(APP_NAME)
        col.addWidget(w.mark, 0, Qt.AlignmentFlag.AlignHCenter)
        col.addSpacing(theme.px(16))
        self.ring = RunRing()
        col.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignHCenter)
        col.addStretch(1)
        self.help_button = IconButton("circle-help", "Help", "rail")
        w.theme_button = IconButton("sun", "Switch theme", "rail")
        w.settings_button = IconButton("settings", "Settings", "rail")
        for button in (self.help_button, w.theme_button, w.settings_button):
            col.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.help_button.clicked.connect(lambda _checked=False: self.toggle_side("help"))
        w.theme_button.clicked.connect(w.toggle_theme)
        w.settings_button.clicked.connect(lambda _checked=False: self.toggle_side("settings"))
        return rail

    def _build_header(self) -> QWidget:
        w = self.window
        header = QWidget()
        header.setObjectName("pageHeader")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.header = header
        header.setFixedHeight(theme.px(HEADER_HEIGHT))
        row = QHBoxLayout(header)
        theme.set_margins(row, 24, 0, 24, 0, 12)
        titles = QVBoxLayout()
        titles.setContentsMargins(0, 0, 0, 0)
        titles.setSpacing(0)
        self.title = Label(APP_NAME, "page-title")
        self.subtitle = CutLabel("", "caption", "muted")  # a long summary does not widen the window
        titles.addStretch(1)
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        titles.addStretch(1)
        row.addLayout(titles)
        row.addStretch(1)

        w.engine_badge = Badge(w._engine_text(), "neutral", "cpu")
        w.unload_button = Button("Unload", "secondary", "sm", icon="power")
        w.unload_button.setToolTip("Unload the engine now (it loads again with the next search)")
        w.unload_button.setAccessibleName("Unload now")
        w.unload_button.setEnabled(False)  # enabled while the engine is loaded
        w.unload_button.clicked.connect(w.host.unload_now)
        row.addWidget(w.engine_badge)
        row.addWidget(w.unload_button)
        return header

    def _build_body(self) -> QWidget:
        w = self.window
        body = QWidget()
        row = QHBoxLayout(body)
        theme.set_margins(row, 24, 24, 24, 24, 24)

        # The input and the library; on a short window the column scrolls rather than squeezing them.
        self.left = QScrollArea()
        self.left.setObjectName("leftColumn")
        self.left.setWidgetResizable(True)
        self.left.setFrameShape(QFrame.Shape.NoFrame)
        self.left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("sideBody")  # transparent
        left_col = QVBoxLayout(inner)
        theme.set_margins(left_col, 0, 0, 0, 0, 24)
        left_col.addWidget(w.input_panel, 3)
        left_col.addWidget(w.library_panel, 2)
        self.left.setWidget(inner)
        self.left.viewport().setAutoFillBackground(False)

        card = QFrame()
        card.setObjectName("card")
        card_col = QVBoxLayout(card)
        theme.set_margins(card_col, 20, 18, 20, 20, 16)
        card_col.addWidget(w.controls)
        line = QFrame()
        line.setObjectName("hairline")
        card_col.addWidget(line)
        card_col.addWidget(w.results, 1)

        row.addWidget(self.left)
        row.addWidget(card, 1)
        self._body_row = row
        self.fit()
        return body

    def _build_side(self, root: QWidget) -> QWidget:
        side = _SidePanel(root)
        side.setObjectName("sidePanel")
        side.setVisible(False)
        self.side = side
        col = QVBoxLayout(side)
        theme.set_margins(col, 0, 0, 0, 0, 0)
        head = QWidget()
        head_row = QHBoxLayout(head)
        theme.set_margins(head_row, 24, 16, 16, 16, 8)
        self.side_title = Label("", "dialog-title")
        self.side_close = IconButton("x", "Close")
        self.side_close.clicked.connect(self.close_side)
        head_row.addWidget(self.side_title, 1)
        head_row.addWidget(self.side_close)
        col.addWidget(head)
        self.side_scroll = side.scroll = QScrollArea()
        self.side_scroll.setObjectName("sideScroll")  # it takes focus (Help scrolls) and shows it
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        col.addWidget(self.side_scroll, 1)
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), side)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        escape.activated.connect(self.close_side)
        return side

    def _build_toast(self, root: QWidget) -> None:
        w = self.window
        toast = QFrame(root)
        toast.setObjectName("toast")
        toast.setVisible(False)
        self.toast = toast
        row = QHBoxLayout(toast)
        theme.set_margins(row, 16, 12, 8, 12, 12)
        self.toast_icon = IconLabel("info", "muted", 16)
        w.note = Label("", "ui", "muted")  # what a hand-over action did
        w.note.setWordWrap(False)
        w.note.setMaximumWidth(theme.px(TOAST_WIDTH))
        close = IconButton("x", "Dismiss", "sm")
        close.clicked.connect(w._clear_note)
        row.addWidget(self.toast_icon)
        row.addWidget(w.note, 1)
        row.addWidget(close)

    # -- the window tells the frame ----------------------------------------------------------------
    def fit(self) -> None:
        """The left column's width for the window's width, and the toast's place."""
        narrow = self.window.width() < NARROW_BELOW
        if hasattr(self, "left"):
            width = theme.px(LEFT_WIDTH_NARROW if narrow else LEFT_WIDTH)
            bar = self.left.verticalScrollBar()
            bar.ensurePolished()  # its width comes from the style sheet
            room = bar.sizeHint().width()
            # The scroll bar has its own room beside the cards, taken from the gap to the results:
            # the cards keep their width with and without it.
            self.left.widget().setMaximumWidth(width)
            self.left.setFixedWidth(width + room)
            self._body_row.setSpacing(max(0, theme.px(24) - room))
        if self.root is None:
            return
        if self.side.isVisible():
            self._place_side()
        if self.toast.isVisible():
            self._place_toast()

    def _place_side(self) -> None:
        width = min(theme.px(SIDE_WIDTH), self.root.width())
        self.side.setGeometry(self.root.width() - width, 0, width, self.root.height())
        self.side.raise_()

    def _place_toast(self) -> None:
        w = self.window
        width = theme.px(TOAST_WIDTH)
        w.note.setMaximumWidth(width)
        full = w.note.toolTip()  # the whole note; the label shows it cut to fit
        if full:
            w.note.setText(QFontMetrics(w.note.font()).elidedText(full, Qt.TextElideMode.ElideMiddle, width))
        self.toast.adjustSize()
        margin = theme.px(24)
        right = self.root.width() - (self.side.width() if self.side.isVisible() else 0)
        self.toast.move(right - self.toast.width() - margin, self.root.height() - self.toast.height() - margin)
        self.toast.raise_()

    def note_changed(self, text: str) -> None:
        if not text:
            self.toast.setVisible(False)
            return
        error = self.window.note.token() == "danger-text"
        self.toast_icon.setIconName("alert-triangle" if error else "info")
        self.toast_icon.setToken("danger-text" if error else "muted")
        self.toast.setVisible(True)
        QTimer.singleShot(0, self.toast, self._place_toast)  # after the label's size is known (dropped with the frame)
        self._place_toast()

    def header_changed(self) -> None:
        w = self.window
        text = w.results.summary_text()
        if not text:
            library = w.library_panel.current_library()
            text = f"Library: {library}" if library else "Choose an input image and a library to match it against"
        self.subtitle.setText(text)

    def index_changed(self, running: bool, done: int = 0, total: int = 0, library: str = "") -> None:
        self.ring.setVisible(running)
        self.ring.set_progress(done, total)
        if running:
            what = f"Analysing {library}" if library else "Analysing the library"
            self.ring.setToolTip(f"{what}: {done} of {total}" if total else f"{what}…")

    # -- side panels ------------------------------------------------------------------------
    def toggle_side(self, which: str) -> None:
        if self.side_kind == which:
            self.close_side()
        else:
            self.open_side(which)

    def open_side(self, which: str) -> bool:
        w = self.window
        focused = w.focusWidget()
        if focused is not None and not self.side.isAncestorOf(focused):
            self._side_opener = focused  # (kept when one panel replaces the other from inside)
        self.close_side(restore=False)
        if which == "settings":
            section = SettingsSection(w)
            title = "Settings"
        elif which == "help":
            section = HelpSection()
            title = "Help"
        else:
            raise ValueError(f"unknown side panel {which!r}")
        self.side_kind, self.side_section = which, section
        self.side_title.setText(title)
        self.side_scroll.setWidget(section)
        theme.adopt(self.side)
        self.side.setVisible(True)
        self._place_side()
        if self.toast.isVisible():
            self._place_toast()
        self.side_close.setFocus(Qt.FocusReason.OtherFocusReason)
        return True

    def close_side(self, *_clicked, restore: bool = True) -> None:
        if self.side_section is None:
            return
        focused = self.window.focusWidget()
        had_focus = focused is not None and self.side.isAncestorOf(focused)
        section = self.side_section
        kind = self.side_kind
        self.side_kind = self.side_section = None
        self.side.setVisible(False)
        closing = getattr(section, "closing", None)
        if callable(closing):
            closing()
        self.side_scroll.takeWidget()
        section.deleteLater()
        if self.toast.isVisible():
            self._place_toast()
        if restore and had_focus:
            opener = self._side_opener
            if opener is None or not isValid(opener) or not opener.isVisible():
                opener = self.window.settings_button if kind == "settings" else self.help_button
            opener.setFocus(Qt.FocusReason.OtherFocusReason)

    def restyle(self) -> None:
        """After a page-size switch: the fixed sizes of the frame."""
        self.rail.setFixedWidth(theme.px(RAIL_WIDTH))
        self.header.setFixedHeight(theme.px(HEADER_HEIGHT))
        self.fit()

    def teardown(self) -> None:
        self.close_side()
        super().teardown()

