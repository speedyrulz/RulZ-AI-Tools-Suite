"""Small reusable widgets."""
from __future__ import annotations

import html
import re
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QPainter, QPen, QPolygonF, QSyntaxHighlighter, QTextCharFormat, QTextCursor,
                           QTextDocument, QTextOption)
from PySide6.QtGui import Qt as QtText   # mightBeRichText is only in QtGui's Qt
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QSizePolicy, QSpinBox,
                               QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..gpus import GpuInfo
from ..model import GPU_AUTO, GPU_CPU, GPU_LEAST, GPU_SELECT, GpuRef, Profile
from ..textstream import TextStream
from . import theme


def plain(text: str) -> str:
    """``text`` for a tooltip or message box, shown as it is. Qt guesses the format, and a configuration named
    "Flux <s>old</s>" would lose the tag and every line break. Other text is returned unchanged."""
    if not QtText.mightBeRichText(text):
        return text
    return "<qt>" + html.escape(text).replace("\n", "<br>") + "</qt>"


def chain_tab_order(after: QWidget, widgets) -> None:
    """Put the widgets, in this order, right after ``after`` in the Tab order. Widgets made after the window
    was built would otherwise come last, wherever they are on screen."""
    for widget in widgets:
        QWidget.setTabOrder(after, widget)
        after = widget


def tab_to_ticked(group: QButtonGroup) -> None:
    """Tab stops at the ticked radio button of ``group`` only, and the arrow keys move from there. Qt does this by
    itself only when a tick moves on from another button, not for the first tick set from code (Tab then stopped at
    the first button, whatever was ticked). With nothing ticked, every button stays in the Tab order."""
    ticked = next((button for button in group.buttons() if button.isChecked()), None)
    for button in group.buttons():
        reached = ticked is None or button is ticked
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus if reached else Qt.FocusPolicy.NoFocus)


class NoWheelComboBox(QComboBox):
    """A combo box that does not change when the page is scrolled over it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    """NoWheelSpinBox for numbers with decimals."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        event.ignore()


class NoWheelSpinBox(QSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # The arrows stay: without them the theme's padding leaves the number 1 px of room.
        self.lineEdit().setTextMargins(9, 0, 0, 0)   # Qt ignores the style sheet's left padding here

    def wheelEvent(self, event):
        event.ignore()


class StatusDot(QWidget):
    """A small status mark. The shape says it as well as the colour: a ring when stopped, a dot
    when running or busy, a cross when failed, a triangle for a port used by another program.
    The colour is read from the active palette at paint time, so a theme switch needs no call."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tone = theme.TONE_STOPPED
        self.setFixedSize(QSize(14, 14))

    def set_tone(self, tone: str):
        if tone != self._tone:
            self._tone = tone
            self.update()

    def tone(self) -> str:
        return self._tone

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = theme.tone_colour(self._tone)
        tone = self._tone
        if tone == theme.TONE_STOPPED:
            painter.setPen(QPen(color, 1.8))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(2.5, 2.5, 9, 9))
        elif tone == theme.TONE_FAILED:
            painter.setPen(QPen(color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(3.5, 3.5), QPointF(10.5, 10.5))
            painter.drawLine(QPointF(10.5, 3.5), QPointF(3.5, 10.5))
        elif tone == theme.TONE_EXTERNAL:
            painter.setPen(QPen(color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([QPointF(7, 2.5), QPointF(12, 11.5), QPointF(2, 11.5)]))
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QRectF(2.5, 2.5, 9, 9))


class ElidedLabel(QLabel):
    """A one-line label that ends in ... instead of widening its layout."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(self.text()) + 2)
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(40)
        hint.setHeight(max(hint.height(), self.fontMetrics().height()))
        return hint

    def paintEvent(self, _event):
        painter = QPainter(self)
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)


class StatusPill(QFrame):
    """A status badge: a Lucide icon and a short word in the status colour on a neutral fill."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pill")
        self._tone = theme.TONE_STOPPED
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 10, 0)
        layout.setSpacing(4)
        self._icon = QLabel()
        self._icon.setFixedSize(12, 12)
        self._text = QLabel()
        self._text.setObjectName("pillText")
        layout.addWidget(self._icon)
        layout.addWidget(self._text)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(24)
        self.setProperty("tone", self._tone)
        self._draw_icon()

    def set_status(self, text: str, tone: str):
        self._text.setText(text)
        self.updateGeometry()
        if tone != self._tone:
            self._tone = tone
            theme.set_role(self, tone=tone)
            theme.set_role(self._text)
            self._draw_icon()

    def text(self) -> str:
        return self._text.text()

    def tone(self) -> str:
        return self._tone

    def _draw_icon(self):
        token = theme.tone_token(self._tone)
        self._icon.setPixmap(theme.lucide_pixmap(theme.tone_icon(self._tone), theme.C[token], 12))

    def retheme(self):
        self._draw_icon()


def fit_button(button, *texts: str, padding: int = 30):
    """Make a button wide enough for its text (and for other texts it may show later)."""
    metrics = button.fontMetrics()
    widest = max(metrics.horizontalAdvance(t) for t in (texts or (button.text(),)))
    button.setMinimumWidth(widest + padding)


def fit_spin(spin, least: int = 72):
    """Keep a number box small, but wide enough for its longest number in the font it is really drawn in."""
    spin.ensurePolished()   # the style sheet sets the font size
    widest = max(spin.fontMetrics().horizontalAdvance(spin.textFromValue(v)) for v in (spin.minimum(), spin.maximum()))
    # 41: border, padding, arrows and the text margin above. 5: what a QLineEdit keeps free around its text and cursor.
    spin.setMaximumWidth(max(least, widest + 41 + 5))


class Card(QFrame):
    """A titled box used for each section of the settings page."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 14, 16, 16)
        self._layout.setSpacing(12)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("cardTitle")
        self.title_label = label
        self.header.addWidget(label)
        self.header.addStretch(1)
        self._layout.addLayout(self.header)

    def body(self) -> QVBoxLayout:
        return self._layout


class CollapsibleSection(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title
        self._badge = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.button = QToolButton()
        self.button.setObjectName("sectionHeader")
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setArrowType(Qt.ArrowType.RightArrow)
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button.toggled.connect(self._on_toggled)
        layout.addWidget(self.button)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(22, 2, 0, 8)
        self.content_layout.setSpacing(2)
        self.content.setVisible(False)
        layout.addWidget(self.content)
        self._refresh_text()

    def _on_toggled(self, checked: bool):
        self.button.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.content.setVisible(checked)

    def set_expanded(self, expanded: bool):
        self.button.setChecked(expanded)

    def is_expanded(self) -> bool:
        return self.button.isChecked()

    def set_badge(self, text: str):
        self._badge = text
        self._refresh_text()

    def _refresh_text(self):
        self.button.setText(f"  {self._title}" + (f"   ·   {self._badge}" if self._badge else ""))


_LAUNCHER_PREFIX = "[launcher] "
# One compiled pattern for the whole block keeps highlighting cheap while output streams in.
_ERROR_LINE = re.compile(r"Traceback|Error|ERROR|Exception|OutOfMemory|CUDA out of memory|Killed")


class LogHighlighter(QSyntaxHighlighter):
    """Draws error lines of the log in the theme's ``danger-text`` colour.

    The launcher's own lines (``[launcher] ...``) keep the normal look, even when they
    mention an error, so they stay easy to tell from the server's output.
    """

    def __init__(self, document: QTextDocument):
        super().__init__(document)
        self._format = QTextCharFormat()
        self.update_colours()

    def update_colours(self) -> None:
        """Take the colour from the current theme. Call ``rehighlight`` afterwards."""
        self._format = QTextCharFormat()
        self._format.setForeground(theme.colour("danger-text"))

    def highlightBlock(self, text: str) -> None:
        if (text and not text.startswith(_LAUNCHER_PREFIX)
                and (_ERROR_LINE.search(text) or "IMPORT FAILED" in text
                     or ("Cannot import " in text and " module for custom nodes" in text))):
            self.setFormat(0, len(text), self._format)


_LONG_WORD = 50000   # characters without a space, see LogView._choose_break
_PIECE_LINES = 2000   # log lines read out at a time, see LogView._plain_pieces
# What toPlainText() does to the characters of a document.
_PLAIN = (("\u2029", "\n"), ("\u2028", "\n"), ("\xa0", " "), ("\ufdd0", "\n"), ("\ufdd1", "\n"))


class LogView(QPlainTextEdit):
    """Shows process output the way a terminal would (progress bars rewrite their line)."""

    def __init__(self, max_lines: int = 5000, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self._highlighter = LogHighlighter(self.document())
        self.setObjectName("logView")   # coloured by the theme's style sheet, so it follows a switch
        self.setFont(theme.mono_font())
        self.setMaximumBlockCount(max_lines)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._stream = TextStream()
        self._pending: list[str] = []
        self._anywhere_lines = 0   # new lines until the last very long word has dropped out of the log
        self._counted: tuple[tuple[str, int], int] | None = None   # count_matches: (text, log revision), result
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._flush)

    def feed(self, text: str):
        """Add output. Writes are batched so heavy output does not freeze the window."""
        self._pending.append(text)
        if not self._timer.isActive():
            self._timer.start()

    def set_wrap(self, wrap: bool):
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth if wrap
                             else QPlainTextEdit.LineWrapMode.NoWrap)

    def set_max_lines(self, lines: int):
        if self._anywhere_lines:   # with room for more lines a very long word stays that much longer
            self._anywhere_lines += max(0, lines - self.maximumBlockCount())
        self.setMaximumBlockCount(lines)

    def clear_log(self):
        self._pending.clear()
        self.clear()
        self._anywhere_lines = 0
        self._set_break_anywhere(False)

    def retheme(self):
        """Redraw the error colour after a theme switch (``theme.retheme`` calls this)."""
        self._highlighter.update_colours()
        self._highlighter.rehighlight()

    def find_text(self, text: str, backwards: bool = False) -> bool:
        """Select the next (or previous) match, ignoring case, wrapping around. True if found."""
        if not text:
            return False
        self._flush()
        flags = QTextDocument.FindFlag.FindBackward if backwards else QTextDocument.FindFlag(0)
        nowhere = text.isascii() and self.count_matches(text) == 0   # counting is one pass, find() two
        if not nowhere and self.find(text, flags):
            return True
        edge = QTextCursor.MoveOperation.End if backwards else QTextCursor.MoveOperation.Start
        wrapped = self.textCursor()
        wrapped.clearSelection()
        wrapped.movePosition(edge)
        self.setTextCursor(wrapped)
        return not nowhere and self.find(text, flags)

    def count_matches(self, text: str) -> int:
        """How many times the text occurs in the log, ignoring case."""
        if not text:
            return 0
        self._flush()
        key = (text.lower(), self.document().revision())
        if self._counted is None or self._counted[0] != key:   # Next and Previous ask again for the same log
            old = self._counted
            if old is not None and old[1] == 0 and old[0][1] == key[1] and old[0][0] in key[0]:
                self._counted = (key, 0)   # a longer word around one that is not there
            else:
                if "\n" in key[0]:   # it can run from one piece into the next
                    found = self.toPlainText().lower().count(key[0])
                else:
                    found = sum(piece.lower().count(key[0]) for piece in self._plain_pieces())
                self._counted = (key, found)
        return self._counted[1]

    def save_to(self, path: Path) -> None:
        """Write the visible log as plain UTF-8 text. Raises OSError for the caller to show."""
        self._flush()
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            last = ""
            for number, text in enumerate(self._plain_pieces()):
                if number:
                    text = "\n" + text
                if text:
                    handle.write(text)
                    last = text[-1]
            if last and last != "\n":
                handle.write("\n")

    def _plain_pieces(self):
        """What toPlainText() gives, some lines at a time (join the pieces with a line break). A full log as one
        string, and again in lower case, is well over 100 MB at 200,000 lines."""
        document = self.document()
        cursor = QTextCursor(document)
        count = document.blockCount()
        for first in range(0, count, _PIECE_LINES):
            last = document.findBlockByNumber(min(count, first + _PIECE_LINES) - 1)
            cursor.setPosition(document.findBlockByNumber(first).position())
            cursor.setPosition(last.position() + last.length() - 1, QTextCursor.MoveMode.KeepAnchor)
            text = cursor.selectedText()
            for old, new in _PLAIN:
                text = text.replace(old, new)
            yield text

    def _choose_break(self, lines: list[str], restarted: bool):
        """Break lines anywhere while the log holds a very long word, else between words. Qt searches such a
        word to its end again for every row it makes, so 1 MB without a space would freeze the window."""
        added = len(lines) - 1
        self._anywhere_lines = max(0, self._anywhere_lines - added)
        first = lines[0]
        last = self.document().lastBlock()
        if not restarted and last.length() + len(first) > _LONG_WORD:
            first = last.text() + first
        for index, line in enumerate((first, *lines[1:])):
            if len(line) > _LONG_WORD and max(map(len, line.split()), default=0) > _LONG_WORD:
                self._anywhere_lines = self.maximumBlockCount() - (added - index)
        self._set_break_anywhere(self._anywhere_lines > 0)

    def _set_break_anywhere(self, anywhere: bool):
        mode = (QTextOption.WrapMode.WrapAnywhere if anywhere
                else QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        if self.wordWrapMode() != mode:
            self.setWordWrapMode(mode)

    def _flush(self):
        if not self._pending:
            return
        text = "".join(self._pending)
        self._pending.clear()
        steps = self._stream.feed(text)
        if not steps:
            return
        # Only what is left of this batch goes into the document: a progress bar redrawn many times is written
        # once, and lines that would drop out at the top again are not made at all.
        restarted = False
        lines: list[str] = []
        current: list[str] = []
        for step in steps:
            kind = step[0]
            if kind == "text":
                *ended, rest = step[1].split("\u2029")   # Qt starts a new line there
                for part in ended:
                    lines.append("".join(current) + part)
                    current = []
                current.append(rest)
            elif kind == "newline":
                lines.append("".join(current))
                current = []
            else:  # restart: the next text replaces the current line
                current = []
                restarted = restarted or not lines
        lines.append("".join(current))
        limit = self.maximumBlockCount()
        if 0 < limit < len(lines) - 1:
            lines[1:] = lines[-limit:]
            lines[0] = ""
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self._choose_break(lines, restarted)
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.beginEditBlock()
        if restarted:
            cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock,
                                QTextCursor.MoveMode.KeepAnchor)
            cursor.removeSelectedText()
        cursor.insertText("\n".join(lines))
        cursor.endEditBlock()
        if at_bottom:
            bar.setValue(bar.maximum())


class _SearchField(QLineEdit):
    """A search box that tells the bar about Enter, Shift+Enter and Esc."""
    next_requested = Signal()
    previous_requested = Signal()
    cleared = Signal()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.previous_requested.emit()
            else:
                self.next_requested.emit()
            return
        if key == Qt.Key.Key_Escape:
            self.clear()
            self.cleared.emit()
            return
        super().keyPressEvent(event)


class LogSearchBar(QWidget):
    """Search field, previous and next buttons and a match count for a ``LogView``.

    It does not place itself: the window puts it above the log and shows it on Ctrl+F.
    """

    def __init__(self, log_view: LogView | None, parent=None):
        super().__init__(parent)
        self._log: LogView | None = log_view
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.field = _SearchField()
        self.field.setPlaceholderText("Search the log")
        self.field.setClearButtonEnabled(True)
        self.previous_button = self._nav_button("chevron-up", "Previous", "Previous match (Shift+Enter)")
        self.next_button = self._nav_button("chevron-down", "Next", "Next match (Enter)")
        self.count_label = QLabel("")
        self.count_label.setObjectName("muted")
        layout.addWidget(self.field, 1)
        layout.addWidget(self.previous_button)
        layout.addWidget(self.next_button)
        layout.addWidget(self.count_label)
        self.field.textChanged.connect(self._text_changed)
        self.field.next_requested.connect(self.find_next)
        self.field.previous_requested.connect(self.find_previous)
        self.field.cleared.connect(self._cleared)
        self.next_button.clicked.connect(self.find_next)
        self.previous_button.clicked.connect(self.find_previous)
        self.setEnabled(log_view is not None)

    @staticmethod
    def _nav_button(icon_name: str, fallback: str, tip: str) -> QToolButton:
        button = QToolButton()
        button.setToolTip(tip)
        button.setAccessibleName(f"{fallback} match")
        if icon_name in theme._LUCIDE:
            theme.set_icon(button, icon_name)
        else:
            button.setText(fallback)
        return button

    def set_log_view(self, view: LogView | None) -> None:
        """Follow another log (the one the window shows now). None disables the bar."""
        self._log = view
        self.setEnabled(view is not None)
        self._update_count()

    def focus_search(self) -> None:
        """Put the cursor in the search field with its text selected."""
        self.field.setFocus()
        self.field.selectAll()

    def find_next(self) -> None:
        self._go(backwards=False)

    def find_previous(self) -> None:
        self._go(backwards=True)

    def _go(self, backwards: bool) -> None:
        text = self.field.text()
        if text and self._log is not None:
            self._log.find_text(text, backwards)
        self._update_count()

    def _text_changed(self, text: str) -> None:
        if text and self._log is not None:
            # Stay on the current match while the word grows, as a browser does.
            cursor = self._log.textCursor()
            cursor.setPosition(cursor.selectionStart())
            self._log.setTextCursor(cursor)
            self._log.find_text(text)
        self._update_count()

    def _cleared(self) -> None:
        if self._log is None:
            return
        cursor = self._log.textCursor()
        cursor.clearSelection()
        self._log.setTextCursor(cursor)
        self._update_count()

    def _update_count(self) -> None:
        text = self.field.text()
        if not text or self._log is None:
            self.count_label.setText("")
            return
        n = self._log.count_matches(text)
        self.count_label.setText("No match" if n == 0 else f"{n} match" if n == 1 else f"{n} matches")


class GpuSelector(QWidget):
    """Pick how a profile uses GPUs: all of them, chosen ones, or none (CPU)."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._profile: Profile | None = None
        self._gpus: list[GpuInfo] = []
        self._names: dict[str, str] = {}   # uuid -> name of every card seen, for one that is not detected
        self._rows: dict[str, dict] = {}
        self._built: list[tuple[str, str]] = []   # (uuid, label) of the rows made
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        modes = QHBoxLayout()
        modes.setSpacing(18)
        self._mode_group = QButtonGroup(self)
        self._mode_buttons: dict[str, QRadioButton] = {}
        for mode, text, tip in (
            (GPU_SELECT, "Selected GPUs", "ComfyUI only sees the cards ticked below (--cuda-device)."),
            (GPU_AUTO, "All GPUs", "No GPU selection is passed, so ComfyUI sees every card."),
            (GPU_CPU, "CPU only", "Run everything on the CPU (--cpu). Slow."),
            (GPU_LEAST, "Least used",
             "Picks the card with the most free memory when the server starts, skipping cards other "
             "servers of this launcher use. Tick cards below to limit the choice; none ticked means any card."),
        ):
            button = QRadioButton(text)
            button.setToolTip(tip)
            self._mode_group.addButton(button)
            self._mode_buttons[mode] = button
            button.toggled.connect(lambda checked, mode=mode: self._on_mode(mode, checked))
            modes.addWidget(button)
        modes.addStretch(1)
        layout.addLayout(modes)

        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(14)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnStretch(0, 1)
        layout.addWidget(self._grid_host)

        self._primary_group = QButtonGroup(self)
        self._hint = QLabel()
        self._hint.setObjectName("hint")
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)

    # -- data in ------------------------------------------------------------
    def set_profile(self, profile: Profile | None):
        self._profile = profile
        if self._built and self._row_labels() == self._built:
            self._load()   # the same cards: only the ticks and the mode change
        else:
            self._rebuild()

    def set_gpus(self, gpus: list[GpuInfo]):
        known = [g.uuid for g in self._gpus]
        self._gpus = list(gpus)
        if [g.uuid for g in gpus] != known:
            self._rebuild()
        else:
            self._update_stats()

    # -- building -----------------------------------------------------------
    def _entries(self) -> list[tuple[str, str, GpuInfo | None]]:
        """(uuid, label, live info) for detected cards plus saved cards that are missing."""
        entries = [(g.uuid, f"GPU {g.index}   {g.name}", g) for g in self._gpus]
        seen = {g.uuid for g in self._gpus}
        if self._profile:
            for ref in self._profile.gpus:
                if ref.uuid not in seen:
                    entries.append((ref.uuid, f"{ref.name or ref.uuid}   (not detected)", None))
        return entries

    def _row_labels(self) -> list[tuple[str, str]]:
        return [(uuid, label) for uuid, label, _info in self._entries()]

    def _rebuild(self):
        self._loading = True
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().hide()   # deleted later: must not be painted over the new rows meanwhile
                item.widget().deleteLater()
        for button in self._primary_group.buttons():
            self._primary_group.removeButton(button)
        self._rows.clear()

        self._built = self._row_labels()
        for row, (uuid, label) in enumerate(self._built):
            check = QCheckBox(label)
            check.toggled.connect(lambda checked, uuid=uuid: self._on_check(uuid, checked))
            primary = QRadioButton("Primary")
            primary.setToolTip("The primary card is the one ComfyUI loads models on by default (cuda:0).")
            primary.toggled.connect(lambda checked, uuid=uuid: self._on_primary(uuid, checked))
            self._primary_group.addButton(primary)
            usage = QLabel()
            usage.setObjectName("muted")
            usage.setMinimumWidth(210)
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setRange(0, 100)
            bar.setFixedWidth(120)
            self._grid.addWidget(check, row, 0)
            self._grid.addWidget(primary, row, 1)
            self._grid.addWidget(bar, row, 2)
            self._grid.addWidget(usage, row, 3)
            self._rows[uuid] = {"check": check, "primary": primary, "usage": usage, "bar": bar}
        last_mode = list(self._mode_buttons.values())[-1]
        last_mode.setFocusPolicy(Qt.FocusPolicy.TabFocus)   # Qt ignores a setTabOrder after a button Tab skips
        chain_tab_order(last_mode, [r[key] for r in self._rows.values() for key in ("check", "primary")])
        self._load()

    def _load(self):
        """Fill the rows from the configuration."""
        self._loading = True
        profile = self._profile
        chosen = [g.uuid for g in profile.gpus] if profile else []
        self._names.update((g.uuid, g.name) for g in (profile.gpus if profile else []) if g.name)
        for uuid, row in self._rows.items():
            row["check"].setChecked(uuid in chosen)
        if profile:
            self._mode_buttons[profile.gpu_mode].setChecked(True)
        self._loading = False
        self._update_stats()
        self._sync_enabled()

    def _update_stats(self):
        for gpu in self._gpus:
            row = self._rows.get(gpu.uuid)
            if not row:
                continue
            row["usage"].setText(f"{gpu.memory_text}   ·   {gpu.utilization}%   ·   {gpu.temperature}°C")
            row["bar"].setValue(int(100 * gpu.memory_used / gpu.memory_total) if gpu.memory_total else 0)

    def _sync_enabled(self):
        profile = self._profile
        selecting = bool(profile) and profile.gpu_mode == GPU_SELECT
        listing = bool(profile) and profile.gpu_mode in (GPU_SELECT, GPU_LEAST)
        chosen = [g.uuid for g in profile.gpus] if profile else []
        self._loading = True
        self._primary_group.setExclusive(False)
        for uuid, row in self._rows.items():
            row["check"].setEnabled(listing)
            is_chosen = uuid in chosen
            row["primary"].setEnabled(selecting and is_chosen and len(chosen) > 1)
            row["primary"].setVisible(selecting and len(chosen) > 1)
            row["primary"].setChecked(selecting and is_chosen and chosen[0] == uuid and len(chosen) > 1)
        self._primary_group.setExclusive(True)
        self._loading = False
        tab_to_ticked(self._mode_group)
        tab_to_ticked(self._primary_group)

        if not profile:
            self._hint.setText("")
        elif not self._rows:
            self._hint.setText("No NVIDIA GPU was detected (nvidia-smi was not found on Windows).")
        elif profile.gpu_mode == GPU_SELECT:
            if not chosen:
                self._hint.setText("Tick at least one GPU.")
            elif len(chosen) > 1:
                self._hint.setText("With several GPUs, the primary one is listed first, so it becomes cuda:0 "
                                   "inside ComfyUI. Multi-GPU nodes can use the others.")
            else:
                self._hint.setText("ComfyUI will only see this card.")
        elif profile.gpu_mode == GPU_LEAST:
            self._hint.setText("The card with the most free memory is picked when the server starts, "
                               "skipping cards other servers of this launcher use. "
                               + ("Allowed cards: the ticked ones." if chosen else "No card is ticked, so any card is allowed."))
        elif profile.gpu_mode == GPU_AUTO:
            self._hint.setText("No GPU selection is passed, so ComfyUI sees every card and picks its own default.")
        else:
            self._hint.setText("ComfyUI runs on the CPU and uses no GPU.")

    # -- edits --------------------------------------------------------------
    def _name_for(self, uuid: str) -> str:
        for gpu in self._gpus:
            if gpu.uuid == uuid:
                return gpu.name
        if self._profile:
            for ref in self._profile.gpus:
                if ref.uuid == uuid:
                    return ref.name
        return self._names.get(uuid, "")

    def _on_mode(self, mode: str, checked: bool):
        if self._loading or not checked or not self._profile:
            return
        self._profile.gpu_mode = mode
        self._sync_enabled()
        self.changed.emit()

    def _on_check(self, uuid: str, checked: bool):
        if self._loading or not self._profile:
            return
        gpus = [g for g in self._profile.gpus if g.uuid != uuid]
        if checked:
            gpus.append(GpuRef(uuid=uuid, name=self._name_for(uuid)))
        self._profile.gpus = gpus
        self._sync_enabled()
        self.changed.emit()

    def _on_primary(self, uuid: str, checked: bool):
        if self._loading or not checked or not self._profile:
            return
        gpus = self._profile.gpus
        first = [g for g in gpus if g.uuid == uuid]
        if first and gpus[0].uuid != uuid:
            self._profile.gpus = first + [g for g in gpus if g.uuid != uuid]
            self._sync_enabled()
            self.changed.emit()

    def refresh_names(self):
        """Store the detected card names in the profile (kept for when a card is missing)."""
        if not self._profile:
            return
        names = {g.uuid: g.name for g in self._gpus}
        for ref in self._profile.gpus:
            if names.get(ref.uuid):
                ref.name = names[ref.uuid]


class EnvTable(QWidget):
    """Environment variables set inside WSL before ComfyUI starts."""
    changed = Signal()
    import_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loading = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.table = QTableWidget(0, 2)
        self.table.setTabKeyNavigation(False)   # Tab leaves the table; the arrow keys move between cells
        self.table.setHorizontalHeaderLabels(["Name", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 220)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setFont(theme.mono_font())
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setFixedHeight(32)
        self.table.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.table)

        buttons = QHBoxLayout()
        add = QPushButton("Add variable")
        add.clicked.connect(self._add_row)
        remove = QPushButton("Remove selected")
        remove.setProperty("danger", True)
        remove.clicked.connect(self._remove_selected)
        importer = QPushButton("Import from ~/.bashrc")
        importer.setToolTip("Find the variables your terminal sets in ~/.bashrc (for example CUDA paths) "
                            "and add them here. A server started from the launcher does not read ~/.bashrc.")
        importer.clicked.connect(self.import_requested)
        self.importer = importer   # hidden for a configuration that runs on Windows (no ~/.bashrc there)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        buttons.addWidget(importer)
        layout.addLayout(buttons)
        self._fit_height()

    def set_rows(self, rows: list[list[str]]):
        self._loading = True
        self.table.setRowCount(0)
        for name, value in rows:
            self._append(name, value)
        self._loading = False
        self._fit_height()

    def rows(self) -> list[list[str]]:
        result = []
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text().strip() if self.table.item(row, 0) else ""
            value = self.table.item(row, 1).text() if self.table.item(row, 1) else ""
            if name or value.strip():
                result.append([name, value])
        return result

    def commit_edit(self) -> None:
        """Take over a cell that is still being edited (the window closes with its editor open)."""
        editor = QApplication.focusWidget()
        if editor is not None and editor is not self.table and self.table.isAncestorOf(editor):
            editor.clearFocus()   # the table commits an editor that loses the focus

    def _append(self, name: str, value: str):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(name))
        self.table.setItem(row, 1, QTableWidgetItem(value))

    def _add_row(self):
        self._loading = True
        self._append("", "")
        self._loading = False
        self._fit_height()
        row = self.table.rowCount() - 1
        self.table.setCurrentCell(row, 0)
        self.table.editItem(self.table.item(row, 0))

    def _remove_selected(self):
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.currentRow() >= 0:
            rows = [self.table.currentRow()]
        for row in rows:
            self.table.removeRow(row)
        self._fit_height()
        if rows:
            self.changed.emit()

    def _on_item_changed(self, _item):
        if not self._loading:
            self.changed.emit()

    def _fit_height(self):
        rows = max(2, min(8, self.table.rowCount()))
        row_height = self.table.verticalHeader().defaultSectionSize()
        self.table.setFixedHeight(self.table.horizontalHeader().height() + rows * row_height + 6)


class GpuStrip(QWidget):
    """Compact GPU usage shown in the status bar. When the cards do not fit, all are shortened in steps: no bar,
    then no name, then less space, then a compact form. Each keeps its number, memory, load and temperature."""

    _LAST_STEP = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(8, 2, 8, 2)
        self._layout.setSpacing(18)
        self._items: dict[str, tuple[QLabel, QProgressBar]] = {}
        self._empty = QLabel("No NVIDIA GPU detected")
        self._empty.setObjectName("muted")
        self._layout.addWidget(self._empty)
        self._layout.addStretch(1)
        self._gpus: list[GpuInfo] = []
        self._step = 0
        # The strip takes what the status bar has left; its text must not set the window's minimum width.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_gpus(self, gpus: list[GpuInfo]):
        self._gpus = list(gpus)
        new_cards = [g.uuid for g in gpus] != list(self._items)
        if new_cards:
            for label, bar in self._items.values():
                label.deleteLater()
                bar.deleteLater()
            self._items.clear()
            self._empty.setVisible(not gpus)
            position = 0
            for gpu in gpus:
                label = QLabel()
                bar = QProgressBar()
                bar.setTextVisible(False)
                bar.setRange(0, 100)
                bar.setFixedWidth(70)
                self._layout.insertWidget(position, label)
                self._layout.insertWidget(position + 1, bar)
                position += 2
                self._items[gpu.uuid] = (label, bar)
        for gpu in gpus:
            bar = self._items[gpu.uuid][1]
            bar.setValue(int(100 * gpu.memory_used / gpu.memory_total) if gpu.memory_total else 0)
        self._fit(afresh=new_cards)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    @staticmethod
    def _line(gpu: GpuInfo, step: int) -> str:
        if step >= 4:
            return (f"{gpu.index}: {gpu.memory_used / 1024:.1f}/{gpu.memory_total / 1024:.0f}G "
                    f"{gpu.utilization}% {gpu.temperature}°C")
        if step == 3:
            return f"GPU {gpu.index} {gpu.memory_text} {gpu.utilization}% {gpu.temperature}°C"
        name = f"{gpu.short_name}   " if step < 2 else ""
        return f"GPU {gpu.index}  {name}{gpu.memory_text}   {gpu.utilization}%   {gpu.temperature}°C"

    @staticmethod
    def _spacing(step: int) -> int:
        return 18 if step < 3 else 12

    def _needed(self, step: int) -> int:
        """The width of the cards at ``step`` with the widest values each can show, so that a new reading
        alone never changes the step."""
        width = 0
        for gpu in self._gpus:
            label, bar = self._items[gpu.uuid]
            label.ensurePolished()
            widest = replace(gpu, memory_used=gpu.memory_total, utilization=100, temperature=100)
            width += label.fontMetrics().horizontalAdvance(self._line(widest, step)) + 2
            if step == 0:
                width += bar.width()
        widgets = len(self._gpus) * (2 if step == 0 else 1)
        margins = self._layout.contentsMargins()
        return width + margins.left() + margins.right() + self._spacing(step) * (widgets - 1)

    def _fit(self, afresh: bool = False):
        if not self._gpus:
            self.setToolTip("")
            return
        room = self.width()
        step = next((s for s in range(self._LAST_STEP) if self._needed(s) <= room), self._LAST_STEP)
        if not afresh and step < self._step:
            # Back to a longer text only with room to spare: the RAM readout beside it gains and loses ", low"
            # and a digit around its warning level, which must not flip the step each time.
            spare = self._items[self._gpus[0].uuid][0].fontMetrics().horizontalAdvance(", low00")
            step = next((s for s in range(step, self._step) if self._needed(s) + spare <= room), self._step)
        self._step = step
        full = "\n".join(self._line(g, 0) for g in self._gpus)
        tip = plain(full) if step else ""
        self.setToolTip(tip)
        self._layout.setSpacing(self._spacing(step))
        for gpu in self._gpus:
            label, bar = self._items[gpu.uuid]
            label.setText(self._line(gpu, step))
            label.setAccessibleName(self._line(gpu, 0))
            label.setToolTip(tip)
            bar.setVisible(step == 0)
