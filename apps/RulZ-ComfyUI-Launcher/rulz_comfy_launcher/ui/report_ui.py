"""The start-up report in the window: the header line about failed custom nodes, the button on the tab row
and the dialog. The reading itself is in startreport.py."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QPlainTextEdit, QPushButton,
                               QVBoxLayout, QWidget)

from ..startreport import ImportReport, ReportParser, SeenStore, failed_text, format_report, new_since
from . import theme


class ReportDialog(QDialog):
    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Start-up report")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(theme.mono_font())
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.text.setPlainText(text)
        layout.addWidget(self.text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setProperty("primary", True)
        buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.copy_button.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text.toPlainText()))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(640, 460)


class StartReports(QObject):
    """One reader for each run, and the report it gave until the configuration's next start.

    ``name_of`` gives a configuration's name; ``known`` tells whether it still exists; ``changed`` is called
    with its id when its report appears or goes."""

    def __init__(self, store: SeenStore, name_of: Callable[[str], str], known: Callable[[str], bool],
                 changed: Callable[[str], None], parent: QWidget):
        super().__init__(parent)
        self.store = store
        self._name_of, self._known, self._changed = name_of, known, changed
        self._parent = parent
        self._parsers: dict[str, ReportParser] = {}
        self._reports: dict[str, tuple[ImportReport, list[str] | None]] = {}
        self._shown = ""
        self.dialog: ReportDialog | None = None

        # The line under the header's title: only when nodes failed.
        self.line = QWidget()
        row = QHBoxLayout(self.line)
        row.setContentsMargins(0, 0, 0, 0)
        self.line_button = QPushButton()
        self.line_button.setProperty("flat", True)
        self.line_button.setProperty("tone", "warn")
        self.line_button.setProperty("controlSize", "sm")
        self.line_button.setToolTip("Show the start-up report")
        self.line_button.setCursor(Qt.CursorShape.PointingHandCursor)
        theme.set_icon(self.line_button, "triangle-alert", "warn", 16)
        self.line_button.clicked.connect(self.show_report)
        row.addWidget(self.line_button)
        row.addStretch(1)
        self.line.setVisible(False)

        # Also reachable when nothing failed.
        self.button = QPushButton("Start-up report")
        self.button.setProperty("flat", True)
        self.button.setProperty("controlSize", "sm")
        self.button.setToolTip("Custom nodes of the last start: failed, slowest and new.")
        self.button.clicked.connect(self.show_report)
        self.button.setVisible(False)

    # -- the runs -----------------------------------------------------------
    def start_run(self, profile_id: str, reattached: bool) -> None:
        """A new run. ``reattached``: a server found again, whose old log is read once more: no report."""
        self._parsers.pop(profile_id, None)
        had = self._reports.pop(profile_id, None)
        if not reattached:
            self._parsers[profile_id] = ReportParser()
        if had is not None:
            self._changed(profile_id)

    def feed(self, profile_id: str, text: str) -> None:
        parser = self._parsers.get(profile_id)
        if parser is None:
            return
        complete = parser.feed(text)
        if parser.done:
            del self._parsers[profile_id]
        if not complete or parser.report is None or not self._known(profile_id):
            return
        report = parser.report
        self._reports[profile_id] = (report, new_since(report, self.store.names(profile_id)))
        self.store.save(profile_id, report.names)
        self._changed(profile_id)

    def server_ready(self, profile_id: str) -> None:
        parser = self._parsers.get(profile_id)
        if parser is not None:
            parser.server_ready()

    def end_run(self, profile_id: str) -> None:
        self._parsers.pop(profile_id, None)

    def forget(self, profile_id: str) -> None:
        """The configuration was deleted."""
        self._parsers.pop(profile_id, None)
        self._reports.pop(profile_id, None)
        self.store.remove(profile_id)

    def report(self, profile_id: str) -> ImportReport | None:
        found = self._reports.get(profile_id)
        return found[0] if found else None

    def text(self, profile_id: str) -> str:
        found = self._reports.get(profile_id)
        return format_report(self._name_of(profile_id), *found) if found else ""

    # -- the window ---------------------------------------------------------
    def show_for(self, profile_id: str) -> None:
        """Show the line and the button that belong to the selected configuration."""
        self._shown = profile_id
        report = self.report(profile_id)
        failed = failed_text(report) if report else ""
        self.line_button.setText(failed)
        self.line.setVisible(bool(failed))
        self.button.setVisible(report is not None)

    def show_report(self, _checked: bool = False) -> None:
        text = self.text(self._shown)
        if not text:
            return
        self.dialog = ReportDialog(text, self._parent)   # deletes itself when closed
        self.dialog.open()
