"""Phone alerts in the window: what the window's events send (``PhoneAlerts``) and the dialog that sets the
channels up (``AlertsDialog``). The sending itself is alerts.py.

What goes to the phone does not depend on the tray messages' settings, on there being a tray icon or on the
window being visible. Secrets (addresses, tokens, commands) are only ever in the dialog's hidden fields and in
the private file: never in a label, a list, a log or an error text.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from .. import alerts as A
from ..jobs import FailureLimiter
from . import theme
from .widgets import NoWheelComboBox


class PhoneAlerts(QObject):
    """The window's one object for the alerts. ``server_id`` is the profile id."""

    problem = Signal(str, str)         # server id, a safe sentence: a message could not be sent
    tested = Signal(int, bool, str)    # ticket, sent, what to say

    def __init__(self, config_path: Path, parent: QObject | None = None):
        super().__init__(parent)
        self.alerts = A.Alerts(A.secrets_path(config_path), on_problem=self.problem.emit)
        self._failures = FailureLimiter()      # its own: the tray's decides only about the tray
        self._ticket = 0

    # -- events ---------------------------------------------------------------
    def _send(self, kind: str, server_id: str, name: str, **fields) -> bool:
        return self.alerts.send(A.Event(kind, server=name, server_id=server_id, **fields))

    def crashed(self, server_id: str, name: str, exit_code: int | None) -> None:
        self._send(A.CRASHED, server_id, name, exit_code=exit_code)

    def gave_up(self, server_id: str, name: str, tries: int = 0) -> None:
        self._send(A.GAVE_UP, server_id, name, tries=tries)

    def not_responding(self, server_id: str, name: str) -> None:
        self._send(A.NOT_RESPONDING, server_id, name)

    # A channel that hears "job failed" may or may not hear "queue finished" too. A queue message gives the
    # number of failures, so what is held back is kept apart for the two sorts: a queue message drops it only
    # for the channels that got that message.
    @staticmethod
    def _key(server_id: str, hears_queue: bool) -> str:
        return f"{server_id}\0{int(hears_queue)}"

    def _send_failed(self, server_id: str, name: str, counts: dict, **fields) -> bool:
        """``counts``: for each sort of channel (hears queue messages or not) how many jobs to tell of."""
        def event(failed: int = 0, **more) -> A.Event:
            return A.Event(A.JOB_FAILED, server=name, server_id=server_id, failed=failed, **more)

        def adapt(channel: A.Channel):
            count = counts.get(A.QUEUE_FINISHED in channel.events)
            return None if count is None else event(count, **fields)
        return self.alerts.send(event(), adapt)

    def jobs_failed(self, server_id: str, name: str, failed: list) -> bool:
        """New failed jobs (at least one). True when the channels that also hear "queue finished" have been
        told of the newest."""
        sorts = {A.QUEUE_FINISHED in c.events for c in self.alerts.channels
                 if c.enabled and A.JOB_FAILED in c.events}
        counts = {}
        for sort in sorts:
            more = self._failures.take(self._key(server_id, sort), len(failed))
            if more is not None:
                counts[sort] = 1 + more
        if not counts:
            return False
        job = failed[-1]
        return self._send_failed(server_id, name, counts, node_type=job.node, error_type=job.error) \
            and True in counts

    def held_failures(self, server_id: str, name: str) -> None:
        """The failures held back for a minute, when it is over."""
        counts = {sort: self._failures.due(self._key(server_id, sort)) for sort in (False, True)}
        counts = {sort: count for sort, count in counts.items() if count}
        if counts:
            self._send_failed(server_id, name, counts)

    def queue_finished(self, server_id: str, name: str, summary) -> None:
        # 2.4.0's rule, for each channel by what it has been told.
        told = summary.worth_telling(summary.phone_told)      # it hears "job failed" too
        untold = summary.worth_telling(False)                 # it does not
        event = A.Event(A.QUEUE_FINISHED, server=name, server_id=server_id, jobs=summary.jobs,
                        failed=summary.failed, seconds=summary.seconds)

        def adapt(channel: A.Channel):
            return event if (told if A.JOB_FAILED in channel.events else untold) else None
        if (told or untold) and self.alerts.send(event, adapt) and told:
            self._failures.forget(self._key(server_id, True))   # those channels have the number

    def forget(self, server_id: str) -> None:
        for sort in (False, True):
            self._failures.forget(self._key(server_id, sort))

    # -- the rest -------------------------------------------------------------
    def test(self, channel: A.Channel) -> int:
        """Start a test; ``tested`` comes with the ticket returned here."""
        self._ticket += 1
        ticket = self._ticket
        self.alerts.test(channel, lambda ok, text: self.tested.emit(ticket, ok, text))
        return ticket

    def summary(self) -> str:
        """For the Preferences row."""
        count = sum(1 for c in self.alerts.channels if c.enabled)
        text = "Off" if not count else f"{count} channel{'s' if count != 1 else ''}"
        return f"{text} (saved settings could not be read)" if self.alerts.load_problem else text

    def close(self, wait: float = A.CLOSE_WAIT) -> None:
        self.alerts.close(wait)


_HELP = {
    A.NTFY: "The address ends with your topic name. On ntfy.sh, anyone who knows the name can read your "
            "messages, so treat it like a password: make it long and hard to guess.",
    A.DISCORD: "In Discord: the channel's settings, Integrations, Webhooks, New webhook, Copy webhook URL.",
    A.WEBHOOK: "The launcher sends a POST request with JSON: title, text and event.",
    A.COMMAND: "The message is in the variable RULZ_ALERT_MESSAGE, or write {message}. A script needs its "
               "program in front, for example: powershell -NoProfile "
               "-ExecutionPolicy RemoteSigned -File C:\\Tools\\alert.ps1",
}
_PLACEHOLDERS = {A.NTFY: "https://ntfy.sh/your-topic", A.DISCORD: "https://discord.com/api/webhooks/...",
                 A.WEBHOOK: "https://..."}


def _new_channel() -> dict:
    return {"kind": A.NTFY, "url": "", "token": "", "command": "", "events": set(A.EVENTS), "enabled": True}


def _channel(data: dict) -> A.Channel:
    return A.Channel(data["kind"], data["url"].strip(), data["token"].strip(), data["command"].strip(),
                     frozenset(data["events"]), data["enabled"])


class AlertsDialog(QDialog):
    """The channels. "Save" writes them to the private file; "Cancel" changes nothing."""

    def __init__(self, phone: PhoneAlerts, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Phone alerts")
        self.setMinimumWidth(500)
        self.phone = phone
        self.channels = [{"kind": c.kind, "url": c.url, "token": c.token, "command": c.command,
                          "events": set(c.events), "enabled": c.enabled} for c in phone.alerts.channels]
        self._saved = [_channel(c) for c in self.channels]
        self._ticket = 0              # of the test whose result is waited for
        self._filling = False
        self._focus_cleared = False

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(20, 16, 20, 4)
        column.setSpacing(10)
        intro = self._label("Get a message on your phone or in a chat. Only the server's name, counts, times, "
                            "the type of node and error, and the exit code are sent: no prompts, file paths or "
                            "error texts.", "hint")
        column.addWidget(intro)
        self.problem = self._label(phone.alerts.load_problem + " Saving keeps a copy of the old file."
                                   if phone.alerts.load_problem else "", "notice")
        self.problem.setVisible(bool(phone.alerts.load_problem))
        column.addWidget(self.problem)

        self.picker = NoWheelComboBox()
        self.picker.setPlaceholderText("No channel yet")
        self.picker.currentIndexChanged.connect(self._show_channel)
        self.add_button = self._button("Add", self._add)
        self.remove_button = self._button("Remove", self._remove)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.picker, 1)
        row.addWidget(self.add_button)
        row.addWidget(self.remove_button)
        column.addLayout(row)

        self.empty = self._label("No channel yet, so nothing is sent.", "muted")
        column.addWidget(self.empty)
        self.editor = QWidget()
        form = QFormLayout(self.editor)
        form.setContentsMargins(0, 4, 0, 0)
        form.setVerticalSpacing(10)
        form.setHorizontalSpacing(16)
        self.kind = NoWheelComboBox()
        for key, label in A.KINDS.items():
            self.kind.addItem(label, key)
        self.enabled = QCheckBox("Use this channel")
        self.url, self.token, self.command = QLineEdit(), QLineEdit(), QLineEdit()
        for edit in (self.url, self.token, self.command):
            edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.command.setPlaceholderText("A program and its arguments")
        self.show_secrets = QCheckBox("Show what is typed above")
        self.help = self._label("", "hint")
        form.addRow("Send to", self.kind)
        form.addRow(self.enabled)
        form.addRow("Address", self.url)
        form.addRow("Access token (optional)", self.token)
        form.addRow("Command", self.command)
        form.addRow(self.show_secrets)
        form.addRow(self.help)
        heading = QLabel("Tell me when")
        heading.setObjectName("sideTitle")
        form.addRow(heading)
        self.events: dict[str, QCheckBox] = {}
        for key, label in A.EVENTS.items():
            box = self.events[key] = QCheckBox(label)
            box.toggled.connect(self._edited)
            form.addRow(box)
        self.test_button = self._button("Send a test", self._test)
        self.test_result = self._label("", "hint")
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.test_button)
        row.addWidget(self.test_result, 1)
        form.addRow(row)
        self._form = form
        column.addWidget(self.editor)
        column.addStretch(1)

        self.kind.currentIndexChanged.connect(self._edited)
        self.enabled.toggled.connect(self._edited)
        for edit in (self.url, self.token, self.command):
            edit.textEdited.connect(self._edited)
        self.show_secrets.toggled.connect(self._reveal)
        phone.tested.connect(self._tested)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(body)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save
                                        | QDialogButtonBox.StandardButton.Cancel)
        save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        save.setProperty("primary", True)
        self.buttons.accepted.connect(self._save)
        self.buttons.rejected.connect(self.reject)
        self.save_error = self._label("", "notice")
        self.save_error.hide()
        foot = QVBoxLayout()
        foot.setContentsMargins(20, 8, 20, 16)
        foot.addWidget(self.save_error)
        foot.addWidget(self.buttons)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(scroll, 1)
        outer.addLayout(foot)
        self.scroll, self._body = scroll, body

        for _data in self.channels:
            self.picker.addItem("")
        self._refresh_names()
        self.picker.setCurrentIndex(0 if self.channels else -1)
        self._show_channel()

    # -- building -------------------------------------------------------------
    @staticmethod
    def _label(text: str, role: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName(role)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        return label

    def _button(self, text: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.setProperty("controlSize", "sm")
        button.setAutoDefault(False)
        button.clicked.connect(lambda _checked=False: slot())
        return button

    def showEvent(self, event):
        screen = self.screen().availableGeometry()
        height = self._body.sizeHint().height() + 72
        self.resize(self.minimumWidth() + 40, min(max(height, 420), screen.height() - 48))
        super().showEvent(event)
        if not self._focus_cleared:
            # no field is rung at start-up, as in Preferences; Tab brings the ring to the channel
            self._focus_cleared = True
            QTimer.singleShot(0, lambda: self.setFocus(Qt.FocusReason.OtherFocusReason))

    # -- channels -------------------------------------------------------------
    def _current(self) -> dict | None:
        row = self.picker.currentIndex()
        return self.channels[row] if 0 <= row < len(self.channels) else None

    def _refresh_names(self) -> None:
        for row, data in enumerate(self.channels):      # never the address: it is a secret
            self.picker.setItemText(row, f"{row + 1}. {A.KINDS[data['kind']]}"
                                        + ("" if data["enabled"] else " (off)"))

    def _add(self) -> None:
        if len(self.channels) >= A.MAX_CHANNELS:
            return
        self.channels.append(_new_channel())
        self.picker.addItem("")
        self._refresh_names()
        self.picker.setCurrentIndex(len(self.channels) - 1)
        self.url.setFocus()

    def _remove(self) -> None:
        row = self.picker.currentIndex()
        if not 0 <= row < len(self.channels):
            return
        self.picker.blockSignals(True)
        del self.channels[row]
        self.picker.removeItem(row)
        self.picker.setCurrentIndex(min(row, len(self.channels) - 1))
        self.picker.blockSignals(False)
        self._refresh_names()
        self._show_channel()

    def _show_channel(self, _row: int = -1) -> None:
        data = self._current()
        self.editor.setVisible(data is not None)
        self.empty.setVisible(data is None)
        self.remove_button.setEnabled(data is not None)
        full = len(self.channels) >= A.MAX_CHANNELS
        self.add_button.setEnabled(not full)
        self.add_button.setToolTip(f"You can have up to {A.MAX_CHANNELS} channels." if full else "")
        self._forget_test()
        if data is None:
            return
        self._filling = True
        self.kind.setCurrentIndex(self.kind.findData(data["kind"]))
        self.enabled.setChecked(data["enabled"])
        self.url.setText(data["url"])
        self.token.setText(data["token"])
        self.command.setText(data["command"])
        for edit in (self.url, self.token, self.command):
            edit.setCursorPosition(0)
        for key, box in self.events.items():
            box.setChecked(key in data["events"])
        self.show_secrets.setChecked(False)
        self._filling = False
        self._show_fields(data["kind"])

    def _show_fields(self, kind: str) -> None:
        self._form.setRowVisible(self.url, kind != A.COMMAND)
        self._form.setRowVisible(self.token, kind == A.NTFY)
        self._form.setRowVisible(self.command, kind == A.COMMAND)
        self.url.setPlaceholderText(_PLACEHOLDERS.get(kind, ""))
        self.help.setText(_HELP[kind])

    def _edited(self, *_args) -> None:
        data = self._current()
        if data is None or self._filling:
            return
        data.update(kind=self.kind.currentData(), enabled=self.enabled.isChecked(), url=self.url.text(),
                    token=self.token.text(), command=self.command.text(),
                    events={key for key, box in self.events.items() if box.isChecked()})
        self._show_fields(data["kind"])
        self._refresh_names()
        self._forget_test()
        self.save_error.hide()

    def _reveal(self, on: bool) -> None:
        mode = QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password
        for edit in (self.url, self.token, self.command):
            edit.setEchoMode(mode)

    # -- test and save --------------------------------------------------------
    def _say(self, label: QLabel, text: str, problem: bool) -> None:
        label.setText(text)
        label.setObjectName("notice" if problem else "hint")
        theme.set_role(label)

    def _forget_test(self) -> None:
        self._ticket = 0
        self.test_button.setEnabled(True)
        self._say(self.test_result, "", False)

    def _test(self) -> None:
        data = self._current()
        if data is None:
            return
        self.test_button.setEnabled(False)
        self._say(self.test_result, "Sending...", False)
        self._ticket = self.phone.test(_channel(data))

    def _tested(self, ticket: int, ok: bool, text: str) -> None:
        if ticket != self._ticket:
            return
        self.test_button.setEnabled(True)
        self._say(self.test_result, text, not ok)

    def _save(self) -> None:
        channels = [_channel(c) for c in self.channels]
        if channels == self._saved:
            self.accept()          # nothing to write (a file that could not be read stays as it is)
            return
        try:
            self.phone.alerts.configure(channels)
        except A.AlertError as error:
            self._say(self.save_error, str(error), True)
        except OSError as error:
            reason = f" {error.strerror}." if error.strerror else ""
            self._say(self.save_error, f"The settings could not be saved, so the old ones are kept.{reason}", True)
        else:
            self.accept()
            return
        self.save_error.show()
