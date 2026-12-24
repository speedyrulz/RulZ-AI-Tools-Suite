"""A person's birthday on their page: the dialog that sets it, the line about photos dated before it, and the ages on
the timeline. (Which birthday is right when two people are merged is asked in dialogs.py, with the other merges.)"""
from __future__ import annotations

import calendar

from PySide6.QtCore import QRegularExpression, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from .. import dates
from ..db import Person
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .common import button, ctx_items, label
from .tilegrid import Section


class BirthdayDialog(dialogs._Base):
    """Day, month and year; the day, or the day and month, can stay unknown. ``result_value``: the birthday as text
    (dates.py), "" to remove it, None when cancelled."""

    def __init__(self, parent, name: str, born: str | None):
        super().__init__(parent, "Birthday", 440)
        self.result_value: str | None = None
        self.lay.addWidget(dialogs._plain(f"When was {name} born? Leave the day, or the day and month, as “Unknown” "
                                          "if you don't know them.", muted=True))
        self.day = QComboBox()
        self.day.addItems(["Unknown", *map(str, range(1, 32))])
        self.month = QComboBox()
        self.month.addItems(["Unknown", *calendar.month_name[1:]])
        self.year = QLineEdit()
        self.year.setProperty("plain", True)
        self.year.setValidator(QRegularExpressionValidator(QRegularExpression("[0-9]{0,4}"), self.year))
        self.year.setFixedWidth(100)
        if born:
            parts = dates.parse(born)
            self.day.setCurrentIndex(parts.day or 0)
            self.month.setCurrentIndex(parts.month or 0)
            self.year.setText(str(parts.year))
        row = QHBoxLayout()
        row.setSpacing(12)
        for text, field in (("Day", self.day), ("Month", self.month), ("Year", self.year)):
            field.setAccessibleName(text)
            col = QVBoxLayout()
            col.setSpacing(4)
            caption = label(text)
            caption.setBuddy(field)
            col.addWidget(caption)
            col.addWidget(field)
            row.addLayout(col)
        row.addStretch(1)
        self.lay.addLayout(row)
        self.error = label("", wrap=True)
        theme.set_style(self.error, "color: %(danger)s;")
        self.error.hide()
        self.lay.addWidget(self.error)
        self.remove_btn = button("Remove birthday", danger=True)
        self.remove_btn.setVisible(bool(born))
        self.remove_btn.clicked.connect(self._remove)
        self.cancel_btn = button("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn = button("Save", primary=True)
        self.save_btn.clicked.connect(self._save)
        dialogs._button_row(self, self.remove_btn, right=(self.cancel_btn, self.save_btn))
        self.save_btn.setDefault(True)
        self.year.setFocus()
        dialogs._fit(self)

    def _remove(self) -> None:
        self.result_value = ""
        self.accept()

    def _say(self, text: str, field: QWidget) -> None:
        self.error.setText(text)
        self.error.show()
        dialogs._fit(self)
        field.setFocus()

    def _save(self) -> None:
        year, month, day = self.year.text(), self.month.currentIndex(), self.day.currentIndex()
        if len(year) != 4:
            self._say("Type the year with four digits, for example 1990.", self.year)
            return
        if day and not month:
            self._say("Choose the month too, or leave the day as “Unknown”.", self.month)
            return
        if day and day > calendar.monthrange(int(year), month)[1]:
            self._say(f"There is no {calendar.month_name[month]} {day}, {year}.", self.day)
            return
        born = year + (f"-{month:02d}" if month else "") + (f"-{day:02d}" if day else "")
        try:
            dates.check_born(born)
        except ValueError as e:
            self._say(str(e), self.year)
            return
        self.result_value = born
        self.accept()


def edit_birthday(parent, ctx, person_id: int) -> bool:
    """Ask for someone's birthday and save it as one undo step. True when it changed."""
    db = ctx.db
    p = db.person(person_id)
    if p is None or not p.name:
        return False
    dlg = BirthdayDialog(parent, p.name, p.born)
    if not dialogs.run(dlg) or dlg.result_value is None:
        return False
    born = dlg.result_value or None
    if born == p.born:
        return False
    what = "Remove" if born is None else "Change" if p.born else "Set"
    with db.undoable(f"{what} the birthday of {p.name}"):
        db.set_born(person_id, born)
    return True


def add_ages(sections: list[Section], born: str | None) -> None:
    """Each year of a timeline says how old they were, when it has a photo whose date is known (the file's date on
    disk says nothing about when it was taken)."""
    if not born:
        return
    for s in sections:
        year = next((dates.year_key(t.data) for t in s.tiles if t.data.dated), None)
        old = dates.age_text(dates.age(born, f"{year:04d}")) if year else None
        if old:
            s.subtitle = f"age {old} · {s.subtitle}"


class BornLine(QWidget):
    """One quiet line when photos of someone are dated before they were born: "Show" narrows the page to them
    (``narrowed``, ``ids``), "Show all" goes back. The photos are looked for in the background."""

    changed = Signal(bool)  # other photos are to be shown; True: the button was pressed

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.ids: list[int] = []
        self.narrowed = False
        self._name = ""
        self._for: tuple | None = None  # (person, birthday) that ``ids`` belong to
        self._asked: int | None = None  # the data version they were last looked for
        self._query = BackgroundQuery(self, lambda: self.ctx.db.path)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(30, 0, 28, 4)
        lay.setSpacing(10)
        self.text = label("", "Muted")
        lay.addWidget(self.text)
        self.button = button("Show")
        self.button.clicked.connect(self._pressed)
        lay.addWidget(self.button)
        lay.addStretch(1)
        self.hide()

    def look(self, p: Person) -> None:
        """The person on the page, at every refresh of it."""
        self._name = p.name or ""
        if self._for != (p.id, p.born):  # another person or birthday: what is up isn't about them
            self._for = (p.id, p.born)
            self.ids, self.narrowed, self._asked = [], False, None
            self._query.cancel()
        if p.born and self._asked != self.ctx.data_version:
            self._asked = self.ctx.data_version
            self._query.start(lambda db: db.before_born(p.id), self._found,
                              on_error=lambda: setattr(self, "_asked", None))
        self._write()

    def widen(self) -> None:
        """Back to all photos (the page shows them itself)."""
        if self.narrowed:
            self.narrowed = False
            self._write()

    def _found(self, ids: list[int]) -> None:
        before, was_narrowed = self.ids, self.narrowed
        self.ids = ids
        self.narrowed = was_narrowed and bool(ids)
        self._write()
        if was_narrowed and before != ids:
            self.changed.emit(False)

    def _pressed(self) -> None:
        self.narrowed = not self.narrowed
        self._write()
        self.changed.emit(True)

    def _write(self) -> None:
        n = len(self.ids)
        self.setVisible(n > 0)
        if not n:
            return
        what = ctx_items(self.ctx, n)
        name = self.text.fontMetrics().elidedText(self._name, Qt.ElideRight, 200)  # one line in a small window too
        self.text.setText(f"Showing only {what} dated before {name} was born." if self.narrowed else
                          f"{what} {'is' if n == 1 else 'are'} dated before {name} was born.")
        self.button.setText("Show all" if self.narrowed else "Show")
        self.button.setAccessibleName("Show all photos again" if self.narrowed else
                                      f"Show the photos dated before {self._name} was born")
