"""Change date: say when photos and videos were really taken. Only RulZ keeps the date; the files are not changed."""
from __future__ import annotations

import os
import re
import sqlite3
from collections import Counter
from datetime import date

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLineEdit, QSpinBox, QStackedWidget, QVBoxLayout,
                               QWidget)

from .. import dates
from ..db import FILE_DATED, OWN_TAKEN, TAKEN_BACK
from . import dialogs, theme
from .common import Segmented, date_mark, item_count, label

DAY, MONTH, YEAR, SHIFT, FILE = range(5)
CHOICES = ["Day", "Month", "Year", "Shift", "Use the file's date"]
MONTHS = [date(2000, m, 1).strftime("%B") for m in range(1, 13)]
_CLOCK = re.compile(r"(\d{1,2})[:.](\d\d)(?:[:.](\d\d))?(?:\s*([ap])\.?(?:m\.?)?)?", re.IGNORECASE | re.ASCII)


def change_date(parent, ctx, photo_ids: list[int]) -> bool:
    """Ask for the new date of these photos (and videos), then save it as one undo step and have every page read the
    library again. True: something was changed."""
    ids = list(dict.fromkeys(photo_ids))
    first = next((p for p in (ctx.db.photo(i) for i in ids) if p is not None), None)
    if first is None:
        if ids:
            dialogs.info(parent, "Change date", "These photos are no longer in your library.")
        return False
    dlg = DateDialog(parent, ctx, ids, first)
    if not dialogs.run(dlg):
        return False
    if dlg.changed:
        viewing = getattr(ctx, "root", None) is not None and ctx.root.currentWidget() is ctx.viewer
        ctx.data_changed(quiet=viewing)  # the viewer redoes its own panel; the pages refresh when it closes
    if dlg.message:
        dialogs.info(parent, "Change date", dlg.message)
    return dlg.changed > 0


def parse_clock(text: str) -> str | None:
    """"15:30", "3:30 pm" or "15:30:45" as "15:30:00"; None when it isn't a time."""
    m = _CLOCK.fullmatch(text.strip())
    if m is None:
        return None
    hour, minute, second = int(m[1]), int(m[2]), int(m[3] or 0)
    if m[4]:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if m[4].lower() == "p" else 0)
    if hour > 23 or minute > 59 or second > 59:
        return None
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def _why_not(own: str | None, seconds: int) -> str:
    """Why ``Database.shift_dates`` leaves a photo with this date as it is."""
    if not own:
        return "it has no date"
    p = dates.parse(own)
    if p.day is None:
        return "only its month or year is known"
    if p.time is None and seconds % dates.DAY:
        return "only its day is known, so it moves by whole days only"
    return "its new date would be before 1800 or in the future"


def _said(when: str | None, mark: str = "") -> str:
    """A date text for people, with its mark."""
    if not when:
        return "Unknown"
    return dates.text(when) + (f" ({mark})" if mark else "")


class DateDialog(dialogs._Base):
    """``changed``: how many photos got another date; ``message``: what to tell the user afterwards, if anything."""

    def __init__(self, parent, ctx, ids: list[int], first):
        many = len(ids) > 1
        self.ctx, self.ids, self.first, self.many = ctx, ids, first, many
        self.changed, self.message = 0, ""
        super().__init__(parent, f"Change the date of {self._count(len(ids))}" if many else "Change date", 500)
        # What the first photo's date is now, and what it would be with the file's date again.
        self.own = dates.photo_date(first)
        row = ctx.db.one(f"SELECT {TAKEN_BACK} AS again, {FILE_DATED} AS file_dated, {OWN_TAKEN} AS own_time "
                         "FROM photos WHERE id=?", (first.id,))
        self.own_time = row["own_time"]  # the moment its file gave it, whose time Database.set_dates can keep
        self.file_again, self.file_dated = dates.date_of(None, row["again"]), bool(row["file_dated"])
        self.given, self.unread = self._counts()

        if many:
            shown = label(f"Shown for the first one: {os.path.basename(first.path)}", "Muted", wrap=True)
            self.lay.addWidget(shown)
        self.now = label(f"Now: {_said(self.own, date_mark(first))}", wrap=True)
        self.lay.addWidget(self.now)
        self.choice = Segmented(CHOICES)
        self.choice.setAccessibleName("How to change the date")
        for b in self.choice.buttons:
            b.setAutoDefault(False)  # Enter means Change date, wherever the focus is
        self.lay.addWidget(self.choice)

        self.fields = QStackedWidget()
        self.fields.addWidget(self._date_fields())
        self.fields.addWidget(self._shift_fields())
        self.lay.addWidget(self.fields)
        self.hint = label("", "Muted", wrap=True)
        self.lay.addWidget(self.hint)
        self.becomes = label("", wrap=True)
        self.becomes.setStyleSheet("font-weight: 600;")
        self.lay.addWidget(self.becomes)
        self.error = label("", wrap=True)
        theme.set_style(self.error, "color: %(danger)s;")
        self.error.setAccessibleName("Problem")
        self.error.hide()
        self.lay.addWidget(self.error)
        self.lay.addWidget(label("The photo files are not changed.", "Muted"))
        self.lay.addStretch(1)
        self.ok = self.add_buttons("Change date")
        self.ok.clicked.disconnect()
        self.ok.clicked.connect(self._accept)

        self._start()
        self.choice.changed.connect(self._choose)

    def _count(self, n: int) -> str:
        counter = getattr(self.ctx, "count_of", None)
        return counter(n, self.ids) if counter else item_count(n, False)

    def _counts(self) -> tuple[int, int]:
        """How many of the photos have a date from the user, and how many have neither that, nor a file date that was
        read yet, nor a time known from before (they can't keep a time of day)."""
        given = unread = 0
        for start in range(0, len(self.ids), 500):
            chunk = self.ids[start:start + 500]
            r = self.ctx.db.one(
                "SELECT COALESCE(SUM(date_user IS NOT NULL), 0), "
                f"COALESCE(SUM(date_user IS NULL AND date_fp IS NOT COALESCE(fp, '') AND ({OWN_TAKEN}) IS NULL), 0) "
                "FROM photos "
                f"WHERE id IN ({','.join('?' * len(chunk))})", chunk)
            given, unread = given + r[0], unread + r[1]
        return given, unread

    # ---- the fields -----------------------------------------------------------
    def _column(self, row: QHBoxLayout, caption: str, widget: QWidget, name: str) -> QWidget:
        """A field with its caption above it; hiding the returned widget hides both."""
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        col.addWidget(label(caption, "Muted"))
        col.addWidget(widget)
        widget.setAccessibleName(name)
        row.addWidget(box)
        return box

    def _line(self, width: int, length: int, placeholder: str = "") -> QLineEdit:
        edit = QLineEdit()
        edit.setProperty("plain", True)
        edit.setFixedWidth(width)
        edit.setMaxLength(length)
        edit.setPlaceholderText(placeholder)
        edit.textChanged.connect(lambda *_: self._edited())
        return edit

    def _date_fields(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.day = self._line(70, 2)
        self.month = QComboBox()
        self.month.addItems(MONTHS)
        self.month.setPlaceholderText("Choose…")
        self.month.setMinimumWidth(130)
        self.month.currentIndexChanged.connect(lambda *_: self._edited())
        self.year = self._line(80, 4)
        self.time = self._line(130, 14, "Optional")
        self.time.setToolTip("Such as 15:30 or 3:30 PM. Leave it empty if you don't know it.")
        self.day_box = self._column(row, "Day", self.day, "Day")
        self.month_box = self._column(row, "Month", self.month, "Month")
        self.year_box = self._column(row, "Year", self.year, "Year")
        self.time_box = self._column(row, "Time", self.time, "Time of day (optional)")
        row.addStretch(1)
        return page

    def _shift_fields(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        spins = []
        for caption, top in (("Days", 100_000), ("Hours", 999), ("Minutes", 999)):
            spin = QSpinBox()
            spin.setRange(0, top)
            spin.setMinimumWidth(80)
            spin.valueChanged.connect(lambda *_: self._edited())
            self._column(row, caption, spin, caption)
            spins.append(spin)
        self.days, self.hours, self.minutes = spins
        self.direction = QComboBox()
        self.direction.addItems(["Later", "Earlier"])
        self.direction.currentIndexChanged.connect(lambda *_: self._edited())
        self._column(row, "Direction", self.direction, "Earlier or later")
        row.addStretch(1)
        return page

    def _start(self) -> None:
        """Fill the fields from the first photo's date, and pick the choice that says as much as it does."""
        choice = DAY
        if self.own:
            p = dates.parse(self.own)
            self.year.setText(str(p.year))
            if p.month:
                self.month.setCurrentIndex(p.month - 1)
            else:
                self.month.setCurrentIndex(-1)
            if p.day:
                self.day.setText(str(p.day))
            # The time of a file's date on disk says nothing about when the photo was taken.
            if p.time and (self.first.date_user or self.own_time) and not self.many:
                self.time.setText(p.time.strftime("%H:%M:%S" if p.time.second else "%H:%M"))
            choice = YEAR if p.month is None else MONTH if p.day is None else DAY
        else:
            self.month.setCurrentIndex(-1)
        self.choice.set_current(choice)
        self._choose(choice)
        {DAY: self.day, MONTH: self.month, YEAR: self.year}[choice].setFocus()

    def _choose(self, choice: int) -> None:
        self.fields.setCurrentIndex(1 if choice == SHIFT else 0)
        self.fields.setVisible(choice != FILE)  # the file's date needs nothing entered
        self.day_box.setVisible(choice == DAY)
        self.month_box.setVisible(choice in (DAY, MONTH))
        self.time_box.setVisible(choice == DAY and not self.many)
        self.hint.setText(self._hint(choice))
        self.hint.setVisible(bool(self.hint.text()))
        self._edited()

    def _hint(self, choice: int) -> str:
        if choice == DAY and self.many:
            text = "Each photo keeps its own time of day, if it has one."
            if self.unread:
                text += (f" RulZ hasn't read the file date of {self._count(self.unread)} yet, so "
                         f"{'it gets' if self.unread == 1 else 'they get'} the day without a time.")
            return text
        if choice == MONTH:
            return "For when you don't know the day."
        if choice == YEAR:
            return "For when you only know the year."
        if choice == SHIFT:
            return ("Moves every date by the same amount, for a camera whose clock was wrong. A photo of which only "
                    "the day is known moves by whole days; one with only a month or year stays as it is.")
        if choice == FILE:
            return "Takes away the date you gave, so the date in the file counts again."
        return ""

    # ---- what was entered -------------------------------------------------------
    def _seconds(self) -> int:
        total = self.days.value() * dates.DAY + self.hours.value() * 3600 + self.minutes.value() * 60
        return -total if self.direction.currentIndex() == 1 else total

    def _number(self, edit: QLineEdit, what: str) -> int:
        text = edit.text().strip()
        if not text:
            raise ValueError(f"Enter the {what}.")
        if not (text.isascii() and text.isdigit()):
            raise ValueError(f"The {what} must be a number.")
        return int(text)

    def _value(self, choice: int) -> str:
        """The date text for Day, Month or Year. ValueError, with the reason in plain words, when it isn't one."""
        day = self._number(self.day, "day") if choice == DAY else None
        month = self.month.currentIndex() + 1
        if choice != YEAR and not month:
            raise ValueError("Choose a month.")
        year = self._number(self.year, "year")
        if year < dates.FIRST_YEAR:
            raise ValueError(f"The year must be {dates.FIRST_YEAR} or later.")
        value = f"{year:04d}"
        if choice != YEAR:
            value += f"-{month:02d}"
        if choice == DAY:
            try:
                date(year, month, day)
            except ValueError:
                raise ValueError(f"There is no {MONTHS[month - 1]} {day}, {year}.") from None
            value += f"-{day:02d}"
            if not self.many and self.time.text().strip():
                clock = parse_clock(self.time.text())
                if clock is None:
                    raise ValueError("Enter the time as 15:30 or 3:30 PM, or leave it empty.")
                value += f"T{clock}"
        return dates.check(value)

    def _becomes(self) -> str:
        """What the first photo's date would be. ValueError when what was entered isn't usable yet."""
        choice = self.choice.current()
        if choice == FILE:
            if not self.first.date_user:
                return f"{_said(self.own, date_mark(self.first))}, as now"
            return _said(self.file_again, "" if self.file_dated else "file date")
        if choice == SHIFT:
            seconds = self._seconds()
            if not seconds:
                raise ValueError("Enter how far to move the date.")
            moved = dates.shifted(self.own, seconds) if self.own else None
            if moved:
                return _said(moved, "corrected")
            return f"{_said(self.own, date_mark(self.first))}, as now: {_why_not(self.own, seconds)}"
        value = self._value(choice)
        if choice == DAY and self.many:  # as Database.set_dates does with keep_time
            value += (dates.date_of(self.first.date_user, self.own_time) or "")[10:]
        return _said(value, "corrected")

    def _edited(self) -> None:
        if not hasattr(self, "ok"):  # still being built
            return
        self.error.hide()
        try:
            self.becomes.setText(f"Becomes: {self._becomes()}")
        except ValueError:
            self.becomes.setText("Becomes: …")
        self._fit()

    def _fit(self) -> None:
        """Grow the dialog to what it shows now: a dialog doesn't do that by itself for texts that wrap."""
        self.lay.activate()
        width = max(self.width(), self.minimumWidth()) if self.isVisible() else self.minimumWidth()
        need = self.lay.totalHeightForWidth(width)
        if self.isVisible() and need > self.height():
            self.resize(width, need)
        self.setMinimumHeight(need)

    # ---- saving -----------------------------------------------------------------
    def _problem(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()
        self._fit()

    def _accept(self) -> None:
        choice = self.choice.current()
        try:
            if choice == FILE and not self.given:
                raise ValueError("None of these photos has a date from you, so there is nothing to take away."
                                 if self.many else
                                 "This photo has no date from you, so there is nothing to take away.")
            if choice == SHIFT:
                seconds = self._seconds()
                if not seconds:
                    raise ValueError("Enter how far to move the date.")
                if not self.many and not (self.own and dates.shifted(self.own, seconds)):
                    raise ValueError(f"This photo can't be moved: {_why_not(self.own, seconds)}.")
            value = self._value(choice) if choice <= YEAR else None  # None: the file's date again
        except ValueError as e:
            self._problem(str(e))
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)  # tens of thousands of photos take a moment
        try:
            db = self.ctx.db
            with db.undoable("Change the date") as step:
                if choice == SHIFT:
                    why = self._skip_reasons(seconds)
                    done, skipped = db.shift_dates(self.ids, seconds)
                    if skipped:
                        self.message = self._skip_message(done, skipped, why)
                else:
                    done = db.set_dates(self.ids, value, keep_time=choice == DAY and self.many)
                step.label = f"Change the date of {self._count(done)}"
            self.changed = done
        except sqlite3.OperationalError:
            self.message = ""  # rolled back with the rest
            self._problem("Your library is busy right now, so nothing was changed. Try again in a moment.")
            return
        except ValueError as e:
            self._problem(str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.accept()

    def _skip_reasons(self, seconds: int) -> Counter:
        why: Counter = Counter()
        for start in range(0, len(self.ids), 500):
            chunk = self.ids[start:start + 500]
            for r in self.ctx.db.q(f"SELECT date_user, taken_at FROM photos WHERE id IN ({','.join('?' * len(chunk))})",
                                   chunk):
                own = dates.date_of(r["date_user"], r["taken_at"])
                if own is None or dates.shifted(own, seconds) is None:
                    why[_why_not(own, seconds)] += 1
        return why

    def _skip_message(self, done: int, skipped: int, why: Counter) -> str:
        head = f"Moved the date of {self._count(done)}." if done else "No date was changed."
        reasons = "".join(f"\n· {n:,}: {reason}" for reason, n in why.most_common())
        return f"{head} {self._count(skipped)} {'was' if skipped == 1 else 'were'} left as before:{reasons}"
