"""Dates and ages: what is known about when a photo was taken, and how old someone is on it (no Qt here).

A date is text whose length says how much is known: "1987", "1987-06", "1987-06-14" or "1987-06-14T15:30:00", always
local time. Photos the user gave a date have it in ``Photo.date_user``, birthdays are in ``Person.born`` (never with a
time).

``taken_at`` (unix seconds) is what photos are sorted by. For a date of which only a part is known it is a made-up
moment (``sort_time``), so it is never read back as a date for a photo with a ``date_user``: ``photo_date``, ``known``,
``month_key`` and ``year_key`` look at the right one of the two.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Iterable, NamedTuple

from . import imaging

FIRST_YEAR = 1800
DAY = 86400
MAX_AGE = 130                 # the oldest age a search takes
_FORM = re.compile(r"(\d{4})(?:-(\d\d)(?:-(\d\d)(?:T(\d\d):(\d\d):(\d\d))?)?)?", re.ASCII)


def today() -> date:
    """Today, in local time (a function so tests can say what day it is)."""
    return date.today()


class Parts(NamedTuple):
    """What a date text says; None: not known."""
    year: int
    month: int | None = None
    day: int | None = None
    time: time | None = None


# ---- the text --------------------------------------------------------------------------------------------------------
@lru_cache(1024)  # one date is asked for several times in a row
def parse(text: str) -> Parts:
    """The parts of a date text. ValueError when it isn't one, or there is no such day or time."""
    m = _FORM.fullmatch(text) if isinstance(text, str) else None
    if m is None:
        raise ValueError(f"“{text}” isn't a date.")
    y, mo, d, *clock = [int(g) if g else None for g in m.groups()]
    if mo is not None and not 1 <= mo <= 12:
        raise ValueError(f"There is no month {mo}.")
    try:
        date(y, mo or 1, d if d is not None else 1)
    except ValueError:
        raise ValueError(f"There is no such day as {text[:10]}.") from None
    if clock[0] is None:
        return Parts(y, mo, d)
    if clock[0] > 23 or clock[1] > 59 or clock[2] > 59:
        raise ValueError(f"There is no such time as {text[11:]}.")
    return Parts(y, mo, d, time(*clock))


def check(text: str, latest: date | None = None) -> str:
    """The text, when a photo can have this date: a real one, from 1800 up to tomorrow (``latest``; a photo from a place
    where it is tomorrow already). ValueError, with the reason in plain words, otherwise."""
    if parse(text).year < FIRST_YEAR:
        raise ValueError(f"The year must be {FIRST_YEAR} or later.")
    if first_day(text) > (latest or today() + timedelta(days=1)):
        raise ValueError("This date is in the future.")
    return text


def check_born(text: str) -> str:
    """The text, when someone can be born then: a year, month or day from 1800 up to today. ValueError otherwise."""
    if parse(text).time is not None:
        raise ValueError("A birthday has no time.")
    return check(text, today())


def first_day(text: str) -> date:
    """The first day it can have been."""
    p = parse(text)
    return date(p.year, p.month or 1, p.day or 1)


def last_day(text: str) -> date:
    """The last day it can have been."""
    p = parse(text)
    month = p.month or 12
    return date(p.year, month, p.day or calendar.monthrange(p.year, month)[1])


def sort_time(text: str) -> float:
    """The ``taken_at`` of a photo with this date. A year is its January 1 00:00 and a month its 1st 00:00, so newest
    first they come after everything else of that year or month; a day without a time is 12:00. Never 0, which means
    "no date" everywhere."""
    p = parse(text)
    at = datetime.combine(first_day(text), p.time or time(12 if p.day else 0))
    return imaging.local_timestamp(at) or 1.0


def shifted(text: str, seconds: int) -> str | None:
    """The date moved by this many seconds on the clock (one hour more is one hour more, also over a change to daylight
    saving time). A day without a time only moves by whole days. None: it can't be moved, or not that far."""
    p = parse(text)
    try:
        if p.time is not None:
            out = datetime.combine(date(p.year, p.month, p.day), p.time) + timedelta(seconds=seconds)
        elif p.day is not None and seconds % DAY == 0:
            out = date(p.year, p.month, p.day) + timedelta(days=seconds // DAY)
        else:
            return None
    except OverflowError:
        return None
    # The same range as in ``check``.
    ok = out.year >= FIRST_YEAR and date(out.year, out.month, out.day) <= today() + timedelta(days=1)
    return out.isoformat() if ok else None


def text(when: str, weekday: bool = True, short: bool = False) -> str:
    """A date for people, with only what is known of it: "1987", "June 1987", "Sunday, June 14, 1987" or "Sunday,
    June 14, 1987 · 03:30 PM". ``weekday=False``: without the day of the week (a birthday). ``short=True``: a full
    day as "Sun, Jun 14, 1987"."""
    p = parse(when)
    if p.month is None:
        return str(p.year)
    if p.day is None:
        return first_day(when).strftime("%B %Y")
    at = datetime.combine(first_day(when), p.time or time())
    day = ("%a, " if short else "%A, ") if weekday else ""
    return at.strftime(day + ("%b %d, %Y" if short else "%B %d, %Y") + (" · %I:%M %p" if p.time else ""))


# ---- the date of a photo ---------------------------------------------------------------------------------------------
def _local(taken_at: float | None) -> datetime | None:
    if not taken_at:
        return None
    try:
        return imaging.local_datetime(taken_at)
    except (ValueError, OverflowError, OSError):
        return None


def date_of(date_user: str | None, taken_at: float | None) -> str | None:
    """The date text of a photo with these two columns: the user's date, else the local time of ``taken_at`` (whole
    seconds). None: it has no date."""
    if date_user:
        return date_user
    at = _local(taken_at)
    return at.isoformat(timespec="seconds") if at is not None else None


def photo_date(photo) -> str | None:
    """The date text of a ``Photo``; None: it has no date. Whether it is a real one or only the file's date on disk says
    ``photo.dated``."""
    return date_of(photo.date_user, photo.taken_at)


def known(photo, short: bool = False) -> str:
    """What is known about when the photo was taken, for people (see ``text``); "Unknown" without a date."""
    when = photo_date(photo)
    return text(when, short=short) if when else "Unknown"


def month_key(photo) -> tuple[int, int | None] | None:
    """(year, month) of the section a photo belongs in. The month is None when only the year is known; None: no date.
    A year-only photo sorts as January 1 00:00, so one taken in that very second can stand after it."""
    if photo.date_user:
        p = parse(photo.date_user)
        return p.year, p.month
    at = _local(photo.taken_at)
    return (at.year, at.month) if at is not None else None


def year_key(photo) -> int | None:
    """The year of the section a photo belongs in; None: no date."""
    key = month_key(photo)
    return key[0] if key else None


# ---- birthdays and ages ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Age:
    """How old someone can be: ``low`` to ``high`` whole years. ``months``: the same in months, for someone under two
    when the month is known on both sides."""
    low: int
    high: int
    months: tuple[int, int] | None = None


def birthdays(given: Iterable[str | None]) -> list[str]:
    """The different birthdays among these, in the order given. One that only says less than another ("1990" beside
    "1990-05-14") isn't a different one."""
    all_ = list(dict.fromkeys(b for b in given if b))
    return [b for b in all_ if not any(o != b and o.startswith(b) for o in all_)]


def _months(born: date, on: date) -> int:
    """Whole months from one day to the other. Who is born on a day the month doesn't have (February 29) has the
    birthday on the 1st of the next one."""
    return (on.year - born.year) * 12 + on.month - born.month - (on.day < born.day)


def age(born: str, when: str) -> Age | None:
    """How old someone born then is at that date (both texts), from the first and last day each of them can be. None:
    not born yet for certain."""
    if last_day(when) < first_day(born):
        return None
    low = max(0, _months(last_day(born), first_day(when)))
    high = _months(first_day(born), last_day(when))
    fine = high < 24 and parse(born).month is not None and parse(when).month is not None
    return Age(low // 12, high // 12, (low, high) if fine else None)


def photo_age(born: str | None, photo) -> Age | None:
    """How old someone is on a photo. None when it can't be told: no birthday, not born yet, or a photo that isn't
    ``dated`` (the file's date on disk says nothing about when it was taken)."""
    return age(born, photo_date(photo)) if born and photo.dated else None


def age_text(a: Age | None) -> str | None:
    """"3", "3 or 4", "8 months", "7 or 8 months", "newborn" (under one month), "under 1" (when the months aren't
    known); None for None."""
    if a is None:
        return None
    if a.months is not None:
        low, high = a.months
        if high == 0:
            return "newborn"
        if low == 0:
            return f"under {high + 1} months"
        return f"{low} month{'s' if low > 1 else ''}" if low == high else f"{low} or {high} months"
    if a.high == 0:
        return "under 1"
    return str(a.low) if a.low == a.high else f"{a.low} or {a.high}"


def _birthday(born: date, years: int) -> date:
    try:
        return born.replace(year=born.year + years)
    except ValueError:  # February 29
        return date(born.year + years, 3, 1)


def age_window(born: str, low: int, high: int) -> tuple[date, date]:
    """The days on which someone can be ``low`` to ``high`` years old: from the first day up to, not including, the
    second."""
    return _birthday(first_day(born), low), _birthday(last_day(born), high + 1)


def day_start(day: date) -> float:
    """The unix seconds a local day begins at."""
    return imaging.local_timestamp(datetime.combine(day, time()))
