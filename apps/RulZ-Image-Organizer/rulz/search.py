"""Photo search by people, facial expression, head direction, AI tags and look-for searches, dates, ages and places.

Syntax: comma-separated groups; words in one group describe ONE face.
    "smiling"                 -> photos with anyone smiling
    "Mom smiling"             -> photos where Mom is smiling
    "Mom smiling, Dad"        -> Mom smiling and Dad somewhere in the photo
    "facing left"             -> anyone turned towards the left of the photo
    "Dad looking down, sad"   -> Dad looking down, and someone looking sad
    "red sweater, Mom"        -> the AI found a red sweater (Look for…, or an AI tag), and Mom is in it

A group that is no one's name and no expression is looked up in the AI results: a saved Look for… search
with that exact text, and AI tags containing those words.

Words that filter the photo, not a person, work inside any group:
    "2019", "2010-2014", "2010 to 2014"   -> photos taken in those years
    "june", "june 2019"                   -> that month (of any year, or of that year)
    "on this day"                         -> today's date in earlier years
    "Mom 2010-2014"                       -> Mom, in those years
    A photo of which only the year or month is known is found by that, never by more than is known.
    "favourites"                          -> the photos marked as favourites (a group of its own)
    "videos", "Mom videos 2019"           -> only the videos
    "album:Wedding", 'album:"Mom\'s 90th"' -> the photos in that album

Ages, from the birthdays of people and the dates of photos (rulz/dates.py):
    "Emma age 3", "Emma aged 3 to 5"      -> photos on which Emma can be that old (her birthday or the photo's date may
                                             only be known by the year); "age 0-2" is a range too, up to 130
    "Emma smiling age 3"                  -> Emma smiling at 3: with other words about a face it is that same face
    "age 3", "smiling age 3"              -> anyone with a birthday
Everyone counts by their own birthday, also two people of one name. A photo without a real date (only the file's date on
disk is known) has no ages.

Places, from the GPS position in the photos (rulz/places.py), only those the library has photos from:
    "Paris", "France", "Texas"            -> a town, a state or a country, as a whole name, ignoring case and accents
    "Paris, Texas", "Mom smiling Paris"   -> comma-separated groups are ANDed; a place inside a group is split off
    "usa", "america", "uk", "holland"     -> United States, United Kingdom, the Netherlands ("us" is not one)
    "place:Paris", 'place:"New York"'     -> always the place, never a person or an AI tag

When one text could mean several things, the first of these wins: text in quotes; someone's full name; an age (unless
the whole group is a saved Look for search); a date word; favourites and albums; a named person who has this whole word
in their name; a place; an AI tag or Look for search; part of a name. Expression words keep meaning expressions. A
place that loses to a person is said so in ``SearchResult.note``. Where no place is involved the order is the one it
always was (an AI tag for the whole group, then a person with the whole word, then the AI again for the name).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date

from . import attributes, dates, places
from .db import Database, on_this_day_days


@dataclass
class SearchResult:
    photo_ids: set[int] | None   # None = no filter (show everything)
    problem: str | None = None   # explanation when a name couldn't be found
    hint: str | None = None      # what to try when dates, favourites, albums or places matched no photo
    note: str | None = None      # what the search did that may surprise: a name taken as a person, not a place


def current_date() -> date:
    """Today, in local time (a function so tests can say what day it is)."""
    return date.today()


def _norm(name: str) -> str:
    return " ".join(name.lower().split())


_SEPARATORS = re.compile(r"[,;&+]|\band\b", re.IGNORECASE)
# Quoted text that stands on its own, between spaces or separators: the inch marks in 6" ruler and 8" board don't.
_LITERAL_RE = re.compile(r"(?<![^\s,;&+])(?:\"[^\"]*\"|\u201c[^\u201d]*\u201d)(?![^\s,;&+])")


def _split(text: str, sep: re.Pattern, names=()) -> list[str]:
    """The parts of the text between the separators, except those inside quotes and inside one of ``names``."""
    keep = [m.span() for m in _LITERAL_RE.finditer(text)]
    for name in sorted(names, key=len, reverse=True):
        for a, b in _name_spans(text, [name]):
            before, after = text[:a].rstrip(), text[b:].lstrip()
            if (not any(a < kb and b > ka for ka, kb in keep)  # only a group of its own is the name
                    and (not before or re.search(r"(?:[,;&+]|\band)$", before, re.IGNORECASE))
                    and (not after or _SEPARATORS.match(after))):
                keep.append((a, b))
    out, last = [], 0
    for m in sep.finditer(text):
        if not any(a <= m.start() < b for a, b in keep):
            out.append(text[last:m.start()])
            last = m.end()
    out.append(text[last:])
    return [p.strip() for p in out if p.strip()]


def _groups(text: str, whole, names=()) -> list[str]:
    """The groups of a search: split at commas, semicolons, "and", "&" and "+", but not inside quotes. A
    comma-separated part that is someone's whole name or a saved AI search ("salt and pepper") stays in one piece,
    and so does someone's whole name with a comma in it ("Smith, Jane")."""
    names = [n for n in names if "," in n or ";" in n]
    out: list[str] = []
    for part in _split(text, re.compile(r"[,;]"), names):
        out += [part] if whole(part) else _split(part, _SEPARATORS, names)
    return out


FAVOURITE_WORDS = {"favourites", "favourite", "favorites", "favorite"}
# "videos" and the words that join it to the rest: "Mom's videos", "videos of Mom", "Mom in videos", "videos from 2019"
_VIDEOS_RE = re.compile(r"(?:['\u2019]s\s+)?(?:\b(?:in|of|with|from|at)\s+)?\bvideos\b(?:\s+(?:in|of|with|from|at)\b)?",
                        re.IGNORECASE)

_MONTHS = {name: i for i, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"),
    ("november", "nov"), ("december", "dec")), 1) for name in names}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
MONTH_NAMES = frozenset(_MONTHS)  # "june", "jun", ...: words that mean a date, for the search box's list
_YEAR = r"(?:18|19|20)\d\d"
# One date term: a range, "on this day", a month with a year, a year, or a month (tried in this order).
_DATE_RE = re.compile(
    rf"(?P<range>\b(?P<y1>{_YEAR})(?:\s*[-\u2013\u2014]\s*|\s+to\s+)(?P<y2>{_YEAR})\b)"
    rf"|(?P<otd>\bon\s+this\s+day\b)"
    rf"|(?P<my>\b(?P<m1>{_MONTH})\s+(?P<y3>{_YEAR})\b)"
    rf"|(?P<year>\b{_YEAR}\b)"
    rf"|(?P<month>\b(?:{_MONTH})\b)", re.IGNORECASE)
# "age 3", "aged 3 to 5", "ages 0-2"
_AGE_RE = re.compile(r"\bage[ds]?\s+(\d{1,3})(?:(?:\s*[-\u2013\u2014]\s*|\s+to\s+)(\d{1,3}))?\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d")
_ALBUM_RE = re.compile(r"\balbum:\s*(?:\"([^\"]*)\"|\u201c([^\u201d]*)\u201d|([^,;]+))", re.IGNORECASE)
_PLACE_RE = re.compile(r"\bplace:\s*(?:\"([^\"]*)\"|\u201c([^\u201d]*)\u201d|([^,;]+))", re.IGNORECASE)


def _month(word: str) -> int:
    """The number of a month _DATE_RE found. Ignoring case, it also takes a Turkish i ("APRİL") and a long s."""
    return _MONTHS[word.translate({0x130: "i", 0x131: "i", 0x17f: "s"}).lower()]


@dataclass
class DateTerm:
    years: tuple[int, int] | None = None   # first and last year, inclusive
    month: int | None = None
    this_day: bool = False

    def photos(self, db: Database, today: date) -> set[int]:
        if self.this_day:
            return db.photos_taken(month=today.month, days=on_this_day_days(today), before_year=today.year)
        return db.photos_taken(years=self.years, month=self.month)


def look_suggestion(text: str) -> str:
    """How the search box offers an earlier Look for: in quotes when the search would take the words apart ("birthday
    in june" has a date in it), so that picking it finds what the AI answered."""
    apart = (re.search("[,;]", text) or any(p.search(text) for p in (_DATE_RE, _ALBUM_RE, _PLACE_RE))
             or _norm(text) in FAVOURITE_WORDS)
    return quote(text) if apart else text


def _take_dates(group: str, names, keep=()) -> tuple[str, list[DateTerm]]:
    """The date terms in a group, and the group without them. A date word that is someone's whole name
    ("June") stays a name; in "June 2019" only the year is taken then. ``keep``: parts of the group that are names
    of places ("Mar del Plata"), which are not dates either."""
    terms: list[DateTerm] = []
    cuts: list[tuple[int, int]] = []
    # Full names win: a date word inside a person's whole (several-word) name, "Mary June", belongs to the name.
    protected: list[tuple[int, int]] = list(keep)
    for name in sorted(_maybe_in(group, [n for n in names if " " in n]), key=len, reverse=True):
        pat = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.IGNORECASE)
        protected += [m.span() for m in pat.finditer(group)]

    def in_name(a: int, b: int) -> bool:
        return any(a < pb and b > pa for pa, pb in protected)

    for m in _DATE_RE.finditer(group):
        if any(a <= m.start() < b for a, b in cuts):
            continue  # inside a range already taken
        if m.group("range"):
            a, b = int(m.group("y1")), int(m.group("y2"))
            term = DateTerm(years=(min(a, b), max(a, b)))
        elif m.group("otd"):
            term = DateTerm(this_day=True)
        elif m.group("my"):
            year = int(m.group("y3"))
            if _norm(m.group("m1")) in names or in_name(*m.span("m1")):
                if in_name(*m.span("y3")):
                    continue
                rest = _DATE_RE.match(group, m.start("y3"))  # "June 2018-2019": the range, not just 2018
                if rest is not None and rest.group("range"):
                    a, b = int(rest.group("y1")), int(rest.group("y2"))
                    terms.append(DateTerm(years=(min(a, b), max(a, b))))
                    cuts.append(rest.span())
                else:
                    terms.append(DateTerm(years=(year, year)))  # "June 2019" with a person called June
                    cuts.append(m.span("y3"))
                continue
            month = _month(m.group("m1"))
            rest = _DATE_RE.match(group, m.start("y3"))  # "June 2018-2019": that month of every year in the range
            if rest is not None and rest.group("range") and not in_name(*rest.span()):
                a, b = int(rest.group("y1")), int(rest.group("y2"))
                terms.append(DateTerm(years=(min(a, b), max(a, b)), month=month))
                cuts.append((m.start(), rest.end()))
                continue
            term = DateTerm(years=(year, year), month=month)
        elif m.group("year"):
            term = DateTerm(years=(int(m.group(0)),) * 2)
        else:
            term = DateTerm(month=_month(m.group(0)))
        if _norm(m.group(0)) in names or in_name(*m.span()):
            continue
        terms.append(term)
        cuts.append(m.span())
    if not cuts:
        return group, []
    return _without_filter(group, cuts, protected, names), terms


def _take_ages(group: str, names) -> tuple[str, list[tuple[int, int]]]:
    """The ages asked for in a group, as (from, to), and the group without them. As with dates, one inside someone's
    full name or inside quotes isn't an age; nor is one nobody reaches."""
    protected = _name_spans(group, names) + [m.span() for m in _QUOTED_RE.finditer(group)]
    ages, cuts = [], []
    for m in _AGE_RE.finditer(group):
        low, high = sorted((int(m[1]), int(m[2] or m[1])))
        if high <= dates.MAX_AGE and not any(a < m.end() and b > m.start() for a, b in protected):
            ages.append((low, high))
            cuts.append(m.span())
    if not cuts:
        return group, []
    return _without_filter(group, cuts, protected, names), ages


def _without_filter(group: str, cuts, protected: list[tuple[int, int]], names) -> str:
    """The group without dates or ages. "photos from 2019" is every photo of that year then, not an AI tag with
    "photos" in it."""
    # Someone can be called "?": punctuation that is a whole name isn't left over from what is cut.
    protected = protected + [m.span() for m in re.finditer(r"\S+", group) if _punct(m[0]) and _norm(m[0]) in names]
    left, linked = _without(group, cuts, protected)
    if linked and _norm(left) not in names and not any(attributes.parse_group(left)[:2]):
        return ""
    return left


def _take_videos(group: str, names) -> tuple[str, bool]:
    """The group without the word "videos", and whether it was there. Inside someone's full name it belongs to that."""
    protected = _name_spans(group, [n for n in names if " " in n])
    for m in _VIDEOS_RE.finditer(group):
        if not any(a < m.end() and b > m.start() for a, b in protected):
            return " ".join((group[:m.start()] + " " + group[m.end():]).split()), True
    return group, False


def _take_albums(text: str) -> tuple[list[str], str]:
    """The album names asked for (album:Name, album:"Two words", or up to the next comma) and the text without them."""
    return _take_terms(text, _ALBUM_RE)


def _take_places(text: str) -> tuple[list[str], str]:
    """The same for places: place:Paris, place:"New York"."""
    return _take_terms(text, _PLACE_RE)


def _take_terms(text: str, pattern) -> tuple[list[str], str]:
    quoted = [m.span() for m in _QUOTED_RE.finditer(text)]
    found = [m for m in pattern.finditer(text) if not any(a < m.start() < b for a, b in quoted)]  # "album:x" is text
    if not found:
        return [], text
    out, last = [], 0
    for m in found:
        out.append(text[last:m.start()])
        last = m.end()
    out.append(text[last:])
    return [next(g for g in m.groups() if g is not None).strip() for m in found], " ".join(out)


def search(db: Database, text: str, extra_conditions: list[str] | None = None, today: date | None = None,
           places_limit: int | None = None, leave_out: list[int] | None = None, no_people: bool = False) -> SearchResult:
    """The photos a search text finds (see ``_search``), without those that show anyone in ``leave_out`` (person
    ids), whoever else is in them. ``no_people``: only photos in which no face was found at all."""
    found = _search(db, text, extra_conditions, today, places_limit)
    if not (leave_out or no_people) or found.photo_ids == set():
        return found
    before = found.photo_ids if found.photo_ids is not None else db.photo_ids()
    kept = before & db.photos_without_people() if no_people else before - db.search_faces(list(leave_out), [])
    if before and not kept:
        found.hint = ("Every photo that matches has people in it, or is still waiting to be scanned. Turn off "
                      "No people in the filters to see them." if no_people else
                      "Every photo that matches shows someone you left out. Look under People in the filters.")
    found.photo_ids = kept
    return found


class _Asked:
    """The library during one search: each of these questions about it is asked once. The sets are shared, so nothing
    may change them."""

    def __init__(self, db: Database):
        self._db, self._answers = db, {}

    def __getattr__(self, name):
        return getattr(self._db, name)

    def _once(self, name: str, *args):
        key = (name, *(tuple(a) if isinstance(a, list) else a for a in args))
        if key not in self._answers:
            self._answers[key] = getattr(self._db, name)(*args)
        return self._answers[key]

    def ai_tag_matches(self, text):
        return self._once("ai_tag_matches", text)

    def ai_search_id(self, text):
        return self._once("ai_search_id", text)

    def ai_answered(self, search_id):
        return self._once("ai_answered", search_id)

    def search_faces(self, person_ids, conditions):
        return self._once("search_faces", person_ids, conditions)


def _search(db: Database, text: str, extra_conditions: list[str] | None = None,
            today: date | None = None, places_limit: int | None = None) -> SearchResult:
    """The photos a search text finds. ``places_limit``: when the text needs the places of photos and more positions
    than this are not worked out yet, ``places.NotReady`` is raised instead of working them out here (the window
    passes it, so that a big library is worked out in the background); None: always the full answer."""
    extra = list(extra_conditions or [])
    if not text.strip() and not extra:
        return SearchResult(None)
    today = today or current_date()
    people = db.named_people()
    library, db = db, _Asked(db)
    by_name: dict[str, list[int]] = {}
    for p in people:
        by_name.setdefault(_norm(p.name), []).append(p.id)
    album_names, text = _take_albums(text)
    place_names, text = _take_places(text)
    finder = places.for_search(library, places_limit)  # None: no photo has a position, or the place list is missing
    groups = _groups(text, lambda g: _quoted(g) is not None or _norm(g) in by_name
                     or db.ai_search_id(g) is not None or bool(db.ai_tag_matches(g))
                     or (finder is not None and _SPLITTERS.search(g) is not None and finder.exact(g) is not None),
                     by_name)

    def whole_words(name: str) -> list[int]:
        """People with these whole words in their name ("dad" finds "Dad Smith"; "car" doesn't find "Carl")."""
        pat = re.compile(rf"\b{re.escape(name)}\b")
        return by_name.get(name) or [p.id for p in people if pat.search(_norm(p.name))]

    pnorm = {p.id: places.norm(p.name) for p in people}

    def whole_words_n(text: str) -> list[int]:
        """The same, with both sides in the form place names are compared in ("sao paulo" is "São Paulo Smith"'s).
        Only used to decide between a person and a place."""
        key = places.norm(text)
        if not key:
            return []
        pat = re.compile(rf"\b{re.escape(key)}\b")
        return [i for i, n in pnorm.items() if pat.search(n)]

    def matching(name: str) -> list[int]:
        exact = by_name.get(name)
        return exact or [p.id for p in people if name in _norm(p.name)]

    queries: list[tuple[list[int] | None, list[str], tuple]] = []  # who (None: anyone), what their face is like, ages
    ages: list[tuple[int, int]] = []  # of the group that is being read
    photo_sets: list[set[int]] = []  # AI matches: whole photos, not one face
    kinds: set[str] = set()          # what filtered: "dates", "ages", "favourites", "videos", "albums", "places"
    notes: list[str] = []

    def ask(ids: list[int] | None, conds: list[str]) -> None:
        """One face: of any of these people (None: anyone), like this, at the ages the group names."""
        queries.append((ids, conds, tuple(ages)))

    def show(photos: set[int], conds: list[str]) -> None:
        """These photos, where someone's face is like this, and of the age the group names."""
        photo_sets.append(_with_faces(db, photos, conds))
        if ages:
            ask(None, conds)

    def add_note(shown: str) -> None:
        note = f"“{shown.strip()}” is taken as a person. For the place, search {place_term(shown.strip())}."
        if note not in notes:
            notes.append(note)

    def person_note(text: str) -> None:
        """Someone is called exactly this: say so when it is also a place the library has photos from."""
        if finder is not None and finder.exact(text) is not None:
            add_note(text)

    def name_note(text: str) -> None:
        """Someone's full name inside the text may be a place the library has photos from as well."""
        if finder is None:
            return
        for a, b in _name_spans(text, [n for n in by_name if " " in n]):
            if finder.exact(text[a:b]) is not None:
                add_note(text[a:b])

    def places_in(g: str, name: str, conds: list[str]) -> SearchResult | bool:
        """The places a group names (only places the library has photos from). False: none, go on as before; True:
        dealt with; a SearchResult: what is left of the group can't be found.
        Person or place is decided for each place name: one that a person has in their name is that person, and
        the note says so; the others are places. A group that is a person, an AI tag or a Look for search as a
        whole ("woman in nice dress", "smiling nice") stays that, except a group that is exactly one place name,
        which is the place before an AI tag."""
        full_names = [n for n in by_name if " " in n]
        spans = finder.find(g, _not_a_place_word, _name_spans(g, full_names))
        if not spans:
            return False
        persons = {id(sp): whole_words_n(sp.key) for sp in spans}
        place_spans = [sp for sp in spans if not persons[id(sp)]]

        def note_persons() -> None:
            # Only said once the group really is searched as that person (not when an AI tag or a Look for search
            # takes the whole group).
            for sp in spans:
                if persons[id(sp)]:
                    add_note(g[sp.start:sp.end])

        # Exactly one place name: no other word at all, not even "in" or "from" ("in Nice" may be a tag of its own).
        outside = [w for w in places.words(g) if not any(sp.start <= w[0] and w[1] <= sp.end for sp in spans)]
        exact = len(spans) == 1 and not outside
        allc = conds + [c for c in extra if c not in conds]
        if not place_spans:
            # A person with these words in their name comes before the place, and before an AI result for the group
            # (the written order: a person with the whole word, places, AI tags).
            ids = persons[id(spans[0])] if exact else whole_words_n(name)
            if ids:
                ask(ids, allc)
                note_persons()
                return True
            if _ai_photos(db, g) is None:
                note_persons()
            return False
        if not exact and (whole_words_n(name) or _ai_photos(db, g) is not None):
            return False
        left = _cut(g, place_spans)
        if not attributes.parse_group(left)[0]:  # nothing but the places (and expression words)
            for sp in place_spans:
                show(sp.photos, allc)
            kinds.add("places")
            return True
        for sp in place_spans:
            show(sp.photos, extra)
        kinds.add("places")
        # The rest holds the words a person won: that person comes before an AI result for it, and the note is only
        # given when the person is what is searched.
        found = one(left, nested=True, hook=note_persons if len(place_spans) < len(spans) else None)
        return found if found is not None else True

    def persons_in(g: str, conds: list[str]) -> bool:
        """The last try for a group nothing else could read: every place name in it belongs to a person, and the plain
        comparison missed that person ("Mom Sao Paulo" with "São Paulo Lee") or stumbled over the word before it
        ("Mom from Nice" with "Nice Smith"). Those persons, and whatever else the group names."""
        spans = finder.find(g, _not_a_place_word, _name_spans(g, [n for n in by_name if " " in n]))
        owners = [whole_words_n(sp.key) for sp in spans]
        if not spans or not all(owners):
            return False
        left = _cut(g, spans)
        if attributes.parse_group(left)[0] and one(left, nested=True) is not None:
            return False
        for ids in owners:
            ask(ids, conds)
        for sp in spans:
            add_note(g[sp.start:sp.end])
        return True

    def one(g: str, nested: bool = False, hook=None) -> SearchResult | None:
        """One group of the search. A SearchResult when it can't be found, else None. ``nested``: the rest of a
        group that had a place in it (dates were taken out before, and places are not looked for again)."""
        literal = _quoted(g)
        if literal is not None:  # "…": the AI's results for exactly this text, nothing else
            ai = _ai_photos(db, literal)
            if ai is None:
                return SearchResult(set(), f"No AI tag or Look for search matches “{literal}”.")
            show(ai, extra)
            return None
        whole = by_name.get(_norm(g))
        if whole:  # someone is called exactly this ("Happy", "Sad Sam"): it's them, not an expression
            ask(whole, extra)
            person_note(g)
            return None
        if not nested:
            if db.ai_search_id(g) is None:  # "kids age 3" can be a Look for search as well
                g, found = _take_ages(g, by_name)
                ages.extend(found)
                if ages:
                    kinds.add("ages")
            videos = False
            if _VIDEOS_RE.search(g) and (_norm(g) == "videos" or _ai_photos(db, g) is None):
                g, videos = _take_videos(g, by_name)  # (not from an AI search like "kids watching videos")
            if videos:
                photo_sets.append(_with_faces(db, db.video_ids(), extra))
                kinds.add("videos")
            keep = finder.multiword_spans(g) if finder is not None and _DATE_RE.search(g) else []
            g, dates = _take_dates(g, by_name, keep)  # years and months filter the photo, whoever else the group names
            for term in dates:
                photo_sets.append(_with_faces(db, term.photos(db, today), extra))
                kinds.add("dates")
            if not g and (dates or videos or ages):
                if ages:
                    ask(None, extra)
                return None
            # "Mom 2010-2014": what is left is Mom
            whole = by_name.get(_norm(g)) if dates or videos or ages else None
            if whole:
                ask(whole, extra)
                person_note(g)
                return None
            if _norm(g) in FAVOURITE_WORDS:  # before AI tags: a tag called "favourites" doesn't hide the real ones
                show(db.favorite_ids(), extra)
                kinds.add("favourites")
                return None
        # (An AI search or tag with the name in it comes first, as for any whole group.)
        full_names = [n for n in by_name if " " in n] if _ai_photos(db, g) is None else []
        for full in sorted(_maybe_in(g, full_names), key=len, reverse=True):
            for a, b in _name_spans(g, [full]):  # "Mad Max smiling": the "mad" is his name, not an expression
                rest, conds, _ = attributes.parse_group(g[:a] + " " + g[b:])
                if not rest:
                    ask(by_name[full], conds + [c for c in extra if c not in conds])
                    name_note(g)
                    return None
        name, conds, _ = attributes.parse_group(g)
        conds = conds + [c for c in extra if c not in conds]
        if not name and conds:  # only expressions, directions or poses: the face models answer those
            ask(None, conds)
            return None
        if finder is not None and not nested and name:
            done = places_in(g, name, conds)
            if done is not False:
                return None if done is True else done
        if hook is not None and name:  # what is left of a group whose person won a place name: the person first
            ids = whole_words_n(name) or whole_words(name)
            if ids:
                ask(ids, conds)
                hook()
                return None
        # The whole group as the AI saw it: a Look for search or a tag ("woman in red dress", "smiling woman").
        # Taken before parse_group's leftovers, which lose words like "in" and "with".
        ai = _ai_photos(db, g)
        if ai is not None:
            show(ai, extra)
            return None
        if not name:
            return None
        ids = whole_words(name)
        if ids:
            ask(ids, conds)
            name_note(g)
            return None
        ai = _ai_photos(db, name)
        if ai is not None:
            show(ai, conds)
            return None
        ids = matching(name)  # part of a name ("Mo" while typing "Mom") comes after the AI's words
        if ids:
            ask(ids, conds)
            if hook is not None:
                hook()
            return None
        # "mom dad smiling" without commas: try each word as its own person.
        words = name.split()
        per_word = [matching(w) for w in words]
        if len(words) > 1 and all(per_word):
            for ids in per_word:
                ask(ids, conds)
            if hook is not None:
                hook()
            return None
        if finder is not None and persons_in(g, conds):
            return None
        problem = f"No one named “{name}”. Name people on the People page to search for them."
        if db.ai_stats()["tagged"] or db.ai_stats()["searches"]:
            problem = (f"No one named “{name}”, and no AI tag or AI search matches it. Use Look for… to have the "
                       "AI check your photos for it.")
        return SearchResult(set(), problem)

    for g in groups or [""]:
        ages.clear()
        failed = one(g)
        if failed is not None:
            return failed

    for name in album_names:
        album = db.album_by_name(name)
        if album is None:
            return SearchResult(set(), f"No album is called “{name}”. Albums are on the Albums page.")
        photo_sets.append(_with_faces(db, db.album_photo_ids(album.id), extra))
        kinds.add("albums")

    for name in place_names:  # place:Paris is always the place, never a person or an AI tag
        found = finder.exact(name) if finder is not None else None
        if found is None:
            if places.status() != "ok":
                return SearchResult(set(), "The place list is missing, so places can't be searched. Reinstall RulZ "
                                           "Image Organizer to get it back.")
            return SearchResult(set(), f"You have no photos from “{name}”.",
                                "Places come from the GPS position stored in a photo. Photos without one have no place.")
        photo_sets.append(_with_faces(db, found, extra))
        kinds.add("places")

    result: set[int] | None = None
    born = db.birthdays() if "ages" in kinds else {}
    no_birthday: list[str] = []  # who the search asks the age of, and nobody can tell
    for ids, conds, wanted in queries:
        if wanted and not any(i in born for i in (born if ids is None else ids)):
            names = {p.name for p in people if ids and p.id in ids}
            who = (f"“{names.pop()}” has no birthday" if len(names) == 1 else
                   "None of these people has a birthday" if ids else "Nobody has a birthday")
            no_birthday.append(f"{who} in RulZ yet, so it can't tell how old they are. Add it on the person's page.")
        found = db.search_faces(ids, conds) if not wanted else set.intersection(*(
            db.photos_at_age(list(born) if ids is None else ids, *w, conds) for w in wanted))
        result = found if result is None else result & found
    for found in photo_sets:
        result = found if result is None else result & found
    hint = None
    if kinds and not result:
        hint = "No photos match all of these. Check the dates, or the album, you searched for."
        if "places" in kinds:
            hint = "No photos match all of these. Check the dates, the album and the place you searched for."
        if "ages" in kinds:
            hint = ("No photos match all of these. Ages come from the birthday and the date of each photo; photos "
                    "without a date of their own don't count.")
        if kinds == {"favourites"} and not db.one("SELECT 1 FROM photos WHERE favorite=1 LIMIT 1"):
            hint = "You haven't marked any favourites yet. Open a photo and press H, or click its heart."
        if "videos" in kinds and not db.video_ids():
            hint = "There are no videos in your library."
        if no_birthday:
            hint = " ".join(dict.fromkeys(no_birthday))
    return SearchResult(result, hint=hint, note=" ".join(notes) or None)


_LINKS = {"in", "at", "from"}  # words that join a place or a date to the rest ("Mom in Paris"): dropped with it
_SPLITTERS = re.compile(r"&|\+|\band\b", re.IGNORECASE)


def _not_a_place_word(text: str, key: str) -> bool:
    """True for words that are no place here: an expression ("Surprise" is a town in Arizona), or a word like "in"."""
    name, conds, _ = attributes.parse_group(text)
    return not name or bool(conds)


def _maybe_in(text: str, names: list[str]) -> list[str]:
    """The names whose words are all somewhere in the text: only those are worth a pattern. (Making one for every
    person, several times per search, took longer than the search once there were more than Python keeps, 512.) Text
    or a name that isn't plain ASCII always goes to the pattern: ignoring case can match other letters there."""
    if not text.isascii():
        return list(names)
    low = text.lower()
    return [n for n in names if not n.isascii() or all(w in low for w in n.lower().split())]


def _name_spans(text: str, full_names) -> list[tuple[int, int]]:
    """Where in the text a person's whole (several-word) name stands: its words are not a place."""
    out = []
    for name in sorted(_maybe_in(text, full_names), key=len, reverse=True):
        pat = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.IGNORECASE)
        out += [m.span() for m in pat.finditer(text)]
    return out


def _punct(text: str) -> bool:
    """Only punctuation. A symbol or an emoji isn't: it can be someone's name."""
    return all(unicodedata.category(c).startswith("P") for c in text)


def _without(text: str, cuts, protected=()) -> tuple[str, bool]:
    """The text without the ``cuts``, and whether a cut took an "in" or "from" that joined it to the rest. The
    punctuation around a cut goes with it (the bracket of "Frankfurt (Oder)", the dot of "Dec. 2019"): left behind,
    it would be looked up as a name. Nothing is taken from the ``protected`` spans."""
    def free(a: int, b: int) -> bool:
        return not any(a < pb and b > pa for pa, pb in protected)

    out, last, linked = [], 0, False
    for a, b in cuts:
        while a > 0 and _punct(text[a - 1]) and free(a - 1, a):
            a -= 1
        link = False
        while (m := re.search(r"(\S+)\s*$", text[:a])) and free(*m.span(1)):
            if not _punct(m[1]):
                if link or m[1].strip("([{").lower() not in _LINKS:
                    break
                link = linked = True
            a = m.start()
        while b < len(text) and _punct(text[b]) and free(b, b + 1):
            b += 1
        while (m := re.match(r"\s*(\S+)", text[b:])) and _punct(m[1]) and free(b + m.start(1), b + m.end(1)):
            b += m.end()
        out.append(text[last:a])
        last = max(last, b)
    out.append(text[last:])
    return " ".join(" ".join(out).split()), linked


def _cut(text: str, spans) -> str:
    """The text without the places, and without the "in" or "from" that joined each of them to the rest."""
    parts = _without(text, [(sp.start, sp.end) for sp in spans])[0].split()
    while parts and parts[0].lower() in _LINKS:
        parts.pop(0)
    while parts and parts[-1].lower() in _LINKS:
        parts.pop()
    return " ".join(parts)


def place_term(name: str) -> str:
    """The search words for a place: place:Paris, or place:"New York" when the name has more than one word."""
    name = name.strip()
    if '"' in name:
        return f"place:\u201c{name}\u201d"
    return f'place:"{name}"' if any(c in name for c in " ,;&+\u201c\u201d") else f"place:{name}"


def plain_place_name(name: str) -> bool:
    """True when typing this name of a place by itself finds the place. Not when the search would take it apart or
    read it as something else: a comma, "and", "&", "+" or a quote in it, a date word on its own ("May"), an
    expression word, a favourites word. (A name of several words with a month in it, "Mar del Plata", is fine: the
    search keeps the names of the places it has photos from together.)"""
    n = name.strip()
    if not n or _SPLITTERS.search(n) or any(c in n for c in ',;"\u201c\u201d') or _ALBUM_RE.search(n) \
            or _PLACE_RE.search(n):
        return False
    if _not_a_place_word(n, "") or _norm(n) in FAVOURITE_WORDS:
        return False
    return not (_DATE_RE.search(n) and " " not in n)


def place_suggestion(name: str, taken: set[str], phrases=()) -> str:
    """What the search box offers for a place the library has photos from: the name itself when typing it finds
    the place, else place:"Name". ``taken``: normalized words that mean a person, an album or the like.
    ``phrases``: normalized names of people, albums and Look for searches: a place name that stands in one of them as
    whole words ("New York" in "New York Smith") is a person there, as in the search itself."""
    name = name.strip()
    key = places.norm(name)
    if key in taken or not plain_place_name(name) or any(f" {key} " in f" {p} " for p in phrases):
        return place_term(name)
    return name


_QUOTES = "\"“”"


def _quoted(group: str) -> str | None:
    """The text inside quotes ("red sweater"), or None when the group isn't quoted."""
    g = group.strip()
    if len(g) >= 2 and g[0] in _QUOTES and g[-1] in _QUOTES:
        own = [m.span() for m in _LITERAL_RE.finditer(g)]
        if len(own) > 1 and own[0][0] == 0 and own[-1][1] == len(g):
            return None  # "red sweater" and "blue hat": two quoted texts, not one
        return g[1:-1].strip()
    return None


def quote(text: str) -> str:
    """Search text that means exactly this AI tag or Look for search (never a person or an expression)."""
    return f"“{text}”"


def _ai_photos(db: Database, text: str) -> set[int] | None:
    """Photos the AI matched to this text, or None when no AI result knows it. A saved Look for search counts its
    YES answers, plus photos it hasn't checked whose tags contain the words; a NO answer beats a tag."""
    tags = db.ai_tag_matches(text)
    search_id = db.ai_search_id(text)
    if search_id is None:
        return tags or None
    found, checked = db.ai_answered(search_id)
    return found | (tags - checked)


def _with_faces(db: Database, photos: set[int], conds: list[str]) -> set[int]:
    """AI matches narrowed to photos where someone meets the expression/direction/pose conditions."""
    return photos & db.search_faces(None, conds) if conds and photos else photos
