"""Photo search by people, facial expression, head direction, AI tags and look-for searches, dates and places.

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
    "favourites"                          -> the photos marked as favourites (a group of its own)
    "album:Wedding", 'album:"Mom\'s 90th"' -> the photos in that album

Places, from the GPS position in the photos (rulz/places.py), only those the library has photos from:
    "Paris", "France", "Texas"            -> a town, a state or a country, as a whole name, ignoring case and accents
    "Paris, Texas", "Mom smiling Paris"   -> comma-separated groups are ANDed; a place inside a group is split off
    "usa", "america", "uk", "holland"     -> United States, United Kingdom, the Netherlands ("us" is not one)
    "place:Paris", 'place:"New York"'     -> always the place, never a person or an AI tag

When one text could mean several things, the first of these wins: text in quotes; someone's full name; a date
word; favourites and albums; a named person who has this whole word in their name; a place; an AI tag or Look
for search; part of a name. Expression words keep meaning expressions. A place that loses to a person is said so in
``SearchResult.note``. Where no place is involved the order is the one it always was (an AI tag for the whole group,
then a person with the whole word, then the AI again for the name).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from . import attributes, places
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


def split_groups(text: str) -> list[str]:
    return [g.strip() for g in re.split(r",|&|\+|;|\band\b", text, flags=re.IGNORECASE) if g.strip()]


def _groups(text: str, whole) -> list[str]:
    """split_groups(), except that a comma-separated part that is someone's whole name or a saved AI search
    ("salt and pepper") stays in one piece."""
    out: list[str] = []
    for part in re.split(r"[,;]", text):
        part = part.strip()
        if part:
            out += [part] if whole(part) else split_groups(part)
    return out


FAVOURITE_WORDS = {"favourites", "favourite", "favorites", "favorite"}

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
_QUOTED_RE = re.compile(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d")
_ALBUM_RE = re.compile(r"\balbum:\s*(?:\"([^\"]*)\"|\u201c([^\u201d]*)\u201d|([^,;]+))", re.IGNORECASE)
_PLACE_RE = re.compile(r"\bplace:\s*(?:\"([^\"]*)\"|\u201c([^\u201d]*)\u201d|([^,;]+))", re.IGNORECASE)


@dataclass
class DateTerm:
    years: tuple[int, int] | None = None   # first and last year, inclusive
    month: int | None = None
    this_day: bool = False

    def photos(self, db: Database, today: date) -> set[int]:
        if self.this_day:
            return db.photos_taken(month=today.month, days=on_this_day_days(today), before_year=today.year)
        return db.photos_taken(years=self.years, month=self.month)


def _take_dates(group: str, names) -> tuple[str, list[DateTerm]]:
    """The date terms in a group, and the group without them. A date word that is someone's whole name
    ("June") stays a name; in "June 2019" only the year is taken then."""
    terms: list[DateTerm] = []
    cuts: list[tuple[int, int]] = []
    # Full names win: a date word inside a person's whole (several-word) name, "Mary June", belongs to the name.
    protected: list[tuple[int, int]] = []
    for name in sorted((n for n in names if " " in n), key=len, reverse=True):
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
            term = DateTerm(years=(year, year), month=_MONTHS[m.group("m1").lower()])
        elif m.group("year"):
            term = DateTerm(years=(int(m.group(0)),) * 2)
        else:
            term = DateTerm(month=_MONTHS[m.group(0).lower()])
        if _norm(m.group(0)) in names or in_name(*m.span()):
            continue
        terms.append(term)
        cuts.append(m.span())
    if not cuts:
        return group, []
    out, last = [], 0
    for a, b in cuts:
        out.append(group[last:a])
        last = b
    out.append(group[last:])
    return " ".join(" ".join(out).split()), terms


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


def search(db: Database, text: str, extra_conditions: list[str] | None = None,
           today: date | None = None) -> SearchResult:
    extra = list(extra_conditions or [])
    if not text.strip() and not extra:
        return SearchResult(None)
    today = today or current_date()
    people = [p for p in db.people(include_hidden=True) if p.name]
    by_name: dict[str, list[int]] = {}
    for p in people:
        by_name.setdefault(_norm(p.name), []).append(p.id)
    album_names, text = _take_albums(text)
    place_names, text = _take_places(text)
    finder = places.for_search(db)  # None: no photo has a position, or the place list is missing
    groups = _groups(text, lambda g: _quoted(g) is not None or _norm(g) in by_name
                     or db.ai_search_id(g) is not None or bool(db.ai_tag_matches(g))
                     or (finder is not None and _SPLITTERS.search(g) is not None and finder.exact(g) is not None))

    def whole_words(name: str) -> list[int]:
        """People with these whole words in their name ("dad" finds "Dad Smith"; "car" doesn't find "Carl")."""
        pat = re.compile(rf"\b{re.escape(name)}\b")
        return by_name.get(name) or [p.id for p in people if pat.search(_norm(p.name))]

    def matching(name: str) -> list[int]:
        exact = by_name.get(name)
        return exact or [p.id for p in people if name in _norm(p.name)]

    queries: list[tuple[list[int] | None, list[str]]] = []
    photo_sets: list[set[int]] = []  # AI matches: whole photos, not one face
    kinds: set[str] = set()          # what filtered whole photos: "dates", "favourites", "albums", "places"
    notes: list[str] = []

    def places_in(g: str, name: str, conds: list[str]) -> SearchResult | bool:
        """The places a group names (only places the library has photos from). False: none, go on as before; True:
        dealt with; a SearchResult: what is left of the group can't be found."""
        full_names = [n for n in by_name if " " in n]
        spans = finder.find(g, _not_a_place_word, _name_spans(g, full_names))
        if not spans:
            return False
        left = _cut(g, spans)
        if not attributes.parse_group(left)[0]:
            # Nothing but the places (and expression words): a person with these words in their name comes first,
            # then the place, which comes before an AI tag.
            ids = whole_words(name)
            if ids:
                queries.append((ids, conds + [c for c in extra if c not in conds]))
                shown = g[spans[0].start:spans[0].end]
                notes.append(f"“{shown}” is taken as a person. For the place, search {place_term(shown)}.")
                return True
            for sp in spans:
                photo_sets.append(_with_faces(db, sp.photos, conds + [c for c in extra if c not in conds]))
            kinds.add("places")
            return True
        # A place inside a longer group: not when the whole group is a person, or an AI tag or a Look for search
        # ("woman in nice dress"), and not a name that a person has.
        if whole_words(name) or _ai_photos(db, g) is not None:
            return False
        spans = [sp for sp in spans if not whole_words(sp.key)]
        if not spans:
            return False
        for sp in spans:
            photo_sets.append(_with_faces(db, sp.photos, extra))
        kinds.add("places")
        found = one(_cut(g, spans), nested=True)
        return found if found is not None else True

    def one(g: str, nested: bool = False) -> SearchResult | None:
        """One group of the search. A SearchResult when it can't be found, else None. ``nested``: the rest of a
        group that had a place in it (dates were taken out before, and places are not looked for again)."""
        literal = _quoted(g)
        if literal is not None:  # "…": the AI's results for exactly this text, nothing else
            ai = _ai_photos(db, literal)
            if ai is None:
                return SearchResult(set(), f"No AI tag or Look for search matches “{literal}”.")
            photo_sets.append(_with_faces(db, ai, extra))
            return None
        whole = by_name.get(_norm(g))
        if whole:  # someone is called exactly this ("Happy", "Sad Sam"): it's them, not an expression
            queries.append((whole, extra))
            return None
        if not nested:
            g, dates = _take_dates(g, by_name)  # years and months filter the photo, whoever else the group names
            for term in dates:
                photo_sets.append(_with_faces(db, term.photos(db, today), extra))
                kinds.add("dates")
            if dates and not g:
                return None
            whole = by_name.get(_norm(g)) if dates else None  # "Mom 2010-2014": what is left is Mom
            if whole:
                queries.append((whole, extra))
                return None
            if _norm(g) in FAVOURITE_WORDS:  # before AI tags: a tag called "favourites" doesn't hide the real ones
                photo_sets.append(_with_faces(db, db.favorite_ids(), extra))
                kinds.add("favourites")
                return None
        name, conds, _ = attributes.parse_group(g)
        conds = conds + [c for c in extra if c not in conds]
        if not name and conds:  # only expressions, directions or poses: the face models answer those
            queries.append((None, conds))
            return None
        if finder is not None and not nested and name:
            done = places_in(g, name, conds)
            if done is not False:
                return None if done is True else done
        # The whole group as the AI saw it: a Look for search or a tag ("woman in red dress", "smiling woman").
        # Taken before parse_group's leftovers, which lose words like "in" and "with".
        ai = _ai_photos(db, g)
        if ai is not None:
            photo_sets.append(_with_faces(db, ai, extra))
            return None
        if not name:
            return None
        ids = whole_words(name)
        if ids:
            queries.append((ids, conds))
            return None
        ai = _ai_photos(db, name)
        if ai is not None:
            photo_sets.append(_with_faces(db, ai, conds))
            return None
        ids = matching(name)  # part of a name ("Mo" while typing "Mom") comes after the AI's words
        if ids:
            queries.append((ids, conds))
            return None
        # "mom dad smiling" without commas: try each word as its own person.
        words = name.split()
        per_word = [matching(w) for w in words]
        if len(words) > 1 and all(per_word):
            queries.extend((ids, conds) for ids in per_word)
            return None
        problem = f"No one named “{name}”. Name people on the People page to search for them."
        if db.ai_stats()["tagged"] or db.ai_stats()["searches"]:
            problem = (f"No one named “{name}”, and no AI tag or AI search matches it. Use Look for… to have the "
                       "AI check your photos for it.")
        return SearchResult(set(), problem)

    for g in groups or [""]:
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
    for ids, conds in queries:
        found = db.search_faces(ids, conds)
        result = found if result is None else result & found
    for found in photo_sets:
        result = found if result is None else result & found
    hint = None
    if kinds and not result:
        hint = "No photos match all of these. Check the dates, or the album, you searched for."
        if "places" in kinds:
            hint = "No photos match all of these. Check the dates, the album and the place you searched for."
        if kinds == {"favourites"} and not db.one("SELECT 1 FROM photos WHERE favorite=1 LIMIT 1"):
            hint = "You haven't marked any favourites yet. Open a photo and press H, or click its heart."
    return SearchResult(result, hint=hint, note=" ".join(notes) or None)


_LINKS = {"in", "at", "from"}  # words that join a place to the rest ("Mom in Paris"): dropped with it
_SPLITTERS = re.compile(r"&|\+|\band\b", re.IGNORECASE)


def _not_a_place_word(text: str, key: str) -> bool:
    """True for words that are no place here: an expression ("Surprise" is a town in Arizona), or a word like "in"."""
    name, conds, _ = attributes.parse_group(text)
    return not name or bool(conds)


def _name_spans(text: str, full_names) -> list[tuple[int, int]]:
    """Where in the text a person's whole (several-word) name stands: its words are not a place."""
    out = []
    for name in sorted(full_names, key=len, reverse=True):
        pat = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.IGNORECASE)
        out += [m.span() for m in pat.finditer(text)]
    return out


def _cut(text: str, spans) -> str:
    """The text without the places, and without the "in" or "from" that joined each of them to the rest."""
    parts, last = [], 0
    for sp in spans:
        piece = text[last:sp.start].split()
        if piece and piece[-1].lower() in _LINKS:
            piece.pop()
        parts += piece
        last = sp.end
    parts += text[last:].split()
    while parts and parts[0].lower() in _LINKS:
        parts.pop(0)
    while parts and parts[-1].lower() in _LINKS:
        parts.pop()
    return " ".join(parts)


def place_term(name: str) -> str:
    """The search words for a place: place:Paris, or place:"New York" when the name has more than one word."""
    return f'place:"{name}"' if any(c in name for c in " ,;&+\"") else f"place:{name}"


_QUOTES = "\"“”"


def _quoted(group: str) -> str | None:
    """The text inside quotes ("red sweater"), or None when the group isn't quoted."""
    g = group.strip()
    if len(g) >= 2 and g[0] in _QUOTES and g[-1] in _QUOTES:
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
