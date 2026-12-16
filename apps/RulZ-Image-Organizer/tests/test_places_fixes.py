"""Places, second round: what a review found (snapshot, big libraries, person or place, the data file, names)."""
import gzip
import random
import re
import sqlite3
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rulz import places, search
from rulz.db import Database
from test_places import (FAR, NICE, PARIS_FR, PARIS_TX, _face, _find, _library, _person, _tag)
from test_places_gui import _wait, window  # noqa: F401  (the fixture)
from test_places_gui import _library as gui_library

HOLON = (32.0122, 34.7783)
MAR_DEL_PLATA = (-38.0004, -57.5562)
TORRE_DEL_MAR = (36.742, -4.0929)
OCTOBER_CITY = (29.8167, 31.05)


@pytest.fixture(autouse=True)
def _fresh_places():
    places.reset()
    yield
    places.reset()


def _other(db):
    """Another connection to the same library file (a scan, a pool thread, another program)."""
    return Database(db.path)


# ---- 1 + 2: the snapshot is exact ------------------------------------------------------------------------------------
def test_three_photos_with_the_same_sums_are_not_mistaken_for_each_other(db):
    # The review's example: every sum of the old summary stayed the same after the change.
    a, b, c = _library(db, [(48.875, 2.375), (51.5, -0.125), (48.875, 2.375)])
    assert _find(db, "Paris").photo_ids == {a, c}
    db.x("UPDATE photos SET lat=50.1875, lon=1.125 WHERE id IN (?,?)", (a, c))
    db.x("UPDATE photos SET lat=48.875, lon=2.375 WHERE id=?", (b,))
    assert _find(db, "Paris").photo_ids == {b}
    assert _find(db, "Paris").photo_ids == {b}


def test_a_change_between_two_looks_and_its_undo_do_not_poison_the_snapshot(db, monkeypatch):
    (a,) = _library(db, [PARIS_FR])
    other = _other(db)
    real = places.position_rows
    calls = []

    def racing(d, ordered=False):
        if not calls:      # the scanner changes the photo after the connection looked, before it read the rows
            other.x("UPDATE photos SET lat=?, lon=? WHERE id=?", (*NICE, a))
        calls.append(1)
        return real(d, ordered)

    monkeypatch.setattr(places, "position_rows", racing)
    assert _find(db, "place:Nice").photo_ids == {a}      # the rows it read are what it shows
    other.x("UPDATE photos SET lat=?, lon=? WHERE id=?", (*PARIS_FR, a))   # and the undo
    assert _find(db, "place:Paris").photo_ids == {a}
    assert _find(db, "place:Nice").problem


def test_a_change_through_the_same_connection_and_through_another_one_shows(db):
    a, b = _library(db, [PARIS_FR, FAR])
    assert _find(db, "Paris").photo_ids == {a}
    db.x("UPDATE photos SET lat=?, lon=? WHERE id=?", (*NICE, a))
    assert _find(db, "Paris").problem and _find(db, "Nice").photo_ids == {a}
    other = _other(db)
    other.x("UPDATE photos SET lat=?, lon=? WHERE id=?", (*PARIS_TX, b))
    assert _find(db, "Texas").photo_ids == {b}
    other.x("UPDATE photos SET lat=NULL, lon=NULL WHERE id=?", (b,))
    assert _find(db, "Texas").problem


def test_an_open_transaction_that_is_rolled_back_leaves_no_trace(db):
    (a,) = _library(db, [PARIS_FR])
    assert _find(db, "Paris").photo_ids == {a}
    db.conn.execute("BEGIN")
    db.conn.execute("UPDATE photos SET lat=?, lon=? WHERE id=?", (*NICE, a))
    assert _find(db, "Nice").photo_ids == {a}            # the connection sees its own open change
    db.conn.execute("ROLLBACK")
    assert _find(db, "Paris").photo_ids == {a} and _find(db, "Nice").problem


def test_nothing_is_read_while_nothing_changed(db, monkeypatch):
    _library(db, [PARIS_FR, NICE])
    _find(db, "Paris")
    monkeypatch.setattr(places, "position_rows", lambda *a, **k: pytest.fail("the rows were read again"))
    assert _find(db, "Nice").photo_ids and _find(db, "Paris").photo_ids
    assert places.has_positions(db)


def test_the_background_work_is_what_the_window_connection_reuses(db, monkeypatch):
    _library(db, [PARIS_FR, NICE])
    worker = Database(db.path)
    lib = places.snapshot(worker)       # what the pool thread's warm-up made
    built = []
    real = places.LibraryPlaces
    monkeypatch.setattr(places, "LibraryPlaces", lambda *a, **k: built.append(1) or real(*a, **k))
    assert places.snapshot(db) is lib and not built     # another connection: rows compared, nothing made again


# ---- 3: the window does not work a big library out itself -----------------------------------------------------------
def test_a_search_that_needs_many_places_is_not_made_by_the_caller_when_it_asks_not_to(db):
    ids = _library(db, [(48.85 + i / 1000, 2.35 + i / 1000) for i in range(10)])
    with pytest.raises(places.NotReady) as e:
        search.search(db, "Paris", places_limit=5)
    assert e.value.unresolved == 10
    assert search.search(db, "2019, smiling", places_limit=5).photo_ids is not None   # needs no places: normal
    assert search.search(db, "Mom", places_limit=5).problem                            # not a place name either
    assert search.search(db, "Paris").photo_ids == set(ids)                            # no limit: the full answer
    assert search.search(db, "Paris", places_limit=5).photo_ids == set(ids)            # worked out now: no wait
    # below the limit it stays as it was
    places.reset()
    assert search.search(db, "Paris", places_limit=50).photo_ids == set(ids)


def test_the_photos_page_waits_for_the_background_work_and_searches_again(qapp, window, tmp_path, monkeypatch):
    monkeypatch.setattr(places, "WINDOW_LIMIT", 2)
    gui_library(window, tmp_path, [(48.85 + i / 1000, 2.35 + i / 1000) for i in range(6)] + [FAR])
    _wait(qapp, lambda: not window._place_busy)
    places.reset()                                       # as if the cache were not filled
    page = window.photos
    page.search.setText("Paris")
    page.refresh()
    assert page.grid.empty_title == "Working out where your photos were taken…" and not page.grid.flat
    _wait(qapp, lambda: len(page.grid.flat) == 6)        # the search was made again by itself
    page.search.setText("2019")
    page.refresh()                                       # typing something else works normally meanwhile
    assert page.grid.empty_title != "Working out where your photos were taken…"


def test_a_failed_background_work_is_said_and_the_next_refresh_tries_again(qapp, window, tmp_path, monkeypatch):
    monkeypatch.setattr(places, "WINDOW_LIMIT", 2)
    gui_library(window, tmp_path, [(48.85 + i / 1000, 2.35 + i / 1000) for i in range(6)])
    end = time.monotonic() + 4       # let the scan that the window starts finish: it starts places work of its own
    while time.monotonic() < end or window._place_busy:
        qapp.processEvents()
        time.sleep(0.01)
    places.reset()
    real = places.warm
    runs = []

    page = window.photos

    def broken(db, stop=None):
        if page._waiting_places:   # (a scan that ends meanwhile makes its own, unwatched, runs)
            runs.append(1)
            if len(runs) == 1:
                raise RuntimeError("library busy")
        return real(db, stop)

    monkeypatch.setattr(places, "warm", broken)
    page.search.setText("Paris")
    page.refresh()
    _wait(qapp, lambda: page.grid.empty_title == "Could not work out the places")
    page.refresh()                                       # the next refresh tries again
    _wait(qapp, lambda: len(page.grid.flat) == 6)
    assert len(runs) >= 2


# ---- 4, 5, 12: person or place --------------------------------------------------------------------------------------
def test_a_person_called_like_a_place_is_decided_for_each_name_in_a_group(db):
    a, b, c, d = _library(db, [NICE, NICE, PARIS_FR, PARIS_FR])
    paris = _person(db, "Paris Smith")
    _face(db, a, paris)
    _face(db, c, paris)
    r = _find(db, "Paris in Nice")
    assert r.photo_ids == {a} and r.note and "“Paris” is taken as a person" in r.note
    assert _find(db, "Paris, Nice").photo_ids == {a}
    assert _find(db, "Paris Nice").photo_ids == {a}
    assert _find(db, "Paris smiling in Nice").photo_ids == set()


def test_a_saved_ai_group_beats_splitting_it_even_when_only_expressions_are_left(db):
    tagged, happy_in_nice, nice_france, plain = _library(db, [FAR, NICE, FAR, FAR])
    mom = _person(db, "Mom")
    _face(db, happy_in_nice, mom, "happy")
    _tag(db, tagged, ["smiling nice"])
    _tag(db, nice_france, ["nice france"])
    assert _find(db, "smiling Nice").photo_ids == {tagged}
    assert _find(db, "nice france").photo_ids == {nice_france}
    assert _find(db, "Nice France").photo_ids == {nice_france}
    # the exception: a group that is exactly one place name is the place
    _tag(db, plain, ["nice"])
    assert _find(db, "Nice").photo_ids == {happy_in_nice}
    assert _find(db, "New York").problem is not None


def test_a_person_whose_full_name_is_a_place_gets_the_note(db):
    a, b = _library(db, [NICE, FAR])
    nice = _person(db, "Nice")
    _face(db, b, nice)
    r = _find(db, "Nice")
    assert r.photo_ids == {b} and r.note and "“Nice” is taken as a person" in r.note and "place:Nice" in r.note
    r = _find(db, "Nice 2019")
    assert r.photo_ids == {b} and r.note and "“Nice”" in r.note
    assert _find(db, "place:Nice").photo_ids == {a} and _find(db, "place:Nice").note is None


# ---- 6: a damaged file ----------------------------------------------------------------------------------------------
def _write(path, text):
    path.write_bytes(gzip.compress(text.encode("utf-8")))


def _small_file_lines():
    with gzip.open(places._data_path(), "rt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    head = [ln for ln in lines if ln[:1] in ("C", "S") or ln.startswith("#")]
    towns = [ln for ln in lines if ln.startswith("T\t")]
    return head, towns[:1500] + [ln for ln in towns if "\tParis\t" in ln]


@pytest.mark.parametrize("row", [
    "T\t1\t\t\tUS\t\t40\t-70\t50000",                 # the review's row: no name at all
    "T\t0\tAlpha\t\tUS\t\t40\t-70\t50000",            # id 0
    "T\t-5\tAlpha\t\tUS\t\t40\t-70\t50000",           # a negative id
    "T\t7\tAlpha\t\tUS\t\t40\t-70\t-4",               # a negative number of people
    "T\t7\tAlpha\t\tZZ\t\t40\t-70\t5000",             # a country the file doesn't have
    "T\t7\tAlpha\t\t\t\t40\t-70\t5000",               # no country
    "T\t7\t  \t\tUS\t\t40\t-70\t5000",                # a blank name
    "T\t7\tAlpha\t\tUS\t\tnan\t-70\t5000",
    "T\t7\tAlpha\t\tUS\t\t40\tinf\t5000",
    "T\t7\tAlpha\t\tUS\t\t95\t-70\t5000",
    "T\t7\tAlpha\t\tUS\t\t40\t-70\tmany",
])
def test_a_town_that_cannot_be_makes_the_file_damaged(tmp_path, monkeypatch, row):
    head, towns = _small_file_lines()
    f = tmp_path / "places.tsv.gz"
    _write(f, "\n".join([places.HEADER] + head + [row] + towns) + "\n")
    monkeypatch.setattr(places, "_data_path", lambda: f)
    places.reset()
    assert places.status() == "damaged"


def test_a_fuzzed_file_never_makes_a_search_or_a_page_raise(db, tmp_path, monkeypatch):
    _library(db, [PARIS_FR, NICE, PARIS_TX, FAR, (0, 0), (89.9, 179.9)])
    head, towns = _small_file_lines()
    base = [places.HEADER] + head + towns
    rng = random.Random(4)
    f = tmp_path / "places.tsv.gz"
    monkeypatch.setattr(places, "_data_path", lambda: f)
    cases = 0
    for n in range(80):
        lines = list(base)
        kind = n % 8
        for _ in range(1 + n % 3):
            i = rng.randrange(1, len(lines))
            cols = lines[i].split("\t")
            if kind == 0:                                   # a column swapped with another
                j, k = rng.sample(range(len(cols)), 2)
                cols[j], cols[k] = cols[k], cols[j]
            elif kind == 1:                                 # an empty field
                cols[rng.randrange(len(cols))] = ""
            elif kind == 2:                                 # a wrong number
                cols[rng.randrange(len(cols))] = rng.choice(["-1", "0", "1e400", "nan", "99999999999999999999", "x"])
            elif kind == 3:                                 # a column gone
                del cols[rng.randrange(len(cols))]
            elif kind == 4:                                 # a column more
                cols.insert(rng.randrange(len(cols)), "x")
            elif kind == 5:                                 # the line cut short
                cols = ["\t".join(cols)[:rng.randrange(1, 20)]]
            elif kind == 6:                                 # a line twice
                lines.insert(i, lines[i])
            else:                                           # a line gone
                del lines[i]
                continue
            lines[i] = "\t".join(cols)
        raw = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
        if n % 10 == 9:                                     # and the bytes cut anywhere
            raw = raw[:rng.randrange(1, len(raw))]
        f.write_bytes(raw)
        places.reset()
        for text in ("Paris", "place:Paris", "France", "Mom Paris", "Texas, 2019", 'place:"Nice"'):
            search.search(db, text)
            search.search(db, text, places_limit=1)
        places.overview(db)
        places.place_at(*PARIS_FR)
        places.place_photos(db, places.FAR)
        places.warm(db)
        for p in places.resolve_many([PARIS_FR, (0, 0)]):
            if p is not None:
                places.place_line(p)
        cases += 1
    assert cases == 80


def test_a_file_with_no_town_names_cannot_make_the_index_fail(tmp_path, monkeypatch):
    f = tmp_path / "places.tsv.gz"
    _write(f, "\n".join([places.HEADER, "C\tUS\tUnited States", "T\t5\tZ\t\tUS\t\t40\t-70\t50000"]) + "\n")
    monkeypatch.setattr(places, "_data_path", lambda: f)
    places.reset()
    assert places.prepare() and places._names(places._get()).get("z")


# ---- 7: the key typed and the key of the index are the same --------------------------------------------------------
def _all_names():
    d = places._get()
    return sorted(set(d.name) | set(d.ascii) | set(d.states.values()) | set(d.countries.values()))


class _Lib:
    def photos_for(self, entries):
        return {1}


def _stub_searcher():
    s = places.Searcher.__new__(places.Searcher)
    s.db, s.d, s.limit, s._lib = None, places._get(), None, _Lib()
    return s


def test_every_name_in_the_file_finds_its_own_entry_typed_or_with_place():
    d = places._get()
    idx = places._names(d)
    finder = _stub_searcher()
    bad = []
    for n in _all_names():
        key = places.norm(n)
        if key not in idx:
            bad.append(("index", n))
            continue
        term = search.place_term(n)
        asked, _ = search._take_places(term)
        if asked != [n.strip()] or " ".join(w[2] for w in places.words(asked[0])) != key:
            bad.append(("place:", n, asked))
            continue
        if finder.exact(asked[0]) is None:
            bad.append(("exact", n))
        if search.plain_place_name(n):
            spans = finder.find(n, search._not_a_place_word)
            if not any(sp.key == key for sp in spans):
                bad.append(("bare", n, [sp.key for sp in spans]))
    assert not bad, bad[:10]


def test_a_name_with_a_combining_mark_is_found_by_itself_and_with_place(db):
    holon = next(n for n in places._get().name if n.startswith("H") and n.endswith("olon") and len(n) == 6)
    (a,) = _library(db, [HOLON])
    assert _find(db, holon).photo_ids == {a} and _find(db, search.place_term(holon)).photo_ids == {a}
    assert _find(db, "holon").photo_ids == {a}


# ---- 8: names that look like dates, and so on ----------------------------------------------------------------------
def test_a_name_of_several_words_with_a_date_word_is_not_read_as_a_date(db):
    mdp, tdm, oct_, paris, june_paris = _library(db, [MAR_DEL_PLATA, TORRE_DEL_MAR, OCTOBER_CITY, PARIS_FR, PARIS_FR])
    from datetime import datetime
    db.x("UPDATE photos SET taken_at=? WHERE id=?", (datetime(2019, 6, 5).timestamp(), june_paris))
    db.x("UPDATE photos SET taken_at=? WHERE id!=?", (datetime(2018, 3, 5).timestamp(), june_paris))
    assert _find(db, "Mar del Plata").photo_ids == {mdp}
    assert _find(db, "Torre del Mar").photo_ids == {tdm}
    assert _find(db, "6th of October City").photo_ids == {oct_}
    assert _find(db, "Mar del Plata 2018").photo_ids == {mdp}      # the year is a year, the name stays the place
    assert _find(db, "Mar del Plata 2019").photo_ids == set()
    # real dates stay dates
    assert _find(db, "Paris June 2019").photo_ids == {june_paris}
    assert _find(db, "June 2019").photo_ids == {june_paris}
    assert _find(db, "2019").photo_ids == {june_paris}
    r = _find(db, "May")
    assert r.photo_ids == set()


def test_every_suggestion_the_search_box_offers_finds_its_place(db):
    d = places._get()
    pat = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july"
                     r"|august|september|october|november|december)\b|\b(18|19|20)\d\d\b|on this day|\band\b|&|\+|,|\"",
                     re.IGNORECASE)
    spots = [(float(d.lat[i]), float(d.lon[i])) for i, n in enumerate(d.name) if pat.search(n)]
    assert len(spots) >= 25
    ids = _library(db, spots)
    lib = places.snapshot(db)
    names = [n for n in lib.names() if pat.search(n)]
    assert len(names) >= 25
    idx = places._names(d)
    people = {"mom"}
    bad = []
    for n in names:
        term = search.place_suggestion(n, people)
        want = lib.photos_for(idx[places.norm(n)])
        got = search.search(db, term).photo_ids
        if not want or not want <= (got or set()):
            bad.append((n, term, len(want), None if got is None else len(got)))
    assert not bad, bad[:8]
    # the ways of writing it
    assert search.place_suggestion("Mar del Plata", people) == "Mar del Plata"
    assert search.place_suggestion("Mianzhu, Deyang, Sichuan", people) == 'place:"Mianzhu, Deyang, Sichuan"'
    assert search.place_suggestion("March", people) == "place:March"
    assert search.place_suggestion("Paris", people) == "Paris"
    assert search.place_suggestion("Paris", {"paris"}) == "place:Paris"
    assert search.place_suggestion("Happy Valley", people) == 'place:"Happy Valley"'
    assert ids


def test_the_search_box_offers_names_with_a_comma(qapp, window, tmp_path):
    gui_library(window, tmp_path, [(31.3379, 104.2206), MAR_DEL_PLATA])
    window._warm_places()
    _wait(qapp, lambda: window.place_names)
    names = window.photos.names.stringList()
    assert 'place:"Mianzhu, Deyang, Sichuan"' in names and "Mar del Plata" in names


# ---- 9, 10, 13: the Places page -------------------------------------------------------------------------------------
def test_reading_a_place_stops_when_asked(db):
    _library(db, [(48.85 + i / 1000, 2.35 + i / 1000) for i in range(20)])
    with pytest.raises(places.Stopped):
        places.place_photos(db, places.place_at(*PARIS_FR), lambda: True)
    assert places.place_photos(db, places.place_at(*PARIS_FR), lambda: False) is not None


def test_a_read_of_a_place_ends_when_another_opens_or_we_go_back_or_the_window_closes(qapp, window, tmp_path,
                                                                                       monkeypatch):
    gui_library(window, tmp_path, [PARIS_FR, NICE])
    seen = []
    gate = threading.Event()

    def slow(db, place, stop=None):
        seen.append(stop)
        gate.wait(5)
        return []

    monkeypatch.setattr(places, "place_photos", slow)
    window.places.open_place(places.place_at(*PARIS_FR))
    _wait(qapp, lambda: len(seen) == 1)
    window.places.open_place(places.place_at(*NICE))
    _wait(qapp, lambda: len(seen) == 2)
    assert seen[0]() and not seen[1]()                   # the older read is told to stop
    window.places.back()
    assert seen[1]()
    window.places.open_place(places.place_at(*NICE))
    _wait(qapp, lambda: len(seen) == 3)
    assert not seen[2]()
    window.places.stop()
    assert seen[2]()
    gate.set()


def test_a_photo_that_has_gone_cannot_be_opened_or_used_from_the_menu(qapp, window, tmp_path, monkeypatch):
    from test_places_gui import _menu_into
    from rulz.ui import places_page

    ids = gui_library(window, tmp_path, [PARIS_FR, PARIS_FR])
    window.open_place(places.place_at(*PARIS_FR))
    d = window.places.detail
    _wait(qapp, lambda: len(d.grid.flat) == 2)
    gone, kept = d.grid.flat[0], d.grid.flat[1]
    opened, albums = [], []
    monkeypatch.setattr(window, "open_viewer", lambda *a, **k: opened.append(a))
    monkeypatch.setattr(window, "add_to_album", lambda ids_: albums.append(ids_) or True)
    window.db.x("DELETE FROM photos WHERE id=?", (gone.key,))
    window.data_changed()
    _wait(qapp, lambda: [t.key for t in d.grid.flat] == [kept.key])
    d._open(gone)
    assert not opened
    d._add_to_album([gone])
    assert not albums
    menu = _menu_into(monkeypatch, places_page)
    d._menu(gone, None)
    assert not menu.shown
    d._open(kept)
    assert opened and ids


def test_the_empty_state_says_how_many_photos_have_no_location(qapp, window, tmp_path):
    gui_library(window, tmp_path, [None, None, None])
    window.navigate(window.PLACES)
    grid = window.places.overview.grid
    _wait(qapp, lambda: grid.empty_title == "No photo has a location" and "3 photos without a location" in grid.empty_text)
    assert "location is on for the camera" in grid.empty_text


# ---- 11: the data file -----------------------------------------------------------------------------------------------
def test_the_builder_leaves_out_small_towns_except_capitals(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_places", Path(__file__).resolve().parent.parent / "tools" / "build_places.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    def row(gid, name, code, people):
        cols = [str(gid), name, name, "", "10.0", "20.0", "P", code, "AA", "", "01", "", "", "", str(people), "", "", "", ""]
        return "\t".join(cols)

    src = tmp_path / "src"
    src.mkdir()
    with zipfile.ZipFile(src / "cities15000.zip", "w") as z:
        z.writestr("cities15000.txt", "\n".join([
            row(1, "Big", "PPL", 20000), row(2, "Edge", "PPL", 15000), row(3, "Small", "PPL", 14999),
            row(4, "Capital", "PPLC", 3000), row(5, "Empty", "PPL", 0), row(6, "Gone", "PPLH", 90000)]))
    (src / "admin1CodesASCII.txt").write_text("AA.01\tNorth\tNorth\t1\n", encoding="utf-8")
    (src / "countryInfo.txt").write_text("AA\tAAA\t1\t1\tAland\n", encoding="utf-8")
    out = tmp_path / "places.tsv.gz"
    assert build.build(src, out) == 3
    towns = [ln.split("\t")[2] for ln in gzip.decompress(out.read_bytes()).decode().splitlines() if ln[0] == "T"]
    assert sorted(towns) == ["Big", "Capital", "Edge"]


def test_the_shipped_file_has_no_small_town_but_capitals():
    d = places._get()
    small = [d.name[i] for i in range(len(d.gid)) if d.pop[i] < 15000]
    assert len(small) < 60  # the capitals of small countries
    assert "Thomas Magena home" not in d.name
    assert places.CREDIT.endswith("reduced to capitals and towns with 15,000 people or more")
    src = Path(__file__).resolve().parent.parent
    for doc in ("README.md", "models/README.md"):
        assert "reduced to capitals and towns with 15,000 people or more" in (src / doc).read_text(encoding="utf-8")


def test_a_person_note_is_not_given_when_an_ai_tag_takes_the_whole_group(db):
    tagged, florence_photo, person_photo = _library(db, [FAR, (43.7792, 11.2463), PARIS_FR])
    _tag(db, tagged, ["woman in florence dress"])
    flo = _person(db, "Florence Smith")
    _face(db, person_photo, flo)
    r = _find(db, "woman in florence dress")
    assert r.photo_ids == {tagged} and r.note is None
    r = _find(db, "Florence")
    assert r.photo_ids == {person_photo} and r.note and "“Florence” is taken as a person" in r.note


# ---- fix batch 2 ----------------------------------------------------------------------------------------------------
NEW_YORK = (40.758, -73.9855)
SAO_PAULO = (-23.5475, -46.6361)


def test_b2_1_the_person_comes_before_an_ai_tag_in_the_rest_of_a_group(db):
    a, b, c, d = _library(db, [NICE, PARIS_FR, PARIS_FR, FAR])
    paris = _person(db, "Paris Smith")
    _face(db, a, paris)
    _face(db, c, paris)
    _tag(db, d, ["paris"])
    r = _find(db, "Paris in Nice")
    assert r.photo_ids == {a} and r.note and "“Paris” is taken as a person" in r.note
    assert _find(db, "Paris, Nice").photo_ids == {a}


def test_b2_2_a_failure_while_the_waiting_search_is_redone_never_leaves_the_waiting_text(qapp, window, tmp_path,
                                                                                        monkeypatch):
    page = window.photos
    page.grid.set_empty("Working out where your photos were taken…", "")
    page._waiting_places = True

    def broken(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(page, "update_names", broken)   # refresh() starts with it
    window._places_warm(["Paris"])                       # what the background work calls when it is done
    assert page.grid.empty_title == "Could not work out the places" and not page._waiting_places
    # the next refresh tries again
    monkeypatch.undo()
    gui_library(window, tmp_path, [PARIS_FR])
    page.search.setText("Paris")
    page.refresh()
    _wait(qapp, lambda: len(page.grid.flat) == 1)
    # and a failing update_names when nothing waits does not raise either
    monkeypatch.setattr(page, "update_names", broken)
    window._places_warm(["Paris"])


def test_b2_3_in_nice_is_a_tag_when_there_is_one_and_the_place_when_there_is_not(db):
    a, tagged, other = _library(db, [NICE, FAR, FAR])
    assert _find(db, "in Nice").photo_ids == {a} and _find(db, "from Nice").photo_ids == {a}
    _tag(db, tagged, ["in nice"])
    assert _find(db, "in Nice").photo_ids == {tagged}
    assert _find(db, "from Nice").photo_ids == {a}
    _tag(db, other, ["from nice"])
    assert _find(db, "from Nice").photo_ids == {other}
    assert _find(db, "Nice").photo_ids == {a}           # exactly the place name stays the place


def test_b2_4_a_person_and_a_place_are_compared_in_one_form(db):
    place_photo, person_photo = _library(db, [SAO_PAULO, FAR])
    sp = _person(db, "São Paulo Smith")
    _face(db, person_photo, sp)
    for text in ("São Paulo", "sao paulo", "SAO PAULO"):
        r = _find(db, text)
        assert r.photo_ids == {person_photo} and r.note and "taken as a person" in r.note, text
    assert _find(db, "place:sao paulo").photo_ids == {place_photo}
    assert _find(db, "Smith").photo_ids == {person_photo}      # with no place involved: as it was
    assert _find(db, "Smith").note is None


def test_b2_5_a_suggestion_that_the_search_would_read_as_a_person_is_offered_with_place():
    assert search.place_suggestion("New York", set(), [places.norm("New York Smith")]) == 'place:"New York"'
    assert search.place_suggestion("New York", set(), [places.norm("Trip to New York"), "x"]) == 'place:"New York"'
    assert search.place_suggestion("New York", set(), [places.norm("Newark York")]) == "New York"
    assert search.place_suggestion("Paris", set(), [places.norm("Paris Smith")]) == 'place:Paris'


def test_b2_5_the_search_box_and_the_search_agree_about_new_york(qapp, window, tmp_path):
    ids = gui_library(window, tmp_path, [NEW_YORK, FAR])
    pid = window.db.x("INSERT INTO people(name, created_at) VALUES('New York Smith',0)").lastrowid
    window.db.x("INSERT INTO faces(photo_id, person_id, expression, expr_conf, attrs_done, body_done, score) "
                "VALUES(?,?,'neutral',0.9,1,1,0.9)", (ids[0], pid))
    window.db.create_album("Trip to New York")
    window._warm_places()
    _wait(qapp, lambda: "New York City" in window.place_names or "New York" in window.place_names)
    assert 'place:"New York"' in window.photos.names.stringList()
    assert 'place:"New York"' in window.photos.names.stringList() and "New York" not in window.photos.names.stringList()


def test_b2_6_the_grid_is_emptied_when_a_place_has_no_photo_left(qapp, window, tmp_path):
    ids = gui_library(window, tmp_path, [PARIS_FR, FAR])
    window.open_place(places.place_at(*PARIS_FR))
    d = window.places.detail
    _wait(qapp, lambda: len(d.grid.flat) == 1)
    d.grid.selected = {d.grid.flat[0].key}
    tile = d.grid.flat[0]
    window.db.x("DELETE FROM photos WHERE id=?", (ids[1] if ids[0] != tile.key else ids[0],))
    window.db.x("UPDATE photos SET lat=NULL, lon=NULL WHERE id=?", (tile.key,))
    window.data_changed()
    _wait(qapp, lambda: window.places.currentWidget() is window.places.overview)
    assert d.grid.flat == [] and not d.grid.selected
    assert d._live([tile]) == []


def test_b2_8_a_read_of_a_place_checks_stop_also_when_everything_is_cached(db):
    _library(db, [PARIS_FR, PARIS_FR, NICE])
    place = places.place_at(*PARIS_FR)
    places.warm(db)                                      # every position is in the cache now
    assert len(places.place_photos(db, place, lambda: False)) == 2
    with pytest.raises(places.Stopped):
        places.place_photos(db, place, lambda: True)
    calls = []
    with pytest.raises(places.Stopped):                  # and after the read
        places.place_photos(db, place, lambda: calls.append(1) or len(calls) >= 3)


def test_b2_9_a_full_name_that_is_a_place_gets_the_note_with_an_expression_too(db):
    a, b = _library(db, [NEW_YORK, FAR])
    ny = _person(db, "New York")
    _face(db, b, ny, "happy")
    r = _find(db, "New York smiling")
    assert r.photo_ids == {b} and r.note and "“New York” is taken as a person" in r.note
    assert _find(db, "New York").note


def test_b2_10_the_empty_state_gives_both_numbers(qapp, window, tmp_path):
    gui_library(window, tmp_path, [None, None])
    window.db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done,meta_done) "
                "VALUES(99,1,?,1,1,'f99',32,24,1.6e9,1,0)", (str(tmp_path / "pics" / "unread.jpg"),))
    window.data_changed()
    window.navigate(window.PLACES)
    grid = window.places.overview.grid
    _wait(qapp, lambda: grid.empty_title == "Still reading your photos")
    assert "2 photos without a location" in grid.empty_text and "where 1 photo were taken" in grid.empty_text


def test_b3_1_a_person_typed_without_the_accents_is_found_next_to_another_name(db):
    a, b, c = _library(db, [SAO_PAULO, SAO_PAULO, FAR])
    mom, lee = _person(db, "Mom"), _person(db, "São Paulo Lee")
    _face(db, a, mom)
    _face(db, b, lee)
    _face(db, c, mom)
    _face(db, c, lee)
    for text in ("Mom São Paulo", "Mom Sao Paulo", "Sao Paulo Mom", "Mom in Sao Paulo", "Mom from Sao Paulo"):
        r = _find(db, text)
        assert r.photo_ids == {c} and r.problem is None, text
        assert r.note and "is taken as a person" in r.note, text
    r = _find(db, "Nobody Sao Paulo")  # a word nobody knows is still said
    assert r.photo_ids == set() and r.problem and not r.note


def test_b3_2_from_joins_a_person_as_in_and_at_do(db):
    a, b = _library(db, [NICE, FAR])
    mom, nice = _person(db, "Mom"), _person(db, "Nice Smith")
    _face(db, a, mom)
    _face(db, b, mom)
    _face(db, b, nice)
    for word in ("in", "at", "from"):
        r = _find(db, f"Mom {word} Nice")
        assert r.photo_ids == {b} and r.note, word
    assert _find(db, "from Nice").photo_ids == {b}


def test_b3_3_the_places_page_says_when_the_library_cannot_be_read(qapp, window, tmp_path, monkeypatch):
    gui_library(window, tmp_path, [PARIS_FR])
    real_overview, real_photos = places.overview, places.place_photos

    def broken(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    page = window.places
    monkeypatch.setattr(places, "overview", broken)
    window.navigate(window.PLACES)
    _wait(qapp, lambda: page.overview.grid.empty_title == "Could not read your library")
    monkeypatch.setattr(places, "overview", real_overview)
    page.overview.refresh()
    _wait(qapp, lambda: len(page.overview.grid.flat) == 1)
    monkeypatch.setattr(places, "place_photos", broken)
    page.open_place(page.overview.grid.flat[0].key)
    _wait(qapp, lambda: page.detail.grid.empty_title == "Could not read your library")
    monkeypatch.setattr(places, "place_photos", real_photos)
    page.detail.refresh()
    _wait(qapp, lambda: len(page.detail.grid.flat) == 1)
