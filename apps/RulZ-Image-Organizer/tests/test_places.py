"""Places: working a position out to a town (against a plain brute force), the data file, and searching by place."""
import gzip
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from rulz import places, search

GEONAMES = Path(os.environ.get("RULZ_GEONAMES_DIR", "")
                or "C:/Users/speed/AppData/Local/Temp/claude/s/993080475556/scratchpad/geonames-dl")

LANDMARKS = [
    ("Eiffel Tower", 48.8584, 2.2945, "Paris", "FR"),
    ("Times Square", 40.758, -73.9855, "New York City", "US"),
    ("Westminster", 51.5007, -0.1246, "London", "GB"),
    ("Brandenburg Gate", 52.5163, 13.3777, "Berlin", "DE"),
    ("Shibuya", 35.6595, 139.7005, "Tokyo", "JP"),
    ("Santa Monica", 34.0195, -118.4912, "Santa Monica", "US"),
    ("Niagara Falls", 43.0799, -79.0747, "Niagara Falls", "CA"),
    ("Versailles", 48.8049, 2.1204, "Versailles", "FR"),
]
PARIS_FR, PARIS_TX = (48.8584, 2.2945), (33.6609, -95.5555)
NICE, ORANGE, FLORENCE = (43.7031, 7.2661), (44.1381, 4.8102), (43.7792, 11.2463)
NIAGARA_CA, NIAGARA_US = (43.0799, -79.0747), (43.0945, -79.0567)
LAS_VEGAS_STRIP, HEATHROW = (36.1147, -115.1728), (51.47, -0.4543)
SARAJEVO, SAO_PAULO, SAINT_DENIS = (43.8563, 18.4131), (-23.5475, -46.6361), (48.9356, 2.3539)
GRAND_CANYON, FAR = (36.1069, -112.1129), (30, -40)


@pytest.fixture(autouse=True)
def _fresh_places():
    """Every test starts with the real file and an empty cache."""
    places.reset()
    yield
    places.reset()


def _data():
    return places._get()


def _brute(lat, lon):
    """The rule written the plain way, over every town: (kind, town index, country)."""
    d = _data()
    best, best_i, best_dist = None, -1, 0.0
    phi, lam = math.radians(lat), math.radians(lon)
    la, lo = np.radians(d.lat), np.radians(d.lon)
    a = np.sin((la - phi) / 2) ** 2 + np.cos(la) * math.cos(phi) * np.sin((lo - lam) / 2) ** 2
    dist = 2 * 6371.0088 * np.arcsin(np.sqrt(a))
    score = dist - 0.005 * np.sqrt(d.pop.astype(float))
    best_i = int(np.argmin(score))
    best_dist = float(dist[best_i])
    if best_dist <= 50:
        return "town", best_i
    return ("away", best_i) if best_dist <= 250 else ("far", best_i)


def _same(place, brute):
    kind, i = brute
    d = _data()
    if kind == "town":
        return place.kind == "town" and place.town == d.gid[i]
    if kind == "away":
        return place.kind == "away" and place.country == d.cc[i]
    return place.kind == "far"


# ---- the rule -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,lat,lon,town,country", LANDMARKS)
def test_landmarks(name, lat, lon, town, country):
    p = places.place_at(lat, lon)
    assert p.kind == "town" and p.country == country and places.town_name(p) == town, name


def test_away_from_towns_and_far_from_any_town():
    p = places.place_at(*GRAND_CANYON)
    assert (p.kind, p.country, places.place_name(p), places.place_line(p)) == \
        ("away", "US", "Away from towns", "Away from towns, United States")
    f = places.place_at(*FAR)
    assert f.kind == "far" and places.place_line(f) == "Far from any town"


def test_the_line_names_the_state_unless_it_is_the_towns_own_name_or_unknown():
    assert places.place_line(places.place_at(*PARIS_FR)) == "Paris, \u00cele-de-France, France"
    assert places.place_line(places.place_at(*SAO_PAULO)) == "S\u00e3o Paulo, Brazil"  # the state has the town's name
    assert places.place_line(places.place_at(35.6595, 139.7005)) == "Tokyo, Japan"      # no state in the file


def test_towns_of_one_name_are_different_places():
    fr, tx = places.place_at(*PARIS_FR), places.place_at(*PARIS_TX)
    assert places.town_name(fr) == places.town_name(tx) == "Paris" and fr != tx and fr.key != tx.key
    assert places.Place.from_key(fr.key) == fr and places.Place.from_key(tx.key) == tx
    assert places.Place.from_key("a:US") == places.Place("away", 0, "US") and places.Place.from_key("f") == places.FAR
    assert places.Place.from_key("t:1") is None and places.Place.from_key("junk") is None


def _synthetic(monkeypatch, tmp_path, towns):
    """A places file of its own: towns are (id, name, country, state, lat, lon, people)."""
    lines = [places.HEADER, "C\tAA\tAland", "C\tBB\tBland", "S\tAA\t01\tNorth", "S\tAA\t02\tSouth"]
    lines += ["T\t" + "\t".join(str(v) for v in (t[0], t[1], "", t[2], t[3], t[4], t[5], t[6])) for t in towns]
    f = tmp_path / "places.tsv.gz"
    f.write_bytes(gzip.compress("\n".join(lines).encode() + b"\n"))
    monkeypatch.setattr(places, "_data_path", lambda: f)
    places.reset()


def test_a_big_town_beats_a_nearer_small_one_and_the_real_distance_decides_the_class(monkeypatch, tmp_path):
    big, small = (1, "Big", "AA", "01", 0.0, 0.0, 24_000_000), (2, "Small", "BB", "", 0.0, 0.5, 15_000)
    _synthetic(monkeypatch, tmp_path, [big, small])
    # 14 km from Big (bonus 24.5 km) and 9 km from Small (bonus 0.6 km): the big town's score is lower
    assert places.place_at(0.0, 0.125).town == 1
    assert places.place_at(0.0, 0.42).town == 2      # now Small is 9 km away and Big 47 km: Big's bonus is not enough
    # Big at 60 km (score 35.5) beats Small at 40 km (score 39.4): more than 50 km away, so only its country is known,
    # though a town is within 50 km
    big2, small2 = (1, "Big", "AA", "01", 0.0, 0.0, 24_000_000), (2, "Small", "BB", "", 0.0, 1.0, 15_000)
    _synthetic(monkeypatch, tmp_path, [big2, small2])
    p = places.place_at(0.0, 0.6)  # 66 km from Big, 44 km from Small
    assert p.kind == "away" and p.country == "AA"
    assert places.place_at(0.0, 0.7).town == 2       # 78 and 33 km: Small
    assert places.place_at(0.0, 3.0).kind == "away"  # 220 km from Small
    assert places.place_at(0.0, 4.0).kind == "far"   # 330 km from Small


def _nasty():
    d = _data()
    pts = [(90, 0), (-90, 0), (90, 180), (-90, -180), (89.9, 10), (-89.9, 170), (0, 0), (0, 180), (0, -180),
           (70, 179.99), (70, -179.99), (-16.78, 179.33), (-16.8, -179.9), (65, -170), (65, 170), (64.7, 177.5),
           (64.7, -178), (51.5, -0.1), (35.68, 139.76), (31.23, 121.47), (40.71, -74.0), (-33.87, 151.21), (78.2, 15.6),
           (-77.85, 166.7), (69.65, 18.96), (-54.8, -68.3), (21.3, -157.9), (-21.2, -175.2), (1.3, 103.8), (51.5, -179)]
    return pts + [(lat, lon) for lat in (-90, -89.5, 89.5, 90) for lon in (-180, -179.9, 0, 179.9, 180)]


def test_the_town_is_the_one_a_plain_brute_force_finds():
    d = _data()
    rng = np.random.default_rng(11)
    pts = _nasty()
    pts += [(float(rng.uniform(-90, 90)), float(rng.uniform(-180, 180))) for _ in range(1500)]      # anywhere
    for _ in range(1500):                                                                           # around towns
        i = int(rng.integers(len(d.gid)))
        lat = float(np.clip(d.lat[i] + rng.normal(0, 0.3), -90, 90))
        lon = float((d.lon[i] + rng.normal(0, 0.4) + 180) % 360 - 180)
        pts.append((lat, lon))
    for _ in range(500):                                                                            # dense cities
        i = int(np.argsort(-d.pop)[int(rng.integers(150))])
        pts.append((float(d.lat[i] + rng.normal(0, 0.05)), float(d.lon[i] + rng.normal(0, 0.05))))
    got = places.resolve_many(pts)
    bad = [(p, g) for p, g in zip(pts, got) if not _same(g, _brute(*p))]
    assert not bad, bad[:5]


def test_a_photo_near_the_180_degree_line_finds_the_town_on_the_other_side():
    d = _data()
    # Anadyr (Russia, +177.5) from just across the line, and Taveuni / Savusavu side of Fiji from both sides.
    for lat, lon in ((64.74, -179.9), (64.74, 179.9), (-16.8, -179.99), (-16.8, 179.99), (66.0, -180.0), (66.0, 180.0)):
        assert _same(places.place_at(lat, lon), _brute(lat, lon)), (lat, lon)
    assert places.place_at(66.0, -180.0) == places.place_at(66.0, 180.0)


def test_non_positions_give_no_place_and_never_raise():
    bad = [(float("nan"), 1), (1, float("nan")), (float("inf"), 0), (0, float("-inf")), (91, 0), (-90.0001, 0),
           (0, 180.0001), (0, -181), (None, 1), ("a", "b"), (1e308, 1e308)]
    assert places.resolve_many(bad) == [None] * len(bad)
    assert places.place_at(float("nan"), 0) is None
    assert places.resolve_many([]) == []
    good = places.resolve_many([(float("nan"), 0), PARIS_FR, (95, 0)])
    assert good[0] is None and good[2] is None and good[1].kind == "town"


def test_one_answer_per_exact_position_and_threads_may_ask_together():
    rng = np.random.default_rng(3)
    pts = [(float(rng.uniform(30, 60)), float(rng.uniform(-10, 40))) for _ in range(3000)]
    expect = places.resolve_many(pts)
    places.reset()
    out, errors = [None] * 6, []

    def work(k):
        try:
            mine = pts[k * 300:] + pts[:k * 300]
            got = places.resolve_many(mine)
            out[k] = dict(zip(mine, got))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert all(o[p] == e for o in out for p, e in zip(pts, expect))
    assert places.place_at(*pts[0]) is places.place_at(*pts[0])  # the same object from the cache


# ---- budgets ------------------------------------------------------------------------------------------------------
def _clustered(n_clusters=300, per=330, seed=2):
    d = _data()
    rng = np.random.default_rng(seed)
    pts = []
    for c in rng.choice(len(d.gid), n_clusters, replace=False):
        la = d.lat[c] + rng.normal(0, 0.12, per)
        lo = d.lon[c] + rng.normal(0, 0.15, per)
        pts += [(float(np.clip(a, -90, 90)), float((b + 180) % 360 - 180)) for a, b in zip(la, lo)]
    for _ in range(20):  # a few trips far from any town
        a, b = rng.uniform(-60, 70), rng.uniform(-180, 180)
        pts += [(float(a + rng.normal(0, 0.1)), float(b + rng.normal(0, 0.1))) for _ in range(100)]
    world = [(float(rng.uniform(-90, 90)), float(rng.uniform(-180, 180))) for _ in range(5000)]
    return list(dict.fromkeys(pts + world))


def test_100000_clustered_and_5000_worldwide_positions_resolve_in_a_few_seconds():
    pts = _clustered()
    assert len(pts) > 100_000
    places._get()  # the file's own load time is not the lookup's (it is measured below)
    t = time.perf_counter()
    got = places.resolve_many(pts)
    first = time.perf_counter() - t
    t = time.perf_counter()
    again = places.resolve_many(pts)
    second = time.perf_counter() - t
    print(f"\nplaces: {len(pts):,} distinct positions, first time {first:.2f} s, from the cache {second:.2f} s")
    assert all(p is not None for p in got) and got == again
    assert first < 6.0      # about 1.6 s on the author's PC; the margin is for slow CI machines
    assert second < 1.0


def test_loading_the_file_is_quick():
    t = time.perf_counter()
    places._get()
    names_at = time.perf_counter()
    places.prepare()
    print(f"\nplaces: file loaded in {names_at - t:.2f} s, name index in {time.perf_counter() - names_at:.2f} s")
    assert names_at - t < 2.0


# ---- the file -----------------------------------------------------------------------------------------------------
def test_the_file_is_what_the_build_tool_says_it_is():
    d = _data()
    assert places.status() == "ok" and 31_000 < len(d.gid) < 33_000
    assert len(set(d.gid)) == len(d.gid)
    assert d.countries["FR"] == "France" and d.states[("US", "TX")] == "Texas"
    assert places.CREDIT.startswith("Place names: GeoNames (geonames.org), CC BY 4.0")
    names = {n for n in d.name}
    assert "Munich" in names and "M\u00fcnchen" not in names  # GeoNames' main names


def test_a_missing_file_means_no_places_and_nothing_breaks(monkeypatch, tmp_path):
    monkeypatch.setattr(places, "_data_path", lambda: tmp_path / "nothing-here.tsv.gz")
    places.reset()
    assert places.status() == "missing" and not places.available() and not places.loaded()
    assert places.place_at(*PARIS_FR) is None and places.resolve_many([PARIS_FR, FAR]) == [None, None]
    assert places.Place.from_key("t:2988507") is None and places.warm(_NoDb()) is None
    assert places.country_name("FR") == "FR" and places.town_name(places.Place("town", 5)) == ""


class _NoDb:
    def one(self, *a, **k):
        return (1,)


@pytest.mark.parametrize("content", [b"", b"not gzip at all", None, "header only", "bad line", "range", "no towns"])
def test_a_damaged_file_means_no_places_and_nothing_breaks(monkeypatch, tmp_path, content):
    f = tmp_path / "places.tsv.gz"
    head = places.HEADER + "\n"
    if content is None:
        f.write_bytes(gzip.compress(("#something else\nT\t1\tA\t\tFR\t\t1\t1\t5\n").encode()))
    elif isinstance(content, bytes):
        f.write_bytes(content)
    else:
        body = {"header only": head, "bad line": head + "T\tx\n", "no towns": head + "C\tFR\tFrance\n",
                "range": head + "T\t1\tA\t\tFR\t\t95.0\t1.0\t5\n"}[content]
        f.write_bytes(gzip.compress(body.encode()))
    monkeypatch.setattr(places, "_data_path", lambda: f)
    places.reset()
    assert places.status() == "damaged" and places.place_at(*PARIS_FR) is None
    assert places.overview(_NoDbOverview()).status == "damaged"


class _NoDbOverview:
    def one(self, *a, **k):
        return (3, 1)


def test_the_file_is_built_the_same_way_twice(tmp_path):
    if not (GEONAMES / "cities15000.zip").exists():
        pytest.skip("the GeoNames source files are not on this PC")
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_places", Path(__file__).resolve().parent.parent / "tools"
                                                  / "build_places.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    a, b = tmp_path / "a" / "places.tsv.gz", tmp_path / "b" / "places.tsv.gz"
    n = build.build(GEONAMES, a)
    time.sleep(1.1)  # a different second: the gzip time must not be in the file
    build.build(GEONAMES, b)
    assert a.read_bytes() == b.read_bytes() and n > 31_000
    raw = a.read_bytes()
    assert raw[4:8] == b"\x00\x00\x00\x00" and b"places" not in raw[:20]  # time 0, and no file name in the header
    lines = gzip.decompress(raw).decode().splitlines()
    assert lines[0] == places.HEADER and not any(f"\t{c}\t" in ln for ln in lines if ln[0] == "T"
                                                 for c in ("PPLX", "PPLH", "PPLQ", "PPLW"))


# ---- searching ---------------------------------------------------------------------------------------------------
def _library(db, spots):
    """One photo per (lat, lon) (None: no position), 2019 and a day apart; returns the photo ids."""
    from datetime import datetime

    from rulz.imaging import local_timestamp

    db.x("INSERT OR IGNORE INTO folders(id, path) VALUES(1, 'x')")
    ids = []
    for i, spot in enumerate(spots):
        lat, lon = spot if spot else (None, None)
        ids.append(db.x("INSERT INTO photos(folder_id, path, fp, taken_at, faces_done, lat, lon, meta_done) "
                        "VALUES(1,?,?,?,1,?,?,1)", (f"x\\{i}.jpg", f"fp{i}", local_timestamp(datetime(2019, 6, 1 + i, 12)),
                                                   lat, lon)).lastrowid)
    return ids


def _person(db, name):
    return db.x("INSERT INTO people(name, created_at) VALUES(?,0)", (name,)).lastrowid


def _face(db, photo, person, expression="neutral"):
    db.x("INSERT INTO faces(photo_id, person_id, expression, expr_conf, attrs_done, body_done, score) "
         "VALUES(?,?,?,0.9,1,1,0.9)", (photo, person, expression))


def _tag(db, photo, tags):
    db.x("INSERT INTO ai_tags(photo_id, fp, tags, model, at) SELECT id, fp, ?, 'm', 0 FROM photos WHERE id=?",
         (" " + " | ".join(tags) + " ", photo))


def _find(db, text, extra=None):
    return search.search(db, text, extra, today=__import__("datetime").date(2026, 12, 14))


def test_paris_in_france_and_paris_in_texas(db):
    fr, tx, other = _library(db, [PARIS_FR, PARIS_TX, FAR])
    assert _find(db, "Paris").photo_ids == {fr, tx}
    assert _find(db, "paris").photo_ids == {fr, tx}
    assert _find(db, "France").photo_ids == {fr}
    assert _find(db, "Texas").photo_ids == {tx}
    assert _find(db, "Paris, France").photo_ids == {fr}
    assert _find(db, "Paris, Texas").photo_ids == {tx}
    assert _find(db, "Paris France").photo_ids == {fr}
    assert _find(db, "United States").photo_ids == {tx}
    assert _find(db, "Berlin").photo_ids is not None and _find(db, "Berlin").photo_ids == set()


def test_a_place_that_has_no_photos_is_not_a_place(db):
    (a,) = _library(db, [PARIS_FR])
    r = _find(db, "Texas")
    assert r.photo_ids == set() and r.problem and "texas" in r.problem  # looked up as a name, as before
    r = _find(db, "Paris, Texas")
    assert r.photo_ids == set()
    _tag(db, a, ["orange cat"])
    assert _find(db, "orange").photo_ids == {a}          # an AI tag: no photo is from Orange


def test_orange_is_a_town_only_when_the_library_has_photos_from_it(db):
    cat, town = _library(db, [PARIS_FR, ORANGE])
    _tag(db, cat, ["orange"])
    assert _find(db, "orange").photo_ids == {town}        # photos from Orange win over the tag
    assert _find(db, '"orange"').photo_ids == {cat}       # quotes still mean the AI tag
    db.x("UPDATE photos SET lat=NULL, lon=NULL WHERE id=?", (town,))
    assert _find(db, "orange").photo_ids == {cat}         # a changed photo: no photos from Orange any more


def test_a_person_with_the_word_in_their_name_wins_and_the_search_says_so(db):
    a, b, c = _library(db, [FLORENCE, PARIS_FR, FAR])
    fl = _person(db, "Florence Smith")
    _face(db, b, fl)
    r = _find(db, "Florence")
    assert r.photo_ids == {b} and "taken as a person" in r.note and "place:Florence" in r.note
    assert _find(db, "place:Florence").photo_ids == {a} and _find(db, "place:Florence").note is None
    assert _find(db, "Florence Smith").photo_ids == {b}
    # no photos from Florence: no note
    db.x("UPDATE photos SET lat=NULL, lon=NULL WHERE id=?", (a,))
    assert _find(db, "Florence").photo_ids == {b} and _find(db, "Florence").note is None


def test_a_word_inside_a_longer_group_is_a_place_and_the_rest_is_searched_as_before(db):
    a, b, c, d = _library(db, [PARIS_FR, PARIS_FR, FAR, NICE])
    mom = _person(db, "Mom")
    _face(db, a, mom, "happy")
    _face(db, b, mom, "sad")
    _face(db, c, mom, "happy")
    _face(db, d, mom, "happy")
    assert _find(db, "Mom Paris").photo_ids == {a, b}
    assert _find(db, "Mom in Paris").photo_ids == {a, b}
    assert _find(db, "Mom smiling Paris").photo_ids == {a}
    assert _find(db, "Mom smiling Paris 2019").photo_ids == {a}
    assert _find(db, "Mom smiling Paris 2018").photo_ids == set()
    assert _find(db, "smiling Paris").photo_ids == {a}
    assert _find(db, "photos from Paris").photo_ids == {a, b}
    assert _find(db, "Mom smiling, Paris").photo_ids == {a}
    assert _find(db, "Mom Nice").photo_ids == {d}
    # what is left can't be found: the old message for it
    r = _find(db, "Zed Paris")
    assert r.photo_ids == set() and "No one named “zed”" in r.problem


def test_a_place_inside_an_ai_phrase_stays_an_ai_phrase(db):
    dress, nice, other = _library(db, [FAR, NICE, PARIS_FR])
    _tag(db, dress, ["woman in nice dress"])
    assert _find(db, "woman in nice dress").photo_ids == {dress}
    assert _find(db, "nice").photo_ids == {nice}          # the place by itself, with no AI tag called "nice"
    _tag(db, other, ["nice"])
    assert _find(db, "nice").photo_ids == {nice}          # a place with photos beats an AI tag


def test_a_person_called_june_with_a_place(db):
    a, b = _library(db, [PARIS_FR, FAR])
    june = _person(db, "June")
    _face(db, a, june)
    _face(db, b, june)
    assert _find(db, "June Paris").photo_ids == {a}
    assert _find(db, "June, Paris").photo_ids == {a}
    assert _find(db, "June Paris 2019").photo_ids == {a}
    assert _find(db, "June").photo_ids == {a, b}


def test_a_place_with_albums_and_other_groups(db):
    a, b, c = _library(db, [PARIS_FR, PARIS_FR, PARIS_TX])
    album = db.create_album("Trip")
    db.add_to_album(album, [a, c])
    assert _find(db, "album:Trip, Paris").photo_ids == {a, c}
    assert _find(db, "album:Trip, Paris, France").photo_ids == {a}
    assert _find(db, "Paris 2019").photo_ids == {a, b, c}
    r = _find(db, "Paris, Texas, album:Trip, 2020")
    assert r.photo_ids == set() and "place" in r.hint and "dates" in r.hint
    assert _find(db, "Paris, Texas, favourites").photo_ids == set()


def test_other_names_for_countries_and_accents_and_punctuation(db):
    us, uk, nl, sar, sao, sd, nyc = _library(db, [PARIS_TX, (51.5, -0.1), (52.37, 4.9), SARAJEVO, SAO_PAULO,
                                                  SAINT_DENIS, (40.758, -73.9855)])
    for text in ("usa", "USA", "United States of America", "america", "United States"):
        assert us in _find(db, text).photo_ids and uk not in _find(db, text).photo_ids, text
    assert nyc in _find(db, "usa").photo_ids
    for text in ("uk", "great britain", "britain", "United Kingdom"):
        assert _find(db, text).photo_ids == {uk}, text
    assert _find(db, "holland").photo_ids == {nl} and _find(db, "netherlands").photo_ids == {nl}
    assert _find(db, "us").photo_ids == set()            # "us" is a word, not a country
    assert _find(db, "Bosnia and Herzegovina").photo_ids == {sar}
    assert _find(db, "bosnia and herzegovina, sarajevo").photo_ids == {sar}
    assert _find(db, "sao paulo").photo_ids == {sao} and _find(db, "S\u00e3o Paulo").photo_ids == {sao}
    assert _find(db, "Saint Denis").photo_ids == {sd} and _find(db, "saint-denis").photo_ids == {sd}
    assert _find(db, "new york").photo_ids == {nyc} and _find(db, "new york city").photo_ids == {nyc}
    assert _find(db, "washington dc").photo_ids == set()
    assert _find(db, "Paris, usa").photo_ids == {us}


def test_the_place_prefix_is_always_the_place(db):
    a, b = _library(db, [NICE, FAR])
    _tag(db, b, ["nice"])
    assert _find(db, "place:Nice").photo_ids == {a}
    assert _find(db, 'place:"Nice"').photo_ids == {a}
    assert _find(db, "place:nice, 2019").photo_ids == {a}
    r = _find(db, "place:Paris")
    assert r.photo_ids == set() and r.problem == "You have no photos from “Paris”." and "GPS position" in r.hint
    assert _find(db, 'place:"New York"').problem == "You have no photos from “New York”."


def test_a_big_town_also_finds_the_photos_taken_around_it(db):
    strip, centre, far_away, heathrow, london = _library(db, [LAS_VEGAS_STRIP, (36.175, -115.137), (36.5, -115.9),
                                                              HEATHROW, (51.5, -0.12)])
    assert places.place_at(*LAS_VEGAS_STRIP) != places.place_at(36.175, -115.137)  # the strip is filed under Paradise
    assert _find(db, "Las Vegas").photo_ids == {strip, centre}
    assert _find(db, "Paradise").photo_ids == {strip}
    assert _find(db, "London").photo_ids == {london, heathrow} or _find(db, "London").photo_ids == {london}
    # the Places page and its tiles stay exact
    ov = places.overview(db)
    tiles = {t.name: t.count for g in ov.groups for t in g.tiles}
    assert tiles["Las Vegas"] == 1 and tiles["Paradise"] == 1


def test_small_towns_do_not_reach_around_them(db, monkeypatch, tmp_path):
    # Two towns of 20,000 people 10 km apart: a photo filed under the other one is not "from" this one.
    _synthetic(monkeypatch, tmp_path, [(1, "Alpha", "AA", "01", 0.0, 0.0, 20_000), (2, "Beta", "AA", "01", 0.0, 0.09, 20_000)])
    a, b = _library(db, [(0.0, 0.01), (0.0, 0.08)])
    assert places.place_at(0.0, 0.08).town == 2
    assert _find(db, "Alpha").photo_ids == {a} and _find(db, "Beta").photo_ids == {b}
    assert _find(db, "Aland").photo_ids == {a, b} and _find(db, "North").photo_ids == {a, b}


def test_niagara_falls_on_both_sides_of_the_border(db):
    ca, us = _library(db, [NIAGARA_CA, NIAGARA_US])
    assert places.place_at(*NIAGARA_CA).country == "CA" and places.place_at(*NIAGARA_US).country == "US"
    assert _find(db, "Niagara Falls").photo_ids == {ca, us}
    assert _find(db, "Niagara Falls, Canada").photo_ids == {ca}
    assert _find(db, "Niagara Falls, New York").photo_ids == {us}
    assert _find(db, "Ontario").photo_ids == {ca}


def test_expression_words_keep_meaning_expressions(db):
    a, b = _library(db, [(33.6292, -112.3679), FAR])  # Surprise, Arizona
    mom = _person(db, "Mom")
    _face(db, b, mom, "surprised")
    _face(db, a, mom, "happy")
    assert _find(db, "surprise").photo_ids == {b}
    assert _find(db, "Mom surprise").photo_ids == {b}
    assert _find(db, "place:Surprise").photo_ids == {a}


def test_searches_are_the_same_for_a_library_without_positions(db):
    a, b, c = _library(db, [None, None, None])
    mom = _person(db, "Mom")
    _face(db, a, mom, "happy")
    _tag(db, b, ["orange", "woman in nice dress"])
    assert places.for_search(db) is None
    assert _find(db, "orange").photo_ids == {b}
    assert _find(db, "nice").photo_ids == {b} and _find(db, "Paris").problem  # a word of the AI tag; no such name
    assert _find(db, "Mom smiling").photo_ids == {a} and _find(db, "Mom Paris").problem
    assert _find(db, "place:Paris").problem == "You have no photos from “Paris”."


def test_photos_nobody_has_read_yet_have_no_position_and_are_not_places(db):
    a, b = _library(db, [PARIS_FR, None])
    db.x("UPDATE photos SET meta_done=0 WHERE id=?", (b,))
    ov = places.overview(db)
    assert (ov.total, ov.located, ov.unread, ov.no_location) == (2, 1, 1, 0)
    db.x("UPDATE photos SET meta_done=1 WHERE id=?", (b,))
    ov = places.overview(db)
    assert (ov.total, ov.located, ov.unread, ov.no_location) == (2, 1, 0, 1)
    db.x("UPDATE photos SET meta_done=0, error='x' WHERE id=?", (b,))
    assert places.overview(db).unread == 0


def test_the_overview_lists_towns_by_country_with_the_state_for_a_name_that_repeats(db):
    spots = [PARIS_FR, PARIS_FR, PARIS_TX, GRAND_CANYON, FAR, SAO_PAULO, (39.78, -89.65), (42.1, -72.59)]  # last two: Springfields
    ids = _library(db, spots)
    ov = places.overview(db)
    assert [g.name for g in ov.groups] == ["Brazil", "France", "United States", "Far from any town"]
    assert ov.groups[-1].country == "" and ov.groups[-1].tiles[0].place.kind == "far"
    us = next(g for g in ov.groups if g.country == "US")
    names = [(t.name, t.where, t.count) for t in us.tiles]
    assert names[-1][0] == "Away from towns"
    springfields = [n for n in names if n[0] == "Springfield"]
    assert len(springfields) == 2 and all(n[1] for n in springfields)
    paris_us = [t for t in us.tiles if t.name == "Paris"]
    assert len(paris_us) == 1 and paris_us[0].where == ""      # one Paris in the United States: no state needed
    fr = next(g for g in ov.groups if g.country == "FR")
    assert fr.tiles[0].count == 2 and fr.tiles[0].cover_id == ids[1]   # newest photo is the cover
    assert ov.located == len(spots) and ov.places == 7


def test_places_of_a_town_are_the_photos_filed_exactly_there(db):
    a, b, c = _library(db, [PARIS_FR, PARIS_TX, PARIS_FR])
    got = places.place_photos(db, places.place_at(*PARIS_FR))
    assert [p.id for p in got] == [c, a]  # newest first
    assert [p.id for p in places.place_photos(db, places.place_at(*PARIS_TX))] == [b]


# ---- what a search spends on places -----------------------------------------------------------------------------------
def test_a_search_on_a_100000_photo_library_spends_little_on_places(db):
    pts = _clustered()[:100_000]
    db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    with db.transaction():
        db.conn.executemany("INSERT INTO photos(folder_id, path, fp, taken_at, faces_done, lat, lon, meta_done) "
                            "VALUES(1,?,?,?,1,?,?,1)", [(f"x\\{i}.jpg", f"fp{i}", 1.5e9 + i, la, lo)
                                                        for i, (la, lo) in enumerate(pts)])
    t = time.perf_counter()
    cold = _find(db, "Paris")           # before the window has filled the cache: still the right answer, just slower
    cold_time = time.perf_counter() - t
    places.reset()
    t = time.perf_counter()
    names = places.warm(db)
    warm = time.perf_counter() - t
    assert names
    t = time.perf_counter()
    again = _find(db, "Paris")
    first = time.perf_counter() - t
    assert again.photo_ids == cold.photo_ids
    found = [_find(db, "Paris, France"), _find(db, "Brazil, Paris"), _find(db, "Mom Paris")]
    t = time.perf_counter()
    for _ in range(5):
        _find(db, "Paris")
    later = (time.perf_counter() - t) / 5
    print(f"\nplaces: cache filled in {warm:.2f} s; a search for a place on 100,000 photos takes {later * 1000:.0f} ms "
          f"(the first one after that {first * 1000:.0f} ms, one with nothing filled {cold_time * 1000:.0f} ms)")
    assert all(f.photo_ids is not None for f in found)
    assert later < 0.2 and first < 0.5
    assert cold_time < 3.0
    # a position that changes shows in the next search
    some = next(iter(again.photo_ids))
    db.x("UPDATE photos SET lat=NULL, lon=NULL WHERE id=?", (some,))
    assert some not in _find(db, "Paris").photo_ids
    db.x("UPDATE photos SET lat=?, lon=? WHERE id=?", (*PARIS_FR, some))
    assert some in _find(db, "Paris, France").photo_ids
