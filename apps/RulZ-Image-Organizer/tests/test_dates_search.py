"""Search by date (a year, a range, a month, "on this day"), and which meaning wins when a word could be
several things."""
from datetime import date, datetime

import pytest

from rulz import search
from rulz.db import on_this_day_days

TODAY = date(2026, 12, 14)


def _ts(y, m, d, hh=12, mm=0):
    from rulz.imaging import local_timestamp

    return local_timestamp(datetime(y, m, d, hh, mm))  # local time, like the app reads it


def _lib(db, dates):
    """One photo per (y, m, d[, hh, mm]) in `dates`; returns their ids in order."""
    db.x("INSERT OR IGNORE INTO folders(id, path) VALUES(1, 'x')")
    ids = []
    for i, dt in enumerate(dates):
        taken = dt if isinstance(dt, (int, float)) or dt is None else _ts(*dt)
        ids.append(db.x("INSERT INTO photos(folder_id, path, fp, taken_at, faces_done) VALUES(1,?,?,?,1)",
                        (f"x\\{i}.jpg", f"fp{i}", taken)).lastrowid)
    return ids


def _face(db, photo, person, expression="neutral"):
    db.x("INSERT INTO faces(photo_id, person_id, expression, expr_conf, attrs_done, body_done, score) "
         "VALUES(?,?,?,0.9,1,1,0.9)", (photo, person, expression))


def _person(db, name):
    return db.x("INSERT INTO people(name, created_at) VALUES(?,0)", (name,)).lastrowid


def _find(db, text, today=TODAY, extra=None):
    return search.search(db, text, extra, today=today)


def _tag(db, photo, tags):
    db.x("INSERT INTO ai_tags(photo_id, fp, tags, model, at) SELECT id, fp, ?, 'm', 0 FROM photos WHERE id=?",
         (" " + " | ".join(tags) + " ", photo))


@pytest.fixture
def lib(db):
    ids = _lib(db, [(2019, 6, 15), (2012, 3, 2), (2020, 2, 29), (2019, 12, 31, 23, 30), (2020, 1, 1, 0, 30),
                    (2023, 12, 14), (2026, 12, 14), (2010, 6, 1), (2014, 12, 31), (2015, 1, 1), None, 0.0])
    return dict(zip("abcdefghijkl", ids))


def test_a_year(db, lib):
    assert _find(db, "2019").photo_ids == {lib["a"], lib["d"]}
    assert _find(db, "1900").photo_ids == set()
    assert _find(db, "2099").photo_ids == set()


def test_a_year_is_read_in_local_time(db, lib):
    assert lib["d"] in _find(db, "2019").photo_ids and lib["d"] not in _find(db, "2020").photo_ids
    assert lib["e"] in _find(db, "2020").photo_ids and lib["e"] not in _find(db, "2019").photo_ids


def test_numbers_that_are_not_years_are_not_dates(db, lib):
    for text in ("1799", "2100", "12019", "20190"):
        r = _find(db, text)
        assert r.photo_ids == set() and r.problem  # looked up as a name, like before


@pytest.mark.parametrize("text", ["2010-2014", "2010–2014", "2010 - 2014", "2010 to 2014", "2010 TO 2014",
                                  "2014-2010", "2010—2014"])
def test_a_range_of_years_is_inclusive(db, lib, text):
    assert _find(db, text).photo_ids == {lib["b"], lib["h"], lib["i"]}


@pytest.mark.parametrize("text", ["june", "jun", "JUNE", "Jun"])
def test_a_month_in_any_year(db, lib, text):
    assert _find(db, text).photo_ids == {lib["a"], lib["h"]}


def test_every_month_name_and_short_name(db):
    names = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
             "november", "december"]
    ids = _lib(db, [(2018, m, 10) for m in range(1, 13)])
    for m, name in enumerate(names, 1):
        assert _find(db, name).photo_ids == {ids[m - 1]}
        assert _find(db, name[:3]).photo_ids == {ids[m - 1]}
    assert _find(db, "sept").photo_ids == {ids[8]}


def test_a_month_and_a_year(db, lib):
    assert _find(db, "june 2019").photo_ids == {lib["a"]}
    assert _find(db, "jun 2019").photo_ids == {lib["a"]}
    assert _find(db, "June 2010").photo_ids == {lib["h"]}
    assert _find(db, "june 2011").photo_ids == set()


def test_photos_without_a_date_match_no_date(db, lib):
    everything = set().union(*(_find(db, t).photo_ids for t in ("2019", "2010-2014", "june", "on this day")))
    assert lib["k"] not in everything and lib["l"] not in everything


def test_on_this_day_means_earlier_years_only(db, lib):
    assert _find(db, "on this day").photo_ids == {lib["f"]}  # 2023-12-14; not today's own 2026 photo
    assert _find(db, "On This Day").photo_ids == {lib["f"]}


def test_on_this_day_on_feb_29_and_28(db, lib):
    assert _find(db, "on this day", date(2028, 2, 29)).photo_ids == {lib["c"]}  # 2020's Feb 29, in a leap year too
    # a year without a Feb 29: the Feb 29 photo shows on Feb 28
    assert _find(db, "on this day", date(2027, 2, 28)).photo_ids == {lib["c"]}
    assert _find(db, "on this day", date(2027, 3, 1)).photo_ids == set()
    # a leap year has its own Feb 29: Feb 28 shows only the 28th
    assert _find(db, "on this day", date(2028, 2, 28)).photo_ids == set()
    assert on_this_day_days(date(2027, 2, 28)) == (28, 29) and on_this_day_days(date(2028, 2, 28)) == (28,)
    assert on_this_day_days(date(2027, 3, 1)) == (1,)


def test_db_on_this_day_groups_by_year_latest_first(db):
    ids = _lib(db, [(2022, 12, 14), (2020, 12, 14, 8), (2020, 12, 14, 18), (2026, 12, 14), (2021, 12, 15)])
    groups = db.on_this_day(TODAY)
    assert [y for y, _ in groups] == [2022, 2020]
    assert [pid for pid, _ in groups[1][1]] == [ids[2], ids[1]]  # newest first within a year
    assert db.on_this_day(date(2026, 6, 1)) == []


def test_dates_work_inside_a_group_with_a_person(db, lib):
    mom = _person(db, "Mom")
    for k in "abhi":
        _face(db, lib[k], mom)
    _face(db, lib["c"], mom)
    assert _find(db, "Mom 2010-2014").photo_ids == {lib["b"], lib["h"], lib["i"]}
    assert _find(db, "Mom 2019").photo_ids == {lib["a"]}
    assert _find(db, "2019 Mom").photo_ids == {lib["a"]}
    assert _find(db, "Mom june").photo_ids == {lib["a"], lib["h"]}
    assert _find(db, "Mom june 2019").photo_ids == {lib["a"]}


def test_example_mom_smiling_dad_june_2019(db):
    ids = _lib(db, [(2019, 6, 3), (2019, 6, 4), (2019, 7, 4), (2018, 6, 3)])
    mom, dad = _person(db, "Mom"), _person(db, "Dad")
    for i, photo in enumerate(ids):
        _face(db, photo, mom, "happy" if i != 1 else "neutral")
        _face(db, photo, dad)
    assert _find(db, "Mom smiling, Dad, june 2019").photo_ids == {ids[0]}
    assert _find(db, "Mom smiling, Dad").photo_ids == {ids[0], ids[2], ids[3]}


def test_several_date_terms_must_all_hold(db, lib):
    assert _find(db, "2019, june").photo_ids == {lib["a"]}
    assert _find(db, "2018, 2019").photo_ids == set()
    assert _find(db, "june 2019 on this day").photo_ids == set()


def test_dates_combine_with_the_filter_chips(db):
    ids = _lib(db, [(2019, 6, 3), (2019, 6, 4), (2018, 6, 3)])
    mom = _person(db, "Mom")
    for i, photo in enumerate(ids):
        _face(db, photo, mom, "happy" if i != 1 else "neutral")
    from rulz import attributes

    r = _find(db, "2019", extra=[attributes.SEARCH_TERMS["smiling"]])
    assert r.photo_ids == {ids[0]}


def test_empty_date_results_say_what_to_try(db, lib):
    r = _find(db, "2001")
    assert r.photo_ids == set() and r.problem is None and "dates" in r.hint
    assert _find(db, "2019").hint is None


# ---- which meaning wins ---------------------------------------------------------------------------------
def test_a_person_called_june_beats_the_month(db, lib):
    june = _person(db, "June")
    _face(db, lib["b"], june)
    _face(db, lib["a"], june)
    assert _find(db, "june").photo_ids == {lib["a"], lib["b"]}  # her, not the month of June
    assert _find(db, "June 2019").photo_ids == {lib["a"]}      # June, in 2019
    assert _find(db, "june 2010").photo_ids == set()           # she is not in the 2010 photo
    assert _find(db, "june, 2012").photo_ids == {lib["b"]}


def test_a_person_called_june_with_an_expression(db, lib):
    june = _person(db, "June")
    _face(db, lib["a"], june, "happy")
    _face(db, lib["b"], june, "neutral")
    assert _find(db, "june smiling").photo_ids == {lib["a"]}


def test_a_person_called_by_a_year(db, lib):
    kid = _person(db, "2019")
    _face(db, lib["b"], kid)
    assert _find(db, "2019").photo_ids == {lib["b"]}


def test_an_ai_tag_that_is_a_year_loses_to_the_date(db, lib):
    _tag(db, lib["b"], ["2019", "sign"])
    assert _find(db, "2019").photo_ids == {lib["a"], lib["d"]}
    assert _find(db, "“2019”").photo_ids == {lib["b"]}  # quotes still mean the AI's tag, exactly


def test_an_ai_tag_that_is_a_month_loses_to_the_date(db, lib):
    _tag(db, lib["b"], ["march"])
    assert _find(db, "march").photo_ids == {lib["b"]}  # March 2012 is the photo anyway: add one it isn't
    _tag(db, lib["a"], ["june"])
    assert _find(db, "june").photo_ids == {lib["a"], lib["h"]}
    assert _find(db, "“june”").photo_ids == {lib["a"]}


def test_a_date_word_beats_part_of_a_name(db, lib):
    mark = _person(db, "Mark")
    _face(db, lib["e"], mark)
    assert _find(db, "mar").photo_ids == {lib["b"]}  # March, not Mark
    assert _find(db, "mark").photo_ids == {lib["e"]}


def test_an_ai_look_for_search_called_like_a_date_loses_too(db, lib):
    sid = db.ai_search_id("2019", create=True)
    db.ai_save_answers(sid, [(lib["b"], "fp1", True, "m")])
    assert _find(db, "2019").photo_ids == {lib["a"], lib["d"]}
    assert _find(db, "“2019”").photo_ids == {lib["b"]}


def test_old_search_words_still_work(db, lib):
    mom = _person(db, "Mom")
    _face(db, lib["a"], mom, "happy")
    _face(db, lib["b"], mom)
    assert _find(db, "Mom").photo_ids == {lib["a"], lib["b"]}
    assert _find(db, "Mo").photo_ids == {lib["a"], lib["b"]}
    assert _find(db, "smiling").photo_ids == {lib["a"]}
    assert _find(db, "Mom smiling").photo_ids == {lib["a"]}
    r = _find(db, "Nobody")
    assert r.photo_ids == set() and "No one named" in r.problem


def test_quotes_with_a_date_inside_stay_exact(db, lib):
    _tag(db, lib["b"], ["photo from june 2019"])
    assert _find(db, "“photo from june 2019”").photo_ids == {lib["b"]}


# ---- review fixes ----------------------------------------------------------------------------------------------
def test_pre_1970_exif_dates_are_stored_and_found(db, tmp_path):
    from PIL import Image

    from rulz import imaging

    path = tmp_path / "old.jpg"
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = "1965:07:20 12:30:00"
    Image.new("RGB", (16, 16), (200, 10, 10)).save(path, exif=exif)
    taken = imaging.load_image(str(path)).taken_at if hasattr(imaging, "load_image") else None
    if taken is None:  # whatever the loader is called: read the date from the saved EXIF directly
        with Image.open(path) as im:
            taken = imaging._exif_date(im.getexif())
    assert taken is not None and taken < 0  # a real 1965 date, not the file's modification time
    assert imaging.local_datetime(taken) == datetime(1965, 7, 20, 12, 30)
    assert imaging.local_timestamp(datetime(1965, 7, 20, 12, 30)) == taken
    ids = _lib(db, [taken, (1965, 7, 20, 23, 0), (1970, 1, 1, 12), (2019, 7, 20)])
    old = ids[0]
    assert old in _find(db, "1965").photo_ids and old in _find(db, "july 1965").photo_ids
    assert _find(db, "1960-1969").photo_ids >= {old, ids[1]}
    assert old in _find(db, "july").photo_ids and ids[3] in _find(db, "july").photo_ids
    assert _find(db, "on this day", date(2026, 7, 20)).photo_ids == {old, ids[1], ids[3]}
    assert [y for y, _ in db.on_this_day(date(2026, 7, 20))] == [2019, 1965]
    assert _find(db, "1970").photo_ids == {ids[2]}


@pytest.mark.parametrize("when", [datetime(1900, 1, 1, 12), datetime(1945, 8, 15, 6, 30), datetime(1969, 12, 31, 12),
                                  datetime(1969, 12, 31, 23, 59), datetime(1969, 6, 1, 0, 30)])
def test_local_timestamp_round_trips_and_sqlite_reads_the_same_local_date(db, when):
    from rulz import imaging

    ts = imaging.local_timestamp(when)
    assert ts < 86400 and imaging.local_datetime(ts) == when  # (23:59 on 31 Dec 1969 is 1 Jan 1970 in UTC)
    got = db.one("SELECT strftime('%Y-%m-%d', ?, 'unixepoch', 'localtime')", (ts,))[0]
    assert got == when.strftime("%Y-%m-%d") or when.hour in (0, 23)  # an offset that differs by an hour near midnight
    assert imaging.local_datetime(imaging.local_timestamp(datetime(2020, 5, 5, 5))) == datetime(2020, 5, 5, 5)


def test_negative_dates_show_in_the_timeline_and_the_viewer_text(db):
    from rulz.db import Photo
    from rulz.imaging import local_timestamp
    from rulz.ui.common import month_sections, year_sections

    ph = [Photo(1, "a", local_timestamp(datetime(1965, 7, 20, 12)), 1, 1, 1),
          Photo(2, "b", local_timestamp(datetime(1965, 7, 2, 12)), 1, 1, 1), Photo(3, "c", 0, 1, 1, 1)]
    assert [s.title for s in month_sections(ph, lambda p: p)] == ["July 1965", "Unknown date"]
    assert [s.title for s in year_sections(ph, lambda p: p)] == ["1965", "Unknown date"]


def test_a_quoted_album_search_stays_exact_ai_text(db):
    ids = _lib(db, [(2020, 1, 1), (2020, 1, 2)])
    album = db.create_album("Wedding")
    db.add_to_album(album, [ids[0]])
    _tag(db, ids[1], ["album:Wedding"])
    assert _find(db, "“album:Wedding”").photo_ids == {ids[1]}
    assert _find(db, '"album:Wedding"').photo_ids == {ids[1]}
    assert _find(db, "album:Wedding").photo_ids == {ids[0]}
    assert _find(db, 'album:"Wedding"').photo_ids == {ids[0]}
    assert _find(db, "“x”, album:Wedding").problem  # still a quote that matches nothing: unaffected by the album


def test_a_date_word_inside_a_full_name_stays_in_the_name(db):
    ids = _lib(db, [(2019, 3, 1), (2018, 3, 1), (2019, 6, 1)])
    mary = _person(db, "Mary June")
    _face(db, ids[0], mary)
    _face(db, ids[1], mary)
    _face(db, ids[2], mary)
    assert _find(db, "Mary June").photo_ids == set(ids)
    assert _find(db, "Mary June 2019").photo_ids == {ids[0], ids[2]}   # Mary June, in 2019 (not June 2019)
    assert _find(db, "2019 Mary June").photo_ids == {ids[0], ids[2]}
    assert _find(db, "mary  JUNE 2019").photo_ids == {ids[0], ids[2]}
    assert _find(db, "Mary June, june").photo_ids == {ids[2]}  # her, and the month June
    assert _find(db, "Mary June 2018-2019").photo_ids == set(ids)
