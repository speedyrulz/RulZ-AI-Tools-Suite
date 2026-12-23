"""Fixes found by an audit: search texts that found nothing or too much, the AI's replies, a server address that can't
be read, and an AI job that went on sending after it had failed."""
import json
import time

import pytest

from ai_stub import StubAI
from rulz import places, search
from rulz.ai import client, jobs, settings as ai_settings
from test_ai import _own, _photos, captioner_dir  # noqa: F401  (a fixture)
from test_ai_gui import _wait, no_slot_errors, window  # noqa: F401  (fixtures)
from test_dates_search import _face, _find, _lib, _person, _tag

FRANKFURT_ODER, HALLE_SAALE, EWA_BEACH = (52.3471, 14.5506), (51.4825, 11.9697), (21.3156, -158.0072)
PARIS = (48.8584, 2.2945)
BAD = "http://[::1:11434"  # half-way through typing http://[::1]:11434


@pytest.fixture(autouse=True)
def _fresh_places():
    places.reset()
    yield
    places.reset()


@pytest.fixture
def stub():
    s = StubAI()
    yield s
    s.close()


def _at(db, photo, pos):
    db.x("UPDATE photos SET lat=?, lon=? WHERE id=?", (*pos, photo))


def _ids(db, text):
    return _find(db, text).photo_ids


# ---- #22: a server address that can't be read ------------------------------------------------------------------------
def test_an_unreadable_address_is_a_problem_not_a_crash(data_dir, captioner_dir):  # noqa: F811
    s = ai_settings.load()
    s.update(mode="own", urls=BAD, model="")
    conn = ai_settings.resolve(s)
    assert not ai_settings.is_loopback(BAD) and "can't be read" in conn.problem and BAD in conn.problem
    assert not conn.remote  # no "not on this PC" warning for it
    s.update(urls=f"http://10.0.0.2:1, {BAD}", model="m")
    conn = ai_settings.resolve(s)
    assert "can't be read" in conn.problem and conn.remote
    (captioner_dir / "settings.json").write_text(json.dumps({"backend": "external", "external_urls": "http://[abc]:1"}),
                                                 encoding="utf-8")
    s["mode"] = "captioner"
    conn = ai_settings.resolve(s)
    assert conn.captioner is not None and "can't be read" in conn.problem and not conn.remote


def test_the_window_opens_with_an_unreadable_address_saved(qapp, data_dir, request):
    s = ai_settings.load()
    s.update(mode="own", urls=BAD, model="m")
    ai_settings.save(s)
    win = request.getfixturevalue("window")
    card = win.library.ai_card
    assert "can't be read" in card.status.text() and not card.test_btn.isEnabled()
    assert card.remote_warn.isHidden()


# ---- #23, #30: the model's replies -----------------------------------------------------------------------------------
@pytest.mark.parametrize("reply,sees", [
    ("I'm sorry, I can't view the image you shared.", False), ("It is colored.", False), ("Blurred", False),
    ("Red", True), ("**Red**.", True), ("_red_", True), ("Reddish", True), ("Crimson red", True)])
def test_the_vision_test_wants_the_word_red(stub, reply, sees):
    stub.reply = lambda body, colour, text: reply
    ep = {"url": stub.url, "model": "vis-model", "name": "s"}
    assert client.vision_test(ep, "", timeout=10, disable_thinking=True)[0] is sees


@pytest.mark.parametrize("reply,tags", [
    ("**Tags:** red, blue", ["red", "blue"]), ("**Tags**: red, blue", ["red", "blue"]),
    ("### Keywords:\nred, blue", ["red", "blue"]), ("Here are the tags:\nred, blue", ["red", "blue"]),
    ("**Here are the tags:**\n\n* red\n* blue", ["red", "blue"]),
    ("<think>hm, a\nb</think>\nHere are the tags:\n```\nred, blue\n```", ["red", "blue"]),
    ("red:", ["red"]), ("Tags: red", ["red"])])
def test_labels_and_lead_in_lines_are_not_tags(reply, tags):
    assert client.parse_tags(reply, 40) == tags


def test_a_lead_in_line_of_a_reply_that_was_cut_off():
    assert client.parse_tags("Here are the tags:\nred, blue\ngre", 40, cut_off=True) == ["red", "blue"]
    assert client.parse_tags("red, blue, gre", 40, cut_off=True) == ["red", "blue"]
    assert client.parse_tags("red", 40, cut_off=True) == ["red"]
    with pytest.raises(client.AIError):
        client.parse_tags("Here are the tags:\nre", 40, cut_off=True)


# ---- #24, #25: what stays behind when a place or a date is taken out of the text -------------------------------------
@pytest.mark.parametrize("name,pos", [("Frankfurt (Oder)", FRANKFURT_ODER), ("Halle (Saale)", HALLE_SAALE)])
def test_a_place_name_that_ends_with_a_bracket(db, name, pos):
    a, b, c = _lib(db, [(2019, 6, 1), (2012, 1, 1), (2019, 6, 1)])
    _at(db, a, pos)
    _at(db, b, pos)
    _face(db, a, _person(db, "Mom"), "happy")
    assert search.place_suggestion(name, set()) == name  # what the search box offers
    assert _ids(db, name) == {a, b}
    for text in (f"Mom {name}", f"Mom in {name}", f"{name} Mom", f"Mom smiling {name}", f"{name} 2019",
                 f"Mom ({name})", f"Mom from {name} (2019)"):
        assert _ids(db, text) == {a}, text


def test_a_place_name_that_starts_with_an_apostrophe(db):
    a, _ = _lib(db, [(2019, 6, 1), (2019, 6, 1)])
    _at(db, a, EWA_BEACH)
    name = places.town_name(places.place_at(*EWA_BEACH))
    assert not name[0].isalnum() and _ids(db, name) == {a} and _ids(db, f"2019 {name}") == {a}


def test_punctuation_around_a_date(db):
    a, b = _lib(db, [(2019, 12, 5), (2012, 12, 5)])
    mom = _person(db, "Mom")
    _face(db, a, mom)
    _face(db, b, mom)
    for text in ("Dec. 2019", "Mom Dec. 2019", "Mom (2019)", "Mom (Dec. 2019)", "Mom - 2019", "(2019) Mom",
                 "Mom(2019)", "Mom (from 2019)"):
        assert _ids(db, text) == {a}, text


def test_only_punctuation_next_to_the_cut_is_dropped(db):
    a, b = _lib(db, [(2019, 12, 5), (2019, 12, 5)])
    _face(db, a, _person(db, "Anna - Maria"))
    _face(db, b, _person(db, "\U0001f600"))
    assert _ids(db, "Anna - Maria 2019") == {a}
    assert _ids(db, "\U0001f600 2019") == {b} and _ids(db, "2019 \U0001f600") == {b}  # a name, not punctuation


def test_from_before_a_date(db):
    a, b, c = _lib(db, [(1999, 6, 5), (2012, 6, 5), (1999, 1, 5)])
    mom = _person(db, "Mom")
    _face(db, a, mom, "happy")
    _face(db, b, mom)
    for text in ("Mom from 1999", "Mom from 1998 to 1999", "smiling from 1999", "photos from june 1999",
                 "Mom in 1999", "from june, 1999"):
        assert _ids(db, text) == {a}, text
    for text in ("from 1999", "photos from 1999", "photos in 1999"):
        assert _ids(db, text) == {a, c}, text
    _tag(db, a, ["old photos"])
    assert _ids(db, "photos from 1999") == _ids(db, "photos in 1999") == {a, c}  # not the tag


def test_from_stays_in_a_name_and_before_a_person_called_june(db):
    a, b = _lib(db, [(2019, 6, 5), (2019, 6, 5)])
    _face(db, a, _person(db, "Kids From"))
    _face(db, b, _person(db, "June"))
    assert _ids(db, "Kids From 2019") == {a}
    assert search._take_dates("Mom from June 2019", {"june"})[0] == "Mom from June"


# ---- #26, #29: separators inside quotes and names --------------------------------------------------------------------
def test_quoted_texts_joined_by_and(db):
    a, b, c = _lib(db, [None] * 3)
    _tag(db, a, ["red sweater", "blue hat", "salt and pepper"])
    _tag(db, b, ["red sweater"])
    _face(db, a, _person(db, "Mom"))
    for sep in (", ", " and ", " & ", " + ", "; ", "&"):
        assert _ids(db, f'"red sweater"{sep}"blue hat"') == {a}, sep
    assert _ids(db, "“red sweater” and “blue hat”") == {a}
    assert _ids(db, 'Mom and "salt and pepper"') == _ids(db, '"salt and pepper" and Mom') == {a}


def test_a_look_for_text_with_a_separator_can_be_shown(db):
    a, b = _lib(db, [None] * 2)
    for text in ("cat; dog", 'say “hi” and wave', 'a "b" and "c"'):
        db.ai_save_answers(db.ai_search_id(text, create=True), [(a, "fp0", True, "m"), (b, "fp1", False, "m")])
        assert _ids(db, search.quote(text)) == {a}, text


def test_inch_marks_are_not_quotes(db):
    a, b = _lib(db, [None] * 2)
    _tag(db, a, ['6" ruler', '8" board'])
    _tag(db, b, ['6" ruler'])
    assert _ids(db, '6" ruler and 8" board') == {a} and _ids(db, '6" ruler, "8" board"') == {a}
    assert _ids(db, '“6" ruler”') == _ids(db, '"6" ruler"') == {a, b}


def test_a_name_with_a_comma(db):
    a, b = _lib(db, [None] * 2)
    mom = _person(db, "Mom")
    _face(db, a, _person(db, "Smith, Jane"))
    _face(db, a, mom)
    _face(db, b, _person(db, "Bob Smith"))
    _face(db, b, _person(db, "Jane Doe"))
    _face(db, b, mom)
    for text in ("Smith, Jane", "smith,  jane", "Mom, Smith, Jane", "Smith, Jane and Mom", "Mom & Smith, Jane; Mom"):
        assert _ids(db, text) == {a}, text
    assert _ids(db, "Jane, Smith") == {a, b}
    assert search._groups("Smith, Jane smiling", lambda g: False, ["smith, jane"]) == ["Smith", "Jane smiling"]
    assert search._groups('"x, Smith, Jane"', lambda g: False, ["smith, jane"]) == ['"x, Smith, Jane"']


# ---- #28: an expression word in someone's full name ------------------------------------------------------------------
def test_an_expression_word_inside_a_full_name(db):
    a, b, c = _lib(db, [(2019, 6, 5), (2012, 6, 5), (2019, 6, 5)])
    max_ = _person(db, "Mad Max")
    _face(db, a, max_, "happy")
    _face(db, b, max_, "angry")
    _face(db, c, _person(db, "Max Brown"), "happy")
    _at(db, a, PARIS)
    for text in ("Mad Max smiling", "smiling mad max", "photos of Mad Max smiling", "Mad Max smiling Paris",
                 "Mad Max smiling in Paris from 2019"):
        assert _ids(db, text) == {a}, text
    assert _ids(db, "Mad Max angry") == {b} and _ids(db, "Mad Max") == {a, b}
    assert search.search(db, "Mad Max smiling", ["expression='angry'"]).photo_ids == set()  # the filters count too


def test_a_full_name_with_an_expression_still_says_that_a_place_lost(db):
    a, b = _lib(db, [None] * 2)
    _face(db, a, _person(db, "Paris"), "happy")
    _face(db, a, _person(db, "New York"), "happy")
    _at(db, b, (40.758, -73.9855))
    r = _find(db, "New York smiling")
    assert r.photo_ids == {a} and "is taken as a person" in r.note


# ---- #27: a job that failed ------------------------------------------------------------------------------------------
def test_a_job_that_cannot_save_sends_nothing_more(qapp, db, stub, tmp_path, monkeypatch):
    ids = _photos(db, tmp_path, ["red"] * 30)
    _own(stub)
    stub.delay = 0.05
    monkeypatch.setattr(jobs, "SAVE_EVERY", 0)

    def full(self, results):
        raise OSError("disk full")

    monkeypatch.setattr(type(db), "ai_save_tags", full)
    ai = jobs.AIController()
    finished = []
    ai.finished.connect(lambda *a: finished.append(a))
    assert ai.start(jobs.Job("tag", ids))
    _wait(qapp, lambda: finished, 20)
    assert "disk full" in str(finished[0]) and not ai.running
    time.sleep(0.3)  # a request already under way may still arrive
    sent = len(stub.requests)
    time.sleep(0.5)
    assert len(stub.requests) == sent < len(ids)


# ---- names that look like something else ----------------------------------------------------------------------------
def test_a_saved_search_with_a_full_name_in_it_comes_first(db):
    _lib(db, [None] * 3)
    anna = _person(db, "Anna Smith")
    _face(db, 1, anna, expression="happy")
    assert _ids(db, "Anna Smith smiling") == {1}
    _tag(db, 2, ["anna smith smiling"])
    assert _ids(db, "Anna Smith smiling") == {2}


@pytest.mark.parametrize("name, texts", [("??", ("?? 2019", "2019 ??")), ("An", ("An 2019", "An from 2019"))])
def test_an_odd_name_beside_a_date_is_still_the_person(db, name, texts):
    _lib(db, [(2019, 6, 15)] * 2)
    _face(db, 1, _person(db, name))
    for text in texts:
        assert _ids(db, text) == {1}, text
