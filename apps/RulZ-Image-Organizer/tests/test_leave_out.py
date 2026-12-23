"""Leave out: the Photos filter that hides every photo of the people picked."""
import pytest
from test_audit_ui_pages import _library, window  # noqa: F401 - the window fixture

from rulz.search import search


def _ids(window):
    return {t.key for t in window.photos.grid.flat}


MOM = {i + 1 for i in range(30) if i % 2 == 0}
DAD = {i + 1 for i in range(30) if i % 3 == 0}
ALL = set(range(1, 31))


@pytest.fixture
def lib(window, tmp_path):  # noqa: F811
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    return window


def _leave_out(window, monkeypatch, pid):
    from rulz.ui import dialogs

    asked = []
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: asked.append(k) or pid)
    window.photos.leave_out_btn.click()
    return asked[0]


def test_search_leaves_people_out(lib):
    db = lib.db
    assert search(db, "", leave_out=[]).photo_ids is None
    assert search(db, "", leave_out=[1]).photo_ids == ALL - MOM
    assert search(db, "", leave_out=[1, 2]).photo_ids == ALL - MOM - DAD
    assert search(db, "Dad", leave_out=[1]).photo_ids == DAD - MOM
    r = search(db, "Mom, Dad", leave_out=[1])
    assert r.photo_ids == set() and "left out" in r.hint
    r = search(db, "nobody", leave_out=[1])  # the reason stays the real one
    assert r.photo_ids == set() and "No one named" in r.problem and not r.hint


def test_an_ignored_face_does_not_hide_its_photo(lib):
    lib.db.x("UPDATE faces SET ignored=1 WHERE person_id=1 AND photo_id=1")
    assert 1 in search(lib.db, "", leave_out=[1]).photo_ids


def test_pick_people_and_bring_them_back(lib, monkeypatch):
    ph = lib.photos
    assert _ids(lib) == ALL and ph.left_out_area.isHidden()
    _leave_out(lib, monkeypatch, 1)
    assert _ids(lib) == ALL - MOM and ph.filter_btn.text() == "Filters (1)" and not ph.left_out_area.isHidden()
    assert _leave_out(lib, monkeypatch, 2)["exclude"] == {1}  # Mom isn't offered twice
    assert _ids(lib) == ALL - MOM - DAD and ph.filter_btn.text() == "Filters (2)"
    lib.show_search("smiling")
    assert _ids(lib) == set()
    lib.show_search("")
    ph.left_out_row.itemAt(0).widget().click()  # Mom's chip
    assert _ids(lib) == ALL - DAD and ph.left_out_row.count() == 2
    _leave_out(lib, monkeypatch, None)  # cancelled
    assert _ids(lib) == ALL - DAD
    ph._clear_chips()
    assert _ids(lib) == ALL and ph.filter_btn.text() == "Filters" and ph.left_out_area.isHidden()


def test_no_people(lib):
    db, ph = lib.db, lib.photos
    db.x("INSERT INTO faces(photo_id,score) VALUES(2,0.9)")            # a face nobody named
    db.x("INSERT INTO faces(photo_id,score,ignored) VALUES(6,0.9,1)")  # marked "not a face"
    db.x("UPDATE photos SET faces_done=0 WHERE id=8")                  # not scanned yet
    db.x("UPDATE photos SET error='broken' WHERE id=12")
    none = ALL - MOM - DAD - {2, 8, 12}
    assert 6 in none and search(db, "", no_people=True).photo_ids == none
    r = search(db, "Mom", no_people=True)
    assert r.photo_ids == set() and "No people" in r.hint
    lib.data_changed()
    ph.no_people.click()
    assert _ids(lib) == none and ph.filter_btn.text() == "Filters (1)"
    ph.no_people.click()
    assert _ids(lib) == ALL
    ph.no_people.click()
    ph._clear_chips()
    assert _ids(lib) == ALL and not ph.no_people.isChecked()


def test_a_person_who_is_gone_is_no_longer_left_out(lib, monkeypatch):
    _leave_out(lib, monkeypatch, 2)
    lib.db.rename_person(2, "Tom & Co")
    lib.data_changed()
    assert lib.photos.left_out_row.itemAt(0).widget().text().startswith("Tom && Co")
    lib.db.merge_people([2], 1)
    lib.data_changed()
    assert lib.photos._left_out == [] and lib.photos.filter_btn.text() == "Filters" and _ids(lib) == ALL
