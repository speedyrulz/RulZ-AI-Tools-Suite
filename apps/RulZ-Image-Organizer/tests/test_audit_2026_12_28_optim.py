"""The speed audit of 2026-12-28: work that grew with the whole library though only a few things had changed. These
count listings, comparisons, decoded pictures and reads, not seconds."""
from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt

from rulz import clustering, scanner, xmp
from rulz.db import Database
from rulz.faces import DetectedFace, FaceAttrs
from rulz.ui import dialogs, people_page
from test_audit_speed import _count
from test_audit_ui_pages import _library, _wait, window  # noqa: F401 - a fixture
from test_clustering import _face, _library as _rows, _unit
from test_undo_gui import _tagger


class Clock:
    """Stands in for ``time`` in one module: stands still until a test moves it."""

    def __init__(self):
        self.now = 1000.0

    def perf_counter(self):
        return self.now

    monotonic = perf_counter

    @staticmethod
    def time():
        return time.time()


# ---- XMP sidecars --------------------------------------------------------------------------------------------------
def _listings(monkeypatch, clock, takes: float) -> list:
    """Every folder xmp.py lists. Each listing takes so many seconds of the clock."""
    listed, real = [], os.listdir

    def listdir(path):
        listed.append(path)
        clock.now += takes
        return real(path)

    monkeypatch.setattr(xmp, "time", clock)
    monkeypatch.setattr(xmp.os, "listdir", listdir)
    return listed


def _changed(folder, n: int):
    at = 10**18 + n * 10**9
    os.utime(folder, ns=(at, at))  # whatever the resolution of the folder's time


def test_sidecars_for_a_big_folder_do_not_list_it_for_each_photo(db, tmp_path, monkeypatch):
    folder = tmp_path / "phone"
    folder.mkdir()
    db.x("INSERT INTO folders(id, path) VALUES(1, ?)", (str(folder),))
    for i in range(600):
        path = folder / f"IMG_{i:04}.jpg"
        path.write_bytes(b"x")
        if i < 60:
            st = path.stat()
            db.x("INSERT INTO photos(folder_id, path, size, mtime, width, height, faces_done, favorite) "
                 "VALUES(1,?,?,?,100,100,1,1)", (str(path), st.st_size, st.st_mtime))
    clock = Clock()
    listed = _listings(monkeypatch, clock, takes=0.01)

    def progress(n, _total, _message):
        clock.now += 0.02
        _changed(folder, n + 1)

    res = xmp.write_sidecars(db, progress=progress)
    assert (res.written, res.total) == (60, 60) and len(list(folder.glob("*.xmp"))) == 60
    assert 1 < len(listed) <= 7  # (each photo: 60)


def test_a_picture_added_to_a_big_folder_is_seen_after_a_moment(tmp_path, monkeypatch):
    for i in range(501):
        (tmp_path / f"p{i}.jpg").touch()
    clock = Clock()
    listed = _listings(monkeypatch, clock, takes=30.0)  # however slow the drive is, the rest is 2 seconds
    folders = xmp._Folders()
    assert folders.stems(str(tmp_path))["p1"] == 1
    (tmp_path / "p1.png").touch()
    _changed(tmp_path, 1)
    clock.now += 1.9
    assert folders.stems(str(tmp_path))["p1"] == 1 and len(listed) == 1
    clock.now += 0.2
    assert folders.stems(str(tmp_path))["p1"] == 2 and len(listed) == 2
    clock.now += 100
    assert folders.stems(str(tmp_path))["p1"] == 2 and len(listed) == 2  # its time is the same: not listed again


def test_a_big_folder_that_went_away_is_noticed_at_once(tmp_path, monkeypatch):
    folder = tmp_path / "usb"
    folder.mkdir()
    for i in range(501):
        (folder / f"p{i}.jpg").touch()
    _listings(monkeypatch, Clock(), takes=1.0)
    folders = xmp._Folders()
    assert folders.stems(str(folder))["p1"] == 1
    folder.rename(tmp_path / "away")
    assert folders.stems(str(folder)) is None


# ---- grouping while a scan runs ------------------------------------------------------------------------------------
def _compared(monkeypatch) -> list[int]:
    """How many faces each look at the known people was for."""
    seen, real = [], clustering._best_single
    monkeypatch.setattr(clustering, "_best_single", lambda block, *a: seen.append(len(block)) or real(block, *a))
    return seen


def _like(rng, v, how):
    """A face that is ``how`` alike to ``v`` (both of length 1)."""
    v = _unit(v)
    other = rng.normal(size=len(v))
    other -= (other @ v) * v
    return how * v + np.sqrt(1 - how * how) * _unit(other)


def _found_later(db):
    """Mom; 40 strangers no pass can place and one face of Ann's; then what the scan finds after that pass: Mom twice,
    Ann once and one more stranger. (the newest face before, Ann's; the new ones)"""
    rng = np.random.default_rng(4)
    _rows(db, 60)
    mom, ann, *strangers = np.linalg.qr(rng.normal(size=(128, 43)))[0].T
    for i in range(3):
        _face(db, i + 1, _like(rng, mom, .9), db.create_person("Mom") if not i else 1, "user")
    for i, v in enumerate(strangers[:40]):
        _face(db, i + 4, v)
    older = _face(db, 44, _like(rng, ann, .9))
    new = [_face(db, 45 + i, v) for i, v in enumerate(
        (_like(rng, mom, .9), _like(rng, mom, .9), _like(rng, ann, .9), strangers[40]))]
    return older, new


def _people(db) -> dict[int, int | None]:
    return {r[0]: r[1] for r in db.q("SELECT id, person_id FROM faces ORDER BY id")}


def test_a_pass_over_the_new_faces_places_them_as_a_full_one_does(db, monkeypatch):
    since, new = _found_later(db)
    ann = since  # Ann's older face is the last one from before
    seen = _compared(monkeypatch)
    assert clustering.cluster(db, since=since) == {"assigned": 4, "new_people": 1}
    assert sum(seen) == 5  # the four new ones and Ann's older face
    got = _people(db)
    assert got[new[0]] == got[new[1]] == 1 and got[new[2]] == got[ann] not in (None, 1) and got[new[3]] is None
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE assigned_by='auto'")
    db.cleanup_people()
    seen.clear()
    clustering.cluster(db)
    assert sum(seen) == 45
    full = _people(db)
    assert {f: p == 1 for f, p in full.items()} == {f: p == 1 for f, p in got.items()}
    assert [f for f, p in full.items() if p is None] == [f for f, p in got.items() if p is None]


def test_an_older_face_that_is_someones_by_now_makes_no_new_group(db):
    """A new face that only looks like an older loose one: the older one goes to the person it is like by now."""
    rng = np.random.default_rng(6)
    _rows(db, 6)
    a, b = np.linalg.qr(rng.normal(size=(128, 2)))[0].T
    older = _face(db, 1, a + b)
    mom = db.create_person("Mom")
    for i in range(2):  # the user named someone since
        _face(db, 2 + i, a, mom, "user")
    new = _face(db, 5, b)
    assert clustering.cluster(db, since=older)["new_people"] == 0
    assert _people(db)[older] == mom and _people(db)[new] is None


def test_a_new_face_does_not_go_to_who_its_person_was_told_apart_from(db):
    """Five loose faces of someone who isn't Mom, as the user said. A new face of theirs is like none of the five enough
    to be compared for it, but like all of them together, and a little like Mom."""
    _rows(db, 10)
    axes = np.eye(128)
    mom, other = db.create_person("Mom"), db.create_person()
    for i in range(4):
        _face(db, i + 1, .8 * axes[0] + .6 * axes[10 + i], mom, "user")
    theirs = [_face(db, i + 5, .62 * axes[1] + .7846 * axes[20 + i], other, "auto") for i in range(5)]
    db.say_not_same(mom, other)
    db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE person_id=?", (other,))  # as a regroup does
    db.cleanup_people()
    assert clustering.cluster(db) == {"assigned": 0, "new_people": 0}
    new = _face(db, 10, .46 * axes[0] + .6 * axes[1] + .6545 * axes[30])
    assert clustering.cluster(db, since=theirs[-1]) == {"assigned": 0, "new_people": 0}
    assert _people(db)[new] is None


def test_a_pass_over_the_new_faces_settles_nothing(db, monkeypatch):
    since, _new = _found_later(db)
    clustering.cluster(db, since=since)
    assert clustering.cluster(db, since=since + 100) == {"assigned": 0, "new_people": 0}
    reads = _count(monkeypatch, db, "embeddings")
    clustering.cluster(db)  # the last one of a scan
    assert reads


def test_a_long_scan_looks_at_the_faces_nobody_could_place_now_and_then_only(db, tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    folder = tmp_path / "pics"
    folder.mkdir()
    for i in range(30):
        Image.new("RGB", (48, 36), (i * 8, 90, 20)).save(folder / f"p{i:02}.jpg")
    db.add_folder(str(folder))
    scanner.sync_files(db, lambda *a: None, lambda: False)
    db.x("INSERT INTO photos(id, folder_id, path, faces_done) VALUES(999, 1, 'mom.jpg', 1)")
    vecs = list(np.linalg.qr(rng.normal(size=(128, 61)))[0].T)
    _face(db, 999, vecs.pop(), db.create_person("Mom"), "user")
    for _ in range(30):
        _face(db, 999, vecs.pop())
    lock = threading.Lock()

    class Engine:
        def detect(self, _bgr):
            with lock:
                return [DetectedFace((.2, .2, .5, .5), .9, vecs.pop().astype(np.float32), FaceAttrs())]

    clock = Clock()
    since, real = [], clustering.cluster

    def cluster(*args, **kw):
        since.append(kw.get("since"))
        clock.now += 4.0  # what a pass takes
        return real(*args, **kw)

    def progress(*_a):
        clock.now += 10.0  # and a photo

    monkeypatch.setattr(scanner, "time", clock)
    monkeypatch.setattr(clustering, "cluster", cluster)
    seen = _compared(monkeypatch)
    assert scanner.process_pending(db, progress, lambda: None, lambda: False, Engine) == 30
    # A pass with every third photo (after more than 20 s). For 30 times as long as a full one took, only the new faces.
    assert sum(seen) == sum(33 + 3 * i for i in (0, 4, 8)) + 7 * 3  # (each of the ten a full one: 465)
    assert len(since) == 10 and [i for i, s in enumerate(since) if s is None] == [0, 4, 8]


def test_a_scan_ends_with_a_pass_over_all_faces(db, monkeypatch):
    calls = []
    monkeypatch.setattr(clustering, "cluster", lambda db_, **kw: calls.append(kw.get("since")))
    monkeypatch.setattr(scanner, "process_pending", lambda *a, **k: scanner._Grouping(db, 0).run(lambda: False) or 1)
    monkeypatch.setattr(scanner, "process_videos", lambda *a, **k: 1)
    scanner.full_scan(db, None, lambda *a: None, lambda: None, lambda: False)
    assert calls == [None, None, None]  # during the scan, after the photos, after the videos


# ---- the window ----------------------------------------------------------------------------------------------------
def _in_view(lst):
    """The rows of a list that can be seen, at least in part."""
    view = lst.viewport().rect()
    return [i for i in range(lst.count()) if lst.visualItemRect(lst.item(i)).intersects(view)]


def test_who_is_this_makes_the_pictures_of_the_rows_in_view_only(qapp, db, monkeypatch):
    _rows(db, 1)
    for i in range(300):
        _face(db, 1, np.eye(128)[i % 128], db.create_person(f"Person {i:03}"), "user")
    db.cleanup_people()
    made, real = [], dialogs.circle_pixmap
    monkeypatch.setattr(dialogs, "circle_pixmap", lambda path, size: made.append(path) or real(path, size))
    dlg = dialogs.PersonPicker(None, db)
    dlg.show()
    placeholder = dlg._placeholder.cacheKey()

    def settled():
        _wait(qapp, lambda: not dlg._icon_timer.isActive())
        rows = _in_view(dlg.list)
        people = [i for i in rows if dlg.list.item(i).data(Qt.UserRole) != dlg.NEW]
        assert people and all(dlg.list.item(i).icon().cacheKey() != placeholder for i in people)
        return rows

    first = settled()
    assert first[0] == 0 and 1 < len(made) < 50  # (not 300)
    dlg.list.scrollToBottom()
    last = settled()
    assert last[-1] == 300 and first[-1] < last[0]
    dlg.search.setText("person 1")
    assert len(settled()) > 1
    dlg.search.setText("n 299")
    assert settled() == [0, 1]  # a list shorter than the window: "Add new person" and the one
    dlg.search.setText("")
    dlg.resize(dlg.width(), dlg.height() + 400)
    assert len(settled()) > len(first)
    assert len(made) < 100
    dlg.reject()


def _suggest_page(window, monkeypatch, suggestions):  # noqa: F811
    monkeypatch.setattr(people_page.clustering, "suggestions", suggestions)
    page = window.people.detail
    window.navigate(window.PEOPLE)
    window.people.open_person(1, page.TAB_SUGGEST)
    return page


def _loose_faces(window, tmp_path) -> list[int]:  # noqa: F811
    _library(window, tmp_path)
    ids = [window.db.x("INSERT INTO faces(photo_id,attrs_done,body_done,score) VALUES(?,1,1,0.9)", (i,)).lastrowid
           for i in (1, 2, 3)]
    window.data_changed()
    return ids


def _keys(grid):
    return [t.key for t in grid.flat]


def test_suggestions_are_worked_out_off_the_window_thread(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    ids = _loose_faces(window, tmp_path)
    go, threads = threading.Event(), []

    def suggestions(_db, _person):
        threads.append(threading.get_ident())
        assert go.wait(30)
        return [(f, .5) for f in ids]

    page = _suggest_page(window, monkeypatch, suggestions)
    try:
        assert not page.suggest.flat and page.suggest.empty_title == "Looking for faces…"
        page.refresh()  # the same question is not asked twice
    finally:
        go.set()
    _wait(qapp, lambda: page.suggest.flat)
    assert _keys(page.suggest) == ids and page.tabs.buttons[page.TAB_SUGGEST].text() == "Review suggestions (3)"
    assert len(threads) == 1 and threads[0] != threading.get_ident()
    page._tab_changed(page.TAB_PHOTOS)
    page._tab_changed(page.TAB_SUGGEST)
    assert _keys(page.suggest) == ids and len(threads) == 1


def test_an_answer_is_not_undone_by_suggestions_on_their_way(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    ids = _loose_faces(window, tmp_path)
    gates = [threading.Event() for _ in range(3)]
    gates[0].set()
    asked = []

    def suggestions(db, person):
        n = len(asked)
        asked.append(person)
        no = {r[0] for r in db.q("SELECT face_id FROM rejections WHERE person_id=?", (person,))}
        assert gates[n].wait(30)
        return [(f, .5) for f in ids if f not in no]

    page = _suggest_page(window, monkeypatch, suggestions)
    try:
        _wait(qapp, lambda: page.suggest.flat)
        window.data_changed()  # something else changed: asked again, and the tiles stay until the answer is in
        _wait(qapp, lambda: len(asked) == 2)
        assert _keys(page.suggest) == ids
        page.suggest.selected = {ids[0]}
        page._reject_suggestions()  # "No, not them"
        assert _keys(page.suggest) == ids[1:] and not page.suggest.selected
        gates[1].set()  # the answer from before the No: it still has that face
        _wait(qapp, lambda: len(asked) == 3)
        for _ in range(20):
            qapp.processEvents()
        assert _keys(page.suggest) == ids[1:]
    finally:
        for gate in gates:
            gate.set()
    _wait(qapp, lambda: page._sug_asked is None)
    assert _keys(page.suggest) == ids[1:]


def test_suggestions_that_come_in_on_another_tab_are_only_counted_when_nothing_changed(
        qapp, window, tmp_path, monkeypatch):  # noqa: F811
    ids = _loose_faces(window, tmp_path)
    go = threading.Event()

    def suggestions(_db, _person):
        assert go.wait(30)
        return [(f, .5) for f in ids]

    page = _suggest_page(window, monkeypatch, suggestions)
    try:
        page.tabs.buttons[page.TAB_FACES].click()
        window.data_changed()
    finally:
        go.set()
    _wait(qapp, lambda: page._sug_asked is None)
    tab = page.tabs.buttons[page.TAB_SUGGEST]
    assert tab.text() == "Review suggestions"  # it isn't known how many there are now
    tab.click()
    page.tabs.buttons[page.TAB_FACES].click()
    _wait(qapp, lambda: page._sug_asked is None)
    assert tab.text() == "Review suggestions (3)"


def test_a_busy_library_leaves_the_suggestions_to_be_asked_for_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    ids = _loose_faces(window, tmp_path)
    asked = []

    def suggestions(_db, _person):
        asked.append(1)
        if len(asked) == 1:
            raise OSError("busy")
        return [(ids[0], .5)]

    page = _suggest_page(window, monkeypatch, suggestions)
    _wait(qapp, lambda: page._sug_asked is None)
    assert not page.suggest.flat and page.suggest.empty_title == "Couldn't look for faces"
    page.tabs.buttons[page.TAB_SUGGEST].click()
    _wait(qapp, lambda: page.suggest.flat)
    assert _keys(page.suggest) == ids[:1]


def test_a_refresh_during_a_scan_makes_only_the_changed_photos_anew(qapp, window, tmp_path):  # noqa: F811
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.data_changed()
    before = {t.key: t for t in window.photos.grid.flat}
    other = Database()  # the scanner's connection
    other.x("UPDATE photos SET taken_at=taken_at+1, width=4000 WHERE id=7")
    other.x("DELETE FROM photos WHERE id=9")
    other.x("INSERT INTO photos(id,folder_id,path,size,mtime,taken_at,faces_done) VALUES(99,1,'new.jpg',1,1,9e8,1)")
    other.close()
    window._schedule_refresh()
    window._scheduled_refresh()
    after = {t.key: t for t in window.photos.grid.flat}
    assert set(after) == set(before) - {9} | {99} and after[7].data.width == 4000
    assert {k for k in after if after[k] is not before.get(k)} == {7, 99}
    assert all(t.data is before[k].data for k, t in after.items() if k not in (7, 99))
    assert [t.data for t in window.photos.grid.flat] == window.db.photos()
    assert set(window.photos._cache_tiles) == set(after)  # nothing of the photo that went is kept


def test_a_favourite_taken_back_by_undo_shows_as_it_is(qapp, window, tmp_path):  # noqa: F811
    """The heart is put on the kept photo without reading it again; after the undo its row is as it was when read."""
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.data_changed()

    def fav():
        return next((t.fav, t.data.favorite) for t in window.photos.grid.flat if t.key == 3)

    window.toggle_favorites([3])
    assert fav() == (True, True)
    window.undo()
    window.photos.refresh()
    assert fav() == (False, False)


def test_edits_that_touch_no_photo_do_not_read_the_photos_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    from rulz.ui import ai_panel, import_names

    _library(window, tmp_path)
    window.photos.refresh()
    reads = _count(monkeypatch, window.db, "photos")
    names = iter(("Wedding", "Our wedding"))
    monkeypatch.setattr(dialogs, "ask_album_name", lambda *a, **k: next(names))
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    albums = window.albums
    window.navigate(window.ALBUMS)

    def unread():
        window.photos.refresh()
        return not reads

    albums.overview.new_album()
    assert unread()
    album = window.db.album_by_name("Wedding").id
    window.db.add_to_album(album, [1, 2, 3])
    window.data_changed(photos=False)
    albums.open_album(album)
    albums.detail.rename(album)
    assert window.db.album(album).name == "Our wedding" and unread()
    albums.detail.grid.selected = {2}
    albums.detail._use_as_cover()
    assert window.db.album(album).cover_photo_id == 2 and unread()
    albums.detail.grid.selected = {2, 3}
    albums.detail._remove_selected()
    assert window.db.album_photo_ids(album) == {1} and unread()
    albums.detail.delete(album)
    assert window.db.album(album) is None and unread()

    window.library.ai_card._clear()
    assert unread()
    window.db.ai_search_id("a dog", create=True)
    dlg = ai_panel.AIJobDialog(window, window, "look")
    dlg.saved_list.setCurrentRow(0)
    dlg._forget()
    assert not window.db.ai_searches() and unread()
    done = SimpleNamespace(names=1, faces=1)
    monkeypatch.setattr(import_names.core, "apply_names", lambda db, *a: db.x("UPDATE people SET name='Ma'") and done)
    monkeypatch.setattr(import_names, "result_text", lambda _done: "")
    import_names.import_found(window, window, None, {}, False)
    assert window.db.person_by_name("Ma") and unread()
    window.db.x("UPDATE photos SET width=1 WHERE id=1")
    window.data_changed()
    window.photos.refresh()
    assert len(reads) == 1


def test_a_face_drawn_by_hand_does_not_read_the_photos_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    viewer, _found, _shown, _loads, tag = _tagger(window, tmp_path, monkeypatch)
    viewer.ctx.data_changed = window.data_changed
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: 1)
    window.photos.refresh()
    reads = _count(monkeypatch, window.db, "photos")
    tag()
    assert viewer.changed and window.db.one("SELECT COUNT(*) FROM faces WHERE manual=1 AND person_id=1")[0] == 1
    window.photos.refresh()
    assert not reads
