"""Work that was done for nothing, or over and over: these count queries, decodes and leftover objects (not seconds)."""
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QTimer

from ai_stub import StubAI
from rulz import clustering, config, duplicates, imaging, recycle, scanner, search, video
from rulz.ai import client
from rulz.db import Database
from test_ai import _own, _photos
from test_audit_ui_pages import _library, _wait, window  # noqa: F401 - a fixture
from test_clustering import _face, _library as _rows, _unit


def _count(monkeypatch, owner, name):
    """Counts the calls of ``owner.name`` (which still does its work)."""
    calls, real = [], getattr(owner, name)

    def counted(*args, **kw):
        calls.append(args)
        return real(*args, **kw)

    monkeypatch.setattr(owner, name, counted)
    return calls


def _nothing(*_a):
    pass


def _never():
    return False


# ---- library ------------------------------------------------------------------------------------------------------
def test_deleting_people_does_not_read_every_rejection(db):
    plan = " ".join(r["detail"] for r in db.q("EXPLAIN QUERY PLAN DELETE FROM rejections WHERE person_id=1"))
    assert "SCAN" not in plan and "ix_rejections_person" in plan


def test_an_older_library_gets_the_rejections_index(data_dir):
    d = Database()
    d.x("DROP INDEX ix_rejections_person")
    d.close()
    d = Database()
    assert d.one("SELECT 1 FROM sqlite_master WHERE name='ix_rejections_person'")
    d.close()


def test_people_are_counted_from_the_index_that_has_them_together(db):
    seen = []
    db.conn.set_trace_callback(seen.append)
    db.people(include_hidden=True)
    db.conn.set_trace_callback(None)
    plan = " ".join(r["detail"] for r in db.q("EXPLAIN QUERY PLAN " + seen[-1]))
    assert "ix_faces_person_ignored_photo" in plan and "FOR GROUP BY" not in plan


def test_merging_many_groups_keeps_rejections_right(db):
    _rows(db, 6)
    db.x("INSERT INTO people(id, name) VALUES(1,'Mom'),(2,NULL),(3,NULL),(4,'Dad')")
    f = [_face(db, i + 1, np.eye(128)[i], person, "auto") for i, person in enumerate((1, 2, 3, 4, None, None))]
    # f[1] was rejected from group 3, and f[4] from group 2; both now speak of Mom. f[1] will be Mom's: contradiction.
    db.conn.executemany("INSERT INTO rejections VALUES(?,?)", [(f[1], 3), (f[4], 2), (f[5], 4)])
    db.merge_people([2, 1, 3], 1)
    assert {r[0] for r in db.q("SELECT id FROM faces WHERE person_id=1")} == set(f[:3])
    assert db.rejected_pairs() == {(f[4], 1), (f[5], 4)}
    assert [tuple(r) for r in db.q("SELECT id, merged FROM people ORDER BY id")] == [(1, 1), (4, 0)]
    db.merge_people([4], 4)  # with nobody else: not a merge
    assert db.one("SELECT merged FROM people WHERE id=4")[0] == 0


def test_an_album_is_found_by_name_without_reading_them_all(db, monkeypatch):
    a, b = db.create_album("Été 2019"), db.create_album("Other")
    monkeypatch.setattr(db, "albums", None)
    assert db.album_by_name("éTÉ 2019").id == a and db.album_by_name("other").id == b
    assert db.album_by_name("none") is None and db.album_by_name(" ") is None


def test_repairing_nobodys_profile_photo_changes_nothing(db):
    _rows(db, 1)
    db.x("INSERT INTO people(id, name) VALUES(1,'Mom')")
    f = _face(db, 1, np.eye(128)[0], 1, "auto")
    db._repair_covers(set())
    assert db.one("SELECT cover_face_id FROM people")[0] is None
    db._repair_covers(None)
    assert db.one("SELECT cover_face_id FROM people")[0] == f


# ---- scanning -----------------------------------------------------------------------------------------------------
def test_grouping_rests_until_something_it_goes_by_changes(db, monkeypatch):
    _rows(db, 8)
    e = np.eye(128)
    mom = [_face(db, i + 1, e[0]) for i in range(3)]
    alone = _face(db, 4, e[1])
    assert clustering.cluster(db)["new_people"] == 1
    clustering.cluster(db)  # finds nothing left to do
    reads = _count(monkeypatch, db, "embeddings")

    def works():
        reads.clear()
        clustering.cluster(db)
        first = bool(reads)
        clustering.cluster(db)  # (one that changed nothing settles it; one that did needs one more)
        reads.clear()
        clustering.cluster(db)
        assert not reads
        return first

    assert not works()
    person = db.one("SELECT person_id FROM faces WHERE id=?", (mom[0],))[0]
    db.unassign_faces([mom[0]])
    assert works()
    db.x("INSERT INTO rejections VALUES(?,?)", (alone, person))
    assert works()
    db.ignore_faces([mom[1]])
    assert works()
    late = _face(db, 5, e[1])
    assert works()  # the new face finds its twin
    assert db.one("SELECT person_id FROM faces WHERE id=?", (late,))[0] is not None
    reads.clear()
    clustering.cluster(db, threshold=0.77)
    assert reads
    reads.clear()
    clustering.regroup(db)
    assert reads


def test_an_edit_during_grouping_is_not_missed(db, monkeypatch):
    _rows(db, 3)
    a = _face(db, 1, np.eye(128)[0])
    real = db.cleanup_people

    def cleanup():  # the user puts the face to someone while the pass runs
        real()
        db.x("INSERT OR IGNORE INTO people(id, name) VALUES(9,'Mom')")
        db.x("UPDATE faces SET person_id=9, assigned_by='user' WHERE id=?", (a,))

    monkeypatch.setattr(db, "cleanup_people", cleanup)
    clustering.cluster(db)
    monkeypatch.setattr(db, "cleanup_people", real)
    reads = _count(monkeypatch, db, "embeddings")
    clustering.cluster(db)
    assert reads


def test_suggestions_do_not_depend_on_the_block_size(db, monkeypatch):
    rng = np.random.default_rng(3)
    _rows(db, 60)
    db.x("INSERT INTO people(id, name) VALUES(1,'Mom')")
    base = _unit(rng.normal(size=128))
    for i in range(60):
        _face(db, i + 1, base + rng.normal(size=128) * rng.uniform(0, .25), *((1, "user") if i < 5 else ()))
    whole = clustering.suggestions(db, 1)
    monkeypatch.setattr(clustering, "SUGGEST_CHUNK", 7)
    parts = clustering.suggestions(db, 1)
    assert whole and [f for f, _ in whole] == [f for f, _ in parts]
    assert np.allclose([s for _, s in whole], [s for _, s in parts], atol=1e-5)


def test_a_folder_that_is_away_costs_no_reads_and_no_models(db, tmp_path, monkeypatch):
    folder = tmp_path / "usb"
    folder.mkdir()
    for i in range(3):
        Image.new("RGB", (64, 48), (i * 40, 90, 160)).save(folder / f"{i}.jpg")
    db.add_folder(str(folder))
    scanner.sync_files(db, _nothing, _never)
    first = db.one("SELECT MIN(id) FROM photos")[0]
    db.x("UPDATE photos SET faces_done=1 WHERE id=?", (first,))
    db.x("INSERT INTO faces(photo_id, x, y, w, h, score, attrs_done, body_done) VALUES(?,.1,.1,.2,.2,.9,0,0)", (first,))
    folder.rename(tmp_path / "gone")
    loads = _count(monkeypatch, imaging, "load")

    def models():
        raise AssertionError("the models were loaded")

    assert scanner.process_pending(db, _nothing, _nothing, _never, engine_factory=models) == 0
    assert scanner.backfill_attributes(db, models, _nothing, _nothing, _never) == 0
    assert not loads
    assert db.one("SELECT COUNT(*) FROM photos WHERE faces_done=0")[0] == 2  # they still wait
    (tmp_path / "gone").rename(folder)
    with pytest.raises(AssertionError, match="models"):
        scanner.backfill_attributes(db, models, _nothing, _nothing, _never)


def test_a_passer_by_in_a_video_is_not_carried_to_its_end():
    def seen(px, looks):
        return video.Appearance(SimpleNamespace(px=px, sharp=1e9, box=(0, 0, 1, 1)), 0, 0, looks)

    t = video.Tracker(0.4)
    small, twice, big = seen(1, 1), seen(1, 2), seen(video.ONE_LOOK_PX, 1)
    t.open = [small, twice, big]
    t.add(video.GAP_MS + 1, [])
    assert t.done == [twice, big] and not t.open
    assert t.finish() == [twice, big]


# ---- search -------------------------------------------------------------------------------------------------------
def test_a_search_makes_patterns_only_for_names_that_can_be_in_it(db, monkeypatch):
    _rows(db, 600)
    db.conn.executemany("INSERT INTO people(id, name) VALUES(?,?)",
                        [(i + 1, f"First{i} Last{i}") for i in range(598)] + [(599, "Zoë Müller"), (600, "Mary June")])
    db.conn.executemany("INSERT INTO faces(photo_id, person_id, score) VALUES(?,?,.9)",
                        [(i + 1, i + 1) for i in range(600)])
    made = _count(monkeypatch, re, "compile")
    monkeypatch.setattr(db, "people", lambda **_: pytest.fail("counted every face, for names only"))
    search.search(db, "dog, cat")
    assert len(made) < 60, len(made)
    ids = lambda text: search.search(db, text).photo_ids  # noqa: E731
    assert ids("zoë müller") == {599} and ids("ZOË MÜLLER") == {599}
    assert ids("mary  june") == {600} and ids("First7 Last7") == {8}
    texts = ["mary june 2019", "First7 Last7 smiling", "zoë müller, dog", "last7", "first1 last1, mary june"]
    fast = [search.search(db, t).photo_ids for t in texts]
    monkeypatch.setattr(search, "_maybe_in", lambda text, names: list(names))
    assert fast == [search.search(db, t).photo_ids for t in texts]


def test_a_search_asks_each_question_about_the_library_once(db, monkeypatch):
    _rows(db, 4)
    db.conn.executemany("INSERT INTO ai_tags(photo_id, tags, fp) VALUES(?,?,NULL)", [(1, "| dog |"), (2, "| cat |")])
    asked = _count(monkeypatch, db, "ai_tag_matches")
    faces = _count(monkeypatch, db, "search_faces")
    search.search(db, "dog, cat, zzz", ["expression='happy'"])
    words = [a[0] for a in asked]
    assert words and len(words) == len(set(words)), words
    conds = [repr(a) for a in faces]
    assert len(conds) == len(set(conds)), conds


# ---- duplicates ---------------------------------------------------------------------------------------------------
def _finder(phash, dhash, sizes=None):
    n = len(phash)
    f = duplicates._Finder(None, _never, recycle.Bins())
    f.rows = [dict(id=i, path=f"p{i}", size=1, mtime=1, fp="", phash=int(phash[i]), dhash=int(dhash[i]),
                   width=(sizes or [4])[i % len(sizes or [4])], height=3, meta_done=1) for i in range(n)]
    f.ok = lambda r: f.usable.setdefault(r["id"], (1, r["id"] + 1)) is not None
    f.bins.problem = lambda path: ""
    return f


def _groups(f):
    return [[m.id for m in g.members] for g in f.alike()]


@pytest.mark.parametrize("seed", range(3))
def test_look_alikes_are_the_same_with_and_without_the_bands(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    n = 1500
    bits = rng.random((n, 64)) < .5
    bits[n // 2:] = bits[rng.integers(0, n // 8, n - n // 2)] ^ (rng.random((n - n // 2, 64)) < .04)  # near copies
    other = bits ^ (rng.random((n, 64)) < .03)
    weights = np.uint64(1) << np.arange(64, dtype=np.uint64)
    ph, dh = ((b * weights).sum(1, dtype=np.uint64).view(np.int64) for b in (bits, other))
    dismissed = [(int(a), int(b)) for a, b in rng.integers(0, n, (4000, 2))]

    def groups():
        f = _finder(ph, dh, [4, 4, 4, 5])
        for a, b in dismissed:
            f.dismissed.setdefault(a, set()).add(b)
            f.dismissed.setdefault(b, set()).add(a)
        return _groups(f)

    used = _count(monkeypatch, duplicates._Finder, "_alike_from")
    banded = groups()
    assert used and len(banded) > 50
    monkeypatch.setattr(duplicates, "_close_pairs", lambda *a: None)
    assert banded == groups()


def test_thousands_of_equal_pictures_are_compared_in_blocks():
    n = 3000
    z = np.zeros(n, np.uint64)
    assert duplicates._close_pairs(z, z, np.zeros(n), _nothing) is None  # n*n/2 pairs would not fit in memory
    assert _groups(_finder(np.zeros(n), np.zeros(n))) == [list(range(n))]


def test_every_pair_is_named_once_and_in_order():
    ph = np.array([0, 1, 0, 1 << 63, 0b11111], np.uint64)
    i, j = duplicates._close_pairs(ph, np.zeros(5, np.uint64), np.zeros(5), _nothing)
    assert list(zip(i.tolist(), j.tolist())) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (1, 4), (2, 3)]


# ---- files and AI -------------------------------------------------------------------------------------------------
@pytest.fixture
def stub():
    s = StubAI()
    yield s
    s.close()


def test_several_things_to_look_for_prepare_each_photo_once(qapp, db, data_dir, tmp_path, stub, monkeypatch):
    from rulz.ai.jobs import AIController, Job

    ids = _photos(db, tmp_path, ["red", "blue", "green", "red"])
    _own(stub)
    encoded = _count(monkeypatch, client, "encode_photo")
    ai = AIController()
    ai.start(Job("look", photo_ids=ids, queries=["red", "blue", "green"]))
    _wait(qapp, lambda: not ai.running, 60)
    assert len(stub.requests) == 12 and len(encoded) == 4
    for colour, want in (("red", {ids[0], ids[3]}), ("blue", {ids[1]}), ("green", {ids[2]})):
        assert db.ai_answered(db.ai_search_id(colour))[0] == want


def test_the_next_photo_is_prepared_while_the_server_is_busy(qapp, db, data_dir, tmp_path, stub, monkeypatch):
    from rulz.ai.jobs import AIController, Job

    ids = _photos(db, tmp_path, ["red", "blue", "green"])
    _own(stub)
    encoded = _count(monkeypatch, client, "encode_photo")
    second_ready, busy, most = [], [], []
    lock = threading.Lock()

    def reply(_body, _colour, _text):
        with lock:
            busy.append(1)
            most.append(len(busy))
        if not second_ready:  # the first request: does the second photo get ready meanwhile?
            end = time.monotonic() + 10
            while len(encoded) < 2 and time.monotonic() < end:
                time.sleep(0.01)
            second_ready.append(len(encoded) >= 2)
        with lock:
            busy.pop()
        return "YES"

    stub.reply = reply
    ai = AIController()
    ai.start(Job("look", photo_ids=ids, queries=["red"]))
    _wait(qapp, lambda: not ai.running, 60)
    assert second_ready == [True] and max(most) == 1
    assert len(db.ai_answered(db.ai_search_id("red"))[0]) == 3


def test_certificates_are_loaded_only_for_a_request():
    import subprocess
    import sys

    code = ("import ssl; n=[]; real=ssl.SSLContext.load_default_certs\n"
            "ssl.SSLContext.load_default_certs=lambda *a, **k: (n.append(1), real(*a, **k))\n"
            "from rulz.ai import client; assert not n; assert client._opener('http://127.0.0.1:1') is "
            "client._opener('http://localhost:1')")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, cwd=config.resource_path())


# ---- window -------------------------------------------------------------------------------------------------------
def _flush(qapp):
    qapp.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _close_popups(qapp, times=1):
    """Closes the menu or dialog that opens next, from inside its own event loop."""
    left = [times]

    def close():
        w = qapp.activePopupWidget() or qapp.activeModalWidget()
        if w is None:
            QTimer.singleShot(10, close)
            return
        w.close()
        left[0] -= 1
        if left[0]:
            QTimer.singleShot(10, close)

    QTimer.singleShot(10, close)


def test_a_right_click_menu_is_gone_when_it_closes(qapp, window, tmp_path):  # noqa: F811
    from PySide6.QtWidgets import QMenu

    _library(window, tmp_path)
    window.data_changed()
    page = window.photos
    page.refresh()
    page.grid.select_all()
    before = len(page.findChildren(QMenu))
    for _ in range(3):
        _close_popups(qapp)
        page._menu(page.grid.flat[0], QPoint(5, 5))
    _flush(qapp)
    assert len(page.findChildren(QMenu)) == before


def test_no_other_menu_or_dialog_is_kept():
    """Every one goes through show_menu() or run(), which delete it."""
    import ast

    root = config.resource_path("rulz", "ui")
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "exec":
                at = (path.name, ast.unparse(node.func.value))
                assert at in {("common.py", "menu"), ("dialogs.py", "dlg"), ("dragout.py", "drag"),
                              ("player.py", "loop"), ("main_window.py", "dlg")}, at


def test_closed_dialogs_are_deleted(qapp, window, tmp_path):  # noqa: F811
    from rulz.ui import ai_panel, dialogs

    _library(window, tmp_path)
    window.data_changed()
    mom = window.db.person(1)
    for _ in range(2):
        _close_popups(qapp)
        assert dialogs.ask_training_export(window, window.db, mom) is None
        _close_popups(qapp)
        assert dialogs.pick_person(window, window.db) is None
        dlg = ai_panel.AIJobDialog(window, window, "look", shown=[1, 2, 3])
        _close_popups(qapp)
        assert not dlg.exec()
    _flush(qapp)
    assert not [w for w in window.findChildren(dialogs.QDialog)
                if isinstance(w, (dialogs.TrainingExportDialog, dialogs.PersonPicker, ai_panel.AIJobDialog))]


def test_a_favourite_does_not_read_the_whole_library_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    _library(window, tmp_path)
    window.data_changed()
    window.photos.refresh()
    reads = _count(monkeypatch, window.db, "photos")

    def fav(pid):
        return next(t.fav for t in window.photos.grid.flat if t.key == pid)

    window.toggle_favorites([3])
    assert fav(3) and not fav(4) and not reads
    window.toggle_favorites([3])
    assert not fav(3) and not reads
    window.data_version += 1  # the scanner found something: what is kept is not good any more
    window.toggle_favorites([4])
    window.photos.refresh()
    assert fav(4) and reads
    reads.clear()
    window.undo()
    window.photos.refresh()
    assert not fav(4) and reads


def test_ai_answers_do_not_read_the_whole_library_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    _library(window, tmp_path)
    window.data_changed()
    window.photos.refresh()
    reads = _count(monkeypatch, window.db, "photos")
    window._ai_saved()
    window.photos.refresh()
    assert not reads
    window.db.x("UPDATE photos SET width=1 WHERE id=1")
    window.data_version += 1
    window._ai_saved()
    window.photos.refresh()
    assert len(reads) == 1


def test_a_scan_that_found_nothing_new_does_not_read_the_photos_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.data_changed()
    reads = _count(monkeypatch, window.db, "photos")

    def after_scan():
        reads.clear()
        window._schedule_refresh()
        window._scheduled_refresh()
        assert [t.data for t in window.photos.grid.flat] == Database.photos(window.db)
        return len(reads)

    other = Database()  # the scanner's connection
    other.cleanup_people()  # gives everyone a profile photo; the next one finds nothing to do
    assert after_scan() == 1
    other.cleanup_people()
    assert after_scan() == 0
    other.x("UPDATE photos SET favorite=1 WHERE id=1")
    other.close()
    assert after_scan() == 1 and after_scan() == 0
    window.db.x("BEGIN")
    window.db.x("UPDATE photos SET favorite=0 WHERE id=1")
    assert after_scan() == 1
    window.db.x("ROLLBACK")
    assert after_scan() == 1 and after_scan() == 0


def test_the_search_words_come_without_counting_anything(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    db = window.db
    _library(window, tmp_path)
    db.x("INSERT INTO people(id, name, hidden) VALUES(3,'Hidden',1),(4,'Faceless',0),(5,NULL,0),(6,'Ignored',0)")
    db.x("INSERT INTO faces(photo_id, person_id, ignored, score) VALUES(1,3,0,.9),(1,5,0,.9),(1,6,1,.9)")
    db.create_album("Trip")
    db.ai_search_id("red sweater", create=True)
    want = ({p.name for p in db.people(include_hidden=True) if p.name}, {s["text"] for s in db.ai_searches()},
            [a.name for a in db.albums()])
    assert db.search_words() == want and want[0] == {"Mom", "Dad", "Hidden"}
    for name in ("people", "albums", "ai_searches"):
        monkeypatch.setattr(db, name, None)
    window.photos.update_names()
    assert {"Mom", "Hidden", "red sweater"} <= set(window.photos.names.stringList())


def test_going_back_to_an_overview_reads_nothing_when_nothing_changed(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    db = window.db
    _library(window, tmp_path)
    db.create_album("Trip")
    window.data_changed()
    people, albums = window.people.overview, window.albums.overview
    people.refresh()
    albums.refresh()
    calls = {n: _count(monkeypatch, db, n) for n in ("people", "albums")}
    for _ in range(3):
        people.refresh()
        albums.refresh()
    assert not calls["people"] and not calls["albums"]
    window.data_version += 1
    people.refresh()
    albums.refresh()
    people.show_hidden.setChecked(True)
    people.refresh()
    assert len(calls["people"]) == 2 and len(calls["albums"]) == 1


def test_a_persons_faces_are_read_when_their_tab_is_opened(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    _library(window, tmp_path)
    window.data_changed()
    reads = _count(monkeypatch, window.db, "faces_of_person")
    page = window.people.detail
    window.people.open_person(1)
    assert not reads
    page.stack.setCurrentIndex(page.TAB_FACES)
    page._tab_changed(page.TAB_FACES)
    assert len(reads) == 1 and len(page.faces.flat) == 15
    page.faces.select_all()
    window.people.open_person(2)
    if page.stack.currentIndex() == page.TAB_FACES:
        assert len(page.faces.flat) == 10 and not page.faces.selected


def test_only_the_photo_that_stays_gets_people_rows(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    from rulz.ui import viewer as module

    folder = tmp_path / "pics"
    _library(window, tmp_path, 6)
    for i in range(5):  # the last one is missing: it can't be opened
        Image.new("RGB", (320, 240), (i * 40, 90, 160)).save(folder / f"p{i}.jpg")
    window.db.x("INSERT INTO faces(photo_id, person_id, score, x, y, w, h) "
                "SELECT id, 2, .9, .1, .1, .2, .2 FROM photos WHERE id NOT IN (SELECT photo_id FROM faces)")
    window.data_changed()
    built = _count(monkeypatch, module, "FaceRow")
    v = window.viewer
    window.open_viewer([1, 2, 3, 4, 5, 6], 0)
    for _ in range(4):
        v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert built and {f.photo_id for f, in built} == {5}
    built.clear()
    v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert built  # a photo that can't be opened still says who is in it


def test_moving_the_mouse_repaints_the_tiles_it_leaves_and_enters(qapp):
    from PySide6.QtCore import QObject, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    from rulz.ui import theme
    from rulz.ui.thumbs import ThumbLoader
    from rulz.ui.tilegrid import Section, Tile, TileGrid

    # A grid of its own, and no picture still loading: one that arrives repaints its tiles too.
    theme.apply(qapp)
    grid = TileGrid(tile_size=130)
    grid.resize(900, 700)
    grid.set_sections([Section(None, [Tile(key=i, image="") for i in range(30)])])
    grid.show()
    _wait(qapp, lambda: grid.flat[0].image in ThumbLoader.instance().failed)
    qapp.processEvents()

    class Paints(QObject):
        areas = []

        def eventFilter(self, _o, e):
            if e.type() == QEvent.Paint:
                self.areas.append(e.region())
            return False

    def move(i):
        row = grid._rows[grid._row_of(i)]
        at = QPointF(grid._tile_rect(row, i - row[2]).center())
        grid.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, at, grid.viewport().mapToGlobal(at), Qt.NoButton, Qt.NoButton,
                                        Qt.NoModifier))
        return grid._tile_rect(row, i - row[2])

    first = move(0)
    qapp.processEvents()
    seen = Paints()
    grid.viewport().installEventFilter(seen)
    second = move(1)
    qapp.processEvents()
    grid.viewport().removeEventFilter(seen)
    grid.close()
    assert grid.hover == 1 and seen.areas
    whole = grid.viewport().rect()
    for area in seen.areas:
        assert area.contains(first.center()) and area.contains(second.center())
        assert area.boundingRect().width() * area.boundingRect().height() < whole.width() * whole.height() / 2


def test_the_look_for_window_counts_the_saved_answers_once(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    from rulz.ui import ai_panel, dialogs

    _library(window, tmp_path)
    for text in ("red sweater", "dog"):
        window.db.ai_search_id(text, create=True)
    counts = _count(monkeypatch, window.db, "ai_searches")
    dlg = ai_panel.AIJobDialog(window, window, "look")
    assert len(counts) == 1 and dlg.saved_list.count() == 2
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: True)
    dlg.saved_list.setCurrentRow(0)
    dlg._forget()
    assert dlg.saved_list.count() == 1
    dlg.done(0)


# ---- audit of 2.5.4 -----------------------------------------------------------------------------------------------
def test_naming_a_person_does_not_read_the_photos_again(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    from rulz.ui import dialogs

    _library(window, tmp_path)
    window.photos.refresh()
    reads = _count(monkeypatch, window.db, "photos")
    monkeypatch.setattr(dialogs, "rename_person", lambda _w, db, pid: db.x("UPDATE people SET name='Ma'") and pid)
    window.people.open_person(1)
    window.people.detail._rename()
    window.photos.refresh()
    assert not [a for a in reads if not a]  # (the person's own page does read theirs)
    window.photos.search.setText("ma")
    window.photos.refresh()
    assert {t.key for t in window.photos.grid.flat} >= {1, 3, 5}  # a search knows the new name


def test_a_search_picks_from_the_sections_that_are_there(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    from rulz.ui import common, photos_page

    _library(window, tmp_path)
    window.db.x("UPDATE photos SET taken_at=0 WHERE id IN (3, 4)")  # "Unknown date", on both sides of a negative one
    window.db.x("UPDATE photos SET taken_at=-1e6, kind=1 WHERE id=5")
    window.data_changed()
    window.photos.refresh()
    photos = window.db.photos()
    whole = common.month_sections(photos)

    def shape(sections):
        return [(s.title, s.subtitle, [t.key for t in s.tiles]) for s in sections]

    before = shape(whole)
    for ids in ({1}, {3, 4}, {3, 4, 5}, set(range(1, 31, 2)), {p.id for p in photos}, set()):
        assert shape(common.only_tiles(whole, ids)) == shape(common.month_sections([p for p in photos if p.id in ids]))
    assert shape(whole) == before  # what is kept is not changed
    monkeypatch.setattr(photos_page, "month_sections", lambda *_: pytest.fail("the months were worked out again"))
    window.photos.search.setText("mom")
    window.photos.refresh()
    assert {t.key for t in window.photos.grid.flat} == set(range(1, 31, 2))


def test_the_search_words_are_made_again_only_when_one_changed(qapp, window, tmp_path, monkeypatch):  # noqa: F811
    from rulz.ui import photos_page

    _library(window, tmp_path)
    window.photos.update_names()
    made = _count(monkeypatch, photos_page, "_album_term")
    window.db.create_album("Trip")
    window.photos.update_names()
    assert len(made) == 1 and any("Trip" in n for n in window.photos.names.stringList())
    window.photos.update_names()
    assert len(made) == 1
    window.db.x("UPDATE people SET name='Ma' WHERE id=1")
    window.photos.update_names()
    assert "Ma" in window.photos.names.stringList() and "Mom" not in window.photos.names.stringList()


def test_scrolling_paints_only_what_came_into_view(qapp):
    from rulz.ui import theme
    from rulz.ui.thumbs import ThumbLoader
    from rulz.ui.tilegrid import Section, Tile, TileGrid

    theme.apply(qapp)
    grid = TileGrid(tile_size=130)
    grid.resize(900, 700)
    grid.set_sections([Section(None, [Tile(key=i, image="") for i in range(300)])])
    grid.show()
    _wait(qapp, lambda: grid.flat[0].image in ThumbLoader.instance().failed)
    qapp.processEvents()
    heights, real = [], grid.paintEvent
    grid.paintEvent = lambda e: (heights.append(e.region().boundingRect().height()), real(e))
    grid.verticalScrollBar().setValue(1)  # (paints everything when pictures were forgotten before)
    qapp.processEvents()
    heights.clear()
    grid.verticalScrollBar().setValue(49)
    qapp.processEvents()
    scrolled = grid.viewport().grab().toImage()
    assert heights and heights[0] <= 60, heights
    grid.viewport().update()
    qapp.processEvents()
    assert grid.viewport().grab().toImage() == scrolled
    ThumbLoader.instance().retry_failed()  # a picture on screen may be there now: the next scroll asks for all of them
    heights.clear()
    grid.verticalScrollBar().setValue(97)
    qapp.processEvents()
    assert heights[0] == grid.viewport().height()
    grid.close()


def test_a_place_reads_only_the_photos_around_it(db):
    from rulz import places

    _rows(db, 6)
    db.conn.executemany("UPDATE photos SET lat=?, lon=? WHERE id=?",
                        [(48.8566, 2.3522, 1), (48.8570, 2.3530, 2), (33.6609, -95.5555, 3), (0.0, 0.0, 4)])
    seen = []
    db.conn.set_trace_callback(seen.append)
    got = places.place_photos(db, places.place_at(48.8566, 2.3522))
    db.conn.set_trace_callback(None)
    assert {p.id for p in got} == {1, 2}
    whole = [s for s in seen if "duration_ms" in s]
    assert len(whole) == 1 and "BETWEEN" in whole[0]


@pytest.mark.parametrize("text", ["Paris", "Saint-Denis", " New  York ", "-a--b-", "", " ", "Coeur d'Alene", "São Paulo",
                                  "St. Louis", "Area 51", "a_b", "a\tb", "a\nb", "A&B"])
def test_a_plain_name_is_the_same_the_short_way(text):
    from rulz import places

    assert places.norm(text) == " ".join(w[2] for w in places.words(text))


def test_a_sidecar_written_takes_one_name_apart_not_the_folder(tmp_path, monkeypatch):
    import os

    from rulz import xmp

    for i in range(50):
        (tmp_path / f"p{i}.jpg").touch()
    folders = xmp._Folders()
    assert folders.stems(str(tmp_path))["p1"] == 1
    taken = []
    real = xmp._Folders._stems_of
    monkeypatch.setattr(xmp._Folders, "_stems_of", staticmethod(lambda names: (taken.extend(names), real(names))[1]))

    def step(at):
        os.utime(tmp_path, ns=(at, at))  # (a write in the same clock tick may leave the folder's time alone)
        return folders.stems(str(tmp_path))

    (tmp_path / "p1.png").touch()
    assert step(10**18)["p1"] == 2 and taken == ["p1.png"]
    (tmp_path / "p1.jpg").unlink()
    (tmp_path / "p2.jpg").unlink()
    stems = step(2 * 10**18)
    assert stems["p1"] == 1 and stems["p2"] == 0 and len(taken) == 3


def test_the_recycle_bin_check_resolves_each_folder_once(tmp_path, monkeypatch):
    import os

    for i in range(4):
        (tmp_path / f"p{i}.jpg").write_bytes(b"x")
    monkeypatch.setattr(recycle, "available", lambda: "")
    monkeypatch.setattr(recycle, "_volume_root", lambda real: "C:")
    monkeypatch.setattr(recycle, "_read_volume", lambda root: recycle._Volume("full"))
    bins = recycle.Bins()
    calls = _count(monkeypatch, os.path, "realpath")
    paths = [str(tmp_path / f"p{i}.jpg") for i in range(4)]
    kept = [bins.check(p) for p in paths]
    assert len(calls) == 1
    assert kept == [bins.check(p, fresh=True) for p in paths] and len(calls) == 5  # right before one goes: every time


def test_a_word_and_its_plural_find_the_same_tags(db):
    _rows(db, 6)
    tags = ["| dog |", "| dogs |", "| dogma |", "| hot dog |", "| boss |", "| 100% dog_s |"]
    db.conn.executemany("INSERT INTO ai_tags(photo_id, tags, fp) SELECT id, ?, fp FROM photos WHERE id=?",
                        [(t, i + 1) for i, t in enumerate(tags)])
    assert db.ai_tag_matches("dog") == db.ai_tag_matches("dogs") == {1, 2, 4}
    assert db.ai_tag_matches("boss") == {5} and db.ai_tag_matches("dog_") == {6}


# ---- audit of 2.11.0 ----------------------------------------------------------------------------------------------
def test_comparing_faces_gives_the_lock_back_in_between(db, monkeypatch):
    """np.maximum.reduceat keeps Python's lock, so the window stood still for each whole block."""
    people, faces, to_place = 40, 6000, 500
    rng = np.random.default_rng(8)
    who = _unit(rng.normal(size=(people, 128)))
    vecs = _unit(who[np.arange(faces) % people] + rng.normal(scale=.03, size=(faces, 128))).astype(np.float32)
    _rows(db, 1)
    db.conn.executemany("INSERT INTO people(id, name) VALUES(?,?)", [(p + 1, f"P{p}") for p in range(people)])
    db.conn.executemany("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, assigned_by) "
                        "VALUES(1,.1,.1,.2,.2,.9,?,?,?)",
                        [(v.tobytes(), *((None, None) if i < to_place else (i % people + 1, "user")))
                         for i, v in enumerate(vecs)])
    cells = []

    class Maximum:
        def __call__(self, *a, **kw):
            return np.maximum(*a, **kw)

        def reduceat(self, a, *rest, **kw):
            cells.append(a.size)
            return np.maximum.reduceat(a, *rest, **kw)

    class Numpy:
        maximum = Maximum()

        def __getattr__(self, name):
            return getattr(np, name)

    with monkeypatch.context() as m:
        m.setattr(clustering, "np", Numpy())
        assert clustering.cluster(db) == {"assigned": to_place, "new_people": 0}
    assert sum(cells) == to_place * (faces - to_place) and max(cells) <= 1 << 20, cells
    assert [r[0] for r in db.q("SELECT person_id FROM faces ORDER BY id LIMIT ?", (to_place,))] == \
        [i % people + 1 for i in range(to_place)]


def test_the_best_match_does_not_depend_on_the_slices(monkeypatch):
    rng = np.random.default_rng(4)
    known, block = _unit(rng.normal(size=(300, 128))), _unit(rng.normal(size=(37, 128)))
    starts = np.array([0, 1, 7, 200, 299])
    want = np.maximum.reduceat(block @ known.T, starts, axis=1)
    for cells in (1, 300, 2999, 1 << 20):
        monkeypatch.setattr(clustering, "LOCK_CELLS", cells)
        got = clustering._best_single(block, known, starts)
        assert np.array_equal(got, want) and got.dtype == want.dtype


def test_a_new_group_is_looked_up_by_its_faces(db):
    """And not by going through every face without a person, for each group again while the library is locked."""
    _rows(db, 90)
    [_face(db, i + 1, np.eye(128)[i // 30]) for i in range(90)]
    seen = []
    db.conn.set_trace_callback(seen.append)
    assert clustering.cluster(db)["new_people"] == 3
    db.conn.set_trace_callback(None)
    looked = [s for s in seen if s.startswith("SELECT id FROM faces WHERE id IN")]
    assert len(looked) == 3
    for s in looked:
        assert "PRIMARY KEY" in " ".join(r["detail"] for r in db.q("EXPLAIN QUERY PLAN " + s))
