"""Regression tests for the UI audit: tile grid keyboard, viewer, merge confirm, AI panel."""
import threading
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest


def _wait(qapp, cond, timeout=30):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.005)


@pytest.fixture(autouse=True)
def no_slot_errors(monkeypatch):
    import sys

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: errors.append(e))
    yield
    assert not errors, errors


@pytest.fixture
def window(qapp, data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    monkeypatch.setenv("RULZ_CAPTIONER_DIR", str(tmp_path / "no-captioner"))
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.ai.stop()
    _wait(qapp, lambda: not win.ai.running)
    if win.scanner.running:
        win.scanner.stop()
        _wait(qapp, lambda: not win.scanner.running)
    win.close()
    from PySide6.QtCore import QTimer

    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


def _library(qapp, window, tmp_path, n=3):
    folder = tmp_path / "pics"
    folder.mkdir()
    rng = np.random.default_rng(2)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), np.uint8)).save(folder / f"p{i:02d}.jpg")
    window.db.add_folder(str(folder))
    window.scanner.scan()
    _wait(qapp, lambda: not window.scanner.running, 120)
    return [r["id"] for r in window.db.q("SELECT id FROM photos ORDER BY path")]


def _fake_face(box=(0.1, 0.1, 0.3, 0.3)):
    from rulz.faces import DetectedFace, FaceAttrs

    return DetectedFace(box, 0.9, np.ones(128, np.float32) / 128 ** 0.5, FaceAttrs())


def _open_viewer(qapp, window, ids, index=0):
    window.open_viewer(ids, index)
    _wait(qapp, lambda: not window.viewer._loading)
    return window.viewer


# ---- U1: tile grid keyboard ----------------------------------------------------------
def _grid(qapp, n_a=7, n_b=5, **kw):
    from rulz.ui.tilegrid import Section, Tile, TileGrid

    g = TileGrid(tile_size=100, spacing=4, **kw)
    g.resize(420, 300)
    mk = lambda p, n: [Tile(key=f"{p}{i}", image="x") for i in range(n)]
    g.set_sections([Section("A", mk("a", n_a)), Section("B", mk("b", n_b))])
    g.show()
    g.setFocus()
    qapp.processEvents()
    return g


def test_grid_keys_move_activate_select_and_menu(qapp):
    g = _grid(qapp)
    activated, menus = [], []
    g.activated.connect(lambda t: activated.append(t.key))
    g.contextMenuRequested.connect(lambda t, pos: menus.append(t.key))
    cols = g._cols
    assert cols >= 2
    QTest.keyClick(g, Qt.Key_Right)  # no current yet: the first visible tile
    assert g.current == 0
    QTest.keyClick(g, Qt.Key_Right)
    assert g.current == 1
    QTest.keyClick(g, Qt.Key_Down)
    assert g.current == 1 + cols
    QTest.keyClick(g, Qt.Key_Left)
    QTest.keyClick(g, Qt.Key_Up)
    assert g.current == 0
    QTest.keyClick(g, Qt.Key_End)
    assert g.current == len(g.flat) - 1
    assert g.verticalScrollBar().value() > 0 or g._height <= g.viewport().height()
    QTest.keyClick(g, Qt.Key_Home)
    assert g.current == 0 and g.verticalScrollBar().value() == 0
    QTest.keyClick(g, Qt.Key_Return)
    assert activated == ["a0"]
    QTest.keyClick(g, Qt.Key_Space)
    assert g.selected == {"a0"}
    QTest.keyClick(g, Qt.Key_Space)
    assert g.selected == set()
    QTest.keyClick(g, Qt.Key_Menu)
    assert menus == ["a0"] and g.selected == {"a0"}
    QTest.keyClick(g, Qt.Key_F10, Qt.ShiftModifier)
    assert menus == ["a0", "a0"]
    g.clear_selection()
    g.anchor = None
    QTest.keyClick(g, Qt.Key_Right, Qt.ShiftModifier)
    QTest.keyClick(g, Qt.Key_Right, Qt.ShiftModifier)
    assert g.selected == {"a0", "a1", "a2"}


def test_grid_focus_mark_only_after_keyboard(qapp):
    from rulz.ui import theme

    g = _grid(qapp)
    if not g.hasFocus():
        pytest.skip("offscreen platform did not give the grid focus")
    strong = theme.C["border_strong"].lower()

    def edge_colour():
        img = g.viewport().grab().toImage()
        r = g._rect_of(g.current)
        return img.pixelColor(r.left() + r.width() // 2, r.top()).name().lower()

    g.current = 0
    assert not g._kb_active  # nothing drawn at startup
    QTest.keyClick(g, Qt.Key_Right)
    assert g.current == 1 and g._kb_active
    assert edge_colour() == strong


def test_grid_zoom_keeps_top_row_and_ignores_tilt(qapp):
    g = _grid(qapp, n_a=60, n_b=20)
    g.verticalScrollBar().setValue(300)
    ref = g._reference_row()
    first = g._rows[ref][2]
    offset = g._rows[ref][0] - g.verticalScrollBar().value()

    def wheel(dx, dy):
        return QWheelEvent(QPointF(50, 50), QPointF(50, 50), QPoint(0, 0), QPoint(dx, dy), Qt.NoButton,
                           Qt.ControlModifier, Qt.NoScrollPhase, False)

    before = g.tile_target
    g.wheelEvent(wheel(120, 0))  # a sideways tilt
    assert g.tile_target == before
    g.wheelEvent(wheel(0, 120))
    assert g.tile_target == before + 24
    r = g._row_of(first)
    assert g._rows[r][0] - g.verticalScrollBar().value() == offset


def test_grid_refresh_keeps_anchor(qapp):
    from rulz.ui.tilegrid import Section, Tile

    g = _grid(qapp)
    g.anchor = 3
    key = g.flat[3].key
    g.set_sections([Section("A", [Tile(key=t.key, image="x") for t in g.flat])])
    assert g.anchor is not None and g.flat[g.anchor].key == key


# ---- U1: face rows ---------------------------------------------------------------------
def test_face_row_keyboard(qapp, data_dir):
    from rulz.db import Face
    from rulz.ui.viewer import FaceRow

    row = FaceRow(Face(1, 1, 0.1, 0.1, 0.2, 0.2, 0.9, None, None, None, 0))
    assert row.focusPolicy() & Qt.TabFocus and not row.focusPolicy() & Qt.ClickFocus
    got = []
    row.clicked.connect(lambda f, pos: got.append(f.id))
    QTest.keyClick(row, Qt.Key_Return)
    QTest.keyClick(row, Qt.Key_Space)
    assert got == [1, 1]


# ---- U2: merge asks first ----------------------------------------------------------------
@pytest.mark.parametrize("answer", [False, True])
def test_merge_into_confirms(db, monkeypatch, answer):
    from rulz.ui import dialogs

    a, b = db.create_person("Ann"), db.create_person("Bea")
    asked = []
    monkeypatch.setattr(dialogs, "pick_person", lambda *a_, **k: b)
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append(text) or answer)
    res = dialogs.merge_into(None, db, a)
    assert len(asked) == 1 and "Ann" in asked[0] and "Bea" in asked[0]
    if answer:
        assert res is not None and (db.person(a) is None) != (db.person(b) is None)
    else:
        assert res is None and db.person(a) is not None and db.person(b) is not None


def test_merge_into_unnamed_group_says_which_name_is_kept(db, monkeypatch):
    from rulz.ui import dialogs

    a, b = db.create_person("Ann"), db.create_person(None)
    asked = []
    monkeypatch.setattr(dialogs, "pick_person", lambda *a_, **k: b)
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append(text) or True)
    assert dialogs.merge_into(None, db, a) == a  # the named person stays
    assert "named “Ann”" in asked[0] and db.person(b) is None


# ---- U5 / U8: the viewer -----------------------------------------------------------------
def test_viewer_photo_gone_clears_panel_and_buttons_are_safe(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import viewer as vmod

    ids = _library(qapp, window, tmp_path)
    window.db.insert_face(ids[0], _fake_face())
    v = _open_viewer(qapp, window, ids, 0)
    assert v.rows.count() == 2 and v.details.text()
    window.db.delete_photos([ids[1]])
    v.step(1)
    assert v.rows.count() == 1 and v.details.text() == "" and v.people_hint.text() == ""
    assert v.canvas.faces == [] and "no longer" in v.canvas.message
    opened = []
    monkeypatch.setattr(vmod, "show_in_explorer", lambda p: opened.append(p))
    monkeypatch.setattr(vmod, "open_default", lambda p: opened.append(p))
    v._show_in_folder()
    v._open_default()
    assert opened == []


def test_viewer_step_builds_rows_once_and_skips_settings(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import viewer as vmod

    ids = _library(qapp, window, tmp_path)
    window.db.insert_face(ids[1], _fake_face())
    v = _open_viewer(qapp, window, ids, 0)
    built, loads = [], []

    class Counting(vmod.FaceRow):
        def __init__(self, face):
            built.append(face.id)
            super().__init__(face)

    monkeypatch.setattr(vmod, "FaceRow", Counting)
    real = vmod.ai_settings.load
    monkeypatch.setattr(vmod.ai_settings, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert len(built) == 1  # not rebuilt when the image arrives
    assert loads == []
    assert len(v.canvas.faces) == 1


# ---- B9: drawing a face box does not freeze the window -----------------------------------------
class SlowEngine:
    def __init__(self, delay=0.4):
        self.delay, self.threads, self.running, self.max_running = delay, [], 0, 0
        self.lock = threading.Lock()

    def embed_region(self, bgr, box):
        with self.lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.threads.append(threading.current_thread())
        time.sleep(self.delay)
        with self.lock:
            self.running -= 1
        return _fake_face(tuple(box))


def test_add_face_runs_off_the_gui_thread(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(qapp, window, tmp_path)
    v = _open_viewer(qapp, window, ids, 0)
    eng = SlowEngine()
    gate = threading.Event()
    real_embed = eng.embed_region

    def embed_region(bgr, box):
        gate.wait(30)  # the engine is busy until the test lets it go
        return real_embed(bgr, box)

    eng.embed_region = embed_region
    monkeypatch.setattr(window, "face_engine", lambda: eng)
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: None)
    v._add_face(QRectF(0.1, 0.1, 0.3, 0.3))
    assert v._embeds == 1 and not eng.threads  # returned while the engine was still working
    gate.set()
    _wait(qapp, lambda: v._embeds == 0)
    assert eng.threads and eng.threads[0] is not threading.main_thread()
    assert window.db.faces_in_photo(ids[0]) == []  # picker cancelled: the box is removed again


def test_add_face_result_for_a_photo_the_user_left_is_dropped(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(qapp, window, tmp_path)
    v = _open_viewer(qapp, window, ids, 0)
    eng = SlowEngine()
    picked = []
    monkeypatch.setattr(window, "face_engine", lambda: eng)
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: picked.append(1) or window.db.create_person("X"))
    v._add_face(QRectF(0.1, 0.1, 0.3, 0.3))
    v.step(1)  # leave the photo before the embed is done
    _wait(qapp, lambda: v._embeds == 0)
    assert picked == [] and window.db.faces_in_photo(ids[0]) == [] and window.db.faces_in_photo(ids[1]) == []


def test_add_face_for_a_photo_removed_meanwhile_is_not_saved(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(qapp, window, tmp_path)
    v = _open_viewer(qapp, window, ids, 0)
    eng = SlowEngine()
    told, picked = [], []
    monkeypatch.setattr(window, "face_engine", lambda: eng)
    monkeypatch.setattr(dialogs, "info", lambda *a, **k: told.append(a[1]))
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: picked.append(1))
    v._add_face(QRectF(0.1, 0.1, 0.3, 0.3))
    window.db.delete_photos([ids[0]])  # a scan removes the photo while the face is read
    _wait(qapp, lambda: v._embeds == 0)
    assert told == ["Photo removed"] and picked == []
    assert window.db.one("SELECT COUNT(*) FROM faces WHERE photo_id=?", (ids[0],))[0] == 0


def test_add_face_embeds_one_at_a_time(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(qapp, window, tmp_path)
    v = _open_viewer(qapp, window, ids, 0)
    eng = SlowEngine(0.15)
    monkeypatch.setattr(window, "face_engine", lambda: eng)
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: None)
    v._add_face(QRectF(0.1, 0.1, 0.3, 0.3))
    v._add_face(QRectF(0.5, 0.5, 0.3, 0.3))
    _wait(qapp, lambda: v._embeds == 0)
    assert len(eng.threads) == 2 and eng.max_running == 1


# ---- AI panel ----------------------------------------------------------------------------------
def test_clear_ai_refused_while_a_job_runs(qapp, window, monkeypatch):
    from rulz.ai.jobs import Job
    from rulz.ui import ai_panel, dialogs

    card = window.library.ai_card
    told, cleared = [], []
    monkeypatch.setattr(dialogs, "info", lambda *a, **k: told.append(a))
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: cleared.append("asked") or True)
    monkeypatch.setattr(window.db, "ai_clear", lambda: cleared.append("cleared"))
    window.ai.job = Job("tag")
    try:
        card._clear()
    finally:
        window.ai.job = None
    assert told and cleared == []


def test_stop_server_does_not_block_the_gui_thread(qapp, window, monkeypatch):
    card = window.library.ai_card
    seen = []
    gate = threading.Event()

    def slow_stop():
        seen.append(threading.current_thread())
        gate.wait(30)  # the server takes its time to exit

    monkeypatch.setattr(window.ai, "stop_server", slow_stop)
    card._stop_server()
    assert not gate.is_set() and not card.stop_srv_btn.isEnabled()  # returned while the stop was still waiting
    gate.set()
    _wait(qapp, lambda: card.stop_srv_btn.isEnabled() and seen)
    qapp.processEvents()
    assert seen[0] is not threading.main_thread()


def test_models_for_an_old_address_are_dropped(qapp, window):
    card = window.library.ai_card
    card.urls.setText("http://127.0.0.1:2/v1")
    card.model.clear()
    card._models_loaded(["old-model"], "", "http://127.0.0.1:1/v1")
    assert card.model.count() == 0
    card._models_loaded(["new-model"], "", "http://127.0.0.1:2/v1")
    assert card.model.count() == 1


def test_ai_todo_counts_match_the_row_lists(qapp, window, tmp_path):
    ids = _library(qapp, window, tmp_path, n=5)
    db = window.db
    fp = db.one("SELECT fp FROM photos WHERE id=?", (ids[0],))[0]
    db.ai_save_tags([(ids[0], fp, ["x"], "m"), (ids[1], "stale", ["y"], "m")])
    sid = db.ai_search_id("red", create=True)
    db.ai_save_answers(sid, [(ids[2], db.one("SELECT fp FROM photos WHERE id=?", (ids[2],))[0], True, "m")])
    db.x("UPDATE photos SET error='bad' WHERE id=?", (ids[4],))
    for scope in (None, ids[:3], ids + [999], []):
        for force in (False, True):
            assert db.ai_todo_tags_count(scope, force) == len(db.ai_todo_tags(scope, force))
            assert db.ai_todo_search_count(sid, scope, force) == len(db.ai_todo_search(sid, scope, force))
    many = list(range(1, 1300))  # more than one chunk
    assert db.ai_todo_tags_count(many) == len(db.ai_todo_tags(many))


# ---- U15 ------------------------------------------------------------------------------------------
def test_checkbox_indicator_is_18px(qapp):
    from rulz.ui import theme

    assert "QCheckBox::indicator { width: 18px; height: 18px;" in theme.stylesheet()


def test_a_face_drawn_on_a_big_photo_is_read_from_the_usual_decode(qapp, window, tmp_path, monkeypatch):
    from rulz import imaging
    from rulz.ui import dialogs
    from rulz.ui import viewer as vmod

    ids = _library(qapp, window, tmp_path)
    monkeypatch.setattr(vmod, "VIEW_SIDE", 1000)
    path = window.db.photo(ids[0]).path
    noise = np.random.default_rng(1).integers(0, 255, (250, 375, 3), np.uint8)
    Image.fromarray(noise).resize((2400, 1600)).save(path, quality=95)
    window.db.x("UPDATE photos SET width=2400, height=1600 WHERE id=?", (ids[0],))
    usual = np.asarray(imaging.load(path, 1000).image)
    v = _open_viewer(qapp, window, ids, 0)
    shown = np.asarray(v.pil)
    assert shown.shape == usual.shape and not np.array_equal(shown, usual)  # the quick one is on screen
    given, crops = [], []
    eng = SlowEngine(0)
    eng.embed_region = lambda bgr, box: given.append(bgr) or _fake_face(tuple(box))
    monkeypatch.setattr(window, "face_engine", lambda: eng)
    monkeypatch.setattr(dialogs, "pick_person", lambda *a, **k: None)
    monkeypatch.setattr(imaging, "save_face_crop", lambda img, box, dest: crops.append(np.asarray(img)))

    def draw():
        v._add_face(QRectF(0.1, 0.1, 0.3, 0.3))
        _wait(qapp, lambda: v._embeds == 0 and not v._tag_queue)

    loads, real = [], imaging.load
    monkeypatch.setattr(imaging, "load", lambda *a, **k: loads.append(a) or real(*a, **k))
    draw()
    draw()
    assert len(loads) == 1  # decoded again once, also for a second box
    assert all(np.array_equal(b[:, :, ::-1], usual) for b in given) and all(np.array_equal(c, usual) for c in crops)
    assert len(given) == len(crops) == 2

    window.navigate(window.PHOTOS)
    v = _open_viewer(qapp, window, ids, 0)
    monkeypatch.setattr(imaging, "load", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError(path)))
    draw()  # the file is away by now: read from what is on screen
    assert np.array_equal(given[-1][:, :, ::-1], shown)
