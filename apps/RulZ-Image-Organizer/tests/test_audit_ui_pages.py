"""Audit fixes in the pages: timeline refresh cost, theme icons, suggestions, filters, Pause, folder checks,
search completion, Esc, opening a person, and the AI consent check."""
import os
import threading
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu


def _wait(qapp, cond, timeout=10):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


def _library(window, tmp_path, n=30):
    """n photos a day apart in one folder, Mom on every 2nd (smiling on every 4th), Dad on every 3rd."""
    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(exist_ok=True)
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    db.conn.executemany(
        "INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
        "VALUES(?,1,?,1,1,?,100,100,?,1)",
        [(i + 1, str(folder / f"p{i}.jpg"), str(i), 1.6e9 + i * 86400 * 9) for i in range(n)])
    db.x("INSERT INTO people(id,name,created_at) VALUES(1,'Mom',0),(2,'Dad',0)")
    for i in range(n):
        if i % 2 == 0:
            db.x("INSERT INTO faces(photo_id,person_id,expression,expr_conf,attrs_done,body_done,score,x,y,w,h) "
                 "VALUES(?,1,?,0.9,1,1,0.9,.1,.1,.2,.2)", (i + 1, "happy" if i % 4 == 0 else "neutral"))
        if i % 3 == 0:
            db.x("INSERT INTO faces(photo_id,person_id,expression,expr_conf,attrs_done,body_done,score,x,y,w,h) "
                 "VALUES(?,2,'neutral',0.9,1,1,0.9,.6,.1,.2,.2)", (i + 1,))
    db.conn.commit()
    window.data_changed()


def _shown(window):
    g = window.photos.grid
    return [t.key for t in g.flat], [(s.title, len(s.tiles), s.subtitle) for s in g.sections]


# ---- U3 ---------------------------------------------------------------------------------------------
def test_u3_refresh_rebuilds_only_when_data_changed(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path)
    from rulz.search import search
    from rulz.ui.common import month_sections

    calls = []
    real = window.db.photos
    monkeypatch.setattr(window.db, "photos", lambda *a, **k: calls.append(1) or real(*a, **k))
    ph = window.photos
    ph.refresh()
    assert len(calls) == 1
    first_tile = ph.grid.flat[0]
    for text in ("", "Mom", "Mom smiling, Dad", "smiling", "zzz nobody", ""):
        ph.search.blockSignals(True)
        ph.search.setText(text)
        ph.search.blockSignals(False)
        ph.refresh()
        # the same photos and month sections as a search over a fresh db.photos() gives
        wanted = search(window.db, text).photo_ids
        photos = [p for p in real() if wanted is None or p.id in wanted]
        expect = month_sections(photos)
        assert _shown(window) == ([t.key for s in expect for t in s.tiles],
                                  [(s.title, len(s.tiles), s.subtitle) for s in expect]), text
        assert ph.count.text() == (f"{len(photos)} photos" if photos else "")
    assert len(calls) == 1 and ph.grid.flat[0] is first_tile
    window.db.x("UPDATE photos SET width=1 WHERE id=1")
    window.data_changed(quiet=True)  # data changed: rebuilt on the next refresh
    ph.refresh()
    assert len(calls) == 2


def test_u3_search_photos_refreshes_once(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path)
    window.navigate(window.LIBRARY)
    window.photos.dirty = True
    n = []
    real = window.photos.refresh
    monkeypatch.setattr(window.photos, "refresh", lambda: n.append(window.photos.search.text()) or real())
    window.search_photos("Mom")
    QTest.qWait(600)  # longer than the search box's delay
    assert n == ["Mom"]
    assert len(window.photos.grid.flat) == 15


def test_u3_theme_switch_repaints_the_timeline(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    n = []
    real = window.photos.refresh
    monkeypatch.setattr(window.photos, "refresh", lambda: n.append(1) or real())
    window.set_theme(False)
    window.set_theme(True)
    assert not n


# ---- U4 ---------------------------------------------------------------------------------------------
def _lightness(icon):
    img = icon.pixmap(16, 16).toImage()
    best = 0
    for x in range(img.width()):
        for y in range(img.height()):
            c = img.pixelColor(x, y)
            if c.alpha() > 128:
                best = max(best, c.lightness())
    return best


def test_u4_menu_icons_follow_the_theme(qapp, window):
    window.set_theme(True)
    menus = [window.photos.ai_menu] + [m for m in window.people.detail.findChildren(QMenu)]
    acts = [a for m in menus for a in m.actions() if not a.isSeparator() and not a.icon().isNull()]
    assert len(acts) >= 5
    assert all(_lightness(a.icon()) > 180 for a in acts)  # light glyphs on the dark menu
    window.set_theme(False)
    assert all(_lightness(a.icon()) < 120 for a in acts), [_lightness(a.icon()) for a in acts]
    window.set_theme(True)


# ---- U6 ---------------------------------------------------------------------------------------------
def test_u6_suggestions_are_kept_while_a_scan_runs(qapp, data_dir, db, monkeypatch):
    from rulz.ui import people_page
    from rulz.ui.people_page import PersonPage

    calls = []
    monkeypatch.setattr(people_page.clustering, "suggestions", lambda d, pid: calls.append(pid) or [(7, 0.9)])
    ctx = SimpleNamespace(db=db, data_version=1, scanner=SimpleNamespace(running=False))
    page = PersonPage(ctx, SimpleNamespace(back=lambda: None))
    page.person_id = 5
    page._show_suggestions()
    _wait(qapp, lambda: page._sug_asked is None)  # (they are worked out on a pool thread)
    assert len(calls) == 1
    ctx.scanner.running = True
    for v in (2, 3, 4):  # the scan changes the data every few seconds
        ctx.data_version = v
        page._show_suggestions()
    assert len(calls) == 1 and [t.key for t in page.suggest.flat] == [7]
    ctx.scanner.running = False  # scan over: worked out again
    ctx.data_version = 5
    page._show_suggestions()
    _wait(qapp, lambda: page._sug_asked is None)
    assert len(calls) == 2


# ---- U9 ---------------------------------------------------------------------------------------------
def test_u9_filters_button_and_panel_agree(qapp, window):
    ph = window.photos
    ph.filter_btn.setChecked(True)
    assert ph.filters.isVisibleTo(ph)
    ph.chips["Expression"][0].click()
    assert ph.filter_btn.text() == "Filters (1)"
    ph.filter_btn.setChecked(False)
    assert not ph.filters.isVisibleTo(ph) and not ph.filter_btn.isChecked()
    assert ph.filter_btn.text() == "Filters (1)"  # still filtering, and the button says so


# ---- U10 --------------------------------------------------------------------------------------------
def test_u10_pause_only_for_a_scan(qapp, window):
    lib = window.library
    for job, shown in (("scan", True), ("regroup", False), ("remove", False)):
        window.scanner.thread = SimpleNamespace(job=job, arg=None)
        lib._scan_state()
        assert lib.stop_btn.isVisibleTo(lib) is shown, job
    window.scanner.thread = None
    lib._scan_state()
    assert not lib.stop_btn.isVisibleTo(lib)


# ---- U11 --------------------------------------------------------------------------------------------
def test_u11_missing_folder_check_does_not_block(qapp, window, tmp_path, monkeypatch):
    gone = tmp_path / "offline-share"
    assert window.db.add_folder(str(gone)) is None
    real = os.path.isdir
    gate = threading.Event()
    monkeypatch.setattr(os.path, "isdir", lambda p: (gate.wait(30), False)[1] if str(p) == str(gone) else real(p))
    lib = window.library
    lib.refresh()  # returns while the share is still being asked
    assert "folder not found" not in lib.list.item(0).text()
    gate.set()
    _wait(qapp, lambda: "folder not found" in lib.list.item(0).text())
    lib.refresh()  # a later refresh shows the last answer at once
    assert "folder not found" in lib.list.item(0).text()


# ---- U13 --------------------------------------------------------------------------------------------
def _chosen(comp):
    """The text the box gets when the first offered completion is picked."""
    return comp.pathFromIndex(comp.completionModel().mapToSource(comp.completionModel().index(0, 0)))


def test_u13_completer_offers_names_for_the_last_term(qapp, window):
    ph = window.photos
    ph.names.setStringList(["Dad", "Mom"])
    comp = ph.search.completer()
    ph.search.setText("Mom smiling, Da")
    comp.setCompletionPrefix(ph.search.text())
    assert comp.completionCount() == 1
    assert _chosen(comp) == "Mom smiling, Dad"
    ph.search.setText("Mo")
    comp.setCompletionPrefix("Mo")
    assert _chosen(comp) == "Mom"


# ---- U16 --------------------------------------------------------------------------------------------
def test_u16_escape_clears_the_selection_from_a_bar_button(qapp, window, tmp_path):
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.activateWindow()
    qapp.processEvents()
    ph = window.photos
    ph.grid.select_all()
    assert ph.sel_bar.isVisibleTo(ph)
    btn = ph.sel_bar.actions.itemAt(0).widget()
    btn.setFocus()
    qapp.processEvents()
    QTest.keyClick(btn, Qt.Key_Escape)
    qapp.processEvents()
    assert not ph.grid.selected and not ph.sel_bar.isVisibleTo(ph)


def test_u16_escape_in_the_viewer_closes_it_and_keeps_the_selection(qapp, window, tmp_path):
    # The selection bar's Esc shortcut must not take Esc away from the viewer opened over the page.
    _library(window, tmp_path)
    window.navigate(window.PHOTOS)
    window.activateWindow()
    qapp.processEvents()
    ph = window.photos
    ph.grid.select_all()
    window.open_viewer(ph._photo_ids()[:3], 0)
    qapp.processEvents()
    assert window.root.currentWidget() is window.viewer
    window.viewer.setFocus()
    qapp.processEvents()
    QTest.keyClick(window.viewer, Qt.Key_Escape)
    qapp.processEvents()
    assert window.root.currentWidget() is not window.viewer  # the viewer closed
    assert ph.grid.selected  # and the selection behind it is still there


# ---- U17 --------------------------------------------------------------------------------------------
def test_u17_open_person_does_not_rebuild_the_overview(qapp, window, tmp_path, monkeypatch):
    _library(window, tmp_path)
    people = window.people
    n = []
    real = people.overview.refresh
    monkeypatch.setattr(people.overview, "refresh", lambda *a: n.append(1) or real())
    monkeypatch.setattr(people.detail, "refresh", lambda reset_scroll=False: True)
    for start in (window.PHOTOS, window.PEOPLE):
        window.navigate(start)
        n.clear()
        people.dirty = True
        window.open_person(1)
        assert not n, start
        assert people.currentWidget() is people.detail and window.pages.currentWidget() is people


# ---- B3-UI ------------------------------------------------------------------------------------------
def test_b3_job_carries_the_settings_the_consent_check_used(qapp, window, monkeypatch):
    from rulz.ai import settings as ai_settings
    from rulz.ai.jobs import Job
    from rulz.ui import dialogs

    first = dict(ai_settings.DEFAULTS, mode="own", urls="http://10.0.0.5:11434/v1", model="m")
    later = dict(ai_settings.DEFAULTS, mode="own", urls="http://10.0.0.99:1/v1", model="m")
    seq = [first]
    monkeypatch.setattr(ai_settings, "load", lambda: seq.pop(0) if seq else later)
    asked = []
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append(text) or True)
    started = []
    monkeypatch.setattr(window.ai, "start", lambda job: started.append(job) or True)
    assert window.run_ai(Job("tag"))
    job = started[0]
    assert "10.0.0.5" in asked[0]
    assert job.settings is first
    assert [ep["url"] for ep in job.conn.endpoints] == [ep["url"] for ep in ai_settings.resolve(first).endpoints]
    assert "10.0.0.5" in job.conn.endpoints[0]["url"]


# ---- U15: red is for actions and state, not decoration ------------------------------------------------
def _reddish(pixmap):
    """How many pixels of a picture are clearly red (text edges are blended, so not only the exact accent)."""
    img = pixmap.toImage()
    colors = (img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height()))
    return sum(1 for c in colors if c.alpha() > 100 and c.red() - max(c.green(), c.blue()) > 90)


@pytest.mark.parametrize("dark", [True, False])
def test_u15_no_decorative_red(qapp, window, tmp_path, dark):
    from PySide6.QtWidgets import QLabel

    from rulz.ui import theme
    from rulz.ui.viewer import FaceRow

    _library(window, tmp_path)
    window.db.x("INSERT INTO people(id,name,created_at) VALUES(3,NULL,0)")
    window.db.x("INSERT INTO faces(photo_id,person_id,expression,expr_conf,attrs_done,body_done,score) "
                "VALUES(2,3,'happy',0.9,1,1,0.9)")
    window.db.conn.commit()
    window.data_changed()
    window.set_theme(not dark)  # so that the colors also have to follow a switch
    window.set_theme(dark)

    window.navigate(window.LIBRARY)
    lib = window.library
    _wait(qapp, lambda: lib._exists.get(str(tmp_path / "pics")) and not lib._checking)
    item = lib.list.item(0)
    assert "not found" not in item.text()
    folder = item.icon().pixmap(22, 22)
    assert _reddish(folder) == 0
    missing = theme.icon("folder", theme.C["muted"], 22).pixmap(22, 22)
    assert folder.toImage() != missing.toImage()  # a missing folder still looks different

    window.open_person(3)
    person = window.people.detail
    assert person.name.text() == "Add a name"
    assert _reddish(person.name.grab()) == 0

    row = FaceRow(next(f for f in window.db.faces_in_photo(2) if f.person_id == 3))
    row.setParent(window)
    row.show()
    tags = next(w for w in row.findChildren(QLabel) if w.toolTip() == "Estimated automatically")
    assert tags.text()
    assert _reddish(tags.grab()) == 0
