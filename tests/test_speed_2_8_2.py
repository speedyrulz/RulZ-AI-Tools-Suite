"""Less work for the same result (2.8.2). What is done is counted, not timed, so a slow machine can't fail these."""
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QItemSelection, QItemSelectionModel
from PySide6.QtGui import QColor, QFont, QImage
from PySide6.QtWidgets import QApplication

from captioner import backend, gridview, main_window, model, preview_window, terms, theme
from captioner.terms_panel import TermsModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _entries(folder, n, captioned=lambda i: i % 3):
    """List entries with no files behind them: every third one has no caption."""
    return [{"path": str(folder / f"{i:05}.png"), "caption": f"a dog, number {i}" if captioned(i) else "",
             "has_file": bool(captioned(i)), "status": model.IDLE} for i in range(n)]


def _image(path, color="green", side=16):
    img = QImage(side, side, QImage.Format_RGB32)
    img.fill(QColor(color))
    assert img.save(str(path))
    return str(path)


def _until(what, seconds=10):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture
def new(win):
    mode = theme.current()
    win.switch_look(True, save=False)
    yield win
    win.set_page_size(90)  # it is saved: the next window would start with it
    theme.set_mode(mode)
    win.switch_look(False, save=False)
    theme.set_look(False, 90)
    theme.apply(QApplication.instance(), mode)


def _paths(win, rows=None):
    return [win.model.items[r]["path"] for r in (win._selected_rows() if rows is None else rows)]


# ---------------------------------------------------------------- start
def test_the_window_comes_up_without_loading_requests():
    code = ("import sys; from PySide6.QtWidgets import QApplication; app = QApplication([]);"
            "from captioner.main_window import MainWindow; w = MainWindow();"
            "assert 'requests' not in sys.modules, 'requests was loaded';"
            "from captioner import backend, vast; vast.VastApi('k'); assert 'requests' not in sys.modules;"
            "backend.local_session().close(); assert 'requests' in sys.modules; print('fine', flush=True);"
            "import os; os._exit(0)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip().endswith("fine"), out.stderr


def test_the_numbers_of_the_terms_table_are_tabular():
    if hasattr(QFont, "Tag"):
        assert TermsModel().num_font.featureTags()


class _Health:
    def __init__(self, codes):
        self.codes = list(codes)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def get(self, url, timeout):
        return type("R", (), {"status_code": self.codes.pop(0)})


@pytest.mark.parametrize("codes, sleeps", [([200], 0), ([503, 200], 1)])
def test_a_server_that_is_ready_is_not_waited_for(monkeypatch, tmp_path, codes, sleeps):
    exe, gguf = tmp_path / "llama-server.exe", tmp_path / "m.gguf"
    exe.write_bytes(b"x")
    gguf.write_bytes(b"x")
    proc = type("P", (), {"pid": 1, "returncode": None, "poll": lambda s: None})()
    slept, told = [], []
    monkeypatch.setattr(backend.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(backend.winjob, "adopt", lambda pid: None)
    monkeypatch.setattr(backend, "port_in_use", lambda port: False)
    monkeypatch.setattr(backend, "local_session", lambda: _Health(codes))
    monkeypatch.setattr(backend.ServerManager, "_pump", staticmethod(lambda *a: None))
    monkeypatch.setattr(backend.ServerManager, "_kill", staticmethod(lambda procs: None))
    monkeypatch.setattr(backend.time, "sleep", slept.append)
    s = dict(backend_settings(), llama_server=str(exe), model=str(gguf), mmproj="", gpus=[])
    mgr = backend.ServerManager()
    assert len(mgr.start(s, lambda m: None, lambda n, of: told.append((n, of)))) == 1
    mgr.procs = []
    assert len(slept) == sleeps and told[-1] == (1, 1)


def backend_settings():
    from captioner.config import DEFAULT_SETTINGS
    return dict(DEFAULT_SETTINGS)


# ---------------------------------------------------------------- the selection
def test_selected_rows_are_the_ones_qt_lists(win, tmp_path):
    win.model.add_entries(_entries(tmp_path, 120))
    sm, rnd = win.grid.selectionModel(), random.Random(3)
    win.proxy.set_filter(mode="captioned")
    for _ in range(80):
        i = win.proxy.index(rnd.randrange(win.proxy.rowCount()), 0)
        sm.select(i, rnd.choice([QItemSelectionModel.Select, QItemSelectionModel.Toggle]))
    win.model.show_caption(win._selected_rows()[2], "", False)  # leaves the filter, and with it the selection
    want = sorted({win.proxy.mapToSource(i).row() for i in win.grid.selectedIndexes()})
    assert win._selected_rows() == want and len(want) > 10
    win.grid.clearSelection()
    assert win._selected_rows() == []


def test_a_scattered_remove_brings_the_selection_bar_up_to_date_once(new, tmp_path, monkeypatch):
    new.model.add_entries(_entries(tmp_path, 300))
    f, looked = new.frame, []
    new.proxy.set_filter(mode="missing")
    new.grid.selectAll()
    QApplication.processEvents()
    assert f.sel_count.text() == "100 selected"
    monkeypatch.setattr(f, "_show_checked", lambda real=f._show_checked: looked.append(1) or real())
    f.poll.stop()
    for r in new._selected_rows()[::2]:
        new.model.show_caption(r, "a cat")
    during = len(looked)
    QApplication.processEvents()
    assert f.sel_count.text() == "50 selected" and len(looked) == during + 1
    new.remove_selected()
    QApplication.processEvents()
    assert f.sel_bar.isHidden() and len(new.model.items) == 250


def test_a_big_selection_is_looked_through_for_flags_a_moment_later_during_a_run(new, tmp_path, monkeypatch):
    new.model.add_entries(_entries(tmp_path, 40, lambda i: True))
    f = new.frame
    monkeypatch.setattr(sys.modules[type(f).__module__], "CHECK_AT_ONCE", 10)
    f.poll.stop()
    new.model.show_caption(5, "Sure, here is the caption: a dog on a beach")
    new.model.recheck()
    new.a_stop.setEnabled(True)  # a run
    f._selection_changed()
    new.grid.selectAll()
    f._selection_changed()
    assert f.check_timer.isActive() and f.sel_buttons["checked"].isHidden()
    _until(lambda: not f.sel_buttons["checked"].isHidden())
    f._selection_changed()
    timer = f.check_timer
    assert timer.isActive()
    f.teardown()  # what a look switch does with the timer still running
    assert not timer.isActive()
    new.frame = None
    new.a_stop.setEnabled(False)
    new._install_frame(True)


@pytest.mark.parametrize("start", [0, 1, 7])
def test_a_new_filter_keeps_a_big_selection_as_qt_would(win, tmp_path, monkeypatch, start):
    win.model.add_entries(_entries(tmp_path, 90))
    seen = []
    for limit in (10 ** 9, 0):  # Qt's own way, then ours
        monkeypatch.setattr(main_window, "BIG_SELECTION", limit)
        win.filter_box.setCurrentIndex(0)
        win.search.clear()
        win._apply_search()
        win.grid.clearSelection()
        win.grid.setCurrentIndex(win.proxy.index(start, 0))
        win.grid.selectAll()
        got = []
        for step in (lambda: win.filter_box.setCurrentIndex(2), lambda: win.filter_box.setCurrentIndex(0),
                     lambda: (win.search.setText("number 1"), win._apply_search()),
                     lambda: (win.search.clear(), win._apply_search()),
                     lambda: win._term_filter("number 11", terms.TAGS), lambda: win._term_filter("", terms.TAGS),
                     lambda: win.filter_box.setCurrentIndex(1), lambda: win.filter_box.setCurrentIndex(0)):
            step()
            got.append((_paths(win), win.grid.currentIndex().data(model.PathRole)))
        seen.append(got)
    assert seen[0] == seen[1] and len(seen[0][0][0]) == 60


def test_a_shift_click_after_a_new_filter_adds_to_the_selection(win, tmp_path, monkeypatch):
    win.model.add_entries(_entries(tmp_path, 90))
    sm, seen = win.grid.selectionModel(), []
    for limit in (10 ** 9, 0):
        monkeypatch.setattr(main_window, "BIG_SELECTION", limit)
        win.filter_box.setCurrentIndex(0)
        win.grid.selectAll()
        win.filter_box.setCurrentIndex(2)
        win.filter_box.setCurrentIndex(0)
        # what the grid does for Shift+click: this range takes the place of the one still being made
        sm.select(QItemSelection(win.proxy.index(0, 0), win.proxy.index(3, 0)), QItemSelectionModel.SelectCurrent)
        seen.append(win._selected_rows())
    assert seen[0] == seen[1] and len(seen[1]) > 60


def test_a_run_that_ends_while_the_old_frame_is_taken_down(new, monkeypatch):
    """Taking it down saves an open caption box; a failed save shows a box, and the run goes on behind it."""
    old, seen = new.frame, []
    take_down = old.teardown

    def box_open():
        new._show_log()  # what the end of a run with failures does
        seen.append(new.updatesEnabled())
        take_down()
    old.teardown = box_open
    new.set_page_size(100)
    assert seen == [True] and new.frame is not old


def test_an_open_caption_box_stays_open_through_a_new_filter(win, tmp_path, monkeypatch):
    monkeypatch.setattr(main_window, "BIG_SELECTION", 0)
    win.model.add_entries(_entries(tmp_path, 12))
    win.grid.selectAll()
    win.grid.edit(win.proxy.index(0, 0))  # no caption: the filter below would drop it
    win.filter_box.setCurrentIndex(2)
    assert [e for e in win.grid.viewport().findChildren(gridview.CaptionEditor) if not e.isHidden()]


# ---------------------------------------------------------------- the frame made again
def test_the_old_frame_is_gone_before_the_new_style_is_set(new, monkeypatch):
    gone, order = [], []
    new.frame.root.destroyed.connect(lambda *_: gone.append(1))
    monkeypatch.setattr(main_window.theme, "apply", lambda *a, real=theme.apply: order.append(len(gone)) or real(*a))
    new.set_page_size(100)
    assert order == [1] and new.frame.page == 100 and new.updatesEnabled()


def test_light_mode_keeps_the_panel_the_draft_and_a_caption_box(new, tmp_path):
    new.model.add_entries(_entries(tmp_path, 3))
    new.frame.open_side("settings")
    new.frame.settings_form.temp.setValue(1.3)
    new.frame.light_switch.click()  # the switch sits in the frame that is made again
    assert theme.current() == theme.LIGHT and new.s["theme"] == theme.LIGHT
    QApplication.processEvents()
    assert new.frame.side_name == "settings" and new.frame.settings_form.temp.value() == 1.3
    assert new.frame.light_switch.isChecked()
    assert QApplication.instance().palette().window().color().lightness() > 128
    new.a_light.setChecked(False)
    new.a_light.setChecked(True)
    new.a_light.setChecked(False)
    QApplication.processEvents()
    assert theme.current() == theme.DARK and QApplication.instance().palette().window().color().lightness() < 128


def test_light_mode_and_then_the_old_look_before_it_shows(new):
    new.a_light.setChecked(True)
    new.switch_look(False, save=False)
    old = new.frame
    QApplication.processEvents()
    assert new.frame is old and QApplication.instance().palette().window().color().lightness() > 128


# ---------------------------------------------------------------- tags and words
def test_the_kept_count_is_the_full_count(monkeypatch):
    rnd = random.Random(7)
    words = ["dog", "Dog.", "red hair", "red  hair", "a", "the", "beach", "can't", "e\u0301t\u00e9", "\u0130zmir", "x;y"]

    def caption():
        return rnd.choice(["", "  ", ", ".join(rnd.choices(words, k=rnd.randrange(1, 8)))])
    for mode, hide in ((terms.TAGS, False), (terms.WORDS, False), (terms.WORDS, True)):
        counter, captions = terms.TermCounter(), [caption() for _ in range(60)]
        for _ in range(150):
            for _ in range(rnd.choice([0, 1, 1, 3, 40])):
                captions[rnd.randrange(len(captions))] = caption()
            what = rnd.randrange(12)
            if what == 0:
                captions.pop(rnd.randrange(len(captions)))
            elif what == 1:
                captions.append(caption())
            elif what == 2:  # the same length, other places
                captions.append(captions.pop(0))
            assert counter.count(captions, mode, hide) == terms.count_terms(captions, mode, hide)
    counter = terms.TermCounter()
    captions = [f"dog, tag {i}" for i in range(50)]
    counter.count(captions)
    read = []
    monkeypatch.setattr(terms, "tags_of", lambda c, memo=None, real=terms.tags_of: read.append(c) or real(c, memo))
    captions[4] = "cat"
    assert dict(counter.count(captions)[0])["cat"] == 1 and sorted(read) == ["cat", "dog, tag 4"]
    assert counter.count(captions, terms.WORDS) == terms.count_terms(captions, terms.WORDS)
    assert counter.count([]) == ([], 0)


def test_an_error_while_counting_leaves_no_half_count(monkeypatch):
    counter, captions = terms.TermCounter(), [f"dog, tag {i}" for i in range(20)]
    counter.count(captions)
    captions[3] = "cat"
    with monkeypatch.context() as m:
        m.setattr(terms, "tags_of", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            counter.count(captions)
    assert counter.count(captions) == terms.count_terms(captions)


def test_a_tag_edit_takes_apart_only_the_captions_with_the_tag(monkeypatch):
    odd = ["Dog", "a dog, cat", "DOG.; cat", "red  Dog, red dog", "cat\ndog!\r\nbird", "", " , ", "dogs", "\u0130x, dog",
           "i\u0307x", "stra\u00dfe", "STRASSE", "\u03a3\u03b1\u03c2, dog"]
    pairs = list(enumerate(odd))
    for term in ("dog", "red dog", "\u0130x", "i\u0307x", "stra\u00dfe", "\u03c3\u03b1\u03c2", "", ".", "cat"):
        for mode in (terms.TAGS, terms.WORDS):
            want = [(k, terms.rename_term(c, term, "wolf", mode)) for k, c in pairs]
            assert terms.plan_rename(pairs, term, "wolf", mode)[0] == [(k, n) for k, n in want if n != odd[k]]
            left = [(k, terms.delete_term(c, term, mode)) for k, c in pairs]
            changes, _, empty = terms.plan_delete(pairs, term, mode)
            assert changes == [(k, n) for k, n in left if n != odd[k] and n.strip()]
            assert empty == [k for k, n in left if n != odd[k] and not n.strip()]
    asked = []
    monkeypatch.setattr(terms, "rename_term", lambda c, *a: asked.append(c) or c)
    terms.plan_rename([(0, "cat, bird"), (1, "dog, cat")], "dog", "wolf")
    assert asked == ["dog, cat"]


# ---------------------------------------------------------------- caption files
def test_caption_path_is_what_pathlib_makes_of_it():
    for name in ("a.png", "a.b.c.JPG", "a b.webp", ".hidden.png", "\u00fcn\u00efc\u00f6de.Tiff", "a..png", "1.mp4", "a.txt.png"):
        for folder in ("", "sub", os.path.join("x.y", "z"), os.path.abspath("d.ir")):
            p = os.path.join(folder, name)
            assert model.caption_path(p) == str(Path(p).with_suffix(".txt"))


# ---------------------------------------------------------------- the large preview
@pytest.fixture
def preview(tmp_path):
    """Opens the large preview on pictures of these colours."""
    made = []

    def make(*colours):
        m, px = model.ImageModel(), model.FilterProxy()
        px.setSourceModel(m)
        m.add_paths([_image(tmp_path / f"{i}.png", c) for i, c in enumerate(colours)])
        w = preview_window.PreviewWindow(m, px)
        made.append((w, m, px))
        return w
    yield make
    for w, _, _ in made:
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.DeferredDelete)


def _colour(w):
    return w.view.image.pixelColor(3, 3).name()


def test_the_next_picture_is_ready_and_the_same(preview, monkeypatch):
    w = preview("#ff0000", "#00ff00", "#0000ff")
    _until(lambda: w._ahead)
    here, read = threading.get_ident(), []
    real = preview_window.QImageReader
    monkeypatch.setattr(preview_window, "QImageReader", lambda p: read.append(threading.get_ident()) or real(p))
    w.step(1)
    assert _colour(w) == "#00ff00" and here not in read
    _until(lambda: w._ahead)
    w.step(1)
    assert _colour(w) == "#0000ff" and here not in read
    assert w._ahead is None and w._ahead_want is None  # the last one: nothing further on
    w.step(-1)  # turned round: read when asked for, and the one before it from here
    assert _colour(w) == "#00ff00" and here in read
    _until(lambda: w._ahead)
    assert w._ahead[0].endswith("0.png")


def test_a_picture_changed_since_it_was_read_ahead_is_read_again(preview, tmp_path):
    w = preview("#ff0000", "#00ff00")
    _until(lambda: w._ahead)
    _image(tmp_path / "1.png", "#0000ff", side=40)
    w.step(1)
    assert _colour(w) == "#0000ff"


def test_what_cannot_or_should_not_be_read_ahead(preview, tmp_path, monkeypatch):
    w = preview("#ff0000", "#00ff00", "#0000ff")
    _until(lambda: w._ahead)
    monkeypatch.setattr(preview_window, "AHEAD_PIXELS", 10)
    w.step(1)
    _until(lambda: not w._ahead_busy)
    assert w._ahead is None  # too big to hold
    w.step(1)
    assert _colour(w) == "#0000ff"
    (tmp_path / "0.png").write_bytes(b"not a picture")
    w._direction = -1
    w.step(-1)
    _until(lambda: not w._ahead_busy)
    w.step(-1)
    assert w.view.image is None and "can't be shown" in w.view.message


def test_a_clip_is_not_read_ahead(preview, monkeypatch):
    monkeypatch.setattr(preview_window.PreviewWindow, "_start_ahead", lambda self, p: 1 / 0)
    monkeypatch.setattr(preview_window.video, "is_video", lambda p: str(p).endswith("1.png"))
    w = preview("#ff0000", "#00ff00")
    assert w._ahead_want is None


def test_closing_while_the_next_picture_is_read(preview, monkeypatch):
    go, real = threading.Event(), preview_window.QImageReader

    def slow(p):
        if threading.current_thread() is not threading.main_thread():
            go.wait(10)
        return real(p)
    monkeypatch.setattr(preview_window, "QImageReader", slow)
    w = preview("#ff0000", "#00ff00", "#0000ff")
    assert w._ahead_busy
    w.step(1)  # does not wait for the thread
    assert _colour(w) == "#00ff00"
    w.show()  # a dialog that was never shown closes without its done()
    w.close()
    go.set()
    _until(lambda: not w._ahead_busy)
    assert w._ahead is None
