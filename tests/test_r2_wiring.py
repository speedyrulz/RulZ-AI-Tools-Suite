"""Release 2 in the main window, in both looks: Export gets each image's trigger and leaves out only broken captions,
Send folder warns about trigger words, the token limit reaches the model and the preview, Re-caption flagged counts
the too-long ones apart, and a run says how long it still takes."""
import os
import time
from types import SimpleNamespace
import sys

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QThread
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from captioner import config, eta, main_window, theme
from captioner.model import load_entries

sys.path.insert(0, os.path.dirname(__file__))
from test_window import _image  # noqa: E402

# far over 77 tokens, and nothing else wrong with it (no loop of words, a finished sentence)
LONG = ("A tall woman in a red wool coat walks along the narrow harbour street, past the fish market, the old stone "
        "church with its green copper roof, two parked bicycles, a sleeping ginger cat on a windowsill and a row of "
        "painted wooden boats that rock gently against the quay while grey clouds gather over the distant hills, "
        "gulls circle the lighthouse and warm yellow light spills from the bakery door onto wet cobbles.")


@pytest.fixture(autouse=True)
def app_dir(monkeypatch, tmp_path):
    folder = tmp_path / "appdata"
    folder.mkdir()
    monkeypatch.setattr(config, "APP_DIR", folder)
    # the settings saved here (a token limit, a trigger word, the look) must not reach other tests
    monkeypatch.setattr(config, "SETTINGS_FILE", folder / "settings.json")
    monkeypatch.setattr(main_window.MainWindow, "_show_log", lambda self: None)
    theme.set_look(False, 90)
    yield folder
    theme.set_look(False, 90)  # the next test's window starts in the old look again
    theme.apply(QApplication.instance(), theme.DARK)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(params=[False, True], ids=["old", "new"])
def w(win, request):
    win.s.update(token_limit=0, trigger="", folder_settings={}, review_skip="", export={}, backend="external",
                 external_urls="http://127.0.0.1:9")
    win.trigger.setText("")
    win._apply_review_options()
    if request.param:
        win.switch_look(True)
    yield win
    win.engine.active = False
    win._controls_idle()


def add(w, folder, captions):
    """Images with these captions ({name: caption}), listed in this order. Returns their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, caption in captions.items():
        path = folder / f"{name}.png"
        _image(path)
        if caption:
            path.with_suffix(".txt").write_text(caption, encoding="utf-8")
        paths.append(str(path))
    w.model.add_entries(load_entries(paths))
    w.model.recheck()
    return paths


def own_folder(w, folder, **fields):
    from captioner import folder_settings
    w.s["folder_settings"] = {folder_settings.key_of(folder): folder_settings.new_entry(folder, **fields)}


# --------------------------------------------------------------------------- export
def test_export_gets_each_images_trigger_and_keeps_long_captions(w, tmp_path):
    a = add(w, tmp_path / "set", {"a": "ohwx, a man", "b": "ohwx, " + LONG})
    w.trigger.setText("ohwx")
    w.apply_settings(dict(w.current_settings(), token_limit=77, export={"leave_out_flagged": True,
                                                                        "leave_out_trigger": True}))
    w.model.recheck()
    assert [code for code, _ in w.model.items[1]["issues"]] == ["toolong"]
    assert [flagged for *_, flagged in w._export_items()] == [False, False]
    w.export_dataset()
    dlg = w._export_dlg
    try:
        assert "2 captions start with it" in dlg.trigger_box.text() and dlg.trigger_box.isChecked()
        assert [f[2].startswith("ohwx") for f in dlg.plan.files] == [False, False]
        trigger_of = w._trigger_of()
        assert [trigger_of(p) for p in a] == ["ohwx", "ohwx"]
        own_folder(w, tmp_path / "set", trigger="zed")  # changed while the dialog is open
        assert dlg.trigger_of(a[0]) == "zed"
    finally:
        dlg.close()
    with open(a[0][:-4] + ".txt", encoding="utf-8") as f:
        assert f.read() == "ohwx, a man"


# --------------------------------------------------------------------------- send folder
def send(w, monkeypatch, folder, answer=QMessageBox.Yes, others=None):
    """What Send folder asks (None: nothing) and what it sent."""
    asked, sent = [], []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda parent, title, text, *a: asked.append(text) or answer))
    monkeypatch.setattr(w, "_send_folder", lambda: (str(folder), ""))
    monkeypatch.setattr(w, "_send_to_trainer", lambda f: sent.append(f))
    results = []
    monkeypatch.setattr(w, "_send_scanned", results.append)
    w._send_bridge.scanned.disconnect()
    w._send_bridge.scanned.connect(results.append)
    assert w.send_folder_to_trainer()
    for _ in range(2000):
        if results:
            break
        QApplication.processEvents()
        QThread.msleep(5)
    type(w)._send_scanned(w, results[0])
    return (asked[0] if asked else None), sent, results[0]


def test_send_folder_counts_the_captions_that_start_with_the_trigger(w, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    add(w, folder, {"a": "OHWX , a man", "b": "a dog", "c": "ohwx person, a cat"})
    _image(folder / "unlisted.png")
    (folder / "unlisted.txt").write_text("ohwx, a bird", encoding="utf-8")
    w.trigger.setText("ohwx")
    text, sent, _ = send(w, monkeypatch, folder, QMessageBox.No)
    assert "2 captions start with the trigger word" in text
    assert "Export dataset" in text and "Leave the trigger word out (RulZ Trainer adds it)" in text
    assert sent == []
    text, sent, _ = send(w, monkeypatch, folder, QMessageBox.Yes)
    assert sent == [str(folder)]
    assert (folder / "a.txt").read_text(encoding="utf-8") == "OHWX , a man"


def test_send_folder_with_no_trigger_set_reads_and_says_nothing(w, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    add(w, folder, {"a": "ohwx, a man"})
    monkeypatch.setattr(main_window, "read_caption", lambda p: pytest.fail("read"))
    text, sent, result = send(w, monkeypatch, folder)
    assert text is None and sent == [str(folder)] and result[3] == {}


def test_send_folder_uses_a_folders_own_trigger(w, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    add(w, folder, {"a": "zed, a man"})
    own_folder(w, folder, trigger="zed")
    text, _, _ = send(w, monkeypatch, folder)
    assert "1 caption starts with the trigger word" in text


# --------------------------------------------------------------------------- length limit
def test_the_token_limit_reaches_the_model_and_the_preview_live(w, tmp_path):
    add(w, tmp_path / "set", {"a": LONG, "b": "a dog"})
    assert not w.model.items[0].get("issues")
    w._open_preview(w.proxy.index(0, 0))
    preview = w._preview
    assert preview.tokens.isHidden()
    w.apply_settings(dict(w.current_settings(), token_limit=77))
    w.model.recheck()
    assert w.model.review == 1 and w.model.only_too_long(0)
    assert preview.tokens.text().startswith("Length: about ") and "of 77 tokens (estimate)" in preview.tokens.text()
    w.filter_box.setCurrentIndex(3)  # Needs review
    assert w.proxy.rowCount() == 1
    w.apply_settings(dict(w.current_settings(), token_limit=0))
    w.model.recheck()
    assert w.model.review == 0 and preview.tokens.isHidden()
    preview.close()


def test_the_token_limit_is_on_from_the_start(win, tmp_path, monkeypatch):
    from captioner.main_window import MainWindow
    s = dict(config.load_settings(), token_limit=77)
    monkeypatch.setattr(config, "load_settings", lambda: dict(s))
    w2 = MainWindow()
    try:
        add(w2, tmp_path / "set", {"a": LONG})
        assert w2.model.only_too_long(0)
    finally:
        w2.deleteLater()


# --------------------------------------------------------------------------- re-caption flagged
@pytest.mark.parametrize("tick", [False, True])
def test_recaption_takes_the_too_long_ones_only_when_ticked(w, tmp_path, monkeypatch, tick):
    add(w, tmp_path / "set", {"a": LONG, "b": "I'm sorry, I can't help with that.", "c": "a dog"})
    w.apply_settings(dict(w.current_settings(), token_limit=77))
    seen, jobs = [], []

    class Dialog(main_window.RecaptionDialog):
        def exec(self):
            seen.append((self.head.text(), self.long_box.text(), self.long_box.isChecked()))
            self.long_box.setChecked(tick)
            assert self.buttons.button(QDialogButtonBox.Ok).isEnabled()
            return 1

    monkeypatch.setattr(main_window, "RecaptionDialog", Dialog)
    monkeypatch.setattr(w, "_start_local_job", lambda rows, *a: jobs.append(rows))
    w.recaption_flagged()
    assert seen == [("Re-caption 1 flagged image", "Also re-caption 1 that is only too long", False)]
    assert jobs == ([[0, 1]] if tick else [[1]])


# --------------------------------------------------------------------------- time left
class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(eta.time, "monotonic", c.monotonic)
    return c


def run(w, tmp_path, n=100):
    paths = add(w, tmp_path / "run", {f"i{i:03}": "" for i in range(n)})
    w._begin_job(list(range(n)), w.engine, "captioning")
    w.engine.active = True
    return paths


def step(w, clock, done, total=100, seconds=5):
    clock.now += seconds
    w._on_progress(done, total)


def test_the_time_left_in_the_status_bar_and_activity(w, tmp_path, clock):
    run(w, tmp_path)
    for done in (0, 1, 2):
        step(w, clock, done)
    assert w.statusBar().currentMessage() == "Captioning 2/100"
    step(w, clock, 3)
    assert w.statusBar().currentMessage() == "Captioning 3/100, 12 a minute, about 8 min left"
    assert w._eta_timer.isActive()
    if theme.NEW:
        w.frame.open_side("activity")
        w.frame._refresh_activity()
        assert w.frame.act_state.text() == "Captioning: 3 of 100 done, 12 a minute, about 8 min left"
        assert w.frame.act_now.isHidden()
        assert w.frame.note.text() == w.progress_line
    clock.now += 100  # nothing arrives
    w._tick_eta()
    assert w.statusBar().currentMessage() != "Captioning 3/100, 12 a minute, about 8 min left"
    clock.now += 1000
    w._tick_eta()
    assert w.statusBar().currentMessage() == "Captioning 3/100"
    w.statusBar().showMessage("Something else")
    w._tick_eta()
    assert w.statusBar().currentMessage() == "Something else"


def test_a_look_switch_keeps_the_line(w, tmp_path, clock):
    run(w, tmp_path)
    for done in (0, 1, 2, 3):
        step(w, clock, done)
    w.switch_look(not theme.NEW)
    assert w.statusBar().currentMessage() == w.progress_line != ""


def test_each_job_starts_over_and_the_timer_runs_only_during_one(w, tmp_path, clock):
    run(w, tmp_path)
    for done in (0, 1, 2, 3):
        step(w, clock, done)
    w.engine.active = False
    w._on_finished()
    assert not w._eta_timer.isActive() and w.eta_text() == ""
    w._begin_job([0, 1], w.engine, "captioning")
    w.engine.active = True
    step(w, clock, 0, 2)
    assert w.statusBar().currentMessage() == "Captioning 0/2"


def test_removed_images_do_not_count_into_the_speed(w, tmp_path, clock, monkeypatch):
    run(w, tmp_path)
    removed = [0, 0]
    monkeypatch.setattr(w.engine, "skips", lambda: tuple(removed))
    for done in (0, 1, 2, 3):
        step(w, clock, done)
    removed[:] = [0, 50]  # removed, not yet reached: 100 - 3 - 50 are left
    w._tick_eta()
    assert w.statusBar().currentMessage().endswith("12 a minute, about 4 min left")
    removed[:] = [50, 0]  # skipped in one burst: they were not captioned
    step(w, clock, 54, seconds=5)
    assert w.statusBar().currentMessage().endswith("12 a minute, about 4 min left")


def test_the_engine_tells_what_it_skipped():
    from captioner.backend import CaptionEngine
    e = CaptionEngine()
    for p in "abcd":
        e._q.put(p)
    assert e.skips() == (0, 0)
    e.drop(["b", "c", "not queued"])
    e.drop(["c", "b"])  # removed again after being added again
    assert e.skips() == (0, 2)
    while not e._q.empty():
        path, _ = e._take(SimpleNamespace(submit=lambda *a: None), 64) or (None, None)
    assert e.skips() == (2, 0) and e._held == 2


def test_removing_20000_waiting_images_is_quick():
    from captioner.backend import CaptionEngine
    e = CaptionEngine()
    paths = [f"p{i}" for i in range(20_000)]
    for p in paths:
        e._q.put(p)
    e._total = len(paths)
    e.progress.connect(lambda *_: e.skips())  # as the window does for its time left
    start = time.perf_counter()
    e.drop(paths)
    assert e._take(None, 64) is None and e.skips() == (20_000, 0)
    assert time.perf_counter() - start < 3  # 14 s when each one looked through the queue


def test_vast_is_stopping_once_the_user_ended_the_run():
    from captioner.vast_engine import VastEngine
    e = VastEngine()
    assert not e.stopping
    e.active = True
    assert not e.stopping
    e.cancel("destroy")
    assert e.stopping


def test_stopping_shows_no_time(w, tmp_path, clock):
    run(w, tmp_path)
    for done in (0, 1, 2, 3):
        step(w, clock, done)
    w.engine._cancel.set()
    try:
        step(w, clock, 4)
        assert w.statusBar().currentMessage() == "Captioning 4/100"
    finally:
        w.engine._cancel.clear()


def test_vast_runs_have_a_time_left_too(w, tmp_path, clock, monkeypatch):
    add(w, tmp_path / "run", {f"i{i:03}": "" for i in range(10)})
    w._begin_job(list(range(10)), w.vast, "captioning on vast.ai")
    monkeypatch.setattr(w.vast, "active", True)
    w._on_vast_status("vast.ai: loading")
    assert w.statusBar().currentMessage() == "vast.ai: loading"
    for done in (0, 1, 2, 3):
        step(w, clock, done, 10, seconds=10)
        w._on_vast_status(f"Captioning on vast.ai {done}/10")
    assert w.statusBar().currentMessage() == "Captioning on vast.ai 3/10, 6 a minute, about 1 min left"
