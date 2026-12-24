"""Check against image in the window (2.14.0): the job, what it may never touch, and how findings are shown.

The engine really runs, against `Model` of test_two_prompts.py: a server on 127.0.0.1 that answers what a test says."""
import json
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from captioner import check, config, export, main_window, marks, prompt_dialogs, restore, theme, vision_dialog
from captioner.model import BUSY, ERROR, IDLE, QUEUED, FilterProxy, ImageModel, load_entries
from captioner.vision_check import Finding
from captioner.vision_dialog import SELECTED, SHOWN, UNCHECKED

from test_two_prompts import _image, _quick_retries, _system, model  # noqa: F401  fixtures
from test_two_prompts_window import make, new_look, second, wait  # noqa: F401  fixtures

DRESS = "A woman in a red dress sits on a bench."
FINE = '{"wrong": [], "missing": []}'
WRONG = '{"wrong": [{"text": "red dress", "why": "it is blue"}], "missing": ["a dog"]}'
RED = Finding((("red dress", "it is blue"),), ("a dog",))
LONG = Finding(tuple((f"detail {i}", "no") for i in range(5)))


@pytest.fixture(autouse=True)
def app_dir(monkeypatch, tmp_path):
    """As in test_two_prompts_window.py, but only this test's windows are deleted, not also what earlier test files left
    to be deleted: after test_vast_ignore.py's dialogs that crashes, and this file runs after it."""
    folder = tmp_path / "appdata"
    folder.mkdir()
    monkeypatch.setattr(config, "APP_DIR", folder)
    monkeypatch.setattr(config, "SETTINGS_FILE", folder / "settings.json")
    monkeypatch.setattr(config, "PROMPTS_FILE", folder / "prompts.json")
    monkeypatch.setattr(main_window.MainWindow, "_show_log", lambda self: None)
    theme.set_look(False, 90)
    yield folder
    for w in QApplication.topLevelWidgets():
        if isinstance(w, main_window.MainWindow):
            QCoreApplication.sendPostedEvents(w, QEvent.DeferredDelete)
    theme.set_look(False, 90)
    theme.apply(QApplication.instance(), theme.DARK)


def files(folder):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def codes(m, row=0):
    return [c for c, _ in m.items[row].get("issues", ())]


@pytest.fixture
def window(make, tmp_path, monkeypatch):
    """window(captions, answer): a MainWindow with an image per caption (None: no caption) whose server is `answer`."""
    folder = tmp_path / "red_dress"

    def build(captions, server=None, new=False, **settings):
        for i, text in enumerate(captions):
            Path(_image(folder / f"i{i}.png"))
            if text is not None:
                (folder / f"i{i}.txt").write_text(text, encoding="utf-8")
        w = make(new, settings=settings)
        w.model.add_entries(load_entries([str(p) for p in sorted(folder.glob("*.png"))]))
        wait(lambda: all("mark" in it for it in w.model.items))
        w.model.recheck()
        if server is not None:
            monkeypatch.setattr(main_window, "external_endpoints", lambda s: [server.ep()])
        w.folder = folder
        return w
    return build


@pytest.fixture
def choose(monkeypatch):
    """The start dialog is answered instead of shown: choose(scope, skip). `choose.seen` are the dialogs' texts."""
    def set_(scope=SHOWN, skip=True, accept=True):
        def run(dlg):
            set_.seen.append(dlg.count.text())
            set_.scopes = dlg.scopes
            dlg.radio[scope].setChecked(True)
            dlg.skip.setChecked(skip)
            return accept and dlg.ok.isEnabled()
        monkeypatch.setattr(vision_dialog.VisionCheckDialog, "exec", run)
    set_.seen = []
    set_()
    return set_


def run(w):
    w.check_against_image()
    assert w.check_run is not None
    wait(lambda: w.check_run is None)
    return w.statusBar().currentMessage()


# ------------------------------------------------------------------ the whole way
def test_a_check_shows_what_the_model_doubts_and_writes_nothing(window, model, choose, new_look):
    m = model(lambda n, user: WRONG if "red dress" in user else FINE if "bench" in user else "no idea")
    w = window([DRESS, "A bench by the sea.", "A tree.", None], m, new_look)
    before, last, history = files(w.folder), w._last_run, w.a_undo.isEnabled()
    msg = run(w)
    assert files(w.folder) == before
    assert not [p for p in restore.points()] and w._last_run is last and not w.a_review.isEnabled()
    assert w.a_undo.isEnabled() == history is False
    assert "Checked 2 captions" in msg and "the model thinks 1 has a detail that may not match" in msg
    assert "1 answer couldn't be read" in msg and len(m.raw) >= 3
    w.model.recheck()
    assert codes(w.model) == ["vision"] and codes(w.model, 1) == [] and "vision" not in codes(w.model, 2)
    text = dict(w.model.items[0]["issues"])["vision"]
    assert "the model thinks" in text and '"red dress" (it is blue)' in text and "a dog" not in text
    # the one nobody could read is not called fine, anywhere
    assert w.model.finding(1) == Finding() and w.model.finding(2) is None
    assert w.model.vision_notes(1) == ["Checked against the image: the model found nothing that doesn't match"]
    assert w.model.vision_notes(2) == ["Not checked against the image: the model's answer couldn't be read"]
    assert all(it["status"] == IDLE for it in w.model.items)
    assert w.progress.isHidden() and not w.a_stop.isEnabled() and not w._busy()


def test_the_action_is_in_every_place(window, new_look, monkeypatch):
    w = window([DRESS], new=new_look)
    if new_look:
        assert w.a_vision in w.frame.edit_btn.menu().actions()
    else:
        assert any(w.a_vision in m.actions() for m in w.findChildren(QMenu))
    assert w.a_vision.text() == "Check against image…"
    shown = []

    class Menu(QMenu):
        def exec(self, *a):
            next(x for x in self.actions() if x.text() == w.a_vision.text()).trigger()
    monkeypatch.setattr(main_window, "QMenu", Menu)
    monkeypatch.setattr(main_window, "external_endpoints", lambda s: [{}])
    monkeypatch.setattr(vision_dialog.VisionCheckDialog, "exec", lambda dlg: shown.append(dlg.scope()))
    monkeypatch.setattr(w.grid, "indexAt", lambda pos: w.proxy.index(0, 0))
    w._context_menu(w.grid.pos())
    w.check_against_image()
    assert shown == [SELECTED, SHOWN]  # one image that is selected may only be left over from a click


# ------------------------------------------------------------------ the start dialog
def test_the_dialog_counts_and_skips_what_was_checked(window, model, choose):
    w = window([DRESS, "A bench.", "A tree.", None], model(lambda n, user: FINE))
    w.model.set_finding(w.model.items[1]["path"], "A bench.", Finding())
    w.model.items[2]["unreadable"] = True
    w.model.mark_checked([0])
    choose(UNCHECKED, accept=False)
    w.check_against_image()
    assert w.check_run is None and not w._busy()
    shown, new = choose.scopes[SHOWN], choose.scopes[UNCHECKED]
    assert shown.total == 4 and shown.left_out == 2 and len(shown.seen) == 1
    assert "1 caption will be checked" in choose.seen[0] and "2 with no caption" in choose.seen[0]
    assert w.model.items[0]["path"] not in new.paths and new.paths == (w.model.items[1]["path"],)
    dlg = vision_dialog.VisionCheckDialog(choose.scopes, "here")
    assert dlg.scope() == SHOWN and dlg.skip.isChecked() and dlg.ok.text() == "Check 1 caption"
    assert dlg.ok.objectName() == "primary" and not dlg.radio[SELECTED].isEnabled()
    dlg.skip.setChecked(False)
    assert dlg.ok.text() == "Check 2 captions" and len(dlg.paths()) == 2
    dlg.skip.setChecked(True)
    dlg.radio[UNCHECKED].setChecked(True)
    assert not dlg.ok.isEnabled() and "checked already" in dlg.count.text()


def test_only_the_selected_are_checked_in_the_order_shown(window, model, choose):
    m = model(lambda n, user: FINE)
    w = window([DRESS, "A bench.", "A tree."], m)
    sel = w.grid.selectionModel()
    for r in (2, 0):
        sel.select(w.proxy.index(r, 0), sel.SelectionFlag.Select)
    choose(SELECTED)
    run(w)
    assert [w.model.finding(r) for r in range(3)] == [Finding(), None, Finding()] and "red dress" in m.users[0]


def test_no_captions_no_dialog(window, model, choose):
    w = window([None], model(lambda n, user: FINE))
    w.check_against_image()
    assert not choose.seen and "no captions" in w.statusBar().currentMessage()


# ------------------------------------------------------------------ vast.ai, other jobs
def test_vast_is_refused_before_anything_starts(window, choose, monkeypatch, new_look):
    w, told = window([DRESS], new=new_look), []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda p, title, text, *a: told.append(text)))
    monkeypatch.setattr(w.engine, "start_check", lambda *a: told.append("started"))
    monkeypatch.setattr(w, "_launch_servers", lambda: told.append("loading"))
    w.vast.active = True
    w.check_against_image()
    assert len(told) == 1 and "can't be checked against the image on vast.ai" in told[0]
    assert not choose.seen and w.check_run is None


def test_while_it_runs_everything_else_waits(window, model, choose, new_look, boxes, monkeypatch):
    go = threading.Event()
    w = window([DRESS, "A bench."], model(lambda n, user: go.wait(20) and FINE), new_look)
    w.model.setData(w.model.index(1), "A long bench.")  # something to undo
    assert w.a_undo.isEnabled()
    before = files(w.folder)
    w.check_against_image()
    wait(lambda: any(it["status"] == BUSY for it in w.model.items))
    assert w._busy() and w.a_stop.isEnabled() and not w.a_undo.isEnabled()
    assert w.a_undo.toolTip() == w.a_restore.toolTip() == "Not while captions are being checked"
    assert not w.a_restore.isEnabled() and not w.a_review.isEnabled()
    assert w.progress_line.startswith("Checking 0/2")
    if new_look:
        w.frame._poll()
        w.frame._refresh_activity()
        assert "Checking against the image" in w.frame.act_state.text() and w.frame.ring.doing == "Checking"
    monkeypatch.setattr(w, "_start_local_job", lambda *a: pytest.fail("captioning began"))
    monkeypatch.setattr(prompt_dialogs.RecaptionDialog, "exec", lambda self: pytest.fail("asked"))
    grid = w.grid.selectionModel()
    grid.select(w.proxy.index(0, 0), grid.SelectionFlag.Select)
    for act in (lambda: w.caption("all"), w.recaption_flagged, w.compare_prompts, w.caption_on_vast,
                w.remove_banned_words, w._clear_selected_captions, w.check_against_image,
                lambda: w.edit_captions("replace")):
        w.statusBar().clearMessage()
        act()
        assert "aptions are being checked against the image" in w.statusBar().currentMessage()
    assert w._apply_changes([(0, "x")], "tags") is None and not boxes
    assert w._send_folder()[0] is None and "being checked" in w._send_folder()[1]
    assert w._export_live() == (False, 0)  # no caption is being made: an export is complete
    assert "being checked" in w._put_refused()
    assert files(w.folder) == before
    go.set()
    wait(lambda: w.check_run is None)
    assert w.a_undo.isEnabled() and w.a_restore.isEnabled()


def test_the_close_question_and_stop(window, model, choose, monkeypatch):
    go, asked = threading.Event(), []
    w = window([DRESS, "A bench.", "A tree."], model(lambda n, user: FINE if n == 1 else go.wait(20) and FINE))
    w.check_against_image()
    wait(lambda: w.model.finding(0) is not None)
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda p, title, text, *a: asked.append(text) or QMessageBox.No))
    assert not w.close() and "being checked against the image" in asked[0]
    assert w._busy()
    w.stop_caption()
    go.set()
    wait(lambda: w.check_run is None)
    msg = w.statusBar().currentMessage()
    assert msg.startswith("The check was stopped.") and "not reached" in msg
    assert w.model.finding(0) == Finding() and w.model.finding(2) is None
    assert all(it["status"] == IDLE for it in w.model.items)
    assert w.a_stop.isEnabled() is False


# ------------------------------------------------------------------ the model loads first
@pytest.fixture
def loading(window, model, choose, monkeypatch):
    """A window whose model is still loading for a check: (window, server, the settings it began with)."""
    m = model(lambda n, user: FINE)
    w = window([DRESS, "A bench.", "A tree."], m, backend="managed")
    monkeypatch.setattr(w, "_launch_servers", lambda: setattr(w, "starting", True))
    monkeypatch.setattr(w.servers, "running", lambda: False)
    w.check_against_image()
    assert w.check_run is not None and w._busy() and not w.engine.active and w.a_stop.isEnabled()
    assert [it["status"] for it in w.model.items] == [QUEUED] * 3
    return w, m


def test_the_captions_are_taken_when_the_model_is_ready(loading, monkeypatch):
    w, m = loading
    w.model.setData(w.model.index(0), "A woman in a green dress.")
    w.model.setData(w.model.index(1), "")
    w.model.remove_rows([2])
    monkeypatch.setattr(w.servers, "running", lambda: True)
    w._servers_ready([m.ep()])
    wait(lambda: w.check_run is None)
    assert len(m.raw) == 1 and "green dress" in m.users[0] and w.model.finding(0) == Finding()
    assert "Not checked: 1 had no saved caption any more" in w.statusBar().currentMessage()


def test_nothing_left_to_check_ends_the_job(loading, monkeypatch):
    w, m = loading
    for r in range(3):
        w.model.setData(w.model.index(r), "")
    monkeypatch.setattr(w.servers, "running", lambda: True)
    w._servers_ready([m.ep()])
    wait(lambda: w.check_run is None)
    assert not m.raw and not w.a_stop.isEnabled() and "No caption was checked" in w.statusBar().currentMessage()


@pytest.mark.parametrize("end", ["stop", "error", "removed"])
def test_a_model_that_does_not_come_ends_the_job(loading, monkeypatch, end):
    w, m = loading
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a: None))
    if end == "stop":
        w.stop_caption()
        w._servers_cancelled()
    elif end == "error":
        w._servers_error("no memory")
    else:
        w.grid.selectAll()
        w.remove_selected()
        assert w.pending_job is None
        monkeypatch.setattr(w.servers, "running", lambda: True)
        w._servers_ready([m.ep()])
    assert w.check_run is None and not w._busy() and not w.a_stop.isEnabled() and not m.raw
    assert all(it["status"] == IDLE for it in w.model.items)


def test_the_close_question_while_the_model_loads(loading, monkeypatch):
    w, asked = loading[0], []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda p, title, text, *a: asked.append(text) or QMessageBox.No))
    assert not w.close() and "being checked" in asked[0]


# ------------------------------------------------------------------ which results count
def test_an_answer_about_an_older_text_is_dropped(window, model, choose):
    asked, go = threading.Event(), threading.Event()
    w = window([DRESS], model(lambda n, user: asked.set() or go.wait(20) and WRONG))
    w.check_against_image()
    wait(asked.is_set)
    w.model.setData(w.model.index(0), "A woman in a blue dress sits on a bench.")
    go.set()
    wait(lambda: w.check_run is None)
    w.model.recheck()
    assert w.model.finding(0) is None and not w.model.vision_notes(0) and codes(w.model) == []
    assert "1 changed meanwhile" in w.statusBar().currentMessage()
    assert not marks.Marks().get_findings([w.model.items[0]["path"]])


def test_an_image_removed_during_the_check_is_forgotten(window, model, choose):
    asked, go = threading.Event(), threading.Event()
    w = window([DRESS, "A bench."], model(lambda n, user: asked.set() or go.wait(20) and WRONG))
    gone = w.model.items[0]["path"]
    w.check_against_image()
    wait(asked.is_set)
    w.grid.selectionModel().select(w.proxy.index(0, 0), w.grid.selectionModel().SelectionFlag.Select)
    w.remove_selected()
    go.set()
    wait(lambda: w.check_run is None)
    assert not marks.Marks().get_findings([gone]) and "not reached" not in w.statusBar().currentMessage()


@pytest.mark.parametrize("answer", ["what?", 400])
def test_a_check_that_gives_nothing_leaves_everything_alone(window, model, choose, answer):
    w = window([DRESS, "A bench."], model(lambda n, user: answer))
    w.model.set_finding(w.model.items[0]["path"], DRESS, RED)
    w.model.set_status(w.model.items[1]["path"], ERROR)  # its captioning failed earlier
    choose(skip=False)
    before = files(w.folder)
    msg = run(w)
    w.model.recheck()
    assert w.model.finding(0) == RED and codes(w.model) == ["vision"] and files(w.folder) == before
    assert [it["status"] for it in w.model.items] == [IDLE, ERROR]
    assert msg.startswith("No caption was checked") and ("couldn't be read" if answer == "what?" else "2 failed") in msg
    assert "nothing that doesn't match" not in msg
    assert w.model.finding(1) is None and w.model.vision_notes(1)[0].startswith("Not checked against the image")
    assert "earlier check" in w.model.vision_notes(0)[-1]


def test_no_server_stops_with_a_box(window, choose, monkeypatch, boxes):
    w = window([DRESS])
    monkeypatch.setattr(main_window, "external_endpoints",
                        lambda s: [{"url": "http://127.0.0.1:1/v1", "model": "m", "slots": 1, "name": "m"}])
    from captioner import backend
    monkeypatch.setattr(backend.time, "sleep", lambda s: None)
    msg = run(w)
    assert boxes == ["Check stopped"] or "failed" in msg
    assert w.model.finding(0) is None and w.model.items[0]["status"] == IDLE


def test_neither_the_second_prompt_nor_revise_reaches_it(window, model, choose, monkeypatch):
    m = model(lambda n, user: FINE)
    w = window([DRESS], m, revise_existing=True)
    second(w)
    seen, real = [], w.engine.start_check
    monkeypatch.setattr(w.engine, "start_check", lambda c, e, s: seen.append(s) or real(c, e, s))
    run(w)
    assert not seen[0].get("second") and not seen[0].get("revise_from") and len(m.raw) == 1
    assert "s-words" not in str(m.bodies[0]) and "s-tags" not in str(m.bodies[0])


def test_the_job_note_counts_captions_checked(window, model, choose, monkeypatch):
    notes = []
    monkeypatch.setattr(main_window.rulz_events, "post_job_note", lambda *a, **k: notes.append((a[1], k["done"], k["failed"])))
    w = window([DRESS, "A bench."], model(lambda n, user: WRONG if "dress" in user else "what?"))
    run(w)
    assert notes == [("done", 1, 1)]


def test_review_last_run_stays_on_the_last_captioning_run(window, model, choose):
    m = model(lambda n, user: "A new caption." if n == 1 else FINE)
    w = window([None], m)
    w.caption("all")
    wait(lambda: not w.engine.active and w._last_run is not None)
    last, count, new = w._last_run, len(restore.points()), w._review_new
    run(w)
    assert (w._last_run, len(restore.points()), w._review_new) == (last, count, new) and w.a_review.isEnabled()


# ------------------------------------------------------------------ findings on the list
def test_marking_quiets_these_details_and_not_others(window):
    w = window([DRESS])
    m, path = w.model, w.model.items[0]["path"]
    m.set_finding(path, DRESS, RED)
    m.recheck()
    assert codes(m) == ["vision"]
    m.mark_checked([0])
    m.recheck()
    assert codes(m) == [] and "may not match" in m.vision_notes(0)[0]
    # the same words with another reason and another list of what is missing: still quiet
    m.set_finding(path, DRESS, Finding((("red dress", "looks blue"),)))
    m.recheck()
    assert codes(m) == [] and m.checked(0)
    m.set_finding(path, DRESS, Finding((("a bench", "it is a chair"),)))
    m.recheck()
    assert codes(m) == ["vision"]
    m.unmark_checked([0])
    m.set_finding(path, DRESS, RED)
    m.recheck()
    assert codes(m) == ["vision"]


def test_a_mark_made_before_the_check_does_not_hide_what_it_finds(window):
    w = window([DRESS])
    w.model.mark_checked([0])
    w.model.set_finding(w.model.items[0]["path"], DRESS, RED)
    w.model.recheck()
    assert codes(w.model) == ["vision"]


def test_a_finding_goes_with_the_caption_and_undo_brings_it_back(window):
    w = window([DRESS])
    m = w.model
    m.set_finding(m.items[0]["path"], DRESS, RED)
    m.setData(m.index(0), "A woman.")
    m.recheck()
    assert m.finding(0) is None and codes(m) == []
    w.a_undo.trigger()
    m.recheck()
    assert m.items[0]["caption"] == DRESS and codes(m) == ["vision"]


def test_findings_survive_a_restart_and_fit_only_their_text(window, make):
    w = window([DRESS, "A bench."])
    m = w.model
    m.set_finding(m.items[0]["path"], DRESS, RED)
    m.set_finding(m.items[1]["path"], "A bench.", Finding())
    m.mark_checked([0])
    m.close_marks()
    (w.folder / "i1.txt").write_text("A chair.", encoding="utf-8")
    again = make().model
    again.add_entries(load_entries([it["path"] for it in m.items]))
    wait(lambda: all("find" in it and "mark" in it for it in again.items))
    again.recheck()
    assert again.finding(0) == RED and codes(again) == [] and again.checked(0)
    assert again.finding(1) is None


def test_two_windows_write_the_same_file(window, make):
    w = window([DRESS, "A bench."])
    other = make()
    other.model.add_entries(load_entries([it["path"] for it in w.model.items]))
    a, b = (it["path"] for it in w.model.items)
    w.model.set_finding(a, DRESS, RED)
    other.model.set_finding(b, "A bench.", Finding())
    for m in (w.model, other.model):
        m.close_marks()
    assert set(marks.Marks().get_findings([a, b])) == {a, b}


def test_many_details_are_shortened_on_the_card_and_whole_in_the_preview(window, new_look):
    text = "It has " + ", ".join(f"detail {i}" for i in range(5)) + " \U0001f600 and detail 1."
    w = window([text], new=new_look)
    w.model.set_finding(w.model.items[0]["path"], text, Finding(LONG.wrong, ("a dog", "a hat")))
    w.model.recheck()
    message = dict(w.model.items[0]["issues"])["vision"]
    assert message.count('"detail') == 3 and message.endswith("and 2 more")
    tip = w.model.index(0).data(3)
    assert "the model thinks" in tip and "a dog; a hat" in tip
    w._open_preview()
    p = w._preview
    assert all(f'"detail {i}"' in p.issues.text() for i in range(5)) and "can be wrong" in p.issues.text()
    assert "a dog; a hat" in p.found.text() and not p.found.isHidden()
    words = [s.cursor.selectedText() for s in p.edit.extraSelections()]
    assert sorted(words) == ["detail 0", "detail 1", "detail 1", "detail 2", "detail 3", "detail 4"]
    assert p.notes.height() <= 190
    w.model.setData(w.model.index(0), "Something else.")
    w.model.recheck()
    assert not p.edit.extraSelections() and p.found.isHidden() and p.notes.isHidden()
    p.close()


def test_the_check_can_be_switched_off_like_the_others(window):
    w = window([DRESS])
    w.model.set_finding(w.model.items[0]["path"], DRESS, RED)
    w.s["review_skip"] = "vision"
    w._apply_review_options()
    w.model.recheck()
    assert codes(w.model) == [] and w.model.finding(0) == RED


def test_export_counts_it_as_flagged():
    assert export.flagged([("vision", "x")]) and not export.flagged([("toolong", "x")])
    assert check.TAGS["vision"] == "doesn't match" and check.vision_issue(()) is None


# ------------------------------------------------------------------ Re-caption flagged
def recaption(w, monkeypatch, tick=(), accept=True):
    """Re-caption flagged with these boxes ticked. Returns (the dialog's boxes and Ok button, captioned rows)."""
    got, seen = [], {}

    def run(dlg):
        seen.update(long=dlg.long_box, vision=dlg.vision_box, before=dlg.buttons.button(dlg.buttons.StandardButton.Ok)
                    .isEnabled(), count=dlg.count, off=not (dlg.vision_box and dlg.vision_box.isChecked()),
                    text=dlg.vision_box.text() if dlg.vision_box else "")
        for name in tick:
            seen[name].setChecked(True)
        seen["after"] = dlg.buttons.button(dlg.buttons.StandardButton.Ok).isEnabled()
        return accept
    monkeypatch.setattr(prompt_dialogs.RecaptionDialog, "exec", run)
    monkeypatch.setattr(w, "_start_local_job", lambda rows, *a: got.append(sorted(rows)))
    w.recaption_flagged()
    return seen, got


def test_what_only_the_check_flags_is_never_recaptioned_unasked(window, monkeypatch):
    w = window([DRESS, "I'm sorry, I can't help with that.", "A bench in a park."])
    for r in (0, 2):
        w.model.set_finding(w.model.items[r]["path"], w.model.items[r]["caption"], RED)
    w.model.recheck()
    assert "vision" in codes(w.model) and w.model.items[1]["issues"]
    seen, got = recaption(w, monkeypatch)
    assert seen["count"] == 1 and seen["off"] and "2 flagged only by Check against image" in seen["text"]
    assert got == [[1]]
    assert recaption(w, monkeypatch, ["vision"])[1] == [[0, 1, 2]]


def test_too_long_and_doubted_has_the_boxes_apart(window, monkeypatch):
    w = window([DRESS, "A bench in a park.", "A tree."])
    items = w.model.items
    items[0]["issues"] = (("vision", "a"), ("toolong", "b"))
    items[1]["issues"] = (("toolong", "b"),)
    monkeypatch.setattr(w.model, "recheck", lambda *a: None)
    w.model.review = 2
    seen, got = recaption(w, monkeypatch)
    assert seen["count"] == 0 and not seen["before"] and not seen["after"]
    assert recaption(w, monkeypatch, ["vision"])[1] == [[0]]
    assert recaption(w, monkeypatch, ["long"])[1] == [[1]]


# ------------------------------------------------------------------ many images
def test_twenty_thousand_images(tmp_path, monkeypatch):
    store = marks.Marks()
    paths = [str(tmp_path / f"{i}.png") for i in range(20000)]
    text = "A woman in a red dress stands on a wet street at night."
    store.set_findings([(p, text, RED if i % 4 == 0 else Finding()) for i, p in enumerate(paths)])
    m = ImageModel(store)
    proxy = FilterProxy()
    proxy.setSourceModel(m)
    start = time.perf_counter()
    m.add_entries([dict(load_entries(paths[:1])[0], path=p, caption=text) for p in paths])
    added = time.perf_counter() - start
    wait(lambda: all("find" in it for it in (m.items[0], m.items[-1])))
    start = time.perf_counter()
    m.recheck()
    took = time.perf_counter() - start
    assert m.problems["vision"] == 5000 and m.finding(1) == Finding()
    start = time.perf_counter()
    for p in paths[:100]:
        m.set_finding(p, text, Finding())
    each = (time.perf_counter() - start) / 100
    m.close_marks()
    assert added < 5 and took < 5 and each < 0.05, (added, took, each)


def test_starting_and_ending_a_check_of_many_is_quick(window, choose, monkeypatch, tmp_path):
    w = window([DRESS])
    entry = load_entries([w.model.items[0]["path"]])[0]
    w.model.add_entries([dict(entry, path=str(tmp_path / f"{i}.png"), caption=f"A cat {i}.") for i in range(20000)])
    wait(lambda: "find" in w.model.items[-1])
    w.model.recheck()
    began = []
    monkeypatch.setattr(main_window, "external_endpoints", lambda s: [{"slots": 1}])
    monkeypatch.setattr(w.engine, "start_check", lambda texts, eps, s: began.append(len(texts)))
    start = time.perf_counter()
    w.check_against_image()
    first = time.perf_counter() - start
    start = time.perf_counter()
    w._on_finished()
    last = time.perf_counter() - start
    assert began == [20001] and w.check_run is None and first < 4 and last < 4, (first, last)


def test_the_card_names_the_doubt_before_the_length(window):
    text = " ".join(["A woman in a red dress sits on a bench by the sea,"] * 1 + [f"word{i}" for i in range(400)])
    w = window([text], token_limit=77)
    w._apply_review_options()
    w.model.set_finding(w.model.items[0]["path"], text, RED)
    w.model.recheck()
    assert "vision" in codes(w.model) and codes(w.model) == [c for c in check.CODES if c in codes(w.model)]


def test_a_second_check_says_what_was_marked_as_checked(window, model, choose):
    w = window([DRESS, "a cat"], model(lambda n, user: WRONG if "red dress" in user else FINE))
    choose(skip=False)
    run(w)
    assert "1 has a detail that may not match (Needs review)" in w.statusBar().currentMessage()
    w.model.recheck()
    w.model.mark_checked([0])
    run(w)
    w.model.recheck()
    assert "(you marked it as checked)" in w.statusBar().currentMessage() and w.model.review == 0
