"""Two prompts in one run (2.13.0): the window's Second prompt box, the questions before a run, and what a run gets."""
import json
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QPoint, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QStyle, QStyleOptionComboBox

from captioner import compare_dialog, config, jobs, main_window, prompt_dialogs, restore, theme, vast
from captioner.model import load_entries, read_caption

from test_two_prompts import Model, _image, _system

SET = {"prefix": "set, ", "max_tokens": 100}
PROMPTS = [{"name": "Words", "system": "s-words", "user": "Describe"},
           {"name": "Tags & more", "system": "s-tags {trigger}", "user": "Tags of: {previous}", "settings": SET},
           {"name": "Blind", "system": "s-blind", "user": "Look"}]
EP = {"url": "http://127.0.0.1:1/v1", "model": "m", "slots": 1, "name": "m"}


@pytest.fixture(autouse=True)
def app_dir(monkeypatch, tmp_path):
    folder = tmp_path / "appdata"
    folder.mkdir()
    monkeypatch.setattr(config, "APP_DIR", folder)
    monkeypatch.setattr(config, "SETTINGS_FILE", folder / "settings.json")
    monkeypatch.setattr(config, "PROMPTS_FILE", folder / "prompts.json")
    monkeypatch.setattr(main_window.MainWindow, "_show_log", lambda self: None)
    theme.set_look(False, 90)
    yield folder
    theme.set_look(False, 90)
    theme.apply(QApplication.instance(), theme.DARK)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(params=[False, True], ids=["old", "new"])
def new_look(request):
    return request.param


@pytest.fixture
def make(boxes, monkeypatch):
    """A window with PROMPTS. `asked` are the texts of its questions; `answers` what they get (True: go on)."""
    made, asked, answers = [], [], []

    def build(new=False, n=0, tmp=None, clips=0, settings=None):
        config.PROMPTS_FILE.write_text(json.dumps(PROMPTS), encoding="utf-8")
        config.SETTINGS_FILE.write_text(json.dumps({"backend": "external", "last_prompt": "Words", **(settings or {})}),
                                        encoding="utf-8")
        w = main_window.MainWindow()
        if new:
            w.switch_look(True)
        if n or clips:
            paths = [_image(tmp / "red_dress" / f"i{k}.png") for k in range(n)]
            for k in range(clips):
                paths.append(str(tmp / "red_dress" / f"c{k}.mp4"))
                Path(paths[-1]).parent.mkdir(exist_ok=True)
                Path(paths[-1]).write_bytes(b"clip")
            w.model.add_entries(load_entries(paths))
        monkeypatch.setattr(w, "_ask_go_on", lambda title, text, go: asked.append((text, go)) or answers.pop(0))
        made.append(w)
        return w
    build.asked, build.answers = asked, answers
    yield build
    for w in made:
        w.engine.active = w.vast.active = False
        w.pending_job = None
        w.model.close_marks()
        w.deleteLater()


def second(w, name="Tags & more", mode="refine"):
    w.second_combo.setCurrentIndex(w.second_combo.findData(name))
    w.second_mode.setCurrentIndex(w.second_mode.findData(mode))


def catch(w, monkeypatch):
    """Runs are recorded instead of started: [(paths, system, user, settings, label)]."""
    got = []
    monkeypatch.setattr(w, "_start_local_job", lambda rows, paths, system, user, s, label: got.append(
        ([w.model.items[r]["path"] for r in rows], paths, system, user, s, label)))
    return got


def wait(until, seconds=20):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


# ------------------------------------------------------------------ the boxes
def test_off_at_first_and_the_second_box_only_shows_with_a_prompt(make, new_look):
    w = make(new_look)
    assert [w.second_combo.itemText(i) for i in range(4)] == ["Off", "Words", "Tags & more", "Blind"]
    assert w.second_prompt() is None and w.second_mode.isHidden() and w.second_mode_label.isHidden()
    assert w.revise.isEnabled() and w.second_combo.isEnabled()
    assert w.revise.text() == ("Revise captions" if new_look else "Revise existing captions")
    second(w)
    assert w.second_prompt() is w.prompts[1]
    assert not w.second_mode.isHidden() and not w.second_mode_label.isHidden()
    assert [w.second_mode.itemData(i) for i in range(3)] == list(config.SECOND_MODES)


def test_the_choice_is_saved_by_name_and_read_again(make):
    w = make()
    second(w, mode="join_second")
    assert config.save_settings(w.current_settings())
    s = json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8"))
    assert (s["second_prompt"], s["second_mode"]) == ("Tags & more", "join_second")
    w2 = make(settings=s)
    assert w2.second_prompt()["name"] == "Tags & more" and w2.second_mode.currentData() == "join_second"
    assert not w2.second_mode.isHidden() and "Off" not in w2.log_view.toPlainText()


def test_a_look_switch_keeps_the_choice_and_the_words(make):
    w = make()
    second(w, mode="join_first")
    for new in (True, False):
        w.switch_look(new)
        assert w.second_prompt()["name"] == "Tags & more" and w.second_mode.currentData() == "join_first"
        assert w.revise.text() == "Revise (off: second prompt)" and not w.revise.isEnabled()
    second(w, "")
    assert w.revise.text() == "Revise existing captions"


def test_a_prompt_that_is_gone_gives_off_and_that_is_said(make, new_look):
    w = make(new_look)
    second(w)
    w.prompt_combo.setCurrentIndex(1)
    w.delete_prompt()
    assert w.second_prompt() is None and w.second_mode.isHidden() and w.revise.isEnabled()
    assert "'Tags & more'" in w.statusBar().currentMessage() and "set to Off" in w.log_view.toPlainText()
    assert w.current_settings()["second_prompt"] == ""


def test_a_prompt_that_is_gone_at_the_start_is_said_too(make):
    w = make(settings={"second_prompt": "Renamed since"})
    assert w.second_prompt() is None and "'Renamed since'" in w.log_view.toPlainText()
    assert "set to Off" in w.statusBar().currentMessage()


def test_deleting_or_adding_another_prompt_keeps_the_second_one(make):
    w = make()
    second(w)
    w.prompt_combo.setCurrentIndex(0)
    w.delete_prompt()
    assert w.second_prompt()["name"] == "Tags & more"
    w.add_builtin_prompts()
    assert w.second_prompt()["name"] == "Tags & more" and w.second_combo.count() == len(w.prompts) + 1
    assert "Second prompt" not in w.log_view.toPlainText()


def test_revise_and_the_second_prompt_switch_each_other_off_and_say_why(make, new_look):
    w = make(new_look)
    w.revise.setChecked(True)
    assert not w.second_combo.isEnabled() and w.second_combo.currentText() == "Off (not with Revise)"
    assert "Revise" in w.second_combo.toolTip()
    w.revise.setChecked(False)
    assert w.second_combo.isEnabled() and w.second_combo.currentText() == "Off"
    second(w)
    assert not w.revise.isEnabled() and "second prompt" in w.revise.text() and "second prompt" in w.revise.toolTip()
    second(w, "")
    assert w.revise.isEnabled() and w.revise.toolTip() == main_window.REVISE_TIP
    # never both, whoever sets them
    second(w)
    w.revise.setChecked(True)
    assert w.second_prompt() is None
    second(w)
    assert not w.revise.isChecked()


def test_both_in_the_settings_file_keeps_revise(make):
    w = make(settings={"second_prompt": "Blind", "revise_existing": True})
    assert w.revise.isChecked() and w.second_prompt() is None and "Revise" in w.log_view.toPlainText()


def test_picking_a_second_prompt_never_applies_its_settings(make):
    w = make()
    before = {k: w.current_settings()[k] for k in config.SET_KEYS}
    second(w)
    w.second_combo.activated.emit(w.second_combo.currentIndex())
    assert {k: w.current_settings()[k] for k in config.SET_KEYS} == before
    assert w._set_undo is None and w.prompt_name() == "Words"
    assert w.sys_edit.toPlainText() == "s-words"


def test_the_wheel_never_picks(make):
    w = make()
    second(w)
    for box in (w.second_combo, w.second_mode):
        at = box.currentIndex()
        for up in (120, -120):
            QApplication.sendEvent(box, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, up), Qt.NoButton,
                                                    Qt.NoModifier, Qt.NoScrollPhase, False))
        assert box.currentIndex() == at


def room(box):
    option = QStyleOptionComboBox()
    box.initStyleOption(option)
    return box.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, box).width()


def test_the_boxes_fit_the_panel(make, new_look):
    w = make(new_look)
    w.resize(1100, 700)
    w.show()
    QApplication.processEvents()
    wide, high = w.prompt_widget.minimumSizeHint().width(), w.minimumSizeHint().height()
    first = w.prompt_widget.width()
    second(w)
    QApplication.processEvents()
    assert w.prompt_widget.minimumSizeHint().width() <= wide  # or the narrow panel would cut everything off
    assert w.minimumSizeHint().height() - high <= w.second_mode.height() + 12  # one row more, no more
    if new_look:
        # With a very wide font (GitHub's Windows machines) the "User message" heading alone is wider than the panel, as
        # it was before there was a second prompt.
        view = w.frame.left_scroll.viewport().width()
        assert w.prompt_widget.width() <= max(view, first)
        labels = [x.minimumSizeHint().width() for x in w.prompt_widget.findChildren(QLabel) if x.isVisible()]
        assert first <= view or max(labels) > view - 10  # only that heading may be the reason
    for i in range(w.second_mode.count()):
        assert w.second_mode.fontMetrics().horizontalAdvance(w.second_mode.itemText(i)) <= room(w.second_mode)
    for c in (w.prompt_combo, w.second_combo, w.second_mode, w.trigger, w.prefix, w.suffix, w.skip, w.revise):
        low = c.mapTo(w.prompt_widget, QPoint(0, c.height())).y()
        assert c.isVisible() and low <= w.prompt_widget.height() and c.height() >= c.minimumSizeHint().height()
    w.hide()


# ------------------------------------------------------------------ what is saved
def test_a_second_key_is_never_read_or_written():
    config.SETTINGS_FILE.write_text(json.dumps({"second": {"user": "x", "mode": "refine"}, "mine": 1}), encoding="utf-8")
    s = config.load_settings()
    assert "second" not in s and s["mine"] == 1
    assert config.save_settings(dict(s, second={"user": "x"}))
    saved = json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8"))
    assert "second" not in saved and saved["mine"] == 1


def test_an_unknown_way_of_using_the_answers_is_refine():
    config.SETTINGS_FILE.write_text(json.dumps({"second_mode": "sideways"}), encoding="utf-8")
    assert config.load_settings()["second_mode"] == "refine"


def test_a_launcher_job_gets_no_second_prompt_from_these_settings():
    config.SETTINGS_FILE.write_text(json.dumps({"second_prompt": "Blind", "second_mode": "join_first",
                                                "second": {"user": "x", "mode": "refine"}}), encoding="utf-8")
    assert "second" not in jobs.read_settings()


# ------------------------------------------------------------------ before a run
def test_off_starts_a_run_exactly_as_before(make, tmp_path, monkeypatch):
    w = make(n=2, tmp=tmp_path, clips=1)
    got = catch(w, monkeypatch)
    w.caption("all")
    (_, paths, system, user, s, label), = got
    assert len(paths) == 3 and (system, user, label) == ("s-words", "Describe", "captioning")
    assert "second" not in s and not make.asked


@pytest.mark.parametrize("mode, want", [("refine", {"mode": "refine"}), ("join_first", {"mode": "join", "order": "first"}),
                                        ("join_second", {"mode": "join", "order": "second"})])
def test_the_run_gets_the_second_prompt(make, tmp_path, monkeypatch, mode, want):
    w = make(n=2, tmp=tmp_path)
    got = catch(w, monkeypatch)
    second(w, mode=mode)
    w.caption("all")
    (_, paths, system, user, s, label), = got
    assert s["second"] == dict(want, system="s-tags {trigger}", user="Tags of: {previous}")
    assert (system, user, len(paths)) == ("s-words", "Describe", 2) and not make.asked
    assert label == "captioning with Words + Tags & more"
    assert "second" not in w.s and "second" not in w.current_settings()


def test_refine_without_previous_is_asked_about_and_join_is_not(make, tmp_path, monkeypatch):
    w = make(n=1, tmp=tmp_path)
    got = catch(w, monkeypatch)
    second(w, "Blind")
    make.answers[:] = [False]
    w.caption("all")
    (text, go), = make.asked
    assert "has no {previous}, so it doesn't see the first answer" in text and go == "Go on" and not got
    assert w.statusBar().currentMessage() == "Captioning was not started"
    make.answers[:] = [True]
    w.caption("all")
    assert len(got) == 1
    second(w, "Blind", "join_first")
    w.caption("all")
    assert len(got) == 2 and len(make.asked) == 2


def test_clips_are_left_out_after_a_question(make, tmp_path, monkeypatch):
    w = make(n=2, tmp=tmp_path, clips=1)
    got = catch(w, monkeypatch)
    second(w)
    make.answers[:] = [False]
    w.caption("all")
    assert not got and "1 clip and caption the 2 images" in make.asked[0][0]
    make.answers[:] = [True]
    w.caption("all")
    (rows, paths, *_), = got
    assert rows == paths and [Path(p).suffix for p in paths] == [".png", ".png"]


def test_only_clips_start_nothing_and_say_so(make, tmp_path, monkeypatch):
    w = make(tmp=tmp_path, clips=2)
    got, said = catch(w, monkeypatch), []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda p, title, text, *a: said.append(text)))
    second(w)
    w.caption("all")
    assert not got and not make.asked and "only clips" in said[0]


def test_the_question_itself(make, monkeypatch, tmp_path):
    w = make()
    seen, pick = [], []

    def run(box):
        seen.append((box.text(), [b.text() for b in box.buttons()], box.defaultButton().text(), box.escapeButton().text()))
        monkeypatch.setattr(QMessageBox, "clickedButton",
                            lambda b: next(x for x in b.buttons() if x.text() == pick[-1]))
    monkeypatch.setattr(QMessageBox, "exec", run)
    for choice, want in (("Go on", True), ("Cancel", False)):
        pick.append(choice)
        assert main_window.MainWindow._ask_go_on(w, "T", "Q <b>", "Go on") is want
    assert seen[0][0] == "Q <b>" and set(seen[0][1]) == {"Go on", "Cancel"} and seen[0][2:] == ("Cancel", "Cancel")


# ------------------------------------------------------------------ real runs
def test_a_whole_run_with_two_prompts(make, tmp_path, new_look):
    server = Model(lambda n, user: "Long words." if user == "Describe" else "a, b")
    w = make(new_look, n=3, tmp=tmp_path, settings={"external_urls": server.ep()["url"], "trigger": "ohwx"})
    paths = [it["path"] for it in w.model.items]
    second(w, mode="join_second")
    w.caption("all")
    wait(lambda: not w.engine.active and not w.a_stop.isEnabled())
    server.http.shutdown()
    server.http.server_close()
    assert [read_caption(p)[0] for p in paths] == ["a, b. Long words."] * 3
    assert len(server.raw) == 6 and sorted(set(server.users)) == ["Describe", "Tags of: Long words."]
    assert _system(server.bodies[1]) == "s-tags ohwx"
    assert w._eta_counts == (0, 0) and w.failures == 0
    log = w.log_view.toPlainText()
    assert "Captioning 3 image(s)" in log and "captioning with Words + Tags & more" in log and "both" in log.lower()
    # one undo step and one restore point, of images, named after both prompts
    assert w.a_undo.text() == "Undo captioning with Words + Tags && more (3)"
    info = restore.points()[0]
    assert (info.label, info.count) == ("captioning with Words + Tags & more", 3) and w._review_new == 3
    w.undo()
    assert [read_caption(p)[0] for p in paths] == [""] * 3


def test_the_texts_are_read_when_the_run_starts(make, tmp_path):
    go = threading.Event()
    server = Model(lambda n, user: (go.wait(20), "One.")[1])
    w = make(n=2, tmp=tmp_path, settings={"external_urls": server.ep()["url"]})
    second(w)
    w.caption("all")
    wait(lambda: len(server.raw) == 1)
    w.prompts[1].update(system="changed", user="changed {previous}")
    w.prompt_combo.setCurrentIndex(1)
    w.delete_prompt()  # also gone from the list, and the box is Off now
    assert w.second_prompt() is None
    go.set()
    wait(lambda: not w.engine.active and not w.a_stop.isEnabled())
    server.http.shutdown()
    server.http.server_close()
    assert server.users == ["Describe", "Tags of: One."] * 2


def test_a_run_that_waits_for_the_model_keeps_its_second_prompt(make, tmp_path, monkeypatch):
    w = make(n=1, tmp=tmp_path, settings={"backend": "managed"})
    started = []
    monkeypatch.setattr(w, "_launch_servers", lambda: setattr(w, "starting", True))
    monkeypatch.setattr(w.servers, "running", lambda: True)
    monkeypatch.setattr(w, "_managed_sig", lambda: object())  # other settings than the servers were started with
    monkeypatch.setattr(w.engine, "start", lambda paths, eps, system, user, s: started.append((user, s)))
    second(w, mode="join_first")
    w.caption("all")
    assert w.pending_job is not None and not started
    second(w, "")
    w.prompts[1]["user"] = "changed"
    w._servers_ready([EP])
    (user, s), = started
    assert user == "Describe" and s["second"] == {"mode": "join", "order": "first", "system": "s-tags {trigger}",
                                                  "user": "Tags of: {previous}"}
    w._on_finished()


# ------------------------------------------------------------------ where it is not used
def test_vast_is_asked_about_and_never_gets_it(make, tmp_path, monkeypatch):
    w = make(n=1, tmp=tmp_path)
    opened, sent = [], []

    class Dialog:
        saved_key = None

        def __init__(self, s, *a, **k):
            opened.append(s)
            self.hf_token = type("T", (), {"text": staticmethod(lambda: "")})()

        def exec(self):
            return True

        def deleteLater(self):
            pass

        def job(self):
            return {"which": "all", "offer": {"n": 1, "gpu": "g", "dph": 1.0}, "model": {"repo": "r", "file": "f"},
                    "after": "destroy"}
    monkeypatch.setattr(main_window, "VastDialog", Dialog)
    monkeypatch.setattr(vast, "missing_ssh", lambda: "")
    monkeypatch.setattr(w.vast, "start", lambda job: sent.append(job) or False)
    second(w)
    make.answers[:] = [False]
    w.caption_on_vast()
    assert not opened and "can't use a second prompt" in make.asked[0][0] and "Words" in make.asked[0][0]
    make.answers[:] = [True]
    w.caption_on_vast()
    (job,) = sent
    assert (job["system"], job["user"]) == ("s-words", "Describe") and "second" not in job and "second" not in job["s"]
    second(w, "")
    w.caption_on_vast()
    assert len(sent) == 2 and len(make.asked) == 2  # nothing is asked with the second prompt off


@pytest.mark.parametrize("on", [True, False])
def test_compare_says_it_uses_each_prompt_by_itself(make, tmp_path, monkeypatch, on):
    w = make(n=1, tmp=tmp_path, settings={"external_urls": EP["url"]})
    seen = []
    monkeypatch.setattr(compare_dialog.CompareDialog, "exec", lambda d: seen.append(
        (d.second_note.isHidden(), d.second_note.text(), d.s)))
    second(w, "Tags & more" if on else "")
    w.grid.selectAll()
    w.compare_prompts()
    (hidden, text, s), = seen
    assert hidden is not on and "second" not in s
    assert not on or "each prompt by itself" in text and "Tags & more" in text


@pytest.mark.parametrize("on", [True, False])
def test_recaption_flagged_asks_once_and_says_so(make, tmp_path, monkeypatch, on):
    w = make(n=1, tmp=tmp_path, settings={"external_urls": EP["url"]})
    got, seen = catch(w, monkeypatch), []
    w.model.set_caption(0, "I'm sorry, I can't help with that.")
    monkeypatch.setattr(prompt_dialogs.RecaptionDialog, "exec", lambda d: seen.append(
        (d.second_note.isHidden(), d.second_note.text())) or QDialog.Accepted)
    second(w, "Blind" if on else "")
    w.recaption_flagged()
    assert seen[0][0] is not on and (not on or "Blind" in seen[0][1] and "not used" in seen[0][1])
    assert "second" not in got[0][4] and got[0][5] == "re-captioning flagged" and not make.asked


# ------------------------------------------------------------------ the preview
def previews(monkeypatch):
    seen = []

    def run(d):
        labels = " ".join(x.text() for x in d.findChildren(main_window.QLabel))
        seen.append(([b.toPlainText() for b in d.boxes], [b.toPlainText() for b in d.second_boxes], labels))
    monkeypatch.setattr(prompt_dialogs.PreviewDialog, "exec", run)
    return seen


def test_the_preview_shows_both_prompts_as_sent(make, tmp_path, monkeypatch):
    w = make(n=1, tmp=tmp_path, settings={"trigger": "ohwx", "prefix": "{folder}, "})
    seen = previews(monkeypatch)
    w.preview_prompt()
    second(w)
    folder = str(tmp_path / "red_dress")
    w.s["folder_settings"] = {folder.lower() if main_window.os.name == "nt" else folder:
                              {"path": folder, "system": "own", "user": "own words"}}
    w.preview_prompt()
    assert seen[0][:2] == (["s-words", "Describe", "red dress, ", ""], []) and "twice" not in seen[0][2]
    first, two, labels = seen[1]
    assert two == ["s-tags ohwx", "Tags of: (the first answer)"] and "The second answer is the caption." in labels
    assert first[2] == "red dress, " and first[:2] == ["own", "own words"]  # a folder's own replaces the first only


def test_the_preview_of_a_clip_shows_no_second_prompt_and_says_why(make, tmp_path, monkeypatch):
    w = make(tmp=tmp_path, clips=1)
    seen = previews(monkeypatch)
    second(w)
    w.preview_prompt()
    assert seen[0][1] == [] and "not used for clips" in seen[0][2]
