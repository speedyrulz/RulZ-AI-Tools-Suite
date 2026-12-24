"""Release 4: a saved prompt can remember settings. They are set only by the user's own pick of the prompt."""
import json
import os
import sys

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from captioner import compare_dialog, config, jobs, main_window, theme
from captioner.prompt_dialogs import RecaptionDialog, SaveAsDialog

sys.path.insert(0, os.path.dirname(__file__))

SET = {"prefix": "set, ", "suffix": " end", "max_tokens": 200, "temperature": 0.2, "single_line": False,
       "max_image_side": 768, "required_words": "sunset"}
PLAIN = {"prefix": "", "suffix": "", "max_tokens": 400, "temperature": 0.4, "single_line": True,
         "max_image_side": 1024, "required_words": ""}
OLD = [{"name": "Plain", "system": "s0", "user": "u0"}, {"name": "Mine", "system": "s1", "user": "u1"}]
WITH = [OLD[0], dict(OLD[1], settings=SET), {"name": "Small", "system": "s2", "user": "u2",
                                               "settings": {"max_tokens": 100}}]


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


def write(prompts):
    config.PROMPTS_FILE.write_text(json.dumps(prompts), encoding="utf-8")


def saved():
    return json.loads(config.PROMPTS_FILE.read_text(encoding="utf-8"))


def in_use(w):
    s = w.current_settings()
    return {k: s[k] for k in config.SET_KEYS}


def pick(w, name):
    """The user's own pick, as the box reports it."""
    i = w.prompt_combo.findData(name)
    assert i >= 0
    w.prompt_combo.setCurrentIndex(i)
    w.prompt_combo.activated.emit(i)


@pytest.fixture(params=[False, True], ids=["old", "new"])
def new_look(request):
    return request.param


@pytest.fixture
def make(boxes, new_look):
    made = []

    def build(prompts=WITH):
        if prompts is not None:
            write(prompts)
        w = main_window.MainWindow()
        w.s.update(PLAIN, token_limit=0, trigger="ohwx", folder_settings={}, review_skip="", flag_words="",
                   banned_words="", backend="managed")
        w.prefix.setText("")
        w.suffix.setText("")
        w.trigger.setText("ohwx")
        if new_look:
            w.switch_look(True)
        made.append(w)
        return w
    yield build
    for w in made:
        w.model.close_marks()
        w.deleteLater()


@pytest.fixture
def save_as(monkeypatch):
    """Answers the Save as window: save_as(name, tick or None to leave the box as it opened)."""
    seen = []

    def answer(name, tick=None):
        def run(dlg):
            dlg.name.setText(name)
            if tick is not None and dlg.remember.isChecked() != tick:
                dlg.remember.click()
            seen.append((dlg.remember.isChecked(), not dlg.warning.isHidden()))
            return QDialog.Accepted
        monkeypatch.setattr(main_window.SaveAsDialog, "exec", run)
        return seen
    return answer


# ------------------------------------------------------------------ the file
def test_an_old_file_loads_and_is_written_back_the_same(app_dir):
    write(OLD)
    prompts = config.load_prompts()
    assert prompts == OLD
    config.save_prompts(prompts)
    assert saved() == OLD and not list(app_dir.glob("*.bad-*"))


@pytest.mark.parametrize("bad", [{"max_tokens": 5}, {"max_tokens": "200"}, {"temperature": 3.5},
                                 {"temperature": float("nan")}, {"max_image_side": 10 ** 20},
                                 {"single_line": 1}, {"prefix": None}, {"trigger": "x"}, {"other": 1}])
def test_a_bad_value_is_left_out_and_the_file_kept_once(app_dir, bad):
    write([dict(OLD[0], settings=dict(bad, suffix="ok"))])
    for _ in range(2):
        assert config.load_prompts() == [dict(OLD[0], settings={"suffix": "ok"})]
    assert len(list(app_dir.glob("prompts.bad-*"))) == 1


@pytest.mark.parametrize("settings", ["all", None, [], {"max_tokens": 1}])
def test_a_set_with_nothing_usable_goes_but_the_prompt_stays(app_dir, settings):
    write([dict(OLD[0], settings=settings)])
    assert config.load_prompts() == [OLD[0]]
    assert len(list(app_dir.glob("prompts.bad-*"))) == 1


def test_builtins_are_copies(app_dir):
    first = config.load_prompts()
    assert [p["name"] for p in first][-2:] == ["Style LoRA", "Object LoRA"]
    first[0]["system"] = "changed"
    assert config.DEFAULT_PROMPTS[0]["system"] != "changed"
    assert [p["name"] for p in config.missing_builtins(first[:-1])] == ["Object LoRA"]
    assert config.missing_builtins(first) == []


# ------------------------------------------------------------------ picking
def test_a_pick_sets_them_says_so_and_saves(make):
    w = make()
    assert w.prompt_combo.itemText(1) == "Mine + settings" and w.prompt_combo.itemText(0) == "Plain"
    assert "max new tokens" in w.prompt_combo.itemData(1, Qt.ToolTipRole)
    pick(w, "Mine")
    assert in_use(w) == SET and w.s["trigger"] == "ohwx" and w.prompt_name() == "Mine"
    assert w.prefix.text() == "set, " and w.sys_edit.toPlainText() == "s1"
    assert "max new tokens" in w.prompt_combo.toolTip()
    line = w.log_view.toPlainText().splitlines()[-1]
    assert line.startswith("Prompt 'Mine': prefix set, suffix set, max new tokens 400 to 200, ")
    assert line.endswith("Trigger word unchanged.")
    on_disk = json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8"))
    assert on_disk["max_tokens"] == 200 and on_disk["last_prompt"] == "Mine"
    n = len(w.log_view.toPlainText().splitlines())
    pick(w, "Mine")  # nothing changes: nothing said
    pick(w, "Plain")
    assert len(w.log_view.toPlainText().splitlines()) == n and in_use(w) == SET


def test_nothing_but_a_pick_applies(make, save_as, boxes):
    w = make()
    w._reload_prompt_combo("Mine")
    w.prompt_combo.setCurrentIndex(2)
    w.prompt_combo.setCurrentIndex(1)
    w.switch_look(True)
    w.switch_look(False)
    assert in_use(w) == PLAIN
    save_as("Copy", tick=False)
    w.save_prompt_as()
    w.delete_prompt()
    w.add_builtin_prompts()
    assert in_use(w) == PLAIN
    w._reload_prompt_combo("Mine")
    w.current_settings()
    config.save_settings(w.s)
    again = main_window.MainWindow()  # a restart: the prompt with a set is selected, its set is not applied
    assert again.prompt_name() == "Mine" and again.prompts[1]["settings"] == SET
    assert again.s["max_tokens"] == 400 and again.prefix.text() == ""
    again.model.close_marks()
    again.deleteLater()


def test_the_wheel_does_not_pick_and_the_keys_do(make):
    from test_audit3_2026_12 import _wheel
    w = make()
    w.prompt_combo.setFocus()
    _wheel(w.prompt_combo)
    assert w.prompt_combo.currentIndex() == 0 and in_use(w) == PLAIN
    QApplication.sendEvent(w.prompt_combo, QKeyEvent(QEvent.KeyPress, Qt.Key_Down, Qt.NoModifier))
    assert w.prompt_name() == "Mine" and in_use(w) == SET


def test_put_back(make, monkeypatch):
    w = make()
    w.prefix.setText("typed by me, ")
    assert not w.prompt_menu_put_back.isVisible()
    pick(w, "Mine")
    pick(w, "Small")  # arrowing on: the way back still holds what was typed
    pick(w, "Plain")  # a prompt without settings leaves the offer
    assert w.prompt_menu_put_back.isVisible()
    w.put_back_settings()
    assert in_use(w) == dict(PLAIN, prefix="typed by me, ")
    assert not w.prompt_menu_put_back.isVisible()
    assert w.log_view.toPlainText().splitlines()[-1].startswith("Settings from before put back: ")
    pick(w, "Mine")
    w.prefix.setText("edited after")
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or QMessageBox.No))
    w.put_back_settings()
    assert "caption prefix" in asked[0] and w.prefix.text() == "edited after"
    pick(w, "Small")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w.put_back_settings()
    assert w.prefix.text() == "edited after"  # Small only replaced the max new tokens of Mine's
    assert w.s["max_tokens"] == 400


def test_a_pick_after_typing_keeps_the_typed_value_as_the_way_back(make):
    w = make()
    pick(w, "Small")
    w.prefix.setText("mine, ")
    pick(w, "Mine")
    w.put_back_settings()
    assert in_use(w) == dict(PLAIN, prefix="mine, ")


def test_the_caption_check_follows_the_required_words(make, monkeypatch):
    w = make()
    seen = []
    monkeypatch.setattr(w.model, "set_review_options", lambda *a, **k: seen.append(a))
    pick(w, "Mine")
    assert list(seen[-1][5]) == ["sunset"] and seen[-1][2:4] == (" end", "set, ")


def test_the_open_settings_panel_keeps_other_edits(make, new_look):
    if not new_look:
        pytest.skip("the old look's Settings is a dialog: no prompt can be picked while it is open")
    w = make()
    w.frame.open_side("settings")
    form = w.frame.settings_form
    form.flag_words.setText("typed, not applied")
    pick(w, "Mine")
    assert form.maxtok.value() == 200 and form.side.value() == 768 and not form.single.isChecked()
    assert form.required_words.text() == "sunset" and form.flag_words.text() == "typed, not applied"
    w.frame._apply_settings()
    assert in_use(w) == SET and w.s["flag_words"] == "typed, not applied"


def test_a_running_job_keeps_its_settings(make, monkeypatch):
    w = make()
    monkeypatch.setattr(w, "_launch_servers", lambda: None)
    monkeypatch.setattr(w, "_open_job_point", lambda kind, label, rows: rows)
    w.s.update(backend="managed")
    w._start_local_job([], [], "sys", "user", w.current_settings(), "captioning")
    job = dict(w.pending_job[3])
    pick(w, "Mine")
    assert w.pending_job[3] == job and job["max_tokens"] == 400 and job["prefix"] == ""
    started = []
    monkeypatch.setattr(w.engine, "start", lambda *a: started.append(a))
    w._run_engine([{"url": "x", "slots": 1}], *w.pending_job)
    assert started[0][4]["max_tokens"] == 400
    w.pending_job = None


# ------------------------------------------------------------------ saving
def test_save_updates_a_set_and_only_a_set(make):
    w = make()
    pick(w, "Mine")
    w.s["max_tokens"] = 300
    w.save_prompt()
    assert saved()[1]["settings"] == dict(SET, max_tokens=300)
    assert w.statusBar().currentMessage() == "Saved prompt 'Mine' and its settings"
    pick(w, "Plain")
    w.save_prompt()
    assert "settings" not in saved()[0] and w.statusBar().currentMessage() == "Saved prompt 'Plain'"


def test_save_as(make, save_as, boxes):
    w = make()
    seen = save_as("New one")
    w.save_prompt_as()  # from a plain prompt, a new name: not ticked
    assert seen[-1] == (False, False) and "settings" not in saved()[-1]
    save_as("Kept", tick=True)
    w.save_prompt_as()
    assert saved()[-1] == {"name": "Kept", "system": "s0", "user": "u0", "settings": PLAIN}
    assert w.prompt_name() == "Kept" and w.prompt_combo.currentText() == "Kept + settings"
    save_as("Plain")  # the present prompt has a set: ticked
    w.save_prompt_as()
    assert seen[-1] == (True, False) and saved()[0]["settings"] == PLAIN
    assert boxes[-1] == "Save prompt"
    save_as("Mine", tick=False)
    w.save_prompt_as()
    assert seen[-1] == (False, True) and "settings" not in saved()[1]


def test_save_as_window_follows_the_typed_name():
    dlg = SaveAsDialog(WITH, "Plain", dict(SET, prefix="x" * 200))
    assert not dlg.remember.isChecked()
    dlg.name.setText("Mine")
    assert dlg.remember.isChecked() and dlg.warning.isHidden()
    dlg.name.setText("Other")
    assert not dlg.remember.isChecked()
    dlg.remember.click()
    dlg.name.setText("Plain")
    assert dlg.remember.isChecked()
    assert dlg.values["prefix"].text().endswith("…") and dlg.values["prefix"].toolTip() == "x" * 200
    assert list(dlg.values) == list(config.SET_KEYS)
    dlg.name.setText("  ")
    assert not dlg.buttons.buttons()[0].isEnabled()


def test_add_builtin_prompts_keeps_what_is_typed(make):
    w = make()
    w.sys_edit.setPlainText("UNSAVED")
    pick(w, "Plain")
    w.sys_edit.setPlainText("UNSAVED")
    w._update_prompt_menu()
    assert w.prompt_menu_builtins.isEnabled()
    w.add_builtin_prompts()
    assert w.sys_edit.toPlainText() == "UNSAVED" and w.prompt_name() == "Plain"
    assert {p["name"] for p in config.DEFAULT_PROMPTS} <= {p["name"] for p in saved()}
    assert w.statusBar().currentMessage().startswith("Added built-in prompts: Natural language, ")
    w._update_prompt_menu()
    assert not w.prompt_menu_builtins.isEnabled()


def test_the_menu_of_each_look(make, new_look):
    w = make()
    assert not w.prompt_more.isHidden()
    assert [a.isVisible() for a in w.prompt_menu_new] == [new_look] * 3


# ------------------------------------------------------------------ who ignores sets
def test_recaption_takes_only_the_max_new_tokens():
    dlg = RecaptionDialog(2, WITH, 400)
    assert dlg.set_note.isHidden()
    dlg.prompt.setCurrentIndex(2)
    assert dlg.tokens.value() == 200 and not dlg.set_note.isHidden()
    dlg.prompt.setCurrentIndex(1)
    assert dlg.tokens.value() == 400
    dlg.prompt.setCurrentIndex(2)
    dlg.tokens.setValue(250)
    dlg.prompt.setCurrentIndex(0)
    assert dlg.tokens.value() == 250


def test_recaption_job_keeps_the_main_prefix(make, monkeypatch, tmp_path):
    from test_window import _image
    from captioner.model import load_entries
    w = make()
    path = tmp_path / "a.png"
    _image(path)
    path.with_suffix(".txt").write_text("I'm sorry, I can't help with that.", encoding="utf-8")
    w.model.add_entries(load_entries([str(path)]))
    w.s.update(backend="managed")
    got = []
    monkeypatch.setattr(w, "_start_local_job", lambda rows, paths, system, user, s, label: got.append((system, s)))
    monkeypatch.setattr(main_window.RecaptionDialog, "exec",
                        lambda dlg: dlg.prompt.setCurrentIndex(2) or True)
    w.recaption_flagged()
    system, s = got[0]
    assert system == "s1" and s["max_tokens"] == 200
    assert {k: s[k] for k in config.SET_KEYS} == dict(PLAIN, max_tokens=200)
    assert in_use(w) == PLAIN


def test_compare_and_workflows_ignore_sets(app_dir):
    box = compare_dialog._PromptBox("A", WITH, ("mine", "too"))
    box.combo.setCurrentIndex(2)
    box.combo.activated.emit(2)
    assert box.prompt() == ("s1", "u1")
    write(WITH)
    config.save_settings(dict(config.DEFAULT_SETTINGS))
    assert [p["name"] for p in jobs.read_prompts()] == ["Plain", "Mine", "Small"]
    options = jobs.Caption.options(None)["prompt"]
    assert options[1]["value"] == {"system": "s1", "user": "u1", **jobs.shape(jobs.read_settings())}
    assert jobs.prompt_value(options[1]["value"])["max_tokens"] == 400


def test_the_name_stays_bare_and_a_long_message_fits_the_new_header(make, new_look):
    long = dict(WITH[1], name="A very long prompt name that does not fit in the box at all, ever")
    w = make([WITH[0], long])
    w.resize(1100, 760)
    w.show()
    pick(w, long["name"])
    w.prompt_combo.grab()  # the box's own drawing
    assert w.prompt_name() == long["name"] and w.current_settings()["last_prompt"] == long["name"]
    if new_look:
        QApplication.processEvents()
        message = "word " * 200
        w.statusBar().showMessage(message)
        assert w.frame.note.text().endswith("…") and w.frame.note_full == message
    w.hide()


@pytest.mark.parametrize("answer, text, kept", [(QMessageBox.No, "typo fixed", True),
                                                (QMessageBox.Yes, "typo fixed", False),
                                                (QMessageBox.Cancel, None, True)])
def test_save_asks_before_it_replaces_settings_that_were_not_picked(make, monkeypatch, answer, text, kept):
    w = make()
    w._reload_prompt_combo("Mine")  # as at the start: selected, its settings not applied
    old = saved()[1]["system"]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or answer)
    w.sys_edit.setPlainText("typo fixed")
    w.save_prompt()
    assert len(asked) == 1 and saved()[1]["system"] == (text or old)
    assert (saved()[1]["settings"] == SET) == kept
    pick(w, "Mine")
    w.save_prompt()  # picked: they belong together
    assert len(asked) == 1


def test_a_pick_wins_over_an_unapplied_edit_of_the_same_setting(make, new_look):
    if not new_look:
        pytest.skip("the old look's Settings is a dialog")
    w = make()
    w.s["max_tokens"] = SET["max_tokens"]
    w.frame.open_side("settings")
    w.frame.settings_form.maxtok.setValue(999)
    pick(w, "Mine")
    assert w.frame.settings_form.maxtok.value() == SET["max_tokens"]


def test_the_first_and_a_huge_message_fit_the_new_header(make, new_look):
    if not new_look:
        pytest.skip("the old look has a status bar")
    import time
    w = make()
    w.resize(1100, 760)
    w.show()
    QApplication.processEvents()
    note = w.frame.note
    start = time.perf_counter()
    for text in ("word " * 200, "word " * 10_000):
        note.setText("")
        w.statusBar().showMessage(text)
        assert note.text().endswith("…") and note.heightForWidth(note.width()) <= note.height()
    assert time.perf_counter() - start < 5
    w.hide()
