"""Regression tests for the fourth audit: typed text that could not be saved, two open windows, a long undo."""
import importlib.util
import json
import sys
import time
import types

import pytest
from PySide6.QtWidgets import QApplication

from captioner import config, edits, filelock, folder_settings as fs, main_window
from test_audit_core_2026_12 import FakeProgress
from test_review_undo import _add, _dialog, _file

TYPED = "a long caption typed by hand"


# ------------------------------------------------------------------ typed text whose save failed
def _type_and_fail(win, row, monkeypatch):
    """A caption typed in a box while another program holds its file: the box said the text is kept."""
    def locked(*a, **k):
        raise PermissionError(13, "in use")
    with monkeypatch.context() as m:
        m.setattr("captioner.model.write_caption", locked)
        with pytest.raises(RuntimeError):
            win.model.setData(win.model.index(row), TYPED)
    assert win.model.items[row]["unsaved"] == TYPED


@pytest.mark.parametrize("on_disk", ["a cat runs", "written elsewhere about a cat"], ids=["same file", "changed file"])
def test_a_bulk_edit_leaves_typed_text_that_isnt_saved_yet(win, tmp_path, monkeypatch, on_disk):
    _add(win, tmp_path, ["a cat sits", "a cat runs"])
    _type_and_fail(win, 1, monkeypatch)
    (tmp_path / "1.txt").write_text(on_disk, encoding="utf-8")
    d = _dialog(win, edits.REPLACE)
    d.find_box.setText("cat")
    d.text_box.setText("fox")
    d.run()
    assert _file(tmp_path, 0) == "a fox sits"
    assert _file(tmp_path, 1) == on_disk and win.model.items[1]["unsaved"] == TYPED  # was thrown away, without a word
    assert "Changed 1 caption(s)" in d.note.text() and "1 couldn't be saved" in d.note.text()
    assert "1.txt was left as it is: text typed for this caption isn't saved yet" in win.log_view.toPlainText()
    d.deleteLater()


def test_clear_captions_leaves_typed_text_that_isnt_saved_yet(win, tmp_path, monkeypatch, boxes):
    _add(win, tmp_path, ["a", "b"])
    _type_and_fail(win, 0, monkeypatch)
    win.grid.selectAll()
    win._clear_selected_captions()
    assert (_file(tmp_path, 0), _file(tmp_path, 1)) == ("a", "")
    assert win.model.items[0]["unsaved"] == TYPED and boxes == ["Clear captions", "Clear captions"]  # asked, then said


def test_undo_and_redo_leave_typed_text_that_isnt_saved_yet(win, tmp_path, monkeypatch):
    _add(win, tmp_path, ["a", "b"])
    win._apply_changes([(0, "a, film"), (1, "b, film")], "add text")
    _type_and_fail(win, 1, monkeypatch)
    win.undo()
    assert (_file(tmp_path, 0), _file(tmp_path, 1)) == ("a", "b, film") and win.model.items[1]["unsaved"] == TYPED
    assert "1 left as they are" in win.statusBar().currentMessage()
    assert "isn't saved yet" in win.statusBar().currentMessage()
    _type_and_fail(win, 0, monkeypatch)
    win.redo()
    assert _file(tmp_path, 0) == "a" and win.model.items[0]["unsaved"] == TYPED
    assert win._save_kept() == []  # the files are free again: both texts are saved, as when the app is closed
    assert _file(tmp_path, 0) == _file(tmp_path, 1) == TYPED


# ------------------------------------------------------------------ undo of thousands of captions
@pytest.mark.parametrize("verb", ["undo", "redo"])
def test_a_long_undo_shows_its_progress_and_rows_can_move_meanwhile(win, tmp_path, monkeypatch, verb):
    _add(win, tmp_path, [f"cat {i}" for i in range(6)])
    before, after = [f"cat {i}" for i in range(6)], [f"dog {i}" for i in range(6)]
    win._apply_changes(list(enumerate(after)), "find and replace")
    if verb == "redo":
        win.undo()
        before, after = after, before
    during = []

    class Progress(FakeProgress):
        def setValue(self, v):  # what the dialog's events can do: a row that is done goes, the ones after it move up
            super().setValue(v)
            during.append((win.writing, QApplication.overrideCursor() is not None))
            if v == 2:
                win.model.remove_rows([win.model.index_of[p] for p in list(win.model.index_of)
                                       if p.endswith("5.png" if verb == "undo" else "0.png")])
    FakeProgress.made = []
    monkeypatch.setattr(main_window, "QProgressDialog", Progress)
    monkeypatch.setattr(main_window, "PROGRESS_FROM", 5)
    monkeypatch.setattr(main_window, "PROGRESS_EVERY", 2)
    getattr(win, verb)()
    assert [_file(tmp_path, i) for i in range(6)] == before  # each image got its own caption back
    (box,) = FakeProgress.made
    assert box.hi == 6 and box.values == [0, 2, 4] and box.closed
    assert during == [(True, True)] * 3  # nothing else starts to write captions meanwhile
    assert win.writing is False and QApplication.overrideCursor() is None
    assert win.statusBar().currentMessage().endswith("find and replace: 6 caption(s)")
    monkeypatch.setattr(main_window, "PROGRESS_FROM", 6)
    getattr(win, "redo" if verb == "undo" else "undo")()
    assert len(FakeProgress.made) == 1  # a short one is over before a box is read


# ------------------------------------------------------------------ two open windows, one settings folder
@pytest.fixture
def app_dir(tmp_path, monkeypatch):
    folder = tmp_path / "appdata"
    folder.mkdir()
    _use(monkeypatch, config, folder)
    return folder


def _use(monkeypatch, cfg, folder):
    monkeypatch.setattr(cfg, "APP_DIR", folder)
    monkeypatch.setattr(cfg, "SETTINGS_FILE", folder / "settings.json")
    monkeypatch.setattr(cfg, "PROMPTS_FILE", folder / "prompts.json")


@pytest.fixture
def other(app_dir, monkeypatch):
    """captioner.config as a second process has it: the same files, but what it has read and saved is its own."""
    spec = importlib.util.spec_from_file_location("captioner.config_of_another_window", config.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    _use(monkeypatch, module, app_dir)
    return module


def _new(name, text="long text"):
    return {"name": name, "system": text, "user": "u"}


def test_prompts_saved_in_two_windows_are_all_kept(app_dir, other):
    here, there = config.load_prompts(), other.load_prompts()
    names = [p["name"] for p in here]
    here.append(_new("Mira"))
    assert config.save_prompts(here)
    there.append(_new("Landscape"))
    there[0]["system"] = "changed there"
    del there[1]
    assert other.save_prompts(there)  # wrote its own list: Mira was gone
    here[2]["user"] = "changed here"
    assert config.save_prompts(here)
    saved = json.loads((app_dir / "prompts.json").read_text(encoding="utf-8"))
    assert [p["name"] for p in saved] == [names[0], *names[2:], "Mira", "Landscape"]
    assert saved[0]["system"] == "changed there" and saved[1]["user"] == "changed here"
    assert config.load_prompts() == saved


def test_a_prompt_saved_under_one_name_in_two_windows_is_there_twice(app_dir, other):
    here, there = config.load_prompts(), other.load_prompts()
    here.append(_new("Mira", "of this window"))
    there.append(_new("Mira", "of the other"))
    assert config.save_prompts(here) and other.save_prompts(there) and other.save_prompts(there)
    mine = [p for p in config.load_prompts() if p["name"].startswith("Mira")]
    assert mine == [_new("Mira", "of the other"), _new("Mira (2)", "of this window")]


def test_one_window_writes_its_list_as_it_is(app_dir):
    twice = [_new("A", "1"), _new("A", "2"), _new("B")]  # a hand edit
    (app_dir / "prompts.json").write_text(json.dumps(twice), encoding="utf-8")
    p = config.load_prompts()
    del p[0]
    p.append(_new("C"))
    assert config.save_prompts(p) and config.load_prompts() == p == [twice[1], twice[2], _new("C")]
    assert config.save_prompts([]) and json.loads((app_dir / "prompts.json").read_text(encoding="utf-8")) == []


def test_closing_a_window_keeps_the_settings_saved_in_another(app_dir, other, boxes):
    w = main_window.MainWindow()  # it read the settings before the other one saved
    theirs = other.load_settings()
    mira, tom = fs.key_of("C:/data/mira"), fs.key_of("C:/data/tom")
    theirs.update(folder_settings={mira: fs.new_entry("C:/data/mira", system="for this folder", trigger="mira_v1")},
                  vast_api_key="new key", trigger="mira", prefix="mira, ")
    assert other.save_settings(theirs)
    w.s["folder_settings"] = {tom: fs.new_entry("C:/data/tom", trigger="tom_v2")}
    w.s["thumb_size"] = 200
    w.close()
    w.deleteLater()
    s = config.load_settings()
    assert set(s["folder_settings"]) == {mira, tom} and s["folder_settings"][mira]["system"] == "for this folder"
    assert s["vast_api_key"] == "new key" and s["thumb_size"] == 200
    assert (s["trigger"], s["prefix"]) == ("mira", "mira, ")  # not touched in the window that closed last


def test_settings_that_fit_each_other_come_from_one_window(app_dir, other):
    here, there = config.load_settings(), other.load_settings()
    here.update(trigger="mira", prefix="mira, ", model="a.gguf", mmproj="a-mmproj.gguf", flag_words="blurry")
    assert config.save_settings(here)
    there.update(trigger="tom", model="b.gguf")
    assert other.save_settings(there)
    s = config.load_settings()
    assert (s["trigger"], s["prefix"]) == ("tom", "") and (s["model"], s["mmproj"]) == ("b.gguf", "")
    assert s["flag_words"] == "blurry"


def test_a_folder_taken_out_of_the_folder_settings_stays_out(app_dir, other):
    table = {fs.key_of(f"C:/data/{n}"): fs.new_entry(f"C:/data/{n}", trigger=n) for n in ("a", "b")}
    first = config.load_settings()
    first["folder_settings"] = table
    assert config.save_settings(first)
    there = other.load_settings()
    assert config.save_settings(dict(first, folder_settings={fs.key_of("C:/data/b"): table[fs.key_of("C:/data/b")]}))
    there["max_tokens"] = 555
    assert other.save_settings(there)
    s = config.load_settings()
    assert set(s["folder_settings"]) == {fs.key_of("C:/data/b")} and s["max_tokens"] == 555


def test_a_settings_file_that_cant_be_read_now_isnt_written_over(app_dir, other, monkeypatch):
    here, there = config.load_settings(), other.load_settings()
    assert other.save_settings(dict(there, vast_api_key="new key"))
    real_open = open

    def locked(path, *a, **k):
        if str(path).endswith("settings.json"):
            raise PermissionError(13, "in use")
        return real_open(path, *a, **k)
    monkeypatch.setattr(config, "REPLACE_WAIT", 0)
    here["max_tokens"] = 555
    with monkeypatch.context() as m:
        m.setattr("builtins.open", locked)
        assert config.save_settings(here) is False
    assert config.save_settings(here)  # what could not be saved is still this window's change
    s = config.load_settings()
    assert s["vast_api_key"] == "new key" and s["max_tokens"] == 555


def test_a_save_waits_for_the_one_of_another_window_but_not_for_good(app_dir, monkeypatch):
    s = config.load_settings()
    lock = filelock.take(app_dir / "settings.lock")
    waited = []

    def sleep(seconds):
        waited.append(seconds)
        if len(waited) == 3:
            filelock.release(lock)
    monkeypatch.setattr(config, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    assert config.save_settings(dict(s, max_tokens=555)) and len(waited) == 3
    monkeypatch.setattr(config, "SHARE_WAIT", -1)
    lock = filelock.take(app_dir / "settings.lock")
    try:
        assert config.save_settings(dict(s, max_tokens=556))
    finally:
        filelock.release(lock)
    assert config.load_settings()["max_tokens"] == 556
