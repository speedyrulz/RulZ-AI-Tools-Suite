"""Regression tests of the second 2026-12 audit, captions and the grid: removing words (1, 2, 10), typing over a
file another program wrote (3), typed text whose save failed (4) or whose card is removed (5), deleting and
renaming tags (6, 7), long file names (9), "showing N" (11), Caption All from inside a box (12), accents in the
Words view (13) and the Failed chip (64)."""
import errno
import os
import unicodedata

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QAbstractItemDelegate, QApplication, QInputDialog, QMessageBox

from captioner import check, edits, model as model_mod, terms
from captioner.gridview import CaptionEditor
from captioner.model import ERROR, IDLE
from test_review_undo import CUT, _add, _file, _model
from test_terms import _click, _panel

T, W = terms.TAGS, terms.WORDS


# ------------------------------------------------------------------ 1, 2, 10: removing words
@pytest.mark.parametrize("caption, word, want", [
    # 1: tags and text elsewhere stay as they are
    ("1girl, blonde hair, :d, smile", "blonde hair", "1girl, :d, smile"),
    ("1girl, ;), blonde hair, smile", "blonde hair", "1girl, ;), smile"),
    ("1girl, blonde hair, ;), smile", "blonde hair", "1girl, ;), smile"),
    ("1girl, blonde hair, ;d", "blonde hair", "1girl, ;d"),
    ("1girl, !?, ..., blonde hair, smile", "blonde hair", "1girl, !?, ..., smile"),
    ("1girl, blonde hair, ..., !?", "blonde hair", "1girl, ..., !?"),
    ("a woman with blonde hair holds a .45 pistol", "blonde hair", "a woman with holds a .45 pistol"),
    ("blonde .45 pistol", "blonde", ".45 pistol"),
    ("a  b,,c, blonde, d", "blonde", "a  b,,c, d"),
    ("para one.\n\n, x blonde", "blonde", "para one.\n\n, x"),
    # around the word: one separator, also for two removed words in a row
    ("a, blonde, blonde, b", "blonde", "a, b"),
    ("a; blonde; b", "blonde", "a; b"),
    ("a, blonde...", "blonde", "a..."),
    # 10: a word that is a whole sentence takes its stop along, and a line end keeps no comma
    ("NSFW. A woman stands in a field.", "nsfw", "A woman stands in a field."),
    ("NSFW. NSFW. A cat.", "nsfw", "A cat."),
    ("A woman stands. Masterpiece. She smiles.", "masterpiece", "A woman stands. She smiles."),
    ("a cat. nsfw", "nsfw", "a cat."),
    ("line one, blonde\nline two", "blonde", "line one\nline two"),
    ("a,\nblonde,\nb", "blonde", "a,\nb"),
    ("tags, blonde\r\n\r\nProse.", "blonde", "tags\r\n\r\nProse."),
])
def test_removing_a_word_tidies_only_around_it(caption, word, want):
    assert edits.remove_words(caption, [word])[0] == want
    assert terms.delete_term(caption, word, W) == want  # the same in Tags and words


def test_a_removed_word_takes_its_possessive_along_and_spares_contractions():
    assert edits.remove_words("the woman's red coat, a woman", ["woman"]) == ("the red coat, a", 2)
    assert edits.remove_words("the woman\u2019s coat", ["woman"]) == ("the coat", 1)
    assert edits.remove_words("she can't dance", ["can"]) == ("she can't dance", 0)
    assert edits.remove_words("o'clock tower", ["clock"]) == ("o'clock tower", 0)


def test_flagged_words_find_possessives_but_not_contractions():
    find = check.word_finder(["anna", "can"])
    assert find("anna's dress") == "anna"
    assert find("she can't dance") is None and find("she can") == "can"
    assert check.missing_words("anna's dress", ["anna"]) == []


# ------------------------------------------------------------------ 6, 7: tags
def test_deleting_the_last_tag_of_a_line_keeps_the_line_break():
    assert terms.delete_term("1girl, solo\n\nA woman stands.", "solo") == "1girl\n\nA woman stands."
    assert terms.rename_term("girl, 1girl\nx", "1girl", "girl") == "girl\nx"
    assert terms.delete_term("a,\nsolo,\nb", "solo") == "a,\nb"


@pytest.mark.parametrize("caption, want", [
    ("blonde, blue eyes", "blonde hair, blue eyes"),
    ("blue eyes, blonde", "blue eyes, blonde hair"),
    ("x, blonde.", "x, blonde hair, blue eyes."),
    ("x, x, blonde, y", "x, x, blonde hair, blue eyes, y"),  # copies the rename didn't make stay
])
def test_renaming_a_tag_to_several_drops_second_copies(caption, want):
    assert terms.rename_term(caption, "blonde", "blonde hair, blue eyes") == want


def test_renaming_a_tag_to_itself_and_another():
    assert terms.rename_term("a, blonde", "blonde", "blonde, x") == "a, blonde, x"


def test_the_grid_filter_follows_a_tag_renamed_to_several(monkeypatch):
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Blonde  Hair, blue eyes", True)))
    fake, panel = _panel(["blonde, x", "y"])
    monkeypatch.setattr(panel, "_confirm", lambda *a: True)
    _click(panel, "blonde")
    asked = []
    panel.filter_requested.connect(lambda term, mode: asked.append(term))
    panel.rename_btn.click()
    assert fake.caps == ["Blonde  Hair, blue eyes, x", "y"]
    assert panel.active == asked[-1] == "blonde hair"  # a tag the captions have, not the whole text


# ------------------------------------------------------------------ 13: accents and vowel signs
@pytest.mark.parametrize("caption, words", [
    ("\u0939\u093f\u0928\u094d\u0926\u0940 \u092e\u0947\u0902", {"\u0939\u093f\u0928\u094d\u0926\u0940", "\u092e\u0947\u0902"}),
    (unicodedata.normalize("NFD", "caf\u00e9 au lait"), {"cafe\u0301", "au", "lait"}),
    ("\u0130stanbul street", {"istanbul", "street"}),
    ("\u2764\ufe0fcat don't", {"cat", "don't"}),
])
def test_words_are_whole_and_every_listed_word_is_found(caption, words):
    assert terms.words_of(caption) == words
    assert all(terms.has_term(caption, w, W) for w in words)
    assert not terms.has_term(caption, "cafe", W)  # part of a word


# ------------------------------------------------------------------ 9: long names
@pytest.mark.parametrize("code", [errno.ENAMETOOLONG, errno.EINVAL])
def test_a_caption_whose_temporary_name_is_too_long_is_written_in_place(tmp_path, monkeypatch, code):
    real = open

    def fake(path, *a, **k):
        if str(path).endswith(".tmp"):
            raise OSError(code, "name")
        return real(path, *a, **k)
    monkeypatch.setattr(model_mod, "open", fake, raising=False)
    model_mod.write_caption(str(tmp_path / "a.png"), "a cat")
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "a cat"


def test_other_errors_creating_the_temporary_file_are_raised(tmp_path, monkeypatch):
    def full(path, *a, **k):
        raise OSError(errno.ENOSPC, "disk full")
    monkeypatch.setattr(model_mod, "open", full, raising=False)
    with pytest.raises(OSError, match="disk full"):
        model_mod.write_caption(str(tmp_path / "a.png"), "a cat")


# ------------------------------------------------------------------ 3: typing over a file written elsewhere
def _type(m, row, text):
    return m.setData(m.index(row), text, Qt.EditRole)


def test_typing_over_a_caption_written_elsewhere_can_be_undone(win, tmp_path):
    _add(win, tmp_path, [None, "old"])
    (tmp_path / "0.txt").write_text("a tagger wrote this", encoding="utf-8")
    (tmp_path / "1.txt").write_text("changed elsewhere", encoding="utf-8")
    for row, disk in ((0, "a tagger wrote this"), (1, "changed elsewhere")):
        assert _type(win.model, row, "typed")
        assert _file(tmp_path, row) == "typed" == win.model.items[row]["caption"]
        assert f"{row}.txt" in win.log_view.toPlainText() and f"{row}.txt" in win.statusBar().currentMessage()
        win.undo()
        assert _file(tmp_path, row) == disk == win.model.items[row]["caption"]


def test_typing_without_a_change_elsewhere_says_nothing_and_reads_a_written_file_once(tmp_path, monkeypatch):
    m = _model(tmp_path, ["old"])
    told, reads = [], []
    m.disk_replaced.connect(told.append)
    _type(m, 0, "one")
    real = model_mod.read_caption
    monkeypatch.setattr(model_mod, "read_caption", lambda p: reads.append(p) or real(p))
    _type(m, 0, "two")  # the app wrote it: told by its stamp
    assert (told, reads, _file(tmp_path, 0)) == ([], [], "two")


def test_typing_after_the_file_was_deleted_elsewhere_just_saves(tmp_path):
    m = _model(tmp_path, ["old"])
    os.remove(tmp_path / "0.txt")
    _type(m, 0, "typed")
    assert _file(tmp_path, 0) == "typed"
    m.undo()
    assert _file(tmp_path, 0) == "old"


def test_text_typed_and_taken_back_does_not_replace_a_newer_file(tmp_path):
    m = _model(tmp_path, ["old"])
    (tmp_path / "0.txt").write_text("newer", encoding="utf-8")
    assert not _type(m, 0, "old")
    assert _file(tmp_path, 0) == "newer"


# ------------------------------------------------------------------ 4: a save that fails
def _open_box(win, row=0, typed=None):
    win.grid.edit(win.proxy.index(row, 0))
    ed = win.grid.indexWidget(win.proxy.index(row, 0))
    assert isinstance(ed, CaptionEditor)
    if typed is not None:
        ed.setPlainText(typed)
        ed.document().setModified(True)
    return ed


def _close_box(win, ed, hint=QAbstractItemDelegate.NoHint):
    if hint == QAbstractItemDelegate.NoHint:
        win.grid.card.commitData.emit(ed)  # what Qt does when the box loses the focus
    win.grid.card.closeEditor.emit(ed, hint)
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()


@pytest.fixture
def locked(monkeypatch):
    """Caption files can't be written while locked[0] is True."""
    state, real = [True], model_mod.write_caption

    def write(path, text):
        if state[0]:
            raise PermissionError(13, "locked")
        real(path, text)
    monkeypatch.setattr(model_mod, "write_caption", write)
    return state


def test_text_whose_save_failed_is_back_when_the_box_opens_again(win, tmp_path, monkeypatch, locked):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda p, title, text, *a: said.append(text)))
    _add(win, tmp_path, ["old"])
    _close_box(win, _open_box(win, typed="typed"))
    assert len(said) == 1 and said[0].startswith("Could not write")  # without PySide's own words before it
    assert "kept" in said[0] and win.model.items[0]["caption"] == "old"
    ed = _open_box(win)
    assert ed.toPlainText() == "typed"
    locked[0] = False
    _close_box(win, ed)  # nothing typed again: closing it saves
    assert _file(tmp_path, 0) == "typed" and len(said) == 1
    assert _open_box(win).document().isModified() is False


def test_kept_text_goes_with_esc_and_with_a_newer_caption(win, tmp_path, boxes, locked):
    _add(win, tmp_path, ["old"])
    _close_box(win, _open_box(win, typed="typed"))
    ed = _open_box(win)
    QApplication.sendEvent(ed, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()
    ed = _open_box(win)
    assert ed.toPlainText() == "old"
    ed.setPlainText("typed")
    ed.document().setModified(True)
    _close_box(win, ed)
    locked[0] = False
    win.model.set_caption(0, "from a job")
    assert _open_box(win).toPlainText() == "from a job"  # an old draft must not overwrite it


def test_kept_text_does_not_hide_a_caption_shown_for_the_first_time(tmp_path):
    m = _model(tmp_path, ["on disk"])
    m.items[0].update(caption="", unreadable="locked", status=ERROR)
    with pytest.raises(RuntimeError, match="now shown"):
        _type(m, 0, "typed")
    assert m.items[0]["caption"] == "on disk" and m.index(0).data(model_mod.UnsavedRole) is None


def test_a_box_whose_save_failed_stays_open_when_a_command_commits_it(win, tmp_path, locked):
    _add(win, tmp_path, ["old"])
    ed = _open_box(win, typed="typed")
    win._commit_open_editors()
    assert not ed.isHidden() and ed.toPlainText() == "typed"
    locked[0] = False
    win._commit_open_editors()
    assert ed.isHidden() and _file(tmp_path, 0) == "typed"


# ------------------------------------------------------------------ 5: Remove Selected with an open box
def test_remove_selected_saves_the_open_box_first(win, tmp_path):
    _add(win, tmp_path, [None, None])
    win.proxy.set_filter(mode="missing")  # with its new caption the image leaves the filter, and the selection
    win.grid.setCurrentIndex(win.proxy.index(0, 0))
    _open_box(win, typed="typed")
    win.remove_selected()
    assert _file(tmp_path, 0) == "typed"
    assert [os.path.basename(it["path"]) for it in win.model.items] == ["1.png"]


def test_remove_selected_stops_when_the_open_box_cant_be_saved(win, tmp_path, boxes, locked):
    _add(win, tmp_path, ["old", "x"])
    win.grid.setCurrentIndex(win.proxy.index(0, 0))
    ed = _open_box(win, typed="typed")
    win.remove_selected()
    assert len(win.model.items) == 2 and ed.toPlainText() == "typed" and boxes == ["Save failed"]


def test_clear_list_saves_the_open_box_first(win, tmp_path):
    _add(win, tmp_path, ["old"])
    _open_box(win, typed="typed")
    win.clear_list()  # the fixture answers Yes
    assert not win.model.items and _file(tmp_path, 0) == "typed"


# ------------------------------------------------------------------ 11, 12: the filter after typing
def test_showing_n_is_right_after_the_typed_card_leaves_the_grid(win, tmp_path):
    _add(win, tmp_path, [None, None, None])
    win.proxy.set_filter(mode="missing")
    win._update_stats()
    _close_box(win, _open_box(win, typed="a cat"))
    assert win.proxy.rowCount() == 2 and win.stats.text().endswith("showing 2")


def test_caption_all_from_inside_a_box_leaves_out_what_the_filter_hides_now(win, tmp_path, monkeypatch):
    _add(win, tmp_path, [None, None])
    win.proxy.set_filter(mode="missing")
    jobs = []
    monkeypatch.setattr(win, "_start_local_job", lambda rows, *a: jobs.append(rows))
    monkeypatch.setattr(win, "current_settings", lambda s=win.current_settings(): dict(s, skip_existing=False))
    _open_box(win, typed="a cat")
    win.caption("all")
    assert jobs == [[1]] and win.stats.text().endswith("showing 1")


def test_caption_selected_from_inside_a_box_keeps_its_selection(win, tmp_path, monkeypatch):
    _add(win, tmp_path, [None, None])
    win.proxy.set_filter(mode="missing")
    jobs = []
    monkeypatch.setattr(win, "_start_local_job", lambda rows, *a: jobs.append(rows))
    win.grid.setCurrentIndex(win.proxy.index(0, 0))
    _open_box(win, typed="a cat")
    win.caption("selected")
    assert jobs == [[0]]


# ------------------------------------------------------------------ 64: the Failed chip
def test_a_flagged_image_that_fails_is_told(tmp_path):
    m = _model(tmp_path, [CUT])
    m.recheck()
    assert m.review == 1
    told = []
    m.stats_changed.connect(lambda: told.append(1))
    m.set_status(m.items[0]["path"], ERROR)
    m.recheck()
    assert told == [1]
    m.recheck()
    assert told == [1]  # nothing new
    m.set_statuses([0], IDLE)
    m.recheck()
    assert told == [1, 1]
