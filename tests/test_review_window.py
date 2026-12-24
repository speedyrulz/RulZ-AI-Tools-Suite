"""The review window: which captions it steps through, keep / revert / edit, refused writes and the changed words."""
import os
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from captioner import config, restore, review_window
from captioner.model import caption_path, read_caption, tidy, write_caption
from captioner.review_window import ReviewWindow, changed_words


class Host:
    """What the main window does with a write: refuse unless the caption is still the expected one, then write."""

    def __init__(self):
        self.calls, self.many, self.finished, self.refuse = [], [], 0, ""

    def put(self, path, text, has_file, expect, expect_file, label):
        self.calls.append((os.path.basename(path), text, has_file, expect, expect_file))
        if self.refuse:
            return self.refuse
        current, exists = read_caption(path)
        if tidy(current) != tidy(expect) or exists != expect_file:
            return "The caption changed meanwhile."
        if has_file:
            write_caption(path, text)
        elif exists:
            os.remove(caption_path(path))
        return ""

    def put_done(self):
        self.finished += 1


def png(path, colour="green"):
    img = QImage(60, 40, QImage.Format_RGB32)
    img.fill(QColor(colour))
    assert img.save(str(path))
    return str(path)


def change(tmp_path, name, before="old words", after="new words", now=..., had_file=True, image=True):
    """A Change whose image and caption file are on disk; `now` is what the file holds (None: no file)."""
    path = str(tmp_path / f"{name}.png")
    if image:
        png(path)
    now = after if now is ... else now
    if now is not None:
        write_caption(path, now)
    return restore.Change(path, before if had_file else "", had_file, after, True)


def txt(c):
    return read_caption(c.path)[0]


def wait(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


def opened(changes, host=None):
    w = ReviewWindow(changes, "Caption all", host or Host())
    w.show()
    wait(lambda: not w.loading_picture())
    return w


def key(w, k, mods=Qt.NoModifier, target=None):
    QTest.keyClick(target or w, k, mods)


def name(w):
    return os.path.basename(w.items[w.index]["change"].path)


def three(tmp_path):
    return [change(tmp_path, f"img{i}", f"old {i}", f"new {i}") for i in range(3)]


def test_steps_through_what_differs_and_counts_the_rest(tmp_path):
    changes = [change(tmp_path, "a"), change(tmp_path, "same", now="old words"),
               change(tmp_path, "other", now="someone else"), change(tmp_path, "gone", image=False)]
    w = opened(changes)
    assert [os.path.basename(i["change"].path) for i in w.items] == ["a.png", "other.png"]
    assert w.hint_count.text() == ("2 captions to go through. 1 already as before: not shown. "
                                   "1 whose image is gone: not shown.")
    assert w.position.text() == "1 of 2" and "Not reviewed yet" in w.state_line.text()
    assert w.before.toPlainText() == "old words" and w.now.toPlainText() == "new words"
    assert w.before.isReadOnly() and not w.now.isReadOnly()
    w.step(1)
    assert "Changed since the run" in w.state_line.text() and w.now.toPlainText() == "someone else"
    assert w.keep_btn.objectName() == "primary" and w.revert_btn.objectName() != "primary"


def test_nothing_to_review(tmp_path):
    w = opened([change(tmp_path, "same", now="old words")])
    assert w.name.full == "Nothing to review" and not w.keep_btn.isEnabled() and not w.revert_btn.isEnabled()
    for k in (Qt.Key_K, Qt.Key_R, Qt.Key_E, Qt.Key_Right):
        key(w, k)
    w.close()
    assert not w.isVisible()


def test_keep_writes_nothing_and_moves_on(tmp_path):
    host = Host()
    w = opened(three(tmp_path), host)
    key(w, Qt.Key_K)
    key(w, Qt.Key_K)
    assert name(w) == "img2.png" and w.progress.text() == "2 kept, 0 reverted" and host.calls == []
    key(w, Qt.Key_K)  # the last one: stays
    assert name(w) == "img2.png" and w.progress.text() == "3 kept, 0 reverted" and "Kept" in w.state_line.text()


def test_revert_and_undo_the_revert(tmp_path):
    host, changes = Host(), three(tmp_path)
    w = opened(changes, host)
    key(w, Qt.Key_R)
    assert txt(changes[0]) == "old 0" and w.now.toPlainText() == "old 0"
    assert host.calls[-1] == ("img0.png", "old 0", True, "new 0", True)
    assert w.progress.text() == "0 kept, 1 reverted" and w.revert_btn.text() == "Undo revert"
    assert name(w) == "img0.png" and "Reverted" in w.state_line.text()
    key(w, Qt.Key_R)
    assert txt(changes[0]) == "new 0" and w.progress.text() == "0 kept, 0 reverted"
    assert w.revert_btn.text() == "Revert"


def test_undoing_a_revert_puts_back_what_was_replaced(tmp_path):
    c = change(tmp_path, "a", now="edited by hand")
    w = opened([c])
    w.revert()
    assert txt(c) == "old words"
    w.revert()
    assert txt(c) == "edited by hand"


def test_no_caption_file_before(tmp_path):
    c = change(tmp_path, "a", had_file=False)
    host = Host()
    w = opened([c], host)
    assert w.before.toPlainText() == "" and w.before.placeholderText() == "There was no caption file"
    w.revert()
    assert not os.path.exists(caption_path(c.path)) and os.path.exists(c.path)
    assert host.calls[-1][1:3] == ("", False)
    w.revert()
    assert txt(c) == "new words"
    assert host.calls[-1][3:] == ("", False)


def test_edit_with_the_keys(tmp_path):
    host, changes = Host(), three(tmp_path)
    w = opened(changes, host)
    key(w, Qt.Key_E)
    assert w.focusWidget() is w.now
    QTest.keyClicks(w.now, " kre")  # letters are only letters in the box
    assert w.now.toPlainText() == "new 0 kre" and host.calls == [] and w.progress.text() == "0 kept, 0 reverted"
    key(w, Qt.Key_Escape, target=w.now)
    assert w.isVisible() and w.focusWidget() is w.view and w.now.toPlainText() == "new 0 kre"
    assert txt(changes[0]) == "new 0"  # not saved yet
    key(w, Qt.Key_Right)
    assert txt(changes[0]) == "new 0 kre" and name(w) == "img1.png"
    w.now.setFocus()
    QTest.keyClicks(w.now, "!")
    key(w, Qt.Key_Return, Qt.ControlModifier, target=w.now)
    assert txt(changes[1]) == "new 1!" and name(w) == "img2.png"
    key(w, Qt.Key_PageUp, target=w.now)
    assert name(w) == "img1.png" and "Edited here" in w.state_line.text()
    key(w, Qt.Key_PageDown, target=w.before)
    assert name(w) == "img2.png"


def test_typed_text_is_saved_before_a_revert_and_on_close(tmp_path):
    host, changes = Host(), three(tmp_path)
    w = opened(changes, host)
    w.now.selectAll()
    w.now.insertPlainText("typed")
    w.revert()
    assert [c[1] for c in host.calls] == ["typed", "old 0"]
    w.revert()
    assert txt(changes[0]) == "typed"
    w.now.selectAll()
    w.now.insertPlainText("typed again")
    w.close()
    assert not w.isVisible() and txt(changes[0]) == "typed again" and host.finished == 1


def test_untouched_text_is_not_written(tmp_path):
    host = Host()
    w = opened(three(tmp_path), host)
    w.now.insertPlainText("x")
    w.now.textCursor().deletePreviousChar()
    w.step(1)
    w.close()
    assert host.calls == []


def test_refused_revert_shows_why_and_reads_again(tmp_path):
    c = change(tmp_path, "a")
    host = Host()
    w = opened([c], host)
    write_caption(c.path, "another program")
    w.revert()
    assert txt(c) == "another program" and w.now.toPlainText() == "another program"
    assert "changed meanwhile" in w.error.text() and "Changed since the run" in w.state_line.text()
    assert w.progress.text() == "0 kept, 0 reverted"


def test_typed_text_is_never_written_over_an_unseen_caption(tmp_path, monkeypatch):
    changes = three(tmp_path)
    w = opened(changes)
    w.now.selectAll()
    w.now.insertPlainText("mine")
    write_caption(changes[0].path, "theirs")
    for _ in range(2):  # stepping again and again does not write over it
        w.step(1)
        assert name(w) == "img0.png" and txt(changes[0]) == "theirs" and w.now.toPlainText() == "mine"
    assert "theirs" in w.error.text() and "Ctrl+Enter" in w.error.text()
    w.save_and_next()  # asked for, after having been shown
    assert txt(changes[0]) == "mine" and name(w) == "img1.png"


def test_close_twice_on_a_failed_save_asks_to_discard(tmp_path, monkeypatch):
    host, changes = Host(), three(tmp_path)
    host.refuse = "A job is running."
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda p, title, *a: asked.append(title) or answer[0]))
    answer = [QMessageBox.No]
    w = opened(changes, host)
    w.now.selectAll()
    w.now.insertPlainText("mine")
    w.close()
    assert w.isVisible() and asked == [] and "A job is running" in w.error.text() and w.now.toPlainText() == "mine"
    w.close()
    assert w.isVisible() and asked == ["Discard the typed caption?"]
    answer[0] = QMessageBox.Yes
    w.close()
    assert not w.isVisible() and txt(changes[0]) == "new 0" and host.finished == 1


def test_changed_words():
    before, now = "a red cat, sitting", "a black cat sitting down"
    removed, added = changed_words(before, now)
    assert [before[a:b] for a, b in removed] == ["red", ","]
    assert [now[a:b] for a, b in added] == ["black", "down"]
    assert changed_words("same words", "same\nwords") == ([], [])


def test_marks_sit_on_the_changed_words_and_do_not_rest_on_colour(tmp_path):
    w = opened([change(tmp_path, "a", "\U0001F600 red cat", "\U0001F600 black cat")])
    (gone,), (new,) = w.before.extraSelections(), w.now.extraSelections()
    assert gone.cursor.selectedText() == "red" and gone.format.fontStrikeOut()
    assert new.cursor.selectedText() == "black" and new.format.fontUnderline()
    w.now.selectAll()
    w.now.insertPlainText("\U0001F600 black cat and dog")
    wait(lambda: len(w.now.extraSelections()) == 2)
    assert [s.cursor.selectedText() for s in w.now.extraSelections()] == ["black", "and dog"]
    w.now.document().setModified(False)


def test_picture_and_clip(tmp_path, monkeypatch):
    changes = [change(tmp_path, "a")]
    clip = str(tmp_path / "clip.mp4")
    open(clip, "wb").close()
    write_caption(clip, "new")
    changes.append(restore.Change(clip, "old", True, "new", True))

    def broken(*a, **k):
        raise RuntimeError("no ffmpeg")

    monkeypatch.setattr(review_window.video, "extract_frames", broken)
    w = opened(changes)
    wait(lambda: w.view.image is not None)
    w.step(1)
    wait(lambda: not w.loading_picture())
    assert w.view.image is None and w.view.message == "Video clip"
    w.step(-1)
    w.step(1)
    w.step(-1)  # faster than the reading: the last one asked for is shown
    wait(lambda: not w.loading_picture())
    assert w.view.image is not None


def test_cancelling_the_reading_of_many_closes_the_window(tmp_path, monkeypatch):
    monkeypatch.setattr(review_window, "PROGRESS_FROM", 1)
    monkeypatch.setattr(review_window, "PROGRESS_EVERY", 1)
    changes = three(tmp_path)
    w = ReviewWindow(changes, "Caption all", Host())  # not cancelled: all read behind a progress box
    assert len(w.items) == 3
    w.close()
    monkeypatch.setattr(review_window.QProgressDialog, "wasCanceled", lambda self: True)
    host = Host()
    w = ReviewWindow(changes, "Caption all", host)
    assert w.exec() == 0 and host.calls == []


def test_reviews_a_real_restore_point(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_DIR", tmp_path / "app")
    c = change(tmp_path, "a", had_file=False)
    point = restore.begin(restore.RUN, "caption all")
    point.log([(c.path, "", False, "new words", True)])
    point.close()
    w = opened(restore.load(point.id))
    assert len(w.items) == 1
    w.revert()
    assert restore.state(restore.load(point.id)[0])[0] == restore.SAME and os.path.exists(c.path)
    w.revert()
    assert txt(c) == "new words"


def test_a_long_file_name_is_shortened_not_cut_off(tmp_path):
    w = opened([change(tmp_path, "a_very_long_file_name_" * 6)])
    w.resize(900, 600)
    QApplication.processEvents()
    assert "…" in w.name.text() and w.name.text().endswith(".png") and w.name.toolTip() == w.name.full


@pytest.fixture(autouse=True)
def _delete_windows():
    yield
    for w in QApplication.topLevelWidgets():
        if isinstance(w, ReviewWindow):
            w.now.document().setModified(False)
            w.close()
            w.deleteLater()
    QApplication.processEvents()
