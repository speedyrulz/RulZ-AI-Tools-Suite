"""Photos that are missing (offscreen): the question after a scan, its answers, the warning on the Library page."""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QLabel, QPushButton

from rulz import duplicates, scanner
from rulz.ui import dialogs


def _wait(qapp, cond, timeout=60):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


def _settle(qapp, window, seconds=0.3):
    """Wait for the jobs, and for what is started "soon" after them."""
    _wait(qapp, lambda: not window.scanner.running, 120)
    end = time.monotonic() + seconds
    while time.monotonic() < end or window.scanner.running:
        qapp.processEvents()
        time.sleep(0.01)


class Dialogs:
    """Stands in for dialogs.run: records what a dialog says and clicks the buttons named in ``answers``, one dialog
    after the other (None, or no answer left: the dialog is closed without one)."""

    def __init__(self, monkeypatch):
        self.seen: list[tuple[str, str]] = []
        self.answers: list = []
        monkeypatch.setattr(dialogs, "run", self.run)

    def run(self, dlg):
        self.seen.append((dlg.windowTitle(), "\n".join(w.text() for w in dlg.findChildren(QLabel))))
        answer = self.answers.pop(0) if self.answers else None
        if answer is None:
            dlg.reject()
        elif callable(answer):
            answer(dlg)
        else:
            next(b for b in dlg.findChildren(QPushButton) if b.text() == answer).click()
        accepted = dlg.result() == QDialog.Accepted
        dlg.deleteLater()
        return accepted

    @property
    def titles(self) -> list[str]:
        return [t for t, _ in self.seen]


@pytest.fixture
def asked(monkeypatch):
    return Dialogs(monkeypatch)


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    if win.scanner.running:
        win.scanner.stop()
        _wait(qapp, lambda: not win.scanner.running)
    win.close()
    win.db.close()


def _library(qapp, window, tmp_path, n=14, name="pics"):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    rng = np.random.default_rng(len(name))
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (60, 80, 3), np.uint8)).save(folder / f"q{i:02d}.jpg")
    window.db.add_folder(str(folder))
    window.scanner.scan()
    _settle(qapp, window)
    return folder


def _lose(folder, n=12):
    for path in sorted(folder.iterdir())[:n]:
        path.unlink()


def _scan(qapp, window):
    window.scanner.scan()
    _settle(qapp, window)


def _count(window):
    return window.db.one("SELECT COUNT(*) FROM photos")[0]


def test_not_now_keeps_them_and_is_not_asked_again(qapp, window, asked, tmp_path):
    folder = _library(qapp, window, tmp_path)
    _lose(folder)
    asked.answers = ["Not now"]
    _scan(qapp, window)
    assert asked.titles == ["Photos are missing"]
    assert asked.seen[0][1].split("\n")[1] == (
        f"12 of 14 photos in {folder} are not there any more. RulZ kept their names, albums and favourites.")
    assert _count(window) == 14 and scanner.held_folders(window.db)[0].asked
    _scan(qapp, window)
    assert asked.titles == ["Photos are missing"]  # once

    window.navigate(window.LIBRARY)
    item = window.library.list.item(0)
    assert item.text().endswith("14 photos · 12 photos missing, kept")
    (_, frame, text, decide), = window.library.held_rows
    assert frame.objectName() == "Warning" and frame.isVisibleTo(window)
    assert text.text() == f"RulZ kept 12 photos of {folder} whose files are missing."
    decide.click()  # asks although it was answered
    assert asked.titles == ["Photos are missing"] * 2
    assert _count(window) == 14


def test_escape_means_not_now(qapp, window, asked, tmp_path):
    from PySide6.QtTest import QTest

    folder = _library(qapp, window, tmp_path)
    _lose(folder)
    asked.answers = [lambda dlg: QTest.keyClick(dlg, Qt.Key_Escape)]
    _scan(qapp, window)
    assert _count(window) == 14 and scanner.held_folders(window.db)[0].asked


def test_the_question_has_one_primary_button(qapp, data_dir):
    dlg = dialogs.HeldDialog(None, "D:\\Pics", 1234, 5000, "photos")
    buttons = {b.text(): b for b in dlg.findChildren(QPushButton)}
    assert set(buttons) == {"Find folder…", "Remove them", "Not now"}
    assert [t for t, b in buttons.items() if b.property("primary")] == ["Find folder…"]
    assert buttons["Remove them"].property("danger") and buttons["Find folder…"].isDefault()
    assert dlg.text.text().startswith("1,234 of 5,000 photos in D:\\Pics are not there")
    one = dialogs.HeldDialog(None, "D:\\Pics", 1, 20, "items")
    assert one.text.text() == ("1 of 20 items in D:\\Pics is not there any more. RulZ kept its names, albums and "
                               "favourites.")


def test_remove_asks_twice(qapp, window, asked, tmp_path):
    folder = _library(qapp, window, tmp_path)
    _lose(folder)
    # "Remove them", then no: back at the first question; then yes
    asked.answers = ["Remove them", "Cancel", "Remove them", "Remove them"]
    _scan(qapp, window)
    assert asked.titles == ["Photos are missing", "Remove them for good?", "Photos are missing",
                            "Remove them for good?"]
    second = asked.seen[1][1]
    assert "names, albums and favourites of these 12 photos are removed from RulZ for good" in second
    assert "Undo doesn't cover this" in second and "deletes no files" in second
    assert _count(window) == 2 and not scanner.held_folders(window.db)
    window.navigate(window.LIBRARY)
    assert not window.library.held_rows and "missing" not in window.library.list.item(0).text()


def test_saying_no_to_the_second_question_removes_nothing(qapp, window, asked, tmp_path):
    folder = _library(qapp, window, tmp_path)
    _lose(folder)
    asked.answers = ["Remove them", "Cancel", "Not now"]
    _scan(qapp, window)
    assert _count(window) == 14 and len(scanner.held_folders(window.db)) == 1


def test_find_folder_from_the_question(qapp, window, asked, tmp_path, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    moved = tmp_path / "moved"
    moved.mkdir()
    for path in sorted(folder.iterdir())[:12]:  # the folder itself stays, so the scan can look at it
        path.rename(moved / path.name)
    picks = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: picks.append(a[1]) or "")
    asked.answers = ["Find folder…"]
    _scan(qapp, window)
    assert picks == ["Where is this folder now?"]
    assert not scanner.held_folders(window.db)[0].asked  # nothing chosen: asked again after the next scan


def test_no_question_while_another_dialog_is_open(qapp, window, asked, tmp_path, monkeypatch):
    folder = _library(qapp, window, tmp_path)
    _lose(folder)
    other = QDialog(window)
    other.setModal(True)
    other.show()
    _wait(qapp, lambda: qapp.activeModalWidget() is other)
    asked.answers = ["Not now"]
    _scan(qapp, window)
    assert not asked.seen
    other.close()
    _wait(qapp, lambda: asked.seen, 10)
    assert asked.titles == ["Photos are missing"]


def test_tab_reaches_decide_right_after_the_folder_buttons(qapp, window):
    from PySide6.QtTest import QTest

    window.navigate(window.LIBRARY)
    page = window.library
    kept = [SimpleNamespace(folder_id=i, path=f"D:\\f{i}", missing=12) for i in (1, 2)]
    window.activateWindow()
    for held in (kept[:1], kept):  # the lines are made again when they change
        page._show_held(held)
        qapp.processEvents()
        page.add_btn.setFocus()  # with no folder selected the other folder buttons are off
        _wait(qapp, lambda: qapp.focusWidget() is page.add_btn, 10)
        for expected in [*(row[-1] for row in page.held_rows), page.scan_btn]:
            QTest.keyClick(qapp.focusWidget(), Qt.Key_Tab)
            assert qapp.focusWidget() is expected


def test_each_folder_is_asked_about_once(qapp, window, asked, tmp_path):
    first = _library(qapp, window, tmp_path, name="one")
    second = _library(qapp, window, tmp_path, name="second")
    _lose(first)
    _lose(second)
    asked.answers = ["Not now", "Not now"]
    _scan(qapp, window)
    _settle(qapp, window)
    assert asked.titles == ["Photos are missing"] * 2
    assert str(first) in asked.seen[0][1] and str(second) in asked.seen[1][1]
    window.navigate(window.LIBRARY)
    assert len(window.library.held_rows) == 2


# ---- a missing photo whose name another file has ---------------------------------------------------------------------
@pytest.fixture
def nameless(qapp, window, asked, tmp_path):
    """The id of a kept photo whose name another file has now."""
    folder = _library(qapp, window, tmp_path)
    pid = window.db.one("SELECT id FROM photos WHERE path=?", (str(folder / "q00.jpg"),))[0]
    _lose(folder)
    asked.answers = ["Not now", "Not now"]
    _scan(qapp, window)
    rng = np.random.default_rng(99)
    Image.fromarray(rng.integers(0, 255, (60, 80, 3), np.uint8)).save(folder / "q00.jpg")
    _scan(qapp, window)
    path = window.db.photo(pid).path
    assert ".missing" in path and scanner.unparked(path) == str(folder / "q00.jpg")
    return pid


def test_the_viewer_shows_where_it_was(qapp, window, nameless, tmp_path):
    window.open_viewer([nameless], 0)
    viewer = window.viewer
    _wait(qapp, lambda: not viewer._loading, 10)
    assert viewer.title.text() == "q00.jpg"
    assert str(tmp_path / "pics") in viewer.details.text() and ".missing" not in viewer.details.text()
    message = viewer.canvas.message.replace("\\\\", "\\")  # the error quotes the path: twice as many on Windows
    assert message.startswith("Can't open this photo") and str(tmp_path / "pics" / "q00.jpg") in message


def test_show_in_folder_opens_the_folder_it_was_in(window, nameless, tmp_path, monkeypatch):
    from rulz.ui import common

    opened, said = [], []
    path = window.db.photo(nameless).path
    monkeypatch.setattr(common.os, "startfile", opened.append, raising=False)
    monkeypatch.setattr(common.subprocess, "Popen", lambda *a, **k: pytest.fail("the file there is another photo"))
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: said.append(text))
    common.show_in_explorer(path)
    assert opened == [str(tmp_path / "pics")] and not said
    (tmp_path / "pics").rename(tmp_path / "away")
    common.show_in_explorer(path)

    def startfile(_path):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    monkeypatch.setattr(common.os, "startfile", startfile, raising=False)
    common.open_default(path)
    assert len(said) == 2 and all(f"\n{tmp_path / 'pics' / 'q00.jpg'}\n" in s and "can't be found" in s for s in said)


def test_copied_paths_and_duplicates_have_the_name_it_had(qapp, window, nameless, tmp_path):
    from PySide6.QtGui import QGuiApplication
    from rulz.ui.duplicates_page import _View

    was = str(tmp_path / "pics" / "q00.jpg")
    window.navigate(window.PHOTOS)
    page = window.photos
    _wait(qapp, lambda: any(t.key == nameless for t in page.grid.flat), 10)
    page.grid.selected = {nameless}
    page._copy_paths()
    assert QGuiApplication.clipboard().text() == was
    member = duplicates.Member(nameless, window.db.photo(nameless).path, 10, 80, 60, None, 0.0, "x")
    section = _View._section(None, duplicates.Group(duplicates.IDENTICAL, [member]))
    assert section.title == "q00.jpg" and section.tiles[0].caption == "pics"
    assert section.tiles[0].tip.startswith(was + "\n")


def test_send_to_says_that_it_is_gone(qapp, window, nameless, monkeypatch):
    from rulz import rulz_sendto

    said = []
    monkeypatch.setattr(rulz_sendto, "path_problem", lambda kind, p: "not allowed" if "?" in p else None)
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: said.append(text))
    window.send_to_preparer([window.db.photo(nameless).path])
    _wait(qapp, lambda: said, 10)
    assert "1 photo left out because the file is gone" in said[0]


def test_dragging_it_out_gives_no_made_up_path(window, nameless, monkeypatch):
    from rulz.ui import dragout

    dragged = []

    class Drag:
        def __init__(self, _source):
            pass

        def __getattr__(self, name):
            return lambda *a: dragged.append(a[0].urls()) if name == "setMimeData" else None

    monkeypatch.setattr(dragout, "QDrag", Drag)
    path = window.db.photo(nameless).path
    dragout.drag_files(window, [path])
    assert not dragged
    real = window.db.one("SELECT path FROM photos WHERE path=?", (scanner.unparked(path),))[0]
    dragout.drag_files(window, [path, real])
    assert [os.path.normpath(u.toLocalFile()) for u in dragged[0]] == [real]
