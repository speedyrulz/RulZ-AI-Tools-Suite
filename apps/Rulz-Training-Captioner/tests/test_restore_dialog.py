"""The restore points window: the list of points, what is ticked, restoring through the host and deleting."""
import os
import threading
import time

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from captioner import config, restore, restore_dialog
from captioner.model import write_caption
from captioner.restore_dialog import BEFORE, NOTE, NOW, TICK, RestoreDialog


def info(id, label="caption all", count=3, active=False, created=1_790_000_000.0):
    return restore.Info(id, created, label, restore.RUN, count, active)


def change(tmp_path, name, now="new words", image=True, had_file=True):
    path = str(tmp_path / f"{name}.png")
    if image:
        with open(path, "wb") as f:  # only has to be there
            f.write(b"x")
    if now is not None:
        write_caption(path, now)
    return restore.Change(path, "old words" if had_file else "", had_file, "new words", True)


class Store:
    """Stands in for the folder of restore points."""

    def __init__(self, monkeypatch):
        self.infos, self.changes, self.deleted = [], {}, 0
        monkeypatch.setattr(restore, "points", lambda: list(self.infos))
        monkeypatch.setattr(restore, "load", lambda id: list(self.changes[id]))
        monkeypatch.setattr(restore, "delete_all", self.delete_all)

    def add(self, info, changes):
        self.infos.append(info)
        self.changes[info.id] = changes

    def delete_all(self):
        n = len(self.infos)
        self.infos.clear()
        self.deleted += 1
        return n, 0


class Host:
    def __init__(self):
        self.many, self.result = [], None

    def put_many(self, items, label):
        self.many.append((items, label))
        return self.result


@pytest.fixture
def store(monkeypatch):
    return Store(monkeypatch)


@pytest.fixture
def asked(monkeypatch):
    """Question boxes are recorded and answered with asked.answer; warnings are recorded."""
    class Asked(list):
        answer = QMessageBox.Yes

    seen = Asked()
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda p, title, text, *a: seen.append(text) or seen.answer))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda p, title, text, *a: seen.append(text)))
    return seen


@pytest.fixture(autouse=True)
def _delete_windows():
    yield
    for w in QApplication.topLevelWidgets():
        if isinstance(w, RestoreDialog):
            w.close()
            w.deleteLater()
    QApplication.processEvents()


def wait(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


def opened(host=None):
    w = RestoreDialog(host or Host())
    w.show()
    wait(lambda: not w.busy())
    return w


def mixed(tmp_path):
    """One caption of each kind."""
    return [change(tmp_path, "changed"), change(tmp_path, "same", now="old words"),
            change(tmp_path, "since", now="by hand"), change(tmp_path, "gone", image=False),
            change(tmp_path, "changed2", had_file=False)]


def cells(w, col):
    return [w.model.index(r, col).data() for r in range(w.model.rowCount())]


def ticks(w):
    return [w.model.index(r, TICK).data(Qt.CheckStateRole) for r in range(w.model.rowCount())]


def names(rows):
    return [os.path.basename(i[0]) for i in rows]


def test_empty_state(store):
    w = opened()
    assert w.stack.currentWidget() is w.empty and w.empty.text().startswith("No restore points yet.")
    assert not w.restore_btn.isEnabled() and not w.step_btn.isEnabled() and not w.delete_btn.isEnabled()


def test_lists_points_and_cannot_open_one_in_use(store, tmp_path):
    store.add(info("busy", count=1, active=True), [])
    store.add(info("a", "find and replace", count=1), [change(tmp_path, "a")])
    w = opened()
    assert w.list.count() == 2 and "in use" in w.list.item(0).text() and "1 caption" in w.list.item(0).text()
    assert not w.list.item(0).flags() & (Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    assert "Find and replace" in w.list.item(1).text() and w.list.currentRow() == 1
    assert w.model.rowCount() == 1


def test_table_ticks_only_what_still_holds_the_new_caption(store, tmp_path):
    store.add(info("a", count=5), mixed(tmp_path))
    w = opened()
    assert cells(w, 1) == ["changed.png", "since.png", "gone.png", "changed2.png"]  # the unchanged one is counted
    assert ticks(w) == [Qt.Checked, Qt.Unchecked, None, Qt.Checked]
    assert cells(w, NOTE) == [None, "Changed since", "Image is gone", None]
    assert cells(w, BEFORE)[3] == "(no caption file)" and cells(w, NOW)[1] == "by hand"
    assert "1 already as before: not listed." in w.status.text() and "1 changed since: not ticked." in w.status.text()
    assert w.restore_btn.text() == "Restore 2 captions" and w.restore_btn.objectName() == "primary"
    gone = w.model.index(2, TICK)
    assert not w.model.flags(gone) & Qt.ItemIsUserCheckable and not w.model.setData(gone, Qt.Checked,
                                                                                   Qt.CheckStateRole)


def test_tick_all_and_untick_all_leave_the_others(store, tmp_path):
    store.add(info("a", count=5), mixed(tmp_path))
    w = opened()
    w.untick_btn.click()
    assert ticks(w) == [Qt.Unchecked, Qt.Unchecked, None, Qt.Unchecked] and not w.restore_btn.isEnabled()
    assert w.model.setData(w.model.index(1, TICK), Qt.Checked.value, Qt.CheckStateRole)  # by hand
    w.tick_btn.click()
    assert ticks(w) == [Qt.Checked, Qt.Checked, None, Qt.Checked]
    w.untick_btn.click()
    assert ticks(w) == [Qt.Unchecked, Qt.Checked, None, Qt.Unchecked] and w.restore_btn.text() == "Restore 1 caption"


def test_a_tick_can_be_set_with_a_click_and_the_space_bar(store, tmp_path):
    store.add(info("a", count=1), [change(tmp_path, "a")])
    w = opened()
    box = w.table.visualRect(w.model.index(0, TICK))
    QTest.mouseClick(w.table.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(box.left() + 10, box.center().y()))
    assert ticks(w) == [Qt.Unchecked] and not w.restore_btn.isEnabled()
    w.table.setCurrentIndex(w.model.index(0, TICK))
    QTest.keyClick(w.table, Qt.Key_Space)
    assert ticks(w) == [Qt.Checked] and w.restore_btn.isEnabled()


def test_restore_asks_once_and_hands_the_host_what_was_shown(store, tmp_path, asked):
    store.add(info("a", count=5), mixed(tmp_path))
    host = Host()
    w = opened(host)
    w.model.setData(w.model.index(1, TICK), Qt.Checked, Qt.CheckStateRole)
    asked.answer = QMessageBox.No
    w.restore_btn.click()
    assert len(asked) == 1 and "3 captions" in asked[0] and "1 of them was changed since" in asked[0]
    assert host.many == []
    asked.answer = QMessageBox.Yes
    w.model.setData(w.model.index(0, TICK), Qt.Unchecked, Qt.CheckStateRole)
    w.restore_btn.click()  # the host answers None: cancelled, everything stays
    assert not w.busy() and ticks(w) == [Qt.Unchecked, Qt.Checked, None, Qt.Checked]
    items, label = host.many[0]
    assert label == "restore captions" and names(items) == ["since.png", "changed2.png"]
    assert items[0][1:] == ("old words", True, "by hand", True)
    assert items[1][1:] == ("", False, "new words", True)


def test_after_a_restore_it_reads_again_and_says_what_was_left(store, tmp_path, asked):
    changes = mixed(tmp_path)
    store.add(info("a", count=5), changes)
    store.add(info("b", count=1), [change(tmp_path, "b")])
    host = Host()
    host.result = (1, ["changed2.png: it changed meanwhile"])
    w = opened(host)
    w.list.setCurrentRow(0)
    wait(lambda: not w.busy())
    write_caption(changes[0].path, "old words")  # as the host would have
    w.restore_btn.click()
    wait(lambda: not w.busy())
    assert "changed2.png: it changed meanwhile" in asked[-1]
    assert w.info.id == "a" and "changed.png" not in cells(w, 1)
    assert w.status.text().startswith("1 caption restored. 1 left as it was.")
    w.list.setCurrentRow(1)
    wait(lambda: not w.busy())
    assert "caption restored" not in w.status.text() and cells(w, 1) == ["b.png"]


def test_delete_all_asks_and_says_captions_stay(store, tmp_path, asked):
    store.add(info("a", count=1), [change(tmp_path, "a")])
    w = opened()
    asked.answer = QMessageBox.No
    w.delete_btn.click()
    assert store.deleted == 0 and "captions themselves are not touched" in asked[-1]
    asked.answer = QMessageBox.Yes
    w.delete_btn.click()
    wait(lambda: not w.busy())
    assert store.deleted == 1 and w.stack.currentWidget() is w.empty and "1 restore point deleted" in w.empty.text()


def test_a_late_answer_for_another_point_is_ignored(store, tmp_path, monkeypatch):
    store.add(info("slow", count=1), [change(tmp_path, "slow")])
    store.add(info("quick", count=1), [change(tmp_path, "quick")])
    gate, left = threading.Event(), threading.Event()

    def load(id):
        if id == "slow":
            gate.wait(10)
            left.set()
        return list(store.changes[id])

    monkeypatch.setattr(restore, "load", load)
    w = RestoreDialog(Host())
    wait(lambda: w.info is not None)
    assert w.info.id == "slow" and w.busy() and not w.restore_btn.isEnabled()
    w.list.setCurrentRow(1)
    wait(lambda: not w.busy())
    gate.set()
    assert left.wait(10)
    for _ in range(20):
        QApplication.processEvents()
        time.sleep(0.005)
    assert cells(w, 1) == ["quick.png"]


def test_a_point_that_cannot_be_read(store, monkeypatch):
    store.add(info("a"), [])

    def load(id):
        raise OSError("locked")

    monkeypatch.setattr(restore, "load", load)
    w = opened()
    assert "can't be read: locked" in w.status.text() and not w.step_btn.isEnabled()


def test_step_through_reviews_the_points_changes_then_reads_again(store, tmp_path, monkeypatch):
    changes = mixed(tmp_path)
    store.add(info("a", count=5), changes)
    shown = []

    class Fake:
        def __init__(self, given, title, host, parent=None):
            shown.append((given, title, host, parent))

        def exec(self):
            write_caption(changes[0].path, "old words")

        def deleteLater(self):
            pass

    monkeypatch.setattr(restore_dialog, "ReviewWindow", Fake)
    host = Host()
    w = opened(host)
    w.step_btn.click()
    wait(lambda: not w.busy())
    given, title, h, parent = shown[0]
    assert given == changes and title.startswith("Caption all, ") and h is host and parent is w
    assert "changed.png" not in cells(w, 1)


def test_ticks_stay_after_step_through_for_what_did_not_change(store, tmp_path, monkeypatch):
    changes = [change(tmp_path, n) for n in ("off", "on", "edited")] + [
        change(tmp_path, n, now="by hand") for n in ("since", "since_edited")]
    store.add(info("a", count=5), changes)
    store.add(info("b", count=1), changes[:1])

    class Fake:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            write_caption(changes[2].path, "typed there")
            write_caption(changes[4].path, "typed there")

        deleteLater = exec

    monkeypatch.setattr(restore_dialog, "ReviewWindow", Fake)
    w = opened()
    for row, on in ((0, False), (3, True), (4, True)):
        w.model.setData(w.model.index(row, TICK), Qt.Checked if on else Qt.Unchecked, Qt.CheckStateRole)
    w.step_btn.click()
    wait(lambda: not w.busy())
    assert cells(w, 1) == ["off.png", "on.png", "edited.png", "since.png", "since_edited.png"]
    assert ticks(w) == [Qt.Unchecked, Qt.Checked, Qt.Unchecked, Qt.Checked, Qt.Unchecked]
    assert w.restore_btn.text() == "Restore 2 captions" and "3 changed since: 1 ticked by you." in w.status.text()
    w.list.setCurrentRow(1)  # another point has its own ticks
    wait(lambda: not w.busy())
    assert ticks(w) == [Qt.Checked]


def test_many_captions_are_rows_of_a_model_not_widgets(store, tmp_path):
    base = change(tmp_path, "a")
    store.add(info("a", count=3000), [base] * 3000)
    w = opened()
    assert w.model.rowCount() == 3000 and w.table.indexWidget(w.model.index(0, 0)) is None
    assert w.restore_btn.text() == "Restore 3,000 captions"


def test_with_real_restore_points(tmp_path, monkeypatch, asked):
    monkeypatch.setattr(config, "APP_DIR", tmp_path / "app")
    c = change(tmp_path, "a")
    point = restore.begin(restore.EDIT, "find and replace")
    point.log([(c.path, "old words", True, "new words", True)])
    busy = opened()  # still being written: listed, but it can't be opened
    assert "in use" in busy.list.item(0).text() and busy.model.rowCount() == 0
    busy.close()
    point.close()
    host = Host()
    w = opened(host)
    assert "Find and replace" in w.list.item(0).text() and cells(w, 1) == ["a.png"]
    w.restore_btn.click()
    assert host.many[0][0] == [(c.path, "old words", True, "new words", True)]
    w.delete_btn.click()
    wait(lambda: not w.busy())
    assert restore.points() == [] and w.stack.currentWidget() is w.empty
    with open(c.path, "rb") as f:
        assert f.read() == b"x"  # the image is never touched
