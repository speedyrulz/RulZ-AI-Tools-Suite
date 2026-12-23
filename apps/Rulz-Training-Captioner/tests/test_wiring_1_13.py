"""1.13.0 wiring in the main window: Folder settings and Compare prompts."""
from PySide6.QtCore import QItemSelectionModel
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QMenu

from captioner import folder_settings as fs, main_window


def _fill(win, tmp_path, n=3, folders=("anna", "bob")):
    paths = []
    for i in range(n):
        d = tmp_path / folders[i % len(folders)]
        d.mkdir(exist_ok=True)
        p = d / f"w{i}.png"
        img = QImage(20, 20, QImage.Format_RGB32)
        img.fill(QColor("blue"))
        assert img.save(str(p))
        (d / f"w{i}.txt").write_text(f"caption {i}", encoding="utf-8")
        paths.append(str(p))
    win.model.add_paths(paths)
    QApplication.processEvents()
    return paths


def _select(win, count):
    sm = win.grid.selectionModel()
    sm.clearSelection()
    for i in range(count):
        sm.select(win.proxy.index(i, 0), QItemSelectionModel.Select)


class FakeFolderDialog:
    table = {}

    def __init__(self, table, folders, main, parent=None):
        FakeFolderDialog.seen = (table, folders, main)

    def deleteLater(self):
        pass

    def exec(self):
        return True

    def result_table(self):
        return FakeFolderDialog.table


def test_menu_actions_exist(win):
    caps = [a.text() for a in win.a_compare.associatedObjects()[0].actions()]
    assert "Compare prompts…" in caps and "Folder settings…" in caps


def test_compare_is_in_the_grid_menu(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    seen = []

    class FakeMenu(QMenu):
        def exec(self, *a):
            seen.append([x.text() for x in self.actions()])

    monkeypatch.setattr(main_window, "QMenu", FakeMenu)
    win.grid.resize(800, 500)
    win.grid.show()
    win._context_menu(win.grid.visualRect(win.proxy.index(0, 0)).center())
    assert seen and "Compare prompts…" in seen[0]


def test_folder_settings_accept_updates_the_settings_and_the_check(win, tmp_path, monkeypatch):
    paths = _fill(win, tmp_path)
    monkeypatch.setattr(main_window, "FolderSettingsDialog", FakeFolderDialog)
    table = {fs.key_of(tmp_path / "anna"): fs.new_entry(tmp_path / "anna", trigger="anna")}
    FakeFolderDialog.table = table
    win.trigger.setText("main")
    win.s["required_words"] = "{trigger}"
    win._apply_review_options()
    win.open_folder_settings()
    shown_table, folders, main = FakeFolderDialog.seen
    assert shown_table == {} and main["trigger"] == "main"
    assert sorted(n for _, n in folders) == [1, 2] and len(folders) == 2
    assert win.s["folder_settings"] == table and win.model._review_opts[7] == table
    from captioner import config
    assert config.load_settings()["folder_settings"] == table  # saved
    # a job's settings carry it, and so does Compare's
    assert win.current_settings()["folder_settings"] == table


def test_the_settings_dialog_keeps_folder_settings(win):
    from captioner.settings_dialog import SettingsDialog
    win.s["folder_settings"] = {"k": {"path": "k", "trigger": "t"}}
    assert SettingsDialog(win.current_settings(), win).result_settings()["folder_settings"] == win.s["folder_settings"]


def test_preview_shows_what_the_folder_gives_the_image(win, tmp_path, monkeypatch):
    paths = _fill(win, tmp_path, 2)
    win.s["folder_settings"] = {fs.key_of(tmp_path / "anna"): fs.new_entry(
        tmp_path / "anna", system="Anna {trigger}", prefix="{trigger}: ", trigger="anna")}
    shown = []
    monkeypatch.setattr(main_window.PreviewDialog, "exec", lambda self: shown.append(
        ([b.toPlainText() for b in self.boxes], [lbl.text() for lbl in self.findChildren(main_window.QLabel)])))
    win.sys_edit.setPlainText("Main {trigger}")
    win.user_edit.setPlainText("user")
    win.trigger.setText("main")
    for path, want, note in ((paths[0], ["Anna anna", "user", "anna: ", ""], True),
                             (paths[1], ["Main main", "user", "", ""], False)):
        row = win.model.index_of[path]
        win.grid.selectionModel().clearSelection()
        win.grid.selectionModel().select(win.proxy.mapFromSource(win.model.index(row)), QItemSelectionModel.Select)
        win.preview_prompt()
        boxes, labels = shown[-1]
        assert boxes == want
        assert any(t.startswith("Folder settings for") for t in labels) is note


def test_compare_refuses_without_1_to_4_images(win, tmp_path, monkeypatch):
    _fill(win, tmp_path, 5)
    opened = []
    monkeypatch.setattr(main_window.CompareDialog, "exec", lambda self: opened.append(self))
    monkeypatch.setattr(win, "_compare_endpoints", lambda: [{"url": "x", "slots": 1, "model": "m"}])
    for n in (0, 5):
        _select(win, n)
        win.compare_prompts()
        assert not opened and "1 to 4" in win.statusBar().currentMessage()


def test_compare_refuses_while_busy_and_with_no_external_endpoints(win, tmp_path, monkeypatch, boxes):
    _fill(win, tmp_path)
    opened = []
    monkeypatch.setattr(main_window.CompareDialog, "exec", lambda self: opened.append(self))
    _select(win, 2)
    win.starting = True
    win.compare_prompts()
    assert not opened and "loading" in win.statusBar().currentMessage()
    win.starting = False
    win.s["backend"], win.s["external_urls"] = "external", ""
    win.compare_prompts()
    assert not opened and "Settings" in boxes


def test_compare_opens_with_1_to_4_images(win, tmp_path, monkeypatch):
    _fill(win, tmp_path, 5)
    opened = []
    monkeypatch.setattr(main_window.CompareDialog, "exec", lambda self: opened.append(self))
    monkeypatch.setattr(win, "_compare_endpoints", lambda: [{"url": "x", "slots": 1, "model": "m"}])
    win.s["backend"] = "managed"
    for n in (1, 4):
        _select(win, n)
        win.compare_prompts()
        dlg = opened[-1]
        assert len(dlg.paths) == n and len(dlg.rows) == n
        assert dlg.apply == win._apply_changes and dlg.s["backend"] == "managed"
        assert dlg.current_captions == [win.model.items[r]["caption"] for r in dlg.rows]
    assert len(opened) == 2


def test_compare_endpoints_are_empty_when_the_servers_are_not_running(win):
    win.s["backend"] = "managed"
    assert win._compare_endpoints() == []
    win.s["backend"], win.s["external_urls"] = "external", "http://127.0.0.1:1/v1"
    assert win._compare_endpoints()


def test_compare_asks_to_load_the_model_and_starts_it_on_yes(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    win.s["backend"] = "managed"
    started, opened = [], []
    monkeypatch.setattr(win, "start_servers_only", lambda: started.append(1))
    monkeypatch.setattr(main_window.CompareDialog, "exec", lambda self: opened.append(self))
    _select(win, 1)
    monkeypatch.setattr(main_window.QMessageBox, "question", staticmethod(lambda *a, **k: main_window.QMessageBox.No))
    win.compare_prompts()
    assert not started and not opened
    monkeypatch.setattr(main_window.QMessageBox, "question", staticmethod(lambda *a, **k: main_window.QMessageBox.Yes))
    win.compare_prompts()
    assert started == [1] and len(opened) == 1


def test_compare_endpoints_refuse_while_the_model_loads(win):
    import pytest
    win.s["backend"] = "managed"
    win.starting = True
    with pytest.raises(RuntimeError, match="still loading"):
        win._compare_endpoints()


def test_compare_refusal_messages_fit_the_reason(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    _select(win, 1)
    monkeypatch.setattr(main_window.CompareDialog, "exec", lambda self: None)
    win.starting = True
    win.compare_prompts()
    assert "loading" in win.statusBar().currentMessage()
    win.starting = False
    win.vast.active = True
    try:
        win.compare_prompts()
        assert "Captioning is running" in win.statusBar().currentMessage()
    finally:
        win.vast.active = False


def test_preview_note_names_the_folder_whose_settings_matched(win, tmp_path, monkeypatch):
    paths = _fill(win, tmp_path, 1, folders=("anna",))
    sub = tmp_path / "anna" / "closeups"
    sub.mkdir()
    img = QImage(20, 20, QImage.Format_RGB32)
    img.fill(QColor("red"))
    assert img.save(str(sub / "c.png"))
    win.model.add_paths([str(sub / "c.png")])
    win.s["folder_settings"] = {fs.key_of(tmp_path / "anna"): fs.new_entry(tmp_path / "anna", trigger="a")}
    labels = []
    monkeypatch.setattr(main_window.PreviewDialog, "exec", lambda self: labels.extend(
        l.text() for l in self.findChildren(main_window.QLabel)))
    row = win.model.index_of[str(sub / "c.png")]
    win.grid.selectionModel().clearSelection()
    win.grid.selectionModel().select(win.proxy.mapFromSource(win.model.index(row)), QItemSelectionModel.Select)
    win.preview_prompt()
    assert any("Folder settings for anna apply" in t for t in labels)
