"""Work that is done once and memory that is given back (2.8.1). Counts what is done instead of timing it, so a
slow machine can't fail these."""
import base64
import random
import threading
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QButtonGroup, QDialog, QMenu, QMessageBox

from captioner import (backend, compare_dialog, config, folder_dialog, folder_settings, main_window, model,
                       settings_dialog, terms, terms_panel, vast, vast_engine)
from captioner.export_dialog import ExportDialog
from captioner.terms_panel import TermsPanel


def _image(path, color="green"):
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor(color))
    assert img.save(str(path))
    return str(path)


def _delete_now():
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


# ---------------------------------------------------------------- window
def test_the_clip_count_follows_the_list_without_going_through_it(win, tmp_path, monkeypatch):
    m = win.model
    paths = [str(tmp_path / n) for n in ("a.png", "b.mp4", "c.jpg", "d.mkv", "e.MP4")]
    m.add_paths(paths)
    m.add_paths(paths[:2])  # already in the list
    assert m.clips == 3 and "5 files (3 clips)" in win.stats.text()
    m.remove_rows([m.index_of[paths[1]], m.index_of[paths[2]]])
    assert m.clips == 2 and "3 files (2 clips)" in win.stats.text()
    asked = []
    monkeypatch.setattr(model.video, "is_video", lambda p: asked.append(p) or False)
    win._update_stats()
    assert asked == []
    m.clear()
    assert m.clips == 0 and "clips" not in win.stats.text()


def test_closed_dialogs_and_menus_are_deleted(win, tmp_path, monkeypatch):
    path = _image(tmp_path / "a.png")
    win.model.add_paths([path])
    win.model.set_caption(0, "a dog")
    win.grid.selectAll()
    win.s["banned_words"] = "dog"
    opened = []
    monkeypatch.setattr(QDialog, "exec", lambda self: opened.append(type(self).__name__) or 0)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: opened.append("box") or 0)
    monkeypatch.setattr(win, "_compare_endpoints", lambda: [{"url": "http://x/v1", "name": "x", "slots": 1, "model": "m"}])
    monkeypatch.setattr(win.frame, "open_side", lambda name: False)
    _delete_now()
    before = len(win.findChildren(QDialog))
    win.edit_captions("add")
    win.open_settings()
    win.open_folder_settings()
    win.preview_prompt()
    win.compare_prompts()
    win.remove_banned_words()
    win.caption_on_vast()
    win._stop_vast()
    win.model.set_review_options(banned=("dog",))
    win.recaption_flagged()
    assert len(opened) == 9, str(opened)
    _delete_now()
    assert len(win.findChildren(QDialog)) == before


def test_the_grids_menu_is_deleted(win, tmp_path, monkeypatch):
    win.model.add_paths([_image(tmp_path / "a.png")])
    shown = []

    class Menu(QMenu):
        def exec(self, *a):
            shown.append(len(self.actions()))
    monkeypatch.setattr(main_window, "QMenu", Menu)
    monkeypatch.setattr(win.grid, "indexAt", lambda pos: win.proxy.index(0, 0))
    before = len(win.findChildren(QMenu))
    win._context_menu(QPoint(1, 1))
    _delete_now()
    assert shown and len(win.findChildren(QMenu)) == before


def test_settings_are_still_used_after_the_dialog_is_gone(win, monkeypatch):
    monkeypatch.setattr(settings_dialog.SettingsDialog, "exec", lambda self: self.result_settings() and 1)
    got = []
    monkeypatch.setattr(win, "apply_settings", got.append)
    monkeypatch.setattr(win.frame, "open_side", lambda name: False)
    win.open_settings()
    _delete_now()
    assert len(got) == 1 and got[0]["max_tokens"] == win.s["max_tokens"]


# ---------------------------------------------------------------- Compare
def test_compare_reads_each_image_once_and_drops_its_old_button_groups(tmp_path, monkeypatch):
    paths = [_image(tmp_path / f"{n}.png") for n in "ab"]
    read = []
    real = compare_dialog._thumb
    monkeypatch.setattr(compare_dialog, "_thumb", lambda p: read.append(p) or real(p))
    dlg = compare_dialog.CompareDialog(paths, [0, 1], ["", ""], [], ("sys", "user"), lambda: [], lambda *a: None,
                                       dict(config.DEFAULT_SETTINGS))
    dlg.count.setValue(3)
    dlg.mode.setCurrentIndex(1)
    dlg.mode.setCurrentIndex(0)
    assert sorted(read) == sorted(paths)
    _delete_now()
    assert len(dlg.findChildren(QButtonGroup)) == len(paths)
    dlg.deleteLater()


# ---------------------------------------------------------------- Export
def test_typing_a_name_does_not_make_the_export_plan_again(tmp_path, monkeypatch):
    items = [(str(tmp_path / "set" / f"{n}.png"), "a dog", False) for n in range(3)]
    dlg = ExportDialog(items, set(), "", {}, lambda s: None, lambda p: None, False, False)
    dlg.parent_box.setText(str(tmp_path))
    dlg.name_box.setText("one")
    assert dlg.export_btn.isEnabled() and dlg.error.text() == ""
    from captioner import export
    plans = []
    real = export.build_plan
    monkeypatch.setattr(export, "build_plan", lambda *a, **k: plans.append(1) or real(*a, **k))
    dlg.name_box.setText("")
    assert not dlg.export_btn.isEnabled() and dlg.error.text()
    dlg.name_box.setText("two")
    dlg.parent_box.setText("")
    assert not dlg.export_btn.isEnabled()
    dlg.parent_box.setText(str(tmp_path))
    assert dlg.export_btn.isEnabled() and plans == []
    dlg.deleteLater()


# ---------------------------------------------------------------- Tags and words
def _shown(panel):
    return [panel.proxy.index(r, 0).data() for r in range(panel.proxy.rowCount())]


def test_the_terms_are_sorted_without_asking_the_model_cell_by_cell(monkeypatch):
    rnd = random.Random(1)
    captions = [", ".join(f"t{rnd.randrange(80)}" for _ in range(4)) for _ in range(200)]
    asked = []

    class Model(terms_panel.TermsModel):  # (patching data() on the class itself crashes PySide later on)
        def data(self, index, role=Qt.DisplayRole):
            asked.append(role)
            return super().data(index, role)
    monkeypatch.setattr(terms_panel, "TermsModel", Model)
    panel = TermsPanel(lambda: list(enumerate(captions)), lambda *a: None)
    monkeypatch.setattr(panel, "isVisible", lambda: True)
    panel.refresh()
    panel.view.sortByColumn(0, Qt.AscendingOrder)
    assert not [r for r in asked if r >= Qt.UserRole], "the rows are sorted through data()"
    counted = dict(terms.count_terms(captions)[0])
    assert _shown(panel) == sorted(counted)
    panel.view.sortByColumn(0, Qt.DescendingOrder)
    assert _shown(panel) == sorted(counted, reverse=True)
    for col in (1, 2):
        panel.view.sortByColumn(col, Qt.AscendingOrder)
        assert [counted[t] for t in _shown(panel)] == sorted(counted.values())
    panel.view.sortByColumn(1, Qt.DescendingOrder)
    panel.refresh()
    assert _shown(panel) == [t for t, _ in terms.count_terms(captions)[0]]
    panel.deleteLater()


def test_the_selected_term_stays_selected_when_sorted_searched_and_counted_again(monkeypatch):
    captions = ["cat, dog", "cat, bird", "cat, dog, ant"]
    panel = TermsPanel(lambda: list(enumerate(captions)), lambda *a: None)
    monkeypatch.setattr(panel, "isVisible", lambda: True)
    panel.refresh()
    panel.view.selectRow(_shown(panel).index("dog"))
    panel.view.sortByColumn(0, Qt.AscendingOrder)
    assert _shown(panel) == ["ant", "bird", "cat", "dog"] and panel.selected_term() == "dog"
    captions.append("eel, dog")
    panel.refresh()
    assert _shown(panel) == ["ant", "bird", "cat", "dog", "eel"] and panel.selected_term() == "dog"
    panel.search.setText("d")
    panel.view.sortByColumn(0, Qt.DescendingOrder)
    assert _shown(panel) == ["dog", "bird"] and panel.selected_term() == "dog"
    captions[:] = ["cat"]
    panel.refresh()
    assert panel.selected_term() is None and not panel.rename_btn.isEnabled()
    panel.deleteLater()


def test_the_tag_filter_splits_only_captions_that_hold_the_text(monkeypatch):
    captions = ["Red  Hair, smile", "red hairband", "hair, red", "red\thair.", "a dog", "", "RED HAIR"]
    want = [c for c in captions if "red hair" in terms.tags_of(c)]
    assert len(want) == 3
    split = []
    real = terms.tags_of
    monkeypatch.setattr(terms, "tags_of", lambda c, *a: split.append(c) or real(c, *a))
    match = terms.make_matcher("red hair")
    assert [c for c in captions if match(c)] == want
    assert "a dog" not in split and "" not in split


# ---------------------------------------------------------------- Folder settings
def test_folder_counts_and_depths_are_those_of_is_inside(tmp_path, monkeypatch):
    fs = folder_settings
    rnd = random.Random(2)
    names = {str(tmp_path.joinpath(*(rnd.choice("abc") for _ in range(rnd.randrange(1, 5))))) for _ in range(40)}
    folders = [(f, rnd.randrange(1, 9)) for f in sorted(names)]
    table = {fs.key_of(tmp_path / "zz" / "deep"): fs.new_entry(tmp_path / "zz" / "deep", prefix="x")}
    calls = []
    real = fs.is_inside
    monkeypatch.setattr(fs, "is_inside", lambda a, b: calls.append(1) or real(a, b))
    dlg = folder_dialog.FolderSettingsDialog(table, folders, {})
    assert not calls
    direct = {fs.key_of(f): n for f, n in folders}
    assert set(direct) < set(dlg.order)
    for k in dlg.order:
        assert dlg.counts[k] == sum(n for o, n in direct.items() if real(o, k))
        assert dlg.depth[k] == sum(1 for o in dlg.order if o != k and real(k, o))
    dlg.deleteLater()


# ---------------------------------------------------------------- vast.ai
@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(vast, "runs_file", lambda: tmp_path / "vast_runs.json")


def test_a_run_that_is_over_does_not_keep_its_image_list(runs):
    def run(name, state):
        return {"run_id": name, "state": state, "label": name, "ids": {"000000": {"path": "a.png"}}, "manifest": ["000000"]}
    states = ("closed", "forgotten", "kept", "stopped", "running")
    for st in states:
        vast.save_run(run(st, st))
    last = run("closed", "closed")
    vast.save_run(last)  # the one being saved is written as it is
    got = {r["run_id"]: r for r in vast.load_runs()}
    assert set(got) == set(states)
    for st in ("closed", "kept", "stopped", "running"):
        assert got[st] == run(st, st)
    assert got["forgotten"] == dict(run("forgotten", "forgotten"), ids={}, manifest=[])


def _items(n):
    return [(f"{i:06d}", {"path": f"{i}.png"}) for i in range(n)]


def test_images_are_encoded_side_by_side_in_order_and_only_a_few_ahead(monkeypatch):
    monkeypatch.setattr(vast_engine, "ENCODE_WORKERS", 3)
    together, started = threading.Barrier(3, timeout=10), []

    def encode(path, side):
        started.append(path)
        if len(started) <= 3:
            together.wait()  # passes only when three are being encoded at once
        if path == "4.png":
            raise RuntimeError("broken")
        return base64.b64encode(path.encode()).decode()
    monkeypatch.setattr(backend, "encode_image", encode)
    e = vast_engine.VastEngine()
    monkeypatch.setattr(e, "is_dropped", lambda p: p == "2.png")
    got = []
    for n, ident, item, future in e._encoded(_items(20), 64):
        assert len(started) <= len(got) + 1 + 6 + 1
        got.append((n, ident, item["path"], None if future.exception() else base64.b64decode(future.result()).decode()))
    assert got == [(i + 1, f"{i:06d}", f"{i}.png", None if i == 4 else f"{i}.png") for i in range(20) if i != 2]


def test_a_stop_while_encoding_ends_without_encoding_the_rest(monkeypatch):
    monkeypatch.setattr(vast_engine, "ENCODE_WORKERS", 2)
    started = []
    monkeypatch.setattr(backend, "encode_image", lambda p, side: started.append(p) or time.sleep(0.01) or "")
    encoded = vast_engine.VastEngine()._encoded(_items(500), 64)
    next(encoded)
    encoded.close()
    n = len(started)
    assert n <= 5
    assert not [t for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor") and t.is_alive()]
