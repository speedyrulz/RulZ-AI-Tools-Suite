"""Export dataset (1.14.0): the layout, the copy and its safety, the Trainer lookup, the dialog and the wiring."""
import hashlib
import json
import os
from collections import namedtuple
from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelectionModel
from PySide6.QtWidgets import QApplication, QMenu, QPushButton

from captioner import export, export_dialog, folder_settings as fs, main_window

Usage = namedtuple("Usage", "total used free")


def _img(folder, name, data=b"image-bytes", caption=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(data + name.encode())
    return str(p), (caption if caption is not None else f"cap {name}")


def _items(*pairs, flagged=()):
    return [(p, c, os.path.basename(p) in flagged) for p, c in pairs]


def _tree(root):
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in Path(root).rglob("*") if p.is_file())


def _snapshot(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(root).rglob("*") if p.is_file()}


def _layout_names(plan):
    return sorted(f[3] for f in plan.folders)


# ------------------------------------------------------------------ layout
def test_single_folder_keeps_its_name(tmp_path):
    a = _img(tmp_path / "x" / "anna", "1.png")
    plan = export.build_plan(_items(a))
    assert [f[3] for f in plan.folders] == ["anna"]
    assert plan.files[0][1] == ("anna", "1.png")


def test_two_sibling_folders_keep_their_names(tmp_path):
    a, b = _img(tmp_path / "x" / "anna", "1.png"), _img(tmp_path / "x" / "styleb", "2.png")
    plan = export.build_plan(_items(a, b))
    assert _layout_names(plan) == ["anna", "styleb"]
    assert {f[1] for f in plan.files} == {("anna", "1.png"), ("styleb", "2.png")}


def test_nested_folders_keep_their_path_below_the_top_source(tmp_path):
    a = _img(tmp_path / "x" / "anna", "1.png")
    b = _img(tmp_path / "x" / "anna" / "close", "2.png")
    plan = export.build_plan(_items(a, b))
    assert {f[1] for f in plan.files} == {("anna", "1.png"), ("anna", "close", "2.png")}


def test_only_the_nested_folder_when_the_parent_holds_no_exported_image(tmp_path):
    b = _img(tmp_path / "x" / "anna" / "close", "2.png")
    assert export.build_plan(_items(b)).files[0][1] == ("close", "2.png")


def test_repeats_rename_only_that_component(tmp_path):
    a = _img(tmp_path / "x" / "anna", "1.png")
    b = _img(tmp_path / "x" / "anna" / "close", "2.png")
    c = _img(tmp_path / "x" / "styleb", "3.png")
    reps = {fs.key_of(tmp_path / "x" / "anna"): 10, fs.key_of(tmp_path / "x" / "anna" / "close"): 3}
    plan = export.build_plan(_items(a, b, c), reps)
    assert {f[1] for f in plan.files} == {("10_anna", "1.png"), ("10_anna", "3_close", "2.png"),
                                         ("styleb", "3.png")}
    assert plan.repeats_used
    only = export.build_plan(_items(a, b, c), {fs.key_of(tmp_path / "x" / "styleb"): 2})
    assert {f[1] for f in only.files} == {("anna", "1.png"), ("anna", "close", "2.png"), ("2_styleb", "3.png")}


def test_a_repeat_of_one_or_a_folder_that_is_no_source_changes_nothing(tmp_path):
    a, b = _img(tmp_path / "x" / "p" / "a", "1.png"), _img(tmp_path / "x" / "p" / "b", "2.png")
    reps = {fs.key_of(tmp_path / "x" / "p"): 7, fs.key_of(tmp_path / "x" / "p" / "a"): 1}
    plan = export.build_plan(_items(a, b), reps)
    assert _layout_names(plan) == ["a", "b"] and not plan.repeats_used


def test_an_existing_repeat_prefix_is_replaced(tmp_path):
    a = _img(tmp_path / "x" / "5_anna", "1.png")
    k = fs.key_of(tmp_path / "x" / "5_anna")
    assert export.build_plan(_items(a), {k: 12}).files[0][1] == ("12_anna", "1.png")
    kept = export.build_plan(_items(a))  # count 1: the folder keeps the name it has
    assert kept.files[0][1][0] == "5_anna" and kept.repeats_used


def test_name_clashes_on_other_drives_get_a_number():
    lay = export.layout({"c:\\a\\anna": "C:\\a\\anna", "d:\\b\\anna": "D:\\b\\anna", "e:\\anna": "E:\\anna"})
    assert sorted(v[0] for v in lay.values()) == ["anna", "anna (2)", "anna (3)"]


def test_clashing_final_names_are_numbered(tmp_path):
    a, b = _img(tmp_path / "x" / "a", "1.png"), _img(tmp_path / "x" / "3_a", "2.png")
    plan = export.build_plan(_items(a, b), {fs.key_of(tmp_path / "x" / "a"): 3})
    names = sorted(f[3] for f in plan.folders)
    assert len(set(n.casefold() for n in names)) == 2


# ------------------------------------------------------------------ what is exported
def test_captions_come_from_the_model_text_and_uncaptioned_are_left_out(tmp_path):
    a = _img(tmp_path / "s", "1.png", caption="a woman, smiling")
    (tmp_path / "s" / "1.txt").write_text("OLD DISK TEXT", encoding="utf-8")
    b = _img(tmp_path / "s", "2.png", caption="")
    c = _img(tmp_path / "s", "3.png", caption="   ")
    plan = export.build_plan(_items(a, b, c))
    assert plan.count == 1 and plan.left_nocaption == 2
    out = export.run_export(plan, tmp_path / "out", "ds")
    assert (out / "s" / "1.txt").read_text(encoding="utf-8") == "a woman, smiling"
    assert _tree(out) == ["s/1.png", "s/1.txt"]


def test_flagged_images_are_left_out_only_when_asked(tmp_path):
    a, b = _img(tmp_path / "s", "1.png"), _img(tmp_path / "s", "2.png")
    items = _items(a, b, flagged=("2.png",))
    assert export.count_flagged(items) == 1
    assert export.build_plan(items).count == 2
    plan = export.build_plan(items, leave_flagged=True)
    assert plan.count == 1 and plan.left_flagged == 1 and plan.files[0][1][-1] == "1.png"


def test_a_flagged_image_without_caption_counts_as_uncaptioned(tmp_path):
    a = _img(tmp_path / "s", "1.png", caption="")
    items = _items(a, flagged=("1.png",))
    assert export.count_flagged(items) == 0
    plan = export.build_plan(items, leave_flagged=True)
    assert plan.left_nocaption == 1 and plan.left_flagged == 0


def test_images_sharing_a_caption_file_are_both_exported_with_one_caption_file(tmp_path):
    a = _img(tmp_path / "s", "p.png", caption="shared text")
    b = _img(tmp_path / "s", "p.jpg", caption="shared text")
    plan = export.build_plan(_items(a, b))
    assert plan.count == 2 and not hasattr(plan, "left_shared")
    out = export.run_export(plan, tmp_path / "out", "ds", metadata=True)
    assert _tree(out) == ["metadata.jsonl", "s/p.jpg", "s/p.png", "s/p.txt"]
    assert (out / "s" / "p.txt").read_text(encoding="utf-8") == "shared text"
    assert len((out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_a_child_with_count_one_below_a_repeat_folder_is_named_one(tmp_path):
    a = _img(tmp_path / "x" / "anna", "1.png")
    b = _img(tmp_path / "x" / "anna" / "close", "2.png")
    c = _img(tmp_path / "x" / "anna" / "5_wide", "3.png")  # has a count of its own
    d = _img(tmp_path / "x" / "anna" / "close" / "deep", "4.png")
    plan = export.build_plan(_items(a, b, c, d), {fs.key_of(tmp_path / "x" / "anna"): 10})
    assert {f[1] for f in plan.files} == {("10_anna", "1.png"), ("10_anna", "1_close", "2.png"),
                                         ("10_anna", "5_wide", "3.png"), ("10_anna", "1_close", "deep", "4.png")}  # deep inherits 1
    assert sorted(f[3] for f in plan.folders)[0].startswith("10_anna")
    # no repeat anywhere: names stay as they are
    plain = export.build_plan(_items(a, b))
    assert {f[1][0:-1] for f in plain.files} == {("anna",), ("anna", "close")}
    # an original N_ name counts as the ancestor's repeat too
    orig = _img(tmp_path / "y" / "4_anna", "1.png"), _img(tmp_path / "y" / "4_anna" / "close", "2.png")
    kept = export.build_plan(_items(*orig))
    assert {f[1][0:-1] for f in kept.files} == {("4_anna",), ("4_anna", "1_close")}


def test_a_renamed_folder_takes_its_listed_children_with_it(tmp_path):
    a1, a2 = _img(tmp_path / "x" / "a", "1.png"), _img(tmp_path / "x" / "a" / "kid", "2.png")
    b1, b2 = _img(tmp_path / "x" / "3_a", "3.png"), _img(tmp_path / "x" / "3_a" / "kid", "4.png")
    plan = export.build_plan(_items(a1, a2, b1, b2), {fs.key_of(tmp_path / "x" / "a"): 3})
    where = {os.path.basename(f[0]): f[1][:-1] for f in plan.files}
    assert where["1.png"][0] != where["3.png"][0]  # the two top folders have two names
    assert where["2.png"][0] == where["1.png"][0] and where["4.png"][0] == where["3.png"][0]
    assert len({"/".join(v).casefold() for v in where.values()}) == 4  # four distinct folders
    assert any("(2)" in v[0] for v in where.values())


def test_types_the_trainer_skips_are_counted(tmp_path):
    a, b = _img(tmp_path / "s", "1.png"), _img(tmp_path / "s", "2.gif")
    plan = export.build_plan(_items(a, b))
    assert plan.count == 2 and plan.not_trainer == 1


def test_metadata_jsonl_has_relative_forward_slash_paths_and_the_captions(tmp_path):
    a = _img(tmp_path / "x" / "anna", "1.png", caption="a \u00e9 caption")
    b = _img(tmp_path / "x" / "anna" / "close", "2.png", caption="second")
    reps = {fs.key_of(tmp_path / "x" / "anna"): 4}
    plan = export.build_plan(_items(a, b), reps)
    out = export.run_export(plan, tmp_path / "out", "ds", metadata=True)
    lines = (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines]
    assert rows == [{"file_name": "4_anna/1.png", "text": "a \u00e9 caption"},
                    {"file_name": "4_anna/1_close/2.png", "text": "second"}]
    assert all((out / r["file_name"]).is_file() for r in rows)
    plain = export.run_export(plan, tmp_path / "out", "ds2")
    assert not (plain / "metadata.jsonl").exists()


# ------------------------------------------------------------------ the copy is safe
def test_the_temporary_folder_becomes_the_dataset_and_originals_are_untouched(tmp_path):
    src = tmp_path / "src"
    a, b = _img(src / "anna", "1.png"), _img(src / "bob", "2.jpg")
    (src / "anna" / "1.txt").write_text("disk caption", encoding="utf-8")
    before = _snapshot(src)
    seen = []
    plan = export.build_plan(_items(a, b))
    out = export.run_export(plan, tmp_path / "datasets", "mine", progress=lambda d, t: seen.append((d, t)))
    assert out == tmp_path / "datasets" / "mine" and out.is_dir()
    assert not (tmp_path / "datasets" / ("mine" + export.PARTIAL)).exists()
    assert seen == [(1, 2), (2, 2)]
    assert _snapshot(src) == before  # byte-identical, and no file added next to them
    assert (out / "anna" / "1.png").read_bytes() == Path(a[0]).read_bytes()


def test_cancel_removes_the_temporary_folder_and_writes_nothing_else(tmp_path):
    src = tmp_path / "src"
    pairs = [_img(src, f"{i}.png") for i in range(5)]
    before = _snapshot(src)
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 8  # after the size pass (5 calls) and a few copies
    with pytest.raises(export.Cancelled):
        export.run_export(export.build_plan(_items(*pairs)), tmp_path / "out", "ds", cancelled=stop)
    assert os.listdir(tmp_path / "out") == []
    assert _snapshot(src) == before


def test_an_unreadable_image_stops_the_export_and_names_the_file(tmp_path):
    src = tmp_path / "src"
    a = _img(src, "1.png")
    ghost = (str(src / "gone.png"), "caption")
    with pytest.raises(export.ExportError) as e:
        export.run_export(export.build_plan(_items(a, ghost)), tmp_path / "out", "ds")
    assert "gone.png" in str(e.value)
    assert not (tmp_path / "out").exists() or os.listdir(tmp_path / "out") == []


def test_a_copy_that_fails_part_way_removes_the_temporary_folder(tmp_path, monkeypatch):
    src = tmp_path / "src"
    pairs = [_img(src, f"{i}.png") for i in range(3)]
    real = export.shutil.copy2

    def flaky(s, d):
        if s.endswith("2.png"):
            raise PermissionError(13, "locked", s)
        return real(s, d)
    monkeypatch.setattr(export.shutil, "copy2", flaky)
    with pytest.raises(export.ExportError) as e:
        export.run_export(export.build_plan(_items(*pairs)), tmp_path / "out", "ds")
    assert "2.png" in str(e.value) and "Nothing was exported" in str(e.value)
    assert os.listdir(tmp_path / "out") == []


def test_name_rule():
    for ok in ("anna", "Anna 2", "a-b_c.d", "9lives", "x" * 64):
        assert export.name_error(ok, "") is None
    for bad in ("", "  ", "-x", ".x", "x.", "x" * 65, "a/b", "a:b", "con", "NUL.txt", "lpt1", "caf\u00e9"):
        assert export.name_error(bad, "") is not None


def test_an_existing_name_or_leftover_temporary_folder_is_refused(tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / ("left" + export.PARTIAL)).mkdir()
    assert "already" in export.name_error("taken", tmp_path)
    assert "left over" in export.name_error("left", tmp_path)
    a = _img(tmp_path / "s", "1.png")
    with pytest.raises(export.ExportError):
        export.run_export(export.build_plan(_items(a)), tmp_path, "taken")
    assert _tree(tmp_path / "taken") == []  # not touched


def test_a_target_inside_a_source_or_holding_one_is_refused(tmp_path):
    a = _img(tmp_path / "x" / "anna", "1.png")
    plan = export.build_plan(_items(a))
    assert export.target_error(plan, tmp_path / "x" / "anna", "ds")
    assert export.target_error(plan, tmp_path / "x" / "anna" / "deeper", "ds")
    assert export.target_error(plan, tmp_path / "x", "anna")  # would be the source folder itself
    assert export.target_error(plan, tmp_path / "x", "other") is None
    with pytest.raises(export.ExportError):
        export.run_export(plan, tmp_path / "x" / "anna", "ds")
    assert _tree(tmp_path / "x") == ["anna/1.png"]


def test_a_target_reached_through_a_link_into_a_source_is_refused(tmp_path, monkeypatch):
    a = _img(tmp_path / "x" / "anna", "1.png")
    plan = export.build_plan(_items(a))
    link = tmp_path / "elsewhere" / "link"
    link.parent.mkdir()
    real_realpath = os.path.realpath
    monkeypatch.setattr(export.os.path, "realpath",
                        lambda p, **k: (str(tmp_path / "x" / "anna") + str(p)[len(str(link)):] if str(p).startswith(str(link))
                                        else real_realpath(p, **k)))
    assert "inside" in export.target_error(plan, link, "ds")
    with pytest.raises(export.ExportError):
        export.run_export(plan, link, "ds")
    assert _tree(tmp_path / "x") == ["anna/1.png"]


def test_a_real_junction_into_a_source_is_refused(tmp_path):
    import subprocess
    a = _img(tmp_path / "x" / "anna", "1.png")
    link = tmp_path / "junction"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(tmp_path / "x" / "anna")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("junctions can't be made here")
    assert "inside" in export.target_error(export.build_plan(_items(a)), link, "ds")


def test_a_realpath_that_fails_falls_back_to_the_plain_path(tmp_path, monkeypatch):
    a = _img(tmp_path / "x" / "anna", "1.png")
    plan = export.build_plan(_items(a))

    def boom(p, **k):
        raise OSError("no")
    monkeypatch.setattr(export.os.path, "realpath", boom)
    assert export.target_error(plan, tmp_path / "x" / "anna", "ds")
    assert export.target_error(plan, tmp_path / "out", "ds") is None


def test_a_cleanup_that_fails_is_reported_with_the_folder(tmp_path, monkeypatch):
    src = tmp_path / "src"
    pairs = [_img(src, f"{i}.png") for i in range(3)]
    monkeypatch.setattr(export.shutil, "rmtree", lambda *a, **k: None)  # the removal does nothing
    n = []
    with pytest.raises(export.ExportError) as e:  # a cancel
        export.run_export(export.build_plan(_items(*pairs)), tmp_path / "out", "ds",
                          cancelled=lambda: n.append(1) or len(n) > 5)
    tmp = tmp_path / "out" / ("ds" + export.PARTIAL)
    assert str(tmp) in str(e.value) and "could not be fully removed" in str(e.value)
    assert "Nothing was exported" not in str(e.value) and tmp.exists()
    tmp_path_cleanup = tmp_path / "out2"
    real = export.shutil.copy2

    def flaky(s, d):
        if s.endswith("2.png"):
            raise PermissionError(13, "locked", s)
        return real(s, d)
    monkeypatch.setattr(export.shutil, "copy2", flaky)  # a failure
    with pytest.raises(export.ExportError) as e2:
        export.run_export(export.build_plan(_items(*pairs)), tmp_path_cleanup, "ds")
    assert str(tmp_path_cleanup / ("ds" + export.PARTIAL)) in str(e2.value)


def test_not_enough_space_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    a = _img(tmp_path / "s", "1.png")
    monkeypatch.setattr(export.shutil, "disk_usage", lambda p: Usage(10**9, 10**9 - 5, 5))
    with pytest.raises(export.ExportError) as e:
        export.run_export(export.build_plan(_items(a)), tmp_path / "out", "ds")
    assert "not enough free space" in str(e.value)
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(export.shutil, "disk_usage", lambda p: Usage(10**12, 0, 10**12))
    assert export.run_export(export.build_plan(_items(a)), tmp_path / "out", "ds").is_dir()


# ------------------------------------------------------------------ finding RulZ Trainer
def _fake_trainer(folder):
    (Path(folder) / "rulztrainer").mkdir(parents=True)
    (Path(folder) / "rulztrainer" / "config.py").write_text("", encoding="utf-8")
    return Path(folder)


def test_trainer_from_the_setting(tmp_path):
    t = _fake_trainer(tmp_path / "mytrainer")
    assert export.find_trainer(str(t), app_dir=tmp_path / "apps" / "cap") == t
    assert export.datasets_dir(t) == t / "datasets"


def test_trainer_as_a_sibling_folder(tmp_path):
    t = _fake_trainer(tmp_path / "apps" / "RulzTrainer")
    (tmp_path / "apps" / "cap").mkdir()
    assert export.find_trainer("", app_dir=tmp_path / "apps" / "cap") == t
    # a setting that is not a Trainer falls back to the sibling
    assert export.find_trainer(str(tmp_path / "nothing"), app_dir=tmp_path / "apps" / "cap") == t


def test_trainer_not_found(tmp_path):
    (tmp_path / "apps" / "cap").mkdir(parents=True)
    (tmp_path / "apps" / "RulzTrainer").mkdir()  # a folder of that name without rulztrainer/config.py
    assert export.find_trainer("", app_dir=tmp_path / "apps" / "cap") is None
    assert not export.is_trainer(tmp_path)


# ------------------------------------------------------------------ the dialog
@pytest.fixture
def no_explorer(monkeypatch):
    opened = []
    monkeypatch.setattr(export_dialog, "show_in_explorer", lambda p: opened.append(str(p)))
    return opened


def _dialog(tmp_path, items, selected=(), state=None, trainer_dir="", save_state=None, save_trainer=None, **kw):
    apps = tmp_path / "apps"
    (apps / "cap").mkdir(parents=True, exist_ok=True)
    kw.setdefault("app_dir", apps / "cap")
    return export_dialog.ExportDialog(items, set(selected), trainer_dir, state or {}, save_state, save_trainer, **kw)


def _wait(dlg, ms=15000):
    import time
    end = time.time() + ms / 1000
    while dlg.worker is not None and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


def test_the_dialog_has_exactly_one_primary_button(tmp_path):
    a = _img(tmp_path / "s", "1.png")
    dlg = _dialog(tmp_path, _items(a))
    primary = [b for b in dlg.findChildren(QPushButton) if b.objectName() == "primary"]
    assert primary == [dlg.export_btn] and dlg.export_btn.text() == "Export"


def test_the_dialog_without_a_trainer_asks_for_one_and_saves_the_choice(tmp_path):
    a = _img(tmp_path / "s", "1.png")
    saved = []
    dlg = _dialog(tmp_path, _items(a), save_trainer=saved.append)
    assert "was not found" in dlg.trainer_label.text() and not dlg.find_btn.isHidden()
    assert dlg.parent_dir() == "" and not dlg.export_btn.isEnabled()
    assert not dlg.trainer_chosen(str(tmp_path))  # not a Trainer
    t = _fake_trainer(tmp_path / "tr")
    assert dlg.trainer_chosen(str(t)) and saved == [str(t)]
    assert dlg.parent_dir() == str(t / "datasets") and dlg.find_btn.isHidden()


def test_the_dialog_defaults_to_the_trainers_datasets_folder(tmp_path):
    a = _img(tmp_path / "anna", "1.png")
    t = _fake_trainer(tmp_path / "apps" / "RulzTrainer")
    dlg = _dialog(tmp_path, _items(a))
    assert dlg.parent_dir() == str(t / "datasets") and dlg.dataset_name() == "anna"
    assert dlg.export_btn.isEnabled()
    remembered = _dialog(tmp_path, _items(a), state={"parent": str(tmp_path / "elsewhere")})
    assert remembered.parent_dir() == str(tmp_path / "elsewhere")


def test_scope_flagged_and_repeats_change_the_plan_and_the_note(tmp_path):
    a, b, c = (_img(tmp_path / "s", f"{i}.png") for i in range(3))
    items = _items(a, b, c, flagged=("2.png",))
    dlg = _dialog(tmp_path, items, selected=[b[0], c[0]], state={"parent": str(tmp_path / "out")})
    assert dlg.plan.count == 3 and "Leave out flagged images (1)" == dlg.flagged_box.text()
    dlg.r_selected.setChecked(True)
    assert dlg.plan.count == 2
    dlg.flagged_box.setChecked(True)
    assert dlg.plan.count == 1 and dlg.plan.left_flagged == 1
    assert "Left out" in dlg.summary.text()
    assert "Folder repeats" not in dlg.notes.text()
    dlg.rows[0][1].setValue(10)
    assert dlg.table.item(0, 3).text() == "10_s" and "Folder repeats" in dlg.notes.text()
    assert dlg.repeats == {fs.key_of(tmp_path / "s"): 10}


def test_export_button_follows_the_errors(tmp_path):
    a = _img(tmp_path / "s", "1.png")
    (tmp_path / "out" / "taken").mkdir(parents=True)
    dlg = _dialog(tmp_path, _items(a), state={"parent": str(tmp_path / "out")})
    assert dlg.export_btn.isEnabled()
    dlg.name_box.setText("taken")
    assert not dlg.export_btn.isEnabled() and "already" in dlg.error.text()
    dlg.name_box.setText("bad/name")
    assert not dlg.export_btn.isEnabled()
    dlg.name_box.setText("fine")
    dlg.parent_box.setText(str(tmp_path / "s"))  # inside a source folder
    assert not dlg.export_btn.isEnabled() and "inside" in dlg.error.text()
    dlg.parent_box.setText("")
    assert not dlg.export_btn.isEnabled()
    nothing = _dialog(tmp_path, _items(_img(tmp_path / "s", "9.png", caption="")), state={"parent": str(tmp_path)})
    assert not nothing.export_btn.isEnabled() and "nothing to export" in nothing.error.text()


def test_exporting_from_the_dialog_end_to_end(tmp_path, no_explorer):
    a, b = _img(tmp_path / "src" / "anna", "1.png"), _img(tmp_path / "src" / "bob", "2.png")
    before = _snapshot(tmp_path / "src")
    saved = {}
    dlg = _dialog(tmp_path, _items(a, b), state={"parent": str(tmp_path / "out")},
                  save_state=lambda st: saved.update(st))
    dlg.name_box.setText("people")
    dlg.rows[0][1].setValue(5)
    dlg.meta_box.setChecked(True)
    dlg.start()
    _wait(dlg)
    out = tmp_path / "out" / "people"
    assert out.is_dir() and dlg.finished_path == str(out)
    assert _tree(out) == ["5_anna/1.png", "5_anna/1.txt", "bob/2.png", "bob/2.txt", "metadata.jsonl"]
    text = dlg.result_label.text()
    assert str(out) in text and "Folder repeats" in text and not dlg.show_btn.isHidden()
    dlg.show_btn.click()
    assert no_explorer == [str(out)]
    assert saved["parent"] == str(tmp_path / "out") and saved["metadata"] is True
    assert saved["repeats"] == {fs.key_of(tmp_path / "src" / "anna"): 5}
    assert _snapshot(tmp_path / "src") == before


def test_a_failed_export_says_so_and_can_be_retried(tmp_path):
    a = _img(tmp_path / "src", "1.png")
    ghost = (str(tmp_path / "src" / "gone.png"), "caption")
    dlg = _dialog(tmp_path, _items(a, ghost), state={"parent": str(tmp_path / "out")})
    dlg.start()
    _wait(dlg)
    assert "gone.png" in dlg.error.text() and "Nothing was exported" in dlg.error.text()
    assert dlg.finished_path is None and dlg.name_box.isEnabled()
    assert not (tmp_path / "out" / "dataset").exists()


def test_cancelling_a_running_export_removes_the_partial_folder(tmp_path, monkeypatch):
    a = _img(tmp_path / "src", "1.png")
    dlg = _dialog(tmp_path, _items(a), state={"parent": str(tmp_path / "out")})
    real = export.shutil.copy2

    def slow(s, d):
        dlg.worker.cancel()  # the user presses Cancel while this image is copying
        return real(s, d)
    monkeypatch.setattr(export.shutil, "copy2", slow)
    dlg.start()
    _wait(dlg)
    assert "Cancelled" in dlg.error.text() and dlg.finished_path is None
    assert os.listdir(tmp_path / "out") == []
    assert dlg.close_btn.isEnabled() and dlg.close_btn.text() == "Close"


def test_after_a_successful_export_close_is_the_only_primary_and_the_spin_boxes_are_off(tmp_path):
    a = _img(tmp_path / "src" / "anna", "1.png")
    dlg = _dialog(tmp_path, _items(a), state={"parent": str(tmp_path / "out")})
    dlg.show()
    spin = dlg.rows[0][1]
    assert spin.isEnabled()
    dlg.start()
    _wait(dlg)
    assert dlg.finished_path
    assert dlg.export_btn.isHidden() and not dlg.export_btn.isEnabled()
    primary = [b for b in dlg.findChildren(QPushButton) if b.objectName() == "primary" and not b.isHidden()]
    assert primary == [dlg.close_btn] and dlg.close_btn.text() == "Close"
    assert not spin.isEnabled() and not dlg.table.isEnabled()
    dlg.close()


# ------------------------------------------------------------------ the main window
def _fill(win, tmp_path, n=3, folders=("anna", "bob")):
    paths = []
    for i in range(n):
        p, _ = _img(tmp_path / "src" / folders[i % len(folders)], f"w{i}.png")
        Path(p).with_suffix(".txt").write_text(f"caption {i}", encoding="utf-8")
        paths.append(p)
    win.model.add_paths(paths)
    QApplication.processEvents()
    return paths


def _select(win, count):
    sm = win.grid.selectionModel()
    sm.clearSelection()
    for i in range(count):
        sm.select(win.proxy.index(i, 0), QItemSelectionModel.Select)


class FakeDialog:
    seen = None

    def __init__(self, items, selected, trainer_dir, state, save_state, save_trainer, selected_only, busy, parent=None,
                 trigger_of=None):
        FakeDialog.seen = (items, selected, trainer_dir, state, selected_only, busy)
        self.save_state, self.save_trainer = save_state, save_trainer

    def __getattr__(self, name):
        return lambda *a, **k: None

    def isVisible(self):
        return False

    class _Sig:
        def connect(self, f):
            pass
    finished = _Sig()


def test_the_menu_item_exists_and_follows_the_list(win, tmp_path):
    menu = win.a_export.associatedObjects()[0]
    assert "Export dataset…" in [a.text() for a in menu.actions()]
    assert not win.a_export.isEnabled()
    _fill(win, tmp_path)
    assert win.a_export.isEnabled()
    win.model.clear()
    QApplication.processEvents()
    assert not win.a_export.isEnabled()


def test_export_opens_the_dialog_with_the_list_selection_and_settings(win, tmp_path, monkeypatch):
    paths = _fill(win, tmp_path)
    _select(win, 1)
    win.s["trainer_dir"] = "T:/trainer"
    win.s["export"] = {"parent": "P"}
    monkeypatch.setattr(main_window, "ExportDialog", FakeDialog)
    win.export_dataset(True)
    items, selected, trainer, state, selected_only, busy = FakeDialog.seen
    order = [it["path"] for it in win.model.items]
    assert [i[0] for i in items] == order and sorted(i[1] for i in items) == ["caption 0", "caption 1", "caption 2"]
    assert selected == {order[0]} and trainer == "T:/trainer" and state == {"parent": "P"}
    assert selected_only is True and busy is False
    win._export_dlg.save_state({"parent": "Q"})
    win._export_dlg.save_trainer("T:/other")
    assert win.s["export"] == {"parent": "Q"} and win.s["trainer_dir"] == "T:/other"


def test_export_uses_typed_text_and_the_flags(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    win.model.set_caption(0, "")  # no caption now
    monkeypatch.setattr(main_window, "ExportDialog", FakeDialog)
    win.export_dataset()
    items = FakeDialog.seen[0]
    assert items[0][1] == "" and items[1][1] != ""
    assert FakeDialog.seen[4] is False


def test_export_with_an_empty_list_only_says_so(win, monkeypatch):
    monkeypatch.setattr(main_window, "ExportDialog", FakeDialog)
    FakeDialog.seen = None
    win.export_dataset()
    assert FakeDialog.seen is None


def test_export_selected_is_in_the_grid_menu(win, tmp_path, monkeypatch):
    _fill(win, tmp_path)
    seen = []

    class FakeMenu(QMenu):
        def exec(self, *a):
            seen.append([x.text() for x in self.actions()])

    monkeypatch.setattr(main_window, "QMenu", FakeMenu)
    win.grid.resize(800, 500)
    win.grid.show()
    QApplication.processEvents()
    win._context_menu(win.grid.visualRect(win.proxy.index(0, 0)).center())
    assert "Export selected…" in seen[0]


def test_a_real_dialog_from_the_window_exports_and_closing_the_window_aborts_cleanly(win, tmp_path):
    _fill(win, tmp_path)
    win.s["export"] = {"parent": str(tmp_path / "out")}
    win.export_dataset()
    dlg = win._export_dlg
    assert dlg is not None and dlg.plan.count == 3 and not dlg.isModal()
    dlg.start()
    _wait(dlg)
    assert (tmp_path / "out" / "dataset" / "bob" / "w1.png").is_file()
    dlg.abort()  # nothing running: no-op
    dlg.reject()
