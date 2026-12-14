"""Per-folder prompts, prefix, suffix and trigger word (1.13.0)."""
import copy
import os
import time

import pytest
from PySide6.QtGui import QColor, QImage

from captioner import backend, folder_dialog, folder_settings as fs
from captioner.config import DEFAULT_SETTINGS, load_settings
from captioner.model import ImageModel
from captioner.vast_engine import VastEngine
# the vast.ai fakes of test_vast.py (and its autouse fixture, which keeps the tests off the network)
from test_vast import (FakeApi, FakeRemote, collect, job_for, make_engine, no_network, results_for,  # noqa: F401
                       run_of, start_engine)


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


def _table(tmp_path, **by_folder):
    """{folder name under tmp_path: {field: value}} as a folder_settings table."""
    return {fs.key_of(tmp_path / name): fs.new_entry(tmp_path / name, **fields) for name, fields in by_folder.items()}


# ------------------------------------------------------------------ keys and lookup
def test_keys_ignore_case_slashes_and_a_trailing_separator():
    a = fs.key_of("C:\\Data\\Set")
    assert a == fs.key_of("c:/data/set/") == fs.key_of("C:/Data/Set/./") == fs.key_of("C:/Data/x/../Set")
    assert fs.key_of("C:/Data/Set") != fs.key_of("C:/Data/Set2")


def test_the_nearest_folder_with_settings_wins_and_subfolders_inherit():
    table = {fs.key_of("D:/sets/anna"): fs.new_entry("D:/sets/anna", trigger="anna"),
             fs.key_of("D:/sets/anna/closeups"): fs.new_entry("D:/sets/anna/closeups", prefix="close, ")}
    assert fs.for_image("D:/sets/anna/a.png", table) == {"trigger": "anna"}
    assert fs.for_image("D:\\SETS\\Anna\\b.png", table) == {"trigger": "anna"}
    assert fs.for_image("D:/sets/anna/wide/a.png", table) == {"trigger": "anna"}  # a subfolder inherits
    assert fs.for_image("D:/sets/anna/closeups/a.png", table) == {"prefix": "close, "}  # its own entry only
    assert fs.for_image("D:/sets/bob/a.png", table) == {} and fs.for_image("D:/a.png", table) == {}
    assert fs.for_image("D:/sets/anna/a.png", {}) == {} and fs.for_image("D:/sets/anna/a.png", None) == {}


def test_an_empty_override_is_not_an_absent_one():
    table = {fs.key_of("D:/s"): {"prefix": "", "suffix": 5, "junk": "x", "path": "D:/s"}}
    ov = fs.for_image("D:/s/a.png", table)
    assert ov == {"prefix": ""}  # "" is overridden; a non-text value, an unknown field and the display path are not
    system, user, s = fs.apply("D:/s/a.png", "sys", "usr", {"prefix": "main, ", "suffix": "."}, table)
    assert (system, user, s["prefix"], s["suffix"]) == ("sys", "usr", "", ".")


def test_apply_copies_the_settings_only_when_something_changes():
    s = {"prefix": "a", "trigger": "t"}
    table = {fs.key_of("D:/s"): fs.new_entry("D:/s", trigger="x", system="S")}
    assert fs.apply("D:/other/a.png", "sys", "usr", s, table)[2] is s
    out = fs.apply("D:/s/a.png", "sys", "usr", s, table)
    assert out[0] == "S" and out[1] == "usr" and out[2] == {"prefix": "a", "trigger": "x"} and s["trigger"] == "t"
    assert fs.apply("D:/s/a.png", "sys", "usr", s, table, prompts=False)[:2] == ("sys", "usr")


def test_folders_of_counts_each_folder_once():
    got = fs.folders_of(["D:/s/a/1.png", "d:\\S\\a\\2.png", "D:/s/b/3.png"])
    assert [n for _, n in got] == [2, 1]


# ------------------------------------------------------------------ settings and fill_for_image
def test_the_default_is_empty_and_a_bad_value_is_dropped(tmp_path):
    assert DEFAULT_SETTINGS["folder_settings"] == {}
    from captioner import config
    config.SETTINGS_FILE.write_text('{"folder_settings": [1, 2]}', encoding="utf-8")
    assert load_settings()["folder_settings"] == {}


def test_fill_for_image_uses_the_folders_prompts_prefix_suffix_and_trigger(tmp_path):
    a, b = str(tmp_path / "anna" / "red_dress.png"), str(tmp_path / "bob" / "x.png")
    table = _table(tmp_path, anna=dict(system="Photos of {trigger}", user="Describe {filename}", prefix="{trigger}: ",
                                       suffix=" [{folder}]", trigger="anna"))
    s = dict(DEFAULT_SETTINGS, folder_settings=table, trigger="main", prefix="m ", suffix=" m")
    system, user, s2 = backend.fill_for_image(a, "main sys {trigger}", "main user", s)
    assert (system, user) == ("Photos of anna", "Describe red dress")
    assert (s2["prefix"], s2["suffix"], s2["trigger"]) == ("anna: ", " [anna]", "anna")
    assert s["prefix"] == "m " and s["trigger"] == "main"  # the settings given are not changed
    # another folder: the main settings, with the main trigger
    system, user, s3 = backend.fill_for_image(b, "main sys {trigger}", "main user", s)
    assert (system, user, s3["prefix"], s3["suffix"]) == ("main sys main", "main user", "m ", " m")


def test_fill_for_image_without_folder_prompts_keeps_the_given_prompts(tmp_path):
    a = str(tmp_path / "anna" / "a.png")
    table = _table(tmp_path, anna=dict(system="folder sys", user="folder user", prefix="{trigger}: ", trigger="anna"))
    s = dict(DEFAULT_SETTINGS, folder_settings=table)
    system, user, s2 = backend.fill_for_image(a, "given {trigger}", "u", s, folder_prompts=False)
    assert (system, user) == ("given anna", "u") and s2["prefix"] == "anna: "  # prefix and trigger still apply
    system, user, _ = backend.fill_for_image(a, "given", "u", s)
    assert (system, user) == ("folder sys", "folder user")


def test_fill_for_image_is_unchanged_without_a_table():
    s = dict(DEFAULT_SETTINGS, trigger="ohwx", prefix="{trigger} ")
    assert backend.fill_for_image("C:/x/red_dress/a.png", "{folder}", "{filename}", s)[:2] == ("red dress", "a")
    assert "folder_settings" not in {k for k in backend.fill_for_image("C:/x/a.png", "", "", {})[2]}


# ------------------------------------------------------------------ the caption check
def _model(tmp_path, items):
    paths = []
    for folder, name, caption in items:
        p = _image(tmp_path / folder / f"{name}.png")
        (tmp_path / folder / f"{name}.txt").write_text(caption, encoding="utf-8")
        paths.append(p)
    m = ImageModel()
    m.add_paths(paths)
    return m


def _codes(m):
    return {m.items[r]["path"].replace("\\", "/").rsplit("/", 1)[1][:-4]: [c for c, _ in m.items[r].get("issues", ())]
            for r in range(len(m.items))}


def test_the_check_uses_the_prefix_and_trigger_of_the_images_folder(tmp_path):
    m = _model(tmp_path, [("anna", "a", "anna, a woman"), ("anna", "b", "a woman"),
                          ("bob", "c", "bob, a man"), ("bob", "d", "a man")])
    table = _table(tmp_path, anna=dict(prefix="{trigger}, ", trigger="anna"))
    m.set_review_options(prefix="bob, ", trigger="bob", required=["{trigger}"], folders=table)
    m.recheck()
    codes = _codes(m)
    # anna's images must have "anna" and start with "anna, "; bob's use the main "bob"
    assert "required" not in codes["a"] and "required" in codes["b"]
    assert "required" not in codes["c"] and "required" in codes["d"]
    # without the table every image is held to the main trigger
    m.set_review_options(prefix="bob, ", trigger="bob", required=["{trigger}"])
    m.recheck()
    assert "required" in _codes(m)["a"] and "required" not in _codes(m)["c"]


def test_the_folders_prefix_is_left_out_when_the_check_looks_at_how_a_caption_starts(tmp_path):
    refusal = "anna, I'm sorry, I can't help with that."
    m = _model(tmp_path, [("anna", "a", refusal), ("bob", "b", refusal.replace("that", "this"))])
    table = _table(tmp_path, anna=dict(prefix="anna, "))
    m.set_review_options(folders=table)
    m.recheck()
    # in anna's folder what follows "anna, " is a refusal; bob has no such prefix, so "anna, I'm" is not one
    assert _codes(m) == {"a": ["refusal"], "b": []}
    m.set_review_options(prefix="anna, ")  # the main prefix instead: both start with it
    m.recheck()
    assert _codes(m) == {"a": ["refusal"], "b": ["refusal"]}
    m.set_review_options(prefix="anna, ", folders=_table(tmp_path, bob=dict(prefix="")))  # bob overrides to ""
    m.recheck()
    assert _codes(m) == {"a": ["refusal"], "b": []}


def test_changing_only_the_folder_table_checks_again(tmp_path):
    m = _model(tmp_path, [("anna", "a", "a woman"), ("bob", "b", "a woman")])
    m.set_review_options(required=["{trigger}"], trigger="x")
    m.recheck()
    assert "required" in _codes(m)["a"] and "required" in _codes(m)["b"]
    m.set_review_options(required=["{trigger}"], trigger="x", folders=_table(tmp_path, anna=dict(trigger="woman")))
    m.recheck()
    assert "required" not in _codes(m)["a"] and "required" in _codes(m)["b"]


def test_the_check_over_20000_images_stays_quick_with_folder_settings(tmp_path):
    m = ImageModel()
    m.items = [{"path": f"D:/sets/f{n % 40}/img{n}.png", "caption": "ohwx, a woman", "has_file": True,
                "status": "idle"} for n in range(20_000)]
    table = {fs.key_of(f"D:/sets/f{n}"): fs.new_entry(f"D:/sets/f{n}", trigger="ohwx", prefix="ohwx, ")
             for n in range(0, 40, 2)}
    table[fs.key_of("D:/sets")] = fs.new_entry("D:/sets", suffix="")
    m.set_review_options(trigger="main", required=["{trigger}"], folders=table)
    t0 = time.perf_counter()
    assert m._look_all(None)
    took = time.perf_counter() - t0
    assert took < 8, took
    assert all(it["own"] for it in m.items)
    flagged = sum(bool(it["own"][2][0]) for it in m.items)  # inspect() gives ([(code, what)], words, key)
    assert flagged == 10_000  # the 20 folders without their own trigger word lack "main"


# ------------------------------------------------------------------ vast.ai
def _folder_job(tmp_path, **by_folder):
    paths = [_image(tmp_path / "anna" / "front.png"), _image(tmp_path / "bob" / "back.png")]
    table = _table(tmp_path, **by_folder)
    return paths, dict(job_for(paths), system="Photos of {trigger}", user="Describe",
                       s=dict(DEFAULT_SETTINGS, trigger="main", prefix="m: ", folder_settings=table))


def test_the_manifest_has_prompts_when_a_folder_overrides_without_placeholders(tmp_path):
    paths, job = _folder_job(tmp_path, anna=dict(system="Anna photos", user="Describe Anna"))
    job["system"] = "plain system"  # no placeholder anywhere in the main prompts
    remote = FakeRemote(results_for(["000000", "000001"]))
    e = make_engine(FakeApi(), remote)
    got = collect(e)
    start_engine(e, job)
    assert remote.manifest["prompts"] == {"000000": ["Anna photos", "Describe Anna"],
                                          "000001": ["plain system", "Describe"]}
    assert remote.manifest["system"] == "plain system"
    assert run_of()["settings"]["folder_settings"] == job["s"]["folder_settings"]
    assert got["captioned"] == [(paths[0], "m: cap 000000"), (paths[1], "m: cap 000001")]


def test_the_folders_trigger_fills_the_manifest_and_the_result(tmp_path):
    paths, job = _folder_job(tmp_path, anna=dict(trigger="anna", prefix="{trigger}: "))
    remote = FakeRemote(results_for(["000000", "000001"]))
    e = make_engine(FakeApi(), remote)
    got = collect(e)
    start_engine(e, job)
    assert remote.manifest["prompts"]["000000"][0] == "Photos of anna"
    assert remote.manifest["prompts"]["000001"][0] == "Photos of main"
    assert got["captioned"] == [(paths[0], "anna: cap 000000"), (paths[1], "m: cap 000001")]


def test_the_recorded_folder_settings_are_a_copy_taken_at_the_start(tmp_path):
    paths, job = _folder_job(tmp_path, anna=dict(prefix="A: "))
    e = make_engine(FakeApi(), FakeRemote(results_for(["000000", "000001"])))
    collect(e)
    start_engine(e, job)
    job["s"]["folder_settings"].clear()  # the user edits the settings while the run is out
    rec = run_of()
    assert list(rec["settings"]["folder_settings"].values())[0]["prefix"] == "A: "
    # a result read later (after a restart) uses the recorded values
    got = VastEngine.result({"content": "cap", "finish_reason": "stop", "error": None}, rec["settings"], paths[0])
    assert got == ("caption", "A: cap", False)
    assert VastEngine.result({"content": "cap", "finish_reason": "stop", "error": None}, rec["settings"],
                             paths[1]) == ("caption", "m: cap", False)


def test_no_folder_settings_in_the_record_without_a_table_and_old_records_work(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    e = make_engine(FakeApi(), FakeRemote(results_for(["000000"])))
    collect(e)
    start_engine(e, job_for(paths))
    assert "folder_settings" not in run_of()["settings"]
    old = {"prefix": "{trigger}|", "suffix": "", "single_line": True}  # no trigger, no folder_settings
    rec = {"content": "a cat", "finish_reason": "stop", "error": None}
    assert VastEngine.result(rec, old, "C:/x/red_dress/a.png") == ("caption", "|a cat", False)


# ------------------------------------------------------------------ the dialog
MAIN = {"system": "main sys", "user": "main user", "prefix": "m, ", "suffix": " m", "trigger": "main"}


def test_the_dialog_lists_folders_with_counts_and_marks_custom_ones(tmp_path):
    table = _table(tmp_path, anna=dict(trigger="anna"))
    folders = [(str(tmp_path / "anna"), 3), (str(tmp_path / "bob"), 1)]
    d = folder_dialog.FolderSettingsDialog(table, folders, MAIN)
    # the common parent comes first (4 images below it), then the two folders, indented, by name
    assert d.list.count() == 3
    assert "(4 images)" in d.list.item(0).text() and "custom" not in d.list.item(0).text()
    assert d.list.item(1).text() == "    anna  (3 images)  - custom"
    assert d.list.item(2).text() == "    bob  (1 image)"
    assert d.list.item(1).toolTip() == str(tmp_path / "anna")
    assert d.list.item(1).font().bold() and not d.list.item(2).font().bold()
    assert d.windowTitle() == "Folder settings"


def test_the_dialog_edits_a_field_and_returns_a_new_table(tmp_path):
    table = _table(tmp_path, anna=dict(trigger="anna"))
    before = copy.deepcopy(table)
    folders = [(str(tmp_path / "anna"), 3), (str(tmp_path / "bob"), 1)]
    d = folder_dialog.FolderSettingsDialog(table, folders, MAIN)
    d.list.setCurrentRow(1)
    # anna: the trigger is overridden and shown; the prefix is greyed out and shows the main value
    assert d.checks["trigger"].isChecked() and d.edits["trigger"].text() == "anna"
    assert not d.checks["prefix"].isChecked() and d.edits["prefix"].text() == "m, " and not d.edits["prefix"].isEnabled()
    d.edits["trigger"].setText("anna2")
    d.checks["prefix"].setChecked(True)  # starts from the main value
    assert d.edits["prefix"].text() == "m, " and d.edits["prefix"].isEnabled()
    d.edits["prefix"].setText("A: ")
    d.checks["system"].setChecked(True)
    d.edits["system"].setPlainText("Anna system")
    d.list.setCurrentRow(2)  # bob: nothing overridden, the main values show
    assert not d.checks["trigger"].isChecked() and d.edits["trigger"].text() == "main"
    d.checks["suffix"].setChecked(True)
    d.edits["suffix"].setText("")  # overriding to empty is an override
    out = d.result_table()
    assert table == before  # the given table is not changed
    anna, bob = out[fs.key_of(tmp_path / "anna")], out[fs.key_of(tmp_path / "bob")]
    assert fs.overrides(anna) == {"trigger": "anna2", "prefix": "A: ", "system": "Anna system"}
    assert fs.overrides(bob) == {"suffix": ""}
    assert anna["path"] == str(tmp_path / "anna")


def test_switching_an_override_off_drops_the_field_and_the_last_one_drops_the_folder(tmp_path):
    table = _table(tmp_path, anna=dict(trigger="anna"))
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "anna"), 2)], MAIN)
    assert d.list.count() == 1
    d.checks["trigger"].setChecked(False)
    assert d.edits["trigger"].text() == "main" and "custom" not in d.list.item(0).text()
    assert d.result_table() == {}
    d.checks["user"].setChecked(True)
    d.edits["user"].setPlainText("u")
    assert fs.overrides(d.result_table()[fs.key_of(tmp_path / "anna")]) == {"user": "u"}
    d.remove_current()  # Remove settings
    assert d.result_table() == {} and d.list.count() == 1  # the folder still has images: it stays listed


def test_a_folder_with_settings_but_no_images_is_listed_and_can_be_removed(tmp_path):
    table = _table(tmp_path, gone=dict(prefix="g, "), anna=dict(trigger="anna"))
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "anna"), 2)], MAIN)
    assert d.list.count() == 2
    gone = next(i for i in range(2) if "not in the list" in d.list.item(i).text())
    d.list.setCurrentRow(gone)
    assert d.edits["prefix"].text() == "g, "
    assert d.result_table().keys() == table.keys()  # kept as they are when left alone
    d.remove_current()
    assert d.list.count() == 1
    assert list(d.result_table()) == [fs.key_of(tmp_path / "anna")]


def test_the_dialog_with_no_images_and_no_settings_has_nothing_to_pick(tmp_path):
    d = folder_dialog.FolderSettingsDialog({}, [], MAIN)
    assert d.list.count() == 0 and d.result_table() == {} and not d.remove_btn.isEnabled()


def test_parent_folders_above_several_listed_folders_are_offered(tmp_path):
    folders = [str(tmp_path / "set" / "person1"), str(tmp_path / "set" / "person2"),
               str(tmp_path / "other" / "x" / "p3")]
    got = fs.common_parents(folders)
    # "set" holds two listed folders and the common root (tmp_path) holds all three; "other" and "x" hold one
    assert got == [str(tmp_path), str(tmp_path / "set")]
    assert fs.common_parents(folders[:1]) == [] and fs.common_parents([]) == []
    assert fs.common_parents([str(tmp_path / "a"), str(tmp_path / "a")]) == []  # one folder twice
    assert all(fs.key_of(p) != fs.key_of(os.path.splitdrive(p)[0] + os.sep) for p in got)  # never a drive root


def test_the_common_root_stops_at_the_deepest_folder_holding_them_all(tmp_path):
    got = fs.common_parents([str(tmp_path / "a" / "b" / "c" / "1"), str(tmp_path / "a" / "b" / "c" / "2")])
    assert got == [str(tmp_path / "a" / "b" / "c")]  # not a/b, a, or anything above


def test_the_dialog_sets_a_parent_with_no_images_of_its_own_and_lookup_uses_it(tmp_path):
    folders = [(str(tmp_path / "set" / "person1"), 2), (str(tmp_path / "set" / "person2"), 3)]
    d = folder_dialog.FolderSettingsDialog({}, folders, MAIN)
    assert [d.list.item(i).text() for i in range(3)] == ["set  (5 images)", "    person1  (2 images)",
                                                          "    person2  (3 images)"]
    d.checks["trigger"].setChecked(True)
    d.edits["trigger"].setText("both")
    assert d.list.item(0).text().endswith("- custom")
    table = d.result_table()
    assert fs.for_image(str(tmp_path / "set" / "person2" / "a.png"), table) == {"trigger": "both"}
    assert fs.for_image(str(tmp_path / "elsewhere" / "a.png"), table) == {}


def test_a_saved_parent_with_no_images_of_its_own_counts_what_is_below(tmp_path):
    table = _table(tmp_path, set=dict(prefix="s, "))
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "set" / "p1"), 2)], MAIN)
    assert d.list.item(0).text() == "set  (2 images)  - custom"  # not "(not in the list)"


def test_remove_settings_is_not_a_primary_or_default_button(tmp_path):
    d = folder_dialog.FolderSettingsDialog({}, [(str(tmp_path / "a"), 1)], MAIN)
    assert d.remove_btn.objectName() != "primary" and not d.remove_btn.autoDefault() and not d.remove_btn.isDefault()
    ok = d.buttons.button(folder_dialog.QDialogButtonBox.Ok)
    assert ok.objectName() == "primary" and ok.isDefault()


def test_removing_a_folder_that_is_not_in_the_list_keeps_the_selection_and_editor_in_step(tmp_path):
    table = _table(tmp_path, gone1=dict(prefix="1, "), gone2=dict(prefix="2, "), gone3=dict(prefix="3, "))
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "anna"), 2)], MAIN)
    texts = [d.list.item(i).text() for i in range(d.list.count())]
    assert [t.strip().split()[0] for t in texts] == ["anna", "gone1", "gone2", "gone3"]
    row = next(i for i in range(d.list.count()) if d.list.item(i).text().strip().startswith("gone1"))
    d.list.setCurrentRow(row)
    d.remove_current()
    assert d.list.count() == 3
    cur = d.list.currentRow()
    # what is highlighted is what the editor is bound to
    assert d.order[cur] == d.current and d.list.item(cur).text().strip().startswith("gone2")
    assert d.edits["prefix"].text() == "2, "
    assert not any("gone1" in d.list.item(i).text() for i in range(d.list.count()))


def test_the_indentation_is_recomputed_after_a_removal(tmp_path):
    table = _table(tmp_path, set=dict(prefix="s, "))
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "set" / "p1"), 1)], MAIN)
    d.list.setCurrentRow(0)
    d.remove_current()  # the parent has images below it: it stays, no longer custom
    assert d.list.count() == 2 and d.list.item(0).text() == "set  (1 image)"  # still listed, no longer custom
    assert d.list.item(1).text() == "    p1  (1 image)"
    table = _table(tmp_path, top=dict(prefix="t, "))
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "top" / "x"), 1), (str(tmp_path / "top" / "y"), 1)], MAIN)
    assert d.list.item(1).text().startswith("    ")


def test_trigger_and_user_overrides_are_stripped_when_used():
    table = {fs.key_of("D:/s"): {"trigger": " anna ", "user": "   ", "path": "D:/s"}}
    assert fs.for_image("D:/s/a.png", table) == {"trigger": "anna", "user": ""}
    s = backend.fill_for_image("D:/s/a.png", "sys", "main user", dict(DEFAULT_SETTINGS, folder_settings=table,
                                                                    prefix="{trigger}, "))
    assert s[2]["prefix"] == "anna, " and s[1] == ""


def test_an_entry_with_nothing_overridden_does_not_shadow_a_parent():
    table = {fs.key_of("D:/s"): fs.new_entry("D:/s", trigger="parent"), fs.key_of("D:/s/sub"): {"path": "D:/s/sub"},
             fs.key_of("D:/s/sub2"): {}}
    assert fs.for_image("D:/s/sub/a.png", table) == {"trigger": "parent"}
    assert fs.for_image("D:/s/sub2/a.png", table) == {"trigger": "parent"}


def test_the_dialog_drops_entries_with_nothing_overridden(tmp_path):
    table = dict(_table(tmp_path, anna=dict(trigger="a")), **{fs.key_of(tmp_path / "empty"): {"path": "x"}})
    d = folder_dialog.FolderSettingsDialog(table, [(str(tmp_path / "anna"), 1)], MAIN)
    assert list(d.result_table()) == [fs.key_of(tmp_path / "anna")]


def test_match_names_the_folder_whose_settings_apply():
    table = {fs.key_of("D:/sets/anna"): fs.new_entry("D:/sets/anna", trigger="anna")}
    key, ov = fs.match("D:/sets/anna/closeups/a.png", table)
    assert key == fs.key_of("D:/sets/anna") and ov == {"trigger": "anna"}
    assert fs.match("D:/sets/bob/a.png", table) == (None, {})
