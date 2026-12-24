"""Trigger-safe export: only the exported copies lose the trigger word, and only where it is one."""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from captioner import export, export_dialog

_app = QApplication.instance() or QApplication([])


def _img(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(b"data")
    return str(p)


def _dialog(tmp_path, items, trigger_of=None, state=None, **kw):
    state = dict({"parent": str(tmp_path / "out")}, **(state or {}))
    (tmp_path / "apps" / "cap").mkdir(parents=True, exist_ok=True)
    return export_dialog.ExportDialog(items, set(), "", state, app_dir=tmp_path / "apps" / "cap",
                                      trigger_of=trigger_of, **kw)


def _wait(dlg):
    import time
    end = time.time() + 15
    while dlg.worker is not None and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)


@pytest.mark.parametrize("caption, expected", [
    ("ohwx, a man", "a man"),
    ("OhWx, a man", "a man"),
    ("  ohwx  ,a man", "a man"),
    ("ohwx,\na man", "a man"),
    ("ohwx, ohwx, a man", "ohwx, a man"),
    ("ohwx_2, x", "ohwx_2, x"),
    ("ohwx person, x", "ohwx person, x"),
    ("ohwxx, x", "ohwxx, x"),
    ("a man, ohwx, x", "a man, ohwx, x"),
    ("ohwx a man", "ohwx a man"),
    ("ohwx", "ohwx"),
    ("ohwx,", "ohwx,"),
    (" ohwx ,  ", " ohwx ,  "),
])
def test_without_trigger(caption, expected):
    assert export.without_trigger(caption, "ohwx") == expected


def test_triggers_of_several_words_and_with_regex_characters():
    assert export.without_trigger("Ohwx Person, x", "ohwx person") == "x"
    assert export.without_trigger("sks (v2), x", " sks (v2) ") == "x"
    assert export.without_trigger("abc, x", "a.c") == "abc, x"
    assert export.starts_with_trigger("ohwx, x", "ohwx") and export.starts_with_trigger("ohwx,", "ohwx")
    assert not export.starts_with_trigger("ohwx", "ohwx")
    assert not export.starts_with_trigger(", x", "") and not export.starts_with_trigger(", x", None)


def test_only_too_long_is_not_flagged():
    assert not export.flagged(()) and not export.flagged([("toolong", "too long")])
    assert export.flagged([("toolong", "too long"), ("cut", "cut off")])
    assert export.flagged([("length", "much longer than the others")])


def test_the_export_writes_the_shortened_copies_only(tmp_path):
    a, v = _img(tmp_path / "s", "1.png"), _img(tmp_path / "s", "2.mp4")
    original = tmp_path / "s" / "1.txt"
    original.write_text("ohwx, a man", encoding="utf-8")
    saved = []
    dlg = _dialog(tmp_path, [(a, "ohwx, a man", False), (v, "OHWX , a clip", False)], lambda p: "ohwx",
                  {"metadata": True}, save_state=saved.append)
    assert dlg.trigger_box.isEnabled() and not dlg.trigger_box.isChecked()  # off to begin with
    assert dlg.trigger_box.text().endswith(": 2 captions start with it")
    assert [f[2] for f in dlg.plan.files] == ["ohwx, a man", "OHWX , a clip"]
    dlg.trigger_box.setChecked(True)
    assert dlg.trigger_box.text().endswith(": 2 captions start with it")  # counted before they are changed
    dlg.start()
    _wait(dlg)
    out = tmp_path / "out" / dlg.dataset_name() / "s"
    assert (out / "1.txt").read_text(encoding="utf-8") == "a man"
    assert (out / "2.txt").read_text(encoding="utf-8") == "a clip"
    meta = (out.parent / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["text"] for line in meta] == ["a man", "a clip"]
    assert original.read_text(encoding="utf-8") == "ohwx, a man"
    assert saved[0]["leave_out_trigger"] is True
    again = _dialog(tmp_path, [(a, "ohwx, a man", False)], lambda p: "ohwx", saved[0])
    assert again.trigger_box.isChecked() and again.plan.files[0][2] == "a man"


@pytest.mark.parametrize("triggers, why", [
    ({"a": "ohwx", "b": "sks"}, "different"),
    ({"a": "ohwx", "b": ""}, "different"),
    ({"a": "", "b": ""}, "no trigger word"),
])
def test_the_box_is_off_and_says_why(tmp_path, triggers, why):
    a, b = _img(tmp_path / "a", "1.png"), _img(tmp_path / "b", "1.png")
    saved = []
    dlg = _dialog(tmp_path, [(a, "ohwx, x", False), (b, "ohwx, y", False)],
                  lambda p: triggers[os.path.basename(os.path.dirname(p))], {"leave_out_trigger": True},
                  save_state=saved.append)
    assert not dlg.trigger_box.isEnabled() and not dlg.trigger_box.isChecked()
    assert why in dlg.trigger_note.text() and not dlg.trigger_note.isHidden()
    assert [f[2] for f in dlg.plan.files] == ["ohwx, x", "ohwx, y"]
    dlg.start()
    _wait(dlg)
    assert saved[0]["leave_out_trigger"] is True  # the choice is kept for a dataset where it can be used


def test_only_the_exported_images_decide_and_case_does_not_matter(tmp_path):
    a, b = _img(tmp_path / "a", "1.png"), _img(tmp_path / "b", "1.png")
    triggers = {a: "ohwx", b: "sks"}
    dlg = _dialog(tmp_path, [(a, "ohwx, x", False), (b, "sks, y", True)], triggers.get, {"leave_out_trigger": True})
    assert not dlg.trigger_box.isEnabled()
    dlg.flagged_box.setChecked(True)
    assert dlg.trigger_box.isEnabled() and dlg.trigger_box.isChecked() and dlg.plan.files[0][2] == "x"
    assert dlg.trigger_box.text().endswith(": 1 caption starts with it") and dlg.trigger_note.isHidden()
    triggers[b] = "OHWX"
    dlg.flagged_box.setChecked(False)
    assert dlg.trigger_box.isEnabled()


def test_without_a_trigger_function_the_box_is_off(tmp_path):
    a = _img(tmp_path / "s", "1.png")
    dlg = _dialog(tmp_path, [(a, "ohwx, x", False)])
    assert not dlg.trigger_box.isEnabled() and "no trigger word" in dlg.trigger_note.text()
    assert dlg.plan.files[0][2] == "ohwx, x" and dlg.export_btn.isEnabled()


def test_the_repeats_box_fits_its_row(tmp_path):
    from PySide6.QtWidgets import QApplication
    app, before = QApplication.instance(), QApplication.instance().styleSheet()
    app.setStyleSheet("QSpinBox { min-height: 44px; }")
    try:
        img = tmp_path / "a" / "x.png"
        img.parent.mkdir()
        img.write_bytes(b"x")
        d = _dialog(tmp_path, [(str(img), "a cat", False)])
        d.show()
        QApplication.processEvents()
        assert d.table.rowHeight(0) >= d.rows[0][1].height() >= 44
        d.close()
    finally:
        app.setStyleSheet(before)


def test_a_trigger_changed_behind_the_window_is_shown_before_exporting(tmp_path):
    items = [(_img(tmp_path / "a", "x.png"), "ohwx, a cat", False)]
    now = ["ohwx"]
    d = _dialog(tmp_path, items, lambda p: now[0], {"leave_out_trigger": True})
    d.fresh = lambda: items
    assert d.trigger_box.isChecked()
    now[0] = "sks"
    d.start()
    assert d.worker is None and "trigger word changed" in d.error.text()
    d.start()
    _wait(d)
    assert d.finished_path
