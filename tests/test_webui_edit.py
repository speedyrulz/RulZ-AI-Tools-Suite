"""FIBO 2.0 edit training UI helpers: DatasetPicker control_dir round-trip, edit-pair counting, control-folder
exclusion from dataset counts/thumbnails/caption checks, copying a dataset with a control folder, datacheck
exclude_dirs wiring, Train tab note, and the edit_training capability."""
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import capabilities as caps, datacheck  # noqa: E402
from rulztrainer.archs import _ARCHS  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.dataset import scan_dataset  # noqa: E402


class _Box:
    def __init__(self, value=None):
        self.value = value
        self.visible = True


def _fake_picker() -> webui.DatasetPicker:
    """DatasetPicker without NiceGUI DOM elements: tests .value, set_edit_visible and control_dir helpers directly."""
    p = object.__new__(webui.DatasetPicker)
    p.rows = {}
    p.on_change = None
    p.listeners = []
    p.tick_listeners = []
    p._show_edit = False

    def ensure(path: str) -> dict:
        key = p.key(path)
        if key not in p.rows:
            ctrl = _Box("")
            ctrl.visible = p._show_edit
            p.rows[key] = {"path": path, "use": _Box(False), "res": _Box([]), "rep": _Box(1), "trig": _Box(""),
                           "cls": _Box(""), "kind": _Box("auto"), "wt": _Box(1.0), "smp": _Box(0), "ctrl": ctrl}
        return p.rows[key]

    p.ensure = ensure
    return p


def _img(path: Path, caption: str | None = None, size=(64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (120, 90, 60)).save(path)
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    return path


def test_edit_training_capability_is_fibo2_only():
    assert caps.edit_training("fibo2") is True
    for family in _ARCHS:
        assert caps.edit_training(family) == (family == "fibo2"), family
    assert caps.edit_training("") is False
    assert caps.edit_training("unknown") is False


def test_picker_control_dir_round_trip_and_visibility(tmp_path):
    a, b = str(tmp_path / "edit_ds"), str(tmp_path / "plain_ds")
    picker = _fake_picker()
    picker.value = [
        {"path": a, "repeats": 2, "control_dir": "  control  "},
        {"path": b, "repeats": 1, "control_dir": ""},
    ]
    val = picker.value
    assert val == [
        {"path": a, "resolutions": [], "repeats": 2, "control_dir": "control"},
        {"path": b, "resolutions": [], "repeats": 1},
    ]
    assert "control_dir" not in val[1]
    assert picker.control_dir_for(a) == "control"
    assert picker.control_dir_for(b) == ""
    assert picker.control_dirs() == {a: "control"}

    # Visibility follows edit_training capability
    assert all(not r["ctrl"].visible for r in picker.rows.values())
    picker.set_edit_visible(caps.edit_training("fibo2"))
    assert all(r["ctrl"].visible for r in picker.rows.values())
    picker.set_edit_visible(caps.edit_training("moss_image"))
    assert all(not r["ctrl"].visible for r in picker.rows.values())

    # Train tab note follows ticked control_dir and model family
    note_ok, warn_ok = webui.edit_training_note(val, "fibo2")
    assert "Edit training:" in note_ok and "first 3 pairs" in note_ok and not warn_ok
    note_bad, warn_bad = webui.edit_training_note(val, "krea2")
    assert note_bad == "Edit training is only supported for FIBO 2.0." and warn_bad
    assert webui.edit_training_note([val[1]], "fibo2") == ("", False)


def test_edit_pair_counting_and_missing_list(tmp_path):
    ds = tmp_path / "edits"
    _img(ds / "a.png", "make it sunny")
    _img(ds / "control" / "a.jpg")  # different extension still pairs
    _img(ds / "sub" / "b.png", "add snow")
    _img(ds / "control" / "sub" / "b.webp")
    for i in range(6):
        _img(ds / f"m{i}.png", "edit")

    assert webui.dataset_edit_pairs(ds) is None
    info = webui.dataset_edit_pairs(ds, "control")
    assert info is not None
    assert info["control_dir"] == "control"
    assert info["pairs"] == 2
    assert len(info["missing"]) == 6
    line, tip = webui.edit_pairs_text(info)
    assert "Edit pairs: 2 (control folder `control`); 6 pictures have no control picture" == line
    assert "m0.png" in tip and "m4.png" in tip and "and 1 more" in tip and "m5.png" not in tip

    # Non-edit dataset returns None
    plain = tmp_path / "plain"
    _img(plain / "x.png", "plain")
    assert webui.dataset_edit_pairs(plain) is None
    assert webui.edit_pairs_text(None) == ("", "")


def test_counts_cards_and_warnings_exclude_control_folder(tmp_path):
    ds = tmp_path / "edits"
    _img(ds / "a.png", "make it sunny")
    _img(ds / "b.png", "make it night")
    _img(ds / "control" / "a.png")  # no caption, inside control/
    _img(ds / "control" / "b.png")

    assert len(webui.list_dataset_images(str(ds))) == 4
    assert webui.dataset_counts([str(ds)]) == {str(ds): (4, 2)}
    cards = webui.dataset_cards([str(ds)])
    assert cards[0]["images"] == 4 and cards[0]["captioned"] == 2
    assert "its 2 pictures train as ordinary pictures" in webui.unset_control_hint(ds)
    for cdir, expected in [("", 4), ("control", 2)]:
        cfg = TrainConfig(model_arch="fibo2", datasets=[{"path": str(ds), "control_dir": cdir}],
                          cache_dir=str(tmp_path / "cache"))
        assert len(scan_dataset(cfg)) == expected
        assert len(webui.list_dataset_images(str(ds), cdir)) == expected
        warnings = webui.start_warnings(cfg)
        assert any("its 2 pictures train as ordinary pictures" in w for w in warnings) == (not cdir)
        assert any(f"2 of {expected} images have no caption" in w for w in warnings) == (not cdir)

    # Custom control folder name passed via control_dirs / DatasetSpec.control_dir
    custom = tmp_path / "custom"
    _img(custom / "p1.png", "edit 1")
    _img(custom / "before" / "p1.png")
    assert webui.dataset_counts([str(custom)], {str(custom): "before"}) == {str(custom): (1, 1)}
    cfg = TrainConfig(datasets=[{"path": str(custom), "control_dir": "before"}])
    warnings = webui.start_warnings(cfg)
    assert not any("have no caption" in w for w in warnings)


def test_copy_into_dataset_carries_control_folder_without_counting_it(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "dest"
    _img(src / "a.png", "make it blue")
    _img(src / "control" / "a.png")
    _img(src / "control" / "sub" / "b.jpg")
    dest.mkdir()

    res = webui.copy_into_dataset(src, dest, "control")
    assert res["copied"] == 2  # a.png + a.txt only
    assert res["control_copied"] == 2
    assert res["kept"] == 0 and res["ignored"] == 0
    assert (dest / "a.png").is_file() and (dest / "a.txt").is_file()
    assert (dest / "control" / "a.png").is_file()
    assert (dest / "control" / "sub" / "b.jpg").is_file()


def test_copy_into_dataset_that_breaks_leaves_no_cut_file(tmp_path, monkeypatch):
    """A disk that fills up half way through a picture: no cut picture under its real name (the next copy counted it as
    already there), nothing hidden left behind, and the next copy brings it."""
    src, dest = tmp_path / "src", tmp_path / "dest"
    _img(src / "a.png")
    dest.mkdir()
    os.utime(src / "a.png", (1_600_000_000, 1_600_000_000))
    whole = (src / "a.png").read_bytes()

    def full_disk(a, b, **kw):
        Path(b).write_bytes(whole[:len(whole) // 2])
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        for name in ("copyfile", "copy2"):
            m.setattr(webui.shutil, name, full_disk)
        with pytest.raises(OSError):
            webui.copy_into_dataset(src, dest)
    assert list(dest.iterdir()) == []
    assert webui.copy_into_dataset(src, dest)["copied"] == 1
    assert (dest / "a.png").read_bytes() == whole and [p.name for p in dest.iterdir()] == ["a.png"]
    assert int((dest / "a.png").stat().st_mtime) == 1_600_000_000  # (the picture's own date is kept)


def test_copy_into_dataset_keeps_an_upload_that_came_in_meanwhile(tmp_path, monkeypatch):
    src, dest = tmp_path / "src", tmp_path / "dest"
    _img(src / "a.png")
    dest.mkdir()
    real = webui.shutil.copyfile

    def slow(a, b, **kw):
        (dest / "a.png").write_bytes(b"uploaded")
        return real(a, b, **kw)

    monkeypatch.setattr(webui.shutil, "copyfile", slow)
    res = webui.copy_into_dataset(src, dest)
    assert (res["copied"], res["kept"]) == (0, 1)
    assert (dest / "a.png").read_bytes() == b"uploaded" and [p.name for p in dest.iterdir()] == ["a.png"]


def test_copy_into_dataset_waits_for_a_file_that_is_held_for_a_moment(tmp_path, monkeypatch):
    """Windows refuses to rename a file a virus scanner has open: that must not end the whole copy."""
    src, dest = tmp_path / "src", tmp_path / "dest"
    _img(src / "a.png")
    dest.mkdir()
    real, tries = os.replace, []

    def held(a, b):
        tries.append(b)
        if len(tries) == 1:
            raise PermissionError(13, "held")
        real(a, b)

    monkeypatch.setattr(os, "replace", held)
    assert webui.copy_into_dataset(src, dest)["copied"] == 1
    assert len(tries) == 2 and [p.name for p in dest.iterdir()] == ["a.png"]


def test_datacheck_wrappers_pass_exclude_dirs(tmp_path, monkeypatch):
    ds = tmp_path / "edits"
    _img(ds / "a.png", "edit")
    _img(ds / "control" / "a.png")
    expected = [(ds / "control").resolve()]

    seen = {}

    def fake_run_check(folder, **kw):
        seen["run_check"] = kw.get("exclude_dirs")
        return {"count": 1, "seconds": 0.1}

    def fake_is_stale(report, folder, exclude_dirs=None):
        seen["is_stale"] = exclude_dirs
        return False

    monkeypatch.setattr(datacheck, "run_check", fake_run_check)
    monkeypatch.setattr(datacheck, "is_stale", fake_is_stale)

    def fake_load_report(folder, exclude_dirs=None):  # (load_report works out `stale` itself, with the excluded folders)
        seen["is_stale"] = exclude_dirs
        return {"version": datacheck.VERSION, "stale": exclude_dirs is None}

    monkeypatch.setattr(datacheck, "load_report", fake_load_report)

    webui.run_dataset_check(ds, resolutions=[1.0])
    assert seen["run_check"] is None
    webui.run_dataset_check(ds, "control", resolutions=[1.0])
    assert seen["run_check"] == expected

    assert webui.dataset_check_is_stale({}, ds, "control") is False
    assert seen["is_stale"] == expected

    seen.clear()
    rep = webui.load_dataset_check(ds, "control")
    assert rep is not None and rep["stale"] is False
    assert seen["is_stale"] == expected
