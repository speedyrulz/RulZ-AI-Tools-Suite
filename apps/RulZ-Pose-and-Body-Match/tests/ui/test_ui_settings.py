"""settings.json: defaults, round trip, bad files, unknown fields, atomic save."""

import json
import os

import pytest

from posematch.ui import settings as s


def test_defaults_when_the_file_is_missing(tmp_path):
    loaded, warnings = s.load(tmp_path)
    assert warnings == []
    assert loaded == s.Settings()
    assert (loaded.theme, loaded.engine, loaded.device, loaded.idle_minutes) == ("dark", "nlf-l", "auto", 5)
    assert (loaded.last_library, loaded.pose_weight, loaded.facing_weight) == (None, 50, 50)
    assert (loaded.allow_mirror, loaded.min_score, loaded.top_n, loaded.save_to_dir) == (True, 0, 200, None)
    assert not (tmp_path / "settings.json").exists()  # loading writes nothing


def test_round_trip(tmp_path):
    chosen = s.Settings(
        theme="light", engine="rtmw3d-x", device="cpu", idle_minutes=12, last_library="Poses",
        pose_weight=70, facing_weight=30, allow_mirror=False, min_score=40, top_n=50, save_to_dir=r"D:\ComfyUI\input",
    )
    path = s.save(chosen, tmp_path)
    assert path == tmp_path / "settings.json"
    again, warnings = s.load(tmp_path)
    assert warnings == []
    assert again == chosen


def test_save_creates_the_folder(tmp_path):
    folder = tmp_path / "new" / "data"
    s.save(s.Settings(), folder)
    assert (folder / "settings.json").is_file()


@pytest.mark.parametrize("text", ["{not json", "", "[1, 2]", "null", "42"])
def test_broken_file_gives_defaults_and_a_warning(tmp_path, text):
    (tmp_path / "settings.json").write_text(text, encoding="utf-8")
    loaded, warnings = s.load(tmp_path)
    assert loaded == s.Settings()
    assert len(warnings) == 1


def test_undecodable_bytes_give_defaults(tmp_path):
    (tmp_path / "settings.json").write_bytes(b"\xff\xfe\x00bad")
    loaded, warnings = s.load(tmp_path)
    assert loaded == s.Settings() and warnings


@pytest.mark.parametrize(
    "field,value",
    [
        ("theme", 3), ("theme", "blue"), ("engine", ""), ("engine", 7), ("device", None),
        ("idle_minutes", "5"), ("idle_minutes", 5.5), ("idle_minutes", True), ("idle_minutes", 0), ("idle_minutes", 99999),
        ("last_library", 4), ("pose_weight", -1), ("pose_weight", 101), ("pose_weight", "50"),
        ("facing_weight", 100.5), ("allow_mirror", "yes"), ("allow_mirror", 1),
        ("min_score", 101), ("min_score", -5), ("top_n", 0), ("top_n", [200]), ("save_to_dir", 5), ("save_to_dir", ""),
    ],
)
def test_bad_field_falls_back_to_its_default_only(tmp_path, field, value):
    good = {"pose_weight": 80, "theme": "light"}
    data = {**good, field: value}
    (tmp_path / "settings.json").write_text(json.dumps(data), encoding="utf-8")
    loaded, warnings = s.load(tmp_path)
    assert getattr(loaded, field) == getattr(s.Settings(), field)
    assert any(f"'{field}'" in w for w in warnings)
    for name, expected in good.items():
        if name != field:
            assert getattr(loaded, name) == expected  # the good fields survive


def test_whole_float_is_accepted_for_a_number(tmp_path):
    (tmp_path / "settings.json").write_text('{"top_n": 300.0}', encoding="utf-8")
    loaded, warnings = s.load(tmp_path)
    assert loaded.top_n == 300 and isinstance(loaded.top_n, int) and warnings == []


def test_unknown_fields_are_kept_on_save(tmp_path):
    (tmp_path / "settings.json").write_text(
        json.dumps({"theme": "light", "future_flag": {"a": [1, 2]}, "another": "x"}), encoding="utf-8"
    )
    loaded, warnings = s.load(tmp_path)
    assert warnings == [] and loaded.extra == {"future_flag": {"a": [1, 2]}, "another": "x"}
    loaded.top_n = 99
    s.save(loaded, tmp_path)
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert data["future_flag"] == {"a": [1, 2]} and data["another"] == "x"
    assert data["top_n"] == 99 and data["theme"] == "light"


def test_failed_replace_keeps_the_old_file_and_leaves_no_temp(tmp_path, monkeypatch):
    s.save(s.Settings(top_n=111), tmp_path)
    before = (tmp_path / "settings.json").read_bytes()

    def boom(src, dst):
        raise OSError("disk went away")

    monkeypatch.setattr(s.os, "replace", boom)
    with pytest.raises(OSError):
        s.save(s.Settings(top_n=222), tmp_path)
    assert (tmp_path / "settings.json").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["settings.json"]


def test_failed_write_leaves_no_partial_file(tmp_path, monkeypatch):
    def boom(fd):
        raise OSError("disk full")

    monkeypatch.setattr(s.os, "fsync", boom)
    with pytest.raises(OSError):
        s.save(s.Settings(), tmp_path)
    assert os.listdir(tmp_path) == []  # no settings.json, no temp file


def test_saved_file_is_valid_json_text(tmp_path):
    s.save(s.Settings(), tmp_path)
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert set(data) == {
        "theme", "engine", "device", "idle_minutes", "last_library", "pose_weight", "facing_weight",
        "allow_mirror", "min_score", "top_n", "save_to_dir",
    }


def test_the_default_device_picks_the_preferred_card_else_the_first():
    from posematch.gpu import Card
    from posematch.ui.dialogs import pick_card
    from posematch.ui.names import device_label

    a = Card(0, "NVIDIA GeForce RTX 3090", "GPU-a", 1, 2)
    b = Card(1, "NVIDIA GeForce RTX 4060 Ti", "GPU-b", 1, 2)
    assert pick_card([a, b], s.Settings().device) is b
    assert pick_card([a], s.Settings().device) is a
    assert pick_card([a, b], "RTX 3090") is a  # a card the user chose is kept
    assert device_label("auto") == "Automatic card" and device_label("RTX 3090") == "RTX 3090"
