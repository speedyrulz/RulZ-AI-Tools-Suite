import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rulz_optimizer import jsonstore, marks


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    monkeypatch.setenv("RULZ_OPT_CONFIG_DIR", str(folder))
    return folder


def test_set_get_clear(config_dir):
    marks.set_mark("run-1", "good", folder="C:/out/a", job="a", started=123.5)
    assert marks.get_mark("run-1") == "good"
    entry = marks.load_marks()["run-1"]
    assert entry["mark"] == "good" and entry["job"] == "a" and entry["started"] == 123.5 and entry["time"]
    assert (config_dir / "marks.json").is_file()
    marks.set_mark("run-1", "bad")
    assert marks.get_mark("run-1") == "bad"
    marks.set_mark("run-1", None)
    assert marks.get_mark("run-1") is None and marks.load_marks() == {}
    marks.set_mark("never", None)  # clearing what is not there is fine


def test_refuses_bad_input():
    with pytest.raises(ValueError):
        marks.set_mark("", "good")
    with pytest.raises(ValueError):
        marks.set_mark("x", "great")


def test_folder_key_is_resolved_and_case_folded(tmp_path):
    folder = tmp_path / "Run"
    folder.mkdir()
    key = marks.folder_key(folder)
    assert key.startswith("folder:") and key == marks.folder_key(str(folder) + os.sep + ".")
    if sys.platform.startswith("win"):
        assert key == marks.folder_key(str(folder).upper())
    marks.set_mark(key, "ok", folder=str(folder))
    assert marks.get_mark(marks.folder_key(folder)) == "ok"


def test_run_id_of(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"run_id": "elena-1", "step": 3}), encoding="utf-8")
    assert marks.run_id_of(tmp_path) == "elena-1"
    assert marks.run_id_of(tmp_path / "missing") is None
    (tmp_path / "status.json").write_text("{broken", encoding="utf-8")
    assert marks.run_id_of(tmp_path) is None


def test_atomic_write_leaves_no_temp_and_keeps_old_on_failure(config_dir, monkeypatch):
    marks.set_mark("a", "good")
    assert sorted(p.name for p in config_dir.iterdir()) == ["marks.json"]
    before = (config_dir / "marks.json").read_bytes()

    def fail(*a, **k):
        raise PermissionError("held")

    monkeypatch.setattr(marks.os, "replace", fail)
    monkeypatch.setattr(jsonstore.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        marks.set_mark("b", "ok")
    assert (config_dir / "marks.json").read_bytes() == before  # the old file is whole
    assert sorted(p.name for p in config_dir.iterdir()) == ["marks.json"]  # the temp file is gone


def test_replace_retried_on_windows_permission_error(config_dir, monkeypatch):
    real = os.replace
    tries = []

    def flaky(src, dst):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError("held")
        return real(src, dst)

    monkeypatch.setattr(marks.os, "replace", flaky)
    monkeypatch.setattr(jsonstore.time, "sleep", lambda s: None)
    marks.set_mark("a", "good")
    assert marks.get_mark("a") == "good" and len(tries) == 3


def test_damaged_file_read_as_empty_and_moved_aside_before_write(config_dir):
    config_dir.mkdir()
    path = config_dir / "marks.json"
    path.write_text("{not json", encoding="utf-8")
    assert marks.load_marks() == {} and marks.get_mark("x") is None
    assert path.read_text(encoding="utf-8") == "{not json"  # reading never moves it
    marks.set_mark("a", "ok")
    aside = [p for p in config_dir.iterdir() if p.name.startswith("marks.unreadable-")]
    assert len(aside) == 1 and aside[0].read_text(encoding="utf-8") == "{not json"
    assert marks.load_marks().keys() == {"a"}


def test_wrong_shape_is_damaged_too(config_dir):
    config_dir.mkdir()
    (config_dir / "marks.json").write_text("[1, 2]", encoding="utf-8")
    marks.set_mark("a", "good")
    assert any(p.name.startswith("marks.unreadable-") for p in config_dir.iterdir())


def test_locked_file_is_not_overwritten(config_dir, monkeypatch):
    marks.set_mark("a", "good")
    real = Path.read_text

    def locked(self, *a, **k):
        if self.name == "marks.json":
            raise PermissionError("locked")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", locked)
    monkeypatch.setattr(jsonstore.time, "sleep", lambda s: None)
    with pytest.raises(marks.MarksUnreadable):
        marks.set_mark("b", "ok")
    monkeypatch.setattr(Path, "read_text", real)
    assert marks.load_marks().keys() == {"a"}
    assert not any(p.name.startswith("marks.unreadable-") for p in config_dir.iterdir())


def test_entries_with_unknown_marks_are_ignored(config_dir):
    config_dir.mkdir()
    (config_dir / "marks.json").write_text(json.dumps({"a": {"mark": "good"}, "b": {"mark": "meh"}, "c": "good"}),
                                           encoding="utf-8")
    assert set(marks.load_marks()) == {"a"}


def test_config_time(tmp_path):
    assert marks.config_time(tmp_path) is None
    (tmp_path / "config.yaml").write_text("job_name: a\n", encoding="utf-8")
    os.utime(tmp_path / "config.yaml", (1_700_000_000.5, 1_700_000_000.5))
    assert marks.config_time(tmp_path) == pytest.approx(1_700_000_000.5)


def test_run_id_of_true_or_false_is_no_id(tmp_path):
    for value in (True, False):
        (tmp_path / "status.json").write_text(json.dumps({"run_id": value}), encoding="utf-8")
        assert marks.run_id_of(tmp_path) is None
    (tmp_path / "status.json").write_text(json.dumps({"run_id": 7}), encoding="utf-8")
    assert marks.run_id_of(tmp_path) == "7"


def test_folder_run_key_and_split(tmp_path):
    folder = tmp_path / "a@b"  # a path may hold "@" itself
    folder.mkdir()
    key = marks.folder_run_key(folder, 1_700_000_123.75)
    assert key == marks.folder_key(folder) + "@1700000123"
    assert marks.split_run_key(key) == (marks.folder_key(folder), 1_700_000_123)
    assert marks.split_run_key(marks.folder_key(folder)) == (marks.folder_key(folder), None)  # "@b" is no time
    assert marks.split_run_key("run-1@5") == ("run-1@5", None)  # not a folder key
    for none in (None, True, float("nan"), float("inf"), "12"):
        assert marks.folder_run_key(folder, none) == marks.folder_key(folder)


def test_set_mark_replaces_an_older_key_in_one_write(config_dir):
    marks.set_mark("folder:x", "good", started=1.0)
    marks.set_mark("keep", "ok")
    marks.set_mark("folder:x@1", "bad", replaces="folder:x")
    assert set(marks.load_marks()) == {"folder:x@1", "keep"} and marks.get_mark("folder:x@1") == "bad"
    marks.set_mark("folder:y", "good")
    marks.set_mark("folder:y@2", None, replaces="folder:y")  # clearing a mark shown from the older key removes it
    assert set(marks.load_marks()) == {"folder:x@1", "keep"}
    marks.set_mark("keep", "good", replaces="keep")  # the same key is never dropped
    assert marks.get_mark("keep") == "good"
