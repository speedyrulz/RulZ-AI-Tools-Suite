"""The names of a dataset's pictures inside its folder (rulztrainer/app/datasets.py rel_name), asked for every file at
every page of pictures, caption search and caption check: told from the text of the path, the same as before. Calls are
counted, nothing is timed."""
import os
import sys
from pathlib import Path, PurePath

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.app import datasets, dsscan


def as_before(path, folder) -> str:
    return Path(path).relative_to(folder).as_posix()


@pytest.fixture
def slow(monkeypatch):
    real, calls = PurePath.relative_to, []
    monkeypatch.setattr(PurePath, "relative_to", lambda self, *a, **k: calls.append(self) or real(self, *a, **k))
    return calls


def test_a_file_of_the_dataset_is_named_from_its_text(tmp_path, slow):
    folder = str(tmp_path / "set")
    names = ["a.png", "b c/d.txt", "deep/er/e.jpg", "\u00e9t\u00e9/\u732b.webp", "a.png.txt", ".hidden/x", "a..b/c", "50%#1.png"]
    assert [datasets.rel_name(Path(folder, *n.split("/")), folder) for n in names] == names
    assert [datasets.rel_name(os.path.join(folder, *n.split("/")), Path(folder)) for n in names] == names
    assert slow == []


def test_a_saved_look_scan_reads_its_names_the_same_way(tmp_path, monkeypatch, slow):
    folder = tmp_path / "set"
    data = {"scores": {str(folder / "a.png"): 1.5, str(folder / "sub" / "b.png"): None, str(tmp_path / "out.png"): 3.0,
                       str(folder / "excluded_by_look" / "c.png"): 2.0},
            "stamps": {str(folder / "a.png"): [1, 2]}, "baselines": [str(folder / "sub" / "b.png"), str(tmp_path / "x.png")]}
    monkeypatch.setattr(dsscan.lookfilter, "load_scores", lambda f, mode: data)
    assert dsscan._load_scan(folder, "face") == {"scores": {"a.png": 1.5, "sub/b.png": None}, "stamps": {"a.png": [1, 2]},
                                                 "baselines": ["sub/b.png"]}
    assert {p.name for p in slow} == {"out.png", "x.png"}  # (only what is not below the folder is compared part by part)


@pytest.mark.parametrize("path, folder", [
    ("/d/set/a.png", "/d/set"), ("/d/set/a.png", "/d/set/"), ("/d/set//sub//a.png", "/d//set"), ("/d/set/./a.png", "/d/./set"),
    ("/d/set/../set/a.png", "/d/set"), ("/d/set", "/d/set"), ("/d/setting/a.png", "/d/set"), ("/d/other/a.png", "/d/set"),
    ("/a.png", "/"), ("/a.png", ""), ("a.png", ""), ("a.png", "."), ("d/a.png", "d"), ("d/a.png", "d/"), ("", "d"),
    ("/d/set/a/", "/d/set"), ("//srv/share/a.png", "//srv/share"), ("C:/d/a.png", "C:/d"), ("C:/a.png", "C:/"),
    ("C:/a.png", "C:"), ("C:a.png", "C:"), ("c:/D/Set/a.png", "C:/d/set"), ("C:\\d\\a\\b.png", "C:\\d"),
    ("C:\\d\\a\\b.png", "C:/d"), ("\\\\srv\\share\\d\\a.png", "\\\\srv\\share\\d"), ("/d/s et/\n.png", "/d/s et")])
def test_every_spelling_gives_what_relative_to_gave(path, folder):
    try:
        want = as_before(path, folder)
    except ValueError:
        with pytest.raises(ValueError):
            datasets.rel_name(path, folder)
        return
    assert datasets.rel_name(path, folder) == want
    assert datasets.rel_name(Path(path), folder) == want
