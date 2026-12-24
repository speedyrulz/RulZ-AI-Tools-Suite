"""The library, image loader and command line fixes of the audit of 23 December 2026."""

import errno
import math
import os
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from PIL import EpsImagePlugin, Image

from posematch.__main__ import main
from posematch.contract import ScoreWeights
from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from posematch.engine.runner import InProcessRunner
from posematch.engine.worker_client import EngineWorker
from posematch.imageio import ImageReadError, load_image
from posematch.library import add_sources, clear_analyses, connect, index_library, prune
from posematch.library import index as index_module
from posematch.library import scan as scan_module
from posematch.library import thumbs as thumbs_module
from posematch.library.datadir import DB_NAME, HANDOVER_NAME
from posematch.library.rank import rank_library
from posematch.library.store import LibraryError, connect_readonly
from posematch.library.thumbs import thumbs_dir
from posematch.scoring import score_pair

FOREIGN = ("holiday.png", "notes.txt", "a" * 63 + ".jpg", "A" * 64 + ".jpg", "tmp-x.txt")


def _index(data, engine=None, **kw):
    return index_library(data, "L", engine or FakeEngine(), "cpu", **kw)


def _lib(tmp_path, names=("a.png", "b.png")):
    refs, data = tmp_path / "refs", tmp_path / "data"
    for i, name in enumerate(names):
        make_fake_image(refs / name, 30.0 * i)
    add_sources(data, "L", [refs])
    return data, refs


def _statuses(data):
    conn = connect(data)
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT a.status, a.error FROM analyses a JOIN files f ON f.id = a.file_id ORDER BY f.key")]
    finally:
        conn.close()


def _make_dir_link(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if not (os.path.islink(link) or os.path.isjunction(link)):
        pytest.skip("cannot make a folder link here")


# -- library0: only the app's own thumbnail names are deleted ---------------------------------


def test_prune_in_a_folder_without_a_database_does_nothing(tmp_path):
    mine = tmp_path / "Photos" / "thumbs" / ("0" * 64 + ".jpg")
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"mine")
    result = prune(tmp_path / "Photos")
    assert (result.files, result.thumbnails, result.thumbnails_failed) == (0, 0, 0)
    assert mine.is_file() and os.listdir(tmp_path / "Photos") == ["thumbs"]


@pytest.mark.parametrize("clean", [prune, clear_analyses])
def test_only_names_the_app_makes_are_deleted_from_thumbs(tmp_path, clean):
    data, _refs = _lib(tmp_path)
    folder = thumbs_dir(data)
    folder.mkdir()
    for name in FOREIGN:
        (folder / name).write_bytes(b"precious")
    for name in ("b" * 64 + ".jpg", "tmp-a_1Z.tmp"):
        (folder / name).write_bytes(b"left over")
    result = clean(data)
    assert sorted(os.listdir(folder)) == sorted(FOREIGN)
    assert result.thumbnails == 2 and result.thumbnails_failed == 0


@pytest.mark.parametrize("clean", [prune, clear_analyses])
def test_a_linked_thumbs_folder_is_not_emptied(tmp_path, clean):
    data, _refs = _lib(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ("c" * 64 + ".jpg")).write_bytes(b"precious")
    _make_dir_link(thumbs_dir(data), outside)
    result = clean(data)
    assert len(os.listdir(outside)) == 1
    assert result.thumbnails == 0 and result.thumbnails_failed == 0


# -- library1 / engine0: a temporary read problem is tried again ------------------------------


@pytest.mark.parametrize("cause, temporary", [
    (PermissionError(errno.EACCES, "in use"), True),
    (OSError(errno.EIO, "network"), True),
    (MemoryError(), True),
    (OSError("image file is truncated"), False),
    (ValueError("bad header"), False),
])
def test_which_read_errors_are_temporary(tmp_path, monkeypatch, cause, temporary):
    def fail(*args, **kwargs):
        raise cause

    monkeypatch.setattr(Image, "open", fail)
    with pytest.raises(ImageReadError) as caught:
        load_image(tmp_path / "a.png")
    assert caught.value.temporary is temporary


def test_a_missing_heif_package_is_temporary_and_a_damaged_image_is_not(tmp_path, monkeypatch):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageReadError) as caught:
        load_image(bad)
    assert caught.value.temporary is False
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    with pytest.raises(ImageReadError, match="pillow-heif") as caught:
        load_image(tmp_path / "x.heic")
    assert caught.value.temporary is True


def test_a_locked_image_is_analysed_on_the_next_run(tmp_path, monkeypatch):
    names = [f"{i}.png" for i in range(index_module.MAX_CONSECUTIVE_ENGINE_ERRORS + 2)]
    data, refs = _lib(tmp_path, names)
    (refs / "z_bad.png").write_bytes(b"not an image")
    real = Image.open

    def locked(path, *args, **kwargs):
        if Path(path).name != "z_bad.png":
            raise PermissionError(errno.EACCES, "in use by another program")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Image, "open", locked)
        first = _index(data)  # more of them than the engine errors in a row that stop a run
    assert first.analysed["engine_error"] == len(names) and first.analysed["unreadable"] == 1
    assert all(s == "engine_error" and "in use" in e for s, e in _statuses(data)[:-1])
    groups = rank_library(data, "L", "fake-v1", True, fake_person(0.0)).groups
    assert len(groups["engine_error"]) == len(names) and "in use" in groups["engine_error"][0].error
    second = _index(data)
    assert second.analysed["ok"] == len(names)
    assert second.already_valid == 1  # the damaged file stays as it is


@pytest.mark.parametrize("in_process", [True, False])
def test_both_runners_report_a_temporary_read_error(tmp_path, in_process):
    # Opening a folder fails with an errno on every system, also inside the worker process.
    folder, bad = tmp_path / "folder.png", tmp_path / "bad.png"
    folder.mkdir()
    bad.write_bytes(b"not an image")
    runner = InProcessRunner(FakeEngine(), "cpu") if in_process else EngineWorker("fake", "cpu")
    with runner:
        with pytest.raises(ImageReadError) as caught:
            runner.analyse_file(folder)
        assert caught.value.temporary is True
        with pytest.raises(ImageReadError) as caught:
            runner.analyse_file(bad)
        assert caught.value.temporary is False


# -- library2: a thumbnail that cannot be written ---------------------------------------------


def test_a_thumbnail_that_cannot_be_replaced_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    data, _refs = _lib(tmp_path)

    def refuse(src, dst):
        raise PermissionError(errno.EACCES, "Access is denied")

    monkeypatch.setattr(index_module.time, "sleep", lambda s: None)
    monkeypatch.setattr(thumbs_module.os, "replace", refuse)
    summary = _index(data)
    assert summary.analysed["ok"] == 2 and summary.thumbnails_failed == 2
    assert [s for s, _e in _statuses(data)] == ["ok", "ok"]
    assert os.listdir(thumbs_dir(data)) == []  # no temporary file is left
    assert main(["--data-dir", str(data), "prune"]) == 0


def test_a_thumbnail_of_a_failed_analysis_that_cannot_be_written(tmp_path, monkeypatch):
    data, _refs = _lib(tmp_path)

    class Fails(FakeEngine):
        def analyse(self, image_rgb, boxes=None):
            raise RuntimeError("no luck")

    def refuse(*args):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(index_module, "write_thumbnail_bytes", refuse)
    summary = _index(data, Fails())
    assert summary.analysed["engine_error"] == 2 and summary.thumbnails_failed == 2


def test_a_thumbnail_held_for_a_moment_is_written_on_the_next_try(tmp_path, monkeypatch):
    data, _refs = _lib(tmp_path, ["a.png"])
    real, calls = os.replace, []

    def busy_once(src, dst):
        calls.append(dst)
        if len(calls) == 1:
            raise PermissionError(errno.EACCES, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(index_module.time, "sleep", lambda s: None)
    monkeypatch.setattr(thumbs_module.os, "replace", busy_once)
    assert _index(data).thumbnails_failed == 0
    assert len(calls) == 2 and len(os.listdir(thumbs_dir(data))) == 1


# -- library3: a source that cannot be listed completely --------------------------------------


def _deny(monkeypatch, denied):
    """os.scandir with folders named `denied` refused, and the entries in name order."""
    real = os.scandir

    @contextmanager
    def scandir(path="."):
        if os.path.basename(str(path)) == denied:
            raise PermissionError(errno.EACCES, "Access is denied", str(path))
        with real(path) as entries:
            yield iter(sorted(entries, key=lambda e: e.name))

    monkeypatch.setattr(scan_module.os, "scandir", scandir)


def test_images_found_in_an_incomplete_source_are_added_and_none_is_removed(tmp_path, monkeypatch, capsys):
    data, refs = _lib(tmp_path)
    (refs / "System Volume Information").mkdir()
    with monkeypatch.context() as m:
        _deny(m, "System Volume Information")
        first = _index(data)
        assert first.members == 2 and first.analysed["ok"] == 2 and first.not_listed == 0
        assert [p for p, _why in first.incomplete_sources] == [str(refs)]
        (refs / "a.png").unlink()
        make_fake_image(refs / "c.png", 80.0)
        second = _index(data)
        assert second.members == 3 and second.analysed["ok"] == 1  # c added, a kept
        assert main(["--data-dir", str(data), "index", "L", "--engine", "fake", "--in-process"]) == 0
    assert "found were added, and files no longer seen were kept" in capsys.readouterr().out
    assert _index(data).members == 2  # listed completely again: a is gone


def test_a_denied_junction_does_not_hide_the_folder_it_leads_to(tmp_path, monkeypatch):
    make_fake_image(tmp_path / "me" / "Documents" / "a.png", 0.0)
    junction = tmp_path / "me" / "My Documents"  # after Documents, so it is taken from the stack first
    junction.mkdir()
    _deny(monkeypatch, "My Documents")
    monkeypatch.setattr(scan_module, "_is_reparse_dir", lambda e: e.name == "My Documents")
    real = os.path.realpath
    monkeypatch.setattr(scan_module.os.path, "realpath", lambda p, **kw: real(
        str(p).replace("My Documents", "Documents"), **kw))
    problems = []
    found = scan_module._walk(str(tmp_path / "me"), True, problems)
    assert [os.path.basename(p) for p in found] == ["a.png"] and len(problems) == 1


# -- library4: the app's own pictures are not listed ------------------------------------------


def test_the_apps_own_pictures_are_not_listed(tmp_path):
    refs = tmp_path / "refs"
    make_fake_image(refs / "a.png", 0.0)
    make_fake_image(refs / "thumbs" / "mine.png", 40.0)  # the user's own folder of that name
    data = refs / "app"
    make_fake_image(data / HANDOVER_NAME / "flipped.png", 20.0)
    make_fake_image(data / "inputs" / "pasted-1-2.png", 30.0)
    make_fake_image(data / "inside.png", 60.0)
    add_sources(data, "L", [refs])
    assert _index(data).analysed["ok"] == 3
    again = _index(data)
    assert again.members == 3 and again.to_do == 0


def test_the_picture_folder_can_be_the_data_folder(tmp_path):
    make_fake_image(tmp_path / "a.png", 0.0)
    add_sources(tmp_path, "L", [tmp_path])
    assert _index(tmp_path).members == 1 and _index(tmp_path).members == 1


# -- library5: only formats the app means to read ---------------------------------------------


def test_postscript_under_a_jpg_name_never_reaches_ghostscript(tmp_path, monkeypatch):
    started = []

    def ghostscript(*args, **kwargs):
        started.append(args)
        return Image.new("RGB", (4, 4)).im

    monkeypatch.setattr(EpsImagePlugin, "Ghostscript", ghostscript)
    evil = tmp_path / "evil.jpg"
    Image.new("RGB", (16, 16), "red").save(evil, format="EPS")
    with pytest.raises(ImageReadError) as caught:
        load_image(evil)
    assert started == [] and caught.value.temporary is False


@pytest.mark.parametrize("fmt, name", [
    ("PNG", "a.jpg"), ("WEBP", "a.jpg"), ("GIF", "a.jpg"), ("TIFF", "a.jpg"), ("BMP", "a.jpg"),
    ("MPO", "a.jpg"), ("AVIF", "a.jpg"), ("HEIF", "a.jpg"), ("HEIF", "a.heic"), ("JPEG", "a.heic"),
])
def test_known_formats_load_whatever_their_name(tmp_path, fmt, name):
    if fmt == "HEIF":
        pytest.importorskip("pillow_heif").register_heif_opener()
    Image.init()
    if fmt not in Image.SAVE and fmt != "MPO":
        pytest.skip(f"this Pillow cannot write {fmt}")
    path = tmp_path / name
    img = Image.new("RGB", (32, 24), (200, 30, 30))
    extra = {"save_all": True, "append_images": [img.copy()]} if fmt == "MPO" else {}
    img.save(path, format=fmt, **extra)
    rgb = load_image(path)
    assert rgb.shape == (24, 32, 3) and rgb[12, 16, 0] > 150 > rgb[12, 16, 1]


# -- library6: a damaged database -------------------------------------------------------------


def test_a_damaged_database_names_the_file_and_the_way_out(tmp_path, capsys):
    db = tmp_path / DB_NAME
    db.write_bytes(b"this is not a database at all " * 200)
    before = db.read_bytes()
    for opener in (connect, connect_readonly):
        with pytest.raises(LibraryError) as caught:
            opener(tmp_path)
        text = str(caught.value)
        assert str(db) in text and "rename" in text and DB_NAME + "-wal" in text
    assert main(["--data-dir", str(tmp_path), "library", "list"]) == 1
    assert str(db) in capsys.readouterr().err
    assert db.read_bytes() == before


def test_a_database_that_cannot_be_opened_is_not_called_damaged(tmp_path):
    (tmp_path / DB_NAME).mkdir()
    with pytest.raises(sqlite3.OperationalError):
        connect(tmp_path)


# -- library8 and library9: the command line --------------------------------------------------


def test_weights_whose_sum_overflows_are_refused(tmp_path, capsys):
    person = fake_person(0.0)
    with pytest.raises(ValueError, match="finite"):
        score_pair(person, person, weights=ScoreWeights(1e308, 1e308))
    assert math.isfinite(score_pair(person, person, weights=ScoreWeights(1e307, 1e307)).total)
    code = main(["--data-dir", str(tmp_path), "rank", "x.png", "--library", "L", "--engine", "fake",
                 "--pose-weight", "1e308", "--facing-weight", "1e308"])
    assert code == 2 and "finite" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", "  "])
def test_an_empty_data_dir_is_refused(tmp_path, monkeypatch, capsys, value):
    monkeypatch.chdir(tmp_path)
    assert main(["--data-dir", value, "library", "list"]) == 2
    assert "--data-dir is empty" in capsys.readouterr().err
    assert os.listdir(tmp_path) == []
