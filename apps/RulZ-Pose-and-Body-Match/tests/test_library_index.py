"""The library index: what is analysed, what is kept, and what is never touched."""

import hashlib
import os

import numpy as np
import pytest
from PIL import Image

from posematch.contract import validate_person
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import (
    add_sources,
    connect,
    index_library,
    list_libraries,
    load_people,
    prune,
    remove_library,
    thumbnail_for_file,
)
from posematch.library.thumbs import thumb_name


class CountingEngine(FakeEngine):
    def __init__(self, engine_id="fake-v1"):
        super().__init__()
        self.engine_id = engine_id
        self.seen = []

    def analyse(self, image_rgb, boxes=None):
        self.seen.append(int(image_rgb[0, 0, 0]))
        return super().analyse(image_rgb, boxes)


def _folder(tmp_path, n=4, name="refs"):
    folder = tmp_path / name
    for i in range(n):
        make_fake_image(folder / f"img{i}.png", -60 + 30 * i)
    return folder


def _lib(tmp_path, folder, name="L", **kw):
    data = tmp_path / "data"
    add_sources(data, name, [folder], **kw)
    return data


def _analyses(data, engine_id="fake-v1"):
    conn = connect(data)
    try:
        return conn.execute(
            "SELECT f.path AS path, a.status AS status FROM analyses a JOIN files f ON "
            "f.id = a.file_id WHERE a.engine_id = ? ORDER BY f.key", (engine_id,)
        ).fetchall()
    finally:
        conn.close()


def _snapshot(folder):
    out = {}
    for root, _dirs, files in os.walk(folder):
        for f in files:
            p = os.path.join(root, f)
            out[p] = (hashlib.sha256(open(p, "rb").read()).hexdigest(), os.stat(p).st_mtime_ns)
    return out


def test_only_new_or_changed_files_are_analysed(tmp_path):
    folder = _folder(tmp_path)
    data = _lib(tmp_path, folder)
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert len(eng.seen) == 4 and s.members == 4 and s.analysed["ok"] == 4
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert eng.seen == [] and s.already_valid == 4 and s.analysed_now == 0
    assert s.model_load_s is None  # never loaded: nothing needed it
    target = folder / "img1.png"
    old = os.stat(target)
    make_fake_image(target, 150)
    os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns + 5_000_000_000))
    make_fake_image(folder / "new.png", 20)
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert len(eng.seen) == 2 and s.members == 5 and s.already_valid == 3
    assert sorted(eng.seen) == sorted([int(round((150 + 180) / 2)), int(round((20 + 180) / 2))])


def test_stop_and_resume(tmp_path):
    data = _lib(tmp_path, _folder(tmp_path, 5))
    eng = CountingEngine()
    progress = []
    s = index_library(
        data, "L", eng, "cpu",
        should_stop=lambda: len(progress) >= 2,
        on_progress=lambda d, t, p, st: progress.append((d, t, str(st))),
    )
    assert s.stopped and len(eng.seen) == 2 and len(_analyses(data)) == 2
    assert progress == [(1, 5, "ok"), (2, 5, "ok")]
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert not s.stopped and len(eng.seen) == 3 and s.already_valid == 2
    assert len(_analyses(data)) == 5


def test_a_crash_keeps_finished_images(tmp_path):
    data = _lib(tmp_path, _folder(tmp_path, 4))

    class Dies(CountingEngine):
        def analyse(self, image_rgb, boxes=None):
            if len(self.seen) == 2:
                raise KeyboardInterrupt
            return super().analyse(image_rgb, boxes)

    with pytest.raises(KeyboardInterrupt):
        index_library(data, "L", Dies(), "cpu")
    assert len(_analyses(data)) == 2
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert s.already_valid == 2 and len(eng.seen) == 2


def test_a_missing_source_keeps_its_members_and_analyses(tmp_path):
    folder = _folder(tmp_path)
    data = _lib(tmp_path, folder)
    index_library(data, "L", CountingEngine(), "cpu")
    away = tmp_path / "away"
    folder.rename(away)
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert s.missing_sources == [str(folder)] and eng.seen == []
    assert s.members == 4 and s.already_valid == 4
    info = list_libraries(data)[0]
    assert info.members == 4 and info.valid_by_engine == {"fake-v1": 4}
    assert len(_analyses(data)) == 4
    away.rename(folder)
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert eng.seen == [] and s.missing_sources == [] and s.already_valid == 4


def test_a_missing_source_does_not_record_unreadable_for_unanalysed_files(tmp_path):
    folder = _folder(tmp_path, 2)
    data = _lib(tmp_path, folder)
    index_library(data, "L", CountingEngine(), "cpu", should_stop=lambda: True)  # scan only
    folder.rename(tmp_path / "away")
    s = index_library(data, "L", CountingEngine(), "cpu")
    assert s.not_listed == 2 and s.analysed_now == 0 and _analyses(data) == []


def test_a_folder_that_cannot_be_listed_completely_keeps_its_members(tmp_path, monkeypatch):
    folder = _folder(tmp_path)
    sub = folder / "sub"
    make_fake_image(sub / "deep.png", 10)
    data = _lib(tmp_path, folder)
    index_library(data, "L", CountingEngine(), "cpu")
    real = os.scandir

    def flaky(path="."):
        if os.path.basename(str(path)) == "sub":
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(os, "scandir", flaky)
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert len(s.incomplete_sources) == 1 and "denied" in s.incomplete_sources[0][1]
    assert s.members == 5 and s.already_valid == 5 and eng.seen == []
    assert len(_analyses(data)) == 5


def test_a_file_removed_from_a_complete_folder_leaves_until_prune(tmp_path):
    folder = _folder(tmp_path)
    data = _lib(tmp_path, folder)
    index_library(data, "L", CountingEngine(), "cpu")
    conn = connect(data)
    gone_id = conn.execute("SELECT id FROM files WHERE path LIKE '%img2.png'").fetchone()[0]
    thumb = thumbnail_for_file(data, conn, gone_id)
    conn.close()
    assert thumb is not None and thumb.exists()
    (folder / "img2.png").unlink()
    s = index_library(data, "L", CountingEngine(), "cpu")
    assert s.members == 3
    assert len(_analyses(data)) == 4 and thumb.exists()
    result = prune(data)
    assert (result.files, result.analyses, result.people, result.thumbnails) == (1, 1, 1, 1)
    assert len(_analyses(data)) == 3 and not thumb.exists()


def test_engines_are_not_mixed(tmp_path):
    data = _lib(tmp_path, _folder(tmp_path))
    a, b = CountingEngine("fake-a"), CountingEngine("fake-b")
    index_library(data, "L", a, "cpu")
    index_library(data, "L", b, "cpu")
    assert len(a.seen) == 4 and len(b.seen) == 4
    a2 = CountingEngine("fake-a")
    index_library(data, "L", a2, "cpu")
    assert a2.seen == []
    info = list_libraries(data)[0]
    assert info.valid_by_engine == {"fake-a": 4, "fake-b": 4}
    conn = connect(data)
    fid = conn.execute("SELECT id FROM files LIMIT 1").fetchone()[0]
    assert len(load_people(conn, fid, "fake-a")) == 1 and load_people(conn, fid, "nope") == []
    conn.close()


def test_reference_folders_are_not_changed(tmp_path):
    folder = _folder(tmp_path)
    make_fake_image(folder / "sub" / "x.png", 5)
    (folder / "bad.jpg").write_text("not an image")
    before = _snapshot(folder)
    data = _lib(tmp_path, folder)
    index_library(data, "L", CountingEngine(), "cpu")
    prune(data)
    remove_library(data, "L")
    assert _snapshot(folder) == before
    assert (folder / "bad.jpg").exists()


def test_a_person_round_trips_with_nan_and_zero_conf(tmp_path):
    folder = tmp_path / "refs"
    make_fake_image(folder / "a.png", 150, hide_legs=True, second_person=True)
    data = _lib(tmp_path, folder)
    made = []

    class Recording(CountingEngine):
        def analyse(self, image_rgb, boxes=None):
            people = super().analyse(image_rgb, boxes)
            made.extend(people)
            return people

    index_library(data, "L", Recording(), "cpu")
    conn = connect(data)
    fid = conn.execute("SELECT id FROM files").fetchone()[0]
    back = load_people(conn, fid, "fake-v1")
    conn.close()
    assert len(back) == len(made) == 2
    assert back[0].bbox == made[0].bbox  # most prominent first, as the engine returned it here
    for got, want in zip(back, made):
        validate_person(got)
        assert got.joints3d.dtype == np.float32 and got.conf.dtype == np.float32
        np.testing.assert_array_equal(got.joints3d, want.joints3d)  # NaN equal to NaN
        np.testing.assert_array_equal(got.conf, want.conf)
        np.testing.assert_array_equal(got.joints2d, want.joints2d)
        assert got.bbox == want.bbox and got.det_score == pytest.approx(want.det_score)
    assert (back[0].conf == 0).any() and np.isnan(back[0].joints3d).any()


def test_same_file_through_two_sources_and_letter_case_counts_once(tmp_path):
    folder = _folder(tmp_path, 3)
    data = tmp_path / "data"
    other_spelling = str(folder).upper() if os.name == "nt" else str(folder)
    add_sources(data, "L", [folder, folder / "img0.png", other_spelling])
    assert len(list_libraries(data)[0].sources) == 2  # the second spelling is the same folder
    s = index_library(data, "L", CountingEngine(), "cpu")
    assert s.members == 3 and s.analysed["ok"] == 3
    conn = connect(data)
    assert conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM source_files").fetchone()[0] == 4
    conn.close()


def test_overlapping_sources_list_each_file_once(tmp_path):
    folder = _folder(tmp_path, 2)
    make_fake_image(folder / "sub" / "x.png", 5)
    data = tmp_path / "data"
    add_sources(data, "L", [folder, folder / "sub"])
    s = index_library(data, "L", CountingEngine(), "cpu")
    assert s.members == 3 and s.analysed["ok"] == 3
    assert list_libraries(data)[0].members == 3


def test_no_subfolders(tmp_path):
    folder = _folder(tmp_path, 2)
    make_fake_image(folder / "sub" / "x.png", 5)
    data = _lib(tmp_path, folder, recursive=False)
    assert index_library(data, "L", CountingEngine(), "cpu").members == 2


def test_thumbnails(tmp_path):
    folder = tmp_path / "refs"
    make_fake_image(folder / "big.png", 0, size=(800, 1200))
    make_fake_image(folder / "small.png", 0, size=(96, 144))
    (folder / "bad.jpg").write_text("not an image")
    data = _lib(tmp_path, folder)
    s = index_library(data, "L", CountingEngine(), "cpu")
    assert s.analysed["unreadable"] == 1 and s.analysed["ok"] == 2
    thumbs = sorted((data / "thumbs").iterdir())
    assert len(thumbs) == 2 and all(t.suffix == ".jpg" for t in thumbs)
    sizes = []
    for t in thumbs:
        with Image.open(t) as im:
            assert im.format == "JPEG"
            sizes.append(im.size)
    assert (96, 144) in sizes and max(max(sz) for sz in sizes) == 320
    conn = connect(data)
    bad = conn.execute("SELECT id FROM files WHERE path LIKE '%bad.jpg'").fetchone()[0]
    assert thumbnail_for_file(data, conn, bad) is None
    conn.close()
    # nothing outside the data folder or next to the images
    assert sorted(p.name for p in folder.iterdir()) == ["bad.jpg", "big.png", "small.png"]


def test_thumbnail_name_comes_from_key_size_and_mtime(tmp_path):
    folder = _folder(tmp_path, 1)
    data = _lib(tmp_path, folder)
    index_library(data, "L", CountingEngine(), "cpu")
    conn = connect(data)
    row = conn.execute("SELECT f.key, a.size, a.mtime_ns FROM analyses a JOIN files f "
                       "ON f.id = a.file_id").fetchone()
    conn.close()
    assert (data / "thumbs" / thumb_name(row[0], row[1], row[2])).is_file()
    assert thumb_name("k", 1, 2) == hashlib.sha256(b"k|1|2").hexdigest() + ".jpg"


def test_engine_errors_are_recorded_and_retried(tmp_path):
    data = _lib(tmp_path, _folder(tmp_path, 3))

    class Flaky(CountingEngine):
        def analyse(self, image_rgb, boxes=None):
            if len(self.seen) == 1:
                self.seen.append(-1)
                raise RuntimeError("boom")
            return super().analyse(image_rgb, boxes)

    s = index_library(data, "L", Flaky(), "cpu")
    assert s.analysed["engine_error"] == 1 and s.analysed["ok"] == 2
    eng = CountingEngine()
    s = index_library(data, "L", eng, "cpu")
    assert len(eng.seen) == 1 and s.analysed["ok"] == 1  # only the engine_error is tried again


def test_five_engine_errors_in_a_row_stop_the_run(tmp_path):
    data = _lib(tmp_path, _folder(tmp_path, 8))

    class Broken(CountingEngine):
        def analyse(self, image_rgb, boxes=None):
            raise RuntimeError("always")

    with pytest.raises(RuntimeError, match="always"):
        index_library(data, "L", Broken(), "cpu")
    assert [r["status"] for r in _analyses(data)] == ["engine_error"] * 5


def test_unknown_library(tmp_path):
    from posematch.library import LibraryNotFound

    with pytest.raises(LibraryNotFound):
        index_library(tmp_path / "data", "nope", CountingEngine(), "cpu")
    with pytest.raises(LibraryNotFound):
        remove_library(tmp_path / "data", "nope")


def test_remove_library_keeps_files_used_by_another_library(tmp_path):
    folder = _folder(tmp_path, 2)
    data = tmp_path / "data"
    add_sources(data, "A", [folder])
    add_sources(data, "B", [folder])
    index_library(data, "A", CountingEngine(), "cpu")
    index_library(data, "B", CountingEngine(), "cpu")
    r = remove_library(data, "a")  # names are not case sensitive
    assert r.pruned.files == 0 and len(_analyses(data)) == 2
    r = remove_library(data, "B")
    assert r.pruned.files == 2 and r.pruned.analyses == 2 and r.pruned.thumbnails == 2
    assert _analyses(data) == [] and list((data / "thumbs").iterdir()) == []
