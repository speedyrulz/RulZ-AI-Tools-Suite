"""Audit 2026-12 regressions: load_reference_set lists the thumbnails once, prune and
remove_library survive a thumbnail another program holds open, and one model setup run reads
each model file at most once."""

from __future__ import annotations

import os

import pytest

from posematch import modelfiles as mf
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import (
    add_sources,
    connect,
    index_library,
    load_reference_set,
    prune,
    remove_library,
)
from posematch.library import rank as rank_mod
from posematch.library.thumbs import thumb_path, thumbs_dir

from test_modelfiles import (  # noqa: F401  (fixtures and fake-manifest helpers)
    DET_BYTES,
    MEMBER,
    NLF_BYTES,
    POSE_BYTES,
    _populate,
    fake,
    server,
)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

ENGINE_ID = FakeEngine().engine_id


def _library(tmp_path, n=5):
    data, folder = tmp_path / "data", tmp_path / "refs"
    for i in range(n):
        make_fake_image(folder / f"r{i}.png", 10 * i)
    add_sources(data, "L", [folder])
    index_library(data, "L", FakeEngine(), "cpu")
    return data


# ---------------------------------------------------------------- P1: thumbnails listed once


def test_reference_set_thumbnails_equal_per_row_thumb_path(tmp_path):
    data = _library(tmp_path)
    folder = thumbs_dir(data)
    thumbs = sorted(folder.iterdir())
    assert len(thumbs) == 5
    for p in thumbs[:2]:  # some thumbnails missing
        p.unlink()
    conn = connect(data)
    try:
        rows = {r["key"]: (r["size"], r["mtime_ns"]) for r in conn.execute(
            "SELECT f.key AS key, a.size AS size, a.mtime_ns AS mtime_ns FROM analyses a "
            "JOIN files f ON f.id = a.file_id")}
    finally:
        conn.close()
    refset = load_reference_set(data, "L", ENGINE_ID, True)
    assert len(refset.rows) == 5
    expected = {}
    for key, (size, mtime_ns) in rows.items():
        p = thumb_path(data, key, size, mtime_ns)
        expected[key] = None if p is None else str(p)
    assert sum(v is None for v in expected.values()) == 2
    assert {r.key: r.thumbnail for r in refset.rows} == expected


def test_reference_set_does_not_stat_per_row(tmp_path, monkeypatch):
    data = _library(tmp_path)
    assert not hasattr(rank_mod, "thumb_path")  # the per-row lookup is gone
    calls = []
    real = os.scandir
    monkeypatch.setattr(rank_mod.os, "scandir", lambda p: (calls.append(str(p)), real(p))[1])
    load_reference_set(data, "L", ENGINE_ID, True)
    assert [c for c in calls if c == str(thumbs_dir(data))] == [str(thumbs_dir(data))]


def test_reference_set_without_thumbnail_folder(tmp_path):
    data = _library(tmp_path)
    folder = thumbs_dir(data)
    for p in folder.iterdir():
        p.unlink()
    folder.rmdir()
    refset = load_reference_set(data, "L", ENGINE_ID, True)
    assert len(refset.rows) == 5 and all(r.thumbnail is None for r in refset.rows)


# ---------------------------------------------------------------- B1: locked thumbnails


def _patch_unlink(monkeypatch, victim_name):
    real = os.unlink

    def unlink(path, *a, **k):
        if os.path.basename(str(path)) == victim_name:
            raise PermissionError(13, "in use", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(os, "unlink", unlink)


def test_remove_library_survives_a_locked_thumbnail(tmp_path, monkeypatch):
    data = _library(tmp_path)
    thumbs = sorted(thumbs_dir(data).iterdir())
    victim = thumbs[1].name
    _patch_unlink(monkeypatch, victim)
    res = remove_library(data, "L")
    assert res.pruned.thumbnails_failed == 1
    assert res.pruned.thumbnails == 4
    assert [p.name for p in thumbs_dir(data).iterdir()] == [victim]
    conn = connect(data)
    try:
        assert conn.execute("SELECT COUNT(*) FROM libraries").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0
    finally:
        conn.close()


def test_prune_survives_a_locked_thumbnail_and_listing_error(tmp_path, monkeypatch):
    data = _library(tmp_path)
    conn = connect(data)
    try:
        conn.execute("DELETE FROM source_files")  # every file is now unreferenced
        conn.commit()
    finally:
        conn.close()
    thumbs = sorted(thumbs_dir(data).iterdir())
    _patch_unlink(monkeypatch, thumbs[0].name)
    res = prune(data)
    assert res.thumbnails_failed == 1 and res.thumbnails == 4
    assert [p.name for p in thumbs_dir(data).iterdir()] == [thumbs[0].name]
    monkeypatch.undo()

    def boom(path):
        raise PermissionError(13, "denied", str(path))

    monkeypatch.setattr(os, "scandir", boom)
    res = prune(data)  # a folder that cannot be listed does not raise
    assert res.thumbnails == 0 and res.thumbnails_failed == 1
    monkeypatch.undo()

    for p in thumbs_dir(data).iterdir():
        p.unlink()
    thumbs_dir(data).rmdir()
    res = prune(data)  # no thumbnails folder at all is not a failure
    assert res.thumbnails == 0 and res.thumbnails_failed == 0


# ---------------------------------------------------------------- P2: one read per file per run


@pytest.fixture()
def hashes(monkeypatch):
    calls = []
    real = mf._sha256_of

    def counting(path):
        calls.append(path.name)
        return real(path)

    monkeypatch.setattr(mf, "_sha256_of", counting)
    return calls


def test_already_ok_files_are_hashed_once_per_run(fake, tmp_path, hashes):
    m = tmp_path / "m"
    _populate(m)
    assert mf.run(m, "all", False, None, True) == 0
    assert sorted(hashes) == sorted(["nlf.bin", "pose.onnx", "end2end.onnx"])


def test_from_copy_hashes_each_destination_once(fake, tmp_path, hashes):
    src = tmp_path / "src"
    _populate(src)
    m = tmp_path / "m"
    assert mf.run(m, "all", False, src, True) == 0
    names = list(hashes)
    # Each source file once by the check before copying; the copies are verified while streamed
    # and never read again for the summary or the final line.
    assert sorted(names) == sorted(["nlf.bin", "pose.onnx", "end2end.onnx"])
    assert (m / "nlf/nlf.bin").read_bytes() == NLF_BYTES


def test_file_changed_after_the_first_check_is_hashed_again(fake, tmp_path, hashes, monkeypatch):
    m = tmp_path / "m"
    _populate(m)
    target = m / "rtmw3d-x/pose.onnx"
    real_summary = mf._summary

    def summary_after_change(items, models):
        target.write_bytes(b"x" * len(POSE_BYTES))  # same size, new bytes and mtime
        os.utime(target, ns=(1, 1))
        real_summary(items, models)

    monkeypatch.setattr(mf, "_summary", summary_after_change)
    # Force the path that reaches _summary: one file missing, so a download run happens.
    (m / "nlf/nlf.bin").unlink()
    assert mf.run(m, "all", False, None, True) == 1
    # The check, then again after the change (a "wrong" result is not cached, so the final line
    # reads it once more as well).
    assert hashes.count("pose.onnx") >= 2
    assert hashes.count("end2end.onnx") == 1


def test_cache_does_not_outlive_a_run(fake, tmp_path, hashes):
    m = tmp_path / "m"
    _populate(m)
    assert mf.run(m, "all", True, None, True) == 0
    assert mf._verified is None
    assert mf.run(m, "all", True, None, True) == 0
    assert hashes.count("nlf.bin") == 2
