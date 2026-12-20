"""Audit 2026-12, data safety and batch speed: the stored clip list, the batch's saves and its
reuse of the distortion-repair tables, the colour-match LUT file and the reference-photo fallback.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from test_core import APP, make_video  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QObject, Signal  # noqa: E402

from simplecut import cliplist, colormatch  # noqa: E402
from simplecut.cliplist import BatchExport, ClipEntry, ClipList, DONE, store_dir, store_path  # noqa: E402
from simplecut.export import ExportSettings  # noqa: E402
from simplecut.probe import VideoInfo  # noqa: E402


@pytest.fixture(autouse=True)
def empty_store():
    shutil.rmtree(store_dir(), ignore_errors=True)
    yield
    shutil.rmtree(store_dir(), ignore_errors=True)


@pytest.fixture
def clip(tmp_path):
    return make_video(str(tmp_path / "c.mp4"), n=30, fps=30, gop=30)


def _stored(clip, n=2):
    lst = ClipList.load(clip)
    lst.entries += [ClipEntry(float(i), i + 0.5) for i in range(n)]
    assert lst.save()
    return store_path(clip)


# ------------------------------------------------------------------ B4: an unreadable stored list
@pytest.mark.parametrize("damage", [
    "{ not json",
    json.dumps({"kind": "something else", "clips": []}),
    json.dumps({"kind": cliplist.LIST_KIND, "clips": "no list"}),
    json.dumps([1, 2, 3]),
])
def test_an_unreadable_stored_list_is_kept_when_the_next_clip_is_saved(clip, damage):
    p = _stored(clip)
    with open(p, "w", encoding="utf-8") as f:
        f.write(damage)
    lst = ClipList.load(clip)
    assert len(lst) == 0
    note = lst.note()
    assert "could not be read" in note and ".old" in note
    lst.entries.append(ClipEntry(5.0, 6.0))
    assert lst.save()
    with open(p + ".old", encoding="utf-8") as f:
        assert f.read() == damage                       # the only copy was set aside, not written over
    assert [e.start for e in ClipList.load(clip)] == [5.0]


def test_a_stored_list_that_cannot_be_opened_is_not_written_over(clip, monkeypatch):
    p = _stored(clip)
    real_open = open

    def locked(path, *a, **k):
        if os.path.abspath(str(path)) == os.path.abspath(p):
            raise PermissionError("locked")
        return real_open(path, *a, **k)
    monkeypatch.setattr(cliplist, "open", locked, raising=False)
    lst = ClipList.load(clip)
    monkeypatch.undo()
    assert len(lst) == 0 and "could not be read" in lst.note()
    lst.entries.append(ClipEntry(7.0, 8.0))
    assert lst.save()
    with open(p + ".old", encoding="utf-8") as f:
        assert [c["start"] for c in json.load(f)["clips"]] == [0.0, 1.0]


def test_a_missing_stored_list_stays_silent(clip):
    lst = ClipList.load(clip)
    assert len(lst) == 0 and lst.note() == ""
    lst.entries.append(ClipEntry(1.0, 2.0))
    assert lst.save() and not os.path.exists(store_path(clip) + ".old")


# ------------------------------------------------------------------ B5: the set-aside rename fails
def test_a_failed_set_aside_is_tried_again_on_the_next_save(clip, monkeypatch):
    p = _stored(clip)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    d["clips"].append({"start": 5.0, "end": 4.0})       # one unusable entry: the file is kept on save
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)
    lst = ClipList.load(clip)
    assert lst.dropped == 1
    real_replace = os.replace

    def locked(src, dst):
        if str(dst).endswith(".old"):
            raise PermissionError("in use")
        return real_replace(src, dst)
    monkeypatch.setattr(cliplist.os, "replace", locked)
    assert not lst.save() and "in use" in lst.save_error
    monkeypatch.undo()
    assert lst.save()
    with open(p + ".old", encoding="utf-8") as f:
        assert len(json.load(f)["clips"]) == 3          # the original, with the entry that was left out


# ------------------------------------------------------------------ the batch
class FakeJob(QObject):
    progress = Signal(float)
    finished = Signal(bool, str)
    made: list = []

    def __init__(self, info, start, end, out_path, s, parent=None):
        super().__init__(parent)
        self.out_path, self.settings = out_path, s
        self.cancelled = self.done = False
        self.warning = ""
        self.cmd_text = "ffmpeg (stand-in)"
        FakeJob.made.append(self)

    def start(self):
        with open(self.out_path, "wb") as f:
            f.write(b"x")

    def end(self, ok=True, log=""):
        self.done = True
        self.finished.emit(ok, log)

    def cancel(self):
        self.cancelled = True
        self.end(False)

    def wait(self, msecs=0):
        return True


@pytest.fixture
def fake_jobs(monkeypatch):
    FakeJob.made = []
    monkeypatch.setattr(cliplist, "make_export_job", FakeJob)
    return FakeJob.made


# ------------------------------------------------------------------ B7: a save failing during a batch
def test_a_batch_remembers_that_the_list_could_not_be_saved(clip, tmp_path, fake_jobs):
    info = VideoInfo(path=clip, width=160, height=96, fps=30.0, duration=1.0)
    lst = ClipList(clip)
    lst.entries += [ClipEntry(0.0, 0.3, crop=(0, 0, 80, 48)), ClipEntry(0.4, 0.7, crop=(0, 0, 80, 48))]
    calls = []

    def full_disk():
        calls.append(1)
        lst.save_error = "No space left on device"
        return False
    lst.save = full_disk
    batch = BatchExport()
    finished = []
    batch.finished.connect(lambda s, f, c: finished.append((s, f, c, batch.save_error)))
    batch.add(info, lst, lst.entries, ExportSettings(mode="nvenc"), False, str(tmp_path))
    fake_jobs[0].end(True)
    fake_jobs[1].end(False, "boom")
    assert len(calls) == 2 and [e.status for e in lst][0] == DONE   # the batch went on
    assert finished == [(1, 1, False, "No space left on device")]
    # a new run starts without the old failure
    lst.save = lambda: True
    lst.entries[1].status = cliplist.PENDING
    batch.add(info, lst, [lst.entries[1]], ExportSettings(mode="nvenc"), False, str(tmp_path))
    assert batch.save_error == ""
    fake_jobs[2].end(True)
    assert finished[-1] == (1, 0, False, "")


# ------------------------------------------------------------------ P3: repair tables shared in a batch
def _repair(angle=4.0, base_rotation=0):
    from simplecut.repair.core.params import Corrections
    from simplecut.repair.pipeline import RepairSettings
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, angle
    c.distortion.enabled, c.distortion.intensity = True, 25
    return RepairSettings(c, base_rotation, False)


@pytest.fixture
def counted_mappers(monkeypatch):
    from simplecut.repair import pipeline
    built = []

    class Counted(pipeline.FrameMapper):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            built.append(self)
    monkeypatch.setattr(pipeline, "FrameMapper", Counted)
    return built


def _frames(w=160, h=96):
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    yuv = rng.integers(0, 256, w * h * 3 // 2, dtype=np.uint8).tobytes()
    return rgb, yuv


def test_a_batch_builds_the_repair_tables_once_for_clips_with_the_same_repair(clip, tmp_path, fake_jobs,
                                                                               counted_mappers):
    from simplecut.repair.export import RepairExport
    from simplecut.repair.pipeline import RepairState
    info = VideoInfo(path=clip, width=160, height=96, fps=30.0, duration=1.0)
    lst = ClipList(clip)
    lst.entries += [ClipEntry(0.0, 0.2, repair=_repair()), ClipEntry(0.3, 0.5, repair=_repair()),
                    ClipEntry(0.6, 0.8, repair=_repair(), rotation=90),       # same repair, turned
                    ClipEntry(0.9, 1.0, repair=_repair(angle=-2.0))]          # another repair
    lst.save = lambda: True
    batch = BatchExport()
    batch.add(info, lst, lst.entries, ExportSettings(mode="nvenc"), False, str(tmp_path))
    rgb, yuv = _frames()
    results = []
    for i in range(4):
        rx = fake_jobs[i].settings.repair
        assert rx is not None
        results.append((rx.process(rgb), rx.process_yuv(yuv) if rx.yuv_ok() else None))
        fake_jobs[i].end(True)
    r0, r1, r2, r3 = (j.settings.repair for j in fake_jobs)
    assert r1 is r0                                     # the second clip takes the first one's tables
    assert r2 is not r0 and r2.state is r0.state and (r2.rotation, r2.flip) == (90, False)
    assert r3.state is not r0.state
    # one full-size RGB mapper for the first repair (shared by the turned clip), one for the other
    assert len(counted_mappers) == 2
    assert batch._repair_reuse is None                  # dropped when the run ends
    # the corrected frames are exactly those of objects built fresh for each clip
    for e, (rgb_out, yuv_out) in zip(lst.entries, results):
        fresh = RepairExport(RepairState.build(e.repair, 160, 96, 0), e.rotation, e.hflip, 0, (160, 96))
        assert np.array_equal(fresh.process(rgb), rgb_out)
        if yuv_out is not None:
            assert np.array_equal(fresh.process_yuv(yuv), yuv_out)
    assert results[0][1] is not None                    # the 4:2:0 path was compared too


def test_a_clip_without_the_repair_drops_the_shared_tables(clip, tmp_path, fake_jobs):
    info = VideoInfo(path=clip, width=160, height=96, fps=30.0, duration=1.0)
    lst = ClipList(clip)
    lst.entries += [ClipEntry(0.0, 0.2, repair=_repair()), ClipEntry(0.3, 0.5, crop=(0, 0, 80, 48)),
                    ClipEntry(0.6, 0.8, repair=_repair())]
    lst.save = lambda: True
    batch = BatchExport()
    batch.add(info, lst, lst.entries, ExportSettings(mode="nvenc"), False, str(tmp_path))
    fake_jobs[0].end(True)
    assert fake_jobs[1].settings.repair is None and batch._repair_reuse is None
    fake_jobs[1].end(True)
    assert fake_jobs[2].settings.repair is not fake_jobs[0].settings.repair
    fake_jobs[2].end(True)
    assert batch._repair_reuse is None


# ------------------------------------------------------------------ B11: the LUT file
def test_a_truncated_lut_file_is_written_again(tmp_path, monkeypatch):
    monkeypatch.setattr(colormatch, "temp_dir", lambda: str(tmp_path))
    tables = np.tile(np.arange(256, dtype=np.uint8), (3, 1))
    path = colormatch.write_cube_1d(tables)
    with open(path, "rb") as f:
        whole = f.read()
    with open(path, "r+b") as f:                         # a write that was killed half way
        f.truncate(len(whole) // 2)
    assert colormatch.write_cube_1d(tables) == path
    with open(path, "rb") as f:
        assert f.read() == whole
    assert os.listdir(tmp_path) == [os.path.basename(path)]   # no temporary file left behind


def test_the_lut_file_is_never_seen_half_written(tmp_path, monkeypatch):
    monkeypatch.setattr(colormatch, "temp_dir", lambda: str(tmp_path))
    real_replace = os.replace
    seen = []

    def watch(src, dst):
        seen.append((os.path.exists(dst), os.path.dirname(src) == os.path.dirname(dst)))
        return real_replace(src, dst)
    monkeypatch.setattr(colormatch.os, "replace", watch)
    colormatch.write_cube_1d(np.tile(np.arange(256, dtype=np.uint8), (3, 1)))
    assert seen == [(False, True)]                      # written beside it under another name, then moved


# ------------------------------------------------------------------ B15: the ffmpeg fallback
@pytest.mark.parametrize("error", [FileNotFoundError("ffmpeg"),
                                   subprocess.TimeoutExpired(["ffmpeg"], 60)])
def test_a_photo_ffmpeg_cannot_read_gives_none(tmp_path, monkeypatch, error):
    photo = tmp_path / "x.heic"
    photo.write_bytes(b"not an image")
    seen = {}

    def run(cmd, **k):
        seen.update(k)
        raise error
    monkeypatch.setattr(colormatch.subprocess, "run", run)
    assert colormatch.load_image(str(photo)) is None
    assert seen.get("timeout")


def test_a_list_set_aside_as_old_gets_a_fresh_date_and_survives_clean_store(clip):
    import time
    p = _stored(clip)
    with open(p, "w", encoding="utf-8") as f:
        f.write("{ not json")
    long_ago = time.time() - (cliplist.STALE_DAYS + 30) * 86400
    os.utime(p, (long_ago, long_ago))
    lst = ClipList.load(clip)
    assert lst.unreadable
    lst.entries.append(ClipEntry(5.0, 6.0))
    assert lst.save()
    old = p + ".old"
    assert os.path.exists(old)
    assert time.time() - os.path.getmtime(old) < 3600
    cliplist.clean_store()
    assert os.path.exists(old)
