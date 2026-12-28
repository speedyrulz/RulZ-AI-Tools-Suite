"""Speed audit 2026-12-28: a video's keyframe scan is kept, and the clips of a list that share a distortion repair
have it checked, written and worked out once.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import os
import shutil

import numpy as np
import pytest

from test_cliplist import _open, clip, empty_store, fake_jobs, needs_ffmpeg, window  # noqa: F401

from simplecut import app as appmod, cliplist, dataset  # noqa: E402
from simplecut.cliplist import BatchExport, ClipEntry, ClipList, store_path  # noqa: E402
from simplecut.export import ExportSettings  # noqa: E402
from simplecut.npzcache import cache_dir  # noqa: E402
from simplecut.probe import KeyframeTimes, VideoInfo, probe_streams, scan_keyframes  # noqa: E402
from simplecut.scenes import STALE_DAYS  # noqa: E402

pytest.importorskip("cv2")

from simplecut.repair import pipeline  # noqa: E402
from simplecut.repair.core.params import Corrections  # noqa: E402
from simplecut.repair.pipeline import RepairSettings  # noqa: E402


def _repair(angle=4.0, base_rotation=0):
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, angle
    return RepairSettings(c, base_rotation, False)


def _stored(path):
    with open(store_path(path), encoding="utf-8") as f:
        return json.load(f)


def _clips(n, **k):
    return [ClipEntry(float(i), i + 0.5, repair=_repair(**k)) for i in range(n)]


# ------------------------------------------------------------------ a list whose clips are repaired alike
def _count(monkeypatch, owner, name):
    calls, real = [], getattr(owner, name)

    def counted(*a, **k):
        calls.append(a)
        return real(*a, **k)
    monkeypatch.setattr(owner, name, counted)
    return calls


def test_a_repair_that_many_clips_share_is_checked_once(clip, monkeypatch):  # noqa: F811
    a = ClipList.load(clip)
    a.entries += _clips(5) + _clips(2, angle=-2.0) + _clips(1, base_rotation=90)
    assert a.save()
    checks = _count(monkeypatch, cliplist, "corrections_from_json")
    b = ClipList.load(clip)
    assert len(checks) == 3 and b.dropped == 0
    assert [(e.repair.corrections.horizon.angle, e.repair.base_rotation) for e in b] == \
        [(4.0, 0)] * 5 + [(-2.0, 0)] * 2 + [(4.0, 90)]
    before = _stored(clip)
    assert b.save() and _stored(clip) == before
    one = before["clips"][0]
    assert ClipEntry.from_dict(one).repair.stored == one["repair"]           # (alone, as before)


def test_every_clip_with_an_unusable_repair_is_dropped(clip):  # noqa: F811
    a = ClipList.load(clip)
    a.entries += _clips(4)
    assert a.save()
    d = _stored(clip)
    for c in d["clips"][1:3]:
        c["repair"]["corrections"]["crop"]["rect"] = [0.5, 0.5, 0.0, 0.0]
    with open(store_path(clip), "w", encoding="utf-8") as f:
        json.dump(d, f)
    b = ClipList.load(clip)
    assert [e.start for e in b] == [0.0, 3.0] and b.dropped == 2


def test_saving_a_list_does_not_write_out_each_repair_again(clip, monkeypatch):  # noqa: F811
    a = ClipList.load(clip)
    a.entries += _clips(3)
    want = [{"corrections": e.repair.corrections.to_dict(), "base_rotation": 0, "base_flip": False} for e in a]
    written = _count(monkeypatch, Corrections, "to_dict")
    for i in range(4):
        a.entries[0].note = str(i)       # (something to save)
        assert a.save()
    assert len(written) <= 3             # once per clip, not once per clip and save
    assert [c["repair"] for c in _stored(clip)["clips"]] == want


# ------------------------------------------------------------------ the export of such clips
@pytest.fixture
def built(monkeypatch):
    """The frame sizes that a repair was worked out for (not the small test picture of a check)."""
    sizes, real = [], pipeline.RepairPipeline

    class Counted(real):
        def __init__(self, c, w, h, *a, **k):
            sizes.append((w, h))
            super().__init__(c, w, h, *a, **k)
    monkeypatch.setattr(pipeline, "RepairPipeline", Counted)
    return sizes


def _mixed():
    """Three clips repaired alike, one of them turned; another repair; one that changes nothing."""
    e = _clips(3) + _clips(1, angle=-2.0) + [ClipEntry(5.0, 5.5, repair=RepairSettings(Corrections()))]
    e[1].rotation = 90
    return e


def _check_mixed(rx):
    assert rx[1] is not rx[0] and rx[1].state is rx[0].state is rx[2].state and rx[3].state is not rx[0].state
    assert [r.rotation for r in rx[:4]] == [0, 90, 0, 0] and rx[4] is None
    assert [r.state.settings.corrections.horizon.angle for r in rx[:4]] == [4.0, 4.0, 4.0, -2.0]


def test_a_batch_works_out_a_shared_repair_once(clip, tmp_path, fake_jobs, built):  # noqa: F811
    info = VideoInfo(path=clip, width=160, height=96, fps=30.0, duration=10.0)
    lst = ClipList(clip)
    lst.entries += _mixed()
    lst.save = lambda: True
    batch = BatchExport()
    batch.add(info, lst, lst.entries, ExportSettings(mode="nvenc"), False, str(tmp_path))
    for i in range(5):
        fake_jobs[i].end(True)
    _check_mixed([j.settings.repair for j in fake_jobs])
    assert built == [(160, 96)] * 3 and batch._repair_reuse is None


def test_a_dataset_export_works_out_a_shared_repair_once(clip, tmp_path, monkeypatch, built):  # noqa: F811
    info = VideoInfo(path=clip, width=160, height=96, fps=30.0, duration=10.0)
    run = dataset.DatasetRun([], str(tmp_path), "a", ExportSettings(mode="nvenc"), False)
    used, job_for = [], run._job_for

    def job(it, s):
        j = job_for(it, s)
        used.append(s.repair)
        return j
    monkeypatch.setattr(run, "_job_for", job)
    items = [dataset.DatasetItem(info, e, "") for e in _mixed()]
    for it in items:
        run._begin(it)
    _check_mixed(used)
    assert built == [(160, 96)] * 3
    run._encode(items[4])
    assert built == [(160, 96)] * 4 and run._repair_reuse is None


@needs_ffmpeg
def test_frames_of_clips_with_a_shared_repair_work_it_out_once(window, clip, monkeypatch, built):  # noqa: F811
    w = window
    _open(w, clip)
    w.clips.entries += _mixed()
    items = []
    monkeypatch.setattr(w, "_start_frames", lambda its, note="": items.extend(its))
    built.clear()
    w.export_entry_frames(list(w.clips.entries))
    _check_mixed([it.s.repair for it in items])
    assert built == [(160, 96)] * 3


# ------------------------------------------------------------------ the kept keyframe scan
def _found(last=9.9):
    """A scan with everything in it: the times aren't round, and the dict isn't in order."""
    f = KeyframeTimes()
    f.update({1 / 3: 0.1 + 0.2, 0.0: -0.1, 7.7: 7.6, 5.0: 4.9})
    f.open_cuts = {5.0: 4.95, 1 / 3: 0.31}
    f.hidden_end, f.min_gap, f.last_pts, f.steady_clock = 0.05, 1 / 60, last, True
    return [1 / 3, 5.0, 7.7], f         # (0.0 is hidden: a keyframe that isn't shown)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """keyframes.py, with an empty folder and an ffprobe of its own; and a video for it."""
    from simplecut import keyframes
    shutil.rmtree(keyframes.keyframes_dir(), ignore_errors=True)
    exe = tmp_path / "ffprobe-of-the-test"
    exe.write_bytes(b"1")
    monkeypatch.setattr(keyframes.shutil, "which", lambda name: str(exe) if name == "ffprobe" else None)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"video")
    yield keyframes, VideoInfo(path=str(video), fps=30.0, duration=10.0, container="mov,mp4", codec="h264"), exe
    shutil.rmtree(keyframes.keyframes_dir(), ignore_errors=True)


def _save(store, found=None, **changes):
    k, info, _ = store
    for name, v in changes.items():
        setattr(info, name, v)
    return k.save_keyframes(info, *(found or _found()), cliplist._file_stamp(info.path))


def test_a_kept_scan_comes_back_exactly(store):
    k, info, _ = store
    assert k.load_keyframes(info) is None
    assert _save(store)
    (kfs, want), (got, found) = _found(), k.load_keyframes(info)
    assert got == kfs and isinstance(found, KeyframeTimes)
    assert list(found.items()) == list(want.items()) and vars(found) == vars(want)
    assert {type(x) for x in (*got, *found, *found.values(), *found.open_cuts.values(), found.last_pts)} == {float}
    # and what wasn't found stays so
    f = KeyframeTimes()
    f[0.0], f.last_pts = 0.0, 9.9
    assert _save(store, ([0.0], f))
    got, found = k.load_keyframes(info)
    assert (got, dict(found)) == ([0.0], {0.0: 0.0}) and vars(found) == vars(f)


def test_a_scan_that_may_not_be_whole_is_not_kept(store):
    k, info, _ = store
    jumps = _found()
    jumps[1].clock_jumps = True
    assert not _save(store, _found(last=4.0))              # ffprobe stopped half way (a read error)
    assert not _save(store, _found(last=None)) and not _save(store, jumps)
    assert not _save(store, duration=0.0)
    assert not _save(store, duration=10.0, container="avi", has_b_frames=2)     # an H.264 AVI with B-frames
    info.container = "mov,mp4"
    stamp = cliplist._file_stamp(info.path)
    with open(info.path, "ab") as f:                       # still being written
        f.write(b"more")
    assert not k.save_keyframes(info, *_found(), stamp)
    assert k.load_keyframes(info) is None and _save(store)


def test_another_file_ffprobe_or_way_to_scan_is_scanned_again(store):
    k, info, exe = store
    assert _save(store) and k.load_keyframes(info)
    info.container = "mpeg"                                # (its clock would be checked)
    assert k.load_keyframes(info) is None
    info.container = "mov,mp4"
    exe.write_bytes(b"22")                               # ffmpeg was updated
    assert k.load_keyframes(info) is None
    assert _save(store) and k.load_keyframes(info)
    with open(info.path, "ab") as f:
        f.write(b"more")
    assert k.load_keyframes(info) is None
    assert _save(store)
    exe.unlink()
    assert k.load_keyframes(info) is None and not _save(store)


def test_a_damaged_store_is_scanned_again(store, monkeypatch):
    k, info, _ = store
    real = k.save_npz
    for spoil in ({"key_dts": [1.0]}, {"one": [1.0]}, {"cut_at": ["x", "y"]}, {"hidden": [[0.0]]}):
        bad = {name: np.array(v) for name, v in spoil.items()}
        monkeypatch.setattr(k, "save_npz", lambda path, video, version, arrays, stamp:
                            real(path, video, version, {**arrays, **bad}, stamp))
        assert _save(store) and k.load_keyframes(info) is None
    with open(k.keyframes_path(info.path), "wb") as f:
        f.write(b"no zip")
    assert k.load_keyframes(info) is None


def test_scans_of_videos_that_are_gone_are_deleted(store, monkeypatch):
    k, info, _ = store
    assert _save(store)
    path = k.keyframes_path(info.path)
    old = os.path.getmtime(path) - (STALE_DAYS + 1) * 86400
    os.utime(path, (old, old))
    for name in ("clean_store", "clean_scores", "clean_envelopes"):
        monkeypatch.setattr(appmod, name, lambda: None)
    appmod.clean_stale_files()
    assert os.path.exists(path)
    os.remove(info.path)
    appmod.clean_stale_files()
    assert not os.path.exists(path)


@needs_ffmpeg
def test_a_video_that_is_opened_again_is_not_scanned_again(window, clip, monkeypatch):  # noqa: F811
    shutil.rmtree(cache_dir("keyframes"), ignore_errors=True)
    scans = _count(monkeypatch, appmod, "scan_keyframes")
    w = window
    _open(w, clip)
    kfs, dts = w.info.keyframes, w.info.keyframe_dts
    assert len(scans) == 1 and (kfs, dts) == scan_keyframes(clip)
    w.close_video()
    _open(w, clip)
    assert len(scans) == 1
    assert w.info.keyframes == kfs and w.info.keyframe_dts == dts
    fresh = probe_streams(clip)
    fresh.keyframes = kfs
    assert w.info.is_keyframe_time(kfs[3]) and fresh.is_keyframe_time(kfs[3])
    w.close_video()
    os.utime(clip, (1, 1))              # another file of that name
    _open(w, clip)
    assert len(scans) == 2


@needs_ffmpeg
def test_a_scan_that_was_stopped_is_not_kept(clip, monkeypatch):  # noqa: F811
    shutil.rmtree(cache_dir("keyframes"), ignore_errors=True)
    scan, found = appmod.scan_keyframes, []
    t = appmod.ProbeThread(clip)

    def stopped(*a):
        kfs = scan(*a)
        t.cancel()
        return kfs
    monkeypatch.setattr(appmod, "scan_keyframes", stopped)
    t.keyframes.connect(lambda *a: found.append(a))
    t.run()
    assert not found and not os.path.exists(cache_dir("keyframes"))
    monkeypatch.setattr(appmod, "scan_keyframes", scan)
    t = appmod.ProbeThread(clip)
    t.run()
    assert len(os.listdir(cache_dir("keyframes"))) == 1


def test_a_name_that_can_not_be_a_path_is_reported():
    """Asking for the file's date comes first now; what goes wrong with it is told like any other failure."""
    t, said = appmod.ProbeThread("a\0b.mp4", 7), []
    t.failed.connect(lambda msg, token: said.append((msg, token)))
    t.run()
    assert len(said) == 1 and "can't be opened" in said[0][0] and said[0][1] == 7
