"""Audit 2026-12g: two windows on one video, a source that goes away or changes in a long run, a clip list with
thousands of clips, closing while a slow file is opened, and clips shorter than one output frame.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import os
import subprocess
import sys
from fractions import Fraction

import av
import numpy as np
import pytest

from test_core import APP, _run_job, make_video  # (sets up Qt, the settings file and sys.path)
from test_cliplist import (FakeJob, _batch_with, _open, _tables, _wait, clip, empty_store,  # noqa: F401  (fixtures)
                           fake_jobs, window)
from test_reencode_seek import cpu_encoder

from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from simplecut import cliplist, theme  # noqa: E402
from simplecut import frames as framesmod  # noqa: E402
from simplecut import probe as probemod  # noqa: E402
from simplecut.app import ProbeThread  # noqa: E402
from simplecut.cliplist import (DONE, FAILED, PENDING, QUEUED, ClipEntry, ClipList, store_path)  # noqa: E402
from simplecut.export import NO_PICTURE, ExportSettings, make_export_job  # noqa: E402
from simplecut.frames import FramesItem, FramesRun  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg, probe  # noqa: E402
from simplecut.repair import export as repair_export  # noqa: E402
from simplecut.repair.core.params import Corrections  # noqa: E402
from simplecut.repair.export import RepairExport  # noqa: E402
from simplecut.repair.pipeline import RepairSettings, RepairState  # noqa: E402
from simplecut.timeline import Timeline  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg / ffprobe not on PATH")


@pytest.fixture(autouse=True)
def _runs_anywhere(monkeypatch):
    """The app is for Windows, and starts processes with a flag no other system takes."""
    if os.name != "nt":
        monkeypatch.setattr(probemod, "CREATE_NO_WINDOW", 0)
        monkeypatch.setattr(repair_export, "NO_WINDOW", 0)


# ------------------------------------------------------------------ two windows on one video
def starts(lst):
    return sorted(e.start for e in lst)


def add(lst, *times):
    for t in times:
        lst.entries.append(ClipEntry(t, t + 0.5))
        assert lst.save()


def test_two_windows_keep_each_others_clips(clip):  # noqa: F811
    a, b = ClipList.load(clip), ClipList.load(clip)
    add(a, 1.0, 2.0, 3.0)
    add(b, 5.0)
    assert starts(ClipList.load(clip)) == [1.0, 2.0, 3.0, 5.0] and starts(b) == [1.0, 2.0, 3.0, 5.0]
    add(a, 6.0)
    assert starts(a) == starts(ClipList.load(clip)) == [1.0, 2.0, 3.0, 5.0, 6.0]
    assert a.save() and b.save() and len(a) == len(b) == 5     # (nothing is listed twice)
    assert not os.path.exists(store_path(clip) + ".old")


def test_a_clip_removed_in_one_window_does_not_come_back_there(clip):  # noqa: F811
    a, b = ClipList.load(clip), ClipList.load(clip)
    add(a, 1.0, 2.0)
    add(b, 5.0)
    b.entries = [e for e in b.entries if e.start != 2.0]
    assert b.save() and starts(ClipList.load(clip)) == [1.0, 5.0]
    add(a, 6.0)                                     # (a still lists 2.0, and writes it again)
    assert b.save() and starts(b) == [1.0, 5.0, 6.0]
    b.entries = []                                  # Clear, after another clip was added in the other window
    add(a, 7.0)
    assert b.save() and starts(b) == starts(ClipList.load(clip)) == [7.0]
    b.entries = []
    assert b.save() and not os.path.exists(store_path(clip))
    assert a.save() and starts(ClipList.load(clip)) == [1.0, 2.0, 5.0, 6.0, 7.0]


def test_what_one_window_exported_stays_exported_when_the_other_saves(clip):  # noqa: F811
    a = ClipList.load(clip)
    add(a, 1.0, 2.0, 3.0, 4.0)
    b = ClipList.load(clip)
    for e in a.entries[:3]:
        e.status, e.out_path = DONE, f"{e.start}.mp4"
    assert a.save()
    b.entries[1].status = QUEUED                    # (b's own export of it is about to start)
    add(b, 5.0)
    assert [(e.status, e.out_path) for e in b] == [(DONE, "1.0.mp4"), (QUEUED, ""), (DONE, "3.0.mp4"),
                                                   (PENDING, ""), (PENDING, "")]
    b.entries[0].status, b.entries[3].note = PENDING, "a dog"       # "Export again", and a note
    add(a, 6.0)
    assert b.save()
    stored = {e.start: (e.status, e.note) for e in ClipList.load(clip)}
    assert stored == {1.0: (PENDING, ""), 2.0: (PENDING, ""), 3.0: (DONE, ""), 4.0: (PENDING, "a dog"),
                      5.0: (PENDING, ""), 6.0: (PENDING, "")}
    assert a.save() and a.entries[3].note == "a dog"


def test_a_clip_with_every_setting_is_known_again_in_the_other_window(clip):  # noqa: F811
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 4        # (a whole number where the stored one can be 4.0)
    a, b = ClipList.load(clip), ClipList.load(clip)
    a.entries.append(ClipEntry(1.0, 2.0, 90, True, (2, 4, 80, 48), (40, 24), _tables(), "warm",
                               RepairSettings(c, 0, False), out_fps="24", out_frames=24))
    assert a.save()
    for i in range(3):
        add(b, 4.0 + i)
        add(a, 7.0 + i)
    assert starts(a) == [1.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] and b.save() and starts(b) == starts(a)


def test_what_another_window_stored_and_cannot_be_merged_is_set_aside(clip):  # noqa: F811
    a = ClipList.load(clip)
    add(a, 1.0)
    os.utime(clip, (1, 1))                          # the video is saved again, and opened in another window
    b = ClipList.load(clip)
    add(b, 5.0)
    assert starts(b) == [5.0]
    assert a.save() and starts(a) == [1.0]
    with open(store_path(clip) + ".old", encoding="utf-8") as f:
        assert [c["start"] for c in json.load(f)["clips"]] == [5.0]
    with open(store_path(clip), "w", encoding="utf-8") as f:
        f.write("{ damaged")
    assert a.save() and not a._keep_old
    with open(store_path(clip) + ".old", encoding="utf-8") as f:
        assert f.read() == "{ damaged"


def test_a_list_the_other_window_is_just_reading_is_saved_all_the_same(clip, monkeypatch):  # noqa: F811
    lst, real, refused = ClipList.load(clip), os.replace, []

    def replace(src, dst):
        if len(refused) < 2:
            refused.append(dst)
            raise PermissionError("in use")
        real(src, dst)
    monkeypatch.setattr(cliplist.os, "replace", replace)
    add(lst, 1.0)
    assert len(refused) == 2 and lst.save_error == "" and starts(ClipList.load(clip)) == [1.0]


def test_a_list_the_other_window_is_just_saving_is_read_all_the_same(clip, monkeypatch):  # noqa: F811
    """One refused read set the other window's list aside, and this window's took its place."""
    a, b, real, refused = ClipList.load(clip), ClipList.load(clip), open, []
    add(a, 1.0)

    def opened(path, *args, **kw):
        if str(path) == store_path(clip) and len(refused) < 2:
            refused.append(path)
            raise PermissionError("in use")
        return real(path, *args, **kw)
    with monkeypatch.context() as m:
        m.setattr("builtins.open", opened)
        add(b, 5.0)
    assert len(refused) == 2 and starts(b) == [1.0, 5.0]
    assert starts(ClipList.load(clip)) == [1.0, 5.0] and not os.path.exists(store_path(clip) + ".old")


def test_the_window_shows_clips_added_in_another_one(window, clip):  # noqa: F811
    w = window
    _open(w, clip)
    add(ClipList.load(clip), 1.0, 2.0)
    w.seek_to(5.0)
    w.set_in()
    w.seek_to(6.0)
    w.set_out()
    w.add_to_list()
    assert w.status.currentMessage() == "Added clip 1 to the list."
    assert len(w.clips) == w.clip_panel.tree.topLevelItemCount() == len(ClipList.load(clip)) == 3
    add(ClipList.load(clip), 3.0)
    w.seek_to(7.0)
    w.set_out()
    w.replace_clip(w.clips.entries[0])              # (it saves after everything else)
    assert len(w.clips) == w.clip_panel.tree.topLevelItemCount() == 4


# ------------------------------------------------------------------ the stored colour tables
def test_a_list_stores_each_colour_table_once(clip):  # noqa: F811
    lst = ClipList.load(clip)
    other = _tables()[::-1]
    lst.entries = [ClipEntry(float(i), i + 0.5, color_tables=_tables(), color_desc=f"c{i}") for i in range(5)]
    lst.entries += [ClipEntry(7.0, 8.0, color_tables=other), ClipEntry(8.0, 9.0)]
    assert lst.save()
    with open(store_path(clip), encoding="utf-8") as f:
        d = json.load(f)
    assert len(d["colors"]) == 2 and [c["color"] and c["color"]["table"] for c in d["clips"]] == [0] * 5 + [1, None]
    back = ClipList.load(clip)
    assert back.dropped == 0 and [e.color_desc for e in back] == [f"c{i}" for i in range(5)] + ["", ""]
    assert all(np.array_equal(e.color_tables, _tables()) for e in back.entries[:5])
    assert np.array_equal(back.entries[5].color_tables, other) and back.entries[6].color_tables is None
    assert [e.key() for e in back] == [e.key() for e in lst]


def test_lists_with_a_table_in_every_clip_are_still_read(clip):  # noqa: F811
    lst = ClipList.load(clip)
    lst.entries = [ClipEntry(1.0, 2.0, color_tables=_tables(), color_desc="warm"), ClipEntry(3.0, 4.0)]
    assert lst.save()
    with open(store_path(clip), encoding="utf-8") as f:
        d = json.load(f)
    d["version"], tables = 1, d.pop("colors")
    d["clips"][0]["color"] = {"tables": tables[0], "desc": "warm"}
    with open(store_path(clip), "w", encoding="utf-8") as f:
        json.dump(d, f)
    back = ClipList.load(clip)
    assert back.dropped == 0 and np.array_equal(back.entries[0].color_tables, _tables())
    # a number that stands for no table, or a table that is none: that clip alone is left out
    for colors in ([], None, 5, [[1, 2]], [None], {"0": tables[0]}):
        d["colors"], d["clips"][0]["color"] = colors, {"table": 0, "desc": ""}
        with open(store_path(clip), "w", encoding="utf-8") as f:
            json.dump(d, f)
        back = ClipList.load(clip)
        assert (len(back), back.dropped) == (1, 1), colors


# ------------------------------------------------------------------ the source goes away or changes in a run
def test_a_source_that_is_gone_fails_the_waiting_clips_with_one_save(clip, tmp_path, fake_jobs,  # noqa: F811
                                                                     monkeypatch):
    """Each save writes the whole list: one per failed clip froze the window for many seconds."""
    info, lst, batch, ev, out = _batch_with(clip, 60, tmp_path)
    second = str(tmp_path / "second.mp4")
    make_video(second, n=30, fps=30, gop=30)
    other = ClipList.load(second)
    other.entries += [ClipEntry(0.0, 0.5), ClipEntry(0.5, 0.9)]
    batch.add(info, lst, lst.entries, ExportSettings(mode="nvenc"), False, out)
    batch.add(VideoInfo(path=second, width=160, height=96, fps=30.0, duration=1.0), other, other.entries,
              ExportSettings(mode="nvenc"), False, out)
    saves, real = [], ClipList.save
    monkeypatch.setattr(ClipList, "save", lambda self: (saves.append(self), real(self))[1])
    os.remove(clip)
    fake_jobs[0].end(True)
    assert saves == [lst, lst]                      # the finished clip, then the 59 failed ones together
    assert [e.status for e in lst] == [DONE] + [FAILED] * 59
    assert all("no longer there" in e.error for e in lst.entries[1:]) and "no longer there" in batch.first_failure
    with open(store_path(clip), encoding="utf-8") as f:
        assert [c["status"] for c in json.load(f)["clips"]] == [DONE] + [FAILED] * 59
    assert len(fake_jobs) == 2 and fake_jobs[1].started and ev["started"][-1][1:] == (61, 62)   # the rest goes on
    os.remove(second)
    fake_jobs[1].end(True)
    assert ev["finished"] == [(2, 60, False)] and not batch.running
    assert [e.status for e in other] == [DONE, FAILED] and saves[2:] == [other, other]


class FakeFrames(QObject):
    """Stands in for the job that writes one clip's frames."""
    progress = Signal(float)
    finished = Signal(bool, str)

    def __init__(self, info, start, end, out_dir, stem, s, parent=None):
        super().__init__(parent)
        self.png, self.cancelled, self.cmd_text = os.path.join(out_dir, f"{stem}_f000001.png"), False, ""

    def start(self):
        with open(self.png, "wb") as f:
            f.write(b"png")
        self.finished.emit(True, "")


@pytest.mark.parametrize("change,why", [(lambda p: os.utime(p, (1, 1)), "changed or replaced"),
                                        (os.remove, "no longer there")])
def test_png_frames_are_not_taken_from_another_file(tmp_path, monkeypatch, change, why):
    """As in a dataset export: a video saved again under its name while the first clip is written."""
    monkeypatch.setattr(framesmod, "make_frames_job", FakeFrames)
    src = tmp_path / "v.mp4"
    src.write_bytes(b"video")
    info = VideoInfo(path=str(src), width=64, height=48, fps=30.0, duration=9.0)
    run = FramesRun([FramesItem(info, float(i), i + 0.5, ExportSettings(mode="nvenc"), f"clip{i}") for i in range(3)],
                    str(tmp_path))
    done = []
    run.finished.connect(lambda *a: done.append(a))
    run.clip_started.connect(lambda name, n, total: change(str(src)) if n == 2 else None)
    run.start()
    assert done == [(2, 1, False)] and why in run.first_failure
    assert sorted(n for n in os.listdir(tmp_path) if n.startswith("clip")) == ["clip0", "clip1"]


# ------------------------------------------------------------------ the timeline with a long list
def test_repainting_the_timeline_does_not_draw_every_clip_again(monkeypatch):
    tl = Timeline()
    tl.resize(800, 60)
    tl.set_range(0.0, 3600.0)
    clips = [(float(i), i + 0.9, i % 2 == 0) for i in range(0, 3600, 2)]
    tl.set_clips(clips)

    def picture(t=tl):
        img = QImage(t.width(), t.height(), QImage.Format_RGB32)
        img.fill(0)
        t.render(img)
        return img
    first, calls, real = picture(), [], Timeline._x
    monkeypatch.setattr(Timeline, "_x", lambda self, t: (calls.append(t), real(self, t))[1])
    tl.set_position(1800.0)
    assert picture() != first and len(calls) < 10       # (playback repaints for every frame shown)
    monkeypatch.undo()

    def fresh(size, end, shown):
        """The same drawn by a timeline that has nothing kept."""
        t = Timeline()
        t.resize(*size)
        t.set_range(0.0, end)
        t.set_clips(shown)
        t.set_position(1800.0)
        return picture(t)
    assert picture() == fresh((800, 60), 3600.0, clips)
    clips = [(a, b, True) for a, b, _ in clips]          # every change to them shows at once
    tl.set_clips(clips)
    saved = picture()
    assert saved == fresh((800, 60), 3600.0, clips)
    tl.resize(640, 60)
    assert picture() == fresh((640, 60), 3600.0, clips)
    tl.set_range(0.0, 2000.0)
    assert picture() == fresh((640, 60), 2000.0, clips)
    old = theme.mode()
    try:
        theme.set_mode(theme.DARK if theme.is_light() else theme.LIGHT)
        assert picture() == fresh((640, 60), 2000.0, clips)
    finally:
        theme.set_mode(old)
    tl.set_clips([])
    assert picture() == fresh((640, 60), 2000.0, [])


# ------------------------------------------------------------------ giving up on a slow file
def test_the_first_look_at_a_slow_file_can_be_stopped(monkeypatch):
    """A file in a cloud folder or on a sleeping disk: closing the app waited until ffprobe had read it."""
    procs, real = [], subprocess.Popen

    def slow(args, **kw):
        procs.append(real([sys.executable, "-c", "import time; time.sleep(60)"], **kw))
        return procs[-1]
    monkeypatch.setattr(probemod.subprocess, "Popen", slow)
    t, said = ProbeThread("far away.mp4", 1), []
    t.failed.connect(lambda *a: said.append(a))
    t.start()
    try:
        assert _wait(lambda: procs)
        t.cancel()
        assert t.wait(20000), "the thread still waits for ffprobe"
        APP.processEvents()
        assert procs[0].poll() is not None and said == []
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        t.wait(20000)


# ------------------------------------------------------------------ clips shorter than an output frame
def sources(folder, rate, frames, *codec):
    """A video with sound, and the times of its frames."""
    path = str(folder / "s.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={rate}",
                    "-f", "lavfi", "-i", "sine", "-frames:v", str(frames), "-shortest", *codec,
                    "-pix_fmt", "yuv420p", "-c:a", "aac", path], check=True)
    with av.open(path) as c:
        return probe(path), [f.time for f in c.decode(video=0)]


def repair(info):
    c = Corrections()
    c.distortion.enabled, c.distortion.intensity = True, 3
    state = RepairState.build(RepairSettings(c, 0, False), info.width, info.height, info.rotation)
    return RepairExport(state, 0, False, info.rotation, (info.width, info.height))


def exported(info, a, b, out, s):
    """Run the app's own export job, with an encoder that every ffmpeg has. (ok, job, times of its frames)"""
    job = make_export_job(info, a, b, str(out), s)
    if s.repair is None:
        job.cmds = [cpu_encoder(job.cmds[-1], out)]
    else:
        dec, enc = job.attempts[-1]
        job.attempts = [(dec, cpu_encoder(enc, out))]
    ok = _run_job(job, 60)[0][0]
    with av.open(str(out)) as c:
        return ok, job, [f.time for f in c.decode(video=0)] if c.streams.video else []


@needs_ffmpeg
@pytest.mark.parametrize("repaired", [False, True])
def test_a_clip_of_one_frame_has_its_picture(tmp_path, repaired):
    """In and Out one frame apart at 60 fps: Quick export's 24 fps had a place for a frame in some of them only, and the
    others failed as if the video was damaged."""
    info, times = sources(tmp_path, 60, 90, "-c:v", "mpeg4", "-g", "30")
    for i in range(60, 65):
        s = ExportSettings(mode="nvenc", repair=repair(info) if repaired else None)
        ok, job, got = exported(info, times[i], times[i + 1], tmp_path / f"{i}.mkv", s)
        assert ok and len(got) == 1, (i, got)
        assert "shorter than one frame at 24 fps" in job.warning and s.fps == "24"
    s = ExportSettings(mode="nvenc", repair=repair(info) if repaired else None)
    ok, job, got = exported(info, times[60], times[70], tmp_path / "long.mkv", s)     # (as before)
    assert ok and len(got) == 4 and job.warning == ""


@needs_ffmpeg
def test_a_repaired_clip_of_one_frame_of_uneven_video_has_its_picture(tmp_path):
    """At the source's own rate: that is an average, and most frames can be shorter than it says."""
    path, times, t = str(tmp_path / "vfr.mp4"), [], 0.0
    while t < 3:
        times.append(round(t, 4))
        t += 0.1 if len(times) % 5 == 0 else 1 / 30
    with av.open(path, "w") as out:
        st = out.add_stream("mpeg4", rate=30)
        cc = st.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.gop_size, cc.time_base = 160, 96, "yuv420p", 12, Fraction(1, 30000)
        for i, x in enumerate(times):
            f = av.VideoFrame.from_ndarray(np.full((96, 160, 3), i * 3 % 256, np.uint8), format="rgb24")
            f.pts, f.time_base = round(x * 30000), Fraction(1, 30000)
            out.mux(st.encode(f))
        out.mux(st.encode())
    info = probe(path)
    assert info.fps < 28
    with av.open(path) as c:
        shown = [f.time for f in c.decode(video=0)]
    for i in range(20, 32):
        ok, job, got = exported(info, shown[i], shown[i + 1], tmp_path / f"{i}.mkv",
                                ExportSettings(mode="nvenc", fps=None, repair=repair(info)))
        assert ok and got, (i, shown[i], got)


@needs_ffmpeg
def test_a_repaired_export_without_a_picture_fails(tmp_path):
    info, times = sources(tmp_path, 30, 60, "-c:v", "mpeg4", "-g", "30")
    s = ExportSettings(mode="nvenc", fps=None, audio="none", repair=repair(info))
    for name in ("o.mp4", "o.mkv"):
        job = make_export_job(info, times[10], times[20], str(tmp_path / name), s)
        dec, enc = job.attempts[-1]
        i, j = enc.index("-c:v"), enc.index("-pix_fmt", enc.index("-c:v"))
        # (every frame is taken in and none is written)
        job.attempts = [(dec, enc[:i] + ["-c:v", "mpeg4"] + enc[j:-1] + ["-ss", "100", enc[-1]])]
        [(ok, log)] = _run_job(job, 60)
        assert not ok and job.reason == NO_PICTURE and NO_PICTURE in log, name
    job = make_export_job(info, times[-1] + 5, times[-1] + 6, str(tmp_path / "p.mkv"), s)    # (past its end)
    job.attempts = job.attempts[-1:]
    [(ok, log)] = _run_job(job, 60)
    assert not ok and job.reason == NO_PICTURE


@needs_ffmpeg
def test_a_repaired_clip_starts_with_its_first_picture(tmp_path):
    """With sound, where half a millisecond more than In rounds to the next frame of the clip's rate, the picture
    started one frame (42 ms) late: about one clip in 80."""
    info, times = sources(tmp_path, "30000/1001", 130, "-c:v", "mpeg4", "-g", "250")
    assert len(info.keyframes) == 1                 # (as x264 writes them: long stretches without a keyframe)
    for i in (112, 113, 114, 118):
        s = ExportSettings(mode="nvenc", repair=repair(info))
        ok, job, got = exported(info, times[i], times[i + 10], tmp_path / f"{i}.mkv", s)
        assert ok and got[0] < 0.005 and len(got) == 8, (i, got)
