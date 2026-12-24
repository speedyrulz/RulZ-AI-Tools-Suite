"""Listed clips as a training dataset (dataset.py, filesrun.py): captions, names that never replace anything, when a
clip is copied, and that the files hold the clip's frames and no others, also for a reader that knows nothing of
edit lists.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: libx264 stands in for the NVENC encoder.
"""
import os
import subprocess
import time

import numpy as np
import pytest

from test_core import APP  # (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import KINDS, _ffmpeg

from PySide6.QtCore import QTimer  # noqa: E402

from simplecut import dataset, filesrun, mp4edit  # noqa: E402
from simplecut.cliplist import ClipEntry  # noqa: E402
from simplecut.dataset import (DatasetItem, DatasetRun, caption, copies, copy_is_clean, file_stem,  # noqa: E402
                               next_number, prefix_problem, usable_prefix)
from simplecut.export import ExportJob, ExportSettings, lacks_pts, make_export_job  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg, probe  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")
SAME_RATE = ExportSettings(fps=None)


# ------------------------------------------------------------------ captions
@pytest.mark.parametrize("trigger,note,text", [
    ("", "", ""), ("ohwx", "", "ohwx"), ("", "a cat", "a cat"), ("ohwx", "a cat", "ohwx, a cat"),
    ("A video of ohwx.", "It runs", "A video of ohwx. It runs"), ("ohwx,", "a cat", "ohwx, a cat"),
    ("Look!", "a cat", "Look! a cat"), ("  ohwx  ", " a\r\ncat\n\n on  a mat \n", "ohwx, a cat on  a mat"),
    ("  ", "\n \n", ""), *((f"x{c}", "y", f"x{c} y") for c in ".,;:!?")])
def test_the_caption_is_the_trigger_and_then_the_note(trigger, note, text):
    assert caption(trigger, note) == text


# ------------------------------------------------------------------ names
@pytest.mark.parametrize("prefix,ok", [
    ("woman", True), ("my clip", True), ("a.b", True), ("été 1", True), ("console", True), ("com10", True),
    ("", False), ("  ", False), (" a", False), ("a ", False), ("a.", False), ("a\tb", False), ("a\x7f", False),
    *((f"a{c}b", False) for c in '<>:"/\\|?*'),
    ("con", False), ("NUL", False), ("Com1", False), ("lpt9", False), ("con.x", False), ("x" * 151, False)])
def test_which_prefixes_can_be_used(prefix, ok):
    assert (prefix_problem(prefix) == "") is ok


@pytest.mark.parametrize("name,prefix", [("beach day", "beach day"), ("a:b?", "a_b_"), ("x. ", "x"), ("...", "clip"),
                                         ("", "clip"), ("con", "_con"), ("Nul.old", "_Nul.old"), (" a", "a")])
def test_a_videos_name_is_made_usable(name, prefix):
    assert usable_prefix(name) == prefix and prefix_problem(prefix) == ""


def test_a_long_name_is_cut():
    assert prefix_problem(usable_prefix("y" * 400)) == "" and prefix_problem(usable_prefix("y" * 148 + " . z")) == ""


@pytest.mark.parametrize("names,number", [
    ([], 1), (["woman_0001.mp4"], 2), (["woman_0001.mp4", "woman_0007.png"], 8), (["WOMAN_0012.TXT"], 13),
    (["woman_3"], 4), (["woman_0009.mp4.partial"], 10), (["woman_12000.mp4"], 12001),
    (["woman2_0009.mp4", "a woman_0009.mp4", "woman_x9.mp4", "woman_0009b.mp4", "woman-0009.mp4", "woman_.mp4"], 1),
    (["woman_0005.tags.txt", "woman_²²²²²²²²²²²²².txt"], 6)])
def test_the_number_goes_on_after_the_highest(names, number):
    assert next_number(names, "woman") == number


def test_a_prefix_is_no_pattern():
    assert next_number(["a+b_0004.mp4", "aab_0009.mp4"], "a+b") == 5 and file_stem("a", 7) == "a_0007"


def test_a_finished_file_never_takes_the_place_of_another(tmp_path, monkeypatch):
    src, dst = str(tmp_path / "new"), str(tmp_path / "old")
    for links in (True, False):       # (exFAT and some network shares have no hard links)
        if not links:
            monkeypatch.setattr(os, "link", lambda *a: (_ for _ in ()).throw(PermissionError("none")), raising=False)
        for p, text in ((src, "new"), (dst, "old")):
            with open(p, "w") as f:
                f.write(text)
        with pytest.raises(FileExistsError):
            filesrun.rename_new(src, dst)
        assert open(dst).read() == "old" and open(src).read() == "new"
        os.remove(dst)
        filesrun.rename_new(src, dst)
        assert open(dst).read() == "new" and os.listdir(tmp_path) == ["old"]
        assert filesrun.name_new(filesrun.make_partial(dst), dst) == dst + "_1"
        os.remove(dst + "_1")


def test_a_name_that_only_looks_free_is_passed_over(tmp_path):
    """A link to nowhere: it doesn't "exist", but its name is taken."""
    dst = str(tmp_path / "a.wav")
    try:
        os.symlink(str(tmp_path / "gone"), dst)
    except OSError:
        pytest.skip("no symbolic links here")
    assert filesrun.name_new(filesrun.make_partial(dst), dst) == str(tmp_path / "a_1.wav")


# ------------------------------------------------------------------ copy or not
def info_of(**kw):
    d = dict(path="v.mp4", codec="h264", container="mov,mp4,m4a,3gp,3g2,mj2", fps=30.0, duration=10.0, has_audio=True,
             audio_codec="aac", audio_rate=48000, keyframes=[0.0, 1.0, 2.0])
    return VideoInfo(**{**d, **kw})


@pytest.mark.parametrize("change,base,ok", [
    ({}, {}, True), ({"codec": "hevc"}, {}, True), ({"codec": "av1"}, {}, True), ({"codec": "vp9"}, {}, False),
    ({"codec": "mpeg4"}, {}, False), ({"has_audio": False, "audio_codec": ""}, {}, True),
    ({"audio_codec": "opus"}, {}, True), ({"audio_codec": "pcm_s16le"}, {}, False),
    ({"audio_codec": "pcm_s16le"}, {"audio": "none"}, True), ({}, {"audio": "aac"}, True),
    ({"audio_codec": "mp3"}, {}, True), ({"audio_codec": "mp3", "audio_rate": 11025}, {}, False),
    ({"rotation": 90}, {}, False), ({"mirrored": True}, {}, False),
    ({"container": "avi", "has_b_frames": 2}, {}, False),
    ({"container": "avi"}, {}, False), ({"container": "asf"}, {}, False), ({"container": "mpegts"}, {}, True),
    ({"open_cuts": {2.0: 2.03}}, {}, False), ({"open_cuts": {1.0: 1.03}}, {}, False),
    ({"open_cuts": {5.0: 5.03}}, {}, True)])
def test_what_may_be_copied(change, base, ok):
    assert copies(info_of(**change), ClipEntry(1.0, 2.0), ExportSettings(**base)) is ok


def test_a_turned_clip_is_not_copied():
    for kw in ({"rotation": 90}, {"hflip": True}):
        assert not copies(info_of(), ClipEntry(1.0, 2.0, **kw), ExportSettings())


# ------------------------------------------------------------------ real runs
@pytest.fixture
def on_cpu(monkeypatch):
    """The run's own encodes with lossless libx264; the (start, settings) of each."""
    made = []

    def make(info, start, end, out, s, parent=None):
        made.append((start, s))
        job = make_export_job(info, start, end, out, s, parent)

        def swap(c):
            i = c.index("-c:v")
            return c[:i] + ["-c:v", "libx264", "-qp", "0"] + c[c.index("-pix_fmt", i):]
        if isinstance(job, ExportJob):
            job.cmds = [swap(job.cmds[-1])]
        else:
            job.attempts = [(job.attempts[-1][0], swap(job.attempts[-1][1]))]
        return job
    monkeypatch.setattr(dataset, "make_export_job", make)
    return made


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """source(kind, ext): (info, md5 of every picture as (time, md5)) of a test video with sound."""
    folder, made = tmp_path_factory.mktemp("dataset"), {}
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout

    def get(kind, ext="mp4", *extra):
        key = kind, ext, extra
        if key not in made:
            encoder, args, seconds = KINDS[kind]
            if f" {encoder} " not in encoders:
                pytest.skip(f"no {encoder} in this ffmpeg")
            path = str(folder / f"v{len(made)}.{ext}")
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate=30:duration={seconds}", "-f", "lavfi", "-i",
                    f"sine=duration={seconds}", "-c:v", encoder, *args, "-pix_fmt", "yuv420p", "-c:a",
                    "libmp3lame" if ext == "avi" else "aac", *extra, path)
            made[key] = probe(path)
        return made[key]
    return get


def pictures(path, *before):
    """The md5 of every picture in a file, decoded without looking at edit lists (an MP4)."""
    r = subprocess.run(["ffmpeg", "-v", "error", *before, "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                        "-pix_fmt", "yuv420p", "-f", "framemd5", "-"], capture_output=True, text=True, check=True)
    assert r.stderr == "", r.stderr[:300]
    return [x.split(",")[-1].strip() for x in r.stdout.splitlines() if x and not x.startswith("#")]


def everything(path):
    return pictures(path, "-ignore_editlist", "1", "-f", "mp4")


def tracks(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,codec_tag_string",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return [x.strip(",") for x in r.stdout.split()]


def run(items, folder, prefix="a", base=SAME_RATE, lossless=True, during=None, timeout=60):
    """Run it to the end: (the run, its finished signal)."""
    r, ended = DatasetRun(items, str(folder), prefix, base, lossless), []
    r.finished.connect(lambda *a: ended.append(a))
    if during is not None:
        r.clip_started.connect(lambda name, n, total: during(r, name, n))
    r.start()
    end = time.time() + timeout
    while not ended and time.time() < end:
        APP.processEvents()
        time.sleep(0.005)
    assert ended, "the run did not end"
    return r, ended[0]


def clip(info, a, b, text="", **kw):
    """Frames a to b (b not in it), as frame numbers."""
    first = info.keyframes[0] if lacks_pts(info) else info.start_time
    at = [first + i * info.frame_duration for i in (a, b)]
    return DatasetItem(info, ClipEntry(*at, **kw), text)


def beep_after_picture(path):
    """Seconds from the first picture to the beep, for a reader that ignores edit lists."""
    def out(*args):
        return subprocess.run(args, capture_output=True, check=True).stdout
    pcm = np.frombuffer(out("ffmpeg", "-v", "error", "-ignore_editlist", "1", "-i", path, "-map", "0:a:0", "-ac", "1",
                            "-f", "f32le", "-"), "<f4")
    first = [float(out("ffprobe", "-v", "error", "-ignore_editlist", "1", "-select_streams", s, "-show_entries",
                       "frame=pts_time", "-read_intervals", "%+#1", "-of", "csv=p=0", path).split()[0].strip(b","))
             for s in ("v:0", "a:0")]
    return np.flatnonzero(np.abs(pcm) > 0.2)[0] / 48000 + first[1] - first[0]


def files(folder):
    return sorted(os.listdir(folder))


@needs_ffmpeg
@pytest.mark.parametrize("kind,ext,copied", [
    ("closed", "mp4", True), ("closed", "mkv", True), ("closed", "ts", True), ("closed", "mov", True),
    ("closed", "flv", True), ("closed", "avi", False), ("h264", "mp4", False), ("hevc", "mp4", False),
    ("hevc", "mkv", False), ("mpeg2", "ts", False)])
def test_a_file_holds_the_clips_frames_and_no_others(source, on_cpu, tmp_path, kind, ext, copied):
    # (H.264 in an AVI without B-frames: ffmpeg can't tell the order of those)
    info = source(kind, ext, *(("-bf", "0") if (kind, ext) == ("closed", "avi") else ()))
    ref, gop = pictures(info.path), int(round((info.keyframes[1] - info.keyframes[0]) * info.fps))
    n = len(ref)
    ranges = [(0, gop), (gop, 2 * gop), (gop, n), (0, n), (gop + 3, 2 * gop + 5)]
    r, done = run([clip(info, a, b, f"clip {a}") for a, b in ranges], tmp_path)
    assert done == (5, 0, False), r.first_failure
    assert files(tmp_path) == sorted(f"a_{i:04d}.{e}" for i in range(1, 6) for e in ("mp4", "txt"))
    for i, (a, b) in enumerate(ranges, 1):
        out = str(tmp_path / f"a_{i:04d}.mp4")
        assert everything(out) == ref[a:b], (a, b)
        assert pictures(out) == ref[a:b]
        assert (tmp_path / f"a_{i:04d}.txt").read_bytes() == f"clip {a}".encode()
        assert len(tracks(out)) == 2
    if copied:
        # (from a TS, a copy can bring sound from before In: then it is encoded)
        starts = [round((s - info.start_time) * 30) for s, _ in on_cpu]
        assert gop + 3 in starts and (ext == "ts" or starts == [gop + 3]) and r.copied == 5 - len(starts)
    else:
        # (a cut that has no frames stored out of order at either end may still be copied)
        assert r.copied < 4


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv", "mov", "ts"])
def test_the_sound_is_in_step_without_edit_lists(source, on_cpu, tmp_path, ext):
    path = str(tmp_path / f"beep.{ext}")
    _ffmpeg("-i", source("closed").path, "-f", "lavfi", "-i",
            "aevalsrc='sin(6283*t)*(between(t,1.3,1.35)+between(t,2.1,2.15))':s=48000:d=4", "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac", path)
    info = probe(path)
    (tmp_path / "out").mkdir()
    r, done = run([clip(info, 24, 48), clip(info, 48, 72)], tmp_path / "out")      # (from 0.8 s and 1.6 s)
    assert done == (2, 0, False) and (ext == "ts" or r.copied == 2)
    for name in r.names:
        assert abs(beep_after_picture(str(tmp_path / "out" / name)) - 0.5) < 0.05, name


@needs_ffmpeg
def test_a_closed_hevc_is_copied_as_hvc1(source, on_cpu, tmp_path):
    encoder = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if " libx265 " not in encoder:
        pytest.skip("no libx265 in this ffmpeg")
    p = str(tmp_path / "v.mkv")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=3", "-c:v", "libx265", "-x265-params",
            "log-level=error:scenecut=0:keyint=30:min-keyint=30:open-gop=0", "-pix_fmt", "yuv420p", p)
    out = tmp_path / "out"
    out.mkdir()
    r, done = run([clip(probe(p), 30, 60)], out)
    assert done == (1, 0, False) and r.copied == 1 and files(out) == ["a_0001.mp4"]
    assert tracks(str(out / "a_0001.mp4")) == ["hevc,video,hvc1"]
    assert everything(str(out / "a_0001.mp4")) == pictures(p)[30:60]


@needs_ffmpeg
def test_only_picture_and_sound_come_along(source, on_cpu, tmp_path):
    """Subtitles, chapters, a second sound track, a cover picture and a time code stay out, copied or encoded."""
    from PIL import Image
    info = source("closed")
    Image.new("RGB", (64, 64), "red").save(tmp_path / "c.png")
    (tmp_path / "s.srt").write_text("1\n00:00:00,000 --> 00:00:03,000\nHello\n")
    (tmp_path / "m.txt").write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=One\n")
    src = str(tmp_path / "full.mp4")
    _ffmpeg("-i", info.path, "-i", str(tmp_path / "c.png"), "-i", str(tmp_path / "s.srt"), "-i",
            str(tmp_path / "m.txt"), "-map", "0:v", "-map", "0:a", "-map", "0:a", "-map", "2:s", "-map", "1:v",
            "-map_metadata", "3",
            "-map_chapters", "3", "-c", "copy", "-c:s", "mov_text", "-disposition:v:1", "attached_pic",
            "-timecode", "01:00:00:00", src)
    assert len(tracks(src)) >= 6
    out = tmp_path / "out"
    out.mkdir()
    full, ref = probe(src), pictures(info.path)
    r, done = run([clip(full, 24, 48), clip(full, 25, 48)], out)
    assert done == (2, 0, False) and r.copied == 1, r.first_failure
    for name, a in (("a_0001.mp4", 24), ("a_0002.mp4", 25)):
        got = tracks(str(out / name))
        assert [t.split(",")[1] for t in got] == ["video", "audio"], got
        assert everything(str(out / name)) == ref[a:48]


@needs_ffmpeg
def test_frames_hidden_at_the_start_of_the_source_stay_out(source, on_cpu, tmp_path):
    """A clip that a phone trimmed: the frames before its start are in the file, hidden by the edit list."""
    info = source("closed")
    data = bytearray(open(info.path, "rb").read())
    # move the video track's edit 5 frames on
    i = data.index(b"elst")
    scale = int.from_bytes(data[(m := data.index(b"mdhd")) + 16:m + 20], "big")
    movie = int.from_bytes(data[(m := data.index(b"mvhd")) + 16:m + 20], "big")
    dur, at = (int.from_bytes(data[i + k:i + k + 4], "big") for k in (12, 16))
    data[i + 12:i + 16] = (dur - 5 * movie // 30).to_bytes(4, "big")
    data[i + 16:i + 20] = (at + 5 * scale // 30).to_bytes(4, "big")
    p = str(tmp_path / "trimmed.mp4")
    with open(p, "wb") as f:
        f.write(data)
    trimmed = probe(p)
    ref = pictures(p)
    assert ref == pictures(info.path)[5:]
    out = tmp_path / "out"
    out.mkdir()
    e = ClipEntry(trimmed.start_time, trimmed.keyframes[1])
    r, done = run([DatasetItem(trimmed, e, ""), clip(trimmed, 3, 30), clip(trimmed, 19, 43)], out)
    assert done == (3, 0, False) and r.copied == 1       # (the last one: it starts and ends on shown keyframes)
    for n, (a, b) in enumerate(((0, 19), (3, 30), (19, 43)), 1):
        assert everything(str(out / f"a_{n:04d}.mp4")) == ref[a:b], (a, b)


@needs_ffmpeg
def test_a_copy_that_goes_wrong_is_encoded(source, on_cpu, tmp_path, monkeypatch):
    info, ref = source("closed"), pictures(source("closed").path)
    real, how = dataset.copy_command, []

    def broken(info, e, s, partial):
        cmd = real(info, e, s, partial)
        kind = "refused" if not how else "long"
        how.append(kind)
        if kind == "refused":
            return cmd[:-1] + ["-c:v", "nonsense", cmd[-1]]
        return [f"{float(x) + 0.8:.6f}" if cmd[i - 1] == "-t" else x for i, x in enumerate(cmd)]
    monkeypatch.setattr(dataset, "copy_command", broken)
    r, done = run([clip(info, 24, 48), clip(info, 24, 48)], tmp_path)
    assert done == (2, 0, False) and how == ["refused", "long"] and r.copied == 0
    assert [s.audio for _, s in on_cpu] == ["aac", "copy"]     # (the sound could be what was refused)
    assert files(tmp_path) == ["a_0001.mp4", "a_0002.mp4"]
    for name in files(tmp_path):
        assert everything(str(tmp_path / name)) == ref[24:48]


@needs_ffmpeg
def test_the_check_sees_hidden_and_missing_frames(source, tmp_path):
    info = source("closed")
    whole = str(tmp_path / "x.mp4")
    e = ClipEntry(info.keyframes[1], info.keyframes[2])
    _ffmpeg(*dataset.copy_command(info, e, ExportSettings(mode="lossless"), whole)[1:])
    assert copy_is_clean(whole, info, e)
    times, seen, key, wait = mp4edit.shown_times(whole)
    assert len(times) == 24 and seen.all() and key and wait - times.min() < 0.05 and times[0] == times.min()
    assert np.allclose(np.diff(np.sort(times)), 1 / 30, atol=1e-3)
    assert not copy_is_clean(whole, info, ClipEntry(e.start, info.keyframes[3]))
    assert not copy_is_clean(whole, info, ClipEntry(e.start, e.end, out_fps="30", out_frames=25))
    assert copy_is_clean(whole, info, ClipEntry(e.start, e.end, out_fps="30", out_frames=24))
    data = bytearray(open(whole, "rb").read())
    i = data.index(b"elst") + 12 * int.from_bytes(data[data.index(b"elst") + 8:][:4], "big")    # (its last entry)
    data[i:i + 4] = (int.from_bytes(data[i:i + 4], "big") // 2).to_bytes(4, "big")
    with open(whole, "wb") as f:
        f.write(data)
    assert 10 <= mp4edit.shown_times(whole)[1].sum() <= 14 and not copy_is_clean(whole, info, e)
    with open(whole, "wb") as f:
        f.write(b"nonsense")
    assert not copy_is_clean(whole, info, e)


@needs_ffmpeg
def test_the_clips_own_settings_and_exact_counts(source, on_cpu, tmp_path):
    info = source("closed")
    a = info.start_time
    items = [DatasetItem(info, ClipEntry(a + 1.0, a + 1.0 + 17 / 24, out_fps="24", out_frames=17), "one"),
             DatasetItem(info, ClipEntry(a + 0.5, a + 1.5, crop=(10, 20, 64, 48)), "two"),
             DatasetItem(info, ClipEntry(info.keyframes[1], info.keyframes[2], out_fps="30", out_frames=24), "")]
    r, done = run(items, tmp_path, base=ExportSettings(fps="25", audio="none"))
    assert done == (3, 0, False) and r.warned == 0
    assert len(everything(str(tmp_path / "a_0001.mp4"))) == 17 and len(everything(str(tmp_path / "a_0003.mp4"))) == 24
    two = probe(str(tmp_path / "a_0002.mp4"))
    assert (two.width, two.height, two.rate) == (64, 48, "25/1")
    assert not any(probe(str(tmp_path / f"a_{n:04d}.mp4")).has_audio for n in (1, 2, 3))    # (Quick export's choice)
    assert r.copied == 1 and files(tmp_path) == ["a_0001.mp4", "a_0001.txt", "a_0002.mp4", "a_0002.txt", "a_0003.mp4"]


@needs_ffmpeg
def test_a_repaired_clip_goes_the_piped_way(source, on_cpu, tmp_path):
    pytest.importorskip("cv2")
    from simplecut.repair.core.params import Corrections
    from simplecut.repair.pipeline import RepairSettings
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 4.0
    info = source("closed")
    items = [clip(info, 10, 40, "fixed", repair=RepairSettings(c, 0, False)) for _ in range(2)]
    r, done = run(items, tmp_path)
    assert done == (2, 0, False), r.first_failure
    assert files(tmp_path) == ["a_0001.mp4", "a_0001.txt", "a_0002.mp4", "a_0002.txt"]
    assert len(everything(str(tmp_path / "a_0002.mp4"))) == 30 and len(tracks(str(tmp_path / "a_0001.mp4"))) == 2


@needs_ffmpeg
def test_a_count_that_is_off_is_told(source, on_cpu, tmp_path):
    info = source("closed")
    e = ClipEntry(info.end_time - 0.5, info.end_time + 0.5, out_fps="24", out_frames=24)
    r, done = run([DatasetItem(info, e, "")], tmp_path)
    assert done == (1, 0, False) and r.warned == 1
    assert r.first_warning.startswith("a_0001.mp4: The clip has ") and "instead of 24" in r.first_warning


@needs_ffmpeg
def test_nothing_in_the_folder_is_lost(source, on_cpu, tmp_path):
    """Files that are there decide the first number; one that turns up meanwhile moves the clip to the next."""
    info = source("closed")
    mine = {"A_0003.PNG": b"picture", "a_0001.txt": b"old caption", "b_0009.mp4": b"other"}
    for name, data in mine.items():
        (tmp_path / name).write_bytes(data)

    def during(r, name, n):
        if n == 1:
            assert name == "a_0004.mp4" and "a_0004.mp4.partial" in files(tmp_path)
            assert not any(x.endswith((".mp4", ".txt")) for x in files(tmp_path) if x not in mine)
            mine["a_0004.txt"] = b"someone else's"
        else:
            mine["a_0006.MP4"] = b"faster"
        for name, data in mine.items():
            (tmp_path / name).write_bytes(data)
    r, done = run([clip(info, 24, 48, "one"), clip(info, 0, 24, "two")], tmp_path, during=during)
    assert done == (2, 0, False) and r.names == ["a_0005.mp4", "a_0007.mp4"]
    assert files(tmp_path) == sorted([*mine, "a_0005.mp4", "a_0005.txt", "a_0007.mp4", "a_0007.txt"])
    assert all((tmp_path / name).read_bytes() == data for name, data in mine.items())
    assert (tmp_path / "a_0007.txt").read_text() == "two"


@needs_ffmpeg
def test_a_name_taken_at_the_last_moment(source, on_cpu, tmp_path, monkeypatch):
    info, real, tries = source("closed"), dataset.rename_new, []

    def rename(src, dst):
        tries.append(os.path.basename(dst))
        if len(tries) == 1:
            with open(dst, "wb") as f:
                f.write(b"theirs")
        real(src, dst)
    monkeypatch.setattr(dataset, "rename_new", rename)
    r, done = run([clip(info, 24, 48, "text")], tmp_path)
    assert done == (1, 0, False) and tries == ["a_0001.mp4", "a_0002.mp4"]
    assert files(tmp_path) == ["a_0001.mp4", "a_0002.mp4", "a_0002.txt"]
    assert (tmp_path / "a_0001.mp4").read_bytes() == b"theirs"


def test_a_file_that_the_listing_does_not_show(tmp_path, monkeypatch):
    """(The listing of a network folder can be older than a file in it.)"""
    for n in (1, 2):
        (tmp_path / f"a_{n:04d}.mp4.partial").write_bytes(b"x")
    r = DatasetRun([], str(tmp_path), "a", SAME_RATE, False)
    monkeypatch.setattr(r, "_job_for", lambda *a: None)
    monkeypatch.setattr(dataset.os, "listdir", lambda d: [])
    assert r._begin(DatasetItem(info_of(), ClipEntry(1.0, 2.0), ""))[0] == "a_0003.mp4"


@needs_ffmpeg
def test_a_failed_clip_leaves_nothing_and_the_rest_go_on(source, on_cpu, tmp_path, monkeypatch):
    info = source("closed")
    real, n = dataset._write_caption, []

    def write(path, text):
        n.append(path)
        if len(n) == 1:
            raise OSError("the disk is full")
        real(path, text)
    monkeypatch.setattr(dataset, "_write_caption", write)
    past = ClipEntry(info.end_time + 5, info.end_time + 6)       # (no picture there)
    r, done = run([clip(info, 24, 48, "one"), DatasetItem(info, past, "two"), clip(info, 0, 24, "three")], tmp_path)
    assert done == (1, 2, False) and r.first_failure == "the disk is full"
    assert files(tmp_path) == ["a_0001.mp4", "a_0001.txt"] and (tmp_path / "a_0001.txt").read_text() == "three"


@needs_ffmpeg
def test_a_source_that_changes_during_the_run(source, on_cpu, tmp_path):
    import shutil
    src = str(tmp_path / "v.mp4")
    shutil.copy(source("closed").path, src)
    info = probe(src)
    out = tmp_path / "out"
    out.mkdir()

    def during(r, name, n):
        os.utime(src, (1, 1))
    r, done = run([clip(info, 24, 48), clip(info, 0, 24)], out, during=during)
    assert done == (1, 1, False) and "changed or replaced" in r.first_failure and files(out) == ["a_0001.mp4"]


@needs_ffmpeg
def test_cancel_keeps_finished_clips_and_removes_the_rest(source, on_cpu, tmp_path):
    info = source("closed")
    # (Cancel comes when the second clip is announced, and stops its ffmpeg just after it has started)
    r, done = run([clip(info, 24, 48, "one"), clip(info, 1, 90, "two"), clip(info, 0, 24, "three")], tmp_path,
                  during=lambda r, name, n: QTimer.singleShot(0, r.cancel) if n == 2 else None)
    assert done == (1, 0, True) and files(tmp_path) == ["a_0001.mp4", "a_0001.txt"]


@needs_ffmpeg
def test_waiting_after_cancel_leaves_nothing_running(source, on_cpu, tmp_path):
    """As the window does when it closes: no event loop runs any more."""
    info, ended = source("closed"), []
    r = DatasetRun([clip(info, 1, 100, "x")] * 3, str(tmp_path), "a", SAME_RATE, True)
    r.finished.connect(lambda *a: ended.append(a))
    r.start()
    r.cancel()
    r.wait()
    assert ended == [(0, 0, True)] and files(tmp_path) == []


