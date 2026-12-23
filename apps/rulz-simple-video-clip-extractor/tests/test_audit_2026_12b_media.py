"""Damaged and untimed frames in the decoder, the end of the video, and keyframes in a variable frame rate.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import threading
from collections import deque
from types import SimpleNamespace

import av
import pytest

from test_core import APP, all_times, make_video  # noqa: F401 (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import _ffmpeg

from simplecut import scenes  # noqa: E402
from simplecut.decoder import Decoder  # noqa: E402
from simplecut.probe import KeyframeTimes, VideoInfo, have_ffmpeg, probe, probe_streams, scan_keyframes  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")


def _damaged(tmp_path, *numbers):
    """An all-keyframe video (so every other frame decodes) whose packets of these numbers are garbage."""
    path = make_video(str(tmp_path / "d.mp4"), n=20, gop=1)
    times = all_times(path)
    with av.open(path) as c:
        places = [(p.pos, p.size) for p in c.demux(video=0) if p.size]
    with open(path, "r+b") as f:
        for n in numbers:
            f.seek(places[n][0])
            f.write(b"\0" * places[n][1])
    with av.open(path) as c, pytest.raises(av.error.InvalidDataError):
        list(c.decode(video=0))
    return path, [t for n, t in enumerate(times) if n not in numbers]


@pytest.mark.parametrize("bad", [(0,), (8,), (18, 19)])
def test_a_damaged_packet_is_skipped(tmp_path, bad):
    path, good = _damaged(tmp_path, *bad)
    dec = Decoder(path)
    assert dec.seek(0.0).time == pytest.approx(good[0])
    seen = [dec.time]
    while dec.step_forward() is not None:
        seen.append(dec.time)
    assert seen == pytest.approx(good)
    for t in good[-2::-1]:
        assert dec.step_back().time == pytest.approx(t)
    for t in (good[12], good[3], good[-1]):
        assert dec.seek(t).time == pytest.approx(t)
    assert dec.seek_last(0.8).time == pytest.approx(good[-1])
    dec.close()
    assert list(scenes.scan(path).times) == pytest.approx(good)


def test_a_video_without_one_good_frame_shows_none(tmp_path):
    path, _ = _damaged(tmp_path, *range(20))
    dec = Decoder(path)
    assert dec.seek(0.0) is None and dec.next_time() is None      # (the app: "no video frame could be decoded")
    dec.close()


def _within(seconds, fn):
    """fn()'s result; fails instead of hanging when it doesn't come back."""
    got = []
    t = threading.Thread(target=lambda: got.append(fn()), daemon=True)
    t.start()
    t.join(seconds)
    assert got, "never came back"
    return got[0]


class _Untimed:
    """An open video that stores a time on every 5th frame only, from the 4th after a seek."""

    def __init__(self, container):
        self.real = container
        self.seek, self.close = container.seek, container.close

    def decode(self, stream):
        for n, f in enumerate(self.real.decode(stream)):
            if n % 5 != 3:
                f.pts = None
            yield f

    def demux(self, stream):
        for f in self.decode(stream):
            yield SimpleNamespace(decode=lambda f=f: [f])


def test_frames_without_a_time_neither_hang_nor_lose_it(tmp_path):
    path = make_video(str(tmp_path / "u.mp4"), n=40, gop=10)
    times = all_times(path)
    dec = Decoder(path)
    dec.container = _Untimed(dec.container)
    dec._ahead = _Bounded()      # (the old loop went round for ever; here it ends)
    assert _within(20, lambda: dec.seek(0.0)).time == pytest.approx(times[3])     # nothing before has a time
    seen = [dec.time]
    while dec.step_forward() is not None:
        seen.append(dec.time)
    assert seen == pytest.approx(times[3:])                      # ... and the ones between get theirs
    assert _within(20, lambda: dec.seek_last(1.6)).time == pytest.approx(times[-1])
    dec.close()


class _Bounded(deque):
    turns = 0

    def append(self, f):
        self.turns += 1
        assert self.turns < 1000, "endless loop"
        super().append(f)


def test_next_time_tells_the_next_frame_and_changes_nothing(tmp_path):
    path = make_video(str(tmp_path / "n.mp4"), n=30, gop=10)
    times = all_times(path)
    dec = Decoder(path)
    for i in (0, 12, 5, 28):
        dec.seek(times[i])
        cur, restarts = dec.current, dec.restarts
        assert dec.next_time() == dec.next_time() == pytest.approx(times[i + 1]) and dec.has_next()
        assert dec.current is cur and dec.restarts == restarts
        assert dec.step_forward().time == pytest.approx(times[i + 1])
        assert dec.step_back().time == pytest.approx(times[i])
        assert dec.next_time() == pytest.approx(times[i + 1])
    dec.seek_last(1.2)
    assert dec.next_time() is None and not dec.has_next() and dec.time == pytest.approx(times[-1])
    assert dec.step_back().time == pytest.approx(times[-2]) and dec.has_next()
    dec.close()


# ------------------------------------------------------------------ the end of the video
@needs_ffmpeg
@pytest.mark.parametrize("name, codec", [("m.mpg", ["mpeg1video", "-g", "15"]),
                                         ("m.avi", ["mpeg4", "-g", "15", "-bf", "2"])])
def test_the_end_is_past_the_last_frame(tmp_path, name, codec):
    path = str(tmp_path / name)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30", "-frames:v", "80", "-c:v", *codec, path)
    info = probe(path)
    assert info.last_pts == pytest.approx(max(all_times(path)), abs=1e-3)
    assert info.end_time == pytest.approx(info.last_pts + 1 / 30, abs=1e-3)


@needs_ffmpeg
def test_an_flv_ends_with_its_picture_and_not_its_sound(tmp_path):
    path = str(tmp_path / "long.flv")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=25:duration=2", "-f", "lavfi", "-i",
            "sine=sample_rate=44100:duration=3", "-c:v", "flv1", "-c:a", "libmp3lame", path)
    info = probe(path)
    assert info.end_time == pytest.approx(max(all_times(path)) + 0.04, abs=2e-3)
    assert info.audio_rate == 44100 and not info.mirrored


def _scanned(last_pts, jumps=False, **kw):
    info = VideoInfo(path="x", fps=25.0, **kw)
    found = KeyframeTimes()
    found.last_pts, found.clock_jumps = last_pts, jumps
    info.set_keyframes([0.0], found)
    return info.duration


def test_only_a_wrong_end_is_corrected():
    assert _scanned(3.96, duration=4.12) == 4.12            # a last frame that is shown longer
    assert _scanned(3.96, duration=3.98) == 3.98            # ... or shorter
    assert _scanned(3.96, duration=3.96) == pytest.approx(4.0)
    assert _scanned(5.46, duration=3.9, start_time=1.5) == pytest.approx(4.0)
    assert _scanned(3.96, duration=4.5, duration_is_files=True) == pytest.approx(4.0)
    assert _scanned(99.0, duration=4.5, jumps=True) == 4.5  # joined recordings: the largest time isn't the last
    assert _scanned(None, duration=4.5, duration_is_files=True) == 4.5


# ------------------------------------------------------------------ keyframes
@needs_ffmpeg
def test_a_frame_after_a_keyframe_is_not_on_it_in_a_variable_frame_rate(tmp_path):
    path = str(tmp_path / "vfr.mp4")
    # bursts of 20 frames at 50 fps, then a pause: 10 to 15 frames a second on average
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=50", "-vf", "select='lt(mod(n,100),20)'",
            "-fps_mode", "passthrough", "-frames:v", "60", "-c:v", "mpeg4", "-g", "20", path)
    info, times = probe(path), all_times(path)
    assert info.fps < 25 and info.keyframes == pytest.approx([times[0], times[20], times[40]])
    for n, t in enumerate(times):
        assert info.is_keyframe_time(t) == (n % 20 == 0), n
    assert info.prev_keyframe(times[21]) == pytest.approx(times[20])
    assert info.next_keyframe(times[19]) == pytest.approx(times[20])


def test_a_steady_frame_rate_keeps_half_a_frame():
    info = VideoInfo(path="x", fps=60.0, keyframes=[1.0])
    assert info.keyframe_tolerance == pytest.approx(1 / 120)
    info.min_gap = 0.016                                    # (times rounded to a millisecond)
    assert info.keyframe_tolerance == pytest.approx(1 / 120)
    info.min_gap = 0.0005
    assert info.keyframe_tolerance == 0.001


def test_what_the_scan_notes_of_the_times(monkeypatch):
    from simplecut import probe as probemod
    listing = "0.0,0.0,K__\n0.3,0.1,___\n0.1,0.2,___\n0.1,0.25,___\n0.35,0.3,_D_\n"
    monkeypatch.setattr(probemod, "_run", lambda args, on_start=None: listing if args[0] == "ffprobe" else "")
    found = scan_keyframes("x")[1]
    assert found.last_pts == 0.3 and found.min_gap == pytest.approx(0.1)      # (a hidden frame doesn't count)
    found = scan_keyframes("x", avi="h264")[1]
    assert found.last_pts is None and found.min_gap is None


@needs_ffmpeg
def test_a_mirrored_picture_is_noticed(tmp_path):
    plain = make_video(str(tmp_path / "p.mp4"), n=5)
    flip, turned = str(tmp_path / "f.mp4"), str(tmp_path / "t.mp4")
    _ffmpeg("-display_hflip", "-i", plain, "-c", "copy", flip)
    _ffmpeg("-display_rotation", "90", "-i", plain, "-c", "copy", turned)
    assert [probe_streams(p).mirrored for p in (plain, flip, turned)] == [False, True, False]
