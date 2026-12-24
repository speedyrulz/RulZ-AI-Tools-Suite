"""The sound of a clip as a WAV (sound.py): exactly as long as the clip, and every sample where it is heard with the
picture, also with sound that starts late or early, stops, has gaps or changes on the way.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import subprocess
import time
import wave
from fractions import Fraction

import numpy as np
import pytest

from test_core import APP  # (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import _ffmpeg

from PySide6.QtCore import QTimer  # noqa: E402

from simplecut import sound  # noqa: E402
from simplecut.cliplist import ClipEntry  # noqa: E402
from simplecut.npzcache import Cancelled  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg, probe  # noqa: E402
from simplecut.sound import SoundItem, SoundRun, is_long, sound_length, wav_name, write_sound  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")
CHANNELS = {"mono": 1, "stereo": 2, "5.1": 6}
MPEG2 = ["-c:v", "mpeg2video", "-q:v", "3"]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """video(...): a test video of 30 fps with a tone that starts half a second into every second and lasts to its
    end. late: seconds the sound (negative: the picture) starts after the other."""
    folder, made = tmp_path_factory.mktemp("sound"), {}

    def get(ext="mp4", acodec="aac", rate=48000, ch="stereo", late=0.0, vcodec=("-c:v", "libx264"), seconds=5.0,
            sound_for=None, more=()):
        key = ext, acodec, rate, ch, late, tuple(vcodec), seconds, sound_for, tuple(more)
        if key not in made:
            path = str(folder / f"v{len(made)}.{ext}")
            tone = "if(lt(mod(t\\,1)\\,0.5)\\,0\\,0.8*sin(4000*PI*(mod(t\\,1)-0.5)))"
            _ffmpeg("-itsoffset", str(max(-late, 0)), "-f", "lavfi", "-i",
                    f"testsrc2=size=160x96:rate=30:duration={seconds}", "-itsoffset", str(max(late, 0)), "-f",
                    "lavfi", "-i",
                    f"aevalsrc='{'|'.join([tone] * CHANNELS[ch])}':s={rate}:d={sound_for or seconds}:c={ch}",
                    "-map", "0:v", "-map", "1:a", *vcodec, "-g", "30", "-pix_fmt", "yuv420p", "-c:a", acodec,
                    *(["-b:a", "192k"] if not acodec.startswith("pcm") else []), *more, path)
            made[key] = probe(path)
        return made[key]
    return get


def read(path):
    """(samples as (n, channels), rate)"""
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())
        assert len(x) == w.getnframes()
        assert os.path.getsize(path) == 44 + x.size * 2
        return x, w.getframerate()


def tones(x, rate, channel=0):
    """Where a tone starts after silence (seconds)."""
    loud = np.flatnonzero(np.abs(x[:, channel].astype(int)) > 0.25 * 32768)
    if not len(loud):
        return []
    first = np.r_[True, np.diff(loud) > 0.2 * rate]
    return [float(i) / rate for i in loud[first] if i > 0.02 * rate]


def write(info, frame, length, folder, **kw):
    """(samples, rate, whether there was any sound) of `length` seconds from a frame on."""
    out = str(folder / "o.wav")
    first = info.keyframes[0] if sound.made_up_lag(info) else info.start_time
    any_sound = write_sound(info, first + frame * info.frame_duration, Fraction(length), out, **kw)
    return (*read(out), any_sound)


def check(got, frame, length, rate, late=0.0, within=0.002, off=0.0):
    x, r, any_sound = got
    assert r == rate and len(x) == round(Fraction(length) * rate) and any_sound
    at = [k + 0.5 + late + off - frame / 30 for k in range(-1, 9)]
    want = [t for t in at if 0.03 < t < length - 0.03 and t > late - frame / 30]
    for ch in range(x.shape[1]):
        if x.shape[1] == 6 and ch == 3:
            continue        # (the bass channel of 5.1 can't hold this tone)
        found = [t for t in tones(x, r, ch) if t < length - 0.03]
        assert len(found) == len(want) and np.allclose(found, want, rtol=0, atol=within), (ch, found, want)


# ------------------------------------------------------------------ where the sound is
CASES = {
    "mp4": {}, "mp4 44.1 mono": dict(rate=44100, ch="mono"), "mp4 5.1": dict(ch="5.1"),
    "mov pcm": dict(ext="mov", acodec="pcm_s24le"), "mkv": dict(ext="mkv"), "mkv late": dict(ext="mkv", late=0.4),
    "mkv ac3 5.1": dict(ext="mkv", acodec="ac3", ch="5.1"), "ts": dict(ext="ts"), "ts early": dict(ext="ts", late=-0.3),
    "ts late": dict(ext="ts", late=0.3), "mpg": dict(ext="mpg", acodec="mp2", vcodec=MPEG2),
    "mpg late": dict(ext="mpg", acodec="mp2", vcodec=MPEG2, late=0.4),
    "vob": dict(ext="vob", acodec="ac3", vcodec=MPEG2), "flv": dict(ext="flv", rate=44100),
    "avi pcm": dict(ext="avi", acodec="pcm_s16le", vcodec=["-c:v", "mpeg4"]),
    "h264 avi pcm": dict(ext="avi", acodec="pcm_s16le", vcodec=["-c:v", "libx264", "-bf", "0"]),
}


@needs_ffmpeg
@pytest.mark.parametrize("case", CASES)
def test_every_sample_is_where_it_is_heard(video, tmp_path, case):
    kw = CASES[case]
    info = video(**kw)
    late = kw.get("late", 0.0)
    if late < 0:        # (the first frame is the zero of frame numbers: the sound was running already)
        late = late % 1
    for frame, length in ((0, 1.5), (1, 1.5), (37, 1.4), (75, Fraction(17, 24)), (100, 1.25)):
        got = write(info, frame, length, tmp_path)
        assert got[0].shape[1] == CHANNELS[kw.get("ch", "stereo")]
        check(got, frame, length, kw.get("rate", 48000), late - (1 if kw.get("late", 0) < 0 else 0))


@needs_ffmpeg
def test_mp3_in_an_avi_is_as_late_as_players_have_it(video, tmp_path):
    """The MP3 encoder's delay (1105 samples, 23 ms) is part of the sound there: an AVI has no field that tells."""
    info = video(ext="avi", acodec="libmp3lame", vcodec=["-c:v", "mpeg4"])
    for frame in (0, 37, 100):
        check(write(info, frame, 1.4, tmp_path), frame, 1.4, 48000, off=1105 / 48000)


@needs_ffmpeg
def test_two_clips_in_a_row_make_one(video, tmp_path):
    info = video(ext="mkv", acodec="pcm_s16le")
    parts = [write(info, a, Fraction(n, 30), tmp_path)[0] for a, n in ((10, 25), (35, 40), (10, 65))]
    assert np.array_equal(np.concatenate(parts[:2]), parts[2])


@needs_ffmpeg
def test_the_samples_are_the_sources_own(video, tmp_path):
    info = video(ext="mov", acodec="pcm_s16le", rate=44100, ch="mono")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", info.path, "-f", "s16le", "-"], capture_output=True).stdout
    whole = np.frombuffer(raw, "<i2")
    x, rate, _ = write(info, 45, 1, tmp_path)
    assert np.array_equal(x[:, 0], whole[round(1.5 * rate):][:rate])


class Piece:
    """As much of a decoded frame as _settled looks at: 1024 samples at 48 kHz."""
    samples, sample_rate = 1024, 48000


def test_which_jumps_in_the_times_are_gaps():
    d = 1024 / 48000

    def settle(times):
        return [round(t / d, 3) for t, _ in sound._settled((t * d, Piece) for t in times)]
    line = list(range(40))
    assert settle(line) == line
    assert settle([5, 5]) == [4, 5] and settle([]) == [] and settle([3]) == [3]
    for stray in (7, 0):
        times = list(line)
        times[stray] = stray + 1                       # two frames with the time of the second one
        assert settle(times) == line
    gap = line[:10] + [t + 3 for t in line[10:]]       # three frames were lost
    assert settle(gap) == gap
    slow = [t - 0.09 * (t % 17) for t in line]         # the times run at another rate and are put right now and then
    assert settle(slow) == line
    waver = [t + 0.2 * (-1) ** t for t in line]
    assert max(abs(a - b - 0.2) for a, b in zip(settle(waver), line)) < 0.001


# ------------------------------------------------------------------ sound that isn't there
@needs_ffmpeg
def test_a_gap_in_the_sound_is_silence(video, tmp_path):
    src, p = video(ext="mkv"), str(tmp_path / "gap.mkv")
    _ffmpeg("-i", src.path, "-c", "copy", "-bsf:a", "noise=amount=0:drop='between(pts*tb,1.2,1.9)'", p)
    info = probe(p)
    x, rate, any_sound = write(info, 30, 2, tmp_path)
    assert any_sound and len(x) == 2 * rate
    assert not x[int(0.26 * rate):int(0.86 * rate)].any()
    assert [round(t, 2) for t in tones(x, rate)][-1] == 1.5       # (what follows is in its place)
    x, rate, any_sound = write(info, 39, 0.4, tmp_path)           # all of it in the gap
    assert not any_sound and len(x) == round(0.4 * rate) and not x.any()


@needs_ffmpeg
def test_sound_shorter_than_the_clip(video, tmp_path):
    info = video(ext="mkv", sound_for=2.0)
    x, rate, any_sound = write(info, 40, 2, tmp_path)
    assert any_sound and len(x) == 2 * rate and np.abs(x[int(0.3 * rate):int(0.6 * rate)]).max() > 8000
    assert not x[int(0.75 * rate):].any()
    x, rate, any_sound = write(info, 90, 1.5, tmp_path)           # after its end
    assert (len(x), rate, x.shape[1], any_sound) == (72000, 48000, 2, False) and not x.any()


@needs_ffmpeg
def test_before_late_sound_there_is_silence(video, tmp_path):
    info = video(ext="mkv", late=0.4)
    x, rate, any_sound = write(info, 0, Fraction(1, 3), tmp_path)
    assert not any_sound and len(x) == 16000 and not x.any()


@needs_ffmpeg
def test_a_sound_that_changes_on_the_way(video, tmp_path):
    """Two broadcasts in one TS, of different rates and channels: the file has those of its first sound. (ffmpeg's
    reader only knows the times of the second one's sound to about one AAC frame.) Nothing in it is broken up."""
    a = video(ext="ts", seconds=2.0)
    b = video(ext="ts", seconds=2.0, rate=44100, ch="mono", more=("-output_ts_offset", "2"))
    p = str(tmp_path / "both.ts")
    with open(p, "wb") as f:
        for part in (a, b):
            f.write(open(part.path, "rb").read())
    info = probe(p)
    x, rate, _ = write(info, 30, 2, tmp_path)
    assert (rate, x.shape) == (48000, (96000, 2))
    # (the second one's picture starts 1.4 s after In)
    second = b.start_time - a.start_time - 1 + 0.5
    assert np.allclose(tones(x, rate), [0.5, second], rtol=0, atol=0.03)
    loud = np.abs(x[round((second + 0.05) * rate):round((x_end := second + 0.45) * rate), 0].astype(int))
    assert x_end < 2 and loud[:len(loud) // 24 * 24].reshape(-1, 24).max(1).min() > 15000     # (no hole in the tone)
    x, rate, _ = write(info, 75, 1, tmp_path)
    assert (rate, x.shape) == (44100, (44100, 1))


@needs_ffmpeg
def test_far_into_a_long_file(video, tmp_path):
    info = video(ext="mkv", seconds=90.0)
    read_, real = [], sound._time
    try:
        sound._time = lambda p: read_.append(1) or real(p)
        check(write(info, 80 * 30, 1.4, tmp_path), 0, 1.4, 48000)
    finally:
        sound._time = real
    assert len(read_) < 500          # (it isn't read from its start: that would be some 2400 picture packets)


def test_a_file_with_no_readable_sound(tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"nonsense")
    with pytest.raises(Exception):
        write_sound(VideoInfo(path=str(p), fps=30, duration=1), 0.0, Fraction(1), str(tmp_path / "o.wav"))


@needs_ffmpeg
def test_cancel_and_progress(video, tmp_path):
    info, seen = video(), []
    write(info, 0, 3, tmp_path, progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0 and len(seen) > 10
    with pytest.raises(Cancelled):
        write(info, 0, 3, tmp_path, cancelled=lambda: True)


# ------------------------------------------------------------------ how long, and its name
def test_the_length_is_the_clips():
    assert sound_length(ClipEntry(0.0, 1.5)) == Fraction(3, 2)
    assert sound_length(ClipEntry(0.0, 5.0, out_fps="24", out_frames=121)) == Fraction(121, 24)
    assert sound_length(ClipEntry(0.0, 5.0, out_fps="24000/1001", out_frames=24)) == Fraction(1001, 1000)
    assert not is_long(ClipEntry(0.0, 15.0833)) and not is_long(ClipEntry(0, 16, out_fps="24", out_frames=362))
    assert is_long(ClipEntry(0.0, 15.09)) and is_long(ClipEntry(0, 16, out_fps="24", out_frames=363))


def test_the_name_is_the_clips():
    info = VideoInfo(path="rec.mp4", fps=25.0, duration=60.0)
    assert wav_name(info, ClipEntry(2.0, 7.5)) == "rec_clip_2_00-7_50.wav"


# ------------------------------------------------------------------ the run
def run(items, folder, during=None):
    r, ended = SoundRun(items, str(folder)), []
    r.finished.connect(lambda *a: ended.append(a))
    if during is not None:
        r.clip_started.connect(lambda name, n, total: during(r, name, n))
    r.start()
    end = time.time() + 60
    while not ended and time.time() < end:
        APP.processEvents()
        time.sleep(0.002)
    assert ended, "the run did not end"
    return r, ended[0]


@needs_ffmpeg
def test_a_run_writes_a_file_for_each_clip(video, tmp_path):
    info = video(ext="mkv", sound_for=2.0)
    items = [SoundItem(info, ClipEntry(a, a + 1.0)) for a in (0.0, 3.0, 0.0)]
    r, done = run(items, tmp_path)
    assert done == (3, 0, False) and (r.silent, r.long) == (1, 0)
    first = wav_name(info, items[0].entry)
    assert r.names == [first, wav_name(info, items[1].entry), first[:-4] + "_1.wav"]
    assert sorted(os.listdir(tmp_path)) == sorted(r.names)
    assert all(len(read(tmp_path / n)[0]) == 48000 for n in r.names)


@needs_ffmpeg
def test_a_file_that_is_there_stays(video, tmp_path):
    info, e = video(), ClipEntry(0.0, 1.0)
    name = wav_name(info, e)
    mine = {name: b"mine"}
    (tmp_path / name).write_bytes(b"mine")

    def during(r, shown, n):       # (another program takes the name while it is written)
        assert shown == name[:-4] + "_1.wav" and shown + ".partial" in os.listdir(tmp_path)
        mine[shown] = b"theirs"
        (tmp_path / shown).write_bytes(b"theirs")
    r, done = run([SoundItem(info, e)], tmp_path, during)
    assert done == (1, 0, False) and r.names == [name[:-4] + "_2.wav"]
    assert sorted(os.listdir(tmp_path)) == sorted([*mine, *r.names])
    assert all((tmp_path / n).read_bytes() == data for n, data in mine.items())


@needs_ffmpeg
def test_a_failed_and_a_cancelled_one_leave_nothing(video, tmp_path, monkeypatch):
    info = video()
    out = tmp_path / "out"
    out.mkdir()
    real, calls = sound.write_sound, []

    def write_(*a):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("the disk is full")
        return real(*a)
    monkeypatch.setattr(sound, "write_sound", write_)
    e = ClipEntry(0.0, 1.0)
    r, done = run([SoundItem(info, e)] * 2, out)
    assert done == (1, 1, False) and r.first_failure == "The sound could not be saved: the disk is full"
    assert os.listdir(out) == r.names

    def slow(info, start, length, path, progress, cancelled):
        with open(path, "wb"):
            while not cancelled():
                time.sleep(0.002)
        raise Cancelled
    monkeypatch.setattr(sound, "write_sound", slow)
    r, done = run([SoundItem(info, e)] * 2, out, lambda r, name, n: QTimer.singleShot(20, r.cancel))
    assert done == (0, 0, True) and len(os.listdir(out)) == 1
    r, ended = SoundRun([SoundItem(info, e)] * 2, str(out)), []      # as the window does when it closes
    r.finished.connect(lambda *a: ended.append(a))
    r.start()
    r.cancel()
    r.wait()
    assert ended == [(0, 0, True)] and len(os.listdir(out)) == 1
