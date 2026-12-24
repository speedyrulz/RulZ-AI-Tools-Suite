"""What Fill with clips can leave out: black, fades next to it and silence, found in made-up and in real reads; how
that is taken out of the ranges (checked against a frame-by-frame version); and how the brightness is stored.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import math
import os
import random
import shutil
import subprocess
import time

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from simplecut import npzcache, scenes  # noqa: E402
from simplecut.fill import Planner, tile  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402
from simplecut.scenes import SceneScores  # noqa: E402
from simplecut.skip import (BLACK, BLACK_LIMIT, SILENCE, Stretches, black_stretches, left_out_text, minus,  # noqa: E402
                            silent_stretches, union)
from simplecut.waveform import RATE, Envelope  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg / ffprobe not on PATH")
BOTH = frozenset((BLACK, SILENCE))


@pytest.fixture(autouse=True)
def empty_store():
    shutil.rmtree(scenes.scores_dir(), ignore_errors=True)
    yield
    shutil.rmtree(scenes.scores_dir(), ignore_errors=True)


# ------------------------------------------------------------------ black and faded
def brightness(mean, fps=30.0, bright=None, times=None) -> SceneScores:
    mean = np.asarray(mean, np.float32)
    n = len(mean)
    none = np.zeros(n, np.float32)
    return SceneScores(np.arange(n) / fps if times is None else np.asarray(times, float), none, none, mean,
                       np.minimum(mean * 2, 100) if bright is None else np.asarray(bright, np.float32))


def black_frames(mean, fps=30.0, **k):
    """The stretches as (first, end) frame numbers."""
    return [(round(a * fps), round(b * fps)) for a, b in black_stretches(brightness(mean, fps, **k))]


def ramp(n, level):
    """The n frames of a fade up to a level that is reached on the frame after them."""
    return [level * i / n for i in range(n)]


def test_black_is_a_run_of_at_least_two_dark_frames():
    scene = [40.0] * 60
    assert black_frames(scene) == []
    assert black_frames(scene + [0] + scene) == []                  # one black frame is left alone
    assert black_frames(scene + [0, 0] + scene) == [(60, 62)]
    assert black_frames([0] * 30 + scene + [0] * 10) == [(0, 30), (90, 100)]
    assert black_frames([0] * 9) == [(0, 9)]
    assert black_frames([]) == []


def test_one_black_frame_at_an_end_or_with_a_fade_counts():
    scene, down = [40.0] * 60, ramp(15, 40.0)[::-1]                 # (15 frames, the last one black)
    assert black_frames([0] + scene) == [(0, 1)] and black_frames(scene + [0]) == [(60, 61)]
    ((a, b),) = black_frames(scene + down)
    assert 59 <= a <= 61 and b == 75
    ((a, b),) = black_frames(down[::-1] + scene)
    assert a == 0 and 14 <= b <= 17
    ((a, b),) = black_frames(scene + down + down[-2::-1] + scene)   # (down and up again, without a stop)
    assert 59 <= a <= 61 and 88 <= b <= 91
    # one that noise lifts out of the black doesn't cut the fade in two
    ((a, b),) = black_frames([0] * 10 + [4.2, 3.5] + ramp(30, 40.0)[4:] + scene)
    assert a == 0 and 36 <= b <= 40


@needs_ffmpeg
@pytest.mark.parametrize("noise", ["", ",noise=alls=20:allf=t"])
def test_fades_at_both_ends_of_a_real_video(tmp_path, noise):
    p = tmp_path / "v.mp4"
    make(p, f"testsrc2=size=320x180:rate=24:duration=8,format=yuv420p{noise},fade=in:0:12,fade=out:180:12")
    (a, b), (c, d) = found(p, 24)
    assert a == 0 and 10 <= b <= 16 and 176 <= c <= 182 and d == 192


def test_a_dark_picture_with_a_bright_spot_is_not_black():
    n = 60
    assert black_frames([0.3] * n, bright=[60] * n) == []
    assert black_frames([0.3] * n, bright=[BLACK_LIMIT + 0.1] * n) == []
    assert black_frames([5] * n, bright=[BLACK_LIMIT] * n) == [(0, n)]


def test_brightness_that_is_not_known_gives_nothing():
    t = np.arange(50) / 30
    z = np.zeros(50, np.float32)
    assert black_stretches(SceneScores(t, z, z)) == []


@pytest.mark.parametrize("fps", [24, 30, 60])
@pytest.mark.parametrize("seconds", [0.1, 0.5, 1.0, 2.5])
@pytest.mark.parametrize("level", [3.0, 45.0])
def test_a_fade_is_left_out_until_it_has_settled(fps, seconds, level):
    n = round(fps * seconds)
    scene = [level] * (4 * fps)
    up = ramp(n, level)
    rng = np.random.default_rng(1)
    mean = np.array([0] * 20 + up + scene + up[::-1] + [0] * 20)
    mean[mean > 0] += rng.normal(0, 0.01, int((mean > 0).sum()))
    (a, b), (c, d) = black_frames(mean, fps, bright=mean * 60 / level)     # (3: a dark scene with a few lights)
    end = 20 + n + len(scene)
    assert a == 0 and d == len(mean)
    assert 20 + n - 1 <= b <= 20 + n + 2 and end - 2 <= c <= end + 1


@pytest.mark.parametrize("shape", [lambda x: (1 - math.cos(math.pi * x)) / 2, lambda x: x ** (1 / 2.2),
                                   lambda x: x ** 2, lambda x: math.floor(x * 12) / 12])
def test_fades_of_other_shapes(shape):
    """Eased, linear in light, slow to start, and in steps of several frames (made at a lower rate)."""
    n, level = 60, 50.0
    mean = [0] * 30 + [level * shape(i / n) for i in range(n)] + [level] * 200
    ((a, b),) = black_frames(mean, 60)
    assert a == 0 and mean[b] >= 0.95 * level and b <= 30 + n + 2


def test_a_scene_that_starts_with_a_hard_cut_loses_no_frame():
    rng = np.random.default_rng(2)
    for level in (4.0, 12.0, 50.0):
        steady = level + rng.normal(0, level * 0.01, 300)
        assert black_frames([0] * 30 + steady.tolist(), bright=[0] * 30 + [60] * 300) == [(0, 30)]
        slowly = level * (1 + np.arange(300) / 300)      # it gets twice as bright in 10 s
        assert black_frames([0] * 30 + slowly.tolist(), bright=[0] * 30 + [60] * 300) == [(0, 30)]
        quickly = level * (1 + np.arange(300) / 30)      # (a sunrise in a time lapse: still no fade)
        assert black_frames([0] * 30 + quickly.tolist(), bright=[0] * 30 + [60] * 300) == [(0, 30)]


def test_a_fade_stops_at_the_plateau():
    up = ramp(30, 30.0)
    later = [30 + 0.05 * i for i in range(600)]          # brightens slowly by itself after the fade
    ((a, b),) = black_frames([0] * 10 + up + later)
    assert a == 0 and 39 <= b <= 44
    ((a, b),) = black_frames([0] * 10 + up + [30.0] * 60 + [30 + x for x in ramp(60, 40.0)] + [70.0] * 60)
    assert (a, b) == (0, 40)


def test_at_most_three_seconds_of_a_fade():
    for fps in (25, 60):
        mean = [0] * 10 + ramp(10 * fps, 60.0)
        s = brightness(mean, fps, bright=[0] * 11 + [50] * (len(mean) - 11))
        ((a, b),) = black_stretches(s)
        assert a == 0 and 2.8 <= b - 11 / fps <= 3.0 + 1e-6
        down = brightness(mean[::-1], fps, bright=([0] * 11 + [50] * (len(mean) - 11))[::-1])
        ((c, d),) = black_stretches(down)
        first_black = (len(mean) - 11) / fps
        assert 2.8 <= first_black - c <= 3.0 + 1e-6 and d == pytest.approx(len(mean) / fps)


def test_black_that_is_stored_brighter():
    """16 of 255 that nothing says is black, with a fade out of it."""
    mean = [6.3] * 30 + [6.3 + x for x in ramp(30, 30.0)] + [36.3] * 90
    ((a, b),) = black_frames(mean, bright=[6.6] * 31 + [40] * 119)
    assert a == 0 and 59 <= b <= 61


def test_the_last_frame_is_black_until_the_end():
    assert black_stretches(brightness([40] * 60 + [0] * 30), end=3.2) == [(2.0, 3.2)]
    assert black_stretches(brightness([40] * 60 + [0] * 30), end=2.5) == [(2.0, pytest.approx(3.0))]


def test_a_clock_that_steps_back_is_looked_at_in_parts():
    t = np.concatenate([np.arange(60) / 30, np.arange(60) / 30 + 0.5])
    mean = np.concatenate([[40] * 50, [0] * 10, [0] * 10, [40] * 50])
    out = black_stretches(brightness(mean, times=t))
    assert out == [(pytest.approx(0.5), pytest.approx(0.5 + 10 / 30)), (pytest.approx(50 / 30), pytest.approx(2.0))]


# ------------------------------------------------------------------ silence
def sound(*loud, start=0.0, end=20.0, level=0.3, peak=None) -> Envelope:
    """An envelope with these (from, to) seconds loud."""
    k0, k1 = round(start * RATE), round(end * RATE)
    rms = np.zeros(k1 - k0, np.float32)
    for a, b in loud:
        rms[round(a * RATE) - k0:round(b * RATE) - k0] = level
    return Envelope(k0, rms * 1.4 if peak is None else np.where(rms > 0, np.float32(peak), 0), rms)


def flat(pairs):
    return [x for p in pairs for x in p]


def test_silence_of_a_second_or_more_keeps_a_little_beside_the_sound():
    env = sound((2, 5), (5.9, 8), (9, 12), (15, 20))   # (pauses of 0.9, 1.0 and 3.0 s)
    assert flat(silent_stretches(env, 0, 20)) == pytest.approx([0, 1.95, 8.05, 8.95, 12.05, 14.95])


def test_time_without_a_sound_track_is_silent():
    env = sound((5, 9), start=5, end=9)
    assert flat(silent_stretches(env, 1, 20)) == pytest.approx([1, 4.95, 9.05, 20])
    assert silent_stretches(sound((0, 10), end=10), 0, 10.9) == []       # (0.9 s)
    assert flat(silent_stretches(sound((0, 10), end=10), 0, 11)) == pytest.approx([10.05, 11])
    assert silent_stretches(sound(end=0), 3, 8) == [(3, 8)]
    # sound outside the video says nothing about it
    assert flat(silent_stretches(sound((0, 3), (12, 20)), 3, 11.5)) == pytest.approx([3.05, 11.5])


def test_quiet_noise_is_silence_and_a_click_is_not():
    assert silent_stretches(sound((0, 20), level=0.003, peak=0.011), 0, 20) == [(0, 20)]
    assert silent_stretches(sound((0, 20), level=0.0034, peak=0.011), 0, 20) == []
    click = sound((10, 10.005), level=0.001, peak=0.05)
    assert flat(silent_stretches(click, 0, 20)) == pytest.approx([0, 9.95, 10.055, 20])


def test_the_pictures_clock_can_be_late():
    assert flat(silent_stretches(sound((0, 5), (8, 20)), 0.04, 20, lag=0.04)) == pytest.approx([5.09, 7.99])


# ------------------------------------------------------------------ taking them out
def test_union_and_minus():
    assert union([(5, 9), (1, 3), (3, 4), (6, 7), (20, 21)]) == [(1, 4), (5, 9), (20, 21)]
    gone = [(1, 4), (8, 12), (20, 30)]
    assert minus([(0, 10), (10, 20), (20, 25), (25, 40)], gone) == [[(0, 1), (4, 8)], [(12, 20)], [], [(30, 40)]]
    assert minus([(0, 10)], []) == [[(0, 10)]]


def brute(ranges, gone, length, gap, limit):
    """Every frame of every range tried as a start; and how many ranges have no room for a clip."""
    out = [any(a <= f < b for a, b in gone) for f in range(400)]
    starts, short = [], 0
    for first, end in ranges:
        mine, room = [], False
        for at in range(first, end - length + 1):
            if any(out[at:at + length]):
                continue
            room = True
            if (not mine or at >= mine[-1] + length + gap) and (not limit or len(mine) < limit):
                mine.append(at)
        starts += mine
        short += not room
    return starts, short


def test_clips_in_what_is_left_against_every_frame():
    rng = random.Random(4)
    for _ in range(3000):
        ranges, at = [], rng.randrange(5)
        for _ in range(rng.randrange(1, 5)):
            end = at + rng.randrange(60)
            ranges.append((at, end))
            at = end + rng.choice([0, 0, rng.randrange(10)])
        gone = union([(a, a + rng.randrange(1, 15)) for a in (rng.randrange(-5, 220) for _ in range(rng.randrange(8)))])
        length, gap, limit = rng.randrange(1, 12), rng.choice([0, 0, rng.randrange(20)]), rng.choice([0, 0, 1, 2, 5])
        case = (ranges, gone, length, gap, limit)
        starts, short = brute(ranges, gone, length, gap, limit)
        assert tile(minus(ranges, gone), length, gap, limit) == starts, case
        fps = 10.0
        plan = Planner({"scenes": ranges}, length, set(starts[::3]),
                       {BLACK: Stretches(lambda: [(a / fps, b / fps) for a, b in gone], 0.0, fps)})
        assert plan("scenes", gap, limit, frozenset([BLACK])) == (
            [s for i, s in enumerate(starts) if i % 3], len(starts[::3]), short), case
        lost = sum(1 for a, b in ranges for f in range(a, b) if any(x <= f < y for x, y in gone))
        assert plan._gone[BLACK].within(ranges) == pytest.approx(lost / fps), case


def test_the_gap_and_the_limit_go_on_across_a_skipped_part():
    assert tile([[(0, 10), (12, 40)]], 10, gap=5) == [0, 15, 30]       # 2 frames are gone, the gap is 5
    assert tile([[(0, 10), (30, 60)]], 10, gap=5) == [0, 30, 45]       # more is gone than the gap
    assert tile([[(0, 25), (30, 60)], [(60, 90)]], 10, limit=3) == [0, 10, 30, 60, 70, 80]
    assert tile([[(0, 5), (6, 11)], []], 10) == []
    assert tile([[(0, 30)]], 10) == tile([(0, 30)], 10)


@pytest.mark.parametrize("ms", [False, True])
def test_no_clip_has_a_frame_that_is_skipped_whatever_the_frame_times(ms):
    """Uneven frame times on the clip box's even grid."""
    rng = np.random.default_rng(5)
    for case in range(300):
        fps = float(rng.choice([24000 / 1001, 25, 30, 60]))
        start = float(rng.choice([0, 1.4, 0.021]))
        n = 200
        t = np.arange(n) / fps if case % 3 == 0 else np.cumsum(rng.uniform(0.004, 2 / fps, n))
        t = start + t - t[0]
        if ms:
            t = np.round(t, 3)
        gone = np.zeros(n, bool)
        for a in rng.integers(0, n, 5):
            gone[a:a + rng.integers(2, 20)] = True
        s = SceneScores(t, t * 0, t * 0, np.where(gone, 0, 50).astype(np.float32),
                        np.where(gone, 0, 90).astype(np.float32))
        st = Stretches(lambda: black_stretches(s), float(t[0]), fps, min(0.0011 * fps, 0.25) + 1e-3,
                       0.001 if ms else 0.0)
        total = int((t[-1] - t[0]) * fps)
        length = int(rng.integers(1, 9))
        starts = tile(minus([(0, total)], st.places), length)
        for k in starts:
            a, b = t[0] + k / fps, t[0] + (k + length) / fps - (0.001 if ms else 0)
            if ms:
                a = math.floor(a * 1000 + 1e-3) / 1000
            assert not gone[(t >= a - 1e-6) & (t < b - 3e-5)].any(), (case, k)
        if case % 3 == 0:       # even times: every frame that is not skipped can be used
            free = [int(a) for a, _ in minus([(0, total)], st.places)[0]]
            assert all(not gone[i] and (i == 0 or gone[i - 1]) for i in free)
            assert sum(b - a for a, b in minus([(0, total)], st.places)[0]) == int((~gone[:total]).sum())


def test_the_words_for_what_is_left_out():
    assert left_out_text({}) == left_out_text({BLACK: 0.0, SILENCE: 0}) == ""
    assert left_out_text({BLACK: 12.41, SILENCE: 8}) == ", leaving out 12.4 s of black and 8.0 s of silence"
    assert left_out_text({BLACK: 0, SILENCE: 8}) == ", leaving out 8.0 s of silence"
    assert left_out_text({BLACK: 0.033}) == ", leaving out 0.1 s of black"


def test_counting_stays_quick_for_a_long_video():
    n, fps = 432_000, 60.0                                  # two hours
    black = np.arange(n) % 1000 < 30
    s = brightness(np.where(black, 0, 40), fps)
    env = sound(*((a, a + 7) for a in range(0, 7200, 10)), end=7200)
    looked = []

    def find(what, f, *a):
        looked.append(what)
        return f(*a)
    plan = Planner({"video": [(0, n)], "scenes": [(a, min(a + 300, n)) for a in range(0, n, 300)]}, 40,
                   set(range(0, 200_000, 40)),
                   {BLACK: Stretches(lambda: find(BLACK, black_stretches, s), 0, fps, 0.06),
                    SILENCE: Stretches(lambda: find(SILENCE, silent_stretches, env, 0, 7200), 0, fps, 0.06)})
    t = time.perf_counter()
    plan("video", 0, 0, BOTH)
    assert time.perf_counter() - t < 2                      # (the stretches are looked for here, once)
    for source in ("video", "scenes"):
        plan(source, 0, 0, BOTH)
        t = time.perf_counter()
        new, already, _short = plan(source, 0, 0, BOTH)
        text = plan.left_out(source, BOTH)
        assert time.perf_counter() - t < 0.1
        assert len(new) + already > 5000 and text == ", leaving out 216.0 s of black and 2088.0 s of silence"
    assert sorted(looked) == [BLACK, SILENCE]


# ------------------------------------------------------------------ the read and its storage
def make(path, graph, *extra):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-filter_complex", graph + "[o]", "-map", "[o]", "-c:v", "libx264",
                    "-preset", "veryfast", *extra, str(path)], check=True)
    return str(path)


def found(path, fps=30):
    s = scenes.scan(path)
    return [(round((a - s.times[0]) * fps), round((b - s.times[0]) * fps)) for a, b in black_stretches(s)]


@needs_ffmpeg
def test_a_real_video_with_noise_and_fades(tmp_path):
    p = make(tmp_path / "a.mp4",
             "color=black:s=320x180:r=30,trim=end_frame=40,format=yuv420p,noise=alls=20:allf=t[a];"
             "testsrc2=s=320x180:r=30,trim=end_frame=200,fade=in:0:30,fade=out:185:15,format=yuv420p[b];"
             "color=black:s=320x180:r=30,trim=end_frame=20,format=yuv420p[c];[a][b][c]concat=n=3", "-crf", "30")
    (a, b), (c, d) = found(p)
    assert a == 0 and 69 <= b <= 71 and 224 <= c <= 226 and d == 260


@needs_ffmpeg
@pytest.mark.parametrize("graph, black", [
    ("color=black:s=320x180:r=30,trim=end_frame=40,format=yuv420p,noise=alls=30:allf=t", True),
    ("color=0x101010:s=320x180:r=30,trim=end_frame=40,format=yuv420p,noise=alls=8:allf=t", True),
    ("color=0x202024:s=320x180:r=30,trim=end_frame=40,format=yuv420p,noise=alls=8:allf=t", False),     # night
    ("testsrc2=s=320x180:r=30,trim=end_frame=40,colorlevels=romax=0.15:gomax=0.15:bomax=0.15,format=yuv420p", False),
    ("color=black:s=320x180:r=30,trim=end_frame=40,drawbox=150:80:14:14:0xC0B080:fill,format=yuv420p", False),
    # a letterboxed picture, with bars over a third of the height
    ("testsrc2=s=320x180:r=30,trim=end_frame=40,drawbox=0:0:320:30:black:fill,drawbox=0:150:320:30:black:fill,"
     "format=yuv420p", False),
])
def test_what_counts_as_black(tmp_path, graph, black):
    assert found(make(tmp_path / "a.mp4", graph, "-crf", "32")) == ([(0, 40)] if black else [])


def test_the_brightness_of_a_thumbnail(monkeypatch):
    x = np.zeros((54, 96, 3), np.uint8)
    assert scenes._brightness(x) == (0, 0)
    x[:, :, :] = 255
    assert scenes._brightness(x) == pytest.approx((100, 100))
    x[:] = 0
    x[10, 10:14] = 255                    # 4 pixels are a speck, 6 are a light
    assert scenes._brightness(x)[1] == 0
    x[10, 14:16] = 255
    assert scenes._brightness(x)[1] == pytest.approx(100)
    r = np.random.default_rng(0).integers(0, 256, (54, 96, 3), np.uint8)
    with_cv2 = scenes._brightness(r)
    monkeypatch.setattr(scenes, "cv2", None)
    assert scenes._brightness(r) == pytest.approx(with_cv2, abs=0.5)
    assert with_cv2[0] == pytest.approx((r @ np.array([0.299, 0.587, 0.114])).mean() / 2.55, abs=0.05)


def stored(tmp_path, **k):
    v = tmp_path / "a.mp4"
    v.write_bytes(b"x" * 100)
    n = 10
    score = np.linspace(0, 50, n).astype(np.float16).astype(np.float32)
    s = SceneScores(np.arange(n) / 30, score, score[::-1].copy(), **k)
    assert scenes.save_scores(str(v), s)
    return str(v), s


def test_the_brightness_is_stored_and_an_older_version_can_read_the_file(tmp_path):
    mean = np.linspace(0, 99, 10).astype(np.float16).astype(np.float32)
    v, s = stored(tmp_path, mean=mean, bright=mean[::-1].copy())
    back = scenes.load_scores(v)
    assert back.has_brightness
    for name in ("times", "score", "settle", "mean", "bright"):
        assert np.array_equal(getattr(back, name), getattr(s, name)), name
    # (as 1.18.0 read it)
    old = npzcache.load_npz(scenes.scores_path(v), v, 1, ("times", "score", "settle"))
    assert old is not None and np.array_equal(old["score"].astype(np.float32), s.score)


def test_a_scan_of_an_older_version_keeps_its_cuts(tmp_path):
    v, s = stored(tmp_path)
    back = scenes.load_scores(v)
    assert back is not None and not back.has_brightness and back.mean is None and back.bright is None
    assert np.array_equal(back.score, s.score)


@pytest.mark.parametrize("damage", ["short", "long", "nan", "inf", "negative", "huge", "one", "text", "objects", "2d",
                                    "bytes"])
def test_damaged_brightness_counts_as_not_there(tmp_path, damage):
    good = np.full(10, 40, np.float16)
    v, s = stored(tmp_path, mean=good, bright=good)
    path, bad = scenes.scores_path(v), good.copy()
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    bad = {"short": good[:9], "long": np.append(good, good[:1]), "text": np.array(["x"] * 10),
           "objects": np.array([None] * 10), "2d": good[:, None]}.get(damage, bad)
    if damage in ("nan", "inf", "negative", "huge"):
        bad[3] = {"nan": np.nan, "inf": np.inf, "negative": -1, "huge": 1e4}[damage]
    arrays["bright"] = bad
    if damage == "one":
        del arrays["bright"]
    if damage == "bytes":        # the array itself is broken in the file
        arrays["bright"] = good
        np.savez(path[:-4], **arrays)
        raw = bytearray(open(path, "rb").read())
        i = raw.index(b"bright.npy") + 100
        raw[i:i + 60] = b"\xff" * 60
        with open(path, "wb") as f:
            f.write(raw)
    else:
        np.savez(path[:-4], **arrays)
    back = scenes.load_scores(v)
    assert back is not None and not back.has_brightness and back.bright is None and back.mean is None
    assert np.array_equal(back.score, s.score)
    assert json.loads(str(arrays["meta"]))["version"] == scenes.SCORE_VERSION == 1 and os.path.exists(path)
