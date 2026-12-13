"""Speed-ups of the 2026-12 audit that must not change a result: the scene scan (exact integer
differences, thumbnails shrunk by a few threads), the keyframe scan of MP4/MOV from the container's
index, and the sound strip's ruler."""
from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from array import array
from collections import deque

import av
import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QLineF, QPointF  # noqa: E402
from PySide6.QtGui import QFont, QImage, QPen  # noqa: E402

from simplecut import probe, scenes, theme, waveform  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402
from simplecut.timeline import Timeline  # noqa: E402
from simplecut.waveform import RATE, Envelope, WaveformStrip  # noqa: E402

from test_scenes import make_cuts_video  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg / ffprobe not on PATH")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, creationflags=NO_WINDOW)


def _pool_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("scene-thumb") and t.is_alive()]


# ------------------------------------------------------------------ P8: the scene scan
def _old_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b).mean()) * (100.0 / 255.0)


def _old_scan(path: str) -> scenes.SceneScores:
    """scan() as it was before the audit: the same maths one frame at a time."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        cc = stream.codec_context
        tw, th = scenes._thumb_size(cc.width or 16, cc.height or 9)
        times, mafd = array("d"), array("f")
        recent: deque = deque(maxlen=scenes.SETTLE_FRAMES + scenes.LOOKBACK_FRAMES)
        settle = array("f")
        for frame in scenes._frames(container, stream):
            if frame.time is None:
                continue
            thumb = frame.reformat(width=tw, height=th, format="rgb24", interpolation="AREA").to_ndarray()
            times.append(frame.time)
            mafd.append(_old_diff(thumb, recent[-1]) if recent else 0.0)
            if len(recent) > scenes.SETTLE_FRAMES:
                before = list(recent)[:len(recent) - scenes.SETTLE_FRAMES][-scenes.LOOKBACK_FRAMES:]
                settle.append(min(_old_diff(thumb, b) for b in before))
            recent.append(thumb)
    n = len(times)
    settle_arr = np.zeros(n, dtype=np.float32)
    k = len(settle)
    settle_arr[1:1 + k] = np.frombuffer(settle, dtype=np.float32)
    m = np.frombuffer(mafd, dtype=np.float32).copy()
    settle_arr[1 + k:] = m[1 + k:]
    return scenes.SceneScores(np.frombuffer(times, dtype=np.float64).copy(),
                              scenes._stored(scenes.motion_score(m)), scenes._stored(settle_arr))


def test_the_integer_difference_is_the_old_one_to_the_last_bit():
    rng = np.random.default_rng(7)
    for shape in ((54, 96, 3), (170, 96, 3), (8, 96, 3)):
        for _ in range(50):
            a = rng.integers(0, 256, shape, dtype=np.uint8)
            b = rng.integers(0, 256, shape, dtype=np.uint8)
            assert scenes._diff(a, b) == _old_diff(a, b)
    z, w = np.zeros((54, 96, 3), np.uint8), np.full((54, 96, 3), 255, np.uint8)
    assert scenes._diff(z, w) == _old_diff(z, w) and scenes._diff(z, z) == 0.0
    assert scenes._diff(w, w) == _old_diff(w, w) == 0.0
    near = rng.integers(0, 256, (54, 96, 3), dtype=np.uint8)
    assert scenes._diff(near, near ^ 1) == _old_diff(near, near ^ 1)


@pytest.fixture(scope="module")
def two_videos(tmp_path_factory):
    if not have_ffmpeg():
        pytest.skip("ffmpeg / ffprobe not on PATH")
    d = tmp_path_factory.mktemp("speed_scenes")
    return [make_cuts_video(str(d / "a.mp4")),
            make_cuts_video(str(d / "b.mp4"), ["-s", "240x426", "-bf", "3", "-g", "20"])]


def test_scores_are_bit_identical_to_the_old_scan(two_videos):
    for path in two_videos:
        old, new = _old_scan(path), scenes.scan(path)
        assert len(old) == len(new) > 100
        for name in ("times", "score", "settle"):
            a, b = getattr(old, name), getattr(new, name)
            assert a.dtype == b.dtype and np.array_equal(a, b), name
        assert old.cuts() == new.cuts() and len(new.cuts()) >= 3
    assert not _pool_threads()


def test_a_stop_mid_scan_ends_it_promptly_and_leaves_no_threads(two_videos):
    calls = []

    def cancelled():
        calls.append(time.monotonic())
        return len(calls) > 40

    t0 = time.monotonic()
    with pytest.raises(scenes.Cancelled):
        scenes.scan(two_videos[0], cancelled=cancelled)
    assert time.monotonic() - t0 < 5
    assert len(calls) == 41      # it stopped at the first frame that asked
    assert not _pool_threads()


def test_an_error_in_a_worker_is_reported_and_leaves_no_threads(two_videos, monkeypatch):
    real, n = scenes._thumb, []

    def flaky(frame, tw, th):
        n.append(1)
        if len(n) == 12:
            raise RuntimeError("boom")
        return real(frame, tw, th)

    monkeypatch.setattr(scenes, "_thumb", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        scenes.scan(two_videos[0])
    assert not _pool_threads()
    # ... and the scan thread reports it the way it did before
    th = scenes.SceneScanThread(two_videos[0], 3)
    failed, done = [], []
    th.failed.connect(lambda msg, tok: failed.append((msg, tok)))
    th.done.connect(lambda s, tok: done.append(tok))
    n.clear()
    th.run()
    assert not done and len(failed) == 1 and failed[0][1] == 3 and "boom" in failed[0][0]
    assert not _pool_threads()


def test_progress_is_still_reported(two_videos):
    seen = []
    scenes.scan(two_videos[0], progress=seen.append)
    assert all(0.0 <= f <= 1.0 for f in seen)


# ------------------------------------------------------------------ P9: keyframes from the index
def _has_encoder(name: str) -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    return name in r.stdout


SRC = ["-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=12"]
X264 = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]


@pytest.fixture(scope="module")
def kf_files(tmp_path_factory):
    if not have_ffmpeg():
        pytest.skip("ffmpeg / ffprobe not on PATH")
    d = tmp_path_factory.mktemp("speed_kf")
    files = {}

    def make(name, *args):
        files[name] = str(d / name)
        _ffmpeg(*SRC, *args, files[name])

    make("bframes.mp4", *X264, "-g", "30", "-bf", "3")
    make("short_gop_b.mp4", *X264, "-g", "3", "-bf", "2", "-x264-params", "scenecut=0")
    make("offset.mp4", *X264, "-g", "20", "-bf", "3", "-output_ts_offset", "-1.5")
    make("nob.mov", *X264, "-g", "25", "-bf", "0", "-f", "mov")
    make("frag.mp4", *X264, "-g", "30", "-bf", "3", "-movflags", "frag_keyframe+empty_moov")
    make("dash.mp4", *X264, "-g", "30", "-bf", "3", "-movflags", "+frag_keyframe+empty_moov+default_base_moof")
    make("irregular.mkv", *X264, "-g", "300", "-force_key_frames", "expr:gte(t,n_forced*1.7)")
    if _has_encoder("libx265"):
        make("hevc_open.mp4", "-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-tag:v", "hvc1",
             "-x265-params", "log-level=none:keyint=30:open-gop=1")
    return files


def test_the_index_walk_gives_what_ffprobe_gives(kf_files):
    checked = 0
    for name, path in kf_files.items():
        if name.startswith(("frag", "dash")) or name.endswith(".mkv"):
            continue
        ref = probe._scan_keyframes_ffprobe(path)
        walked = probe._keyframes_from_index(path)
        assert walked is not None, name
        assert len(walked[0]) == len(ref[0]) > 1, name
        assert all(abs(a - b) < 1e-6 for a, b in zip(walked[0], ref[0])), name
        assert walked == ref, name           # (exactly: same rounding as ffprobe's six decimals)
        assert probe.scan_keyframes(path) == ref, name
        checked += 1
    assert checked >= 4


def test_fragmented_and_other_files_keep_ffprobe(kf_files, monkeypatch):
    for name in ("frag.mp4", "dash.mp4", "irregular.mkv"):
        path = kf_files[name]
        assert probe._keyframes_from_index(path) is None, name
        assert probe.scan_keyframes(path) == probe._scan_keyframes_ffprobe(path), name
    assert probe._is_plain_mov(kf_files["bframes.mp4"])
    assert not probe._is_plain_mov(kf_files["frag.mp4"])
    assert not probe._is_plain_mov(kf_files["irregular.mkv"])
    # the index is not even opened for them
    called = []
    monkeypatch.setattr(av, "open", lambda *a, **k: called.append(a) or pytest.fail("opened"))
    assert probe._keyframes_from_index(kf_files["dash.mp4"]) is None and not called


def test_any_trouble_with_the_index_falls_back_to_ffprobe(kf_files, monkeypatch):
    path = kf_files["bframes.mp4"]
    ref = probe._scan_keyframes_ffprobe(path)

    def boom(_path):
        raise av.error.InvalidDataError(1, "broken index")

    monkeypatch.setattr(probe, "_keyframes_from_index", boom)
    assert probe.scan_keyframes(path) == ref
    monkeypatch.setattr(probe, "_keyframes_from_index", lambda _p: ([], {}))   # (an empty list)
    assert probe.scan_keyframes(path) == ref
    monkeypatch.setattr(probe, "_keyframes_from_index", lambda _p: None)
    assert probe.scan_keyframes(path) == ref


def test_a_file_that_is_not_there_or_not_a_video_is_not_trusted(tmp_path):
    junk = tmp_path / "x.mp4"
    junk.write_bytes(b"\x00\x00\x00\x08free" + b"abc" * 100)
    assert not probe._is_plain_mov(str(junk))
    assert probe._keyframes_from_index(str(junk)) is None
    with pytest.raises(Exception):
        probe._keyframes_from_index(str(tmp_path / "gone.mp4"))
    with pytest.raises(RuntimeError):     # (and scan_keyframes then asks ffprobe, which says so)
        probe.scan_keyframes(str(tmp_path / "gone.mp4"))


def test_a_seek_that_fails_mid_file_does_not_give_a_cut_short_list(kf_files, monkeypatch):
    path = kf_files["bframes.mp4"]
    ref = probe._scan_keyframes_ffprobe(path)
    assert len(ref[0]) > 5
    real_open = av.open

    class Flaky:
        def __init__(self, c):
            self._c, self.n = c, 0

        def seek(self, *a, **k):
            self.n += 1
            if self.n == 9:     # (well before the last keyframe)
                raise av.error.PermissionError(1, "injected")
            return self._c.seek(*a, **k)

        def __getattr__(self, name):
            return getattr(self._c, name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._c.close()

    monkeypatch.setattr(av, "open", lambda *a, **k: Flaky(real_open(*a, **k)))
    assert probe._keyframes_from_index(path) is None
    assert probe.scan_keyframes(path) == ref


def test_the_walk_can_be_cancelled_and_ffprobe_is_not_started(kf_files, monkeypatch):
    path = kf_files["short_gop_b.mp4"]
    ran = []
    monkeypatch.setattr(probe, "_run", lambda *a, **k: ran.append(a) or "")
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 6

    with pytest.raises(probe.KeyframeScanCancelled):
        probe.scan_keyframes(path, None, cancelled)
    assert len(calls) == 7 and not ran
    with pytest.raises(probe.KeyframeScanCancelled):      # cancelled before any fallback
        monkeypatch.setattr(probe, "_keyframes_from_index", lambda _p, _c=None: None)
        probe.scan_keyframes(path, None, lambda: True)
    assert not ran


def test_a_dense_index_is_left_to_ffprobe_but_a_normal_one_is_not(kf_files, tmp_path, monkeypatch):
    dense = str(tmp_path / "intra.mov")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=20", "-c:v", "mjpeg", "-q:v", "8", "-pix_fmt", "yuvj420p", dense)
    ref = probe._scan_keyframes_ffprobe(dense)
    assert len(ref[0]) == 600
    assert probe._keyframes_from_index(dense) == ref      # (under the real budget it is walked)
    monkeypatch.setattr(probe, "WALK_BUDGET", 1e-6)
    assert probe._keyframes_from_index(dense) is None
    assert probe.scan_keyframes(dense) == ref
    # a normal GOP file has fewer keyframes than one look, so the budget never stops it
    assert probe._keyframes_from_index(kf_files["bframes.mp4"]) is not None


# ------------------------------------------------------------------ P10: the ruler
def _old_paint_ruler(self, p, a, span, left, right, top, bottom, x):
    """_paint_ruler as it was before the audit."""
    width = max(right - left, 1)
    step = next((s for s in waveform.TICK_STEPS if s / span * width >= 70), waveform.TICK_STEPS[-1])
    origin = self.timeline.start
    p.setPen(QPen(theme.Q_TL_BAR_BORDER, 1))
    p.drawLine(QLineF(left, top + 0.5, right, top + 0.5))
    f = QFont(p.font())
    f.setPointSizeF(max(f.pointSizeF() * 0.8, 6.0))
    p.setFont(f)
    k0 = math.ceil((a - origin) / step - 1e-6)
    k1 = math.floor((a + span - origin) / step + 1e-6)
    if k1 - k0 > 200:
        return
    small = step / 5
    p.setPen(QPen(theme.Q_TL_TICK, 1))
    for k in range(k0 - 1, k1 + 1):
        for j in range(1, 5):
            xx = x(origin + k * step + j * small)
            if left <= xx <= right:
                p.drawLine(QLineF(xx, top, xx, top + 2))
    for k in range(k0, k1 + 1):
        t = k * step
        xx = x(origin + t)
        if not left <= xx <= right:
            continue
        p.setPen(QPen(theme.Q_TL_TICK, 1))
        p.drawLine(QLineF(xx, top, xx, top + 5))
        p.setPen(theme.Q_MUTED)
        p.drawText(QPointF(xx + 3, bottom - 2), waveform._label(t, step))


def _strip(width: int, start: float, end: float, span: float) -> WaveformStrip:
    tl = Timeline()
    tl.resize(width + 16, 56)
    tl.set_range(start, end)
    s = WaveformStrip(tl, span=span)
    s.resize(width + 16, waveform.HEIGHT)
    s.set_envelope(Envelope(0, np.full(int((end - start + 1) * RATE), 0.3, np.float32),
                            np.full(int((end - start + 1) * RATE), 0.1, np.float32)))
    return s


def _rendered(s: WaveformStrip, ruler) -> QImage:
    orig = WaveformStrip._paint_ruler
    WaveformStrip._paint_ruler = ruler
    try:
        return s.grab().toImage()
    finally:
        WaveformStrip._paint_ruler = orig


def test_the_ruler_looks_exactly_as_before():
    new = WaveformStrip._paint_ruler
    cases = 0
    for width, start, end in ((800, 0.0, 100.0), (2300, 0.0, 3700.0), (301, 12.34, 61.7), (1400, 5.0, 40.0)):
        for span in (0.5, 2.0, 8.0, 33.0, 120.0, 600.0):
            s = _strip(width, start, end, span)
            for pos in (start, start + 0.013, (start + end) / 2 + 0.0333, end - 0.2, end):
                s.timeline.set_position(pos)
                a = _rendered(s, _old_paint_ruler)
                b = _rendered(s, new)
                assert a == b, (width, start, span, pos)
                cases += 1
    assert cases == 120


def test_the_label_cache_is_bounded_and_right():
    waveform._LABELS.clear()
    s = _strip(800, 0.0, 100000.0, 8.0)
    for pos in np.linspace(0, 100000, 400):
        s.timeline.set_position(float(pos))
        s.grab()
    assert 0 < len(waveform._LABELS) <= 4096 + 60
    for (k, step), text in list(waveform._LABELS.items())[:50]:
        assert text == waveform._label(k * step, step)
