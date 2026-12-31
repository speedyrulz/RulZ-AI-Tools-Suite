"""Speed-ups of the 2026-12 audit that must not change a result: the scene scan (exact integer
differences, thumbnails shrunk by a few threads), the keyframe scan of MP4/MOV from the container's
index, and the sound strip's ruler."""
from __future__ import annotations

import math
import os
import subprocess
import threading
import time
import warnings
from array import array
from collections import deque

import av
import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QLineF, QPointF  # noqa: E402
from PySide6.QtGui import QFont, QImage, QPen  # noqa: E402

from simplecut import probe, scenes, theme, waveform  # noqa: E402
from simplecut.decoder import Decoder  # noqa: E402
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
        stream.codec_context.thread_type = "AUTO"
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


def test_without_opencv_the_difference_is_bit_identical(monkeypatch):
    if scenes.cv2 is None:
        pytest.skip("OpenCV is not installed")
    rng = np.random.default_rng(11)
    pairs = [(rng.integers(0, 256, (54, 96, 3), dtype=np.uint8), rng.integers(0, 256, (54, 96, 3), dtype=np.uint8))
             for _ in range(30)]
    pairs.append((np.zeros((8, 96, 3), np.uint8), np.full((8, 96, 3), 255, np.uint8)))
    pairs.append((np.full((8, 96, 3), 255, np.uint8), np.zeros((8, 96, 3), np.uint8)))
    pairs.append((pairs[0][0], pairs[0][0]))
    with_cv2 = [scenes._diff(a, b) for a, b in pairs]
    monkeypatch.setattr(scenes, "cv2", None)
    without = [scenes._diff(a, b) for a, b in pairs]
    assert with_cv2 == without
    assert without[-3] == 100.0 and without[-1] == 0.0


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


def test_pyav_decodes_on_every_core_without_outdated_calls(two_videos):
    """Since PyAV 19 a stream's own thread_type is deprecated; the codec context's works in all versions."""
    path = str(two_videos[0])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        dec = Decoder(path)
        try:
            assert dec.stream.codec_context.thread_type.name == "AUTO"
            assert dec.seek(0.5) is not None
        finally:
            dec.close()
        scenes.scan(path)
    assert not [str(w.message) for w in seen if "thread_type" in str(w.message)]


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


# ------------------------------------------------------------------ keyframe scan: cancel before ffprobe
def test_a_cancelled_scan_never_starts_ffprobe_and_an_uncancelled_one_is_the_ffprobe_scan(tmp_path, monkeypatch):
    if not have_ffmpeg():
        pytest.skip("ffmpeg / ffprobe not on PATH")
    path = str(tmp_path / "kf.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=6", "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", "-g", "30", "-bf", "3", path)
    ref = probe._scan_keyframes_ffprobe(path)
    assert len(ref[0]) > 1
    assert probe.scan_keyframes(path, None, lambda: False) == ref
    assert probe.scan_keyframes(path) == ref
    ran = []
    monkeypatch.setattr(probe, "_run", lambda *a, **k: ran.append(a) or "")
    with pytest.raises(probe.KeyframeScanCancelled):
        probe.scan_keyframes(path, None, lambda: True)
    assert not ran


# ------------------------------------------------------------------ P10: the ruler
def _old_paint_ruler(self, p, a, span, left, right, top, bottom, x):
    """_paint_ruler as it was before the audit, leaving out a label that does not fit (a later change)."""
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
        text = waveform._label(t, step)
        if xx + 3 + p.fontMetrics().horizontalAdvance(text) <= right:   # (a cut-off one is left out, 2026-12-31)
            p.drawText(QPointF(xx + 3, bottom - 2), text)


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
