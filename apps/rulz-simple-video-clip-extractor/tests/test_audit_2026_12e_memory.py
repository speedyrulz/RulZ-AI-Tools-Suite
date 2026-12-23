"""Memory audit 2026-12e: less memory at the peak and between jobs, with the same results.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import gc
import random
import tracemalloc

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtGui import QColorSpace, QImage  # noqa: E402

from simplecut import colormatch, export, joins, probe, scenes, waveform  # noqa: E402

cv2 = pytest.importorskip("cv2")

from simplecut.repair.core import tiltshift  # noqa: E402
from simplecut.repair.core.params import Corrections, TiltShiftParams  # noqa: E402
from simplecut.repair import pipeline  # noqa: E402
from simplecut.repair.export import RepairExport  # noqa: E402
from simplecut.repair.pipeline import RepairSettings, RepairState  # noqa: E402


def _peak(work) -> tuple[int, object]:
    """The most memory (bytes) numpy and Python had at once during work(), over what they had before."""
    gc.collect()
    tracemalloc.start()
    try:
        result = work()
        return tracemalloc.get_traced_memory()[1], result
    finally:
        tracemalloc.stop()


# ------------------------------------------------------------------ packet listings
def _listing(n: int) -> str:
    return "\n".join(f"{i / 60:.6f},{i / 60:.6f},{'K__' if i % 60 == 0 else '___'}" for i in range(n)) + "\n"


def test_each_line_gives_the_lines_that_hold_anything():
    text = "a,b\r\n\r\nc\n\n d \n"
    assert list(probe.each_line(text)) == ["a,b", "c", " d "]
    assert list(probe.each_line("")) == []


def test_a_keyframe_scan_needs_little_more_than_the_listing_itself(monkeypatch):
    out = _listing(100_000)
    monkeypatch.setattr(probe, "_run", lambda *a, **k: out)
    peak, (kfs, found) = _peak(lambda: probe.scan_keyframes("x"))
    assert len(kfs) == 1667 and found.last_pts == pytest.approx(99_999 / 60, abs=1e-5)
    assert peak < 1.5 * len(out)      # (a list of the lines alone is over three times the text)


def test_the_last_time_and_the_smallest_step_are_the_same(monkeypatch):
    rng = random.Random(4)
    for n in [1, 2, 3] + [rng.randrange(2, 60) for _ in range(150)]:
        times = [round(rng.choice([0.04, 0.0333, 0.0]) * i + rng.random() * 0.01, 6) for i in range(n)]
        monkeypatch.setattr(probe, "_run", lambda *a, **k: "\n".join(f"{t:.6f},N/A,K__" for t in times))
        found = probe.scan_keyframes("x")[1]
        ref = sorted(float(f"{t:.6f}") for t in times)
        assert found.last_pts == ref[-1] and type(found.last_pts) is float
        assert found.min_gap == min((b - a for a, b in zip(ref, ref[1:]) if b > a), default=None)
        assert found.min_gap is None or type(found.min_gap) is float


def test_a_joins_listing_reads_the_same_packets(monkeypatch):
    out = "video,0,1.0,0.9,0.04\n\naudio,1,1.0,1.0,0.02\nvideo,3,1,1,1\ndata,2,1,1,1\nvideo,0,N/A,0.94,N/A\n"
    monkeypatch.setattr(joins, "_run", lambda *a, **k: out)
    assert joins.listing("x") == [joins.Packet("video", 0, 1.0, 0.9, 0.04), joins.Packet("audio", 1, 1.0, 1.0, 0.02),
                                  joins.Packet("video", 0, None, 0.94, 0.0)]


# ------------------------------------------------------------------ scene scores
def test_the_motion_score_is_the_same_in_pieces(monkeypatch):
    rng = np.random.default_rng(8)
    for n in (2, 3, 4, 7, 8, 9, 50, 700):
        m = (rng.random(n) * 30).astype(np.float32)
        monkeypatch.setattr(scenes, "MEDIAN_ROWS", 10 ** 9)
        whole = scenes.motion_score(m)
        for size in (1, 7, 48):
            monkeypatch.setattr(scenes, "MEDIAN_ROWS", size)
            assert np.array_equal(scenes.motion_score(m), whole), (n, size)


# ------------------------------------------------------------------ the sound's envelope
def _old_columns(env, a, span, n):
    """Envelope.columns with padded copies of the whole envelope, as it was."""
    pk, rm = np.append(env.peak, np.float32(0)), np.append(env.rms, np.float32(0))
    m = len(env.peak)
    pos = (a + np.arange(n + 1) * (span / n)) * waveform.RATE - env.first
    inside = (pos[1:] > 0) & (pos[:-1] < m)
    idx = np.clip(np.floor(pos).astype(np.int64), 0, m)
    p, r = np.maximum.reduceat(pk, idx)[:n], np.maximum.reduceat(rm, idx)[:n]
    # (reduceat ran the last column's end to the end of the array: only [:n] is used)
    p[~inside] = 0
    r[~inside] = 0
    return p, r, inside


def test_the_envelope_draws_the_same_without_a_second_copy():
    rng = np.random.default_rng(2)
    env = waveform.Envelope(37, rng.random(5000).astype(np.float32), rng.random(5000).astype(np.float32))
    for a in (-3.0, 0.0, 0.18, 0.1851, 4.0, 24.9, 25.18, 25.1849, 40.0):
        for span in (0.05, 1.0, 8.0, 60.0):
            for n in (1, 7, 900):
                for new, old in zip(env.columns(a, span, n), _old_columns(env, a, span, n)):
                    assert np.array_equal(new, old), (a, span, n)
    peak, _ = _peak(lambda: waveform.Envelope(0, np.zeros(2_000_000, np.float32), np.zeros(2_000_000, np.float32)))
    big = waveform.Envelope(0, np.zeros(2_000_000, np.float32), np.zeros(2_000_000, np.float32))
    assert _peak(lambda: big.columns(100.0, 8.0, 900))[0] < 1_000_000 < peak


# ------------------------------------------------------------------ the reference photo
def test_a_photo_is_converted_to_srgb_in_its_own_memory(tmp_path):
    rng = np.random.default_rng(6)
    px = rng.integers(0, 256, (64, 80, 3), np.uint8)
    img = QImage(px.data, 80, 64, 240, QImage.Format_RGB888).convertToFormat(QImage.Format_RGB32)
    img.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.DisplayP3))
    want = colormatch.to_srgb(img)
    assert want is not img                   # the caller's picture stays as it is ...
    mine = img.copy()
    got = colormatch.to_srgb(mine, in_place=True)
    assert got is mine and got == want and got.colorSpace() == want.colorSpace()    # ... unless it says so


# ------------------------------------------------------------------ the miniature effect
def test_level_blend_weights_are_one_column_and_the_rest_only_their_rows():
    size = (720, 1280)
    whole = size[0] * size[1] * 4
    level = tiltshift.TiltShiftPlan(size, TiltShiftParams(enabled=True))
    assert level.levels and sum(x[0].nbytes for x in level.levels) < whole / 100
    turned = tiltshift.TiltShiftPlan(size, TiltShiftParams(enabled=True, angle=10.0))
    assert sum(x[0].nbytes for x in turned.levels) < len(turned.levels) * whole * 0.9
    for plan in (level, turned):
        for hat, _, first, end in plan.levels:
            assert len(hat) == end - first and hat[0].any() and hat[-1].any()


@pytest.mark.parametrize("angle", [0.0, -0.0, 12.5, 90.0, -90.0])
def test_the_blend_weights_are_the_same(angle):
    size, p = (300, 411), TiltShiftParams(enabled=True, angle=angle, intensity=80.0, center=[0.4, 0.6])
    pos = tiltshift.band_weights(size, p) * (len(tiltshift.LEVELS) - 1)
    want = {}
    for i in range(len(tiltshift.LEVELS)):
        hat = np.maximum(0.0, 1.0 - np.abs(pos - i)).astype(np.float32)
        if hat.any():
            want[i] = hat
    levels = tiltshift.TiltShiftPlan(size, p).levels
    assert len(levels) == len(want)
    for (hat, _, first, end), full in zip(levels, want.values()):
        got = np.zeros(size, np.float32)
        got[first:end] = hat[..., 0]
        assert np.array_equal(got, full)


def test_one_blurred_level_is_let_go_before_the_next_is_made(monkeypatch):
    size = (540, 960)
    plan = tiltshift.TiltShiftPlan(size, TiltShiftParams(enabled=True, intensity=100.0))
    px = np.random.default_rng(1).integers(0, 256, (*size, 3), np.uint8)
    # (one strip after another: how many threads hold a small part at once depends on the processor)
    monkeypatch.setattr(tiltshift, "each_strip", lambda work, y0, y1: work(y0, y1))
    peak, _ = _peak(lambda: plan.apply(px))
    assert peak < 4.8 * size[0] * size[1] * 12     # the frame, the sum, one level and small parts, not two levels


# ------------------------------------------------------------------ the repair's tables
def _state(w, h, **crop) -> RepairState:
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 3.0
    for k, v in crop.items():
        setattr(c.crop, k, v)
    return RepairState.build(RepairSettings(c), w, h, 0)


def test_the_next_clip_of_a_batch_uses_the_tables_of_the_one_before(monkeypatch):
    made = []
    real = pipeline.FrameMapper
    monkeypatch.setattr(pipeline, "FrameMapper", lambda *a, **k: made.append(1) or real(*a, **k))
    state = _state(160, 96)
    p = state.pipeline
    rgb = np.random.default_rng(1).integers(0, 256, (96, 160, 3), np.uint8)
    rx = RepairExport(state, 0, False, 0, (160, 96))
    for rotation in (90, 0, 180):       # the clip before is done and gone when the next one starts
        rx.process(rgb)
        rx = rx.alike(rotation, False)
        gc.collect()
    rx.process(rgb)
    assert len(made) == 1
    del rx
    gc.collect()
    assert not p._lent


def test_an_export_leaves_no_tables_behind_but_shares_them_while_it_runs():
    state = _state(160, 96)
    p = state.pipeline
    rgb = np.random.default_rng(1).integers(0, 256, (96, 160, 3), np.uint8)
    first, turned = RepairExport(state, 0, False, 0, (160, 96)), RepairExport(state, 90, False, 0, (160, 96))
    first.process(rgb)
    turned.process(rgb)
    assert first._mapper is turned._mapper and not p._mappers and len(p._lent) == 1
    assert p.mapper(160, 96, True) is first._mapper           # a frame PNG meanwhile uses them too
    del first, turned
    gc.collect()
    assert not p._lent and not p._mappers
    kept = p.mapper(160, 96, True)                            # asked for by the window: kept for the next one
    assert p.mapper(160, 96, True) is kept and RepairExport(state, 0, False, 0, (160, 96)).process(rgb) is not None
    assert list(p._mappers.values()) == [kept]


def test_an_odd_crop_does_not_copy_the_tables():
    w, h = 640, 360
    state = _state(w, h, auto=False, rect=[0.0, 0.0, 639 / 640, 359 / 360])
    assert state.pipeline.out_size == (638, 358)
    rx = RepairExport(state, 0, False, 0, (w, h))
    assert rx.yuv_ok()
    buf = np.random.default_rng(1).integers(0, 256, w * h * 3 // 2, np.uint8).tobytes()
    got = rx.process_yuv(buf)
    m, (mx, my, cx, cy) = rx._mapper, rx._yuv
    assert m.out_size == (639, 359) and state.pipeline.mapper(w, h, True) is m
    assert np.shares_memory(mx, m.mx) and np.shares_memory(my, m.my)
    rx._yuv = (np.ascontiguousarray(mx), np.ascontiguousarray(my), cx, cy)
    assert np.array_equal(rx.process_yuv(buf), got)


# ------------------------------------------------------------------ graphics memory
def _gpu_commands(codec, pix_fmt, cores, monkeypatch):
    """(GPU command, CPU command) of a plain export and of a repaired one's decoder."""
    monkeypatch.setattr(export.os, "cpu_count", lambda: cores)
    info = probe.VideoInfo(path="in.mp4", width=3840, height=2160, fps=30.0, duration=10.0, rate="30/1",
                           keyframes=[0.0, 1.0, 2.0], codec=codec, pix_fmt=pix_fmt)
    s = export.ExportSettings(mode="nvenc")
    piped = export.build_piped_commands(info, 1.0, 3.0, "out.mp4", s, 0, False, (3840, 2160), (3840, 2160))
    return [export.build_commands(info, 1.0, 3.0, "out.mp4", s), [dec for dec, _ in piped]]


@pytest.mark.parametrize("codec, pix_fmt, cores, limited", [
    ("h264", "yuv420p", 32, True), ("hevc", "yuv420p10le", 8, True), ("hevc", "yuv420p", 16, True),
    ("h264", "yuv420p", 4, False), ("h264", "yuv420p", None, False),    # ffmpeg takes fewer by itself
    ("h264", "yuv422p10le", 32, False), ("prores", "yuv422p10le", 32, False),   # may end up on the processor
    ("av1", "yuv420p", 32, False)])                                     # needs no frames per thread
def test_gpu_decoding_gets_no_more_threads_than_help(codec, pix_fmt, cores, limited, monkeypatch):
    for hw, sw in _gpu_commands(codec, pix_fmt, cores, monkeypatch):
        extra = ["-hwaccel", "cuda"] + (["-threads", "8"] if limited else [])
        i = hw.index("-hwaccel")
        assert hw[i:i + len(extra)] == extra and i < hw.index("-i")
        assert hw[:i] + hw[i + len(extra):] == sw and "-threads" not in sw
