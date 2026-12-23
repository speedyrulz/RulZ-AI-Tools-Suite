"""Speed-ups of a later audit that must not change a result: the repair's tables and miniature effect run
on several threads, corrected frames are turned by OpenCV, and the colour match keeps its reference photo."""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtGui import QImage  # noqa: E402

from simplecut import colormatch  # noqa: E402

cv2 = pytest.importorskip("cv2")

from simplecut.repair import pipeline  # noqa: E402
from simplecut.repair.core import render, strips, tiltshift  # noqa: E402
from simplecut.repair.core.geometry import chain_inverse  # noqa: E402
from simplecut.repair.core.params import Corrections, TiltShiftParams  # noqa: E402


# ------------------------------------------------------------------ the miniature effect
def _old_tiltshift(plan, rgb):
    """TiltShiftPlan.apply as it was."""
    h, w = plan.shape
    lin = cv2.LUT(np.ascontiguousarray(rgb[..., :3]), plan._to_lin)
    acc = tmp = None
    for part, blur, first, end in plan.levels:
        layer = lin
        hat = np.zeros((h, w, 1), np.float32)      # (the plan keeps only the rows, and columns, that differ)
        hat[first:end] = part
        if blur is not None:
            ds, k = blur
            small = lin if ds == 1 else cv2.resize(lin, (max(1, w // ds), max(1, h // ds)),
                                                   interpolation=cv2.INTER_AREA)
            small = cv2.filter2D(small, -1, k, borderType=cv2.BORDER_REFLECT)
            layer = small if ds == 1 else cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        tmp = np.multiply(layer, hat)
        acc = tmp if acc is None else acc + tmp
    acc = np.clip(acc, 0.0, 1.0) * np.float32(65535.0) + np.float32(0.5)
    return plan._from_lin[acc.astype(np.uint16)]


def _picture(h: int, w: int) -> np.ndarray:
    px = np.random.default_rng(h * w).integers(0, 256, (h, w, 3), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(px, (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX)


@pytest.mark.parametrize("size", [(90, 161), (720, 1281), (1921, 1080)])
@pytest.mark.parametrize("kw", [{}, {"angle": 33.0}, {"intensity": 100.0, "blur_shape": "blades6"},
                                {"center": [0.5, 0.02]}])
def test_the_miniature_effect_is_the_same_to_the_last_bit(size, kw):
    px = _picture(*size)
    plan = tiltshift.TiltShiftPlan(size, TiltShiftParams(enabled=True, **kw))
    before = px.copy()
    want = _old_tiltshift(plan, px)
    assert np.array_equal(plan.apply(px), want)
    assert np.array_equal(px, before)
    with ThreadPoolExecutor(3) as pool:      # an export, a frame PNG and the preview share a plan
        assert all(np.array_equal(r, want) for r in pool.map(plan.apply, [px] * 3))


# ------------------------------------------------------------------ the remap tables
def _old_tables(self, n_x, n_y, ox, oy, step, sx, sy):
    w, h = self.src_size
    ow, oh = self.out_size
    xs = self.crop[0] + (np.arange(n_x) * step + ox) / ow * self.crop[2]
    ys = self.crop[1] + (np.arange(n_y) * step + oy) / oh * self.crop[3]
    u, v = np.meshgrid(xs, ys)
    su, sv = chain_inverse(self._stages, u, v)
    px, py = su * w, sv * h
    mx, my = ((px - sx) / step).astype(np.float32), ((py - sy) / step).astype(np.float32)
    bad = ~((px >= 0) & (px <= w) & (py >= 0) & (py <= h))
    mx[bad] = my[bad] = render.OFF_FRAME
    return mx, my


def test_the_remap_tables_are_the_same(monkeypatch):
    c = Corrections()
    c.horizon.enabled = True
    c.horizon.angle = 7.0
    c.crop.auto = False       # (keeps the empty corners)
    for w, h in ((1281, 719), (300, 50), (640, 1200)):
        m = pipeline.RepairPipeline(c, w, h).mapper(w, h, True)
        assert not m.plain
        old = _old_tables(m, *m.out_size, 0.5, 0.5, 1.0, 0.5, 0.5)
        assert np.array_equal(m.mx, old[0]) and np.array_equal(m.my, old[1])
        half = (m.out_size[0] // 2, m.out_size[1] // 2)
        for a, b in zip(m.chroma_tables(half), _old_tables(m, *half, 1.0, 1.0, 2.0, 1.0, 1.0)):
            assert np.array_equal(a, b)


# ------------------------------------------------------------------ strips
def test_every_row_is_done_once_and_an_error_is_raised():
    seen = np.zeros(1000, int)

    def work(a, b):
        seen[a:b] += 1

    strips.each_strip(work, 3, 987)
    assert seen[3:987].tolist() == [1] * 984 and not seen[:3].any() and not seen[987:].any()
    strips.each_strip(work, 5, 5)

    def bad(a, b):
        if a >= 128:
            raise ValueError(a)

    with pytest.raises(ValueError):
        strips.each_strip(bad, 0, 600)


def test_strips_still_run_when_the_threads_take_no_more_work(monkeypatch):
    """Python shutting down, or a pool that is gone, must not lose rows."""
    dead = ThreadPoolExecutor(1)
    dead.shutdown()
    monkeypatch.setattr(strips, "_pool", dead)
    done = []
    strips.each_strip(lambda a, b: done.append((a, b, threading.current_thread())), 0, 200)
    assert [d[:2] for d in done] == [(0, 64), (64, 128), (128, 192), (192, 200)]


# ------------------------------------------------------------------ turning
def test_a_picture_is_turned_like_before():
    for shape in ((5, 8, 3), (8, 5, 3), (1, 7, 3), (5, 8), (5, 8, 4)):
        px = np.random.default_rng(1).integers(0, 256, shape, np.uint8)
        for rot in (0, 90, 180, 270, 360, -90):
            for flip in (False, True):
                want = np.rot90(px, -((rot // 90) % 4))
                want = want[:, ::-1] if flip else want
                assert np.array_equal(pipeline.orient(px, rot, flip), want), (shape, rot, flip)
                assert np.array_equal(pipeline.orient(px[::-1], rot, flip),
                                      np.rot90(px[::-1], -((rot // 90) % 4))[:, ::-1 if flip else 1])


# ------------------------------------------------------------------ the reference photo
def test_the_reference_photo_is_read_once_until_it_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(colormatch, "_last_photo", None)
    path = str(tmp_path / "ref.png")

    def save(colour):
        img = QImage(40, 30, QImage.Format_RGB32)
        img.fill(colour)
        assert img.save(path)

    save(0xFF804020)
    reads, real = [], colormatch.load_image
    monkeypatch.setattr(colormatch, "load_image", lambda p: reads.append(p) or real(p))
    first = colormatch._reference(path)
    assert np.array_equal(colormatch._reference(path), first) and len(reads) == 1
    save(0xFF102030)
    os.utime(path, ns=(1, 1))
    assert colormatch._reference(path)[0, 0].tolist() == [0x10, 0x20, 0x30] and len(reads) == 2
    # a photo that can't be read is not remembered, and doesn't push out the good one
    bad = str(tmp_path / "bad.png")
    with open(bad, "wb") as f:
        f.write(b"no picture")
    assert colormatch._reference(bad) is None and colormatch._reference(bad) is None and len(reads) == 4
    assert colormatch._reference(path) is not None and len(reads) == 4
    os.remove(path)
    assert colormatch._reference(path) is None
