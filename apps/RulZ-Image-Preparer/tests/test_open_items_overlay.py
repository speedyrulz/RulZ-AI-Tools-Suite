"""The editor's shadow-area overlay is built a stroke at a time, and looks the same as a full rebuild
(QT_QPA_PLATFORM=offscreen python -m unittest tests.test_open_items_overlay). Settings go to a temporary file."""
import os
import random
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication

from rulz import config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.shadows import ShadowEdit, Stroke, render_mask  # noqa: E402
from rulz.ui.compare_view import OVERLAY_MAX_SIDE, CompareView  # noqa: E402

app = QApplication.instance() or QApplication([])


def _view(w=6000, h=4000):
    v = CompareView()
    v.set_images(QPixmap(w, h), None)
    return v


def _reference(strokes, w, h):
    """The overlay as the old code drew it: every stroke through render_mask, from nothing."""
    if not strokes:
        return None
    f = min(1.0, OVERLAY_MAX_SIDE / max(w, h))
    ow, oh = max(1, round(w * f)), max(1, round(h * f))
    m = render_mask(ShadowEdit(tuple(strokes)), oh, ow, feather=False)
    rgba = np.zeros((oh, ow, 4), np.uint8)
    rgba[..., 0] = 237
    rgba[..., 3] = (m * 110).astype(np.uint8)
    # through a pixmap too, which premultiplies the colour: that is what the view holds
    q = QImage(rgba.data, ow, oh, rgba.strides[0], QImage.Format_RGBA8888)
    return _pixels(QPixmap.fromImage(q.copy()))


def _pixels(pm):
    if pm is None:
        return None
    q = pm.toImage().convertToFormat(QImage.Format_RGBA8888)
    return np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4).copy()


def _stroke(rnd, erase=False):
    x, y = rnd.random(), rnd.random()
    pts = []
    for _ in range(rnd.randint(1, 40)):
        x = min(1.0, max(0.0, x + rnd.uniform(-0.03, 0.03)))
        y = min(1.0, max(0.0, y + rnd.uniform(-0.03, 0.03)))
        pts.append((x, y))
    return Stroke(tuple(pts), rnd.choice((0.005, 0.02, 0.05)), erase)


class OverlayTest(unittest.TestCase):
    def test_random_paint_erase_undo_matches_a_full_rebuild(self):
        rnd = random.Random(7)
        v = _view()
        strokes = []
        appended = 0
        for step in range(200):
            roll = rnd.random()
            if roll < 0.2 and strokes:
                strokes.pop()  # undo
            elif roll < 0.25:
                strokes = []  # clear
            else:
                strokes.append(_stroke(rnd, erase=rnd.random() < 0.3))
                appended += 1
            v.set_shadow(ShadowEdit(tuple(strokes), strength=rnd.randint(0, 100)))
            ref = _reference(strokes, 6000, 4000)
            got = _pixels(v._overlay)
            if ref is None:
                self.assertIsNone(got, f"step {step}")
            else:
                self.assertTrue(np.array_equal(ref, got), f"step {step}: overlay differs from a full rebuild")
        self.assertGreater(appended, 100)

    def test_appending_draws_only_the_new_strokes(self):
        rnd = random.Random(3)
        import rulz.ui.compare_view as cv
        drawn = []
        real = cv._draw
        cv._draw = lambda mask, strokes: (drawn.append(len(tuple(strokes))), real(mask, strokes))[1]
        try:
            v = _view()
            strokes = [_stroke(rnd) for _ in range(20)]
            v.set_shadow(ShadowEdit(tuple(strokes)))
            self.assertEqual(drawn, [20])
            strokes.append(_stroke(rnd, erase=True))
            v.set_shadow(ShadowEdit(tuple(strokes)))
            self.assertEqual(drawn, [20, 1], "one more stroke must draw one stroke")
            strokes.pop()  # undo: the mask kept from before the stroke, with nothing drawn again
            v.set_shadow(ShadowEdit(tuple(strokes)))
            self.assertEqual(drawn, [20, 1])
            self.assertTrue(np.array_equal(_reference(strokes, 6000, 4000), _pixels(v._overlay)))
            strokes.pop()  # further back than was kept: a full rebuild
            v.set_shadow(ShadowEdit(tuple(strokes)))
            self.assertEqual(drawn, [20, 1, 19])
            self.assertTrue(np.array_equal(_reference(strokes, 6000, 4000), _pixels(v._overlay)))
        finally:
            cv._draw = real

    def test_other_changes_rebuild_in_full(self):
        rnd = random.Random(5)
        v = _view()
        strokes = [_stroke(rnd) for _ in range(10)]
        v.set_shadow(ShadowEdit(tuple(strokes)))
        # a stroke changed in the middle, one more added at the end
        changed = list(strokes)
        changed[3] = _stroke(rnd)
        changed.append(_stroke(rnd))
        v.set_shadow(ShadowEdit(tuple(changed)))
        self.assertTrue(np.array_equal(_reference(changed, 6000, 4000), _pixels(v._overlay)))
        # a different picture size, strokes kept
        v.set_images(QPixmap(3000, 4000), None)
        self.assertTrue(np.array_equal(_reference(changed, 3000, 4000), _pixels(v._overlay)))
        v.set_shadow(ShadowEdit(tuple(changed) + (_stroke(rnd),)))
        self.assertTrue(np.array_equal(_reference(list(changed) + [v._edit.strokes[-1]], 3000, 4000),
                                       _pixels(v._overlay)))

    def test_300_strokes_append_is_fast(self):
        rnd = random.Random(1)
        v = _view()
        strokes = [_stroke(rnd) for _ in range(299)]
        v.set_shadow(ShadowEdit(tuple(strokes)))
        times = []
        for _ in range(5):
            strokes.append(_stroke(rnd))
            t = time.perf_counter()
            v.set_shadow(ShadowEdit(tuple(strokes)))
            times.append(time.perf_counter() - t)
        # a full rebuild of 300 strokes took ~0.17 s here; appending one is a fraction of that
        self.assertLess(sorted(times)[2], 0.05)


if __name__ == "__main__":
    unittest.main()
