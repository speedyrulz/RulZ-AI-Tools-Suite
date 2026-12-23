"""The speed changes of 0.12.3: the same pictures as before, whatever a picture is cut into to make them."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication

from rulz import filters, imageio, shadows
from rulz.ui import compare_view

ALL = {"color": 50, "jpeg": 50, "detail": 50}


def photo(h, w, channels=3, dtype=np.uint8, seed=1):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (h // 40 + 2, w // 40 + 2, channels), np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).reshape(h, w, channels).astype(np.float32)
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255)
    return (img * 257 if dtype == np.uint16 else img).astype(dtype)


class BandTests(unittest.TestCase):
    def test_bands_give_the_picture_made_in_one_piece(self):
        for shape in ((601, 333, 3), (129, 900, 3), (1, 300, 3), (300, 1, 3), (400, 301, 4), (400, 301, 1)):
            for dtype in (np.uint8, np.uint16):
                img = photo(*shape, dtype)
                for settings in (ALL, {"color": 100}, {"color": 10}, {"jpeg": 100}, {"detail": 100}):
                    with self.subTest(shape=shape, dtype=dtype, settings=settings):
                        out = filters.process(img, settings)
                        with mock.patch.object(filters, "BAND", 10 ** 6):
                            whole = filters.process(img, settings)
                        np.testing.assert_array_equal(out, whole)
                        self.assertEqual((out.shape, out.dtype), (img.shape, img.dtype))

    def test_an_error_in_a_band_is_raised_after_every_band_has_ended(self):
        running, lock = [0], threading.Lock()

        def work(y0, y1):
            with lock:
                running[0] += 1
            try:
                if y0 == filters.BAND:
                    raise MemoryError("no room")
                threading.Event().wait(0.01)
            finally:
                with lock:
                    running[0] -= 1

        with self.assertRaises(MemoryError):
            filters._in_bands(filters.BAND * 12, work)
        self.assertEqual(running[0], 0)

    def test_two_pictures_at_once_do_not_mix(self):
        pictures = [photo(500, 400, seed=s) for s in range(4)]
        alone = [filters.process(p, ALL) for p in pictures]
        got = [None] * 4

        def one(i):
            got[i] = filters.process(pictures[i], ALL)

        threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for a, b in zip(alone, got):
            np.testing.assert_array_equal(a, b)


class ShadowStripTests(unittest.TestCase):
    def test_strips_give_the_picture_made_in_one_piece(self):
        img = photo(700, 900).astype(np.float32) / 255
        img[150:500, 200:700] *= 0.4
        img[300:340, 400:460] = 1.0  # a highlight the lift pushes past white
        edit = shadows.ShadowEdit((shadows.Stroke(((0.3, 0.3), (0.7, 0.6)), 0.15),), strength=100)
        before = img.copy()
        lighting = shadows.measure(img)
        out = shadows.lift_shadows(img, edit, lighting)
        with mock.patch.object(shadows, "STRIP_PIXELS", 1 << 40):
            whole = shadows.lift_shadows(img, edit, lighting)
        np.testing.assert_array_equal(out, whole)
        self.assertGreater(np.abs(out - img).max(), 0.1)  # it did lift
        np.testing.assert_array_equal(img, before)
        np.testing.assert_array_equal(out, shadows.lift_shadows(img, edit, lighting))  # the lighting is unchanged


class EncoderTests(unittest.TestCase):
    def pictures(self):
        flat = np.full((1200, 900, 3), 240, np.uint8)
        for y in range(20, 1180, 24):
            cv2.putText(flat, "The same line of text", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
        tile = np.random.default_rng(3).integers(0, 256, (8, 60, 3), np.uint8)
        return {"photo": photo(1200, 900), "photo16": photo(1200, 900, dtype=np.uint16), "text": flat,
                "pattern": np.tile(tile, (150, 15, 1)),
                "text and flat": np.concatenate([flat[:420], np.full((430, 900, 3), 90, np.uint8)]),
                "photo and text": np.concatenate([photo(900, 900), flat[:300]]), "gray": photo(1200, 900, 1)[:, :, 0],
                "alpha": photo(1200, 900, 4), "tiny": photo(5, 3)}

    def test_png_reads_back_the_same_and_is_not_bigger(self):
        with tempfile.TemporaryDirectory() as d:
            for name, img in self.pictures().items():
                with self.subTest(name):
                    path = Path(d) / f"{name}.png"
                    imageio.save(path, img)
                    np.testing.assert_array_equal(imageio.load(path), img)
                    before = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].nbytes
                    self.assertLessEqual(path.stat().st_size, before * 1.05 + 100)

    def test_tiff_reads_back_the_same_and_is_not_bigger(self):
        with tempfile.TemporaryDirectory() as d:
            for name, img in self.pictures().items():
                with self.subTest(name):
                    path = Path(d) / f"{name}.tif"
                    imageio.save(path, img)
                    np.testing.assert_array_equal(imageio.load(path), img)
                    self.assertLessEqual(path.stat().st_size, cv2.imencode(".tif", img)[1].nbytes * 1.05 + 100)


class OrientTests(unittest.TestCase):
    def test_every_orientation(self):
        turned = {1: lambda a: a, 2: lambda a: a[:, ::-1], 3: lambda a: a[::-1, ::-1], 4: lambda a: a[::-1],
                  5: lambda a: a.swapaxes(0, 1), 6: lambda a: a.swapaxes(0, 1)[:, ::-1],
                  7: lambda a: a.swapaxes(0, 1)[::-1, ::-1], 8: lambda a: a.swapaxes(0, 1)[::-1]}
        for shape in ((33, 20, 3), (31, 17, 4), (7, 9), (1, 9), (7, 1)):
            for dtype in (np.uint8, np.uint16):
                img = np.random.default_rng(0).integers(0, 256, shape).astype(dtype)
                for o, want in turned.items():
                    out = imageio.orient(img, o)
                    np.testing.assert_array_equal(out, want(img))
                    self.assertTrue(out.flags.c_contiguous)


class BrushRepaintTests(unittest.TestCase):
    """A mouse move repaints only what it changed; what's on screen is as if all of it had been repainted."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def check(self, mode, tool, start, moves, then=None):
        view = compare_view.CompareView()
        self.addCleanup(view.deleteLater)
        view.resize(800, 500)
        pic = photo(600, 800)
        pm = QPixmap.fromImage(imageio.to_qimage(pic))
        view.set_images(pm, QPixmap.fromImage(imageio.to_qimage(255 - pic)))
        view.set_mode(mode)
        view.set_tool(tool)
        view.show()
        self.app.processEvents()

        def send(kind, pos, button, buttons):
            p = QPointF(*pos)
            QApplication.sendEvent(view, QMouseEvent(kind, p, view.mapToGlobal(p), button, buttons, Qt.NoModifier))
            self.app.processEvents()

        painted = []
        real = view.paintEvent
        view.paintEvent = lambda e: (painted.append(e.rect()), real(e))[1]
        if start is not None:
            send(QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
        if then is not None:  # a tool's key pressed while the button is down
            view.set_tool(then)
            self.app.processEvents()
        painted.clear()
        for pos in moves:
            send(QEvent.MouseMove, pos, Qt.NoButton, Qt.LeftButton if start is not None else Qt.NoButton)
        self.assertTrue(painted)
        self.assertLess(max(r.width() * r.height() for r in painted), view.width() * view.height())
        shown = view.screen().grabWindow(view.winId()).toImage().convertToFormat(QImage.Format_RGB32)
        full = QImage(shown.size(), QImage.Format_RGB32)
        full.setDevicePixelRatio(shown.devicePixelRatio())
        full.fill(QColor("#000000"))
        view.render(full)

        def pixels(q):
            return np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4)[:, :, :3].astype(int)

        self.assertLessEqual(np.abs(pixels(shown) - pixels(full)).max(), 8)

    def test_painting(self):
        moves = [(60 + 6 * i, 250 + (i % 7) * 5) for i in range(1, 40)]
        for mode in (compare_view.SIDE, compare_view.SLIDER):
            with self.subTest(mode):
                self.check(mode, compare_view.PAINT, (60, 250), moves)

    def test_painting_in_the_right_pane_shows_on_the_left(self):
        self.check(compare_view.SIDE, compare_view.PAINT, (480, 250), [(480 + 6 * i, 250) for i in range(1, 30)])

    def test_hovering_with_the_brush(self):
        self.check(compare_view.SIDE, compare_view.ERASE, None, [(20 * i, 9 * i) for i in range(1, 30)])

    def test_the_divider(self):
        self.check(compare_view.SLIDER, None, (400, 250), [(400 - 9 * i, 250) for i in range(1, 30)])

    def test_a_tool_picked_while_the_divider_is_dragged(self):
        self.check(compare_view.SLIDER, None, (400, 250), [(400 - 25 * i, 250) for i in range(1, 12)],
                   compare_view.PAINT)


if __name__ == "__main__":
    unittest.main()
