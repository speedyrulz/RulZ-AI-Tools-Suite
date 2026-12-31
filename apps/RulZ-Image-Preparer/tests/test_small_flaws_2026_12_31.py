"""Two small flaws: Auto crop's picture strip laid its items out at text size, so the icons made later covered each
other; a card with its own settings had a badge too long to show all three values. Offscreen; settings go to a
temporary file, never the registry."""
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QRect, QRectF, QSettings
from PySide6.QtGui import QFont, QFontDatabase, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem

from rulz import config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz import imageio  # noqa: E402
from rulz.handbox import HandBox  # noqa: E402
from rulz.shadows import ShadowEdit, Stroke  # noqa: E402
from rulz.ui import auto_crop, cards, theme  # noqa: E402
from rulz.ui.auto_crop import ICON_SIDE, AutoCropDialog  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402
from rulz.ui.workers import CHANGED, MISSING, ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}
LONG = "a very long file name of a holiday picture taken in the mountains 2026-07-14 (2).jpeg"


def tearDownModule():
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            w.close()
            w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    _tmp.cleanup()


def _pump(seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


def _thumb(w, h):
    return np.full((h, w, 3), 90, np.uint8)


class StripTests(unittest.TestCase):
    def check(self, spec, boxed=()):
        """spec: (name, width, height) of each picture. The icons arrive after the strip is on screen."""
        items = [ImageItem(Path(name)) for name, _, _ in spec]
        dlg = AutoCropDialog(items, G, "balanced")
        try:
            dlg.show()
            _pump()
            for it, (_, w, h) in zip(items, spec):
                it.thumb = _thumb(w, h)
            for i in boxed:  # its icon is made again, with the mark
                items[i].box = HandBox((0, 0, 20, 20), (spec[i][2], spec[i][1]))
            end = time.time() + 30
            while dlg._icon_rows:
                self.assertLess(time.time(), end, "the icons were not made")
                _pump(0.05)
            for row in range(len(items)):
                dlg._box_marks(items[row])  # set again later, as a changed box does
            _pump(0.5)
            strip = dlg.strip
            rects = [strip.visualItemRect(strip.item(i)) for i in range(strip.count())]
            for i, a in enumerate(rects):
                for j in range(i + 1, len(rects)):
                    self.assertFalse(a.intersects(rects[j]), (spec[i][0], spec[j][0], a, rects[j]))
            line = strip.fontMetrics().height()
            for (name, _, _), r in zip(spec, rects):
                self.assertGreaterEqual(r.width(), max(ICON_SIDE, strip.fontMetrics().horizontalAdvance(name)), name)
                self.assertGreaterEqual(r.height(), ICON_SIDE + line, name)
                if strip.isVisible():  # not cut at the bottom, above the scroll bar
                    self.assertGreaterEqual(r.top(), 0, name)
                    self.assertLessEqual(r.bottom(), strip.viewport().height() - 1, name)
        finally:
            dlg.reject()

    def test_pictures_of_every_shape_and_a_long_name(self):
        self.check([("Alpine Haze.jpg", 384, 256), ("a.jpg", 256, 384), ("b.png", 384, 384), (LONG, 384, 256),
                    ("x.jpg", 384, 96), ("Desert.jpg", 216, 384), ("s.jpg", 40, 40), ("Peaks.jpg", 256, 384)], boxed=(1, 4))

    def test_two_pictures_with_short_names(self):
        self.check([("a.jpg", 384, 128), ("b.jpg", 128, 384)])

    def test_one_picture(self):
        self.check([("a.jpg", 256, 384)])


class _Recorder(QPainter):
    """Notes what a card writes, and where."""

    def drawText(self, *args):
        self.written.append((args[-1], QRectF(args[0])))
        super().drawText(*args)


class CardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # offscreen Qt has no fonts of its own, and its stand-in is twice as wide as the app's
        fonts = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / f for f in ("segoeui.ttf", "segoeuib.ttf")]
        if not all(f.exists() for f in fonts):
            raise unittest.SkipTest("needs Segoe UI")
        for f in fonts:  # taken out again: tests that run later must see the fonts they always saw
            cls.addClassCleanup(QFontDatabase.removeApplicationFont, QFontDatabase.addApplicationFont(str(f)))

    def setUp(self):
        config.settings = lambda: _settings
        _settings.clear()
        self.win = MainWindow()
        self.addCleanup(self.win.close)

    def item(self, name="a.jpg", shape=(400, 300), **values):
        it = ImageItem(Path(f"/none/{name}"), key=f"/none/{name}", thumb=_thumb(*shape), size=(4000, 3000))
        for key, value in values.items():
            setattr(it, key, value)
        it.preview = QPixmap.fromImage(imageio.to_qimage(it.thumb))
        self.win.add_item(it)
        return it

    def paint(self, it):
        """(badge texts under the name, texts on the picture): each a list of (text, rect)."""
        index = self.win.grid.model().index(self.win.items.index(it), 0)
        opt = QStyleOptionViewItem()
        opt.rect = QRect(0, 0, cards.CARD_W, cards.CARD_H)
        opt.font = QFont("Segoe UI")
        opt.state = QStyle.State_Enabled
        image = QImage(cards.CARD_W, cards.CARD_H, QImage.Format_ARGB32)
        image.fill(0)
        painter = _Recorder(image)
        painter.written = []
        self.win.grid.itemDelegate().paint(painter, opt, index)
        painter.end()
        picture_bottom = 5 + cards.PAD + cards.PIC_H
        badge = [(t, r) for t, r in painter.written if r.top() > picture_bottom + 20]
        return badge, [(t, r) for t, r in painter.written if r.top() < picture_bottom]

    def assert_apart(self, on_picture):
        room = QRectF(5 + cards.PAD, 5 + cards.PAD, cards.PIC_W, cards.PIC_H)
        for i, (text, r) in enumerate(on_picture):
            self.assertTrue(room.contains(r), (text, r))
            for other, o in on_picture[i + 1:]:
                self.assertFalse(r.intersects(o), (text, other, r, o))

    def test_all_three_values_are_readable(self):
        for custom, values in (({"color": 85, "jpeg": 70, "detail": 20}, "Noise 85  JPEG 70  Detail 20"),
                               ({"color": 100, "jpeg": 100, "detail": 100}, "Noise 100  JPEG 100  Detail 100")):
            badge, on_picture = self.paint(self.item(f"{custom['color']}.jpg", custom=custom))
            self.assertEqual([t for t, _ in badge], [values])
            (word, r), = on_picture
            self.assertEqual(word, "Custom")
            self.assertLess(r.left(), cards.CARD_W / 4)  # the picture's top left corner
            self.assertLess(r.top(), cards.CARD_H / 3)
            self.assert_apart(on_picture)

    def test_painted_areas_beside_values_move_up_too(self):
        shadow = ShadowEdit((Stroke(((0.4, 0.4), (0.6, 0.6)), 0.05),))
        it = self.item(custom={"color": 100, "jpeg": 100, "detail": 100}, shadow=shadow)
        badge, on_picture = self.paint(it)
        self.assertEqual([t for t, _ in badge], ["Noise 100  JPEG 100  Detail 100"])
        self.assertEqual([t for t, _ in on_picture], ["Custom", "Shadows"])
        self.assert_apart(on_picture)

    def test_painted_areas_alone_stay_in_the_badge(self):
        shadow = ShadowEdit((Stroke(((0.4, 0.4), (0.6, 0.6)), 0.05),))
        badge, on_picture = self.paint(self.item(shadow=shadow, custom={"color": 0, "jpeg": 0, "detail": 0}))
        self.assertEqual([t for t, _ in badge], ["Shadows"])
        self.assertEqual([t for t, _ in on_picture], ["Custom"])

    def test_no_badge_on_the_picture_without_own_settings(self):
        self.assertEqual(self.paint(self.item())[1], [])

    def test_custom_covers_no_mark(self):
        shadow = ShadowEdit((Stroke(((0.4, 0.4), (0.6, 0.6)), 0.05),))
        all_values = {"color": 100, "jpeg": 100, "detail": 100}
        for n, shape in enumerate(((400, 300), (60, 400), (400, 40))):
            it = self.item(f"{n}.jpg", shape, custom=dict(all_values), shadow=shadow, state=CHANGED,
                           box=HandBox((0, 0, 20, 20), (3000, 4000)))
            it.size = (600, 400)  # marked Small as well
            on_picture = self.paint(it)[1]
            self.assertEqual([t for t, _ in on_picture], ["Custom", "Shadows", "Changed", "Small", "Crop box"], shape)
            self.assert_apart(on_picture)

    def test_custom_leaves_not_found_free(self):
        it = self.item(shape=(400, 40), custom={"color": 9}, state=MISSING)
        on_picture = self.paint(it)[1]
        self.assertEqual(sorted(t for t, _ in on_picture), ["Custom", "Not found"])
        self.assert_apart(on_picture)


if __name__ == "__main__":
    unittest.main()
