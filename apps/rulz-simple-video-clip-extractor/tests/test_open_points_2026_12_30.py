"""Open points of the UI audit: the greyed-out Export button is readable, and the titles above the Match colour
dialog's pictures are not cut off at its smallest size.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
Needs no ffmpeg: no video is opened. Both checks need real glyphs, so each runs in a process of its own on the
offscreen platform with the Windows fonts.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from simplecut import defaults  # noqa: E402

# the design guide's accent-disabled-bg and accent-disabled-fg
DISABLED = {"dark": ("#5c0a0f", "#f0b4b7"), "light": ("#f7c1c4", "#7d1017")}


def run(tmp_path, script, *args):
    here = Path(__file__).parent
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QPA_FONTDIR="C:/Windows/Fonts",
               PYTHONPATH=os.pathsep.join([str(here), str(here.parent)]),
               **{defaults.SETTINGS_ENV: str(tmp_path / "settings.ini")})
    done = subprocess.run([sys.executable, "-B", "-c", script, *args], env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.stdout.split(), done.stderr   # (what was printed counts, not how the process ended)
    return done.stdout.split()


def contrast(a, b):
    def lum(colour):
        v = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# prints: the enabled fill, the disabled fill, whether the disabled button shows pixels in the label colour
EXPORT = """
import sys
from collections import Counter
from test_core import APP
from simplecut import app as appmod, theme

theme.apply(APP, sys.argv[1])
b = appmod.MainWindow().b_export
b.resize(b.sizeHint())


def colours(enabled):
    b.setEnabled(enabled)
    img = b.grab().toImage()
    every = Counter(img.pixelColor(x, y).name() for x in range(img.width()) for y in range(img.height()))
    return img.pixelColor(8, img.height() // 2).name(), every


print(colours(True)[0])
fill, every = colours(False)
print(fill, int(every[sys.argv[2]] > 0))
"""


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_the_greyed_out_export_button_can_be_read(tmp_path, mode):
    fill, label = DISABLED[mode]
    enabled, disabled, label_drawn = run(tmp_path, EXPORT, mode, label)[-3:]
    assert disabled == fill and label_drawn == "1"
    assert contrast(label, disabled) >= 4.5
    assert enabled == "#ed000d" != disabled                  # (and it still looks unlike the button that works)


# prints: the dialog's smallest width and height, then for each picture its width and its title's width
TITLES = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from test_core import APP
from simplecut import colormatch, theme

theme.apply(APP, theme.DARK)
frame = QImage(64, 36, QImage.Format_RGB32)
frame.fill(0)
d = colormatch.ColorMatchDialog(frame)
d.setAttribute(Qt.WA_DontShowOnScreen, True)
d.show()
d.resize(1, 1)
APP.processEvents()
print(d.width(), d.height())
for v in (d.v_view, d.r_view, d.out_view):
    print(v.width(), v.fontMetrics().horizontalAdvance(v.title))
"""


def test_the_titles_fit_the_smallest_match_colour_dialog(tmp_path):
    numbers = list(map(int, run(tmp_path, TITLES)[-8:]))
    width, height = numbers[:2]
    for shown, title in zip(numbers[2::2], numbers[3::2]):
        assert title > 0 and shown >= title, numbers
    assert max(numbers[2::2]) - min(numbers[2::2]) <= 1, numbers      # (three pictures of one size)
    assert width <= 1280 and height <= 720, numbers          # (a 1366 x 768 screen, or 1920 x 1080 at 150%)


# prints: the lowest pixel row of the pictures and the top of the button under them, with a photo loaded
ROWS = """
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from test_core import APP
from simplecut import colormatch, theme

theme.apply(APP, theme.DARK)
frame = QImage(64, 48, QImage.Format_RGB32)
frame.fill(0)
d = colormatch.ColorMatchDialog(frame)
d.setAttribute(Qt.WA_DontShowOnScreen, True)
d.show()
d.ref_rgb = colormatch.qimage_to_rgb(frame)
d.r_view.set_image(d.ref_rgb)
d._recompute()
for _ in range(3):
    d.resize(1, 1)
    APP.processEvents()
print(d.v_view.geometry().bottom(), d.b_photo.geometry().top())
"""


def test_the_buttons_do_not_cover_the_pictures_in_the_smallest_dialog(tmp_path):
    bottom, button = map(int, run(tmp_path, ROWS)[-2:])
    assert bottom < button                          # (the two lines of numbers push the rows below them up)
