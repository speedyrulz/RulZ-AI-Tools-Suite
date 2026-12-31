"""Three small flaws of 2026-12-31: the main window's rows broke badly, the waveform's last time label was cut off,
and Match colour opened with a red frame round its first picture.

Run with:  python -m pytest tests   (from the app folder, inside its .venv). Needs no ffmpeg.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_audit_2026_12_27_uiux import dark  # noqa: F401  (the theme, undone afterwards)

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from simplecut import colormatch, defaults, theme  # noqa: E402


def with_windows_fonts(script, mode, folder):
    """The last line a script prints (as JSON), run in a Python of its own with Windows' fonts and the app's theme."""
    here = Path(__file__).parent
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QPA_FONTDIR="C:/Windows/Fonts",
               PYTHONPATH=os.pathsep.join([str(here), str(here.parent)]),
               **{defaults.SETTINGS_ENV: str(folder / "settings.ini")})
    run = subprocess.run([sys.executable, "-B", "-c", script, mode], env=env, capture_output=True, text=True,
                         timeout=120)
    assert run.stdout.strip(), run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ the rows of the main window
# (a process of its own: Windows' fonts have to be named before Qt starts, and Qt's stand-in font is far wider)
ROWS = """
import json, sys
from test_core import APP
from test_audit_2026_12_27_uiux import appmod, theme
appmod.have_ffmpeg = lambda: True
theme.apply(APP, sys.argv[1])
w = appmod.MainWindow()
w.show()
w.sel_panel.show()
# what a clip with a crop box on puts in the rows
w.crop_label.setText("800\\u00d7450 at (240, 100)")
w.sel_label.setText("00:00:03.000 \\u2192 00:00:05.500")
w.b_export.setText("Export (NVENC)\\u2026  [Ctrl+E]")

def box(x):
    p = x.mapTo(w, x.rect().topLeft())
    return [p.x(), p.y() + x.height() // 2, x.width()]

def look(width):
    w.resize(width, 900)
    for _ in range(3):
        APP.processEvents()
    names = ["b_start", "b_loop", "b_rotate", "b_add", "b_in", "len_frames", "b_last", "b_export", "b_sel_start",
             "model_combo", "b_crop", "b_scenes", "b_match_clear"]
    return {n: box(getattr(w, n)) for n in names}

out = {"least": w.minimumSizeHint().width(), "widths": {n: look(n) for n in (1280, 1440, 1600, 1612, 1920, 2400)}}
look(1612)
empty = [lab.minimumSizeHint().width() for lab in (w.time_label, w.in_label, w.out_label)]
reserved = [lab.minimumWidth() for lab in (w.time_label, w.in_label, w.out_label)]
widest = []
for lab, text in ((w.time_label, "00:00:00.000 / 00:00:00.000"), (w.in_label, "In: 00:00:00.000 (not keyframe)"),
                  (w.out_label, "Out: 00:00:00.000 (not keyframe)")):
    lab.setText(text)
    widest.append(lab.sizeHint().width())
out["reserved"], out["widest"] = reserved, widest
out["filled"] = look(1612)
w.color_label.setText("colour matched")
w.color_label.show()
w.repair_label.setText("distortion repaired")
w.repair_label.show()
out["least_full"] = w.minimumSizeHint().width()
print(json.dumps(out))
"""


@pytest.fixture(scope="module", params=[theme.DARK, theme.LIGHT])
def rows(request, tmp_path_factory):
    return with_windows_fonts(ROWS, request.param, tmp_path_factory.mktemp("rows"))

def same_line(boxes, a, b):
    return abs(boxes[a][1] - boxes[b][1]) < 8


@pytest.mark.parametrize("width", ["1600", "1612", "1920"])
def test_the_crop_row_is_one_line_where_it_fits(rows, width):
    assert same_line(rows["widths"][width], "b_crop", "b_match_clear")


def test_the_other_rows_are_one_line_where_they_fit(rows):
    at = rows["widths"]
    assert same_line(at["1920"], "b_start", "b_add")
    for width in ("1440", "1600", "1612", "1920"):
        assert same_line(at[width], "b_sel_start", "model_combo")
    assert same_line(at["2400"], "b_in", "b_export")


@pytest.mark.parametrize("width", ["1280", "1440", "1600", "1612", "1920"])
def test_a_wrapped_line_starts_under_the_first_with_buttons_no_wider(rows, width):
    at, wide = rows["widths"][width], rows["widths"]["2400"]
    for first, second in (("b_start", "b_rotate"), ("b_in", "b_last"), ("b_sel_start", "model_combo"),
                          ("b_crop", "b_scenes")):
        assert same_line(wide, first, second)
        if not same_line(at, first, second):
            # (the second line's first widget, or its label, starts where the first line does)
            assert at[second][0] < 120, (width, second, at[second])
            if second != "model_combo":
                assert at[second][0] == rows["widths"][width]["b_start"][0], (width, second, at[second])
    for name in ("b_rotate", "b_add", "b_last", "b_export", "b_scenes", "b_match_clear"):
        assert at[name][2] == wide[name][2], (width, name)
    # every row starts in line with the others
    assert at["b_crop"][0] == at["b_start"][0] == at["b_in"][0]


def test_a_time_that_is_filled_in_has_its_room_already(rows):
    assert all(r >= w for r, w in zip(rows["reserved"], rows["widest"])), (rows["reserved"], rows["widest"])
    before, after = rows["widths"]["1612"], rows["filled"]
    for name in ("b_in", "b_export", "b_start", "b_add"):
        assert before[name][1] == after[name][1], name


def test_the_windows_smallest_width_stays_small(rows):
    assert rows["least"] <= 1280 and rows["least_full"] <= 1280


# ------------------------------------------------------------------ the ruler under the waveform
# (Windows' fonts again: Qt's stand-in letters are twice as wide as the app's)
RULER = """
import json, sys
from test_core import APP
from test_audit_2026_12_27_uiux import theme
from test_audit_2026_12_speed import _strip
from simplecut.waveform import WaveformStrip
theme.apply(APP, sys.argv[1])
orig = WaveformStrip._paint_ruler
drawn, edge = [], []

class Recorder:
    def __init__(self, p):
        self.p = p
    def __getattr__(self, name):
        return getattr(self.p, name)
    def drawText(self, at, text):
        drawn.append((at.x(), at.x() + self.p.fontMetrics().horizontalAdvance(text), text))
        self.p.drawText(at, text)

def ruler(self, p, a, span, left, right, top, bottom, x):
    edge[:] = [right]
    orig(self, Recorder(p), a, span, left, right, top, bottom, x)

WaveformStrip._paint_ruler = ruler
bad, total = [], 0
for width, end in ((1578, 10.0), (301, 61.7), (800, 100.0), (2300, 3700.0), (900, 40000.0)):
    for span in (1.0, 1.25, 4.0, 8.0, 33.0, 120.0):
        s = _strip(width, 0.0, end, span)
        for pos in (0.0, 0.013, end / 2 + 0.0333, end - 0.2, end):
            s.timeline.set_position(pos)
            drawn.clear()
            s.grab()
            total += len(drawn)
            cut = not drawn or drawn[-1][1] > edge[0]
            if cut or any(one[1] >= two[0] for one, two in zip(drawn, drawn[1:])):
                bad.append((width, span, pos, drawn[-2:]))
print(json.dumps({"total": total, "bad": bad[:5]}))
"""


def test_no_ruler_label_is_cut_off_or_overlaps(tmp_path):
    seen = with_windows_fonts(RULER, theme.DARK, tmp_path)
    assert not seen["bad"] and seen["total"] > 500, seen


# ------------------------------------------------------------------ Match colour: the focus line
@pytest.fixture
def match():
    rgb = np.full((180, 240, 3), 90, np.uint8)
    frame = QImage(rgb.data, 240, 180, 240 * 3, QImage.Format_RGB888).copy()
    d = colormatch.ColorMatchDialog(frame)
    d.ref_rgb = rgb
    d.r_view.set_image(rgb)
    d._recompute()
    d.show()
    d.activateWindow()
    APP.processEvents()
    yield d
    d.close()
    d.deleteLater()


def edge_of(view):
    """The colours of the outermost three pixels at the middle of the view's left edge."""
    img = view.grab().toImage()
    return [img.pixelColor(x, img.height() // 2).name() for x in range(3)]


def plain():
    return [QColor(theme.Q_BG).name()] * 3


def lined():
    return [QColor(theme.BORDER_STRONG).name()] + plain()[1:]


def test_match_colour_opens_without_a_frame(match):
    assert match.v_view.hasFocus()
    assert edge_of(match.v_view) == plain() and edge_of(match.r_view) == plain()


@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_a_picture_reached_by_keyboard_has_a_thin_line(match, mode):
    theme.apply_mode(APP, mode)
    d = match
    QTest.keyClick(d.v_view, Qt.Key_Tab)
    assert d.r_view.hasFocus()
    assert edge_of(d.r_view) == lined() and edge_of(d.v_view) == plain()
    QTest.keyClick(d.r_view, Qt.Key_Tab, Qt.ShiftModifier)
    assert d.v_view.hasFocus()
    assert edge_of(d.v_view) == lined() and edge_of(d.r_view) == plain()
    d.v_view.clearFocus()
    QTest.mouseClick(d.v_view, Qt.LeftButton, pos=QPoint(d.v_view.width() // 2, d.v_view.height() // 2))
    assert d.v_view.hasFocus() and edge_of(d.v_view) == plain()


def test_working_the_box_by_keyboard_shows_the_line(match):
    d = match
    QTest.keyClick(d.v_view, Qt.Key_Right)
    assert d.v_view.box is not None and edge_of(d.v_view) == lined()


def test_enter_applies_and_escape_cancels(match):
    d = match
    QTest.keyClick(d.v_view, Qt.Key_Return)
    assert not d.isVisible() and d.result() == colormatch.QDialog.Accepted
    d.show()
    APP.processEvents()
    QTest.keyClick(d.v_view, Qt.Key_Escape)
    assert not d.isVisible() and d.result() == colormatch.QDialog.Rejected
