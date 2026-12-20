"""Distortion repair audit 2026-12: preset validation (choices, ranges, non-finite numbers) and
mouse-wheel commits on the sliders.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import types

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from simplecut.repair.core.params import Corrections  # noqa: E402
from simplecut.repair import pipeline  # noqa: E402
from simplecut.repair.pipeline import from_json, to_json  # noqa: E402
from simplecut.repair.ui.panels import ASPECTS, AUTO_MODES, PerspectivePanel  # noqa: E402
from simplecut.repair.ui.widgets import BubbleSlider  # noqa: E402


def preset(**modules) -> str:
    d = Corrections().to_dict()
    for mod, fields in modules.items():
        d[mod].update(fields)
    return json.dumps({"kind": "rulz-distortion-repair", "version": 1, "corrections": d})


# ------------------------------------------------------------------ round trip
def _non_default():
    c = Corrections()
    c.distortion.enabled, c.distortion.kind, c.distortion.intensity = True, "fisheye", 33
    c.volume.enabled, c.volume.mode, c.volume.diagonal = True, "diagonal", 175
    c.perspective.enabled, c.perspective.mode = True, "rect"
    c.perspective.auto_mode, c.perspective.up_down, c.perspective.hv_ratio = "verticals", -125, 100
    c.perspective.lines = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    c.horizon.enabled, c.horizon.angle = True, -12.5
    c.warp.enabled, c.warp.rows, c.warp.cols = True, 4, 4
    c.warp.disp = [[[0.0, 0.0]] * 5 for _ in range(5)]
    c.warp.disp[2][2] = [0.02, -0.01]
    c.crop.aspect, c.crop.custom_ratio, c.crop.constrain = "custom", 2.35, True
    c.tiltshift.enabled, c.tiltshift.intensity, c.tiltshift.blur_shape = True, 80, "blades6"
    c.tiltshift.center, c.tiltshift.angle = [0.4, 0.6], 15.0
    c.tiltshift.sharp_top = c.tiltshift.sharp_bottom = 0.2
    c.tiltshift.trans_top = c.tiltshift.trans_bottom = 0.5
    return c


@pytest.mark.parametrize("make", [Corrections, _non_default])
def test_presets_written_by_the_app_load_unchanged(make):
    c = make()
    assert from_json(to_json(c)).to_dict() == c.to_dict()


def test_crop_aspects_match_the_panel():
    assert set(pipeline.CROP_ASPECTS) == {k for k, _ in ASPECTS} | {"custom"}


# ------------------------------------------------------------------ B8: choices
def test_unknown_auto_mode_falls_back_and_the_panel_loads():
    c = from_json(preset(perspective={"auto_mode": "bogus", "mode": "nonsense"}))
    assert c.perspective.auto_mode == "both" and c.perspective.mode == "verticals"
    panel = PerspectivePanel(types.SimpleNamespace(c=c))
    panel.load()    # raised ValueError ("'bogus' is not in list") before
    assert panel.mode_combo.currentData() in [k for k, _ in AUTO_MODES]


def test_unknown_crop_aspect_and_other_choices_fall_back():
    c = from_json(preset(crop={"aspect": "7/3"}, distortion={"kind": "x"}, volume={"mode": "y"}))
    assert c.crop.aspect == "preserve" and c.distortion.kind == "barrel" and c.volume.mode == "hv"


# ------------------------------------------------------------------ B9: ranges
def test_numbers_are_clamped_to_the_ui_ranges():
    c = from_json(preset(tiltshift={"intensity": 20000, "sharp_top": 9e9, "angle": 500, "center": [-3, 7]},
                         distortion={"intensity": -5}, volume={"horizontal": 1000},
                         perspective={"up_down": 9999, "hv_ratio": -9999, "intensity": 400},
                         horizon={"angle": 1e6}, warp={"rows": 100000, "cols": 1},
                         crop={"custom_ratio": -2.0}))
    assert c.tiltshift.intensity == 100 and c.tiltshift.sharp_top == 4.0 and c.tiltshift.angle == 90.0
    assert c.tiltshift.center == [0.0, 1.0]
    assert c.distortion.intensity == 0 and c.volume.horizontal == 200
    assert (c.perspective.up_down, c.perspective.hv_ratio, c.perspective.intensity) == (125, -100, 100)
    assert c.horizon.angle == 90.0 and (c.warp.rows, c.warp.cols) == (32, 4)
    assert c.crop.custom_ratio == 0.01


# ------------------------------------------------------------------ B12: non-finite lists
@pytest.mark.parametrize("mod,field,value", [
    ("warp", "disp", [[[0.0, "NaN_PLACEHOLDER"]]]),
    ("perspective", "lines", [[[0.1, 0.1], [0.2, "Infinity_PLACEHOLDER"]]]),
    ("perspective", "auto_angles", ["NaN_PLACEHOLDER", 0.0, 0.0]),
])
def test_non_finite_list_values_are_refused(mod, field, value):
    text = preset(**{mod: {field: value}})
    text = text.replace('"NaN_PLACEHOLDER"', "NaN").replace('"Infinity_PLACEHOLDER"', "Infinity")
    assert "NaN" in text or "Infinity" in text
    with pytest.raises(ValueError, match="could not be used"):
        from_json(text)


# ------------------------------------------------------------------ B10: wheel commits
def _wheel(slider, delta=120):
    e = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, delta), Qt.NoButton,
                    Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(slider, e)


def _wait_ms(ms):
    from PySide6.QtCore import QEventLoop, QTimer
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_wheel_burst_is_one_committed_edit():
    s = BubbleSlider("x", 0, 100, 50)
    s.show()
    changes, finished = [], []
    s.valueChanged.connect(changes.append)
    s.editFinished.connect(finished.append)
    for _ in range(3):
        _wheel(s.slider)
    assert len(changes) == 3 and finished == []        # nothing committed mid-burst
    _wait_ms(s.WHEEL_SETTLE_MS + 250)
    assert finished == [s.value()]                     # one commit after the wheel stopped
    s.close()


def test_wheel_at_the_limit_does_not_commit():
    s = BubbleSlider("x", 0, 100, 100)
    s.show()
    finished = []
    s.editFinished.connect(finished.append)
    _wheel(s.slider, 120)
    _wait_ms(s.WHEEL_SETTLE_MS + 250)
    assert finished == []
    s.close()


def test_drag_press_cancels_a_pending_wheel_commit():
    s = BubbleSlider("x", 0, 100, 50)
    s.show()
    finished = []
    s.editFinished.connect(finished.append)
    _wheel(s.slider)
    s.slider.sliderPressed.emit()
    s.slider.sliderReleased.emit()
    _wait_ms(s.WHEEL_SETTLE_MS + 250)
    assert len(finished) == 1                          # the release only; the timer did not add one
    s.close()


def test_a_programmatic_set_cancels_a_pending_wheel_commit():
    s = BubbleSlider("x", 0, 100, 50)
    s.show()
    finished = []
    s.editFinished.connect(finished.append)
    _wheel(s.slider)
    s.setValue(10)                                     # undo / preset load before the wheel settled
    _wait_ms(s.WHEEL_SETTLE_MS + 250)
    assert finished == [] and s.value() == 10
    _wheel(s.slider)                                   # the wheel still commits afterwards
    _wait_ms(s.WHEEL_SETTLE_MS + 250)
    assert len(finished) == 1
    s.close()


def test_switching_a_module_off_drops_a_pending_wheel_commit():
    from simplecut.repair.ui.panels import DistortionPanel
    edits = []
    ctl = types.SimpleNamespace(c=Corrections(), edited=lambda module, commit: edits.append((module, commit)),
                                reset_module=lambda m: None)
    panel = DistortionPanel(ctl)
    panel.show()
    s = panel.findChildren(BubbleSlider)[0]
    _wheel(s.slider)                                   # a wheel turn waits to be committed...
    panel._toggle_enabled(False)                       # ...when the module is switched off
    assert ctl.c.distortion.enabled is False
    edits.clear()
    _wait_ms(s.WHEEL_SETTLE_MS + 250)
    assert ctl.c.distortion.enabled is False and edits == []   # it did not switch the module back on
    panel.close()


# ------------------------------------------------------------------ warp grid shape
def _grid(rows, cols, at=(1, 1)):
    d = [[[0.0, 0.0] for _ in range(cols + 1)] for _ in range(rows + 1)]
    d[at[0]][at[1]] = [0.03, -0.02]
    return d


def test_warp_grid_size_follows_the_saved_points():
    """rows/cols that disagree with the saved grid: the grid's own size wins, so the warp the
    file holds is the one exported, described and edited (the editor threw a mismatched grid away)."""
    from PySide6.QtGui import QColor
    from simplecut.repair.ui.overlays import WarpOverlay
    disp = _grid(8, 6)
    c = from_json(preset(warp={"enabled": True, "rows": 4, "cols": 4, "disp": disp}))
    assert (c.warp.rows, c.warp.cols) == (8, 6)
    assert c.warp.disp == disp
    assert "8x6 grid" in pipeline.describe(c)
    assert WarpOverlay(c.warp.rows, c.warp.cols, c.warp.disp, QColor("red")).value() == disp


@pytest.mark.parametrize("disp", [
    [[0.1, 0.2, 0.3]] * 5,                                   # no x/y pair per point
    [[[0.0, 0.0, 0.0]] * 5 for _ in range(5)],               # three numbers per point
    _grid(1, 1, (0, 0)),                                     # smaller than the 4 x 4 minimum
    _grid(40, 4),                                            # larger than the 32 x 32 maximum
    [[[0.0, 0.0]] * 5, [[0.0, 0.0]] * 4] + [[[0.0, 0.0]] * 5] * 3,   # ragged rows
    [[0.0, 0.0]] * 5,                                        # one row only
])
def test_malformed_warp_grids_are_refused(disp):
    with pytest.raises(ValueError, match="reshape grid"):
        from_json(preset(warp={"enabled": True, "disp": disp}))


@pytest.mark.parametrize("enabled", [True, False])
def test_warp_grid_with_a_blank_point_is_refused(enabled):
    disp = _grid(4, 4)
    disp[2][3] = [None, 0.0]
    with pytest.raises(ValueError, match="reshape grid"):
        from_json(preset(warp={"enabled": enabled, "disp": disp}))


def test_empty_warp_grid_keeps_rows_and_cols():
    c = from_json(preset(warp={"enabled": True, "rows": 12, "cols": 7, "disp": []}))
    assert (c.warp.rows, c.warp.cols, c.warp.disp) == (12, 7, [])
