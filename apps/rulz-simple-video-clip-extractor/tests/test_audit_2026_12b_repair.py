"""Distortion repair audit 2026-12, second round: the automatic crop, undo with a tool open,
palette edits during a preview, Auto perspective off, reshape and miniature tools, presets.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import json
import subprocess
import sys

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtCore import QRectF, Qt  # noqa: E402

from simplecut.repair import window as window_module  # noqa: E402
from simplecut.repair.core.params import Corrections  # noqa: E402
from simplecut.repair.pipeline import RepairPipeline, from_json, to_json  # noqa: E402
from simplecut.repair.window import AdjustmentsWindow  # noqa: E402


def picture(w=320, h=180):
    img = np.full((h, w, 3), 200, np.uint8)
    img[::20] = 30
    img[:, ::20] = 90
    return img


@pytest.fixture
def win():
    w = AdjustmentsWindow(picture())
    w.show()
    yield w
    if w.result is None:    # (Save has closed it already)
        w.done(0)
    w.deleteLater()


def slide(slider, value):
    """Set a palette slider the way a finished drag does."""
    slider.slider.setValue(value)
    slider._finish()


def draw_verticals(win):
    win.dock.panels["perspective"].tools.buttons["verticals"].click()
    win.view.overlay.data[0] = [[.2, .2], [.3, .8]]


def empty_pixels(c, w, h):
    """Pixels of the exported frame that show nothing of a white source."""
    out = RepairPipeline(c, w, h).apply(np.full((h, w, 3), 255, np.uint8), full=True)
    return int((out[..., 0] < 100).sum())


# ------------------------------------------------------------------ undo / redo with an open tool
REDO_WITH_TOOL = """
import sys
sys.path[:0] = [{app!r}, {tests!r}]
from test_audit_2026_12b_repair import AdjustmentsWindow, picture, slide
w = AdjustmentsWindow(picture())
w.show()
slide(w.dock.panels["distortion"].intensity, 80)
slide(w.dock.panels["horizon"].angle, 50)
w.b_undo.click(); w.b_undo.click()
w.dock.panels["tiltshift"].tool.click()
w.b_redo.click()
print(w.undo.count(), w.undo.index(), w.c.distortion.enabled, w.c.tiltshift.enabled, flush=True)
w.b_redo.click()
print(w.undo.count(), w.undo.index(), w.c.horizon.enabled, flush=True)
import os
os._exit(0)
"""


def test_redo_with_the_miniature_tool_open_restores_the_edit(tmp_path):
    """Run in its own process: the old code crashed the interpreter."""
    import os
    tests = os.path.dirname(os.path.abspath(__file__))
    script = tmp_path / "redo.py"
    script.write_text(REDO_WITH_TOOL.format(app=os.path.dirname(tests), tests=tests), encoding="utf-8")
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=100,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:2] == ["2 1 True False", "2 2 True"]


def test_undo_during_a_preview_leaves_no_stray_entry(win):
    slide(win.dock.panels["distortion"].intensity, 80)
    draw_verticals(win)
    win.panes["perspective"].preview.click()
    win.b_undo.click()
    assert (win.undo.count(), win.undo.index()) == (1, 0)
    assert win.tool is None and win.c.to_dict() == win.initial.to_dict()
    win.b_redo.click()
    assert win.c.distortion.intensity == 80 and not win.c.perspective.enabled


# ------------------------------------------------------------------ automatic crop
def _small(name):
    c = Corrections()
    if name == "horizon":
        c.horizon.enabled, c.horizon.angle = True, 0.25
    elif name == "up_down":
        c.perspective.enabled, c.perspective.up_down = True, 1
    elif name == "pincushion":
        c.distortion.enabled, c.distortion.kind, c.distortion.intensity = True, "pincushion", 2
    elif name == "volume":
        c.volume.enabled, c.volume.horizontal = True, 1
    return c


@pytest.mark.parametrize("aspect", ["preserve", "unconstrained", "1/1"])
@pytest.mark.parametrize("name", ["horizon", "up_down", "pincushion", "volume"])
def test_small_corrections_leave_no_empty_edges(name, aspect):
    c = _small(name)
    c.crop.aspect = aspect
    assert empty_pixels(c, 1920, 1080) == 0
    w, h = RepairPipeline(c, 1920, 1080).out_size
    assert h >= 1060 and (aspect == "1/1" or w >= 1880)     # no more than a cell or so per side


@pytest.mark.parametrize("w,h,aspect,size", [
    (1920, 1080, "preserve", (1920, 1080)), (1920, 1080, "16/9", (1920, 1080)),
    (1920, 1080, "1/1", (1080, 1080)), (1440, 1080, "4/3", (1440, 1080)),
    (1080, 1920, "16/9", (1080, 1920)), (1080, 1920, "4/3", (1080, 1440)),   # presets turn with the frame
])
def test_a_fixed_ratio_keeps_as_much_as_it_can(w, h, aspect, size):
    c = Corrections()
    c.crop.aspect = aspect
    assert RepairPipeline(c, w, h).out_size == size


def test_a_fixed_ratio_is_kept_when_something_is_cropped():
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 5.0
    c.crop.aspect = "4/3"
    p = RepairPipeline(c, 1920, 1080)
    assert p.crop[2] * 1920 / (p.crop[3] * 1080) == pytest.approx(4 / 3)
    assert empty_pixels(c, 1920, 1080) == 0


@pytest.mark.parametrize("w,h,ratio", [(1920, 1080, 9 / 16), (1080, 1920, 16 / 9)])
def test_a_custom_ratio_is_not_turned(w, h, ratio):
    c = Corrections()
    c.crop.aspect, c.crop.custom_ratio = "custom", ratio
    ow, oh = RepairPipeline(c, w, h).out_size
    assert ow / oh == pytest.approx(ratio, abs=0.01)


# ------------------------------------------------------------------ edits while a tool is open
def test_palette_edits_during_a_preview_survive_edit_and_save(win):
    draw_verticals(win)
    win.panes["perspective"].preview.click()
    slide(win.dock.panels["distortion"].intensity, 80)
    slide(win.dock.panels["perspective"].up_down, 20)
    win.panes["perspective"].preview.click()                # "Edit"
    assert not win.previewing and win.c.perspective.lines == [] and not win.c.perspective.enabled
    assert win.c.distortion.enabled and win.c.distortion.intensity == 80
    win.save()
    assert win.result.distortion.enabled and win.result.distortion.intensity == 80
    assert win.result.perspective.enabled and win.result.perspective.up_down == 20


def test_cancelling_a_tool_keeps_edits_of_other_modules(win):
    win.dock.panels["tiltshift"].tool.click()
    slide(win.dock.panels["distortion"].intensity, 80)
    win.finish_tool(apply=False)
    assert win.c.distortion.enabled and not win.c.tiltshift.enabled


@pytest.mark.parametrize("module,preview", [
    ("perspective", False), ("perspective", True), ("horizon", False), ("horizon", True),
    ("warp", False), ("crop", False), ("tiltshift", False)])
def test_switching_off_a_module_whose_tool_is_open_stays_off(win, module, preview):
    slide(win.dock.panels["distortion"].intensity, 80)
    win.toggle_tool(module, {"perspective": "verticals", "warp": "4", "crop": "manual", "horizon": "h",
                             "tiltshift": "edit"}[module])
    if preview:
        win.panes[module].preview.click()
    win.dock.panels[module]._toggle_enabled(False)          # the header switch
    assert win.tool is None
    win.save()
    assert not getattr(win.result, module).enabled and win.result.distortion.enabled
    assert win.result.perspective.lines == []


def test_constrained_crop_follows_a_horizon_set_with_the_tool_open(win):
    win.c.crop.constrain = True
    win.dock.panels["crop"].tool.click()
    slide(win.dock.panels["horizon"].angle, 200)            # 20 degrees
    ov = win.view.overlay
    ov.on_press("br", ov.n2s(ov.r[0] + ov.r[2], ov.r[1] + ov.r[3]), Qt.NoModifier)
    ov.on_drag("br", ov.n2s(.98, .98), Qt.NoModifier)
    win.apply_tool()
    assert win.c.horizon.angle == 20.0
    assert empty_pixels(win.c, 320, 180) < 0.002 * 320 * 180


# ------------------------------------------------------------------ Auto perspective off
@pytest.fixture
def auto_found(monkeypatch):
    monkeypatch.setattr(window_module, "auto_perspective", lambda *a: [2.0, 1.0, 0.0])


@pytest.mark.parametrize("mode", ["rect", "horizontals", "verticals", "eight"])
def test_auto_off_goes_back_to_the_lines_drawn_before(win, auto_found, mode):
    P = win.dock.panels["perspective"]
    P.tools.buttons[mode].click()
    win.apply_tool()
    drawn = win.c.perspective.lines
    P.auto.click()
    assert win.c.perspective.mode == "auto"
    assert from_json(to_json(win.c)).to_dict() == win.c.to_dict()
    P.auto.click()
    assert (win.c.perspective.mode, win.c.perspective.lines) == (mode, drawn)
    win.save()
    assert from_json(to_json(win.result)).to_dict() == win.result.to_dict()


def test_auto_off_drops_lines_of_an_unknown_mode(win):
    """A repair saved before the mode was remembered."""
    p = win.c.perspective
    p.enabled, p.mode, p.auto_angles = True, "auto", [2.0, 1.0, 0.0]
    p.lines = [[.3, .3], [.7, .3], [.7, .7], [.3, .7]]
    win._load(from_json(to_json(win.c)), "a file")
    win.dock.panels["perspective"].auto.click()
    assert (win.c.perspective.mode, win.c.perspective.lines) == ("verticals", [])


# ------------------------------------------------------------------ presets
def preset(**perspective):
    c = Corrections().to_dict()
    c["perspective"].update(perspective)
    return json.dumps({"kind": "rulz-distortion-repair", "version": 1, "corrections": c})


@pytest.mark.parametrize("bad", [
    {"lines": [1, 2]}, {"lines": [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]},
    {"mode": "rect", "lines": [[[.1, .1], [.1, .9]]] * 4}, {"mode": "rect", "lines": [[.1, .1]]},
    {"auto_angles": [1.0]}, {"lines": [[[10 ** 400, 0], [0, 1]]]},
])
def test_malformed_perspective_is_refused_when_switched_off_too(bad):
    with pytest.raises(ValueError, match="could not be used"):
        from_json(preset(**bad))


def test_lines_null_becomes_an_empty_list_and_a_huge_number_is_skipped():
    assert from_json(preset(lines=None)).perspective.lines == []
    assert from_json(preset(intensity=10 ** 400)).perspective.intensity == 100


# ------------------------------------------------------------------ reshape / miniature tools
def test_anamorphosis_sliders_work_after_the_grid_changed(win):
    win.dock.panels["warp"].presets.buttons["4"].click()
    win.panes["warp"].modes.buttons["anamorph"].click()
    fo, ov = win.float_opts, win.view.overlay
    fo.ana_h.slider.setValue(150)
    win.dock.panels["warp"].subdivide.click()
    assert ov.disp.shape == (9, 9, 2) and fo.ana_h.value() == 100
    before = ov.disp.copy()
    ov.apply_anamorph()                                     # (Qt only prints an error from a slot)
    fo.ana_h.slider.setValue(60)
    assert ov.disp.shape == (9, 9, 2) and np.any(ov.disp != before)
    assert ov.value() == win.c.warp.disp


def test_miniature_tool_follows_the_shape_of_the_picture_on_screen(win):
    win.dock.panels["tiltshift"].tool.click()
    ov = win.view.overlay
    ov.set_image_rect(QRectF(0, 0, 80, 180))
    assert ov.aspect == pytest.approx(80 / 180)
    ov.set_image_rect(QRectF())                             # no picture yet: keep the last shape
    assert ov.aspect == pytest.approx(80 / 180)
