"""Speed and memory audit 2026-12c: closed videos and repair windows give their memory back at once, a
picture that is on screen already isn't read, drawn or rendered again, and what replaced slower code
gives the same results.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import gc
import random
import weakref

import numpy as np
import pytest

from test_core import APP, make_video  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_audit_2026_12b_app import _open, _wait, boxes, window  # noqa: F401  (fixtures)

from PySide6.QtCore import QEvent, QRectF  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QMenu, QMessageBox  # noqa: E402

from simplecut import cliplist, colormatch, probe, theme  # noqa: E402
from simplecut.cliplist import DONE, FAILED, RUNNING, ClipEntry, ClipListPanel  # noqa: E402
from simplecut.decoder import Decoder  # noqa: E402
from simplecut.export import ExportSettings, video_filters  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg  # noqa: E402
from simplecut.repair.core.geometry import WarpStage  # noqa: E402
from simplecut.repair.core.params import Corrections  # noqa: E402
from simplecut.repair.export import RepairExport  # noqa: E402
from simplecut.repair.pipeline import RepairSettings, RepairState  # noqa: E402
from simplecut.repair.window import AdjustmentsWindow  # noqa: E402
from simplecut.timeline import Timeline  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """4 s at 30 fps, a keyframe every 30 frames."""
    if not have_ffmpeg():
        pytest.skip("ffmpeg not on PATH")
    return make_video(str(tmp_path_factory.mktemp("speed") / "v.mp4"), n=120, fps=30, gop=30)


@pytest.fixture
def no_gc():
    """Python's garbage collector stays off: what is freed here is freed by itself."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _deleted():
    """Carry out every deleteLater() now."""
    APP.sendPostedEvents(None, QEvent.DeferredDelete)


# ------------------------------------------------------------------ memory
def test_a_closed_decoder_is_freed_without_the_garbage_collector(video, no_gc):
    d = Decoder(video)
    d.seek(1.5)
    d.step_forward()
    gone = weakref.ref(d)
    d.close()
    del d
    assert gone() is None


def test_a_closed_repair_window_gives_up_its_pictures(no_gc):
    win = AdjustmentsWindow(np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8))
    win.show()
    assert _wait(lambda: win.last_result is not None and not win.busy)
    renderer = weakref.ref(win.renderer)
    win.reject()
    win.pool.waitForDone(5000)
    win.deleteLater()
    APP.processEvents()
    assert renderer() is None


def test_menus_of_the_clip_list_are_deleted(monkeypatch):
    p = ClipListPanel()
    p.resize(380, 300)
    p.set_clips([ClipEntry(0.0, 1.0)])
    p.show()
    APP.processEvents()

    class Menu(QMenu):
        def exec(self, *a):
            return self.actions()[-1]      # "Remove"

    monkeypatch.setattr(cliplist, "QMenu", Menu)
    asked = []
    p.removeRequested.connect(asked.append)
    pos = p.tree.visualItemRect(p.tree.topLevelItem(0)).center()
    for _ in range(3):
        p._menu(pos)
    assert len(asked) == 3
    _deleted()
    assert not p.findChildren(QMenu)
    p.close()
    p.deleteLater()


@needs_ffmpeg
def test_the_png_question_is_deleted(window, video, monkeypatch):  # noqa: F811
    _open(window, video)
    asked = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: (asked.append(1), QMessageBox.Cancel)[1])
    window.mark_in = 1.0
    window._selection_changed()
    for _ in range(3):
        window.save_all_frames()
    assert len(asked) == 3 and window.frames_run is None
    _deleted()
    assert not window.findChildren(QMessageBox)


# ------------------------------------------------------------------ the decoder
def test_a_frame_on_screen_already_is_not_read_again(video):
    d = Decoder(video, [0.0, 1.0, 2.0, 3.0])
    try:
        f = d.seek(2.0)
        n = d.restarts
        assert d.seek(2.0) is f and d.scrub(2.0) == (f, True) and d.restarts == n
        assert d.step_forward().time == pytest.approx(2 + 1 / 30, abs=1e-3)
        assert d.seek(1.0).time == pytest.approx(1.0)       # (behind it: still a seek)
        assert d.restarts > n
        first = d.seek(0.0)
        assert d.step_back().time == first.time == 0.0
        n = d.restarts
        for _ in range(5):
            assert d.step_back().time == 0.0
        assert d.restarts == n
        assert d.step_forward().time == pytest.approx(1 / 30, abs=1e-3)
        assert d.step_back().time == 0.0
    finally:
        d.close()


def test_any_mix_of_moves_lands_on_the_right_frame(video):
    d = Decoder(video, [0.0, 1.0, 2.0, 3.0])
    rng = random.Random(3)
    at = 0
    d.seek(0.0)
    try:
        for _ in range(250):
            move = rng.choice(["seek", "same", "key", "next", "back", "peek"])
            if move in ("seek", "key"):
                at = rng.randrange(120) if move == "seek" else 30 * rng.randrange(4)
                d.seek(at / 30)
            elif move == "same":
                d.seek(at / 30)
            elif move == "next":
                d.step_forward()
                at = min(at + 1, 119)
            elif move == "back":
                d.step_back()
                at = max(at - 1, 0)
            else:
                d.next_time()
            assert round(d.time * 30) == at, move
    finally:
        d.close()


# ------------------------------------------------------------------ the main window
@needs_ffmpeg
def test_a_move_within_one_frame_draws_nothing(window, video, monkeypatch):  # noqa: F811
    w = window
    _open(w, video)
    drawn = []
    real = w._show_current
    monkeypatch.setattr(w, "_show_current", lambda: (drawn.append(w.dec.time), real())[1])
    w.seek_to(1.5)
    assert len(drawn) == 1
    for t in (1.5, 1.499, 1.49, 1.5):     # (all show the frame at 1.5)
        w.seek_to(t)
    assert len(drawn) == 1
    w.seek_to(1.6)
    w.seek_to(1.5)
    assert len(drawn) == 3 and w.timeline.position == pytest.approx(1.5, abs=1e-3)


@needs_ffmpeg
def test_a_seek_after_a_failed_one_draws_the_frame_it_lands_on(window, video, monkeypatch):  # noqa: F811
    """A read error halfway leaves the decoder on another frame: that one is drawn, and so is the next seek's."""
    w = window
    _open(w, video)
    w.seek_to(0.4)
    real, calls = Decoder._next_raw, []

    def bad(dec):
        calls.append(1)
        if len(calls) == 5:
            dec._gen.close()
            raise OSError(5, "Input/output error")
        return real(dec)

    monkeypatch.setattr(Decoder, "_next_raw", bad)
    w.seek_to(1.0)
    assert "can't be read" in w.status.currentMessage()
    assert w.dec.time > 0.41 and w.timeline.position == pytest.approx(w.dec.time, abs=1e-6)   # (what it got to)
    w.seek_to(1.0)
    assert w.timeline.position == pytest.approx(w.dec.time, abs=1e-6)


@needs_ffmpeg
def test_a_theme_switch_does_not_draw_the_frame_again(window, video, monkeypatch):  # noqa: F811
    w, before = window, theme.mode()
    _open(w, video)
    drawn = []
    real = w._render_frame
    monkeypatch.setattr(w, "_render_frame", lambda *a: (drawn.append(1), real(*a))[1])
    try:
        w.set_theme(theme.LIGHT if before == theme.DARK else theme.DARK)
        assert not drawn
    finally:
        w.set_theme(before)


def test_scene_lines_are_kept_and_follow_every_change():
    tl = Timeline()
    tl.resize(400, 60)
    tl.set_range(0.0, 10.0)

    def lines():
        return [ln.x1() for ln in tl._scene_lines(18, 46)]

    tl.set_scene_cuts([2.0, 5.0, 5.001])
    first = tl._scene_lines(18, 46)
    assert tl._scene_lines(18, 46) is first
    assert lines() == [tl._x(2.0), tl._x(5.0)]
    tl.set_scene_cuts([3.0])
    assert lines() == [tl._x(3.0)]
    tl.set_range(0.0, 20.0)
    assert lines() == [tl._x(3.0)]
    tl.resize(800, 60)
    assert lines() == [tl._x(3.0)]


# ------------------------------------------------------------------ the clip list
def _rows(p):
    out = []
    for i in range(p.tree.topLevelItemCount()):
        item = p.tree.topLevelItem(i)
        out.append(([item.text(c) for c in range(6)], item.toolTip(0), item.foreground(5).color().rgba()))
    return out


def test_the_list_touches_only_rows_that_changed_and_shows_the_same(monkeypatch):
    entries = [ClipEntry(float(i), i + 1.0) for i in range(20)]
    p = ClipListPanel()
    p.set_clips(entries, 0.0)
    top = p.tree.topLevelItem(0)
    touched = []
    real = p._show_status
    monkeypatch.setattr(p, "_show_status", lambda item, e: (touched.append(e), real(item, e))[1])
    entries[3].status, entries[3].progress = RUNNING, 0.25
    p.update_status()
    p.update_status()
    assert touched == [entries[3]]
    entries[3].status, entries[3].out_path = DONE, "x.mp4"
    entries[4].status, entries[4].error = FAILED, "no disk"
    p.set_clips(entries, 0.0)
    assert touched == [entries[3], entries[3], entries[4]]
    assert p.tree.topLevelItem(0) is top                    # (not rebuilt)
    assert "19 to export" in p.title.text()
    fresh = ClipListPanel()
    fresh.set_clips(entries, 0.0)
    assert _rows(p) == _rows(fresh)
    entries.pop(0)                                          # another list, and another start time
    p.set_clips(entries, 0.0)
    assert p.tree.topLevelItemCount() == 19
    p.set_clips(entries, 1.0)
    assert p.tree.topLevelItem(0).text(1).startswith("0:00")


def test_clips_with_the_same_repair_share_one_pipeline():
    info = VideoInfo(path="a.mp4", width=64, height=48)

    def entry(angle=5.0):
        c = Corrections()
        c.horizon.enabled, c.horizon.angle = True, angle
        return ClipEntry(0.0, 1.0, repair=RepairSettings(c, 0, False))

    def rx(rotation=0):
        return RepairExport(RepairState.build(entry().repair, 64, 48, 0), rotation, False, 0, (64, 48))

    a, prev = cliplist.shared_repair(None, info, entry(), rx())
    b, prev = cliplist.shared_repair(prev, info, entry(), rx())
    assert b is a
    c, prev = cliplist.shared_repair(prev, info, entry(), rx(90))
    assert c is not a and c.state is a.state and c.rotation == 90
    other = rx()
    d, prev = cliplist.shared_repair(prev, info, entry(6.0), other)
    assert d is other
    assert cliplist.shared_repair(prev, info, ClipEntry(0.0, 1.0), None) == (None, None)


@needs_ffmpeg
def test_png_frames_of_listed_clips_share_the_repair(window, video, monkeypatch):  # noqa: F811
    w = window
    _open(w, video)
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 5.0
    for a in (0.0, 1.0):
        w.clips.entries.append(ClipEntry(a, a + 0.2, repair=RepairSettings(c, 0, False)))
    got = []
    monkeypatch.setattr(w, "_start_frames", lambda items, note="": got.extend(items))
    w.export_entry_frames(list(w.clips.entries))
    assert len(got) == 2 and got[0].s.repair is not None
    assert got[0].s.repair is got[1].s.repair


# ------------------------------------------------------------------ same results, less work
def test_the_picture_is_turned_after_frames_are_dropped():
    info = VideoInfo(path="a.mp4", width=1920, height=1080, fps=60.0)
    s = ExportSettings(mode="nvenc", rotation=90, hflip=True, crop=(0, 0, 100, 100), fps="24")
    assert video_filters(info, s) == ["fps=24", "transpose=1", "hflip", "crop=100:100:0:0"]
    s.fps = "120"       # (more frames, not fewer: made last)
    assert video_filters(info, s) == ["transpose=1", "hflip", "crop=100:100:0:0", "fps=120"]


def _old_video_packets(lines):
    """probe._video_packets as it was before the audit."""
    rows = [x.split(",", 2) for x in lines]
    rows = [r for r in rows if len(r) == 3 and r[0] in ("video", "audio") and r[1].isdigit()]
    first = {kind: min((int(r[1]) for r in rows if r[0] == kind), default=None) for kind in ("video", "audio")}
    steady, video = True, []
    last, before = {}, None
    for kind, stream, rest in rows:
        if int(stream) != first[kind]:
            continue
        if kind == "video":
            video.append(rest)
        dts = rest.split(",")[1]
        if dts in ("", "N/A"):
            continue
        t = float(dts)
        if kind in last:
            steady = steady and -0.05 <= t - last[kind] <= 5
        elif before is not None:
            steady = steady and abs(t - before) <= 5
        last[kind] = before = t
    return video, steady


def test_the_packet_listing_is_read_as_before():
    rng = random.Random(5)
    answers = set()
    for _ in range(400):
        t, lines = 0.0, []
        for _ in range(rng.randrange(40)):
            t += rng.choice([0.04] * 30 + [7.0, -1.0])
            dts = rng.choice([f"{t:.6f}"] * 9 + ["N/A"])
            lines.append(rng.choice([f"{rng.choice(['video', 'audio', 'subtitle', 'data'])},{rng.randrange(4)},"
                                     f"{t:.6f},{dts},K__"] * 9 + ["", "video", "audio,1", "video,x,1,1,K"]))
        found = probe.KeyframeTimes()
        packets = list(probe._video_packets("\n".join(lines), found))
        assert (packets, found.steady_clock) == _old_video_packets(lines)
        answers.add(found.steady_clock)
    assert answers == {True, False}


def _old_grid_sample(d, u, v):
    """WarpStage.grid_sample as it was before the audit: u and v of every point."""
    rows, cols = d.shape[0] - 1, d.shape[1] - 1
    gu, gv = np.clip(u, 0, 1) * cols, np.clip(v, 0, 1) * rows
    i0 = np.clip(np.floor(gv).astype(np.int64), 0, rows - 1)
    j0 = np.clip(np.floor(gu).astype(np.int64), 0, cols - 1)
    fy, fx = gv - i0, gu - j0
    out = []
    for k in range(2):
        a = d[i0, j0, k] * (1 - fx) + d[i0, j0 + 1, k] * fx
        b = d[i0 + 1, j0, k] * (1 - fx) + d[i0 + 1, j0 + 1, k] * fx
        out.append(a * (1 - fy) + b * fy)
    return out


@pytest.mark.parametrize("rows, cols", [(4, 4), (32, 32), (7, 12)])
def test_the_reshape_field_is_the_same_to_the_last_bit(rows, cols):
    disp = np.random.default_rng(2).normal(0, 0.05, (rows + 1, cols + 1, 2))
    st = WarpStage(disp.tolist())
    for a, b in ((513, 513), (5, 9)):
        u, v = np.linspace(0, 1, a), np.linspace(0, 1, b)
        new, old = st.grid_sample(u, v), _old_grid_sample(st.d, *np.meshgrid(u, v))
        assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1])


def test_strength_and_contrast_do_not_measure_the_skin_again(monkeypatch):
    rng = np.random.default_rng(4)
    frame = rng.integers(60, 200, (120, 160, 3), dtype=np.uint8)
    img = QImage(frame.tobytes(), 160, 120, 480, QImage.Format_RGB888).copy()
    dlg = colormatch.ColorMatchDialog(img)
    dlg.ref_rgb = rng.integers(90, 230, (100, 140, 3), dtype=np.uint8)
    dlg.r_view.set_image(dlg.ref_rgb)
    n = []
    real = colormatch.select_pixels
    monkeypatch.setattr(colormatch, "select_pixels", lambda *a: (n.append(1), real(*a))[1])
    dlg.strength.setValue(50)
    dlg._recompute()
    n.clear()
    for v in (10, 40, 90):
        dlg.strength.setValue(v)
    kept, tables = dlg.stats_label.text(), dlg.tables.copy()
    assert not n
    dlg._measured.clear()                      # measured afresh: the same answer
    dlg._recompute()
    assert dlg.stats_label.text() == kept and np.array_equal(dlg.tables, tables)
    n.clear()
    dlg.v_view.box = QRectF(10, 10, 60, 60)    # another box: only that image is measured
    dlg._recompute()
    assert len(n) == 1
    dlg.cb_skin.setChecked(not dlg.cb_skin.isChecked())
    assert len(n) == 3
    dlg.deleteLater()


def test_the_full_repair_preview_is_rendered_once(monkeypatch):
    from simplecut.repair.core.render import Renderer
    win = AdjustmentsWindow(np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8))
    sides = []
    real = Renderer.render
    try:
        win.show()
        assert _wait(lambda: win.last_result is not None and not win.busy)
        monkeypatch.setattr(Renderer, "render", lambda self, c, *a, **k: (sides.append(1), real(self, c, *a, **k))[1])

        def settle():
            assert _wait(lambda: not (win.busy or win.pending is not None or win.hq_timer.isActive()
                                      or win.render_timer.isActive()), 10)
        settle()
        sides.clear()
        win.c.horizon.enabled, win.c.horizon.angle = True, 4.0
        win.request_render(draft=True)
        assert _wait(lambda: len(sides) == 1 and not win.busy)
        win.request_render(draft=False)       # (the slider is let go)
        settle()
        assert len(sides) == 2
        win.request_render(draft=False)       # nothing changed since
        settle()
        assert len(sides) == 2
        win.c.horizon.angle = 5.0
        win.request_render(draft=False)
        settle()
        assert len(sides) == 3
    finally:
        win.reject()
        win.deleteLater()
