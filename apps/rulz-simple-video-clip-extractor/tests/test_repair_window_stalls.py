"""Distortion repair window: "Show original" and closing must not block the UI thread.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import threading
import time

import numpy as np

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from simplecut.repair.core.params import Corrections, Orientation  # noqa: E402
from simplecut.repair.core.render import Renderer, StillImage, orient  # noqa: E402
from simplecut.repair.window import AdjustmentsWindow  # noqa: E402


def _frame(w=640, h=360):
    return np.random.default_rng(1).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _process(ms):
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        APP.processEvents()
        time.sleep(0.005)


def _wait(cond, ms=5000):
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def _slow_render(monkeypatch, delay, calls=None, gate=None, entered=None):
    real = Renderer.render

    def slow(self, c, *a, **k):
        if calls is not None:
            calls.append(threading.current_thread())
        if entered is not None:
            entered.set()
        if gate is not None:
            gate.wait(10)
        else:
            time.sleep(delay)
        return real(self, c, *a, **k)
    monkeypatch.setattr(Renderer, "render", slow)


def test_show_original_does_not_render_on_the_ui_thread(monkeypatch):
    calls = []
    win = AdjustmentsWindow(_frame())
    try:
        win.show()
        _process(300)
        _slow_render(monkeypatch, 0.6, calls)
        t0 = time.perf_counter()
        win.b_compare.setChecked(True)          # runs _compare(True)
        took = time.perf_counter() - t0
        assert took < 0.2, f"_compare(True) blocked the UI thread for {took:.2f} s"
        assert win.before_cache is None
        assert _wait(lambda: win.before_cache is not None)
        assert calls and all(t is not threading.main_thread() for t in calls)
        win.b_compare.setChecked(False)
    finally:
        win.reject()
        win.deleteLater()


def test_show_original_starts_only_one_before_render(monkeypatch):
    calls = []
    win = AdjustmentsWindow(_frame())
    try:
        win.show()
        _process(300)
        _slow_render(monkeypatch, 0.4, calls)
        win.b_compare.setChecked(True)
        win._ensure_before()
        win._ensure_before()
        assert _wait(lambda: win.before_cache is not None)
        _process(100)
        assert len(calls) == 1
    finally:
        win.reject()
        win.deleteLater()


def test_before_image_is_shown_when_it_arrives_only_if_compare_is_still_on(monkeypatch):
    win = AdjustmentsWindow(_frame())
    try:
        win.show()
        assert _wait(lambda: win.last_result is not None)
        _slow_render(monkeypatch, 0.3)
        shown = []
        orig = win.view.set_image
        win.view.set_image = lambda img, *a: (shown.append(img), orig(img, *a))[1]
        win.b_compare.setChecked(True)
        win.b_compare.setChecked(False)          # off again before the original arrived
        n = len(shown)
        assert _wait(lambda: win.before_cache is not None)
        _process(100)
        assert len(shown) == n                   # the late original was not put on screen
        win.b_compare.setChecked(True)           # cached now: shown at once
        assert len(shown) == n + 1
    finally:
        win.reject()
        win.deleteLater()


def test_done_returns_fast_while_a_render_runs_and_the_late_result_is_ignored(monkeypatch):
    win = AdjustmentsWindow(_frame())
    win.show()
    assert _wait(lambda: win.last_result is not None and not win.busy)
    gate, entered = threading.Event(), threading.Event()
    _slow_render(monkeypatch, 0, gate=gate, entered=entered)
    win.request_render(draft=True)               # (the full picture is on screen: it isn't rendered again)
    assert _wait(entered.is_set)                 # the job is inside render() now
    errors = []
    monkeypatch.setattr("traceback.print_exc", lambda *a, **k: errors.append(1))
    try:
        t0 = time.perf_counter()
        win.reject()
        took = time.perf_counter() - t0
        assert took < 0.5, f"done() blocked the UI thread for {took:.2f} s"
        assert win.result is None
        win.deleteLater()
        _process(200)                            # the dialog is deleted while the job still runs
    finally:
        gate.set()
    _process(500)                                # the job ends after the window is gone
    assert not errors


def test_done_keeps_the_saved_result():
    win = AdjustmentsWindow(_frame())
    win.show()
    win.result = win.c.copy()
    win.accept()
    assert win.result is not None and win.result.to_dict() == win.c.to_dict()
    win.deleteLater()


def test_renderer_sources_is_safe_to_use_from_several_threads():
    px = np.zeros((2200, 3900, 3), np.uint8)
    px[:1100, :1950] = 255                      # bright top-left quarter: shows rotation and flips
    r = Renderer(StillImage(px))
    orients = [Orientation(), Orientation(rot90=1), Orientation(flip_h=True)]
    bad = []

    def bright_corner(a):
        h, w = a.shape[:2]
        q = [a[:h // 2, :w // 2], a[:h // 2, w // 2:], a[h // 2:, :w // 2], a[h // 2:, w // 2:]]
        return int(np.argmax([x.mean() for x in q]))

    def work(o):
        want = orient(px, o)
        for _ in range(6):
            full, prev = r.sources(o)
            # full and preview must both be this orientation, pixels included
            if full.shape != want.shape or bright_corner(full) != bright_corner(want) \
                    or bright_corner(prev) != bright_corner(want) \
                    or (full.shape[1] >= full.shape[0]) != (prev.shape[1] >= prev.shape[0]):
                bad.append((o, full.shape, prev.shape))
    ts = [threading.Thread(target=work, args=(o,)) for o in orients for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad
