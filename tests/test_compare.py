"""Compare prompts (1.13.0): the runner and the window, with the server replaced by canned replies."""
import threading
import time

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from captioner import backend, config
from captioner.compare import CompareRunner
from captioner.compare_dialog import KEEP_CURRENT, CompareDialog

EP = {"url": "http://127.0.0.1:1/v1", "model": "m", "slots": 2, "name": "a"}


def settings(**over):
    s = dict(config.DEFAULT_SETTINGS)
    s.update(prefix="", suffix="", trigger="", single_line=True, max_image_side=64)
    s.update(over)
    return s


def pump(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    QApplication.processEvents()
    return cond()


@pytest.fixture
def fake(monkeypatch):
    """request_with_retry answers 'caption <user prompt>' after a small delay; calls are recorded."""
    calls = []
    state = {"fail": set(), "delay": 0.02, "fill_args": []}
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "b64:" + path)
    real_fill = backend.fill_for_image

    def fill(path, system, user, s, folder_prompts=True):
        state["fill_args"].append(folder_prompts)
        return real_fill(path, system, user, s, folder_prompts=folder_prompts)

    monkeypatch.setattr(backend, "fill_for_image", fill)

    def req(ep, b64, system, user, s, session, wait=None):
        time.sleep(state["delay"])
        calls.append((b64, system, user, s["temperature"]))
        if user in state["fail"]:
            raise RuntimeError("boom " + user)
        return f"caption {user} {b64[-5]}", "stop"

    monkeypatch.setattr(backend, "request_with_retry", req)
    state["calls"] = calls
    return state


def run_runner(paths, variants, s, endpoints=(EP,)):
    r = CompareRunner()
    got, bad, order = {}, {}, []
    r.result.connect(lambda i, v, t: (got.__setitem__((i, v), t), order.append("result")))
    r.failed.connect(lambda i, v, m: (bad.__setitem__((i, v), m), order.append("failed")))
    r.finished.connect(lambda: order.append("finished"))
    r.start(paths, variants, list(endpoints), s)
    assert pump(lambda: "finished" in order)
    return r, got, bad, order


def test_results_per_cell_and_folder_prompts_off(fake):
    s = settings(prefix="P: ", suffix=" .")
    r, got, bad, order = run_runner(["a.png", "b.png"], [("sys", "one"), ("sys", "two")], s)
    assert set(got) == {(0, 0), (0, 1), (1, 0), (1, 1)} and not bad
    assert got[(0, 0)] == "P: caption one a ."  # prefix and suffix come from clean_caption
    assert got[(1, 1)] == "P: caption two b ."
    assert fake["fill_args"] and not any(fake["fill_args"])  # folder_prompts=False each time
    assert order[-1] == "finished" and order.count("finished") == 1


def test_failing_cell_does_not_stop_others(fake):
    fake["fail"] = {"bad"}
    r, got, bad, order = run_runner(["a.png"], [("", "good"), ("", "bad"), ("", "also")], settings())
    assert set(got) == {(0, 0), (0, 2)}
    assert "boom bad" in bad[(0, 1)]


def test_cancel_stops_and_nothing_after_finished(fake):
    fake["delay"] = 0.15
    r = CompareRunner()
    order = []
    r.result.connect(lambda *a: order.append("result"))
    r.failed.connect(lambda *a: order.append("failed"))
    r.finished.connect(lambda: order.append("finished"))
    r.start(["a.png", "b.png", "c.png", "d.png"], [("", "x"), ("", "y"), ("", "z")], [EP], settings())
    time.sleep(0.05)
    r.cancel()
    assert order == ["finished"]
    time.sleep(0.5)
    QApplication.processEvents()
    assert order == ["finished"]
    assert len(fake["calls"]) < 12


def test_no_endpoints_finishes_at_once(fake):
    r = CompareRunner()
    order = []
    r.finished.connect(lambda: order.append("finished"))
    r.start(["a.png"], [("", "x"), ("", "y")], [], settings())
    assert order == ["finished"]


def test_spread_over_endpoints(fake):
    eps = [dict(EP, name="a", slots=1), dict(EP, name="b", slots=1)]
    seen = set()
    orig = backend.request_with_retry

    def req(ep, *a, **k):
        seen.add(ep["name"])
        return orig(ep, *a, **k)

    backend.request_with_retry = req
    try:
        run_runner(["a.png", "b.png"], [("", "x"), ("", "y")], settings(), endpoints=eps)
    finally:
        backend.request_with_retry = orig
    assert seen == {"a", "b"}


# ---------------------------------------------------------------- the window

PROMPTS = [{"name": "Short", "system": "S1", "user": "short"}, {"name": "Long", "system": "S2", "user": "long"}]


def make(boxes, fake, n=2, endpoints=(EP,), s=None, apply=None):
    applied = []

    def default_apply(changes, label):
        applied.append((changes, label))
        return len(changes), [], []

    d = CompareDialog([f"{c}.png" for c in "abcd"[:n]], list(range(10, 10 + n)), [f"old {k}" for k in range(n)],
                      PROMPTS, ("cur sys", "cur user"), lambda: list(endpoints), apply or default_apply,
                      s or settings())
    d.applied = applied
    return d


def run_dialog(d):
    d.run()
    assert pump(lambda: not d.running)


def test_run_fills_cells_and_save_only_changed_rows(boxes, fake):
    d = make(boxes, fake)
    d.boxes[0].combo.setCurrentIndex(0)
    d.boxes[1].combo.setCurrentIndex(2)
    run_dialog(d)
    assert len(d.texts) == 4 and d.choice(0) == d.choice(1) == KEEP_CURRENT
    assert not d.save_btn.isEnabled()
    d.keep(1, 1)
    d.save()
    assert len(d.applied) == 1
    changes, label = d.applied[0]
    assert label == "compare prompts"
    assert changes == [(11, "caption long b")]  # row 10 stays: its choice was Keep current


def test_use_column_for_all(boxes, fake):
    d = make(boxes, fake, n=3)
    run_dialog(d)
    d.use_column(0)
    d.save()
    changes, _ = d.applied[0]
    assert [r for r, _t in changes] == [10, 11, 12]
    assert all(t.startswith("caption cur user") for _r, t in changes)


def test_failed_cell_is_shown_and_not_keepable(boxes, fake):
    fake["fail"] = {"long"}
    d = make(boxes, fake, n=1)
    d.boxes[1].combo.setCurrentIndex(2)
    run_dialog(d)
    assert "boom long" in d.cells[(0, 1)][0].text()
    assert not d.cells[(0, 1)][2].isEnabled()
    d.use_column(1)
    assert d.choice(0) == KEEP_CURRENT


def test_tries_mode_temperature_only_for_the_run(boxes, fake):
    s = settings(temperature=0)
    d = make(boxes, fake, s=s)
    d.mode.setCurrentIndex(1)
    d.count.setValue(3)
    run_dialog(d)
    assert len(d.texts) == 6
    assert {c[3] for c in fake["calls"]} == {0.8}
    assert s["temperature"] == 0 and d.s["temperature"] == 0


def test_tries_mode_keeps_set_temperature(boxes, fake):
    d = make(boxes, fake, s=settings(temperature=0.4))
    d.mode.setCurrentIndex(1)
    run_dialog(d)
    assert {c[3] for c in fake["calls"]} == {0.4}


def test_closing_while_running_cancels(boxes, fake):
    fake["delay"] = 0.2
    d = make(boxes, fake)
    d.run()
    assert d.running
    d.reject()
    assert not d.running and not d.runner.active
    n = len(fake["calls"])
    time.sleep(0.6)
    QApplication.processEvents()
    assert not d.texts and d.applied == []
    assert len(fake["calls"]) <= n + 4


def test_stop_button_cancels_and_marks_cells(boxes, fake):
    fake["delay"] = 0.2
    d = make(boxes, fake)
    d.run()
    d.stop()
    assert not d.running
    assert all(c[0].text() == "Stopped" for c in d.cells.values())


def test_no_endpoints_message_and_no_run(boxes, fake):
    d = make(boxes, fake, endpoints=())
    d.run()
    assert not d.running and "not loaded" in d.message.text()
    assert d.cells == {}


def test_get_endpoints_reason_is_shown(boxes, fake):
    d = make(boxes, fake)

    def bad():
        raise RuntimeError("No server is set up")

    d.get_endpoints = bad
    d.run()
    assert not d.running and d.message.text() == "No server is set up"


def test_save_shows_errors_then_closes(boxes, fake, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda p, t, text, *a: shown.append(text)))
    d = make(boxes, fake, apply=lambda ch, label: (0, ["disk full"], ["a.txt"]))
    run_dialog(d)
    d.use_column(0)
    d.save()
    assert shown and "disk full" in shown[0] and "a.txt" in shown[0]
    assert d.result() == QDialog.Accepted
