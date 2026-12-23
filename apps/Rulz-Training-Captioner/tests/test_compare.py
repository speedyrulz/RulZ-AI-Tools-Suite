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
    r.result.connect(lambda r_, i, v, t: (got.__setitem__((i, v), t), order.append("result")))
    r.failed.connect(lambda r_, i, v, m: (bad.__setitem__((i, v), m), order.append("failed")))
    r.finished.connect(lambda *_: order.append("finished"))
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
    r.finished.connect(lambda *_: order.append("finished"))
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
    r.finished.connect(lambda *_: order.append("finished"))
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


def test_down_server_cell_is_not_lost_when_the_healthy_worker_has_left(monkeypatch, fake):
    eps = [dict(EP, name="a", slots=1), dict(EP, name="b", slots=1)]

    def req(ep, b64, system, user, s, session, wait=None):
        if ep["name"] == "a":
            time.sleep(0.3)
            raise backend.EndpointDown("a is down")
        return "ok " + user, "stop"

    monkeypatch.setattr(backend, "request_with_retry", req)
    r, got, bad, order = run_runner(["a.png"], [("", "x"), ("", "y")], settings(), endpoints=eps)
    assert set(got) == {(0, 0), (0, 1)} and not bad  # the healthy worker waited for the cell and took it


def test_down_server_cell_goes_to_the_live_worker_still_running(monkeypatch, fake):
    eps = [dict(EP, name="a", slots=1), dict(EP, name="b", slots=1)]

    def req(ep, b64, system, user, s, session, wait=None):
        if ep["name"] == "a":
            raise backend.EndpointDown("a is down")
        time.sleep(0.3)
        return "ok " + user, "stop"

    monkeypatch.setattr(backend, "request_with_retry", req)
    r, got, bad, order = run_runner(["a.png"], [("", "x"), ("", "y")], settings(), endpoints=eps)
    assert set(got) == {(0, 0), (0, 1)} and not bad


def test_an_old_run_cannot_finish_a_new_one(fake):
    fake["delay"] = 0.1
    r = CompareRunner()
    order = []
    r.result.connect(lambda *a: order.append("result"))
    r.finished.connect(lambda *_: order.append("finished"))
    r.start(["a.png"], [("", "x")], [EP], settings())
    time.sleep(0.03)
    r.cancel()
    fake["delay"] = 0.6
    r.start(["a.png"], [("", "y")], [EP], settings())
    time.sleep(0.3)  # the first run's worker has come back by now
    QApplication.processEvents()
    assert r.active and order == ["finished"]
    assert pump(lambda: order == ["finished", "result", "finished"], 3)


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
    assert not d.running and "not loaded" in d.message.text() and "Start Servers" in d.message.text()
    assert all(c[0].text() == "Not run yet" for c in d.cells.values())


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


def test_rows_are_shown_before_the_first_run(boxes, fake):
    d = make(boxes, fake)
    assert len(d.cells) == 4 and not d.running
    assert d.cells[(0, 0)][0].text() == "Not run yet"
    assert not d.cells[(0, 0)][2].isEnabled()
    d.count.setValue(3)
    assert len(d.cells) == 6


def test_columns_default_to_different_saved_prompts(boxes, fake):
    d = make(boxes, fake)
    assert d.boxes[0].combo.currentData() is None
    assert d.boxes[1].combo.currentData() == 0 and d.boxes[2].combo.currentData() == 1
    assert d.variants()[0] != d.variants()[1]
    assert "second prompt" not in d.hint.text()


def test_a_saved_prompt_equal_to_the_current_one_is_skipped(boxes, fake):
    d = CompareDialog(["a.png"], [1], ["x"], PROMPTS, ("S1", "short"), lambda: [EP], lambda c, l: (0, [], []),
                      settings())
    assert d.boxes[1].combo.currentData() == 1


def test_no_saved_prompt_keeps_current_and_hints(boxes, fake):
    d = CompareDialog(["a.png"], [1], ["x"], [], ("S", "u"), lambda: [EP], lambda c, l: (0, [], []), settings())
    assert d.boxes[1].combo.currentData() is None
    assert "Pick or edit a second prompt to compare" in d.hint.text()


def test_one_primary_button_run_then_save(boxes, fake):
    d = make(boxes, fake)
    assert d.run_btn.objectName() == "primary" and d.save_btn.objectName() != "primary"
    run_dialog(d)
    assert d.save_btn.objectName() == "primary" and d.run_btn.objectName() != "primary"


def test_stale_signals_of_a_stopped_run_are_ignored(boxes, fake):
    d = make(boxes, fake, n=1)
    d.boxes[1].combo.setCurrentIndex(1)
    d.run()
    old = d.run_id
    d.stop()
    d.run()
    assert d.run_id != old and d.running
    d._on_result(old, 0, 0, "text of the old run")  # queued from the first run, lands after the second began
    d._on_failed(old, 0, 1, "old failure")
    d._on_finished(old)
    assert (0, 0) not in d.texts and d.running
    assert pump(lambda: not d.running)
    assert "old" not in d.texts[(0, 0)] and len(d.texts) == 2


def test_dialog_closed_with_signals_in_flight_is_quiet(boxes, fake):
    fake["delay"] = 0.05
    d = make(boxes, fake)
    d.run()
    d.reject()
    time.sleep(0.2)
    QApplication.processEvents()
    assert d.texts == {}


def test_all_servers_down_fails_everything_at_once(monkeypatch, fake):
    eps = [dict(EP, name="a", slots=2), dict(EP, name="b", slots=2)]
    calls = []

    def req(ep, b64, system, user, s, session, wait=None):
        calls.append(ep["name"])
        raise backend.EndpointDown(ep["name"] + " refused")

    monkeypatch.setattr(backend, "request_with_retry", req)
    r, got, bad, order = run_runner(["a.png", "b.png", "c.png"], [("", "x"), ("", "y")], settings(), endpoints=eps)
    assert not got and len(bad) == 6
    assert len(calls) <= 4  # one try per worker, not one per cell
    assert all("refused" in m for m in bad.values())


def test_a_listed_server_without_a_worker_takes_over(monkeypatch, fake):
    eps = [dict(EP, name="a", slots=1), dict(EP, name="b", slots=1), dict(EP, name="c", slots=1)]

    def req(ep, b64, system, user, s, session, wait=None):
        if ep["name"] in ("a", "b"):
            raise backend.EndpointDown(ep["name"] + " down")
        return "ok " + user, "stop"

    monkeypatch.setattr(backend, "request_with_retry", req)
    r, got, bad, order = run_runner(["a.png"], [("", "x"), ("", "y")], settings(), endpoints=eps)
    assert set(got) == {(0, 0), (0, 1)} and not bad


def test_runner_signals_carry_the_run_id(fake):
    r = CompareRunner()
    ids = []
    r.result.connect(lambda rid, *a: ids.append(rid))
    r.finished.connect(lambda rid: ids.append(rid))
    # wait for the finished signal itself: the runner is inactive a moment before it is sent
    first = r.start(["a.png"], [("", "x")], [EP], settings())
    assert pump(lambda: ids.count(first) == 2)
    second = r.start(["a.png"], [("", "x")], [EP], settings())
    assert pump(lambda: ids.count(second) == 2)
    assert second != first and ids == [first, first, second, second]
