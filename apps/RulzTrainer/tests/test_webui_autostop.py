"""webui.autostop_tick: what the queue thread tells machine.AutoStop on a rented instance."""
import pytest

pytest.importorskip("nicegui")
import webui  # noqa: E402
from rulztrainer import machine  # noqa: E402


@pytest.fixture
def stop(tmp_path, monkeypatch):
    calls = []
    auto = machine.AutoStop(tmp_path / "_autostop.json", grace=0, stop=lambda: (calls.append(1), (True, "stopped"))[1])
    monkeypatch.setattr(webui, "AUTOSTOP", auto)
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui.QUEUE, "snapshot", lambda strict=False: {"waiting": []})
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    auto.calls = calls
    return auto


@pytest.mark.parametrize("busy", ["test", "score"])
def test_a_test_or_a_score_run_holds_the_stop_off(stop, monkeypatch, busy):
    stop.arm(running=True)
    if busy == "test":
        monkeypatch.setattr(webui, "lt_live_test", lambda: {"id": "t"})
    else:
        monkeypatch.setattr(webui.scoreruns, "holder", lambda root: "s1")
    for _ in range(3):
        assert webui.autostop_tick() is None
    assert not stop.calls and stop.armed
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    webui.autostop_tick()  # the wait starts
    assert webui.autostop_tick() == (True, "stopped") and stop.calls == [1]


def test_an_unarmed_switch_does_not_look_for_tests(stop, monkeypatch):
    monkeypatch.setattr(webui, "lt_live_test", lambda: pytest.fail("looked"))
    assert webui.autostop_tick() is None


def test_a_queue_file_that_cannot_be_read_holds_the_stop_off(stop, monkeypatch):
    def held(strict=False):
        if strict:
            raise PermissionError(13, "held")
        return {"waiting": []}

    stop.arm(running=True)
    monkeypatch.setattr(webui.QUEUE, "snapshot", held)  # (runs may wait in it)
    for _ in range(3):
        assert webui.autostop_tick() is None
    assert not stop.calls and stop.armed
