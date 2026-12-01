"""The Monitor's "When all work is done" card (0.11, part D): its text from watchers.after_queue_view(), its
arm / disarm / cancel handlers (a fake watchers module), and the local-viewer rule. No real power action runs."""
from __future__ import annotations

import asyncio
import sys
import time
import types
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rulzmusic.webui import monitor_page, state  # noqa: E402

lines = monitor_page.after_queue_lines


@pytest.fixture(autouse=True)
def dry_env(monkeypatch):
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")


@pytest.fixture
def fake_watchers(monkeypatch):
    mod = types.ModuleType("rulzmusic.webui.watchers")
    mod.calls = []
    mod.view = {"armed": False, "action": "nothing", "command": "", "state": "idle", "seconds_left": None,
                "blockers": [], "rented": (0, 0.0)}
    mod.after_queue_view = lambda: dict(mod.view)
    mod.after_queue_arm = lambda action, command="": mod.calls.append(("arm", action, command))
    mod.after_queue_disarm = lambda: mod.calls.append(("disarm",))
    mod.after_queue_cancel = lambda: mod.calls.append(("cancel",))
    monkeypatch.setitem(sys.modules, "rulzmusic.webui.watchers", mod)
    import rulzmusic.webui as pkg
    monkeypatch.setattr(pkg, "watchers", mod, raising=False)
    return mod


# ---------------------------------------------------------------- the text


def test_idle_is_not_armed():
    assert lines({"armed": False, "state": "idle"}) == ["Not armed."]
    assert lines({}) == ["Not armed."]
    assert lines({"armed": True, "state": "idle"}) == ["Not armed."]


def test_waiting_with_blockers_lists_them():
    out = lines({"armed": True, "state": "waiting", "blockers": ["a run is still running", "a send is in progress"]})
    assert out == ["Waiting for: a run is still running; a send is in progress"]


def test_waiting_with_no_blockers():
    assert lines({"armed": True, "state": "waiting", "blockers": []}) == [
        "Nothing is running; the action waits for the next work to finish."]


def test_settling():
    assert lines({"armed": True, "state": "settling"}) == [
        "All work looks done. Checking it stays done for 90 seconds."]


@pytest.mark.parametrize("action,text", [("sleep", "Go to sleep in 42 s"), ("hibernate", "Hibernate in 42 s"),
                                         ("shutdown", "Shut down in 42 s"), ("command", "Run your command in 42 s")])
def test_counting_names_the_action_and_the_seconds(action, text):
    assert lines({"armed": True, "action": action, "state": "counting", "seconds_left": 42}) == [text]


def test_rented_instances_are_always_mentioned_when_there_are_any():
    rented = "2 of this app's vast.ai instances are still rented ($0.75/h). They are not stopped by this."
    assert lines({"armed": False, "state": "idle", "rented": (2, 0.75)}) == ["Not armed.", rented]
    assert lines({"armed": True, "state": "waiting", "blockers": ["x"], "rented": (2, 0.75)})[-1] == rented
    assert lines({"armed": True, "action": "sleep", "state": "counting", "seconds_left": 3,
                  "rented": [2, 0.75]})[-1] == rented
    assert len(lines({"armed": False, "state": "idle", "rented": (0, 0.0)})) == 1


# ---------------------------------------------------------------- the handlers


def test_arm_disarm_cancel_call_the_watchers(fake_watchers):
    assert monitor_page.power_arm("sleep", "ignored", local=True) == (True, "Armed: Sleep.")
    assert monitor_page.power_arm("command", "  backup.bat ", local=True)[0]
    assert monitor_page.power_disarm(local=True) == (True, "Disarmed.")
    assert monitor_page.power_cancel(local=True) == (True, "Cancelled.")
    assert fake_watchers.calls == [("arm", "sleep", ""), ("arm", "command", "backup.bat"), ("disarm",), ("cancel",)]


def test_arm_refuses_nothing_an_unknown_action_and_an_empty_command(fake_watchers):
    for action, command in (("nothing", ""), ("explode", ""), ("command", ""), ("command", "   ")):
        ok, msg = monitor_page.power_arm(action, command, local=True)
        assert not ok and msg
    assert fake_watchers.calls == []


def test_a_remote_viewer_is_refused_and_nothing_is_called(fake_watchers):
    for fn, args in ((monitor_page.power_arm, ("shutdown", "")), (monitor_page.power_disarm, ()),
                     (monitor_page.power_cancel, ())):
        assert fn(*args, local=False) == (False, monitor_page.REMOTE_ONLY_NOTE)
    assert fake_watchers.calls == []


def test_without_a_request_the_handlers_refuse(fake_watchers):
    assert monitor_page.request_is_local() is False  # no page, no request: never local
    assert monitor_page.power_arm("sleep") == (False, monitor_page.REMOTE_ONLY_NOTE)
    assert fake_watchers.calls == []


def test_a_missing_watchers_module_says_not_available(monkeypatch):
    monkeypatch.setitem(sys.modules, "rulzmusic.webui.watchers", None)  # import fails
    import rulzmusic.webui as pkg
    monkeypatch.delattr(pkg, "watchers", raising=False)
    assert monitor_page.power_arm("sleep", local=True) == (False, monitor_page.NO_WATCHERS_NOTE)


def test_a_failing_watchers_call_returns_a_sentence(fake_watchers):
    def boom(*a, **k):
        raise RuntimeError("The queue is busy.")

    fake_watchers.after_queue_arm = boom
    assert monitor_page.power_arm("sleep", local=True) == (False, "That did not work.")  # vastui.sentence: never a raw exception


# ---------------------------------------------------------------- the page

pytest.importorskip("nicegui")
pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


def present(user, **find) -> bool:
    try:
        return bool(user.find(**find).elements)
    except AssertionError:
        return False


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def sim_env(tmp_path, monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    yield state.reset()


@pytest.mark.anyio
async def test_the_card_shows_the_live_text_and_its_buttons_call_the_watchers(sim_env, fake_watchers):
    fake_watchers.view.update(armed=True, action="sleep", state="waiting", blockers=["a run is still running"])
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("When all work is done", retries=40)
        await user.should_see("Waiting for: a run is still running", retries=40)
        assert not present(user, kind=ui.button, content="Cancel")  # no countdown: no Cancel
        user.find(kind=ui.button, content="Disarm").click()
        assert await wait_until(lambda: ("disarm",) in fake_watchers.calls)
        fake_watchers.view.update(armed=True, action="shutdown", state="counting", seconds_left=30, blockers=[])
        await user.should_see("Shut down in 30 s", retries=80)
        user.find(kind=ui.button, content="Cancel").click()
        assert await wait_until(lambda: ("cancel",) in fake_watchers.calls)
