"""The /_rulz/status route rulz_tray.py asks before it quits the app: {"busy", "what", "urls"}."""
import asyncio

from rulz_optimizer import main as app_main
from rulz_optimizer.ui import common


def test_strict_port_message_only_with_the_variable():
    assert app_main.strict_port_message(8775, {}) is None
    assert app_main.strict_port_message(8775, {"RULZ_STRICT_PORT": "0"}) is None
    assert app_main.strict_port_message(8775, {"RULZ_STRICT_PORT": "1"}) == "Port 8775 is in use by another program."


def test_idle_is_not_busy():
    assert common.rulz_status() == {"busy": False, "what": "", "urls": []}


def test_a_running_call_is_busy_and_ends_idle(monkeypatch):
    seen = []

    async def fake_io_bound(fn, *a, **k):
        seen.append(common.rulz_status())
        return fn(*a, **k)

    monkeypatch.setattr(common.run, "io_bound", fake_io_bound)

    def validate(path):
        return True, "ok"

    assert asyncio.run(common.io(validate, "x")) == (True, "ok")
    assert seen == [{"busy": True, "what": "A config check", "urls": []}]
    assert common.rulz_status()["busy"] is False


def test_a_failing_call_still_clears_the_busy_flag(monkeypatch):
    async def fake_io_bound(fn, *a, **k):
        return fn(*a, **k)

    monkeypatch.setattr(common.run, "io_bound", fake_io_bound)

    def ask():
        raise RuntimeError("boom")

    try:
        asyncio.run(common.io(ask))
    except RuntimeError:
        pass
    assert common.rulz_status()["busy"] is False


def test_other_calls_are_not_busy(monkeypatch):
    seen = []

    async def fake_io_bound(fn, *a, **k):
        seen.append(common.rulz_status()["busy"])
        return fn(*a, **k)

    monkeypatch.setattr(common.run, "io_bound", fake_io_bound)

    def find_runs():
        return []

    asyncio.run(common.io(find_runs))
    assert seen == [False]
