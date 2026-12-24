"""2.3.0: Stop on a real DetachedInstance that is still being checked after the launcher started."""
from __future__ import annotations

import pytest

import ui_support
from rulz_comfy_launcher.instance import State
from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.ui import stop_dialogs
from test_detached import BOOT, _window, entry, qapp, rig, spin   # noqa: F401


@pytest.mark.parametrize("answer, alive", [("cancel", True), ("now", True), ("cancel", False)])
def test_stop_during_the_check_looks_and_asks(qapp, tmp_path, monkeypatch, rig, answer, alive):   # noqa: F811
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    looks, asked = [], []

    class Look:
        def cancel(self):
            pass
    window.status_poller.read_queue = lambda url, done, ms: (looks.append((url, done)), Look())[1]
    monkeypatch.setattr(stop_dialogs, "ask_when", lambda *a, **k: asked.append(a[1:]) or answer)
    try:
        inst = window.manager.instance(p.id)
        window._stop_current()
        assert inst.state == State.STARTING and looks[0][0] == "http://127.0.0.1:18994"
        looks[0][1]((1, 0))
        assert len(asked) == 1 and asked[0][-1] is False        # now or not at all
        assert inst.state == (State.STOPPING if answer == "now" else State.STARTING)
        spin()
        rig.commands[0].answer(0, "Ubuntu-24.04\n")
        said = f"alive 0 321 98765 {BOOT}" if alive else "gone 0"
        rig.bash("rcl_check")[-1].answer(0, f"{said}\nrcl-check-done\n")
        expected = State.STOPPED if not alive else State.STOPPING if answer == "now" else State.RUNNING
        assert inst.state == expected and len(asked) == 1
        assert window.guard.tracker.busy_ids() == ([p.id] if expected == State.RUNNING else [])
    finally:
        window.manager.release_detached()
        ui_support.close_window(window)
