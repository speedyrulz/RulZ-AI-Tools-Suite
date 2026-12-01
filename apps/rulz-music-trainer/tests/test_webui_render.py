"""The Fleet tab's "Render on this PC" row (0.10.0, part E): it is on a Music Trainer card and not on a RulZ AI Trainer
card, the GPU list is filled by UUID key, the switch starts the helper with the picked GPUs (or warns and flips back),
a saved GPU that is gone is not passed, the status line and the disabled select follow the helper, and shutdown stops
every helper. A fake RenderHelpers stands in for the helper: no subprocess, no nvidia-smi, no GPU."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast", Path(__file__).parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip("nicegui")
pytest.importorskip("nicegui.testing.user_simulation")

from rulzmusic import renderhelper_ctl as ctl  # noqa: E402
from rulzmusic.webui import fleet_page  # noqa: E402
from test_webui_fleet import (  # noqa: E402,F401
    FakeFleet, Holder, anyio_backend, env, inst, open_fleet, simulate, wait_until)

GPU_A = {"index": 0, "name": "RTX 5090", "uuid": "GPU-aaaa1111", "pci_bus_id": "1", "total_gb": 32.0, "free_gb": 30.0}
GPU_B = {"index": 1, "name": "RTX 4090", "uuid": "GPU-bbbb2222", "pci_bus_id": "2", "total_gb": 24.0, "free_gb": 20.0}
KEY_A, KEY_B = ctl.gpu_key(GPU_A), ctl.gpu_key(GPU_B)


class FakeHelpers:
    def __init__(self, gpus=None, error=""):
        self.gpus, self.error = list(gpus if gpus is not None else [GPU_A, GPU_B]), error
        self.cached = []
        self.up: dict[str, list] = {}
        self.calls: list[tuple] = []
        self.refuse = ""
        self.views: dict[str, dict] = {}

    def cached_gpus(self):
        return list(self.cached)

    def list_gpus(self, force=False):
        self.calls.append(("list_gpus", force))
        self.cached = list(self.gpus)
        return list(self.gpus), self.error

    def running(self, iid):
        return str(iid) in self.up

    def start(self, iid, gpus):
        self.calls.append(("start", iid, list(gpus)))
        if self.refuse:
            raise ctl.Refused(self.refuse)
        self.up[str(iid)] = list(gpus)
        return ["cmd"]

    def stop(self, iid, wait=10.0):
        self.calls.append(("stop", iid))
        self.up.pop(str(iid), None)

    def stop_all(self):
        self.calls.append(("stop_all",))
        self.up.clear()

    def view(self, iid):
        if str(iid) in self.views:
            return self.views[str(iid)]
        run = self.running(iid)
        if run:
            return {"running": True, "word": "Ready", "icon": "check_circle", "level": "ok", "text": "3 rounds done",
                    "gpu_name": "RTX 5090"}
        return {"running": False, "word": "Stopped", "icon": "stop_circle", "level": "", "text": "", "gpu_name": ""}


@pytest.fixture
def helpers(monkeypatch):
    fake = FakeHelpers()
    monkeypatch.setattr(fleet_page, "RENDER_HELPERS", fake)
    monkeypatch.setattr(fleet_page, "_RENDER_PREF", {})
    return fake


def els(user, marker):
    try:
        return list(user.find(marker=marker).elements)
    except AssertionError:  # the simulation raises when nothing carries the marker
        return []


def gpu_select(user, iid):
    (sel,) = els(user, f"fleet-render-gpu-{iid}")
    return sel


@pytest.mark.anyio
async def test_the_row_is_on_a_music_trainer_card_and_not_on_a_rulz_trainer_card(env, helpers):
    Holder.fleet = FakeFleet([inst(7, rt=True), inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        await user.should_see("Render on this PC")
        assert els(user, "fleet-render-8") and els(user, "fleet-render-gpu-8") and els(user, "fleet-render-refresh-8")
        assert not els(user, "fleet-render-7") and not els(user, "fleet-render-gpu-7")
        assert helpers.calls == []  # building a card runs nothing


@pytest.mark.anyio
async def test_refresh_lists_the_gpus_into_the_select_by_key(env, helpers):
    Holder.fleet = FakeFleet([inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        user.find(marker="fleet-render-refresh-8").click()
        assert await wait_until(lambda: ("list_gpus", True) in helpers.calls)
        sel = gpu_select(user, 8)
        assert await wait_until(lambda: {KEY_A, KEY_B} <= set(_option_values(sel)))


def _option_values(sel) -> list:
    opts = sel.options
    if isinstance(opts, dict):
        return list(opts)
    return [o["value"] if isinstance(o, dict) else o for o in opts]


@pytest.mark.anyio
async def test_switch_on_with_no_gpu_picked_warns_and_flips_back(env, helpers):
    Holder.fleet = FakeFleet([inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        (sw,) = els(user, "fleet-render-8")
        sw.value = True
        assert await wait_until(lambda: user.notify.contains("Pick the GPU"))
        assert await wait_until(lambda: sw.value is False)
        assert not [c for c in helpers.calls if c[0] == "start"]


@pytest.mark.anyio
async def test_switch_on_starts_the_helper_with_the_dicts_of_the_picked_keys(env, helpers):
    Holder.fleet = FakeFleet([inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        user.find(marker="fleet-render-refresh-8").click()
        assert await wait_until(lambda: ("list_gpus", True) in helpers.calls)
        sel = gpu_select(user, 8)
        assert await wait_until(lambda: KEY_B in _option_values(sel))
        sel.value = [KEY_B]
        (sw,) = els(user, "fleet-render-8")
        sw.value = True
        assert await wait_until(lambda: [c for c in helpers.calls if c[0] == "start"])
        start = [c for c in helpers.calls if c[0] == "start"][0]
        assert start[1] == 8 and start[2] == [GPU_B]  # the dict of the picked key, nothing else
        assert user.notify.contains("rendering on RTX 4090")
        # running: the select is locked, and the status shows the view's word and text
        assert await wait_until(lambda: not sel.enabled)
        (word,) = els(user, "fleet-render-word-8")
        (text,) = els(user, "fleet-render-text-8")
        assert await wait_until(lambda: word.text == "Ready" and "3 rounds done" in text.text and "RTX 5090" in text.text)
        # off: stop(iid)
        sw.value = False
        assert await wait_until(lambda: ("stop", 8) in helpers.calls)
        assert await wait_until(lambda: sel.enabled)


@pytest.mark.anyio
async def test_a_refused_start_warns_and_flips_back(env, helpers):
    helpers.refuse = "GPU 1 (RTX 4090) is already rendering for instance 9. Pick another GPU, or turn that one off first."
    fleet_page._RENDER_PREF["8"] = [KEY_B]
    Holder.fleet = FakeFleet([inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        (sw,) = els(user, "fleet-render-8")
        sw.value = True
        assert await wait_until(lambda: user.notify.contains("already rendering"))
        assert await wait_until(lambda: sw.value is False)
        assert not helpers.running(8)


@pytest.mark.anyio
async def test_a_saved_key_whose_gpu_is_gone_is_not_passed(env, helpers):
    helpers.gpus = [GPU_A]
    fleet_page._RENDER_PREF["8"] = [KEY_B, KEY_A]  # B was unplugged since it was picked
    Holder.fleet = FakeFleet([inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        (sw,) = els(user, "fleet-render-8")
        sw.value = True
        assert await wait_until(lambda: [c for c in helpers.calls if c[0] == "start"])
        assert [c for c in helpers.calls if c[0] == "start"][0][2] == [GPU_A]
    # and when nothing is left, the notice says the pick is gone
    helpers.calls.clear()
    helpers.up.clear()
    fleet_page._RENDER_PREF["8"] = [KEY_B]
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        (sw,) = els(user, "fleet-render-8")
        sw.value = True
        assert await wait_until(lambda: user.notify.contains("no longer on this PC"))
        assert not [c for c in helpers.calls if c[0] == "start"]


@pytest.mark.anyio
async def test_a_running_helper_shows_its_state_and_locks_the_select(env, helpers):
    helpers.up["8"] = [GPU_A]
    helpers.views["8"] = {"running": True, "word": "Rendering", "icon": "autorenew", "level": "ok",
                          "text": "probe-set · 2 rounds done", "gpu_name": "RTX 5090"}
    Holder.fleet = FakeFleet([inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-8", retries=30)
        (sw,) = els(user, "fleet-render-8")
        (word,) = els(user, "fleet-render-word-8")
        (text,) = els(user, "fleet-render-text-8")
        assert sw.value is True
        assert not gpu_select(user, 8).enabled
        assert word.text == "Rendering" and text.text == "RTX 5090 · probe-set · 2 rounds done"


def test_shutdown_stops_every_helper(monkeypatch):
    fake = FakeHelpers()
    monkeypatch.setattr(fleet_page, "RENDER_HELPERS", fake)
    fleet_page.stop_render_helpers()
    assert fake.calls == [("stop_all",)]
    monkeypatch.setattr(fleet_page, "RENDER_HELPERS", None)
    fleet_page.stop_render_helpers()  # nothing was ever started: nothing to stop


def test_the_helpers_are_one_per_process_and_stopped_on_shutdown_and_at_exit(monkeypatch):
    hooks: list[tuple] = []
    monkeypatch.setattr(fleet_page, "RENDER_HELPERS", None)
    monkeypatch.setattr(fleet_page.renderhelper_ctl, "RenderHelpers", lambda: FakeHelpers())
    monkeypatch.setattr(fleet_page.nicegui_app, "on_shutdown", lambda fn: hooks.append(("shutdown", fn)))
    monkeypatch.setattr(fleet_page.atexit, "register", lambda fn: hooks.append(("exit", fn)))
    first = fleet_page.render_helpers()
    assert fleet_page.render_helpers() is first
    assert hooks == [("shutdown", fleet_page.stop_render_helpers), ("exit", fleet_page.stop_render_helpers)]
    fleet_page.stop_render_helpers()
    assert first.calls == [("stop_all",)]
    monkeypatch.setattr(fleet_page, "RENDER_HELPERS", None)
