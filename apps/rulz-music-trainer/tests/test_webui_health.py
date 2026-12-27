"""The Dataset page's Health check card, in NiceGUI's user simulation (no browser, no GPU)."""
from __future__ import annotations

import asyncio
import threading

import pytest

pytest.importorskip("nicegui.testing.user_simulation")

from test_audit_webui import anyio_backend, env, make_dataset, simulate, wait_until  # noqa: E402,F401

pytestmark = pytest.mark.anyio


async def test_check_songs_lists_the_problems(env):
    ds = make_dataset(env["tmp"] / "ds", names=("one", "two"))
    (ds / "two.wav").write_bytes(b"RIFF0000WAVEjunk")
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("one.wav", retries=50)
        user.find(marker="health-check").click()
        await user.should_see("2 songs checked", retries=100)
        await user.should_see("Does not decode", retries=50)
        assert (ds / ".rulz_health.json").is_file()


class FakeCheck:
    """Stands for health.check_folder: it reads "songs" until it is stopped or let go."""

    def __init__(self, report: dict) -> None:
        self.report = report
        self.go = threading.Event()
        self.started = self.active = 0

    def __call__(self, path, long_seconds, progress, stop, **_kwargs):
        self.started += 1
        self.active += 1
        try:
            progress(2, 9, "a.wav")
            while not self.go.wait(0.02):
                if stop():
                    return {**self.report, "stopped": True}
            return self.report
        finally:
            self.active -= 1


def report_of(songs: dict[str, str]) -> dict:
    """A finished report: {song: severity of its one issue}."""
    counts = {k: list(songs.values()).count(k) for k in ("error", "warn", "info")}
    return {"stopped": False, "checked": len(songs), "flagged": counts["error"] + counts["warn"], "counts": counts,
            "dataset": [], "songs": {rel: {"issues": [{"code": "x", "severity": s, "text": f"an {s} text"}], "facts": {}}
                                     for rel, s in songs.items()}}


def one(user, marker: str):
    return next(iter(user.find(marker=marker).elements))


async def test_a_running_check_is_picked_up_by_the_next_page(env, monkeypatch):
    """Leaving the page left the check running without a Stop, and a second one could be started next to it."""
    env["state"].dataset_dir = str(make_dataset(env["tmp"] / "ds", names=("one", "two")))
    fake = FakeCheck(report_of({"one.wav": "warn"}))
    monkeypatch.setattr("rulzmusic.webui.dataset_page.health.check_folder", fake)
    try:
        async with simulate() as user:
            await user.open("/dataset")
            await user.should_see("one.wav", retries=50)
            user.find(marker="health-check").click()
            assert await wait_until(lambda: fake.active == 1)
            await user.open("/train")
            await user.open("/dataset")
            await user.should_see("Checking 3 of 9...", retries=50)
            assert not one(user, "health-check").enabled
            user.find("Stop").click()
            await user.should_see("Stopped.", retries=50)
            assert fake.started == 1 and fake.active == 0
            assert one(user, "health-check").enabled

            user.find(marker="health-check").click()  # a new one runs, and a page opened meanwhile gets its report
            assert await wait_until(lambda: fake.active == 1)
            await user.open("/dataset")
            await user.should_see("Checking 3 of 9...", retries=50)
            fake.go.set()
            await user.should_see(marker="exclude-health-one.wav", retries=50)
            assert fake.started == 2
    finally:
        fake.go.set()


async def test_the_report_of_another_folder_is_not_shown(env, monkeypatch):
    env["state"].dataset_dir = str(make_dataset(env["tmp"] / "ds", names=("one",)))
    fake = FakeCheck(report_of({"one.wav": "warn"}))
    monkeypatch.setattr("rulzmusic.webui.dataset_page.health.check_folder", fake)
    try:
        async with simulate() as user:
            await user.open("/dataset")
            await user.should_see("one.wav", retries=50)
            user.find(marker="health-check").click()
            assert await wait_until(lambda: fake.active == 1)
            first = env["state"].dataset_dir
            env["state"].dataset_dir = str(make_dataset(env["tmp"] / "other", names=("three",)))
            await user.open("/dataset")
            await user.should_see("three.wav", retries=50)
            await user.should_see(f"in {first}...", retries=50)
            fake.go.set()
            assert await wait_until(lambda: one(user, "health-check").enabled)
            await user.should_not_see(marker="exclude-health-one.wav")
            assert one(user, "health-info").text == ""
    finally:
        fake.go.set()


async def test_closing_the_app_stops_the_check(env, monkeypatch):
    """The app cancels its tasks when it closes, but a thread goes on, and the process stays until the thread ends."""
    from rulzmusic.webui import dataset_page

    fake = FakeCheck(report_of({}))
    monkeypatch.setattr("rulzmusic.webui.dataset_page.health.check_folder", fake)
    check = dataset_page.HealthCheck(str(env["tmp"]))
    task = asyncio.create_task(check.work(env["state"]))
    try:
        assert await wait_until(lambda: fake.active == 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await wait_until(lambda: fake.active == 0, 5)
    finally:
        fake.go.set()


async def test_a_long_report_is_drawn_in_parts_the_worst_first(env, monkeypatch):
    env["state"].dataset_dir = str(make_dataset(env["tmp"] / "ds", names=("one",)))
    songs = {**{f"note{i:03}.wav": "info" for i in range(120)}, **{f"warn{i:03}.wav": "warn" for i in range(120)},
             "broken.wav": "error"}
    fake = FakeCheck(report_of(songs))
    fake.go.set()
    monkeypatch.setattr("rulzmusic.webui.dataset_page.health.check_folder", fake)

    def rows() -> list[str]:
        found = [e for e in user.client.elements.values() if any(m.startswith("exclude-health-") for m in e._markers)]
        return [next(m for m in e._markers if m.startswith("exclude-"))[len("exclude-health-"):] for e in found]

    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("one.wav", retries=50)
        user.find(marker="health-check").click()
        await user.should_see("241 songs checked", retries=50)
        drawn = rows()
        assert len(drawn) == 100 and drawn[0] == "broken.wav" and all(r.startswith("warn") for r in drawn[1:])
        for expected in (200, 241):
            user.find(marker="health-more").click()
            assert await wait_until(lambda n=expected: len(rows()) == n)
        assert sorted(rows()) == sorted(songs)
        await user.should_not_see(marker="health-more")
