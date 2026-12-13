# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit, so this file must run
# after the trainer tests (alphabetically).
"""Export page: the GGUF base cache size and its Clear button (with confirm), and Force stop for a running export."""
import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from rulzllm.webui import jobs, state

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_interaction import UserInteraction  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
HEX = "0123456789abcdef"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def click_newest(user, content: str) -> None:
    """Click the newest button with this text: a confirm dialog that was answered stays in the page, and user.find().click()
    would pick the oldest one."""
    found = user.find(kind=ui.button, content=content).elements
    UserInteraction(user, {max(found, key=lambda e: e.id)}, None).click()


class FakeExport(jobs.ExportJob):
    """An export job that says it is running (or not) and records force_stop calls."""

    running = False
    stop_calls = 0
    stop_result: object = True

    def is_running(self) -> bool:
        return self.running

    def force_stop(self):
        self.stop_calls += 1
        if isinstance(self.stop_result, Exception):
            raise self.stop_result
        self.running = False
        return self.stop_result


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    cache_root = tmp_path / "cache-root"
    monkeypatch.setenv("RULZ_LLM_TRAINER_CACHE", str(cache_root))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = [], True
    st.export = FakeExport(folder=app_dir, cwd=tmp_path, command=lambda cfg, work, **kw: ["python", "-c", "pass"])
    jobs.link_jobs(st.jobs, st.fit, st.export)
    cache = cache_root / "gguf-base"
    cache.mkdir(parents=True)
    caplog.set_level(logging.ERROR)
    yield {"state": st, "cache": cache, "tmp": tmp_path}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def fill_cache(cache: Path, n: int = 3, size: int = 1024 * 1024) -> list[Path]:
    files = []
    for i in range(n):
        f = cache / f"model{i}-{HEX}-f16.gguf"
        f.write_bytes(b"x" * size)
        files.append(f)
    (cache / "fingerprints.json").write_text(json.dumps({"version": 1, "entries": {}}), encoding="utf-8")
    return files


async def test_clear_cache_asks_first_and_cancel_deletes_nothing(env):
    files = fill_cache(env["cache"])
    async with simulate() as user:
        await user.open("/export")
        await user.should_see("3 cached base GGUFs, 0.0 GB.")
        user.find(marker="clear-cache-button").click()
        await user.should_see("Delete 3 cached base GGUFs (0.0 GB)? The logits check converts the base again next time.")
        click_newest(user, "Cancel")
        await asyncio.sleep(0.5)
        assert all(f.is_file() for f in files)
        user.find(marker="clear-cache-button").click()
        await asyncio.sleep(0.5)  # the first (answered) dialog's text is still on the page: let the new one be built
        click_newest(user, "Delete")
        assert await wait_until(lambda: not any(f.exists() for f in files))
        await user.should_see("Deleted 3 cached base GGUFs")
        await user.should_see("Empty.")
    assert (env["cache"] / "fingerprints.json").is_file()


async def test_clear_cache_is_off_while_an_export_runs(env):
    files = fill_cache(env["cache"], 2)
    env["state"].export.running = True
    async with simulate() as user:
        await user.open("/export")
        btn = user.find(marker="clear-cache-button").elements.pop()
        assert not btn.enabled
        user.find(marker="clear-cache-button").click()
        await asyncio.sleep(0.3)
    assert all(f.is_file() for f in files)



async def test_clear_cache_is_off_while_training_runs(env, monkeypatch):
    """The trainer's own export at the end of a run runs the logits check on a cached base GGUF."""
    files = fill_cache(env["cache"], 2)
    monkeypatch.setattr(env["state"].jobs, "is_running", lambda: True)
    async with simulate() as user:
        await user.open("/export")
        assert not user.find(marker="clear-cache-button").elements.pop().enabled
    assert all(f.is_file() for f in files)

async def test_force_stop_shows_only_while_running_and_asks_first(env):
    exp = env["state"].export
    async with simulate() as user:
        await user.open("/export")
        with pytest.raises(AssertionError):  # hidden elements are not found
            user.find(marker="force-stop-button")
        exp.running = True
        await user.should_see(marker="force-stop-button", retries=100)
        user.find(marker="force-stop-button").click()
        await user.should_see("Stop the export now? Files it has not finished are not kept.")
        click_newest(user, "Cancel")
        await asyncio.sleep(0.5)
        assert exp.stop_calls == 0
        user.find(marker="force-stop-button").click()
        await asyncio.sleep(0.5)  # as above: the answered dialog's text is still on the page
        click_newest(user, "Stop export")
        await user.should_see("Export stopped")
        assert exp.stop_calls == 1
        await user.should_not_see(marker="force-stop-button", retries=100)


async def test_force_stop_error_is_shown(env):
    exp = env["state"].export
    exp.running = True
    exp.stop_result = jobs.JobError("Could not end the process: access denied")
    async with simulate() as user:
        await user.open("/export")
        user.find(marker="force-stop-button").click()
        await user.should_see("Stop the export now?")
        click_newest(user, "Stop export")
        await user.should_see("Could not end the process: access denied")
        assert exp.stop_calls == 1



def test_a_force_stopped_export_says_stopped_not_failed():
    from rulzllm.webui import export_page

    assert export_page.exit_text({"exit_code": 1, "forced": True}).startswith("The export was stopped.")
    assert export_page.exit_text({"exit_code": -9, "forced": True}).startswith("The export was stopped.")
    assert "logits check failed" in export_page.exit_text({"exit_code": 2})
    assert export_page.exit_text({"exit_code": 1}) == "The export ended with exit code 1."
