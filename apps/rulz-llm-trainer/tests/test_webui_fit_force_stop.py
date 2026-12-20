# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit, so this file must run
# after the trainer tests (alphabetically), like the other user_simulation test files.
"""The Train page's Force stop button for the fit check: shown while it runs, asks first, then ends it and says so."""
import asyncio
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from rulzllm.webui import jobs, state

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = [], True
    caplog.set_level(logging.ERROR)
    yield {"state": st, "app": app_dir, "tmp": tmp_path}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def waiting_fit(env):
    """A fit check that runs until it is killed (the fake trainer's `wait` mode), started the way the page starts it."""
    st = env["state"]
    st.fit = jobs.FitCheckJob(folder=env["app"], cwd=env["tmp"],
                              command=lambda cfg, work_dir, out: [sys.executable, FAKE, str(work_dir), "wait"])
    jobs.link_jobs(st.jobs, st.fit, st.export)
    work = env["tmp"] / "out" / "_checks" / "fit-test"
    st.fit.start(work, "name: x\n")
    return st.fit, work


async def notified(user, text, seconds=15.0) -> bool:
    """Whether a notification containing `text` shows up (the page's toast, kept by the simulated user)."""
    end = time.time() + seconds
    while time.time() < end:
        if user.notify.contains(text):
            return True
        await asyncio.sleep(0.05)
    return False


def wait_for(fn, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


# (confirm() leaves its closed dialog in the page, so each test answers one dialog: a second click on "Stop now" would
# press the first, finished dialog's button)

@pytest.mark.anyio
async def test_cancel_in_the_confirm_leaves_the_fit_check_running(env):
    fit, work = waiting_fit(env)
    try:
        async with simulate() as user:
            await user.open("/train")
            await user.should_see(marker="fit-force-stop")
            user.find(marker="fit-force-stop").click()
            await user.should_see("Stop the fit check now?")
            await user.should_see("Its result is not kept.")
            assert fit.is_running()  # asked first: nothing is stopped yet
            user.find(kind=ui.button, content="Cancel").click()
            await asyncio.sleep(1.0)
            assert fit.is_running()
            assert "forced" not in (fit.record() or {})
            assert not user.notify.contains("stopped")
    finally:
        fit.force_stop()


@pytest.mark.anyio
async def test_force_stop_button_stops_the_fit_check_after_the_confirm(env):
    fit, work = waiting_fit(env)
    try:
        async with simulate() as user:
            await user.open("/train")
            await user.should_see(marker="fit-force-stop")
            user.find(marker="fit-force-stop").click()
            await user.should_see("Stop the fit check now?")
            user.find(kind=ui.button, content="Stop now").click()
            assert await notified(user, "Fit check stopped")
            assert not fit.is_running()
            assert fit.record()["forced"] is True
            # the page says it was stopped, not that the fit check "did not give a result"
            await user.should_see("The fit check was stopped.", retries=100)
            await user.should_not_see("did not give a result")
            await user.should_not_see(marker="fit-force-stop")
    finally:
        fit.force_stop()


@pytest.mark.anyio
async def test_force_stop_button_is_hidden_while_no_fit_check_runs(env):
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Check fit on the GPU")
        await user.should_not_see(marker="fit-force-stop")


@pytest.mark.anyio
async def test_a_stop_that_fails_shows_the_error_text(env, monkeypatch):
    fit, work = waiting_fit(env)

    def refuse():
        raise jobs.JobError("The process 1 could not be ended (access denied). Close it in the Task Manager.")

    monkeypatch.setattr(fit, "force_stop", refuse)
    try:
        async with simulate() as user:
            await user.open("/train")
            user.find(marker="fit-force-stop").click()
            await user.should_see("Stop the fit check now?")
            user.find(kind=ui.button, content="Stop now").click()
            assert await notified(user, "could not be ended")
            assert fit.is_running()
    finally:
        monkeypatch.undo()
        fit.force_stop()
