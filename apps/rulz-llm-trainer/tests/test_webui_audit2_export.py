# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py).
"""Regression tests for the second audit's findings 36, 38, 39, 42 and 44 on the real pages, in NiceGUI's user simulation."""
from __future__ import annotations

import asyncio
import json
import sys
import time

import pytest

from rulzllm.webui import jobs, taskscores_page
from test_webui_audit import anyio_backend, env, simulate  # noqa: F401  (fixtures)

from nicegui import ui  # noqa: E402


class Suite:
    """An LLM Suite client as far as the page uses it; `active` is the run going on."""
    active: str | None = None
    stop_error: Exception | None = None

    def __init__(self) -> None:
        self.stopped: list[tuple] = []
        self.on_stop = lambda: None

    def list_models(self):
        return [{"id": "m", "name": "m"}, {"id": "m2", "name": "m2"}]

    def list_sets(self):
        return []

    def active_batch(self):
        return self.active

    def stop_batch(self, batch_id, mode="after"):
        self.on_stop()
        if self.stop_error:
            raise self.stop_error
        self.stopped.append((batch_id, mode))


def make_run(env, config="name: r\n"):  # noqa: F811
    st = env["state"]
    run = st.output_root() / "run-a"
    (run / "checkpoints" / "step-5").mkdir(parents=True)
    (run / "checkpoints" / "step-5" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": "failed", "updated": time.time()}), encoding="utf-8")
    (run / "config.yaml").write_text(config, encoding="utf-8")
    st.monitor_job = str(run)
    return run


async def wait_for(check, seconds=15.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.mark.anyio
async def test_38_compare_opens_on_a_run_with_a_utf16_probes_file(env):  # noqa: F811
    probes = env["tmp"] / "p.jsonl"
    probes.write_bytes('{"id": "a", "prompt": "hi"}\n'.encode("utf-16"))
    make_run(env, json.dumps({"eval": {"probes": str(probes)}}))
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("Blind vote tally")


@pytest.mark.anyio
async def test_39_export_opens_on_a_run_with_a_broken_config(env):  # noqa: F811
    make_run(env, "export: [\n")
    async with simulate() as user:
        await user.open("/export")
        await user.should_see("Clear GGUF cache")


@pytest.mark.anyio
async def test_42_start_comes_back_when_the_run_in_llm_suite_ends(env):  # noqa: F811
    run = make_run(env)
    (run / "exports" / "step-5-x").mkdir(parents=True)
    (run / "exports" / "step-5-x" / "a.gguf").write_bytes(b"1")
    suite = Suite()
    suite.active = "run1"
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: suite)
    env["mp"].setattr(taskscores_page, "BUSY_POLL", 0.2, raising=False)
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("run run1 is going on in it", retries=50)
        start = user.find(marker="ts-start").elements.pop()
        model = user.find(marker="ts-model").elements.pop()
        model.set_value("m2")
        await asyncio.sleep(1)
        assert not start.enabled  # still going on
        suite.active = None
        assert await wait_for(lambda: start.enabled, 5)
        assert model.value == "m2"
        await user.should_see("LLM Suite connected (2 models, 0 sets)")
        with pytest.raises(AssertionError):
            await user.should_see("is going on in it")


@pytest.mark.anyio
async def test_44_the_page_holds_llm_suites_limits(env):  # noqa: F811
    make_run(env)
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite connected", retries=50)
        assert {m: user.find(marker=m).elements.pop().max for m in ("ts-tries", "ts-minutes", "ts-per-family")} == \
            {"ts-tries": 10, "ts-minutes": 1440, "ts-per-family": 50}


@pytest.mark.anyio
@pytest.mark.parametrize("own_job", [True, False])
async def test_36_stop_leaves_a_marker_for_the_cli_unless_the_stop_failed(env, own_job):  # noqa: F811
    run = make_run(env)
    st = env["state"]
    work = run / "taskscores" / "run-1"
    if own_job:
        st.taskscores = jobs.TaskScoresJob(folder=env["app"], cwd=env["tmp"], command=lambda cfg, work, **kw: [
            sys.executable, "-c", "import time; time.sleep(60)"])
        st.taskscores.start(work, None, run_dir=str(run), adapter="a", model="m")
    work.parent.mkdir(exist_ok=True)
    score = work.parent / "scores-1.json"
    score.write_text(json.dumps({"id": "scores-1", "status": "running", "phase": "base", "active_batch_id": "run1",
                                 "updated": time.time()}), encoding="utf-8")
    marker = score.with_suffix(".stop")
    suite = Suite()
    suite.active = "run1"
    there: list[bool] = []
    suite.on_stop = lambda: there.append(marker.exists())  # it must be there before LLM Suite is asked
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: suite)
    try:
        async with simulate() as user:
            await user.open("/compare")
            user.find(kind=ui.tab, content="Task scores").click()
            await user.should_see("LLM Suite connected", retries=50)
            suite.stop_error = RuntimeError("gone")
            user.find(marker="ts-stop").click()
            assert await wait_for(lambda: there)
            await user.should_see("did not stop run run1", retries=50)
            assert there == [True] and not marker.exists()
            suite.stop_error = None
            user.find(marker="ts-stop").click()
            assert await wait_for(lambda: suite.stopped)
            assert there == [True, True] and marker.exists() and suite.stopped == [("run1", "after")]
    finally:
        if own_job:
            jobs._kill_tree(st.taskscores._proc)  # noqa: SLF001
