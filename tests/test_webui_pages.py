"""Every page builds, and the pages drive the (fake) trainer: start, monitor, stop, resume, check, export.

Uses NiceGUI's user simulation (`nicegui.testing.user_simulation`) under anyio, so it needs neither a browser nor
pytest-asyncio."""
import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzllm.webui import jobs, state  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):  # NiceGUI 3.18 leaves it unset in the simulation
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def anyio_backend():
    return "asyncio"


def train_cmd(mode):
    return lambda cfg, job_dir, resume=False: [sys.executable, FAKE, str(job_dir), mode, "resume" if resume else "start"]


def tool_cmd(mode):
    return lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), mode]


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path, command=train_cmd("quick"))
    st.fit = jobs.FitCheckJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("fit"))
    st.export = jobs.ExportJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("export"))
    st.prep = jobs.DataCheckJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("report"))
    st.plan = jobs.FitPlanJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("plan"))
    jobs.link_jobs(st.jobs, st.fit, st.export)
    out = app_dir / "output"
    old = out / "old-run"
    (old / "checkpoints" / "step-10").mkdir(parents=True)
    (old / "checkpoints" / "step-10" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (old / "train.log").write_text("12:00:00 step 10/10  loss 0.9\n", encoding="utf-8")
    (old / "status.json").write_text(json.dumps({
        "state": "done", "step": 10, "steps": 10, "epoch": 2.0, "loss": 0.5, "avg_loss": 0.6, "lr": 1e-5,
        "losses": [[1, 1.0], [10, 0.5]], "held_out": [[0, 1.4], [10, 1.02]], "tokens_per_s": 540.0, "eta_seconds": 0,
        "vram_peak_gb": 12.63, "vram_peak_reserved_gb": 14.1, "vram_limit": {"limit_gb": 14.8, "card_gb": 15.9},
        "kept_blocks": 1, "kept_source": "auto", "checkpoints": ["checkpoints/step-10"],
        "data": {"train": 141, "held_out": 17, "turns": {"trained": 2735}}, "train_samples": 141, "held_out_samples": 17,
        "started": 1.0, "updated": 2.0}), encoding="utf-8")
    caplog.set_level(logging.ERROR)
    yield {"state": st, "app": app_dir, "out": out, "old": old, "tmp": tmp_path}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


async def test_every_page_builds(env):
    async with simulate() as user:
        for path, text in (("/data", "Check data"), ("/train", "Start training"), ("/monitor", "Earlier runs"),
                           ("/compare", "Probe answers"), ("/export", "Copy GGUF to folder"),
                           ("/settings", "GGUF export")):
            await user.open(path)
            await user.should_see(text)


async def test_start_page_goes_to_data_without_runs_and_to_monitor_with_one(env):
    async with simulate() as user:
        resp = await user.http_client.get("/", follow_redirects=False)
        assert resp.status_code in (302, 307) and resp.headers["location"] == "/monitor"
        (env["old"] / "status.json").unlink()
        resp = await user.http_client.get("/", follow_redirects=False)
        assert resp.headers["location"] == "/data"


async def test_navigation_has_the_five_pages_and_a_word_for_every_state(env):
    from rulzllm.webui.frame import PAGES

    assert [p[0] for p in PAGES] == ["Data", "Train", "Monitor", "Compare", "Export", "Settings"]
    async with simulate() as user:
        await user.open("/monitor")
        for label in ("Data", "Train", "Monitor", "Compare", "Export", "Settings"):
            await user.should_see(label)


async def test_monitor_shows_a_finished_run_with_memory_as_numbers(env):
    env["state"].monitor_job = str(env["old"])
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("old-run")
        await user.should_see("Done")
        await user.should_see("Step 10 of 10")
        await user.should_see("12.6 of 14.8 GiB")
        await user.should_see("14.1 of 14.8 GiB")
        await user.should_see("1.0200")
        await user.should_see("at step 10")
        await user.should_see("Checkpoints: step 10")
        with pytest.raises(AssertionError):  # nothing runs: no Stop button; the run is done: no Resume
            user.find(kind=ui.button, content="Stop")
        with pytest.raises(AssertionError):
            user.find(kind=ui.button, content="Resume")


async def test_monitor_keeps_the_rows_of_earlier_runs_and_updates_them(env, monkeypatch):
    env["state"].monitor_job = str(env["old"])
    folder = Path(env["old"])
    clock = [time.time()]
    monkeypatch.setattr("rulzllm.webui.monitor_page.time.time", lambda: clock[0])

    def shown(user, text):
        return [e for e in user.client.elements.values() if getattr(e, "text", None) == text and e.visible]

    async with simulate() as user:
        await user.open("/monitor")
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        line = f"step {status['step']} of {status['steps']}"
        assert await wait_until(lambda: shown(user, line))
        cell = shown(user, line)[0]
        status.update(step=status["step"] + 1, state="failed")
        tmp = folder / "status.new"
        tmp.write_text(json.dumps(status), encoding="utf-8")
        tmp.replace(folder / "status.json")
        clock[0] += 10
        want = f"step {status['step']} of {status['steps']}"
        assert await wait_until(lambda: shown(user, want))
        assert cell in shown(user, want) and shown(user, "Failed")  # the same element, not a new row


async def test_monitor_shows_errors_plainly_and_offers_resume(env):
    status = json.loads((env["old"] / "status.json").read_text())
    status.update(state="failed", error="OutOfMemoryError: CUDA out of memory", export_error="RuntimeError: no llama.cpp",
                  logits_check={"passed": False})
    (env["old"] / "status.json").write_text(json.dumps(status), encoding="utf-8")
    env["state"].monitor_job = str(env["old"])
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("The run failed: OutOfMemoryError: CUDA out of memory")
        await user.should_see("The export did not finish: RuntimeError: no llama.cpp")
        await user.should_see("The logits check failed")
        await user.should_see("Failed")
        user.find(kind=ui.button, content="Resume")


async def test_train_page_starts_the_trainer_and_refuses_a_used_name(env):
    st = env["state"]
    st.form.update(name="fresh", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        job_dir = env["out"] / "fresh"
        assert await wait_until(lambda: (job_dir / "config.yaml").exists())
        assert await wait_until(lambda: jobs.read_status(job_dir) is not None)
        assert jobs.read_status(job_dir)["state"] == "done"
        assert st.jobs.current_job_dir() == job_dir
        from rulzllm import config as rcfg

        cfg = rcfg.load(job_dir / "config.yaml")  # a config the trainer accepts
        assert cfg.name == "fresh" and cfg.output_dir == str(job_dir) and cfg.model.path == "Qwen/Qwen3-8B"
        assert await wait_until(lambda: not st.jobs.is_running())
        st.form["name"] = "fresh"
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("already holds a run")
        assert st.form["name"] == "fresh-2"  # the page suggests a free name


async def test_train_page_shows_a_config_refusal_and_starts_nothing(env):
    st = env["state"]
    st.form.update(name="bad", model_path="Qwen/Qwen3-8B", rank=0, sources=[{"path": "C:/x.jsonl", "kind": "auto"}])
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("Rank must be at least 1")
    assert not (env["out"] / "bad").exists()
    assert st.jobs.current_job_dir() is None


async def test_data_page_checks_the_data_and_shows_the_report(env):
    st = env["state"]
    st.form.update(model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    async with simulate() as user:
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("Assistant turns", retries=100)
        await user.should_see("Not prefix-stable")
        await user.should_see("Tool-call arguments are not a JSON object")
        await user.should_see("Data fingerprint abababababababab")
    assert (st.prep.current_job_dir() / "config.yaml").is_file()
    from rulzllm import config as rcfg

    assert rcfg.load(st.prep.current_job_dir() / "config.yaml").output_dir == str(st.prep.current_job_dir())


async def test_data_page_refuses_a_check_without_data(env):
    async with simulate() as user:
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("Choose a model.")
    assert st_prep_none(env)


def st_prep_none(env):
    return env["state"].prep.current_job_dir() is None


async def test_train_page_estimates_and_checks_the_fit(env):
    st = env["state"]
    st.form.update(name="x", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Estimate fit").click()
        await user.should_see("Estimated to fit", retries=100)
        await user.should_see("weights 8.8 GiB")
        await user.should_see("Suggestion: int8 at 16,384 tokens (fits)")
        await user.should_see("An estimate; Check fit on the GPU measures it.")
        user.find(kind=ui.button, content="Check fit on the GPU").click()
        await user.should_see("12.6 of 14.8 GiB", retries=100)
        await user.should_see("Fits with 2.2 GiB to spare.")


async def test_export_page_exports_and_copies_without_overwriting(env):
    st = env["state"]
    dest = env["tmp"] / "models"
    st.monitor_job = str(env["old"])
    async with simulate() as user:
        await user.open("/export")
        await user.should_see("Nothing exported yet.")
        user.find(marker="export-button").click()
        await user.should_see("Logits check passed", retries=100)
        await user.should_see("PEFT folder")
        await user.should_see("GGUF adapter")
        ex = jobs.list_exports(env["old"])
        assert len(ex) == 1 and ex[0]["gguf"]
        target = [e for e in user.find(kind=ui.input).elements if "Folder" in str(e.props.get("label", ""))][0]
        target.set_value(str(dest))
        user.find(kind=ui.button, content="Copy GGUF to folder").click()
        await wait_until(lambda: dest.is_dir() and any(dest.iterdir()))
        user.find(kind=ui.button, content="Copy GGUF to folder").click()
        assert await wait_until(lambda: len(list(dest.glob("*.gguf"))) == 2)
    names = sorted(p.name for p in dest.glob("*.gguf"))
    assert names == ["run-step10-lora-f32-2.gguf", "run-step10-lora-f32.gguf"]


async def test_export_default_folder_is_llm_suites_models_dir(env):
    suite = env["tmp"] / "Roaming" / "RulZ LLM Suite"
    suite.mkdir(parents=True)
    (suite / "settings.json").write_text(json.dumps({"modelsDir": str(env["tmp"] / "suite-models")}), encoding="utf-8")
    env["state"].monitor_job = str(env["old"])
    async with simulate() as user:
        await user.open("/export")
        fields = [e.value for e in user.find(kind=ui.input).elements if "Folder" in str(e.props.get("label", ""))]
        assert fields == [str(env["tmp"] / "suite-models")]


async def test_monitor_stop_and_resume_through_the_buttons(env):
    st = env["state"]
    st.jobs = jobs.JobManager(folder=env["app"], cwd=env["tmp"], command=train_cmd("wait"))
    jobs.link_jobs(st.jobs, st.fit, st.export)
    run_dir = env["out"] / "live"
    st.jobs.start(run_dir, "x: 1")
    st.monitor_job = str(run_dir)
    try:
        async with simulate() as user:
            await user.open("/monitor")
            await user.should_see("Training", retries=100)
            await user.should_see("Step 3 of 10")
            user.find(kind=ui.button, content="Stop").click()
            await user.should_see("Stopped", retries=100)
            await user.should_see("Stopped: STOP file")
            assert not st.jobs.is_running() or await wait_until(lambda: not st.jobs.is_running())
            await user.should_see(kind=ui.button, content="Resume", retries=100)  # (drawn at the page's next look)
            user.find(kind=ui.button, content="Resume").click()
            await user.should_see("resumed from step 4", retries=100)
            assert (st.jobs.record() or {}).get("mode") == "resume"
    finally:
        jobs.request_stop(run_dir)
        await wait_until(lambda: not st.jobs.is_running())


async def test_settings_page_saves_and_shows_what_llama_cpp_has(env):
    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("llama.cpp search", retries=100)
        await user.should_see("convert_lora_to_gguf.py")
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved.")
    assert (env["app"] / ".webui_settings.json").is_file()



def copied_run(env, listed=("checkpoints/step-30", "checkpoints/step-60")):
    """A finished run copied from another PC: status.json lists its checkpoints, the folders are not here."""
    run = env["out"] / "copied-run"
    run.mkdir(parents=True)
    status = json.loads((env["old"] / "status.json").read_text())
    status.update(checkpoints=list(listed), step=60, steps=60)
    (run / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return run


def test_checkpoint_rows_mark_folders_that_are_missing_or_incomplete(env):
    from rulzllm.webui import export_page, monitor_page

    run = copied_run(env)
    (run / "checkpoints" / "step-60").mkdir(parents=True)  # a folder without trainer_state.json
    status = jobs.read_status(run)
    rows = export_page.checkpoint_rows(status, run)
    assert [(r["step"], r["on_disk"], r["note"]) for r in rows] == [(30, False, "not on this PC"),
                                                                    (60, False, "incomplete")]
    assert monitor_page.checkpoint_text(status, run) == "Checkpoints: step 30 (not on this PC), step 60 (incomplete)"
    (run / "checkpoints" / "step-60" / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert monitor_page.checkpoint_text(jobs.read_status(run), run) == \
        "Checkpoints: step 30 (not on this PC), step 60"
    assert monitor_page.checkpoint_text({"state": "done"}, env["tmp"] / "nowhere") == ""
    assert export_page.unavailable_checkpoints_text(run) == "Cannot be exported: step 30 (not on this PC)."
    assert export_page.run_checkpoint_options(run) == {60: "step 60"}


async def test_monitor_lists_checkpoints_the_folders_of_which_are_not_here(env):
    run = copied_run(env)
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Checkpoints: step 30 (not on this PC), step 60 (not on this PC)")
        with pytest.raises(AssertionError):
            await user.should_see("No checkpoint yet")
        with pytest.raises(AssertionError):  # nothing on disk to resume from
            user.find(kind=ui.button, content="Resume")


async def test_export_page_says_which_checkpoints_cannot_be_exported(env):
    run = copied_run(env)
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/export")
        await user.should_see("Cannot be exported: step 30 (not on this PC), step 60 (not on this PC).")
        step_sel = [e for e in user.find(kind=ui.select).elements if "Checkpoint" in str(e.props.get("label", ""))][0]
        assert not step_sel.options  # nothing complete here, so nothing to pick
        assert not user.find(marker="export-button").elements.pop().enabled
