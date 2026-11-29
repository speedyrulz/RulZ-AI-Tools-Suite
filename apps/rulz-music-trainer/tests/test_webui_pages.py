"""Every page builds, the audio route answers as it should, and the Train page starts a (fake) trainer.

Uses NiceGUI's user simulation (`nicegui.testing.user_simulation`) under anyio, so it needs neither a browser nor
pytest-asyncio."""
import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzmusic.webui import audio, jobs, state  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("fake_trainer.py"))

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):  # NiceGUI 3.18 leaves it unset in the simulation
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), "quick"])
    ds = tmp_path / "ds"
    ds.mkdir()
    data = (0.3 * np.sin(np.arange(16000) / 20)).astype("float32")
    sf.write(str(ds / "song.wav"), data, 8000)
    (ds / "song.caption.txt").write_text("warm pad", encoding="utf-8")
    run = app_dir / "output" / "old-run"
    (run / "samples" / "step-000000").mkdir(parents=True)
    sf.write(str(run / "samples" / "step-000000" / "in_style.wav"), data, 8000)
    (run / "status.json").write_text(json.dumps({
        "state": "done", "step": 10, "steps": 10, "loss": 0.5, "avg_loss": 0.6, "lr": 1e-5, "losses": [[1, 1.0], [10, 0.5]],
        "samples": [{"step": 0, "name": "in_style", "path": "samples/step-000000/in_style.wav", "seconds": 2.0}],
        "checkpoints": ["checkpoints/checkpoint-000010"], "exports": {"lora": "old-run.safetensors"},
        "started": 1.0, "updated": 2.0}), encoding="utf-8")
    caplog.set_level(logging.ERROR)
    yield {"state": st, "ds": ds, "app": app_dir, "run": run}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


async def test_every_page_builds(env):
    async with simulate() as user:
        for path, text in (("/wizard", "Create run"), ("/dataset", "Rights"), ("/train", "Start training"),
                           ("/monitor", "Earlier runs"), ("/settings", "Model licence"), ("/readme", "RulZ Music Trainer")):
            await user.open(path)
            await user.should_see(text)


async def test_start_page_goes_to_wizard_without_runs_and_to_monitor_with_one(env):
    async with simulate() as user:
        resp = await user.http_client.get("/", follow_redirects=False)
        assert resp.status_code in (302, 307) and resp.headers["location"] == "/monitor"
        (env["run"] / "status.json").unlink()
        resp = await user.http_client.get("/", follow_redirects=False)
        assert resp.headers["location"] == "/wizard"


async def test_monitor_shows_a_finished_run_and_its_sample(env):
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("old-run")
        await user.should_see("Done")
        await user.should_see("Step 10 of 10")
        await user.should_see("in_style")
        with pytest.raises(AssertionError):  # read-only: nothing runs, so there is no Stop button
            user.find(kind=ui.button, content="Stop")


async def test_audio_route_serves_range_and_refuses_the_rest(env):
    audio.ROOTS.add(env["ds"])
    key = audio.root_key(env["ds"])
    async with simulate() as user:
        full = await user.http_client.get(f"{audio.AUDIO_ROUTE}/{key}/song.wav")
        assert full.status_code == 200 and len(full.content) > 1000
        part = await user.http_client.get(f"{audio.AUDIO_ROUTE}/{key}/song.wav", headers={"Range": "bytes=0-99"})
        assert part.status_code == 206 and len(part.content) == 100
        assert part.headers["content-range"].startswith("bytes 0-99/")
        for rel in ("../app/.webui_settings.json", "..%2Fsecret.wav", "song.caption.txt", "nope.wav"):
            assert (await user.http_client.get(f"{audio.AUDIO_ROUTE}/{key}/{rel}")).status_code == 404
        assert (await user.http_client.get(f"{audio.AUDIO_ROUTE}/unknown/song.wav")).status_code == 404


async def test_dataset_page_lists_songs_and_edits_only_on_save(env):
    env["state"].dataset_dir = str(env["ds"])
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("song.wav", retries=50)
        await user.should_see("warm pad")
        assert sorted(p.name for p in env["ds"].iterdir()) == ["song.caption.txt", "song.wav"]


async def test_train_page_starts_the_trainer_and_refuses_a_used_name(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="fresh")
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        job_dir = env["app"] / "output" / "fresh"
        assert await wait_until(lambda: (job_dir / "config.yaml").exists())
        assert await wait_until(lambda: jobs.read_status(job_dir) is not None)
        assert jobs.read_status(job_dir)["state"] == "done"
        assert st.jobs.current_job_dir() == job_dir
        assert "--job-dir" not in (job_dir / "config.yaml").read_text()


async def test_train_page_shows_validation_errors_and_blocks_start(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), rank=0)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("rank must be")
        button = next(iter(user.find(kind=ui.button, content="Start training").elements))
        assert not button.enabled


async def test_settings_page_saves(env):
    async with simulate() as user:
        await user.open("/settings")
        user.find(kind=ui.input, content="Hugging Face cache folder").type("D:/hf")
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved")
    from rulzmusic.webui import settings
    assert settings.load(env["app"]).hf_cache_dir == "D:/hf"


async def test_train_page_offers_a_new_name_when_the_run_folder_is_used(env):
    st = env["state"]
    used = env["app"] / "output" / "fresh"
    used.mkdir(parents=True)
    (used / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="fresh")
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("Use fresh-2", retries=50)
        assert not (used / "config.yaml").exists()  # nothing written into the used folder
        user.find(kind=ui.button, content="Use fresh-2").click()
        second = env["app"] / "output" / "fresh-2"
        assert await wait_until(lambda: (second / "config.yaml").exists())
        assert await wait_until(lambda: jobs.read_status(second) is not None)
