"""Fixes from the reviews of M2 (commit cbef1a1): STOP in every phase, resume status, run folder and start lock,
sidecar and rights files, Monitor scans and folder opening, port, version and the install scripts."""
from __future__ import annotations

import asyncio
import importlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fakes import FakeFlowStage  # noqa: F401  (also sets up sys.path)
from rulzmusic import train as cli
from rulzmusic.webui import dataset, jobs
from test_cli import CliFakeStage, _factory, _job_cfg, _song, _status
from test_webui_jobs import manager, wait_for

APP = Path(__file__).resolve().parents[1]


# ---- 3. STOP in every phase -------------------------------------------------------------------------------------

def _stop(tmp_path) -> None:
    (tmp_path / "job").mkdir(exist_ok=True)
    (tmp_path / "job" / "STOP").write_bytes(b"")


def _nothing_exported(tmp_path) -> bool:
    job = tmp_path / "job"
    return not list(job.glob("*.safetensors")) and not (job / "checkpoints").exists() and not list(job.glob("*_peft"))


def test_a_stop_while_downloading_ends_before_encoding(tmp_path, caplog):
    _song(tmp_path / "data", "s0", caption="a")
    stage = CliFakeStage()

    def factory(cfg):
        _stop(tmp_path)  # the STOP comes while the model files are fetched
        return _factory(stage)(cfg)

    caplog.set_level("INFO", logger="rulzmusic")
    written = cli.run(_job_cfg(tmp_path), family_factory=factory, job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert status["state"] == "stopped" and status["step"] == 0 and written["stopped"] is True
    assert stage.built == [] and _nothing_exported(tmp_path)
    assert "nothing exported" in caplog.text


def test_a_stop_while_encoding_stops_between_files(tmp_path):
    for i in range(4):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))

    class StopsWhileEncoding(CliFakeStage):
        def build_cache(self, item):
            if len(self.built) == 1:  # while the second file is encoded
                _stop(tmp_path)
            return super().build_cache(item)

    stage = StopsWhileEncoding()
    cli.run(_job_cfg(tmp_path), family_factory=_factory(stage), job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert status["state"] == "stopped" and status["step"] == 0
    assert len(stage.built) == 2 and stage.released  # no third file, the encoders are freed
    assert _nothing_exported(tmp_path) and stage.nets is None


class GenRenderStage(CliFakeStage):
    """A stage whose render yields one prompt at a time and can write STOP before yielding a chosen prompt."""

    def __init__(self, stop_job: Path | None = None, stop_step: int = 0, stop_at_prompt: int = 0) -> None:
        super().__init__()
        self.stop_job, self.stop_step, self.stop_at_prompt = stop_job, stop_step, stop_at_prompt
        self.rendered: list[tuple[int, str]] = []

    def render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(prompts):
            path = folder / f"{p['name']}.wav"
            path.write_bytes(b"RIFF fake")
            self.rendered.append((step, p["name"]))
            if self.stop_job is not None and step == self.stop_step and i == self.stop_at_prompt:
                (self.stop_job / "STOP").write_bytes(b"")
            yield {"step": step, "name": p["name"], "path": str(path), "seconds": seconds}


def test_a_stop_during_the_step_0_samples_skips_the_rest_and_trains_nothing(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    (tmp_path / "job").mkdir()
    stage = GenRenderStage(stop_job=tmp_path / "job", stop_step=0, stop_at_prompt=0)
    cli.run(_job_cfg(tmp_path, steps=30, samples={"every": 100}), family_factory=_factory(stage),
            job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert stage.rendered == [(0, "in_style")]  # the second prompt was not rendered
    assert [s["name"] for s in status["samples"]] == ["in_style"]
    assert status["state"] == "stopped" and status["step"] == 0 and status["error"] is None
    assert _nothing_exported(tmp_path)


def test_a_stop_before_the_step_0_samples_renders_none(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")

    class StopsWhileLoading(GenRenderStage):
        def load_trainable(self, cfg):
            _stop(tmp_path)
            return super().load_trainable(cfg)

    stage = StopsWhileLoading()
    cli.run(_job_cfg(tmp_path, steps=30, samples={"every": 100}), family_factory=_factory(stage),
            job_dir=tmp_path / "job")
    assert stage.rendered == [] and _status(tmp_path)["state"] == "stopped" and _nothing_exported(tmp_path)


def test_a_stop_on_the_last_step_ends_stopped_and_still_exports(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")

    class StopsOnTheLastStep(CliFakeStage):
        def make_example(self, cached, window, rng, drop_cond):
            if len(self.examples_seen) == 5:  # inside step 3 (two examples a step), the last of three
                _stop(tmp_path)
            return super().make_example(cached, window, rng, drop_cond)

    cli.run(_job_cfg(tmp_path, steps=3), family_factory=_factory(StopsOnTheLastStep()), job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert status["state"] == "stopped" and status["step"] == 3
    assert status["checkpoints"][-1] == "checkpoints/checkpoint-000003"
    assert (tmp_path / "job" / "test.safetensors").is_file()


def test_a_one_step_run_honours_stop(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")

    class StopsInStepOne(CliFakeStage):
        def make_example(self, cached, window, rng, drop_cond):
            _stop(tmp_path)
            return super().make_example(cached, window, rng, drop_cond)

    cli.run(_job_cfg(tmp_path, steps=1), family_factory=_factory(StopsInStepOne()), job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert status["state"] == "stopped" and status["step"] == 1
    assert (tmp_path / "job" / "test.safetensors").is_file()


def test_a_stop_during_the_final_sample_set_skips_the_rest_and_ends_stopped(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    (tmp_path / "job").mkdir()
    stage = GenRenderStage(stop_job=tmp_path / "job", stop_step=4, stop_at_prompt=0)
    written = cli.run(_job_cfg(tmp_path, steps=4, samples={"every": 0, "at_start": False}),
                      family_factory=_factory(stage), job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert stage.rendered == [(4, "in_style")]  # "instrumental" was skipped
    assert status["state"] == "stopped" and status["step"] == 4 and written["stopped"] is True
    assert (tmp_path / "job" / "test.safetensors").is_file()  # what was trained is still exported


def test_without_a_stop_the_end_samples_and_done_are_unchanged(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    stage = GenRenderStage()
    cli.run(_job_cfg(tmp_path, steps=4, samples={"every": 0, "at_start": False}), family_factory=_factory(stage),
            job_dir=tmp_path / "job")
    assert stage.rendered == [(4, "in_style"), (4, "instrumental")] and _status(tmp_path)["state"] == "done"


# ---- 4. resume ----------------------------------------------------------------------------------------------------

def test_a_resumed_run_shows_its_restored_step(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    cli.run(_job_cfg(tmp_path, steps=4), family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    checkpoint = tmp_path / "job" / "checkpoints" / "checkpoint-000004"
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "job2"), "name": "again",
        "resume_from": str(checkpoint),
        "train": {"steps": 4, "lr": 3e-3, "batch_size": 2, "seed": 1, "timestep_mode": "uniform", "save_every": 2}})
    cli.run(cfg, family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job2")
    status = json.loads((tmp_path / "job2" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done" and status["step"] == 4 and status["steps"] == 4


# ---- 1, 2. run folder and start lock ------------------------------------------------------------------------------

def test_a_crashed_runs_folder_is_never_reused(tmp_path):
    out = tmp_path / "out"
    crashed = out / "crashed"
    (crashed / "checkpoints" / "checkpoint-000250").mkdir(parents=True)
    (crashed / "config.yaml").write_text("keep: me\n")
    (crashed / "train.log").write_text("log\n")  # no status.json: the run died before writing one
    assert jobs.job_taken(out, "crashed") and jobs.suggest_free_name(out, "crashed") == "crashed-2"
    m = manager(tmp_path, "quick")
    with pytest.raises(jobs.JobError, match="already holds a run"):
        m.start(crashed, "new: config")
    assert (crashed / "config.yaml").read_text() == "keep: me\n" and (crashed / "train.log").read_text() == "log\n"
    assert not (tmp_path / jobs.JOB_FILE).exists()


def test_an_empty_or_missing_run_folder_is_free(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "afile").write_text("x")
    assert not jobs.job_taken(tmp_path, "empty") and not jobs.job_taken(tmp_path, "missing")
    assert jobs.job_taken(tmp_path, "afile")
    m = manager(tmp_path, "quick")
    m.start(tmp_path / "empty", "x: 1")
    assert wait_for(lambda: not m.is_running())


def test_a_start_lock_held_by_a_live_process_refuses_the_start(tmp_path):
    (tmp_path / jobs.LOCK_FILE).write_text(str(jobs.os.getpid()))
    m = manager(tmp_path, "quick")
    with pytest.raises(jobs.JobError, match="Another WebUI"):
        m.start(tmp_path / "run", "x: 1")
    assert not (tmp_path / "run").exists() and (tmp_path / jobs.LOCK_FILE).exists()  # not touched


def test_a_stale_start_lock_is_taken_over_and_removed(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / jobs.LOCK_FILE).write_text(str(dead.pid))
    m = manager(tmp_path, "quick")
    m.start(tmp_path / "run", "x: 1")
    assert wait_for(lambda: not m.is_running())
    assert not (tmp_path / jobs.LOCK_FILE).exists()  # released after the start


def test_the_lock_is_released_after_a_refused_start(tmp_path):
    m = manager(tmp_path, "quick")
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "x").write_text("x")
    with pytest.raises(jobs.JobError):
        m.start(tmp_path / "taken", "x: 1")
    assert not (tmp_path / jobs.LOCK_FILE).exists()


def test_two_webuis_starting_at_once_start_one_trainer(tmp_path):
    managers = [manager(tmp_path, "wait"), manager(tmp_path, "wait")]  # two WebUIs of one install
    barrier = threading.Barrier(2)
    results: list = []

    def go(i: int) -> None:
        barrier.wait()
        try:
            managers[i].start(tmp_path / f"run{i}", "x: 1")
            results.append("started")
        except jobs.JobError as e:
            results.append(str(e))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    try:
        assert results.count("started") == 1, results
    finally:
        for i in range(2):
            if (tmp_path / f"run{i}").exists():
                jobs.request_stop(tmp_path / f"run{i}")
        assert wait_for(lambda: not any(m.is_running() for m in managers))


# ---- 8. folders opened from the Monitor ---------------------------------------------------------------------------

def test_run_folder_target_stays_inside_the_run_folder(tmp_path):
    run = tmp_path / "run"
    (run / "checkpoints" / "c1").mkdir(parents=True)
    (run / "lora.safetensors").write_bytes(b"x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("x")
    assert jobs.run_folder_target(run, run / "checkpoints" / "c1") == (run / "checkpoints" / "c1").resolve()
    assert jobs.run_folder_target(run, run / "lora.safetensors") == run.resolve()  # a file: its folder
    assert jobs.run_folder_target(run, run) == run.resolve()
    assert jobs.run_folder_target(run, run / ".." / "outside") is None
    assert jobs.run_folder_target(run, outside) is None and jobs.run_folder_target(run, outside / "f.txt") is None
    assert jobs.run_folder_target(run, run / "missing") is None
    try:
        (run / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    assert jobs.run_folder_target(run, run / "link") is None


def test_open_folder_refuses_files_and_missing_paths(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    from rulzmusic.webui import frame

    opened: list = []
    monkeypatch.setattr(frame.subprocess, "Popen", lambda *a, **k: opened.append(a))
    monkeypatch.setattr(frame.os, "startfile", lambda p: opened.append(p), raising=False)
    f = tmp_path / "a.exe"
    f.write_bytes(b"x")
    assert frame.open_folder(f) is False and frame.open_folder(tmp_path / "missing") is False
    assert opened == []
    assert frame.open_folder(tmp_path) is True and len(opened) == 1


# ---- 5, 6. sidecars and rights ------------------------------------------------------------------------------------

@pytest.fixture
def ds(tmp_path):
    folder = tmp_path / "ds"
    folder.mkdir()
    sf.write(str(folder / "a.wav"), np.zeros(800, dtype="float32"), 8000)
    return folder


def test_sidecars_in_other_encodings_compare_as_the_trainer_reads_them(ds):
    caption = ds / "a.caption.txt"
    lyrics = ds / "a.lyrics.txt"
    caption.write_bytes("warm pad\r\nsecond line".encode("utf-16"))  # BOM + UTF-16, as Notepad can save it
    lyrics.write_bytes("[Verse]\r\ncafé\r\n".encode("cp1252"))
    audio = ds / "a.wav"
    row = dataset.song_row(audio, ds)
    assert row["caption"] == "warm pad\nsecond line" and row["lyrics"] == "[Verse]\ncafé"
    before = (caption.read_bytes(), lyrics.read_bytes())
    # only the caption changes: the unchanged lyrics file (cp1252) must not be rewritten
    written = dataset.save_sidecars(audio, ds, "warm pad\nsecond line!", row["lyrics"])
    assert [p.name for p in written] == ["a.caption.txt"] and lyrics.read_bytes() == before[1]
    # nothing changes: nothing is written, whatever the encoding
    caption.write_bytes(before[0])
    assert dataset.save_sidecars(audio, ds, row["caption"], row["lyrics"]) == []
    assert caption.read_bytes() == before[0]


def test_a_malformed_rights_file_is_refused_not_replaced(ds):
    path = ds / dataset.RIGHTS_FILE
    for text in ("{broken", "[1, 2]", '"just a string"'):
        path.write_text(text)
        with pytest.raises(ValueError, match="fix or delete it"):
            dataset.save_rights(ds, "own", "")
        assert path.read_text() == text
    path.unlink()
    dataset.save_rights(ds, "own", "mine")
    assert dataset.read_rights(ds) == {"source": "own", "note": "mine"}


# ---- 9, 10. port and version --------------------------------------------------------------------------------------

def test_the_default_port_is_7880_everywhere():
    from rulzmusic.webui import app as webapp
    from rulzmusic.webui import state

    assert webapp.DEFAULT_PORT == 7880 and state.AppState().port == 7880
    for name in ("run_webui.bat", "run_webui.sh", "webui.py"):
        text = (APP / name).read_text(encoding="utf-8")
        assert "7880" in text and "7870" not in text, name
    for path in (APP / "rulzmusic" / "webui").glob("*.py"):
        assert "7870" not in path.read_text(encoding="utf-8"), path.name


def test_the_webui_version_follows_the_package_version(monkeypatch):
    import rulzmusic
    import rulzmusic.webui as webui

    monkeypatch.setattr(rulzmusic, "__version__", "9.9.9")
    try:
        importlib.reload(webui)
        assert webui.WEBUI_VERSION == "9.9.9"
    finally:
        monkeypatch.undo()
        importlib.reload(webui)
    assert webui.WEBUI_VERSION == rulzmusic.__version__


# ---- 11. install scripts keep a CUDA torch ------------------------------------------------------------------------

def test_install_scripts_keep_an_installed_cuda_torch_unless_an_index_is_given():
    bat = (APP / "install.bat").read_bytes()
    sh = (APP / "install.sh").read_bytes()
    assert b"\n" not in bat.replace(b"\r\n", b"") and b"\r" not in sh  # CRLF in the .bat, LF in the .sh
    for text in (bat.decode(), sh.decode()):
        assert "torch.version.cuda and v >= (2, 9)" in text and "skipping the PyTorch download" in text
    bat_text = bat.decode()
    assert 'if not "%~1"=="" goto :install_torch' in bat_text and ":requirements" in bat_text
    guard = bat_text.index("skipping the PyTorch download")
    assert guard < bat_text.index('"torch>=2.9" torchaudio --index-url') < bat_text.index("-r requirements.txt")
    for text in (bat_text, sh.decode()):  # torchaudio from the torch index, never PyPI (it would replace CUDA torch)
        assert "import sys, torch, torchaudio" in text and "torchaudio --index-url" in text
    assert '[ -z "${1:-}" ]' in sh.decode()


# ---- 7. Monitor scans the run list off the event loop ---------------------------------------------------------------

pytest.importorskip("nicegui.testing.user_simulation")
from test_webui_pages import env, simulate, wait_until  # noqa: E402,F401  (the page tests' fixtures)

pytestmark_pages = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_monitor_scans_runs_off_the_event_loop_and_not_every_second(env, monkeypatch):
    from rulzmusic.webui import monitor_page

    real = monitor_page.list_runs
    calls: list[int] = []

    def spy(root):
        calls.append(threading.get_ident())
        return real(root)

    monkeypatch.setattr(monitor_page, "list_runs", spy)
    main_thread = threading.get_ident()
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("old-run", retries=50)
        await asyncio.sleep(3.2)  # three one-second ticks later
    assert len(calls) == 1, calls  # one scan: the next one is five seconds away
    assert main_thread not in calls


@pytest.mark.anyio
async def test_monitor_never_opens_a_path_outside_the_run_folder(env, monkeypatch):
    from nicegui import ui
    from nicegui.testing.user_interaction import UserInteraction

    from rulzmusic.webui import monitor_page

    app = env["app"]
    (app / "secret_dir").mkdir()
    (app / "secret.txt").write_text("x")
    planted = app / "output" / "planted"
    planted.mkdir(parents=True)
    (planted / "status.json").write_text(json.dumps({
        "state": "done", "step": 1, "steps": 1, "checkpoints": ["../../secret_dir", "../../secret.txt"],
        "exports": {"lora": "../../secret.txt", "peft_folder": "../../secret_dir"}, "started": 1.0, "updated": 2.0}))
    opened: list[Path] = []
    monkeypatch.setattr(monitor_page, "open_folder", lambda p: opened.append(Path(p)) or True)
    env["state"].monitor_job = str(planted)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("PEFT folder", retries=50)
        buttons = user.find(kind=ui.button, content="Open folder").elements
        assert len(buttons) == 5  # the run folder, two checkpoints, two exports
        for button in buttons:  # click each one (a single find().click() only presses the first)
            UserInteraction(user, {button}, "Open folder").click()
        await asyncio.sleep(0.5)
    assert opened and all(p.resolve() == planted.resolve() for p in opened), opened
