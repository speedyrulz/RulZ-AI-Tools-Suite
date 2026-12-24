"""Continue a run (rulzmusic.resume, the run-folder reader and the Monitor's dialog): the new run's config, the refusals,
that finishing a stopped run equals the uninterrupted one, and that the old folder is never written to."""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import sys
import threading
import time
import types
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file

from rulzmusic import export_checkpoint, probes, resume, runfolder, tryit
from rulzmusic import train as cli
from rulzmusic.core.config import DELTA_FILE, LoopConfig, lr_at
from rulzmusic.status import StatusWriter
from test_cli import CliFakeStage, _song
from test_finetune_integration import FtStage, _factory
from test_samples import RenderingStage

FAMILY = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))


def make_run(root: Path, name="style", steps=(500, 1000), train=None, status_step=None, **extra) -> Path:
    """A run folder as the WebUI and the trainer leave it, with empty but complete checkpoints."""
    data = root / "songs"
    if not data.is_dir():
        for i in range(3):
            _song(data, f"s{i}", caption=f"caption {i}")
    run = root / "out" / name
    run.mkdir(parents=True)
    cfg = {"family": "acestep15", "dataset": str(data), "output_dir": str(run), "name": name,
           "model": {"variant": "base", "rank": 8},
           "train": {"steps": 1000, "lr": 1e-4, "lr_scheduler": "cosine", "warmup_steps": 50, "save_every": 500,
                     **(train or {})}, **extra}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps(dataclasses.asdict(cli.RunConfig.from_dict(cfg))), encoding="utf-8")
    (run / "status.json").write_text(json.dumps({
        "state": "stopped", "step": status_step or max(steps, default=0), "steps": cfg["train"]["steps"]}),
                                     encoding="utf-8")
    for step in steps:
        ck = run / "checkpoints" / f"checkpoint-{step:06d}"
        ck.mkdir(parents=True)
        (ck / "state.json").write_text("{}", encoding="utf-8")
    return run


def folder_hash(folder: Path) -> dict[str, tuple[str, int]]:
    return {p.relative_to(folder).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------- the run folder

def test_one_reader_of_a_run_folder_and_run_config_json_wins(tmp_path):
    run = make_run(tmp_path)
    assert tryit.run_config is runfolder.run_config is export_checkpoint._run_config
    assert tryit.checkpoints is runfolder.checkpoints
    other = {**yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")), "name": "from-yaml"}
    (run / "config.yaml").write_text(yaml.safe_dump(other), encoding="utf-8")
    assert runfolder.run_config(run).name == "style"
    (run / "run_config.json").unlink()
    assert runfolder.run_config(str(run)).name == "from-yaml"


def test_only_complete_checkpoints_count(tmp_path):
    run = make_run(tmp_path, steps=(1000, 500))
    (run / "checkpoints" / "checkpoint-001500").mkdir()  # no state.json: cut off while it was written
    assert runfolder.checkpoints(run) == [500, 1000] and resume.find(run).newest == 1000
    assert resume.can_continue(run) and not resume.can_continue(tmp_path)


# ---------------------------------------------------------------- the new config

def test_finish_keeps_every_setting_and_goes_into_a_new_folder(tmp_path):
    run = make_run(tmp_path, steps=(250, 500), samples={"every": 250}, probes={"seeds": [1, 2]})
    before = folder_hash(run)
    source = resume.find(run)
    assert source.can_finish
    new = run.with_name("style-2")
    cfg = resume.prepare(source, new)
    assert cfg["name"] == "style-2" and cfg["output_dir"] == str(new)
    assert cfg["resume_from"] == str(run / "checkpoints" / "checkpoint-000500")
    old = {k: v for k, v in dataclasses.asdict(source.config).items() if v is not None}
    changed = {"name", "output_dir", "resume_from"}
    assert {k: v for k, v in cfg.items() if k not in changed} == {k: v for k, v in old.items() if k not in changed}
    again = cli.RunConfig.from_dict(yaml.safe_load(yaml.safe_dump(cfg)))  # what the trainer reads
    cli.check_resume(again)
    assert folder_hash(run) == before and not new.exists()


def test_train_more_changes_only_what_was_chosen(tmp_path):
    source = resume.find(make_run(tmp_path))
    assert not source.can_finish and source.more_steps == 1500
    cfg = resume.continuation(source, tmp_path / "out" / "style-2", steps=1500, lr=5e-5, scheduler="constant",
                              checkpoint=500, hf_cache_dir="D:/hf")
    assert cfg["train"] == {**source.config.train, "steps": 1500, "lr": 5e-5, "lr_scheduler": "constant"}
    assert cfg["resume_from"].endswith("checkpoint-000500")
    assert cfg["model"] == {"variant": "base", "rank": 8, "hf_cache_dir": "D:/hf"}
    assert source.config.train["steps"] == 1000 and "hf_cache_dir" not in source.config.model


def test_a_continued_run_can_be_continued_from_its_own_checkpoint(tmp_path):
    first = make_run(tmp_path)
    second = make_run(tmp_path, name="style-2", steps=(1500,), train={"steps": 1500},
                      resume_from=str(first / "checkpoints" / "checkpoint-001000"))
    cfg = resume.continuation(resume.find(second), tmp_path / "out" / "style-3", steps=2000)
    assert cfg["resume_from"] == str(second / "checkpoints" / "checkpoint-001500")


@pytest.mark.parametrize("name, taken, says", [
    ("style", (), "style-2"),
    ("style", ("style-2", "style-3"), "style-4"),
    ("style-2", ("style",), "style-3"),  # a continuation of style
    ("race-rank-8", (), "race-rank-8-2"),  # the 8 is the race's value: never race-rank-2
    ("my style (x)", (), "my-style-x-2"),
    ("a" * 64, (), "a" * 62 + "-2"),
])
def test_the_new_name(tmp_path, name, taken, says):
    run = make_run(tmp_path, name=name)
    for other in taken:
        make_run(tmp_path, name=other)
    assert resume.new_name(resume.find(run), tmp_path / "out") == says


def test_the_learning_rate_it_starts_at(tmp_path):
    source = resume.find(make_run(tmp_path))
    new = tmp_path / "out" / "style-2"
    for total, share in ((1500, 0.27), (2000, 0.52)):  # a finished cosine run goes up again
        start, before = resume.start_lr(source, resume.continuation(source, new, steps=total))
        assert start / 1e-4 == pytest.approx(share, abs=0.01) and before == pytest.approx(0, abs=1e-9)
    cfg = resume.continuation(source, new, steps=1500, lr=2e-5, scheduler="constant")
    assert resume.start_lr(source, cfg)[0] == 2e-5
    from rulzmusic.core import loop

    assert loop.lr_at is lr_at
    unfinished = resume.find(make_run(tmp_path, name="b", steps=(500,)))
    start, before = resume.start_lr(unfinished, resume.continuation(unfinished, new))
    assert start == before == lr_at(unfinished.loop, 500)


# ---------------------------------------------------------------- refusals

def test_a_total_that_trains_nothing_is_refused(tmp_path):
    source = resume.find(make_run(tmp_path))
    new = tmp_path / "out" / "style-2"
    for steps in (999, 1000):
        with pytest.raises(ValueError, match="must be above 1000"):
            resume.continuation(source, new, steps=steps)
    assert resume.continuation(source, new, steps=1000, checkpoint=500)["train"]["steps"] == 1000
    with pytest.raises(ValueError, match="must be above 1000"):  # a finished run has nothing left to finish
        resume.continuation(source, new)
    with pytest.raises(ValueError, match="learning rate"):
        resume.continuation(source, new, steps=1500, lr=0)
    with pytest.raises(ValueError, match="new folder"):
        resume.continuation(source, source.run, steps=1500)


def test_a_missing_dataset_and_missing_model_files_are_refused(tmp_path):
    run = make_run(tmp_path, model={"variant": "base", "dit_dir": str(tmp_path / "gone")})
    with pytest.raises(ValueError, match="model files.*gone"):
        resume.find(run)
    (tmp_path / "songs").rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="dataset folder .*songs is not there"):
        resume.find(run)
    (tmp_path / "songs").mkdir()
    with pytest.raises(ValueError, match="holds no songs"):
        resume.find(run)


@pytest.mark.parametrize("dataset, out", [("datasets/songs", "output/style"),
                                          ("/workspace/RulzMusicTrainer/datasets/songs", "/workspace/x/output/style")])
def test_a_run_copied_from_vast_ai_is_refused_with_the_reason(tmp_path, dataset, out):
    run = make_run(tmp_path)
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    (run / "run_config.json").write_text(json.dumps({**cfg, "dataset": dataset, "output_dir": out}), encoding="utf-8")
    with pytest.raises(ValueError, match="trained on vast.ai"):
        resume.find(run)


def test_a_vast_ai_run_copied_into_the_apps_own_output_folder_is_refused_with_the_reason(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    run.parent.rename(tmp_path / "output")
    run = tmp_path / "output" / "style"
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    (run / "run_config.json").write_text(
        json.dumps({**cfg, "dataset": "datasets/songs", "output_dir": "output/style"}), encoding="utf-8")
    monkeypatch.setattr(resume, "APP", tmp_path)
    with pytest.raises(ValueError, match="trained on vast.ai"):
        resume.find(run)


def test_the_same_paths_on_the_rented_machine_itself_are_no_reason(tmp_path, monkeypatch):
    run = make_run(tmp_path / "app", name="style")
    (tmp_path / "app" / "songs").rename(tmp_path / "app" / "datasets")
    run.parent.rename(tmp_path / "app" / "output")
    run = tmp_path / "app" / "output" / "style"
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    (run / "run_config.json").write_text(json.dumps({**cfg, "dataset": "datasets", "output_dir": "output/style"}),
                                         encoding="utf-8")
    monkeypatch.setattr(resume, "APP", tmp_path / "app")
    source = resume.find(run)
    assert source.dataset == tmp_path / "app" / "datasets"


def test_unreadable_settings_and_nothing_to_go_on_from_are_refused(tmp_path):
    run = make_run(tmp_path, steps=())
    with pytest.raises(ValueError, match="no complete checkpoint"):
        resume.find(run)
    (run / "run_config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be read"):
        resume.find(run)
    with pytest.raises(ValueError, match="cannot be read"):
        resume.find(tmp_path)


def test_a_held_out_mismatch_is_refused_with_the_trainers_own_sentence(tmp_path):
    run = make_run(tmp_path, samples={}, probes={"held_out": ["s2.wav"]})
    ck = run / "checkpoints" / "checkpoint-001000"
    probes.write_state(ck / probes.STATE_NAME, {"held_out": ["s1.wav"], "seeds": [1], "neutral": "x", "baseline": {}})
    source, new = resume.find(run), tmp_path / "out" / "style-2"
    with pytest.raises(ValueError) as dialog:
        resume.prepare(source, new, steps=1500)
    with pytest.raises(ValueError) as trainer:
        cli._probe_setup(cli.RunConfig.from_dict(resume.continuation(source, new, steps=1500)))
    assert str(dialog.value) == str(trainer.value) and "s1.wav" in str(dialog.value)
    # the older checkpoint has no state: nothing to compare with, as in the trainer
    assert resume.prepare(source, new, steps=1500, checkpoint=500)["probes"]["held_out"] == ["s2.wav"]


# ---------------------------------------------------------------- a full fine-tune

def test_a_fine_tune_goes_on_from_its_delta_and_keeps_its_held_out_songs(tmp_path):
    run = make_run(tmp_path, steps=(), samples={}, probes={}, finetune={"enabled": True},
                   train={"steps": 400, "lr": 1e-5})
    with pytest.raises(ValueError, match="without a saved delta"):
        resume.find(run)
    (run / DELTA_FILE).write_bytes(b"delta")
    assert resume.can_continue(run)
    probes.write_state(probes.state_path(run), {"held_out": ["s1.wav"], "seeds": [1], "neutral": "x", "baseline": {}})
    source = resume.find(run)
    assert source.finetune and not source.can_finish and source.more_steps == 400
    cfg = resume.prepare(source, tmp_path / "out" / "style-2", steps=100)
    assert "resume_from" not in cfg and cfg["finetune"]["resume"] == str(run / DELTA_FILE)
    assert cfg["train"]["steps"] == 100 and cfg["probes"]["held_out"] == ["s1.wav"]
    assert resume.start_lr(source, cfg)[0] == lr_at(LoopConfig(steps=100, lr=1e-5, warmup_steps=50), 0)
    for steps, says in ((0, "at least 1"), (20, "warms up for 50")):
        with pytest.raises(ValueError, match=says):
            resume.continuation(source, tmp_path / "out" / "style-2", steps=steps)


def test_songs_ticked_later_are_held_out_in_every_fine_tune_continuation(tmp_path):
    """A list in the config hides the dataset's Held out ticks, so a continuation writes one only when it must."""
    data = tmp_path / "songs"

    def tick(*songs):
        (data / probes.DATASET_FILE).write_text(json.dumps({"held_out": list(songs)}), encoding="utf-8")

    def ran(name, cfg, held):  # the folder the trainer leaves
        run = make_run(tmp_path, name=name, steps=(), samples={}, probes=cfg["probes"], finetune=cfg["finetune"],
                       train={"steps": 400})
        (run / DELTA_FILE).write_bytes(b"delta")
        probes.write_state(probes.state_path(run), {"held_out": held, "seeds": [1], "neutral": "x", "baseline": {}})
        return resume.find(run)

    def goes_on(source, name):  # its config, and what the trainer holds out with it
        cfg = resume.prepare(source, tmp_path / "out" / name)
        return cfg, cli._probe_setup(cli.RunConfig.from_dict(cfg))[1]

    first = ran("style", {"probes": {}, "finetune": {"enabled": True}}, ["s1.wav"])
    tick("s1.wav")
    cfg, held = goes_on(first, "style-2")
    assert held == ["s1.wav"] and cfg["probes"].get("held_out") is None  # the ticks say it already
    second = ran("style-2", cfg, held)
    tick("s1.wav", "s2.wav")
    assert goes_on(second, "style-3")[1] == ["s1.wav", "s2.wav"]
    tick("s2.wav")
    with pytest.raises(ValueError, match="s1.wav would now be trained on"):
        goes_on(second, "style-3")

    (data / probes.DATASET_FILE).unlink()  # the automatic pick (none of 3 songs) is not the old run's list: written
    cfg, held = goes_on(first, "auto-2")
    assert cfg["probes"]["held_out"] == held == ["s1.wav"]
    third = ran("auto-2", cfg, held)
    tick("s2.wav")
    assert goes_on(third, "auto-3")[1] == ["s1.wav", "s2.wav"]

    own = ran("own", {"probes": {"held_out": ["s0.wav"]}, "finetune": {"enabled": True}}, ["s0.wav"])
    assert goes_on(own, "own-2")[1] == ["s0.wav"]  # the user's own list in a config still wins over the ticks


def test_a_fine_tune_continuation_really_trains(tmp_path):
    for i in range(3):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))
    first = tmp_path / "job"
    cfg = cli.RunConfig.from_dict({"family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(first),
                                   "name": "job", "train": {"steps": 3, "timestep_mode": "uniform"},
                                   "finetune": {"enabled": True, "extract_ranks": [2]}})
    cli.run(cfg, family_factory=_factory(FtStage()), job_dir=first)
    before = folder_hash(first)
    new = tmp_path / "job-2"
    cli.run(cli.RunConfig.from_dict(resume.prepare(resume.find(first), new, steps=2)),
            family_factory=_factory(FtStage()), job_dir=new)
    status = json.loads((new / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done" and status["finetune"]["continued_from"] == str(first / DELTA_FILE)
    assert (new / "job-2-ft-r2.safetensors").is_file() and folder_hash(first) == before


# ---------------------------------------------------------------- a whole run on the CPU

def cpu_run(root: Path, cfg: dict, stop_at: int | None = None) -> dict:
    """The run of a config; `stop_at`: the user presses Stop during that step."""
    job = Path(cfg["output_dir"])
    status = StatusWriter(job, job.name, 0, min_interval=0.0)
    if stop_at is not None:
        real = status.step

        def step(n, loss, lr):
            real(n, loss, lr)
            if n == stop_at:
                (job / "STOP").write_bytes(b"")

        status.step = step
    cli.run(cli.RunConfig.from_dict(cfg), family_factory=lambda c: (FAMILY, CliFakeStage()), status=status)
    return json.loads((job / "status.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("ema", [0.0, 0.8])
def test_stop_then_finish_equals_the_uninterrupted_run_and_the_old_folder_stays(tmp_path, ema):
    for i in range(3):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))

    def config(name):
        return {"family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / name), "name": name,
                "train": {"steps": 12, "lr": 3e-3, "lr_scheduler": "cosine", "warmup_steps": 2, "seed": 3,
                          "timestep_mode": "uniform", "caption_dropout": 0.3, "ema_decay": ema}}

    whole = cpu_run(tmp_path, config("whole"))
    assert "resumed_from" not in whole
    stopped = cpu_run(tmp_path, config("part"), stop_at=5)
    assert stopped["state"] == "stopped" and stopped["step"] == 5
    before = folder_hash(tmp_path / "part")
    source = resume.find(tmp_path / "part")
    finished = cpu_run(tmp_path, resume.prepare(source, tmp_path / "part-2"))
    assert finished["state"] == "done" and finished["step"] == 12
    checkpoint = tmp_path / "part" / "checkpoints" / "checkpoint-000005"
    assert finished["resumed_from"] == {"step": 5, "checkpoint": str(checkpoint)}
    for file in ("trainable.safetensors", *(("ema.safetensors",) if ema else ())):
        a, b = (load_file(str(tmp_path / n / "checkpoints" / "checkpoint-000012" / file)) for n in ("whole", "part-2"))
        assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a), file
    assert folder_hash(tmp_path / "part") == before


def test_a_run_records_its_times_and_its_gpu(tmp_path, monkeypatch):
    for i in range(2):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))

    def config(name):
        return {"family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / name), "name": name,
                "train": {"steps": 30, "grad_accum": 2, "timestep_mode": "uniform"},
                "samples": {"every": 0, "seconds": 2.0, "steps": 4}}

    def record(cfg, stage=RenderingStage):
        job = Path(cfg["output_dir"])
        cli.run(cli.RunConfig.from_dict(cfg), family_factory=lambda c: (FAMILY, stage()), job_dir=job)
        return json.loads((job / "status.json").read_text(encoding="utf-8"))

    first = record(config("a"))
    assert "gpu" not in first  # the CPU
    assert set(first["timing"]) == {"micro_batch", "render_unit", "encode_song"}
    assert all(v > 0 for v in first["timing"].values())
    monkeypatch.setattr(cli, "_training_device", lambda nets: "cuda:0")
    monkeypatch.setattr(cli.torch.cuda, "get_device_name", lambda device: "Card")
    second = record(config("b"))
    assert second["gpu"] == "Card" and "encode_song" not in second["timing"]  # every song came from the cache
    assert "gpu_gb" not in second  # there is no such card here to ask for its memory
    monkeypatch.setattr(cli.torch.cuda, "get_device_properties",
                        lambda device: types.SimpleNamespace(total_memory=16 * 2 ** 30 - 5_000_000))
    assert record(config("d"))["gpu_gb"] == 16.0

    # the first song a run encodes loads the encoders, so its time is not the time of a song
    calls = []

    class Loading(RenderingStage):
        def build_cache(self, item):
            time.sleep(0.02 if calls else 1.0)
            calls.append(item)
            return super().build_cache(item)

    _song(tmp_path / "data", "s1", caption="one edited caption")
    assert "encode_song" not in record(config("e"), Loading)["timing"] and len(calls) == 1
    calls.clear()
    for i in range(2):
        _song(tmp_path / "data", f"s{i}", caption=f"both edited {i}")
    assert 0 < record(config("f"), Loading)["timing"]["encode_song"] < 0.9 and len(calls) == 2

    def broken(device):
        raise RuntimeError("driver")

    monkeypatch.setattr(cli.torch.cuda, "get_device_name", broken)
    third = record(config("c"))
    assert third["state"] == "done" and "gpu" not in third


# ---------------------------------------------------------------- the Monitor

def test_the_monitors_line_about_a_continued_run():
    from rulzmusic.webui.monitor_page import resumed_text

    for path in ("/out/style/checkpoints/checkpoint-000500", "D:\\out\\style\\checkpoints\\checkpoint-000500"):
        assert resumed_text({"resumed_from": {"step": 500, "checkpoint": path}}) == "Continued from step 500 of style"
    assert resumed_text({"resumed_from": {"step": 5}}) == "Continued from step 5"
    assert resumed_text({}) == resumed_text(None) == resumed_text({"resumed_from": "x"}) == ""


def test_the_dialogs_texts(tmp_path):
    from rulzmusic.webui.continue_dialog import finish_text, rate_text

    new = tmp_path / "out" / "x"
    done = resume.find(make_run(tmp_path))
    text = rate_text(done, resume.continuation(done, new, steps=1500))
    assert "2.66e-05 (27% of 1.00e-04)" in text and "at almost 0 there" in text and "cosine schedule" in text
    text = rate_text(done, resume.continuation(done, new, steps=1500, lr=2e-5, scheduler="constant"))
    assert "2.00e-05 (100% of 2.00e-05)" in text and "cosine" not in text
    part = resume.find(make_run(tmp_path, name="part", steps=(500,)))
    assert "goes up again" not in rate_text(part, resume.continuation(part, new))
    assert finish_text(part, 500).startswith("Goes on from step 500 to step 1000") and "again" not in finish_text(part)
    assert "had reached step 730" in finish_text(part, 730)
    blank = resume.find(make_run(tmp_path, name="blank", steps=(500,), train={"lr": None, "lr_scheduler": None}))
    text = rate_text(blank, resume.continuation(blank, new))  # a setting left blank is the trainer's default
    assert f"of {LoopConfig().lr:.2e})" in text


pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from rulzmusic.webui import jobs, state  # noqa: E402
from test_webui_pages import FAKE, simulate, wait_until  # noqa: E402


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def app(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    st.settings.output_dir = str(tmp_path / "out")
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), "quick"])
    caplog.set_level(logging.ERROR)
    yield st
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def continue_shown(user) -> bool:
    try:
        return bool(user.find(marker="continue-run").elements)
    except AssertionError:
        return False


async def open_dialog(user):
    await user.open("/monitor")
    assert await wait_until(lambda: continue_shown(user))
    user.find(marker="continue-run").click()
    await user.should_see(marker="continue-dialog", retries=50)


def value(user, marker, new):
    next(iter(user.find(marker=marker).elements)).set_value(new)


@pytest.mark.anyio
async def test_continue_starts_a_new_run_and_the_monitor_follows_it(tmp_path, app):
    run = make_run(tmp_path, steps=(500,))
    app.monitor_job = str(run)
    before = folder_hash(run)
    async with simulate() as user:
        await open_dialog(user)
        await user.should_see("Goes on from step 500 to step 1000")
        value(user, "continue-mode", "more")
        value(user, "continue-steps", 400)
        await user.should_see("The new total must be above 500")
        assert not next(iter(user.find(marker="continue-start").elements)).enabled
        value(user, "continue-steps", None)
        await user.should_see("Give the number of steps")
        value(user, "continue-steps", 2000)
        await user.should_see("goes up again")
        user.find(marker="continue-start").click()
        new = tmp_path / "out" / "style-2"
        assert await wait_until((new / "config.yaml").is_file)
        assert await wait_until(lambda: app.monitor_job == str(new))
        assert await wait_until(lambda: not app.jobs.is_running())
    cfg = cli.RunConfig.from_yaml(new / "config.yaml")
    assert cfg.train["steps"] == 2000 and cfg.resume_from == str(run / "checkpoints" / "checkpoint-000500")
    assert cfg.name == "style-2" and folder_hash(run) == before


@pytest.mark.anyio
async def test_a_refusal_shows_in_the_dialog_and_starts_nothing(tmp_path, app, monkeypatch):
    run = make_run(tmp_path, steps=(500,), samples={}, probes={"held_out": ["s2.wav"]})
    probes.write_state(run / "checkpoints" / "checkpoint-000500" / probes.STATE_NAME,
                       {"held_out": ["s1.wav"], "seeds": [1], "neutral": "x", "baseline": {}})
    app.monitor_job = str(run)
    async with simulate() as user:
        await open_dialog(user)
        user.find(marker="continue-start").click()
        await user.should_see("held-out song(s) s1.wav would now be trained on", retries=50)
        (run / "checkpoints" / "checkpoint-000500" / probes.STATE_NAME).unlink()

        def busy(*a):
            raise jobs.JobError("A race job is running.")

        monkeypatch.setattr(app.jobs, "start", busy)
        user.find(marker="continue-start").click()
        await user.should_see("A race job is running.", retries=50)
        user.find(marker="continue-cancel").click()
        await asyncio.sleep(0.2)
    assert app.monitor_job == str(run) and not (tmp_path / "out" / "style-2").exists()


@pytest.mark.anyio
@pytest.mark.parametrize("leave", ["cancel", "escape"])
async def test_leaving_the_dialog_while_start_reads_the_dataset_starts_nothing(tmp_path, app, monkeypatch, leave):
    run = make_run(tmp_path, steps=(500,))
    app.monitor_job = str(run)
    reading, go_on, started = threading.Event(), threading.Event(), []
    real = resume.prepare

    def slow(*args, **kwargs):
        reading.set()
        go_on.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(resume, "prepare", slow)
    monkeypatch.setattr(app.jobs, "start", lambda *a, **k: started.append(a))
    async with simulate() as user:
        await open_dialog(user)
        dialog = next(e for e in next(iter(user.find(marker="continue-dialog").elements)).ancestors()
                      if isinstance(e, ui.dialog))
        start = next(iter(user.find(marker="continue-start").elements))
        try:
            user.find(marker="continue-start").click()
            assert await wait_until(reading.is_set)
            value(user, "continue-mode", "more")  # a change that was on its way: no second start
            assert not start.enabled and not next(iter(user.find(marker="continue-steps").elements)).enabled
            if leave == "cancel":
                user.find(marker="continue-cancel").click()
            else:  # Esc or a click beside the dialog
                dialog.set_value(False)
            assert await wait_until(lambda: dialog.is_deleted)
        finally:
            go_on.set()
        await asyncio.sleep(0.5)
    assert not started and app.monitor_job == str(run) and not (tmp_path / "out" / "style-2").exists()


@pytest.mark.anyio
async def test_the_button_shows_only_for_a_local_run_that_ended_with_a_checkpoint(tmp_path, app, monkeypatch):
    good, empty, sent = make_run(tmp_path), make_run(tmp_path, name="empty", steps=()), make_run(tmp_path, name="sent")
    (sent / "remote.json").write_text(json.dumps({"instance": 1, "entry": "e", "send": "s"}), encoding="utf-8")

    async with simulate() as user:
        for run, shown in ((good, True), (empty, False), (sent, False)):
            app.monitor_job = str(run)
            await user.open("/monitor")
            await user.should_see(f"Step {'0' if run is empty else '1000'} of 1000", retries=50)
            assert continue_shown(user) is shown, run.name
        monkeypatch.setattr(app.jobs, "current_job_dir", lambda: good)
        monkeypatch.setattr(app.jobs, "record", lambda: {"job_dir": str(good), "started": 1.0})
        monkeypatch.setattr(app.jobs, "is_running", lambda: True)
        app.monitor_job = str(good)
        await user.open("/monitor")
        await user.should_see("Step 1000 of 1000", retries=50)
        assert not continue_shown(user)


@pytest.mark.anyio
async def test_a_run_that_cannot_be_continued_says_why(tmp_path, app):
    run = make_run(tmp_path)
    app.monitor_job = str(run)
    (tmp_path / "songs").rename(tmp_path / "moved")
    async with simulate() as user:
        await user.open("/monitor")
        assert await wait_until(lambda: continue_shown(user))
        user.find(marker="continue-run").click()
        assert await wait_until(lambda: any("is not there any more" in m for m in user.notify.messages))
