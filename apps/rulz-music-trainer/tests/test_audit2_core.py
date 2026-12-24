"""The trainer's core: loop settings, checkpoints written over, resumes, probes, races, Try it and the run report."""
import dataclasses
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import fakes
import pytest
import yaml
from safetensors.torch import load_file

from rulzmusic import probes, race, runreport, tryit
from rulzmusic import train as cli
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.ema import checkpoint_weights_file
from rulzmusic.core.loop import train
from rulzmusic.families import family_module
from rulzmusic.status import StatusWriter
from rulzmusic.webui import jobs
from test_probes import ProbeStage, _first_run, _probe_run, fake_models, songs  # noqa: F401 - two are fixtures
from test_runreport import _run
from test_tryit import FakeStage, fake_build, make_run, write_request

SURROGATE = b"z\xe9.wav".decode("utf-8", "surrogateescape")  # a Latin-1 name as Linux lists it


# ---------------------------------------------------------------------------------------------------- Try it

@pytest.mark.parametrize("family,key", [("stableaudio3", False), ("yue2", True), ("heartmula", True)])
def test_try_it_gives_every_family_only_settings_it_knows(family, key):
    model = {"rank": 8, **({"gradient_checkpointing": True} if key else {})}
    out = tryit.local_model(model, "cpu", "")
    settings = family_module(family).settings_from_model(out)
    assert getattr(settings, "gradient_checkpointing", False) is False and settings.device == "cpu"


def test_a_stop_in_the_last_strength_of_try_it_is_reported(tmp_path):
    run = make_run(tmp_path)
    job = tmp_path / "job"
    write_request(job, run=str(run), base=False, strengths=[1.0], device="cpu",
                  prompts=[{"name": n, "caption": "c"} for n in "abc"])

    class Stage(FakeStage):
        def render(self, *args):
            for made in super().render(*args):
                (job / tryit.STOP_FILE).touch()
                yield made

    out = tryit.render_job(job, build=fake_build(Stage()))
    assert (out["state"], out["done"], out["total"]) == ("stopped", 1, 3)
    # a STOP that came with the last song cut nothing off
    (job / tryit.STOP_FILE).unlink()
    write_request(tmp_path / "job2", run=str(run), base=False, strengths=[1.0], device="cpu",
                  prompts=[{"name": "a", "caption": "c"}])
    job = tmp_path / "job2"
    assert tryit.render_job(job, build=fake_build(Stage()))["state"] == "done"


# ---------------------------------------------------------------------------------------------------- the loop

def test_a_checkpoint_written_over_keeps_nothing_of_the_earlier_run(tmp_path, monkeypatch):
    stage = fakes.FakeFlowStage()
    cfg = dict(steps=2, lr=1e-2, output_dir=str(tmp_path))
    ckpt = train(stage, stage.make_items(), LoopConfig(**cfg, ema_decay=0.9)).checkpoints[-1]
    (ckpt / "probes_state.json").write_text("{}", encoding="utf-8")
    assert checkpoint_weights_file(ckpt).name == "ema.safetensors"
    nets = stage.load_trainable(None)
    train(stage, stage.make_items(), LoopConfig(**cfg, seed=5), nets=nets)
    weights = checkpoint_weights_file(ckpt)
    assert weights.name == "trainable.safetensors"
    assert load_file(str(weights))["net.0.weight"].equal(nets["net"][0].weight.detach())
    assert sorted(p.name for p in ckpt.iterdir()) == ["optimizer.safetensors", "rng.safetensors", "state.json",
                                                      "trainable.safetensors"]

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setitem(train.__globals__, "save_file", full)  # not by name: a page test imports rulzmusic again
    with pytest.raises(OSError):
        train(stage, stage.make_items(), LoopConfig(**cfg, seed=6))
    assert not (ckpt / "state.json").exists()  # half written over: not a complete checkpoint any more


def test_a_resume_at_the_last_step_says_that_nothing_is_trained(tmp_path, caplog):
    stage = fakes.FakeFlowStage()
    first = train(stage, stage.make_items(), LoopConfig(steps=3, output_dir=str(tmp_path)))
    assert "nothing is left to train" not in caplog.text
    train(stage, stage.make_items(), LoopConfig(steps=3), resume_from=first.checkpoints[-1])
    assert "already at step 3" in caplog.text and "nothing is left to train" in caplog.text


def test_loop_numbers_written_as_text_are_numbers():
    text = "lr: 1e-4\nsteps: 1e3\nseed: 7\nmax_grad_norm: 0\n"
    assert yaml.safe_load(text)["lr"] == "1e-4"  # what PyYAML makes of it
    cfg = LoopConfig.from_dict(yaml.safe_load(text))
    assert (cfg.lr, cfg.steps, cfg.seed, cfg.max_grad_norm) == (1e-4, 1000, 7, 0.0)
    assert isinstance(cfg.steps, int) and isinstance(cfg.lr, float)


@pytest.mark.parametrize("key,value", [
    ("lr", "fast"), ("lr", None), ("lr", True), ("lr", float("nan")), ("steps", 10.5), ("steps", "many"),
    ("steps", float("inf")), ("batch_size", None), ("timestep_mode", "logitnormal"), ("ema_decay", [1])])
def test_a_bad_loop_setting_is_refused_with_its_name(key, value):
    with pytest.raises(ValueError, match=key):
        LoopConfig(**{key: value})


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_a_blank_loop_setting_means_its_default(blank):
    numeric = [f.name for f in dataclasses.fields(LoopConfig) if isinstance(f.default, (int, float))]
    assert {"lr", "save_every", "timestep_mean"} <= set(numeric)
    for key in numeric:
        assert LoopConfig.from_dict({key: blank}) == LoopConfig(), key
    assert LoopConfig.from_dict(yaml.safe_load("save_every:\nsteps: 5\n")) == LoopConfig(steps=5)
    with pytest.raises(ValueError, match="unknown loop settings: speed"):
        LoopConfig.from_dict({"speed": blank})


# ---------------------------------------------------------------------------------------------------- run configs

def _config(tmp_path, **over):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "a.wav").write_bytes(b"x")
    return {"family": "acestep15", "dataset": str(data), "output_dir": "output/j1", **over}


def _check(tmp_path, **over):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_config(tmp_path, **over)), encoding="utf-8")
    return cli.check_run_config(path)


def test_an_empty_section_means_its_defaults(tmp_path):
    raw = _config(tmp_path, train=None, model=None)
    cfg = cli.RunConfig.from_dict(raw)
    assert cfg.train == {} and cfg.model == {} and raw["train"] is None
    assert _check(tmp_path, train=None, model=None)["steps"] == LoopConfig().steps
    assert "train must be a mapping" in _check(tmp_path, train=[1])["error"]


def test_a_resume_from_that_is_no_checkpoint_is_refused_before_the_encoding(tmp_path):
    assert cli.RunConfig.from_dict(_config(tmp_path, resume_from=" ")).resume_from is None
    assert _check(tmp_path, resume_from="")["ok"] is True
    gone = str(tmp_path / "checkpoint-000002")
    assert "resume_from" in _check(tmp_path, resume_from=gone)["error"]
    out = tmp_path / "out"

    def never(cfg):
        raise AssertionError("the model was loaded first")

    cfg = cli.RunConfig.from_dict({**_config(tmp_path, resume_from=gone), "output_dir": str(out)})
    with pytest.raises(ValueError, match="resume_from"):
        cli.run(cfg, family_factory=never)
    assert not out.exists()
    Path(gone).mkdir()
    (Path(gone) / "state.json").write_text("{}", encoding="utf-8")
    assert _check(tmp_path, resume_from=gone)["ok"] is True


# ---------------------------------------------------------------------------------------------------- probes

def test_a_resumed_run_also_holds_out_songs_named_since(songs, fake_models, caplog):  # noqa: F811
    checkpoint = _first_run(songs, fake_models)  # it held out s2.wav
    _, _, status = _probe_run(songs, ProbeStage(), steps=4, samples={"every": 0}, name="again",
                              probes_cfg={"held_out": ["s2.wav", "s3.wav"]}, extra={"resume_from": str(checkpoint)})
    assert status["held_out"] == ["s2.wav", "s3.wav"] and status["encode"]["total"] == 2
    assert "also holding out s3.wav" in caplog.text


def test_prompts_without_a_name_or_with_one_name_are_separate_probes(songs, fake_models):  # noqa: F811
    prompts = [{"caption": "soft piano", "lyrics": "la"}, {"caption": "hard metal", "lyrics": "la"},
               {"name": "hook", "caption": "a"}, {"name": "hook", "caption": "b"}]
    _, _, status = _probe_run(songs, ProbeStage(), steps=2, samples={"every": 0, "prompts": prompts},
                              probes_cfg={"seeds": [42]})
    start = [r["probe_id"] for r in status["scores"] if r["step"] == 0 and r["probe"].startswith("custom_")]
    assert start == ["custom_prompt", "custom_prompt_2", "custom_hook", "custom_hook_2"]


def test_a_song_name_that_is_not_utf8_has_a_cache_name_and_a_hash(tmp_path):
    assert re.fullmatch(r"z_\.wav-[0-9a-f]{10}\.pt", cli._cache_name(tmp_path / SURROGATE, tmp_path))
    assert cli._cache_name(tmp_path / "zé.wav", tmp_path).endswith("-46cd5b5d17.pt")  # other names keep theirs
    assert probes._hash(SURROGATE) != probes._hash("zé.wav")
    status = StatusWriter(tmp_path, "j", 1)
    status.update(force=True, held_out=[SURROGATE, "zé.wav"])
    assert json.loads(status.path.read_text(encoding="utf-8"))["held_out"] == [SURROGATE, "zé.wav"]
    probes.write_state(tmp_path / "state.json", {"held_out": [SURROGATE], "seeds": [1], "prompts": [], "baseline": {}})
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["held_out"] == [SURROGATE]


# ---------------------------------------------------------------------------------------------------- races

def _race(tmp_path, *states):
    folder = tmp_path / "race"
    folder.mkdir()
    runs = [{"name": f"r{i}", "value": i, "job_dir": str(tmp_path / f"r{i}"), "state": s, "pid": None,
             "create_time": None} for i, s in enumerate(states)]
    for run in runs:
        Path(run["job_dir"]).mkdir()
    race.write_race(folder, {"version": 1, "name": "race", "runs": runs, "state": "running"})
    return folder, runs


def _trainer(seconds=0.0):
    code = ("import sys, pathlib, time; time.sleep(float(sys.argv[2])); "
            "(pathlib.Path(sys.argv[1]) / 'status.json').write_text('{\"state\": \"done\"}')")
    return lambda config, job_dir: [sys.executable, "-c", code, str(job_dir), str(seconds)]


def _states(folder):
    return [r["state"] for r in race.read_race(folder)["runs"]]


def test_a_race_started_again_trains_the_run_that_was_interrupted(tmp_path):
    folder, runs = _race(tmp_path, "running", "running", "pending")
    (tmp_path / "r1" / "status.json").write_text('{"state": "done"}', encoding="utf-8")  # ended without its runner
    started = []

    def command(config, job_dir):
        started.append(Path(job_dir).name)
        return _trainer()(config, job_dir)

    assert race.run_race(folder, command=command, poll=0.02) == "done"
    assert started == ["r0", "r2"] and _states(folder) == ["done"] * 3


def test_a_race_whose_trainer_still_runs_is_not_started_again(tmp_path):
    folder, runs = _race(tmp_path, "running", "pending")
    runs[0].update(pid=os.getpid(), create_time=jobs._create_time(os.getpid()))
    race.write_race(folder, {**race.read_race(folder), "runs": runs})
    with pytest.raises(ValueError, match="still training"):
        race.run_race(folder, command=_trainer())
    assert _states(folder) == ["running", "pending"] and not (folder / "status.json").exists()


def test_a_run_that_finished_despite_a_late_stop_is_done(tmp_path):
    folder, runs = _race(tmp_path, "done", "pending")

    def stop_late():
        end = time.time() + 20
        while _states(folder)[1:] != ["running"] and time.time() < end:
            time.sleep(0.02)
        (folder / "STOP").touch()

    thread = threading.Thread(target=stop_late)
    thread.start()
    final = race.run_race(folder, command=_trainer(1.0), poll=0.02)
    thread.join()
    assert (tmp_path / "r1" / "STOP").exists()  # the stop did reach the run
    assert _states(folder) == ["done", "done"] and final == "done"


# ---------------------------------------------------------------------------------------------------- the run report

@pytest.fixture
def drawn(monkeypatch):
    """Every text the report draws, as (y, sheet height, text, whether it is on a PDF page)."""
    seen = []
    real = runreport._Doc.text

    def text(self, x, y, s, *args, **kwargs):
        seen.append((y, self.H, s, self.pdf is not None))
        return real(self, x, y, s, *args, **kwargs)

    monkeypatch.setattr(runreport._Doc, "text", text)
    return seen


def _prompts(count, lines):
    lyrics = "\n".join(f"[Verse] walking down the river, line {i:02d} in the evening light" for i in range(lines))
    return "samples:\n  prompts: " + json.dumps([{"name": f"p{i}", "caption": "folk", "lyrics": lyrics}
                                                 for i in range(count)]) + "\n"


def test_dollar_signs_in_a_report_are_plain_text(tmp_path):
    data = tmp_path / "ds"
    data.mkdir()
    (data / "s.wav").write_bytes(b"x")
    (data / "s.caption.txt").write_text("slow $tack_a_b_c$ beat, costs $5 and 10% of $_", encoding="utf-8")
    names = ["r$_a", "r$_b"]
    for name in names:
        _run(tmp_path / name, dataset=data)
    (tmp_path / "race").mkdir()
    (tmp_path / "race" / "race.json").write_text(json.dumps({"runs": [{"name": n} for n in names]}), encoding="utf-8")
    assert set(runreport.make_report(tmp_path / names[0])) == {"png", "pdf"}
    assert set(runreport.make_report(tmp_path / "race")) == {"png", "pdf"}


def test_long_settings_push_nothing_off_the_picture(tmp_path, drawn):
    names = [f"r{i}" for i in range(4)]
    for name in names:
        _run(tmp_path / name, config_extra=_prompts(4, 26))
    (tmp_path / "race").mkdir()
    (tmp_path / "race" / "race.json").write_text(json.dumps({"runs": [{"name": n} for n in names]}), encoding="utf-8")
    runreport.make_report(tmp_path / "race", pdf=False)
    assert "Probe scores: r3" in [t[2] for t in drawn]
    assert not [t for t in drawn if t[0] > t[1]]


def test_a_table_cell_taller_than_a_page_goes_on_on_the_next(tmp_path, drawn):
    _run(tmp_path / "one", config_extra=_prompts(4, 52))
    runreport.make_report(tmp_path / "one", png=False)
    pages = [t for t in drawn if t[3]]
    assert not [t for t in pages if t[0] > t[1] - runreport.MARGIN]
    joined = "".join("".join(t[2] for t in pages).split())
    assert joined.count("line51intheeveninglight") == 4  # every prompt to its last line


def test_the_spectrogram_heading_names_the_seed_that_is_shown(tmp_path):
    folder = tmp_path / "run"
    _run(folder)
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    for row in status["scores"]:
        row["seed"] = {42: 5, 7: 6}[row["seed"]]
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
    sections = []
    runreport.make_report(folder, pdf=False, sections=sections)
    assert sections[-1] == "Spectrograms (in_style, seed 5, log-mel)"
    rows = [{"probe": "in_style", "seed": 1}, {"probe": "in_style", "seed": 2}]
    assert runreport._thumb_heading(rows, "last scored step") == "Spectrograms (in_style, last scored step)"


@pytest.mark.parametrize("family,finetune,key,value", [("acestep15", True, "lr", 1e-5), ("heartmula", False, "caption_dropout", 0.1),
                                                       ("stableaudio3", False, "max_grad_norm", 0.0)])
@pytest.mark.parametrize("blank", [None, " "])
def test_a_blank_loop_setting_keeps_the_familys_default(tmp_path, family, finetune, key, value, blank):
    from types import SimpleNamespace

    from rulzmusic import train
    from rulzmusic.core.config import LoopConfig

    cfg = SimpleNamespace(family=family, output_dir=str(tmp_path), train={"steps": 5, key: blank})
    settings = train.loop_settings(cfg, object() if finetune else None)
    assert getattr(LoopConfig.from_dict(settings), key) == value
