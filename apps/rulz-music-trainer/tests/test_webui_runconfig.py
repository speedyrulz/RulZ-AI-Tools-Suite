import dataclasses
import json

import pytest
import yaml

from rulzmusic.train import RunConfig
from rulzmusic.webui import runconfig as rc
from rulzmusic.webui import settings


def test_recommend_by_gpu_memory_and_songs():
    small = rc.recommend(16, 5)
    assert small["max_seconds"] == 30.0 and small["steps"] == 500 and small["warmup_steps"] == 25
    assert small["save_every"] == small["samples_every"] == 125
    assert (small["rank"], small["alpha"], small["lr"], small["lr_scheduler"], small["grad_accum"],
            small["caption_dropout"]) == (8, 16.0, 1e-4, "cosine", 4, 0.1)
    assert rc.recommend(None, 5)["max_seconds"] == 30.0  # no CUDA GPU
    assert rc.recommend(32, 5)["max_seconds"] == 240.0
    assert rc.recommend(24564 / 1024, 5)["max_seconds"] == 240.0  # a 24 GB card reports 23.99 GiB
    assert rc.recommend(23.0, 5)["max_seconds"] == 30.0


@pytest.mark.parametrize("songs,steps", [(0, 300), (1, 300), (3, 300), (4, 400), (30, 3000), (31, 3000), (500, 3000)])
def test_recommend_steps_clamp(songs, steps):
    r = rc.recommend(16, songs)
    assert r["steps"] == steps and r["save_every"] == steps // 4 and r["warmup_steps"] == round(steps * 0.05)


def test_recommend_variant():
    assert rc.recommend(16, 5, "sft")["variant"] == "sft"
    assert rc.recommend(16, 5, "turbo")["variant"] == "base"  # turbo is for samples only


def make_form(tmp_path, **over):
    ds = tmp_path / "ds"
    ds.mkdir(exist_ok=True)
    form = rc.form_defaults(str(tmp_path / "out"), str(ds))
    form.update(over)
    return form


def test_default_form_is_valid_and_yaml_loads_as_runconfig(tmp_path):
    errors, cfg = rc.validate(make_form(tmp_path))
    assert errors == []
    data = yaml.safe_load(rc.to_yaml(cfg))
    assert data["output_dir"].endswith("my-style") and data["train"]["batch_size"] == 1
    assert data["train"]["timestep_mode"] == "reference" and "output_dir" not in data["train"]
    assert data["samples"]["prompts"] == [] and data["samples"]["every"] == 75 and data["samples"]["at_start"] is True
    assert "rights" not in data
    known = {f.name for f in dataclasses.fields(RunConfig)}
    RunConfig.from_dict({k: v for k, v in data.items() if k in known})


def test_hf_cache_goes_under_model(tmp_path):
    _, cfg = rc.validate(make_form(tmp_path), hf_cache_dir=" D:/hf ")
    assert cfg["model"]["hf_cache_dir"] == "D:/hf"
    _, cfg = rc.validate(make_form(tmp_path), hf_cache_dir="")
    assert "hf_cache_dir" not in cfg["model"]


@pytest.mark.parametrize("over,text", [
    ({"rank": 0}, "rank"),
    ({"lr_scheduler": "bogus"}, "Scheduler"),
    ({"caption_dropout": 1.5}, "Caption dropout"),
    ({"grad_accum": 0}, "Gradient accumulation"),
    ({"steps": 0}, "steps"),
    ({"lr": 0}, "Learning rate"),
    ({"warmup_steps": 99999}, "warm-up"),
    ({"max_seconds": 0}, "Crop length"),
    ({"variant": "huge"}, "variant"),
    ({"rank": None}, "rank"),
    ({"steps": 10.5}, "steps"),
    ({"name": "bad name!"}, "run name"),
    ({"dataset": ""}, "dataset"),
    ({"output_root": ""}, "output"),
    ({"samples_steps": 0}, "sample steps"),
    ({"samples_seconds": 0}, "sample seconds"),
    ({"samples_every": -1}, "samples every"),
    ({"prompts": [{"name": "../x", "caption": "", "lyrics": ""}]}, "file name"),
    ({"prompts": [{"name": "a", "caption": "", "lyrics": ""}, {"name": "A", "caption": "", "lyrics": ""}]}, "twice"),
])
def test_validation_reports_the_trainers_own_errors(tmp_path, over, text):
    errors, _ = rc.validate(make_form(tmp_path, **over))
    assert errors and any(text in e for e in errors), errors


def test_missing_dataset_folder(tmp_path):
    errors, _ = rc.validate(make_form(tmp_path, dataset=str(tmp_path / "nope")))
    assert any("does not exist" in e for e in errors)
    assert rc.validate(make_form(tmp_path, dataset=str(tmp_path / "nope")), check_folders=False)[0] == []


def test_valid_prompts_are_written(tmp_path):
    prompts = [{"name": "intro", "caption": "slow pad", "lyrics": "[Instrumental]"}]
    errors, cfg = rc.validate(make_form(tmp_path, prompts=prompts))
    assert errors == [] and cfg["samples"]["prompts"] == prompts


def test_settings_persist_and_survive_damage(tmp_path):
    assert settings.load(tmp_path) == settings.Settings()
    s = settings.Settings(theme="light", output_dir="D:/out", dataset_dir="D:/ds", hf_cache_dir="D:/hf")
    settings.save(s, tmp_path)
    assert settings.load(tmp_path) == s
    path = tmp_path / settings.SETTINGS_FILE
    path.write_text("{broken", encoding="utf-8")
    assert settings.load(tmp_path) == settings.Settings()
    path.write_text(json.dumps({"theme": "neon", "output_dir": 5, "extra": 1, "hf_cache_dir": "x"}), encoding="utf-8")
    loaded = settings.load(tmp_path)
    assert loaded.theme == "dark" and loaded.output_dir == "" and loaded.hf_cache_dir == "x"
    assert settings.Settings(output_dir="").effective_output_dir() == settings.app_dir() / "output"


def test_app_dir_can_be_moved_by_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path))
    assert settings.app_dir() == tmp_path
    settings.save(settings.Settings(theme="light"))
    assert settings.load().theme == "light" and (tmp_path / settings.SETTINGS_FILE).exists()


def test_gpu_detection_is_off_without_visible_devices_and_text_says_what_to_do():
    from rulzmusic.webui import state

    assert state.detect_gpu() is None  # conftest sets CUDA_VISIBLE_DEVICES=-1
    assert "No CUDA GPU found" in state.gpu_text(None) and "prepare the dataset" in state.gpu_text(None)
    assert state.gpu_text({"name": "RTX 5090", "gb": 31.8}) == "RTX 5090, 32 GB"
