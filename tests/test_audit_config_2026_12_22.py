"""Fixes of the 2026-12-22 audit of the config: what a YAML file can say, and what validate() lets through."""
from __future__ import annotations

import pytest
import torch
import yaml

from rulztrainer import race
from rulztrainer.config import TrainConfig
from rulztrainer.lora import LoRALinear
from rulztrainer.trainer import build_optimizer


def read(text: str) -> TrainConfig:
    return TrainConfig.from_dict(yaml.safe_load(text))


def raced(row: str) -> TrainConfig:
    """The config of the second row of a race."""
    cfg = read("race: true\nprobe_every: 10\nsteps: 40\nface_refs: [a.png]\nrace_configs:\n- {name: a}\n- {name: b, "
               + row + "}\n")
    cfg.validate()
    return race.variant_configs(cfg)[1][1]


@pytest.mark.parametrize("line", ["ema_on_cpu: off", "ema_on_cpu: on", "remote_render: off"])
def test_a_bare_on_or_off_is_the_switchs_own_word(line):
    key, _, word = line.partition(": ")
    cfg = read(line)
    cfg.validate()
    assert getattr(cfg, key) == word


def test_eva_with_race_rows_kept_while_the_race_is_off():
    rows = [{"name": "a"}, {"name": "b", "lora_init": "eva"}]
    TrainConfig(lora_init="eva", race_configs=rows).validate()
    TrainConfig(eva_rho=99.0, race_configs=rows).validate()  # no EVA in this run: its settings are ignored


def test_an_older_configs_race_rows_are_upgraded_too():
    v = raced("optimizer: automagic4, automagic_vote: 3")
    assert v.optimizer == "automagic5"
    data = {"race_configs": [{"name": "a", "optimizer": "keel"}]}
    assert TrainConfig.upgrade(data) == {"race_configs": [{"name": "a", "optimizer": "keel5"}]}
    assert data["race_configs"][0]["optimizer"] == "keel"  # the caller's own data stays


def test_a_race_rows_text_numbers_and_switches_are_read_as_the_configs_own():
    v = raced("learning_rate: 1e-4, lora_rank: '32', dora: 'false', optimizer: adamw")
    assert (v.learning_rate, v.lora_rank, v.dora) == (1e-4, 32, False)
    build_optimizer(v, [torch.nn.Parameter(torch.zeros(2, 2))])


def test_whole_floats_in_int_options_and_numbers_in_text_options():
    cfg = read("steps: 2.0e+3\nlora_rank: 16.0\nlora_blocks: 5\njob_name: 2024\nhull_betas: [0.9, 9e-1]\n")
    cfg.validate()
    assert (cfg.steps, cfg.lora_rank, cfg.lora_blocks, cfg.job_name) == (2000, 16, "5", "2024")
    assert type(cfg.steps) is int and cfg.hull_betas == [0.9, 0.9]
    LoRALinear(torch.nn.Linear(4, 4), rank=cfg.lora_rank, alpha=1.0)
    assert TrainConfig.numbers({"steps": 2.5, "batch_size": float("inf")}) == {"steps": 2.5, "batch_size": float("inf")}


def test_a_setting_left_blank_is_not_given():
    import dataclasses

    for f in dataclasses.fields(TrainConfig):
        try:
            TrainConfig.from_dict({f.name: None}).validate()
        except ValueError as e:  # (a choice with no empty value is refused by name)
            assert f.name in str(e), (f.name, str(e))
    cfg = read("steps:\nlearning_rate:\ndatasets:\nturbo_lora:\n")
    plain = TrainConfig()
    assert (cfg.steps, cfg.learning_rate, cfg.datasets) == (plain.steps, plain.learning_rate, [])
    assert cfg.turbo_lora == ""  # none, as null read before
    assert raced("lora_rank:").lora_rank == plain.lora_rank


@pytest.mark.parametrize("line", ["timestep_shift: 0", "timestep_shift: -1", "lora_dropout: 1.5", "lora_dropout: -0.1"])
def test_a_shift_or_dropout_no_run_can_use_is_refused_before_the_start(line):
    with pytest.raises(ValueError, match=line.split(":")[0]):
        read(line).validate()


def test_one_value_where_a_list_is_expected_is_a_list_of_one():
    cfg = read("sample_prompts: a photo of a dog\nface_refs: a.png\nresolutions: 1\nlora_targets: q\nbody_refs: ''\n")
    cfg.validate()
    assert cfg.sample_prompts == ["a photo of a dog"]  # not one prompt per letter
    assert (cfg.face_refs, cfg.resolutions, cfg.lora_targets, cfg.body_refs) == (["a.png"], [1.0], ["q"], [])


def test_a_device_left_open_stays_open():
    """device: null is what the pages save when no GPU is named; a queued run must hold the same."""
    assert TrainConfig.numbers({"device": None})["device"] is None


@pytest.mark.parametrize("device", [None, "", "  "])
def test_a_run_whose_device_was_left_open_starts_on_the_first_gpu(tmp_path, monkeypatch, device):
    """It ended at once with torch.device(None)'s own error, which names no setting."""
    from rulztrainer import trainer

    class Started(Exception):
        pass

    def stop(cfg):  # (the first thing after the run took its device)
        raise Started

    monkeypatch.setattr(trainer, "setup_logging", lambda folder: folder.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(trainer, "get_arch", stop)
    cfg = TrainConfig.from_dict({"job_name": "open", "output_dir": str(tmp_path), "device": device})
    with pytest.raises(Started):
        trainer.Trainer(cfg)
    assert cfg.device == "cuda:0"
    assert yaml.safe_load((tmp_path / "open" / "config.yaml").read_text(encoding="utf-8"))["device"] == "cuda:0"


def test_only_an_open_device_is_named():
    rows = [{"name": "a", "device": ""}, {"name": "b", "device": "cuda:1"}, {"name": "c"}]
    cfg = TrainConfig(device="cpu", race_configs=rows)
    cfg.name_device()
    assert cfg.device == "cpu"
    assert cfg.race_configs == [{"name": "a"}, {"name": "b", "device": "cuda:1"}, {"name": "c"}]
