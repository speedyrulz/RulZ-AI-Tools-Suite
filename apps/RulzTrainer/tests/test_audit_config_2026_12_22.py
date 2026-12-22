"""Fixes of the 2026-12-22 audit of the config: what a YAML file can say, and what validate() lets through."""
from __future__ import annotations

import pytest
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
