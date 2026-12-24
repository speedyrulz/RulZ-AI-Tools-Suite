"""The core findings of the 23 December 2026 audit: a changed weight decay on a resume, numbers validate() let through,
crop captions with an unknown placeholder, and damaged cache and training state files."""
import dataclasses
import logging
import math
import random

import pytest
import torch
from test_run_safety import _go, _job, _prepare, rig  # noqa: F401  (rig: the tiny training run)

from rulztrainer import dataset as D
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig

INF, NAN = math.inf, math.nan


# ---------------------------------------------------------------- core-1: the config's weight decay after a resume


def _groups(state):
    return torch.load(state / "train_state.pt", weights_only=False)["optimizer"]["param_groups"]


def _resumed(cfg, saved: dict, **changes):
    """The param groups a run ends with that resumed from a `saved` state with `changes` in its config."""
    first = dataclasses.replace(cfg, save_state=True, keep_states=0, **saved)
    _go(first)
    now = dataclasses.replace(first, resume_state=str(_job(first) / "state_000006"), steps=8, **changes)
    _go(now)
    return _groups(_job(now) / "state_000008")


PRODIGY = dict(optimizer="prodigyplus", learning_rate=1.0, max_grad_norm=0.0, lora_ema=0.0)


@pytest.mark.parametrize("saved", [dict(optimizer="adamw"), dict(optimizer="muon"), dict(optimizer="came"),
                                   dict(optimizer="adafactor"), PRODIGY], ids=lambda s: s["optimizer"])
def test_a_changed_weight_decay_takes_effect_on_a_resume(rig, saved, caplog):  # noqa: F811
    with caplog.at_level(logging.INFO):
        groups = _resumed(rig[0], saved, weight_decay=0.5)
    assert [g["weight_decay"] for g in groups] == [0.5] * len(groups)
    assert "weight_decay changed since this training state was saved: 0.01, now 0.5" in caplog.text


def test_changed_adam_betas_take_effect_on_a_resume(rig, caplog):  # noqa: F811
    with caplog.at_level(logging.INFO):
        groups = _resumed(rig[0], {}, adam_beta2=0.5)
    assert tuple(groups[0]["betas"]) == (0.9, 0.5)
    assert "Adam betas changed since this training state was saved" in caplog.text


def test_weight_decay_and_the_alpha_scale_changed_together(rig):  # noqa: F811
    alpha = dict(lora_alpha=1.0)  # rank 2: lr_alpha_scale trains at rate x 2 and weight decay / 2
    groups = _resumed(rig[0], alpha, weight_decay=0.5, lr_alpha_scale=True)
    assert groups[0]["weight_decay"] == pytest.approx(0.25)
    assert groups[0]["initial_lr"] == pytest.approx(2e-3)


def test_an_unchanged_resume_says_nothing_and_changes_nothing(rig, caplog):  # noqa: F811
    with caplog.at_level(logging.INFO):
        groups = _resumed(rig[0], {})
    assert groups[0]["weight_decay"] == 0.01 and tuple(groups[0]["betas"]) == (0.9, 0.99)
    assert "changed since this training state was saved" not in caplog.text


def test_prodigy_keeps_the_betas_its_averaged_weights_were_saved_with(rig):  # noqa: F811
    groups = _resumed(rig[0], {**PRODIGY, "prodigyplus_args": "betas=0.95,0.99"}, prodigyplus_args="betas=0.5,0.99")
    assert tuple(groups[0]["betas"]) == (0.95, 0.99)


# ---------------------------------------------------------------- core-2: numbers that are none


BAD = [("steps", -5), ("resolution", 0), ("learning_rate", INF), ("learning_rate", NAN), ("learning_rate", "1e-4x"),
       ("lora_rank", 1.5), ("gradient_accumulation", 1.5), ("warmup_steps", "x"), ("save_every", "x"),
       ("keep_states", "x"), ("logit_std", NAN), ("timestep_shift", INF), ("lora_alpha", INF), ("weight_decay", NAN),
       ("batch_size", INF), ("hull_clip", NAN), ("max_grad_norm", -INF), ("resolutions", ["a"]),
       ("resolutions", [NAN]), ("hull_betas", [0.9, INF]), ("finetune_extract_ranks", [8, 1.5])]


@pytest.mark.parametrize("key, value", BAD, ids=lambda v: str(v))
def test_a_value_that_is_no_usable_number_is_refused_by_name(key, value):
    with pytest.raises(ValueError, match=rf"^{key} must be "):
        TrainConfig.from_dict({"dataset_dir": "set", key: value}).validate()


def test_a_bad_number_in_a_race_row_is_refused(rig):  # noqa: F811
    cfg = dataclasses.replace(rig[0], race=True, probe_every=2, probe_face_prompt="a face", face_refs=["a.png"],
                              race_configs=[{"name": "a"}, {"name": "b", "learning_rate": INF}])
    with pytest.raises(ValueError, match="learning_rate must be a number, got inf"):
        cfg.validate()


@pytest.mark.parametrize("key", ["hull_clip", "hull_factor_cap", "hull_safety_cap", "max_grad_norm",
                                 "automagic_clip_threshold", "race_pick_minutes"])
def test_an_infinite_limit_is_still_no_limit(key):
    cfg = TrainConfig(dataset_dir="set", **{key: INF})
    cfg.validate()
    assert getattr(cfg, key) == INF


def test_numbers_that_worked_still_do():
    TrainConfig(dataset_dir="set").validate()
    TrainConfig(dataset_dir="set", steps=0).validate()  # soup, noise check and reward runs
    TrainConfig(dataset_dir="set", resolution=0, resolutions=[1.0]).validate()  # resolutions replaces it
    TrainConfig(dataset_dir="set", seed=-1, weight_decay=0).validate()


# ---------------------------------------------------------------- core-3: the crop caption templates


BAD_TEMPLATES = ["a {subject} photo", "50% {", "a } b", "{caption.x}", "{}"]


@pytest.mark.parametrize("template", BAD_TEMPLATES)
@pytest.mark.parametrize("key, mode", [("crop_face_caption", "face"), ("crop_bust_caption", "face+bust")])
def test_a_crop_caption_that_cannot_be_filled_in_is_refused(key, mode, template):
    with pytest.raises(ValueError, match=rf"{key}: only \{{caption\}}, \{{raw\}} and \{{trigger\}} can be used"):
        TrainConfig(dataset_dir="set", crop_augment=mode, **{key: template}).validate()


def test_only_the_crop_captions_in_use_are_checked():
    TrainConfig(dataset_dir="set", crop_face_caption="{bad}", crop_bust_caption="{bad}").validate()
    TrainConfig(dataset_dir="set", crop_augment="face", crop_bust_caption="{bad}").validate()
    TrainConfig(dataset_dir="set", crop_augment="face+bust", crop_face_caption="{trigger}, {raw}, {{x}}",
                crop_bust_caption="").validate()


# ---------------------------------------------------------------- core-4: a damaged cache file


@pytest.mark.parametrize("which", ["latent_path", "text_path"])
@pytest.mark.parametrize("keep", [0, 0.5], ids=["empty", "half"])
def test_a_damaged_cache_file_is_named(rig, which, keep):  # noqa: F811
    cfg = rig[0]
    _prepare(cfg)
    item = D.scan_dataset(cfg)[0]
    path = getattr(item, which)
    data = path.read_bytes()
    path.write_bytes(data[:int(len(data) * keep)])
    with pytest.raises(ValueError, match="is damaged.*delete it and start the run again, or turn on recache") as error:
        D.load_batch([item], cfg, random.Random(0))
    assert str(path) in str(error.value)


def test_a_missing_cache_file_stays_a_missing_file(rig):  # noqa: F811
    cfg = rig[0]
    _prepare(cfg)
    item = D.scan_dataset(cfg)[0]
    item.latent_path.unlink()
    with pytest.raises(FileNotFoundError):
        D.load_batch([item], cfg, random.Random(0))


# ---------------------------------------------------------------- core-5: a cut-off train_state.pt


@pytest.mark.parametrize("cut", [0, 10, "half", -5])
def test_a_cut_training_state_is_named(tmp_path, cut):
    pt = tmp_path / "state_000006" / "train_state.pt"
    pt.parent.mkdir()
    torch.save({"step": 6, "w": torch.zeros(5000)}, pt)
    data = pt.read_bytes()
    pt.write_bytes(data[:len(data) // 2 if cut == "half" else cut])
    with pytest.raises(ValueError, match="damaged or incomplete.*Resume from an earlier state_ folder") as error:
        T.load_train_state(pt.parent)
    assert str(pt) in str(error.value)


@pytest.mark.parametrize("kind", [PermissionError, MemoryError, torch.OutOfMemoryError, FileNotFoundError])
def test_errors_that_say_nothing_about_the_file_stay_as_they_are(tmp_path, monkeypatch, kind):
    def load(*a, **k):
        raise kind("no")

    monkeypatch.setattr(T.torch, "load", load)
    with pytest.raises(kind):
        T.load_train_state(tmp_path)
