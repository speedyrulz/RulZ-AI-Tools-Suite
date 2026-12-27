"""Audit of the data area: caption dropout in a run whose datasets have triggers of their own."""
import random

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import dataset as D
from rulztrainer.config import TrainConfig


@pytest.mark.parametrize("keep", [True, False])
def test_a_picture_of_another_subject_is_not_dropped_to_the_runs_trigger(tmp_path, keep):
    anna, bob = tmp_path / "anna", tmp_path / "bob"
    cfg = TrainConfig(datasets=[{"path": str(anna)}, {"path": str(bob), "trigger": "bob"}], trigger_word="anna",
                      caption_dropout=1.0, caption_dropout_keep_trigger=keep, cache_dir=str(tmp_path / "cache"))
    lat, own, drop = tmp_path / "lat.safetensors", tmp_path / "own.safetensors", D.dropout_text_path(cfg)
    drop.parent.mkdir(parents=True, exist_ok=True)
    save_file({"latent": torch.zeros(128, 4, 4)}, str(lat))
    save_file({"embeds": torch.full((3, 4096), 1.0).to(torch.bfloat16)}, str(own))
    save_file({"embeds": torch.full((3, 4096), 2.0).to(torch.bfloat16)}, str(drop))
    if keep:
        save_file({"embeds": torch.full((3, 4096), 3.0).to(torch.bfloat16)}, str(D.dropout_text_path(cfg, "bob")))
    items = [D.Item(image=d / "1.png", caption="c", width=64, height=64, latent_path=lat, latent_flip_path=None,
                    text_path=own, dataset=str(d)) for d in (anna, bob)]
    _, embeds, _, _ = D.load_batch(items, cfg, random.Random(0))
    got = [float(e.float().mean()) for e in embeds]
    # "anna" alone must never be trained on bob's picture: his own word is; the empty prompt names nobody
    assert got == ([2.0, 3.0] if keep else [2.0, 2.0])
