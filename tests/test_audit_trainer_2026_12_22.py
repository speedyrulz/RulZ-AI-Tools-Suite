"""Trainer audit, 22 December 2026: each test fails on the code before its fix."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from rulztrainer import bodyanchor as BA
from rulztrainer import regions as R
from rulztrainer import regionwatch as RW
from rulztrainer.config import TrainConfig
from rulztrainer.dataset import Item
from rulztrainer.losswatch import LossWatch
from test_run_safety import _go, _job, rig  # noqa: F401  (rig: the fixture)


def _item(tmp_path, name="a.png"):
    path = tmp_path / name
    Image.new("RGB", (64, 64), (90, 90, 90)).save(path)
    return Item(image=path, caption="x", width=64, height=64, latent_path=tmp_path / "a.safetensors",
                latent_flip_path=None, text_path=tmp_path / "t.safetensors",
                region_path=tmp_path / "a_regions.safetensors", category="image")


@pytest.mark.parametrize("cut", [0, 200])
def test_torn_strangers_file_is_no_strangers(tmp_path, cut):
    """A run killed while it wrote body strangers: the resume goes on without a body score instead of crashing."""
    path = tmp_path / "strangers.npz"
    np.savez(path, **{b: np.ones((6, 8), np.float32) for b in BA.BACKBONES})
    path.write_bytes(path.read_bytes()[:cut])
    scorer = BA.AnchoredScorer.__new__(BA.AnchoredScorer)
    assert scorer.load_strangers(path) is False


def test_strangers_file_is_written_whole(tmp_path, monkeypatch):
    path = tmp_path / "strangers.npz"
    path.write_bytes(b"old")
    scorer = BA.AnchoredScorer.__new__(BA.AnchoredScorer)
    monkeypatch.setattr(BA.AnchoredScorer, "anchored", True, raising=False)
    scorer.strangers = {b: np.ones((6, 8), np.float32) for b in BA.BACKBONES}

    def torn(f, **arrays):
        (f if hasattr(f, "write") else open(f, "wb")).write(b"PK")
        raise OSError("disk full")

    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(BA.np, "savez", torn)
        scorer.save_strangers(path)
    assert path.read_bytes() == b"old"
    scorer.save_strangers(path)
    with np.load(path) as z:
        assert set(z.files) == set(BA.BACKBONES)
