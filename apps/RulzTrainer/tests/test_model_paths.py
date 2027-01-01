"""Models are handed to their libraries in a way that works: SAM 3 from its folder on disk (by repo id transformers asks
the Hub, which an expired or missing login fails), the MediaPipe files as bytes (a path with an accented or Chinese
letter does not open on Windows). The libraries are stand-ins; nothing is downloaded."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

from rulztrainer import bodysim, downloads
from rulztrainer import regions as R


def _module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture
def sam3(monkeypatch, tmp_path):
    loads, fetched = [], []

    def from_pretrained(what, **_):
        if Path(what) == snap and len(list(snap.iterdir())) < 2:
            raise OSError("a file is missing")
        loads.append(str(what))
        return torch.nn.Linear(1, 1)

    stand_in = types.SimpleNamespace(from_pretrained=from_pretrained)
    _module(monkeypatch, "transformers", Sam3Model=stand_in, Sam3Processor=stand_in)
    snap = tmp_path / "snap"
    snap.mkdir()
    for name in ("model.safetensors", "tokenizer.json"):
        (snap / name).write_bytes(b"x")

    def cached(repo, *a, **k):
        fetched.append(("cache", repo))
        return str(snap)

    def download(repo, *a, **k):
        fetched.append(("download", repo))
        for name in ("model.safetensors", "tokenizer.json"):
            (snap / name).write_bytes(b"x")
        return str(snap)

    monkeypatch.setattr(downloads, "ensure_hf_snapshot", cached)
    monkeypatch.setattr(downloads, "_snapshot_download", download)
    return types.SimpleNamespace(loads=loads, fetched=fetched, snap=snap)


def test_sam3_loads_from_the_snapshot_folder_and_is_still_named_by_its_repo(sam3):
    sil = bodysim.SilhouetteScorer("facebook/sam3", "cpu")
    assert sam3.loads == [str(sam3.snap)] * 2  # processor and model
    assert sam3.fetched == [("cache", "facebook/sam3")]
    assert sil.mask_source == "sam3:facebook/sam3"  # saved region maps stay valid


@pytest.mark.parametrize("missing", ["model.safetensors", "tokenizer.json"])
def test_sam3_fetches_a_file_an_interrupted_download_left_out(sam3, missing):
    (sam3.snap / missing).unlink()
    bodysim.SilhouetteScorer("facebook/sam3", "cpu")
    assert [how for how, _ in sam3.fetched] == ["cache", "download"]
    assert sam3.loads == [str(sam3.snap)] * 2


def test_sam3_in_a_local_folder_is_loaded_as_it_is(sam3, tmp_path):
    own = tmp_path / "own sam3"
    own.mkdir()
    sil = bodysim.SilhouetteScorer(str(own), "cpu")
    assert sam3.loads == [str(own)] * 2 and sam3.fetched == []
    assert sil.mask_source == f"sam3:{own}"


@pytest.fixture
def mediapipe(monkeypatch):
    """The parts of mediapipe the two loaders touch; returns the model options they were given."""
    given = []

    def base_options(**kwargs):
        given.append(kwargs)
        return kwargs

    made = types.SimpleNamespace(create_from_options=lambda opts: object())
    vision = types.SimpleNamespace(PoseLandmarker=made, ImageSegmenter=made, PoseLandmarkerOptions=dict,
                                   ImageSegmenterOptions=dict,
                                   RunningMode=types.SimpleNamespace(IMAGE=1))
    python = _module(monkeypatch, "mediapipe.tasks.python", BaseOptions=base_options, vision=vision)
    tasks = _module(monkeypatch, "mediapipe.tasks", python=python)
    _module(monkeypatch, "mediapipe", tasks=tasks, __version__="1.5.0")
    return given


@pytest.mark.parametrize("make, name", [(bodysim.BodyScorer, bodysim.POSE_MODEL_NAME),
                                        (R.PartsParser, R.PARTS_MODEL_NAME)])
def test_mediapipe_gets_the_model_as_bytes(mediapipe, tmp_path, make, name):
    models = tmp_path / "mod\u00e8les \u4e2d\u6587"
    models.mkdir()
    (models / name).write_bytes(b"the model")
    make(models)
    assert mediapipe == [{"model_asset_buffer": b"the model"}]
