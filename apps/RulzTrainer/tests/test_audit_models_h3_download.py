"""MiniMax H3 / H3-Image: a whole download is not fetched again, an interrupted one is resumed."""

import json
from pathlib import Path

import huggingface_hub
import pytest

from rulztrainer.h3 import loading as h3_loading
from rulztrainer.h3image import loading as h3image_loading


def _component(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x")


def _h3_text_encoder(folder: Path, shards=range(1, 12)) -> None:
    """The text encoder as the trainer downloads it: the index names 14 shards, the first 11 hold layers 0-49."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    name = "model-{:05d}-of-00014.safetensors".format
    index = {f"model.language_model.layers.{i}.mlp.up_proj.weight": name(1 + i // 5) for i in range(50)}
    index |= {"model.language_model.embed_tokens.weight": name(1), "model.language_model.layers.10.x": name(11)}
    index |= {f"model.language_model.layers.{i}.mlp.up_proj.weight": name(12 + i % 2) for i in range(50, 64)}
    index["model.visual.patch_embed.weight"] = name(14)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    for i in shards:
        (folder / name(i)).write_bytes(b"x")


@pytest.fixture
def calls(monkeypatch):
    got = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: got.append(repo))
    return got


@pytest.mark.parametrize("module", [h3_loading, h3image_loading])
def test_a_whole_h3_download_is_not_fetched_again(tmp_path, calls, module):
    local = tmp_path / "org__model"
    for name in ("transformer", "vae", "audio_vae"):
        _component(local / name)
    (local / h3image_loading.PDD_FILE).write_bytes(b"x")
    _h3_text_encoder(local / "text_encoder")
    module.resolve_model_dir("org/model", str(tmp_path))
    assert calls == []


@pytest.mark.parametrize("missing", ["transformer", "vae", "shard"])
@pytest.mark.parametrize("module", [h3_loading, h3image_loading])
def test_an_interrupted_h3_download_is_resumed(tmp_path, calls, module, missing):
    local = tmp_path / "org__model"
    for name in {"transformer", "vae", "audio_vae"} - {missing}:
        _component(local / name)
    (local / h3image_loading.PDD_FILE).write_bytes(b"x")
    _h3_text_encoder(local / "text_encoder", range(1, 11 if missing == "shard" else 12))
    module.resolve_model_dir("org/model", str(tmp_path))
    assert calls == ["org/model"]
