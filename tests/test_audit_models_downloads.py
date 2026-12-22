"""A download interrupted before its VAE is resumed."""

from pathlib import Path

import huggingface_hub
import pytest

from rulztrainer.flux2 import loading as flux2_loading
from rulztrainer.flux3 import loading as flux3_loading
from rulztrainer.pan2 import loading as pan2_loading


def _component(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x")


@pytest.fixture
def calls(monkeypatch):
    got = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: got.append(repo))
    return got


@pytest.mark.parametrize("module", [flux2_loading, flux3_loading, pan2_loading])
def test_a_download_without_its_vae_is_resumed(tmp_path, calls, module):
    local = tmp_path / "org__model"
    for name in ("transformer", "text_encoder"):
        _component(local / name)
    (local / "flux-2-klein-base-9b.safetensors").write_bytes(b"x")
    module.resolve_model_dir("org/model", str(tmp_path))
    assert calls == ["org/model"]
    _component(local / "vae")
    module.resolve_model_dir("org/model", str(tmp_path))
    assert calls == ["org/model"]  # whole now


@pytest.mark.parametrize("module", [flux2_loading, flux3_loading])
def test_a_sampling_model_needs_no_vae(tmp_path, calls, module):
    _component(tmp_path / "org__model" / "transformer")
    (tmp_path / "org__model" / "flux-2-klein-9b.safetensors").write_bytes(b"x")
    module.resolve_model_dir("org/model", str(tmp_path), module.SAMPLE_PATTERNS
                             if hasattr(module, "SAMPLE_PATTERNS") else ["transformer/*"])
    assert calls == []
