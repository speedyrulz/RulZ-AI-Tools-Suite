"""LTX-2.3: a model_path that names a file trains that file, not another LTX-2.3 file in its folder."""

import pytest

from rulztrainer.config import TrainConfig
from rulztrainer.ltx2 import loading as L


@pytest.mark.parametrize("name", ["ltx-2.3-22b-dev-fp8.safetensors", "my-ltx2-finetune.safetensors"])
def test_model_path_naming_a_file_uses_that_file(tmp_path, monkeypatch, name):
    for f in (L.DEV_FILE, name):
        (tmp_path / f).write_bytes(b"x")
    cfg = TrainConfig(model_arch="ltx2", model_source="hf", model_path=str(tmp_path / name))
    got = []
    monkeypatch.setattr(L, "load_transformer_file", lambda path, *a, **kw: got.append(path))
    monkeypatch.setattr(L, "load_vae_file", lambda path, *a, **kw: got.append(path))
    model_dir = L.resolve_for_config(cfg)
    L.get_transformer(cfg, model_dir, "cpu")
    L.get_vae(cfg, model_dir)
    assert got == [tmp_path / name] * 2
    cfg.model_path = str(tmp_path)  # the folder: the dev file
    L.get_vae(cfg, L.resolve_for_config(cfg))
    assert got[-1] == tmp_path / L.DEV_FILE
