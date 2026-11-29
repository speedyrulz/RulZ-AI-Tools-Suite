"""Checkpoint export and probe checkpoint timing on CPU."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import save_checkpoint, train, trainable_parameters
from rulzmusic.export_checkpoint import export_checkpoint, main
from rulzmusic.families.acestep15.export import save_ace_peft, save_peft_folder
from test_acestep15_stage import cached_item, tiny_stage


def test_export_matches_real_injection(tmp_path):
    stage = tiny_stage(seed=7)
    nets = stage.load_trainable(None)
    with torch.no_grad():
        for adapter in stage.injected.values():
            adapter.lora_up.weight.normal_()
    params = trainable_parameters(nets)
    optimizer = torch.optim.AdamW(list(params.values()))
    save_checkpoint(tmp_path / "checkpoints" / "checkpoint-000003", 3, params, optimizer,
                    torch.Generator().manual_seed(1), np.random.default_rng(1))
    cfg = {"family": "acestep15", "dataset": str(tmp_path), "output_dir": str(tmp_path), "name": "song",
           "model": {"rank": 4, "alpha": 8}, "rights": {"source": "own", "note": "test"}}
    (tmp_path / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    result = export_checkpoint(tmp_path, 3)
    meta = dict(trainer="RulZ Music Trainer", steps=3, rights_source="own", rights_note="test")
    save_ace_peft(stage.injected, tmp_path / "live.safetensors", **meta)
    save_peft_folder(stage.injected, tmp_path / "live_peft", **meta)
    for actual, expected in [(result["lora"], tmp_path / "live.safetensors"),
                             (tmp_path / "song-chosen_peft" / "adapter_model.safetensors",
                              tmp_path / "live_peft" / "adapter_model.safetensors")]:
        a, b = load_file(str(actual)), load_file(str(expected))
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a)
        with safe_open(str(actual), framework="pt") as af, safe_open(str(expected), framework="pt") as bf:
            actual_meta = af.metadata()
            actual_meta.pop("rulzmusic_chosen_step", None)
            assert actual_meta == bf.metadata()
    for filename in ("adapter_config.json", "rulzmusic_adapter.json"):
        assert json.loads((tmp_path / "song-chosen_peft" / filename).read_text(encoding="utf-8")) == json.loads(
            (tmp_path / "live_peft" / filename).read_text(encoding="utf-8"))
    export_checkpoint(tmp_path, 3)  # replacing an existing folder also works
    assert main([str(tmp_path), "--step", "4"]) == 1
    (tmp_path / "checkpoints" / "checkpoint-000003" / "state.json").unlink()
    with pytest.raises(FileNotFoundError, match="state.json"):
        export_checkpoint(tmp_path, 3)


def test_save_steps_before_callback(tmp_path):
    stage = tiny_stage()
    nets = stage.load_trainable(None)
    seen = []
    cfg = LoopConfig(steps=3, save_every=2, output_dir=str(tmp_path))
    result = train(stage, [cached_item(15)], cfg, nets=nets, save_steps=[1, 2],
                   every_steps=[(1, lambda step: seen.append((step, (tmp_path / f"checkpoint-{step:06d}" /
                                                                      "state.json").is_file())))])
    assert seen == [(1, True), (2, True), (3, True)]
    assert [p.name for p in result.checkpoints] == ["checkpoint-000001", "checkpoint-000002", "checkpoint-000003"]


def test_a_failed_replace_keeps_the_earlier_kept_pair(tmp_path, monkeypatch):
    from rulzmusic import export_checkpoint as ec
    single, folder = tmp_path / "x-chosen.safetensors", tmp_path / "x-chosen_peft"
    single.write_bytes(b"old single")
    folder.mkdir()
    (folder / "adapter.bin").write_bytes(b"old folder")

    def write_single(path):
        path.write_bytes(b"new single")

    def write_folder(path):
        path.mkdir()
        (path / "adapter.bin").write_bytes(b"new folder")

    real_replace = ec.os.replace

    def failing_replace(src, dst):
        if Path(dst) == single and Path(src).name.startswith(".x-chosen.safetensors.new-"):
            raise PermissionError("locked")  # the single file is locked, after the folder was already replaced
        return real_replace(src, dst)

    monkeypatch.setattr(ec.os, "replace", failing_replace)
    with pytest.raises(PermissionError):
        ec._write_both(tmp_path, single, folder, write_single, write_folder)
    assert single.read_bytes() == b"old single"
    assert (folder / "adapter.bin").read_bytes() == b"old folder"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x-chosen.safetensors", "x-chosen_peft"]  # no leftovers

    monkeypatch.setattr(ec.os, "replace", real_replace)
    ec._write_both(tmp_path, single, folder, write_single, write_folder)
    assert single.read_bytes() == b"new single" and (folder / "adapter.bin").read_bytes() == b"new folder"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x-chosen.safetensors", "x-chosen_peft"]
