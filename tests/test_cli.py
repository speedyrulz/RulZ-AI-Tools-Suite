"""The command line: dataset scanning, ACE-Step sidecars, config checks, cache reuse and an end-to-end run with a fake
stage (no model weights)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fakes import FakeFlowStage  # noqa: F401  (also sets up sys.path)
from rulzmusic import train as cli
from rulzmusic.core.config import LoopConfig


def _song(folder: Path, name: str, caption: str = "", lyrics: str | None = None, meta: dict | None = None) -> Path:
    audio = folder / f"{name}.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFF fake")
    if caption:
        (folder / f"{name}.caption.txt").write_text(caption, encoding="utf-8")
    if lyrics is not None:
        (folder / f"{name}.lyrics.txt").write_text(lyrics, encoding="utf-8")
    if meta is not None:
        (folder / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return audio


class CliFakeStage(FakeFlowStage):
    """The fake flow stage, building its cache from a sidecar item and exporting a tiny file."""

    def __init__(self) -> None:
        super().__init__()
        self.built: list[str] = []
        self.released = False
        self.nets = None

    def build_cache(self, item):
        self.built.append(Path(item["audio_path"]).name)
        g = torch.Generator().manual_seed(len(item["caption"]) + 7)
        cond = torch.randn(self.cond_dim, generator=g)
        length = 20
        return {"latents": torch.randn(length, self.channels, generator=g), "cond": cond, "song_length": length}

    def release_encoders(self):
        self.released = True

    def load_trainable(self, cfg):
        self.nets = super().load_trainable(cfg)
        return self.nets

    def export(self, adapters=None, fmt="ace_peft", path=None, **metadata):
        from safetensors.torch import save_file

        save_file({k: v.detach().contiguous() for k, v in self.nets["net"].state_dict().items()}, str(path),
                  metadata={k: str(v) for k, v in metadata.items()})


def test_scan_skips_hidden_and_non_audio(tmp_path):
    _song(tmp_path, "a")
    _song(tmp_path / "sub", "b")
    _song(tmp_path / ".rulz_cache", "c")
    _song(tmp_path, ".hidden")
    (tmp_path / "notes.txt").write_text("x")
    names = [p.name for p in cli.scan_dataset(tmp_path)]
    assert names == ["a.wav", "b.wav"]


def test_sidecars_follow_ace_step_format(tmp_path):
    audio = _song(tmp_path, "song", caption="dreamy synth pop", lyrics="[Verse]\nla la",
                  meta={"caption": "from json", "bpm": 120, "keyscale": "C major", "timesignature": "4",
                        "language": "en", "lyrics": "json lyrics"})
    item = cli.read_sidecars(audio)
    assert item["caption"] == "dreamy synth pop"  # the caption file wins over the JSON
    assert item["lyrics"] == "[Verse]\nla la"
    assert item["bpm"] == 120 and item["keyscale"] == "C major" and item["language"] == "en"


def test_sidecars_accept_simpletuner_lyrics_and_utf16(tmp_path):
    audio = _song(tmp_path, "song")
    (tmp_path / "song.lyrics").write_bytes("café lyrics".encode("utf-16"))
    item = cli.read_sidecars(audio)
    assert item["lyrics"] == "café lyrics"
    assert item["caption"] == ""


def test_config_rejects_unknown_and_missing_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        cli.RunConfig.from_dict({"family": "acestep15", "dataset": "d", "output_dir": "o", "typo": 1})
    with pytest.raises(ValueError, match="missing config keys"):
        cli.RunConfig.from_dict({"family": "acestep15"})


def test_acestep15_needs_batch_size_one():
    cli.check_loop_for_family("acestep15", LoopConfig(batch_size=1, grad_accum=4))
    with pytest.raises(ValueError, match="batch_size 1"):
        cli.check_loop_for_family("acestep15", LoopConfig(batch_size=2))
    cli.check_loop_for_family("fake", LoopConfig(batch_size=2))


def _run(tmp_path, stage, steps=30, variant="v1"):
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "out"), "name": "test",
        "train": {"steps": steps, "lr": 3e-3, "batch_size": 2, "seed": 1, "timestep_mode": "uniform"},
    })
    family = SimpleNamespace(settings=SimpleNamespace(variant=variant))
    return cli.run(cfg, family_factory=lambda c: (family, stage))


def test_end_to_end_encodes_trains_exports_and_reuses_cache(tmp_path):
    for i in range(3):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))
    stage = CliFakeStage()
    written = _run(tmp_path, stage)
    assert sorted(stage.built) == ["s0.wav", "s1.wav", "s2.wav"] and stage.released
    assert Path(written["lora"]).is_file() and written["checkpoints"]
    assert written["final_loss"] is not None

    again = CliFakeStage()
    _run(tmp_path, again, steps=2)
    assert again.built == []  # valid cache reused

    time.sleep(0.05)
    changed = tmp_path / "data" / "s1.wav"
    changed.write_bytes(b"RIFF changed")
    os.utime(changed, None)
    third = CliFakeStage()
    _run(tmp_path, third, steps=2)
    assert third.built == ["s1.wav"]  # only the newer audio file is encoded again


def test_changed_producer_invalidates_cache(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    _run(tmp_path, CliFakeStage(), steps=2)
    other_variant = CliFakeStage()
    _run(tmp_path, other_variant, steps=2, variant="v2")  # another variant gets its own manifest check
    assert other_variant.built == ["s0.wav"]


def test_empty_dataset_is_an_error(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(ValueError, match="no audio files"):
        _run(tmp_path, CliFakeStage())
