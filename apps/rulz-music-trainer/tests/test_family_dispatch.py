"""Family dispatch tests with small CPU-only stages."""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from test_cli import CliFakeStage, _song
from rulzmusic import families, train as cli
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import train
from rulzmusic.export_checkpoint import export_checkpoint
from rulzmusic.families.acestep15.stage import AceStepAcousticStage
from rulzmusic.probes import ProbeSettings, Scorer, probe_prompts


def test_build_and_keep_dispatch(monkeypatch, tmp_path):
    package = ModuleType("rulzmusic.families.fakefamily")
    package.__path__ = []
    package.build = lambda cfg: ("family", cfg)
    keep = ModuleType(package.__name__ + ".keep")
    keep.export_from_checkpoint = lambda run, step, name, cfg: {"run": run, "step": step, "name": name, "family": cfg.family}
    monkeypatch.setitem(families.FAMILIES, "fakefamily", lambda: None)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, keep.__name__, keep)
    data = {"family": "fakefamily", "dataset": "data", "output_dir": "out"}
    cfg = cli.RunConfig.from_dict(data)
    assert cli.build_family(cfg) == ("family", cfg)
    (tmp_path / "run_config.json").write_text(json.dumps(data), encoding="utf-8")
    assert export_checkpoint(tmp_path, 3, "choice") == {"run": tmp_path, "step": 3, "name": "choice", "family": "fakefamily"}
    with pytest.raises(ValueError, match="batch_size 1"):
        cli.check_loop_for_family("stableaudio3", LoopConfig(batch_size=2))


def test_run_dispatch_and_cache(tmp_path):
    class Stage(CliFakeStage):
        def export_run(self, out_dir, name, meta):
            self.export_args = out_dir, name, meta
            path = out_dir / (name + ".other")
            path.write_text("export", encoding="utf-8")
            return {"other": path}

    data = tmp_path / "data"
    _song(data, "song")
    cfg = cli.RunConfig.from_dict({"family": "fakefamily", "dataset": str(data), "output_dir": str(tmp_path / "out"),
                                   "name": "test", "train": {"steps": 1, "timestep_mode": "uniform"}})
    stage = Stage()
    family = SimpleNamespace(settings=SimpleNamespace(variant="v1"))
    result = cli.run(cfg, family_factory=lambda cfg: (family, stage), job_dir=tmp_path / "job")
    assert Path(result["other"]).read_text(encoding="utf-8") == "export"
    assert stage.export_args[1] == "test" and stage.export_args[2]["steps"] == 1
    assert (data / ".rulz_cache" / "fakefamily-v1").is_dir()
    status = json.loads((tmp_path / "job" / "status.json").read_text(encoding="utf-8"))
    assert "other" in status["exports"]


@pytest.mark.parametrize("plain", [True, False])
def test_ace_export_run(tmp_path, plain):
    calls = []
    stage = SimpleNamespace(supports_peft_folder=lambda: plain,
                            export=lambda **kw: calls.append(kw))
    paths = AceStepAcousticStage.export_run(stage, tmp_path, "song", {"steps": 5})
    assert paths == ({"lora": tmp_path / "song.safetensors", "peft_folder": tmp_path / "song_peft"}
                     if plain else {"lora": tmp_path / "song.safetensors"})
    assert [call["fmt"] for call in calls] == (["ace_peft", "peft_folder"] if plain else ["ace_peft"])
    assert all(call["steps"] == 5 for call in calls)


def test_reference_timesteps_receive_batch(tmp_path):
    class Stage(CliFakeStage):
        def reference_timesteps(self, n, gen, batch=None):
            self.received = batch
            return torch.full((n,), 0.5)

    stage = Stage()
    train(stage, stage.make_items(2), LoopConfig(steps=1, batch_size=1, timestep_mode="reference",
                                                output_dir=str(tmp_path)))
    assert stage.received["latents"].shape[0] == 1


def test_no_lyrics_prompts_and_scorer(tmp_path):
    _song(tmp_path, "song", caption="music", lyrics="words")
    stage = SimpleNamespace(supports_lyrics=False)
    settings = ProbeSettings(scores=["lyrics"])
    prompts = probe_prompts(tmp_path, stage, settings, ["song.wav"], ["song.wav"], "mix",
                            [{"name": "own", "lyrics": "words"}])
    assert "instrumental" not in [p["name"] for p in prompts]
    assert all(p["lyrics"] == "[Instrumental]" for p in prompts)
    cfg = cli.RunConfig.from_dict({"family": "fake", "dataset": str(tmp_path), "output_dir": str(tmp_path / "out")})
    assert cli.default_sample_prompts(cfg, stage) == [{"name": "in_style", "caption": "music", "lyrics": "[Instrumental]"}]
    scorer = Scorer(tmp_path, settings, train_rels=[], held_out=[], supports_lyrics=False,
                    factories={"lyrics": lambda device: pytest.fail("lyric scorer constructed")})
    assert scorer._score_lyrics({}, {}, None, None, "words") is None


@pytest.mark.parametrize("given, expected", [
    ({"steps": 1}, ("reference", 0.1, 0.0)),
    ({"steps": 1, "timestep_mode": "uniform", "caption_dropout": 0.0, "max_grad_norm": 1.0}, ("uniform", 0.0, 1.0)),
])
def test_stableaudio3_loop_defaults_fill_only_missing_keys(monkeypatch, tmp_path, given, expected):
    seen = {}

    class Captured(Exception):
        pass

    def fake_train(stage, items, loop_cfg, **kw):
        seen["cfg"] = loop_cfg
        raise Captured

    monkeypatch.setattr(cli, "train", fake_train)
    data = tmp_path / "data"
    _song(data, "song")
    cfg = cli.RunConfig.from_dict({"family": "stableaudio3", "dataset": str(data), "output_dir": str(tmp_path / "out"),
                                   "name": "test", "train": given})
    family = SimpleNamespace(settings=SimpleNamespace(variant="v1"))
    with pytest.raises(Captured):
        cli.run(cfg, family_factory=lambda cfg: (family, CliFakeStage()), job_dir=tmp_path / "job")
    loop_cfg = seen["cfg"]
    assert (loop_cfg.timestep_mode, loop_cfg.caption_dropout, loop_cfg.max_grad_norm) == expected


def test_stableaudio3_example_config_validates_and_waits_for_the_licence():
    import yaml

    from rulzmusic.families.stableaudio3.family import LicenseNotAccepted
    from rulzmusic.webui import runconfig

    path = Path(__file__).resolve().parents[1] / "configs" / "stableaudio3-example.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["model"]["license_accepted"] is False and data["model"]["max_seconds"] is None
    assert runconfig.validate_config(data) == []
    with pytest.raises(LicenseNotAccepted):
        cli.build_family(cli.RunConfig.from_dict(data))
