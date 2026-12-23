"""YuE2 on the CPU with a tiny model (2 layers, hidden 32), the real VAE code at 2 channels and fake tokenizers: the
cache, the LoRA targets, a training run through the loop (flow + AR loss), the ComfyUI export, Keep and a render.
Nothing here loads the real weights."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

import conftest  # noqa: F401
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import train
from rulzmusic.core.window import Window
from rulzmusic.families.yue2 import settings_from_model
from rulzmusic.families.yue2.export import pairs_from_checkpoint
from rulzmusic.families.yue2.stage import (YuE2Settings, YuE2Stage, comfy_key, lora_module_names, normalise_lyrics,
                                           prompt_ids)
from rulzmusic.families.yue2.vendor.model import (ABC_END, ABC_START, CODEC_SIZE, EOD, MUSIC_START, YuE2Config,
                                                  YuE2Model)
from rulzmusic.families.yue2.vendor.vae import YuE2VAE


class TinyConfig(YuE2Config):
    hidden_size = 32
    intermediate_size = 64
    num_hidden_layers = 2
    num_attention_heads = 4
    num_key_value_heads = 2
    head_dim = 8
    max_position_embeddings = 4096


class FakeTextTokenizer:
    def __init__(self):
        self.calls = []

    def prefix_head_ids(self, style, lyrics, cot="off"):
        self.calls.append((style, lyrics, cot))
        return [EOD] + [ord(c) % 1000 for c in (style + "|" + lyrics)][:40] + [ABC_START]

    @staticmethod
    def abc_tail_ids(abc_ids):
        return list(abc_ids) + [ABC_END, MUSIC_START]


class FakeSemantic:
    def to(self, device):
        return self

    def tokenize(self, wave, sr):
        n = wave.shape[-1] // 1920
        g = torch.Generator().manual_seed(n)
        return torch.randint(0, 64, (n,), generator=g)  # a small part of the 32768 codes, so the AR can learn them


def tiny_stage(**settings) -> YuE2Stage:
    torch.manual_seed(0)
    values = dict(rank=4, alpha=8.0, model_dtype="float32", device="cpu", max_seconds=0.4,  # 10 frames
                  gradient_checkpointing=False)
    values.update(settings)
    return YuE2Stage(YuE2Settings(**values), model=YuE2Model(TinyConfig()).float(), vae=YuE2VAE(channels=2).eval(),
                     tokenizer=FakeTextTokenizer(), semantic=FakeSemantic())


def item(seconds: float, seed: int = 0, lyrics: str = "[VERSE 1]\nla la") -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"waveform": 0.1 * torch.randn(2, int(48000 * seconds), generator=g), "caption": "dream pop",
            "custom_tag": "rulzpop", "lyrics": lyrics}


def test_settings_and_prompt():
    assert normalise_lyrics("[VERSE 1]\nla\n[pre-chorus]\nho\r\n") == "[Verse 1]\nla\n[Pre-Chorus]\nho"
    assert normalise_lyrics("") == "[Instrumental]"
    tok = FakeTextTokenizer()
    ids = prompt_ids(tok, "style", "[CHORUS]\nhey")
    assert tok.calls == [("style", "[Chorus]\nhey", "off")] and ids[-2:] == [ABC_END, MUSIC_START]
    with pytest.raises(ValueError, match="experts"):
        YuE2Settings(experts="neither")
    with pytest.raises(ValueError, match="targets"):
        YuE2Settings(targets=("lm_head",))
    with pytest.raises(ValueError, match="unknown model keys"):
        settings_from_model({"rank": 8, "variant": "base"})
    assert comfy_key("nar.model.layers.0.mlp.down_proj") == "diffusion_model.model.layers.0.mlp.down_proj"
    assert comfy_key("ar.model.layers.1.self_attn.qkv_proj") == "text_encoders.model.layers.1.self_attn.qkv_proj"


def test_build_cache():
    stage = tiny_stage()
    cached = stage.build_cache(item(1.0))
    assert cached["song_length"] == 25 and cached["target_latents"].shape == (25, 64)
    assert cached["tokens"].shape == (25,) and cached["tokens"].dtype == torch.int32
    assert cached["prompt_ids"][0] == EOD and cached["prompt_ids"][-1] == MUSIC_START
    assert stage._tokenizer.calls[-1] == ("rulzpop, dream pop", "[Verse 1]\nla la", "off")
    assert {f.name for f in stage.cache_fields()} == {"target_latents", "tokens", "prompt_ids"}


def test_lora_targets_by_expert():
    model = YuE2Model(TinyConfig())
    both = lora_module_names(model, ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"), "both")
    assert len(both) == 16 and {n.split(".")[0] for n in both} == {"ar", "nar"}
    nar = lora_module_names(model, ("qkv_proj",), "nar")
    assert nar == ["nar.model.layers.0.self_attn.qkv_proj", "nar.model.layers.1.self_attn.qkv_proj"]
    assert not any("lm_head" in n or "vae2llm" in n for n in both)


def train_items(stage):
    return [stage.build_cache(item(0.8, seed=1)), stage.build_cache(item(0.6, seed=2))]


def test_training_learns_with_both_losses_and_only_the_lora_changes():
    stage = tiny_stage()
    items = train_items(stage)
    nets = stage.load_trainable(None)
    model = nets["yue2"]
    frozen = {k: v.clone() for k, v in model.state_dict().items() if "lora_" not in k}
    ar_up = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("ar.") and "lora_up" in k}
    seen = []
    flow_loss = stage.flow_loss
    stage.flow_loss = lambda pred, target, batch: (seen.append(batch["ar_ce"] is not None), flow_loss(pred, target, batch))[1]
    cfg = LoopConfig(steps=40, lr=5e-3, batch_size=1, grad_accum=1, timestep_mode="uniform", caption_dropout=0.0,
                     seed=1, max_grad_norm=1.0)
    result = train(stage, items, cfg, nets=nets)
    assert np.isfinite(result.losses).all() and len(seen) == 40 and all(seen)
    assert np.mean(result.losses[-10:]) < np.mean(result.losses[:10])
    after = model.state_dict()
    for name, value in frozen.items():
        assert torch.equal(after[name], value), name
    assert any(not torch.equal(after[k], v) for k, v in ar_up.items())  # the AR side learned from its own loss


def test_the_flow_loss_alone_never_trains_the_ar_side():
    stage = tiny_stage(ar_loss_weight=0.0)
    items = train_items(stage)
    nets = stage.load_trainable(None)
    model = nets["yue2"]
    ar_up = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("ar.") and "lora_up" in k}
    nar_up = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("nar.") and "lora_up" in k}
    train(stage, items, LoopConfig(steps=5, lr=5e-3, batch_size=1, timestep_mode="uniform", caption_dropout=0.0),
          nets=nets)
    after = model.state_dict()
    assert all(torch.equal(after[k], v) for k, v in ar_up.items())
    assert any(not torch.equal(after[k], v) for k, v in nar_up.items())


def test_make_example_and_collate():
    stage = tiny_stage()
    cached = stage.build_cache(item(1.0))
    ex = stage.make_example(cached, Window(5, 10, 25), np.random.default_rng(0), True)
    assert torch.equal(ex["latents"], cached["target_latents"][5:15].float())
    assert torch.equal(ex["tokens"], cached["tokens"][5:15].long()) and ex["song_tokens"].shape == (25,)
    batch = stage.collate([ex])
    assert batch["latents"].shape == (1, 10, 64) and batch["frame_mask"].all()
    with pytest.raises(ValueError, match="batch_size 1"):
        stage.collate([ex, ex])


def test_export_keep_and_render(tmp_path):
    stage = tiny_stage()
    nets = stage.load_trainable(None)
    for m in stage.injected.values():
        torch.nn.init.normal_(m.lora_up.weight, std=0.01)
    paths = stage.export_run(tmp_path, "run", {"steps": 3, "rights_source": "own"})
    tensors = load_file(str(paths["lora"]))
    key = "diffusion_model.model.layers.0.self_attn.qkv_proj"
    assert f"{key}.lora_A.weight" in tensors and "text_encoders.model.layers.1.mlp.down_proj.lora_B.weight" in tensors
    m = stage.injected["nar.model.layers.0.self_attn.qkv_proj"]
    assert torch.allclose(tensors[f"{key}.lora_B.weight"].float(), (m.lora_up.weight * 2.0).to(torch.bfloat16).float())
    assert len(tensors) == 2 * 16
    # Keep: the same file from the loop's checkpoint names
    ck = {f"yue2.{n}.lora_down.weight": mm.lora_down.weight.detach() for n, mm in stage.injected.items()}
    ck.update({f"yue2.{n}.lora_up.weight": mm.lora_up.weight.detach() for n, mm in stage.injected.items()})
    run = tmp_path / "keep"
    step = run / "checkpoints" / "checkpoint-000003"
    step.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in ck.items()}, str(step / "trainable.safetensors"))
    (step / "state.json").write_text("{}", encoding="utf-8")
    from rulzmusic import train as cli
    from rulzmusic.export_checkpoint import export_checkpoint

    cfg = {"family": "yue2", "name": "keep", "dataset": str(tmp_path), "output_dir": str(run),
           "model": {"rank": 4, "alpha": 8.0}}
    (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    kept = export_checkpoint(run, 3, None)
    assert torch.equal(load_file(kept["lora"])[f"{key}.lora_B.weight"], tensors[f"{key}.lora_B.weight"])
    with pytest.raises(ValueError, match="unexpected"):
        pairs_from_checkpoint({"dit.x.lora_down.weight": torch.zeros(1)})
    # a render: AR tokens, NAR midpoint steps, VAE decode, at strength 0.5
    stage.set_strength(0.5)
    assert all(mm.multiplier == 0.5 for mm in stage.injected.values())
    out = stage.render_all(nets, [{"name": "p 1", "caption": "pop", "lyrics": ""}], 0.4, 7, 2, 1.0, tmp_path, 3)
    assert out[0]["name"] == "p_1" and Path(out[0]["path"]).is_file() and out[0]["seconds"] > 0
    assert cli.RunConfig.from_dict(cfg).family == "yue2"


def test_race_plan_yue2():
    from rulzmusic import race_plan

    base = {"family": "yue2", "model": {"rank": 16, "alpha": 16.0, "license_accepted": True},
            "train": {"lr": 1e-4, "timestep_mode": "logit_normal"}}
    assert race_plan.validate("rank", ["8", "32"], family="yue2") == [8, 32]
    cfg = race_plan.apply_setting(base, "rank", 32)
    assert cfg["model"]["rank"] == 32 and cfg["model"]["alpha"] == 32
    with pytest.raises(ValueError, match="LoRA only"):
        race_plan.validate("adapter", ["lora", "lora@1e-3"], family="yue2")
    with pytest.raises(ValueError, match="reference"):
        race_plan.apply_setting(base, "timestep_mode", "reference")
    assert race_plan.apply_setting(base, "timestep_mode", "uniform")["train"]["timestep_mode"] == "uniform"


def test_example_config_is_valid():
    import yaml

    from rulzmusic.webui import runconfig as rc

    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "yue2-example.yaml").read_text(encoding="utf-8"))
    assert cfg["family"] == "yue2" and cfg["model"]["license_accepted"] is False
    assert rc.validate_config(cfg) == []
