"""HeartMuLa on the CPU with a tiny model (2-layer backbone and decoder, width 64), a fake tokenizer and a fake codec:
the prompt layout, the cache, teacher forcing against greedy generation, a training run through the loop, the parts
switch, caption dropout, both export layouts, Keep and a render. Nothing here loads the real weights."""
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
from rulzmusic.families.heartmula import settings_from_model
from rulzmusic.families.heartmula.stage import (MUQ_SLOT, HeartMuLaSettings, HeartMuLaStage, frame_rows,
                                                lora_module_names, prompt_ids, prompt_rows, tags_text)
from rulzmusic.families.heartmula.vendor.model import (AUDIO_EOS, TEXT_BOS, TEXT_EOS, HeartMuLa, HeartMuLaConfig,
                                                       LlamaSpec, apply_rope, rope_theta)



def tiny_config() -> HeartMuLaConfig:
    return HeartMuLaConfig(text_vocab_size=128256, audio_vocab_size=8197, muq_dim=16,
                           backbone=LlamaSpec(2, 4, 2, 64, 96, 512), decoder=LlamaSpec(2, 4, 2, 64, 96, 16))


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        return FakeEncoding([TEXT_BOS] + [3 + ord(c) % 250 for c in text][:30] + [TEXT_EOS])


class FakeCodec:
    def __init__(self):
        self.decoded = []

    def tokenize(self, wave, rate):
        n = int(wave.shape[-1] / rate * 12.5) + 1
        g = torch.Generator().manual_seed(n)
        return torch.randint(0, 32, (8, n), generator=g)

    def detokenize(self, codes, steps):
        self.decoded.append((codes.shape, steps))
        return torch.zeros(2, int(codes.shape[1] / 12.5 * 48000) + 100)


def tiny_stage(**settings) -> HeartMuLaStage:
    torch.manual_seed(0)
    values = dict(rank=4, alpha=8.0, model_dtype="float32", device="cpu", max_seconds=1.0,  # 12 frames
                  gradient_checkpointing=False)
    values.update(settings)
    return HeartMuLaStage(HeartMuLaSettings(**values), model=HeartMuLa(tiny_config()).float(),
                          codec=FakeCodec(), tokenizer=FakeTokenizer())


def item(seconds: float, seed: int = 0, lyrics: str = "[Verse]\nLa la") -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"waveform": 0.1 * torch.randn(2, int(24000 * seconds), generator=g), "sample_rate": 24000,
            "caption": "Dream Pop, piano", "custom_tag": "rulzpop", "lyrics": lyrics}


def test_settings_and_prompt_layout():
    assert tags_text("Piano, Happy") == "<tag>piano, happy</tag>"
    tok = FakeTokenizer()
    ids = prompt_ids(tok, "Piano", "[Verse]\nHello")
    assert tok.calls == ["<tag>piano</tag>", "[verse]\nhello"]
    assert ids.count(MUQ_SLOT) == 1 and ids[0] == TEXT_BOS and ids[-1] == TEXT_EOS
    toks, mask, muq = prompt_rows(torch.tensor(ids))
    assert muq == ids.index(MUQ_SLOT) and toks.shape == (len(ids), 9) and toks[muq, -1] == 0
    assert mask[:, -1].all() and not mask[:, :-1].any()
    rows, rmask = frame_rows(torch.arange(16).view(8, 2))
    assert rows[0, :8].tolist() == [0, 2, 4, 6, 8, 10, 12, 14] and rows[0, 8] == 0
    assert rmask[:, :8].all() and not rmask[:, 8].any()
    with pytest.raises(ValueError, match="parts"):
        HeartMuLaSettings(parts="neither")
    with pytest.raises(ValueError, match="decoder_frames"):
        HeartMuLaSettings(decoder_frames=0)
    with pytest.raises(ValueError, match="unknown model keys"):
        settings_from_model({"rank": 8, "variant": "base"})


def test_rope_matches_torchtune_layout():
    """Interleaved pairs: (x0, x1) rotate together, not (x0, x_{d/2})."""
    theta = rope_theta(8, 500_000, 32)
    assert theta.shape == (4,) and theta[0] == 1.0  # the highest frequency is never scaled
    x = torch.zeros(1, 1, 1, 8)
    x[..., 0] = 1.0
    ang = torch.full((1, 1, 4), torch.pi / 2)
    out = apply_rope(x, torch.cos(ang), torch.sin(ang))
    assert torch.allclose(out[0, 0, 0, :2], torch.tensor([0.0, 1.0]), atol=1e-6)


def test_build_cache():
    stage = tiny_stage()
    cached = stage.build_cache(item(1.0))
    assert cached["song_length"] == 13 and cached["codes"].shape == (8, 13) and cached["codes"].dtype == torch.int32
    assert (cached["prompt_ids"] == MUQ_SLOT).sum() == 1
    assert stage._tokenizer.calls[0] == "<tag>rulzpop, dream pop, piano</tag>"
    assert {f.name for f in stage.cache_fields()} == {"codes", "prompt_ids"}
    assert stage.window_policy() == "head"


def test_lora_targets_by_part():
    model = HeartMuLa(tiny_config())
    targets = ("q_proj", "k_proj", "v_proj", "output_proj", "w1", "w2", "w3")
    both = lora_module_names(model, targets, "both")
    assert len(both) == 28 and {n.split(".")[0] for n in both} == {"backbone", "decoder"}
    assert lora_module_names(model, ("q_proj",), "decoder") == ["decoder.layers.0.attn.q_proj",
                                                                 "decoder.layers.1.attn.q_proj"]
    assert not any("head" in n or "projection" in n or "embeddings" in n for n in both)


def test_teacher_forcing_matches_greedy_generation():
    """The training forward reads exactly what generation reads: with top-k 1 every generated code is the argmax of
    the training logits at its row (backbone with and without the key/value cache, decoder teacher forcing)."""
    torch.manual_seed(3)
    model = HeartMuLa(tiny_config()).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)
    ids = torch.tensor([TEXT_BOS, 5, 6, TEXT_EOS, MUQ_SLOT, TEXT_BOS, 9, 10, 11, TEXT_EOS])
    toks, mask, muq = prompt_rows(ids)
    for cfg_scale in (1.0, 1.5):
        codes = model.generate(toks[None], mask[None], muq, 6, topk=1, cfg_scale=cfg_scale)
        n = codes.shape[1]
        assert n >= 2
        rows, rmask = frame_rows(codes)
        seq, smask = torch.cat([toks, rows])[None], torch.cat([mask, rmask])[None]
        if cfg_scale == 1.0:
            with torch.no_grad():
                c0, dec = model.train_logits(seq, smask, muq, toks.shape[0], None, torch.arange(n))
            assert c0[:n].argmax(-1).tolist() == codes[0].tolist()
            assert dec.argmax(-1).T.tolist() == codes[1:].tolist()


def train_items(stage):
    return [stage.build_cache(item(0.8, seed=1)), stage.build_cache(item(1.6, seed=2))]


def test_training_learns_and_only_the_lora_changes():
    stage = tiny_stage()
    items = train_items(stage)
    nets = stage.load_trainable(None)
    model = nets["heartmula"]
    frozen = {k: v.clone() for k, v in model.state_dict().items() if "lora_" not in k}
    cfg = LoopConfig(steps=40, lr=5e-3, batch_size=1, grad_accum=1, timestep_mode="uniform", caption_dropout=0.0,
                     seed=1, max_grad_norm=1.0)
    result = train(stage, items, cfg, nets=nets)
    assert np.isfinite(result.losses).all()
    assert np.mean(result.losses[-10:]) < np.mean(result.losses[:10])
    after = model.state_dict()
    for name, value in frozen.items():
        assert torch.equal(after[name], value), name


def test_end_of_audio_only_after_a_whole_song_and_parts():
    stage = tiny_stage()
    cached = stage.build_cache(item(1.6))  # 21 frames, longer than the 12-frame crop
    nets = stage.load_trainable(None)
    rng = np.random.default_rng(0)
    crop = stage.collate([stage.make_example(cached, Window(0, 12, 21), rng, False)])
    whole = stage.collate([stage.make_example(cached, Window(0, 21, 21), rng, False)])
    _, t, m = stage.logits_and_targets(nets, crop)
    assert t.shape[1] == 13 + 7 * 12 and not m[0, 12] and m.sum() == 12 + 7 * 12
    _, t, m = stage.logits_and_targets(nets, whole)
    assert t[0, 21] == AUDIO_EOS and m[0, 21]
    with pytest.raises(ValueError, match="song start"):
        stage.make_example(cached, Window(3, 12, 21), rng, False)
    # a quarter of the frames train the decoder
    half = tiny_stage(decoder_frames=0.25)
    half.load_trainable(None)
    ex = half.make_example(cached, Window(0, 12, 21), rng, False)
    assert len(ex["decoder_rows"]) == 3
    # parts: the backbone alone has no decoder targets, the decoder alone no codebook 0
    back = tiny_stage(parts="backbone")
    bn = back.load_trainable(None)
    assert all(n.startswith("backbone.") for n in back.injected)
    _, t, _ = back.logits_and_targets(bn, crop)
    assert t.shape[1] == 13
    dec = tiny_stage(parts="decoder")
    dn = dec.load_trainable(None)
    _, t, _ = dec.logits_and_targets(dn, crop)
    assert t.shape[1] == 7 * 12


def test_caption_dropout_uses_the_unconditional_embedding():
    stage = tiny_stage()
    cached = stage.build_cache(item(0.8))
    nets = stage.load_trainable(None)
    rng = np.random.default_rng(0)
    cond = stage.collate([stage.make_example(cached, Window(0, 11, 11), rng, False)])
    drop = stage.collate([stage.make_example(cached, Window(0, 11, 11), rng, True)])
    assert bool(drop["uncond"][0]) and not bool(cond["uncond"][0])
    with torch.no_grad():
        a, _, _ = stage.logits_and_targets(nets, cond)
        b, _, _ = stage.logits_and_targets(nets, drop)
    assert not torch.allclose(a, b)
    model = nets["heartmula"]
    h = model.embed_rows(drop["tokens"], drop["tokens_mask"], torch.tensor([True]), drop["muq_index"])
    u = model.unconditional_text_embedding.weight[0]
    assert torch.allclose(h[0, 0], u) and torch.allclose(h[0, drop["muq_index"]], u)


def test_export_keep_and_render(tmp_path):
    stage = tiny_stage()
    nets = stage.load_trainable(None)
    for m in stage.injected.values():
        torch.nn.init.normal_(m.lora_up.weight, std=0.01)
    paths = stage.export_run(tmp_path, "run", {"steps": 3, "rights_source": "own"})
    tensors = load_file(str(paths["lora"]))
    key = "backbone.layers.0.attn.q_proj"
    m = stage.injected[key]
    assert len(tensors) == 2 * 28
    assert torch.allclose(tensors[f"{key}.lora_B.weight"].float(), (m.lora_up.weight * 2.0).to(torch.bfloat16).float())
    peft = load_file(str(paths["peft_folder"] / "adapter_model.safetensors"))
    assert torch.equal(peft[f"base_model.model.{key}.lora_B.weight"], m.lora_up.weight.detach())
    conf = json.loads((paths["peft_folder"] / "adapter_config.json").read_text(encoding="utf-8"))
    assert conf["r"] == 4 and conf["lora_alpha"] == 8.0 and "output_proj" in conf["target_modules"]
    # Keep: the same files from the loop's checkpoint names
    ck = {f"heartmula.{n}.lora_down.weight": mm.lora_down.weight.detach() for n, mm in stage.injected.items()}
    ck.update({f"heartmula.{n}.lora_up.weight": mm.lora_up.weight.detach() for n, mm in stage.injected.items()})
    run = tmp_path / "keep"
    step = run / "checkpoints" / "checkpoint-000003"
    step.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in ck.items()}, str(step / "trainable.safetensors"))
    (step / "state.json").write_text("{}", encoding="utf-8")
    from rulzmusic import train as cli
    from rulzmusic.export_checkpoint import export_checkpoint

    cfg = {"family": "heartmula", "name": "keep", "dataset": str(tmp_path), "output_dir": str(run),
           "model": {"rank": 4, "alpha": 8.0}}
    (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    kept = export_checkpoint(run, 3, None)
    assert torch.equal(load_file(kept["lora"])[f"{key}.lora_B.weight"], tensors[f"{key}.lora_B.weight"])
    assert Path(kept["peft_folder"], "adapter_config.json").is_file()
    # a render at strength 0.5
    stage.set_strength(0.5)
    out = stage.render_all(nets, [{"name": "p 1", "caption": "pop", "lyrics": ""}], 0.4, 7, 2, 1.0, tmp_path, 3)
    assert out[0]["name"] == "p_1" and Path(out[0]["path"]).is_file()
    assert stage._codec.decoded and stage._codec.decoded[0][1] == 10
    assert cli.RunConfig.from_dict(cfg).family == "heartmula"


def test_family_files_from_a_local_folder(tmp_path):
    from rulzmusic.families.heartmula.family import HeartMuLaFamily

    for name in ("HeartMuLa-oss-3B", "HeartCodec-oss", "HeartCodec-oss-encoder"):
        (tmp_path / name).mkdir()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        HeartMuLaFamily().resolve({"model_dir": str(tmp_path)})
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    files = HeartMuLaFamily().resolve({"model_dir": str(tmp_path)})
    assert files.model.name == "HeartMuLa-oss-3B" and files.encoder.name == "HeartCodec-oss-encoder"


def test_model_loads_a_heartlib_state_dict():
    """The parameter names are heartlib's: a state dict saved from one tiny model loads strictly into another."""
    a = HeartMuLa(tiny_config())
    sd = {k: v.clone() for k, v in a.state_dict().items()}
    assert "backbone.layers.0.sa_norm.scale" in sd and "decoder.norm.scale" in sd and "audio_head" in sd
    b = HeartMuLa.load_from_state_dict(tiny_config(), sd, dtype=torch.float32)
    assert torch.equal(b.audio_head, a.audio_head) and b.backbone.theta.device.type == "cpu"


def test_race_plan_and_example_config():
    import yaml

    from rulzmusic import race_plan
    from rulzmusic.webui import runconfig as rc

    base = {"family": "heartmula", "model": {"rank": 16, "alpha": 16.0}, "train": {"lr": 1e-4}}
    assert race_plan.apply_setting(base, "rank", 8)["model"]["alpha"] == 8
    with pytest.raises(ValueError, match="LoRA only"):
        race_plan.validate("adapter", ["lora", "lora@1e-3"], family="heartmula")
    with pytest.raises(ValueError, match="unknown model keys"):
        race_plan.apply_setting(dict(base, model={"rank": 16, "variant": "xl"}), "rank", 8)
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "heartmula-example.yaml").read_text(encoding="utf-8"))
    assert cfg["family"] == "heartmula" and rc.validate_config(cfg) == []


def test_audio_encoder_features_with_the_installed_transformers():
    """transformers 5.16 stopped returning hidden_states from a bare Wav2Vec2ConformerEncoder: tokenizing crashed. Every
    other extractor runs for real here too, on tiny widths."""
    from rulzmusic.families.heartmula.vendor.heartcodec.models.feature_extractors import HeartCodecFeatureExtractors

    torch.manual_seed(0)
    small = {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 32}
    net = HeartCodecFeatureExtractors({
        "whisper_config": {"d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 2, "encoder_ffn_dim": 32},
        "wavlm_config": small, "muencoder_config": {"conv_dim": 8, "conformer_config": small}})
    audio = torch.randn(1, 2, 24000 * 2 // 1920 * 1920 + 240) * 0.1
    acoustic, semantic, whisper, wavlm = net(audio)
    frames = (audio.shape[-1] - 240) // 960
    assert [f.shape for f in (acoustic, semantic, whisper, wavlm)] == [(1, frames, 64)] * 4

    mu = net.muencoder  # the same states, taken from an encoder cut off after 2 and after 11 layers
    layers, mu.conformer.layer_norm = mu.conformer.layers, torch.nn.Identity()
    wave = audio.flatten(0, 1)
    mel = (mu.preprocessor_melspec_2048(wave[..., :frames * 960])[..., :-1] - mu.mean) / mu.std
    for got, count in ((acoustic, 2), (semantic, 11)):
        mu.conformer.layers = layers[:count]
        want = mu.conformer(mu.conv(mel)).last_hidden_state
        assert torch.equal(got, net._stereo_features(want, 1))
    assert not any(layer._forward_hooks for layer in layers)
