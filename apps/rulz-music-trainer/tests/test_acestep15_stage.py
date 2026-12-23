"""ACE-Step 1.5 acoustic stage on a tiny random model (CPU, no weights)."""
import copy
import importlib.util
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import train, trainable_parameters
from rulzmusic.core.window import Window
from rulzmusic.families import FAMILIES, get_family
from rulzmusic.families.acestep15 import stage as ace_stage
from rulzmusic.families.acestep15.family import AceStep15Family, AceStepCodec
from rulzmusic.families.acestep15.stage import (AceStepAcousticStage, AceStepFiles, AceStepSettings,
                                                build_context_latents, build_text_prompt, fingerprint)
from rulzmusic.families.acestep15.vendor.configuration_acestep_v15 import AceStepConfig
from rulzmusic.families.acestep15.vendor.modeling_acestep_v15_base import (AceStepConditionGenerationModel,
                                                                           sample_t_r)

warnings.filterwarnings("ignore")

APP = Path(__file__).resolve().parents[1]
REF = APP.parents[1] / "_research" / "ace15-ref"
HIDDEN, TEXT_DIM = 32, 16

# The real 2B base config with only sizes shrunk; layer_types, channel counts (64 / 128 / 192), fsq and timestep
# settings are the official ones.
TINY_CONFIG = {
    "attention_bias": False, "attention_dropout": 0.0, "audio_acoustic_hidden_dim": 64, "data_proportion": 0.5,
    "fsq_dim": 32, "fsq_input_levels": [8, 8, 8, 5, 5, 5], "fsq_input_num_quantizers": 1, "head_dim": 8,
    "hidden_act": "silu", "hidden_size": HIDDEN, "in_channels": 192, "initializer_range": 0.02,
    "intermediate_size": 64, "layer_types": ["sliding_attention", "full_attention"], "max_position_embeddings": 256,
    "num_attention_heads": 4, "num_attention_pooler_hidden_layers": 1, "num_audio_decoder_hidden_layers": 2,
    "num_hidden_layers": 2, "num_key_value_heads": 2, "num_lyric_encoder_hidden_layers": 1,
    "num_timbre_encoder_hidden_layers": 1, "patch_size": 2, "pool_window_size": 5, "rms_norm_eps": 1e-06,
    "rope_scaling": None, "rope_theta": 1000000, "sliding_window": 4, "text_hidden_dim": TEXT_DIM,
    "timbre_fix_frame": 10, "timbre_hidden_dim": 64, "timestep_mu": -0.4, "timestep_sigma": 1.0,
    "use_cache": True, "use_sliding_window": True, "vocab_size": 100,
}


def tiny_model(seed: int = 0, dtype: torch.dtype = torch.float32, **overrides) -> AceStepConditionGenerationModel:
    torch.manual_seed(seed)
    config = AceStepConfig(**{**TINY_CONFIG, **overrides}, attn_implementation="sdpa")
    return AceStepConditionGenerationModel(config).to(dtype)


def tiny_stage(seed: int = 0, dtype: str = "float32", **settings) -> AceStepAcousticStage:
    values = dict(model_dtype=dtype, rank=4, alpha=8.0, max_seconds=0.6, device="cpu")  # 0.6 s = 15 frames
    values.update(settings)
    torch_dt = getattr(torch, dtype)
    return AceStepAcousticStage(AceStepSettings(**values), model_factory=lambda: tiny_model(seed, torch_dt))


def cached_item(length: int, enc_len: int = 9, seed: int = 0, level: float = 2.0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "target_latents": level + 0.1 * torch.randn(length, 64, generator=g),
        "context_latents": torch.cat([torch.randn(length, 64, generator=g), torch.ones(length, 64)], dim=-1),
        "encoder_hidden_states": torch.randn(enc_len, HIDDEN, generator=g),
        "encoder_attention_mask": torch.ones(enc_len),
        "song_length": length,
    }


def test_registry():
    assert "acestep15" in FAMILIES
    family = get_family("acestep15")
    assert isinstance(family, AceStep15Family)
    assert family.name == "acestep15" and family.label == "ACE-Step 1.5"
    assert family.variants == ace_stage.VARIANTS == ("base", "sft", "turbo", "xl-base", "xl-sft", "xl-turbo")
    stage = family.stages["acoustic"]
    assert (stage.objective, stage.frame_rate, stage.crop_multiple, stage.max_seconds) == ("flow", 25.0, 1, 30.0)
    with pytest.raises(ValueError):
        get_family("nope")


def test_predict_matches_direct_decoder_call():
    stage = tiny_stage()
    nets = stage.load_trainable(LoopConfig())
    model = nets["dit"]
    examples = [stage.make_example(cached_item(n, seed=n), Window(0, n, n), np.random.default_rng(0), False)
                for n in (11, 11)]  # equal lengths: the stage refuses to pad different ones together
    batch = stage.collate(examples)
    g = torch.Generator().manual_seed(1)
    x_t = torch.randn(2, 11, 64, generator=g)
    t = torch.tensor([0.3, 0.8])
    model.eval()
    with torch.no_grad():
        out = stage.predict(nets, batch, x_t, t)
        direct = model.decoder(hidden_states=x_t, timestep=t, timestep_r=t, attention_mask=batch["attention_mask"],
                               encoder_hidden_states=batch["encoder_hidden_states"],
                               encoder_attention_mask=batch["encoder_attention_mask"],
                               context_latents=batch["context_latents"])[0]
    assert out.shape == (2, 11, 64) and out.dtype == torch.float32
    assert torch.equal(out, direct)


def test_predict_in_bfloat16_returns_float32_and_trains():
    stage = tiny_stage(dtype="bfloat16")
    nets = stage.load_trainable(None)
    assert nets["dit"].null_condition_emb.dtype == torch.bfloat16
    assert all(m.lora_down.weight.dtype == torch.float32 for m in stage.injected.values())
    batch = stage.collate([stage.make_example(cached_item(9), Window(0, 9, 9), np.random.default_rng(0), False)])
    out = stage.predict(nets, batch, torch.randn(1, 9, 64), torch.tensor([0.5]))
    assert out.dtype == torch.float32 and out.shape == (1, 9, 64) and torch.isfinite(out).all()
    try:
        out.square().mean().backward()
    except RuntimeError as e:  # some CPUs' oneDNN has no bf16 backward ("avx2_vnni_2"); GPUs do
        if "does not support bf16" in str(e):
            pytest.skip(f"this CPU cannot run bfloat16 backward: {e}")
        raise
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable_parameters(nets).values())


def fixed_loss(stage, nets, items, draws: int = 12) -> float:
    """Masked flow loss over fixed windows, noise and timesteps (the same every call)."""
    from rulzmusic.core.losses import masked_mse

    gen = torch.Generator().manual_seed(1234)
    nets["dit"].eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(draws):
            for c in items:  # one item per batch: the stage does not pad different lengths together
                batch = stage.collate([stage.make_example(c, Window(0, min(c["song_length"], 15), c["song_length"]),
                                                          np.random.default_rng(0), False)])
                x0 = batch["latents"]
                noise = torch.randn(x0.shape, generator=gen)
                t = stage.reference_timesteps(x0.shape[0], gen)
                s = t.view(-1, 1, 1)
                pred = stage.predict(nets, batch, (1 - s) * x0 + s * noise, t)
                total += float(masked_mse(pred, noise - x0, batch["frame_mask"])) / len(items)
    nets["dit"].train()
    return total / draws


def test_train_lowers_loss_and_changes_only_lora(tmp_path):
    stage = tiny_stage(gradient_checkpointing=True)
    items = [cached_item(12, seed=1), cached_item(20, seed=2)]  # one shorter and one longer than the 15-frame window
    nets = stage.load_trainable(None)
    model = nets["dit"]
    assert model.decoder.gradient_checkpointing
    params = trainable_parameters(nets)
    live = {n: p for n, p in params.items() if p.numel()}  # LoRALinear also holds empty placeholders of other kinds
    assert live and all("lora_down" in n or "lora_up" in n for n in live)
    assert all(n.startswith("dit.decoder.layers.") for n in params)
    before = {k: v.clone() for k, v in model.state_dict().items() if "lora_" not in k}
    lora_before = {k: v.clone() for k, v in model.state_dict().items() if "lora_up" in k}
    loss_before = fixed_loss(stage, nets, items)
    cfg = LoopConfig(steps=60, lr=1e-2, batch_size=1, grad_accum=2, timestep_mode="reference", caption_dropout=0.2,
                     seed=3, max_grad_norm=0.0)
    result = train(stage, items, cfg, nets=nets)
    loss_after = fixed_loss(stage, nets, items)
    assert np.isfinite(result.losses).all()
    assert loss_after < 0.93 * loss_before, (loss_before, loss_after)
    assert np.mean(result.losses[-10:]) < np.mean(result.losses[:10])
    after = model.state_dict()
    for name, value in before.items():
        assert torch.equal(after[name], value), name
    assert all(not torch.equal(after[k], v) for k, v in lora_before.items())


def test_window_slicing_and_padding():
    stage = tiny_stage()
    length = 12
    cached = cached_item(length)
    cached["target_latents"] = torch.arange(length, dtype=torch.float32).view(-1, 1).expand(-1, 64).clone()
    cached["context_latents"] = torch.arange(length, dtype=torch.float32).view(-1, 1).expand(-1, 128).clone() + 100
    cached["attention_mask"] = torch.tensor([1] * 6 + [0, 0] + [1] * 4)
    ex = stage.make_example(cached, Window(3, 5, length), np.random.default_rng(0), False)
    assert ex["latents"][:, 0].tolist() == [3, 4, 5, 6, 7]
    assert ex["context_latents"][:, 0].tolist() == [103, 104, 105, 106, 107]
    assert ex["frame_valid"].tolist() == [True, True, True, False, False]
    assert torch.equal(ex["encoder_hidden_states"], cached["encoder_hidden_states"])
    assert torch.equal(ex["encoder_attention_mask"], cached["encoder_attention_mask"])

    longer = stage.make_example(cached_item(7, enc_len=9, seed=5), Window(0, 7, 7), np.random.default_rng(0), False)
    with pytest.raises(ValueError, match="batch_size 1"):  # different lengths are never padded together
        stage.collate([ex, longer])
    other = stage.make_example(cached_item(5, enc_len=9, seed=5), Window(0, 5, 5), np.random.default_rng(0), False)
    batch = stage.collate([ex, other])
    assert batch["latents"].shape == (2, 5, 64) and batch["context_latents"].shape == (2, 5, 128)
    assert batch["frame_mask"].dtype == torch.bool
    assert batch["frame_mask"][0].tolist() == [True, True, True, False, False]  # the cached mask
    assert batch["frame_mask"][1].tolist() == [True] * 5
    assert batch["attention_mask"].equal(batch["frame_mask"].float())
    assert batch["encoder_hidden_states"].shape == (2, 9, HIDDEN)
    assert batch["encoder_attention_mask"][1].tolist() == [1.0] * 9


def test_loss_ignores_padding():
    """A batch whose second item is marked invalid after frame 5 gives the same masked loss whatever those frames hold."""
    from rulzmusic.core.losses import masked_mse

    stage = tiny_stage()
    second = cached_item(9, seed=2)
    second["attention_mask"] = torch.tensor([1] * 5 + [0] * 4)
    batch = stage.collate([
        stage.make_example(cached_item(9, seed=1), Window(0, 9, 9), np.random.default_rng(0), False),
        stage.make_example(second, Window(0, 9, 9), np.random.default_rng(0), False)])
    pred, target = torch.randn(2, 9, 64), torch.randn(2, 9, 64)
    base = masked_mse(pred, target, batch["frame_mask"])
    pred[1, 5:] = 1e6
    assert torch.equal(masked_mse(pred, target, batch["frame_mask"]), base)


def test_drop_cond_uses_null_condition_embedding():
    stage = tiny_stage()
    with pytest.raises(RuntimeError):
        stage.make_example(cached_item(8), Window(0, 8, 8), np.random.default_rng(0), True)
    nets = stage.load_trainable(None)
    cached = cached_item(8, enc_len=9)
    kept = stage.make_example(cached, Window(0, 8, 8), np.random.default_rng(0), False)
    dropped = stage.make_example(cached, Window(0, 8, 8), np.random.default_rng(0), True)
    null = nets["dit"].null_condition_emb.detach()
    assert dropped["encoder_hidden_states"].shape == cached["encoder_hidden_states"].shape
    assert torch.equal(dropped["encoder_hidden_states"], null.expand(1, 9, HIDDEN)[0])
    assert torch.equal(dropped["encoder_attention_mask"], cached["encoder_attention_mask"])
    assert torch.equal(kept["encoder_hidden_states"], cached["encoder_hidden_states"])
    assert dropped["encoder_hidden_states"] is not cached["encoder_hidden_states"]


@pytest.mark.parametrize("mu, sigma", [(-0.4, 1.0), (0.3, 0.6)])
def test_reference_timesteps_match_official_sample_t_r(mu, sigma):
    stage = tiny_stage()
    model = tiny_model(timestep_mu=mu, timestep_sigma=sigma)
    stage._model_factory = lambda: model
    stage.load_trainable(None)
    assert (stage.timestep_mu, stage.timestep_sigma) == (mu, sigma)  # read from the model config
    for n in (1, 4, 64):
        torch.manual_seed(11)
        official_t, official_r = sample_t_r(n, torch.device("cpu"), torch.float32, model.config.data_proportion,
                                            model.config.timestep_mu, model.config.timestep_sigma, use_meanflow=False)
        ours = stage.reference_timesteps(n, torch.Generator().manual_seed(11))
        assert torch.equal(ours, official_t) and torch.equal(official_t, official_r)
    big = stage.reference_timesteps(20000, torch.Generator().manual_seed(5))
    torch.manual_seed(5)
    official_big = sample_t_r(20000, torch.device("cpu"), torch.float32, 0.5, mu, sigma, use_meanflow=False)[0]
    assert abs(float(big.mean()) - float(official_big.mean())) < 1e-6
    single = torch.sigmoid(torch.randn(20000, generator=torch.Generator().manual_seed(6)) * sigma + mu)
    assert float(big.mean()) > float(single.mean()) + 0.02  # the larger of two draws, not one sigmoid-normal draw
    assert ((big > 0) & (big < 1)).all()


def test_loop_timestep_mode_reference_uses_stage():
    from rulzmusic.core.timesteps import sample_timesteps

    stage = tiny_stage()
    stage.load_trainable(None)
    t = sample_timesteps(8, torch.Generator().manual_seed(2), "reference", reference=stage.reference_timesteps)
    assert t.shape == (8,) and ((t > 0) & (t < 1)).all()


# ---- cache building with fake encoders

class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, padding, max_length, truncation, return_tensors):
        self.calls.append((text, max_length))
        ids = torch.zeros(1, max_length, dtype=torch.long)
        raw = torch.tensor([b % 100 for b in text.encode("utf-8")][:max_length])
        ids[0, : len(raw)] = raw
        mask = torch.zeros(1, max_length, dtype=torch.long)
        mask[0, : len(raw)] = 1
        return types.SimpleNamespace(input_ids=ids, attention_mask=mask)


class FakeTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(100, TEXT_DIM)
        self.layer = nn.Linear(TEXT_DIM, TEXT_DIM)

    def forward(self, ids):
        return types.SimpleNamespace(last_hidden_state=self.layer(self.embed_tokens(ids)))


class FakeCodec:
    def encode(self, wave):
        assert wave.ndim == 3 and wave.shape[1] == 2
        return torch.randn(1, wave.shape[-1] // 1920, 64, generator=torch.Generator().manual_seed(0))


def cache_stage(silence_frames: int = 40):
    tokenizer = FakeTokenizer()
    silence = torch.randn(1, silence_frames, 64, generator=torch.Generator().manual_seed(9))
    stage = AceStepAcousticStage(
        AceStepSettings(model_dtype="float32", device="cpu"), codec=FakeCodec(), text_encoder=FakeTextEncoder(),
        tokenizer=tokenizer, condition_model=tiny_model(), silence_latent=silence)
    return stage, tokenizer, silence


EXPECTED_PROMPT = (
    "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\nlofi rain, vinyl\n\n"
    "# Metas\n- bpm: 84\n- timesignature: N/A\n- keyscale: A minor\n- duration: 7 seconds\n<|endoftext|>\n")


def test_build_cache_assembles_prompt_and_tensors():
    stage, tokenizer, silence = cache_stage()
    item = {"waveform": torch.randn(2, 1920 * 10), "caption": "lofi rain, vinyl", "lyrics": "", "bpm": 84,
            "keyscale": "A minor", "duration": 7}
    cached = stage.build_cache(item)
    assert tokenizer.calls[0] == (EXPECTED_PROMPT, 256)
    assert tokenizer.calls[1] == ("[Instrumental]", 512)  # empty lyrics
    assert cached["song_length"] == 10 and cached["target_latents"].shape == (10, 64)
    assert cached["context_latents"].shape == (10, 128)
    assert torch.equal(cached["context_latents"][:, :64], silence[0, :10])
    assert (cached["context_latents"][:, 64:] == 1).all()
    n = cached["encoder_hidden_states"].shape[0]
    assert n == cached["encoder_attention_mask"].shape[0] and n >= 256 + 512
    assert cached["encoder_hidden_states"].shape[1] == HIDDEN
    assert stage.null_condition is not None and stage.null_condition.shape == (1, 1, HIDDEN)
    # the cached fields are exactly what the stage lists
    assert {f.name for f in stage.cache_fields()} == {k for k in cached if k not in ("song_length", "audio_rule")}
    assert [f.time_aligned for f in stage.cache_fields()] == [True, True, False, False]
    # and the cache trains: a window of it goes through make_example, collate and predict
    nets = {"dit": stage._condition_model}
    batch = stage.collate([stage.make_example(cached, Window(0, 10, 10), np.random.default_rng(0), False)])
    out = stage.predict(nets, batch, torch.randn(1, 10, 64), torch.tensor([0.5]))
    assert out.shape == (1, 10, 64)


def test_context_latents_past_the_silence_latent_wrap_like_the_official_code():
    silence = torch.arange(6, dtype=torch.float32).view(1, 6, 1).expand(1, 6, 64).clone()
    context = build_context_latents(silence, 10, torch.float32)
    assert context[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    assert context.shape == (10, 128) and (context[:, 64:] == 1).all()


def test_silence_latent_orientation():
    stage = AceStepAcousticStage(AceStepSettings(), silence_latent=torch.zeros(1, 64, 30))
    assert stage.silence_latent().shape == (1, 30, 64)


def test_text_prompt_matches_official_function():
    assert build_text_prompt("lofi rain, vinyl", 84, "", "A minor", 7) == EXPECTED_PROMPT
    assert build_text_prompt("x", None, "4", "", 0, custom_tag="trig", tag_position="append").endswith(
        "- bpm: N/A\n- timesignature: 4\n- keyscale: N/A\n- duration: 0 seconds\n<|endoftext|>\n")
    stage = tiny_stage()
    prompt = stage.text_prompt({"caption": "a", "custom_tag": "trig"}, duration=3)
    assert "# Caption\ntrig, a\n" in prompt and "duration: 3 seconds" in prompt


@pytest.mark.skipif(not (REF / "github" / "constants.py").exists(), reason="official reference files not present")
def test_text_prompt_against_official_source_files():
    """Run the official preprocess_text.build_text_prompt (copied in _research) and compare the strings."""
    gh = REF / "github"
    pkg = types.ModuleType("acestep_ref")
    pkg.__path__ = [str(gh)]
    constants = types.ModuleType("acestep.constants")
    exec(compile((gh / "constants.py").read_text(encoding="utf-8"), "constants.py", "exec"), constants.__dict__)
    acestep = types.ModuleType("acestep")
    acestep.constants = constants
    modules = {"acestep": acestep, "acestep.constants": constants, "acestep_ref": pkg}
    sys.modules.update(modules)
    try:
        loaded = {}
        for name in ("models", "preprocess_utils", "preprocess_text"):
            spec = importlib.util.spec_from_file_location(f"acestep_ref.{name}", gh / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[f"acestep_ref.{name}"] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        cases = [
            dict(caption="lofi rain, vinyl", bpm=84, keyscale="A minor", timesignature="", duration=7),
            dict(caption="", bpm=None, keyscale="", timesignature="4", duration=0, custom_tag="trig"),
            dict(caption="synthwave", bpm=120, keyscale="C major", timesignature="4", duration=215, custom_tag="zz"),
        ]
        for position in ("prepend", "append", "replace"):
            for case in cases:
                sample = loaded["models"].AudioSample(**case)
                official = loaded["preprocess_text"].build_text_prompt(sample, position, False)
                ours = build_text_prompt(case["caption"], case["bpm"], case["timesignature"], case["keyscale"],
                                         case["duration"], case.get("custom_tag", ""), position)
                assert ours == official
    finally:
        for name in list(sys.modules):
            if name == "acestep" or name.startswith(("acestep.", "acestep_ref")):
                del sys.modules[name]


# ---- files, loading, codec

def fake_files(tmp_path: Path, variant: str = "base") -> AceStepFiles:
    dit, vae, text = tmp_path / "dit", tmp_path / "vae", tmp_path / "text"
    for folder in (dit, vae, text):
        folder.mkdir()
        (folder / "config.json").write_text("{}", encoding="utf-8")
    (dit / "model.safetensors").write_bytes(b"x" * 10)
    (dit / "silence_latent.pt").write_bytes(b"s")
    (vae / "diffusion_pytorch_model.safetensors").write_bytes(b"v" * 7)
    (text / "model.safetensors").write_bytes(b"t" * 5)
    return AceStepFiles(variant, dit, vae, text, dit / "silence_latent.pt")


def test_resolve_local_folders_and_missing_files(tmp_path):
    files = fake_files(tmp_path)
    family = AceStep15Family()
    got = family.resolve({"variant": "sft", "dit_dir": files.dit_dir, "vae_dir": files.vae_dir,
                          "text_encoder_dir": files.text_encoder_dir})
    assert got == AceStepFiles("sft", files.dit_dir, files.vae_dir, files.text_encoder_dir, files.silence_latent)
    (files.dit_dir / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        family.resolve({"dit_dir": files.dit_dir, "vae_dir": files.vae_dir, "text_encoder_dir": files.text_encoder_dir})
    with pytest.raises(ValueError):
        family.resolve({"variant": "xl"})


def test_fingerprints_change_with_weights_and_variant(tmp_path):
    files = fake_files(tmp_path)
    stage = AceStepAcousticStage(AceStepSettings(), files)
    before = stage.fingerprints()
    assert all(len(v) == 12 for v in before.values())
    assert [f.producer for f in stage.cache_fields()] == [before["vae"], before["silence"], before["condition"],
                                                         before["condition"]]
    (files.vae_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"v" * 8)
    after = stage.fingerprints()
    assert after["vae"] != before["vae"] and after["condition"] == before["condition"]
    assert fingerprint([files.silence_latent], "base") != fingerprint([files.silence_latent], "turbo")


def test_load_trainable_from_a_saved_checkpoint_folder(tmp_path):
    """The from_pretrained path of the official class: save a tiny model and load it back through the stage."""
    model = tiny_model(seed=4)
    files = fake_files(tmp_path)
    model.save_pretrained(files.dit_dir)
    stage = AceStepAcousticStage(AceStepSettings(model_dtype="float32", rank=2, alpha=2.0, device="cpu",
                                                 attn_implementation="sdpa"), files)
    nets = stage.load_trainable(None)
    loaded = nets["dit"]
    assert type(loaded) is AceStepConditionGenerationModel
    assert not loaded.config.use_cache and loaded.config._attn_implementation == "sdpa"
    assert all(not p.requires_grad for n, p in loaded.named_parameters() if "lora_" not in n and p.numel())
    assert torch.equal(loaded.null_condition_emb, model.null_condition_emb)
    batch = stage.collate([stage.make_example(cached_item(8), Window(0, 8, 8), np.random.default_rng(0), False)])
    x_t, t = torch.randn(1, 8, 64), torch.tensor([0.4])
    loaded.eval(), model.eval()  # LoRA B starts at zero, so the loaded model equals the original
    with torch.no_grad():
        ours = stage.predict(nets, batch, x_t, t)
        ref = model.decoder(hidden_states=x_t, timestep=t, timestep_r=t, attention_mask=batch["attention_mask"],
                            encoder_hidden_states=batch["encoder_hidden_states"],
                            encoder_attention_mask=batch["encoder_attention_mask"],
                            context_latents=batch["context_latents"])[0]
    assert torch.allclose(ours, ref, atol=1e-6)


def test_lora_overrides_from_cfg_and_targets():
    stage = tiny_stage()
    stage.load_trainable({"rank": 3, "alpha": 6.0})
    assert {m.rank for m in stage.injected.values()} == {3} and {m.alpha for m in stage.injected.values()} == {6.0}
    leaves = {name.rsplit(".", 1)[-1] for name in stage.injected}
    assert leaves == {"q_proj", "k_proj", "v_proj", "o_proj"}
    # self- and cross-attention of both decoder layers: 2 layers x 2 attentions x 4 projections
    assert len(stage.injected) == 16 and all(n.startswith("layers.") for n in stage.injected)


def test_vendored_files_match_the_reference_copies():
    vendor = Path(ace_stage.__file__).parent / "vendor"
    if not (REF / "hf").exists():
        pytest.skip("official reference files not present")
    for name in ("modeling_acestep_v15_base.py", "modeling_acestep_v15_turbo.py", "configuration_acestep_v15.py",
                 "apg_guidance.py"):
        ours = (vendor / name).read_bytes().split(b"\n", 1)
        assert ours[0].startswith(b"# Copied from ") and b"Apache-2.0" in ours[0], name
        assert ours[1].replace(b"\r\n", b"\n") == (REF / "hf" / name).read_bytes().replace(b"\r\n", b"\n"), name
    assert (vendor / "NOTICE.md").exists()


class _Dist:
    def __init__(self, x):
        self.x = x

    def sample(self):
        return self.x

    def mode(self):
        return self.x


class PoolVAE(nn.Module):
    """A VAE stand-in: mean over audio channels, average-pooled by 1920 into 64 identical latent channels."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.calls = []

    def encode(self, x):
        self.calls.append(x.shape[-1])
        pooled = nn.functional.avg_pool1d(x.mean(1, keepdim=True), 1920, 1920)
        return types.SimpleNamespace(latent_dist=_Dist(pooled.expand(-1, 64, -1).contiguous()))

    def decode(self, z):
        return types.SimpleNamespace(sample=z[:, :2].repeat_interleave(1920, dim=-1) * 2)


def test_codec_tiled_encode_equals_one_shot_and_decode_shape():
    vae = PoolVAE()
    codec = AceStepCodec(vae=vae, dtype="float32", device="cpu")
    g = torch.Generator().manual_seed(0)
    wave = torch.randn(1, 2, 48000 * 70, generator=g)  # 70 s: three overlapping 30 s chunks
    tiled = codec.encode(wave, deterministic=True)
    assert len(vae.calls) == 3 and max(vae.calls) <= 48000 * 30
    one_shot = codec.encode(wave, chunk_seconds=1000, deterministic=True)
    assert tiled.shape == (1, 1750, 64) and torch.allclose(tiled, one_shot, atol=1e-6)
    assert codec.encode(wave[0, :, :48000]).shape == (1, 25, 64)  # 2-D input gets a batch axis; 1 s = 25 frames
    audio = codec.decode(tiled[:, :10])
    assert audio.shape == (1, 2, 10 * 1920) and audio.abs().max() <= 1.0


def test_load_audio_stereo_resamples(tmp_path):
    pytest.importorskip("av")
    soundfile = pytest.importorskip("soundfile")
    sr = 44100
    tone = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32) * 0.5
    soundfile.write(tmp_path / "tone.wav", np.stack([tone, tone * 0.5], axis=1), sr)
    wave = ace_stage.load_audio_stereo(tmp_path / "tone.wav")
    assert wave.shape[0] == 2 and abs(wave.shape[1] - 48000) < 64
    assert wave[0].abs().max() > 0.4 and wave[1].abs().max() < wave[0].abs().max()
    short = ace_stage.load_audio_stereo(tmp_path / "tone.wav", max_seconds=0.25)
    assert short.shape == (2, 12000)


def test_json_config_is_what_the_real_one_looks_like():
    """The tiny config keeps every key of the real config.json (only sizes differ)."""
    path = REF / "hf" / "acestep-v15-base_config.json"
    if not path.exists():
        pytest.skip("official reference files not present")
    real = json.loads(path.read_text(encoding="utf-8"))
    skipped = {"architectures", "auto_map", "dtype", "model_type", "transformers_version", "is_turbo"}
    assert set(real) - skipped == set(TINY_CONFIG)
    for key in ("audio_acoustic_hidden_dim", "in_channels", "patch_size", "pool_window_size", "fsq_input_levels",
                "timestep_mu", "timestep_sigma", "data_proportion", "rope_theta"):
        assert real[key] == TINY_CONFIG[key], key
