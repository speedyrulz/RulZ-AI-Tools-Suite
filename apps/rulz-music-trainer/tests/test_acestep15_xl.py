"""ACE-Step 1.5 XL: the vendored XL model code on a tiny random config (CPU, no weights, no download)."""
import warnings
from pathlib import Path

import pytest
import torch

from rulzmusic.families.acestep15 import family as ace_family
from rulzmusic.families.acestep15 import stage as ace_stage
from rulzmusic.families.acestep15.family import AceStep15Family
from rulzmusic.families.acestep15.stage import AceStepAcousticStage, AceStepFiles, AceStepSettings
from rulzmusic.families.acestep15.vendor.configuration_acestep_v15_xl import AceStepConfig

warnings.filterwarnings("ignore")

HIDDEN, ENC_HIDDEN, TEXT_DIM = 32, 24, 16

# The real XL base config with only sizes shrunk: the encoder width (24) differs from the decoder width (32), as in
# the real model (2048 against 2560; fsq_dim equals the encoder width, 2048). Channel counts (64 / 128 / 192), fsq levels and timestep settings are official.
TINY_XL_CONFIG = {
    "attention_bias": False, "attention_dropout": 0.0, "audio_acoustic_hidden_dim": 64, "data_proportion": 0.5,
    "encoder_hidden_size": ENC_HIDDEN, "encoder_intermediate_size": 48, "encoder_num_attention_heads": 4,
    "encoder_num_key_value_heads": 2, "fsq_dim": ENC_HIDDEN, "fsq_input_levels": [8, 8, 8, 5, 5, 5],
    "fsq_input_num_quantizers": 1, "head_dim": 8, "hidden_act": "silu", "hidden_size": HIDDEN, "in_channels": 192,
    "initializer_range": 0.02, "intermediate_size": 64, "layer_types": ["sliding_attention", "full_attention"],
    "max_position_embeddings": 256, "num_attention_heads": 4, "num_attention_pooler_hidden_layers": 1,
    "num_audio_decoder_hidden_layers": 2, "num_hidden_layers": 2, "num_key_value_heads": 2,
    "num_lyric_encoder_hidden_layers": 1, "num_timbre_encoder_hidden_layers": 1, "patch_size": 2,
    "pool_window_size": 5, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000, "sliding_window": 4,
    "text_hidden_dim": TEXT_DIM, "timbre_fix_frame": 10, "timbre_hidden_dim": 64, "timestep_mu": -0.4,
    "timestep_sigma": 1.0, "use_cache": True, "use_sliding_window": True, "vocab_size": 100,
}


def tiny_xl(variant: str = "xl-base", seed: int = 0):
    torch.manual_seed(seed)
    cls = ace_stage.model_class(variant)
    config = cls.config_class(**TINY_XL_CONFIG, attn_implementation="sdpa")
    return cls(config).eval()


def test_variant_lists_come_from_stage():
    assert AceStep15Family.variants == ace_stage.VARIANTS
    assert ace_stage.VARIANTS == ("base", "sft", "turbo", "xl-base", "xl-sft", "xl-turbo")
    assert ace_stage.TRAIN_VARIANTS == ("base", "sft", "xl-base", "xl-sft")
    for variant in ace_stage.VARIANTS:
        assert variant in ace_family.DIT_FOLDERS
        assert variant == "turbo" or variant in ace_family.DIT_REPOS


def test_xl_model_classes_are_the_xl_code():
    base = ace_stage.model_class("xl-base")
    sft = ace_stage.model_class("xl-sft")
    turbo = ace_stage.model_class("xl-turbo")
    two_b = ace_stage.model_class("base")
    assert sft is base  # XL sft runs on the XL base code
    assert turbo is not base and turbo.__module__.endswith("modeling_acestep_v15_xl_turbo")
    assert base.__module__.endswith("modeling_acestep_v15_xl_base") and two_b.__module__.endswith("_v15_base")
    assert base.config_class is turbo.config_class is not two_b.config_class
    # the config class has no encoder_* fields of its own: config.json's extra keys become attributes
    assert base.config_class is AceStepConfig and AceStepConfig(encoder_hidden_size=24).encoder_hidden_size == 24
    # turbo's generate_audio is the few-step one
    assert "fix_nfe" in turbo.generate_audio.__code__.co_varnames
    assert "infer_steps" in base.generate_audio.__code__.co_varnames


def test_tiny_xl_widths_come_from_the_config():
    model = tiny_xl()
    assert model.config.encoder_hidden_size == ENC_HIDDEN != model.config.hidden_size
    assert tuple(model.null_condition_emb.shape) == (1, 1, ENC_HIDDEN)  # the encoder's width, not the decoder's
    assert model.decoder.condition_embedder.in_features == ENC_HIDDEN
    assert model.decoder.condition_embedder.out_features == HIDDEN
    assert model.config.hidden_size == HIDDEN and len(model.decoder.layers) == 2


def test_tiny_xl_forward_condition_encoder_then_decoder():
    """The two calls the stage makes: the condition encoder (cache) and the decoder (training step)."""
    model = tiny_xl()
    length, text_len, lyric_len = 12, 5, 7
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        enc, enc_mask = model.encoder(
            text_hidden_states=torch.randn(1, text_len, TEXT_DIM, generator=g),
            text_attention_mask=torch.ones(1, text_len),
            lyric_hidden_states=torch.randn(1, lyric_len, TEXT_DIM, generator=g),
            lyric_attention_mask=torch.ones(1, lyric_len),
            refer_audio_acoustic_hidden_states_packed=torch.zeros(1, 1, 64),
            refer_audio_order_mask=torch.zeros(1, dtype=torch.long))
        assert enc.shape[0] == 1 and enc.shape[-1] == ENC_HIDDEN and enc.shape[1] == enc_mask.shape[1]
        assert torch.isfinite(enc).all()
        t = torch.full((1,), 0.5)
        out = model.decoder(
            hidden_states=torch.randn(1, length, 64, generator=g), timestep=t, timestep_r=t,
            attention_mask=torch.ones(1, length), encoder_hidden_states=enc,
            encoder_attention_mask=enc_mask.float(),
            context_latents=torch.cat([torch.randn(1, length, 64, generator=g), torch.ones(1, length, 64)], dim=-1))
        assert out[0].shape == (1, length, 64) and torch.isfinite(out[0]).all()
        # the null condition has the encoder's width and feeds the decoder the same way
        null = model.null_condition_emb.expand_as(enc)
        out_null = model.decoder(
            hidden_states=torch.randn(1, length, 64, generator=g), timestep=t, timestep_r=t,
            attention_mask=torch.ones(1, length), encoder_hidden_states=null,
            encoder_attention_mask=enc_mask.float(),
            context_latents=torch.cat([torch.randn(1, length, 64, generator=g), torch.ones(1, length, 64)], dim=-1))
        assert out_null[0].shape == (1, length, 64)


def test_tiny_xl_training_forward_gives_a_loss():
    model = tiny_xl()
    length, text_len, lyric_len = 12, 5, 7
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        loss = model(
            hidden_states=torch.randn(1, length, 64, generator=g), attention_mask=torch.ones(1, length),
            text_hidden_states=torch.randn(1, text_len, TEXT_DIM, generator=g),
            text_attention_mask=torch.ones(1, text_len),
            lyric_hidden_states=torch.randn(1, lyric_len, TEXT_DIM, generator=g),
            lyric_attention_mask=torch.ones(1, lyric_len),
            refer_audio_acoustic_hidden_states_packed=torch.zeros(1, 1, 64),
            refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
            src_latents=torch.randn(1, length, 64, generator=g), chunk_masks=torch.ones(1, length, 64),
            is_covers=torch.zeros(1), silence_latent=torch.randn(1, 30, 64, generator=g),
            cfg_ratio=0.0)["diffusion_loss"]
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0


def test_tiny_xl_turbo_builds_with_the_same_widths():
    model = tiny_xl("xl-turbo")
    assert tuple(model.null_condition_emb.shape) == (1, 1, ENC_HIDDEN)
    assert model.decoder.condition_embedder.in_features == ENC_HIDDEN


def make_files(root: Path, variant: str, dit_config: str = "{}") -> AceStepFiles:
    dit, vae, text = root / "dit", root / "vae", root / "text"
    for folder in (dit, vae, text):
        folder.mkdir(parents=True, exist_ok=True)
    (dit / "config.json").write_text(dit_config, encoding="utf-8")
    (dit / "model.safetensors").write_bytes(b"w" * 10)
    (vae / "config.json").write_text("{}", encoding="utf-8")
    (vae / "model.safetensors").write_bytes(b"v" * 10)
    (text / "config.json").write_text("{}", encoding="utf-8")
    (text / "model.safetensors").write_bytes(b"t" * 10)
    silence = dit / "silence_latent.pt"
    silence.write_bytes(b"s")
    return AceStepFiles(variant, dit, vae, text, silence)


def test_cache_producers_differ_between_2b_and_xl(tmp_path):
    two_b = AceStepAcousticStage(AceStepSettings(variant="base", device="cpu"), make_files(tmp_path, "base"))
    xl = AceStepAcousticStage(AceStepSettings(variant="xl-base", device="cpu"), make_files(tmp_path, "xl-base"))
    xl_sft = AceStepAcousticStage(AceStepSettings(variant="xl-sft", device="cpu"), make_files(tmp_path, "xl-sft"))
    a, b, c = two_b.fingerprints(), xl.fingerprints(), xl_sft.fingerprints()
    for key in ("vae", "silence", "condition"):
        assert a[key] != b[key] and b[key] != c[key], key  # the same files under another variant never share a cache


def test_family_resolves_xl_folders_without_download(tmp_path):
    files = make_files(tmp_path, "xl-base")
    family = AceStep15Family()
    got = family.resolve({"variant": "xl-sft", "dit_dir": files.dit_dir, "vae_dir": files.vae_dir,
                          "text_encoder_dir": files.text_encoder_dir})
    assert got.variant == "xl-sft" and got.silence_latent == files.dit_dir / "silence_latent.pt"
    with pytest.raises(ValueError):
        family.resolve({"variant": "xl"})


def test_family_downloads_each_xl_repo_with_its_own_files(tmp_path, monkeypatch):
    """XL repos hold sharded weights, config.json and silence_latent.pt; the three have their own repositories."""
    import huggingface_hub

    calls = []
    for name in ("vae", "text"):
        (tmp_path / "main" / ("vae" if name == "vae" else "Qwen3-Embedding-0.6B")).mkdir(parents=True, exist_ok=True)
        (tmp_path / "main" / ("vae" if name == "vae" else "Qwen3-Embedding-0.6B") / "config.json").write_text("{}")

    def fake_download(repo, allow_patterns=None, cache_dir=None, **kw):
        calls.append((repo, tuple(allow_patterns or ())))
        if repo == ace_family.MAIN_REPO:
            return str(tmp_path / "main")
        folder = tmp_path / repo.replace("/", "_")
        folder.mkdir(exist_ok=True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors.index.json").write_text("{}")
        (folder / "silence_latent.pt").write_bytes(b"s")
        return str(folder)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    family = AceStep15Family()
    for variant, repo in (("xl-base", "ACE-Step/acestep-v15-xl-base"), ("xl-sft", "ACE-Step/acestep-v15-xl-sft"),
                          ("xl-turbo", "ACE-Step/acestep-v15-xl-turbo")):
        calls.clear()
        family.resolve({"variant": variant})
        dit_calls = [c for c in calls if c[0] == repo]
        assert len(dit_calls) == 1, (variant, calls)
        patterns = dit_calls[0][1]
        for needed in ("config.json", "model-*.safetensors", "model.safetensors.index.json", "silence_latent.pt"):
            assert needed in patterns
