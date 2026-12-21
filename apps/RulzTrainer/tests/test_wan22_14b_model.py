"""CPU tests for the model side of Wan 2.2 A14B (T2V-A14B and I2V-A14B): the port against diffusers, the real files' key
names and shapes, single-file and folder detection, the two experts' loading, the sampler's expert routing, the
families' Arch, config rules, capabilities and downloads. No real weights, no network, no GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import archs as A
from rulztrainer import capabilities as caps
from rulztrainer import comfy_files as CF
from rulztrainer.config import TrainConfig, family_named_in
from rulztrainer.wan22 import loading as W
from rulztrainer.wan22 import single_file as wsf
from rulztrainer.wan22.model import Wan22Transformer
from rulztrainer.wan22.sampler import sample, sample_sigmas

torch.set_num_threads(1)

FAMILIES = ("wan22_14b", "wan22_14b_i2v")
# the real files' headers, when WAN14_HEADERS names them (the shapes below are written out from them, so the tests need no file)
# (set WAN14_HEADERS to a folder of the files' safetensors headers as JSON to run the checks against the real ones)
HEADERS = Path(os.environ.get("WAN14_HEADERS") or "/no-such-folder-wan14-headers")


def expert_shapes(channels=16, blocks=40, width=5120, ffn=13824, text=4096, freq=256) -> dict:
    """The tensor names and shapes of one A14B expert's ComfyUI file (wan2.2_t2v_high_noise_14B_fp16.safetensors)."""
    out = {"head.head.bias": (64,), "head.head.weight": (64, width), "head.modulation": (1, 2, width),
           "patch_embedding.bias": (width,), "patch_embedding.weight": (width, channels, 1, 2, 2),
           "text_embedding.0.bias": (width,), "text_embedding.0.weight": (width, text),
           "text_embedding.2.bias": (width,), "text_embedding.2.weight": (width, width),
           "time_embedding.0.bias": (width,), "time_embedding.0.weight": (width, freq),
           "time_embedding.2.bias": (width,), "time_embedding.2.weight": (width, width),
           "time_projection.1.bias": (6 * width,), "time_projection.1.weight": (6 * width, width)}
    for i in range(blocks):
        for attn in ("cross_attn", "self_attn"):
            for proj in "koqv":
                out[f"blocks.{i}.{attn}.{proj}.bias"] = (width,)
                out[f"blocks.{i}.{attn}.{proj}.weight"] = (width, width)
            out[f"blocks.{i}.{attn}.norm_k.weight"] = (width,)
            out[f"blocks.{i}.{attn}.norm_q.weight"] = (width,)
        out[f"blocks.{i}.ffn.0.bias"], out[f"blocks.{i}.ffn.0.weight"] = (ffn,), (ffn, width)
        out[f"blocks.{i}.ffn.2.bias"], out[f"blocks.{i}.ffn.2.weight"] = (width,), (width, ffn)
        out[f"blocks.{i}.modulation"] = (1, 6, width)
        out[f"blocks.{i}.norm3.bias"], out[f"blocks.{i}.norm3.weight"] = (width,), (width,)
    return out


def a14b_port(channels=16):
    with torch.device("meta"):
        return Wan22Transformer(patch_size=(1, 2, 2), in_channels=channels, out_channels=16, num_attention_heads=40,
                                attention_head_dim=128, num_layers=40, ffn_dim=13824, freq_dim=256, text_dim=4096)


# ---------------------------------------------------------------- the port against diffusers


@pytest.fixture(scope="module")
def tiny_pair():
    """A tiny A14B-shaped config (16 and 36 input channels, 16 output) of our transformer and diffusers' with the
    same random weights."""
    from diffusers import WanTransformer3DModel

    out = {}
    for channels in (16, 36):
        cfg = dict(patch_size=(1, 2, 2), in_channels=channels, out_channels=16, num_attention_heads=2,
                   attention_head_dim=16, num_layers=3, ffn_dim=64, freq_dim=32, text_dim=32, cross_attn_norm=True,
                   eps=1e-6)
        torch.manual_seed(7 + channels)
        ref = WanTransformer3DModel(**cfg).eval()
        model = Wan22Transformer(**cfg).eval()
        model.load_state_dict(wsf.diffusers_to_comfy(ref.state_dict()), strict=True)
        out[channels] = (ref, model)
    return out


def test_t2v_port_matches_diffusers(tiny_pair):
    ref, model = tiny_pair[16]
    for frames, h, w in ((1, 4, 6), (3, 6, 4)):
        x = torch.randn(2, 16, frames, h, w)
        text = torch.randn(2, 8, 32)
        t = torch.tensor([875.0, 120.0])
        got = model(x[:, :, 0] if frames == 1 else x, t, text)
        if frames == 1:
            got = got.unsqueeze(2)
        with torch.no_grad():
            want = ref(x, t, text).sample
        assert model.latent_channels == 16 and got.shape == (2, 16, frames, h, w)
        assert float((got - want).abs().max().detach()) < 1e-5


def test_i2v_port_with_condition_matches_diffusers(tiny_pair):
    ref, model = tiny_pair[36]
    assert model.config["in_channels"] == 36 and model.latent_channels == 16
    for frames, h, w in ((1, 4, 4), (3, 4, 6)):
        x = torch.randn(1, 16, frames, h, w)
        condition = torch.randn(1, 20, frames, h, w)
        text = torch.randn(1, 8, 32)
        t = torch.tensor([900.0])
        got = model(x[:, :, 0] if frames == 1 else x, t, text,
                    condition=condition[:, :, 0] if frames == 1 else condition)  # (a still: 4-D both)
        if frames == 1:
            got = got.unsqueeze(2)
        with torch.no_grad():
            want = ref(torch.cat([x, condition], 1), t, text).sample
        assert got.shape == (1, 16, frames, h, w)
        assert float((got - want).abs().max().detach()) < 1e-5


def test_condition_needs_matching_latents(tiny_pair):
    _, model = tiny_pair[36]
    x, text, t = torch.randn(1, 16, 3, 4, 4), torch.randn(1, 4, 32), torch.tensor([500.0])
    with pytest.raises(ValueError, match="condition"):
        model(x, t, text, condition=torch.randn(1, 20, 2, 4, 4))
    with pytest.raises(ValueError, match="condition"):
        model(x, t, text, condition=torch.randn(2, 20, 3, 4, 4))


def test_the_5b_forward_is_unchanged_without_a_condition():
    cfg = dict(patch_size=(1, 2, 2), in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=16,
               num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32)
    torch.manual_seed(1)
    model = Wan22Transformer(**cfg).eval()
    x, text, t = torch.randn(1, 4, 2, 4, 4), torch.randn(1, 4, 32), torch.tensor([500.0])
    assert torch.equal(model(x, t, text), model(x, t, text, condition=None))


# ---------------------------------------------------------------- the real files' names and shapes


@pytest.mark.parametrize("channels", (16, 36))
def test_every_name_of_an_expert_file_is_the_ports(channels):
    port = {k: tuple(v.shape) for k, v in a14b_port(channels).state_dict().items()}
    names = expert_shapes(channels)
    assert port == names and len(names) == 1095
    # the same file in diffusers' names (WanTransformer3DModel's) converts back onto them
    assert {wsf._convert(wsf._convert(k, True)) for k in names} == set(names)


@pytest.mark.skipif(not HEADERS.is_dir(), reason="the real file headers are not on this machine")
@pytest.mark.parametrize("name,channels", (("comfy_t2v_high_fp16", 16), ("comfy_i2v_high_fp16", 36)))
def test_the_real_headers_are_the_ports_names_and_shapes(name, channels):
    header = json.loads((HEADERS / f"{name}.json").read_text(encoding="utf-8"))
    header.pop("__metadata__", None)
    assert {k: tuple(v["shape"]) for k, v in header.items()} == expert_shapes(channels)
    assert wsf.wan_family_of_shapes({k: tuple(v["shape"]) for k, v in header.items()}) == \
        ("wan22_14b" if channels == 16 else "wan22_14b_i2v")


@pytest.mark.skipif(not HEADERS.is_dir(), reason="the real file headers are not on this machine")
def test_the_fp8_scaled_header_names_the_same_modules_with_scales():
    header = json.loads((HEADERS / "comfy_t2v_low_fp8.json").read_text(encoding="utf-8"))
    names = {k for k in header if k != "__metadata__"}
    scales = {k for k in names if k.endswith((".scale_weight", ".scale_input"))} | {"scaled_fp8"}
    assert set(expert_shapes(16)) == names - scales
    shapes = {k: tuple(v["shape"]) for k, v in header.items() if k in expert_shapes(16)}
    assert wsf.wan_family_of_shapes(shapes) == "wan22_14b"  # (the fp8 weights keep their shapes)


def lightning_modules(blocks=40):
    mods = []
    for i in range(blocks):
        for attn in ("cross_attn", "self_attn"):
            mods += [f"blocks.{i}.{attn}.{p}" for p in "koqv"]
        mods += [f"blocks.{i}.ffn.0", f"blocks.{i}.ffn.2"]
    return mods


def test_the_lightning_keys_are_modules_of_the_port():
    port = {name for name, _ in a14b_port().named_modules()}
    keys = [f"diffusion_model.{m}.{suffix}" for m in lightning_modules()
            for suffix in ("lora_down.weight", "lora_up.weight", "alpha")]
    assert len(keys) == 1200
    stripped = set()
    for key in keys:
        module = key.removeprefix("diffusion_model.")
        for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha"):
            module = module.removesuffix(suffix)
        stripped.add(module)
    assert len(stripped) == 400 and stripped <= port


@pytest.mark.skipif(not HEADERS.is_dir(), reason="the real file headers are not on this machine")
@pytest.mark.parametrize("name", ("lightning_t2v_high", "lightning_t2v_low", "lightning_i2v_high"))
def test_the_real_lightning_headers_are_modules_of_the_port(name):
    header = json.loads((HEADERS / f"{name}.json").read_text(encoding="utf-8"))
    port = {n for n, _ in a14b_port().named_modules()}
    modules = set()
    for key in header:
        module = key.removeprefix("diffusion_model.")
        for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha"):
            module = module.removesuffix(suffix)
        modules.add(module)
    assert len(header) == 1200 and modules == set(lightning_modules()) and modules <= port


# the Wan 2.1 VAE file's tensor names (Comfy-Org's wan_2.1_vae.safetensors, the original layout)
VAE_NAMES = """conv1.bias conv1.weight conv2.bias conv2.weight decoder.conv1.bias decoder.conv1.weight decoder.head.0.gamma
decoder.head.2.bias decoder.head.2.weight decoder.middle.0.residual.0.gamma decoder.middle.0.residual.2.bias
decoder.middle.0.residual.2.weight decoder.middle.0.residual.3.gamma decoder.middle.0.residual.6.bias
decoder.middle.0.residual.6.weight decoder.middle.1.norm.gamma decoder.middle.1.proj.bias
decoder.middle.1.proj.weight decoder.middle.1.to_qkv.bias decoder.middle.1.to_qkv.weight
decoder.middle.2.residual.0.gamma decoder.middle.2.residual.2.bias decoder.middle.2.residual.2.weight
decoder.middle.2.residual.3.gamma decoder.middle.2.residual.6.bias decoder.middle.2.residual.6.weight
decoder.upsamples.0.residual.0.gamma decoder.upsamples.0.residual.2.bias decoder.upsamples.0.residual.2.weight
decoder.upsamples.0.residual.3.gamma decoder.upsamples.0.residual.6.bias decoder.upsamples.0.residual.6.weight
decoder.upsamples.1.residual.0.gamma decoder.upsamples.1.residual.2.bias decoder.upsamples.1.residual.2.weight
decoder.upsamples.1.residual.3.gamma decoder.upsamples.1.residual.6.bias decoder.upsamples.1.residual.6.weight
decoder.upsamples.10.residual.0.gamma decoder.upsamples.10.residual.2.bias
decoder.upsamples.10.residual.2.weight decoder.upsamples.10.residual.3.gamma
decoder.upsamples.10.residual.6.bias decoder.upsamples.10.residual.6.weight decoder.upsamples.11.resample.1.bias
decoder.upsamples.11.resample.1.weight decoder.upsamples.12.residual.0.gamma
decoder.upsamples.12.residual.2.bias decoder.upsamples.12.residual.2.weight
decoder.upsamples.12.residual.3.gamma decoder.upsamples.12.residual.6.bias
decoder.upsamples.12.residual.6.weight decoder.upsamples.13.residual.0.gamma
decoder.upsamples.13.residual.2.bias decoder.upsamples.13.residual.2.weight
decoder.upsamples.13.residual.3.gamma decoder.upsamples.13.residual.6.bias
decoder.upsamples.13.residual.6.weight decoder.upsamples.14.residual.0.gamma
decoder.upsamples.14.residual.2.bias decoder.upsamples.14.residual.2.weight
decoder.upsamples.14.residual.3.gamma decoder.upsamples.14.residual.6.bias
decoder.upsamples.14.residual.6.weight decoder.upsamples.2.residual.0.gamma decoder.upsamples.2.residual.2.bias
decoder.upsamples.2.residual.2.weight decoder.upsamples.2.residual.3.gamma decoder.upsamples.2.residual.6.bias
decoder.upsamples.2.residual.6.weight decoder.upsamples.3.resample.1.bias decoder.upsamples.3.resample.1.weight
decoder.upsamples.3.time_conv.bias decoder.upsamples.3.time_conv.weight decoder.upsamples.4.residual.0.gamma
decoder.upsamples.4.residual.2.bias decoder.upsamples.4.residual.2.weight decoder.upsamples.4.residual.3.gamma
decoder.upsamples.4.residual.6.bias decoder.upsamples.4.residual.6.weight decoder.upsamples.4.shortcut.bias
decoder.upsamples.4.shortcut.weight decoder.upsamples.5.residual.0.gamma decoder.upsamples.5.residual.2.bias
decoder.upsamples.5.residual.2.weight decoder.upsamples.5.residual.3.gamma decoder.upsamples.5.residual.6.bias
decoder.upsamples.5.residual.6.weight decoder.upsamples.6.residual.0.gamma decoder.upsamples.6.residual.2.bias
decoder.upsamples.6.residual.2.weight decoder.upsamples.6.residual.3.gamma decoder.upsamples.6.residual.6.bias
decoder.upsamples.6.residual.6.weight decoder.upsamples.7.resample.1.bias decoder.upsamples.7.resample.1.weight
decoder.upsamples.7.time_conv.bias decoder.upsamples.7.time_conv.weight decoder.upsamples.8.residual.0.gamma
decoder.upsamples.8.residual.2.bias decoder.upsamples.8.residual.2.weight decoder.upsamples.8.residual.3.gamma
decoder.upsamples.8.residual.6.bias decoder.upsamples.8.residual.6.weight decoder.upsamples.9.residual.0.gamma
decoder.upsamples.9.residual.2.bias decoder.upsamples.9.residual.2.weight decoder.upsamples.9.residual.3.gamma
decoder.upsamples.9.residual.6.bias decoder.upsamples.9.residual.6.weight encoder.conv1.bias
encoder.conv1.weight encoder.downsamples.0.residual.0.gamma encoder.downsamples.0.residual.2.bias
encoder.downsamples.0.residual.2.weight encoder.downsamples.0.residual.3.gamma
encoder.downsamples.0.residual.6.bias encoder.downsamples.0.residual.6.weight
encoder.downsamples.1.residual.0.gamma encoder.downsamples.1.residual.2.bias
encoder.downsamples.1.residual.2.weight encoder.downsamples.1.residual.3.gamma
encoder.downsamples.1.residual.6.bias encoder.downsamples.1.residual.6.weight
encoder.downsamples.10.residual.0.gamma encoder.downsamples.10.residual.2.bias
encoder.downsamples.10.residual.2.weight encoder.downsamples.10.residual.3.gamma
encoder.downsamples.10.residual.6.bias encoder.downsamples.10.residual.6.weight
encoder.downsamples.2.resample.1.bias encoder.downsamples.2.resample.1.weight
encoder.downsamples.3.residual.0.gamma encoder.downsamples.3.residual.2.bias
encoder.downsamples.3.residual.2.weight encoder.downsamples.3.residual.3.gamma
encoder.downsamples.3.residual.6.bias encoder.downsamples.3.residual.6.weight
encoder.downsamples.3.shortcut.bias encoder.downsamples.3.shortcut.weight encoder.downsamples.4.residual.0.gamma
encoder.downsamples.4.residual.2.bias encoder.downsamples.4.residual.2.weight
encoder.downsamples.4.residual.3.gamma encoder.downsamples.4.residual.6.bias
encoder.downsamples.4.residual.6.weight encoder.downsamples.5.resample.1.bias
encoder.downsamples.5.resample.1.weight encoder.downsamples.5.time_conv.bias
encoder.downsamples.5.time_conv.weight encoder.downsamples.6.residual.0.gamma
encoder.downsamples.6.residual.2.bias encoder.downsamples.6.residual.2.weight
encoder.downsamples.6.residual.3.gamma encoder.downsamples.6.residual.6.bias
encoder.downsamples.6.residual.6.weight encoder.downsamples.6.shortcut.bias
encoder.downsamples.6.shortcut.weight encoder.downsamples.7.residual.0.gamma
encoder.downsamples.7.residual.2.bias encoder.downsamples.7.residual.2.weight
encoder.downsamples.7.residual.3.gamma encoder.downsamples.7.residual.6.bias
encoder.downsamples.7.residual.6.weight encoder.downsamples.8.resample.1.bias
encoder.downsamples.8.resample.1.weight encoder.downsamples.8.time_conv.bias
encoder.downsamples.8.time_conv.weight encoder.downsamples.9.residual.0.gamma
encoder.downsamples.9.residual.2.bias encoder.downsamples.9.residual.2.weight
encoder.downsamples.9.residual.3.gamma encoder.downsamples.9.residual.6.bias
encoder.downsamples.9.residual.6.weight encoder.head.0.gamma encoder.head.2.bias encoder.head.2.weight
encoder.middle.0.residual.0.gamma encoder.middle.0.residual.2.bias encoder.middle.0.residual.2.weight
encoder.middle.0.residual.3.gamma encoder.middle.0.residual.6.bias encoder.middle.0.residual.6.weight
encoder.middle.1.norm.gamma encoder.middle.1.proj.bias encoder.middle.1.proj.weight encoder.middle.1.to_qkv.bias
encoder.middle.1.to_qkv.weight encoder.middle.2.residual.0.gamma encoder.middle.2.residual.2.bias
encoder.middle.2.residual.2.weight encoder.middle.2.residual.3.gamma encoder.middle.2.residual.6.bias
encoder.middle.2.residual.6.weight""".split()


def test_the_wan21_vae_file_converts_onto_autoencoderklwan():
    from diffusers import AutoencoderKLWan

    assert len(VAE_NAMES) == 194
    with torch.device("meta"):
        vae = AutoencoderKLWan()
    converted = W.wan21_vae_original_to_diffusers({k: torch.zeros(1) for k in VAE_NAMES})
    assert set(converted) == set(vae.state_dict())
    assert vae.config.z_dim == 16 and len(vae.config.latents_mean) == 16
    mean, std = W.wan21_latents_mean_std()
    assert mean == list(vae.config.latents_mean) and std == list(vae.config.latents_std)
    assert mean[0] == pytest.approx(-0.7571) and std[0] == pytest.approx(2.8184)


def _tiny_vae(z_dim):
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    return AutoencoderKLWan(base_dim=8, z_dim=z_dim, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                            latents_mean=[0.0] * z_dim, latents_std=[1.0] * z_dim)


def test_wan21_vae_file_loading_refuses_a_48_channel_vae(tmp_path):
    ok = tmp_path / "wan_2.1_vae.safetensors"
    vae = _tiny_vae(16)
    config = json.dumps({k: v for k, v in dict(vae.config).items() if not k.startswith("_")})
    save_file(vae.state_dict(), str(ok), metadata={"config": config})
    loaded = W.load_wan21_vae_file(ok, "cpu")
    assert loaded.config.z_dim == 16 and not any(p.requires_grad for p in loaded.parameters())
    x = torch.randn(1, 3, 5, 16, 16)
    assert torch.allclose(loaded.encode(x).latent_dist.mode(), vae.eval().encode(x).latent_dist.mode(), atol=1e-6)
    bad = tmp_path / "wan2.2_vae.safetensors"
    save_file(_tiny_vae(48).state_dict(), str(bad))
    with pytest.raises(ValueError, match="16 latent channels"):
        W.load_wan21_vae_file(bad, "cpu")
    junk = tmp_path / "junk.safetensors"
    save_file({"x": torch.zeros(1)}, str(junk))
    with pytest.raises(ValueError, match="not a Wan VAE"):
        W.load_wan21_vae_file(junk, "cpu")


# ---------------------------------------------------------------- detection


def test_expert_shapes_make_the_a14b_families_and_the_other_wan_files_are_refused():
    assert wsf.wan_family_of_shapes(expert_shapes(16)) == "wan22_14b"
    assert wsf.wan_family_of_shapes(expert_shapes(36)) == "wan22_14b_i2v"
    five_b = expert_shapes(48, blocks=30, width=3072, ffn=14336)
    assert wsf.wan_family_of_shapes(five_b) == "wan22_5b"
    assert wsf.wan_family_problem(expert_shapes(16), "wan22_14b") is None
    assert wsf.wan_family_problem(expert_shapes(36), "wan22_14b_i2v") is None
    # wrong family for the shapes, and the 5B
    assert "I2V-A14B" in wsf.wan_family_problem(expert_shapes(36), "wan22_14b")
    assert "T2V-A14B" in wsf.wan_family_problem(expert_shapes(16), "wan22_14b_i2v")
    assert "TI2V-5B" in wsf.wan_family_problem(five_b, "wan22_14b")
    assert wsf.wan_family_problem(five_b) is None  # (the plain call is the 5B's, as before)
    assert "trains Wan 2.2 TI2V-5B only" in wsf.wan_family_problem(expert_shapes(16))

    def with_extra(channels, **extra):
        return {**expert_shapes(channels), **{k: (1,) for k in extra}}

    refused = {
        "Wan 2.1 I2V (image embedding)": with_extra(36, **{"img_emb.proj.0.weight": 0}),
        "Wan 2.1 I2V (diffusers names)": with_extra(36, **{"blocks.0.attn2.add_k_proj.weight": 0}),
        "VACE": with_extra(16, **{"vace_blocks.0.after_proj.weight": 0, "vace_patch_embedding.weight": 0}),
        "Animate": with_extra(36, **{"motion_encoder.dec.direction.weight": 0, "face_adapter.fuser_blocks.0.x": 0}),
        "S2V": with_extra(16, **{"audio_injector.injector.0.q.weight": 0, "casual_audio_encoder.weights": 0}),
        "Camera": with_extra(32, **{"control_adapter.conv.weight": 0, "blocks.0.cam_encoder.weight": 0}),
        "Fun control": expert_shapes(48, blocks=40),
        "Wan 2.1 1.3B": expert_shapes(16, blocks=30, width=1536, ffn=8960),
        "another width": expert_shapes(16, width=3072),
        "another depth": expert_shapes(16, blocks=30),
    }
    for what, shapes in refused.items():
        assert wsf.wan_family_of_shapes(shapes) is None, what
        for family in FAMILIES:
            assert wsf.wan_family_problem(shapes, family) is not None, (what, family)
    # Wan 2.1 14B text-to-video has the A14B's shapes: refused where the file name says so
    assert wsf.wan_family_problem(expert_shapes(16), "wan22_14b", "wan2.1_t2v_14B_fp16.safetensors") \
        .startswith("wan2.1_t2v_14B_fp16.safetensors is Wan 2.1 14B")
    assert wsf.wan_family_problem(expert_shapes(16), "wan22_14b", "wan2.2_t2v_low_noise_14B_fp16.safetensors") is None
    assert wsf.wan_family_problem(expert_shapes(16), "wan22_14b", "model.safetensors") is None


def _file(path, channels=16, blocks=40, width=5120, extra=()):
    """A file with an expert's names and the real shapes the detection reads (fp16 zeros, tiny block weights)."""
    state = {"patch_embedding.weight": torch.zeros(width, channels, 1, 2, 2, dtype=torch.float16)}
    state.update({f"blocks.{i}.self_attn.q.weight": torch.zeros(1, 1) for i in range(blocks)})
    state.update({k: torch.zeros(1) for k in extra})
    save_file(state, str(path))
    return str(path)


def test_single_files_are_detected_by_shape_and_keep_the_5b_and_refusals(tmp_path):
    t2v = _file(tmp_path / "model.safetensors", 16)  # no hint in the name
    i2v = _file(tmp_path / "other.safetensors", 36)
    assert A.arch_from_transformer_file(t2v) == "wan22_14b" and A.arch_from_transformer_file(i2v) == "wan22_14b_i2v"
    assert A.guess_arch_name(TrainConfig(model_source="files", transformer_file=i2v)) == "wan22_14b_i2v"
    assert A.get_arch(TrainConfig(model_source="files", transformer_file=t2v)).name == "wan22_14b"
    five = _file(tmp_path / "five.safetensors", 48, blocks=30, width=3072)
    assert A.arch_from_transformer_file(five) == "wan22_5b"
    # a Wan variant nobody trains here stays "the Wan family" (a typed path does not throw) and is refused on load
    for what, kw in (("wan21_i2v", dict(channels=36, extra=["img_emb.proj.0.weight"])),
                     ("vace", dict(channels=16, extra=["vace_blocks.0.after_proj.weight"])),
                     ("s2v", dict(channels=16, extra=["audio_injector.injector.0.q.weight"])),
                     ("wan21_small", dict(channels=16, blocks=30, width=1536))):
        path = _file(tmp_path / f"{what}.safetensors", **kw)
        assert A.arch_from_transformer_file(path) == "wan22_5b", what
        with pytest.raises(ValueError, match="trains Wan 2.2 TI2V-5B only|Wan 2.2"):
            W.load_transformer_file(path, "cpu", quant="none", family="wan22_14b")
    # Wan 2.1 14B text-to-video reads as an A14B expert by shape; loading refuses it by name
    old = _file(tmp_path / "wan2.1_t2v_14B_fp16.safetensors", 16)
    with pytest.raises(ValueError, match="Wan 2.1 14B"):
        W.load_transformer_file(old, "cpu", quant="none", family="wan22_14b")
    # an expert file is not the 5B's (the 5B's loader refuses it as before), and a T2V file is not I2V's
    with pytest.raises(ValueError, match="Wan 2.2 A14B"):
        W.load_transformer_file(t2v, "cpu", quant="none")
    with pytest.raises(ValueError, match="T2V-A14B"):
        W.load_transformer_file(t2v, "cpu", quant="none", family="wan22_14b_i2v")


def _write_folder(root, channels=16, with_second=True, **change):
    config = {"_class_name": "WanTransformer3DModel", "in_channels": channels, "num_layers": 40,
              "num_attention_heads": 40, "attention_head_dim": 128, **change}
    for sub in ("transformer", "transformer_2") if with_second else ("transformer",):
        (root / sub).mkdir(parents=True, exist_ok=True)
        (root / sub / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def test_diffusers_folders_with_transformer_2_are_the_a14b_families(tmp_path):
    assert A.detect_arch(TrainConfig(), _write_folder(tmp_path / "t2v", 16)).name == "wan22_14b"
    assert A.detect_arch(TrainConfig(), _write_folder(tmp_path / "i2v", 36)).name == "wan22_14b_i2v"
    # a model_arch that disagrees with the folder is refused
    with pytest.raises(ValueError, match="holds a wan22_14b_i2v"):
        A.detect_arch(TrainConfig(model_arch="wan22_14b"), tmp_path / "i2v")
    # no transformer_2/: Wan 2.1 14B (refused as before); an image stream; another width or depth
    for change, kw in (({}, dict(with_second=False)), ({"image_dim": 1280}, {}), ({"added_kv_proj_dim": 5120}, {}),
                       ({"num_layers": 30}, {}), ({"num_attention_heads": 24}, {})):
        folder = _write_folder(tmp_path / f"bad{len(list(tmp_path.iterdir()))}", 16, **kw, **change)
        with pytest.raises(ValueError, match="trains Wan 2.2 TI2V-5B only"):
            A.detect_arch(TrainConfig(), folder)
    # the 5B folder is still the 5B (even next to a transformer_2/ it never has)
    five = tmp_path / "five"
    (five / "transformer").mkdir(parents=True)
    (five / "transformer" / "config.json").write_text(
        json.dumps({"_class_name": "WanTransformer3DModel", "in_channels": 48, "num_layers": 30}), encoding="utf-8")
    assert A.detect_arch(TrainConfig(), five).name == "wan22_5b"


def test_family_names():
    for name, family in (("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "wan22_14b"),
                         ("Wan-AI/Wan2.2-I2V-A14B-Diffusers", "wan22_14b_i2v"),
                         ("wan2.2_t2v_high_noise_14B_fp16.safetensors", "wan22_14b"),
                         ("D:/m/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", "wan22_14b"),
                         ("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "wan22_14b_i2v"),
                         ("wan2.2_i2v_low_noise_14B_fp16.safetensors", "wan22_14b_i2v"),
                         ("wan2.2_ti2v_5B_fp16.safetensors", "wan22_5b"), ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan22_5b")):
        assert family_named_in(name) == family, name
    # a plain 14B name, Wan 2.1 and the neighbours' names say no A14B family
    for name in ("wan2.2_t2v_14B_fp16.safetensors", "Wan-AI/Wan2.1-T2V-14B", "wan2.1_i2v_high_noise_14B.safetensors",
                 "D:/Wan2.2-TI2V-5B/wan2.2_t2v_14B_fp16.safetensors", "wan2.2_t2v_14B_a5b3.safetensors"):
        assert family_named_in(name) not in FAMILIES, name
    assert TrainConfig(model_path="Wan-AI/Wan2.2-I2V-A14B-Diffusers", model_source="hf").arch_name() == "wan22_14b_i2v"


# ---------------------------------------------------------------- the two experts' loading

TINY = dict(num_attention_heads=1, attention_head_dim=128, num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32)


def _tiny_expert(channels, seed):
    torch.manual_seed(seed)
    return Wan22Transformer(patch_size=(1, 2, 2), in_channels=channels, out_channels=16, **TINY).eval()


def _forward(model, channels, seed=3):
    g = torch.Generator().manual_seed(seed)
    x, text = torch.randn(1, 16, 2, 4, 4, generator=g), torch.randn(1, 6, 32, generator=g)
    cond = {} if channels == 16 else {"condition": torch.randn(1, 20, 2, 4, 4, generator=g)}
    with torch.no_grad():
        return model(x.to(torch.bfloat16 if next(model.parameters()).dtype == torch.bfloat16 else torch.float32),
                     torch.tensor([600.0]), text, **{k: v.to(next(model.parameters()).dtype) for k, v in cond.items()}).float()


@pytest.fixture
def tiny_family_ok(monkeypatch):
    """The tiny experts are not 5120 wide: let the family check pass (the shapes are tested above)."""
    monkeypatch.setattr(W.wsf, "wan_family_problem", lambda state, family=None, name="": None)


@pytest.mark.parametrize("family,channels", (("wan22_14b", 16), ("wan22_14b_i2v", 36)))
def test_get_experts_from_the_comfy_files(tiny_family_ok, tmp_path, family, channels):
    kind = "t2v" if channels == 16 else "i2v"
    refs = {"high": _tiny_expert(channels, 11), "low": _tiny_expert(channels, 12)}
    for expert, ref in refs.items():
        save_file(ref.state_dict(), str(tmp_path / f"wan2.2_{kind}_{expert}_noise_14B_fp16.safetensors"))
    cfg = TrainConfig(model_arch=family, model_source="files", transformer_quant="none",
                      transformer_file=str(tmp_path / f"wan2.2_{kind}_high_noise_14B_fp16.safetensors"),
                      transformer_file_2=str(tmp_path / f"wan2.2_{kind}_low_noise_14B_fp16.safetensors"))
    high, low = A.arch_by_name(family).get_experts(cfg, None)
    for got, key in ((high, "high"), (low, "low")):
        assert got.config["in_channels"] == channels and got.latent_channels == 16 and not got.training
        assert not any(p.requires_grad for p in got.parameters()) and next(got.parameters()).device.type == "cpu"
        want = _forward(refs[key], channels)
        assert float((_forward(got, channels) - want).norm() / want.norm()) < 0.05, key
    assert float((_forward(high, channels) - _forward(low, channels)).norm()) > 0.01  # (not the same expert twice)


def test_get_experts_from_the_diffusers_folder(tiny_family_ok, tmp_path):
    refs = {"transformer": _tiny_expert(16, 21), "transformer_2": _tiny_expert(16, 22)}
    for sub, ref in refs.items():
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "config.json").write_text(json.dumps(
            {"_class_name": "WanTransformer3DModel", "num_attention_heads": 1, "attention_head_dim": 128,
             "num_layers": 2, "in_channels": 16}), encoding="utf-8")
        save_file(wsf.comfy_to_diffusers(ref.state_dict()), str(tmp_path / sub / "diffusion_pytorch_model.safetensors"))
    cfg = TrainConfig(model_arch="wan22_14b", model_source="hf", model_path=str(tmp_path), transformer_quant="none")
    assert A.arch_by_name("wan22_14b").resolve_for_config(cfg) == tmp_path.resolve()
    high, low = A.arch_by_name("wan22_14b").get_experts(cfg, tmp_path)
    for got, key in ((high, "transformer"), (low, "transformer_2")):  # transformer/ is the HIGH-noise expert
        want = _forward(refs[key], 16)
        assert float((_forward(got, 16) - want).norm() / want.norm()) < 0.05, key
    (tmp_path / "transformer_2" / "config.json").unlink()
    (tmp_path / "transformer_2" / "diffusion_pytorch_model.safetensors").unlink()
    (tmp_path / "transformer_2").rmdir()
    with pytest.raises(FileNotFoundError, match="transformer_2"):
        W.get_experts(cfg, tmp_path, "cpu", "wan22_14b")


def test_get_experts_refuses_half_a_pair_and_swapped_experts(tiny_family_ok, tmp_path):
    files = {}
    for expert in ("high", "low"):
        files[expert] = str(tmp_path / f"wan2.2_t2v_{expert}_noise_14B_fp16.safetensors")
        save_file(_tiny_expert(16, 5).state_dict(), files[expert])
    base = dict(model_arch="wan22_14b", model_source="files", transformer_quant="none")
    with pytest.raises(ValueError, match="transformer_file_2"):
        W.get_experts(TrainConfig(transformer_file=files["high"], **base), None, "cpu", "wan22_14b")
    with pytest.raises(ValueError, match="swap them"):
        W.get_experts(TrainConfig(transformer_file=files["low"], transformer_file_2=files["high"], **base),
                      None, "cpu", "wan22_14b")
    with pytest.raises(FileNotFoundError):
        W.get_experts(TrainConfig(transformer_file=files["high"], transformer_file_2=str(tmp_path / "gone.safetensors"),
                                  **base), None, "cpu", "wan22_14b")
    with pytest.raises(ValueError, match="not a Wan 2.2 A14B family"):
        W.get_experts(TrainConfig(transformer_file=files["high"], transformer_file_2=files["low"],
                                  model_arch="wan22_5b", model_source="files"), None, "cpu")
    # T2V and I2V experts do not make a pair
    save_file(_tiny_expert(36, 6).state_dict(), str(tmp_path / "wan2.2_i2v_low_noise_14B_fp16.safetensors"))
    with pytest.raises(ValueError, match="in_channels"):
        W.get_experts(TrainConfig(transformer_file=files["high"],
                                  transformer_file_2=str(tmp_path / "wan2.2_i2v_low_noise_14B_fp16.safetensors"),
                                  **base), None, "cpu", "wan22_14b")


def test_the_download_is_only_the_experts_text_encoder_vae_and_tokenizer(monkeypatch, tmp_path):
    asked = {}

    def fake(repo, local_dir=None, allow_patterns=None, **kw):
        asked.update(repo=repo, patterns=allow_patterns)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    path = W.resolve_model_dir_14b("Wan-AI/Wan2.2-T2V-A14B-Diffusers", str(tmp_path), "wan22_14b")
    assert asked["repo"] == "Wan-AI/Wan2.2-T2V-A14B-Diffusers" and path.name == "Wan-AI__Wan2.2-T2V-A14B-Diffusers"
    assert set(asked["patterns"]) == {"*.json", "transformer/*", "transformer_2/*", "text_encoder/*", "tokenizer/*",
                                      "vae/*", "LICENSE*"}
    assert W.REPO_14B == "Wan-AI/Wan2.2-T2V-A14B-Diffusers" and W.REPO_14B_I2V == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    # everything single files: no folder is resolved
    cfg = TrainConfig(model_arch="wan22_14b", model_source="files", transformer_file="a", transformer_file_2="b",
                      text_encoder_file="c", vae_file="d")
    assert W.resolve_for_config_14b(cfg, "wan22_14b") is None


def test_quant_auto_uses_the_experts_own_thresholds(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    import rulztrainer.flux3.loading as fl

    for gb, want in ((80, "none"), (40, "none"), (32, "int8_convrot"), (24, "int8_convrot"), (16, "nvfp4")):
        monkeypatch.setattr(fl, "_gpu_gb", lambda d, gb=gb: gb)
        assert W.resolve_quant("auto", ["cuda:0"], W.AUTO_BF16_FROM_GB_14B, W.AUTO_INT8_FROM_GB_14B) == want, gb
    monkeypatch.setattr(fl, "_gpu_gb", lambda d: 24)
    assert W.resolve_quant("auto", ["cuda:0"]) == "none"  # (the 5B's thresholds, unchanged: 20 GB is enough for it)


# ---------------------------------------------------------------- the sampler


class FakePair:
    """A WanExpertPair stand-in: routes by timestep / 1000, answers the text it is given (positive 1, negative 0, so the
    CFG-guided prediction is the CFG itself) and keeps what it was called with."""

    latent_channels = 16

    def __init__(self, boundary):
        self.boundary, self.calls = boundary, []

    def expert_for(self, sigma):
        return "high" if sigma >= self.boundary else "low"

    def __call__(self, x, t, embeds, mask=None, **kw):
        self.calls.append((self.expert_for(float(t) / 1000), float(embeds.mean()), tuple(x.shape), sorted(kw)))
        return torch.full_like(x, float(embeds.mean()))


def _embeds():
    return torch.ones(1, 3, 8), torch.zeros(1, 3, 8)


def test_cfg_switches_from_the_high_to_the_low_expert_at_the_boundary():
    pos, neg = _embeds()
    sigmas = torch.tensor([1.0, 0.95, 0.9, 0.8, 0.5, 0.0])
    pair = FakePair(0.875)
    out = sample(pair, pos, None, neg, None, width=64, height=32, frames=1, cfg=1.0, cfg_high=4.0, cfg_low=2.0,
                 sigmas=sigmas, device="cpu", seed=3)
    experts = [e for e, v, *_ in pair.calls if v == 1.0]
    assert experts == ["high", "high", "high", "low", "low"]
    # two calls (positive and negative) per step at CFG != 1, the prediction is the step's CFG: x moves by dsigma * cfg
    assert len(pair.calls) == 10
    x0 = torch.randn((1, 16, 4, 8), generator=torch.Generator().manual_seed(3))  # (spatial 8: 32 x 64 px -> 4 x 8)
    steps = (sigmas[1:] - sigmas[:-1])
    cfgs = torch.tensor([4.0, 4.0, 4.0, 2.0, 2.0])
    assert torch.allclose(out, x0 + (steps * cfgs).sum(), atol=1e-5)
    # CFG 1 on the low expert: one call per step there (no unconditional pass)
    pair = FakePair(0.875)
    sample(pair, pos, None, neg, None, width=64, height=32, cfg_high=3.0, cfg_low=1.0, sigmas=sigmas, device="cpu")
    assert [e for e, *_ in pair.calls] == ["high"] * 6 + ["low"] * 2


def test_cfg_defaults_follow_cfg_and_the_models_own_boundary():
    pos, neg = _embeds()
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    pair = FakePair(0.9)
    sample(pair, pos, None, neg, None, width=32, height=32, cfg=2.5, sigmas=sigmas, device="cpu", boundary=None)
    assert [e for e, v, *_ in pair.calls if v == 1.0] == ["high", "low"]  # the pair's own boundary, 0.9

    class Plain:  # a plain transformer: no expert_for, the boundary given decides the CFG only
        latent_channels, calls = 16, []

        def __call__(self, x, t, embeds, mask=None, **kw):
            self.calls.append(float(embeds.mean()))
            return torch.zeros_like(x)

    sample(Plain(), pos, None, neg, None, width=32, height=32, cfg=1.0, cfg_high=3.0, cfg_low=1.0, boundary=0.9,
           sigmas=sigmas, device="cpu")
    assert Plain.calls == [1.0, 0.0, 1.0]  # the high step with CFG 3 (two calls) and the low one at CFG 1 (one)


@pytest.mark.parametrize("family,boundary", (("wan22_14b", 0.875), ("wan22_14b_i2v", 0.9)))
def test_lightning_sigmas_route_high_high_low_low(family, boundary):
    arch = A.arch_by_name(family)
    sigmas = arch.lightning_sigmas()
    assert [round(float(s), 4) for s in sigmas] == [1.0, 0.9375, 0.8333, 0.625, 0.0]
    assert torch.allclose(sigmas, sample_sigmas(4, 5.0)) and arch.boundary == boundary
    pair = FakePair(boundary)
    pos, neg = _embeds()
    arch.sample(pair, pos, None, neg, None, width=64, height=64, cfg=1.0, sigmas=sigmas, device="cpu")
    assert [e for e, *_ in pair.calls] == ["high", "high", "low", "low"]  # CFG 1: one call per step


def test_arch_sample_uses_wans_full_defaults_and_the_lightning_cfg_override():
    t2v, i2v = A.arch_by_name("wan22_14b"), A.arch_by_name("wan22_14b_i2v")
    pos, neg = _embeds()
    for arch, shift, cfgs in ((t2v, 12.0, (4.0, 3.0)), (i2v, 5.0, (3.5, 3.5))):
        assert (arch.sample_shift_full, arch.sample_cfg_full) == (shift, cfgs)
        assert [float(s) for s in arch.sample_sigmas(None, 6, 64, 64, 1.0)] == \
            pytest.approx([float(s) for s in sample_sigmas(6, shift)])
        pair = FakePair(arch.boundary)
        # the trainer's sample_shift (5.0, MOSS-Image's) and cfg (the family's default) are not this family's choice
        arch.sample(pair, pos, None, neg, None, width=32, height=32, steps=6, cfg=arch.default_sample_cfg, shift=5.0,
                    skip_layer=22, device="cpu")
        assert sum(1 for e, v, *_ in pair.calls if v == 1.0) == 6
        # (the pair's calls cannot show the CFG itself: the output does)
        out = arch.sample(FakePair(arch.boundary), pos, None, neg, None, width=32, height=32, steps=6,
                          cfg=arch.default_sample_cfg, device="cpu", seed=1)
        s = sample_sigmas(6, shift)
        step_cfg = torch.tensor([cfgs[0] if float(s[i]) >= arch.boundary else cfgs[1] for i in range(6)])
        x0 = torch.randn((1, 16, 4, 4), generator=torch.Generator().manual_seed(1))  # (32 px / 8 = 4 cells)
        assert torch.allclose(out, x0 + ((s[1:] - s[:-1]) * step_cfg).sum(), atol=1e-4), arch.name
        one = arch.sample(FakePair(arch.boundary), pos, None, neg, None, width=32, height=32, steps=6, cfg=1.0,
                          device="cpu", seed=1)
        assert torch.allclose(one, x0 + ((s[1:] - s[:-1]) * 1.0).sum(), atol=1e-4)


def test_the_5b_sampler_behaviour_is_untouched_by_the_new_arguments():
    class Record:
        latent_channels = 48

        def __init__(self):
            self.t, self.shapes = [], []

        def __call__(self, x, t, *args):
            self.t.append(float(t))
            self.shapes.append(tuple(x.shape))
            return torch.zeros_like(x)

    pos = torch.zeros(1, 2, 32)
    model = Record()
    sample(model, pos, None, None, None, width=64, height=64, frames=5, steps=3, device="cpu", shift=9.0)
    assert model.shapes[0] == (1, 48, 2, 4, 4)  # 16x VAE, 2 x 2 tokens: 32 px a token
    assert model.t == pytest.approx([float(s) * 1000 for s in sample_sigmas(3, 5.0)[:-1]])


def test_a_condition_sets_the_latent_grid_and_goes_to_every_call():
    pos, neg = _embeds()
    pair = FakePair(0.9)
    cond = torch.zeros(1, 20, 3, 6, 4)
    out = sample(pair, pos, None, neg, None, width=999, height=999, frames=99, cfg=2.0, condition=cond,
                 sigmas=torch.tensor([1.0, 0.5, 0.0]), device="cpu")
    assert out.shape == (1, 16, 3, 6, 4)
    assert all(shape == (1, 16, 3, 6, 4) and kw == ["condition"] for _, _, shape, kw in pair.calls)
    still = sample(FakePair(0.9), pos, None, neg, None, width=64, height=32, cfg=1.0, condition=torch.zeros(1, 20, 4, 8),
                   sigmas=torch.tensor([1.0, 0.0]), device="cpu")
    assert still.shape == (1, 16, 4, 8)


# ---------------------------------------------------------------- the families' Arch


@pytest.mark.parametrize("family,label,boundary,i2v,channels", (
    ("wan22_14b", "Wan 2.2 T2V-A14B", 0.875, False, 0), ("wan22_14b_i2v", "Wan 2.2 I2V-A14B", 0.9, True, 20)))
def test_arch_attributes(family, label, boundary, i2v, channels):
    arch, five = A.arch_by_name(family), A.arch_by_name("wan22_5b")
    assert (arch.name, arch.label, arch.modelspec) == (family, label, family)
    assert (arch.expert_pair, arch.boundary, arch.i2v, arch.fps, arch.n_blocks) == (True, boundary, i2v, 16, 40)
    assert arch.condition_channels == channels and arch.supports_video and not five.expert_pair
    assert arch.latent_tag == "_wan21vae" != five.latent_tag == "_wan22vae"
    assert arch.size_multiple == 16 and arch.video_fps == 16
    assert [arch.snap_frames(f) for f in (1, 2, 5, 8, 33, 34)] == [1, 1, 5, 5, 33, 33]
    assert [arch.latent_frames(f) for f in (1, 5, 33)] == [1, 2, 9]
    assert not arch.supports_compile and not arch.supports_kept_blocks and arch.compile_blocks(a14b_port()) == []
    assert set(arch.lightning) == {"high", "low"}
    for expert, (repo, file) in arch.lightning.items():
        assert repo == "lightx2v/Wan2.2-Lightning" and file.endswith(f"{expert}_noise_model.safetensors")
        assert ("T2V" if not i2v else "I2V") in file
    assert (arch.default_sample_steps, arch.default_sample_cfg) == (40, arch.sample_cfg_full[0])
    assert arch.lora_metadata() == {"modelspec.architecture": family}
    assert A.arch_by_name(family) is arch and family in A.ARCH_NAMES


def test_lora_module_names_of_an_expert_and_of_a_pair():
    arch = A.arch_by_name("wan22_14b")
    cfg = dict(patch_size=(1, 2, 2), in_channels=16, out_channels=16, num_attention_heads=1, attention_head_dim=128,
               num_layers=3, ffn_dim=64, freq_dim=32, text_dim=32)

    class Pair(torch.nn.Module):  # (WanExpertPair's children are named high and low)
        def __init__(self):
            super().__init__()
            self.high, self.low = Wan22Transformer(**cfg), Wan22Transformer(**cfg)

    pair, one = Pair(), Wan22Transformer(**cfg)
    targets = A.arch_by_name("wan22_5b").default_targets
    single = arch.lora_module_names(one, targets, None)
    assert len(single) == 3 * 10 and all(n.startswith("blocks.") for n in single)
    both = arch.lora_module_names(pair, targets, None)
    assert len(both) == 2 * len(single)
    assert set(both) == {f"{e}.{n}" for e in ("high", "low") for n in single}
    assert "high.blocks.2.self_attn.q" in both and "low.blocks.0.ffn.2" in both
    # the groups and the block window apply under the prefix
    assert arch.lora_module_names(pair, ["q"], [1]) == ["high.blocks.1.self_attn.q", "high.blocks.1.cross_attn.q",
                                                         "low.blocks.1.self_attn.q", "low.blocks.1.cross_attn.q"]
    text = arch.lora_module_names(pair, ["q"], [], include_text_embedder=True)
    assert text == [f"{e}.text_embedding.{i}" for e in ("high", "low") for i in (0, 2)]
    # layer types read the port's name under the prefix
    assert arch.param_group_of("high.blocks.3.ffn.0") == "mlp" and arch.param_group_of("low.blocks.3.self_attn.q") == "attn"
    assert arch.param_group_of("high.text_embedding.0") == "text" and arch.param_group_of("blocks.1.cross_attn.o") == "attn"
    assert A.arch_by_name("wan22_14b_i2v").lora_module_names(pair, targets, None) == both


def test_t2v_takes_no_condition_and_the_i2v_arch_builds_it(tmp_path):
    t2v, i2v = A.arch_by_name("wan22_14b"), A.arch_by_name("wan22_14b_i2v")
    with pytest.raises(NotImplementedError, match="text-to-video"):
        t2v.condition_latent(None, torch.zeros(1, 3, 16, 16), 1, 16, 16)
    assert t2v.model_kwargs(None) == {} and i2v.model_kwargs(None, condition=1) == {"condition": 1}
    with pytest.raises(ValueError, match="two experts"):
        t2v.load_any_transformer("x", "cpu")


# ---------------------------------------------------------------- config, capabilities, downloads


def test_config_fields_and_rules():
    cfg = TrainConfig(model_arch="wan22_14b")
    assert (cfg.transformer_file_2, cfg.wan_experts, cfg.expert_switch_every, cfg.sample_start_images) == \
        ("", "both", 10, [])
    cfg.validate()
    TrainConfig(model_arch="wan22_14b_i2v", wan_experts="low", expert_switch_every=1,
                sample_start_images=["a.png"]).validate()
    with pytest.raises(ValueError, match="wan_experts"):
        TrainConfig(model_arch="wan22_14b", wan_experts="both,high").validate()
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError, match="expert_switch_every"):
            TrainConfig(model_arch="wan22_14b", expert_switch_every=bad).validate()
    with pytest.raises(ValueError, match="sample_start_images"):
        TrainConfig(model_arch="wan22_14b_i2v", sample_start_images="a.png").validate()
    # one file without its pair: refused for both experts, fine for one (the other downloads) or with no file at all
    one = dict(model_arch="wan22_14b", model_source="files", transformer_file="wan2.2_t2v_high_noise_14B_fp16.safetensors")
    with pytest.raises(ValueError, match="transformer_file_2"):
        TrainConfig(**one).validate()
    with pytest.raises(ValueError, match="transformer_file_2") as err:  # (both experts load whichever trains)
        TrainConfig(**one, wan_experts="high").validate()
    assert "wan_experts" not in str(err.value)
    TrainConfig(**one, transformer_file_2="wan2.2_t2v_low_noise_14B_fp16.safetensors").validate()
    TrainConfig(model_arch="wan22_14b", model_source="files").validate()
    TrainConfig(**{**one, "model_source": "hf"}).validate()
    # the 5B and the other families never read them
    TrainConfig(model_arch="wan22_5b", model_source="files", transformer_file="x.safetensors",
                wan_experts="nonsense").validate()


def test_presets_and_run_defaults():
    from rulztrainer.config import (ARCH_FULL_SAMPLE, ARCH_NAMES, ARCH_SAMPLE_DEFAULTS, ARCH_TURBO, MODEL_PRESETS,
                                    VIDEO_ARCHS, WAN22_14B_MEMORY_GB, WAN22_14B_PARAMS, family_run_defaults,
                                    video_data_preset)

    assert MODEL_PRESETS["Wan 2.2 T2V-A14B"] == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    assert MODEL_PRESETS["Wan 2.2 I2V-A14B"] == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    assert set(FAMILIES) <= set(ARCH_NAMES) and set(FAMILIES) <= set(VIDEO_ARCHS)
    assert ARCH_FULL_SAMPLE["wan22_14b"] == (40, 4.0) and ARCH_FULL_SAMPLE["wan22_14b_i2v"] == (40, 3.5)
    for family in FAMILIES:
        assert ARCH_SAMPLE_DEFAULTS[family] == (4, 1.0) and ARCH_TURBO[family]["shift"] == 5.0
        d = family_run_defaults(family)
        assert set(d) <= set(TrainConfig.__dataclass_fields__)
        arch = A.arch_by_name(family)
        assert d["resolution"] % arch.size_multiple == 0 and d["sample_width"] % 16 == 0 and d["sample_height"] % 16 == 0
        assert arch.snap_frames(d["sample_frames"]) == d["sample_frames"]
        assert video_data_preset("video", family)["train_frames"] == 33
        TrainConfig(model_arch=family, **d, train_frames=33).validate()
    gb = WAN22_14B_MEMORY_GB["transformer"]
    assert gb == {"bf16": 28.6, "int8": 14.3, "nvfp4": 8.0}
    assert abs(gb["bf16"] - WAN22_14B_PARAMS * 2 / 1e9) < 0.1 and abs(gb["int8"] - WAN22_14B_PARAMS / 1e9) < 0.1
    with torch.device("meta"):
        params = sum(p.numel() for p in a14b_port().parameters())
    assert abs(params - WAN22_14B_PARAMS) / WAN22_14B_PARAMS < 0.01


def test_capabilities_switch_off_what_the_pair_cannot_do():
    off = dict(block_swap=4, block_swap_compile=True, compile_model=True, checkpoint_keep_blocks=3, finetune=True,
               multi_gpu="data_parallel", race=True, probe_async=True, sample_async=True, maps_async=True,
               sweep_async=True, attn_localize=True, id_align=True, body_align=True, training_maps=True,
               optimizer="hull", id_loss_weight=0.2, region_weights=True, region_watch=True, region_steer=True,
               region_sweep_every=5, holdout_images=2, reward_steps=3, train_text_embedder=True,
               sample_model_path="x", region_class_weights="face:2")
    for family in FAMILIES:
        rules = caps.rules_for(family)
        assert not set(caps.FRAME_KEYS) & set(rules) and family in caps.VIDEO_FAMILIES
        refused = caps.violations(family, off)
        assert set(refused) == set(off), set(off) ^ set(refused)
        assert caps.violations(family, TrainConfig(model_arch=family)) == {}  # a fresh config trips none
        assert caps.violations(family, {"multi_gpu": "model_split"}) and caps.violations(family, {"optimizer": "keel5_fb"})
        assert caps.violations(family, {"compile_model": "auto", "block_swap": 0, "checkpoint_keep_blocks": -1,
                                        "optimizer": "keel5", "keel_face_gain": 0.0}) == {}
        # settings the run skips for the pair are not refused (their defaults are on)
        assert caps.violations(family, {"lora_ema": 0.98, "remote_render": "auto", "max_token_length": 77}) == {}
        for key in ("lora_ema", "remote_render"):
            assert rules[key].ignored and "Wan 2.2" in caps.reason(family, key)
        assert (not A.arch_by_name(family).supports_compile) == ("compile_model" in rules)
        assert (not A.arch_by_name(family).supports_kept_blocks) == ("checkpoint_keep_blocks" in rules)
    assert caps.display_name("wan22_14b") == "Wan 2.2 T2V-A14B" and caps.display_name("wan22_14b_i2v") == "Wan 2.2 I2V-A14B"
    with pytest.raises(ValueError, match="not available for Wan 2.2 T2V-A14B"):
        TrainConfig(model_arch="wan22_14b", finetune=True).validate()
    # the 5B keeps everything it had
    assert caps.violations("wan22_5b", dict(block_swap=12, multi_gpu="model_split", compile_model=True, finetune=True,
                                             lora_ema=0.98)) == {}


def test_download_plan_for_the_a14b_files(monkeypatch, tmp_path):
    repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    light = "lightx2v/Wan2.2-Lightning"
    for family, kind, folder in (("wan22_14b", "t2v", "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1"),
                                 ("wan22_14b_i2v", "i2v", "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1")):
        files = TrainConfig(model_arch=family, model_source="files")
        assert CF.planned_downloads(files) == [
            ("transformer_file", repo, f"split_files/diffusion_models/wan2.2_{kind}_high_noise_14B_fp8_scaled.safetensors"),
            ("transformer_file_2", repo, f"split_files/diffusion_models/wan2.2_{kind}_low_noise_14B_fp8_scaled.safetensors"),
            ("text_encoder_file", repo, "split_files/text_encoders/umt5_xxl_int8_convrot.safetensors"),
            ("vae_file", repo, "split_files/vae/wan_2.1_vae.safetensors"),
            ("turbo_lora", light, f"{folder}/high_noise_model.safetensors"),
            ("turbo_lora_2", light, f"{folder}/low_noise_model.safetensors")]
        fp16 = CF.planned_downloads(TrainConfig(model_arch=family, model_source="files", model_file_quant="bf16",
                                                text_encoder_file_quant="bf16", turbo_lora=""))
        assert fp16[0][2].endswith(f"wan2.2_{kind}_high_noise_14B_fp16.safetensors") and \
            fp16[1][2].endswith(f"wan2.2_{kind}_low_noise_14B_fp16.safetensors")
        assert fp16[2][2].endswith("umt5_xxl_fp16.safetensors")
        assert [f for f, *_ in fp16] == ["transformer_file", "transformer_file_2", "text_encoder_file", "vae_file"]
        # a set file is not fetched; the HF source downloads the folder at load (only the Lightning pair here)
        mine = TrainConfig(model_arch=family, model_source="files", transformer_file="a", transformer_file_2="b",
                           text_encoder_file="c", vae_file="d", turbo_lora="x.safetensors", turbo_lora_2="y.safetensors")
        assert CF.planned_downloads(mine) == []
        hf = TrainConfig(model_arch=family, model_source="hf", model_path=f"Wan-AI/Wan2.2-{kind.upper()}-A14B-Diffusers")
        assert [f for f, *_ in CF.planned_downloads(hf)] == ["turbo_lora", "turbo_lora_2"]
    with pytest.raises(ValueError, match="has bf16, fp8_scaled"):
        CF.planned_downloads(TrainConfig(model_arch="wan22_14b", model_source="files", model_file_quant="nvfp4"))
    fetched = []

    def fake(repo_id, file, name, progress=None):
        fetched.append(file)
        return tmp_path / name

    monkeypatch.setattr("rulztrainer.downloads.ensure_hf_file", fake)
    done = CF.resolve_downloads(TrainConfig(model_arch="wan22_14b", model_source="files"))
    assert done.transformer_file.endswith("wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors")
    assert done.transformer_file_2.endswith("wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors")
    assert done.vae_file.endswith("wan_2.1_vae.safetensors") and done.turbo_lora_2.endswith("low_noise_model.safetensors")
    # no Lightning: turbo_lora "" leaves the low file at "auto" -> resolved to none; the 5B's plan is as before
    none = CF.resolve_downloads(TrainConfig(model_arch="wan22_14b", model_source="hf", turbo_lora="", turbo_lora_2="auto"))
    assert none.turbo_lora == "" and none.turbo_lora_2 == ""
    five = CF.planned_downloads(TrainConfig(model_arch="wan22_5b", model_source="files"))
    assert [f for f, *_ in five] == ["transformer_file", "text_encoder_file", "vae_file"]


# ---------------------------------------------------------------- the Arch's VAE methods, fp8_scaled, GPU choice, Fun


def test_the_arch_vae_methods_run_a_16_channel_8x_vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(4)
    vae = AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval().requires_grad_(False)
    for family in FAMILIES:
        arch = A.arch_by_name(family)
        images = torch.rand(2, 3, 32, 48) * 2 - 1
        z = arch.encode_images(vae, images)
        assert z.shape == (2, 16, 4, 6)  # 8x: a 32 x 48 picture is 4 x 6 cells (a 16 px token is 2 cells)
        mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, 16, 1, 1)
        raw = vae.encode(images.unsqueeze(2)).latent_dist.mode()[:, :, 0]
        assert torch.allclose(z, (raw - mean) / std, atol=1e-5)
        assert arch.decode_latents(vae, z).shape == (2, 3, 32, 48)
        clip = torch.rand(1, 3, 5, 32, 32) * 2 - 1
        zc = arch.encode_video(vae, clip)
        assert zc.shape == (1, 16, 2, 4, 4)  # 5 frames: 2 latent frames (4k + 1)
        assert arch.decode_video(vae, zc).shape == (5, 3, 32, 32)
        assert arch.latent_frames(5) == zc.shape[2]


def test_the_vae_comes_from_the_file_or_the_folders_vae(tmp_path):
    vae = _tiny_vae(16)
    config = {k: v for k, v in dict(vae.config).items() if not k.startswith("_")}
    folder = tmp_path / "folder"
    (folder / "vae").mkdir(parents=True)
    (folder / "vae" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(vae.state_dict(), str(folder / "vae" / "diffusion_pytorch_model.safetensors"))
    arch = A.arch_by_name("wan22_14b_i2v")
    got = arch.get_vae(TrainConfig(model_arch="wan22_14b_i2v", model_source="hf", device="cpu"), folder)
    assert got.config.z_dim == 16 and next(got.parameters()).dtype == torch.float32
    x = torch.randn(1, 3, 5, 16, 16)
    assert torch.allclose(got.encode(x).latent_dist.mode(), vae.encode(x).latent_dist.mode(), atol=1e-6)
    one = tmp_path / "wan_2.1_vae.safetensors"
    save_file(vae.state_dict(), str(one), metadata={"config": json.dumps(config)})
    from_file = arch.get_vae(TrainConfig(model_arch="wan22_14b_i2v", model_source="files", vae_file=str(one),
                                         device="cpu"), None)
    assert from_file.config.z_dim == 16
    wrong = _tiny_vae(48)
    (folder / "vae" / "config.json").write_text(json.dumps(
        {k: v for k, v in dict(wrong.config).items() if not k.startswith("_")}), encoding="utf-8")
    with pytest.raises(ValueError, match="48 latent channels"):
        arch.get_vae(TrainConfig(model_arch="wan22_14b_i2v", model_source="hf", device="cpu"), folder)
    with pytest.raises(FileNotFoundError, match="VAE"):
        arch.get_vae(TrainConfig(model_arch="wan22_14b", model_source="hf", device="cpu"), None)


def test_a_scaled_fp8_expert_file_loads_and_matches_the_original(tiny_family_ok, tmp_path):
    """Comfy-Org's fp8_scaled layout: float8_e4m3fn weights with a .scale_weight / .scale_input beside each Linear and a
    scaled_fp8 marker; everything else (norms, biases, modulation, patch embedding) in fp16."""
    ref = _tiny_expert(16, 31)
    state, linear = {}, {n for n, m in ref.named_modules() if isinstance(m, torch.nn.Linear)}
    for key, value in ref.state_dict().items():
        module = key.rsplit(".", 1)[0]
        if key.endswith(".weight") and module in linear:
            scale = value.abs().max() / 448.0
            state[key] = (value / scale).to(torch.float8_e4m3fn)
            state[f"{module}.scale_weight"] = scale.reshape(())
            state[f"{module}.scale_input"] = torch.ones(())
        else:
            state[key] = value.to(torch.float16)
    state["scaled_fp8"] = torch.zeros(0, dtype=torch.float8_e4m3fn)
    path = tmp_path / "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"
    save_file(state, str(path))
    got = W.load_transformer_file(path, "cpu", quant="none", family="wan22_14b")
    assert not any(k.endswith((".scale_weight", ".scale_input")) for k in got.state_dict()) and \
        not hasattr(got, "scaled_fp8")
    want = _forward(ref, 16)
    assert float((_forward(got, 16) - want).norm() / want.norm()) < 0.15  # (fp8 weights: a few percent)
    # the file's header is read for its family whatever scales it carries
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    assert "scaled_fp8" in shapes and any(k.endswith(".scale_weight") for k in shapes)


def test_the_full_fp8_header_with_its_scale_keys_is_the_a14b_t2v_expert():
    if not HEADERS.is_dir():
        pytest.skip("the real file headers are not on this machine")
    header = json.loads((HEADERS / "comfy_t2v_low_fp8.json").read_text(encoding="utf-8"))
    shapes = {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}
    assert any(k.endswith(".scale_weight") for k in shapes)
    assert wsf.wan_family_of_shapes(shapes) == "wan22_14b"
    assert wsf.wan_family_problem(shapes, "wan22_14b", "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors") is None


def test_quant_auto_reads_the_training_gpu_not_the_smallest_one(tmp_path, monkeypatch):
    import types

    import rulztrainer.flux3.loading as fl

    files = {}
    for expert in ("high", "low"):
        files[expert] = str(tmp_path / f"wan2.2_t2v_{expert}_noise_14B_fp16.safetensors")
        save_file({"x": torch.zeros(1)}, files[expert])
    seen = []

    def fake(path, device, quant="auto", dtype=torch.bfloat16, quant_devices=None, family=None, auto_gb=None):
        seen.append((device, quant, quant_devices))
        return types.SimpleNamespace(config={k: 1 for k in ("in_channels", "out_channels", "num_layers",
                                                              "num_attention_heads", "ffn_dim")})

    monkeypatch.setattr(W, "load_transformer_file", fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fl, "_gpu_gb", lambda d: {"cuda:0": 32, "cuda:1": 16}[str(d)])
    for device, want in (("cuda:0", "int8_convrot"), ("cuda:1", "nvfp4")):  # (a 32 GB card and a 16 GB one)
        seen.clear()
        cfg = TrainConfig(model_arch="wan22_14b", model_source="files", transformer_file=files["high"],
                          transformer_file_2=files["low"], device=device, transformer_quant="auto")
        W.get_experts(cfg, None, family="wan22_14b")
        # built on the CPU; "auto" and the training GPU go to build_transformer, which picks for a float file and keeps
        # a quantized file's own format (test_auto_quant_keeps_a_quantized_files_format)
        assert seen == [("cpu", "auto", [device])] * 2, device
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        assert W.resolve_quant("auto", [device], W.AUTO_BF16_FROM_GB_14B, W.AUTO_INT8_FROM_GB_14B) == want
    seen.clear()  # a named format is passed on untouched
    W.get_experts(TrainConfig(model_arch="wan22_14b", model_source="files", transformer_file=files["high"],
                              transformer_file_2=files["low"], device="cuda:1", transformer_quant="int8"),
                  None, family="wan22_14b")
    assert [(d, q) for d, q, _ in seen] == [("cpu", "int8")] * 2


def test_fun_vace_animate_s2v_and_camera_files_are_refused_by_name():
    shapes = expert_shapes(36)  # (a Fun-A14B-InP expert reads like I2V-A14B: no key or shape differs)
    for name in ("wan2.2_fun_inpaint_high_noise_14B_bf16.safetensors", "Wan2.2-Fun-A14B-InP/transformer",
                 "wan2.2_fun_control_low_noise_14B_bf16.safetensors", "wan2.2_fun_camera_high_noise_14B.safetensors",
                 "wan2.2_vace_high_noise_14B.safetensors", "wan2.2_animate_14B_bf16.safetensors",
                 "wan2.2_s2v_14B_bf16.safetensors"):
        problem = wsf.wan_family_problem(shapes, "wan22_14b_i2v", name)
        assert problem is not None and "not a plain Wan 2.2 A14B expert" in problem, name
    for name in ("wan2.2_i2v_high_noise_14B_fp16.safetensors", "Wan-AI__Wan2.2-I2V-A14B-Diffusers/transformer",
                 "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "my_funny_lora_base.safetensors", "model.safetensors"):
        assert wsf.wan_family_problem(shapes, "wan22_14b_i2v", name) is None, name


# ---------------------------------------------------------------- review round 1


def _wide_expert(seed=0):
    """A 256-wide expert (two 128-wide heads): wide enough for the int8 group size."""
    torch.manual_seed(seed)
    return Wan22Transformer(patch_size=(1, 2, 2), in_channels=16, out_channels=16, num_attention_heads=2,
                            attention_head_dim=128, num_layers=2, ffn_dim=256, freq_dim=32, text_dim=32).eval()


def test_auto_quant_keeps_a_quantized_files_format_and_picks_for_a_float_one(tiny_family_ok, monkeypatch):
    from rulztrainer import quant as Q

    picks = []
    monkeypatch.setattr(W, "resolve_quant", lambda quant, devices, *a: picks.append((quant, devices)) or "none")
    ref = _wide_expert(1)
    # float: "auto" is resolved for the GPU given (the 14B thresholds)
    model = W.build_transformer(dict(ref.state_dict()), "cpu", "auto", quant_devices=["cuda:0"], family="wan22_14b",
                                auto_gb=(W.AUTO_BF16_FROM_GB_14B, W.AUTO_INT8_FROM_GB_14B))
    assert picks == [("auto", ["cuda:0"])] and not any(isinstance(m, Q.QuantLinear) for m in model.modules())
    # an int8 file: every block Linear arrives quantized, "auto" keeps them so and asks nobody
    picks.clear()
    state = dict(ref.state_dict())
    for k in list(state):
        if k.startswith("blocks.") and k.endswith(".weight") and state[k].ndim == 2 and ".norm" not in k:
            state[k] = Q.quantize_weight(state[k].float(), "int8")
    quantized = W.build_transformer(state, "cpu", "auto", quant_devices=["cuda:0"], family="wan22_14b")
    assert picks == []
    assert sum(isinstance(m, Q.QuantLinear) for m in quantized.modules()) == 2 * 10
    assert not any(isinstance(v, Q.QuantWeight) for v in state.values())  # (the quantized weights were consumed)


def test_the_diffusers_state_is_consumed_and_read_shard_by_shard(tiny_family_ok, tmp_path, monkeypatch):
    ref = _tiny_expert(16, 41)
    diffusers = {k: v.float() for k, v in wsf.comfy_to_diffusers(ref.state_dict()).items()}
    keys = sorted(diffusers)
    folder = tmp_path / "transformer"
    folder.mkdir()
    halves = (keys[: len(keys) // 2], keys[len(keys) // 2:])
    for i, half in enumerate(halves):
        save_file({k: diffusers[k] for k in half}, str(folder / f"diffusion_pytorch_model-0000{i + 1}-of-00002.safetensors"))
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        k: f"diffusion_pytorch_model-0000{i + 1}-of-00002.safetensors" for i, half in enumerate(halves) for k in half}}),
        encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({"_class_name": "WanTransformer3DModel", "num_attention_heads": 1,
                                                     "attention_head_dim": 128, "num_layers": 2}), encoding="utf-8")
    shards = []
    real = W.load_file

    def spy(path, *a, **k):
        shard = real(path, *a, **k)
        shards.append(shard)
        return shard

    monkeypatch.setattr(W, "load_file", spy)
    state = W._read_diffusers_state(folder, torch.bfloat16)
    assert len(shards) == 2 and all(len(s) == 0 for s in shards)  # each tensor left its shard as it was converted
    assert set(state) == set(ref.state_dict()) and state["blocks.0.self_attn.q.weight"].dtype == torch.bfloat16
    assert state["blocks.0.modulation"].dtype == torch.float32 and state["head.modulation"].dtype == torch.float32
    # build_transformer empties the dict it is given, diffusers names and all
    source = dict(wsf.comfy_to_diffusers(ref.state_dict()))
    model = W.build_transformer(source, "cpu", "none", torch.float32, family="wan22_14b",
                                config={"num_attention_heads": 1, "attention_head_dim": 128})
    assert source == {} and len(model.blocks) == 2
    got = W.load_transformer_dir(folder, "cpu", "none", torch.float32, family="wan22_14b")
    want = _forward(ref, 16)
    assert float((_forward(got, 16) - want).norm() / want.norm()) < 1e-4  # (fp32 end to end)


def test_both_expert_files_or_neither(tiny_family_ok, tmp_path):
    files = {}
    for expert in ("high", "low"):
        files[expert] = str(tmp_path / f"wan2.2_t2v_{expert}_noise_14B_fp16.safetensors")
        save_file(_tiny_expert(16, 8).state_dict(), files[expert])
    base = dict(model_arch="wan22_14b", model_source="files", transformer_quant="none")
    for experts in ("both", "high", "low"):
        TrainConfig(wan_experts=experts, transformer_file=files["high"], transformer_file_2=files["low"], **base).validate()
        TrainConfig(wan_experts=experts, **base).validate()  # (both empty: the downloads fill both)
        with pytest.raises(ValueError, match="transformer_file_2 is not set") as err:
            TrainConfig(wan_experts=experts, transformer_file=files["high"], **base).validate()
        assert "wan_experts" not in str(err.value)
        with pytest.raises(ValueError, match="transformer_file is not set"):
            TrainConfig(wan_experts=experts, transformer_file_2=files["low"], **base).validate()
        with pytest.raises(ValueError, match="transformer_file_2 is not set"):
            W.get_experts(TrainConfig(wan_experts=experts, transformer_file=files["high"], **base), None,
                          family="wan22_14b")
        with pytest.raises(ValueError, match="transformer_file is not set"):  # (not read as the folder's experts)
            W.get_experts(TrainConfig(wan_experts=experts, transformer_file_2=files["low"], **base), tmp_path,
                          family="wan22_14b")
        for one in (dict(transformer_file="a"), dict(transformer_file_2="b")):
            with pytest.raises(ValueError, match="both experts"):
                CF.planned_downloads(TrainConfig(wan_experts=experts, **one, **base))
    # the hub source never reads the files
    TrainConfig(model_arch="wan22_14b", model_source="hf", transformer_file=files["high"]).validate()


def test_the_download_uses_the_defaulted_repo_id(monkeypatch, tmp_path):
    import huggingface_hub

    seen = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: seen.append((repo, kw["local_dir"])))
    for family, repo in (("wan22_14b", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
                         ("wan22_14b_i2v", "Wan-AI/Wan2.2-I2V-A14B-Diffusers")):
        for empty in ("", None):
            seen.clear()
            path = W.resolve_model_dir_14b(empty, str(tmp_path), family)
            assert seen == [(repo, str(tmp_path / repo.replace("/", "__")))] and path.name == repo.replace("/", "__")
    cfg = TrainConfig(model_arch="wan22_14b_i2v", model_source="hf", model_path="", models_dir=str(tmp_path))
    seen.clear()
    W.resolve_for_config_14b(cfg, "wan22_14b_i2v")
    assert seen[0][0] == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


def test_name_refusals_read_the_folder_and_the_hyphenated_expert_names(tmp_path, monkeypatch):
    shapes = expert_shapes(16)
    for name in ("Wan2.1-T2V-14B/diffusion_pytorch_model.safetensors",
                 "Wan2.2-Fun-A14B-InP/high_noise_model.safetensors", "C:\\m\\Wan2.2-Fun-A14B-InP\\x.safetensors"):
        assert wsf.wan_family_problem(shapes, "wan22_14b", name) is not None, name
    assert wsf.wan_family_problem(shapes, "wan22_14b", "Wan2.2-T2V-A14B/high_noise_model.safetensors") is None
    monkeypatch.setattr(W.wsf, "wan_family_problem", lambda state, family=None, name="": None)  # (tiny experts)
    fun = tmp_path / "Wan2.2-Fun-A14B-InP"
    fun.mkdir()
    # (the family check is real here: shapes of a tiny file are not an A14B's, so use the helper the loader calls)
    assert "FUN" in wsf.wan_name_problem(f"{fun.name}/high_noise_model.safetensors")
    assert wsf.wan_name_problem("Wan-AI__Wan2.2-I2V-A14B-Diffusers/transformer") is None
    # hyphenated and dotted expert names, and the same file twice
    pairs = {}
    for expert in ("high", "low"):
        pairs[expert] = str(tmp_path / f"wan2.2-t2v-{expert}-noise-14b-fp16.safetensors")
        save_file(_tiny_expert(16, 9).state_dict(), pairs[expert])
    base = dict(model_arch="wan22_14b", model_source="files", transformer_quant="none")
    with pytest.raises(ValueError, match="swap them"):
        W.get_experts(TrainConfig(transformer_file=pairs["low"], transformer_file_2=pairs["high"], **base), None,
                      family="wan22_14b")
    with pytest.raises(ValueError, match="same file"):
        W.get_experts(TrainConfig(transformer_file=pairs["high"], transformer_file_2=pairs["high"], **base), None,
                      family="wan22_14b")
    with pytest.raises(ValueError, match="same file"):  # (spelled differently)
        W.get_experts(TrainConfig(transformer_file=pairs["high"],
                                  transformer_file_2=str(Path(pairs["high"]).parent / ".." / Path(pairs["high"]).parent.name
                                                         / Path(pairs["high"]).name), **base), None, family="wan22_14b")
    high, low = W.get_experts(TrainConfig(transformer_file=pairs["high"], transformer_file_2=pairs["low"], **base), None,
                              family="wan22_14b")
    assert high.config["in_channels"] == low.config["in_channels"] == 16


def test_a_fun_folder_is_refused_before_anything_is_loaded_and_the_5b_message_names_the_models(tmp_path):
    for name in ("Wan2.2-Fun-A14B-InP", "Wan2.2-Fun-A14B-Control"):
        folder = _write_folder(tmp_path / name, 36)  # (configs only: no weights exist to be read)
        with pytest.raises(ValueError, match="FUN model"):
            A.detect_arch(TrainConfig(), folder)
    old = _write_folder(tmp_path / "Wan2.1-T2V-14B", 16, with_second=False)
    with pytest.raises(ValueError, match="trains Wan 2.2 TI2V-5B only") as err:
        A.detect_arch(TrainConfig(), old)
    assert "TI2V-5B, T2V-A14B and I2V-A14B" in str(err.value)
    # a folder named like the repo, and a Wan 2.1 name with transformer_2/, which is refused by name
    assert A.detect_arch(TrainConfig(), _write_folder(tmp_path / "Wan-AI__Wan2.2-I2V-A14B-Diffusers", 36)).name == \
        "wan22_14b_i2v"
    with pytest.raises(ValueError, match="Wan 2.1 14B"):
        A.detect_arch(TrainConfig(), _write_folder(tmp_path / "Wan2.1-T2V-14B-copy", 16))


def test_arch_sample_fills_each_expert_cfg_from_the_family_default_when_it_is_none():
    arch = A.arch_by_name("wan22_14b")  # (4.0 high, 3.0 low)
    pos, neg = _embeds()
    sigmas = arch.lightning_sigmas()  # high, high, low, low at 0.875
    steps = sigmas[1:] - sigmas[:-1]

    def final(**kw):
        out = arch.sample(FakePair(arch.boundary), pos, None, neg, None, width=32, height=32, device="cpu", seed=2,
                          sigmas=sigmas, **kw)
        x0 = torch.randn((1, 16, 4, 4), generator=torch.Generator().manual_seed(2))
        return float((out - x0).mean()), float(steps[:2].sum()), float(steps[2:].sum())

    for kw, (hi, lo) in ((dict(cfg_high=None), (4.0, 3.0)), (dict(cfg_low=None, cfg_high=None), (4.0, 3.0)),
                         (dict(cfg_high=5.0), (5.0, 3.0)), (dict(cfg_low=2.0), (4.0, 2.0)),
                         (dict(cfg=arch.default_sample_cfg, cfg_high=6.0), (6.0, 3.0)),
                         (dict(cfg=1.0), (1.0, 1.0)), (dict(cfg=1.0, cfg_high=5.0), (5.0, 1.0)),
                         (dict(cfg=2.0, cfg_low=None), (2.0, 2.0))):
        moved, s_high, s_low = final(**kw)
        assert moved == pytest.approx(hi * s_high + lo * s_low, abs=1e-4), kw


def test_a_stale_low_noise_lightning_path_is_flagged_after_switching_family():
    t2v = "C:/hub/snapshots/abc/Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors"
    i2v = "C:/hub/snapshots/abc/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors"
    own = TrainConfig(model_arch="wan22_14b", turbo_lora=t2v.replace("low", "high"), turbo_lora_2=t2v)
    assert own.foreign_sampling_files() == []
    stale = TrainConfig(model_arch="wan22_14b_i2v", turbo_lora=i2v, turbo_lora_2=t2v)
    assert stale.foreign_sampling_files() == [f"turbo_lora_2: {t2v} (a wan22_14b file)"]
    moved = TrainConfig(model_arch="moss_image", turbo_lora_2=t2v)
    assert moved.foreign_sampling_files() == [f"turbo_lora_2: {t2v} (a wan22_14b file)"]
    assert TrainConfig(model_arch="wan22_14b", turbo_lora_2="auto").foreign_sampling_files() == []
    assert TrainConfig(model_arch="moss_image", turbo_lora_2="my_lora.safetensors").foreign_sampling_files() == []
