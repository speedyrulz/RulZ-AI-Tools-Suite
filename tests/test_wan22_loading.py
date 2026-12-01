"""CPU-only unit tests for rulztrainer.wan22.loading (no real weights, no network, no GPU)."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import UMT5Config, UMT5EncoderModel

from rulztrainer.config import TrainConfig
from rulztrainer.wan22 import loading as W


TINY_UMT5_CFG = dict(
    vocab_size=64,
    d_model=32,
    d_kv=8,
    d_ff=64,
    num_layers=2,
    num_decoder_layers=2,
    num_heads=4,
    relative_attention_num_buckets=32,
    relative_attention_max_distance=128,
    dropout_rate=0.0,
    layer_norm_epsilon=1e-6,
    feed_forward_proj="gated-gelu",
    dense_act_fn="gelu_new",
    is_gated_act=True,
    is_encoder_decoder=True,
    tie_word_embeddings=True,
    pad_token_id=0,
    eos_token_id=1,
    decoder_start_token_id=0,
)


class FakeT5Tokenizer:
    """Minimal deterministic T5-like tokenizer (pad=0, eos=1, words mapped to 2..63)."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(
        self,
        texts,
        padding=False,
        max_length=512,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors=None,
    ):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for t in texts:
            toks = [2 + (sum(ord(c) for c in w) % 60) for w in t.split()]
            if add_special_tokens:
                if truncation and len(toks) >= max_length:
                    toks = toks[: max_length - 1]
                toks.append(self.eos_token_id)
            elif truncation:
                toks = toks[:max_length]
            rows.append(toks)
        pad_len = max_length if padding == "max_length" else max(len(r) for r in rows)
        ids = torch.full((len(rows), pad_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(rows), pad_len), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, : len(r)] = 1
        return SimpleNamespace(input_ids=ids, attention_mask=mask)


def _tiny_umt5(seed: int = 0) -> UMT5EncoderModel:
    torch.manual_seed(seed)
    return UMT5EncoderModel(UMT5Config(**TINY_UMT5_CFG)).to(torch.bfloat16).eval().requires_grad_(False)


# ---------------------------------------------------------------- prompt encoding


def test_encode_prompts_lengths_padding_and_batch_invariance():
    enc = _tiny_umt5(1)
    tok = FakeT5Tokenizer()
    prompts = ["a red fox", "a very long cinematic wide shot of a snowy mountain lake at dawn"]

    rows = W.encode_prompts(enc, tok, prompts, max_length=512)
    assert len(rows) == 2
    assert rows[0].dtype == torch.bfloat16 and rows[0].device.type == "cpu"
    assert rows[0].shape == (4, TINY_UMT5_CFG["d_model"])  # 3 words + eos
    assert rows[1].shape == (14, TINY_UMT5_CFG["d_model"])  # 13 words + eos

    # Single-prompt encoding must match batched encoding per row.
    solo0 = W.encode_prompt(enc, tok, prompts[0], max_length=512)
    solo1 = W.encode_prompt(enc, tok, prompts[1], max_length=512)
    torch.testing.assert_close(rows[0], solo0, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rows[1], solo1, atol=0.0, rtol=0.0)

    # pad_embeds always pads to 512 with zeros and sets a matching bool mask.
    embeds, mask = W.pad_embeds(rows)
    assert embeds.shape == (2, 512, TINY_UMT5_CFG["d_model"])
    assert mask.shape == (2, 512) and mask.dtype == torch.bool
    torch.testing.assert_close(embeds[0, :4], rows[0])
    assert torch.all(embeds[0, 4:] == 0)
    assert mask[0, :4].all() and not mask[0, 4:].any()
    torch.testing.assert_close(embeds[1, :14], rows[1])
    assert torch.all(embeds[1, 14:] == 0)
    assert mask[1, :14].all() and not mask[1, 14:].any()

    # If a row exceeds 512, pad_embeds pads to the longest row.
    long_row = torch.ones(520, TINY_UMT5_CFG["d_model"], dtype=torch.bfloat16)
    embeds_long, mask_long = W.pad_embeds([rows[0], long_row])
    assert embeds_long.shape == (2, 520, TINY_UMT5_CFG["d_model"])
    assert mask_long.shape == (2, 520) and mask_long[1].all()


def test_encode_prompts_matches_diffusers_wan_pipeline():
    from diffusers.pipelines.wan.pipeline_wan import WanPipeline

    enc = _tiny_umt5(42)
    tok = FakeT5Tokenizer()
    prompts = ["  hello   &amp;amp;  world  ", "wan 2.2 ti2v 5b test prompt"]

    ours_rows = W.encode_prompts(enc, tok, prompts, max_length=512)
    ours_padded, _ = W.pad_embeds(ours_rows)

    fake_pipe = SimpleNamespace(text_encoder=enc, tokenizer=tok, _execution_device=torch.device("cpu"))
    ref_padded = WanPipeline._get_t5_prompt_embeds(
        fake_pipe, prompt=prompts, num_videos_per_prompt=1, max_sequence_length=512,
        device=torch.device("cpu"), dtype=torch.bfloat16,
    )
    assert ours_padded.shape == ref_padded.shape == (2, 512, TINY_UMT5_CFG["d_model"])
    torch.testing.assert_close(ours_padded, ref_padded, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------- single-file UMT5 layout & scaled fp8


def test_single_file_umt5_normalization_and_build():
    ref = _tiny_umt5(7)
    comfy_sd = {}
    for k, v in ref.state_dict().items():
        if k == "encoder.embed_tokens.weight":
            continue  # ComfyUI single file stores shared.weight only
        comfy_sd[f"umt5xxl.transformer.{k}"] = v.clone()
    comfy_sd["spiece_model"] = torch.tensor([1, 2, 3], dtype=torch.uint8)
    comfy_sd["scaled_fp8"] = torch.zeros(0, dtype=torch.float8_e4m3fn)
    comfy_sd["umt5xxl.transformer.encoder.block.0.layer.0.SelfAttention.q.scale_input"] = torch.tensor(1.0)
    comfy_sd["lm_head.weight"] = torch.zeros(4, 4)

    norm = W.normalize_umt5_state(comfy_sd)
    assert "spiece_model" not in norm and "scaled_fp8" not in norm and "lm_head.weight" not in norm
    assert "encoder.embed_tokens.weight" in norm and norm["encoder.embed_tokens.weight"] is norm["shared.weight"]

    built = W.build_text_encoder(comfy_sd, quant="none", config=TINY_UMT5_CFG)
    assert built.encoder.embed_tokens.weight is built.shared.weight
    assert next(built.parameters()).dtype == torch.bfloat16

    ids = torch.tensor([[3, 5, 1, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        torch.testing.assert_close(built(ids, mask).last_hidden_state, ref(ids, mask).last_hidden_state)


def test_read_scaled_state_handles_legacy_scale_weight_and_weight_scale(tmp_path):
    raw_w = torch.tensor([[2.0, -4.0], [1.0, 0.5]], dtype=torch.float8_e4m3fn)
    scale = torch.tensor(0.25, dtype=torch.float32)
    path = tmp_path / "umt5_scaled.safetensors"
    save_file({
        "a.weight": raw_w,
        "a.scale_weight": scale,
        "a.scale_input": torch.tensor(1.0),
        "b.weight": raw_w.clone(),
        "b.weight_scale": scale.clone(),
        "scaled_fp8": torch.zeros((), dtype=torch.float8_e4m3fn),
    }, str(path))
    state = W._read_scaled_state(path, torch.bfloat16)
    expected = (raw_w.float() * scale).to(torch.bfloat16)
    assert set(state.keys()) == {"a.weight", "b.weight"}
    torch.testing.assert_close(state["a.weight"], expected)
    torch.testing.assert_close(state["b.weight"], expected)


# ---------------------------------------------------------------- transformer family guard


def test_wan_family_problem_called_before_loading(monkeypatch, tmp_path):
    calls = []

    def fake_problem(state):
        calls.append(set(state.keys()))
        return "this is Wan 2.1; RulZ AI Trainer trains Wan 2.2 TI2V-5B only"

    monkeypatch.setattr(W.wsf, "wan_family_problem", fake_problem)

    # Single-file path
    fp = tmp_path / "wan21.safetensors"
    save_file({"patch_embedding.weight": torch.zeros(16, 16, 1, 2, 2)}, str(fp))
    with pytest.raises(ValueError, match="Wan 2.1"):
        W.load_transformer_file(fp, "cpu", quant="none")
    assert len(calls) == 1

    # Diffusers-dir path
    tdir = tmp_path / "transformer"
    tdir.mkdir()
    (tdir / "config.json").write_text(json.dumps({"_class_name": "WanTransformer3DModel"}), encoding="utf-8")
    save_file({"patch_embedding.weight": torch.zeros(16, 16, 1, 2, 2)}, str(tdir / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(ValueError, match="Wan 2.1"):
        W.load_transformer_dir(tdir, "cpu", quant="none")
    assert len(calls) == 2


# ---------------------------------------------------------------- VAE delegation to pan2


def test_vae_paths_delegate_to_pan2(monkeypatch, tmp_path):
    called = []
    sentinel = object()

    def fake_pan2_load_vae(model_dir, device):
        called.append(("pan2_load_vae", Path(model_dir), device))
        return sentinel

    def fake_pan2_load_vae_file(path, device):
        called.append(("pan2_load_vae_file", Path(path), device))
        return sentinel

    def fake_pan2_vae_from_state(state, config, device, name):
        called.append(("pan2_vae_from_state", set(state.keys()), device, name))
        return sentinel

    monkeypatch.setattr(W.pan2_loading, "load_vae", fake_pan2_load_vae)
    monkeypatch.setattr(W.pan2_sf, "load_vae_file", fake_pan2_load_vae_file)
    monkeypatch.setattr(W.pan2_sf, "vae_from_state", fake_pan2_vae_from_state)

    # 1. Diffusers folder path
    cfg = TrainConfig(model_source="hf", device="cpu")
    assert W.get_vae(cfg, tmp_path) is sentinel
    assert called[-1] == ("pan2_load_vae", tmp_path, "cpu")

    # 2. Single file already in diffusers layout -> pan2_sf.load_vae_file
    diff_vae = tmp_path / "pan2_vae.safetensors"
    save_file({"encoder.conv_in.weight": torch.zeros(4, 12, 3, 3, 3)}, str(diff_vae))
    cfg_diff = TrainConfig(model_source="files", vae_file=str(diff_vae), device="cpu")
    assert W.get_vae(cfg_diff, None) is sentinel
    assert called[-1] == ("pan2_load_vae_file", diff_vae, "cpu")

    # 3. Comfy-Org original Wan 2.2 VAE layout -> converted + pan2_sf.vae_from_state
    orig_vae = tmp_path / "wan2.2_vae.safetensors"
    save_file({
        "conv1.weight": torch.zeros(96, 96, 1, 1, 1),
        "conv2.weight": torch.zeros(48, 48, 1, 1, 1),
        "encoder.conv1.weight": torch.zeros(160, 12, 3, 3, 3),
        "decoder.conv1.weight": torch.zeros(1024, 48, 3, 3, 3),
        "encoder.downsamples.0.downsamples.0.residual.0.gamma": torch.zeros(160),
    }, str(orig_vae))
    cfg_orig = TrainConfig(model_source="files", vae_file=str(orig_vae), device="cpu")
    assert W.get_vae(cfg_orig, None) is sentinel
    tag, keys, dev, name = called[-1]
    assert tag == "pan2_vae_from_state" and dev == "cpu" and name == "wan2.2_vae.safetensors"
    assert {"quant_conv.weight", "post_quant_conv.weight", "encoder.conv_in.weight",
            "decoder.conv_in.weight", "encoder.down_blocks.0.resnets.0.norm1.gamma"} <= keys

    # 4. Wan 2.1 16-channel VAE is refused
    wan21_vae = tmp_path / "wan2.1_vae.safetensors"
    save_file({
        "encoder.conv1.weight": torch.zeros(96, 3, 3, 3, 3),
        "decoder.conv1.weight": torch.zeros(384, 16, 3, 3, 3),
    }, str(wan21_vae))
    with pytest.raises(ValueError, match="not a Wan 2.2 VAE"):
        W.load_vae_file(wan21_vae, "cpu")


def test_wan22_vae_key_conversion_roundtrip_all_196_keys():
    """Every key of AutoencoderKLWan (Wan 2.2 config) round-trips ComfyUI <-> diffusers with zero mismatch."""
    from diffusers import AutoencoderKLWan

    cfg_path = Path(W.pan2_sf.__file__).resolve().parent / "wan22_vae_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    accepted = set(inspect.signature(AutoencoderKLWan.__init__).parameters)
    with torch.device("meta"):
        vae = AutoencoderKLWan(**{k: v for k, v in cfg.items() if k in accepted})
    diffusers_keys = {k: i for i, k in enumerate(vae.state_dict().keys())}

    # Forward map (ComfyUI comfy/ldm/wan/vae2_2.py:convert_wan_diffusers_vae)
    resnet = {"norm1": "residual.0", "conv1": "residual.2", "norm2": "residual.3", "conv2": "residual.6",
              "conv_shortcut": "shortcut"}
    counts = {}
    for k in diffusers_keys:
        p = k.split(".")
        if len(p) > 4 and p[1] in ("down_blocks", "up_blocks") and p[3] == "resnets":
            counts[(p[0], p[2])] = max(counts.get((p[0], p[2]), 0), int(p[4]) + 1)
    comfy_sd = {}
    for k, v in diffusers_keys.items():
        p = k.split(".")
        if p[0] == "quant_conv":
            n = ["conv1", *p[1:]]
        elif p[0] == "post_quant_conv":
            n = ["conv2", *p[1:]]
        elif p[1] == "conv_in":
            n = [p[0], "conv1", *p[2:]]
        elif p[1] == "conv_out":
            n = [p[0], "head", "2", *p[2:]]
        elif p[1] == "norm_out":
            n = [p[0], "head", "0", *p[2:]]
        elif p[1] == "mid_block":
            if p[2] == "resnets":
                n = [p[0], "middle", str(int(p[3]) * 2), resnet[p[4]], *p[5:]]
            else:
                n = [p[0], "middle", "1", *p[4:]]
        else:
            group = "downsamples" if p[1] == "down_blocks" else "upsamples"
            if p[3] == "resnets":
                n = [p[0], group, p[2], group, p[4], resnet[p[5]], *p[6:]]
            else:
                n = [p[0], group, p[2], group, str(counts[(p[0], p[2])]), *p[4:]]
        comfy_sd[".".join(n)] = v

    roundtripped = W.wan22_vae_original_to_diffusers(comfy_sd)
    assert roundtripped == diffusers_keys


# ---------------------------------------------------------------- config / tokenizer resolution


def test_resolve_for_config_and_local_tokenizer(tmp_path):
    cfg_files = TrainConfig(
        model_source="files",
        transformer_file="t.safetensors",
        text_encoder_file="te.safetensors",
        vae_file="v.safetensors",
    )
    assert W.resolve_for_config(cfg_files) is None

    tok_dir = tmp_path / "Wan-AI__Wan2.2-TI2V-5B-Diffusers" / "tokenizer"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    assert W.resolve_tokenizer("", str(tmp_path)) == tok_dir


def test_a_missing_tokenizer_is_downloaded_once_into_models_dir(tmp_path, monkeypatch):
    """Single-file mode with no tokenizer anywhere: Wan-AI's tokenizer/ folder alone is fetched into models_dir."""
    import huggingface_hub

    calls = []

    def fake_snapshot(repo_id, local_dir=None, allow_patterns=None, local_files_only=False, **kw):
        if local_files_only:
            raise FileNotFoundError("not cached")
        calls.append((repo_id, allow_patterns))
        tok = Path(local_dir) / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    got = W.resolve_tokenizer("", str(tmp_path))
    assert got == tmp_path / "tokenizer__Wan2.2-TI2V-5B" / "tokenizer"
    assert calls == [(W.REPO, ["tokenizer/*"])]
    assert W.resolve_tokenizer("", str(tmp_path)) == got and len(calls) == 1  # found locally the second time
