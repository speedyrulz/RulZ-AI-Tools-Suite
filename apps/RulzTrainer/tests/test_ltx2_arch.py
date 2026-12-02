"""LTX-2.3 as a trainer family: detection and file refusals, the registration tables, the loaders' renames against the
real file header (tests/fixtures/ltx23_headers.json), Gemma 3 and its tokenizer from a Comfy-style file, the text
cache (connectors, concatenation, split), the VAEs and the sound on tiny diffusers models, and the dataset's sound
(has_audio, its bucket key, load_batch). CPU only, tiny models, no PyAV."""
import json
import random
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import archs
from rulztrainer import capabilities as caps
from rulztrainer import dataset as D
from rulztrainer.config import TrainConfig, family_named_in
from rulztrainer.ltx2 import loading as L
from rulztrainer.ltx2 import single_file as lsf
from rulztrainer.ltx2.model import LtxTransformer
from rulztrainer.ltx2.sampler import audio_latent_frames

diffusers = pytest.importorskip("diffusers")
torch.set_num_threads(1)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "ltx23_headers.json").read_text(encoding="utf-8"))
DEV = "ltx-2.3-22b-dev.safetensors"
TINY = dict(num_attention_heads=2, attention_head_dim=8, in_channels=16, out_channels=16, num_layers=2,
            cross_attention_dim=16, audio_num_attention_heads=2, audio_attention_head_dim=4, audio_in_channels=8,
            audio_out_channels=8, audio_cross_attention_dim=8)


def _meta(shape):
    return torch.empty(shape, device="meta")


def _header_file(path: Path, name: str, extra_meta: dict | None = None) -> Path:
    """A safetensors file holding a fixture entry's header alone (no tensor data: only headers are read)."""
    entry = FIXTURE[name]
    header = {k: {"dtype": v[0], "shape": v[1], "data_offsets": [0, 0]} for k, v in entry["tensors"].items()}
    meta = {k: v for k, v in (("config", entry.get("config")), ("model_version", entry.get("model_version")))
            if v is not None}
    if entry.get("quantization_metadata"):
        meta["_quantization_metadata"] = entry["quantization_metadata"]
    meta.update(extra_meta or {})
    header["__metadata__"] = meta
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)
    return path


# ---------------------------------------------------------------- detection, refusals, registration


def test_detection_by_header_and_name(tmp_path):
    path = tmp_path / "some_video_model.safetensors"
    save_file({"model.diffusion_model.patchify_proj.weight": torch.zeros(2, 2),
               "model.diffusion_model.audio_patchify_proj.weight": torch.zeros(2, 2)}, str(path))
    assert archs.arch_from_transformer_file(str(path)) == "ltx2"
    assert family_named_in("Lightricks/LTX-2.3") == "ltx2"
    assert family_named_in("C:/models/ltx-2.3-22b-dev.safetensors") == "ltx2"
    assert family_named_in("C:/ltx2_stuff/flux-2-klein.safetensors") == "flux2_klein"  # the last part decides
    assert TrainConfig(model_path="Lightricks/LTX-2.3").arch_name() == "ltx2"
    assert isinstance(archs.arch_by_name("ltx2"), archs.LtxArch)


def test_file_problems(tmp_path):
    assert L.file_problem(_header_file(tmp_path / DEV, DEV)) is None
    fp8 = "ltx-2.3-22b-dev-fp8.safetensors"
    assert L.file_problem(_header_file(tmp_path / fp8, fp8)) is None  # scaled fp8: read as weight x scale
    nv = "ltx-2.3-22b-dev-nvfp4.safetensors"
    assert "nvfp4" in L.file_problem(_header_file(tmp_path / nv, nv))
    old = "ltx-2-19b-dev.safetensors"
    assert "2.0" in L.file_problem(_header_file(tmp_path / old, old))
    lora = "ltx-2.3-22b-distilled-lora-384.safetensors"
    assert "LoRA" in L.file_problem(_header_file(tmp_path / lora, lora))
    with pytest.raises(ValueError, match="nvfp4"):
        L.check_file(tmp_path / nv)


def test_arch_settings():
    a = archs.arch_by_name("ltx2")
    assert a.lora_format == "comfy_ab" and a.supports_video and a.size_multiple == 32 and a.latent_tag == "_ltx2vae"
    assert a.snap_frames(50) == 49 and a.latent_frames(49) == 7 and a.snap_frames(1) == 1
    assert set(a.default_targets) == {"q", "k", "v", "o", "audio_q", "audio_k", "audio_v", "audio_o", "av_q", "av_k",
                                      "av_v", "av_o"}
    assert set(a.target_groups) == set(a.GROUPS)
    with torch.device("meta"):
        model = LtxTransformer(**TINY)
    every = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
             and n.startswith("transformer_blocks.")}
    assert set(a.lora_module_names(model, list(a.GROUPS), None)) == every  # the groups cover every block Linear
    defaults = a.lora_module_names(model, a.default_targets, None)
    assert all(n.endswith(("to_q", "to_k", "to_v", "to_out.0")) for n in defaults)
    assert len(defaults) == 2 * 6 * 4  # 2 blocks x 6 attentions x q / k / v / out
    assert a.lora_module_names(model, ["q"], [1]) == ["transformer_blocks.1.attn1.to_q", "transformer_blocks.1.attn2.to_q"]
    assert a.audio_module("transformer_blocks.3.audio_attn2.to_k")
    assert a.audio_module("transformer_blocks.3.audio_to_video_attn.to_q")
    assert not a.audio_module("transformer_blocks.3.attn2.to_k")  # the video text keys train on silent batches
    assert a.param_group_of("transformer_blocks.0.audio_ff.net.2") == "mlp"
    assert a.param_group_of("transformer_blocks.0.video_to_audio_attn.to_v") == "attn"
    g = torch.Generator().manual_seed(0)
    s = a.reference_sigmas(4000, g, 2 * 16 * 24)
    assert s.min() >= 0 and s.max() <= 1
    assert a.reference_sigmas(4000, torch.Generator().manual_seed(0), 8 * 16 * 24).mean() > s.mean()  # more tokens


def test_lora_metadata_carries_the_licence():
    a = archs.arch_by_name("ltx2")
    L._remember_meta({"license": "the licence text", "model_version": "2.3.0", "config": "{}"})
    meta = a.lora_metadata()
    assert meta == {"modelspec.architecture": "ltx2", "license": "the licence text", "model_version": "2.3.0"}


def test_capabilities_refuse_the_16px_and_tap_features():
    assert "ltx2" in caps.VIDEO_FAMILIES
    for key, value in (("region_weights", True), ("id_loss_weight", 0.3), ("attn_localize", True),
                       ("optimizer", "hull"), ("region_watch", True), ("holdout_images", 3),
                       ("train_text_embedder", True), ("reward_steps", 10)):
        assert key in caps.violations("ltx2", {key: value}), key
    assert not caps.violations("ltx2", {"optimizer": "adamw", "train_frames": 49, "max_token_length": 512})
    with pytest.raises(ValueError, match="32 px"):
        TrainConfig(model_arch="ltx2", region_weights=True).validate()


def test_validate_takes_the_reference_noise_levels():
    cfg = TrainConfig(model_arch="ltx2")
    cfg.validate()
    assert cfg.timestep_sampling == "reference"
    cfg = TrainConfig(model_arch="ltx2", timestep_sampling="sigmoid")
    cfg.validate()
    assert cfg.timestep_sampling == "sigmoid"
    with pytest.raises(ValueError, match="audio_loss_weight"):
        TrainConfig(model_arch="ltx2", audio_loss_weight=-1.0).validate()


def test_planned_downloads(monkeypatch):
    from rulztrainer.comfy_files import planned_downloads

    cfg = TrainConfig(model_arch="ltx2", model_source="files", model_path="Lightricks/LTX-2.3")
    got = {f: (r, n) for f, r, n in planned_downloads(cfg)}
    assert got["transformer_file"] == ("Lightricks/LTX-2.3", "ltx-2.3-22b-dev.safetensors")
    assert got["text_encoder_file"] == ("Comfy-Org/ltx-2", "split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors")
    assert "vae_file" not in got  # inside the model file
    assert got["turbo_lora"] == ("Lightricks/LTX-2.3", "ltx-2.3-22b-distilled-lora-384.safetensors")
    cfg = TrainConfig(model_arch="ltx2", model_source="files", model_file_quant="fp8", text_encoder_file_quant="bf16",
                      turbo_lora="")
    got = {f: (r, n) for f, r, n in planned_downloads(cfg)}
    assert got["transformer_file"] == ("Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors")
    assert got["text_encoder_file"][1].endswith("gemma_3_12B_it.safetensors") and "turbo_lora" not in got
    with pytest.raises(ValueError, match="nvfp4"):
        planned_downloads(TrainConfig(model_arch="ltx2", model_source="files", model_file_quant="nvfp4"))


def test_text_cache_path_is_its_own():
    a = D.text_cache_path(TrainConfig(model_arch="ltx2", max_token_length=512), "x")
    b = D.text_cache_path(TrainConfig(model_arch="ltx2", max_token_length=1024), "x")
    assert a == b and a.name.endswith("_1024_ltx2_wo.safetensors")


# ---------------------------------------------------------------- the loaders' renames on the real header


def _part(name, prefix):
    return {k: _meta(v[1]) for k, v in FIXTURE[name]["tensors"].items() if k.startswith(prefix)}


def test_video_vae_audio_vae_and_vocoder_names_and_shapes():
    from diffusers.loaders.single_file_utils import convert_ltx2_audio_vae_to_diffusers
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    for make, state in ((lambda: AutoencoderKLLTX2Video(**L.VIDEO_VAE_KWARGS), L._video_vae_state(_part(DEV, "vae."))),
                        (AutoencoderKLLTX2Audio, convert_ltx2_audio_vae_to_diffusers(_part(DEV, "audio_vae."))),
                        (LTX2VocoderWithBWE, L._vocoder_state(_part(DEV, "vocoder.")))):
        with torch.device("meta"):
            want = {k: tuple(v.shape) for k, v in make().state_dict().items() if not k.endswith("num_batches_tracked")}
        got = {k: tuple(v.shape) for k, v in state.items()}
        assert got == want


def test_connector_names_and_shapes():
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

    state = L._connector_state({**_part(DEV, lsf.PREFIX + "video_embeddings_connector."),
                                **_part(DEV, lsf.PREFIX + "audio_embeddings_connector."),
                                **_part(DEV, "text_embedding_projection.")})
    with torch.device("meta"):
        want = {k: tuple(v.shape) for k, v in LTX2TextConnectors(**L.CONNECTOR_KWARGS).state_dict().items()}
    got = {k: tuple(v.shape) for k, v in state.items()}
    assert got and all(want.get(k) == s for k, s in got.items())  # (the fixture keeps the first block only)
    blockless = {k for k in want if ".transformer_blocks." not in k}
    assert blockless <= set(got)
    assert {k for k in want if ".transformer_blocks.0." in k} <= set(got)


def test_transformer_names_are_the_file_s(tmp_path):
    with torch.device("meta"):
        model = LtxTransformer.from_config(lsf.config_from_metadata(FIXTURE[DEV]))
    state = lsf.split_all_in_one(_part(DEV, lsf.PREFIX))["transformer"]
    want = {k for k in model.state_dict() if not k.startswith("transformer_blocks.")
            or k.startswith("transformer_blocks.0.")}
    assert set(state) == want


# ---------------------------------------------------------------- Gemma 3, its tokenizer, the text cache


def _spiece_blob(n_extra=0):
    from transformers.convert_slow_tokenizer import import_protobuf

    proto = import_protobuf().ModelProto()
    proto.trainer_spec.model_type = 2
    pieces = [("<pad>", 0.0, 3), ("<eos>", 0.0, 3), ("<bos>", 0.0, 3), ("<unk>", 0.0, 2), ("<start_of_turn>", 0.0, 3)]
    pieces += [(c, -100.0, 1) for c in "abcdeghilmnoprstuwy\u2581"]
    pieces += [(p, -1.0 - i, 1) for i, p in enumerate(("he", "ll", "hell", "hello", "\u2581w", "or", "\u2581wor",
                                                       "\u2581world", "ld"))]
    pieces += [(f"<0x{i:02X}>", 0.0, 6) for i in range(256)]
    for p, s, t in pieces:
        x = proto.pieces.add()
        x.piece, x.score, x.type = p, s, t
    return proto.SerializeToString()


def test_tokenizer_from_the_sentencepiece_model():
    tok = L.tokenizer_from_spiece(_spiece_blob())
    ids = tok("hello world").input_ids
    assert tok.convert_ids_to_tokens(ids) == ["<bos>", "hello", "\u2581world"]
    batch = tok(["hello", "hello world"], padding="max_length", max_length=6)
    assert batch["input_ids"][0][:4] == [0, 0, 0, 0] and batch["attention_mask"][0] == [0, 0, 0, 0, 1, 1]


def _tiny_gemma():
    from transformers import Gemma3TextModel

    torch.manual_seed(0)
    cfg = L.gemma_config(dict(vocab_size=300, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=8))
    return cfg, Gemma3TextModel(cfg).eval()


def test_gemma_from_a_comfy_style_file(tmp_path):
    cfg, ref = _tiny_gemma()
    state = {f"model.{k}": v.clone() for k, v in ref.state_dict().items() if "rotary" not in k}
    state["vision_model.embeddings.patch_embedding.weight"] = torch.zeros(4, 3, 2, 2)
    state["multi_modal_projector.mm_input_projection_weight"] = torch.zeros(2, 2)
    state["spiece_model"] = torch.frombuffer(bytearray(_spiece_blob()), dtype=torch.uint8)
    path = tmp_path / "gemma_3_tiny.safetensors"
    save_file(state, str(path))
    from rulztrainer.moss import single_file as sf

    got = L.build_gemma(sf.read_state(path, torch.float32), "none", config=cfg).float()
    ids = torch.randint(0, 300, (1, 7))
    with torch.no_grad():
        a = ref(input_ids=ids, output_hidden_states=True).hidden_states
        b = got(input_ids=ids, output_hidden_states=True).hidden_states
    assert len(a) == len(b) == 3 and all(torch.allclose(x, y.float(), atol=1e-2) for x, y in zip(a, b))
    assert L._spiece_bytes(path) == _spiece_blob()
    with pytest.raises(ValueError, match="Gemma 3 12B"):
        L.build_gemma(sf.read_state(path, torch.float32), "none")  # the 12B's config does not fit a tiny table


def test_tokenizer_is_built_once_and_kept(tmp_path):
    path = tmp_path / "g.safetensors"
    save_file({"spiece_model": torch.frombuffer(bytearray(_spiece_blob()), dtype=torch.uint8)}, str(path))
    cfg = TrainConfig(models_dir=str(tmp_path / "models"))
    tok = L.load_tokenizer(cfg, path)
    kept = list((tmp_path / "models").glob("tokenizer__gemma3_*/tokenizer.json"))
    assert len(kept) == 1 and tok.padding_side == "left"
    again = L.load_tokenizer(cfg, path)
    assert again("hello world").input_ids == tok("hello world").input_ids


def _tiny_text_encoder():
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

    _, gemma = _tiny_gemma()
    torch.manual_seed(1)
    con = LTX2TextConnectors(caption_channels=16, text_proj_in_factor=3, video_connector_num_attention_heads=2,
                             video_connector_attention_head_dim=8, video_connector_num_layers=1,
                             video_gated_attn=True, audio_connector_num_attention_heads=2,
                             audio_connector_attention_head_dim=4, audio_connector_num_layers=1, audio_gated_attn=True,
                             rope_type="split", per_modality_projections=True, proj_bias=True, video_hidden_dim=16,
                             audio_hidden_dim=8).eval()
    return L.LtxTextEncoder(gemma, con), L.tokenizer_from_spiece(_spiece_blob())


def test_text_cache_concatenates_both_connectors_and_the_model_splits_them():
    te, tok = _tiny_text_encoder()
    rows = archs.arch_by_name("ltx2").encode_prompts(te, tok, ["hello world", " hello "], 512)
    assert [tuple(r.shape) for r in rows] == [(1024, 24), (1024, 24)] and rows[0].dtype == torch.bfloat16
    ids = tok(["hello world"], padding="max_length", max_length=1024, return_tensors="pt")
    with torch.no_grad():
        hidden = te.gemma(input_ids=ids.input_ids, attention_mask=ids.attention_mask, output_hidden_states=True)
        stacked = torch.stack(hidden.hidden_states, dim=-1).flatten(2, 3)
        v, a, m = te.connectors(stacked, ids.attention_mask)
    assert bool(m.bool().all())  # the registers fill the padding: every place is a token
    assert torch.allclose(rows[0][:, :16].float(), v[0], atol=2e-2) and torch.allclose(rows[0][:, 16:].float(), a[0],
                                                                                         atol=2e-2)
    embeds, mask = archs.arch_by_name("ltx2").pad_embeds(rows)
    assert embeds.shape == (2, 1024, 24) and bool(mask.all())
    model = LtxTransformer(**TINY).eval()
    x, t = torch.randn(2, 16, 2, 2), torch.tensor([200.0, 800.0])
    with torch.no_grad():
        both = model(x, t, embeds, mask)
        apart = model(x, t, embeds[..., :16], mask, audio_embeds=embeds[..., 16:])
    assert torch.equal(both, apart)
    vid, aud = L.split_embeds(torch.zeros(1, 3, 6144))  # the real widths
    assert vid.shape[-1] == 4096 and aud.shape[-1] == 2048


# ---------------------------------------------------------------- VAEs and sound


@pytest.fixture(scope="module")
def vae():
    return tiny_vae()


def tiny_vae():
    """A tiny LtxVae: video VAE (16 latent channels, 32x / 8x), audio VAE (128 packed channels) and vocoder."""
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    torch.manual_seed(0)
    video = AutoencoderKLLTX2Video(latent_channels=16, block_out_channels=(8, 16, 32, 64),
                                   layers_per_block=(1, 1, 1, 1, 1), decoder_block_out_channels=(8, 16, 32),
                                   decoder_layers_per_block=(1, 1, 1, 1))
    with torch.no_grad():
        video.latents_mean.copy_(torch.randn(16) * 0.1)
        video.latents_std.copy_(torch.rand(16) + 0.5)
    audio = AutoencoderKLLTX2Audio(base_channels=128, num_res_blocks=1)
    with torch.no_grad():
        audio.latents_mean.copy_(torch.randn(128) * 0.1)
        audio.latents_std.copy_(torch.rand(128) + 0.5)
    return L.LtxVae(video, audio, LTX2VocoderWithBWE(hidden_channels=128, bwe_hidden_channels=64)).eval()


def test_video_and_still_latents(vae):
    frames = torch.rand(1, 3, 9, 64, 96) * 2 - 1
    lat = L.encode_video(vae, frames)
    assert lat.shape == (1, 16, 2, 2, 3)
    raw = vae.video.encode(frames).latent_dist.mode()
    want = (raw - vae.video.latents_mean.view(1, -1, 1, 1, 1)) / vae.video.latents_std.view(1, -1, 1, 1, 1)
    assert torch.allclose(lat, want, atol=1e-5)  # normalized by the per-channel statistics
    assert L.decode_video(vae, lat).shape == (9, 3, 64, 96)
    still = L.encode_images(vae, frames[:, :, 0])
    assert still.shape == (1, 16, 2, 3) and L.decode_latents(vae, still).shape == (1, 3, 64, 96)


def test_audio_latents_are_packed_normalized_and_cut_to_the_clip(vae):
    wave = torch.randn(2, 6000) * 0.1  # 0.375 s at 16 kHz: a 9-frame clip at 24 fps
    lat = archs.arch_by_name("ltx2").encode_audio(vae, wave)
    assert lat.shape == (audio_latent_frames(0.375), 128) == (9, 128)
    from rulztrainer.ltx2.audio import log_mel

    raw = vae.audio.encode(log_mel(wave.unsqueeze(0))).latent_dist.mode()  # [1, 8, t, 16]
    packed = (raw.transpose(1, 2).flatten(2, 3) - vae.audio.latents_mean) / vae.audio.latents_std
    assert torch.allclose(lat, packed[0, :9], atol=1e-5)
    longer = archs.arch_by_name("ltx2").encode_audio(vae, wave, frames=20)
    assert longer.shape == (20, 128) and torch.equal(longer[:9], lat) and not longer[packed.shape[1]:].any()
    out = archs.arch_by_name("ltx2").decode_audio(vae, lat)
    assert out.ndim == 2 and out.shape[0] == 2 and torch.isfinite(out).all()


# ---------------------------------------------------------------- the dataset's sound


def test_clip_audio_window(monkeypatch, tmp_path):
    arch = archs.arch_by_name("ltx2")
    monkeypatch.setattr(D, "has_audio_stream", lambda p: True)
    cfg = TrainConfig(model_arch="ltx2", train_frames=49, train_video_mode="fps")
    assert D.clip_audio_window(tmp_path / "a.mp4", 240, 30.0, 49, cfg, arch) == (0.0, 49 / 24)
    assert D.clip_audio_window(tmp_path / "a.mp4", 30, 30.0, 49, cfg, arch) is None  # too short: spread
    cfg.train_video_mode = "spread"
    assert D.clip_audio_window(tmp_path / "a.mp4", 240, 30.0, 49, cfg, arch) is None
    cfg.train_video_mode = "fps"
    monkeypatch.setattr(D, "has_audio_stream", lambda p: False)
    assert D.clip_audio_window(tmp_path / "a.mp4", 240, 30.0, 49, cfg, arch) is None


def test_clip_items_get_has_audio_and_their_own_cache(monkeypatch, tmp_path):
    root = tmp_path / "set"
    root.mkdir()
    for n in ("a", "b"):
        (root / f"{n}.mp4").write_bytes(b"x")
    monkeypatch.setattr("rulztrainer.clips.video_info", lambda p: (640, 360, 240, 24.0))
    monkeypatch.setattr(D, "has_audio_stream", lambda p: Path(p).stem == "a")
    cfg = TrainConfig(model_arch="ltx2", dataset_dir=str(root), train_frames=49, video_resolution=256,
                      cache_dir=str(tmp_path / "cache"))
    items = {it.image.stem: it for it in D.scan_dataset(cfg)}
    assert items["a"].has_audio and items["a"].audio_window == (0.0, 49 / 24)
    assert not items["b"].has_audio and items["b"].audio_window is None
    assert items["a"].latent_path.name.endswith("_ltx2vae.safetensors") and items["a"].width % 32 == 0
    monkeypatch.setattr(D, "has_audio_stream", lambda p: False)  # the same file without its sound: another cache
    assert D.scan_dataset(cfg)[0].latent_path != items["a"].latent_path
    wan = TrainConfig(model_arch="wan22_5b", dataset_dir=str(root), train_frames=49, video_resolution=256,
                      cache_dir=str(tmp_path / "cache"))
    assert not any(it.has_audio for it in D.scan_dataset(wan))  # a family without sound reads none


def test_encode_clip_audio(monkeypatch, vae, tmp_path):
    it = SimpleNamespace(image=tmp_path / "a.mp4", audio_window=(0.0, 0.375))
    seen = {}

    def read(path, start, duration, sample_rate=16000):
        seen.update(start=start, duration=duration)
        return torch.randn(2, round(duration * sample_rate)) * 0.1

    monkeypatch.setattr("rulztrainer.ltx2.audio.read_clip_audio", read)
    lat = D.encode_clip_audio(it, vae, archs.arch_by_name("ltx2"))
    assert seen == {"start": 0.0, "duration": 0.375} and lat.shape == (9, 128)
    monkeypatch.setattr("rulztrainer.ltx2.audio.read_clip_audio", lambda *a, **k: None)
    with pytest.raises(ValueError, match="no sound stream"):
        D.encode_clip_audio(it, vae, archs.arch_by_name("ltx2"))


def _item(tmp_path, name, sound, frames=9, ref=None):
    path = tmp_path / f"{name}.safetensors"
    tensors = {"latent": torch.randn(16, 2, 2, 2) if frames > 1 else torch.randn(16, 2, 2)}
    if sound:
        tensors["audio"] = torch.randn(9, 128)
    save_file(tensors, str(path))
    text = tmp_path / f"{name}_text.safetensors"
    save_file({"embeds": torch.randn(1024, 24).to(torch.bfloat16)}, str(text))
    return D.Item(image=tmp_path / f"{name}.mp4", caption=name, width=64, height=64, latent_path=path,
                  latent_flip_path=None, text_path=text, frames=frames, latent_frames=2 if frames > 1 else 1,
                  has_audio=sound, audio_window=(0.0, 0.375) if sound else None, ref=ref)


def test_has_audio_is_in_the_bucket_key(tmp_path):
    a, b, c = _item(tmp_path, "a", True), _item(tmp_path, "b", False), _item(tmp_path, "c", False, frames=1)
    assert D.bucket_key(a) == (64, 64, 9, False, True)
    assert D.bucket_key(b) == (64, 64, 9, False) and D.bucket_key(c) == (64, 64, 1, False)  # as before
    batcher = D.BucketBatcher([a, b, c] * 2, 2, 0)
    assert set(batcher.buckets) == {(64, 64, 9, False, True), (64, 64, 9, False), (64, 64, 1, False)}
    for batch in batcher.epoch():
        assert len({it.has_audio for it in batch}) == 1 and len({it.frames for it in batch}) == 1


def test_load_batch_returns_the_audio(tmp_path, monkeypatch):
    cfg = TrainConfig(model_arch="ltx2", cache_dir=str(tmp_path / "cache"), caption_dropout=0.0)
    D.dropout_text_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    save_file({"embeds": torch.zeros(1024, 24).to(torch.bfloat16)}, str(D.dropout_text_path(cfg)))
    a1, a2, b = _item(tmp_path, "a1", True), _item(tmp_path, "a2", True), _item(tmp_path, "b", False)
    loaded = D.load_batch([a1, a2], cfg, random.Random(0))
    lat, emb, mask, regions = loaded
    assert lat.shape == (2, 16, 2, 2, 2) and emb.shape == (2, 1024, 24) and regions is None
    assert loaded.audio.shape == (2, 9, 128) and loaded.ref_latents is None
    from safetensors.torch import load_file

    assert torch.equal(loaded.audio[0], load_file(str(a1.latent_path))["audio"])
    assert D.load_batch([b], cfg, random.Random(0)).audio is None
    with pytest.raises(ValueError, match="with and without sound"):
        D.load_batch([a1, b], cfg, random.Random(0))
    save_file({"latent": torch.randn(16, 2, 2, 2)}, str(a2.latent_path))  # a cache made without the sound
    with pytest.raises(ValueError, match="recache"):
        D.load_batch([a2], cfg, random.Random(0))


# ---------------------------------------------------------------- review fixes (2026-12-01)


def _vocoder_file_names(state):
    """diffusers' vocoder names back to the file's (L._vocoder_state backwards), with the `vocoder.` prefix."""
    return {"vocoder." + k.replace("downsample.filter", "downsample.lowpass.filter").replace("act_out", "act_post")
            .replace("upsamplers.", "ups.").replace("resnets", "resblocks").replace("conv_out", "conv_post")
            .replace("conv_in", "conv_pre"): v for k, v in state.items()}


def test_the_vocoder_s_resampler_filter_is_made_not_read():
    """LTX2VocoderWithBWE registers resampler.filter with persistent=False: no file holds it, so the loader makes it
    (on the real file's names and shapes: the fixture's vocoder, every tensor zero)."""
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    state = {k: torch.zeros(v[1], dtype=torch.bfloat16) for k, v in FIXTURE[DEV]["tensors"].items()
             if k.startswith("vocoder.")}
    voc = L._assign_on_meta(LTX2VocoderWithBWE, L._vocoder_state(state), DEV)
    assert all(t.device.type == "cpu" for t in (*voc.parameters(), *voc.buffers()))
    want = LTX2VocoderWithBWE().resampler.filter
    assert torch.equal(voc.resampler.filter, want) and voc.resampler.filter.abs().sum() > 0
    assert "resampler.filter" not in voc.state_dict()  # (still not saved)


def test_build_vae_with_a_vocoder(monkeypatch):
    """build_vae with the vocoder (the all-in-one file always has one): before, it raised 'VAE tensors not in the
    file: ['resampler.filter']'. The built vocoder renders what the reference does."""
    ref = tiny_vae()
    voc_kw = dict(hidden_channels=128, bwe_hidden_channels=64)
    monkeypatch.setattr(L, "_video_vae_state", lambda s: {k[len("vae."):]: v for k, v in s.items()})
    states = {"vae": {"vae." + k: v.clone() for k, v in ref.video.state_dict().items()},
              "vocoder": _vocoder_file_names({k: v.clone() for k, v in ref.vocoder.state_dict().items()})}
    assert set(L._vocoder_state(states["vocoder"])) == set(ref.vocoder.state_dict())
    vae = L.build_vae(states, "cpu", video_kwargs=dict(latent_channels=16, block_out_channels=(8, 16, 32, 64),
                                                       layers_per_block=(1, 1, 1, 1, 1),
                                                       decoder_block_out_channels=(8, 16, 32),
                                                       decoder_layers_per_block=(1, 1, 1, 1)),
                      vocoder_kwargs=voc_kw, name="tiny")
    mel = torch.randn(1, 2, 20, 64)
    with torch.no_grad():
        assert torch.allclose(vae.vocoder(mel), ref.vocoder(mel), atol=1e-5)


def _fp8(w):
    s = (w.abs().max() / 448).clamp(min=1e-8)
    return (w / s).to(torch.float8_e4m3fn), s.reshape(()).float()


def _comfy_quant(meta):
    return torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)


def _gemma_matches(path, cfg, want_state):
    from transformers import Gemma3TextModel

    from rulztrainer.moss import single_file as sf

    got = L.build_gemma(sf.read_state(path, torch.float32), "none", config=cfg).float()
    ref = Gemma3TextModel(cfg).eval()
    missing, unexpected = ref.load_state_dict(want_state, strict=False)
    assert not unexpected and all("rotary" in k for k in missing)
    ids = torch.randint(0, 300, (1, 7))
    with torch.no_grad():
        a = ref(input_ids=ids, output_hidden_states=True).hidden_states
        b = got(input_ids=ids, output_hidden_states=True).hidden_states
    assert len(a) == len(b) == 3 and all(torch.allclose(x, y.float(), atol=1e-2) for x, y in zip(a, b))


def test_gemma_from_comfy_scaled_fp8_with_activation_scales(tmp_path):
    """Comfy-Org's gemma_3_12B_it_fp8_scaled layout (the fixture's names: fp8 linears with a per-tensor weight_scale
    and a comfy_quant beside them, the vision tower as top-level vision_model.*, the projector, spiece_model), plus
    the keys other Comfy files carry: input_scale, the old scale_weight / scale_input pair and the scaled_fp8 marker."""
    cfg, ref = _tiny_gemma()
    entry = FIXTURE["gemma_3_12B_it_fp8_scaled.safetensors"]["tensors"]
    assert {"model.layers.0.self_attn.q_proj.weight_scale", "model.layers.0.self_attn.q_proj.comfy_quant",
            "vision_model.encoder.layers.0.self_attn.q_proj.comfy_quant", "spiece_model"} <= set(entry)
    file, want = {}, {}
    for k, v in ref.state_dict().items():
        if "rotary" in k:
            continue
        base = k[: -len(".weight")]
        if k.endswith("proj.weight") and ".layers.1." in k and "q_proj" in k:  # ComfyUI's older scaled fp8
            q, s = _fp8(v.float())
            file.update({f"model.{k}": q, f"model.{base}.scale_weight": s, f"model.{base}.scale_input": s.clone()})
            want[k] = q.float() * s
        elif k.endswith("proj.weight"):
            q, s = _fp8(v.float())
            file.update({f"model.{k}": q, f"model.{base}.weight_scale": s, f"model.{base}.input_scale": s.clone(),
                         f"model.{base}.comfy_quant": _comfy_quant({"format": "float8_e4m3fn"})})
            want[k] = q.float() * s
        else:
            file[f"model.{k}"] = v.clone()
            want[k] = v
    q, s = _fp8(torch.randn(8, 8))
    file.update({"vision_model.encoder.layers.0.self_attn.q_proj.weight": q,
                 "vision_model.encoder.layers.0.self_attn.q_proj.weight_scale": s,
                 "vision_model.encoder.layers.0.self_attn.q_proj.comfy_quant":
                     _comfy_quant({"format": "float8_e4m3fn"}),
                 "vision_model.post_layernorm.weight": torch.ones(8),
                 "multi_modal_projector.mm_input_projection_weight": torch.zeros(8, 16),
                 "multi_modal_projector.mm_soft_emb_norm.weight": torch.ones(8),
                 "scaled_fp8": torch.zeros(0, dtype=torch.float8_e4m3fn),
                 "spiece_model": torch.frombuffer(bytearray(_spiece_blob()), dtype=torch.uint8)})
    path = tmp_path / "gemma_3_tiny_fp8_scaled.safetensors"
    save_file(file, str(path))
    _gemma_matches(path, cfg, want)


def test_gemma_from_comfy_fp4_mixed(tmp_path):
    """ComfyUI's mixed fp4 layout as this repository writes and reads nvfp4 (comfy_quant format nvfp4 with
    weight_scale, weight_scale_2 and an input_scale beside the weight; the rest bf16): read_state reads those layers,
    build_gemma drops the input_scales. (Comfy-Org's real gemma_3_12B_it_fp4_mixed header is not in the fixture.)"""
    from rulztrainer import quant as Q

    cfg, ref = _tiny_gemma()
    file, want = {}, {}
    for k, v in ref.state_dict().items():
        if "rotary" in k:
            continue
        base = k[: -len(".weight")]
        if ".mlp." in k and k.endswith("proj.weight"):
            qw = Q.quantize_weight(v.float(), "nvfp4")
            file.update({f"model.{k}": qw.qdata, f"model.{base}.weight_scale": qw.scale,
                         f"model.{base}.weight_scale_2": qw.scale2.clone(), f"model.{base}.input_scale": torch.ones(()),
                         f"model.{base}.comfy_quant": _comfy_quant({"format": "nvfp4", "orig_shape": list(v.shape)})})
            want[k] = qw.dequantize(torch.float32)
        else:
            file[f"model.{k}"] = v.clone()
            want[k] = v
    path = tmp_path / "gemma_3_tiny_fp4_mixed.safetensors"
    save_file(file, str(path))
    _gemma_matches(path, cfg, want)

def test_gemma_from_a_hugging_face_layout(tmp_path):
    """Gemma3ForConditionalGeneration's names: model.language_model.*, model.vision_tower.*,
    model.multi_modal_projector.*, lm_head.*."""
    cfg, ref = _tiny_gemma()
    want = {k: v.clone() for k, v in ref.state_dict().items() if "rotary" not in k}
    file = {f"model.language_model.{k}": v for k, v in want.items()}
    file.update({"model.vision_tower.vision_model.embeddings.patch_embedding.weight": torch.zeros(4, 3, 2, 2),
                 "model.multi_modal_projector.mm_input_projection_weight": torch.zeros(4, 16),
                 "lm_head.weight": torch.zeros(300, 16)})
    path = tmp_path / "gemma_3_tiny_hf.safetensors"
    save_file(file, str(path))
    _gemma_matches(path, cfg, want)


def test_place_counts_the_quantized_buffers(monkeypatch):
    """A QuantLinear keeps its weight as buffers: place(auto) sizes the model by parameters and buffers, so a model
    whose buffers do not fit the free memory is spread (accelerate), not moved whole onto the GPU."""
    from rulztrainer import quant as Q

    lin = Q.QuantLinear(Q.quantize_weight(torch.randn(64, 32), "int8"), None)
    assert not list(lin.parameters())
    assert L.module_bytes(lin) == sum(b.numel() * b.element_size() for b in lin.buffers()) >= 64 * 32

    moved = []

    class Big(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Parameter(torch.empty(2 ** 20, device="meta"))  # 4 MB of parameters
            self.register_buffer("qdata", torch.empty(6 * 2 ** 30, dtype=torch.int8, device="meta"))  # 6 GB

        def to(self, *a, **k):
            moved.append(a)
            return self

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (4 * 2 ** 30, 8 * 2 ** 30))
    import accelerate

    spread = []
    monkeypatch.setattr(accelerate, "infer_auto_device_map", lambda m, **k: {"": "cpu"})
    monkeypatch.setattr(accelerate, "dispatch_model", lambda m, device_map: spread.append(device_map) or m)
    L.place(Big(), "auto")
    assert spread and not moved  # 6 GB does not fit 4 GB free (the parameters alone would have)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (16 * 2 ** 30, 24 * 2 ** 30))
    L.place(Big(), "auto")
    assert moved == [("cuda:0",)]


def test_a_distilled_sampling_model_is_refused_up_front():
    a = archs.arch_by_name("ltx2")
    assert a.distilled_sample_model("C:/m/ltx-2.3-22b-distilled.safetensors")
    assert not a.distilled_sample_model("C:/m/ltx-2.3-22b-distilled-lora-384.safetensors")
    assert not a.distilled_sample_model("C:/distilled_models/ltx-2.3-22b-dev.safetensors")  # the file's name decides
    with pytest.raises(ValueError, match="turbo_lora auto"):
        TrainConfig(model_arch="ltx2", sample_model_path="C:/m/ltx-2.3-22b-distilled.safetensors").validate()
    TrainConfig(model_arch="ltx2", sample_model_path="C:/m/ltx-2.3-22b-dev-fp8.safetensors").validate()  # allowed


def _write(path, tensors, metadata=None):
    save_file(tensors, str(path), metadata=metadata)
    return path


def test_comfy_quantized_ltx_files_are_refused(tmp_path):
    base = {"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": torch.zeros(4, 4, dtype=torch.int8),
            "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight_scale": torch.ones(()),
            "model.diffusion_model.prompt_adaln_single.linear.weight": torch.zeros(2, 2),
            "model.diffusion_model.patchify_proj.weight": torch.zeros(2, 2)}
    convrot = _write(tmp_path / "ltx-2.3-22b-dev_int8_convrot.safetensors", {
        **base, "model.diffusion_model.transformer_blocks.0.attn1.to_q.comfy_quant":
            _comfy_quant({"format": "int8_tensorwise", "convrot": True})})
    assert "int8_tensorwise (ConvRot)" in L.file_problem(convrot, all_in_one=False)
    with pytest.raises(ValueError, match="ComfyUI-quantized"):
        L.read_prefixed(convrot, (lsf.PREFIX,))
    fp8 = {k: v for k, v in base.items() if "to_q" not in k}
    q, s = _fp8(torch.randn(4, 4))
    fp8.update({"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": q,
                "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight_scale": s,
                "model.diffusion_model.transformer_blocks.0.attn1.to_q.comfy_quant":
                    _comfy_quant({"format": "float8_e4m3fn"})})
    ok = _write(tmp_path / "ltx-2.3-22b-dev-fp8-comfy.safetensors", fp8)
    assert L.file_problem(ok, all_in_one=False) is None  # scaled fp8 reads as weight x scale
    two = _write(tmp_path / "ltx-2.3-two-level.safetensors", {
        **fp8, "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight_scale_2": torch.ones(())})
    with pytest.raises(ValueError, match="two-level"):
        L.read_prefixed(two, (lsf.PREFIX,))


@pytest.mark.parametrize("layout", ["tensor", "row", "row1"])
def test_weight_scale_per_tensor_and_per_row(tmp_path, layout):
    """A 4x4 weight, where a per-row scale broadcast over the columns would pass unnoticed by its shape."""
    g = torch.Generator().manual_seed(0)
    w = torch.randn(4, 4, generator=g)
    q = w.to(torch.float8_e4m3fn)
    scale = {"tensor": torch.tensor(0.5), "row": torch.tensor([1.0, 2.0, 3.0, 4.0]),
             "row1": torch.tensor([[1.0], [2.0], [3.0], [4.0]])}[layout]
    path = _write(tmp_path / "s.safetensors", {"vae.x.weight": q, "vae.x.weight_scale": scale,
                                               "vae.x.input_scale": torch.tensor(1.0)})
    got = L.read_prefixed(path, ("vae.",), torch.float32)
    rows = scale.reshape(-1, 1) if scale.numel() > 1 else scale
    assert set(got) == {"vae.x.weight"} and torch.equal(got["vae.x.weight"], q.float() * rows)
    if layout != "tensor":
        assert torch.equal(got["vae.x.weight"][1], q.float()[1] * 2.0)  # row 1 scaled by 2, every column
    bad = _write(tmp_path / "b.safetensors", {"vae.x.weight": q, "vae.x.weight_scale": torch.ones(2, 2)})
    with pytest.raises(ValueError, match="per row"):
        L.read_prefixed(bad, ("vae.",))


def test_tokenizer_with_a_tab_is_the_same_after_saving(tmp_path):
    """No "\\t" piece in the model: <0x09> becomes "\\t" (transformers' GemmaConverter), one id per token, so the
    tokenizer built here and the one saved and read back give the same ids and the same vocabulary size."""
    from transformers import AutoTokenizer

    tok = L.tokenizer_from_spiece(_spiece_blob())
    vocab = tok.get_vocab()
    assert len(vocab) == len(set(vocab.values())) and "\t" in vocab and "<0x09>" not in vocab
    tok.save_pretrained(str(tmp_path / "tok"))
    again = AutoTokenizer.from_pretrained(str(tmp_path / "tok"), local_files_only=True)
    text = "hello\tworld\t hello"
    assert tok(text).input_ids == again(text).input_ids and len(tok) == len(again)
    assert vocab["\t"] in tok(text).input_ids


def test_a_broken_sentencepiece_model_is_a_clear_error(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="sentencepiece model"):
        L.tokenizer_from_spiece(b"\xff\xff\xff\xff not a protobuf")
    monkeypatch.setattr(L, "SPIECE_MAX_BYTES", 16)
    with pytest.raises(ValueError, match="at most"):
        L.tokenizer_from_spiece(_spiece_blob())
    path = tmp_path / "g.safetensors"
    save_file({"spiece_model": torch.zeros(64, dtype=torch.uint8)}, str(path))
    with pytest.raises(ValueError, match="not a sentencepiece model"):
        L._spiece_bytes(path)


def _short_video(monkeypatch, decoded=20):
    """A video whose header says 48 frames at 24 fps, of which only `decoded` decode."""
    from PIL import Image

    from rulztrainer import clips

    monkeypatch.setattr(clips, "video_info", lambda p: (64, 64, 48, 24.0))

    def decode(path, need, transform=None):
        got = {i: Image.new("RGB", (64, 64), (i, i, i)) for i in need if i < decoded}
        return ({i: transform(im) if transform else im for i, im in got.items()},
                min(decoded, need[-1] + 1))

    monkeypatch.setattr(clips, "_decode", decode)
    return clips


def test_a_clip_with_sound_is_never_stretched(monkeypatch, tmp_path):
    """has_audio comes from the header's frame count; a video that decodes fewer frames would be read again with its
    frames spread (stretched) while its sound stays real time. With sound that raises, naming the file."""
    clips = _short_video(monkeypatch)
    path = tmp_path / "talk.mkv"
    assert len(clips.read_frames(path, 25, 24.0, "fps")) == 25  # silent: spread over what decodes, as before
    with pytest.raises(ValueError, match="talk.mkv.*re-encode"):
        clips.read_frames(path, 25, 24.0, "fps", exact=True)
    assert len(clips.read_frames(path, 9, 24.0, "fps", exact=True)) == 9  # frames 0-8 decode: real time, fine
    cfg = TrainConfig(model_arch="ltx2")
    assert D.load_clip_fit(path, 25, 64, 64, cfg, 24.0).shape == (3, 25, 64, 64)
    with pytest.raises(ValueError, match="talk.mkv"):
        D.load_clip_fit(path, 25, 64, 64, cfg, 24.0, sound=True)


def test_cache_latents_refuses_a_stretched_clip_with_sound(monkeypatch, tmp_path, vae):
    _short_video(monkeypatch)
    monkeypatch.setattr("rulztrainer.ltx2.audio.read_clip_audio",
                        lambda path, start, duration, sample_rate=16000: torch.zeros(2, round(duration * 16000)))
    cfg = TrainConfig(model_arch="ltx2", cache_dir=str(tmp_path / "cache"), train_frames=25)
    (tmp_path / "lat").mkdir()
    it = D.Item(image=tmp_path / "talk.mkv", caption="x", width=64, height=64,
                latent_path=tmp_path / "lat" / "a.safetensors", latent_flip_path=None, text_path=tmp_path / "t",
                frames=25, latent_frames=4, has_audio=True, audio_window=(0.0, 25 / 24), category="clip")
    with pytest.raises(ValueError, match="talk.mkv"):
        D.cache_latents([it], cfg, vae)
    assert not it.latent_path.exists()  # nothing cached: the bucket key and the cache stay as they were


def test_load_batch_reads_a_clip_s_cache_once(tmp_path, monkeypatch):
    cfg = TrainConfig(model_arch="ltx2", cache_dir=str(tmp_path / "cache"), caption_dropout=0.0)
    D.dropout_text_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    a = _item(tmp_path, "a", True)
    opened = []
    real = D.load_file
    monkeypatch.setattr(D, "load_file", lambda p, *k: opened.append(Path(p).name) or real(p, *k))
    assert D.load_batch([a], cfg, random.Random(0)).audio.shape == (1, 9, 128)
    assert opened.count(a.latent_path.name) == 1
