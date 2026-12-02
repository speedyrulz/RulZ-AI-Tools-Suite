"""LTX-2.5 as a trainer family (rulztrainer.ltx2.loading25, archs.Ltx25Arch), on the CPU with tiny synthetic models.

The real files are in a gated repo and their tensor names have not been read: the transformer is checked against
diffusers' own class built with the 2.5 flags (outputs and every key, also at the real size on the meta device), the
rest of the repo is a tiny folder written with diffusers' and transformers' own save_pretrained (all subfolders,
sharded), and the training step runs the real Trainer on a tiny 2.5 transformer. Nothing here is the real model.
"""
import builtins
import fnmatch
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rulztrainer import archs
from rulztrainer import capabilities as caps
from rulztrainer import dataset as D
from rulztrainer import lora as L
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig, family_named_in, family_run_defaults
from rulztrainer.ltx2 import loading as L23
from rulztrainer.ltx2 import loading25 as L25
from rulztrainer.ltx2 import single_file as lsf
from rulztrainer.ltx2.model import LtxTransformer
from rulztrainer.ltx2.sampler import DISTILLED_SIGMAS, audio_latent_frames, sample_sigmas

diffusers = pytest.importorskip("diffusers")
torch.set_num_threads(1)

from test_ltx2_arch import _spiece_blob, tiny_vae  # noqa: E402
from test_ltx2_model import inputs, reference  # noqa: E402
from test_ltx2_training import CALLS, TEXT, TinyVAE, _prepare, _run, _saved  # noqa: E402

REPO = "Lightricks/LTX-2.5-Diffusers"
LORA_FILE = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
TINY = dict(in_channels=16, out_channels=16, num_attention_heads=2, attention_head_dim=8, cross_attention_dim=16,
            audio_in_channels=8, audio_out_channels=8, audio_num_attention_heads=2, audio_attention_head_dim=4,
            audio_cross_attention_dim=8, num_layers=2, gated_attn=True, cross_attn_mod=True, audio_gated_attn=True,
            audio_cross_attn_mod=True, rope_type="split", use_prompt_embeddings=False, perturbed_attn=True,
            ff_bias=False, use_prompt_adaln_single=True, use_keyframes_abs_pos_embedding=True)
# the repo's transformer_full/config.json, as the model card gives it (read from the gated repo's files)
REAL_25 = json.loads("""{"activation_fn":"gelu-approximate","attention_bias":true,"attention_head_dim":128,
"attention_out_bias":true,"audio_attention_head_dim":64,"audio_cross_attention_dim":2048,"audio_cross_attn_mod":true,
"audio_ff_bias":true,"audio_gated_attn":true,"audio_hop_length":160,"audio_in_channels":128,
"audio_num_attention_heads":32,"audio_out_channels":128,"audio_patch_size":1,"audio_patch_size_t":1,
"audio_pos_embed_max_pos":20,"audio_sampling_rate":16000,"audio_scale_factor":4,"base_height":2048,"base_width":2048,
"caption_channels":3840,"causal_offset":1,"cross_attention_dim":4096,"cross_attn_mod":true,
"cross_attn_timestep_scale_multiplier":1000,"ff_bias":false,"gated_attn":true,"in_channels":128,
"norm_elementwise_affine":false,"norm_eps":1e-06,"num_attention_heads":32,"num_layers":48,"out_channels":128,
"patch_size":1,"patch_size_t":1,"perturbed_attn":true,"pos_embed_max_pos":20,"qk_norm":"rms_norm_across_heads",
"rope_double_precision":true,"rope_theta":10000.0,"rope_type":"split","timestep_scale_multiplier":1000,
"use_keyframes_abs_pos_embedding":true,"use_prompt_adaln_single":true,"use_prompt_embeddings":false,
"vae_scale_factors":[8,32,32]}""")
AUDIO_ONLY = re.compile(r"(^|\.)(audio_|av_ca_|video_to_audio_attn|audio_to_video_attn|scale_shift_table_a2v_ca_)")


def _perturb(model, seed=7):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():  # move every weight off its default (unit norms, zero biases, the zero keyframe embedding)
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)


def _ref(**over):
    from diffusers import LTX2VideoTransformer3DModel

    torch.manual_seed(3)
    ref = LTX2VideoTransformer3DModel(**{**TINY, **over}).eval()
    _perturb(ref)
    return ref


def _port(ref):
    model = LtxTransformer.from_config(dict(ref.config)).eval()
    model.load_state_dict({lsf.orig_name(k): v for k, v in ref.state_dict().items()}, strict=True)
    return model


@pytest.fixture(scope="module", params=["adaln", "static_prompt"])
def models(request):
    """diffusers' transformer with the 2.5 flags and our port of it (prompt AdaLN on, as the real config; and off, the
    flag's other setting)."""
    ref = _ref(use_prompt_adaln_single=request.param == "adaln")
    return ref, _port(ref)


# ---------------------------------------------------------------- the model


@pytest.mark.parametrize("frames,height,width,fps", [(3, 4, 5, 24.0), (1, 4, 4, 24.0), (2, 3, 7, 25.0)])
def test_parity_with_audio(models, frames, height, width, fps):
    ref, model = models
    video, audio, text, atext, mask, t = inputs(frames, height, width)
    with torch.no_grad():
        got_v, got_a = model(video, t, text, mask, audio=audio, audio_embeds=atext, fps=fps)
    want_v, want_a = reference(ref, video, audio, text, atext, mask, t, fps)
    assert (got_v - want_v).abs().max() < 1e-5 and (got_a - want_a).abs().max() < 1e-5


@pytest.mark.parametrize("frames,height,width", [(3, 4, 5), (1, 3, 3)])
def test_parity_without_audio(models, frames, height, width):
    """No sound: the video stream alone, equal to diffusers' video output with the cross-modal attention switched off."""
    ref, model = models
    video, audio, text, atext, mask, t = inputs(frames, height, width)
    with torch.no_grad():
        alone = model(video, t, text, mask)
    want, _ = reference(ref, video, audio, text, atext, mask, t, 24.0, isolate=True)
    assert alone.shape == video.shape and (alone - want).abs().max() < 1e-5


def test_the_static_prompt_table_differs_from_the_prompt_adaln(models):
    """use_prompt_adaln_single changes the parameters (no prompt AdaLN) and the forward (the table alone)."""
    ref, model = models
    has = "prompt_adaln_single.linear.weight" in model.state_dict()
    assert has == ref.config.use_prompt_adaln_single
    assert ("audio_prompt_adaln_single.linear.weight" in model.state_dict()) == has
    assert "transformer_blocks.0.prompt_scale_shift_table" in model.state_dict()


def test_keyframes_embedding_is_used_only_with_a_mask(models):
    ref, model = models
    video, audio, text, atext, mask, t = inputs(2, 3, 4)
    n = 2 * 3 * 4
    marker = (torch.rand(2, n, 1, generator=torch.Generator().manual_seed(1)) > 0.5).float()
    b, c, f, h, w = video.shape
    with torch.no_grad():
        plain, _ = model(video, t, text, mask, audio=audio, audio_embeds=atext)
        marked, _ = model(video, t, text, mask, audio=audio, audio_embeds=atext, keyframes_mask=marker)
        want, _ = ref(hidden_states=video.flatten(2).transpose(1, 2), audio_hidden_states=audio,
                      encoder_hidden_states=text, audio_encoder_hidden_states=atext, timestep=t, sigma=t,
                      encoder_attention_mask=mask.float(), audio_encoder_attention_mask=mask.float(), num_frames=f,
                      height=h, width=w, fps=24.0, audio_num_frames=audio.shape[1], use_cross_timestep=True,
                      video_keyframes_mask=marker, return_dict=False)
    want = want.reshape(b, f, h, w, c).permute(0, 4, 1, 2, 3)
    assert (marked - want).abs().max() < 1e-5
    assert (marked - plain).abs().max() > 1e-4  # the embedding matters
    assert model.keyframes_abs_pos_embedding.shape == (1, model.hidden_size)


def test_perturbed_attention_adds_no_parameter_and_changes_nothing():
    keys = {n: tuple(p.shape) for n, p in _ref().named_parameters()}
    plain = {n: tuple(p.shape) for n, p in _ref(perturbed_attn=False).named_parameters()}
    assert keys == plain
    video, audio, text, atext, mask, t = inputs(2, 3, 3)
    a, b = _ref(), _ref(perturbed_attn=False)
    b.load_state_dict(a.state_dict())
    assert torch.equal(reference(a, video, audio, text, atext, mask, t, 24.0)[0],
                       reference(b, video, audio, text, atext, mask, t, 24.0)[0])
    assert LtxTransformer.from_config(dict(a.config)).config["perturbed_attn"] is True


def test_video_feed_forward_has_no_bias_and_the_audio_one_does(models):
    _, model = models
    names = set(model.state_dict())
    assert "transformer_blocks.0.ff.net.0.proj.weight" in names and "transformer_blocks.0.ff.net.2.weight" in names
    assert "transformer_blocks.0.ff.net.0.proj.bias" not in names and "transformer_blocks.0.ff.net.2.bias" not in names
    assert "transformer_blocks.0.audio_ff.net.0.proj.bias" in names and "transformer_blocks.0.audio_ff.net.2.bias" in names


def test_no_audio_gradients_reach_the_video_stream_only():
    torch.manual_seed(3)
    model = _port(_ref()).train()
    video, audio, text, atext, mask, t = inputs(2, 3, 4)
    model(video, t, text, mask).square().mean().backward()
    for name, p in model.named_parameters():
        if AUDIO_ONLY.search(name) or name == "keyframes_abs_pos_embedding":
            assert p.grad is None, name
        else:
            assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("static", [False, True])
def test_every_key_of_the_real_size_config_is_covered(static):
    """diffusers' class built with the repo's real config on the meta device: every key and shape goes through
    orig_name onto the port, and back."""
    from diffusers import LTX2VideoTransformer3DModel

    # two blocks at the real widths: the keys of every block repeat, and 48 of them take minutes to build twice
    config = {**REAL_25, "use_prompt_adaln_single": not static, "num_layers": 2}
    with torch.device("meta"):
        ref = LTX2VideoTransformer3DModel.from_config(config)
        model = LtxTransformer.from_config(config)
    want = {lsf.orig_name(k): tuple(v.shape) for k, v in ref.state_dict().items()}
    got = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert got == want
    assert all(lsf.diffusers_name(k) in ref.state_dict() for k in want)
    assert got["keyframes_abs_pos_embedding"] == (1, 4096) and "transformer_blocks.1.ff.net.2.weight" in got
    assert "transformer_blocks.0.ff.net.0.proj.bias" not in got and "transformer_blocks.0.audio_ff.net.2.bias" in got
    assert model.config["frequencies_precision"] == "float64"
    assert model.config["positional_embedding_max_pos"] == [20, 2048, 2048]
    assert model.config["audio_positional_embedding_max_pos"] == [20]
    assert model.config["causal_temporal_positioning"] is True


@pytest.mark.parametrize("change", [dict(rope_type="interleaved"), dict(gated_attn=False), dict(cross_attn_mod=False),
                                    dict(use_prompt_embeddings=True), dict(qk_norm="rms_norm"),
                                    dict(norm_elementwise_affine=True), dict(patch_size=2), dict(causal_offset=3)])
def test_refuses_other_diffusers_configs(change):
    with pytest.raises(ValueError):
        with torch.device("meta"):
            LtxTransformer.from_config({**REAL_25, **change})


def test_the_23_config_still_builds_the_23_model():
    """from_config tells the two configs apart by their keys: the 2.3 metadata config (and its refusals) is as before."""
    fixture = json.loads((Path(__file__).parent / "fixtures" / "ltx23_headers.json").read_text(encoding="utf-8"))
    config = lsf.config_from_metadata(fixture["ltx-2.3-22b-dev.safetensors"])
    with torch.device("meta"):
        model = LtxTransformer.from_config(config)
    assert "transformer_blocks.0.ff.net.0.proj.bias" in model.state_dict()
    assert "keyframes_abs_pos_embedding" not in model.state_dict()
    with pytest.raises(ValueError):
        with torch.device("meta"):
            LtxTransformer.from_config({**config, "ff_bias": False})


# ---------------------------------------------------------------- registration


def test_names_detection_and_tables():
    assert family_named_in("Lightricks/LTX-2.5-Diffusers") == "ltx25"
    assert family_named_in(LORA_FILE) == "ltx25" and family_named_in("C:/m/ltx25_dev") == "ltx25"
    assert family_named_in("Lightricks/LTX-2.3") == "ltx2" and family_named_in("ltx-2.3-22b-dev.safetensors") == "ltx2"
    assert family_named_in("ltx-2-19b-dev.safetensors") == "ltx2"
    cfg = TrainConfig(model_arch="auto", model_source="hf", model_path=REPO)
    assert cfg.arch_name() == "ltx25" and cfg.family() == "ltx25"
    assert archs.arch_by_name("ltx25").label == "LTX-2.5" and "ltx25" in archs.ARCH_NAMES
    assert "ltx25" in caps.VIDEO_FAMILIES
    assert family_run_defaults("ltx25")["lora_rank"] == 32 and family_run_defaults("ltx25")["learning_rate"] == 1e-4
    from rulztrainer.config import ARCH_SAMPLE_DEFAULTS, ARCH_TURBO, MODEL_PRESETS, VIDEO_PRESET_FRAMES

    assert MODEL_PRESETS["LTX-2.5"] == REPO and ARCH_SAMPLE_DEFAULTS["ltx25"] == (8, 1.0)
    assert ARCH_TURBO["ltx25"]["repo"] == REPO and ARCH_TURBO["ltx25"]["file"] == LORA_FILE
    assert VIDEO_PRESET_FRAMES["ltx25"] == 49


def test_arch_settings_are_ltx2_s_with_its_own_tag():
    a, b = archs.arch_by_name("ltx25"), archs.arch_by_name("ltx2")
    assert a.latent_tag == "_ltx25vae" and a.latent_tag != b.latent_tag
    assert a.GROUPS == b.GROUPS and a.default_targets == b.default_targets and a.trains_audio and a.supports_video
    assert a.lora_format == "comfy_ab" and a.size_multiple == 32 and a.snap_frames(50) == 49
    assert a.audio_module("transformer_blocks.3.audio_attn2.to_k") and not a.audio_module("transformer_blocks.3.attn2.to_k")
    assert a._loading is L25 and b._loading is L23
    with torch.device("meta"):
        model = LtxTransformer.from_config(TINY)
    assert a.lora_module_names(model, list(a.GROUPS), None) == b.lora_module_names(model, list(b.GROUPS), None)
    assert a.reference_sigmas(100, torch.Generator().manual_seed(0), 3 * 16 * 24).shape == (100,)
    assert a.distilled_sample_model(f"C:/m/{REPO.split('/')[1]}/transformer")
    assert a.distilled_sample_model("C:/m/ltx-2.5-22b-distilled.safetensors")
    assert not a.distilled_sample_model("C:/m/" + LORA_FILE) and not a.distilled_sample_model(REPO)


def test_capabilities_and_validation_follow_ltx2():
    rules = caps.rules_for("ltx25")
    assert set(rules) == set(caps.rules_for("ltx2"))
    assert all("LTX-2.3" not in r.reason for r in rules.values())
    for key, value in (("region_weights", True), ("id_loss_weight", 0.3), ("attn_localize", True),
                       ("optimizer", "hull"), ("train_text_embedder", True), ("reward_steps", 10)):
        assert key in caps.violations("ltx25", {key: value}), key
    assert not caps.violations("ltx25", {"optimizer": "adamw", "train_frames": 49, "max_token_length": 512})
    base = dict(model_arch="ltx25", model_source="hf", model_path=REPO)
    with pytest.raises(ValueError, match="32 px"):
        TrainConfig(**base, region_weights=True).validate()
    cfg = TrainConfig(**base)
    cfg.validate()
    assert cfg.timestep_sampling == "reference"
    with pytest.raises(ValueError, match="audio_loss_weight"):
        TrainConfig(**base, audio_loss_weight=-1.0).validate()
    with pytest.raises(ValueError, match="distilled LTX-2.5"):
        TrainConfig(**base, sample_model_path="C:/m/ltx-2.5-22b-distilled.safetensors").validate()


def test_text_cache_path_is_its_own():
    kw = dict(model_arch="ltx25", model_source="hf", model_path=REPO)
    a = D.text_cache_path(TrainConfig(**kw, max_token_length=512), "x")
    b = D.text_cache_path(TrainConfig(**kw, max_token_length=1024), "x")
    assert a == b and a.name.endswith("_1024_ltx25_wo.safetensors")
    assert a != D.text_cache_path(TrainConfig(model_arch="ltx2", max_token_length=1024), "x")


def test_planned_downloads_are_the_distilled_lora_only():
    from rulztrainer.comfy_files import planned_downloads

    cfg = TrainConfig(model_arch="ltx25", model_source="hf", model_path=REPO)
    assert planned_downloads(cfg) == [("turbo_lora", REPO, LORA_FILE)]
    assert planned_downloads(TrainConfig(model_arch="ltx25", model_source="hf", model_path=REPO, turbo_lora="")) == []
    with pytest.raises(ValueError, match="model_source hf"):
        planned_downloads(TrainConfig(model_arch="ltx25", model_source="files"))


def test_checkrun_cases():
    from rulztrainer.checkrun import CASES

    cases = {c.name: c for c in CASES}
    assert cases["ltx25_stills"].families == cases["ltx25_clips_audio"].families == ("ltx25",)
    assert cases["ltx25_clips_audio"].overrides["train_frames"] == 9
    assert "ltx25_stills" not in {c.name for c in CASES if "ltx2" in c.families}


def test_the_render_and_run_plan_know_the_family():
    from rulztrainer import remoterender as RR
    from rulztrainer import runplan as RP

    assert RR.FAMILY_DIRS["ltx25"] == "ltx2" and RR.FAMILY_EXTRA_DIRS["ltx25"] == RR.FAMILY_EXTRA_DIRS["ltx2"]
    shapes25 = RP.target_shapes("ltx25", ("q", "ffn_up_gate"))
    shapes23 = RP.target_shapes("ltx2", ("q", "ffn_up_gate"))
    assert shapes25 and shapes25 == shapes23  # a bias-free feed-forward has the same shapes


# ---------------------------------------------------------------- licence and the single-file refusals


def test_lora_metadata_names_the_licence():
    meta = archs.arch_by_name("ltx25").lora_metadata()
    assert meta["modelspec.architecture"] == "ltx25"
    assert meta["license"] == "LTX-2.x Community License Agreement"
    assert meta["license_link"] == "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x"
    note = meta["license_notice"]
    assert "\n" not in note and "in writing" in note and "10 million" in note and "paid licence" in note
    assert set(meta) == {"modelspec.architecture", "license", "license_link", "license_notice"}
    assert "license_notice" not in archs.arch_by_name("ltx2").lora_metadata()


@pytest.mark.parametrize("model_source,model_path", [("files", REPO), ("hf", "Lightricks/LTX-2.5"),
                                                     ("hf", "C:/m/ltx-2.5-22b-dev.safetensors"),
                                                     ("hf", "ltx-2.5-22b-dev-transformer-bf16.safetensors")])
def test_single_files_and_the_split_pack_are_refused(tmp_path, model_source, model_path):
    cfg = TrainConfig(model_arch="ltx25", model_source=model_source, model_path=model_path, models_dir=str(tmp_path))
    arch = archs.arch_by_name("ltx25")
    for call in (lambda: cfg.validate(), lambda: arch.resolve_for_config(cfg),
                 lambda: arch.get_transformer(cfg, None), lambda: arch.get_vae(cfg, None)):
        with pytest.raises(ValueError, match="model_source hf with Lightricks/LTX-2.5-Diffusers"):
            call()
    with pytest.raises(ValueError, match="single files are not supported yet"):
        arch.load_any_transformer(str(tmp_path / "x.safetensors"), "cpu")


def test_the_23_loader_points_a_25_file_to_the_diffusers_repo():
    dev = json.loads((Path(__file__).parent / "fixtures" / "ltx23_headers.json").read_text(encoding="utf-8"))
    entry = dev["ltx-2.3-22b-dev.safetensors"]
    problem = lsf.ltx_family_problem("ltx-2.5-dev.safetensors", entry["tensors"], {"model_version": "2.5.0"})
    assert "ltx25" in problem and REPO in problem


def test_download_patterns_fetch_only_what_a_run_reads():
    wanted = ["transformer_full/config.json", "transformer_full/diffusion_pytorch_model-00001-of-00004.safetensors",
              "connectors/config.json", "vae/config.json", "audio_vae/diffusion_pytorch_model.safetensors",
              "vocoder/config.json", "text_encoder/model-00001-of-00005.safetensors", "tokenizer/tokenizer.json",
              "model_index.json"]
    never = ["transformer/config.json", "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
             "diffusion_decoder/config.json", "latent_upsampler/x.safetensors", "temporal_latent_upsampler/x.json",
             "duration_head/x.safetensors", "prompt_enhancer/model.safetensors", "processor/config.json", LORA_FILE]
    for name in wanted:
        assert any(fnmatch.fnmatch(name, p) for p in L25.HF_PATTERNS), name
    for name in never:
        assert not any(fnmatch.fnmatch(name, p) for p in L25.HF_PATTERNS), name
    assert [p for p in L25.SAMPLE_PATTERNS if fnmatch.fnmatch("vae/config.json", p)] == []


def test_a_download_uses_the_patterns_and_a_gated_repo_gives_the_login_message(tmp_path, monkeypatch):
    import huggingface_hub

    seen = {}

    class Gated(Exception):  # what a gated repo's refusal looks like to is_gated_error: a 401
        response = SimpleNamespace(status_code=401)

    def fake(repo, **kw):
        seen.update(kw, repo=repo)
        raise Gated("401 gated")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    with pytest.raises(PermissionError, match="hf auth login") as e:
        L25.resolve_model_dir(REPO, str(tmp_path))
    assert REPO in str(e.value) and "gated" in str(e.value)
    assert seen["allow_patterns"] == L25.HF_PATTERNS and seen["repo"] == REPO
    with pytest.raises(PermissionError):
        L25.resolve_model_dir(REPO, str(tmp_path), L25.SAMPLE_PATTERNS)
    assert seen["allow_patterns"] == L25.SAMPLE_PATTERNS


def test_repo_of_ignores_another_family_s_default_path(tmp_path):
    assert L25.repo_of(TrainConfig(model_arch="ltx25", model_source="hf")) == REPO  # the MOSS default path
    assert L25.repo_of(TrainConfig(model_arch="ltx25", model_source="hf", model_path=str(tmp_path))) == str(tmp_path)
    assert L25.repo_of(TrainConfig(model_arch="ltx25", model_source="hf", model_path="Someone/LTX-2.5-fork")) \
        == "Someone/LTX-2.5-fork"


# ---------------------------------------------------------------- a tiny diffusers folder, every subfolder


def _gemma4_pair():
    from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration

    text = dict(vocab_size=300, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=1, head_dim=8, global_head_dim=8)
    torch.manual_seed(0)
    return Gemma4UnifiedForConditionalGeneration(Gemma4UnifiedConfig(text_config=text, vision_config=None,
                                                                    audio_config=None)).eval()


def _connectors():
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

    torch.manual_seed(1)
    return LTX2TextConnectors(caption_channels=16, text_proj_in_factor=3, video_connector_num_attention_heads=2,
                              video_connector_attention_head_dim=8, video_connector_num_layers=1,
                              video_gated_attn=True, audio_connector_num_attention_heads=2,
                              audio_connector_attention_head_dim=4, audio_connector_num_layers=1,
                              audio_gated_attn=True, rope_type="split", per_modality_projections=True,
                              proj_bias=True, video_hidden_dim=16, audio_hidden_dim=8).eval()


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """A tiny LTX-2.5-Diffusers: transformer_full/ and a distilled transformer/ (sharded), connectors/, vae/,
    audio_vae/, vocoder/, text_encoder/ (Gemma 4 Unified, sharded) and tokenizer/."""
    root = tmp_path_factory.mktemp("LTX-2.5-Diffusers")
    ref = _ref()
    ref.save_pretrained(root / "transformer_full", max_shard_size="20KB")
    _ref(use_prompt_adaln_single=False).save_pretrained(root / "transformer", max_shard_size="20KB")
    vae = tiny_vae()
    vae.video.save_pretrained(root / "vae")
    vae.audio.save_pretrained(root / "audio_vae")
    vae.vocoder.save_pretrained(root / "vocoder")
    connectors = _connectors()
    connectors.save_pretrained(root / "connectors")
    gemma = _gemma4_pair()
    gemma.save_pretrained(root / "text_encoder", max_shard_size="20KB")
    L23.tokenizer_from_spiece(_spiece_blob()).save_pretrained(str(root / "tokenizer"))
    (root / "model_index.json").write_text(json.dumps({"_class_name": "LTX2Pipeline"}), encoding="utf-8")
    return SimpleNamespace(root=root, ref=ref, vae=vae, connectors=connectors, gemma=gemma)


def _cfg(repo, **over):
    kw = dict(model_arch="ltx25", model_source="hf", model_path=str(repo.root), device="cpu",
              models_dir=str(repo.root.parent / "models"), text_encoder_device="cpu", text_encoder_quant="none",
              transformer_quant="none")
    return TrainConfig(**{**kw, **over})


def test_the_folder_is_sharded_and_holds_every_subfolder(repo):
    names = {p.name for p in repo.root.iterdir()}
    assert {"transformer_full", "transformer", "connectors", "vae", "audio_vae", "vocoder", "text_encoder", "tokenizer",
            "model_index.json"} <= names
    assert len(list((repo.root / "transformer_full").glob("diffusion_pytorch_model-*.safetensors"))) > 1
    assert len(list((repo.root / "text_encoder").glob("model-*.safetensors"))) > 1


def test_the_transformer_loads_from_transformer_full(repo):
    arch = archs.arch_by_name("ltx25")
    cfg = _cfg(repo)
    model_dir = arch.resolve_for_config(cfg)
    assert model_dir == repo.root.resolve()
    model = arch.get_transformer(cfg, model_dir, "cpu")
    assert isinstance(model, LtxTransformer) and not any(p.requires_grad for p in model.parameters())
    assert model.config["ff_bias"] is False and model.config["perturbed_attn"] is True
    assert next(model.parameters()).dtype == torch.bfloat16
    ref_state = {lsf.orig_name(k): v for k, v in repo.ref.state_dict().items()}
    assert set(model.state_dict()) == set(ref_state)
    for k, v in model.state_dict().items():
        assert torch.equal(v, ref_state[k].to(torch.bfloat16)), k
    exact = L25.load_transformer_dir(repo.root / "transformer_full", "cpu", "none", dtype=torch.float32)
    video, audio, text, atext, mask, t = inputs(2, 3, 4)
    with torch.no_grad():
        got_v, got_a = exact(video, t, text, mask, audio=audio, audio_embeds=atext)
    want_v, want_a = reference(repo.ref, video, audio, text, atext, mask, t, 24.0)
    assert (got_v - want_v).abs().max() < 1e-5 and (got_a - want_a).abs().max() < 1e-5


def test_the_distilled_transformer_is_refused_everywhere(repo):
    arch = archs.arch_by_name("ltx25")
    distilled = repo.root / "transformer"
    for call in (lambda: L25.load_transformer_dir(distilled, "cpu"), lambda: arch.load_any_transformer(str(distilled), "cpu"),
                 lambda: L25.resolve_model_dir(str(distilled)),
                 lambda: arch.get_transformer(_cfg(repo, model_path=str(distilled)), None, "cpu")):
        with pytest.raises(ValueError, match="distilled LTX-2.5 transformer.*not trainable"):
            call()
    with pytest.raises(ValueError, match="distilled LTX-2.5 transformer"):  # a folder named distilled
        L25.load_transformer_dir(distilled.parent / "ltx-2.5-distilled", "cpu")
    only = repo.root.parent / "only_distilled"
    (only / "transformer").mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="holds the distilled transformer/ only"):
        L25.resolve_model_dir(str(only))
    with pytest.raises(ValueError, match="distilled LTX-2.5 model"):
        TrainConfig(model_arch="ltx25", model_source="hf", model_path=REPO,
                    sample_model_path=str(distilled) + "/ltx-2.5-distilled.safetensors").validate()


def test_a_sampling_model_loads_from_a_repo_folder_or_a_transformer_folder(repo):
    arch = archs.arch_by_name("ltx25")
    a = arch.load_any_transformer(str(repo.root), "cpu", "none")
    b = arch.load_any_transformer(str(repo.root / "transformer_full"), "cpu", "none")
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_the_vae_audio_vae_and_vocoder_load_with_diffusers(repo):
    arch = archs.arch_by_name("ltx25")
    vae = arch.get_vae(_cfg(repo), repo.root)
    assert isinstance(vae, L23.LtxVae) and vae.audio is not None and vae.vocoder is not None
    assert not any(p.requires_grad for p in vae.parameters())
    frames = torch.rand(1, 3, 9, 64, 96) * 2 - 1
    got, want = arch.encode_video(vae, frames), L23.encode_video(repo.vae, frames)
    assert got.shape == (1, 16, 2, 2, 3) and torch.allclose(got, want, atol=1e-5)
    wave = torch.randn(2, 16000)
    lat = arch.encode_audio(vae, wave, 25)
    assert lat.shape == (25, 128) and torch.allclose(lat, L23.encode_audio(repo.vae, wave, 25), atol=1e-5)
    assert arch.decode_audio(vae, lat).shape[0] == 2
    assert arch.decode_video(vae, got).shape[1] == 3
    with pytest.raises(FileNotFoundError, match="no vae/"):
        L25.load_vae_dir(repo.root / "transformer_full")


def test_prompts_are_encoded_as_diffusers_does_for_gemma_4_unified(repo):
    """Gemma 4 Unified's text layers (read from the sharded folder) and the connectors give what the pipeline gives:
    left-padded 1024 tokens, every hidden state stacked (48 + 1: text_proj_in_factor), the video connector's output
    then the audio one's, cached as [1024, 4096 + 2048] (here [1024, 16 + 8])."""
    arch = archs.arch_by_name("ltx25")
    cfg = _cfg(repo)
    te, tok = arch.get_text_encoder(cfg, repo.root)
    assert tok.padding_side == "left"
    assert type(te.gemma).__name__ == "Gemma4UnifiedTextModel" and not any(p.requires_grad for p in te.parameters())
    rows = arch.encode_prompts(te, tok, ["hello world", " hello "], 512)
    assert [tuple(r.shape) for r in rows] == [(1024, 24), (1024, 24)] and rows[0].dtype == torch.bfloat16
    ids = tok(["hello world"], padding="max_length", max_length=1024, return_tensors="pt")
    with torch.no_grad():  # the pipeline's way, on the whole Gemma 4 Unified model
        hidden = repo.gemma(input_ids=ids.input_ids, attention_mask=ids.attention_mask, output_hidden_states=True)
        assert len(hidden.hidden_states) == repo.connectors.config.text_proj_in_factor == 3
        stacked = torch.stack(hidden.hidden_states, dim=-1).flatten(2, 3)
        v, a, m = repo.connectors(stacked, ids.attention_mask)
    assert bool(m.bool().all())
    assert torch.allclose(rows[0][:, :16].float(), v[0], atol=5e-2) and torch.allclose(rows[0][:, 16:].float(), a[0],
                                                                                         atol=5e-2)
    assert arch.pad_embeds(rows)[0].shape == (2, 1024, 24)
    assert arch.encode_prompt(te, tok, "hello world", 512).shape == (1024, 24)
    assert arch.prompt_tokens(tok, "hello world")[2:] == (0, 3)


def test_the_text_layers_alone_are_read_from_the_shards(repo):
    state = L25.read_text_state(repo.root / "text_encoder", torch.float32)
    assert "embed_tokens.weight" in state and "layers.0.self_attn.q_proj.weight" in state
    assert not any(k.startswith(("model.", "embed_vision", "embed_audio", "lm_head")) for k in state)
    config = L25.gemma4_text_config(repo.root / "text_encoder")
    assert config.num_hidden_layers == 2 and config.hidden_size == 16
    model = L25.build_gemma4(dict(state), config, "none")
    ids = torch.randint(0, 300, (1, 7))
    with torch.no_grad():
        a = repo.gemma.model.language_model(input_ids=ids, output_hidden_states=True).hidden_states
        b = model.float()(input_ids=ids, output_hidden_states=True).hidden_states
    assert len(a) == len(b) == 3 and all(torch.allclose(x, y, atol=5e-2, rtol=5e-2)
                                                          for x, y in zip(a, b))  # (the model holds bf16)
    wrong = dict(state)
    wrong["embed_tokens.weight"] = torch.zeros(5, 16)
    with pytest.raises(ValueError, match="token table"):
        L25.build_gemma4(wrong, config, "none")


def test_a_text_encoder_whose_layers_do_not_fit_the_connectors_is_refused(repo, tmp_path):
    import shutil

    arch = archs.arch_by_name("ltx25")
    bad = tmp_path / "bad"
    for name in ("text_encoder", "tokenizer", "connectors"):
        shutil.copytree(repo.root / name, bad / name)
    cfg_file = bad / "text_encoder" / "config.json"  # a Gemma 4 with one layer more than the connectors read
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    data["text_config"].update(num_hidden_layers=3, layer_types=["sliding_attention", "sliding_attention",
                                                                  "full_attention"])
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="3 stacked hidden states.*3 layers"):
        arch.get_text_encoder(_cfg(repo, model_path=str(bad)), bad)


def test_an_old_transformers_names_the_version_needed(repo, monkeypatch):
    real = builtins.__import__

    def fake(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "transformers" and fromlist and "Gemma4UnifiedConfig" in fromlist:
            raise ImportError("cannot import name 'Gemma4UnifiedConfig'")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match=r"Gemma 4 Unified.*transformers 5\.14\.1 or later"):
        archs.arch_by_name("ltx25").get_text_encoder(_cfg(repo), repo.root)


def test_the_tokenizer_folder_can_be_set(repo, tmp_path):
    cfg = _cfg(repo, tokenizer_path=str(repo.root))  # a folder holding tokenizer/
    assert L25.load_tokenizer(cfg, None)("hello world").input_ids == L25.load_tokenizer(_cfg(repo), repo.root)(
        "hello world").input_ids
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        L25.load_tokenizer(_cfg(repo), tmp_path)


# ---------------------------------------------------------------- LoRA names, the distilled LoRA and the sampler


def _tiny25(dtype=torch.float32):
    torch.manual_seed(0)
    return LtxTransformer.from_config(TINY).to(dtype)


def _lora_file(path, names, style):
    """A tiny LoRA over `names` (the port's module names) in the original style (`diffusion_model.<orig>`) or
    diffusers' (`transformer.<diffusers name>`, with .alpha tensors)."""
    model = _tiny25()
    g = torch.Generator().manual_seed(11)
    tensors = {}
    for n in names:
        lin = model.get_submodule(n)
        stem = "diffusion_model." + n if style == "original" else "transformer." + lsf.diffusers_name(n)
        tensors[f"{stem}.lora_A.weight"] = torch.randn(3, lin.in_features, generator=g)
        tensors[f"{stem}.lora_B.weight"] = torch.randn(lin.out_features, 3, generator=g)
        tensors[f"{stem}.alpha"] = torch.tensor(3.0)
    save_file(tensors, str(path))
    return path


MODULES = ["transformer_blocks.0.attn1.to_q", "transformer_blocks.1.audio_attn2.to_out.0",
           "transformer_blocks.0.ff.net.0.proj", "transformer_blocks.1.audio_to_video_attn.to_k",
           "patchify_proj", "adaln_single.linear", "av_ca_a2v_gate_adaln_single.linear"]


def test_the_distilled_lora_loads_with_diffusers_or_original_names(tmp_path):
    arch = archs.arch_by_name("ltx25")
    assert lsf.diffusers_name("patchify_proj") == "proj_in" and lsf.diffusers_name("adaln_single.linear") == "time_embed.linear"
    got = {}
    for style in ("original", "diffusers"):
        path = _lora_file(tmp_path / f"{style}.safetensors", MODULES, style)
        model = _tiny25()
        n = L.attach_extra_lora(model, str(path), 1.0, rename=arch.lora_module_name)
        assert n == len(MODULES), style
        got[style] = {m: model.get_submodule(m).extras for m in MODULES}
    for m in MODULES:
        (kind_a, a1, b1, s1), = got["original"][m]
        (kind_b, a2, b2, s2), = got["diffusers"][m]
        assert kind_a == kind_b == "lora" and torch.equal(a1, a2) and torch.equal(b1, b2) and s1 == s2
    other = _tiny25()  # without the rename a diffusers-named file misses the modules that are named differently
    assert L.attach_extra_lora(other, str(tmp_path / "diffusers.safetensors"), 1.0) < len(MODULES)
    # PEFT's wrapper prefix and the bare diffusers names resolve too
    assert arch.lora_module_name("base_model.model.transformer.proj_in") == "patchify_proj"
    assert arch.lora_module_name("time_embed.linear") == "adaln_single.linear"
    assert arch.lora_module_name("transformer_blocks.3.attn1.norm_q") == "transformer_blocks.3.attn1.q_norm"


def test_the_lora_changes_the_sample_only_when_switched_on(tmp_path):
    arch = archs.arch_by_name("ltx25")
    path = _lora_file(tmp_path / "d.safetensors", MODULES[:4], "diffusers")
    model = _tiny25().eval()
    video, audio, text, atext, mask, t = inputs(2, 3, 3)
    with torch.no_grad():
        base = model(video, t, text, mask, audio=audio, audio_embeds=atext)[0]
        L.attach_extra_lora(model, str(path), 1.0, rename=arch.lora_module_name)
        off = model(video, t, text, mask, audio=audio, audio_embeds=atext)[0]
        L.set_extras_enabled(model, True)
        on = model(video, t, text, mask, audio=audio, audio_embeds=atext)[0]
    assert torch.equal(base, off) and (on - base).abs().max() > 1e-3


def test_the_sampler_uses_diffusers_distilled_sigmas_at_cfg_1(tmp_path):
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES

    arch = archs.arch_by_name("ltx25")
    assert DISTILLED_SIGMAS == [*DISTILLED_SIGMA_VALUES, 0.0]
    model = _tiny25(torch.bfloat16).eval()
    assert not sample_sigmas(model, 8, 64, 64).tolist() == DISTILLED_SIGMAS  # the dev schedule without the LoRA
    model.turbo_lora_attached = True
    assert arch.sample_sigmas(model, 30, 64, 64, 1.0).tolist() == pytest.approx(DISTILLED_SIGMAS)
    path = _lora_file(tmp_path / "d.safetensors", MODULES[:4], "diffusers")
    L.attach_extra_lora(model, str(path), 1.0, rename=arch.lora_module_name)
    L.set_extras_enabled(model, True)
    calls = []
    real = model.forward

    def spy(*a, **k):
        calls.append(k.get("audio") is not None)
        return real(*a, **k)

    model.forward = spy
    emb = torch.randn(1, 6, TEXT)
    mask = torch.ones(1, 6, dtype=torch.bool)
    video, audio = arch.sample(model, emb, mask, emb, mask, width=64, height=64, steps=30, cfg=1.0, seed=1,
                               device="cpu", frames=9, fps=24.0, with_audio=True)
    assert video.shape == (1, 16, 2, 2, 2) and audio.shape == (1, audio_latent_frames(8 / 24 + 1 / 24), 8)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    assert calls == [True] * 8  # 8 distilled steps, one call each: CFG 1 has no unconditional pass
    still = arch.sample(model, emb, mask, emb, mask, width=64, height=64, steps=30, cfg=1.0, seed=1, device="cpu")
    assert still.shape == (1, 16, 2, 2) and calls[8:] == [False] * 8


# ---------------------------------------------------------------- the trainer on the tiny 2.5 model


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """test_ltx2_training's rig on LTX-2.5: a tiny 2.5 transformer, clips a.mp4 (with sound) and b.mp4 (silent) and a
    picture c.png, the caches written ahead."""
    from PIL import Image

    arch = archs.arch_by_name("ltx25")
    for name, fn in (("resolve_for_config", lambda c: tmp_path),
                     ("get_transformer", lambda c, d, device=None: _tiny25(torch.bfloat16)),
                     ("get_vae", lambda c, d: TinyVAE()),
                     ("sample", lambda *a, **k: torch.zeros(1, 16, 2, 2)),
                     ("decode_latents", lambda v, lat: torch.zeros(1, 3, 64, 64))):
        monkeypatch.setattr(arch, name, fn)
    monkeypatch.setattr("rulztrainer.comfy_files.resolve_downloads", lambda c, progress=None: c)
    monkeypatch.setattr(T, "detect_arch", lambda c, d: arch)
    monkeypatch.setattr(T.Trainer, "_save_history", lambda self, state="running": None)
    monkeypatch.setattr("rulztrainer.clips.video_info", lambda p: (64, 64, 48, 24.0))
    monkeypatch.setattr(D, "has_audio_stream", lambda p: Path(p).stem == "a")
    real_forward = LtxTransformer.forward

    def forward(self, *a, **k):
        if torch.is_grad_enabled():
            CALLS.append(k.get("audio") is not None)
        return real_forward(self, *a, **k)

    monkeypatch.setattr(LtxTransformer, "forward", forward)
    CALLS.clear()

    def make(names, **over):
        root = tmp_path / "set"
        root.mkdir(exist_ok=True)
        for n in names:
            path = root / n
            if path.suffix == ".png":
                Image.new("RGB", (64, 64), (90, 90, 90)).save(path)
            else:
                path.write_bytes(b"not decoded: the caches are written ahead")
            (root / f"{path.stem}.txt").write_text(f"a clip number {path.stem}", encoding="utf-8")
        cfg = TrainConfig(**{**dict(dataset_dir=str(root), output_dir=str(tmp_path / "out"), job_name="job",
                                    device="cpu", model_arch="ltx25", model_source="hf", model_path=REPO,
                                    resolution=64, video_resolution=64, min_bucket_side=32, steps=4, save_every=0,
                                    sample_every=0, lora_rank=2, lora_alpha=2.0, optimizer="adamw", weight_decay=0.1,
                                    learning_rate=1e-3, warmup_steps=0, compile_model=False, caption_dropout=0.0,
                                    save_state=False, train_frames=9, batch_size=1), **over})
        _prepare(cfg)
        return cfg

    return make


def _audio_b(state):
    arch = archs.arch_by_name("ltx25")
    return {k: v for k, v in state.items() if k.endswith(".lora_B.weight")
            and arch.audio_module(k[len("diffusion_model."):])}


def test_a_run_with_sound_trains_the_audio_lora_and_saves_the_licence(rig):
    cfg = rig(["a.mp4"])
    assert cfg.family() == "ltx25"
    tr = _run(cfg)
    st = json.loads((Path(cfg.output_dir) / "job" / "status.json").read_text(encoding="utf-8"))
    assert st["stage"] == "finished" and st["step"] == 4 and all(v == v for v in st["losses"])
    assert CALLS and all(CALLS)  # the sound ran through the 2.5 model
    assert tr.arch.name == "ltx25"
    state, meta = _saved(cfg)
    assert any(float(v.abs().max()) > 0.0 for v in _audio_b(state).values())
    assert meta["modelspec.architecture"] == "ltx25"
    assert meta["license"] == "LTX-2.x Community License Agreement"
    assert meta["license_link"].endswith("LICENSE-2_x") and "paid licence" in meta["license_notice"]
    assert "model_version" not in meta
    for key in state:  # the port's original names: diffusion_model.<module>
        assert key.startswith("diffusion_model.transformer_blocks.") and key.endswith((".lora_A.weight", ".lora_B.weight"))


def test_a_silent_run_keeps_the_audio_layers_off_the_step(rig):
    cfg = rig(["b.mp4", "c.png"])
    tr = _run(cfg)
    assert CALLS and not any(CALLS)
    assert tr.audio_gradless_names and all(archs.arch_by_name("ltx25").audio_module(n) for n in tr.audio_gradless_names)
    state, _ = _saved(cfg)
    assert all(float(v.abs().max()) == 0.0 for v in _audio_b(state).values())


def test_the_saved_lora_loads_back_into_the_2_5_model(rig, tmp_path):
    cfg = rig(["a.mp4"], lora_targets=list(archs.arch_by_name("ltx25").target_groups))
    _run(cfg)
    path = Path(cfg.output_dir) / cfg.job_name / f"{cfg.job_name}.safetensors"
    model = _tiny25()
    n = L.attach_extra_lora(model, str(path), 1.0, rename=archs.arch_by_name("ltx25").lora_module_name)
    with safe_open(str(path), "pt") as f:
        stems = {k.rsplit(".lora_", 1)[0] for k in f.keys()}
    assert n == len(stems) > 0


def test_check_linears_refuses_a_missing_bias_a_wrong_shape_and_a_missing_weight():
    """A folder whose names were guessed wrong must not load a bias-free or misshapen layer silently."""
    with torch.device("meta"):
        m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2, bias=False))
    good = {"0.weight": torch.zeros(3, 4), "0.bias": torch.zeros(3), "1.weight": torch.zeros(2, 3)}
    L25.check_linears(m, dict(good), "x")
    for bad in ({k: v for k, v in good.items() if k != "0.bias"},
                {**good, "1.bias": torch.zeros(2)},
                {**good, "0.weight": torch.zeros(4, 4)},
                {k: v for k, v in good.items() if k != "1.weight"}):
        with pytest.raises(ValueError, match="do not match the config"):
            L25.check_linears(m, bad, "x")


def test_a_download_without_its_tokenizer_is_fetched_again(tmp_path, monkeypatch):
    """Every model folder complete but tokenizer/ missing (an interrupted download): snapshot_download runs again."""
    repo = "Lightricks/LTX-2.5-Diffusers"
    local = tmp_path / repo.replace("/", "__")
    for d in L25.TRAIN_PARTS:
        (local / d).mkdir(parents=True)
    monkeypatch.setattr(L25, "component_ready", lambda folder: True)
    calls = []
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append(k))
    try:
        L25.resolve_model_dir(repo, str(tmp_path))
    except Exception:  # noqa: BLE001 - what follows the download is not under test
        pass
    assert calls, "a missing tokenizer must trigger the download"
    calls.clear()
    (local / "tokenizer").mkdir()
    for f in ("tokenizer.json", "tokenizer_config.json"):
        (local / "tokenizer" / f).write_text("{}", encoding="utf-8")
    assert L25.resolve_model_dir(repo, str(tmp_path)) == local.resolve()
    assert not calls


# ---------------------------------------------------------------- review fixes


def test_ltx2_names_with_a_digit_after_the_2_stay_ltx23_and_25_names_stay_25():
    for name in ("ltx2_512.safetensors", "ltx-2-500steps.safetensors", "ltx2_5000.safetensors",
                 "C:/m/ltx-2-512-dev.safetensors", "ltx-2.3-22b-dev.safetensors", "Lightricks/LTX-2.3"):
        assert family_named_in(name) == "ltx2", name
    for name in ("Lightricks/LTX-2.5-Diffusers", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors", "ltx25",
                 "ltx2_5", "ltx-2.5", "C:/m/ltx25_dev", "LTX 2 5 base", "ltx-2-5-diffusers"):
        assert family_named_in(name) == "ltx25", name


def _index_folder(tmp_path, shard_name):
    folder = tmp_path / "text_encoder"
    folder.mkdir()
    (tmp_path / "secret.safetensors").write_bytes(b"x")
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": shard_name}}), encoding="utf-8")
    return folder


@pytest.mark.parametrize("kind", ["parent", "absolute"])
def test_a_shard_name_outside_the_folder_is_refused(tmp_path, kind):
    from rulztrainer.moss import loading as moss_loading

    name = "../secret.safetensors" if kind == "parent" else str((tmp_path / "secret.safetensors").resolve())
    folder = _index_folder(tmp_path, name)
    with pytest.raises(ValueError, match="outside this folder"):
        L25.read_text_state(folder)
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": name}}), encoding="utf-8")
    with pytest.raises(ValueError, match="outside this folder"):
        moss_loading._read_sharded(folder, "diffusion_pytorch_model")


def test_a_valid_shard_name_is_unchanged(tmp_path):
    from rulztrainer.moss import loading as moss_loading

    folder = tmp_path / "t"
    (folder / "sub").mkdir(parents=True)
    assert moss_loading.shard_path(folder, "model-00001-of-00002.safetensors") == folder / "model-00001-of-00002.safetensors"
    assert moss_loading.shard_path(folder, "sub/../m.safetensors") == folder / "sub/../m.safetensors"
    assert moss_loading.shard_path(folder, "sub/m.safetensors").parent == folder / "sub"


def test_a_pickled_bin_is_never_loaded_for_the_vae_or_the_connectors(repo, tmp_path):
    import shutil

    only_bin = tmp_path / "bin_only"
    for d in ("vae", "audio_vae", "vocoder", "connectors"):
        shutil.copytree(repo.root / d, only_bin / d)
        for f in (only_bin / d).glob("*.safetensors"):
            with safe_open(str(f), "pt") as sf_:
                state = {k: sf_.get_tensor(k) for k in sf_.keys()}
            f.unlink()
            torch.save(state, only_bin / d / "diffusion_pytorch_model.bin")
    with pytest.raises(OSError, match="safetensors"):
        L25.load_vae_dir(only_bin)
    with pytest.raises(OSError, match="safetensors"):
        L25.load_connectors_dir(only_bin)
    assert L25.SAFE_LOAD == dict(use_safetensors=True, local_files_only=True)


def _detect(folder, **over):
    cfg = TrainConfig(**{**dict(model_arch="auto", model_source="hf", model_path="someone/mirror"), **over})
    return archs.detect_arch(cfg, folder).name


def test_detect_arch_finds_a_25_folder_by_its_transformer_full(repo, tmp_path):
    import shutil

    folder = tmp_path / "my_mirror"
    for d in ("transformer_full", "transformer"):
        (folder / d).mkdir(parents=True)
        shutil.copy(repo.root / d / "config.json", folder / d / "config.json")
    assert _detect(folder) == "ltx25"
    # by the pipeline index when the transformer's own flags are the defaults
    plain = json.loads((folder / "transformer_full" / "config.json").read_text(encoding="utf-8"))
    for k in ("ff_bias", "use_prompt_adaln_single", "use_keyframes_abs_pos_embedding", "perturbed_attn"):
        plain.pop(k, None)
    (folder / "transformer_full" / "config.json").write_text(json.dumps(plain), encoding="utf-8")
    assert _detect(folder) != "ltx25"
    (folder / "model_index.json").write_text(json.dumps({"text_encoder": ["transformers",
                                                                         "Gemma4UnifiedForConditionalGeneration"]}),
                                             encoding="utf-8")
    assert _detect(folder) == "ltx25"
    # an explicit other model_arch is a conflict, as for the other families
    with pytest.raises(ValueError, match="model_arch"):
        _detect(folder, model_arch="moss_image")
    # no other family's folder changes: a transformer/ alone of the LTX-2 class is not detected as 2.5
    other = tmp_path / "other"
    (other / "transformer").mkdir(parents=True)
    shutil.copy(repo.root / "transformer" / "config.json", other / "transformer" / "config.json")
    assert _detect(other) != "ltx25"


def test_check_folder_reads_the_resolved_name(repo, monkeypatch):
    monkeypatch.chdir(repo.root / "transformer")
    with pytest.raises(ValueError, match="distilled LTX-2.5 transformer"):
        L25.check_folder(Path("."))


def test_ltx23_and_ltx25_never_share_a_text_cache(tmp_path):
    """Both cache [1024, 4096 + 2048] features, so a Gemma 3 cache read for Gemma 4 would raise no shape error: the
    path itself must differ by family for the same caption."""
    a = TrainConfig(model_arch="ltx2", cache_dir=str(tmp_path))
    b = TrainConfig(model_arch="ltx25", cache_dir=str(tmp_path))
    pa, pb = D.text_cache_path(a, "a woman sings by a lake"), D.text_cache_path(b, "a woman sings by a lake")
    assert pa != pb
    assert pa.name.endswith("_ltx2_wo.safetensors") and pb.name.endswith("_ltx25_wo.safetensors")


def test_ready_needs_the_weights_file_diffusers_names(repo, tmp_path):
    import shutil

    folder = tmp_path / "copy"
    shutil.copytree(repo.root, folder)
    assert L25.missing_parts(folder) == []
    vae = folder / "vae"
    (vae / "diffusion_pytorch_model.safetensors").rename(vae / "other_name.safetensors")
    assert L25.missing_parts(folder) == ["vae"]
