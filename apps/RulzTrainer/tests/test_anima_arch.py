"""Anima as a trainer family (stage B and C): arch detection from the released files' headers, the LoRA layers and their
kohya file, the text cache's tag and the sampling model's own cache, the block-count and adapter refusals, the config's
refusals, the Wizard's recipe, the memory plan and the downloads. CPU only, no real weights, no network."""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import capabilities as caps  # noqa: E402
from rulztrainer import comfy_files as CF  # noqa: E402
from rulztrainer import config as C  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer.anima import loading as AL  # noqa: E402
from rulztrainer.anima import model as AM  # noqa: E402
from rulztrainer.anima import sampler as AS  # noqa: E402
from rulztrainer.archs import (AnimaArch, arch_by_name, arch_from_transformer_file, detect_arch,  # noqa: E402
                               guess_arch_name)
from rulztrainer.dataset import text_cache_path  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
TINY = dict(model_channels=48, num_blocks=2, num_heads=2, crossattn_emb_channels=16, adaln_lora_dim=8, max_img_h=64,
            max_img_w=64, max_frames=8, adapter_source_dim=12, adapter_model_dim=16, adapter_heads=2, adapter_layers=1,
            adapter_vocab=40)
PER_BLOCK = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj",
             "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2")
REPO = "circlestone-labs/Anima"


def tiny(seed=0):
    torch.manual_seed(seed)
    m = AM.AnimaTransformer(**TINY)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return m.eval()


def write_dit(path, model, prefix="net."):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({prefix + k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()},
              str(path))
    return path


def header_file(tmp_path, name):
    """A file with the real tensor names of a released DiT (one element each)."""
    header = json.loads((FIX / "anima" / f"{name}_header.json").read_text(encoding="utf-8"))["tensors"]
    path = tmp_path / f"{name}.safetensors"
    save_file({k: torch.zeros(1, dtype=torch.bfloat16) for k in header}, str(path))
    return path


def files_cfg(tmp_path, dit, **kw):
    return C.TrainConfig(model_source="files", transformer_file=str(dit), job_name="t", model_arch="anima",
                         output_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"), **kw)


# ---------------------------------------------------------------- the family and its detection


@pytest.mark.parametrize("name", ["anima_base_v1.0", "anima_turbo_v1.2", "anima_29b_preview_v1"])
def test_the_released_files_are_the_anima_family(tmp_path, name):
    path = header_file(tmp_path, name)  # (the prefix is net. for Base, model.diffusion_model. for Turbo and 2.9B)
    assert arch_from_transformer_file(str(path)) == "anima"
    cfg = C.TrainConfig(model_source="files", transformer_file=str(path))
    assert guess_arch_name(cfg) == "anima"
    assert isinstance(detect_arch(cfg, None), AnimaArch)
    assert cfg.family() == "anima"


def test_a_file_that_is_not_anima_stays_what_it_was(tmp_path):
    path = tmp_path / "plain.safetensors"
    save_file({"blocks.0.attn.q.weight": torch.zeros(2, 2)}, str(path))
    assert arch_from_transformer_file(str(path)) is None


def test_names_that_say_anima():
    for name in ("circlestone-labs/Anima", "anima-base-v1.0.safetensors", "Gazingstars123/Anima-2.9B",
                 "circlestone-labs/Anima-Turbo", "split_files/diffusion_models/anima-turbo-v1.2.safetensors"):
        assert C.family_named_in(name) == "anima", name
    for name in ("animagine-xl-3.1.safetensors", "animal.safetensors", "krea/Krea-2-Raw"):
        assert C.family_named_in(name) != "anima", name
    assert C.MODEL_PRESETS["Anima"] == REPO and C.MODEL_PRESETS["Anima-2.9B"] == "Gazingstars123/Anima-2.9B"
    assert C.TrainConfig(model_path=REPO).arch_name() == "anima"
    assert "anima" in C.ARCH_NAMES and C.ARCH_DEFAULT_TARGETS["anima"] == C._CORE_TARGETS


def test_arch_attributes():
    arch = arch_by_name("anima")
    assert arch.label == "Anima" and arch.lora_format == "kohya" and arch.n_blocks == 28
    assert arch.latent_tag == arch_by_name("krea2").latent_tag == "_qwenvae"  # the same VAE: the caches are shared
    assert arch.size_multiple == 16 and arch.max_text_tokens == 512 and arch.empty_prompt == ""
    assert (arch.default_sample_steps, arch.default_sample_cfg) == (20, 4.5) == C.ARCH_FULL_SAMPLE["anima"]
    assert arch.default_negative == ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, "
                                     "jpeg artifacts, chromatic aberration")
    assert arch.distilled_sample_model("anima-turbo-v1.2.safetensors")
    assert arch.distilled_sample_model("circlestone-labs/Anima-Turbo")
    assert arch.distilled_sample_model("C:\\models\\anima-turbo-v1.2b.safetensors")
    assert not arch.distilled_sample_model("anima-base-v1.0.safetensors")
    assert not arch.distilled_sample_model("C:\\turbo models\\anima-base-v1.0.safetensors")
    sig = arch.sample_sigmas(tiny(), 10, 1024, 1024, 5.0)  # the model's shift 3, not the trainer's sample_shift
    assert torch.allclose(sig, AS.anima_sigmas(10, 3.0)) and float(sig[0]) == 1.0 and float(sig[-1]) == 0.0
    meta = arch.lora_metadata()
    assert meta["modelspec.architecture"] == "anima" and "Non-Commercial" in meta["license"]
    assert arch.param_group_of("blocks.3.self_attn.q_proj") == "attn"
    assert arch.param_group_of("blocks.3.cross_attn.output_proj") == "attn"
    assert arch.param_group_of("blocks.3.mlp.layer1") == "mlp"
    assert arch.param_group_of("blocks.3.adaln_modulation_mlp.1") == "other"


def test_reference_sigmas_are_logit_normal_and_unshifted():
    sig = arch_by_name("anima").reference_sigmas(200000, torch.Generator().manual_seed(2), 0)
    assert sig.shape == (200000,) and bool(((sig > 0) & (sig < 1)).all())
    assert abs(float(sig.mean()) - 0.5) < 0.005  # sigmoid(N(0, 1)): centred, not pushed to the noisy end by a shift
    assert abs(float(torch.logit(sig.clamp(1e-6, 1 - 1e-6)).std()) - 1.0) < 0.01


# ---------------------------------------------------------------- LoRA layers and the kohya file


def test_lora_layers_are_the_blocks_ten_linears_and_never_the_adapter():
    arch, model = arch_by_name("anima"), tiny()
    names = arch.lora_module_names(model, arch.default_targets, None)
    assert sorted(names) == sorted(f"blocks.{i}.{m}" for i in range(2) for m in PER_BLOCK)
    assert not any("llm_adapter" in n for n in names)
    assert all(n + ".weight" in model.state_dict() for n in names)
    assert arch.lora_module_names(model, arch.default_targets, [1]) == [f"blocks.1.{m}" for m in PER_BLOCK]
    every = arch.lora_module_names(model, ["q", "k", "v", "o", "ffn_up_gate", "ffn_down", "modulation", "embed"], None)
    assert not any("llm_adapter" in n for n in every)  # (no target group reaches it)
    assert "blocks.0.adaln_modulation_self_attn.1" in every and "final_layer.linear" in every
    assert "x_embedder.proj.1" in every and "t_embedder.1.linear_1" in every
    assert "blocks.0.adaln_modulation_mlp.2" not in arch.lora_module_names(model, arch.default_targets, None)
    assert not any(n.startswith(("x_embedder", "t_embedder", "final_layer")) for n in names)
    assert arch.lora_module_names(model, ["q"], None, include_text_embedder=True) == [
        "blocks.0.self_attn.q_proj", "blocks.0.cross_attn.q_proj", "blocks.1.self_attn.q_proj",
        "blocks.1.cross_attn.q_proj"]  # (the text projection is the adapter: nothing is added)


def injected(model):
    arch = arch_by_name("anima")
    names = arch.lora_module_names(model, arch.default_targets, None)
    layers = L.inject_lora(model, 2, 3, arch.default_targets, names=names)
    for layer in layers.values():
        with torch.no_grad():
            layer.lora_down.weight.copy_(torch.randn_like(layer.lora_down.weight))
            layer.lora_up.weight.copy_(torch.randn_like(layer.lora_up.weight))
    return layers


def test_kohya_file_round_trip_with_the_blocks_names(tmp_path):
    layers = injected(tiny())
    path = tmp_path / "anima_lora.safetensors"
    L.save_lora(layers, path, metadata=arch_by_name("anima").lora_metadata(), dtype=torch.float32, fmt="kohya")
    state = load_file(str(path))
    expected = {f"lora_unet_blocks_{i}_{m.replace('.', '_')}{s}" for i in range(2) for m in PER_BLOCK
                for s in (".lora_down.weight", ".lora_up.weight", ".alpha")}
    assert set(state) == expected  # lora_unet_blocks_0_self_attn_q_proj...: ComfyUI maps them to diffusion_model.blocks.0
    assert not any("llm_adapter" in k for k in state)
    assert L.file_format(path) == "kohya"
    assert L.read_metadata(path)["modelspec.architecture"] == "anima"
    fresh = injected(tiny())
    assert L.load_lora_weights(fresh, path) == len(layers)
    for name, layer in layers.items():
        torch.testing.assert_close(fresh[name].lora_down.weight, layer.lora_down.weight)
        torch.testing.assert_close(fresh[name].lora_up.weight, layer.lora_up.weight)
        assert fresh[name].alpha == 3


def test_a_kohya_file_attaches_as_a_sampling_lora_on_the_blocks_names(tmp_path):
    layers = injected(tiny())
    path = tmp_path / "anima_lora.safetensors"
    L.save_lora(layers, path, dtype=torch.float32, fmt="kohya")
    model = tiny()
    assert L.attach_extra_lora(model, str(path), 1.0) == len(layers)
    hidden = torch.randn(1, 64, 3, 4)
    ctx = torch.randn(1, 7, 16)
    with torch.no_grad():
        plain = tiny()(hidden, 500.0, ctx)
        L.set_extras_enabled(model, True)
        assert not torch.allclose(model(hidden, 500.0, ctx), plain)  # the file's LoRA acts
        L.set_extras_enabled(model, False)
        assert torch.allclose(model(hidden, 500.0, ctx), plain)


def test_other_models_kohya_names_are_not_taken_for_anima(tmp_path):
    """A model without kohya_plain_names (or unet.) maps no kohya keys: Klein's rename hook still does its own."""
    model = torch.nn.Module()
    model.add_module("blocks", torch.nn.ModuleList([torch.nn.Linear(4, 4)]))
    assert L._kohya_name_map(model) == {}
    model.kohya_plain_names = True
    assert L._kohya_name_map(model) == {"blocks_0": "blocks.0"}


# ---------------------------------------------------------------- the text cache and the sampling model's own


def test_text_cache_is_tagged_by_the_adapter_not_the_prefix(tmp_path):
    base, other = tiny(0), tiny(1)
    other.llm_adapter.load_state_dict(tiny(2).llm_adapter.state_dict())  # another adapter, as Turbo has
    a = write_dit(tmp_path / "anima-base-v1.0.safetensors", base)
    a_copy = write_dit(tmp_path / "copy.safetensors", base, "model.diffusion_model.")  # the same bytes, Turbo's prefix
    b = write_dit(tmp_path / "anima-turbo-v1.2.safetensors", other, "model.diffusion_model.")
    pa, pa2, pb = (text_cache_path(files_cfg(tmp_path, p), "a cat") for p in (a, a_copy, b))
    assert pa == pa2 and pa != pb
    assert pa.name.endswith(f"_512_anima_wo_{AL.asf.adapter_fingerprint(a)}.safetensors")
    assert text_cache_path(files_cfg(tmp_path, a), "a cat", ) .name.split("_")[1] == "512"
    cfg = files_cfg(tmp_path, a, max_token_length=77)
    assert "_512_" in text_cache_path(cfg, "a cat").name  # the DiT's 512 rows whatever max_token_length says


def test_a_dit_that_is_not_there_gets_a_tag_no_fingerprint_can_equal(tmp_path):
    cfg = C.TrainConfig(model_path=REPO, models_dir=str(tmp_path / "none"), cache_dir=str(tmp_path / "cache"))
    tag = AL.text_cache_tag(cfg)
    assert tag.startswith("_r") and len(tag) == 13 and tag == AL.text_cache_tag(cfg)  # deterministic
    assert text_cache_path(cfg, "x").name.endswith(f"_anima_wo{tag}.safetensors")
    assert AL.text_cache_tag(C.TrainConfig(model_path="Gazingstars123/Anima-2.9B",
                                           models_dir=str(tmp_path / "none"))) != tag


def test_a_local_copy_of_the_repo_is_read_for_its_adapter(tmp_path):
    dit = write_dit(tmp_path / "models" / "circlestone-labs__Anima" / "split_files" / "diffusion_models"
                    / "anima-base-v1.0.safetensors", tiny())
    cfg = C.TrainConfig(model_path=REPO, models_dir=str(tmp_path / "models"))
    assert AL.local_transformer_path(cfg) == dit
    assert AL.text_cache_tag(cfg) == "_" + AL.asf.adapter_fingerprint(dit)


def test_sampling_text_cfg_swaps_the_transformer_file_only_with_a_sample_model(tmp_path):
    other = tiny(1)
    other.llm_adapter.load_state_dict(tiny(2).llm_adapter.state_dict())
    base = write_dit(tmp_path / "anima-base-v1.0.safetensors", tiny(0))
    turbo = write_dit(tmp_path / "anima-turbo-v1.2.safetensors", other, "model.diffusion_model.")
    arch = arch_by_name("anima")
    cfg = files_cfg(tmp_path, base)
    assert arch.sampling_text_cfg(cfg) is cfg  # no sample model: nothing changes
    cfg_t = files_cfg(tmp_path, base, sample_model_path=str(turbo))
    swapped = arch.sampling_text_cfg(cfg_t)
    assert swapped is not cfg_t and swapped.transformer_file == str(turbo) and swapped.model_source == "files"
    assert cfg_t.transformer_file == str(base)  # (the training config is untouched)
    assert text_cache_path(swapped, "a cat") != text_cache_path(cfg_t, "a cat")
    assert text_cache_path(swapped, "a cat").parent == text_cache_path(cfg_t, "a cat").parent
    same = arch.sampling_text_cfg(files_cfg(tmp_path, base, sample_model_path=str(base)))
    assert text_cache_path(same, "a cat") == text_cache_path(cfg, "a cat")  # the same adapter: the same cache
    unknown = arch.sampling_text_cfg(files_cfg(tmp_path, base, sample_model_path="circlestone-labs/Anima-Turbo"))
    assert text_cache_path(unknown, "a cat") != text_cache_path(cfg, "a cat")  # (not downloaded yet: never Base's)
    assert arch_by_name("krea2").sampling_text_cfg(cfg_t) is cfg_t  # (every other family: the config itself)


def test_sampling_text_cfg_keeps_a_repo_runs_text_encoder(tmp_path):
    # a repo-mode run reads the text encoder from the repo copy: a file name left over from an earlier files-mode setup
    # must not become the Turbo pass's encoder
    cfg = C.TrainConfig(model_source="hf", model_path=REPO, model_arch="anima", models_dir=str(tmp_path / "models"),
                        text_encoder_file=str(tmp_path / "old_qwen.safetensors"), vae_file=str(tmp_path / "old_vae.st"),
                        sample_model_path=str(tmp_path / "anima-turbo-v1.2.safetensors"))
    s = arch_by_name("anima").sampling_text_cfg(cfg)
    assert s.model_source == "files" and s.text_encoder_file == "" and s.vae_file == ""
    assert cfg.text_encoder_file.endswith("old_qwen.safetensors")  # (the training config is untouched)
    files = files_cfg(tmp_path, tmp_path / "base.safetensors", text_encoder_file="qwen.safetensors",
                      sample_model_path=str(tmp_path / "anima-turbo-v1.2.safetensors"))
    assert arch_by_name("anima").sampling_text_cfg(files).text_encoder_file == "qwen.safetensors"  # files mode: kept


def test_the_render_helper_fetches_the_dits_before_naming_the_embeds(monkeypatch, tmp_path):
    # before the DiT is here the cache tag is a stand-in; the Renderer reads the fingerprint's name once it has loaded
    # the model, so the helper downloads the DiT files first (the run's and a named Turbo)
    from rulztrainer import renderhelper

    calls = []
    monkeypatch.setattr(AL, "resolve_for_config", lambda cfg: calls.append(("model", cfg.model_path)))
    monkeypatch.setattr(AL, "_download", lambda repo, f, label: calls.append(("dl", repo, f)))
    monkeypatch.setattr(AL, "sampling_transformer_file", lambda p, d="models": None)
    cfg = C.TrainConfig(model_path=REPO, model_arch="anima", models_dir=str(tmp_path / "models"),
                        sample_model_path="circlestone-labs/Anima-Turbo")
    renderhelper.fetch_text_cache_inputs(cfg.to_dict())
    assert calls == [("model", REPO), ("dl", REPO, "split_files/diffusion_models/anima-turbo-v1.2.safetensors")]
    calls.clear()
    dit = write_dit(tmp_path / "models" / "circlestone-labs__Anima" / "split_files" / "diffusion_models"
                    / "anima-base-v1.0.safetensors", tiny())
    renderhelper.fetch_text_cache_inputs({**cfg.to_dict(), "sample_model_path": ""})
    assert calls == [] and AL.local_transformer_path(cfg) == dit  # already here: nothing fetched
    renderhelper.fetch_text_cache_inputs(C.TrainConfig(model_arch="krea2", model_path="x/y").to_dict())  # others: no-op
    assert calls == []


def test_hf_mode_does_not_read_a_leftover_transformer_file(tmp_path):
    # model_source hf reads the repo; a transformer_file left from a files-mode setup names neither the blocks nor the tag
    left = C.TrainConfig(model_source="hf", model_path=REPO, model_arch="anima", models_dir=str(tmp_path / "m"),
                         transformer_file="Anima-2.9B-preview-v1.safetensors")
    assert AL.model_name_of_config(left) == REPO and AL.block_count_of_config(left) == 28
    assert AL.text_cache_tag(left) == AL.text_cache_tag(C.TrainConfig(model_source="hf", model_path=REPO,
                                                                       models_dir=str(tmp_path / "m")))
    left.sample_model_path = "circlestone-labs/Anima-Turbo"
    left.validate_anima()  # Base + Turbo: not refused for the leftover 2.9B name
    big = C.TrainConfig(model_source="hf", model_path="Gazingstars123/Anima-2.9B", model_arch="anima",
                        models_dir=str(tmp_path / "m"), transformer_file="anima-base-v1.0.safetensors",
                        sample_model_path="circlestone-labs/Anima-Turbo")
    with pytest.raises(ValueError, match="28 blocks"):
        big.validate_anima()  # 2.9B + Turbo: refused, whatever the leftover name says


def test_a_sampling_model_must_be_a_file_a_folder_or_a_named_release(tmp_path):
    cfg = files_cfg(tmp_path, tmp_path / "anima-base-v1.0.safetensors", sample_model_path="someone/custom-anima-turbo")
    with pytest.raises(ValueError, match="named release"):
        cfg.validate_anima()
    files_cfg(tmp_path, tmp_path / "x.safetensors", sample_model_path="/workspace/anima-turbo.safetensors").validate_anima()


def test_an_fp8_sampling_model_is_refused_before_the_run(tmp_path):
    fp8 = tmp_path / "anima-turbo-fp8.safetensors"
    save_file({"net.blocks.0.self_attn.q_proj.weight": torch.zeros(2, 2).to(torch.float8_e4m3fn)}, str(fp8))
    with pytest.raises(ValueError, match="fp8"):
        files_cfg(tmp_path, tmp_path / "x.safetensors", sample_model_path=str(fp8)).validate_anima()


def test_turbo_as_the_training_model_downloads_from_animas_repo(monkeypatch, tmp_path):
    import huggingface_hub

    got = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, f, local_dir: got.append((repo, f)))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("no Anima-Turbo repo"))
    AL.resolve_model_dir("circlestone-labs/Anima-Turbo", str(tmp_path))
    assert (REPO, "split_files/diffusion_models/anima-turbo-v1.2.safetensors") in got
    assert {r for r, _ in got} == {REPO}


def test_a_named_sampling_model_is_found_in_the_models_folder(tmp_path):
    dit = write_dit(tmp_path / "circlestone-labs__Anima" / "split_files" / "diffusion_models"
                    / "anima-base-v1.0.safetensors", tiny())
    assert AL.sampling_transformer_file("circlestone-labs/Anima", str(tmp_path)) == dit


def test_kohya_loading_keeps_sdxls_names_and_a_mixed_files_comfy_layers(tmp_path):
    lin = torch.nn.Linear(4, 4)
    inj = {"unet.down.0.proj": L.LoRALinear(lin, rank=2, alpha=2), "te1.q": L.LoRALinear(torch.nn.Linear(4, 4), 2, 2)}
    f = tmp_path / "mixed.safetensors"
    w = {"lora_unet_down_0_proj.lora_down.weight": torch.ones(2, 4), "lora_unet_down_0_proj.lora_up.weight": torch.ones(4, 2),
         "lora_unet_down_0_proj.alpha": torch.tensor(2.0)}
    save_file(w, str(f))
    assert L.load_lora_weights(inj, f) == 1  # SDXL: the unet. layer only, as before (te1.q has no lora_unet_ name)
    plain = {"blocks.0.q": L.LoRALinear(torch.nn.Linear(4, 4), 2, 2), "blocks.1.q": L.LoRALinear(torch.nn.Linear(4, 4), 2, 2)}
    g = tmp_path / "both.safetensors"
    save_file({"lora_unet_blocks_0_q.lora_down.weight": torch.ones(2, 4), "lora_unet_blocks_0_q.lora_up.weight": torch.ones(4, 2),
               f"{L.COMFY_PREFIX}blocks.1.q.lora_down.weight": torch.ones(2, 4),
               f"{L.COMFY_PREFIX}blocks.1.q.lora_up.weight": torch.ones(4, 2)}, str(g))
    assert L.load_lora_weights(plain, g) == 2  # the kohya layer and the ComfyUI-named one


def test_renders_read_the_sampling_models_cache(tmp_path):
    """load_text_embeds (samples, probes, reward and self-training renders) and the render helper read the cache of the
    adapter that renders; the training captions' paths keep the training model's."""
    from rulztrainer import renderhelper
    from rulztrainer.trainer import load_text_embeds

    other = tiny(1)
    other.llm_adapter.load_state_dict(tiny(2).llm_adapter.state_dict())
    base = write_dit(tmp_path / "anima-base-v1.0.safetensors", tiny(0))
    turbo = write_dit(tmp_path / "anima-turbo-v1.2.safetensors", other, "model.diffusion_model.")
    cfg = files_cfg(tmp_path, base, sample_model_path=str(turbo))
    arch = arch_by_name("anima")
    for tag, c in (("train", cfg), ("render", arch.sampling_text_cfg(cfg))):
        path = text_cache_path(c, "a cat")
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"embeds": torch.full((3, 4), 1.0 if tag == "train" else 2.0)}, str(path))
    assert float(load_text_embeds(cfg, "a cat").mean()) == 2.0
    assert float(load_text_embeds(files_cfg(tmp_path, base), "a cat").mean()) == 1.0
    assert renderhelper.local_embed_path(cfg.to_dict(), "a cat") == text_cache_path(arch.sampling_text_cfg(cfg), "a cat")


# ---------------------------------------------------------------- block count and adapter refusals


def kohya_file(tmp_path, keys, name="lora.safetensors"):
    path = tmp_path / name
    tensors = {}
    for key in keys:
        tensors[f"{key}.lora_down.weight"] = torch.zeros(1, 2)
        tensors[f"{key}.lora_up.weight"] = torch.zeros(2, 1)
        tensors[f"{key}.alpha"] = torch.tensor(1.0)
    save_file(tensors, str(path))
    return path


def test_a_lora_with_more_blocks_than_the_model_is_refused(tmp_path):
    arch = arch_by_name("anima")
    forty = kohya_file(tmp_path, [f"lora_unet_blocks_{i}_self_attn_q_proj" for i in range(40)], "forty.safetensors")
    ok = kohya_file(tmp_path, [f"lora_unet_blocks_{i}_self_attn_q_proj" for i in range(28)], "ok.safetensors")
    model = type("M", (), {"blocks": [object()] * 28})()
    with pytest.raises(ValueError, match=r"block 39.*28 blocks.*Anima 2\.9B.*load it on that model"):
        arch.check_lora_file(forty, model=model)
    arch.check_lora_file(ok, model=model)
    arch.check_lora_file(forty, model=type("M", (), {"blocks": [object()] * 40})())  # (the 2.9B takes it)
    comfy = kohya_file(tmp_path, [f"diffusion_model.blocks.{i}.mlp.layer1" for i in (0, 33)], "comfy.safetensors")
    with pytest.raises(ValueError, match="block 33"):
        arch.check_lora_file(comfy, model=model)
    # without a model: the config's own DiT file, read from its header
    base = header_file(tmp_path, "anima_base_v1.0")
    big = header_file(tmp_path, "anima_29b_preview_v1")
    with pytest.raises(ValueError, match="block 39"):
        arch.check_lora_file(forty, cfg=files_cfg(tmp_path, base))
    arch.check_lora_file(forty, cfg=files_cfg(tmp_path, big))
    assert AL.block_count_of_config(files_cfg(tmp_path, big)) == 40
    assert AL.block_count_of_config(C.TrainConfig(model_path="Gazingstars123/Anima-2.9B",
                                                  models_dir=str(tmp_path / "none"))) == 40
    arch.check_lora_file(tmp_path / "missing.safetensors", model=model)  # (not a file: the loader says so)


def test_a_lora_on_the_llm_adapter_is_refused(tmp_path):
    arch = arch_by_name("anima")
    model = type("M", (), {"blocks": [object()] * 28})()
    for key in ("lora_unet_llm_adapter_blocks_0_self_attn_q_proj", "diffusion_model.llm_adapter.blocks.0.mlp.0"):
        path = kohya_file(tmp_path, ["lora_unet_blocks_0_self_attn_q_proj", key], "adapter.safetensors")
        with pytest.raises(ValueError, match="LLM adapter"):
            arch.check_lora_file(path, model=model)


def test_the_guards_run_where_a_lora_comes_in(tmp_path):
    """resume_from, the sampling LoRAs and the LoRA tester call check_lora_file before the file is read."""
    import inspect

    from rulztrainer import loratest, trainer
    assert "check_lora_file" in inspect.getsource(trainer.Trainer._load_resume_lora)
    assert "check_lora_file" in inspect.getsource(trainer.Trainer._attach_sampling_loras)
    assert "check_lora_file" in inspect.getsource(trainer.Trainer._soup_probe)
    assert "check_lora_file" in inspect.getsource(loratest.LocalRunner.use)
    assert "check_lora_file" in inspect.getsource(trainer.Trainer.load_state)  # (a training state, resume_state)


# ---------------------------------------------------------------- the config's refusals


def test_what_anima_refuses(tmp_path):
    dit = header_file(tmp_path, "anima_base_v1.0")
    cfg = files_cfg(tmp_path, dit)
    cfg.validate()  # a plain LoRA run passes
    assert {"finetune", "train_text_embedder", "text_encoder_quant", "network_type", "dora"} <= set(
        caps.unsupported_keys("anima"))
    for key, value, text in (("finetune", True, "not yet supported for Anima"),
                             ("network_type", "lokr", "plain lora_down / lora_up"),
                             ("dora", True, "keep DoRA off"),
                             ("train_text_embedder", True, "no text projection"),
                             ("text_encoder_quant", "int8", "stays fp32")):
        bad = files_cfg(tmp_path, dit, **{key: value})
        with pytest.raises(ValueError, match=text):
            bad.validate()
    files_cfg(tmp_path, dit, text_encoder_quant="none").validate()
    with pytest.raises(ValueError, match="LLM adapter is never a LoRA target"):
        files_cfg(tmp_path, dit, lora_targets=["q", "llm_adapter"]).validate()
    fp8 = tmp_path / "anima-fp8.safetensors"
    save_file({"net.llm_adapter.embed.weight": torch.zeros(2, 2), "net.x_embedder.proj.1.weight": torch.zeros(2, 2),
               "net.blocks.0.adaln_modulation_cross_attn.1.weight": torch.zeros(2, 2).to(torch.float8_e4m3fn)}, str(fp8))
    with pytest.raises(ValueError, match="fp8"):
        files_cfg(tmp_path, fp8).validate()


def test_a_turbo_sampling_model_cannot_carry_the_2_9b(tmp_path):
    base = header_file(tmp_path, "anima_base_v1.0")
    turbo = header_file(tmp_path, "anima_turbo_v1.2")
    big = header_file(tmp_path, "anima_29b_preview_v1")
    files_cfg(tmp_path, base, sample_model_path=str(turbo)).validate()  # 28 and 28
    files_cfg(tmp_path, big, sample_model_path=str(big)).validate()  # 2.9B previews on itself
    with pytest.raises(ValueError, match="Previews render on 2.9B itself"):
        files_cfg(tmp_path, big, sample_model_path=str(turbo)).validate()
    with pytest.raises(ValueError, match="28-block"):
        files_cfg(tmp_path, big, sample_model_path="circlestone-labs/Anima-Turbo").validate()  # (by name, not yet there)
    files_cfg(tmp_path, base, sample_model_path="circlestone-labs/Anima-Turbo").validate()
    with pytest.raises(ValueError, match="40 blocks"):
        files_cfg(tmp_path, base, sample_model_path="Gazingstars123/Anima-2.9B").validate()


# ---------------------------------------------------------------- the memory plan, downloads, run plan


def test_memory_rows_add_up_to_fizgigs_peaks():
    row = webui.MODEL_GB["anima"]
    for quant, peak in (("bf16", 8.9), ("int8", 7.3), ("nvfp4", 6.6)):  # Fizgig's measured peaks, 1 MP with previews
        assert round(row[quant] + webui.STEP_HEADROOM_GB, 1) == peak
    big = webui.MODEL_GB["anima_29b"]  # Fizgig's planning peaks for the 2.9B: 9.4 / 7.7 / 6.9 GB
    for quant, peak in (("bf16", 9.4), ("int8", 7.7), ("nvfp4", 6.9)):
        assert round(big[quant] + webui.STEP_HEADROOM_GB, 1) == peak
    assert webui.N_BLOCKS["anima"] == 28
    assert webui.family_blocks("Anima") == 28 and webui.family_blocks("Anima-2.9B") == 40
    assert webui.preset_arch("Anima") == webui.preset_arch("Anima-2.9B") == "anima"
    assert webui.plan_quant_of("anima", "files", "bf16", 24, "auto") == "bf16"
    assert webui.plan_quant_of("anima", "files", "bf16", 12, "auto") == "bf16"
    assert webui.plan_quant_of("anima", "files", "bf16", 10, "auto") == "int8"
    assert webui.plan_quant_of("anima", "files", "bf16", 6, "auto") == "nvfp4"
    assert webui.model_fit_text("anima", 8) == "Fits your GPU" and webui.model_fit_text("anima", 7) == "Fits in 4-bit"
    assert webui.model_fit_text("anima", 6) == "Needs block swap"


def test_the_2_9b_plans_with_its_own_row_and_blocks(tmp_path):
    small = C.TrainConfig(model_path=REPO, models_dir=str(tmp_path / "none"))
    big = C.TrainConfig(model_path="Gazingstars123/Anima-2.9B", models_dir=str(tmp_path / "none"))
    assert webui.model_gb_row(small) is webui.MODEL_GB["anima"] and webui.model_gb_row(big) is webui.MODEL_GB["anima_29b"]
    assert webui.config_blocks(small) == 28 and webui.config_blocks(big) == 40
    n_small, saved_small, _ = webui.block_swap_fit(small, 6.0, "auto")
    n_big, saved_big, _ = webui.block_swap_fit(big, 6.0, "auto")
    assert n_small > 0 and n_big > n_small and saved_big > saved_small


def test_run_plan_counts_the_adapter():
    from rulztrainer import runplan

    shapes = runplan.target_shapes("anima", tuple(C.ARCH_DEFAULT_TARGETS["anima"]))
    assert len(shapes) == 28 * 10 and (2048, 2048) in shapes and (2048, 1024) in shapes  # (cross-attention k, v)
    assert runplan.adapter_params(shapes, "lora", 16) > 0
    assert runplan.base_adapter_gb("anima") > 0


def test_single_file_downloads(tmp_path):
    cfg = C.TrainConfig(model_path=REPO, model_source="files", cache_dir=str(tmp_path))
    plan = CF.planned_downloads(cfg)
    assert plan == [("transformer_file", REPO, "split_files/diffusion_models/anima-base-v1.0.safetensors"),
                    ("text_encoder_file", REPO, "split_files/text_encoders/qwen_3_06b_base.safetensors"),
                    ("vae_file", REPO, "split_files/vae/qwen_image_vae.safetensors")]
    turbo = C.TrainConfig(model_path=REPO, model_source="files", sample_model_path="circlestone-labs/Anima-Turbo")
    assert ("sample_model_path", REPO, "split_files/diffusion_models/anima-turbo-v1.2.safetensors") in \
        CF.planned_downloads(turbo)
    assert ("sample_model_path", REPO, "split_files/diffusion_models/anima-turbo-v1.2b.safetensors") in \
        CF.planned_downloads(C.TrainConfig(model_path=REPO, model_source="files",
                                           sample_model_path="circlestone-labs/Anima-Turbo-v1.2b"))
    big = C.TrainConfig(model_path="Gazingstars123/Anima-2.9B", model_source="files")
    assert CF.planned_downloads(big)[0] == ("transformer_file", "Gazingstars123/Anima-2.9B",
                                            "Anima-2.9B-preview-v1.safetensors")
    assert [f for f, _, _ in CF.planned_downloads(big)] == ["transformer_file", "text_encoder_file", "vae_file"]
    local = tmp_path / "anima-turbo-v1.2.safetensors"
    local.write_bytes(b"x")
    mine = C.TrainConfig(model_path=REPO, model_source="files", sample_model_path=str(local))
    assert "sample_model_path" not in [f for f, _, _ in CF.planned_downloads(mine)]  # a file of yours is never fetched


def test_named_release_files_load_and_resolve(monkeypatch, tmp_path):
    assert AL.named_file("circlestone-labs/Anima-Turbo") == (REPO, "split_files/diffusion_models/anima-turbo-v1.2.safetensors")
    assert AL.named_file("Circlestone-Labs/anima-turbo/") is not None
    assert AL.named_file("someone/else") is None
    got = []
    monkeypatch.setattr(AL, "_download", lambda repo, file, label: got.append((repo, file)) or write_dit(
        tmp_path / "t.safetensors", tiny(), "model.diffusion_model."))
    model = AL.load_any_transformer("circlestone-labs/Anima-Turbo", "cpu", "none", str(tmp_path))
    assert got == [(REPO, "split_files/diffusion_models/anima-turbo-v1.2.safetensors")]
    assert len(model.blocks) == 2 and model.is_distilled is False  # (the saved file is named t.safetensors)


# ---------------------------------------------------------------- the Wizard


GPU = [{"total": 16 * 1024}]


def recs(model_path, goal, **kw):
    cfg = C.TrainConfig(model_path=model_path, **kw)
    return webui.wizard_recommendations(cfg, goal, GPU, None)


def test_character_recipe():
    r = recs(REPO, "character")
    assert r["optimizer"][0] == "muon" and r["learning_rate"][0] == 1e-4
    assert r["lora_rank"][0] == 16 and r["lora_alpha"][0] == 16.0 and r["lora_ema"][0] == 0.98
    assert r["timestep_sampling"][0] == "reference" and r["timestep_shift"][0] == 1.0
    assert r["resolutions"][0] == [1.0]
    assert r["sample_model_path"][0] == "circlestone-labs/Anima-Turbo"  # previews on Turbo
    assert (r["sample_steps"][0], r["sample_cfg"][0]) == (10, 1.0) == (r["probe_steps"][0], r["probe_cfg"][0])
    assert r["transformer_quant"][0] == "auto" and r["text_encoder_quant"][0] == "auto"
    assert "Fizgig" in r["learning_rate"][1] and "Fizgig" in r["optimizer"][1]


def test_steps_follow_fifty_epochs():
    cfg = C.TrainConfig(model_path=REPO)
    data = {"images": 40, "counts": {}, "median_mp": 1.0}
    r = webui.wizard_recommendations(cfg, "character", GPU, data)
    assert r["steps"][0] == 2000 and "50" in r["steps"][1]


def test_style_recipe_uses_came_at_5e5():
    r = recs(REPO, "style")
    assert r["optimizer"][0] == "came" and r["learning_rate"][0] == 5e-5 and r["lora_rank"][0] == 16
    assert "Fizgig" in r["optimizer"][1] and "not offer" not in r["optimizer"][1]
    assert r["timestep_sampling"][0] == "reference"  # (not the generic style logsnr: Fizgig's Anima Style is logit-normal)
    obj = recs(REPO, "object")
    assert obj["optimizer"][0] == "muon" and obj["learning_rate"][0] == 1e-4  # an object trains as a character
    assert "came" in C.OPTIMIZERS and obj["optimizer"][0] != "came"  # only the Style goal's recipe picks it


def test_the_2_9b_previews_on_itself():
    r = recs("Gazingstars123/Anima-2.9B", "character")
    assert r["sample_model_path"][0] == ""
    assert (r["sample_steps"][0], r["sample_cfg"][0]) == (20, 4.5)
    assert "9.4 / 7.7 / 6.9" in r["transformer_quant"][1]
    assert (r["sample_steps"][0], r["sample_cfg"][0]) == (20, 4.5)
    on_base = recs(REPO, "character", sample_model_path="anima-base-v1.0.safetensors")  # (a Base the user chose)
    assert "sample_model_path" not in on_base and (on_base["sample_steps"][0], on_base["sample_cfg"][0]) == (20, 4.5)
    assert on_base["probe_steps"][0] == 20 and on_base["probe_cfg"][0] == 4.5


def test_the_card_and_review():
    for name, who in (("Anima", "CircleStone Labs' Anima"), ("Anima-2.9B", "not affiliated with CircleStone Labs")):
        badge, text = webui.MODEL_NOTES[name]
        assert badge == "Non-commercial" and "Non-Commercial License" in text and who in text
        assert "Not yet run on the real model" in text
    assert "5.4 GB" in webui.MODEL_NOTES["Anima"][1] and "4.0 GB Anima Turbo" in webui.MODEL_NOTES["Anima"][1]
    issues = [t for _, t in webui.review_issues(C.TrainConfig(model_path=REPO), "character", None, 1)]
    assert any("Non-Commercial License" in t and "fp8" in t for t in issues)
    assert "## Anima" in webui.HELP
    section = webui.HELP.split("## Anima", 1)[1].split("\n## ", 1)[0]
    assert "Anima Turbo" in section and "Non-Commercial License" in section and "Not yet run on the real model" in section
    for key in ("embed", "modulation"):
        assert "anima" in webui.EXTRA_TARGETS[key][0]


def test_checkrun_has_an_anima_case():
    from rulztrainer import checkrun

    case = next(c for c in checkrun.CASES if c.name == "anima_turbo_previews")
    assert case.families == ("anima",) and case.overrides["sample_model_path"] == "circlestone-labs/Anima-Turbo"
    assert (case.overrides["sample_steps"], case.overrides["sample_cfg"]) == (10, 1.0)
    assert not C.TrainConfig(model_path=REPO, **{k: v for k, v in case.overrides.items()
                                                 if k != "sample_model_path"}).finetune


# ---------------------------------------------------------------- the trainer caches the sampling model's prompts


def test_prepare_cache_encodes_the_render_prompts_again_for_a_turbo_sampling_model(tmp_path):
    from types import SimpleNamespace

    from rulztrainer import trainer as T

    other = tiny(1)
    other.llm_adapter.load_state_dict(tiny(2).llm_adapter.state_dict())
    base = write_dit(tmp_path / "anima-base-v1.0.safetensors", tiny(0))
    turbo = write_dit(tmp_path / "anima-turbo-v1.2.safetensors", other, "model.diffusion_model.")
    arch = arch_by_name("anima")
    loaded = []

    class Encoder(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value
            self.w = torch.nn.Parameter(torch.zeros(1))

    def get_text_encoder(cfg, model_dir):
        loaded.append(cfg.transformer_file)
        return Encoder(1.0 if cfg.transformer_file == str(base) else 2.0), None

    def encode_prompts(te, tok, texts, max_length, images=None):
        return [torch.full((3, 4), te.value) for _ in texts]

    def stub_for(cfg):
        return SimpleNamespace(
            cfg=cfg, model_dir=None, isolation=None, status=SimpleNamespace(update=lambda **kw: None),
            arch=SimpleNamespace(sampling_text_cfg=arch.sampling_text_cfg, get_text_encoder=get_text_encoder,
                                 encode_prompts=encode_prompts, default_negative="bad", preview_negative=lambda cfg, frames=1: "bad", snap_frames=lambda n: 1,
                                 supports_video=False, latent_tag="_qwenvae"),
            _samples_on=lambda: True, _reward_probes=lambda: False, _person_probe_prompts=lambda: [],
            _trigger_off_prompts=lambda cfg, items: [], negative_prompt=lambda what="still": "bad",
            _setup_reference_images=lambda cfg: [], side_devices=lambda: [],
            _extra_text_encoders=lambda te, tok, items, prompts, devices, secs: [(te, tok, "cpu")])

    cfg = files_cfg(tmp_path, base, sample_model_path=str(turbo), sample_prompts=["a cat"], probe_every=0)
    (cfg.resolved_cache_dir() / "text").mkdir(parents=True)  # (the trainer makes it with the run's folders)
    T.Trainer.prepare_cache(stub_for(cfg), [])
    scfg = arch.sampling_text_cfg(cfg)
    assert loaded == [str(base), str(turbo)]  # Base's encoder for the captions, Turbo's for the previews
    for prompt in ("a cat", "bad"):
        assert float(load_file(str(text_cache_path(cfg, prompt)))["embeds"].mean()) == 1.0
        assert float(load_file(str(text_cache_path(scfg, prompt)))["embeds"].mean()) == 2.0
    loaded.clear()
    T.Trainer.prepare_cache(stub_for(cfg), [])
    assert loaded == []  # both caches are there: nothing is loaded or encoded again
    # without a sample model nothing is cached twice
    plain = files_cfg(tmp_path, base, sample_prompts=["a dog"], probe_every=0)
    T.Trainer.prepare_cache(stub_for(plain), [])
    assert loaded == [str(base)]


def test_the_reward_stage_reads_the_training_models_cache(tmp_path):
    """The reward stage's policy is the model that trains: its prompts are Base's context even with a Turbo sampling model."""
    from rulztrainer.trainer import load_text_embeds, policy_text_cfg

    other = tiny(1)
    other.llm_adapter.load_state_dict(tiny(2).llm_adapter.state_dict())
    base = write_dit(tmp_path / "anima-base-v1.0.safetensors", tiny(0))
    turbo = write_dit(tmp_path / "anima-turbo-v1.2.safetensors", other, "model.diffusion_model.")
    cfg = files_cfg(tmp_path, base, sample_model_path=str(turbo))
    for value, c in ((1.0, cfg), (2.0, arch_by_name("anima").sampling_text_cfg(cfg))):
        path = text_cache_path(c, "a cat")
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"embeds": torch.full((3, 4), value)}, str(path))
    assert float(load_text_embeds(policy_text_cfg(cfg), "a cat").mean()) == 1.0
    assert float(load_text_embeds(cfg, "a cat").mean()) == 2.0
    assert cfg.sample_model_path == str(turbo)  # (the training config is untouched)
    plain = files_cfg(tmp_path, base)
    assert policy_text_cfg(plain) is plain


def test_a_helpers_own_sampling_model_must_read_text_the_runs_way(tmp_path):
    from rulztrainer import renderhelper

    other = tiny(1)
    other.llm_adapter.load_state_dict(tiny(2).llm_adapter.state_dict())
    base = write_dit(tmp_path / "anima-base-v1.0.safetensors", tiny(0))
    turbo = write_dit(tmp_path / "anima-turbo-v1.2.safetensors", other, "model.diffusion_model.")
    twin = write_dit(tmp_path / "twin.safetensors", tiny(0), "model.diffusion_model.")  # Base's bytes under another name
    run = files_cfg(tmp_path, base, sample_model_path=str(base)).to_dict()
    mine = {**run, "sample_model_path": str(twin)}
    assert renderhelper.override_text_problem(run, mine) is None  # the same adapter: the same context
    problem = renderhelper.override_text_problem(run, {**run, "sample_model_path": str(turbo)})
    assert problem and "LLM adapter" in problem and "--sample-model" in problem
    on_turbo = {**run, "sample_model_path": str(turbo)}
    assert renderhelper.override_text_problem(on_turbo, {**run, "sample_model_path": str(base)})  # and the other way
    krea = C.TrainConfig(model_arch="krea2", model_path="krea/Krea-2-Raw").to_dict()
    assert renderhelper.override_text_problem(krea, {**krea, "sample_model_path": "krea/Krea-2-Turbo"}) is None


def test_a_cached_tokenizer_snapshot_without_the_t5_file_is_completed(monkeypatch, tmp_path):
    import huggingface_hub

    from rulztrainer import downloads

    partial, full = tmp_path / "partial", tmp_path / "full"
    (partial / "tokenizer").mkdir(parents=True)
    (full / "tokenizer").mkdir(parents=True)
    (full / "t5_tokenizer").mkdir()
    (full / "t5_tokenizer" / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(downloads, "ensure_hf_snapshot", lambda *a, **k: str(partial))
    got = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: got.append((repo, k)) or str(full))
    assert AL.resolve_helper_dir() == full
    assert got == [(AL.HELPER_REPO, {"allow_patterns": AL.HELPER_PATTERNS})]
    monkeypatch.setattr(downloads, "ensure_hf_snapshot", lambda *a, **k: str(full))
    got.clear()
    assert AL.resolve_helper_dir() == full and got == []  # (a complete snapshot: nothing is fetched)
