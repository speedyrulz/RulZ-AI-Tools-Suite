"""guidance_lora: Ideogram 4's unconditional LoRA (ostris), on for the text-free guidance pass of a sample alone. The
prompt pass, training and every other family are untouched."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulztrainer import archs  # noqa: E402
from rulztrainer import comfy_files as CF  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import remoterender as RR  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.ideogram4 import loading as IL  # noqa: E402
from rulztrainer.ideogram4 import sampler as S  # noqa: E402
from rulztrainer.ideogram4.model import Ideogram4Transformer  # noqa: E402

IDEO = archs.arch_by_name("ideogram4")
MODEL = "ideogram-ai/ideogram-4-fp8"
TINY = dict(in_channels=16, num_layers=2, attention_head_dim=64, num_attention_heads=2, intermediate_size=96,
            adaln_dim=32, llm_features_dim=40, rope_theta=5_000_000, mrope_section=(6, 5, 5), norm_eps=1e-5)
# the modules of ostris/ideogram_4_unconditional_lora (its safetensors header, read 27 Dec 2026: 211 pairs, no alpha)
OUTSIDE = ("adaln_proj", "final_layer.adaln_modulation", "final_layer.linear", "input_proj", "llm_cond_proj",
           "t_embedding.mlp_in", "t_embedding.mlp_out")
IN_BLOCK = ("adaln_modulation", "attention.o", "attention.qkv", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")


def tiny(seed=0):
    torch.manual_seed(seed)
    model = Ideogram4Transformer(**TINY).float().eval().requires_grad_(False)
    for name, p in model.named_parameters():
        torch.nn.init.normal_(p, 1.0 if "norm" in name else 0.0, 0.2 if "norm" in name else 0.05)
    return model


def names(blocks):
    return [*OUTSIDE, *(f"layers.{i}.{m}" for i in range(blocks) for m in IN_BLOCK)]


def uncond_file(model, folder, rank=2):
    """A file with the release's names, and the model with it merged into its weights."""
    state, merged = {}, copy.deepcopy(model)
    for n in names(len(model.layers)):
        lin = merged.get_submodule(n)
        a, b = torch.randn(rank, lin.in_features) * 0.1, torch.randn(lin.out_features, rank) * 0.1
        state[f"diffusion_model.{n}.lora_A.weight"], state[f"diffusion_model.{n}.lora_B.weight"] = a, b
        lin.weight += b @ a
    path = Path(folder) / "uncond.safetensors"
    save_file(state, str(path))
    return path, merged


def attach(model, path):
    return L.attach_guidance_lora(model, str(path), rename=IDEO.lora_module_name, convert=IDEO.extra_lora_converter)


def picture(model, other=None, cfg=7.0, seed=1):
    """S.sample in float32 on the CPU; `other`: the model that answers the text-free pass."""
    class Two(torch.nn.Module):
        latent_channels = 16

        def __init__(self):
            super().__init__()
            self.a, self.b = model, other if other is not None else model

        def forward(self, x, t, e, m):
            return (self.a if e.shape[1] else self.b)(x.float(), t, e, m)

    torch.manual_seed(5)
    pos, neg = IL.pad_embeds([torch.randn(5, 40)]), IL.pad_embeds([torch.zeros(0, 40)])
    return S.sample(Two(), *pos, *neg, width=64, height=48, steps=4, cfg=cfg, seed=seed, device="cpu")


def test_every_layer_of_the_release_is_found():
    with torch.device("meta"):
        model = Ideogram4Transformer()
    mods = dict(model.named_modules())
    got = names(len(model.layers))
    assert len(got) == 211 and all(isinstance(mods[n], torch.nn.Linear) for n in got)
    # the shapes the file's header gives, (in, out)
    want = {"adaln_proj": (4608, 512), "final_layer.adaln_modulation": (512, 4608), "final_layer.linear": (4608, 128),
            "input_proj": (128, 4608), "llm_cond_proj": (53248, 4608), "t_embedding.mlp_in": (4608, 4608),
            "layers.33.attention.qkv": (4608, 13824), "layers.33.adaln_modulation": (512, 18432),
            "layers.33.feed_forward.w2": (12288, 4608), "layers.33.feed_forward.w3": (4608, 12288)}
    assert {n: (mods[n].in_features, mods[n].out_features) for n in want} == want


def test_only_the_text_free_pass_sees_it(tmp_path):
    model = tiny()
    path, merged = uncond_file(model, tmp_path)
    plain = copy.deepcopy(model)
    assert attach(model, path) == len(names(2))
    L.set_extras_enabled(model, True)
    got = picture(model)
    torch.testing.assert_close(got, picture(plain, merged), atol=1e-4, rtol=1e-4)  # the second transformer's guidance
    assert not torch.allclose(got, picture(plain), atol=1e-2)  # and it does change the picture
    torch.testing.assert_close(picture(model, cfg=1.0), picture(plain, cfg=1.0))  # no guidance pass, no LoRA
    x, t, text = torch.randn(1, 16, 2, 2), 500.0, torch.randn(1, 3, 40)
    torch.testing.assert_close(model(x, t, text, None), plain(x, t, text, None))
    with L.guidance_pass(model):
        torch.testing.assert_close(model(x, t, text, None), merged(x, t, text, None), atol=1e-4, rtol=1e-4)
    L.set_extras_enabled(model, False)  # training: off, inside a guidance pass too
    with L.guidance_pass(model):
        torch.testing.assert_close(model(x, t, text, None), plain(x, t, text, None))


def test_it_is_off_again_after_a_failed_pass(tmp_path):
    model = tiny()
    path, _ = uncond_file(model, tmp_path)
    attach(model, path)
    L.set_extras_enabled(model, True)
    with pytest.raises(RuntimeError), L.guidance_pass(model):
        raise RuntimeError("out of memory")
    assert not any(m.guidance_on for m in model.modules() if isinstance(m, L.LoRALinear))


def test_beside_the_trained_lora_and_a_sampling_lora(tmp_path):
    """The trained LoRA and a sampling LoRA act in both passes, this one adds to them in the second."""
    model = tiny()
    path, merged = uncond_file(model, tmp_path)
    plain = copy.deepcopy(model)
    names_ = [f"layers.{i}.attention.qkv" for i in range(2)]
    a, b = torch.randn(2, 128) * 0.1, torch.randn(384, 2) * 0.1
    other = tmp_path / "style.safetensors"
    save_file({"diffusion_model.layers.0.attention.o.lora_A.weight": a,
               "diffusion_model.layers.0.attention.o.lora_B.weight": b[:128]}, str(other))
    for m in (plain, merged):
        m.layers[0].attention.o.weight += b[:128] @ a
    inj = L.inject_lora(model, 2, 2.0, ["q"], names=names_)
    for n, lora in inj.items():
        torch.nn.init.normal_(lora.lora_up.weight, 0, 0.1)
        lora.float()
        change = lora.lora_up.weight.detach() @ lora.lora_down.weight.detach()
        for m in (plain, merged):
            m.get_submodule(n).weight += change
    L.attach_extra_lora(model, str(other), 1.0)
    attach(model, path)
    L.set_extras_enabled(model, True)
    torch.testing.assert_close(picture(model), picture(plain, merged), atol=1e-3, rtol=1e-3)
    assert set(L.lora_state(inj)) == set(names_)  # nothing of it in what is saved


def test_a_compiled_block_switches_with_it(tmp_path):
    model = tiny()
    path, merged = uncond_file(model, tmp_path)
    plain = copy.deepcopy(model)
    attach(model, path)
    L.set_extras_enabled(model, True)
    for block in model.layers:
        block.forward = torch.compile(block.forward, backend="eager")
    torch.testing.assert_close(picture(model), picture(plain, merged), atol=1e-4, rtol=1e-4)


def test_a_file_of_another_model_is_refused(tmp_path):
    model = tiny()
    other = tmp_path / "krea.safetensors"
    save_file({"diffusion_model.blocks.0.attn.to_q.lora_A.weight": torch.zeros(2, 8),
               "diffusion_model.blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 2)}, str(other))
    assert attach(model, other) == 0


# ------------------------------------------------------------------ the setting
def test_off_by_default_and_downloaded_for_ideogram_4_alone(monkeypatch, tmp_path):
    from rulztrainer import downloads

    def planned(**kw):
        return {f: (r, n) for f, r, n in CF.planned_downloads(TrainConfig(model_source="hf", turbo_lora="", **kw))}

    assert TrainConfig().guidance_lora == ""
    assert "guidance_lora" not in planned(model_path=MODEL)
    assert planned(model_path=MODEL, guidance_lora="auto")["guidance_lora"] == \
        ("ostris/ideogram_4_unconditional_lora", "ideogram_4_unconditional_lora_r16.safetensors")
    assert "guidance_lora" not in planned(model_path=MODEL, guidance_lora="mine.safetensors")
    for other in ("krea/Krea-2-Base", "ideogram-ai/Ideogram-4.6-dev-Comfy"):
        assert "guidance_lora" not in planned(model_path=other, guidance_lora="auto"), other
    monkeypatch.setattr(downloads, "ensure_hf_file", lambda repo, file, name, progress=None: tmp_path / name)
    base = dict(model_source="hf", turbo_lora="", sample_lora="", training_adapter="", guidance_lora="auto")
    assert CF.resolve_downloads(TrainConfig(model_path=MODEL, **base)).guidance_lora.endswith("_r16.safetensors")
    assert CF.resolve_downloads(TrainConfig(model_path="krea/Krea-2-Base", **base)).guidance_lora == ""


def trainer(**kw):
    from rulztrainer.trainer import Trainer

    tr = Trainer.__new__(Trainer)
    tr.arch, tr.cfg = IDEO, TrainConfig(**{"model_path": MODEL, "turbo_lora": "", "sample_lora": "", **kw})
    return tr


def test_the_trainer_attaches_it(tmp_path):
    model = tiny()
    path, merged = uncond_file(model, tmp_path)
    plain = copy.deepcopy(model)
    trainer(guidance_lora=str(path))._attach_sampling_loras(model)
    assert not getattr(model, "turbo_lora_attached", False) and not S.uses_distilled_schedule(model)
    L.set_extras_enabled(model, True)
    torch.testing.assert_close(picture(model), picture(plain, merged), atol=1e-4, rtol=1e-4)
    foreign = tmp_path / "foreign.safetensors"
    save_file({"diffusion_model.nothing.lora_A.weight": torch.zeros(2, 8),
               "diffusion_model.nothing.lora_B.weight": torch.zeros(8, 2)}, str(foreign))
    with pytest.raises(ValueError, match="guidance_lora|Guidance LoRA"):
        trainer(guidance_lora=str(foreign))._attach_sampling_loras(tiny())


def test_another_family_ignores_it(tmp_path):
    """A file left in the setting after a change of model is not read."""
    tr = trainer(guidance_lora=str(tmp_path / "gone.safetensors"), model_path="krea/Krea-2-Base")
    tr.arch = SimpleNamespace(label="Krea 2")
    tr._attach_sampling_loras(torch.nn.Linear(2, 2))


def test_a_missing_file_is_named_before_the_model_loads(tmp_path):
    gone = str(tmp_path / "gone.safetensors")
    here = TrainConfig(model_path=MODEL, turbo_lora="", guidance_lora=gone)
    assert here.missing_turbo_lora_files() == [f"guidance_lora: {gone}"]
    assert TrainConfig(model_path=MODEL, turbo_lora="", guidance_lora="auto").missing_turbo_lora_files() == []
    assert TrainConfig(model_path="krea/Krea-2-Base", guidance_lora=gone).missing_turbo_lora_files() == []


def test_the_form_keeps_the_setting():
    """The Train page's two controls: none, auto and a file come back as they were."""
    import webui

    form = webui.headless_form()
    for value in ("", "auto", "C:/loras/mine.safetensors"):
        form.from_config(TrainConfig(model_path=MODEL, guidance_lora=value))
        assert form.to_config().guidance_lora == value


def test_picking_ideogram_4_switches_it_on_and_leaving_switches_it_off():
    import webui

    form = webui.headless_form()
    mode = form.w["guidance_lora_mode"]
    assert mode.value == "none"
    form.w["model_preset"].value = "Ideogram-4"
    assert mode.value == "auto" and form.to_config().guidance_lora == "auto"
    form.w["model_preset"].value = "Krea-2-Raw"
    assert mode.value == "none" and form.to_config().guidance_lora == ""
    form.w["model_preset"].value = "Ideogram-4.6"  # (samples without a guidance pass)
    assert mode.value == "none"
    form.w["model_preset"].value = "Ideogram-4"
    mode.value, form.w["guidance_lora"].value = "file", "C:/loras/mine.safetensors"
    form.rules.follow_family_guidance("ideogram4", "krea2")
    assert mode.value == "file"


def test_a_saved_configuration_keeps_its_own_choice():
    """Also one saved before the setting existed: its samples stay as they were."""
    import webui

    assert TrainConfig.from_dict({"model_path": MODEL}).guidance_lora == ""
    form = webui.headless_form()
    form.from_config(TrainConfig.from_dict({"model_path": MODEL}))
    assert form.to_config().guidance_lora == ""
    fresh = webui.headless_form()
    fresh.w["model_preset"].value = "Ideogram-4"
    fresh.from_config(TrainConfig(model_path=MODEL))  # over a new setup that had it on
    assert fresh.to_config().guidance_lora == ""


def test_a_render_elsewhere_is_told_of_it():
    """The render helper on the PC: the file travels by name, and the recipe differs only when it is set."""
    assert "guidance_lora" in RR.FILE_FIELDS
    base = {"model_arch": "ideogram4", "sample_steps": 20}
    assert RR.recipe_hash({**base, "guidance_lora": ""}, {}) == RR.recipe_hash(base, {})
    assert RR.recipe_hash({**base, "guidance_lora": "x.safetensors"}, {}) != RR.recipe_hash(base, {})
