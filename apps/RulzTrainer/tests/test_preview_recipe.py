"""The preview recipe's backend (preview_recipe "fizgig"): the files "auto" stands for, the negative, the samplers
(MOSS-Image res_multistep, SDXL DPM++ 2M SDE Karras, MiniMax H3's) and H3's AdaLN turbo layers on a pruned model.
A config without the setting renders as before: its files, negatives, schedules and latents are stored here as they
were before the setting existed. The recipe's latents were compared with Fizgig's own samplers when they were stored."""
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import comfy_files as CF  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import sampler as moss  # noqa: E402
from rulztrainer.archs import get_arch  # noqa: E402
from rulztrainer.config import FIZGIG_NEGATIVE, FIZGIG_PREVIEWS, TrainConfig  # noqa: E402
from rulztrainer.h3 import model as HM  # noqa: E402

PATHS = {"moss_image": "OpenMOSS-Team/MOSS-Image-Base", "krea2": "krea/Krea-2-Raw", "minimax_h3": "MiniMaxAI/MiniMax-H3",
         "sdxl": "stabilityai/stable-diffusion-xl-base-1.0", "anima": "circlestone-labs/Anima",
         "zimage": "Tongyi-MAI/Z-Image", "flux3_klein": "black-forest-labs/flux-3-image-klein-base"}
ANIMA_NEGATIVE = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
                  "chromatic aberration")


def cfg_for(family, recipe="", **kw):
    return TrainConfig(model_path=PATHS[family], model_source="files", preview_recipe=recipe, **kw)


def names(cfg):
    """{config field: file name} of the planned downloads."""
    return {field: file.rsplit("/", 1)[-1] for field, _repo, file in CF.planned_downloads(cfg)}


class Stub(torch.nn.Module):
    """A denoiser whose output depends on the latents, the conditioning, the time and a skipped layer."""
    audio_channels, shift_video, shift_audio = 32, 12.0, 3.0
    skip_bias = 0.05

    def __init__(self, channels=128, recipe="", turbo=False):
        super().__init__()
        self.latent_channels, self.calls = channels, []
        if recipe:
            self.preview_recipe = recipe
        self.turbo_lora_attached = turbo

    def audio_frames_for(self, t):
        return 2

    def forward(self, x, t, e, m=None, audio_states=None, return_audio=False, skip_layers=None):
        self.calls.append((round(float(t), 3), tuple(skip_layers or ())))
        v = x.float() * 0.3 + float(e.mean()) + float(t) * 1e-4 + (self.skip_bias if skip_layers else 0.0)
        return (v, audio_states * 0.2 + float(e.mean())) if return_audio else v


def render(family, recipe, steps=8, cfg=3.0, turbo=False, channels=128, **kw):
    arch = get_arch(cfg_for(family))
    model = Stub(channels, recipe, turbo)
    pos, neg = torch.ones(1, 4, 8) * 0.1, torch.ones(1, 4, 8) * -0.2
    mask = torch.ones(1, 4, dtype=torch.bool)
    latents = arch.sample(model, pos, mask, neg, mask, width=64, height=64, steps=steps, cfg=cfg, shift=5.0, seed=3,
                          skip_layer=22, device="cpu", **kw)
    return model, latents


def digest(t):
    return [float(t.sum()), float(t.abs().mean())]


def sigmas(family, recipe, steps=8):
    arch = get_arch(cfg_for(family))
    return [round(float(x), 5) for x in arch.sample_sigmas(Stub(recipe=recipe), steps, 1024, 1024, 5.0)]


def test_old_configs_resolve_the_same_files_and_negatives():
    moss_files = names(cfg_for("moss_image"))
    assert moss_files["turbo_lora"] == "8-steps-dmd-lora.safetensors"
    assert moss_files["sample_lora"] == "moss_image_sft_lora_blocks_21_to_49_rank_512_bf16.safetensors"
    assert names(cfg_for("minimax_h3"))["turbo_lora"] == "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    assert names(cfg_for("krea2"))["turbo_lora"] == "krea2_turbo_lora_rank_64_bf16.safetensors"
    assert names(cfg_for("sdxl"))["turbo_lora"] == "dmd2_sdxl_4step_lora.safetensors"
    for family in PATHS:
        cfg = cfg_for(family)
        want = {"anima": ANIMA_NEGATIVE, "zimage": FIZGIG_NEGATIVE}.get(family, "")
        assert get_arch(cfg).preview_negative(cfg) == want, family
        assert "sample_model_path" not in names(cfg), family


def test_old_configs_keep_their_schedules_and_latents(monkeypatch):
    assert sigmas("moss_image", "") == [1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024, 0.0]
    assert sigmas("minimax_h3", "") == [1.0, 0.98824, 0.97297, 0.95238, 0.92308, 0.87805, 0.8, 0.63158, 0.0]
    monkeypatch.setattr(Stub, "skip_bias", 0.0)  # the denoiser the stored latents were read with
    for family, channels, want in (("moss_image", 128, [-1453.284, 0.84873]), ("minimax_h3", 24, [-268.699, 0.85897]),
                                   ("sdxl", 16, [-156.865, 0.79728])):
        assert digest(render(family, "", channels=channels)[1]) == pytest.approx(want, abs=1e-2), family
    assert sigmas("sdxl", "") == sigmas("sdxl", "fizgig")  # (reward / self-training's Euler rollouts: unchanged)


def test_recipe_files_and_negatives():
    moss_files = names(cfg_for("moss_image", "fizgig"))
    assert moss_files["turbo_lora"] == "8-steps-dmd-lora.safetensors"  # the recipe keeps the file
    assert moss_files["sample_lora"] == "moss_image_sft_look_lora.safetensors"
    assert names(cfg_for("minimax_h3", "fizgig"))["turbo_lora"] == "minimax_h3_turbo_v4_step600.safetensors"
    for family in PATHS:
        cfg = cfg_for(family, "fizgig")
        negative = get_arch(cfg).preview_negative(cfg)
        want = FIZGIG_PREVIEWS[family].get("negative")
        if family == "sdxl":
            assert negative.endswith(want) and negative != want  # marked: read in 77-token chunks
        elif want:
            assert negative == want, family
        own = cfg_for(family, "fizgig", sample_negative="mine")
        assert get_arch(own).preview_negative(own).endswith("mine"), family
    with pytest.raises(ValueError, match="preview_recipe"):
        cfg_for("krea2", "other").validate()


@pytest.mark.parametrize("family,file", [
    ("anima", "anima-turbo-v1.2.safetensors"), ("zimage", "z_image_turbo_bf16.safetensors"),
    ("flux3_klein", "flux3-image-klein-int8-convrot.safetensors")])
def test_recipe_sampling_models_download_one_file(family, file):
    model = FIZGIG_PREVIEWS[family]["model"]["path"]
    got = names(cfg_for(family, "fizgig", sample_model_path=model))
    assert got["sample_model_path"] == file
    assert get_arch(cfg_for(family)).distilled_sample_model("C:/models/" + file)


def test_moss_recipe_sampler():
    model, latents = render("moss_image", "fizgig")
    assert sigmas("moss_image", "fizgig") == [1.0, 0.97222, 0.9375, 0.89286, 0.83333, 0.75, 0.625, 0.41667, 0.0]
    skipped = [t for t, skip in model.calls if skip]
    assert skipped == [1000.0, 972.222, 937.5, 892.857]  # down to the middle of the schedule (fp32 .8333 is below it)
    assert digest(latents) == pytest.approx(MOSS_RES, abs=1e-2)
    turbo, latents = render("moss_image", "fizgig", cfg=2.0, turbo=True)
    assert not any(skip for _t, skip in turbo.calls) and len(turbo.calls) == 16
    assert digest(latents) == pytest.approx(MOSS_TURBO, abs=1e-2)
    # explicit sigmas win
    model, _ = render("moss_image", "fizgig", sigmas=[1.0, 0.5, 0.0])
    assert [t for t, _s in model.calls] == [1000.0, 1000.0, 500.0, 500.0]


def test_multistep_coefficients_are_exact_on_a_straight_line():
    # x0 linear in lambda = -ln sigma: the step solves dx/dlambda = x0 - x exactly
    s_prev, s, s_next = 0.9, 0.6, 0.3
    a, b1, b2 = moss.multistep_coeffs(s, s_next, s_prev)
    lam = [-torch.tensor(v, dtype=torch.float64).log().item() for v in (s_prev, s, s_next)]

    def x0(at):
        return 2.0 + 0.7 * at

    def exact(at):  # the solution of x' = x0 - x: x0(at) - 0.7 + c e^-at
        return x0(at) - 0.7

    assert a * exact(lam[1]) + b1 * x0(lam[1]) + b2 * x0(lam[0]) == pytest.approx(exact(lam[2]), abs=1e-12)


def sdxl_latents(prediction="epsilon", zsnr=False, recipe="fizgig", turbo=False, **kw):
    from rulztrainer.sdxl import model as M
    from rulztrainer.sdxl import sampler as S

    class Facade(Stub):
        prediction_type, zero_terminal_snr = prediction, zsnr

    model = Facade(16, recipe, turbo)
    mask = torch.ones(1, 78, dtype=torch.bool)
    out = S.sample(model, torch.full((1, 78, 8), 0.1), mask, torch.full((1, 78, 8), -0.2), mask, width=64, height=64,
                   steps=8, cfg=3.0, seed=3, device="cpu", **kw)
    assert out.shape[1] == M.patchify(torch.zeros(1, 4, 8, 8)).shape[1]
    return model, out


@pytest.mark.parametrize("prediction", ["epsilon", "v_prediction"])
def test_sdxl_recipe_sampler(prediction):
    model, out = sdxl_latents(prediction)
    assert len(model.calls) == 16
    assert digest(out) == pytest.approx(SDXL_DPM[prediction], rel=1e-3)
    assert not torch.equal(out, sdxl_latents(prediction, recipe="")[1])


def test_sdxl_recipe_sampler_zero_snr_and_turbo():
    model, out = sdxl_latents("v_prediction", zsnr=True)
    assert torch.isfinite(out).all() and model.calls[0][0] == pytest.approx(1000.0, abs=0.5)
    turbo = sdxl_latents(turbo=True)[1]
    assert torch.equal(turbo, sdxl_latents(recipe="", turbo=True)[1])  # a turbo LoRA keeps LCM


def test_sdxl_chunked_negative():
    from rulztrainer.sdxl import loading as SL

    class Tok:
        bos_token_id, eos_token_id = 1, 2

        def __init__(self, pad):
            self.pad_token_id = pad

        def __call__(self, prompt, **kw):
            return {"input_ids": [3 + i % 50 for i in range(len(prompt.split()))]}

    class Toks:
        tok_l, tok_g = Tok(2), Tok(0)

        def __call__(self, prompts, max_length):
            raise AssertionError("a chunked prompt is not cut to one window")

    class Te:
        input_device = "cpu"

        def __call__(self, ids_l, ids_g):
            self.ids = ids_l, ids_g
            return torch.ones(ids_l.shape[0], 77, 2048) * ids_l[..., None], torch.ones(ids_l.shape[0], 1280)

    te = Te()
    row = SL.encode_prompts(te, Toks(), [SL.chunked(" ".join(["w"] * 100))])[0]
    assert row.shape == (2 * 77 + 1, 2048) and te.ids[0].shape == (2, 77)
    assert te.ids[0][1, 26:].tolist() == [2] + [2] * 50  # EOS, then CLIP-L pads with its EOS
    assert te.ids[1][1, 26:].tolist() == [2] + [0] * 50
    embeds, mask = SL.pad_embeds([row])
    assert embeds.shape == (1, 155, 2048) and mask.all()


def test_sdxl_prompts_are_read_whole_under_the_recipe_only():
    from types import SimpleNamespace

    from rulztrainer import loratest as LT
    from rulztrainer.sdxl.loading import chunked
    from rulztrainer.trainer import render_prompt

    for family, recipe, want in (("sdxl", "fizgig", chunked("a man")), ("sdxl", "", "a man"),
                                 ("krea2", "fizgig", "a man")):
        cfg = cfg_for(family, recipe)
        trainer = SimpleNamespace(cfg=cfg, arch=get_arch(cfg))
        assert render_prompt(trainer, "a man", "probe") == render_prompt(trainer, "a man", "sample") == want
        assert LT.render_text(cfg.to_dict(), "a man") == want  # a LoRA test asks for the text it cached


def h3_render(recipe, steps=6, cfg=1.0):
    from rulztrainer.h3 import sampler as HS

    model = Stub(24, recipe)
    pos = torch.ones(1, 4, 8) * 0.1
    return model, HS.sample(model, pos, torch.ones(1, 4), None, None, width=64, height=64, steps=steps, cfg=cfg,
                            seed=3, device="cpu", with_audio=True)


def test_h3_recipe_sampler():
    old, (video, audio) = h3_render("")
    model, (video2, audio2) = h3_render("fizgig")
    assert [round(t / 1000, 3) for t, _s in model.calls] == [1.0, 0.984, 0.96, 0.923, 0.858, 0.706]
    assert digest(video2) == pytest.approx(H3_VIDEO, abs=1e-2)
    assert digest(audio2) == pytest.approx(H3_AUDIO, abs=1e-2)
    assert not torch.allclose(video, video2)


def test_h3_recipe_schedule_is_comfy_simple():
    assert sigmas("minimax_h3", "fizgig", 6) == [round(12 * t / (1 + 11 * t), 5)
                                                 for t in (1, .834, .667, .5, .334, .167, 0)]


def adaln_model(**kw):
    import test_h3 as T

    torch.manual_seed(1)
    model = HM.MiniMaxH3Transformer(**dict(T.TINY, **kw)).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    return model


def adaln_lora(tmp_path, out_features):
    torch.manual_seed(2)
    down, up = torch.randn(4, 2688) * 0.05, torch.randn(out_features, 4) * 0.05
    path = tmp_path / "turbo.safetensors"
    save_file({"blocks.0.adaln_proj.linear.lora_A.weight": down, "blocks.0.adaln_proj.linear.lora_B.weight": up},
              str(path))
    return str(path), down, up


def test_h3_adaln_layers_on_a_pruned_file(tmp_path):
    model = adaln_model(adaln_curve_grid=1025, time_embed_dim=8)
    model.adaln_t_table.copy_(torch.randn(1025, 8))
    proj = model.blocks[0].adaln_proj
    path, down, up = adaln_lora(tmp_path, proj.linear.out_features)
    rows = [0, 321, 1024]
    temb = model.adaln_t_table[rows]
    plain = proj(temb)
    with torch.no_grad():
        assert L.attach_extra_lora(model, path, 0.75, adaln=True) == 1
        assert torch.equal(proj(temb), plain) and not L.extras_active(model)  # off while training
        L.set_extras_enabled(model, True)
        want = plain + (0.75 * HM.silu_temb_grid().float()[rows] @ down.T @ up.T).view_as(plain)
        assert torch.allclose(proj(temb), want, atol=1e-5) and L.extras_active(model)
        assert not torch.allclose(want, plain)
        L.set_extras_enabled(model, False)
        assert torch.equal(proj(temb), plain) and not L.extras_active(model)


def test_h3_adaln_layers_are_left_out_without_the_recipe(tmp_path):
    model = adaln_model(adaln_curve_grid=1025, time_embed_dim=8)
    path, _down, _up = adaln_lora(tmp_path, model.blocks[0].adaln_proj.linear.out_features)
    assert L.attach_extra_lora(model, path, 0.75) == 0 and not model.blocks[0].adaln_proj.sampling_rows


def test_h3_adaln_layers_on_a_model_pruned_on_load(tmp_path):
    model = adaln_model(time_embed_dim=2688, adaln_rank=8)
    with torch.no_grad():
        model.adaln_basis.copy_(torch.linalg.qr(torch.randn(2688, 8))[0])
        model.adaln_mean.normal_(0, 0.1)
        proj = model.blocks[0].adaln_proj
        path, down, up = adaln_lora(tmp_path, proj.linear.out_features)
        temb = torch.cat([torch.randn(3, 8), torch.ones(3, 1)], 1)
        plain = proj(temb)
        assert L.attach_extra_lora(model, path, 0.75, adaln=True) == 1
        assert torch.equal(proj(temb), plain)
        L.set_extras_enabled(model, True)
        silu = model.adaln_mean + temb[:, :8] @ model.adaln_basis.T  # the full model's silu(emb) the basis stands for
        want = plain + (0.75 * silu @ down.T @ up.T).view_as(plain)
        assert torch.allclose(proj(temb), want, atol=1e-5)


# stored from this code after it matched Fizgig's samplers (moss_image/sampling.py, minimax/sampling.py) and, for SDXL,
# its driver with diffusers' scheduler, on the same stubs
MOSS_RES = [-1406.9076, 0.836043]
MOSS_TURBO = [-899.7163, 0.698081]
H3_VIDEO = [-58.8244, 0.588099]
H3_AUDIO = [-7.5843, 0.649142]
SDXL_DPM = {"epsilon": [-166.5406, 0.734315], "v_prediction": [-166.5939, 0.734553]}


def test_old_schedules_of_the_families_whose_sampler_does_not_change():
    static = [1.0, 0.95455, 0.9, 0.83333, 0.75, 0.64286, 0.5, 0.3, 0.0]  # shift 3 (Anima, Z-Image)
    for recipe in ("", "fizgig"):
        assert sigmas("anima", recipe) == static
        assert sigmas("zimage", recipe) == static
        assert sigmas("krea2", recipe) == [1.0, 0.94543, 0.88131, 0.80488, 0.71223, 0.59759, 0.45206, 0.26122, 0.0]
        assert sigmas("flux3_klein", recipe) == [1.0, 0.9798, 0.95411, 0.92032, 0.8739, 0.80613, 0.69789, 0.49749, 0.0]


def test_old_moss_skips_its_layer_at_every_step():
    model, _ = render("moss_image", "")
    assert sum(1 for _t, skip in model.calls if skip == (22,)) == 8 and len(model.calls) == 16


@pytest.mark.parametrize("name,marked", [("moss_image", True), ("sdxl", True), ("minimax_h3", True),
                                         ("p_h3_image", False), ("minimax_h3_image", False), ("krea2", False)])
def test_only_the_families_with_their_own_recipe_sampler_are_marked(name, marked):
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.cfg, trainer.arch = TrainConfig(preview_recipe="fizgig"), SimpleNamespace(name=name)
    model = SimpleNamespace()
    trainer._set_preview_recipe(model)
    assert hasattr(model, "preview_recipe") == marked
    trainer.cfg = TrainConfig()
    model = SimpleNamespace()
    trainer._set_preview_recipe(model)
    assert not hasattr(model, "preview_recipe")


@pytest.mark.parametrize("recipe,kw,warns", [
    ("fizgig", {"turbo_lora": "auto", "sample_steps": 8, "sample_cfg": 2.0, "probe_cfg": 2.0}, 0),  # its own CFG 2
    ("", {"turbo_lora": "auto", "sample_steps": 8, "sample_cfg": 2.0, "probe_cfg": 2.0}, 2),
    ("fizgig", {"turbo_lora": "", "sample_steps": 30, "sample_cfg": 4.0, "probe_steps": 30, "probe_cfg": 4.0}, 0)])
def test_the_recipes_own_settings_are_not_warned_about(recipe, kw, warns, caplog):
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.cfg = TrainConfig(model_path=PATHS["moss_image"], preview_recipe=recipe, sample_prompts=["a"],
                              probe_every=100, **kw)
    trainer.arch = SimpleNamespace(name="moss_image", label="MOSS-Image", default_sample_steps=30, default_sample_cfg=4.0)
    trainer.edit_pairs = None
    with caplog.at_level("WARNING", logger="rulztrainer"):
        trainer._check_sample_settings()
    assert len(caplog.records) == warns


def test_the_command_line_preset_keeps_the_recipes_probe_values():
    from rulztrainer.config import apply_preset

    saved = {"probe_steps": 10, "probe_cfg": 2.0}
    new = apply_preset({**saved, "preview_recipe": "fizgig"}, "identity")
    assert (new["probe_steps"], new["probe_cfg"]) == (10, 2.0)
    old = apply_preset(dict(saved), "identity")  # a config from before the recipe: the preset's own, as it was
    assert (old["probe_steps"], old["probe_cfg"]) == (8, 1.0)
