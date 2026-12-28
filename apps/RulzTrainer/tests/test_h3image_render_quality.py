"""MiniMax-H3-Image render quality: samples rendered big and saved smaller (sample_downscale), the family's size
defaults on the Train tab, the step-count warning (Arch.distilled_sample_steps) and the LCM-style sampler option
(sample_sampler). CPU only, with stand-in models."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs  # noqa: E402
from rulztrainer import int8_attention as I8  # noqa: E402
from rulztrainer import remoterender  # noqa: E402
from rulztrainer.config import (ARCH_SAMPLE_SIZE, GENERIC_SAMPLE_SIZE, SAMPLE_MP_CHOICES, TrainConfig,  # noqa: E402
                                sample_size_defaults)
from rulztrainer.h3image import sampler as S  # noqa: E402
from rulztrainer.h3image.sampler import sample  # noqa: E402
from rulztrainer.trainer import (RenderJob, SampleSlot, Trainer, _Board, distilled_steps_message,  # noqa: E402
                                 reduce_render)

from test_h3image_speed_boost import GRID, MASK, EMB, Recorder  # noqa: E402


@pytest.fixture(autouse=True)
def _reset():
    I8.configure(False)
    I8._STATE.update(fn=None, broken=False)
    I8._WARNED.clear()
    yield
    I8.configure(False)


# the stand-in model reads its latent as bf16 (as the sampler hands it over), so its x0 is exact to bf16's rounding
BF16 = 8e-3


def run(model, size=1024, steps=6, seed=3, neg=False, cfg=1.0, **kw):
    return sample(model, EMB, MASK, EMB if neg else None, MASK if neg else None, width=size, height=size, steps=steps,
                  cfg=cfg, seed=seed, device="cpu", **kw)


class Drift:
    """A deterministic stand-in whose velocity is not the exact one (so the Euler path is exercised for real)."""

    latent_channels = 24
    pdd_steps = 3

    def __call__(self, x, t, embeds, mask, sigma_next=None, **kw):
        return 0.3 * x.float() + 0.1 * (t / 1000.0) + (0.0 if sigma_next is None else 0.05 * sigma_next)


def reference_euler(model, size=1024, steps=6, seed=3):
    """The sampler as it was before the LCM option: the start noise, then x + (sigma_next - sigma) * v."""
    gen = torch.Generator("cpu").manual_seed(seed)
    h = w = size // 32 * 2
    x = torch.randn((1, model.latent_channels, h, w), generator=gen)
    sig = S.h3image_sigmas(steps)
    for i in range(steps):
        s, sn = float(sig[i]), float(sig[i + 1])
        pred = model(x.to(torch.bfloat16), s * 1000.0, EMB, MASK, sigma_next=sn)
        x = x + (sn - s) * pred.float()
    return x


# ---------------------------------------------------------------- Euler stays what it was
def test_euler_is_unchanged_by_the_new_options():
    ref = reference_euler(Drift())
    assert run(Drift()).equal(ref)
    assert run(Drift(), sampler="euler").equal(ref)
    assert run(Drift(), sampler="euler", lcm_noise=0.1, lcm_noise_end=0.2).equal(ref)  # (the noise settings only mean
    #                                                                                      something with lcm)


def test_an_unknown_sampler_is_refused():
    with pytest.raises(ValueError, match="euler or lcm"):
        run(Recorder(), sampler="dpm")


# ---------------------------------------------------------------- the LCM-style step
def test_lcm_strengths_run_in_a_line_from_first_to_last():
    assert S.lcm_strengths(5, 0.95, 0.90) == pytest.approx([0.95, 0.9375, 0.925, 0.9125, 0.90])
    assert S.lcm_strengths(1, 0.7, 0.2) == [0.7]
    assert S.lcm_strengths(2, 0.7, 0.2) == pytest.approx([0.7, 0.2])
    assert S.lcm_strengths(0, 0.7, 0.2) == []


def test_lcm_with_an_exact_model_ends_on_x0():
    m = Recorder(c=0.4)
    out = run(m, sampler="lcm")
    assert out.shape == (1, 24, 64, 64) and torch.allclose(out, torch.full_like(out, 0.4), atol=BF16)
    assert len(m.calls) == 6


def test_lcm_noise_strength_first_and_last_values():
    """Each call after the first sees x = (1 - sigma) * x0 + sigma * s * eps with x0 = c exactly, so the noise part's
    std over the latent is sigma * s: the strength is read back as std / sigma (step 1 = the first noisy step)."""
    m = Recorder(c=0.4)
    run(m, sampler="lcm", lcm_noise=0.95, lcm_noise_end=0.90)
    s = [m.calls[i][4] / (m.calls[i][1] / 1000.0) for i in range(1, 6)]
    assert s[0] == pytest.approx(0.95, abs=0.01) and s[-1] == pytest.approx(0.90, abs=0.01)
    assert s == pytest.approx([0.95, 0.9375, 0.925, 0.9125, 0.90], abs=0.012)
    m = Recorder(c=0.4)
    run(m, sampler="lcm", lcm_noise=0.5, lcm_noise_end=0.5)
    assert [m.calls[i][4] / (m.calls[i][1] / 1000.0) for i in range(1, 6)] == pytest.approx([0.5] * 5, abs=0.01)
    m = Recorder(c=0.4)
    run(m, sampler="lcm", lcm_noise=0.0, lcm_noise_end=0.0)  # no fresh noise: a straight line to x0 each step
    assert all(c[4] < 1e-4 for c in m.calls[1:])


def test_lcm_fresh_noise_is_a_seeded_cpu_stream_with_its_own_offset():
    """The first fresh noise is the standard normal draw of Generator(seed + 13), not the start noise's stream (seed)."""
    seen = []

    class Spy(Recorder):
        def __call__(self, x, t, e, mk, sigma_next=None, **kw):
            seen.append(x.float().clone())
            return super().__call__(x, t, e, mk, sigma_next=sigma_next, **kw)

    run(Spy(c=0.4), sampler="lcm", seed=11)
    sig = S.h3image_sigmas(6)
    eps = torch.randn((1, 24, 64, 64), generator=torch.Generator("cpu").manual_seed(11 + 13))
    expect = (1 - float(sig[1])) * 0.4 + float(sig[1]) * 0.95 * eps
    # (x0 is c up to bf16's rounding of the latent the stand-in reads, and the stand-in receives a bf16 cast)
    assert torch.allclose(seen[1], expect, atol=4e-2)
    assert not torch.allclose(seen[1], (1 - float(sig[1])) * 0.4 + float(sig[1]) * 0.95 * torch.randn(
        (1, 24, 64, 64), generator=torch.Generator("cpu").manual_seed(11)), atol=4e-2)  # not the start noise's stream
    start = torch.randn((1, 24, 64, 64), generator=torch.Generator("cpu").manual_seed(11))
    assert torch.allclose(seen[0], start.to(torch.bfloat16).float())


def test_lcm_is_repeatable_and_seed_dependent():
    a, b = run(Drift(), sampler="lcm", seed=5), run(Drift(), sampler="lcm", seed=5)
    assert a.equal(b)
    assert not a.equal(run(Drift(), sampler="lcm", seed=6))
    assert not a.equal(run(Drift(), sampler="euler", seed=5))


def test_lcm_works_with_cfg_and_the_speed_boost():
    m = Recorder(c=0.4)
    out = run(m, sampler="lcm", boost=True)
    shapes = [c[0] for c in m.calls]
    assert shapes == [(1, 24, 32, 32)] * 2 + [(1, 24, 64, 64)] * 4
    assert out.shape == (1, 24, 64, 64) and torch.isfinite(out).all()
    assert torch.allclose(out, torch.full_like(out, 0.4), atol=BF16)  # the last step still lands on x0
    again = run(Recorder(c=0.4), sampler="lcm", boost=True)
    assert again.equal(out)
    m = Recorder(c=0.4)
    run(m, sampler="lcm", boost=True, cfg=2.0, neg=True)
    assert len(m.calls) == 12
    for a, b in zip(m.calls[0::2], m.calls[1::2]):
        assert a[0] == b[0] and a[1] == b[1]


def test_lcm_in_steps_other_than_six_and_with_one_step():
    m = Recorder(c=0.4)
    assert torch.allclose(run(m, sampler="lcm", steps=1), torch.full((1, 24, 64, 64), 0.4), atol=3 * BF16)
    m = Recorder(c=0.4)
    assert torch.allclose(run(m, sampler="lcm", steps=3), torch.full((1, 24, 64, 64), 0.4), atol=BF16)
    assert len(m.calls) == 3


def test_the_int8_fallback_rerun_repeats_the_lcm_render(monkeypatch):
    clean = run(Recorder(), sampler="lcm", boost=True)
    monkeypatch.setattr(I8, "drop_after_failure", lambda e: True)
    again = run(Recorder(fail_at=4), sampler="lcm", boost=True)
    assert again.equal(clean)


def test_other_archs_ignore_the_keywords_the_trainer_does_not_send_them(tmp_path):
    """Only a MiniMax-H3-Image run is sent sampler / lcm_noise: render() adds them for that arch alone."""
    calls = []

    class Fake:
        name = "pan2"
        supports_video = False

        def pad_embeds(self, rows):
            return torch.stack(rows), torch.ones(len(rows), rows[0].shape[0], dtype=torch.bool)

        def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
            calls.append(kw)
            return torch.zeros(1, 4, 2, 2)

        def decode_latents(self, vae, lat):
            return torch.zeros(1, 3, 8, 8)

    trainer = render_trainer(tmp_path, Fake(), sample_sampler="lcm")
    trainer._render_round([SampleSlot(object(), "cpu", None)], [job(tmp_path)], torch.ones(1, 3, 4),
                          torch.ones(1, 3, dtype=torch.bool), _Board(trainer.status, ""))
    assert "sampler" not in calls[0] and "lcm_noise" not in calls[0]


# ---------------------------------------------------------------- the saved size
def test_reduce_render_halves_with_an_exact_area_average():
    a = Image.fromarray((torch.arange(4 * 4 * 3).reshape(4, 4, 3) % 256).numpy().astype("uint8"))
    out = reduce_render(a, 2)
    assert out.size == (2, 2)
    px = [a.getpixel((x, y)) for y in range(4) for x in range(4)]
    want = [sum(px[y * 4 + x][c] for y in (0, 1) for x in (0, 1)) / 4 for c in range(3)]
    assert all(abs(out.getpixel((0, 0))[c] - want[c]) <= 0.5 for c in range(3))


def test_reduce_render_sizes_odd_sizes_and_factor_one():
    big = Image.new("RGB", (4096, 4096), (10, 20, 30))
    assert reduce_render(big, 2).size == (2048, 2048)
    assert reduce_render(Image.new("RGB", (2048, 2048)), 2).size == (1024, 1024)
    assert reduce_render(Image.new("RGB", (2049, 1025)), 2).size == (1025, 513)  # a side it does not divide rounds up
    assert reduce_render(Image.new("RGB", (1000, 1500)), 3).size == (334, 500)
    assert reduce_render(Image.new("RGB", (5, 3)), 4).size == (2, 1)
    assert reduce_render(big, 2).getpixel((7, 9)) == (10, 20, 30)
    assert reduce_render(big, 1) is big and reduce_render(big, 0) is big


class RenderArch:
    name = "minimax_h3_image"
    supports_video = False

    def __init__(self, side=16):
        self.calls, self.side = [], side

    def pad_embeds(self, rows):
        return torch.stack(rows), torch.ones(len(rows), rows[0].shape[0], dtype=torch.bool)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        self.calls.append(kw)
        return torch.zeros(1, 4, 2, 2)

    def decode_latents(self, vae, lat):
        # a 16 x 16 picture of vertical stripes: 0 on even columns, 1 on odd ones (a 2 x 2 average is 0.5)
        img = torch.full((1, 3, self.side, self.side), -1.0)
        img[:, :, :, 1::2] = 1.0
        return img


class _Status:
    def __init__(self):
        self.data = {"samples": []}

    def update(self, **kw):
        self.data.update(kw)


def render_trainer(tmp_path, arch, **cfg_kw):
    trainer = object.__new__(Trainer)
    trainer.cfg, trainer.arch, trainer.status = TrainConfig(**cfg_kw), arch, _Status()
    trainer.job_dir, trainer.race, trainer.sample_graphs = tmp_path, None, set()
    return trainer


def job(tmp_path, kind="sample", name="a.png"):
    save_file({"embeds": torch.zeros(3, 4)}, str(tmp_path / "t.safetensors"))
    return RenderJob("p", 32, 32, 6, 1.0, 1, tmp_path / name, "sample 1/1", kind, text_path=tmp_path / "t.safetensors")


def render(tmp_path, jobs, **cfg_kw):
    arch = RenderArch()
    trainer = render_trainer(tmp_path, arch, **cfg_kw)
    paths = trainer._render_round([SampleSlot(object(), "cpu", None)], jobs, torch.ones(1, 3, 4),
                                  torch.ones(1, 3, dtype=torch.bool), _Board(trainer.status, ""))
    return arch, paths


def test_samples_and_probes_are_saved_at_the_downscaled_size(tmp_path):
    jobs = [job(tmp_path, "sample", "s.png"), job(tmp_path, "face", "f.png"), job(tmp_path, "body", "b.png"),
            job(tmp_path, "check:x", "c.png")]
    _, paths = render(tmp_path, jobs, sample_downscale=2)
    for p in paths:
        img = Image.open(p)
        assert img.size == (8, 8)
        assert all(abs(v - 128) <= 1 for v in img.getpixel((3, 3)))  # the stripes averaged to grey: scored as saved


def test_without_a_downscale_the_picture_is_saved_as_rendered(tmp_path):
    _, paths = render(tmp_path, [job(tmp_path)])
    assert Image.open(paths[0]).size == (16, 16)
    _, paths = render(tmp_path, [job(tmp_path)], sample_downscale=1)
    assert Image.open(paths[0]).size == (16, 16)


def test_self_training_pictures_keep_their_rendered_size(tmp_path):
    _, paths = render(tmp_path, [job(tmp_path, "selftrain")], sample_downscale=2)
    assert Image.open(paths[0]).size == (16, 16)


def test_the_trainer_sends_the_lcm_keywords_to_an_h3_image_arch_only_when_asked(tmp_path):
    arch, _ = render(tmp_path, [job(tmp_path)])
    assert "sampler" not in arch.calls[0]  # euler: the call is what it was
    arch, _ = render(tmp_path, [job(tmp_path)], sample_sampler="lcm", sample_lcm_noise=0.8, sample_lcm_noise_end=0.6)
    assert arch.calls[0]["sampler"] == "lcm" and arch.calls[0]["lcm_noise"] == 0.8
    assert arch.calls[0]["lcm_noise_end"] == 0.6
    arch, _ = render(tmp_path, [job(tmp_path, "face")], sample_sampler="lcm")  # probes too
    assert arch.calls[0]["sampler"] == "lcm"


def test_the_remote_render_recipe_covers_the_new_settings():
    for key in ("sample_downscale", "sample_sampler", "sample_lcm_noise", "sample_lcm_noise_end"):
        assert key in remoterender.RECIPE_FIELDS


# ---------------------------------------------------------------- the config
def test_new_fields_default_and_validate():
    cfg = TrainConfig()
    assert (cfg.sample_downscale, cfg.sample_sampler, cfg.sample_lcm_noise, cfg.sample_lcm_noise_end) == (1, "euler",
                                                                                                          0.95, 0.90)
    for n in (1, 2, 3, 4):
        TrainConfig(sample_downscale=n).validate()
    TrainConfig(sample_downscale=2.0).validate()  # a whole number written as a float (JSON) is fine
    for bad in (0, 5, -1, 2.9, True):
        with pytest.raises(ValueError, match="sample_downscale"):
            TrainConfig(sample_downscale=bad).validate()
    TrainConfig(sample_sampler="lcm").validate()
    with pytest.raises(ValueError, match="sample_sampler"):
        TrainConfig(sample_sampler="heun").validate()
    for key in ("sample_lcm_noise", "sample_lcm_noise_end"):
        TrainConfig(**{key: 0.0}).validate()
        TrainConfig(**{key: 1.0}).validate()
        for bad in (-0.1, 1.1):
            with pytest.raises(ValueError, match=key):
                TrainConfig(**{key: bad}).validate()


def test_an_old_saved_config_loads_with_the_defaults():
    data = TrainConfig().to_dict()
    for key in ("sample_downscale", "sample_sampler", "sample_lcm_noise", "sample_lcm_noise_end"):
        data.pop(key)
    cfg = TrainConfig.from_dict(data)
    assert (cfg.sample_downscale, cfg.sample_sampler) == (1, "euler")
    assert (cfg.sample_lcm_noise, cfg.sample_lcm_noise_end) == (0.95, 0.90)
    again = TrainConfig.from_dict(TrainConfig(sample_downscale=2, sample_sampler="lcm").to_dict())
    assert (again.sample_downscale, again.sample_sampler) == (2, "lcm")


# ---------------------------------------------------------------- the step-count warning
def steps_warnings(caplog, arch_name, **kw):
    caplog.clear()
    fake = SimpleNamespace(cfg=TrainConfig(**{"turbo_lora": "", "model_arch": arch_name, **kw}),
                           arch=archs.arch_by_name(arch_name))
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        Trainer._check_sample_settings(fake)
    return caplog.text


def test_the_arch_attribute():
    assert archs.arch_by_name("minimax_h3_image").distilled_sample_steps == 6
    assert archs.Arch.distilled_sample_steps is None
    assert all(archs.arch_by_name(n).distilled_sample_steps is None for n in archs.ARCH_NAMES
               if n != "minimax_h3_image")


def test_the_step_warning_fires_for_h3_image_at_other_counts(caplog):
    text = steps_warnings(caplog, "minimax_h3_image", sample_prompts=["a photo"], probe_every=0, sample_steps=8)
    assert "Samples render 8 steps, but MiniMax-H3-Image is distilled for 6" in text and "set 6" in text
    text = steps_warnings(caplog, "minimax_h3_image", sample_prompts=["a photo"], probe_every=0, sample_steps=6,
                          probe_steps=8)
    assert text == ""  # probes are off: only the settings that render count
    text = steps_warnings(caplog, "minimax_h3_image", sample_prompts=[], probe_every=25, sample_steps=6, probe_steps=8)
    assert "Probes render 8 steps, but MiniMax-H3-Image is distilled for 6" in text
    assert distilled_steps_message("Samples", 8, 6, "MiniMax-H3-Image") == (
        "Samples render 8 steps, but MiniMax-H3-Image is distilled for 6: other counts interpolate its schedule and "
        "Euler overcooks; set 6")


def test_the_step_warning_is_quiet_at_six_and_for_other_families(caplog):
    both = dict(sample_prompts=["a photo"], probe_every=25, sample_cfg=1.0, probe_cfg=1.0)
    assert steps_warnings(caplog, "minimax_h3_image", sample_steps=6, probe_steps=6, **both) == ""
    assert "distilled for" not in steps_warnings(caplog, "krea2", sample_steps=8, probe_steps=8, **both)
    assert "distilled for" not in steps_warnings(caplog, "moss_image", sample_steps=12, probe_steps=8, **both)
    assert "distilled for" not in steps_warnings(caplog, "p_h3_image", sample_steps=12, probe_steps=12, **both)


# ---------------------------------------------------------------- the family switch on the Train tab
def headless():
    import webui

    return webui.headless_form()


def sizes(f):
    return (f.w["sample_aspect"].value, f.w["sample_mp"].value, f.w["probe_size"].value,
            f.w["sample_downscale"].value)


H3 = "MiniMax-H3-Image"


def test_the_sample_resolution_list_reaches_16_mp():
    assert SAMPLE_MP_CHOICES[-1] == 16.0 and 16.0 in SAMPLE_MP_CHOICES and 4.0 in SAMPLE_MP_CHOICES
    import webui

    assert webui.aspect_size("1:1", 16.0) == (4096, 4096)
    assert webui.size_aspect(4096, 4096) == ("1:1", 16.0)
    assert webui.size_aspect(1024, 1024) == ("1:1", 1.0)
    assert 16.0 in webui.SAMPLE_MP_OPTIONS


def test_picking_h3_image_moves_the_defaults_and_leaving_moves_them_back():
    f = headless()
    assert sizes(f) == ("1:1", 1.0, 1024, 1)
    f.w["model_preset"].value = H3
    assert sizes(f) == ("1:1", 16.0, 2048, 2)
    cfg = f.to_config()
    assert (cfg.sample_width, cfg.sample_height, cfg.probe_size, cfg.sample_downscale) == (4096, 4096, 2048, 2)
    f.w["model_preset"].value = "Krea-2-Raw"
    assert sizes(f) == ("1:1", 1.0, 1024, 1)
    cfg = f.to_config()
    assert (cfg.sample_width, cfg.sample_height, cfg.probe_size, cfg.sample_downscale) == (1024, 1024, 1024, 1)


def test_values_the_user_changed_stay_on_a_family_switch():
    f = headless()
    f.w["sample_mp"].value = 2.0
    f.w["probe_size"].value = 768
    f.w["model_preset"].value = H3
    assert sizes(f) == ("1:1", 2.0, 768, 2)  # only the downscale was still the old family's
    f.w["sample_downscale"].value = 3
    f.w["model_preset"].value = "Krea-2-Raw"
    assert sizes(f) == ("1:1", 2.0, 768, 3)
    g = headless()
    g.w["sample_aspect"].value = "2:3"
    g.w["model_preset"].value = H3
    assert sizes(g) == ("2:3", 16.0, 2048, 2)  # the aspect ratio is the user's


def test_a_loaded_config_is_not_moved():
    f = headless()
    f.from_config(TrainConfig(model_arch="minimax_h3_image", model_path="MiniMaxAI/MiniMax-H3-Image",
                              sample_width=1024, sample_height=1024, probe_size=512))
    assert sizes(f) == ("1:1", 1.0, 512, 1)
    f2 = headless()
    f2.from_config(TrainConfig(sample_width=4096, sample_height=4096, probe_size=2048, sample_downscale=2,
                               sample_sampler="lcm", sample_lcm_noise=0.8))
    assert sizes(f2) == ("1:1", 16.0, 2048, 2)
    cfg = f2.to_config()
    assert (cfg.sample_sampler, cfg.sample_lcm_noise, cfg.sample_lcm_noise_end) == ("lcm", 0.8, 0.9)


def test_family_size_table():
    assert sample_size_defaults("minimax_h3_image") == ARCH_SAMPLE_SIZE["minimax_h3_image"]
    assert sample_size_defaults("krea2") == GENERIC_SAMPLE_SIZE
    assert sample_size_defaults("krea2") is not GENERIC_SAMPLE_SIZE
    d = TrainConfig()
    assert (GENERIC_SAMPLE_SIZE["probe_size"], GENERIC_SAMPLE_SIZE["sample_downscale"]) == (d.probe_size,
                                                                                            d.sample_downscale)
    assert GENERIC_SAMPLE_SIZE["sample_mp"] * 1024 * 1024 == d.sample_width * d.sample_height


# ---------------------------------------------------------------- the Wizard
def test_the_wizard_recommends_the_h3_image_sizes():
    import webui

    cfg = TrainConfig(model_arch="minimax_h3_image", model_path="MiniMaxAI/MiniMax-H3-Image")
    r = webui.wizard_recommendations(cfg, "character", [], None)
    assert r["sample_steps"][0] == 6 and r["sample_mp"][0] == 16.0 and r["sample_downscale"][0] == 2
    assert r["probe_size"][0] == 2048
    assert "16 MP" in r["sample_mp"][1] and "1 MP" in r["sample_mp"][1]
    r = webui.wizard_recommendations(cfg, "style", [], None)
    assert "probe_size" not in r and r["sample_mp"][0] == 16.0  # a style has no probes
    other = webui.wizard_recommendations(TrainConfig(), "character", [], None)
    assert not {"sample_mp", "sample_downscale", "probe_size"} & set(other)
