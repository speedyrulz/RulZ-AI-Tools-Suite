"""Conditional Embedding Perturbation (cep_gamma, rulztrainer/cep.py): the noise's size, what stays zero, the config's
checks, and real runs on a tiny model: off changes nothing, on changes the text features alone, a resume goes on with it."""
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs, cep  # noqa: E402
from rulztrainer import race as R  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

from test_run_safety import _go, _job, rig  # noqa: E402,F401  (rig: the tiny-model fixture)


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_the_noise_is_gamma_percent_of_each_tokens_rms():
    x = torch.randn(2, 4, 20_000, generator=_gen(1)) * torch.tensor([0.1, 1.0, 30.0, 500.0]).view(1, 4, 1)
    d = cep.perturb(x, 2.0, _gen()) - x
    rms = x.square().mean(-1).sqrt()
    assert torch.allclose(d.square().mean(-1).sqrt() / rms, torch.full((2, 4), 0.02), rtol=0.03)
    assert (d.abs().amax(-1) <= rms * 0.02 * 3 ** 0.5 * 1.001).all()  # uniform: bounded


def test_padding_stays_zero_and_does_not_shrink_the_noise():
    x = torch.randn(1, 3, 20_000, generator=_gen(1))
    x[0, 1, 5_000:] = 0  # SDXL's pooled row: narrower than the hidden states, zero-padded
    x[0, 2] = 0  # a shorter caption's row
    out = cep.perturb(x, 2.0, _gen())
    assert (out[x == 0] == 0).all() and torch.isfinite(out).all()
    d = (out - x)[0, 1, :5_000]
    assert float(d.square().mean().sqrt() / x[0, 1, :5_000].square().mean().sqrt()) == pytest.approx(0.02, rel=0.05)


def test_parts_are_measured_apart_and_the_input_is_left_alone():
    x = torch.cat([torch.randn(1, 2, 4096), torch.randn(1, 2, 2048) * 100], dim=-1).to(torch.bfloat16)
    before = x.clone()
    out = cep.perturb(x, 10.0, _gen(), archs.arch_by_name("ltx2").text_parts)
    assert out.dtype == x.dtype and out.shape == x.shape and torch.equal(x, before)
    d = (out.float() - x.float())
    assert float(d[..., :4096].square().mean().sqrt()) == pytest.approx(0.1, rel=0.1)
    assert float(d[..., 4096:].square().mean().sqrt()) == pytest.approx(10.0, rel=0.1)


@pytest.mark.parametrize("shape", [(2, 5, 12, 64), (2, 6, 5, 64), (1, 0, 64)])  # Krea 2, FIBO, an empty prompt
def test_every_familys_layout_goes_through(shape):
    x = torch.randn(shape)
    out = cep.perturb(x, 2.0, _gen())
    assert out.shape == x.shape and (not x.numel() or not torch.equal(out, x))


def test_config_and_race():
    assert TrainConfig().cep_gamma == 0.0
    for ok in (0.0, 2.0, cep.GAMMA_MAX):
        TrainConfig(dataset_dir="a", cep_gamma=ok).validate()
    for bad in (-1.0, 15.5, float("nan")):
        with pytest.raises(ValueError, match="cep_gamma"):
            TrainConfig(dataset_dir="a", cep_gamma=bad).validate()
    assert "cep_gamma" in R.ALLOWED and R.parse_overrides("cep_gamma=2") == {"cep_gamma": 2.0}


def _run(cfg, name, monkeypatch, **kw):
    """(the LoRA, every training forward's (noised latents, text features)) of a run of its own."""
    import dataclasses

    seen, real = [], T.Trainer._forward

    def forward(self, model, noisy, t, embeds, mask, refs, **k):
        seen.append((noisy.detach().clone(), embeds.detach().clone()))
        return real(self, model, noisy, t, embeds, mask, refs, **k)

    cfg = dataclasses.replace(cfg, job_name=name, **kw)
    with monkeypatch.context() as m:
        m.setattr(T.Trainer, "_forward", forward)
        _go(cfg)
    return load_file(str(_job(cfg) / f"{name}.safetensors")), seen


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_a_run_gets_noise_on_its_text_alone(rig, monkeypatch):
    cfg, _, _ = rig
    from test_run_safety import _prepare

    _prepare(cfg)
    monkeypatch.setattr("test_run_safety._prepare", lambda c: None)  # every run reads the same cache
    off, seen_off = _run(cfg, "off", monkeypatch)
    on, seen_on = _run(cfg, "on", monkeypatch, cep_gamma=2.0)
    again, _ = _run(cfg, "again", monkeypatch, cep_gamma=2.0)
    assert len(seen_off) == len(seen_on) == 6
    for (lat_a, txt_a), (lat_b, txt_b) in zip(seen_off, seen_on):
        assert torch.equal(lat_a, lat_b)  # the same pictures, timesteps and latent noise
        assert not torch.equal(txt_a, txt_b)
        assert float((txt_a - txt_b).float().square().mean().sqrt()) < 0.05
    assert not _same(off, on) and _same(on, again)


def test_a_resume_goes_on_with_the_noise_of_its_steps(rig, monkeypatch):
    cfg, _, _ = rig
    assert len({cep.draw_seed(s, i, b) for s in (0, 1) for i in range(50) for b in range(4)}) == 400
    drawn, real = [], cep.draw_seed
    monkeypatch.setattr(cep, "draw_seed", lambda *a: drawn.append(real(*a)) or drawn[-1])
    _run(cfg, "whole", monkeypatch, cep_gamma=2.0)
    whole = drawn[:]
    drawn.clear()
    _run(cfg, "first", monkeypatch, cep_gamma=2.0, steps=3, save_state=True)
    state = Path(cfg.output_dir) / "first" / "state_000003"
    _run(cfg, "rest", monkeypatch, cep_gamma=2.0, resume_state=str(state))
    assert len(whole) == 6 and drawn == whole  # steps 1-3 of the first run, then 4-6 of the resumed one
