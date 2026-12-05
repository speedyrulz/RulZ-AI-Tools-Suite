"""sample_speed_boost: the first steps of a MiniMax-H3-Image sample render run on a half-size latent, which is then grown
to full size (h3/speed_boost.py, h3image/sampler.py). Off by default and then the render is bit-for-bit what it was;
only the training samples ask for it (never a probe, a self-training picture or a LoRA test)."""
import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import int8_attention as I8  # noqa: E402
from rulztrainer import remoterender  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.h3 import speed_boost as SB  # noqa: E402
from rulztrainer.h3image import sampler as S  # noqa: E402
from rulztrainer.h3image.sampler import sample  # noqa: E402

from test_h3image import HEADS, pair  # noqa: E402

GRID = S.h3image_sigmas(6)


@pytest.fixture(autouse=True)
def _reset():
    I8.configure(False)
    I8._STATE.update(fn=None, broken=False)
    I8._WARNED.clear()
    yield
    I8.configure(False)


# ---------------------------------------------------------------- the helpers' maths
def test_boost_steps():
    assert [SB.boost_steps(n) for n in (6, 9, 2, 1, 3, 0)] == [2, 3, 1, 0, 2, 0]


def test_half_size_is_even_at_least_two_and_about_half():
    assert SB.half_size(64, 64) == (32, 32)
    assert SB.half_size(64, 96) == (32, 48)
    assert SB.half_size(6, 6) == (4, 4)  # 2 * round(1.5), Python rounds half to even: round(1.5) = 2
    assert SB.half_size(2, 2) == (2, 2) and SB.half_size(4, 4) == (2, 2)
    for n in range(2, 200, 2):
        (a, _) = SB.half_size(n, n)
        assert a % 2 == 0 and a >= 2 and abs(a - n / 2) <= 1


def test_the_dct_is_orthonormal():
    for n in (2, 6, 32):
        d = SB._dct(n)
        assert torch.allclose(d @ d.T, torch.eye(n, dtype=torch.float64), atol=1e-12)


def test_shrink_of_white_noise_stays_unit_noise():
    x = torch.randn(1, 24, 64, 64, generator=torch.Generator().manual_seed(0))
    y = SB.shrink(x, 32, 32)
    assert y.shape == (1, 24, 32, 32) and abs(float(y.std()) - 1.0) < 0.03 and abs(float(y.mean())) < 0.03


def test_shrink_of_a_constant_picture_is_r_times_stronger():
    c = torch.full((1, 3, 64, 64), 0.7)
    y = SB.shrink(c, 32, 32)
    assert torch.allclose(y, torch.full((1, 3, 32, 32), 0.7 * 2.0), atol=1e-4)  # r = sqrt(64*64 / (32*32)) = 2
    y = SB.shrink(c, 16, 32)  # r = sqrt(2) * 2 ... = sqrt(4096 / 512)
    assert torch.allclose(y, torch.full((1, 3, 16, 32), 0.7 * math.sqrt(4096 / 512)), atol=1e-4)


def test_grow_of_a_constant_picture_at_zero_noise_is_the_same_constant():
    y = torch.full((1, 3, 32, 32), 0.5)
    out, level = SB.grow(y, 64, 64, 0.0, torch.Generator().manual_seed(1))
    assert out.shape == (1, 3, 64, 64) and level == 0.0
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-4)  # 1/r as strong, times k = r


@pytest.mark.parametrize("s", [0.0, 0.2, 0.5, 0.8875, 1.0])
def test_grow_returns_the_full_grid_and_the_raised_level(s):
    y = torch.randn(1, 4, 32, 48)
    out, level = SB.grow(y, 64, 96, s, torch.Generator().manual_seed(2))
    r = math.sqrt(64 * 96 / (32 * 48))
    k = r / (1 + (r - 1) * s)
    assert out.shape == (1, 4, 64, 96) and level == pytest.approx(k * s) and level <= 1.0 + 1e-9
    if s in (0.0, 1.0):
        assert level == pytest.approx(s)


def test_grow_is_repeatable_from_the_same_generator_seed():
    y = torch.randn(1, 4, 32, 32)
    a, _ = SB.grow(y, 64, 64, 0.5, torch.Generator().manual_seed(5))
    b, _ = SB.grow(y, 64, 64, 0.5, torch.Generator().manual_seed(5))
    assert a.equal(b)


# ---------------------------------------------------------------- the sampler with a recording model
class Recorder:
    """A stand-in H3 Image model: records every call's latent shape and t, and returns the exact velocity towards a
    constant picture c, (x - c) / sigma (sigma = t / 1000), for the sampler's x_next = x + (sigma_next - sigma) * v."""

    latent_channels = 24

    def __init__(self, c=0.4, heads=3, fail_at=None):
        self.c, self.pdd_steps, self.fail_at = c, heads, fail_at
        self.calls = []  # (shape, t, sigma_next, mean, noise std about (1 - sigma) * c)

    def __call__(self, x, t, embeds, mask, sigma_next=None, **kw):
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            self.fail_at = None
            raise RuntimeError("kernel died")
        x = x.float()
        sigma = t / 1000.0
        self.calls.append((tuple(x.shape), t, sigma_next, float(x.mean()), float((x - (1 - sigma) * self.c).std()),
                           float((x - (1 - sigma) * self.c).mean())))
        return (x - self.c) / sigma


EMB, MASK = torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool)


def run(model, boost=None, size=1024, steps=6, cfg=1.0, neg=False, seed=3, **kw):
    extra = {} if boost is None else {"boost": boost}
    return sample(model, EMB, MASK, EMB if neg else None, MASK if neg else None, width=size, height=size, steps=steps,
                  cfg=cfg, seed=seed, device="cpu", **extra, **kw)


def test_the_first_two_of_six_steps_run_at_the_half_grid_and_the_rest_at_full():
    m = Recorder()
    out = run(m, True)
    shapes = [c[0] for c in m.calls]
    assert shapes == [(1, 24, 32, 32)] * 2 + [(1, 24, 64, 64)] * 4 and out.shape == (1, 24, 64, 64)
    assert abs(float(out.mean()) - 0.4) < 1e-3  # the last Euler step lands on c


def test_with_cfg_both_passes_have_matching_sizes():
    m = Recorder()
    run(m, True, cfg=2.0, neg=True)
    assert len(m.calls) == 12
    for a, b in zip(m.calls[0::2], m.calls[1::2]):
        assert a[0] == b[0] and a[1] == b[1]
    assert [c[0][-1] for c in m.calls] == [32] * 4 + [64] * 8


def test_every_call_sees_a_latent_at_its_own_noise_level_before_and_after_the_grow():
    m = Recorder(c=0.4)
    run(m, True)
    for (shape, t, _nxt, mean, std, off) in m.calls:
        sigma = t / 1000.0
        # mean of the whole latent is (1 - sigma) * c: the noise part has no offset; its std is sigma
        assert abs(off) < 0.02, (shape, sigma, off)
        assert abs(std - sigma) < 0.05 * max(sigma, 0.2), (shape, sigma, std)
    # the raised level at the grow, computed here from the formula, not read from the sampler
    s = float(GRID[2])
    r = 2.0
    k = r / (1 + (r - 1) * s)
    assert m.calls[2][1] / 1000.0 == pytest.approx(k * s, rel=1e-6) and k * s > s
    # the steps before it, and the one after, are on the checkpoint's own sigmas / the raised level's next sigma
    assert [c[1] / 1000.0 for c in m.calls[:2]] == pytest.approx([float(GRID[0]), float(GRID[1])], rel=1e-6)
    assert [c[1] / 1000.0 for c in m.calls[3:]] == pytest.approx([float(g) for g in GRID[3:6]], rel=1e-6)
    # every head step still names its own next sigma, the grow step too
    assert [c[2] for c in m.calls] == pytest.approx([float(g) for g in GRID[1:]], rel=1e-6)


def test_the_callers_sigmas_are_never_written():
    sig = torch.tensor([float(g) for g in GRID])
    before = sig.clone()
    run(Recorder(), True, sigmas=sig)
    assert sig.equal(before)


def test_progress_still_reports_every_step():
    seen = []
    run(Recorder(), True, progress=lambda k, n: seen.append((k, n)))
    assert seen == [(i, 6) for i in range(1, 7)]


def test_two_steps_and_one_step_renders():
    m = Recorder()
    run(m, True, steps=2)  # 1 step small, 1 full
    assert [c[0][-1] for c in m.calls] == [32, 64]
    m = Recorder()
    run(m, True, steps=1)  # nothing to boost
    assert [c[0][-1] for c in m.calls] == [64]


def test_the_int8_fallback_rerun_repeats_the_boosted_render(monkeypatch):
    clean = run(Recorder(), True)
    monkeypatch.setattr(I8, "drop_after_failure", lambda e: True)
    broken = Recorder(fail_at=4)  # dies after the grow: the whole render runs again from the same start noise
    again = run(broken, True)
    assert again.equal(clean)
    assert [c[0][-1] for c in broken.calls] == [32, 32, 64, 64] + [32, 32] + [64] * 4


def test_a_tiny_real_model_runs_boosted_at_both_grids():
    model = pair(9)[0]
    enc, mask = torch.randn(1, 5, 40, generator=torch.Generator().manual_seed(1)), torch.ones(1, 5, dtype=torch.bool)
    out = sample(model, enc, mask, None, None, width=256, height=256, steps=HEADS, seed=3, device="cpu", boost=True)
    assert out.shape == (1, 24, 16, 16) and torch.isfinite(out).all()


# ---------------------------------------------------------------- off: nothing changes
def old_sample(model, pos_embeds, pos_mask, *, width, height, steps, seed):
    """The sampler as it was before the setting existed (no neg prompt, plain sigmas)."""
    gen = torch.Generator("cpu").manual_seed(seed)
    h, w = max(2, height // 32 * 2), max(2, width // 32 * 2)
    latents = torch.randn((1, model.latent_channels, h, w), generator=gen)
    sigmas = S.h3image_sigmas(steps, getattr(model, "pdd_sigmas", None))
    heads = getattr(model, "pdd_steps", 1) > 1
    with torch.no_grad():
        for i in range(len(sigmas) - 1):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
            step = {"sigma_next": sigma_next} if heads else {}
            pred = model(latents.to(torch.bfloat16), sigma * 1000.0, pos_embeds, pos_mask, **step)
            latents = latents + (sigma_next - sigma) * pred.float()
    return latents


def test_boost_off_is_bit_identical_to_no_argument_and_to_the_old_loop():
    model = pair(9)[0]
    enc, mask = torch.randn(1, 5, 40, generator=torch.Generator().manual_seed(1)), torch.ones(1, 5, dtype=torch.bool)
    kw = dict(width=256, height=192, steps=HEADS, seed=3, device="cpu")
    plain = sample(model, enc, mask, None, None, **kw)
    off = sample(model, enc, mask, None, None, boost=False, **kw)
    assert torch.equal(plain, off)
    assert torch.equal(plain, old_sample(model, enc, mask, width=256, height=192, steps=HEADS, seed=3))
    on = sample(model, enc, mask, None, None, boost=True, **kw)
    assert on.shape == plain.shape and not torch.equal(on, plain)


def test_boost_off_with_the_recorder_matches_the_old_loop_exactly():
    m = Recorder()
    got = run(m, False)
    assert [c[0] for c in m.calls] == [(1, 24, 64, 64)] * 6
    assert torch.equal(got, old_sample(Recorder(), EMB, MASK, width=1024, height=1024, steps=6, seed=3))
    assert torch.equal(got, run(Recorder()))


# ---------------------------------------------------------------- the setting and the jobs
def test_config_default_roundtrip_and_remote_recipe():
    assert TrainConfig().sample_speed_boost is False
    assert TrainConfig.from_dict({"sample_speed_boost": True}).sample_speed_boost is True
    assert TrainConfig.from_dict(TrainConfig.from_dict({"sample_speed_boost": True}).to_dict()).sample_speed_boost is True
    assert "sample_speed_boost" in remoterender.RECIPE_FIELDS
    base = TrainConfig().to_dict()
    assert remoterender.recipe_hash(base, {}) != remoterender.recipe_hash({**base, "sample_speed_boost": True}, {}) \
        if hasattr(remoterender, "recipe_hash") else True


def make_job(**kw):
    from rulztrainer.trainer import RenderJob

    return RenderJob("a cat", 512, 512, 6, 1.0, 1, Path("jobs/x/samples/s.png"), "sample 1/1", **kw)


def test_renderjob_boost_survives_the_remote_render_json_round_trip(tmp_path):
    from rulztrainer.trainer import RenderJob

    job = make_job(boost=True)
    d = json.loads(json.dumps(remoterender.job_to_dict(job, Path("jobs/x"))))
    assert d["boost"] is True
    back = remoterender.job_from_dict(d, tmp_path)
    assert back.boost is True and RenderJob.__dataclass_fields__["boost"].default is False
    off = remoterender.job_from_dict(json.loads(json.dumps(remoterender.job_to_dict(make_job(), Path("jobs/x")))), tmp_path)
    assert off.boost is False
    d.pop("boost")  # a round from an older PC
    assert remoterender.job_from_dict(d, tmp_path).boost is False


def test_a_boosted_job_has_its_own_compiled_shape_key():
    """A full-size probe of the same size must not mark a boosted sample's graphs (its half-size grid too) as traced,
    or a parallel round would run that grid under the no-recompile stance (Codex review)."""
    plain, boosted = make_job(), make_job(boost=True)
    assert (plain.width, plain.height) == (boosted.width, boosted.height)
    assert plain.shape_key != boosted.shape_key
    assert make_job(boost=True).shape_key == boosted.shape_key


def test_only_the_training_sample_jobs_ever_set_boost():
    src = (Path(__file__).resolve().parents[1] / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    hits = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "RenderJob" \
                        and any(k.arg == "boost" for k in node.keywords):
                    hits.append(fn.name)
    assert set(hits) == {"_sample_jobs"}
    assert "make_job" in (Path(__file__).resolve().parents[1] / "rulztrainer" / "loratest.py").read_text(encoding="utf-8")
    assert "boost" not in (Path(__file__).resolve().parents[1] / "rulztrainer" / "loratest.py").read_text(encoding="utf-8")


def test_the_trainer_asks_for_boost_only_on_h3_image_and_says_so_once_otherwise(caplog):
    import logging

    from rulztrainer.trainer import Trainer

    def stand_in(arch, on=True):
        return SimpleNamespace(cfg=TrainConfig.from_dict({"model_arch": arch, "sample_speed_boost": on}))

    assert Trainer._speed_boost_samples(stand_in("minimax_h3_image")) is True
    assert Trainer._speed_boost_samples(stand_in("minimax_h3_image", on=False)) is False
    other = stand_in("krea2")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert Trainer._speed_boost_samples(other) is False and Trainer._speed_boost_samples(other) is False
    assert len([r for r in caplog.records if "sample_speed_boost" in r.getMessage()]) == 1
