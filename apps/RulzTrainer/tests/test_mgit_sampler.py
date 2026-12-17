"""Ostris MGIT's sampler (rulztrainer/mgit/sampler.py): the same seed gives the codes of the model card's own generate
(tests/fixtures/mgit/mgit_golden.pt, see make_mgit_golden.py)."""
import sys
from pathlib import Path

import pytest
import torch

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mgit"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(FIXTURES)]
import tiny  # noqa: E402

from rulztrainer.mgit import loading as LD  # noqa: E402
from rulztrainer.mgit import sampler as S  # noqa: E402
from rulztrainer.mgit import tokenizer as T  # noqa: E402

H, W = (v * 16 for v in tiny.GRID)


@pytest.fixture(scope="module")
def golden():
    return torch.load(FIXTURES / "mgit_golden.pt", weights_only=True)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tiny.write(tmp_path_factory.mktemp("mgit") / "tiny.safetensors")
    return LD.load_transformer_file(path, "cpu", "none", dtype=torch.float32)


def prompts():
    raw = tiny.inputs()
    table = tiny.state()[LD.EMBED_KEY]
    return table[raw["ids"]], raw["valid"], table[raw["ids"][:1, :3]], raw["valid"][:1, :3]


def sample(model, rows=slice(None), **kw):
    pos, mask, neg, neg_mask = prompts()
    return S.sample(model, pos[rows], mask[rows], neg, neg_mask,
                    **{**dict(width=W, height=H, steps=7, cfg=3.5, seed=42, device="cpu"), **kw})


def test_the_same_seed_gives_ostris_codes(model, golden):
    codes = sample(model, cfg=1.0)
    assert codes.dtype == torch.float32 and codes.shape == (2, tiny.GROUPS, *tiny.GRID)
    assert torch.equal(T.from_house(codes), golden["sampled_no_cfg"])


def test_the_same_seed_gives_ostris_codes_with_guidance(model, golden):
    """(the goldens' negative prompt is each row's own first three tokens)"""
    raw = tiny.inputs()
    pos, mask, *_ = prompts()
    neg = tiny.state()[LD.EMBED_KEY][raw["ids"][:, :3]]
    codes = S.sample(model, pos, mask, neg, raw["valid"][:, :3], width=W, height=H, steps=7, cfg=3.5, seed=42,
                     device="cpu")
    assert torch.equal(T.from_house(codes), golden["sampled"])
    assert not torch.equal(golden["sampled"], golden["sampled_no_cfg"])


def test_the_same_seed_gives_ostris_codes_when_a_step_draws_in_several_chunks(model, golden):
    h, w = tiny.BIG_GRID
    assert 2 * h * w * tiny.GROUPS > 4 * S.DRAW_CHUNK and h * w * tiny.GROUPS % S.DRAW_CHUNK  # (one holds both rows)
    raw = tiny.inputs()
    pos, mask, *_ = prompts()
    codes = S.sample(model, pos, mask, pos[:, :3], raw["valid"][:, :3], width=w * 16, height=h * 16, steps=3, cfg=3.5,
                     seed=42, device="cpu")
    assert torch.equal(T.from_house(codes), golden["sampled_big"].long())


def test_seed_steps_and_progress(model):
    seen = []
    one = sample(model, slice(0, 1), progress=lambda i, n: seen.append((i, n)))
    assert seen == [(i, 7) for i in range(1, 8)]
    assert one.shape == (1, tiny.GROUPS, *tiny.GRID) and one.min() >= 0 and one.max() < tiny.CODEBOOK
    assert torch.equal(one, sample(model, slice(0, 1))) and not torch.equal(one, sample(model, slice(0, 1), seed=43))
    n = one.numel()
    sample(model, slice(0, 1), steps=10 * n, cfg=1.0, progress=lambda i, total: seen.append(total))
    assert seen[-1] == n  # a step locks at least one code, so there are never more steps than codes


def test_no_negative_prompt_is_no_guidance(model):
    pos, mask, _, _ = prompts()
    kw = dict(width=W, height=H, steps=3, seed=1, device="cpu")
    assert torch.equal(S.sample(model, pos, mask, None, None, cfg=3.5, **kw),
                       S.sample(model, pos, mask, None, None, cfg=1.0, **kw))


def test_sizes_are_cut_to_32_px_and_other_families_options_are_ignored(model):
    codes = sample(model, slice(0, 1), width=70, height=40, steps=2, shift=3.0, resolution_shift=True)
    assert codes.shape == (1, tiny.GROUPS, 2, 4)
    assert sample(model, slice(0, 1), width=8, height=8, steps=1).shape == (1, tiny.GROUPS, 2, 2)


def test_a_locked_code_never_changes_and_the_schedule_is_a_cosine(model, monkeypatch):
    grids = []
    real = model.forward_image
    monkeypatch.setattr(model, "forward_image", lambda grid, text: grids.append(grid.clone()) or real(grid, text))
    last = sample(model, slice(0, 1), cfg=1.0, steps=5)
    left = [int((g < 0).sum()) for g in grids]
    assert left == [72, 68, 58, 42, 22]  # int(72 * cos(pi / 2 * s / 5))
    for a, b in zip(grids, grids[1:] + [last]):
        assert torch.equal(a[a >= 0], b[a >= 0])


def test_temperature():
    assert [round(S.step_temperature(1.0, 0.2, s, 5), 6) for s in range(5)] == [1.0, 0.8, 0.6, 0.4, 0.2]
    assert S.step_temperature(0.7, 0.2, 0, 1) == 0.7 and S.step_temperature(1.0, 0.0, 3, 4) == 1e-5


def test_the_coldest_draw_takes_the_best_code(model):
    states = torch.randn(40, tiny.STATE, generator=torch.Generator().manual_seed(0))
    picked = S._draw(model, states, None, 1.0, 1e-5, torch.Generator().manual_seed(0))
    assert torch.equal(picked, model.code_logits(states).argmax(-1))


def test_samples_decode(model, tmp_path):
    vae = LD.load_tokenizer_file(tiny.write(tmp_path / "t.safetensors"), "cpu")
    image = LD.decode_latents(vae, sample(model, slice(0, 1), steps=2))
    assert image.shape == (1, 3, H, W) and image.abs().max() <= 1
