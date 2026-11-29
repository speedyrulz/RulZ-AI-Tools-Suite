"""Core tests: masked losses, windows, cache manifests, timesteps, config."""
import fakes  # noqa: F401  (sets sys.path when no conftest does)
import numpy as np
import pytest
import torch

from rulzmusic.core.cache import CacheManifest, is_valid, read_manifest, write_manifest
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.losses import masked_ce, masked_mse
from rulzmusic.core.timesteps import apply_shift, sample_timesteps
from rulzmusic.core.window import Window, pick_window


# --- masking -------------------------------------------------------------------------------------

def test_masked_mse_ignores_padding_and_empty_rows():
    g = torch.Generator().manual_seed(0)
    pred, target = torch.randn(3, 6, 4, generator=g), torch.randn(3, 6, 4, generator=g)
    mask = torch.ones(3, 6, dtype=torch.bool)
    mask[0, 4:] = False
    mask[2, :] = False  # fully masked row
    base = masked_mse(pred, target, mask)
    p2, t2 = pred.clone(), target.clone()
    p2[~mask] = 1e6
    t2[~mask] = float("nan")
    assert torch.equal(masked_mse(p2, t2, mask), base)
    # a fully masked row contributes nothing: same as dropping it
    assert torch.allclose(base, masked_mse(pred[:2], target[:2], mask[:2]))
    assert masked_mse(pred, target, torch.zeros(3, 6, dtype=torch.bool)).item() == 0.0


def test_masked_mse_mean_is_over_unmasked_elements():
    pred, target = torch.ones(1, 4, 2), torch.zeros(1, 4, 2)
    mask = torch.tensor([[True, True, False, False]])
    assert masked_mse(pred, target, mask).item() == pytest.approx(1.0)


@pytest.mark.parametrize("codebooks", [0, 3])
def test_masked_ce_ignores_padding_and_empty_rows(codebooks):
    g = torch.Generator().manual_seed(1)
    shape = (3, 6, codebooks, 9) if codebooks else (3, 6, 9)
    logits = torch.randn(*shape, generator=g)
    targets = torch.randint(0, 9, shape[:-1], generator=g)
    mask = torch.ones(3, 6, dtype=torch.bool)
    mask[1, 3:] = False
    mask[2, :] = False
    base = masked_ce(logits, targets, mask)
    l2, t2 = logits.clone(), targets.clone()
    l2[~mask] = 1e6
    t2[~mask] = -100  # out of range on purpose
    assert torch.equal(masked_ce(l2, t2, mask), base)
    assert torch.allclose(base, masked_ce(logits[:2], targets[:2], mask[:2]))
    assert masked_ce(logits, targets, torch.zeros(3, 6, dtype=torch.bool)).item() == 0.0


# --- windows -------------------------------------------------------------------------------------

def test_windows_random_are_aligned_and_inside_the_song():
    rng = np.random.default_rng(0)
    seen_starts = set()
    for song in (50, 97, 400):
        for _ in range(200):
            w = pick_window(rng, song, max_length=30, multiple=8)
            assert w.length == 24 and w.length % 8 == 0
            assert 0 <= w.start and w.end <= song
            seen_starts.add(w.start)
    assert len(seen_starts) > 10


def test_short_song_is_returned_whole():
    rng = np.random.default_rng(0)
    for policy in ("random", "head", "tail", "whole"):
        assert pick_window(rng, 21, max_length=32, multiple=8, policy=policy) == Window(0, 21, 21)


def test_window_policies():
    rng = np.random.default_rng(0)
    assert pick_window(rng, 100, 32, 8, "head") == Window(0, 32, 100)
    assert pick_window(rng, 100, 32, 8, "tail") == Window(68, 32, 100)
    assert pick_window(rng, 100, 32, 8, "whole") == Window(0, 100, 100)
    with pytest.raises(ValueError):
        pick_window(rng, 100, 32, 8, "middle")


def test_window_seconds_round_trip():
    w = Window.from_seconds(2.0, 30.0, 180.0, frame_rate=25.0)
    assert w == Window(50, 750, 4500)
    assert w.to_seconds(25.0) == (2.0, 30.0)


# --- manifest ------------------------------------------------------------------------------------

def _manifest(**over):
    data = dict(family="ace", variant="base", stage="acoustic", fields={"latents": "a1", "text": "b1"})
    data.update(over)
    return CacheManifest(**data)


def test_manifest_valid_and_round_trips(tmp_path):
    write_manifest(tmp_path, _manifest())
    ok, reasons = is_valid(read_manifest(tmp_path), _manifest())
    assert ok and reasons == []


def test_manifest_invalid_reasons():
    ok, reasons = is_valid(_manifest(), _manifest(variant="turbo"))
    assert not ok and any("variant" in r for r in reasons)
    ok, reasons = is_valid(_manifest(), _manifest(fields={"latents": "a2", "text": "b1"}))
    assert not ok and any("latents" in r and "changed" in r for r in reasons)
    ok, reasons = is_valid(_manifest(fields={"latents": "a1"}), _manifest())
    assert not ok and any("text" in r and "missing" in r for r in reasons)
    ok, reasons = is_valid(None, _manifest())
    assert not ok and reasons


def test_manifest_write_is_atomic_and_leaves_no_temp_file(tmp_path):
    write_manifest(tmp_path, _manifest())
    write_manifest(tmp_path, _manifest(variant="sft"))
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]
    assert read_manifest(tmp_path).variant == "sft"
    (tmp_path / "manifest.json").write_text("{broken", encoding="utf-8")
    assert read_manifest(tmp_path) is None


# --- timesteps -----------------------------------------------------------------------------------

def test_shift_formula():
    s = torch.tensor([0.1, 0.5, 0.9])
    assert torch.allclose(apply_shift(s, 1.0), s)
    assert torch.allclose(apply_shift(s, 3.0), 3 * s / (1 + 2 * s))
    assert apply_shift(torch.tensor(0.5), 3.0).item() == pytest.approx(0.75)


@pytest.mark.parametrize("mode", ["logit_normal", "uniform", "reference"])
@pytest.mark.parametrize("shift", [1.0, 3.0])
def test_timesteps_reproducible_and_inside_unit_interval(mode, shift):
    stage = fakes.FakeFlowStage()
    stage.reference_timesteps = lambda n, gen: torch.rand(n, generator=gen)

    def draw(seed):
        gen = torch.Generator().manual_seed(seed)
        return sample_timesteps(5000, gen, mode, std=3.0, shift=shift, reference=stage.reference_timesteps)

    a, b, c = draw(7), draw(7), draw(8)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.dtype == torch.float32 and a.min() > 0 and a.max() < 1


def test_timesteps_shift_moves_toward_noise_and_reference_needs_callable():
    gen = torch.Generator().manual_seed(0)
    plain = sample_timesteps(2000, gen, "uniform")
    gen = torch.Generator().manual_seed(0)
    shifted = sample_timesteps(2000, gen, "uniform", shift=3.0)
    assert shifted.mean() > plain.mean()
    with pytest.raises(ValueError):
        sample_timesteps(4, gen, "reference")
    with pytest.raises(ValueError):
        sample_timesteps(4, gen, "cosine")


# --- config --------------------------------------------------------------------------------------

def test_config_from_dict_and_yaml(tmp_path):
    cfg = LoopConfig.from_dict({"steps": 5, "lr_scheduler": "cosine", "caption_dropout": 0.1})
    assert cfg.steps == 5 and cfg.lr_scheduler == "cosine"
    (tmp_path / "c.yaml").write_text("steps: 7\nlr: 0.001\ntimestep_mode: uniform\n", encoding="utf-8")
    cfg = LoopConfig.from_yaml(tmp_path / "c.yaml")
    assert (cfg.steps, cfg.lr, cfg.timestep_mode) == (7, 0.001, "uniform")
    with pytest.raises(ValueError):
        LoopConfig.from_dict({"stepz": 1})
    with pytest.raises(ValueError):
        LoopConfig.from_dict({"lr_scheduler": "step"})
