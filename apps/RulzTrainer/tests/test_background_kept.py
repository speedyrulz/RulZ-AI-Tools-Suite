"""background_kept (thinning.py, Krea 2): the token picker, the Krea 2 forward on kept tokens (equal to a full forward
whose attention hides the dropped tokens), the thinned loss (equal to the ordinary region-weighted loss when every
cell is kept), the trainer's draw (its own generator, a fresh RegionBatch per load), the config's refusals, the
memory plan's Windows gigabyte and the metadata."""
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import capabilities, checkpointing as ckpt, measured, runplan, thinning  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.dataset import RegionBatch  # noqa: E402
from rulztrainer.krea2.model import Krea2Transformer, rope_tables  # noqa: E402
from rulztrainer.savemeta import kohya_training_keys  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- picker

def _subject(h=32, w=32, box=(10, 12, 18, 20)):
    s = torch.zeros(h, w, dtype=torch.bool)
    y0, x0, y1, x1 = box
    s[y0:y1, x0:x1] = True
    return s


def test_picker_keeps_the_subject_and_its_ring():
    s = _subject()
    keep = thinning.pick(s, 77, 0.25, torch.Generator().manual_seed(1))
    kept = set(keep.tolist())
    assert set(s.flatten().nonzero().flatten().tolist()) <= kept
    for y, x in ((8, 15), (10, 10), (19, 21), (8, 10), (15, 10)):  # 2 cells away (also diagonally): the ring
        assert y * 32 + x in kept
    ring = F.max_pool2d(s[None, None].float(), 5, stride=1, padding=2)[0, 0].flatten() > 0
    assert set(ring.nonzero().flatten().tolist()) <= kept and not bool(ring[20 * 32 + 22])  # 3 away: not ring
    assert torch.equal(keep, keep.sort().values) and keep.unique().numel() == keep.numel()


def test_picker_rounds_to_64_or_16():
    s = _subject()
    for text_len in (1, 77, 130):
        keep = thinning.pick(s, text_len, 0.25, torch.Generator().manual_seed(0))
        assert (keep.numel() + text_len) % 64 == 0
    small = _subject(16, 16, (5, 5, 9, 9))  # 256 tokens: rounded by 16
    for text_len in (3, 40):
        keep = thinning.pick(small, text_len, 0.25, torch.Generator().manual_seed(0))
        assert (keep.numel() + text_len) % 16 == 0


def test_picker_none_when_nothing_is_left_out():
    assert thinning.pick(torch.ones(16, 16, dtype=torch.bool), 7, 0.25, torch.Generator()) is None
    assert thinning.pick(torch.zeros(16, 16, dtype=torch.bool), 7, 0.25, torch.Generator()) is None  # no subject


def test_picker_same_seed_same_draw_and_the_share():
    s = _subject(64, 64, (20, 20, 40, 36))
    a = thinning.pick(s, 64, 0.25, torch.Generator().manual_seed(thinning.draw_seed(42, 7, 0)))
    b = thinning.pick(s, 64, 0.25, torch.Generator().manual_seed(thinning.draw_seed(42, 7, 0)))
    c = thinning.pick(s, 64, 0.25, torch.Generator().manual_seed(thinning.draw_seed(42, 8, 0)))
    assert torch.equal(a, b) and not torch.equal(a, c)
    core = F.max_pool2d(s[None, None].float(), 5, stride=1, padding=2)[0, 0].flatten() > 0
    n_bg = int((~core).sum())
    counts = torch.zeros(64 * 64)
    for i in range(1000):
        keep = thinning.pick(s, 64, 0.25, torch.Generator().manual_seed(i))
        counts[keep] += 1
    bg_share = float(counts[~core].sum()) / (1000 * n_bg)
    assert 0.24 < bg_share < 0.29  # a quarter, plus what the rounding to 64 adds
    assert float(counts[core].min()) == 1000


# ---------------------------------------------------------------- model

def _krea(seed=0):
    torch.manual_seed(seed)
    m = Krea2Transformer(in_channels=64, num_layers=2, attention_head_dim=16, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=96, timestep_embed_dim=32, text_hidden_dim=40,
                         num_text_layers=3, text_num_attention_heads=4, text_num_key_value_heads=4,
                         text_intermediate_size=56, num_layerwise_text_blocks=1, num_refiner_text_blocks=1,
                         axes_dims_rope=(4, 6, 6))
    with torch.no_grad():  # the zero-initialised tables would hide position and modulation bugs
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    return m.eval()


@pytest.mark.parametrize("padded", [False, True])
def test_keeping_every_token_is_the_full_forward(padded):
    m = _krea()
    h, w = 4, 6
    x, enc = torch.randn(1, 64, h, w), torch.randn(1, 7, 3, 40)
    mask = torch.ones(1, 7, dtype=torch.bool)
    if padded:
        mask[0, 5:] = False
    with torch.no_grad():
        full = m(x, torch.tensor([400.0]), enc, mask)
        kept = m(x, torch.tensor([400.0]), enc, mask, token_keep=torch.arange(h * w))
    assert kept.shape == (1, 64, 1, h * w)
    assert torch.allclose(kept.reshape(1, 64, h, w), full, atol=1e-5)


def _masked_full(m, x, t, enc, emask, keep):
    """The full forward written out, with an attention key mask that hides every image token not in `keep` (and the
    padded text): what the thinned forward must equal at the kept tokens."""
    b, _, h, w = x.shape
    dtype = torch.float32
    text_len = enc.shape[1]
    sigma = (t.reshape(-1).expand(b) / 1000.0)
    temb = m.time_embed(sigma.to(dtype), dtype)
    temb_mod = m.time_mod_proj(F.gelu(temb, approximate="tanh"))
    text_mask = emask[:, None, None, :] if not bool(emask.all()) else None
    img_vis = torch.zeros(b, h * w, dtype=torch.bool)
    img_vis[:, keep] = True
    key = torch.cat([emask, img_vis], dim=1)[:, None, None, :]
    e = m.txt_in(m.text_fusion(enc, text_mask))
    xs = torch.cat([e, m.img_in(x.flatten(2).transpose(1, 2))], dim=1)
    cos, sin = rope_tables(m.position_ids(text_len, h, w, x.device), m.axes_dims, m.rope_theta)
    for block in m.transformer_blocks:
        xs = block(xs, temb_mod, cos, sin, key)
    out = m.final_layer(xs[:, text_len:], temb)
    return out.transpose(1, 2).reshape(b, 64, h, w)


@pytest.mark.parametrize("padded", [False, True])
def test_thinned_forward_equals_a_masked_full_forward_at_scattered_tokens(padded):
    m = _krea(1)
    h, w = 5, 6
    x, enc, t = torch.randn(1, 64, h, w), torch.randn(1, 6, 3, 40), torch.tensor([650.0])
    emask = torch.ones(1, 6, dtype=torch.bool)
    if padded:
        emask[0, 4:] = False
    keep = torch.tensor([1, 4, 5, 9, 13, 14, 20, 22, 27, 29])  # scattered, not a prefix, last token included
    with torch.no_grad():
        thin = m(x, t, enc, emask, token_keep=keep)
        masked = _masked_full(m, x, t, enc, emask, keep)
        plain = m(x, t, enc, emask)
    want = masked.flatten(2)[:, :, keep]
    assert thin.shape == (1, 64, 1, keep.numel())
    assert torch.allclose(thin[:, :, 0], want, atol=1e-5)
    # not vacuous: hiding the other tokens changes the kept tokens' prediction
    assert not torch.allclose(plain.flatten(2)[:, :, keep], want, atol=1e-3)
    # and the written-out forward is the model's own with nothing hidden
    with torch.no_grad():
        assert torch.allclose(_masked_full(m, x, t, enc, emask, torch.arange(h * w)), plain, atol=1e-5)


def test_positions_travel_with_the_tokens():
    m = _krea(2)
    x = torch.randn(1, 64, 4, 4)
    x[:, :, 0, 0] = x[:, :, 3, 3]  # the same content at the first and the last cell
    keep = torch.tensor([0, 15])
    with torch.no_grad():
        out = m(x, torch.tensor([500.0]), torch.randn(1, 5, 3, 40), None, token_keep=keep)
    assert not torch.allclose(out[0, :, 0, 0], out[0, :, 0, 1], atol=1e-4)


def test_armed_taps_and_batches_are_refused():
    m = _krea()
    m._rz_taps = SimpleNamespace(armed=True)
    with pytest.raises(RuntimeError, match="background_kept"):
        m(torch.randn(1, 64, 4, 4), torch.tensor([500.0]), torch.randn(1, 5, 3, 40), None,
          token_keep=torch.tensor([0, 3]))
    m._rz_taps = None
    with pytest.raises(ValueError, match="batch size 1"):
        m(torch.randn(2, 64, 4, 4), torch.tensor([500.0]), torch.randn(2, 5, 3, 40), None,
          token_keep=torch.tensor([0, 3]))


# ---------------------------------------------------------------- loss

def _off_loss(pred, target, weight, prior, prior_w, base):
    """work_batch's expression without thinning (mse, region_weights, region_prior_weight)."""
    sq = (pred - target).pow(2) * weight
    per = sq.mean(dim=tuple(range(1, sq.ndim)))
    if prior_w > 0:
        pm = prior.float()
        per = per + prior_w * ((pred - base).pow(2) * pm).sum(dim=(1, 2, 3)) / (pm.sum(dim=(1, 2, 3))
                                                                               * pred.shape[1]).clamp(min=1)
    return per


def _thin_loss(pred_k, target, weight, prior, prior_w, base_k, keep):
    """work_batch's expression with thinning: the prediction is the kept cells' already."""
    sq = (pred_k - thinning.take(target, keep)).pow(2) * thinning.kept_weight(weight, keep)
    per = sq.mean(dim=tuple(range(1, sq.ndim)))
    if prior_w > 0:
        pm = thinning.take(prior, keep).float()
        per = per + prior_w * ((pred_k - base_k).pow(2) * pm).sum(dim=(1, 2, 3)) / (pm.sum(dim=(1, 2, 3))
                                                                                   * pred_k.shape[1]).clamp(min=1)
    return per


@pytest.mark.parametrize("prior_w", [0.0, 0.7])
def test_the_thinned_loss_is_the_ordinary_one_with_every_cell_kept(prior_w):
    torch.manual_seed(3)
    h, w = 6, 7
    pred, target, base = (torch.randn(1, 64, h, w) for _ in range(3))
    weight = torch.rand(1, 1, h, w) + 0.2
    weight = weight / weight.mean()
    prior = torch.rand(1, 1, h, w) > 0.5
    keep = torch.arange(h * w)
    off = _off_loss(pred, target, weight, prior, prior_w, base)
    thin = _thin_loss(thinning.take(pred, keep), target, weight, prior, prior_w, thinning.take(base, keep), keep)
    assert torch.allclose(off, thin, rtol=1e-6, atol=1e-7)


def test_a_subset_is_the_weighted_mean_over_the_kept_cells():
    torch.manual_seed(4)
    h, w = 6, 7
    pred, target = torch.randn(1, 64, h, w), torch.randn(1, 64, h, w)
    weight = torch.rand(1, 1, h, w) + 0.2
    keep = torch.tensor([0, 3, 8, 11, 20, 33, 41])
    thin = _thin_loss(thinning.take(pred, keep), target, weight, None, 0.0, None, keep)
    se = (pred - target).pow(2).flatten(2)[0, :, keep]  # [C, K]
    wk = weight.flatten()[keep]
    want = (se * wk).sum() / (wk.sum() * se.shape[0])
    assert torch.allclose(thin[0], want, rtol=1e-6)
    share = thinning.kept_weight_share(weight, keep)
    assert share == pytest.approx(float(wk.sum() / weight.sum()), rel=1e-6)
    assert thinning.kept_weight_share(weight, torch.arange(h * w)) == pytest.approx(1.0)


def test_the_trainer_uses_the_helpers():
    src = (ROOT / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    assert 'keep = getattr(regions, "keep", None) if regions is not None else None' in src
    assert "audio=audio_in, keep=tkeep)" in src
    assert 'tkeep = getattr(regions, "token_keep", None)' in src  # the model runs the tokens, the loss reads cells
    assert "sq = elementwise_loss(cfg.loss_type, pred, thinning.take(target, keep)" in src
    assert "wmap = thinning.kept_weight(wmap, keep)" in src
    assert "edit_batch=any(it.ref is not None for it in batch), keep=tkeep).float()" in src  # the LoRA-off pass
    assert "prior_cells = regions.prior if keep is None else thinning.take(regions.prior, keep)" in src
    assert "self._draw_keep(regions, self.arch.thin_text_len(embeds, mask), thin_frac, step + 1, bk)" in src
    assert "step_elements = sum(job_elements(j) for jobs in per_rep for j in jobs)" in src


# ---------------------------------------------------------------- the trainer's draw

def _regions(has_person=True, h=32, w=32):
    subject = _subject(h, w)
    weight = torch.where(subject, 3.0, 0.3)[None, None]
    weight = weight / weight.mean()
    rm = SimpleNamespace(has_person=has_person)
    return RegionBatch(weight, (~subject)[None, None], [rm], ["t"])


def _drawer(seed=5):
    return SimpleNamespace(cfg=SimpleNamespace(seed=seed), thin_stats=thinning.Stats("quarter"))


def test_the_draw_sets_keep_on_its_own_generator(caplog):
    fake = _drawer()
    torch.manual_seed(0)
    before = torch.random.get_rng_state()
    gen = torch.Generator().manual_seed(9)
    g_before = gen.get_state()
    reg = _regions()
    with caplog.at_level("INFO", logger="rulztrainer"):
        Trainer._draw_keep(fake, reg, 77, 0.25, 3, 0)
    assert reg.keep is not None and (reg.keep.numel() + 77) % 64 == 0
    assert torch.equal(torch.random.get_rng_state(), before) and torch.equal(gen.get_state(), g_before)
    again = _regions()
    Trainer._draw_keep(_drawer(), again, 77, 0.25, 3, 0)
    assert torch.equal(reg.keep, again.keep)  # a resume draws the same tokens
    assert "Background kept quarter: this step" in caplog.text and "kept weight share" in caplog.text
    assert fake.thin_stats.steps == 1 and 0 < fake.thin_stats.weight < 1


def test_no_person_mask_trains_whole_and_a_stale_keep_is_cleared():
    fake = _drawer()
    reg = _regions(has_person=False)
    reg.keep = torch.tensor([1, 2])  # (never happens: a fresh RegionBatch per load; cleared anyway)
    Trainer._draw_keep(fake, reg, 77, 0.25, 1, 0)
    assert reg.keep is None and fake.thin_stats.whole == 1 and fake.thin_stats.steps == 0


def test_the_start_line_counts_pictures_with_a_person_mask(tmp_path, caplog):
    from rulztrainer.regions import build_weight_map, save_region_map
    import numpy as np

    person = np.zeros((64, 64), dtype=bool)
    person[16:48, 16:40] = True
    items = []
    for i, mask in enumerate((person, None, person)):
        path = tmp_path / f"{i}_regions.safetensors"
        save_region_map(path, build_weight_map(64, 64, None, mask, 3.0, 1.5, 0.3))
        items.append(SimpleNamespace(region_path=path, frames=1))
    items.append(SimpleNamespace(region_path=None, frames=1))
    fake = SimpleNamespace(cfg=SimpleNamespace(background_kept="quarter"))
    with caplog.at_level("INFO", logger="rulztrainer"):
        Trainer._log_background_kept(fake, items, "SAM 3")
    assert "2 of 3 pictures have a person mask (person masks: SAM 3)" in caplog.text
    assert "a 2-cell ring always run" in caplog.text
    caplog.clear()
    fake.arch = SimpleNamespace(name="p_h3_image")  # 2x2-cell tokens: the ring is 2 tokens, 4 cells
    with caplog.at_level("INFO", logger="rulztrainer"):
        Trainer._log_background_kept(fake, items, "SAM 3")
    assert "a 2-token ring, 4 cells wide: a token is 2 x 2 cells always run" in caplog.text
    del fake.arch
    caplog.clear()
    with caplog.at_level("INFO", logger="rulztrainer"):
        Trainer._log_background_kept(fake, items[1:2], "none")
    assert "no person masks to thin around" in caplog.text


def test_a_region_batch_starts_without_keep():
    assert RegionBatch(torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2, dtype=torch.bool), [], []).keep is None
    fields = {f.name: f for f in dataclasses.fields(RegionBatch)}
    assert fields["keep"].default is None


# ---------------------------------------------------------------- config

def _cfg(**kw):
    base = dict(model_arch="krea2", region_weights=True, background_kept="quarter")
    base.update(kw)
    return TrainConfig(**base)


def test_all_passes_everything_and_the_default_is_all():
    assert TrainConfig().background_kept == "all"
    TrainConfig(model_arch="moss_image", batch_size=4, isolation=True).validate_background_kept()
    _cfg().validate_background_kept()
    _cfg(region_prior_weight=0.5, multi_gpu="model_split", gradient_accumulation=4).validate_background_kept()


@pytest.mark.parametrize("kw, setting", [
    ({"region_weights": False}, "region_weights: true"),
    ({"batch_size": 2}, "batch_size: 1"),
    ({"loss_type": "band"}, "loss_type: mse"),
    ({"attn_localize": True}, "attn_localize: false"),
    ({"id_align": True}, "id_align: false"),
    ({"body_align": True}, "body_align: false"),
    ({"optimizer": "keel5", "keel_face_gain": 0.5}, "keel_face_gain: 0"),
    ({"region_weights": True, "optimizer": "hull", "hull_regions": "parts"}, "hull_regions: off"),
    ({"id_loss_weight": 0.1}, "id_loss_weight: 0"),
    ({"region_watch": True}, "region_watch: false"),
    ({"region_steer": True}, "region_steer: false"),
    ({"region_class_weights": "face=2"}, "region_class_weights to empty"),
    ({"element_boost": True}, "element_boost: false"),
    ({"isolation": True}, "isolation: false"),
    ({"race": True}, "race: false"),
    ({"multi_gpu": "data_parallel"}, "multi_gpu: off or model_split"),
    ({"model_arch": "sdxl"}, "background_kept: all"),
    ({"model_arch": "wan22_5b"}, "background_kept: all"),
])
def test_each_refusal_names_the_setting(kw, setting):
    with pytest.raises(ValueError, match="background_kept") as e:
        _cfg(**kw).validate_background_kept()
    assert setting in str(e.value)


def test_a_leftover_race_parallel_with_race_off_is_not_refused():
    _cfg(race_parallel=True).validate_background_kept()  # (a hidden switch from an earlier race: no race runs)


def test_verify_keeps_the_windows_gigabyte_free_too():
    gb, total = ckpt.GB, 32 * ckpt.GB
    assert ckpt.verify_margin(total, thinning=True, platform="win32") == ckpt.verify_margin(total) + 1.0 * gb
    assert ckpt.verify_margin(total, thinning=True, platform="linux") == ckpt.verify_margin(total)
    peak = total - ckpt.verify_margin(total) - 0.5 * gb  # fits the plain margin, not the thinned one on Windows
    assert ckpt.verify_passes(False, 0, peak, total)
    assert ckpt.verify_passes(False, 0, peak, total, thinning=True) == (sys.platform != "win32")
    out = ckpt.verify_outcomes(["cuda:0"], {"cuda:0": (peak, 0, total, 0)}, False, thinning=True)
    assert out["cuda:0"] == (sys.platform != "win32")


def test_measured_fit_counts_the_thinning_margin_from_either_share():
    import inspect

    src = inspect.getsource(measured.fit)
    assert 'extras.get("background_half") or extras.get("background_quarter")' in src
    assert 'extras.get("background_kept")' not in src


def test_unknown_value_and_other_families_in_capabilities():
    with pytest.raises(ValueError, match="all, half or quarter"):
        _cfg(background_kept="tenth").validate_background_kept()
    assert "background_kept" in capabilities.violations("sdxl", {"background_kept": "half"})
    assert "background_kept: all" in capabilities.violations("wan22_5b", {"background_kept": "half"})["background_kept"]
    assert "background_kept" not in capabilities.violations("krea2", {"background_kept": "half"})
    assert not capabilities.rules_for("sdxl")["background_kept"].ignored


# ---------------------------------------------------------------- the table of families

# every family that may ever be listed in capabilities.BACKGROUND_KEPT -> the class whose forward must take token_keep
_FORWARDS = {
    "krea2": "rulztrainer.krea2.model.Krea2Transformer",
    "moss_image": "rulztrainer.moss.model.MOSSImageTransformer",
    "fibo2": "rulztrainer.fibo.model.FiboTransformer",
    "qwen_image21": "rulztrainer.qwen21.model.QwenImage21Transformer",
    "flux3_klein": "rulztrainer.flux3.model.Flux3KleinTransformer",
    "flux2_klein": "rulztrainer.flux2.model.Flux2KleinTransformer",
    "flux2_klein4b": "rulztrainer.flux2.model.Flux2KleinTransformer",
    "ideogram4": "rulztrainer.ideogram4.model.Ideogram4Transformer",
    "ideogram46": "rulztrainer.ideogram4.model.Ideogram4Transformer",
    "zimage": "rulztrainer.zimage.model.ZImageTransformer",
    "anima": "rulztrainer.anima.model.AnimaTransformer",
    "minimax_h3_image": "rulztrainer.h3.model.MiniMaxH3Transformer",
    "p_h3_image": "rulztrainer.h3.model.MiniMaxH3Transformer",
}


@pytest.mark.parametrize("family", list(capabilities.BACKGROUND_KEPT))
def test_a_listed_family_has_a_forward_that_takes_token_keep(family):
    import importlib
    import inspect

    assert family in _FORWARDS, f"{family} is listed in BACKGROUND_KEPT: add its transformer class to _FORWARDS"
    module, _, cls = _FORWARDS[family].rpartition(".")
    forward = getattr(importlib.import_module(module), cls).forward
    assert "token_keep" in inspect.signature(forward).parameters
    assert capabilities.BACKGROUND_KEPT[family] in (1, 2)
    # the trainer reads the patch factor by the arch's name (Trainer._draw_keep): a key that is not one would read 1
    from rulztrainer.archs import arch_by_name

    assert arch_by_name(family).name == family
    # ... and its own model tests (a thinned forward equals a full one with the dropped tokens hidden); Krea 2's are here
    proof = Path(__file__).with_name("test_background_kept.py" if family == "krea2" else
                                     f"test_background_kept_{_PROOFS[family]}.py")
    assert "token_keep=" in proof.read_text(encoding="utf-8"), proof.name


# family -> the suffix of its tests/test_background_kept_<suffix>.py (one class, and one file, serves both FLUX.2 Kleins)
_PROOFS = {"moss_image": "moss", "fibo2": "fibo", "qwen_image21": "qwen21", "flux3_klein": "flux3",
           "flux2_klein": "flux2", "flux2_klein4b": "flux2", "ideogram4": "ideogram4", "ideogram46": "ideogram46",
           "zimage": "zimage",
           "anima": "anima", "minimax_h3_image": "h3image", "p_h3_image": "ph3"}


@pytest.mark.parametrize("family", list(capabilities.BACKGROUND_KEPT))
def test_every_listed_family_passes_the_validation(family):
    for share in ("half", "quarter"):  # (a default config has no edit data, which FIBO 2.0 would refuse)
        _cfg(model_arch=family, background_kept=share).validate_background_kept()


@pytest.mark.parametrize("family", ["sdxl", "wan22_5b", "minimax_h3"])  # (H3 the video model: stills only thin)
def test_other_families_are_refused_and_the_text_names_the_list(family):
    with pytest.raises(ValueError, match="background_kept") as e:
        _cfg(model_arch=family).validate_background_kept()
    assert capabilities.background_kept_names() in str(e.value)
    assert capabilities.background_kept_names() in capabilities.violations(
        family, {"background_kept": "half"})["background_kept"]


def test_the_refusal_text_names_the_families_wherever_it_is_read():
    for family in ("sdxl", "wan22_5b", "minimax_h3"):
        rule = capabilities.rules_for(family)["background_kept"]
        assert "{" not in rule.reason and capabilities.background_kept_names() in rule.reason
        assert "{" not in capabilities.reason(family, "background_kept")
    assert "background_kept" not in capabilities.rules_for("zimage")


def test_the_family_found_at_run_start_is_checked_again():
    # a folder that names no family: validate() guesses MOSS-Image, which takes background_kept ...
    cfg = _cfg(model_arch="auto", model_path="models/an-unnamed-folder")
    assert cfg.family() == "moss_image"
    cfg.validate_background_kept()
    cfg.model_arch = "pan2"  # ... and the trainer then finds the real family (detect_arch) and checks again
    with pytest.raises(ValueError, match="background_kept"):
        cfg.validate_background_kept()
    src = (ROOT / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    found = src.index("cfg.model_arch = self.arch.name")
    assert 0 < src.index("cfg.validate_background_kept()", found) - found < 1500  # right after, before any caching


def test_background_kept_names_reads_the_table(monkeypatch):
    names = capabilities.background_kept_names()
    assert names.startswith("Krea 2, ") and " and " in names
    assert all(capabilities.display_name(f) in names for f in capabilities.BACKGROUND_KEPT)
    monkeypatch.setattr(capabilities, "BACKGROUND_KEPT", {"krea2": 1})
    assert capabilities.background_kept_names() == "Krea 2"
    monkeypatch.setattr(capabilities, "BACKGROUND_KEPT", {"krea2": 1, "moss_image": 1})
    assert capabilities.background_kept_names() == "Krea 2 and MOSS-Image"
    monkeypatch.setattr(capabilities, "BACKGROUND_KEPT", {"krea2": 1, "moss_image": 1, "anima": 1})
    assert capabilities.background_kept_names() == "Krea 2, MOSS-Image and Anima"


# ---------------------------------------------------------------- the text-length hook

def test_thin_text_len_per_family():
    from rulztrainer.archs import arch_by_name

    mask = torch.zeros(1, 20, dtype=torch.bool)
    mask[0, :17] = True
    embeds = torch.zeros(1, 20, 4)
    assert arch_by_name("moss_image").thin_text_len(embeds, mask) == 17
    assert arch_by_name("moss_image").thin_text_len(embeds, None) == 20
    assert arch_by_name("zimage").thin_text_len(embeds, mask) == 32
    assert arch_by_name("zimage").thin_text_len(embeds, None) == 32  # (the model pads an unmasked caption too)
    assert arch_by_name("anima").thin_text_len(embeds, mask) == 0
    assert arch_by_name("fibo2").thin_text_len(torch.zeros(1, 6, 20, 4), mask) == 0
    for family in ("krea2", "qwen_image21", "flux3_klein", "flux2_klein", "flux2_klein4b", "ideogram4",
                   "ideogram46"):
        assert arch_by_name(family).thin_text_len(embeds, mask) == 20, family


# ---------------------------------------------------------------- memory plan and metadata

def test_windows_counts_one_gigabyte_more():
    gb = ckpt.GB
    assert runplan.thinning_extra_gb(_cfg(), platform="win32") == 1.0
    assert runplan.thinning_extra_gb(_cfg(), platform="linux") == 0.0
    assert runplan.thinning_extra_gb(_cfg(background_kept="all"), platform="win32") == 0.0
    assert runplan.thinning_extra_gb({"background_kept": "half"}, platform="win32") == 1.0
    for total in (16.0, 32.0, 96.0):
        for thin in (False, True):
            for plat in ("win32", "linux"):
                assert measured.margin_gb(total, False, thin, plat) == pytest.approx(
                    ckpt.memory_margin(total * gb, False, thin, plat) / gb)
    assert ckpt.memory_margin(16 * gb, thinning=True, platform="win32") == pytest.approx(2.5 * gb)
    assert ckpt.memory_margin(16 * gb, thinning=True, platform="linux") == pytest.approx(1.5 * gb)


def test_the_wizard_plan_swaps_more_when_tight(monkeypatch):
    import webui

    monkeypatch.setattr(runplan, "thinning_extra_gb", lambda cfg, platform=None: 1.0
                        if getattr(cfg, "background_kept", "all") != "all" else 0.0)
    off, on = TrainConfig(model_arch="krea2"), TrainConfig(model_arch="krea2", background_kept="quarter")
    assert webui.adapter_extra_gb(on) == pytest.approx(webui.adapter_extra_gb(off) + 1.0)
    found = False
    for vram in [x / 2 for x in range(20, 80)]:
        a = webui.block_swap_fit(off, vram, "int8")[0]
        b = webui.block_swap_fit(on, vram, "int8")[0]
        assert b >= a
        found = found or b > a
    assert found


def test_the_h3_plan_counts_the_gigabyte_and_names_it(monkeypatch):
    """MiniMax H3's families plan their block swap in h3_recommendations, not in block_swap_fit."""
    import webui

    monkeypatch.setattr(runplan, "thinning_extra_gb", lambda cfg, platform=None: 1.0
                        if getattr(cfg, "background_kept", "all") != "all" else 0.0)
    monkeypatch.setattr(webui, "measured_swap", lambda *a, **k: (None, False))
    plans = {}
    for kept in ("all", "half"):
        cfg = TrainConfig(model_arch="minimax_h3_image", region_weights=True, background_kept=kept)
        plans[kept] = webui.wizard_recommendations(cfg, "style", [{"total": 16000}], None)["block_swap"]
    assert plans["half"][0] > plans["all"][0]  # 1 GB less for resident blocks (0.387 GB each)
    assert "+1 GB for the background left out (Windows)" in plans["half"][1]
    assert "background left out" not in plans["all"][1]
    assert "counting" not in plans["half"][1]  # (the default LoRA adds nothing: the gigabyte is not the adapter's)


def test_measured_rows_with_another_background_kept_do_not_compare():
    flags = lambda v: {k: measured.EXTRAS[k](({"background_kept": v} if v else {}).get)
                       for k in ("background_half", "background_quarter")}
    assert flags("quarter") == {"background_half": False, "background_quarter": True}
    assert flags("half") == {"background_half": True, "background_quarter": False}
    assert flags("quarter") != flags("half")  # a quarter run's row never plans a half run
    assert flags("all") == flags(None) == {"background_half": False, "background_quarter": False}  # an old row: all


def test_metadata():
    assert kohya_training_keys(_cfg())["ss_background_kept"] == "0.25"
    assert kohya_training_keys(_cfg(background_kept="half"))["ss_background_kept"] == "0.5"
    assert "ss_background_kept" not in kohya_training_keys(TrainConfig())
    src = (ROOT / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    assert 'meta["rulztrainer_background_kept"] = str(cfg.background_kept)' in src


# ---------------------------------------------------------------- patch factor 2 (MiniMax-H3-Image, P-H3-Image)

def test_token_subject_pools_any_cell():
    s = torch.zeros(6, 10, dtype=torch.bool)
    assert thinning.token_subject(s, 1) is s
    s[3, 8] = True  # one cell: the token at (1, 4)
    t = thinning.token_subject(s, 2)
    assert t.shape == (3, 5) and t.dtype == torch.bool
    assert t.nonzero().tolist() == [[1, 4]]
    with pytest.raises(ValueError, match="does not divide"):
        thinning.token_subject(torch.zeros(5, 10, dtype=torch.bool), 2)


def test_token_cells_are_each_tokens_cells_in_token_dy_dx_order():
    keep = torch.tensor([0, 3, 4, 7, 11, 14])
    assert thinning.token_cells(keep, 5, 1) is keep
    ht, wt, p = 3, 5, 2  # a 6 x 10 cell grid
    want = []
    for t in keep.tolist():
        r, c = divmod(t, wt)
        for dy in range(p):
            for dx in range(p):
                want.append((p * r + dy) * (p * wt) + (p * c + dx))
    assert thinning.token_cells(keep, wt, p).tolist() == want
    every = thinning.token_cells(torch.arange(ht * wt), wt, p)
    assert sorted(every.tolist()) == list(range(ht * wt * p * p))  # a permutation of the cells


@pytest.mark.parametrize("prior_w", [0.0, 0.7])
def test_the_thinned_loss_on_a_patch_2_grid_is_the_ordinary_one_with_every_token_kept(prior_w):
    torch.manual_seed(5)
    h, w = 6, 10  # 3 x 5 tokens
    pred, target, base = (torch.randn(1, 24, h, w) for _ in range(3))
    weight = torch.rand(1, 1, h, w) + 0.2
    weight = weight / weight.mean()
    prior = torch.rand(1, 1, h, w) > 0.5
    cells = thinning.token_cells(torch.arange((h // 2) * (w // 2)), w // 2, 2)
    off = _off_loss(pred, target, weight, prior, prior_w, base)
    # the prediction as the model returns it: the cells in token_cells order
    thin = _thin_loss(thinning.take(pred, cells), target, weight, prior, prior_w, thinning.take(base, cells), cells)
    assert torch.allclose(off, thin, rtol=1e-6, atol=1e-7)
    # a token subset: the weighted mean over its cells
    sub = thinning.token_cells(torch.tensor([1, 6, 8, 14]), w // 2, 2)
    got = _thin_loss(thinning.take(pred, sub), target, weight, None, 0.0, None, sub)
    se = (pred - target).pow(2).flatten(2)[0, :, sub]
    wk = weight.flatten()[sub]
    assert torch.allclose(got[0], (se * wk).sum() / (wk.sum() * se.shape[0]), rtol=1e-6)


def _drawer_of(family, seed=5):
    return SimpleNamespace(cfg=SimpleNamespace(seed=seed), thin_stats=thinning.Stats("quarter"),
                           arch=SimpleNamespace(name=family))


@pytest.mark.parametrize("family", ["minimax_h3_image", "p_h3_image"])
def test_the_draw_with_patch_factor_2(family):
    assert capabilities.BACKGROUND_KEPT[family] == 2
    fake = _drawer_of(family)
    reg = _regions()  # 32 x 32 cells: 16 x 16 tokens
    Trainer._draw_keep(fake, reg, 77, 0.25, 3, 0)
    tk = reg.token_keep
    assert tk is not None and torch.equal(tk, tk.sort().values) and int(tk.max()) < 256
    assert (tk.numel() + 77) % 16 == 0  # rounded in tokens (256 tokens: under SMALL)
    assert reg.keep is not tk and torch.equal(reg.keep, thinning.token_cells(tk, 16, 2))
    subject = ~reg.prior[0, 0]
    for cell in subject.flatten().nonzero().flatten().tolist():  # every subject cell's token runs
        y, x = divmod(cell, 32)
        assert (y // 2) * 16 + x // 2 in set(tk.tolist())
    assert fake.thin_stats.steps == 1 and fake.thin_stats.tokens == 256 and fake.thin_stats.kept == tk.numel()
    # the same draw as the picker on the pooled grid with the run's seed
    gen = torch.Generator().manual_seed(thinning.draw_seed(5, 3, 0))
    assert torch.equal(tk, thinning.pick(thinning.token_subject(subject, 2), 77, 0.25, gen))
    # a cell grid that does not divide into tokens trains whole, counted like a picture without a person mask
    odd = _regions(h=31, w=32)
    odd.keep = odd.token_keep = torch.tensor([1, 2])
    Trainer._draw_keep(fake, odd, 77, 0.25, 4, 0)
    assert odd.keep is None and odd.token_keep is None
    assert fake.thin_stats.whole == 1 and fake.thin_stats.steps == 1


@pytest.mark.parametrize("family", ["krea2", None])
def test_the_draw_with_patch_factor_1_is_unchanged(family):
    fake = _drawer_of(family) if family else _drawer()
    reg = _regions()
    Trainer._draw_keep(fake, reg, 77, 0.25, 3, 0)
    assert reg.keep is not None and reg.keep is reg.token_keep
    gen = torch.Generator().manual_seed(thinning.draw_seed(5, 3, 0))
    assert torch.equal(reg.keep, thinning.pick(~reg.prior[0, 0], 77, 0.25, gen))


def test_a_picture_without_a_person_mask_is_decided_before_its_maps_are_read():
    fake = _drawer_of("p_h3_image")
    reg = SimpleNamespace(meta=[SimpleNamespace(has_person=False)], prior=None, weight=None, keep=1, token_keep=1)
    Trainer._draw_keep(fake, reg, 77, 0.25, 1, 0)  # (prior is not touched: as before the patch factor)
    assert reg.keep is None and reg.token_keep is None and fake.thin_stats.whole == 1


def test_a_thinned_forward_with_sound_is_refused():
    fake = SimpleNamespace(cfg=SimpleNamespace(has_edit_data=lambda: False))
    with pytest.raises(RuntimeError, match="sound"):
        Trainer._forward(fake, None, None, None, None, None, None, audio=torch.zeros(1), keep=torch.tensor([0]))


def test_thin_text_len_of_the_h3_families():
    from rulztrainer.archs import arch_by_name
    from rulztrainer.h3.model import AUDIO_CHANNELS, ONE_FRAME_AUDIO_LATENTS

    embeds, mask = torch.zeros(1, 20, 4), torch.ones(1, 20, dtype=torch.bool)
    assert ONE_FRAME_AUDIO_LATENTS * AUDIO_CHANNELS == 4
    assert arch_by_name("p_h3_image").thin_text_len(embeds, mask) == 24  # + the 4 silent-audio rows
    assert arch_by_name("minimax_h3_image").thin_text_len(embeds, mask) == 20
    assert arch_by_name("minimax_h3").thin_text_len(embeds, mask) == 20
