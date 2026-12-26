"""Smaller latents on high-noise steps (high_noise_downscale): the small bucket size, the cache names, the loader's
small latents of the same flip, the gate that decides a batch trains small, and the region maps on the small grid."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import high_noise as HN  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def _cfg(**kw):
    kw.setdefault("high_noise_downscale", 0.875)
    return TrainConfig(**kw)


def _item(tmp_path, w=1024, h=768, flip=False, name="a", **kw):
    lat = tmp_path / f"{name}.safetensors"
    return D.Item(image=tmp_path / f"{name}.png", caption="c", width=w, height=h, latent_path=lat,
                  latent_flip_path=(tmp_path / f"{name}_flip.safetensors") if flip else None,
                  text_path=tmp_path / "t.safetensors", **kw)


def test_small_size_rounds_to_the_bucket_grid():
    assert HN.small_size(1024, 1024, 0.875) == (896, 896)
    assert HN.small_size(1024, 768, 0.875) == (896, 672)  # 672 = 42 x 16
    assert HN.small_size(1000, 600, 0.9, 16) == (896, 544)  # 900 -> 896, 540 -> 544
    assert HN.small_size(1024, 512, 0.875, 32) == (896, 448)  # a 32 px family stays on its own grid
    assert HN.small_size(64, 64, 0.5) == (32, 32)
    assert HN.small_size(16, 16, 0.5) == (16, 16)  # never below one multiple, never above the bucket
    w, h = HN.small_size(832, 1216, 0.95)
    assert w % 16 == 0 and h % 16 == 0 and w <= 832 and h <= 1216


def test_small_path_names_the_factor_and_size():
    p = Path("/c/latents/abc_1024x768_v2.safetensors")
    a = HN.small_path(p, 896, 672, 0.875, "_v2")
    assert a.name == "abc_1024x768_small875_896x672_v2.safetensors" and a.parent == p.parent
    assert HN.small_path(p, 896, 672, 0.9, "_v2") != a  # another factor caches again
    f = HN.small_path(Path("/c/latents/abc_1024x768_flip_v2.safetensors"), 896, 672, 0.875, "_v2")
    assert f != a and "_flip_small875" in f.name


def test_attach_only_gives_plain_stills_a_small_latent(tmp_path):
    cfg = _cfg()
    arch = SimpleNamespace(latent_tag="", size_multiple=16)
    still = _item(tmp_path, flip=True, name="s")
    clip = _item(tmp_path, name="c", frames=9, category="clip")
    audio = _item(tmp_path, name="au", audio_only=True)
    edit = _item(tmp_path, name="e", ref=tmp_path / "r.png")
    pair = _item(tmp_path, name="p", pair_side="left")
    tiny = _item(tmp_path, w=16, h=16, name="t")  # its small size is its own: nothing to gain
    assert HN.attach([still, clip, audio, edit, pair, tiny], cfg, arch) == 1
    assert (still.small_width, still.small_height) == (896, 672)
    assert still.small_latent_path.name == "s_small875_896x672.safetensors"
    assert still.small_latent_flip_path.name == "s_flip_small875_896x672.safetensors"
    for it in (clip, audio, edit, pair, tiny):
        assert it.small_latent_path is None
    assert HN.attach([_item(tmp_path)], TrainConfig(), arch) == 0  # off


def test_missing_small_latents_are_work_for_the_cache(tmp_path):
    cfg = _cfg()
    it = _item(tmp_path, flip=True)
    save_file({"latent": torch.zeros(4, 4, 4)}, str(it.latent_path))
    save_file({"latent": torch.zeros(4, 4, 4)}, str(it.latent_flip_path))
    assert not D.small_missing(it)  # no small latent asked for
    HN.attach([it], cfg, SimpleNamespace(latent_tag="", size_multiple=16))
    assert D.small_missing(it)
    save_file({"latent": torch.zeros(4, 3, 3)}, str(it.small_latent_path))
    assert D.small_missing(it)  # the flipped one is still missing
    save_file({"latent": torch.zeros(4, 3, 3)}, str(it.small_latent_flip_path))
    assert not D.small_missing(it)


def test_downscale_pixels_keeps_range_and_size():
    t = torch.rand(3, 64, 96) * 2 - 1
    out = HN.downscale_pixels(t, 48, 32)
    assert out.shape == (3, 32, 48) and out.min() >= -1 and out.max() <= 1


def _regions(b=1, h=8, w=8, **meta):
    from rulztrainer.dataset import RegionBatch
    from rulztrainer.regions import RegionMap

    rm = RegionMap(weight=torch.ones(1, h, w), prior=torch.zeros(1, h, w, dtype=torch.bool), face_cells=None, kps=None,
                   has_person=False, **meta)
    return RegionBatch(torch.ones(b, 1, h, w), torch.zeros(b, 1, h, w, dtype=torch.bool), [rm] * b)


def test_gate_on_off_from_step_and_all_sigmas():
    cfg = _cfg(high_noise_sigma=0.5, high_noise_from=0.25, steps=100)
    small = torch.zeros(2, 4, 3, 3)
    hi, mixed = torch.tensor([0.6, 0.9]), torch.tensor([0.6, 0.4])
    assert HN.trains_small(cfg, 25, 100, hi, small, None)
    assert not HN.trains_small(cfg, 24, 100, hi, small, None)  # still in the full-size start
    assert not HN.trains_small(cfg, 50, 100, mixed, small, None)  # one low sigma keeps the batch full size
    assert not HN.trains_small(cfg, 50, 100, torch.tensor([0.5, 0.9]), small, None)  # strictly above the gate
    assert not HN.trains_small(cfg, 50, 100, hi, None, None)  # a picture without a small latent
    assert not HN.trains_small(cfg, 50, 100, hi, small, "identity loss")
    assert not HN.trains_small(TrainConfig(), 50, 100, hi, small, None)  # off
    assert HN.trains_small(_cfg(high_noise_from=0.0), 0, 100, hi, small, None)


def test_features_that_need_the_native_grid_force_full_size():
    cfg = _cfg()
    assert HN.native_reason(cfg, None) is None
    assert HN.native_reason(cfg, _regions()) is None  # region weights alone are resized
    assert HN.native_reason(_cfg(region_weights=True), _regions()) is None
    assert HN.native_reason(cfg, None, audio=True) == "sound"
    assert HN.native_reason(cfg, None, refs=True)
    assert HN.native_reason(_cfg(id_loss_weight=1.0), None, id_loss_on=True) == "identity loss"
    assert HN.native_reason(_cfg(id_align=True), None)
    assert HN.native_reason(_cfg(body_align=True), None)
    assert HN.native_reason(_cfg(attn_localize=True), None)
    assert HN.native_reason(_cfg(element_boost=True), None)
    assert HN.native_reason(cfg, _regions(), thinning_on=True) == "background_kept"
    kept = _regions()
    kept.keep = torch.arange(4)
    assert HN.native_reason(cfg, kept) == "background_kept"
    assert HN.native_reason(cfg, _regions(), region_watch_on=True)
    assert HN.native_reason(cfg, _regions(), face_gain_on=True)
    assert HN.native_reason(_cfg(region_class_weights="face=2"), _regions())
    # a parts map that is only carried (the region sweeps and held-out photos make one) blocks nothing
    parts = torch.zeros(3, 8, 8, dtype=torch.uint8)
    assert HN.native_reason(_cfg(region_weights=True, region_sweep_every=1), _regions(parts=parts)) is None
    assert HN.native_reason(cfg, _regions(parts=parts), region_watch_on=True)
    assert HN.native_reason(_cfg(optimizer="hull", hull_regions="parts"), _regions(parts=parts))


def test_the_settings_that_block_a_whole_run_are_named():
    assert HN.config_reasons(_cfg()) == []
    # the sweeps, region weights and Keel without its face gain leave the small latents alone
    assert HN.config_reasons(_cfg(optimizer="keel3", region_weights=True, region_sweep_every=1)) == []
    assert HN.config_reasons(_cfg(optimizer="keel3", region_weights=True, keel_face_gain=1.0)) == ["keel_face_gain"]
    assert HN.config_reasons(_cfg(region_weights=True, background_kept="quarter")) == ["background_kept"]
    assert HN.config_reasons(_cfg(region_watch=True)) == ["region_watch"]
    assert HN.config_reasons(_cfg(id_loss_weight=0.1, attn_localize=True)) == ["id_loss_weight", "attn_localize"]


def test_the_log_says_when_they_start_and_why_a_batch_stayed_full_size():
    cfg = _cfg(steps=50000, high_noise_from=0.25)
    s = HN.Stats()
    assert HN.start_step(cfg, cfg.steps) == 12500
    assert s.text(12500) == "small latents start after step 12500"
    assert HN.past_start(cfg, 12500, 50000) and not HN.past_start(cfg, 12499, 50000)
    odd = _cfg(high_noise_from=0.25)
    assert HN.start_step(odd, 10) == 3 and HN.past_start(odd, 3, 10) and not HN.past_start(odd, 2, 10)
    small = torch.zeros(1)
    s.add(True)
    s.add(False, HN.full_size_reason(cfg, small, "background_kept"))
    s.add(False, HN.full_size_reason(cfg, small, None))
    s.add(False, HN.full_size_reason(cfg, small, None))
    s.add(False, HN.full_size_reason(cfg, None, None))
    assert s.text(12500) == ("1 of 5 batches on small latents (full size: 2 noise not above 0.5, 1 background_kept, "
                             "1 a picture without a small latent)")


def test_region_maps_are_resized_to_the_small_grid():
    rb = _regions(b=2, h=8, w=8)
    rb.weight[0, 0, :4] = 3.0
    rb.weight[0] = rb.weight[0] / rb.weight[0].mean()
    rb.prior[0, 0, 4:, 4:] = True
    rb.batch_index = 7
    out = HN.resize_regions(rb, (6, 6))
    assert out.weight.shape == (2, 1, 6, 6) and out.prior.shape == (2, 1, 6, 6) and out.prior.dtype == torch.bool
    assert torch.allclose(out.weight.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-5)  # still mean 1
    assert out.weight[0, 0, 0].mean() > out.weight[0, 0, -1].mean()  # the heavy rows stay on top
    assert out.prior[0, 0, -1, -1] and not out.prior[0, 0, 0, 0] and not out.prior[1].any()
    assert out.meta is rb.meta and out.batch_index == 7 and rb.weight.shape[-1] == 8  # the original is untouched
    assert HN.resize_regions(rb, (8, 8)) is rb


def test_refusals_name_the_setting():
    plain = SimpleNamespace(label="X", size_multiple=16)
    assert HN.refusal(TrainConfig(), plain) is None
    assert HN.refusal(_cfg(), plain) is None
    assert "high_noise_downscale" in HN.refusal(_cfg(), SimpleNamespace(label="I2V", i2v=True))
    assert "high_noise_downscale" in HN.refusal(_cfg(), SimpleNamespace(label="M", wants_features=lambda c: True))
    assert "high_noise_downscale" in HN.refusal(_cfg(), SimpleNamespace(label="M", velocity_target=False))
    clip = SimpleNamespace(frames=9, audio_only=False, ref=None)
    assert "high_noise_downscale" in HN.refusal(_cfg(), plain, [clip])  # clips alone: nothing to scale down


def test_stats_text():
    s = HN.Stats()
    assert "no batches" in s.text()
    s.add(True)
    s.add(False)
    s.add(True)
    assert s.text() == "2 of 3 batches on small latents"


def _write_latents(it, big, small):
    save_file({"latent": big}, str(it.latent_path))
    save_file({"latent": small}, str(it.small_latent_path))
    if it.latent_flip_path:
        save_file({"latent": big.flip(-1)}, str(it.latent_flip_path))
        save_file({"latent": small.flip(-1) + 100}, str(it.small_latent_flip_path))  # (+100: tells the files apart)


def test_load_batch_returns_the_small_latents_of_the_same_flip(tmp_path):
    cfg = _cfg(caption_dropout=0.0)
    it = _item(tmp_path, w=128, h=128, flip=True)
    HN.attach([it], cfg, SimpleNamespace(latent_tag="", size_multiple=16))
    assert (it.small_width, it.small_height) == (112, 112)
    _write_latents(it, torch.arange(8.).expand(128, 8, 8).clone(), torch.zeros(128, 7, 7))
    save_file({"embeds": torch.zeros(3, 4096).to(torch.bfloat16)}, str(it.text_path))
    flips = set()
    big_flip = D.load_file(str(it.latent_flip_path))["latent"]
    for seed in range(12):
        out = D.load_batch([it], cfg, random.Random(seed), small=True)
        assert out.small_latents.shape == (1, 128, 7, 7)
        flipped = float(out.small_latents.mean()) > 50  # (the flipped small file is +100)
        # the same draw picked both files: a flipped small latent comes with the flipped full-size one
        assert bool(torch.equal(out[0][0], big_flip)) == flipped
        flips.add(flipped)
    assert flips == {True, False}
    # not asked for (or the setting off): nothing extra is loaded
    assert D.load_batch([it], cfg, random.Random(0)).small_latents is None
    assert D.load_batch([it], TrainConfig(caption_dropout=0.0), random.Random(0), small=True).small_latents is None


def test_load_batch_small_latents_none_when_a_picture_has_none(tmp_path):
    cfg = _cfg(caption_dropout=0.0)
    a, b = _item(tmp_path, w=128, h=128, name="a"), _item(tmp_path, w=128, h=128, name="b", frames=1)
    HN.attach([a], cfg, SimpleNamespace(latent_tag="", size_multiple=16))
    _write_latents(a, torch.zeros(128, 8, 8), torch.zeros(128, 7, 7))
    save_file({"latent": torch.zeros(128, 8, 8)}, str(b.latent_path))
    save_file({"embeds": torch.zeros(3, 4096).to(torch.bfloat16)}, str(a.text_path))
    assert D.load_batch([a, a], cfg, random.Random(0), small=True).small_latents.shape[0] == 2
    assert D.load_batch([a, b], cfg, random.Random(0), small=True).small_latents is None


def test_load_batch_names_a_small_latent_that_is_not_cached(tmp_path):
    import pytest

    cfg = _cfg(caption_dropout=0.0)
    it = _item(tmp_path, w=128, h=128)
    HN.attach([it], cfg, SimpleNamespace(latent_tag="", size_multiple=16))
    save_file({"latent": torch.zeros(128, 8, 8)}, str(it.latent_path))
    save_file({"embeds": torch.zeros(3, 4096).to(torch.bfloat16)}, str(it.text_path))
    with pytest.raises(ValueError, match="high_noise_downscale"):
        D.load_batch([it], cfg, random.Random(0), small=True)
