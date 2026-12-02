"""Element boost (elementboost.py, after Fizgig): the schedule over steps, a resume, the window, which pictures it
touches, the map's mean, the refusals, and that a default config leaves the loss alone. Parts tensors are made by
hand: no parser needed."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import elementboost as EB  # noqa: E402
from rulztrainer import race as race_mod  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.dataset import RegionBatch  # noqa: E402
from rulztrainer.regions import RegionMap  # noqa: E402

SPE = 62  # steps in an epoch (a 62 picture set at batch 1)


def _cfg(**kw):
    return TrainConfig(element_boost=True, **kw)


def _states(cfg, spe, steps):
    return [EB.phase(s, spe, cfg) for s in steps]


# ---------------------------------------------------------------- the schedule


def test_off_by_default_and_unchanged_factor():
    cfg = TrainConfig()
    assert cfg.element_boost is False
    assert all(EB.boost_factor(s, SPE, cfg) == 1.0 for s in (0, 1, 100, 10_000))
    assert EB.phase(0, SPE, cfg) == "off"


def test_fizgig_defaults():
    cfg = _cfg()
    assert (cfg.element_boost_weight, cfg.element_boost_areas) == (9.0, "face,hair")
    assert (cfg.element_boost_cycle_on, cfg.element_boost_cycle_off) == (3, 1)
    assert (cfg.element_boost_until_epochs, cfg.element_boost_until_steps) == (12, 600)


def test_window_is_the_sooner_of_epochs_and_steps():
    cfg = _cfg()
    assert EB.window_batches(62, cfg) == 600  # 12 epochs = 744 steps: 600 comes first
    assert EB.window_batches(40, cfg) == 480  # 12 epochs = 480 steps: the epochs come first
    assert EB.window_batches(62, _cfg(element_boost_until_steps=0)) == 744
    assert EB.window_batches(62, _cfg(element_boost_until_epochs=0)) == 600
    assert EB.window_batches(62, _cfg(element_boost_until_epochs=0, element_boost_until_steps=0)) is None


def test_stretches_in_a_window_are_blocks_of_the_window():
    cfg = _cfg()  # window 600, 12 blocks: 50 steps each, 3 on then 1 off
    assert EB.stretch_batches(SPE, cfg) == 50
    assert _states(cfg, SPE, (0, 49, 50, 99, 100, 149, 150, 199, 200)) == [
        "on", "on", "on", "on", "on", "on", "normal", "normal", "on"]
    assert EB.boost_factor(0, SPE, cfg) == 9.0 and EB.boost_factor(150, SPE, cfg) == 1.0


def test_a_stretch_is_an_epoch_at_most():
    cfg = _cfg()  # 10 steps an epoch: the window (120 steps, 12 blocks of 10) gives one epoch a block
    assert EB.stretch_batches(10, cfg) == 10
    assert _states(cfg, 10, (0, 29, 30, 39, 40)) == ["on", "on", "normal", "normal", "on"]
    big = _cfg(element_boost_until_steps=600)  # 1000 steps an epoch: 600 / 12 = 50 (not 1000)
    assert EB.stretch_batches(1000, big) == 50


def test_window_end():
    cfg = _cfg()
    assert EB.phase(599, SPE, cfg) in ("on", "normal")
    assert EB.phase(600, SPE, cfg) == "ended"
    assert EB.boost_factor(600, SPE, cfg) == 1.0 and EB.boost_factor(5_000, SPE, cfg) == 1.0
    epochs = _cfg(element_boost_until_epochs=2, element_boost_until_steps=0)  # 2 epochs = 124 steps
    assert EB.phase(123, SPE, epochs) != "ended" and EB.phase(124, SPE, epochs) == "ended"


def test_no_window_runs_per_epoch_with_no_end():
    cfg = _cfg(element_boost_until_epochs=0, element_boost_until_steps=0)
    assert _states(cfg, SPE, (0, 61, 62, 124, 185, 186, 248)) == [
        "on", "on", "on", "on", "on", "normal", "on"]  # epochs 0,0,1,2,2 | 3 normal | 4 on
    assert EB.phase(10_000_000, SPE, cfg) in ("on", "normal")


def test_no_normal_stretches_means_boosted_to_the_end_of_the_window():
    cfg = _cfg(element_boost_cycle_off=0)
    assert set(_states(cfg, SPE, range(0, 600, 7))) == {"on"}
    assert EB.phase(600, SPE, cfg) == "ended"


def test_resume_continues_the_schedule():
    """The state is a function of the completed steps only: a run resumed at step N is where an unbroken one is at N."""
    cfg = _cfg()
    whole = [EB.phase(s, SPE, cfg) for s in range(0, 700)]
    for resume_at in (0, 120, 149, 150, 151, 199, 333, 599, 600):
        resumed = [EB.phase(s, SPE, cfg) for s in range(resume_at, 700)]
        assert resumed == whole[resume_at:]
    assert EB.phase(175, SPE, cfg) == "normal"  # resumed mid normal stretch: still normal, not a fresh "on"
    assert EB.phase(650, SPE, cfg) == "ended"  # resumed after the end: never turns on again


# ---------------------------------------------------------------- the map


def _parts(h, w):
    """Left half hair (class 1), right half face skin (3), a ring of nothing; rows 0..h-1."""
    p = torch.zeros(7, h, w, dtype=torch.uint8)
    p[0, :, :] = 255  # background everywhere ...
    p[0, 2:6, 2:6] = 0
    p[1, 2:6, 2:4] = 255  # ... but a head: hair on the left
    p[3, 2:6, 4:6] = 255  # and face skin on the right
    return p


def _rm(face=True, parts=True, h=8, w=8):
    return RegionMap(torch.ones(1, h, w), torch.zeros(1, h, w, dtype=torch.bool), (2, 2, 6, 6) if face else None, None,
                     True, _parts(h, w) if parts else None)


def _item(reg=False, pair_side="", side=1024):
    return SimpleNamespace(reg=reg, pair_side=pair_side, side=side, width=side, height=side)


def _batch(items, maps, h=8, w=8):
    return RegionBatch(torch.ones(len(maps), 1, h, w), torch.zeros(len(maps), 1, h, w, dtype=torch.bool), maps, [])


def _bucket(w, h):
    return SimpleNamespace(reg=False, pair_side="", side=round((w * h) ** 0.5), width=w, height=h)


def test_only_buckets_of_075_mp_or_more_are_boosted():
    """Measured on the bucket's actual width x height, in megapixels of 1e6 pixels (Fizgig's unit)."""
    like = torch.zeros(7, 1, 8, 8)
    items = [_bucket(512, 512), _bucket(704, 704), _bucket(864, 864), _bucket(880, 880), _bucket(1024, 1024),
             _bucket(1280, 576), _bucket(1280, 592)]  # 0.262, 0.495, 0.746, 0.774, 1.05, 0.737, 0.758 MP
    m = EB.weight_map(items, _batch(None, [_rm() for _ in items]), _cfg(), 9.0, like)
    boosted = [float(m[i].max()) > 1.5 for i in range(7)]
    assert boosted == [False, False, False, True, True, False, True]
    assert EB.weight_map(items[:3], _batch(None, [_rm()] * 3), _cfg(), 9.0, torch.zeros(3, 1, 8, 8)) is None
    assert not EB.item_big_enough(_bucket(866, 866))  # 749,956 px: under 0.75e6
    assert EB.item_big_enough(_bucket(867, 867))
    assert EB.item_big_enough(SimpleNamespace(side=1024))  # no width / height: the side's square


def test_the_schedule_counts_batches_as_fizgig_does():
    """Fizgig's step is one batch (global_step, 0-based, steps_per_epoch = len(loader)): the window and stretches are
    in batches whatever the accumulation, so with accumulation 4 its 600 step limit is 150 optimizer steps."""
    cfg = _cfg()
    assert EB.window_batches(62, cfg) == 600
    assert EB.phase(599, 62, cfg) != "ended" and EB.phase(600, 62, cfg) == "ended"
    assert EB.stretch_batches(62, cfg) == 50


def test_each_batch_of_an_update_has_its_own_phase():
    """accum 4, the 'on' to 'normal' boundary at batch 150: batches 148, 149 are on, 150, 151 are normal."""
    cfg = _cfg()
    assert [EB.phase(b, 62, cfg) for b in (148, 149, 150, 151)] == ["on", "on", "normal", "normal"]
    like = torch.zeros(1, 1, 8, 8)
    items, regions = [_item()], _batch(None, [_rm()])
    got = [float(EB.apply(torch.ones(1, 1, 8, 8), items, regions, cfg, b, 62).max()) > 1.5 for b in (148, 149, 150, 151)]
    assert got == [True, True, False, False]
    assert like is not None


def test_batches_per_epoch_counts_partial_batches():
    from rulztrainer.dataset import BucketBatcher, Item

    def item(i, w):
        return Item(image=Path(f"i{i}.png"), caption="c", width=w, height=w, latent_path=Path("l"),
                    latent_flip_path=None, text_path=Path("t"))

    items = [item(0, 512), item(1, 640), item(2, 768)]  # three buckets of one picture
    b = BucketBatcher(items, 2, 1)
    assert b.batches_per_epoch() == 3 == len(b.epoch())  # not 3 pictures / 2 = 2
    more = BucketBatcher(items + [item(3, 512), item(4, 512), item(5, 512)], 2, 1)
    assert more.batches_per_epoch() == 4 == len(more.epoch())  # 4 in one bucket (2), then 1 and 1


def test_the_epoch_length_is_fixed_for_the_run():
    """The schedule's epoch is the first stage's, counted once per configuration, not read again from a later batcher."""
    from rulztrainer.trainer import Trainer

    cfg = _cfg()
    calls = []
    me = SimpleNamespace(batcher=SimpleNamespace(batches_per_epoch=lambda: calls.append(1) or 62 + 10 * len(calls)),
                         res_stage=0, sides=[512], boost_bpe={}, boost_per_step=1, boost_phase={},
                         region_watch_off="", replicas=[0])
    first = Trainer._boost_epoch_batches(me, cfg)
    me.boost_bpe[id(cfg)] = first
    me.batcher = SimpleNamespace(batches_per_epoch=lambda: 999)  # a later stage's batcher: ignored
    Trainer._note_element_boost(me, cfg, 5)
    Trainer._note_element_boost(me, cfg, 200)
    assert me.boost_bpe[id(cfg)] == first == 72 and len(calls) == 1


def test_a_race_row_with_the_boost_is_refused_in_a_parallel_race():
    from rulztrainer import race as R

    base = TrainConfig(race=True, race_parallel=True, multi_gpu="data_parallel", devices="cuda:0,cuda:1",
                       probe_every=10, face_refs=["x.png"],
                       race_configs=[{"name": "a"}, {"name": "b", "element_boost": True}])
    assert base.element_boost is False
    with pytest.raises(ValueError, match="element_boost does not run in a race_parallel"):
        R.validate(base)


def test_the_trainers_loss_branch_reaches_the_loss():
    """elementboost.apply is the branch trainer.py runs on `sq`: a boosted stretch changes it, mean 1, the rest not."""
    cfg = _cfg()
    sq = torch.rand(3, 4, 8, 8) + 0.1
    items = [_item(), _item(side=512), _item(reg=True)]
    regions = _batch(items, [_rm(), _rm(), _rm()])
    out = EB.apply(sq, items, regions, cfg, 0, SPE)  # step 0: boosted
    w = out / sq
    assert float(w[0].max()) > 1.5 and abs(float(w[0, 0].mean()) - 1.0) < 1e-5  # reaches the loss, mean 1
    assert torch.equal(out[1], sq[1]) and torch.equal(out[2], sq[2])  # small bucket and reg picture: untouched
    assert float(w[0, 0, 3, 3]) / float(w[0, 0, 0, 0]) == pytest.approx(9.0, rel=1e-4)
    for step in (150, 199, 600, 5_000):  # a normal stretch, then the end
        assert torch.equal(EB.apply(sq, items, regions, cfg, step, SPE), sq), step
    assert torch.equal(EB.apply(sq, items, regions, TrainConfig(), 0, SPE), sq)  # off
    assert torch.equal(EB.apply(sq, items, None, cfg, 0, SPE), sq)  # no region maps
    # the weighted mean loss: boosting moves the loss towards the head's error, the scale stays comparable
    err = torch.zeros(1, 1, 8, 8)
    err[0, 0, 2:6, 2:6] = 1.0
    plain = float(err.mean())
    boosted = float(EB.apply(err, [_item()], _batch(None, [_rm()]), cfg, 0, SPE).mean())
    assert boosted > plain


def test_the_trainer_calls_it():
    src = (Path(__file__).resolve().parents[1] / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    assert "sq = elementboost.apply(sq, batch, regions, cfg, at, self.boost_bpe.get(id(cfg), 1))" in src
    assert "regions.batch_index = step * self.boost_per_step + bk" in src


def test_the_map_is_mean_one_and_boosts_face_and_hair():
    cfg = _cfg()
    like = torch.zeros(1, 1, 8, 8)
    m = EB.weight_map([_item()], _batch(None, [_rm()]), cfg, 9.0, like)
    assert m.shape == (1, 1, 8, 8) and abs(float(m.mean()) - 1.0) < 1e-5
    head, outside = m[0, 0, 2:6, 2:6], m[0, 0, 0, 0]
    assert float(head.min()) > float(outside) * 8.9  # 9x the background, whatever the mean did to both
    assert abs(float(head.max() / outside) - 9.0) < 1e-4


def test_areas_choose_what_is_boosted():
    like = torch.zeros(1, 1, 8, 8)
    hair_only = EB.weight_map([_item()], _batch(None, [_rm()]), _cfg(element_boost_areas="hair"), 9.0, like)
    assert float(hair_only[0, 0, 3, 2]) > 8.9 * float(hair_only[0, 0, 0, 0])  # hair boosted
    assert abs(float(hair_only[0, 0, 3, 5]) - float(hair_only[0, 0, 0, 0])) < 1e-6  # the face is not
    with pytest.raises(ValueError):
        EB.parse_areas("face,tail")
    assert EB.parse_areas("hair, face") == ("face", "hair")


def test_picture_with_no_face_gets_no_boost():
    like = torch.zeros(2, 1, 8, 8)
    m = EB.weight_map([_item(), _item()], _batch(None, [_rm(face=False), _rm()]), _cfg(), 9.0, like)
    assert torch.allclose(m[0], torch.ones(1, 8, 8))  # the one with no face: plain loss
    assert float(m[1].max()) > 1.5
    assert EB.weight_map([_item()], _batch(None, [_rm(face=False)]), _cfg(), 9.0, torch.zeros(1, 1, 8, 8)) is None


def test_regularisation_pairs_and_maps_without_parts_are_exempt():
    like = torch.zeros(4, 1, 8, 8)
    items = [_item(reg=True), _item(pair_side="a"), _item(), _item()]
    maps = [_rm(), _rm(), _rm(parts=False), _rm()]
    m = EB.weight_map(items, _batch(None, maps), _cfg(), 9.0, like)
    for i in (0, 1, 2):
        assert torch.allclose(m[i], torch.ones(1, 8, 8)), i
    assert float(m[3].max()) > 1.5
    assert EB.weight_map([_item(reg=True)], _batch(None, [_rm()]), _cfg(), 9.0, torch.zeros(1, 1, 8, 8)) is None


def test_default_off_leaves_the_loss_bit_identical():
    """With the setting off the factor is 1, the map is None and the trainer's `sq` is not multiplied by anything."""
    cfg = TrainConfig()
    sq = torch.rand(2, 4, 8, 8)
    before = sq.clone()
    factor = EB.boost_factor(10, SPE, cfg)
    boost = EB.weight_map([_item(), _item()], _batch(None, [_rm(), _rm()]), cfg, factor, sq)
    assert factor == 1.0 and boost is None
    assert torch.equal(sq, before)
    # a boosted stretch's factor of 1 (weight 1) is a no-op too
    assert EB.weight_map([_item()], _batch(None, [_rm()]), _cfg(element_boost_weight=1.0), 1.0,
                         torch.zeros(1, 1, 8, 8)) is None
    src = (Path(__file__).resolve().parents[1] / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    assert "if cfg.element_boost and not self.region_watch_off:" in src  # the only entry


# ---------------------------------------------------------------- settings and refusals


def test_validate_accepts_the_defaults_and_ignores_the_settings_while_off():
    _cfg().validate_region_actions()
    TrainConfig(element_boost_weight=-5, element_boost_areas="nope").validate_region_actions()  # off: not read


@pytest.mark.parametrize("bad, text", [
    ({"region_weights": True}, "region_weights"),
    ({"region_class_weights": "face=3"}, "region_class_weights"),
    ({"region_steer": True}, "region_steer"),
    ({"optimizer": "hull", "hull_regions": "parts"}, "hull_regions parts"),
    ({"race": True, "race_parallel": True}, "race_parallel"),
    ({"element_boost_weight": 21}, "element_boost_weight"),
    ({"element_boost_areas": "face,tail"}, "element_boost_areas"),
    ({"element_boost_cycle_on": 0}, "element_boost_cycle_on"),
    ({"element_boost_until_steps": -1}, "element_boost_until"),
])
def test_refusals(bad, text):
    with pytest.raises(ValueError, match=text):
        _cfg(**bad).validate_region_actions()


def test_wants_part_maps_and_regions_only_when_on():
    assert not TrainConfig().wants_part_maps() and not TrainConfig().wants_regions()
    assert _cfg().wants_part_maps() and _cfg().wants_regions()


def test_clip_families_refuse_it():
    from rulztrainer import capabilities

    for family in ("ltx2", "ltx25", "wan22_14b", "wan22_14b_i2v"):
        assert "element_boost" in capabilities.violations(family, {"element_boost": True}), family
    assert "element_boost" not in capabilities.violations("sdxl", {"element_boost": True})


def test_race_rows_may_set_it_and_a_row_with_it_gets_its_own_maps():
    assert {"element_boost", "element_boost_weight", "element_boost_areas", "element_boost_cycle_on",
            "element_boost_cycle_off", "element_boost_until_epochs", "element_boost_until_steps"} <= race_mod.ALLOWED
    assert race_mod.region_key(TrainConfig()) != race_mod.region_key(_cfg())  # not one folder: parts needed
    base = race_mod.region_key(TrainConfig())  # (a run without it keeps the keys, hence the folders, it always had)
    assert base == tuple(getattr(TrainConfig(), k) for k in race_mod.REGION_KEYS)


def test_start_warning_under_the_minimum_size():
    import webui

    def mine(cfg):
        return [w for w in webui.start_warnings(cfg) if w.startswith("Element boost")]

    assert not mine(TrainConfig(resolutions=[0.5]))  # off: nothing said
    assert mine(_cfg(resolutions=[0.5]))
    assert "0.52 MP" in mine(_cfg(resolutions=[0.5]))[0]
    assert "never act" in mine(_cfg(resolutions=[0.25, 0.5]))[0]
    assert not mine(_cfg(resolutions=[0.25, 0.5, 0.75, 1.0]))  # some sizes reach it: those pictures are boosted
    assert not mine(_cfg(resolutions=[1.0, 0.5]))
    assert not mine(_cfg(resolutions=[0.75]))  # the limit itself is allowed
    assert not mine(_cfg(resolutions=[1.0]))
    assert not mine(_cfg())  # the default 1024 px
    assert EB.too_small_mp(_cfg(resolutions=[0.25])) == 0.26  # (the setting is in 2^20 pixels, the gate in 1e6)
