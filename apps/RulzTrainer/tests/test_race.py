"""Configuration race (rulztrainer.race): settings parsing and checks, the round schedule, each configuration's items,
and swapping configurations of different rank and layers in and out of one set of LoRA wrappers without either one
noticing (training A, then B, then A gives A exactly what training A alone gives)."""
import json
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import race as R  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.dataset import Item  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402

TINY = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=3, text_dim=32, freq_dim=16, latent_channels=128)


def race_cfg(rows, **kw):
    base = dict(race=True, probe_every=10, face_refs=["ref.png"], steps=40, race_configs=rows)
    return TrainConfig(**{**base, **kw})


def test_overrides_parse_and_format():
    over = R.parse_overrides('learning_rate=2e-4, lora_targets=[q, k, v], lora_blocks="10-31,40", flip_augment=true, '
                             'timestep_sampling=identity, lora_rank=32')
    assert over == {"learning_rate": 2e-4, "lora_targets": ["q", "k", "v"], "lora_blocks": "10-31,40",
                    "flip_augment": True, "timestep_sampling": "identity", "lora_rank": 32}
    assert R.parse_overrides(R.format_overrides(over)) == over
    assert R.parse_overrides("") == {}
    with pytest.raises(ValueError):
        R.parse_overrides("learning_rate 2e-4")


def test_validation():
    race_cfg([{"name": "a"}, {"name": "b", "learning_rate": 2e-4, "lora_rank": 32}]).validate()
    race_cfg([{"name": "a"}, {"name": "b", "optimizer": "automagic3", "automagic_clip_threshold": 0.5}]).validate()
    for rows, kw, msg in (
            ([{"name": "a"}], {}, "at least 2"),
            ([{"name": "a"}, {"name": "b", "steps": 5}], {}, "shares: steps"),
            ([{"name": "a"}, {"name": "a b"}], {}, "letters"),
            ([{"name": "a"}, {"name": "a"}], {}, "unique"),
            ([{"name": "a"}, {"name": "b", "automagic_groups": "bad"}], {}, "configuration 'b'"),
            ([{"name": "a"}, {"name": "b", "optimizer": "automagic3", "automagic_clip_threshold": 0}], {}, "configuration 'b'"),
            ([{"name": "a"}, {"name": "b"}], {"probe_every": 0}, "probes"),
            ([{"name": "a"}, {"name": "b", "nvfp4_backward": "fp8"}], {}, "nvfp4_backward"),
            ([{"name": "a"}, {"name": "b"}], {"resume_state": "x"}, "starts fresh"),
            ([{"name": "a"}, {"name": "b"}, {"name": "c"}], {"steps": 15}, "at least 20 steps")):
        with pytest.raises(ValueError, match=msg):
            race_cfg(rows, **kw).validate()
    names = [(n, c.learning_rate, c.lora_rank, c.race) for n, c, _ in R.variant_configs(
        race_cfg([{"name": "a"}, {"learning_rate": 3e-4, "lora_rank": 8}]))]
    assert names == [("a", 1e-4, 16, False), ("c2", 3e-4, 8, False)]


def test_step_estimate():
    est = R.estimate_steps(10, 2, 100, 3000)  # the example: 10 configurations, 2 warm-up probes, a probe every 100
    assert est["rounds"] == 11 and est["race_own_steps"] == 1100 and est["race_steps"] == 7400
    assert est["total"] == 9300 and est["probes"] == 74
    assert R.estimate_steps(2, 0, 50, 50)["total"] == 100  # 1 round of 2, the winner is done


def test_schedule_drops_the_lowest_after_each_round():
    s = R.RaceSchedule(["a", "b", "c"], warmup=1)
    seq = [(0, 50.0), (1, 60.0), (2, 40.0)]  # round 1: warm-up, nobody leaves
    for idx, score in seq:
        assert s.current == idx and s.record(idx, score) is None
    assert s.history[-1]["dropped"] is None and s.alive == [0, 1, 2]
    for idx, score in [(0, 55.0), (1, 61.0)]:
        assert s.record(idx, score) is None
    assert s.record(2, 70.0) == 0 and s.alive == [1, 2]  # round 2: a has the lowest
    assert s.current == 1
    s.record(1, None)  # no face found: counts as the lowest
    assert s.record(2, 10.0) == 1 and s.done and s.current == 2
    assert s.state()["winner"] == "c" and s.state()["dropped"] == {"a": 2, "b": 3}
    with pytest.raises(ValueError):
        s.record(2, 1.0)  # the race is over
    tie = R.RaceSchedule(["a", "b"], warmup=0)
    tie.record(0, 50.0)
    assert tie.record(1, 50.0) == 1  # a tie drops the later configuration
    with pytest.raises(ValueError):
        R.RaceSchedule(["a", "b"], 0).record(1, 1.0)  # not b's turn


def test_variant_items(tmp_path):
    def item(cat, flip=True):
        return Item(image=tmp_path / "x.png", caption="", width=64, height=64, latent_path=tmp_path / "l.st",
                    latent_flip_path=tmp_path / "f.st" if flip else None, text_path=tmp_path / "t.st",
                    category=cat, region_path=tmp_path / "regions" / f"{cat}_regions.safetensors")

    items = [item("image"), item("face_crop"), item("bust_crop")]
    plain = R.variant_items(items, TrainConfig())
    assert [it.category for it in plain] == ["image"] and plain[0].latent_flip_path is None
    full = R.variant_items(items, TrainConfig(crop_augment="face+bust", flip_augment=True), tmp_path / "other")
    assert [it.category for it in full] == ["image", "face_crop", "bust_crop"]
    assert full[0].latent_flip_path is not None and full[1].region_path == tmp_path / "other" / "face_crop_regions.safetensors"
    assert [it.category for it in R.variant_items(items, TrainConfig(crop_augment="face"))] == ["image", "face_crop"]
    assert R.region_dir(TrainConfig()) != R.region_dir(TrainConfig(face_loss_weight=5.0))


def _inputs(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 128, 4, 4, generator=g), torch.tensor([300.0]), torch.randn(1, 5, 32, generator=g)


def _setup(layouts):
    """A tiny MOSS model with wrappers over the union of the variants' modules, and the variants."""
    torch.manual_seed(0)
    model = MOSSImageTransformer(**TINY)
    union = sorted({n for _, _, names in layouts for n in names})
    wrappers = L.inject_lora(model, 4, 4.0, [], names=union)
    variants = []
    for i, (name, rank, names) in enumerate(layouts):
        v = R.Variant(i, name, TrainConfig(lora_rank=rank, lora_alpha=float(rank)), {}, names)
        v.init_lora(wrappers, seed=42)
        variants.append(v)
    return model, wrappers, variants


def _train_step(model, inj, opt, seed):
    opt.zero_grad(set_to_none=True)
    x, t, c = _inputs(seed)
    model(x, t, c).float().pow(2).mean().backward()
    opt.step()


def _names(model, targets, blocks):
    from rulztrainer import archs

    return archs.arch_by_name("moss_image").lora_module_names(model, targets, blocks)


def test_switching_configurations_is_invisible_to_each_of_them():
    probe = MOSSImageTransformer(**TINY)
    a_names = _names(probe, ["q", "k", "v", "o"], None)
    b_names = _names(probe, ["ffn_up_gate", "ffn_down", "q"], [1, 2])
    layouts = [("a", 4, a_names), ("b", 8, b_names)]

    def run(order):
        model, wrappers, variants = _setup(layouts)
        by_name = {v.name: v for v in variants}
        model.train()
        opts, active = {}, None
        for k, v in enumerate(by_name[n] for n in order):
            if active is not None and active is not v:
                R.swap_out(active, wrappers)
                active.offloaded = R.offload_optimizer(opts[active.name])
            R.swap_in(v, wrappers)
            inj = {n: wrappers[n] for n in v.names}
            if v.name not in opts:
                opts[v.name] = torch.optim.AdamW(L.lora_parameters(inj), lr=1e-2)
            else:
                R.onload_optimizer(opts[v.name], v.offloaded)
            assert all(not wrappers[n].trainable for n in wrappers if n not in v.names)
            assert all(wrappers[n].rank == v.rank and wrappers[n].lora_down.weight.shape[0] == v.rank for n in v.names)
            _train_step(model, inj, opts[v.name], seed=10 + k)
            active = v
        R.swap_out(active, wrappers)
        return {v.name: ({n: w["lora_down"].clone() for n, w in v.weights.items()},
                         {n: w["lora_up"].clone() for n, w in v.weights.items()})
                for v in variants}

    raced = run(["a", "b", "a"])
    # A alone (steps with the same data seeds as its turns: 10 and 12), B alone (its one turn: seed 11)
    alone_a = run_alone(layouts, "a", [10, 12])
    alone_b = run_alone(layouts, "b", [11])
    for name, ref in (("a", alone_a), ("b", alone_b)):
        for got, want in zip(raced[name], ref):
            assert set(got) == set(want)
            assert all(torch.allclose(got[n], want[n], atol=1e-6) for n in got), name


def run_alone(layouts, which, seeds):
    model, wrappers, variants = _setup(layouts)
    v = next(x for x in variants if x.name == which)
    model.train()
    R.swap_in(v, wrappers)
    inj = {n: wrappers[n] for n in v.names}
    opt = torch.optim.AdamW(L.lora_parameters(inj), lr=1e-2)
    for s in seeds:
        _train_step(model, inj, opt, seed=s)
    R.swap_out(v, wrappers)
    return ({n: w["lora_down"] for n, w in v.weights.items()}, {n: w["lora_up"] for n, w in v.weights.items()})


def test_replicas_and_views_follow_the_configuration(tmp_path):
    probe = MOSSImageTransformer(**TINY)
    layouts = [("a", 4, _names(probe, ["q"], None)), ("b", 8, _names(probe, ["ffn_down"], None))]
    model, wrappers, (va, vb) = _setup(layouts)
    replica = MOSSImageTransformer(**TINY)
    replica.load_state_dict({k: v for k, v in model.state_dict().items() if ".lora_" not in k and ".base." not in k},
                            strict=False)
    replica.load_state_dict({k.replace(".base.", "."): v for k, v in model.state_dict().items() if ".base." in k},
                            strict=False)
    rwrap = L.inject_lora(replica, 4, 4.0, [], names=list(wrappers))
    R.swap_in(vb, wrappers)
    L.mirror_lora(wrappers, rwrap)
    for n in wrappers:
        assert rwrap[n].trainable == wrappers[n].trainable and rwrap[n].rank == wrappers[n].rank
        assert torch.equal(rwrap[n].lora_down.weight, wrappers[n].lora_down.weight)
    x, t, c = _inputs(3)
    with torch.no_grad():
        for w in wrappers.values():
            if w.trainable:
                w.lora_up.weight.normal_()
        L.mirror_lora(wrappers, rwrap)
        assert torch.allclose(model(x, t, c), replica(x, t, c))
    R.swap_out(vb, wrappers)
    path = tmp_path / "b.safetensors"
    L.save_lora(vb.view(), path)  # a parked configuration exports straight from its CPU weights
    from safetensors.torch import load_file

    state = load_file(str(path))
    name = vb.names[0]
    assert torch.equal(state[f"diffusion_model.{name}.lora_up.weight"], vb.weights[name]["lora_up"].to(torch.bfloat16))
    assert state[f"diffusion_model.{name}.lora_down.weight"].shape[0] == 8


def test_race_status_carries_face_and_body_behind_the_combined_score():
    """The Monitor's race table shows face and body next to the combined score: [normalized, raw] per variant."""
    from types import SimpleNamespace

    from rulztrainer.likeness import LikenessController
    from rulztrainer.trainer import Trainer

    cfg = TrainConfig(probe_every=10, probe_ema=0.0, likeness_normalize=True, face_scale_span=1.0, face_scale_curve=1.0,
                      body_scale_span=1.0, body_scale_curve=1.0)
    c1, c2 = LikenessController(cfg, face_ceiling=70.0, body_ceiling=60.0), LikenessController(cfg)
    c1.update(0, 15.0, 8.0)  # floors
    c1.update(10, 42.5, 34.0)  # halfway to both ceilings
    v1 = SimpleNamespace(name="a", state={"controller": c1, "step": 10}, overrides={"learning_rate": 1e-4})
    v2 = SimpleNamespace(name="b", state={"controller": c2}, overrides={})
    v3 = SimpleNamespace(name="c", state={}, overrides={})
    rr = SimpleNamespace(schedule=SimpleNamespace(state=lambda: {"names": ["a", "b", "c"]}), active=v2,
                         variants=[v1, v2, v3], estimate={"total": 100})
    out = Trainer._race_status(SimpleNamespace(race=rr))
    assert abs(out["scores"]["a"] - 50.0) < 1e-9 and out["scores"]["b"] is None and out["scores"]["c"] is None
    assert [round(x, 6) for x in out["face"]["a"]] == [50.0, 42.5] and [round(x, 6) for x in out["body"]["a"]] == [50.0, 34.0]
    assert out["face"]["b"] == [None, None] and "c" not in out["face"]
    assert out["steps"] == {"a": 10, "b": None, "c": 0} and out["settings"]["a"] == "learning_rate=0.0001"


def test_race_records_the_step_each_score_was_probed_at():
    s = R.RaceSchedule(["a", "b"], 0)
    assert s.record(0, 40.0, 120) is None
    assert s.steps == {0: 120}
    assert s.record(1, 50.0, 240) == 0  # round 1 ends: a (the lower score) is out
    entry = s.history[0]
    assert entry["scores"] == {"a": 40.0, "b": 50.0} and entry["steps"] == {"a": 120, "b": 240}
    assert s.steps == {}  # the next round starts clean
    s2 = R.RaceSchedule(["a", "b"], 0)  # an old caller without steps still works
    s2.record(0, 1.0)
    s2.record(1, 2.0)
    assert s2.history[0]["steps"] == {"a": None, "b": None}


def test_manual_drop_mid_round_and_when_last_to_probe():
    s = R.RaceSchedule(["a", "b", "c"], warmup=0)
    s.record(0, 50.0, 100)  # a probed; b trains now
    s.drop(2)  # c is dropped by hand before its turn
    assert s.alive == [0, 1] and s.pending == [1] and s.dropped[2] == 1 and s.manual == {2}
    assert s.current == 1 and s.history == []  # the round goes on with b
    assert s.record(1, 40.0, 100) == 1  # b ends the round: the lowest (b) leaves the usual way
    assert s.done and s.alive == [0] and s.state()["winner"] == "a" and s.state()["manual"] == ["c"]
    # the active one is the last to be probed: dropping it ends the round without an automatic drop
    s = R.RaceSchedule(["a", "b", "c"], warmup=0)
    s.record(0, 50.0, 100)
    s.record(1, 60.0, 100)
    s.drop(2)
    assert s.alive == [0, 1] and s.round == 2 and s.pending == [0, 1]
    assert s.history[0]["dropped"] == "c" and s.history[0]["manual"] is True
    assert s.history[0]["scores"] == {"a": 50.0, "b": 60.0} and s.history[0]["steps"] == {"a": 100, "b": 100}
    # dropping the one training now with two left makes the other the winner
    s.drop(0)
    assert s.done and s.current == 1 and s.state()["winner"] == "b" and s.manual == {0, 2}
    with pytest.raises(ValueError):
        s.drop(1)  # the race is over
    with pytest.raises(ValueError):
        R.RaceSchedule(["a", "b"], 0).drop(5)


def test_patience_drops_each_one_when_it_stalls_and_the_best_ever_wins():
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, drop_lowest=False, patience=2, total_steps=100)
    assert s.keeps_all
    s.record(0, 30.0, 10, best=30.0, best_step=10, since_improve=0)
    s.record(1, 20.0, 10, best=20.0, best_step=10, since_improve=0)
    s.record(2, 10.0, 10, best=10.0, best_step=10, since_improve=0)
    assert s.alive == [0, 1, 2] and s.history[0]["dropped"] is None  # behind is no reason to leave
    s.record(0, 29.0, 20, best=30.0, best_step=10, since_improve=1)
    s.record(1, 25.0, 20, best=25.0, best_step=20, since_improve=0)
    s.record(2, 15.0, 20, best=15.0, best_step=20, since_improve=0)
    assert s.record(0, 28.0, 30, best=30.0, best_step=10, since_improve=2) is None
    assert s.just_dropped == [0] and s.alive == [1, 2] and s.stale == {0} and s.current == 1  # a leaves at once
    s.record(1, 26.0, 30, best=26.0, best_step=30, since_improve=0)
    s.record(2, 20.0, 30, best=20.0, best_step=30, since_improve=0)
    assert s.history[-1]["left"] == {"a": "patience"} and s.history[-1]["scores"] == {"a": 28.0, "b": 26.0, "c": 20.0}
    assert "a out after 2 probes without improvement" in R.describe_round(s.history[-1], s)
    s.record(1, 25.0, 40, best=26.0, best_step=30, since_improve=1)
    s.record(2, 24.0, 40, best=24.0, best_step=40, since_improve=0)
    s.record(1, 24.0, 50, best=26.0, best_step=30, since_improve=2)  # b stalls too: c is the last one racing
    assert s.done and s.alive == [2] and s.state()["winner"] is None and s.state()["last"] == "c"
    # c trains on to the end; the winner is the highest best anyone reached, a's 30 unless c passes it
    assert s.decide({2: 29.0}) == 0 and s.state()["winner"] == "a"
    s.champion = None
    assert s.decide({2: 30.0}) == 2  # a tie goes to the one that trained to the end


def test_a_configuration_dropped_by_hand_cannot_win_on_an_earlier_best():
    """In a race decided at the end (race_patience_drop, or race_drop_lowest off) the winner was the best score among
    everyone but the drifted ones, so one taken out with the Monitor's Drop button could still win and be copied to
    <job>_best.safetensors."""
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, drop_lowest=False, total_steps=100)
    assert s.keeps_all
    s.record(0, 60.0, 10, best=60.0, best_step=10, since_improve=0)
    s.record(1, 30.0, 10, best=30.0, best_step=10, since_improve=0)
    s.record(2, 40.0, 10, best=40.0, best_step=10, since_improve=0)
    s.drop(0)  # a had the highest score, and you dropped it
    s.drop(1)
    assert s.done and s.manual == {0, 1}
    assert s.decide({0: 60.0, 1: 30.0, 2: 45.0}) == 2 and s.state()["winner"] == "c"
    # patience drops with the round's lowest leaving too: a dropped by hand mid-round, b the round's lowest
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, patience=2, total_steps=100)
    assert s.keeps_all
    s.record(0, 60.0, 10, best=60.0, best_step=10, since_improve=0)
    s.drop(0)
    s.record(1, 30.0, 10, best=30.0, best_step=10, since_improve=0)
    assert s.record(2, 40.0, 10, best=40.0, best_step=10, since_improve=0) == 1 and s.done
    assert s.decide({0: 60.0, 1: 30.0, 2: 45.0}) == 2  # a's 60 does not count; b's 30 still could have
    # dropped by hand or for drift, everyone with a score: the highest of them all, rather than no winner
    s = R.RaceSchedule(["a", "b"], warmup=0, drop_lowest=False, total_steps=100)
    s.record(0, 50.0, 10, best=50.0, best_step=10, since_improve=0)
    s.record(1, 20.0, 10, best=None, since_improve=0)
    s.drop(0)
    assert s.decide() == 0


def test_without_dropping_the_lowest_everyone_trains_all_the_steps():
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, drop_lowest=False, total_steps=20)
    for step in (10, 20):
        for i, score in enumerate((10.0, 30.0, 20.0)):
            if not s.done:
                s.record(i, score, step, best=score, best_step=step, since_improve=0)
    assert s.finished == {0, 1} and s.alive == [2] and s.done  # c, the last, trains its own last turn on
    assert s.history[-1]["left"] == {"a": "finished", "b": "finished"} and s.decide() == 1
    assert R.estimate_steps(3, 0, 10, 20, drop_lowest=False)["total"] == 60


def test_a_racer_out_of_patience_stays_while_its_likeness_rises_again():
    s = R.RaceSchedule(["a", "b"], warmup=0, drop_lowest=False, patience=2, total_steps=100, rising=True)
    assert s.rising and not R.RaceSchedule(["a", "b"], 0, patience=0, rising=True).rising  # needs the patience drop
    s.record(0, 50.0, 10, best=50.0, since_improve=0)
    s.record(1, 40.0, 10, best=40.0, since_improve=0)
    s.record(0, 44.0, 20, best=50.0, since_improve=1)  # a dips
    s.record(1, 41.0, 20, best=41.0, since_improve=0)
    s.record(0, 47.0, 30, best=50.0, since_improve=2)  # out of patience, but rising from 44: it stays
    assert s.alive == [0, 1] and s.just_dropped == []
    s.record(1, 42.0, 30, best=42.0, since_improve=0)
    assert s.history[-1]["spared"] == {"a": 2} and "left" in s.history[-1] and not s.history[-1]["left"]
    assert "a stays: 2 probes without improvement but rising again" in R.describe_round(s.history[-1], s)
    s.record(0, 49.0, 40, best=50.0, since_improve=3)  # still rising
    s.record(1, 43.0, 40, best=43.0, since_improve=0)
    s.record(0, 48.5, 50, best=50.0, since_improve=4)  # not rising: it leaves
    assert s.just_dropped == [0] and s.stale == {0} and "spared" not in s.history[-1]
    plain = R.RaceSchedule(["a", "b"], warmup=0, drop_lowest=False, patience=2, total_steps=100)
    for i, (score, since) in enumerate([(50.0, 0), (40.0, 0), (44.0, 1), (41.0, 0), (47.0, 2)]):
        plain.record(i % 2, score, 10 * (i // 2 + 1), since_improve=since)
    assert plain.just_dropped == [0]  # without the rule the dip ends it


def test_patience_and_lowest_drops_together():
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, patience=1)
    s.record(0, 50.0, 10, best=50.0, since_improve=0)
    s.record(1, 40.0, 10, best=40.0, since_improve=1)  # b stalls
    assert s.just_dropped == [1]
    assert s.record(2, 30.0, 10, best=30.0, since_improve=0) == 2  # and c is the round's lowest
    assert s.just_dropped == [2] and s.done and s.alive == [0]


def test_race_mode_checks():
    race_cfg([{"name": "a"}, {"name": "b"}, {"name": "c"}], steps=10, race_drop_lowest=False).validate()
    with pytest.raises(ValueError, match="multiple of probe_every"):
        race_cfg([{"name": "a"}, {"name": "b"}], steps=45, race_drop_lowest=False).validate()
    with pytest.raises(ValueError, match="race_patience"):
        race_cfg([{"name": "a"}, {"name": "b"}], race_patience_drop=True, race_patience=0).validate()


def test_trainer_decides_the_winner_at_the_end(tmp_path):
    from types import SimpleNamespace

    from rulztrainer import trainer as T

    sched = R.RaceSchedule(["a", "b"], 0, drop_lowest=False, patience=1, total_steps=40)
    sched.record(0, 50.0, 10, best=50.0, best_step=10, since_improve=0)
    sched.record(1, 40.0, 10, best=40.0, best_step=10, since_improve=0)
    sched.record(0, 45.0, 20, best=50.0, best_step=10, since_improve=1)  # a stalls: b races on alone
    base = race_cfg([{"name": "a"}, {"name": "b"}], job_name="job")
    ctl = {0: SimpleNamespace(best=50.0, best_step=10), 1: SimpleNamespace(best=44.0, best_step=40)}
    variants = [SimpleNamespace(name=n, idx=i, cfg=base, state={"controller": ctl[i]}) for i, n in enumerate("ab")]
    (tmp_path / "job_a_best.safetensors").write_bytes(b"a")
    (tmp_path / "job_best.safetensors").write_bytes(b"b")  # the last one's, kept after the race
    fake = SimpleNamespace(job_dir=tmp_path, race=SimpleNamespace(schedule=sched, variants=variants, base_cfg=base))
    fake._race_report = lambda: None
    T.Trainer._race_decide(fake)
    assert sched.champion == 0 and (tmp_path / "job_best.safetensors").read_bytes() == b"a"
    assert (tmp_path / "job_winner.yaml").exists() and sched.state()["winner"] == "a"


def test_the_last_one_racing_keeps_its_own_best_until_the_end(tmp_path):
    from types import SimpleNamespace

    from rulztrainer import trainer as T

    sched = R.RaceSchedule(["a", "b", "c"], 0, drop_lowest=False, total_steps=20)
    for idx, score in ((0, 30.0), (1, 20.0), (2, 25.0)):
        sched.record(idx, score, 10, best=score, best_step=10, since_improve=0)
    for idx, score in ((0, 34.0), (1, 22.0)):
        sched.record(idx, score, 20, best=score, best_step=20, since_improve=0)  # a and b finish: c trains on alone
    assert sched.done and sched.alive == [2]
    base = race_cfg([{"name": "a"}, {"name": "b"}, {"name": "c"}], job_name="job", race_drop_lowest=False)
    ctl = {0: SimpleNamespace(best=34.0, best_step=20), 1: SimpleNamespace(best=22.0, best_step=20),
           2: SimpleNamespace(best=33.0, best_step=20)}
    variants = [SimpleNamespace(name=n, idx=i, cfg=base, overrides={}, state={"controller": ctl[i]})
                for i, n in enumerate("abc")]
    fake = SimpleNamespace(job_dir=tmp_path, cfg=base, stage_tag="", race=SimpleNamespace(
        schedule=sched, variants=variants, base_cfg=base, active=variants[2], running=False))
    fake._race_running = lambda: fake.race.running
    fake._file_tag = lambda: ""
    fake._race_report = lambda: None
    (tmp_path / "job_c_best.safetensors").write_bytes(b"c at 10")
    T.Trainer._race_finish(fake)
    assert not (tmp_path / "job_best.safetensors").exists()  # nothing is the run's best before the end decides
    assert T.Trainer._best_tag(fake) == "_c"  # c's new bests go on in its own file
    (tmp_path / "job_c_best.safetensors").write_bytes(b"c at 20")
    (tmp_path / "job_a_best.safetensors").write_bytes(b"a")
    T.Trainer._race_decide(fake)
    assert sched.champion == 0 and (tmp_path / "job_best.safetensors").read_bytes() == b"a"
    assert (tmp_path / "job_c_best.safetensors").read_bytes() == b"c at 20"  # c's best is not overwritten
    assert T.Trainer._best_tag(fake) == ""  # once decided, the run's own name again

    ctl[2].best = 40.0  # c wins: its own best becomes the run's
    sched.champion = None
    T.Trainer._race_decide(fake)
    assert sched.champion == 2 and (tmp_path / "job_best.safetensors").read_bytes() == b"c at 20"


def test_trainer_reads_the_drop_request(tmp_path):
    from types import SimpleNamespace

    from rulztrainer import trainer as T

    sched = R.RaceSchedule(["a", "b", "c"], warmup=0)
    variants = [SimpleNamespace(name=n, idx=i, alive=True, state={"step": 120}) for i, n in enumerate("abc")]
    calls = []
    fake = SimpleNamespace(job_dir=tmp_path, race=SimpleNamespace(schedule=sched, variants=variants, active=variants[0]))
    fake._race_drop = lambda v: calls.append(("drop", v.name)) or setattr(v, "alive", False)
    fake._race_activate = lambda v: (calls.append(("activate", v.name)), setattr(fake.race, "active", v))
    fake._race_finish = lambda: calls.append(("finish", fake.race.active.name))
    fake._race_report = lambda: calls.append(("report",))
    drops = T.Trainer._race_manual_drops
    assert drops(fake, 130, [], []) is False  # no request file
    (tmp_path / "RACE_DROP").write_text("c\nnobody\n")
    assert drops(fake, 130, [], []) is False  # c is not training: no switch; "nobody" is ignored
    assert not (tmp_path / "RACE_DROP").exists() and calls[0] == ("drop", "c") and sched.alive == [0, 1]
    (tmp_path / "RACE_DROP").write_text("a\n")
    assert drops(fake, 130, [], []) is True  # the one training now: b takes over, and as the last one it wins
    assert variants[0].state["step"] == 130 and fake.race.active is variants[1]
    assert ("activate", "b") in calls and ("finish", "b") in calls and sched.done


def test_a_configuration_sets_the_quantized_backward_it_races():
    import types

    from rulztrainer import quant as Q

    w = torch.randn(32, 64)
    model = torch.nn.Sequential(Q.QuantLinear(Q.quantize_weight(w, "int8"), None), torch.nn.Linear(4, 4))
    race_cfg([{"name": "a"}, {"name": "b", "int8_backward": "int8", "nvfp4_backward": "fp4"}]).validate()
    for back in ("int8", "bf16"):
        R.configure_backward(types.SimpleNamespace(int8_matmul=True, int8_backward=back, nvfp4_matmul=True,
                                                          nvfp4_backward="fp4"), [model])
        assert model[0].int8_backward == back


# ---------------------------------------------------------------- the minimum gap (race_drop_margin)

# Race 0 (2026-12-07): two identical rows (same initialisation, image order and noise), Krea 2, 8 probe seeds, two
# seeds, probed every 200 steps of 2000. Per job, per round (1-10): [[smoothed score, per-seed combined scores] for
# row "base", the same for row "twin"]. Identical settings: every gap below is training noise.
_RACE0 = json.loads(
    "{\"race0_s42\":[[[6.43,[20.22,7.29,29.18,17.9,19.89,9.49,22.7,28.65]],[6.4,[14.55,8.13,32.01,18.44,24.95,10.62,14.02,30.73]]],[[19.96,[40.78,19.91,57.52,31.87,39.36,18.26,44.15,45.2]],[19.06,[39.05,21.09,54.47,38.04,25.65,16.93,43.17,41.58]]],[[34.07,[51.73,44.26,48.68,58.01,54.36,36.68,57.37,49.98]],[27.05,[37.8,33.49,47.99,29.48,32.09,24.94,44.84,36.89]]],[[29.53,[23.75,20.59,37.95,21.46,21.71,17.02,41.2,23.82]],[32.53,[32.36,35.92,39.16,38.94,40.75,32.29,50.65,36.23]]],[[26.24,[28.81,12.04,36.4,13.17,39.23,15.9,33.34,12.5]],[31.67,[35.78,23.28,50.11,36.52,16.59,17.4,44.51,29.78]]],[[35.21,[32.15,40.79,58.5,29.5,57.16,44.16,62.1,36.99]],[35.36,[33.3,35.97,49.38,36.26,48.65,30.26,60.14,23.15]]],[[40.78,[32.26,52.7,49.7,46.75,52.56,52.46,52.27,35.27]],[39.19,[35.8,44.08,51.01,39.88,46.95,33.74,52.0,42.38]]],[[42.93,[32.23,48.48,48.76,38.43,53.69,31.66,55.98,53.92]],[40.13,[32.9,47.08,32.68,46.52,40.76,30.77,64.24,38.25]]],[[42.27,[38.55,47.21,36.73,48.5,39.69,37.8,50.06,36.37]],[40.05,[38.87,44.28,36.25,35.16,28.12,39.07,61.14,39.56]]],[[44.51,[49.27,45.56,56.92,47.24,43.1,30.45,56.38,46.23]],[42.56,[46.19,41.89,46.05,49.64,34.14,39.72,60.79,44.33]]]],\"race0_s1234\":[[[7.06,[22.43,10.51,27.11,26.75,5.35,14.68,26.64,27.74]],[7.29,[23.42,12.61,27.07,27.19,8.12,8.82,30.43,21.51]]],[[19.87,[39.2,49.32,41.46,27.8,23.45,20.47,52.57,30.0]],[19.99,[37.64,48.15,42.48,36.15,20.54,20.9,48.09,30.28]]],[[34.69,[62.27,62.48,55.78,50.19,44.92,52.68,52.4,29.71]],[34.58,[51.27,54.72,58.87,52.24,38.73,55.7,53.17,42.98]]],[[38.88,[38.77,47.43,50.42,47.33,38.32,45.93,48.56,30.09]],[37.5,[51.15,45.39,47.41,34.8,26.42,27.63,53.15,40.74]]],[[43.51,[46.01,52.63,56.0,49.33,54.51,36.5,57.27,34.78]],[39.43,[39.21,45.42,43.17,46.23,38.57,38.27,45.52,35.32]]],[[40.57,[32.59,38.73,52.96,30.81,28.04,31.22,55.81,33.41]],[37.4,[34.6,33.03,55.38,29.67,24.66,44.01,42.03,22.5]]],[[37.46,[34.77,30.65,47.06,42.34,25.26,27.74,50.44,21.76]],[35.23,[36.33,26.0,34.87,23.35,38.64,25.6,48.74,35.79]]],[[34.27,[29.58,29.73,36.36,22.22,18.57,40.62,39.03,35.33]],[33.39,[27.75,23.8,53.62,15.11,38.66,30.41,42.4,24.72]]],[[37.59,[43.26,34.99,43.86,37.42,32.54,46.45,52.8,37.88]],[36.92,[42.61,34.18,45.49,40.52,42.85,35.98,53.2,30.11]]],[[45.76,[65.14,42.37,66.94,58.19,53.01,59.64,54.5,38.09]],[44.49,[55.62,51.37,59.37,51.49,52.52,55.33,49.75,45.25]]]]}"
)


def _race0(job, warmup, confidence, margin=7.5, max_close=99):
    s = R.RaceSchedule(["base", "twin"], warmup, drop_lowest=True, total_steps=2000, confidence=confidence,
                       max_close=max_close, margin=margin)
    for r, row in enumerate(_RACE0[job], start=1):
        for i, (ema, seeds) in enumerate(row):
            if i in s.alive:
                s.record(i, ema, step=200 * r, seeds=seeds)
        if s.done:
            break
    return s


@pytest.mark.parametrize("job", ["race0_s42", "race0_s1234"])
@pytest.mark.parametrize("warmup", [0, 2, 4])
@pytest.mark.parametrize("confidence", [0.0, 0.9, 0.95])
def test_the_margin_keeps_identical_rows_until_their_steps_are_used_up(job, warmup, confidence):
    s = _race0(job, warmup, confidence)
    drops = [h for h in s.history if h["dropped"]]
    assert len(drops) == 1 and drops[0]["round"] == 10 and s.done
    assert drops[0]["test"]["why"] == "steps"
    # with the usual close-call limit, a drop can only be a close call or the steps used up, never a "real" gap
    t = _race0(job, warmup, confidence, max_close=3)
    assert t.history and all(h["test"]["why"] in ("close", "steps") for h in t.history if h["dropped"])
    assert any(h["dropped"] for h in t.history)
    # every round of both reads in the log (close calls, the steps drop and the close-call drop, any confidence)
    for sched in (s, t):
        for h in sched.history:
            assert R.describe_round(h, sched).startswith(f"{h['round']}: ")


def test_the_bug_without_a_margin_the_paired_test_drops_an_identical_row():
    s = _race0("race0_s42", 0, 0.9, margin=0)
    first = next(h for h in s.history if h["dropped"])
    assert first["round"] == 3 and first["test"]["why"] == "paired"


def _two(a, b, **kw):
    s = R.RaceSchedule(["a", "b"], warmup=0, **kw)
    s.record(0, a)
    s.record(1, b)
    return s


def test_a_big_enough_gap_drops_at_once_and_a_small_one_is_a_close_round():
    s = _two(60.0, 51.0, margin=7.5, max_close=3)
    assert s.history[-1]["dropped"] == "b" and s.history[-1]["test"]["why"] == "margin"
    assert s.history[-1]["test"]["gap"] == pytest.approx(9.0) and s.history[-1]["test"]["margin"] == 7.5
    assert "b is out (lowest, 9.0 points below a)" in R.describe_round(s.history[-1], s)
    c = _two(60.0, 53.0, margin=7.5, max_close=3)
    assert c.history[-1]["dropped"] is None and c.alive == [0, 1] and c.close == 1
    text = R.describe_round(c.history[-1], c)
    assert "too close to call" in text and "7.0 points below a" in text and "7.5 points" in text
    # the close-call limit still ends a margin-only race
    for _ in range(2):
        c.record(0, 60.0)
        c.record(1, 53.0)
    assert c.close == 3 and not c.done
    c.record(0, 60.0)
    c.record(1, 53.0)
    assert c.done and c.history[-1]["test"]["why"] == "close"
    assert "still too close to call after 3 rounds" in R.describe_round(c.history[-1], c)
    assert c.state()["margin"] == 7.5


def test_a_gap_whose_seeds_disagree_is_still_close_with_confidence_on():
    s = R.RaceSchedule(["a", "b"], warmup=0, confidence=0.9, margin=7.5, max_close=3)
    s.record(0, 60.0, seeds=[80, 40, 70, 50])
    s.record(1, 50.0, seeds=[40, 80, 50, 70])  # 10 points behind on average, but the seeds cannot agree on it
    assert s.history[-1]["dropped"] is None and s.history[-1]["close"]["gap"] == pytest.approx(10.0)
    assert "p " in R.describe_round(s.history[-1], s) and "10.0 points below a" in R.describe_round(s.history[-1], s)
    ok = R.RaceSchedule(["a", "b"], warmup=0, confidence=0.9, margin=7.5)
    ok.record(0, 60.0, seeds=[58, 62, 60, 60])
    ok.record(1, 50.0, seeds=[49, 51, 50, 50])
    assert ok.history[-1]["dropped"] == "b" and ok.history[-1]["test"]["why"] == "paired"
    assert "10.0 points below a" in R.describe_round(ok.history[-1], ok)


def test_a_racer_with_no_score_leaves_and_margin_zero_drops_at_once():
    s = R.RaceSchedule(["a", "b"], warmup=0, margin=7.5)
    s.record(0, 50.0)
    s.record(1, None)
    assert s.history[-1]["dropped"] == "b" and s.history[-1]["test"]["why"] == "margin"
    both = R.RaceSchedule(["a", "b"], warmup=0, margin=7.5)
    both.record(0, None)
    both.record(1, None)
    assert both.history[-1]["dropped"] is None and "close" in both.history[-1]
    plain = R.RaceSchedule(["a", "b"], warmup=0, margin=0, confidence=0)
    plain.record(0, 50.0)
    plain.record(1, 49.9)
    assert plain.history[-1]["dropped"] == "b" and "test" not in plain.history[-1]
    assert R.RaceSchedule(["a", "b"], 0, margin=-3).margin == 0
    assert R.RaceSchedule(["a", "b"], 0, margin=7.5, follow=True).margin == 0


def _three_close_rounds(**kw):
    s = R.RaceSchedule(["a", "b", "c"], warmup=0, margin=7.5, max_close=3, **kw)
    for _ in range(3):
        for i, score in enumerate((60.0, 55.0, 53.0)):  # c is 7.0 behind a: too close to call
            s.record(i, score, drift=0.0)
    assert s.close == 3 and s.alive == [0, 1, 2]
    return s


def test_a_round_someone_else_leaves_in_starts_the_close_calls_again():
    # a drift departure: nobody is judged on score that round, so the next close round is the first of a new row
    s = _three_close_rounds(drift=0.5, drift_probes=1)
    s.record(0, 60.0, drift=0.0)
    s.record(1, 55.0, drift=0.9)
    s.record(2, 53.0, drift=0.0)
    assert s.history[-1]["left"] == {"b": "drift"} and s.close == 0 and s.alive == [0, 2]
    s.record(0, 60.0, drift=0.0)
    s.record(2, 53.0, drift=0.0)
    assert s.history[-1]["dropped"] is None and s.close == 1 and s.alive == [0, 2]
    # a drop by hand that ends the round stands in for the round's own: the same
    m = _three_close_rounds()
    m.record(0, 60.0)
    m.record(1, 55.0)
    m.drop(2)
    assert m.history[-1]["manual"] and m.close == 0 and m.alive == [0, 1]
    m.record(0, 60.0)
    m.record(1, 53.0)
    assert m.history[-1]["dropped"] is None and m.close == 1 and m.alive == [0, 1]
    # a drop by hand in the middle of a round: that round's close call is the first of a new row
    h = _three_close_rounds()
    h.drop(1)
    h.record(0, 60.0)
    h.record(2, 53.0)
    assert h.history[-1]["dropped"] is None and h.close == 1 and h.alive == [0, 2]
    # a patience departure: the same
    p = _three_close_rounds(patience=2)
    p.record(0, 60.0, since_improve=0)
    p.record(1, 55.0, since_improve=2)
    p.record(2, 53.0, since_improve=0)
    assert p.history[-1]["left"] == {"b": "patience"} and p.history[-1]["dropped"] is None and p.close == 1


def test_the_margin_is_validated_and_the_report_carries_the_noise_note(tmp_path):
    race_cfg([{"name": "a"}, {"name": "b"}], race_drop_margin=0.0).validate()
    assert TrainConfig().race_drop_margin == 7.5
    with pytest.raises(ValueError, match="race_drop_margin"):
        race_cfg([{"name": "a"}, {"name": "b"}], race_drop_margin=-1.0).validate()
    bad = race_cfg([{"name": "a"}, {"name": "b"}])
    bad.race_drop_margin = -1.0
    with pytest.raises(ValueError, match="race_drop_margin"):
        R.validate(bad)
    s = R.RaceSchedule(["a", "b"], warmup=0, margin=7.5)
    R.write_report(tmp_path / "race.json", s, [])
    note = json.loads((tmp_path / "race.json").read_text(encoding="utf-8"))["noise_note"]
    assert "race_drop_margin (7.5 points)" in note and "noise" in note
    off = R.RaceSchedule(["a", "b"], warmup=0, drop_lowest=False)
    R.write_report(tmp_path / "race2.json", off, [])
    assert "noise_note" not in json.loads((tmp_path / "race2.json").read_text(encoding="utf-8"))
