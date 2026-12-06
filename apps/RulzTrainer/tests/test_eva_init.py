"""EVA start (lora_init: eva, rulztrainer/eva.py): the PCA, the rank distribution, the collector, the start, files with a
rank per layer, the config's refusals, a race row's start and tiny runs. CPU only."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))

from rulztrainer import eva  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import race as race_mod  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402
from test_run_safety import TINY, _go as _run, _job, _status, rig  # noqa: E402,F401  (rig: the tiny-model run fixture)


def _go(cfg):
    torch.manual_seed(42)  # (the run's cached latents are drawn from the global generator: the same in every run)
    return _run(cfg)


# ---------------------------------------------------------------- helpers


def _data(rows: int, feats: int, scales, seed: int) -> torch.Tensor:
    basis = torch.linalg.qr(torch.randn(feats, feats, generator=torch.Generator().manual_seed(1234)))[0]  # (fixed)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(rows, len(scales), generator=g) * torch.tensor(scales, dtype=torch.float32)
    return z @ basis[: len(scales)] + 0.01 * torch.randn(rows, feats, generator=g)


class Toy(nn.Module):
    """q, k and v read one tensor; o reads another; `idle` is never called."""

    def __init__(self, rank=3, dora=False, idle=1):
        super().__init__()
        mk = lambda: L.LoRALinear(nn.Linear(16, 16, bias=False), rank, float(rank), dora=dora)  # noqa: E731
        self.q, self.k, self.v, self.o = mk(), mk(), mk(), mk()
        self.idles = nn.ModuleList([mk() for _ in range(idle)])
        if dora:
            for m in self.wrappers().values():
                nn.init.normal_(m.dora_scale, 1.0, 0.1)

    def wrappers(self) -> dict:
        out = {"q": self.q, "k": self.k, "v": self.v, "o": self.o}
        out.update({f"idle{i}": m for i, m in enumerate(self.idles)})
        return out

    def forward(self, x):
        y = self.q(x) + self.k(x) + self.v(x)
        return self.o(y * 2.0)


def _batcher(model: Toy, scales=(8.0, 4.0, 2.0), noisy: bool = False, seed: int = 0):
    def run(i: int) -> bool:
        x = _data(256, 16, scales, seed + i)
        if noisy:
            x = torch.randn(256, 16, generator=torch.Generator().manual_seed(seed + 100 + i))
        with torch.no_grad():
            model(x)
        return True

    return run


def _mixed(rank=4):
    """A tiny MOSS model's LoRA with a different rank (and non-zero weights) on every layer."""
    torch.manual_seed(0)
    model = MOSSImageTransformer(**TINY).to(torch.bfloat16)
    inj = L.inject_lora(model, rank, float(rank), ["q", "k", "v"])
    g = torch.Generator().manual_seed(5)
    for i, (name, m) in enumerate(inj.items()):
        r = (3, 8, 13, 1, 6, 10)[i % 6]
        L.resize_lora(m, r, 2.0 * r / rank if i % 2 else float(r), down=torch.randn(r, m.in_features, generator=g) * 0.1,
                      up=torch.randn(m.out_features, r, generator=g) * 0.1)
    return model, inj


def _fresh(rank=4):
    torch.manual_seed(1)
    model = MOSSImageTransformer(**TINY).to(torch.bfloat16)
    return model, L.inject_lora(model, rank, float(rank), ["q", "k", "v"])


# ---------------------------------------------------------------- 1. the PCA


@pytest.mark.parametrize("k", [3, 20])  # 2k < the smaller side (svd_lowrank), and 2k >= it (the exact SVD)
def test_pca_matches_the_svd_of_the_centred_data(k):
    x = _data(300, 20, [10, 6, 3.5, 2, 1.2, 0.5], 1)
    pca = eva.IncrementalPCA(k if k <= 20 else 20)
    for part in x.split(60):
        pca.partial_fit(part.clone())
    xc = x - x.mean(0)
    u, s, vt = torch.linalg.svd(xc, full_matrices=False)
    n = 3
    cos = (pca.components_[:n] * vt[:n]).sum(1).abs()
    assert torch.all(cos > 0.99), cos
    assert torch.allclose(pca.singular_values_[:n], s[:n], rtol=0.05)
    assert torch.allclose(pca.mean_.float(), x.mean(0), atol=1e-5)
    ratio = s.square() / s.square().sum()
    assert torch.allclose(pca.explained_variance_ratio_[:n], ratio[:n], rtol=0.05)


def test_pca_is_repeatable_and_leaves_the_random_stream_alone():
    x = _data(200, 30, [9, 5, 3], 2)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a = eva.IncrementalPCA(4).partial_fit(x.clone()).components_
    assert torch.equal(torch.get_rng_state(), before)
    b = eva.IncrementalPCA(4).partial_fit(x.clone()).components_
    assert torch.equal(a, b)


def test_pca_leaves_an_fp32_batch_and_the_layer_inputs_alone():
    x = _data(200, 30, [9, 5, 3], 3)
    keep = x.clone()
    pca = eva.IncrementalPCA(4)
    pca.partial_fit(x)
    pca.partial_fit(x)  # (the later batches' path centres in place too)
    assert torch.equal(x, keep)
    model = Toy(rank=3, idle=0)  # fp32 layers: the hook's batch is the layer's live fp32 input
    same = []

    def run(i):
        xi = _data(256, 16, (8.0, 4.0, 2.0), i)
        before = xi.clone()
        with torch.no_grad():
            model(xi)
        same.append(torch.equal(xi, before))
        return True

    eva.collect(model.wrappers(), run, rho=1.0, max_batches=3)
    assert same and all(same)


# ---------------------------------------------------------------- 2. the rank distribution


def test_distribution_total_floor_caps_and_base_rank():
    ratios = {"a": [0.5, 0.2, 0.1, 0.05], "b": [0.1, 0.05, 0.02, 0.01], "c": [0.3, 0.29, 0.28, 0.01]}
    members = {"a": 1, "b": 1, "c": 1}
    r = eva.distribute_ranks(ratios, members, 6)
    assert sum(r.values()) == 6 and min(r.values()) >= 1 and all(r[g] <= 4 for g in r)
    assert r["b"] == 1  # the weakest layer keeps its floor and gets no more
    assert r["c"] >= r["a"]  # c's 2nd and 3rd directions explain more than a's 2nd and 3rd
    flat = {g: [1 / 4] * 4 for g in "abc"}
    assert eva.distribute_ranks(flat, members, 3) == {"a": 1, "b": 1, "c": 1}  # the budget is the floor
    cap = eva.distribute_ranks({"a": [0.9, 0.05], "b": [0.04, 0.01]}, {"a": 1, "b": 1}, 10)
    assert cap == {"a": 2, "b": 2}  # no group takes more than it has components for


def test_rho_one_gives_every_layer_its_base_rank():
    model = Toy(rank=3, idle=0)
    res = eva.collect(model.wrappers(), _batcher(model), rho=1.0, max_batches=6)
    assert set(res.ranks.values()) == {3}
    assert res.base == {n: 3 for n in model.wrappers()}


def test_layers_that_share_an_input_get_one_rank():
    ratios = {"qkv": [0.6, 0.3, 0.2, 0.01], "o": [0.5, 0.1, 0.05, 0.01]}
    r = eva.distribute_ranks(ratios, {"qkv": 3, "o": 1}, 10)  # a rank of qkv costs 3
    assert sum(r["qkv"] * 3 + r["o"] for _ in [0]) <= 10
    assert r["qkv"] >= 2


# ---------------------------------------------------------------- 3. the collector


def test_collector_groups_qkv_and_not_a_different_tensor_and_settles(monkeypatch):
    model = Toy(rank=3, idle=0)
    fits = []
    real = eva.EvaCollector._fit
    monkeypatch.setattr(eva.EvaCollector, "_fit", lambda self, group, x: (fits.append(group.head), real(self, group, x))[1])
    res = eva.collect(model.wrappers(), _batcher(model), rho=1.0, tau=0.99, max_batches=8)
    assert res.group_of["q"] == res.group_of["k"] == res.group_of["v"] == "q"
    assert res.group_of["o"] == "o"  # its input is another tensor (y * 2)
    assert res.groups == 2 and not res.unmeasured and not res.unsettled
    assert res.batches < 8  # every group settled
    assert fits.count("q") == res.batches or fits.count("q") <= res.batches


def test_a_shared_input_group_takes_its_largest_wanted_rank_at_rho_one():
    """A race's pass (rho 1): q is in a rank-2 row's targets and k in a rank-5 row's. The q/k/v group must hand out
    (and settle) 5 directions, as PEFT gives layers that share an input the largest max_components."""
    model = Toy(rank=3, idle=0)
    ranks = {"q": 2, "k": 5, "v": 2, "o": 3}
    res = eva.collect(model.wrappers(), _batcher(model, scales=(8.0, 6.0, 4.5, 3.0, 2.0, 1.0)), rho=1.0, tau=0.99,
                      max_batches=24, ranks=ranks)
    assert res.ranks["q"] == res.ranks["k"] == res.ranks["v"] == 5 and res.ranks["o"] == 3
    assert res.components["k"].shape[0] >= 5 and not res.unsettled
    assert res.base == ranks


def test_a_settled_group_stops_collecting(monkeypatch):
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            mk = lambda: L.LoRALinear(nn.Linear(16, 16, bias=False), 3, 3.0)  # noqa: E731
            self.stable, self.noise = mk(), mk()

        def forward(self, x, n):
            return self.stable(x) + self.noise(n)

    m = Two()
    fits = []
    real = eva.EvaCollector._fit
    monkeypatch.setattr(eva.EvaCollector, "_fit", lambda self, group, x: (fits.append(group.head), real(self, group, x))[1])

    def run(i):
        with torch.no_grad():
            m(_data(256, 16, (8, 4, 2), i), torch.randn(256, 16, generator=torch.Generator().manual_seed(50 + i)))
        return True

    res = eva.collect({"stable": m.stable, "noise": m.noise}, run, rho=1.0, tau=0.995, max_batches=8)
    assert fits.count("stable") < fits.count("noise") == 8
    assert res.unsettled == ["noise"] and res.settled == 1


def test_different_tensor_later_in_the_forward_is_not_grouped():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            mk = lambda: L.LoRALinear(nn.Linear(16, 16, bias=False), 2, 2.0)  # noqa: E731
            self.a, self.b = mk(), mk()

        def forward(self, x):
            y = self.a(x)
            del x  # (its memory may be reused by the next tensor: matching by address would group them)
            z = torch.randn(256, 16, generator=torch.Generator().manual_seed(9))
            return y + self.b(z)

    n = Net()
    res = eva.collect({"a": n.a, "b": n.b}, lambda i: (n(_data(256, 16, (5, 2), i)), True)[1], rho=1.0, max_batches=3)
    assert res.group_of["a"] == "a" and res.group_of["b"] == "b"


def test_hooks_are_gone_afterwards_also_on_a_raising_forward():
    model = Toy(idle=0)

    def hooks():
        return sum(len(m._forward_pre_hooks) for m in model.wrappers().values())

    eva.collect(model.wrappers(), _batcher(model), rho=1.0, max_batches=3)
    assert hooks() == 0

    def boom(i):
        if i == 1:
            raise RuntimeError("the forward failed")
        return _batcher(model)(i)

    with pytest.raises(RuntimeError, match="the forward failed"):
        eva.collect(model.wrappers(), boom, rho=1.0, max_batches=5)
    assert hooks() == 0


def test_an_out_of_memory_stops_with_the_levers():
    model = Toy(idle=0)

    def oom(i):
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(eva.EvaError, match="batch_size.*resolution.*block_swap"):
        eva.collect(model.wrappers(), oom, rho=1.0)
    assert sum(len(m._forward_pre_hooks) for m in model.wrappers().values()) == 0


# ---------------------------------------------------------------- 4. the start


def test_start_sets_a_from_the_directions_and_b_to_zero():
    for whiten in (False, True):
        model = Toy(rank=2, idle=0)
        x = _data(64, 16, (8, 4, 2), 77)
        before = model(x).detach().clone()
        res = eva.collect(model.wrappers(), _batcher(model), rho=2.0, max_batches=6)
        stats = eva.apply_eva(res, model.wrappers(), whiten=whiten)
        assert sum(res.ranks[n] for n in "qkvo") == 8  # the budget: four layers x base rank 2
        for name, m in model.wrappers().items():
            r = res.ranks[name]
            assert m.rank == r and m.lora_down.weight.shape == (r, 16) and m.lora_up.weight.shape == (16, r)
            want = res.components[name][:r].float()
            if whiten:
                want = want / res.singular[name][:r].float().sqrt().reshape(-1, 1)
            assert torch.allclose(m.lora_down.weight, want, atol=1e-6)
            assert torch.count_nonzero(m.lora_up.weight) == 0
            assert m.alpha == pytest.approx(2.0 * r / 2) and m.scale == pytest.approx(1.0)  # alpha x r / base rank
            assert m.lora_down.out_features == r and m.lora_up.in_features == r
        assert torch.equal(model(x).detach(), before)  # the model is unchanged at step 0
        assert stats["mean_row_norm"] > 0


def test_start_keeps_the_parameters_and_dora_magnitude():
    model = Toy(rank=2, dora=True, idle=0)
    params = {n: (m.lora_down.weight, m.lora_up.weight, m.dora_scale) for n, m in model.wrappers().items()}
    mags = {n: m.dora_scale.detach().clone() for n, m in model.wrappers().items()}
    res = eva.collect(model.wrappers(), _batcher(model), rho=2.0, max_batches=5)
    eva.apply_eva(res, model.wrappers())
    for n, m in model.wrappers().items():
        assert m.lora_down.weight is params[n][0] and m.lora_up.weight is params[n][1] and m.dora_scale is params[n][2]
        assert torch.equal(m.dora_scale.detach(), mags[n])


# ---------------------------------------------------------------- 5. layers it could not measure


def test_unmeasured_layers_keep_the_default_start_at_the_base_rank():
    model = Toy(rank=3, idle=1)
    default = {n: m.lora_down.weight.detach().clone() for n, m in model.wrappers().items()}
    res = eva.collect(model.wrappers(), _batcher(model), rho=2.0, max_batches=8)
    assert res.unmeasured == ["idle0"] and "idle0" not in res.ranks
    eva.apply_eva(res, model.wrappers())
    idle = model.idles[0]
    assert idle.rank == 3 and torch.equal(idle.lora_down.weight, default["idle0"]) and idle.alpha == 3.0
    assert sum(res.ranks.values()) == 12  # the idle layer's rank is out of the budget (4 layers x 3)


def test_more_than_half_unmeasured_raises():
    model = Toy(rank=3, idle=5)  # 5 of 9 never run
    with pytest.raises(eva.EvaError, match="could not measure 5 of the 9"):
        eva.collect(model.wrappers(), _batcher(model), rho=1.0, max_batches=3)


# ---------------------------------------------------------------- 6. a rank per layer in every file format


@pytest.mark.parametrize("fmt", L.LORA_FORMATS)
def test_mixed_rank_round_trip(tmp_path, fmt):
    _, src = _mixed()
    path = tmp_path / f"{fmt}.safetensors"
    L.save_lora(src, path, dtype=torch.float32, fmt=fmt)
    _, dst = _fresh(rank=4)
    resized = L.fit_ranks_to_file(dst, path)
    assert resized == sum(1 for m in src.values() if m.rank != 4)
    assert L.load_lora_weights(dst, path) == len(src)
    for name, m in src.items():
        assert dst[name].rank == m.rank
        assert torch.allclose(dst[name].delta_weight(), m.delta_weight(), atol=1e-5), (fmt, name)


def test_parse_comfy_lora_and_mirror_to_a_config_rank_replica(tmp_path):
    _, src = _mixed()
    path = tmp_path / "comfy.safetensors"
    L.save_lora(src, path, dtype=torch.float32, fmt="comfy")
    parsed = L.parse_comfy_lora(load_file(str(path)))
    assert len(parsed) == len(src)
    for name, m in src.items():
        kind, down, up, scale = parsed[name]
        assert kind == "lora" and down.shape[0] == m.rank
        assert torch.allclose((up.float() @ down.float()) * scale, m.delta_weight(), atol=1e-5)
    _, replica = _fresh(rank=4)  # a data-parallel replica / the sampling model: made at the config's rank
    L.mirror_lora(src, replica)
    for name, m in src.items():
        assert replica[name].rank == m.rank and replica[name].lora_down.weight.shape == m.lora_down.weight.shape
        assert torch.allclose(replica[name].delta_weight(), m.delta_weight(), atol=1e-6)
    snaps = L.lora_snapshots(L.lora_state(src))  # the probe worker's route
    _, other = _fresh(rank=4)
    L.mirror_lora(snaps, other)
    assert all(torch.equal(other[n].delta_weight(), m.delta_weight()) for n, m in src.items())


# ---------------------------------------------------------------- 7. a default run still refuses a rank mismatch


def test_default_resume_with_another_rank_still_raises_with_the_hint(tmp_path):
    _, src = _mixed()
    path = tmp_path / "eva.safetensors"
    L.save_lora(src, path, dtype=torch.float32)
    _, dst = _fresh(rank=4)
    with pytest.raises(ValueError, match="Rank mismatch.*resume it with lora_init: eva"):
        L.load_lora_weights(dst, path)


# ---------------------------------------------------------------- 8. the config


def _bad(msg, **kw):
    with pytest.raises(ValueError, match=msg):
        TrainConfig(**kw).validate()


def test_config_refusals_and_defaults():
    TrainConfig().validate()
    TrainConfig(lora_init="eva").validate()
    TrainConfig(lora_init="eva", dora=True).validate()  # DoRA is allowed
    _bad("lora_init must be default or eva", lora_init="pissa")
    _bad("network_type", lora_init="eva", network_type="lokr")
    _bad("network_type", lora_init="eva", network_type="oft")
    _bad("fine-tune", lora_init="eva", finetune=True)
    _bad("eva_rho", lora_init="eva", eva_rho=0.5)
    _bad("eva_rho", lora_init="eva", eva_rho=9.0)
    _bad("eva_tau", lora_init="eva", eva_tau=0.0)
    _bad("eva_tau", lora_init="eva", eva_tau=1.5)
    _bad("eva_batches", lora_init="eva", eva_batches=1)
    _bad("Wan 2.2 A14B", lora_init="eva", model_arch="wan22_14b")


def test_eva_settings_are_ignored_while_the_start_is_default():
    TrainConfig(lora_init="default", eva_rho=99.0, eva_tau=7.0, eva_batches=0, network_type="lokr").validate()


def test_a_race_with_an_eva_row_needs_rho_one():
    rows = [{"name": "a"}, {"name": "b", "lora_init": "eva"}]
    base = dict(race=True, probe_every=10, face_refs=["ref.png"], steps=40, race_configs=rows)
    _bad("eva_rho: 1.0", **base)
    TrainConfig(eva_rho=1.0, **base).validate()
    TrainConfig(eva_rho=1.0, **{**base, "race_configs": [{"name": "a"}, {"name": "b"}]}).validate()
    TrainConfig(**{**base, "race_configs": [{"name": "a"}, {"name": "b"}]}).validate()  # no EVA anywhere: rho is ignored
    _bad("eva_rho: 1.0", lora_init="eva", **{**base, "race_configs": [{"name": "a"}, {"name": "b"}]})


def test_the_new_fields_are_a_race_group_and_do_not_change_the_shape_keys():
    assert race_mod.RACE_KEYS["LoRA start"] == ("lora_init", "eva_batches", "eva_tau", "eva_whiten")
    assert "eva_rho" not in race_mod.ALLOWED
    assert not set(race_mod.SHAPE_KEYS) & set(race_mod.RACE_KEYS["LoRA start"])
    assert "lora_init" in race_mod.ALLOWED


def test_a_default_configs_public_form_has_no_eva_keys():
    from rulztrainer.savemeta import public_config

    pub = public_config(TrainConfig())
    assert not [k for k in pub if k.startswith("eva_") or k == "lora_init"]
    assert public_config(TrainConfig(lora_init="eva"))["lora_init"] == "eva"
    assert eva.metadata(TrainConfig()) is None
    assert eva.metadata(TrainConfig(lora_init="eva", eva_rho=1.5))["eva_rho"] == 1.5


# ---------------------------------------------------------------- 9. a race row's start


def test_a_race_row_starts_from_the_directions_and_a_default_row_is_untouched():
    model = Toy(rank=3, idle=0)
    wrappers = model.wrappers()
    res = eva.collect(wrappers, _batcher(model), rho=1.0, max_batches=6, ranks={n: 3 for n in wrappers})
    names = list(wrappers)
    eva_cfg = TrainConfig(lora_rank=2, lora_alpha=2.0, lora_init="eva", seed=11)
    plain_cfg = TrainConfig(lora_rank=2, lora_alpha=2.0, seed=11)
    row_eva = race_mod.Variant(0, "e", eva_cfg, {}, names)
    row_plain = race_mod.Variant(1, "p", plain_cfg, {}, names)
    reference = race_mod.Variant(2, "r", plain_cfg, {}, names)
    for v in (row_eva, row_plain, reference):
        v.init_lora(wrappers, 11)
    comps = {n: res.components[n].clone() for n in names}
    assert eva.init_variant(row_eva, res) == 4
    for n in names:
        assert torch.equal(row_eva.weights[n]["lora_down"], comps[n][:2].float())
        assert torch.count_nonzero(row_eva.weights[n]["lora_up"]) == 0
        for part in row_plain.weights[n]:  # a row that is not EVA: bit-identical to a run without EVA
            assert torch.equal(row_plain.weights[n][part], reference.weights[n][part])
        assert torch.equal(res.components[n], comps[n])  # (and the result is not changed by a row)


def test_a_layer_the_pass_could_not_measure_keeps_the_rows_default_start():
    model = Toy(rank=3, idle=1)
    wrappers = model.wrappers()
    res = eva.collect(wrappers, _batcher(model), rho=1.0, max_batches=5)
    cfg = TrainConfig(lora_rank=3, lora_alpha=3.0, lora_init="eva", seed=3)
    v, ref = race_mod.Variant(0, "e", cfg, {}, list(wrappers)), race_mod.Variant(1, "r", cfg, {}, list(wrappers))
    v.init_lora(wrappers, 3)
    ref.init_lora(wrappers, 3)
    assert eva.init_variant(v, res) == 4
    assert torch.equal(v.weights["idle0"]["lora_down"], ref.weights["idle0"]["lora_down"])


# ---------------------------------------------------------------- 10, 11. tiny runs


def _record_forwards(monkeypatch):
    seen = []
    real = T.Trainer._forward

    def spy(self, model, noisy, t, *a, **k):
        if torch.is_grad_enabled():  # the training forwards (the EVA pass runs with no gradient)
            seen.append((noisy.detach().float().clone(), t.detach().clone()))
        return real(self, model, noisy, t, *a, **k)

    monkeypatch.setattr(T.Trainer, "_forward", spy)
    return seen


def _lora_ranks(path) -> dict:
    return {k.removesuffix(".lora_down.weight"): v.shape[0] for k, v in load_file(str(path)).items()
            if k.endswith(".lora_down.weight")}


def test_a_tiny_eva_run_trains_saves_and_leaves_the_batches_noise_and_sigmas_alone(rig, monkeypatch):
    cfg, _, _ = rig
    seen = _record_forwards(monkeypatch)
    default = dataclasses.replace(cfg, job_name="plain")
    _go(default)
    plain_forwards, seen[:] = list(seen), []
    eva_cfg = dataclasses.replace(cfg, job_name="withdata", lora_init="eva", eva_rho=2.0, eva_batches=4)
    tr = _go(eva_cfg)
    assert _status(eva_cfg)["stage"] == "finished" and _status(eva_cfg)["step"] == 6
    assert len(seen) == len(plain_forwards) > 0
    for (n1, t1), (n2, t2) in zip(plain_forwards, seen):  # the same pictures, sigmas and noise at every step
        assert torch.equal(n1, n2) and torch.equal(t1, t2)
    # the default run's file has nothing of EVA, the EVA run's records its start
    plain_file, eva_file = _job(default) / "plain.safetensors", _job(eva_cfg) / "withdata.safetensors"
    assert "rulztrainer_lora_init" not in L.read_metadata(plain_file)
    assert "lora_init" not in json.loads(L.read_metadata(plain_file)["rulztrainer_config"])
    info = json.loads(L.read_metadata(eva_file)["rulztrainer_lora_init"])
    assert info["lora_init"] == "eva" and info["eva_rho"] == 2.0 and info["eva_batches"] >= 2
    ranks = _lora_ranks(eva_file)
    assert sum(ranks.values()) == 4 and len(ranks) == 2  # two layers, base rank 2: the same total rank
    assert tr.eva_result.batches >= 2
    assert all(torch.isfinite(v).all() for v in load_file(str(eva_file)).values())
    peft = json.loads(L.read_metadata(eva_file)["lora_adapter_metadata"]) if "lora_adapter_metadata" in \
        L.read_metadata(eva_file) else None
    assert peft is None or isinstance(peft, dict)


def test_two_default_runs_save_the_same_file(rig):
    cfg, _, _ = rig
    a, b = dataclasses.replace(cfg, job_name="one"), dataclasses.replace(cfg, job_name="two")
    _go(a)
    _go(b)
    fa, fb = load_file(str(_job(a) / "one.safetensors")), load_file(str(_job(b) / "two.safetensors"))
    assert fa.keys() == fb.keys() and all(torch.equal(fa[k], fb[k]) for k in fa)


def test_an_eva_run_resumes_from_its_state_and_from_its_lora(rig):
    cfg, _, _ = rig
    first = dataclasses.replace(cfg, job_name="start", lora_init="eva", eva_rho=2.0, eva_batches=4, save_every=3,
                                save_state=True)
    _go(first)
    state = _job(first) / "state_000006"
    assert (state / "train_state.pt").exists()
    saved = _lora_ranks(state / "lora.safetensors")
    resumed = dataclasses.replace(first, job_name="again", resume_state=str(state), steps=9)
    _go(resumed)
    assert _status(resumed)["stage"] == "finished" and _status(resumed)["step"] == 9
    assert _lora_ranks(_job(resumed) / "again.safetensors") == saved  # the per-layer ranks carried on
    from_file = dataclasses.replace(first, job_name="fromfile", resume_state="", steps=9,
                                    resume_from=str(_job(first) / "start.safetensors"))
    _go(from_file)
    assert _status(from_file)["stage"] == "finished"
    assert _lora_ranks(_job(from_file) / "fromfile.safetensors") == saved


def test_a_default_run_cannot_resume_an_eva_lora_of_other_ranks(rig):
    cfg, _, _ = rig
    eva_cfg = dataclasses.replace(cfg, job_name="x", lora_init="eva", eva_rho=2.0, eva_batches=4, steps=3)
    _go(eva_cfg)
    ranks = _lora_ranks(_job(eva_cfg) / "x.safetensors")
    if len(set(ranks.values())) == 1 and set(ranks.values()) == {2}:
        pytest.skip("this tiny model's directions gave every layer the base rank")
    bad = dataclasses.replace(cfg, job_name="y", resume_from=str(_job(eva_cfg) / "x.safetensors"), steps=3)
    with pytest.raises(ValueError, match="Rank mismatch"):
        _go(bad)
