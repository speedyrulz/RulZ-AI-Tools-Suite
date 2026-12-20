"""Module dropout (module_dropout, Drop-LoRA-Path): off is exactly the old trainer; a skipped module is the frozen layer's
output and a kept one is base + delta / (1 - p), for every adapter kind (DoRA and the fused int8 path too); the draw is
deterministic by (seed, step, copy, batch), nested between rates, leaves the global RNG alone and keeps at least one
module that takes a gradient; checkpointed recomputes see the same draw; skipped modules keep .grad None; the
LoRA-off passes still give the frozen model; every optimizer copes with None grads on some adapters; data parallel
sums copies that skipped different modules; config, race keys and the real training loop (Trainer.run on a tiny model
and a parallel race step). CPU only, no model weights."""
import dataclasses
import logging
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import psoft as P  # noqa: E402
from rulztrainer import race as R  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig, module_dropout_reason  # noqa: E402
from rulztrainer.multigpu import DataParallelLoRA  # noqa: E402

IN_F, OUT_F = 24, 16
KINDS = ("lora", "lokr", "loha", "glora", "delora", "psoft", "oft", "boft", "hra", "oftlora", "oftlokr", "loralokr",
         "oftloralokr")
DORA_KINDS = ("lora", "lokr", "loha", "glora")
LINEAR_IN_STRENGTH = ("lora", "lokr", "loha", "glora", "delora", "psoft", "oft", "hra", "oftlora", "oftlokr", "loralokr",
                      "oftloralokr")  # (BOFT's stages multiply, so its strength is checked against `multiplier` only)


def _layer(kind, dora=False, seed=0):
    torch.manual_seed(seed)
    base = nn.Linear(IN_F, OUT_F, bias=True)
    base.requires_grad_(False)
    kw = {"block": 8, "factor": 4}
    if kind == "hra":
        kw = {}
    if kind == "delora":
        kw["delora_lambda"] = 3.0
    m = L.LoRALinear(base, 4, 8.0, kind=kind, dora=dora, **kw)
    if kind == "psoft":
        P.prepare({"lin": m}, {**P.DEFAULTS, "svd": "full"}, "cpu")
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.adapter_params().items():
            if name == "dora_scale":
                p.mul_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name == "delora_lambda":
                p.fill_(2.0)
            else:
                p.add_(0.3 * torch.randn(p.shape, generator=g))
    return m


def _x(seed=5):
    return torch.randn(3, 7, IN_F, generator=torch.Generator().manual_seed(seed))


class Chain(nn.Module):
    """n Linear layers in a residual chain (the stand-in for a DiT's blocks)."""

    def __init__(self, n=6, dim=16):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n))
        self.requires_grad_(False)

    def forward(self, x, ckpt=False):
        for lin in self.layers:
            x = x + (checkpoint(lambda t, l=lin: torch.tanh(l(t)), x, use_reentrant=False) if ckpt
                     else torch.tanh(lin(x)))
        return x


def _chain(n=6, kind="lora"):
    m = Chain(n)
    inj = L.inject_lora(m, 4, 4.0, [], names=[f"layers.{i}" for i in range(n)], kind=kind)
    g = torch.Generator().manual_seed(2)
    for q in L.lora_parameters(inj):
        with torch.no_grad():
            q.copy_(0.2 * torch.randn(q.shape, generator=g))
    return m, inj


def _grads(inj):
    return {n: [None if q.grad is None else q.grad.clone() for q in m.adapter_params().values()]
            for n, m in inj.items()}


def _scales(inj):
    return [m.drop_scale for m in inj.values()]


# ------------------------------------------------------------------------------------------------ off


def test_off_touches_nothing_and_makes_no_generator(monkeypatch):
    m, inj = _chain()
    x = torch.randn(2, 16, generator=torch.Generator().manual_seed(9))
    plain = m(x)
    made = []
    monkeypatch.setattr(L, "module_drop_seed", lambda *a, **k: made.append(a) or 0)
    state = torch.get_rng_state().clone()
    with L.module_dropped(inj, 0.0, 1, 2, 0, 0) as drawn:
        assert drawn is None and set(_scales(inj)) == {1.0}
        inside = m(x)
    assert torch.equal(inside, plain) and not made and torch.equal(torch.get_rng_state(), state)


# ------------------------------------------------------------------------------------------------ the maths


@pytest.mark.parametrize("dora", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_skipped_is_the_frozen_layer_and_kept_is_base_plus_delta_over_one_minus_p(kind, dora):
    if dora and kind not in DORA_KINDS:
        pytest.skip("DoRA decomposes an added delta (LoRA, LoKr, LoHa, GLoRA)")
    p = 0.3
    m, x = _layer(kind, dora), _x()
    frozen = m.base(x)
    full = m(x)
    assert not torch.allclose(full, frozen, atol=1e-4)  # (the adapter does something)
    m.drop_scale = 0.0
    assert torch.equal(m(x), frozen)  # exactly the frozen layer's output
    m.drop_scale = 1.0 / (1.0 - p)
    kept = m(x)
    m.drop_scale = 1.0
    m.multiplier = 1.0 / (1.0 - p)  # the same strength through the multiplier the layers always had
    assert torch.equal(kept, m(x))
    m.multiplier = 1.0
    if kind in LINEAR_IN_STRENGTH:  # y = W x + s delta: base + delta / (1 - p)
        assert torch.allclose(kept, frozen + (full - frozen) / (1.0 - p), atol=2e-4, rtol=1e-4)
    assert torch.equal(m(x), full)  # and nothing is left behind


@pytest.mark.parametrize("kind", ["lora", "oft", "hra", "oftlora"])
def test_a_skipped_module_keeps_the_sampling_extras_and_the_training_adapter(kind):
    m, x = _layer(kind), _x()
    down, up = torch.randn(2, IN_F), torch.randn(OUT_F, 2)
    m.train_down, m.train_up = down, up
    expected = m.base(x) + nn.functional.linear(nn.functional.linear(x, down), up)
    m.drop_scale = 0.0
    assert torch.allclose(m(x), expected, atol=1e-5)  # as at multiplier 0: the training adapter still acts
    m.drop_scale = 1.0
    m.multiplier = 0.0
    assert torch.allclose(m(x), expected, atol=1e-5)


def test_the_expected_output_over_many_draws_is_the_undropped_output():
    n, p, trials = 40, 0.3, 3000
    names = [f"m{i}" for i in range(n)]
    total = torch.zeros(n, dtype=torch.float64)
    for step in range(trials):
        skipped = L.module_drop_draw(names, p, 11, step)
        total += torch.tensor([0.0 if nm in skipped else 1.0 / (1.0 - p) for nm in names], dtype=torch.float64)
    assert ((total / trials) - 1.0).abs().max() < 0.07
    lay, x = _layer("lora"), _x()
    outs = []
    for step in range(1500):  # (one module of a pair of 20: skipped about 30% of the time, kept ones scaled up)
        skipped = L.module_drop_draw([f"m{i}" for i in range(20)], 0.3, 4, step)
        lay.drop_scale = 0.0 if "m0" in skipped else 1.0 / 0.7
        outs.append(lay(x))
    lay.drop_scale = 1.0
    delta = (lay(x) - lay.base(x)).abs().max()
    assert (torch.stack(outs).mean(0) - lay(x)).abs().max() < 0.12 * delta


# ------------------------------------------------------------------------------------------------ fused int8


def test_the_fused_path_gets_the_scaled_strength(monkeypatch):
    from test_fused_lora import _layer as fused_layer, _w8a8_on_cpu  # noqa: F401
    from rulztrainer import quant as Q

    monkeypatch.setattr(Q, "w8a8_supported", _w8a8_on_cpu)
    monkeypatch.setattr(Q, "_W8A8_WARNED", False)
    seen = []
    real = Q.QuantLinear.forward_lora

    def spy(self, x, h, down, up, scale):
        seen.append(scale)
        return real(self, x, h, down, up, scale)

    monkeypatch.setattr(Q.QuantLinear, "forward_lora", spy)
    lin = fused_layer("int8", "bf16", 8, mult=1.0)
    lin.fused_lora = True
    x = torch.randn(2, 33, 512, generator=torch.Generator().manual_seed(1)).bfloat16()
    full = lin(x)
    s = lin.scale
    assert seen == [s]
    seen.clear()
    p = 0.25
    lin.drop_scale = 1.0 / (1.0 - p)
    kept = lin(x)
    assert seen == [pytest.approx(s / (1.0 - p))]
    lin.drop_scale = 0.0
    seen.clear()
    skipped = lin(x)
    assert not seen  # the frozen layer alone: no fused call
    lin.drop_scale = 1.0
    frozen = lin.base(x)
    assert torch.equal(skipped, frozen)
    lin.fused_lora = False  # the plain path agrees with the fused one at the scaled strength
    lin.multiplier = 1.0 / (1.0 - p)
    plain_kept = lin(x)
    assert (kept.float() - plain_kept.float()).abs().max() <= 0.05 * plain_kept.float().abs().max()
    assert not torch.equal(full, kept)


# ------------------------------------------------------------------------------------------------ the draw


def test_the_draw_is_deterministic_nested_and_leaves_every_random_stream_alone():
    names = [f"m{i}" for i in range(50)]
    random.seed(5)
    py_state = random.getstate()
    torch.manual_seed(77)
    state = torch.get_rng_state().clone()
    a = L.module_drop_draw(names, 0.3, 9, 4, 1, 2)
    assert a == L.module_drop_draw(names, 0.3, 9, 4, 1, 2)  # same arguments, same draw (a retry, a resume)
    assert L.module_drop_draw(names, 0.1, 9, 4, 1, 2) < a  # a module skipped at 0.1 is skipped at 0.3
    assert 0 < len(L.module_drop_draw(names, 0.1, 9, 4, 1, 2)) < len(a) < len(names)
    for other in ((10, 4, 1, 2), (9, 5, 1, 2), (9, 4, 0, 2), (9, 4, 1, 3)):  # seed, step, copy, batch each matter
        assert L.module_drop_draw(names, 0.3, *other) != a
    assert L.module_drop_draw(list(reversed(names)), 0.3, 9, 4, 1, 2) == a  # (the order of the dict does not)
    assert torch.equal(torch.get_rng_state(), state) and random.getstate() == py_state


def test_at_least_one_module_always_stays_and_it_is_one_that_takes_a_gradient():
    names = ["a", "b", "c"]
    for step in range(300):
        assert len(L.module_drop_draw(names, 0.9, 0, step)) < 3
    # eligible: only "c" learns from this batch (the rest are gradless): it is the one kept when all would go
    for step in range(300):
        assert "c" not in L.module_drop_draw(names, 0.9, 0, step, eligible=["c"])
    m, inj = _chain(4)
    gradless_names = ["layers.0", "layers.1", "layers.2"]
    for step in range(60):
        with L.gradless([inj[n] for n in gradless_names]), L.module_dropped(inj, 0.9, 3, step) as drawn:
            assert inj["layers.3"].drop_scale > 0 and drawn[0] <= 3  # the one that trains stays on
    assert set(_scales(inj)) == {1.0}


def test_the_scales_are_restored_whatever_happens_inside():
    m, inj = _chain(5)
    with pytest.raises(RuntimeError, match="boom"):
        with L.module_dropped(inj, 0.5, 1, 1):
            assert set(_scales(inj)) <= {0.0, 2.0} and 0.0 in _scales(inj)
            raise RuntimeError("boom")
    assert set(_scales(inj)) == {1.0}
    with pytest.raises(ValueError, match="below 1"):
        with L.module_dropped(inj, 1.0, 1, 1):
            pass
    assert set(_scales(inj)) == {1.0}


# ------------------------------------------------------------------------------------------------ gradients


def test_a_skipped_module_ends_the_step_with_grad_none():
    m, inj = _chain(8)
    x = torch.randn(3, 16, generator=torch.Generator().manual_seed(4))
    with L.module_dropped(inj, 0.5, 1, 1) as drawn:
        assert 0 < drawn[0] < 8
        m(x).pow(2).mean().backward()
    got = _grads(inj)
    none = {n for n, gs in got.items() if all(g is None for g in gs)}
    assert len(none) == drawn[0]  # exactly the skipped ones have no grad at all (not a zero)
    assert all(all(g is not None for g in gs) for n, gs in got.items() if n not in none)
    assert set(_scales(inj)) == {1.0}


def test_a_checkpointed_recompute_sees_the_same_draw():
    m, inj = _chain(6)
    x = torch.randn(3, 16, generator=torch.Generator().manual_seed(4)).requires_grad_(False)
    out = {}
    for ckpt in (False, True):
        for q in L.lora_parameters(inj):
            q.grad = None
        with L.module_dropped(inj, 0.4, 5, 3, 0, 1) as drawn:
            loss = m(x, ckpt=ckpt).pow(2).mean()
            loss.backward()  # (the recompute runs in this backward, inside the block)
        out[ckpt] = (loss.item(), _grads(inj), drawn)
    assert out[True][2] == out[False][2] and 0 < out[True][2][0] < 6
    assert out[True][0] == pytest.approx(out[False][0], rel=1e-6)
    for n in out[False][1]:
        for g1, g2 in zip(out[False][1][n], out[True][1][n]):
            assert (g1 is None) == (g2 is None)
            if g1 is not None:
                assert torch.allclose(g1, g2, atol=1e-6)


def test_the_lora_off_pass_still_gives_the_frozen_model_and_the_draw_survives_it():
    m, inj = _chain(5)
    x = torch.randn(3, 16, generator=torch.Generator().manual_seed(4))
    with L.switched_off([inj], list(inj)):
        frozen = m(x)
    with L.module_dropped(inj, 0.4, 2, 1) as drawn:
        before = _scales(inj)
        dropped_out = m(x)
        L.set_multiplier(inj, 0.0)  # the trainer's lora_off_pred / _dop_pass
        try:
            assert torch.equal(m(x), frozen)  # (multiplier 0: the frozen model, whatever the draw)
        finally:
            L.set_multiplier(inj, 1.0)
        assert _scales(inj) == before and torch.equal(m(x), dropped_out)  # 1.0 afterwards still drops
        with L.switched_off([inj], list(inj)):
            assert torch.equal(m(x), frozen)
        assert torch.equal(m(x), dropped_out)
    assert not torch.equal(dropped_out, m(x))  # (outside the block: the whole LoRA again)


# ------------------------------------------------------------------------------------------------ config and race


def test_config_default_validation_and_reason():
    assert TrainConfig().module_dropout == 0.0
    base = dict(datasets=[{"path": "a"}])
    for bad in (-0.1, 0.95, 1.0):
        with pytest.raises(ValueError, match="module_dropout"):
            TrainConfig(**base, module_dropout=bad).validate()
    for good in (0.0, 0.1, 0.3, 0.9):
        TrainConfig(**base, module_dropout=good).validate()
    assert module_dropout_reason(TrainConfig()) == ""
    assert module_dropout_reason(TrainConfig(network_type="oft")) == ""
    assert "fine-tune" in module_dropout_reason(TrainConfig(finetune=True))


def test_race_rows_set_it_per_configuration_and_it_is_not_a_shape():
    assert "module_dropout" in R.ALLOWED and "module_dropout" not in R.SHAPE_KEYS and "lora_dropout" not in R.SHAPE_KEYS
    cfg = TrainConfig(race=True, race_configs=[{"name": "d0", "module_dropout": 0}, {"name": "d1", "module_dropout": 0.1},
                                               {"name": "d3", "module_dropout": 0.3}])
    rows = {n: c for n, c, _ in R.variant_configs(cfg)}
    assert (rows["d0"].module_dropout, rows["d1"].module_dropout, rows["d3"].module_dropout) == (0.0, 0.1, 0.3)
    assert R.parse_overrides("module_dropout=0.3") == {"module_dropout": 0.3}
    relay = dict(race=True, race_follow=True, steps=100, probe_every=50, face_refs=["x.png"])
    R.validate(TrainConfig(**relay, race_configs=[{"name": "a", "module_dropout": 0}, {"name": "b", "module_dropout": 0.3}]))
    with pytest.raises(ValueError, match="lora_rank"):  # (a shape key still is refused in a relay)
        R.validate(TrainConfig(**relay, race_configs=[{"name": "a"}, {"name": "b", "lora_rank": 8}]))


def test_the_control_is_greyed_out_on_a_fine_tune_and_says_why():
    from rulztrainer.app import rules

    class Box:
        enabled = True

        def enable(self):
            self.enabled = True

        def disable(self):
            self.enabled = False

    class Why:
        text, visible = "", False

    box, why = Box(), Why()
    rules.sync_module_dropout(SimpleNamespace(finetune=True), [box], why)
    assert not box.enabled and why.visible and "no LoRA modules" in why.text
    rules.sync_module_dropout(SimpleNamespace(finetune=False), [box], why)
    assert box.enabled and not why.visible and why.text == ""


def test_a_test_run_ignores_it_like_lora_dropout():
    from rulztrainer.app import subruns

    assert subruns.test_ignores("module_dropout") and subruns.test_ignores("lora_dropout")


# ------------------------------------------------------------------------------------------------ the trainer's helper


class _Fake:
    """What Trainer._module_drop reads of a trainer."""

    pair = None

    def __init__(self, injected, ft=None):
        self.replicas = [(None, injected, "cpu")]
        self.ft = ft
        self._md_logged = set()

    _module_drop = T.Trainer._module_drop


def _job(fake, step=4):
    return (fake.replicas[0], [], None, None, None, None, None, None, step, 1, None, None)


def test_the_trainer_helper_draws_from_the_configurations_seed_logs_once_and_does_nothing_off(caplog):
    m, inj = _chain(8)
    fake = _Fake(inj)
    off = TrainConfig(module_dropout=0.0, seed=3)
    with fake._module_drop(off, _job(fake), 0) as d:
        assert d is None and set(_scales(inj)) == {1.0}
    assert not fake._md_logged
    cfg = TrainConfig(module_dropout=0.3, seed=3)
    caplog.set_level(logging.INFO, logger="rulztrainer")
    with fake._module_drop(cfg, _job(fake), 2) as drawn:
        pattern = _scales(inj)
        want = L.module_drop_draw(list(inj), 0.3, 3, 4, 0, 2, list(inj))
        assert {n for n, mod in inj.items() if mod.drop_scale == 0.0} == want == {
            n for n in inj if pattern[list(inj).index(n)] == 0.0}
        assert drawn == (len(want), 8)
    with fake._module_drop(cfg, _job(fake), 2):
        pass
    says = [r.getMessage() for r in caplog.records if "Module dropout on" in r.getMessage()]
    assert len(says) == 1 and "0.3" in says[0] and "1.429" in says[0] and "of 8" in says[0]
    assert set(_scales(inj)) == {1.0}
    # a fine-tune has no LoRA modules: it says why once and skips nothing
    ft = _Fake(inj)
    fcfg = TrainConfig(module_dropout=0.3, finetune=True)
    caplog.clear()
    with ft._module_drop(fcfg, _job(ft), 0) as d:
        assert d is None and set(_scales(inj)) == {1.0}
    assert any("does nothing here" in r.getMessage() for r in caplog.records)


def test_an_expert_pair_draws_over_the_training_expert_only():
    """Wan 2.2 A14B: the idle expert's modules are not in the step, so they neither take the draw's place nor stand in
    as the module that always stays on."""
    m, inj = _chain(8)
    inj = {(f"high.{n}" if i < 4 else f"low.{n}"): mod for i, (n, mod) in enumerate(inj.items())}
    fake = _Fake(inj)
    fake.pair = SimpleNamespace(active="low")
    fake._idle_names = lambda: [n for n in inj if n.startswith("high.")]
    cfg = TrainConfig(module_dropout=0.9, seed=1)
    for step in range(200):
        with fake._module_drop(cfg, _job(fake, step + 1), 0) as drawn:
            idle = [mod.drop_scale for n, mod in inj.items() if n.startswith("high.")]
            active = [mod.drop_scale for n, mod in inj.items() if n.startswith("low.")]
            assert set(idle) == {1.0} and drawn[1] == 4
            assert any(s > 0 for s in active)  # the expert that trains always has a module on
    assert set(_scales(inj)) == {1.0}


# ------------------------------------------------------------------------------------------------ data parallel


def test_data_parallel_sums_copies_that_skipped_different_modules():
    primary, reps = _chain(4)[1], None
    reps = [(None, _chain(4)[1], "cpu")]
    dp = DataParallelLoRA(primary, reps)
    names = list(primary)
    for _, inj, _ in reps:
        pass
    # copy 0 (primary) used layers 0, 1 and copy 1 used layers 1, 2; layer 3 nobody
    def put(inj, used, val):
        for n in names:
            for q in inj[n].adapter_params().values():
                q.grad = torch.full_like(q, val) if n in used else None

    put(primary, {"layers.0", "layers.1"}, 1.0)
    put(reps[0][1], {"layers.1", "layers.2"}, 10.0)
    dp.reduce_grads()
    for n, expect in (("layers.0", 1.0), ("layers.1", 11.0), ("layers.2", 10.0), ("layers.3", None)):
        for q in primary[n].adapter_params().values():
            if expect is None:
                assert q.grad is None  # nobody used it: still None, not a zero
            else:
                assert torch.all(q.grad == expect)
    assert all(q.grad is None for mod in reps[0][1].values() for q in mod.adapter_params().values())  # no stale grad


# ------------------------------------------------------------------------------------------------ optimizers


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a, self.b, self.c, self.d = (nn.Linear(16, 16) for _ in range(4))
        self.requires_grad_(False)

    def forward(self, x):
        for n in "abcd":
            x = torch.tanh(getattr(self, n)(x))
        return x


OPTIMIZERS = [("adamw", {}), ("adafactor", {}), ("came", {}), ("automagic3", {}), ("automagic5", {}),
              ("keel5", {}), ("keel5", dict(keel_consensus=True)), ("keel5", dict(keel_lookahead=True)),
              ("keel3", {}), ("keel3", dict(keel_consensus=True, keel_lookahead=True)), ("keel5_fb", {}),
              ("keel3_fb", {}), ("hull", dict(hull_rho=0.01)), ("muon", {}), ("normuon", {}), ("prodigyplus", {})]


@pytest.mark.parametrize("name,extra", OPTIMIZERS, ids=lambda v: v if isinstance(v, str) else "-".join(f"{k}" for k in v))
def test_every_optimizer_copes_with_none_grads_on_some_adapters_in_some_steps(name, extra):
    net = _Net()
    inj = L.inject_lora(net, 4, 4.0, [], names=list("abcd"))
    for q in L.lora_parameters(inj):
        nn.init.normal_(q, std=0.1)
    cfg = TrainConfig(optimizer=name, learning_rate=1.0 if name == "prodigyplus" else 1e-3, warmup_steps=0,
                      lr_scheduler="constant", **extra)
    groups = L.lora_param_groups(inj, cfg.learning_rate, cfg.lora_plus_ratio)
    hull = {}
    if name == "hull":
        layers = [(n, mod) for n, mod in inj.items() if mod.kind == "lora"]
        hull = {"ref_norms": [net.get_submodule(n + ".base").weight.norm().item() if False else
                              mod.weight_col_norm().norm().item() for n, mod in layers],
                "scales": [mod.alpha / mod.rank for _, mod in layers]}
    opt = T.build_optimizer(cfg, groups, pairs=L.lora_pairs(inj), **hull)
    params = [q for g in opt.param_groups for q in g["params"]]
    sched = T.build_scheduler(cfg, opt)
    g = torch.Generator().manual_seed(1)
    skipped_somewhere = False
    for step in range(10):
        opt.zero_grad(set_to_none=True)
        with L.module_dropped(inj, 0.5, 3, step + 1):
            if getattr(opt, "observe", None) is not None:
                opt.observe(torch.full((8,), 0.5), hook=True)
            net(torch.randn(8, 16, generator=g)).pow(2).mean().backward()
        if getattr(opt, "gather", None) is not None:
            opt.gather()
        none = {id(q) for q in params if q.grad is None}
        skipped_somewhere |= bool(none)
        before = {id(q): q.detach().clone() for q in params}
        norm = T.step_grad_norm(params, cfg.clip_norm)
        assert norm is not None and not T.bad_gradients(params, norm)
        opt.step()
        sched.step()
        for q in params:
            assert torch.isfinite(q).all()
            if id(q) in none:  # nothing moves a module that took no part (no momentum, no decay)
                assert torch.equal(before[id(q)], q.detach()), name
    assert skipped_somewhere


# ------------------------------------------------------------------------------------------------ the real loops


from test_run_safety import _job as _job_dir, _prepare, _status, rig  # noqa: E402,F401  (rig: the fixture)


def _go(cfg, prepare=False):
    """Trainer.run on the rig's tiny model. The caches are written once per test (a second _prepare would draw new
    latents): every run of one test shares them."""
    if prepare:
        _prepare(cfg)
    tr = T.Trainer(cfg)
    tr.run()
    return tr


def _final(cfg):
    from safetensors.torch import load_file

    return load_file(str(_job_dir(cfg) / f"{cfg.job_name}.safetensors"))


def test_a_real_run_at_zero_is_the_same_run_as_without_the_setting_and_a_rate_changes_it(rig, caplog):
    cfg, _, _ = rig
    cfg.steps, cfg.lora_targets, cfg.copy_check = 5, ["q", "k"], "off"
    caplog.set_level(logging.INFO, logger="rulztrainer")
    plain = dataclasses.replace(cfg, job_name="plain")
    zero = dataclasses.replace(cfg, job_name="zero", module_dropout=0.0)
    drop = dataclasses.replace(cfg, job_name="drop", module_dropout=0.5)
    _go(plain, prepare=True)
    tr_zero = _go(zero)
    a, b = _final(plain), _final(zero)  # (the same data, noise and weights: bit for bit)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert _status(plain)["losses"] == _status(zero)["losses"]
    assert not any("Module dropout" in r.getMessage() for r in caplog.records)
    seen = []
    real_save = L.save_lora

    def spy(injected, *a, **k):
        seen.append(set(m.drop_scale for m in injected.values()))
        return real_save(injected, *a, **k)

    L.save_lora, saved = spy, L.save_lora
    try:
        tr = _go(drop)
    finally:
        L.save_lora = saved
    c = _final(drop)
    assert any(not torch.equal(a[k], c[k]) for k in a)
    assert _status(drop)["stage"] == "finished" and all(v == v for v in _status(drop)["losses"])
    assert seen and all(s == {1.0} for s in seen)  # saves (and any probe or sample) never see the draw
    says = [r.getMessage() for r in caplog.records if "Module dropout on" in r.getMessage()]
    assert len(says) == 1 and "rate 0.5" in says[0]
    assert all(m.drop_scale == 1.0 for m in tr.replicas[0][1].values())
    assert tr.compiled is False and tr_zero is not None


def test_a_run_with_module_dropout_trains_uncompiled_with_one_clear_line(rig, monkeypatch, caplog):
    from rulztrainer import archs, compiling

    cfg, _, _ = rig
    cfg.steps, cfg.copy_check = 2, "off"
    caplog.set_level(logging.INFO, logger="rulztrainer")
    _prepare(cfg)
    compiled = []
    monkeypatch.setattr(compiling, "decide", lambda *a, **k: (True, "forced for the test"))
    monkeypatch.setattr(T.Trainer, "compile", lambda self, *a, **k: compiled.append(1) or False)
    monkeypatch.setattr(type(archs.arch_by_name("moss_image")), "supports_compile", True, raising=False)
    for job, rate in (("on", 0.3), ("off", 0.0)):
        compiled.clear()
        caplog.clear()
        c = dataclasses.replace(cfg, job_name=job, module_dropout=rate)
        _go(c)
        line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("torch.compile")]
        if rate:
            assert not compiled and line and "off" in line[0] and "module dropout" in line[0]
        else:
            assert compiled


def test_a_shared_race_with_rows_zero_and_a_rate_runs_each_row_on_its_own_setting(rig, caplog, monkeypatch):
    cfg, _, scores = rig
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)  # (no face libraries here)
    cfg.steps, cfg.probe_every, cfg.probe_face_prompt, cfg.probe_at_start = 4, 2, "a face", False
    cfg.face_refs, cfg.lora_targets, cfg.copy_check = ["x.png"], ["q", "k"], "off"
    scores.update({2: (50.0, None), 4: (60.0, None)})
    caplog.set_level(logging.INFO, logger="rulztrainer")
    with_rate = dataclasses.replace(cfg, job_name="race", race=True, race_configs=[
        {"name": "d0", "module_dropout": 0}, {"name": "d3", "module_dropout": 0.3}])
    without = dataclasses.replace(cfg, job_name="plain", race=True, race_configs=[{"name": "d0"}, {"name": "d3"}])
    tr = _go(with_rate, prepare=True)
    says = [r.getMessage() for r in caplog.records if "Module dropout on" in r.getMessage()]
    assert len(says) == 1 and "rate 0.3" in says[0]  # only the row that uses it speaks
    assert all(m.drop_scale == 1.0 for m in tr.replicas[0][1].values())
    _go(without)

    def row(c, name):
        from safetensors.torch import load_file

        return load_file(str(_job_dir(c) / f"{c.job_name}_{name}_best.safetensors"))

    d0a, d0b = row(with_rate, "d0"), row(without, "d0")
    assert d0a.keys() == d0b.keys() and all(torch.equal(d0a[k], d0b[k]) for k in d0a)  # row 0: as without the setting
    d3a, d3b = row(with_rate, "d3"), row(without, "d3")
    assert any(not torch.equal(d3a[k], d3b[k]) for k in d3a)  # row 0.3: another path


# ------------------------------------------------------------------------------------------------ the parallel race


class _RpChain(Chain):
    """The chain as race_parallel's step calls a model: x [B, 4, 1, 1] -> [B, 4, 1, 1]."""

    def forward(self, x, t, embeds, mask):
        return super().forward(x.float().flatten(1)).reshape(x.shape).to(x.dtype)


def _rp_fake(rate_a, rate_b, n_layers=6, seed=7):
    """Two lanes on two stand-in GPUs (race_parallel's lockstep step) over a chain of layers."""
    from test_race_parallel import RaceParallelMixin, DataParallelLoRA as DP, LoraEMA

    replicas = []
    for _ in range(2):
        m = _RpChain(n_layers, 4)
        inj = L.inject_lora(m, 4, 4.0, [], names=[f"layers.{i}" for i in range(n_layers)])
        replicas.append((m, inj, "cpu"))
    base = TrainConfig(gradient_accumulation=1, batch_size=1, lora_ema=0.0, max_grad_norm=0.0, steps=100, probe_every=3,
                       learning_rate=5e-2, optimizer="adamw", lr_scheduler="constant", warmup_steps=0, seed=seed)
    variants = []
    for i, (name, rate) in enumerate((("a", rate_a), ("b", rate_b))):
        v = R.Variant(i, name, dataclasses.replace(base, module_dropout=rate), {}, [f"layers.{k}" for k in range(n_layers)])
        v.init_lora(replicas[0][1], 7)
        v.build_master("cpu")
        variants.append(v)
    fake = SimpleNamespace(replicas=replicas, race=SimpleNamespace(variants=variants, wrappers=replicas[0][1],
                                                                    estimate={"total": 100}, active=variants[0]),
                           race_base=base, arch=None, status=SimpleNamespace(update=lambda **k: None),
                           _race_status=lambda: {}, _shrink_kept_blocks=lambda: False, ft=None, _md_logged=set())
    fake.dp = DP(replicas[0][1], replicas[1:])
    for name in ("_rp_init", "_rp_place", "_rp_split_reps", "_rp_plan", "_rp_counts", "_rp_step", "_rp_log"):
        setattr(fake, name, getattr(RaceParallelMixin, name).__get__(fake))
    fake._module_drop = T.Trainer._module_drop.__get__(fake)
    fake._rp_init()
    for v in variants:
        params = [p for parts in v.weights.values() for p in parts.values()]
        opt = torch.optim.SGD(params, lr=0.05)
        v.state.update(optimizer=opt, scheduler=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), ema=None, step=0,
                       losses=[], grad_norms=[], params=params, rng=None, gen=torch.Generator().manual_seed(1),
                       ts_logit_shift=0.0, loss_watch=None)
        v.state["batch_iter"] = iter(lambda: [SimpleNamespace(key="k")], None)
        v.started = True
    return fake, variants


@pytest.fixture
def stubbed_batches(monkeypatch):
    from rulztrainer import dataset as D

    counter = {"n": 0}

    def load_batch(batch, cfg, rng):
        g = torch.Generator().manual_seed(100 + counter["n"])
        counter["n"] += 1
        return torch.randn(1, 4, 1, 1, generator=g), torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool), None

    monkeypatch.setattr(D, "load_batch", load_batch)
    monkeypatch.setattr(T, "sample_sigmas", lambda cfg, n, gen, shift, tokens, arch, strata=None: torch.full((n,), 0.5))
    return counter


def _run_lanes(fake, variants, steps=3):
    lanes = fake._rp_plan(variants)
    fake._rp_place(lanes)
    for _ in range(steps):
        fake._rp_step(lanes)
    return [[p.detach().clone() for parts in v.weights.values() for p in parts.values()] for v in variants]


def test_a_parallel_race_row_at_zero_is_the_run_without_it_and_a_rate_differs(stubbed_batches, caplog):
    caplog.set_level(logging.INFO, logger="rulztrainer")
    stubbed_batches["n"] = 0
    f1, v1 = _rp_fake(0.0, 0.5)
    w1 = _run_lanes(f1, v1)
    stubbed_batches["n"] = 0
    f2, v2 = _rp_fake(0.0, 0.0)
    w2 = _run_lanes(f2, v2)
    assert all(torch.equal(x, y) for x, y in zip(w1[0], w2[0]))  # row 0: as without the setting
    assert any(not torch.equal(x, y) for x, y in zip(w1[1], w2[1]))  # row 0.5: another path
    for fk in (f1, f2):
        assert all(m.drop_scale == 1.0 for _, inj, _ in fk.replicas for m in inj.values())
    assert len([r for r in caplog.records if "Module dropout on" in r.getMessage()]) == 1
    # a skipped module's gradient never reached the master (None, then the optimizer skipped it): every step finished
    assert all(v.state["step"] == 3 for v in v1)


def test_a_silent_batch_of_a_parallel_race_always_keeps_a_module_it_runs(monkeypatch):
    """A parallel race has no _still_mask: the audio layers still say they take a gradient, but a batch without sound
    never runs them, so one of them as the only module left on would leave the loss without a graph."""
    from rulztrainer import race_parallel as RP

    _, inj = _chain(8)
    audio = list(inj)[1:]  # one module runs on a silent batch
    fake = _Fake(inj)
    fake.audio_gradless_names = audio
    cfg = TrainConfig(module_dropout=0.9, seed=1)
    ctx = SimpleNamespace(cfg=cfg, module_drop=fake._module_drop)
    seen = []
    monkeypatch.setattr(RP, "_forward_backward", lambda job: seen.append([m.drop_scale for m in inj.values()]))
    for step in range(60):
        job = (fake.replicas[0], [], None, None, None, None, None, None, step, 60, ctx)
        RP.forward_backward(job)
        assert seen[-1][0] > 0
        RP.forward_backward(job + (("latents", "noise"),))  # with sound any module may be the one kept
    assert any(s[0] == 0.0 for s in seen[1::2])
    assert set(_scales(inj)) == {1.0}
