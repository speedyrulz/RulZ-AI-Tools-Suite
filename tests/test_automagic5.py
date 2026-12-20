"""Automagic 5 (rulztrainer.optimizers.automagic5, ported from ai-toolkit) and Keel 5 on it: the vote pools, the lr
controller's direction on agreeing and alternating gradients, the gain hooks Keel 5 uses, the state round trip, the
per-pool lr reset, and the removal of Automagic 4 / Keel / keel_fb (a saved config or training state naming one loads
as its replacement). CPU only: the fused Triton kernels need CUDA, so these run the unfused PyTorch path."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import (AUTOMAGIC, KEEL, KEEL_FB, ON_A5, OPTIMIZERS, REMOVED_KEYS,  # noqa: E402
                                REMOVED_OPTIMIZERS, TrainConfig)
from rulztrainer.optimizers.automagic5 import Automagic5  # noqa: E402
from rulztrainer.optimizers.keel import Keel5  # noqa: E402
from rulztrainer.trainer import build_optimizer, reset_lr_at_ceiling  # noqa: E402


def _params(shapes, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).to(dtype)) for s in shapes]


def _step(opt, params, grads, seed):
    for p, g in zip(params, grads):
        p.grad = g.to(p.dtype).clone()
    torch.manual_seed(seed)  # the recent moves are rounded stochastically: the same draws for a comparison
    opt.step()


def test_pools_split_vectors_and_depth_chunks_of_the_matrices():
    few = _params([(4, 4), (4, 4), (3,)])
    opt = Automagic5(few, lr=1e-3, fused=False)
    assert [r for _, _, r, _ in opt._pools] == ["1d", "heads", "heads"]  # up to 6 matrices: a pool each
    many = _params([(4, 4)] * 20 + [(5,)])
    opt = Automagic5(many, lr=1e-3, fused=False)
    roles = [r for _, _, r, _ in opt._pools]
    assert roles[0] == "1d" and roles[-1] == "late" and set(roles[1:-1]) == {"mid"}
    assert sum(len(ps) for _, ps, _, _ in opt._pools) == len(many)  # every tensor in exactly one pool
    flat = Automagic5(many, lr=1e-3, fused=False, auto_pools=False)
    assert len(flat._pools) == 1


def test_the_lr_rises_on_agreeing_gradients_and_falls_on_alternating_ones():
    up_p, down_p = _params([(8, 8), (8,)], seed=1), _params([(8, 8), (8,)], seed=1)
    up = Automagic5(up_p, lr=1e-4, min_lr=1e-8, max_lr=1.0, fused=False)
    down = Automagic5(down_p, lr=1e-4, min_lr=1e-8, max_lr=1.0, fused=False)
    base = [torch.rand(8, 8) + 0.5, torch.rand(8) + 0.5]
    for s in range(20):
        _step(up, up_p, base, s)  # the same direction every step: the gradient agrees with the recent moves
        _step(down, down_p, [g * (1 if s % 2 else -1) for g in base], s)  # flips every step: it disagrees
    assert all(float(up.state[p]["lr"]) > 1e-4 for p in up_p)
    assert all(float(down.state[p]["lr"]) < 1e-4 for p in down_p)


def test_a_bf16_weight_keeps_its_small_steps_through_the_rounding_remainder():
    p = _params([(16, 16)], dtype=torch.bfloat16)[0]
    start = p.detach().float().clone()
    opt = Automagic5([p], lr=1e-6, min_lr=1e-8, max_lr=1e-6, fused=False)  # far below bf16's resolution near 1
    g = torch.ones(16, 16)
    for s in range(40):
        _step(opt, [p], [g], s)
    assert not torch.equal(p.detach().float(), start)  # the remainder carried the sub-ulp steps into the weight
    assert "kahan_rem" in opt.state[p] and "kahan_rem" not in opt.state_dict()["state"][0]  # transient, never saved


def test_update_gain_scales_the_step_and_element_gain_gates_it():
    shapes = [(6, 6), (6,)]
    grads = [torch.randn(6, 6, generator=torch.Generator().manual_seed(3)), torch.ones(6)]
    moved = {}
    for name, gain in (("plain", None), ("half", 0.5)):
        ps = _params(shapes, seed=2)
        before = [p.detach().clone() for p in ps]
        opt = Automagic5(ps, lr=1e-3, fused=False, weight_decay=0.0)
        opt.update_gain = gain
        _step(opt, ps, grads, 0)
        moved[name] = [(b - p.detach()) for p, b in zip(ps, before)]
    for a, b in zip(moved["plain"], moved["half"]):
        assert torch.allclose(b, 0.5 * a, rtol=1e-3, atol=1e-7)  # (a weight near 1 rounds the difference)
    ps = _params(shapes, seed=2)
    before = [p.detach().clone() for p in ps]
    gated = Automagic5(ps, lr=1e-3, fused=False, weight_decay=0.0)
    gated._element_gain = lambda p: torch.zeros(()) if p.dim() == 2 else None  # gate the matrix shut
    _step(gated, ps, grads, 0)
    assert torch.equal(ps[0].detach(), before[0]) and not torch.equal(ps[1].detach(), before[1])
    assert int(gated.state[ps[0]]["recent_move"].abs().sum()) == 0  # the controller saw the gated (zero) move


def test_state_round_trip_keeps_each_pools_lr_and_the_moves():
    ps = _params([(4, 4)] * 10 + [(4,)], seed=4)
    opt = Automagic5(ps, lr=1e-3, fused=False)
    gen = torch.Generator().manual_seed(9)
    for s in range(6):
        _step(opt, ps, [torch.randn(p.shape, generator=gen) + (0.5 if i < 5 else -0.2) for i, p in enumerate(ps)], s)
    lrs = {pi: float(opt.state[pool[0]]["lr"]) for pi, (_, pool, _, _) in enumerate(opt._pools)}
    assert len(set(lrs.values())) > 1  # the pools moved apart
    ps2 = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    opt2 = Automagic5(ps2, lr=1e-3, fused=False)
    opt2.load_state_dict(opt.state_dict())
    for pi, (_, pool, _, _) in enumerate(opt2._pools):
        assert all(float(opt2.state[p]["lr"]) == pytest.approx(lrs[pi], rel=1e-6) for p in pool)
    for a, b in zip(ps, ps2):
        assert torch.equal(opt.state[a]["recent_move"], opt2.state[b]["recent_move"])
        assert opt2.state[b]["recent_move"].dtype == torch.int8 and opt2.state[b]["move_scale"].dtype == torch.float32


def test_the_lr_reset_acts_on_each_pool():
    ps = _params([(4, 4)] * 10 + [(4,)], seed=5)
    opt = Automagic5(ps, lr=1e-3, min_lr=1e-5, max_lr=2e-3, fused=False)
    _step(opt, ps, [torch.ones(p.shape) for p in ps], 0)
    hot = opt._pools[-1][1]
    for p in hot:
        opt.state[p]["lr"].fill_(2e-3)  # only the last pool at the ceiling
    counter = reset_lr_at_ceiling(opt, 5e-4)
    assert int(counter) == 1
    assert all(float(opt.state[p]["lr"]) == pytest.approx(5e-4) for p in hot)
    assert all(float(opt.state[p]["lr"]) == pytest.approx(1e-3) for _, pool, _, _ in opt._pools[:-1] for p in pool)


def test_keel5_a_late_parameter_starts_at_its_pools_lr_and_a_new_group_gets_pools():
    a, b = _params([(4,), (4,)], seed=6)  # two vectors: one "1d" pool
    opt = Keel5([a, b], lr=1e-3, min_lr=1e-6, fused=False, bands=1, consensus=0.0, gauge=False)
    for s in range(4):
        _step(opt, [a], [torch.ones(4)], s)  # b has no gradient yet: no state
    adapted = float(opt.state[a]["lr"])
    assert adapted > 1e-3 and len(opt.state[b]) == 0
    _step(opt, [a, b], [torch.ones(4), torch.ones(4)], 9)
    assert float(opt.state[b]["lr"]) == pytest.approx(float(opt.state[a]["lr"]), rel=1e-6)  # one pool, one lr
    c = torch.nn.Parameter(torch.randn(4, 4))
    opt.add_param_group({"params": [c]})
    assert len(opt._pools) == 2 and opt._param_pool_index[c] == 1 and len(opt._group_lr) == 2


def test_build_optimizer_names_and_settings():
    assert set(ON_A5) <= set(AUTOMAGIC) and {"keel5", "keel5_fb"} <= set(KEEL) and "keel5_fb" in KEEL_FB
    for gone in REMOVED_OPTIMIZERS:
        assert gone not in OPTIMIZERS and gone not in AUTOMAGIC
    ps = _params([(4, 4), (4,)])
    a5 = build_optimizer(TrainConfig(optimizer="automagic5", automagic_polarity_history=16), ps)
    assert type(a5) is Automagic5 and not a5.fused
    k5 = build_optimizer(TrainConfig(optimizer="keel5_fb"), ps)
    assert isinstance(k5, Keel5) and k5.consensus_mode == "magnitude" and k5.body_weight == 1.0


def test_a_config_naming_a_removed_optimizer_loads_as_its_replacement(tmp_path):
    for old, new in REMOVED_OPTIMIZERS.items():
        cfg = TrainConfig.from_dict({"optimizer": old, "automagic_vote": "graded", "automagic_max_lr_change": 0.05,
                                     "automagic_sensitivity_quantile": 0.9, "automagic_compile_slabs": False})
        assert cfg.optimizer == new
        cfg.validate()
    path = tmp_path / "old.yaml"
    path.write_text("optimizer: keel_fb\nautomagic_vote: graded\nlearning_rate: 0.0002\n", encoding="utf-8")
    cfg, _, unknown = TrainConfig.load_report(path)
    assert cfg.optimizer == "keel5_fb" and cfg.learning_rate == 2e-4 and unknown == []
    assert not set(REMOVED_KEYS) & set(TrainConfig().to_dict())
    same = {"optimizer": "adamw"}
    assert TrainConfig.upgrade(same) is same  # nothing to change: the mapping itself


def test_a_training_state_saved_with_automagic4_resumes_under_automagic5(tmp_path, monkeypatch, caplog):
    from rulztrainer import trainer as T

    ps = _params([(4, 4), (4,)], seed=7)
    a3 = build_optimizer(TrainConfig(optimizer="automagic3"), ps)  # a sign-history state, as Automagic 4's was
    for s in range(3):
        _step(a3, ps, [torch.ones(p.shape) for p in ps], s)
    sd = a3.state_dict()
    for st in sd["state"].values():
        st["sens_ref"] = torch.tensor(1.0)  # Automagic 4's sensitivity reference
    opt = build_optimizer(TrainConfig(optimizer="automagic5"), ps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    torch.save({"optimizer": sd, "scheduler": sched.state_dict(), "config": {"optimizer": "automagic4"}, "step": 3,
                "torch_gen": torch.Generator().get_state()}, tmp_path / "train_state.pt")
    monkeypatch.setattr(T.lora_mod, "load_lora_weights", lambda inj, path: len(inj))
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(optimizer="automagic5")
    with caplog.at_level("INFO", logger="rulztrainer"):
        try:
            tr.load_state(tmp_path, [], opt, sched, torch.Generator(), None)
        except (AttributeError, KeyError, TypeError):
            pass  # the parts of a resume after the optimizer need a whole trainer; the optimizer has loaded by then
    assert any("automagic4, which RulZ AI Trainer no longer has" in r.message for r in caplog.records)
    assert not any("sens_ref" in st or "sign_history" in st for st in opt.state.values())
    assert all(st["recent_move"].dtype == torch.int8 for st in opt.state.values())
