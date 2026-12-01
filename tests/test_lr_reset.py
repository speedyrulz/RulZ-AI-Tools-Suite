"""Tests for opt-in Automagic / Keel ceiling LR reset (automagic_lr_reset, automagic_lr_reset_to). CPU only."""
import logging
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import AUTOMAGIC, TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer, build_optimizer, current_lr, reset_lr_at_ceiling  # noqa: E402


def _tiny_model(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False))


def _const_sign_step(model: nn.Module, opt, x: torch.Tensor, target: torch.Tensor) -> None:
    """Fixed input & far target give consistent-sign gradients that drive Automagic/Keel's lr up."""
    opt.zero_grad(set_to_none=True)
    loss = (model(x) - target).pow(2).mean()
    loss.backward()
    if hasattr(opt, "gather"):
        opt.gather()
    opt.step()


def _all_mirrors(opt, group_idx: int = 0) -> list[torch.Tensor]:
    g = opt.param_groups[group_idx]
    return [opt.state[p]["lr"] for p in g["params"] if p in opt.state and "lr" in opt.state[p]]


@pytest.mark.parametrize("opt_name", ["automagic3", "automagic4", "keel", "keel3"])
def test_sawtooth_reset_and_climb_again(opt_name):
    model = _tiny_model(0)
    params = list(model.parameters())
    cfg = TrainConfig(
        optimizer=opt_name,
        learning_rate=1e-4,
        automagic_min_lr=2e-5,
        automagic_max_lr=3e-4,
        automagic_lr_reset=True,
        automagic_lr_reset_to=6e-5,
        automagic_polarity_history=4,
        automagic_max_lr_change=0.15,
        keel_gauge=False,
        keel_consensus=0.0,
    )
    opt = build_optimizer(cfg, params)
    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)

    counter = None
    mirror_ids = None
    climbed_after_reset = False
    saw_first_reset = False

    for _ in range(80):
        _const_sign_step(model, opt, x, target)
        prev = int(counter.item()) if counter is not None else 0
        counter = reset_lr_at_ceiling(opt, cfg.automagic_lr_reset_to, counter)
        mirrors = _all_mirrors(opt, 0)
        if mirrors:
            if mirror_ids is None:
                mirror_ids = [id(t) for t in mirrors]
            else:
                # Never replace mirror tensor objects (Automagic4 caches self._group_lr[gi])
                assert [id(t) for t in mirrors] == mirror_ids
        cur = int(counter.item()) if counter is not None else 0
        if cur > prev:
            assert all(abs(float(t) - 6e-5) < 1e-9 for t in mirrors)
            assert abs(current_lr(opt, None) - 6e-5) < 1e-9
            saw_first_reset = True
        elif saw_first_reset and mirrors and float(mirrors[0]) > 6e-5 * 1.05:
            climbed_after_reset = True
        if cur >= 2 and climbed_after_reset:
            break

    assert counter is not None and int(counter.item()) >= 2, f"{opt_name} did not hit ceiling twice"
    assert climbed_after_reset, f"{opt_name} did not climb again after reset"


def test_by_type_groups_reset_independently():
    """With two param groups, only the group that hits max_lr resets; the other is untouched."""
    torch.manual_seed(1)
    l0 = nn.Linear(8, 8, bias=False)
    l1 = nn.Linear(8, 8, bias=False)
    groups = [{"name": "fast", "params": list(l0.parameters())},
              {"name": "slow", "params": list(l1.parameters())}]
    cfg = TrainConfig(
        optimizer="automagic4",
        learning_rate=1e-4,
        automagic_min_lr=2e-5,
        automagic_max_lr=1.3e-4,
        automagic_lr_reset=True,
        automagic_lr_reset_to=5e-5,
        automagic_polarity_history=4,
        automagic_max_lr_change=0.15,
    )
    opt = build_optimizer(cfg, groups)
    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)

    counter = None
    hit = False
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        # Group 0 gets constant-sign gradients (climbs to max_lr);
        # Group 1 gets alternating-sign gradients (stays well below max_lr).
        sign = 1.0 if step % 2 == 0 else -1.0
        loss = (l0(x) - target).pow(2).mean() + (l1(x) - sign * 50.0).pow(2).mean()
        loss.backward()
        opt.step()
        lr1_before = [float(t) for t in _all_mirrors(opt, 1)]
        prev = int(counter.item()) if counter is not None else 0
        counter = reset_lr_at_ceiling(opt, cfg.automagic_lr_reset_to, counter)
        cur = int(counter.item()) if counter is not None else 0
        if cur > prev:
            assert cur == prev + 1  # only group 0 hit
            assert all(abs(float(t) - 5e-5) < 1e-9 for t in _all_mirrors(opt, 0))
            lr1_after = [float(t) for t in _all_mirrors(opt, 1)]
            assert lr1_after == lr1_before
            assert lr1_after[0] < cfg.automagic_max_lr * 0.99
            hit = True
            break
    assert hit


def test_reset_to_zero_uses_start_lr():
    model = _tiny_model(2)
    params = list(model.parameters())
    cfg = TrainConfig(
        optimizer="automagic3",
        learning_rate=1e-4,
        automagic_min_lr=2e-5,
        automagic_max_lr=1.3e-4,
        automagic_lr_reset=True,
        automagic_lr_reset_to=0.0,
        automagic_polarity_history=4,
    )
    opt = build_optimizer(cfg, params)
    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)
    counter = None
    hit = False
    for _ in range(50):
        _const_sign_step(model, opt, x, target)
        prev = int(counter.item()) if counter is not None else 0
        counter = reset_lr_at_ceiling(opt, 0.0, counter)
        if counter is not None and int(counter.item()) > prev:
            assert all(abs(float(t) - 1e-4) < 1e-9 for t in _all_mirrors(opt, 0))
            hit = True
            break
    assert hit


def test_reset_below_floor_warns_and_lands_on_floor(caplog):
    model = _tiny_model(3)
    params = list(model.parameters())
    cfg = TrainConfig(
        optimizer="automagic3",
        learning_rate=1e-4,
        automagic_min_lr=4e-5,
        automagic_max_lr=1.3e-4,
        automagic_lr_reset=True,
        automagic_lr_reset_to=1e-5,  # below floor (4e-5)
        automagic_polarity_history=4,
    )
    cfg.validate()  # must not refuse
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        opt = build_optimizer(cfg, params)
    assert any("below the floor" in rec.message for rec in caplog.records)

    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)
    counter = None
    hit = False
    for _ in range(50):
        _const_sign_step(model, opt, x, target)
        prev = int(counter.item()) if counter is not None else 0
        counter = reset_lr_at_ceiling(opt, cfg.automagic_lr_reset_to, counter)
        if counter is not None and int(counter.item()) > prev:
            assert all(abs(float(t) - 4e-5) < 1e-9 for t in _all_mirrors(opt, 0))
            hit = True
            break
    assert hit


def test_switch_off_leaves_lr_at_ceiling():
    model = _tiny_model(4)
    params = list(model.parameters())
    cfg = TrainConfig(
        optimizer="automagic3",
        learning_rate=1e-4,
        automagic_min_lr=2e-5,
        automagic_max_lr=1.3e-4,
        automagic_lr_reset=False,
        automagic_polarity_history=4,
    )
    opt = build_optimizer(cfg, params)
    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)
    for _ in range(40):
        _const_sign_step(model, opt, x, target)
    assert abs(current_lr(opt, None) - cfg.automagic_max_lr) < 1e-8


def test_trainer_counter_tracks_optimizer_swaps_outside_state():
    """Counters live on Trainer keyed by optimizer (never in optimizer.state) and accumulate across swaps."""
    tr = object.__new__(Trainer)
    tr._lr_reset_state = {}
    tr._lr_resets_total = 0

    cfg = TrainConfig(
        optimizer="automagic3",
        learning_rate=1e-4,
        automagic_min_lr=2e-5,
        automagic_max_lr=1.3e-4,
        automagic_lr_reset=True,
        automagic_lr_reset_to=5e-5,
        automagic_polarity_history=4,
    )
    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)

    for seed in (10, 11):
        m = _tiny_model(seed)
        opt = build_optimizer(cfg, list(m.parameters()))
        for _ in range(40):
            _const_sign_step(m, opt, x, target)
            tr._maybe_reset_lr(cfg, opt)
            if tr._poll_lr_resets(cfg, opt) > 0:
                break
        # Counter must not be stored in optimizer.state
        for st in opt.state.values():
            assert all("reset" not in str(k) for k in st)

    tr._flush_lr_resets()
    assert tr._lr_resets_total >= 2


def test_config_validation_for_lr_reset():
    base = dict(datasets=[{"path": "a"}], automagic_min_lr=2e-5, automagic_max_lr=1e-3, automagic_lr_reset=True)
    # Valid: reset_to = 0 (uses learning_rate < max_lr) and explicit reset_to < max_lr
    for name in AUTOMAGIC:
        TrainConfig(optimizer=name, learning_rate=1e-4, automagic_lr_reset_to=0.0, **base).validate()
        TrainConfig(optimizer=name, learning_rate=1e-4, automagic_lr_reset_to=5e-5, **base).validate()

    # Refused: reset_to >= max_lr, learning_rate >= max_lr, negative reset_to
    for name in ("automagic3", "automagic4", "keel", "keel3"):
        with pytest.raises(ValueError, match="automagic_lr_reset_to"):
            TrainConfig(optimizer=name, learning_rate=1e-4, automagic_lr_reset_to=1e-3, **base).validate()
        with pytest.raises(ValueError, match="automagic_lr_reset_to"):
            TrainConfig(optimizer=name, learning_rate=1e-4, automagic_lr_reset_to=2e-3, **base).validate()
        with pytest.raises(ValueError, match="learning_rate"):
            TrainConfig(optimizer=name, learning_rate=1e-3, automagic_lr_reset_to=1e-4, **base).validate()
        with pytest.raises(ValueError, match="automagic_lr_reset_to"):
            TrainConfig(optimizer=name, learning_rate=1e-4, automagic_lr_reset_to=-1e-5, **base).validate()

    # Ignored (never refused) with adamw or when isolation switches effective optimizer to adamw
    TrainConfig(optimizer="adamw", learning_rate=2e-3, automagic_lr_reset_to=5e-3, **base).validate()
    TrainConfig(optimizer="adamw8bit", learning_rate=2e-3, automagic_lr_reset_to=-1.0, **base).validate()
    TrainConfig(optimizer="automagic3", isolation=True, dop_weight=1.0,
                learning_rate=2e-3, automagic_lr_reset_to=5e-3, **base).validate()


def test_reset_skips_group_when_max_lr_at_or_below_reset_target():
    """After a lookahead lock lowers max_lr to <= reset target, reset_lr_at_ceiling skips the group."""
    model = _tiny_model(7)
    params = list(model.parameters())
    cfg = TrainConfig(
        optimizer="keel",
        learning_rate=5e-4,
        automagic_min_lr=1e-5,
        automagic_max_lr=1e-3,
        automagic_lr_reset=True,
        automagic_lr_reset_to=1e-4,
        keel_gauge=False,
        keel_consensus=0.0,
        keel_lookahead=True,
        keel_lookahead_lr_to=5e-5,
        keel_lookahead_lock=True,
        keel_lookahead_grace=0,
    )
    opt = build_optimizer(cfg, params)
    x = torch.ones(2, 8)
    target = torch.full((2, 8), 100.0)
    _const_sign_step(model, opt, x, target)
    assert opt.on_probe(50.0, 1.0) == "anchor"
    assert opt.on_probe(49.0, 1.0) == "pull"
    assert opt.param_groups[0]["max_lr"] == pytest.approx(5e-5)

    mirrors_before = _all_mirrors(opt, 0)
    vals_before = [float(t) for t in mirrors_before]
    counter = torch.zeros((), dtype=torch.int64)
    # Reset target 1e-4 > locked max_lr 5e-5, and also == locked max_lr 5e-5: both must skip
    for reset_to in (1e-4, 5e-5, 0.0):
        counter = reset_lr_at_ceiling(opt, reset_to, counter)
        assert int(counter.item()) == 0
        assert [float(t) for t in _all_mirrors(opt, 0)] == vals_before
        assert [id(t) for t in _all_mirrors(opt, 0)] == [id(t) for t in mirrors_before]
