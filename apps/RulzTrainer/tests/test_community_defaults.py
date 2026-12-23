"""3.24.0 defaults from the community training logs: the self-tuning optimizers' lr floor, its collapse warning,
the automagic4 warning, and MiniMax H3 still-only runs training blocks 20-49."""
import logging
from types import SimpleNamespace

import pytest
import torch

from rulztrainer.config import TrainConfig
from rulztrainer.trainer import LR_FLOOR_WARN_STEPS, Trainer, automagic_floor, build_optimizer, lr_at_floor


def test_floor_default_is_2e5():
    assert TrainConfig().automagic_min_lr == 2e-5


def test_floor_kept_below_start_lr():
    assert automagic_floor(TrainConfig(learning_rate=1e-4)) == 2e-5
    assert automagic_floor(TrainConfig(learning_rate=1e-4, automagic_min_lr=3e-5)) == 3e-5


def test_floor_at_or_above_start_lr_drops_to_a_fifth():
    assert abs(automagic_floor(TrainConfig(learning_rate=1e-5)) - 2e-6) < 1e-12
    assert abs(automagic_floor(TrainConfig(learning_rate=2e-5)) - 4e-6) < 1e-12


def _params():
    return [torch.nn.Parameter(torch.randn(8, 8))]


def test_a_floor_you_set_holds_at_or_above_the_start_lr():
    """4.164.0: only the default floor gives way to a start lr at or under it. A Min lr set to 1e-4 with a start of
    1e-4 (or under it) stays 1e-4: a keel5 run reported its rate at 7e-5 under that setting."""
    assert automagic_floor(TrainConfig(learning_rate=1e-4, automagic_min_lr=1e-4)) == 1e-4
    assert automagic_floor(TrainConfig(learning_rate=5e-5, automagic_min_lr=1e-4)) == 1e-4
    assert automagic_floor(TrainConfig(learning_rate=1e-5, automagic_min_lr=2e-5)) == pytest.approx(2e-6)  # default


@pytest.mark.parametrize("name", ["automagic3", "automagic5", "keel3", "keel5"])
def test_the_adapted_lr_never_goes_under_a_floor_you_set(name):
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(16, 16) * 0.05) for _ in range(4)]
    cfg = TrainConfig(optimizer=name, learning_rate=1e-4, automagic_min_lr=1e-4, automagic_polarity_history=2,
                      steps=100)
    opt = build_optimizer(cfg, params)
    assert opt.param_groups[0]["min_lr"] == 1e-4
    lrs = []
    for i in range(30):  # gradients that flip sign every step: the vote pushes the rate down
        for p in params:
            p.grad = torch.full_like(p, 1e-2 if i % 2 else -1e-2) + torch.randn_like(p) * 1e-4
        if hasattr(opt, "gather"):
            opt.gather()
        opt.step()
        lrs.append(opt.get_avg_learning_rate())
    assert min(lrs) >= 1e-4 * (1 - 1e-6), min(lrs)
    assert all(float(st["lr"]) >= 1e-4 * (1 - 1e-6) for st in opt.state.values() if "lr" in st)


def test_floor_reaches_every_self_tuning_optimizer():
    for name in ("automagic3", "automagic5", "keel5"):
        cfg = TrainConfig(optimizer=name, learning_rate=1e-4)
        opt = build_optimizer(cfg, _params())
        assert opt.param_groups[0]["min_lr"] == 2e-5, name


def test_automagic5_says_it_is_experimental(caplog):
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        build_optimizer(TrainConfig(optimizer="automagic5"), _params())
    assert any("automagic5 is experimental upstream" in r.getMessage() for r in caplog.records)


def test_lr_at_floor():
    opt = SimpleNamespace(param_groups=[{"min_lr": 2e-5}])
    assert lr_at_floor(opt, 2e-5) and lr_at_floor(opt, 2.09e-5)
    assert not lr_at_floor(opt, 3e-5)
    assert not lr_at_floor(SimpleNamespace(param_groups=[{}]), 1e-9)  # no floor: AdamW and co.
    assert LR_FLOOR_WARN_STEPS == 100


def _shell(arch="minimax_h3"):
    tr = Trainer.__new__(Trainer)
    tr.arch, tr.race_rows = SimpleNamespace(name=arch), None
    return tr


def test_h3_stills_only_train_blocks_20_49():
    cfg = TrainConfig()
    _shell()._h3_still_blocks(cfg, [])
    assert cfg.lora_blocks == "20-49"


def test_h3_blocks_left_alone():
    for kw, clips, arch in ((dict(), [object()], "minimax_h3"),  # clips: the video run trains every block
                            (dict(lora_blocks="all"), [], "minimax_h3"),  # an explicit choice
                            (dict(lora_blocks="10-30"), [], "minimax_h3"),
                            (dict(resume_from="x.safetensors"), [], "minimax_h3"),  # the LoRA's layout is set
                            (dict(resume_state="state_000100"), [], "minimax_h3"),
                            (dict(), [], "minimax_h3_image"),  # the image model has no motion to keep
                            (dict(), [], "krea2")):
        cfg = TrainConfig(**kw)
        before = cfg.lora_blocks
        _shell(arch)._h3_still_blocks(cfg, clips)
        assert cfg.lora_blocks == before, (kw, arch)
