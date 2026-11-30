"""0.7.0: the loop uses a stage's own flow loss and optimizer when it has them (Stable Audio 3's official objective)."""
from __future__ import annotations

import torch

from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import train
from rulzmusic.families.stableaudio3.stage import StableAudio3Stage
from fakes import FakeFlowStage


class _HookStage(FakeFlowStage):
    def __init__(self) -> None:
        super().__init__()
        self.loss_calls = 0
        self.optimizers: list[torch.optim.Optimizer] = []

    def flow_loss(self, pred, target, batch):
        self.loss_calls += 1
        return ((pred - target) ** 2).mean()

    def make_optimizer(self, params, lr):
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        self.optimizers.append(opt)
        return opt


def test_loop_uses_stage_flow_loss_and_optimizer():
    stage = _HookStage()
    train(stage, stage.make_items(), LoopConfig(steps=2, grad_accum=2, seed=0))
    assert stage.loss_calls == 4
    assert len(stage.optimizers) == 1
    assert stage.optimizers[0].param_groups[0]["betas"] == (0.9, 0.95)


def test_explicit_optimizer_factory_still_wins():
    stage = _HookStage()
    made = []

    def factory(params, lr):
        made.append(1)
        return torch.optim.SGD(params, lr=lr)

    train(stage, stage.make_items(), LoopConfig(steps=1, seed=0), optimizer_factory=factory)
    assert made == [1] and stage.optimizers == []


def test_sa3_optimizer_is_the_official_one():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = StableAudio3Stage.make_optimizer([p], 1e-4)
    group = opt.param_groups[0]
    assert isinstance(opt, torch.optim.AdamW)
    assert group["betas"] == (0.9, 0.95) and group["weight_decay"] == 0.01 and group["lr"] == 1e-4
