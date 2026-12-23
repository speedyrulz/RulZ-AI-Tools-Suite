"""CAME (optimizers/came.py, the official implementation): trains a LoRA-shaped toy, resumes from its state_dict, keeps
LoRA+ groups' own rates, is built by build_optimizer, and a full fine-tune refuses it."""
import copy
import logging
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import OPTIMIZERS, SELF_SETTING_RATE, AUTOMAGIC, TrainConfig  # noqa: E402
from rulztrainer.optimizers.came import CAME  # noqa: E402
from rulztrainer.runplan import optimizer_state_bytes  # noqa: E402


def toy(seed=0):
    g = torch.Generator().manual_seed(seed)
    down = torch.nn.Parameter(torch.randn(4, 16, generator=g) * 0.1)
    up = torch.nn.Parameter(torch.randn(16, 4, generator=g) * 0.1)
    bias = torch.nn.Parameter(torch.zeros(16))
    x = torch.randn(32, 16, generator=g)
    y = torch.randn(32, 16, generator=g)
    return down, up, bias, x, y


def loss_of(down, up, bias, x, y):
    return (((x @ down.T) @ up.T + bias - y) ** 2).mean()


def run(opt, tensors, steps):
    down, up, bias, x, y = tensors
    for _ in range(steps):
        opt.zero_grad()
        loss_of(down, up, bias, x, y).backward()
        opt.step()


def test_came_is_selectable_and_takes_the_rate_as_set():
    assert "came" in OPTIMIZERS
    assert "came" not in SELF_SETTING_RATE and "came" not in AUTOMAGIC
    assert optimizer_state_bytes("came") == 4.0
    TrainConfig(optimizer="came", learning_rate=5e-5).validate()


def test_steps_reduce_a_lora_shaped_loss():
    down, up, bias, x, y = t = toy()
    opt = CAME([down, up, bias], lr=1e-2)
    before = float(loss_of(*t).detach())
    run(opt, t, 40)
    assert float(loss_of(*t).detach()) < before * 0.9


def test_state_dict_resume_continues_identically():
    a = toy()
    opt_a = CAME([a[0], a[1], a[2]], lr=1e-2, weight_decay=0.01)
    run(opt_a, a, 5)
    saved = copy.deepcopy(opt_a.state_dict())  # (state_dict holds the live buffers: a checkpoint copies them)
    weights = [p.detach().clone() for p in a[:3]]
    run(opt_a, a, 5)
    b = toy()
    for p, w in zip(b[:3], weights):
        p.data.copy_(w)
    opt_b = CAME([b[0], b[1], b[2]], lr=1e-2, weight_decay=0.01)
    opt_b.load_state_dict(saved)
    run(opt_b, b, 5)
    for p, q in zip(a[:3], b[:3]):
        assert torch.equal(p, q)


def test_lora_plus_groups_keep_their_own_rates(caplog):
    down, up, bias, *_ = toy()
    cfg = TrainConfig(optimizer="came", learning_rate=5e-5)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        opt = T.build_optimizer(cfg, [{"params": [down], "lr": 5e-5, "name": "lora_down"},
                                      {"params": [up], "lr": 8e-4, "name": "lora_up"}])
    assert isinstance(opt, CAME)
    assert [g["lr"] for g in opt.param_groups] == [5e-5, 8e-4]
    # the up group's 8e-4 is what the warning names, though the base rate is 5e-5
    assert any("came at learning rate" in r.message and "0.0008" in r.message for r in caplog.records)


def test_build_optimizer_returns_came_and_warns_above_1e_4(caplog):
    down, up, bias, *_ = toy()
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        opt = T.build_optimizer(TrainConfig(optimizer="came", learning_rate=5e-5, weight_decay=0.02), [down, up, bias])
    assert isinstance(opt, CAME) and opt.param_groups[0]["lr"] == 5e-5 and opt.param_groups[0]["weight_decay"] == 0.02
    assert not any("came at learning rate" in r.message for r in caplog.records)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        T.build_optimizer(TrainConfig(optimizer="came", learning_rate=2e-4), [down, up, bias])
    assert any("came at learning rate" in r.message and "0.0002" in r.message for r in caplog.records)


def test_full_finetune_refuses_came():
    with pytest.raises(ValueError, match="adafactor"):
        TrainConfig(optimizer="came", finetune=True, learning_rate=1e-5).validate()


def test_a_batched_step_is_the_step_of_each_tensor_alone():
    """Tensors of one shape step together (_step_batch): the same maths as one at a time, state included. Only the last
    digits may differ: a CPU or GPU may add up a stack's rows in another order than one tensor's (seen on an AMD CPU)."""
    def same(x, y):
        return float((x - y).norm()) <= 1e-5 * float(x.norm())

    shapes = [(4, 48), (48, 4), (4, 32), (48,), (2, 6, 6)] * 3 + [(5, 7)]
    torch.manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(s) * 0.05) for s in shapes]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    alone, batched = (CAME(ps, lr=1e-3, weight_decay=0.01) for ps in (a, b))
    alone.BATCH_MAX_NUMEL = 0
    batched.BATCH_CHUNK_NUMEL = 2 * 4 * 48  # chunks of two, and one left over
    for k in range(12):
        for i, (p, q) in enumerate(zip(a, b)):
            p.grad = None if i == k % 4 else torch.randn_like(p) * (1e-1 if k % 5 == 0 else 1e-3)
            q.grad = None if p.grad is None else p.grad.clone()
        alone.step()
        batched.step()
    for p, q in zip(a, b):
        assert same(p.detach(), q.detach())
        sp, sq = alone.state[p], batched.state[q]
        assert sp.keys() == sq.keys() and sp["step"] == sq["step"]
        assert all(same(sp[n], sq[n]) for n in sp if n != "step")
