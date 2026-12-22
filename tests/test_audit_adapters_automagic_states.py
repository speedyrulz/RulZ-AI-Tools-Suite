"""An Automagic 5 / Keel5 state of an OFT or BOFT run read by Automagic 3 / Keel3 (the trainer offers the switch)."""
import pytest
import torch

from rulztrainer.lora import mark_block_stack
from rulztrainer.optimizers.automagic3 import Automagic3
from rulztrainer.optimizers.automagic5 import Automagic5
from rulztrainer.optimizers.keel import Keel3, Keel5


@pytest.mark.parametrize("old,new", [(Automagic5, Automagic3), (Keel5, Keel3)])
@pytest.mark.parametrize("shape", [(3, 4, 4), (4, 4, 4), (2, 3, 4, 4)])
def test_a_rotation_stacks_state_moves_from_5_to_3(old, new, shape):
    torch.manual_seed(0)
    ps = [mark_block_stack(torch.nn.Parameter(torch.randn(shape))), torch.nn.Parameter(torch.randn(4, 6))]

    def step(opt):
        opt.zero_grad()
        sum((p * p).sum() for p in ps).backward()
        opt.step()

    a = old(ps, lr=1e-3, fused=False)
    for _ in range(3):
        step(a)
    b = new(ps, lr=1e-3, fused=False)
    b.load_state_dict(a.state_dict())
    assert b.state[ps[0]]["exp_avg_sq_row"].shape == shape[:-1]  # a statistic per block, not one for the stack
    assert b.state[ps[0]]["exp_avg_sq_col"].shape == shape[:-2] + shape[-1:]
    assert torch.equal(b.state[ps[1]]["exp_avg_sq_row"], a.state[ps[1]]["exp_avg_sq_row"])  # a matrix's carries over
    step(b)
    assert all(torch.isfinite(p).all() for p in ps)
