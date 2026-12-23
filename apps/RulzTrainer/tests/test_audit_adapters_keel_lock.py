"""Keel's Pull lowers Max lr with several vote pools (Automagic 5's early / late layer rates)."""
import pytest
import torch

from rulztrainer.optimizers.keel import Keel5


def test_the_lock_keeps_every_pools_pulled_rate():
    ps = [torch.nn.Parameter(torch.randn(4, 4)) for _ in range(16)]
    opt = Keel5(ps, lr=1e-4, min_lr=1e-6, max_lr=1e-2, fused=False, bands=1, consensus=0.0, lookahead=True,
                lookahead_lr=0.5, lookahead_lock=True, lookahead_grace=0)

    def step():
        opt.zero_grad()
        for p in ps:
            p.grad = torch.randn_like(p)
        opt.step()

    step()
    for (_, pool, _, _), lr in zip(opt._pools, (1e-4, 8e-4)):  # each pool's own adapted rate
        for p in pool:
            opt.state[p]["lr"].fill_(lr)
    assert len(opt._pools) == 2
    assert opt.on_probe(50.0, 1.0) == "anchor"
    assert opt.on_probe(40.0, 1.0) == "pull"
    assert opt._pool_lrs() == pytest.approx([5e-5, 4e-4])
    assert opt.param_groups[0]["max_lr"] == pytest.approx(4e-4)
    step()  # a vote moves a rate by a few percent; the late layers' is not cut to the early layers'
    assert opt._pool_lrs()[1] > 3.5e-4
