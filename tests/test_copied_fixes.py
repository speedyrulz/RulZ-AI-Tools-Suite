"""Fixes taken over from RulZ AI Trainer 5.29.0 into its copied modules."""
import pytest

torch = pytest.importorskip("torch")


def test_a_tiny_gradient_keeps_its_int8_levels():
    from rulzmusic.common.quant import _quantize_act_int8_eager

    x = torch.tensor([[1.0, -0.5, 0.25, 0.0]])
    q, _ = _quantize_act_int8_eager(x)
    tiny, _ = _quantize_act_int8_eager(x * 1e-15)
    assert torch.equal(q, tiny) and q.abs().max() == 127
    zero, _ = _quantize_act_int8_eager(torch.zeros(1, 4))
    assert not zero.any()


def test_a_layer_that_starts_late_takes_the_lr_of_the_others():
    from rulzmusic.common.optimizers.automagic3 import Automagic3

    a, b = (torch.nn.Parameter(torch.ones(4, 4)) for _ in range(2))
    opt = Automagic3([a, b], lr=1e-6)
    for _ in range(3):
        (a * 2).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    opt.state[a]["lr"].fill_(5e-6)  # (where the votes have taken it)
    seen = []
    real = opt._init_state

    def init(p, group):
        real(p, group)
        seen.append((p is b, float(opt.state[p]["lr"])))
    opt._init_state = init
    (a * 2 + b * 2).sum().backward()
    opt.step()
    assert len(seen) == 1 and seen[0][0] and seen[0][1] > 4e-6
