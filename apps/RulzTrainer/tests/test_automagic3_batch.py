"""Automagic 3's batched step (and Keel 3's on it): the tensors of one shape step together (_update_batch) with the
same maths as one at a time. In fp32 the weights, the lr mirrors and the sign-history windows agree after the window
has filled and the lr vote has run; in bf16 only the stochastic rounding's draws differ, so the batched step is as
far from an fp32 run as the per-tensor one is. A batch over a chunk splits, a big tensor keeps its own step."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as lora_mod  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402
from rulztrainer.optimizers.automagic3 import Automagic3  # noqa: E402
from rulztrainer.trainer import build_optimizer  # noqa: E402

_SHAPES = [(8, 64), (64, 8)] * 10 + [(40,)] * 3 + [(1, 24)] * 2 + [(2, 4, 6)] * 3 + [(6, 6)] + [(5, 3)] * 2


class _Hooked(Automagic3):
    """Automagic 3 with Keel's hooks set from outside: a per-tensor gain (p-shaped or 0-dim) and an update gain."""

    def __init__(self, *a, gains=None, ug=None, **kw):
        super().__init__(*a, **kw)
        self.gains = gains or {}
        self.update_gain = ug

    def _element_gain(self, p, i0=0, i1=None):
        return self.gains.get(id(p))


def _run(batch, dtype, steps, gain_kind=None, ug=None, late=False):
    torch.manual_seed(0)
    ps = [torch.nn.Parameter((torch.randn(*s) * 0.05).to(dtype)) for s in _SHAPES]
    g = torch.Generator().manual_seed(1)
    gains = {}
    for i, p in enumerate(ps):
        if gain_kind == "all" and i % 3:
            gains[id(p)] = torch.rand(p.shape, generator=g) + 0.25
        elif gain_kind == "one" and i % 3:
            gains[id(p)] = torch.tensor(0.6)
    opt = _Hooked(ps, lr=1e-3, fused=False, batch=batch, gains=gains, ug=ug, polarity_history=4, weight_decay=0.01,
                  clip_threshold=0.5)
    for st in range(steps):
        gg = torch.Generator().manual_seed(100 + st)
        for i, p in enumerate(ps):
            late_one = late and st < 2 and i in (2, 3, 7, 30)
            p.grad = None if late_one else (torch.randn(p.shape, generator=gg) * 1e-2
                                            * (1 + (i % 4) * (st % 3))).to(dtype)
        torch.manual_seed(1000 + st)
        opt.step()
    return ps, opt


@pytest.mark.parametrize("gain_kind,ug,late", [(None, None, False), ("all", 0.5, True), ("one", None, True)])
def test_the_batched_step_is_the_per_tensor_step(gain_kind, ug, late):
    a, oa = _run(False, torch.float32, 9, gain_kind, ug, late)
    b, ob = _run(True, torch.float32, 9, gain_kind, ug, late)
    assert any(abs(oa.state[x]["lr"].item() - 1e-3) > 1e-6 for x in a)  # the window filled and the vote ran
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-9)
        sa, sb = oa.state[x], ob.state[y]
        assert sa["step"] == sb["step"] and sa["hist_idx"] == sb["hist_idx"] and sa["hist_fill"] == sb["hist_fill"]
        assert torch.equal(sa["sign_history"], sb["sign_history"])
        for k in ("exp_avg_sq_row", "exp_avg_sq_col", "exp_avg_sq", "lr"):
            if k in sa:
                torch.testing.assert_close(sa[k], sb[k], rtol=1e-6, atol=1e-12)


def test_the_batched_low_precision_step_rounds_as_well_as_the_per_tensor_one():
    ref = [p.detach().clone() for p in _run(False, torch.float32, 12)[0]]
    errs = {}
    for batch in (False, True):
        ps, opt = _run(batch, torch.bfloat16, 12)
        e = torch.cat([(p.float() - r).flatten() for p, r in zip(ps, ref)])
        errs[batch] = (e.abs().mean().item(), e.mean().item())
        assert all(p.dtype == torch.bfloat16 and p.grad is None for p in ps)
    (mean_a, bias_a), (mean_b, bias_b) = errs[False], errs[True]
    assert abs(mean_b - mean_a) < 0.05 * mean_a, errs
    assert abs(bias_b) < 0.1 * mean_a, errs  # the rounding stays unbiased


def test_a_batch_bigger_than_a_chunk_splits_and_a_big_tensor_keeps_its_own_step(monkeypatch):
    calls = []
    real = Automagic3._update_batch

    def spy(self, ps, *a):
        calls.append(len(ps))
        return real(self, ps, *a)

    monkeypatch.setattr(Automagic3, "_update_batch", spy)
    monkeypatch.setattr(Automagic3, "BATCH_CHUNK_NUMEL", 8 * 64 * 5)  # five LoRA factors a chunk
    monkeypatch.setattr(Automagic3, "BATCH_MAX_NUMEL", 8 * 64)
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(8, 64) * 0.05) for _ in range(12)] + [torch.nn.Parameter(torch.randn(9, 64))]
    opt = Automagic3(ps, lr=1e-3, fused=False)
    for p in ps:
        p.grad = torch.randn_like(p) * 1e-2
    opt.step()
    assert calls == [5, 5, 2]  # the 9 x 64 tensor is over BATCH_MAX_NUMEL: its own step
    assert all(opt.state[p]["step"] == 1 and p.grad is None for p in ps)


TINY = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, freq_dim=16, latent_channels=128)
TARGETS = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]


def _keel3_run(batch):
    torch.manual_seed(5)
    model = MOSSImageTransformer(**TINY).float()
    injected = lora_mod.inject_lora(model, 4, 4, TARGETS)
    model.train()
    params = list(lora_mod.lora_parameters(injected))
    cfg = TrainConfig(optimizer="keel3", learning_rate=1e-4, automagic_polarity_history=4, steps=20,
                      keel_band_weights="identity", keel_consensus=0.5)
    opt = build_optimizer(cfg, params, pairs=lora_mod.lora_pairs(injected))
    opt.batch = batch
    for i in range(8):
        g = torch.Generator().manual_seed(i)
        opt.zero_grad(set_to_none=True)
        for sigma in (0.3, 0.9):  # two micro-batches: the consensus gate votes
            x = torch.randn(1, 128, 4, 4, generator=g)
            c = torch.randn(1, 5, 32, generator=g)
            opt.observe(torch.tensor([sigma]))
            model(x, torch.tensor([300.0]), c).float().pow(2).mean().backward()
        opt.gather()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return params, opt


def test_keel3_batched_is_keel3_per_tensor_with_its_switches_on():
    a, oa = _keel3_run(False)
    b, ob = _keel3_run(True)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(oa.state[x]["lr"], ob.state[y]["lr"], rtol=1e-6, atol=0.0)
        assert torch.equal(oa.state[x]["sign_history"], ob.state[y]["sign_history"])
    assert oa.cautious_share() == pytest.approx(ob.cautious_share(), rel=1e-6)
    assert oa.gate_mean() is not None and oa.gate_mean() == pytest.approx(ob.gate_mean(), rel=1e-6)
