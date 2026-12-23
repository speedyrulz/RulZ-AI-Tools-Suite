"""Adafactor stepped in the backward pass (optimizers/adafactor_backward.py, finetune_step_in_backward): the same
weights as transformers' Adafactor, gradients freed as each layer steps, a layer that is not finite left out, a retried
step that steps no layer twice, the config's limits, and a fine-tune through the real training loop (Trainer.run on a
tiny model, CPU) that ends where plain adafactor does."""
import dataclasses
import gc
import weakref

import pytest
import torch
from safetensors.torch import load_file
from torch import nn
from transformers.optimization import Adafactor

from rulztrainer import finetune as FT
from rulztrainer.config import TrainConfig
from rulztrainer.optimizers.adafactor_backward import BackwardAdafactor
from rulztrainer import trainer as T
from rulztrainer.trainer import build_optimizer, release_optimizer
from test_run_safety import _go, _job, _prepare, _status, rig  # noqa: F401  (rig: the fixture)


def _stock(params, lr=1e-2, wd=0.0):
    return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=wd)


def _params(*shapes, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [nn.Parameter(torch.randn(*s, generator=g)) for s in shapes]


def _loss(ps, x):
    """A loss over a 2-D chain plus whatever other shapes are in ps (their own squared terms)."""
    out = (x @ ps[0].T @ ps[1].T).pow(2).mean()
    for p in ps[2:]:
        out = out + (p * x.mean()).sin().sum()
    return out


def _train(ps, opt, steps=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _loss(ps, torch.randn(8, ps[0].shape[1], generator=g)).backward()
        opt.step()


@pytest.mark.parametrize("chunk", [1 << 25, 40, 1])  # one slice; several slices; one row at a time
def test_the_weights_match_transformers_adafactor(chunk):
    shapes = ((24, 16), (16, 24), (5,), (2, 3, 4))  # matrices, a vector, a 3-D tensor
    a, b = _params(*shapes), _params(*shapes)
    _train(a, _stock(a))
    opt = BackwardAdafactor(b, lr=1e-2, chunk_elems=chunk)
    _train(b, opt)
    for p, q in zip(a, b):
        assert torch.allclose(p, q, rtol=1e-5, atol=1e-6), float((p - q).abs().max())
    assert not torch.equal(a[0], _params(*shapes)[0])  # (the weights did move)
    assert all(q.grad is None for q in b)  # each gradient freed by the step
    assert opt.state[b[0]]["step"] == 4


def test_weight_decay_and_lr_scale_match():
    a, b = _params((12, 8), (8, 12)), _params((12, 8), (8, 12))
    _train(a, _stock(a, lr=5e-3, wd=0.1), steps=3)
    opt = BackwardAdafactor(b, lr=1e-2, weight_decay=0.1)
    opt.lr_scale = 0.5  # the step's factor (clean_share): half of 1e-2, the decay wd x the scaled lr as stock's
    _train(b, opt, steps=3)
    for p, q in zip(a, b):
        assert torch.allclose(p, q, rtol=1e-5, atol=1e-6)


def test_bf16_weights_step_in_fp32_and_write_back():
    # Seeded as the others: an unseeded draw took whatever the earlier tests left, and about 1 in 80 has a weight past 4,
    # where bf16's rounding alone is over the 1e-2 allowed here.
    p = nn.Parameter(torch.randn(16, 8, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16))
    ref = nn.Parameter(p.detach().float().clone())
    opt, sopt = BackwardAdafactor([p], lr=1e-2), _stock([ref])
    for o, w in ((opt, p), (sopt, ref)):
        o.zero_grad(set_to_none=True)
        (w.float() ** 2).sum().backward()
        o.step()
    assert p.dtype == torch.bfloat16 and torch.allclose(p.float(), ref, atol=1e-2)


def test_no_step_outside_the_training_step():
    """A backward pass before zero_grad() (the checkpoint calibration) leaves the weights alone and the gradients
    on .grad, as any optimizer does; after step() or disarm() too."""
    (w,) = _params((6, 4))
    before = w.detach().clone()
    opt = BackwardAdafactor([w], lr=1e-2)
    (w ** 2).sum().backward()
    assert torch.equal(w, before) and w.grad is not None
    opt.zero_grad(set_to_none=True)
    (w ** 2).sum().backward()
    assert not torch.equal(w, before) and w.grad is None
    opt.step()
    after = w.detach().clone()
    (w ** 2).sum().backward()
    assert torch.equal(w, after) and w.grad is not None


def test_a_layer_that_is_not_finite_sits_the_step_out():
    good, bad = _params((6, 4), (6, 4))
    before = (good.detach().clone(), bad.detach().clone())
    opt = BackwardAdafactor([good, bad], lr=1e-2)
    opt.zero_grad(set_to_none=True)
    ((good ** 2).sum() + (bad * float("nan")).sum()).backward()
    norm, left_out, stepped = opt.step_report()
    assert norm is None and left_out == 1 and stepped == 1
    assert not torch.equal(good, before[0]) and torch.equal(bad, before[1])
    assert not opt.state[bad] and bad.grad is None  # no state was made from the NaN
    opt.disarm()
    opt.zero_grad(set_to_none=True)  # the next step starts afresh
    (good ** 2).sum().backward()
    assert opt.step_report()[1:] == (0, 1)


def test_the_norm_is_the_whole_steps():
    a, b = _params((3, 2), (2, 2))
    opt = BackwardAdafactor([a, b], lr=1e-2)
    opt.zero_grad(set_to_none=True)
    ((a * 2).sum() + (b * 3).sum()).backward()
    norm, left_out, stepped = opt.step_report()
    assert norm == pytest.approx((6 * 4 + 4 * 9) ** 0.5) and (left_out, stepped) == (0, 2)


def test_a_retried_step_steps_no_layer_twice():
    """An out-of-memory error part way through the backward pass: the trainer zeroes the gradients and runs the step
    again. The layers that stepped before the error keep that step; the others step in the retry."""
    a, b = _params((6, 4), (6, 4))
    opt = BackwardAdafactor([a, b], lr=1e-2)
    calls = []

    def fail_on_b(p):  # registered after the optimizer's own hook: b fails once its own step has run
        calls.append(p)
        if p is b and len(calls) == 1:
            raise torch.OutOfMemoryError("simulated")

    b.register_post_accumulate_grad_hook(fail_on_b)
    opt.zero_grad(set_to_none=True)
    with pytest.raises(torch.OutOfMemoryError):
        ((a ** 2).sum() + (b ** 2).sum()).backward()
    assert opt.state[b]["step"] == 1  # b stepped before the error
    b_done = b.detach().clone()
    opt.zero_grad(set_to_none=True)  # the trainer's handler, then the loop's own zero_grad
    opt.zero_grad(set_to_none=True)
    ((a ** 2).sum() + (b ** 2).sum()).backward()
    assert torch.equal(b, b_done) and b.grad is None  # left alone in the retry
    assert opt.state[b]["step"] == 1 and opt.state[a]["step"] == 1  # every layer stepped exactly once
    opt.step()
    opt.zero_grad(set_to_none=True)
    ((a ** 2).sum() + (b ** 2).sum()).backward()
    assert opt.state[a]["step"] == 2 and opt.state[b]["step"] == 2  # the next step steps them all again


def test_the_config_and_build_optimizer():
    base = dict(finetune=True, learning_rate=1e-5, optimizer="adafactor", finetune_step_in_backward=True)
    cfg = TrainConfig(**base)
    cfg.validate()
    assert cfg.steps_in_backward() and cfg.clip_norm == 0.0
    assert TrainConfig(**{**base, "finetune": False}).clip_norm == 1.0  # a LoRA run ignores the switch
    assert not TrainConfig(**{**base, "finetune": False}).steps_in_backward()
    with pytest.raises(ValueError, match="for optimizer adafactor"):
        TrainConfig(**{**base, "optimizer": "adamw"}).validate()
    with pytest.raises(ValueError, match="gradient_accumulation must be 1"):
        TrainConfig(**{**base, "gradient_accumulation": 2}).validate()
    w = nn.Parameter(torch.zeros(4, 4))
    assert isinstance(build_optimizer(cfg, [{"params": [w], "lr": 1e-5, "name": "finetune"}]), BackwardAdafactor)
    plain = build_optimizer(TrainConfig(**{**base, "finetune": False}), [w])
    assert isinstance(plain, Adafactor) and not isinstance(plain, BackwardAdafactor)
    assert FT.BACKWARD_ADAFACTOR_BYTES < FT.BYTES_PER_PARAM["adafactor"]


def test_a_released_optimizer_lets_its_window_go_without_gc():
    """Its gradient hooks hold a parameter -> hook -> optimizer -> parameter cycle: release_optimizer must break it,
    or a fine-tune's old window stays on the GPU until a full garbage collection."""
    cfg = TrainConfig(optimizer="adafactor", learning_rate=1e-3, finetune=True, finetune_step_in_backward=True)
    w = nn.Parameter(torch.randn(16, 16))
    opt = build_optimizer(cfg, [{"params": [w], "lr": 1e-3, "name": "finetune"}])
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        (w ** 2).sum().backward()
        opt.step()
    gone_w = weakref.ref(w)
    was = gc.isenabled()
    gc.disable()
    try:
        release_optimizer(opt)
        del opt, w
        assert gone_w() is None, "the window's weight outlived its optimizer"
    finally:
        if was:
            gc.enable()


# ---------------------------------------------------------------- the real training loop


def _finetune(cfg, tmp_path, name, **kw):
    return dataclasses.replace(cfg, job_name=name, finetune=True, optimizer="adafactor", learning_rate=1e-3,
                               # one 64 x 64 layer per window at 7 or 10 bytes a weight: the same windows either way
                               finetune_window_gb=48000 / 2**30, finetune_extract_ranks=[2], finetune_save_delta=True,
                               finetune_anchor=0.0, lora_ema=0.0, **kw)


def test_a_finetune_in_the_backward_pass_ends_where_plain_adafactor_does(rig, tmp_path):
    """The same run twice through Trainer.run, windows rotating: plain adafactor with the clip off, and stepped in the
    backward pass. The saved deltas match to float rounding."""
    cfg, _, _ = rig
    plain = _finetune(cfg, tmp_path, "plain", max_grad_norm=0.0)
    inside = _finetune(cfg, tmp_path, "inside", finetune_step_in_backward=True)
    _prepare(plain)  # once: the cache is shared, and _go would write new random latents for the second run
    tr_plain, tr_inside = T.Trainer(plain), T.Trainer(inside)
    tr_plain.run()
    tr_inside.run()
    assert _status(plain)["losses"][0] == _status(inside)["losses"][0]  # the same data and noise
    assert tr_inside.ft.windows == tr_plain.ft.windows and len(tr_inside.ft.windows) >= 2
    assert tr_inside.ft.cycles >= 1  # the windows rotated
    for c in (plain, inside):
        st = _status(c)
        assert st["stage"] == "finished" and st["step"] == c.steps
    a = load_file(str(_job(plain) / "plain_finetune.safetensors"))
    b = load_file(str(_job(inside) / "inside_finetune.safetensors"))
    assert a.keys() == b.keys() and len(a) > 0
    for k in a:  # (bf16 files: a rounding of the same fp32 numbers)
        assert torch.allclose(a[k].float(), b[k].float(), rtol=2e-2, atol=1e-5), k
    assert any(bool(v.abs().sum() > 0) for v in b.values())
    assert all(g is not None and g > 0 for g in _status(inside)["grad_norms"])  # the report reached the log
    # every step's loss and gradient norm as plain adafactor's (measured: equal to 6 digits, deltas within 5e-7)
    assert _status(inside)["losses"] == pytest.approx(_status(plain)["losses"], rel=1e-4)
    assert _status(inside)["grad_norms"] == pytest.approx(_status(plain)["grad_norms"], rel=1e-3)


def test_a_broken_step_in_the_backward_pass_is_left_out(rig, tmp_path):
    cfg, faults, _ = rig
    faults[3] = "nan"  # the third loss: every layer's gradient is NaN
    inside = _finetune(cfg, tmp_path, "inside", finetune_step_in_backward=True)
    tr = _go(inside)
    assert tr.skipped_steps == 1
    st = _status(inside)
    assert st["stage"] == "finished" and st["skipped_steps"] == 1
    assert all(torch.isfinite(v).all() for v in load_file(str(_job(inside) / "inside_finetune.safetensors")).values())
