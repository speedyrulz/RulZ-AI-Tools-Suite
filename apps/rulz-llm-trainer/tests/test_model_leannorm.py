"""rulzllm.model.leannorm and lora._LoraAdd: less memory held for the backward, the same bits. CPU, bf16 and fp32."""
from __future__ import annotations

import weakref

import pytest
import torch
from torch import nn

from rulzllm.model import leannorm
from test_model_common import (Info, lora_cfg, memory_cfg, randomize, tiny_gemma4_moe, tiny_model,  # noqa: F401
                               tiny_qwen36)

VOCAB = 300
MODELS = {"qwen3": lambda: tiny_model(VOCAB), "qwen3.6": lambda: tiny_qwen36(VOCAB, moe=False),
          "qwen3.6-moe": lambda: tiny_qwen36(VOCAB, moe=True), "gemma4-moe": lambda: tiny_gemma4_moe(VOCAB)}


def _norm_classes():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from transformers.models.granite.modeling_granite import GraniteRMSNorm
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

    return {"qwen3": Qwen3RMSNorm, "granite": GraniteRMSNorm, "gemma4": Gemma4RMSNorm, "qwen3_5": Qwen3_5RMSNorm,
            "gemma4-no-scale": lambda d: Gemma4RMSNorm(d, with_scale=False)}


def _run(norm, x, g):
    x = x.clone().requires_grad_(True)
    y = norm(x)
    y.backward(g)
    return y.detach(), x.grad


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("family", ["qwen3", "granite", "gemma4", "qwen3_5", "gemma4-no-scale"])
def test_lean_norm_is_bit_identical(monkeypatch, family, dtype):

    monkeypatch.setattr(leannorm, "SLICE_ELEMENTS", 5 * 48)  # five rows at a time
    monkeypatch.setattr(leannorm, "MIN_ROWS", 1)  # (the real minimum would make one slice of these short inputs)
    torch.manual_seed(0)
    norm = _norm_classes()[family](48)
    for p in norm.parameters():
        nn.init.normal_(p, 1.0, 0.3)
    norm = norm.to(dtype).requires_grad_(False)
    cls = type(norm)
    for shape in ((1, 33, 48), (2, 7, 3, 48)):  # hidden states; q / k per head
        x, g = (torch.randn(shape, dtype=dtype) for _ in "xg")
        x[0, 0] = 0  # an all-zero row
        want = _run(norm, x, g)
        done = leannorm.apply_lean_norms(nn.ModuleList([norm]))
        assert done == [norm] and isinstance(norm, cls)
        got = _run(norm, x, g)
        with torch.no_grad():
            assert torch.equal(norm(x), want[0])
        leannorm.remove_lean_norms(done)
        assert type(norm) is cls
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        assert got[0].dtype == want[0].dtype and got[1].dtype == want[1].dtype


def test_lean_norm_uses_the_forwards_weight():
    """Block swap may have put the module's weight back in RAM (another tensor) when the backward runs."""

    norm = _norm_classes()["qwen3"](16).to(torch.bfloat16).requires_grad_(False)
    leannorm.apply_lean_norms(nn.ModuleList([norm]))
    x = torch.randn(1, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    want = torch.autograd.grad(norm(x).sum(), x)[0]
    y = norm(x)
    norm.weight.data = torch.full((16,), float("nan"), dtype=torch.bfloat16)
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], want)


def test_only_plain_frozen_rms_norms_are_changed():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated

    assert not leannorm.can_lean(Qwen3_5RMSNormGated(8))  # two inputs
    assert not leannorm.can_lean(nn.LayerNorm(8))
    norm = _norm_classes()["qwen3"](8)  # a trainable weight still gets its gradient
    leannorm.apply_lean_norms(nn.ModuleList([norm]))
    norm(torch.randn(1, 3, 8)).sum().backward()
    assert norm.weight.grad is not None and float(norm.weight.grad.abs().max()) > 0


def _grads(model, info, ls, ids):
    from rulzllm.model import hidden_states, loss_sum

    for p in ls.parameters():
        p.grad = None
    loss, n = loss_sum(model, info, hidden_states(model, ids, None), ids, loss="chunked", chunk=16)
    (loss / n).backward()
    return loss.detach(), {k: p.grad.clone() for k, p in ls.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("keep", [0, 2])
@pytest.mark.parametrize("name", list(MODELS))
def test_model_gradients_are_bit_identical(name, keep):
    from rulzllm.model import apply_memory, inject_lora
    from rulzllm.model.leannorm import remove_lean_norms

    model, info = MODELS[name]().to(torch.bfloat16), Info(vocab=VOCAB, tied=name.startswith("gemma"))
    names = [n for n, _ in model.named_modules()]
    ls = inject_lora(model, lora_cfg(rank=4, alpha=6.0), info)
    randomize(ls, seed=5)
    keys = list(model.state_dict())
    state = apply_memory(model, memory_cfg(keep_blocks=keep), info)
    assert len(state.lean_norms) >= 2 * state.n_layers + 1  # with the decoder's final norm
    assert list(model.state_dict()) == keys and set(names) <= {n for n, _ in model.named_modules()}
    ids = torch.randint(0, VOCAB, (1, 40), generator=torch.Generator().manual_seed(3))
    loss, grads = _grads(model, info, ls, ids)
    lean = list(state.lean_norms)
    remove_lean_norms(lean)
    loss0, grads0 = _grads(model, info, ls, ids)
    assert torch.equal(loss, loss0) and grads.keys() == grads0.keys() and grads
    assert all(torch.equal(grads[k], grads0[k]) for k in grads)
    state.remove()
    assert not any(type(m).__name__.startswith("Lean") for m in model.modules())


def test_a_kept_layer_holds_no_fp32_copy_of_the_hidden_states():
    from rulzllm.model import apply_memory, hidden_states, inject_lora

    model, info = tiny_model(VOCAB).to(torch.bfloat16), Info(vocab=VOCAB)
    ls = inject_lora(model, lora_cfg(rank=4), info)
    randomize(ls)
    apply_memory(model, memory_cfg(keep_blocks=2), info)
    ids = torch.randint(0, VOCAB, (1, 64))
    wide = []

    def pack(t):
        if t.dtype == torch.float32 and t.numel() >= 64 * 64 / 2 and not t.is_leaf:
            wide.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        hidden_states(model, ids)
    assert not wide


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [1.0, 0.7])
def test_lora_add_matches_plain_autograd(dtype, scale):
    from rulzllm.model.lora import _LoraAdd

    g = torch.Generator().manual_seed(1)
    x0, out0, grad = (torch.randn(1, 50, n, generator=g).to(dtype) for n in (24, 40, 40))
    a0, b0 = torch.randn(4, 24, generator=g), torch.randn(40, 4, generator=g)

    def run(fn):
        x, out, a, b = (t.clone().requires_grad_(True) for t in (x0, out0, a0, b0))
        g_in = grad.clone()
        y = fn(x, out, a, b)
        y.backward(g_in)
        assert torch.equal(g_in, grad) and torch.equal(out.detach(), out0)  # neither is written to
        return y.detach(), x.grad, out.grad, a.grad, b.grad

    def plain(x, out, a, b):
        added = nn.functional.linear(nn.functional.linear(x.to(a.dtype), a), b) * scale
        return (out + added).to(out.dtype)

    y, gx, go, ga, gb = run(lambda x, out, a, b: _LoraAdd.apply(x, out, a, b, scale))
    y0, gx0, go0, ga0, gb0 = run(plain)
    assert torch.equal(y, y0) and torch.equal(go, go0) and y.dtype == dtype
    for got, want in ((gx, gx0), (ga, ga0), (gb, gb0)):  # (autograd may run the matmuls transposed)
        assert got.dtype == want.dtype
        torch.testing.assert_close(got, want, rtol=1e-5 if dtype == torch.float32 else 2e-2, atol=1e-4)


def test_accumulate_lets_the_hidden_states_go_before_the_backward(monkeypatch):
    from types import SimpleNamespace

    import rulzllm.model as rm
    from rulzllm import train
    from rulzllm.model import inject_lora

    model, info = tiny_model(VOCAB), Info(vocab=VOCAB)
    ls = inject_lora(model, lora_cfg(rank=4), info)
    randomize(ls)
    seen, real = {}, rm.hidden_states

    def spy(*a, **kw):
        h = real(*a, **kw)
        seen["ref"] = weakref.ref(h)
        return h

    monkeypatch.setattr(rm, "hidden_states", spy)

    def hook(grad):
        seen["alive"] = seen["ref"]() is not None

    ls.parameters()[0].register_hook(hook)
    ids = list(range(30))
    train.accumulate(model, info, [SimpleNamespace(input_ids=ids, labels=[-100] * 10 + ids[10:], n_trained=20,
                                                   sample_id="s")], torch.device("cpu"))
    assert seen["alive"] is False


@pytest.mark.parametrize("n", [1, 15, 63, 64, 2047, 2048, 2049, 2111, 2112, 4096, 4097, 16_384 + 3])
def test_no_short_slice_of_a_longer_input(n):
    """CUDA sums a mean over fewer than 16 rows in another order: a tail that short is never a slice of its own."""
    parts = leannorm._slices(torch.empty(n, 4096, device="meta"))
    assert parts[0].start == 0 and parts[-1].stop == n and all(a.stop == b.start for a, b in zip(parts, parts[1:]))
    assert len(parts) == 1 or min(p.stop - p.start for p in parts) >= 64
    assert max(p.stop - p.start for p in parts) < 2048 + 64


@pytest.mark.parametrize("trained,view", [((3, 50), False), ((3, 990), True)])
def test_the_loss_takes_a_view_only_of_most_of_the_sample(monkeypatch, trained, view):
    from types import SimpleNamespace

    from rulzllm.model import loss

    seen = []
    real = loss.chunked_ce_sum
    monkeypatch.setattr(loss, "chunked_ce_sum", lambda h, *a, **k: (seen.append(h), real(h, *a, **k))[1])
    monkeypatch.setattr(loss, "find_decoder", lambda m: (None, None, ""))
    monkeypatch.setattr(loss, "decoder_applies_norm", lambda d: True)
    head = torch.nn.Linear(8, 32, bias=False)
    model = SimpleNamespace(get_output_embeddings=lambda: head)
    hidden = torch.randn(1, 1000, 8)
    labels = torch.full((1, 1000), -100)
    labels[0, slice(*trained)] = 5
    value, n = loss.loss_sum(model, None, hidden, labels, loss="chunked")
    assert n == trained[1] - trained[0]
    assert (seen[0].untyped_storage().data_ptr() == hidden.untyped_storage().data_ptr()) is view
    want = torch.nn.functional.cross_entropy(head(hidden[0, trained[0] - 1:trained[1] - 1]).float(),
                                              torch.full((n,), 5), reduction="sum")
    assert torch.allclose(value, want)
