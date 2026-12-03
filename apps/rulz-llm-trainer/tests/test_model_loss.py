"""rulzllm.model.loss: the summed next-token loss without whole logits, against a plain full cross-entropy written
independently here (F.cross_entropy on the head's output). CPU, fp32."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from test_model_common import Info, tiny_model

TOL = 1e-5  # relative, fp32: the chunked sum adds the same terms in another order


def _reference(model, hidden, labels, softcap=None, logit_scale=1.0):
    """Plain full cross-entropy: whole logits, per-row shift, sum over labels[:, 1:] != -100."""
    logits = model.lm_head(hidden).float()
    if logit_scale != 1.0:
        logits = logits / logit_scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    lg = logits[:, :-1].reshape(-1, logits.shape[-1])
    y = labels[:, 1:].reshape(-1)
    return F.cross_entropy(lg, y, ignore_index=-100, reduction="sum"), int((y != -100).sum())


def _batch(vocab, b=2, s=37, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, vocab, (b, s), generator=g)
    mask = torch.rand(b, s, generator=g) < 0.4
    labels[mask] = -100
    labels[0, 0] = 5  # row 0's first label is never trained (nothing predicts it) ...
    if b > 1:
        labels[1, 0] = 7  # ... and row 1's first label must not be predicted by row 0's last position
    return labels


@pytest.mark.parametrize("softcap,scale", [(None, 1.0), (3.0, 1.0), (None, 8.0), (2.5, 4.0)])
@pytest.mark.parametrize("chunk", [5, 16, 1000])
def test_chunked_equals_full_ce(tiny_tokenizer, softcap, scale, chunk):
    from rulzllm.model import loss_sum

    vocab = len(tiny_tokenizer)
    model = tiny_model(vocab)
    g = torch.Generator().manual_seed(1)
    hidden = (torch.randn(2, 37, 64, generator=g) * 4).requires_grad_(True)
    labels = _batch(vocab)
    info = Info(softcap=softcap, logit_scale=scale)

    ref, n_ref = _reference(model, hidden, labels, softcap, scale)
    (g_ref,) = torch.autograd.grad(ref, hidden)
    got, n = loss_sum(model, info, hidden, labels, loss="chunked", chunk=chunk)
    (g_got,) = torch.autograd.grad(got, hidden)
    assert n == n_ref and got.dtype == torch.float32
    assert abs(got.item() - ref.item()) <= TOL * abs(ref.item())
    assert (g_got - g_ref).abs().max() <= TOL * g_ref.abs().max()


def test_liger_falls_back_to_chunked_on_cpu(tiny_tokenizer):
    """memory.loss: liger on a CPU tensor runs the chunked loss (Liger's kernels need CUDA); same value."""
    from rulzllm.model import loss_sum
    from rulzllm.model.loss import liger_usable

    vocab = len(tiny_tokenizer)
    model = tiny_model(vocab)
    hidden = torch.randn(1, 20, 64)
    labels = _batch(vocab, b=1, s=20)
    assert liger_usable(hidden)[0] is False
    a, na = loss_sum(model, Info(), hidden, labels, loss="liger")
    b, nb = loss_sum(model, Info(), hidden, labels, loss="chunked", chunk=1024)
    assert na == nb and torch.equal(a, b)


def test_untrained_sample_gives_zero_and_count_zero(tiny_tokenizer):
    from rulzllm.model import loss_sum

    model = tiny_model(len(tiny_tokenizer))
    hidden = torch.randn(1, 6, 64, requires_grad=True)
    loss, n = loss_sum(model, Info(), hidden, torch.full((1, 6), -100), loss="chunked")
    assert n == 0 and loss.item() == 0.0
    loss.backward()  # still part of the graph


def test_hidden_states_is_the_normed_decoder_output(tiny_tokenizer):
    """hidden_states returns the decoder output after its final norm; loss_sum on it equals HF's own loss (mean)."""
    from rulzllm.model import hidden_states, loss_sum
    from rulzllm.model.loss import decoder_applies_norm

    vocab = len(tiny_tokenizer)
    model = tiny_model(vocab)
    assert decoder_applies_norm(model.model) is True
    ids = torch.randint(0, vocab, (2, 15), generator=torch.Generator().manual_seed(3))
    labels = _batch(vocab, b=2, s=15, seed=4)
    with torch.no_grad():
        h = hidden_states(model, ids)
        out = model(input_ids=ids, labels=labels)
        s, n = loss_sum(model, Info(), h, labels, loss="chunked")
        assert torch.equal(h, model.model(input_ids=ids).last_hidden_state)
    assert abs(s.item() / n - out.loss.item()) <= 1e-5 * out.loss.item()


def test_lm_head_only_lora_on_a_frozen_decoder(tiny_tokenizer):
    """lm_head-only targets: the hidden states carry no gradient, the head's factors do. The loss and the factors'
    gradients equal a plain full computation, and the backward keeps only each chunk's input rows (every chunk is
    checkpointed), never a [rows, vocab] logits tensor."""
    from rulzllm.model import inject_lora, loss_sum

    from test_model_common import lora_cfg, randomize

    vocab, chunk = len(tiny_tokenizer), 8
    model = tiny_model(vocab)
    ls = inject_lora(model, lora_cfg(targets=["lm_head"]), Info())
    randomize(ls, seed=6)
    head = ls.layers["lm_head"]
    hidden = torch.randn(2, 37, 64, generator=torch.Generator().manual_seed(2))  # no grad: frozen decoder
    labels = _batch(vocab)

    packed = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: packed.append(tuple(t.shape)) or t, lambda t: t):
        got, n = loss_sum(model, Info(), hidden, labels, loss="chunked", chunk=chunk)
    ga, gb = torch.autograd.grad(got, [head.lora_A, head.lora_B])
    ref, n_ref = _reference(model, hidden, labels)  # model.lm_head is the LoRA-wrapped head: full logits at once
    ra, rb = torch.autograd.grad(ref, [head.lora_A, head.lora_B])
    assert n == n_ref and abs(got.item() - ref.item()) <= TOL * abs(ref.item())
    assert (ga - ra).abs().max() <= TOL * ra.abs().max() and (gb - rb).abs().max() <= TOL * rb.abs().max()
    assert packed and max(int(torch.Size(s).numel()) for s in packed) <= chunk * 64, packed
    assert not any(vocab in s for s in packed)


def test_adapted_head_never_goes_to_liger(tiny_tokenizer, monkeypatch):
    """With an lm_head LoRA the loss never hands Liger a merged weight: it takes the chunked path, even where Liger
    could run (Liger is faked as usable here)."""
    import importlib

    from rulzllm.model import inject_lora

    from test_model_common import lora_cfg, randomize

    L = importlib.import_module("rulzllm.model.loss")
    calls = []
    monkeypatch.setattr(L, "liger_usable", lambda h: (True, "ok"))
    monkeypatch.setattr(L, "liger_ce_sum", lambda *a, **k: calls.append(1) or torch.zeros(()))
    vocab = len(tiny_tokenizer)
    model = tiny_model(vocab)
    hidden, labels = torch.randn(1, 12, 64), _batch(vocab, b=1, s=12)
    L.loss_sum(model, Info(), hidden, labels, loss="liger")
    assert calls == [1]  # a plain head goes to Liger
    ls = inject_lora(model, lora_cfg(targets=["lm_head", "q_proj"]), Info())
    randomize(ls, seed=1)
    got, _ = L.loss_sum(model, Info(), hidden, labels, loss="liger")
    assert calls == [1]
    ref, _ = _reference(model, hidden, labels)
    assert abs(got.item() - ref.item()) <= TOL * abs(ref.item())


def test_lm_head_lora_goes_through_the_loss(tiny_tokenizer):
    """An lm_head adapter (untied models) changes the loss in the chunked path, as in the model's own logits."""
    from rulzllm.model import inject_lora, loss_sum

    from test_model_common import lora_cfg, randomize

    vocab = len(tiny_tokenizer)
    model = tiny_model(vocab)
    hidden = torch.randn(1, 12, 64)
    labels = _batch(vocab, b=1, s=12)
    before, _ = loss_sum(model, Info(), hidden, labels, loss="chunked")
    ls = inject_lora(model, lora_cfg(targets=["lm_head"]), Info())
    randomize(ls, seed=2)
    after, _ = loss_sum(model, Info(), hidden, labels, loss="chunked")
    ref, _ = _reference(model, hidden, labels)  # model.lm_head is the LoRA-wrapped head now
    assert abs(after.item() - before.item()) > 1e-3
    assert abs(after.item() - ref.item()) <= TOL * abs(ref.item())
