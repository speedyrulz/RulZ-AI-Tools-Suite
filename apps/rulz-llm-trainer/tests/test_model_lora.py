"""rulzllm.model.lora: injection rules, the LoraLinear math on fp32 / bf16 / int8 bases, raw_state / load_raw."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from test_model_common import (DENSE, LOG, Info, load_tiny, logits, lora_cfg, maxdiff, model_dir, randomize,  # noqa: F401
                               sample_ids, tiny_model)


def _info(model):
    from rulzllm.model.seam import tied_embeddings

    return Info(tied=tied_embeddings(model))


def test_all_linear_wraps_every_decoder_linear(model_dir):
    from rulzllm.model import LoraLinear, inject_lora

    loaded = load_tiny(model_dir, "bf16")
    ls = inject_lora(loaded.model, lora_cfg(), loaded.info)
    assert len(ls.layers) == 7 * 2
    assert all(n.startswith("model.layers.") and n.rsplit(".", 1)[-1] in DENSE for n in ls.layers)
    assert all(isinstance(m, LoraLinear) for m in ls.layers.values())
    assert type(loaded.model.lm_head) is nn.Linear  # never the head unless listed
    trainable = [p for p in loaded.model.parameters() if p.requires_grad]
    assert len(trainable) == 2 * len(ls.layers) and all(p.dtype == torch.float32 for p in trainable)
    assert {id(p) for p in trainable} == {id(p) for p in ls.parameters()}
    assert ls.peft_exclude == []  # nothing outside the decoder layers carries these names
    assert all(s == 16.0 / 8 for s in ls.scales().values())


def test_targets_list_exclude_and_rslora_scale(model_dir):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir, "bf16")
    ls = inject_lora(loaded.model, lora_cfg(targets=["q_proj", "v_proj"], exclude=["layers.1.self_attn.v_proj"],
                                            rank=4, alpha=8.0, rslora=True), loaded.info)
    assert list(ls.layers) == ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj",
                               "model.layers.1.self_attn.q_proj"]
    assert ls.scale("model.layers.0.self_attn.q_proj") == 8.0 / 2  # alpha / sqrt(rank)
    assert ls.peft_exclude == ["model.layers.1.self_attn.v_proj"]  # PEFT's suffix match would take it: excluded


def test_a_target_that_matches_nothing_is_refused(model_dir):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir, "bf16")
    with pytest.raises(ValueError, match="q_prj"):
        inject_lora(loaded.model, lora_cfg(targets=["q_prj"]), loaded.info)
    with pytest.raises(ValueError, match="layers.7.mlp"):
        inject_lora(loaded.model, lora_cfg(exclude=["layers.7.mlp.up_proj"]), loaded.info)
    assert not any(p.requires_grad for p in loaded.model.parameters())  # refused before anything was wrapped


def test_tied_model_refuses_head_and_embedding_targets(tiny_tokenizer):
    from rulzllm.model import inject_lora

    m = tiny_model(len(tiny_tokenizer), tie_word_embeddings=True)
    for extra in ("lm_head", "embed_tokens"):
        with pytest.raises(ValueError, match="tied"):
            inject_lora(m, lora_cfg(targets=["all-linear", extra]), _info(m))
    untied = tiny_model(len(tiny_tokenizer))
    ls = inject_lora(untied, lora_cfg(targets=["all-linear", "lm_head", "embed_tokens"]), _info(untied))
    assert {"lm_head", "model.embed_tokens"} <= set(ls.layers)


def test_moe_routers_are_never_adapted(tiny_tokenizer):
    """Gemma 4's layers.N.router.proj and Qwen3.6's mlp.shared_expert_gate are routing Linears: all-linear skips
    them, a target list naming them is refused. Their neighbours (the dense MLP, the shared expert, linear attention)
    are adapted."""
    from rulzllm.model import inject_lora
    from rulzllm.model.lora import routing_modules

    from test_model_common import tiny_gemma4_moe, tiny_qwen36

    vocab = len(tiny_tokenizer)
    gemma = tiny_gemma4_moe(vocab)
    assert routing_modules(gemma) == {"model.layers.0.router.proj", "model.layers.1.router.proj"}
    ls = inject_lora(gemma, lora_cfg(), _info(gemma))
    assert not any("router" in n for n in ls.layers)
    assert {"model.layers.0.mlp.gate_proj", "model.layers.1.self_attn.q_proj"} <= set(ls.layers)
    with pytest.raises(ValueError, match="router"):
        inject_lora(tiny_gemma4_moe(vocab), lora_cfg(targets=["proj"]), _info(gemma))

    qwen = tiny_qwen36(vocab, moe=True)
    assert routing_modules(qwen) == {f"model.layers.{i}.mlp.shared_expert_gate" for i in range(4)}
    ls = inject_lora(qwen, lora_cfg(), _info(qwen))
    assert not any(n.endswith("shared_expert_gate") for n in ls.layers)
    assert {"model.layers.0.mlp.shared_expert.gate_proj", "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.3.self_attn.q_proj"} <= set(ls.layers)
    with pytest.raises(ValueError, match="shared_expert_gate"):
        inject_lora(tiny_qwen36(vocab, moe=True), lora_cfg(targets=["q_proj", "shared_expert_gate"]), _info(qwen))
    assert routing_modules(tiny_qwen36(vocab, moe=False)) == set()


def test_lora_starts_as_identity_and_trains(model_dir, tiny_tokenizer):
    """B = 0 at init: the model's outputs are unchanged; one backward gives B a gradient."""
    from rulzllm.model import hidden_states, inject_lora, loss_sum

    loaded = load_tiny(model_dir, "int8")
    m = loaded.model
    ids = sample_ids(len(tiny_tokenizer), n=20, batch=1)
    before = logits(m, ids)
    ls = inject_lora(m, lora_cfg(), loaded.info)
    assert maxdiff(before, logits(m, ids)) == 0.0
    m.train()
    loss, n = loss_sum(m, loaded.info, hidden_states(m, ids), ids, loss="chunked")
    (loss / n).backward()
    assert n == 19
    assert all(lyr.lora_B.grad is not None and lyr.lora_B.grad.abs().max() > 0 for lyr in ls.layers.values())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forward_sums_in_fp32_and_rounds_once(dtype):
    """PEFT's order: base(x) (in the base dtype) + fp32 LoRA part, summed in fp32, one rounding."""
    from rulzllm.model.lora import LoraLinear

    torch.manual_seed(0)
    base = nn.Linear(32, 48, bias=True).to(dtype)
    w = LoraLinear(base, 4, 8.0)
    with torch.no_grad():
        w.lora_B.normal_()
    x = torch.randn(3, 5, 32).to(dtype)
    want = (base(x).float() + (x.float() @ w.lora_A.t() @ w.lora_B.t()) * 2.0).to(dtype)
    got = w(x)
    assert got.dtype == dtype and torch.equal(got, want)
    assert w.lora_A.dtype == torch.float32 and w.lora_A.device == base.weight.device


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lora_backward_matches_autograd_and_keeps_no_fp32_copy(dtype):
    """The LoRA delta's own backward gives plain autograd's gradients (same fp32 matmuls) and saves the input in its
    own dtype: no fp32 copy of a [tokens, in] input is kept for the backward."""
    from rulzllm.model.lora import LoraLinear

    torch.manual_seed(1)
    base = nn.Linear(32, 48, bias=False).to(dtype).requires_grad_(False)
    w = LoraLinear(base, 4, 8.0)
    with torch.no_grad():
        w.lora_B.normal_()
    x = torch.randn(2, 7, 32).to(dtype).requires_grad_(True)
    g_out = torch.randn(2, 7, 48).to(dtype)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((t.dtype, tuple(t.shape))) or t, lambda t: t):
        y = w(x)
    (y * g_out).sum().backward()
    ours = (x.grad.clone(), w.lora_A.grad.clone(), w.lora_B.grad.clone())
    if dtype != torch.float32:
        assert (torch.float32, (2, 7, 32)) not in saved and (dtype, (2, 7, 32)) in saved

    x.grad = w.lora_A.grad = w.lora_B.grad = None
    xa = x.to(torch.float32)  # PEFT's graph, plain autograd
    ref = (base(x) + nn.functional.linear(nn.functional.linear(xa, w.lora_A), w.lora_B) * w.scale).to(dtype)
    assert torch.equal(ref, y)
    (ref * g_out).sum().backward()
    for got, want in zip(ours, (x.grad, w.lora_A.grad, w.lora_B.grad)):
        assert got.dtype == want.dtype
        assert (got.float() - want.float()).abs().max() <= 1e-6 * want.float().abs().max()


def test_factors_go_to_the_run_device_for_a_ram_resident_layer():
    """A block-swapped layer's frozen weights rest on the CPU while the model runs on a GPU: its factors belong on the
    run device. (Checked with the device chooser; a real GPU is not used in tests.)"""
    from rulzllm.model.lora import factor_device

    base = nn.Linear(8, 8)
    assert factor_device(base, torch.device("cuda:0")) == torch.device("cuda:0")
    assert factor_device(base, torch.device("cpu")) == torch.device("cpu")


def test_raw_state_load_raw_exact_inverse(model_dir):
    from rulzllm.model import inject_lora

    a = load_tiny(model_dir, "bf16")
    la = inject_lora(a.model, lora_cfg(rslora=True), a.info)
    randomize(la, seed=3)
    raw = la.raw_state()
    assert all(t.device.type == "cpu" and t.dtype == torch.float32 for t in raw.values())
    assert list(raw) == [n for n, _ in la.named_parameters()]

    torch.manual_seed(123)  # different init
    b = load_tiny(model_dir, "bf16")
    lb = inject_lora(b.model, lora_cfg(rslora=True), b.info)
    ids_before = [id(p) for p in lb.parameters()]
    lb.load_raw(raw)
    assert [id(p) for p in lb.parameters()] == ids_before  # in place: an optimizer built on them stays valid
    back = lb.raw_state()
    assert raw.keys() == back.keys() and all(torch.equal(raw[k], back[k]) for k in raw)
    ids = torch.tensor([[4, 8, 15, 16, 23, 42]])
    assert maxdiff(logits(a.model, ids), logits(b.model, ids)) == 0.0

    raw_copy = dict(raw)
    raw_copy.pop(next(iter(raw_copy)))
    with pytest.raises(ValueError, match="missing"):
        lb.load_raw(raw_copy)
    bad = dict(raw)
    k = next(iter(bad))
    bad[k] = bad[k][:1]
    with pytest.raises(ValueError, match="shape"):
        lb.load_raw(bad)


def test_raw_state_is_a_copy(model_dir):
    from rulzllm.model import inject_lora

    a = load_tiny(model_dir, "bf16")
    la = inject_lora(a.model, lora_cfg(), a.info)
    raw = la.raw_state()
    first = next(iter(la.layers.values()))
    with torch.no_grad():
        first.lora_A.add_(1.0)
    assert not torch.equal(raw[next(iter(raw))], first.lora_A.detach())
