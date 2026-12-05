"""rulzllm.multi.split and the split parts of rulzllm.model (kept layers per card, placement by layer range): on the
CPU, two "cards" that are both the CPU (the hooks run, nothing really moves; a cloning transform proves every tensor
is replaced), or "meta" standing in for a second card where only placement is checked. fp32 tiny models; no GPU."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from rulzllm.model import inject_lora
from rulzllm.model.loss import hidden_states, loss_sum
from rulzllm.model.memory import (apply_memory, calibrate_cards, card_kept_blocks, set_card_kept_blocks,
                                  set_kept_blocks, shrink_kept_blocks)
from rulzllm.multi import split as msplit
from test_model_common import lora_cfg, memory_cfg, randomize, tiny_model

CPU2 = [torch.device("cpu"), torch.device("cpu")]
INFO = SimpleNamespace(tied=False, softcap=None, logit_scale=1.0, vocab=None, base_format="bf16")


@pytest.fixture(autouse=True)
def _cpu_only():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    assert not torch.cuda.is_available()


def _prepared(vocab: int, layer_cards: list[int] | None, *, layers: int = 4, tied: bool = False, **memory):
    """A tiny Qwen3 with LoRA (random factors) and the memory settings; `layer_cards` makes it a split model."""
    model = tiny_model(vocab, num_hidden_layers=layers, tie_word_embeddings=tied)
    info = SimpleNamespace(**{**vars(INFO), "tied": tied, "vocab": vocab})
    lora = inject_lora(model, lora_cfg(rank=4, alpha=8), info)
    randomize(lora, seed=5)
    mem = apply_memory(model, memory_cfg(activation_offload=False, **memory), info, layer_cards=layer_cards)
    return model, lora, mem, info


def _step(model, info, ids) -> torch.Tensor:
    loss, n = loss_sum(model, info, hidden_states(model, ids, None), ids)
    (loss / n).backward()
    return loss.detach()


def _grads(lora) -> dict:
    return {k: p.grad.detach().clone() for k, p in lora.named_parameters()}


# ------------------------------------------------------------------------------------------------ moving tensors
def test_mover_replaces_every_tensor_a_layer_receives(tiny_tokenizer):
    """With a transform that copies, every tensor a layer (or the tail) receives, positional or keyword, in the
    training forward and under no_grad, is one the mover handed to that layer's card; each keyword tensor is copied
    once per card per forward, not once per layer; the gradients are the unsplit model's exactly."""
    vocab = len(tiny_tokenizer)
    ids = torch.randint(0, vocab, (1, 40), generator=torch.Generator().manual_seed(2))
    ref, ref_lora, _, info = _prepared(vocab, None)
    loss0 = _step(ref, info, ids)
    g0 = _grads(ref_lora)

    cards = [0, 0, 1, 1]
    model, lora, mem, info = _prepared(vocab, cards)
    calls = []

    def clone(t, dev):
        calls.append(t)
        return t.clone()

    kw_ids: dict[int, set] = {0: set(), 1: set()}  # the original keyword tensors each card's modules receive
    pos_count = [0]

    def before(card):
        def hook(module, args, kwargs):
            kw_ids[card].update(id(t) for _, t in msplit.tensors(kwargs))
            pos_count[0] += len(msplit.tensors(args))
        return hook

    for i, layer in enumerate(mem.seam.layers):  # registered before the mover's hooks: they see the originals
        layer.register_forward_pre_hook(before(cards[i]), with_kwargs=True)
    mover = msplit.DeviceMover(model, CPU2, cards, transform=clone).install()
    tail = mover.tail_modules()
    assert [n for n, _ in tail] == ["norm", "lm_head"]
    for _, mod in tail:
        mod.register_forward_pre_hook(before(0), with_kwargs=True)
    stray, checked = [], []

    def after(card, name):
        def hook(module, args, kwargs):  # registered after the mover's: sees what the forward gets
            for path, t in msplit.tensors(args, "args") + msplit.tensors(kwargs, "kwargs"):
                checked.append(path)
                if not mover.is_ours(t, card):
                    stray.append((name, path, list(t.shape)))
        return hook

    for i, layer in enumerate(mem.seam.layers):
        layer.register_forward_pre_hook(after(cards[i], f"layer{i}"), with_kwargs=True)
    for name, mod in tail:
        mod.register_forward_pre_hook(after(0, name), with_kwargs=True)

    loss1 = _step(model, info, ids)
    assert stray == [] and any("position_embeddings" in p for p in checked)
    assert mem.seam.runs == {i: 2 for i in range(4)}  # still checkpointed: forward + recomputation
    assert torch.equal(loss0, loss1)
    g1 = _grads(lora)
    for k in g0:
        assert torch.equal(g0[k], g1[k]), k
    # keyword tensors once per card per forward; positional ones (hidden states) every call
    assert len(calls) == pos_count[0] + len(kw_ids[0]) + len(kw_ids[1])
    assert len(calls) < pos_count[0] + 4 * len(kw_ids[0])  # (not once per layer)
    assert mover.cache == {}  # cleared at the forward's end: nothing kept alive between forwards

    calls.clear()
    with torch.no_grad():  # the held-out path: plain forwards, the same hooks
        hidden_states(model, ids, None)
    assert stray == [] and calls

    mover.remove()
    calls.clear()
    hidden_states(model, ids, None)
    assert calls == []


def test_mover_hands_on_mappings_as_new_ones(tiny_tokenizer):
    """A mapping a layer receives is handed on as a NEW mapping of the same type holding the moved tensors: the
    caller's (which another card's checkpointed layer may hold for its recomputation) is never changed. Keyword
    tensors are copied once per card per forward, except one that needs a gradient: never cached."""
    from collections import UserDict

    model, _, mem, _ = _prepared(len(tiny_tokenizer), [0, 0, 1, 1])
    calls = []

    def clone(t, dev):
        calls.append(t)
        return t.clone()

    mover = msplit.DeviceMover(model, CPU2, [0, 0, 1, 1], transform=clone)
    x, k = torch.ones(2, 3), torch.zeros(4)
    d = UserDict({"k": k, "n": 3})
    args, kwargs = mover._pre(1, mem.seam.layers[2], (x,), {"kv": d})
    new = kwargs["kv"]
    assert new is not d and type(new) is UserDict and d["k"] is k  # the caller's mapping as it was
    assert new["k"] is not k and torch.equal(new["k"], k) and new["n"] == 3 and mover.is_ours(new["k"], 1)
    assert mover.is_ours(args[0], 1) and args[0] is not x and len(calls) == 2
    again = mover._pre(1, mem.seam.layers[3], (args[0],), {"kv": d})[1]["kv"]  # the next layer on that card
    assert again["k"] is new["k"] and len(calls) == 2  # (k cached per card; layer 3's input is card 1's already)
    other = mover._pre(0, mem.seam.layers[0], (x,), {"kv": d})[1]["kv"]  # another card: its own copy
    assert other["k"] is not new["k"] and mover.is_ours(other["k"], 0) and d["k"] is k

    g = torch.ones(3, requires_grad=True) * 2  # a graph tensor passed as a keyword
    calls.clear()
    mover._pre(1, mem.seam.layers[2], (), {"g": g})
    mover._pre(1, mem.seam.layers[3], (), {"g": g})
    assert len(calls) == 2 and not any(key[0] == id(g) for key in mover.cache)  # moved each time, never cached


def test_unindexed_cuda_is_the_current_card(tiny_tokenizer, monkeypatch):
    """"cuda" without a number is the current card (cuda:N), in the mover and in the placement plan."""
    from rulzllm.model.load import norm_device, placement

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert norm_device("cuda") == torch.device("cuda", 1) and norm_device("cpu") == torch.device("cpu")
    assert norm_device(torch.device("cuda", 0)) == torch.device("cuda", 0)
    model = tiny_model(len(tiny_tokenizer), num_hidden_layers=4)
    mover = msplit.DeviceMover(model, ["cuda", "cpu"], [0, 0, 1, 1])
    assert mover.devices == [torch.device("cuda", 1), torch.device("cpu")]
    plan = placement(model, "cuda", ["cuda", "cuda", "cpu", "cpu"])
    assert plan["model.embed_tokens"] == plan["model.layers.0"] == torch.device("cuda", 1)
    assert plan["model.layers.3"] == torch.device("cpu")


def test_mover_clears_after_an_aborted_forward(tiny_tokenizer):
    vocab = len(tiny_tokenizer)
    model, _, mem, _ = _prepared(vocab, [0, 0, 1, 1])
    mover = msplit.DeviceMover(model, CPU2, [0, 0, 1, 1]).install()

    def boom(module, args, kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    h = mem.seam.layers[3].register_forward_pre_hook(boom, with_kwargs=True)
    with pytest.raises(torch.OutOfMemoryError):
        hidden_states(model, torch.randint(0, vocab, (1, 16)), None)
    assert mover.cache == {}  # the decoder's forward hook ran anyway (always_call)
    h.remove()


def test_tied_head_stays_on_the_primary(tiny_tokenizer):
    vocab = len(tiny_tokenizer)
    model, _, _, _ = _prepared(vocab, [0, 0, 1, 1], tied=True)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    with pytest.raises(msplit.SplitRefused, match="tied to the input embedding"):
        msplit.DeviceMover(model, CPU2, [0, 0, 1, 1], tail_card=1).install()
    msplit.DeviceMover(model, CPU2, [0, 0, 1, 1]).install().remove()  # the primary: fine

    with pytest.raises(ValueError, match="layer 2 is on cpu, its card is meta"):  # placement went wrong
        msplit.DeviceMover(model, [torch.device("cpu"), torch.device("meta")], [0, 0, 1, 1]).install()


def test_place_by_layer_range_and_factors_follow(tiny_tokenizer):
    """load's placement for a split model ("meta" stands in for the second card; a CPU tensor cannot be moved there
    in place, so the plan is checked and the layers are moved with Module.to): each layer on its card, everything
    else on the primary (a tied head stays one Parameter with its embedding), LoRA factors on their layer's card."""
    from rulzllm.model.load import place, placement

    vocab = len(tiny_tokenizer)
    for tied in (False, True):
        model = tiny_model(vocab, num_hidden_layers=4, tie_word_embeddings=tied)
        plan = placement(model, torch.device("cpu"), ["cpu", "cpu", "meta", "meta"])
        for name, dev in plan.items():
            want = "meta" if name.startswith(("model.layers.2", "model.layers.3")) else "cpu"
            assert dev.type == want, name
        assert plan["model.embed_tokens"].type == plan["lm_head"].type == plan["model.norm"].type == "cpu"
        assert plan["model.rotary_emb"].type == "cpu" and plan["model.layers"].type == "cpu"
        place(model, torch.device("cpu"), layer_devices=["cpu"] * 4)  # (the real move: CPU to CPU here)
        for i in (2, 3):
            model.model.layers[i].to("meta")
        if tied:
            assert model.lm_head.weight is model.model.embed_tokens.weight
        lora = inject_lora(model, lora_cfg(rank=4, alpha=8), SimpleNamespace(tied=tied))
        for name, p in lora.named_parameters():
            want = "meta" if name.startswith(("model.layers.2.", "model.layers.3.")) else "cpu"
            assert p.device.type == want, name
    with pytest.raises(ValueError, match="block_swap"):
        place(tiny_model(vocab, num_hidden_layers=4), torch.device("cpu"), layer_devices=["cpu"] * 4, block_swap=1)
    with pytest.raises(ValueError, match="3 devices for 4"):
        place(tiny_model(vocab, num_hidden_layers=4), torch.device("cpu"), layer_devices=["cpu"] * 3)


# ------------------------------------------------------------------------------------------------ kept layers per card
def test_kept_layers_are_counted_per_card(tiny_tokenizer):
    """Each card keeps the last n of ITS range: [2, 1] on layers 0-2 / 3-5 keeps 1, 2 and 5; the kept layers run once
    per step, the others twice (checkpointed); a keep_blocks number applies to every card; shrinking halves one card's
    count, or every card's that keeps some."""
    vocab = len(tiny_tokenizer)
    cards = [0, 0, 0, 1, 1, 1]
    model, lora, mem, info = _prepared(vocab, cards, layers=6, keep_blocks=2)
    assert mem.kept_cards == [2, 2] and mem.kept == 4  # (keep_blocks 2: on every card)
    assert [i for i, b in enumerate(mem.seam.layers) if b.keep_activations] == [1, 2, 4, 5]
    assert set_card_kept_blocks(mem, 1, 1) == 1
    assert mem.kept_cards == [2, 1] and card_kept_blocks(mem, 0) == 2 and card_kept_blocks(mem, 1) == 1
    assert [i for i, b in enumerate(mem.seam.layers) if b.keep_activations] == [1, 2, 5]
    mem.seam.reset_counts()
    ids = torch.randint(0, vocab, (1, 24), generator=torch.Generator().manual_seed(1))
    _step(model, info, ids)
    assert mem.seam.runs == {0: 2, 1: 1, 2: 1, 3: 2, 4: 2, 5: 1}

    assert set_card_kept_blocks(mem, 0, 9) == 3  # at most the card's own layers
    assert shrink_kept_blocks(mem, 0) and mem.kept_cards == [1, 1]
    assert shrink_kept_blocks(mem) and mem.kept_cards == [0, 0]  # every card that keeps some
    assert not shrink_kept_blocks(mem) and not shrink_kept_blocks(mem, 1)
    assert set_kept_blocks(mem, 1) == 2 and mem.kept_cards == [1, 1]
    assert calibrate_cards(model, 64, CPU2, state=mem) == [None, None]  # (CUDA only)

    one, _, mem1, _ = _prepared(vocab, None, layers=6, keep_blocks=2)
    assert mem1.layer_cards is None and card_kept_blocks(mem1, 0) == 2 and calibrate_cards(one, 64, ["cpu"]) == [None]
    with pytest.raises(ValueError, match="block_swap"):
        _prepared(vocab, cards, layers=6, block_swap=1)


# ------------------------------------------------------------------------------------------------ which card ran out
def test_which_card_ran_out():
    class Named(RuntimeError):
        cards = [1]

    assert msplit.out_of_memory_cards(Named("out of memory"), [0, 0], [3, 0], [0, 1]) == [1]  # the error says
    plain = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of "
                                   "15.47 GiB of which 10.00 MiB is free.")
    assert msplit.out_of_memory_cards(plain, [0, 4], [0, 5], [0, 1]) == [1]  # the allocator's count rose there
    assert msplit.out_of_memory_cards(plain, [0, 0], [0, 0], [0, 1]) == [0]  # else the message's "GPU 0"
    assert msplit.out_of_memory_cards(plain, [0, 0], [0, 0], [1, 0]) == [1]  # (ordinal 0 is card position 1)
    assert msplit.out_of_memory_cards(plain, [0, 0], [0, 0], [None, None]) == []  # not known
    assert msplit.cards_named("GPU 12 has", [1, 12]) == [1] and msplit.cards_named("no card", [0, 1]) == []


def test_a_verify_round_fails_only_a_searching_card_that_ran_out():
    """Card 0's count is settled, card 1's is being searched: an out-of-memory error on card 0, or on no known card,
    leaves card 1 undetermined (tried again), never failed; one on card 1 fails it; without one each card is judged
    by its own figures."""
    gib = 1024 ** 3
    stats = {0: (14 * gib, 0, 15 * gib, 1), 1: (10 * gib, 0, 15 * gib, 0)}
    assert msplit.verify_round_outcomes([1], stats, [0]) == {1: None}
    assert msplit.verify_round_outcomes([1], stats, []) == {1: None}
    assert msplit.verify_round_outcomes([1], stats, [1]) == {1: False}
    assert msplit.verify_round_outcomes([0, 1], stats, [0]) == {0: False, 1: None}
    assert msplit.verify_round_outcomes([0, 1], stats, None) == {0: True, 1: True}
    tight = {0: (14.9 * gib, 0, 15 * gib, 0), 1: (10 * gib, 2, 15 * gib, 0)}  # no margin / allocator retries
    assert msplit.verify_round_outcomes([0, 1], tight, None) == {0: False, 1: False}


def test_calibration_marks_after_one_card_ran_out():
    """calibrate_cards' bookkeeping when card 1 ran out in the pass at 3 kept: card 1 gets oom_at 3; card 0 gets
    cut_at only for a count it had not completed (a card with one candidate layer, measured at 1, keeps its full
    answer: per_block 0.0, not "unknown")."""
    from rulzllm.model.memory import _figures, oom_marks

    gib = 1024 ** 3
    reserved = [{1: 5 * gib}, {1: 6 * gib}]
    assert oom_marks([1, 3], reserved, [1]) == ([None, 3], [None, None])  # card 0: one candidate, 1 done already
    assert oom_marks([3, 3], reserved, [1]) == ([None, 3], [3, None])  # card 0's 3 was not measured
    assert oom_marks([1, 1], [{}, {}], [0, 1]) == ([1, 1], [None, None])
    one = _figures(512, 1, reserved[0], {1: gib}, None, 16 * gib, None)
    assert one["per_block"] == 0.0 and one["peak_one"] == 5 * gib and "cut_at" not in one
    cut = _figures(512, 4, reserved[0], {1: gib}, None, 16 * gib, 3)
    assert cut["per_block"] is None and cut["cut_at"] == 3


# ------------------------------------------------------------------------------------------------ the assignment
QWEN_TINY = {"model_type": "qwen3", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 600,
             "tie_word_embeddings": False}


def test_assignment_for(tiny_tokenizer):
    from test_train_support import make_cfg

    cfg = make_cfg("job", "model", "data.jsonl", gpus={"mode": "split", "devices": [0, 1]})
    res = msplit.assignment_for(cfg, QWEN_TINY, [None, None], context_gb=0.0)
    a = res["assignment"]
    assert len(a) == 4 and a[0] == 0 and a[-1] == 1 and a == sorted(a) and res["fits"]
    assert res["ranges"] == ["0-1", "2-3"]  # equal free memory, tiny weights: an even cut
    planned = make_cfg("job", "model", "data.jsonl", gpus={"mode": "split", "devices": [3, 1],
                                                          "split_plan": "cuda:3=0;cuda:1=1-3"})
    assert msplit.assignment_for(planned, QWEN_TINY, [None, None], context_gb=0.0)["assignment"] == [0, 1, 1, 1]
    bad = make_cfg("job", "model", "data.jsonl", gpus={"mode": "split", "devices": [0, 1],
                                                      "split_plan": "cuda:0=0-1;cuda:1=1-3"})
    with pytest.raises(msplit.SplitRefused, match="layer 1 twice"):
        msplit.assignment_for(bad, QWEN_TINY, [None, None], context_gb=0.0)
    shared = {"model_type": "gemma4", "text_config": {**QWEN_TINY, "num_kv_shared_layers": 2}}
    assert msplit.kv_shared_layers(shared) == 2 and msplit.kv_shared_layers(QWEN_TINY) == 0
    assert msplit.kv_shared_layers(SimpleNamespace(num_kv_shared_layers=3)) == 3
    with pytest.raises(msplit.SplitRefused, match="KV-shared"):
        msplit.assignment_for(cfg, shared, [None, None], context_gb=0.0)
