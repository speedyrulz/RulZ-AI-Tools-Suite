import copy
import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch
from torch import nn

from tc_contract import (IGNORE, Seq, assign_by_tokens, count_loss_tokens, make_seq, pad_batch, predicted_seconds,
                       summed_token_loss, trainable_grads, two_copies_step)

VOCAB = 64


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) * 0.1)
        self.b = nn.Parameter(torch.randn(base.out_features, r) * 0.1)  # nonzero so both factors get gradient
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def tiny_lm():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
                      attention_dropout=0.0)
    cfg._attn_implementation = "eager"
    m = LlamaForCausalLM(cfg).float().eval()  # eval: no dropout anywhere
    for p in m.parameters():
        p.requires_grad_(False)
    for layer in m.model.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj)
    return m


def random_seq(rng, n, prompt=3):
    ids = [rng.randrange(1, VOCAB) for _ in range(n)]
    labels = [IGNORE] * prompt + ids[prompt:]
    if n > 8:  # a masked hole in the middle, like a tool result in an RE session
        for k in range(5, 8):
            labels[k] = IGNORE
    return make_seq(ids, labels)


@pytest.fixture(scope="module")
def seqs():
    rng = random.Random(1)
    return [random_seq(rng, n) for n in (60, 9, 12, 7, 25, 31)]


def reference_grads(seqs):
    m = tiny_lm()
    ids, mask, lab = pad_batch(seqs)
    n = count_loss_tokens(lab)
    loss = summed_token_loss(m(input_ids=ids, attention_mask=mask).logits, lab) / n
    loss.backward()
    return {k: v.clone() for k, v in trainable_grads(m).items()}


def copies():
    primary = tiny_lm()
    return [primary, copy.deepcopy(primary)]


def rel_err(a, b):
    num = sum(float((a[k] - b[k]).norm() ** 2) for k in a) ** 0.5
    den = sum(float(b[k].norm() ** 2) for k in b) ** 0.5
    return num / den


UNEVEN = [[0, 1, 2, 3], [4, 5]]  # 1 long + 3 short vs 2 medium: 88 tokens vs 56, different loss-token counts
TOL = 1e-5


def test_uneven_two_copies_equal_single_device(seqs):
    ref = reference_grads(seqs)
    ms = copies()
    n = two_copies_step(ms, seqs, UNEVEN)
    assert n == sum(s.loss_tokens for s in seqs)
    assert all(g is not None for g in trainable_grads(ms[0]).values())
    assert rel_err(trainable_grads(ms[0]), ref) < TOL
    assert all(p.grad is None for p in ms[1].parameters())  # replica grads were consumed


def test_gradient_accumulation_two_microsteps_per_card(seqs):
    ref = reference_grads(seqs)
    ms = copies()
    two_copies_step(ms, seqs, [[0, 1, 2, 3], [4, 5]], micro=2)  # card 0: 2 micro-steps, card 1: 1
    assert rel_err(trainable_grads(ms[0]), ref) < TOL
    ms = copies()
    two_copies_step(ms, seqs, [[0, 1, 2, 3], [4, 5]], micro=1)  # one sequence per micro-step
    assert rel_err(trainable_grads(ms[0]), ref) < TOL


def test_card_with_nothing_still_correct(seqs):
    ref = reference_grads(seqs)
    ms = copies()
    two_copies_step(ms, seqs, [list(range(6)), []])
    assert rel_err(trainable_grads(ms[0]), ref) < TOL


def test_masked_tokens_never_count(seqs):
    s = seqs[0]
    ids, mask, lab = pad_batch([s])
    assert count_loss_tokens(lab) == s.loss_tokens
    assert s.loss_tokens < s.tokens - 1
    # changing a masked token's TARGET must not change the loss
    m = tiny_lm()
    logits = m(input_ids=ids, attention_mask=mask).logits
    l1 = summed_token_loss(logits, lab)
    lab2 = lab.clone()
    lab2[0, 0] = IGNORE
    lab2[0, 6] = IGNORE
    assert torch.equal(l1, summed_token_loss(logits, lab2))


@pytest.mark.parametrize("mode", ["mean", "card_norm_sum", "card_norm_mean"])
def test_wrong_contracts_fail(seqs, mode):
    ref = reference_grads(seqs)
    ms = copies()
    kw = {"mean": dict(reduce="mean"), "card_norm_sum": dict(normaliser="card"),
          "card_norm_mean": dict(normaliser="card", reduce="mean")}[mode]
    two_copies_step(ms, seqs, UNEVEN, **kw)
    assert rel_err(trainable_grads(ms[0]), ref) > 0.05  # clearly wrong, not a rounding difference


def test_per_card_norm_would_pass_if_shares_were_equal():
    # sanity of the negative test: with identical loss-token counts on both cards, "card" normalisation + mean
    # reduce is equivalent, so the failure above comes from the uneven shares and not from a bug in the harness.
    rng = random.Random(3)
    base = [random_seq(rng, 20) for _ in range(2)]
    ref = reference_grads(base)
    ms = copies()
    two_copies_step(ms, base, [[0], [1]], normaliser="card", reduce="mean")
    assert rel_err(trainable_grads(ms[0]), ref) < TOL


# ---------------------------------------------------------------- assign_by_tokens


def mk(tokens):
    return [Seq(tokens=t, loss_tokens=t // 2) for t in tokens]


def test_faster_card_gets_more_tokens():
    ss = mk([10, 20, 30, 40, 50, 60, 70, 80])
    a = assign_by_tokens(ss, [1.0, 3.0])
    tok = [sum(ss[i].tokens for i in x) for x in a]
    assert tok[1] > tok[0]
    assert sorted(i for x in a for i in x) == list(range(8))  # every sequence exactly once, none split
    assert abs(tok[1] / tok[0] - 3.0) < 0.6


def test_equal_speeds_roughly_equal():
    ss = mk([13, 61, 40, 22, 33, 28, 51, 17])
    a = assign_by_tokens(ss, [2.0, 2.0])
    tok = [sum(ss[i].tokens for i in x) for x in a]
    assert abs(tok[0] - tok[1]) <= max(s.tokens for s in ss)


def test_deterministic():
    ss = mk([5, 5, 5, 9, 9, 1, 1, 1])
    runs = [assign_by_tokens(ss, [1.5, 1.0]) for _ in range(5)]
    assert all(r == runs[0] for r in runs)
    assert assign_by_tokens(list(ss), [1.5, 1.0]) == runs[0]


def test_one_huge_sequence():
    ss = mk([1000, 10, 20, 30, 40])
    a = assign_by_tokens(ss, [1.0, 1.4])
    assert a[1] == [0] or 0 in a[1]  # on the faster card
    assert [i for x in a for i in x if i == 0] == [0]
    big_card = 1 if 0 in a[1] else 0
    assert a[big_card] == [0]  # alone: nothing else can beat the huge one's own time
    assert predicted_seconds(ss, a, [1.0, 1.4]) == pytest.approx(1000 / 1.4)
    # huge one on the slow card would be worse
    assert 1000 / 1.0 > predicted_seconds(ss, a, [1.0, 1.4])


def test_rejects_bad_speeds():
    with pytest.raises(ValueError):
        assign_by_tokens(mk([1, 2]), [1.0, 0.0])


def test_makespan_bound_random():
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(1, 30)
        ss = mk([rng.randint(1, 100) for _ in range(n)])
        speeds = [rng.uniform(0.3, 3.0), rng.uniform(0.3, 3.0)]
        a = assign_by_tokens(ss, speeds)
        T = sum(s.tokens for s in ss)
        tmax = max(s.tokens for s in ss)
        F = predicted_seconds(ss, a, speeds)
        assert F <= (T + tmax) / sum(speeds) + 1e-9
        assert F >= max(T / sum(speeds), tmax / max(speeds)) - 1e-9
