"""M0.4 spike: "Two copies" training with uneven, token-balanced shares and a step-wide loss normaliser.

Contract (plan 5.5):
  1. assign_by_tokens gives whole sequences to cards so the slowest card's predicted time is small.
  2. Before any backward, N = trained (non -100) tokens over ALL cards of the step (all micro-steps).
  3. Each card backpropagates (sum of per-token losses on its sequences) / N, in as many micro-steps as it likes.
  4. Replica gradients are SUMMED onto the primary (never averaged); the primary steps once.
Then the primary's gradient equals the gradient one device gets for the whole step.
"""
from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field

import torch
from torch import nn
import torch.nn.functional as F

IGNORE = -100


@dataclass(frozen=True)
class Seq:
    """One training sequence. tokens = compute cost proxy (sequence length); loss_tokens = trained tokens."""
    tokens: int
    loss_tokens: int
    input_ids: tuple = field(default=(), compare=False, repr=False)
    labels: tuple = field(default=(), compare=False, repr=False)


# ---------------------------------------------------------------- balancing


def assign_by_tokens(seqs: list, speeds: list[float]) -> list[list[int]]:
    """Indices of `seqs` for each card. Greedy longest-first: each sequence goes to the card that would finish it
    first, (load + tokens) / speed. Whole sequences only. Deterministic: ties go to the longer-listed-first
    sequence order (stable by index) and the lower card number.

    Bound (m cards, T total tokens, t_max the longest sequence): the makespan F satisfies
        F <= (T + (m - 1) * t_max) / sum(speeds)
    (the critical card's last sequence j would have finished no earlier on any other card k, so
    s_k * F <= L_k + t_j; summing over k gives sum(s) * F <= T - t_j + m * t_j). The optimum is at least
    max(T / sum(speeds), t_max / max(speeds)), so a single huge sequence is optimal (alone on the fastest card)
    and otherwise the gap is at most (m - 1) * t_max / sum(speeds). Classical LPT-on-uniform-machines ratios
    (about 1.6 worst case) are looser than this when sequences are small against the step."""
    if not speeds or any(s <= 0 for s in speeds):
        raise ValueError("speeds must be positive, one per card")
    n = len(speeds)
    order = sorted(range(len(seqs)), key=lambda i: (-seqs[i].tokens, i))
    loads = [0.0] * n
    out: list[list[int]] = [[] for _ in range(n)]
    for i in order:
        c = min(range(n), key=lambda k: ((loads[k] + seqs[i].tokens) / speeds[k], k))
        loads[c] += seqs[i].tokens
        out[c].append(i)
    for lst in out:
        lst.sort()
    return out


def predicted_seconds(seqs: list, assignment: list[list[int]], speeds: list[float]) -> float:
    return max((sum(seqs[i].tokens for i in a) / s) for a, s in zip(assignment, speeds))


# ---------------------------------------------------------------- loss


def count_loss_tokens(labels: torch.Tensor) -> int:
    """Trained tokens of a (B, L) label batch for a causal LM: labels[:, 1:] that are not -100."""
    return int((labels[:, 1:] != IGNORE).sum())


def summed_token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum (not mean) of per-token cross entropy; shifted for next-token prediction; -100 never counts."""
    lg = logits[:, :-1].reshape(-1, logits.size(-1)).float()
    tg = labels[:, 1:].reshape(-1)
    return F.cross_entropy(lg, tg, ignore_index=IGNORE, reduction="sum")


def pad_batch(seqs: list, pad_id: int = 0):
    """Right-pad to (B, L): input_ids, attention_mask, labels (-100 on padding)."""
    L = max(len(s.input_ids) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    lab = torch.full((len(seqs), L), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        n = len(s.input_ids)
        ids[b, :n] = torch.tensor(s.input_ids)
        lab[b, :n] = torch.tensor(s.labels)
        mask[b, :n] = 1
    return ids, mask, lab


def make_seq(input_ids: list[int], labels: list[int]) -> Seq:
    return Seq(tokens=len(input_ids), loss_tokens=sum(1 for x in labels[1:] if x != IGNORE),
               input_ids=tuple(input_ids), labels=tuple(labels))


# ---------------------------------------------------------------- one card's work


def card_backward(model: nn.Module, micro_steps: list[list], n_total: int) -> float:
    """Run every micro-step (a list of Seq, padded together) and backpropagate sum_loss / n_total. Gradients
    accumulate in model's .grad. Returns the card's summed loss / n_total (for logging)."""
    got = 0.0
    for micro in micro_steps:
        if not micro:
            continue
        ids, mask, lab = pad_batch(micro)
        logits = model(input_ids=ids, attention_mask=mask).logits
        loss = summed_token_loss(logits, lab) / n_total
        loss.backward()
        got += float(loss.detach())
    return got


def trainable_grads(model: nn.Module) -> dict:
    return {n: p.grad for n, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def reduce_grads_sum(primary: nn.Module, replicas: list[nn.Module]) -> None:
    """Sum replica grads onto the primary (same contract as multigpu.DataParallelLoRA.reduce_grads) and clear them."""
    pp = dict(primary.named_parameters())
    for rep in replicas:
        for n, p in rep.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad.to(pp[n].device)
            if pp[n].grad is None:
                pp[n].grad = g.clone()
            else:
                pp[n].grad.add_(g)
            p.grad = None


def two_copies_step(models: list[nn.Module], seqs: list, assignment: list[list[int]], micro: int = 0,
                    *, normaliser: str = "step", reduce: str = "sum") -> int:
    """One optimizer step's gradient on models[0] (primary), computed on len(models) copies in threads.

    micro      sequences per micro-step on each card (0 = all of a card's sequences in one micro-step).
    normaliser "step" (the contract) or "card" (wrong on purpose, for the negative test).
    reduce     "sum" (the contract) or "mean" (wrong on purpose).
    Returns N, the step's trained token count."""
    n_total = sum(seqs[i].loss_tokens for a in assignment for i in a)
    if n_total <= 0:
        raise ValueError("no trained tokens in this step")
    plans = []
    for a in assignment:
        mine = [seqs[i] for i in a]
        step = micro or max(1, len(mine))
        plans.append([mine[k:k + step] for k in range(0, len(mine), step)])
    for m in models:
        m.zero_grad(set_to_none=True)

    def work(k):
        mine_n = sum(s.loss_tokens for a in plans[k] for s in a)
        norm = n_total if normaliser == "step" else max(1, mine_n)
        card_backward(models[k], plans[k], norm)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as pool:
        futs = [pool.submit(work, k) for k in range(len(models))]
        concurrent.futures.wait(futs)
        for f in futs:
            f.result()
    reduce_grads_sum(models[0], models[1:])
    if reduce == "mean":
        for p in models[0].parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.div_(len(models))
    return n_total
