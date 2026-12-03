"""The step plan: which samples each optimizer step trains, for one epoch.

    steps = step_plan(build.train, tokens_per_step=16384, seed=1234, epoch=0)   # [[3, 17], [8], ...]

Whole samples only, up to `tokens_per_step` tokens (input length) per step; a sample longer than that is a step on its
own. Samples of similar length share a step: steps are packed in order of length bucket (half an octave each), so no
two steps' length ranges overlap, and a step spans several neighbouring buckets only where those buckets hold too few
tokens to fill a step on their own. A step's micro-batches then waste little on padding (plan section 5.4: length
buckets instead of padding). The order is shuffled by (seed, epoch) with sha256
keys rather than a library RNG, so the plan is the same on every machine and Python version, and an exact resume can
rebuild it from (seed, epoch) alone. Every sample appears in exactly one step per epoch.
"""
from __future__ import annotations

import hashlib


def _order_key(seed: int, epoch: int, what: str, i: int) -> bytes:
    return hashlib.sha256(f"rulzllm-step-plan:{what}:{seed}:{epoch}:{i}".encode("utf-8")).digest()


def length_bucket(n: int) -> int:
    """Half-octave bucket of a length, in integers only: 2k for 2^k <= n < 2^(k+1/2), 2k + 1 above."""
    n = max(int(n), 1)
    k = n.bit_length() - 1
    return 2 * k + (1 if n * n >= 1 << (2 * k + 1) else 0)


def step_plan(samples, *, tokens_per_step: int, seed: int, epoch: int) -> list[list[int]]:
    """Indices into `samples` per optimizer step for epoch `epoch` (see the module docstring).

    Samples are shuffled, sorted (stably) by length bucket so equal buckets stay shuffled, packed greedily up to the
    token budget, and the steps are shuffled again so short and long steps alternate through the epoch. Each sample
    needs only `input_ids` (its length is the step's cost)."""
    budget = int(tokens_per_step)
    if budget < 1:
        raise ValueError("tokens_per_step must be at least 1")
    seed, epoch = int(seed), int(epoch)
    lengths = [len(s.input_ids) for s in samples]
    order = sorted(range(len(samples)), key=lambda i: _order_key(seed, epoch, "sample", i))
    order.sort(key=lambda i: length_bucket(lengths[i]))
    steps: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for i in order:
        if cur and cur_tokens + lengths[i] > budget:
            steps.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += lengths[i]
        if cur_tokens >= budget:
            steps.append(cur)
            cur, cur_tokens = [], 0
    if cur:
        steps.append(cur)
    keyed = sorted(range(len(steps)), key=lambda j: _order_key(seed, epoch, "step", j))
    return [steps[j] for j in keyed]
