"""rulzllm.data.batching.step_plan: every sample once per epoch, budget kept, length-bucketed, deterministic."""
import random
from collections import namedtuple

import pytest

S = namedtuple("S", "input_ids")


def _samples(n=300, seed=0):
    rng = random.Random(seed)
    return [S(tuple(range(rng.choice([rng.randint(50, 400), rng.randint(800, 3000), rng.randint(5000, 20000)]))))
            for _ in range(n)]


@pytest.mark.parametrize("budget", [1, 4096, 16384])
def test_each_sample_once_and_budget(budget):
    from rulzllm.data import step_plan

    samples = _samples()
    for epoch in range(3):
        steps = step_plan(samples, tokens_per_step=budget, seed=1234, epoch=epoch)
        flat = [i for st in steps for i in st]
        assert sorted(flat) == list(range(len(samples)))
        for st in steps:
            total = sum(len(samples[i].input_ids) for i in st)
            assert st and (total <= budget or len(st) == 1)


def test_deterministic_and_shuffled_by_seed_and_epoch():
    from rulzllm.data import step_plan

    samples = _samples()
    a = step_plan(samples, tokens_per_step=8192, seed=1234, epoch=0)
    assert a == step_plan(list(samples), tokens_per_step=8192, seed=1234, epoch=0)
    assert a != step_plan(samples, tokens_per_step=8192, seed=1234, epoch=1)
    assert a != step_plan(samples, tokens_per_step=8192, seed=99, epoch=0)


def test_steps_group_similar_lengths():
    from rulzllm.data import batching, step_plan

    samples = _samples(n=2000)
    steps = step_plan(samples, tokens_per_step=16384, seed=7, epoch=0)
    ranges = sorted((min(b), max(b)) for b in
                    ({batching.length_bucket(len(samples[i].input_ids)) for i in st} for st in steps))
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert hi <= lo  # packed in length order: no two steps' length ranges overlap
    # buckets big enough to fill steps give steps of one bucket (or two neighbours at the boundary)
    long_steps = [st for st in steps if min(len(samples[i].input_ids) for i in st) >= 800]
    assert long_steps and all(r[1] - r[0] <= 1 for r in
                              ((min(b), max(b)) for b in ({batching.length_bucket(len(samples[i].input_ids))
                                                           for i in st} for st in long_steps)))
    assert any(len(st) > 1 for st in steps)


def test_length_bucket_half_octaves():
    from rulzllm.data import batching

    assert [batching.length_bucket(n) for n in (1, 2, 3, 4, 5, 6, 7, 8)] == [0, 2, 3, 4, 4, 5, 5, 6]
    assert batching.length_bucket(181) == 14 and batching.length_bucket(182) == 15  # 2^7.5 = 181.02


def test_empty_and_bad_budget():
    from rulzllm.data import step_plan

    assert step_plan([], tokens_per_step=10, seed=1, epoch=0) == []
    with pytest.raises(ValueError):
        step_plan([S((1,))], tokens_per_step=0, seed=1, epoch=0)
