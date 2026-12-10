"""Scoring one query person against many reference people."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from posematch.contract import PairScore, Person, ScoreWeights

from .batch import score_batch, stack_people


def score_many(
    query: Person,
    refs: Sequence[Person],
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
    *,
    has_joint_conf: bool = True,
) -> list[PairScore]:
    """One `PairScore` per reference, in the same order, equal to what `score_pair` gives for
    each within the tolerances of the equivalence test (tests/test_scoring_batch.py): same
    status, same marks and compared limbs, numbers equal to 1e-9 except where the maths is
    ill-conditioned (docs/scoring.md section 13).

    Scores all references at once with `score_batch`. References whose confidences have
    different dtypes are scored in one batch per dtype, so each is compared with the thresholds
    in its own dtype, as score_pair does. Bad weights raise ValueError, also for no references.
    """
    by_dtype: dict[np.dtype, list[int]] = {}
    for i, ref in enumerate(refs):
        by_dtype.setdefault(np.asarray(ref.conf).dtype, []).append(i)
    if not by_dtype:
        score_batch(query, *stack_people([]), weights, allow_mirror, has_joint_conf=has_joint_conf)
        return []
    out: list[PairScore | None] = [None] * len(refs)
    for idx in by_dtype.values():
        scores = score_batch(
            query, *stack_people([refs[i] for i in idx]), weights, allow_mirror,
            has_joint_conf=has_joint_conf,
        )
        for k, i in enumerate(idx):
            out[i] = scores.pair_score(k)
    return out  # type: ignore[return-value]
