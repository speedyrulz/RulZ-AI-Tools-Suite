"""Scoring: how closely a reference person matches a query person (docs/scoring.md)."""

from .batch import BatchScores, FacingBatch, facing_batch, score_batch, stack_people
from .facing import facing_of
from .many import score_many
from .pair import score_pair, score_pair_2d

__all__ = [
    "score_pair", "score_pair_2d", "score_many", "facing_of",
    "score_batch", "facing_batch", "BatchScores", "FacingBatch", "stack_people",
]
