"""Crop windows: which frames of a song one training example uses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POLICIES = ("random", "head", "tail", "whole")


@dataclass(frozen=True)
class Window:
    """A slice of a song, in frames of the stage's frame rate."""

    start: int
    length: int
    song_length: int

    @property
    def end(self) -> int:
        return self.start + self.length


def pick_window(rng: np.random.Generator, song_length: int, max_length: int, multiple: int = 1,
                policy: str = "random") -> Window:
    """Choose a window of at most `max_length` frames, a multiple of `multiple` long.

    A song no longer than `max_length`, or policy "whole", is returned whole (its length need not be a
    multiple). "random" draws the start uniformly, "head" starts at 0, "tail" ends at the song end.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown window policy {policy!r}; use one of {POLICIES}")
    if song_length <= 0 or multiple < 1 or max_length < 1:
        raise ValueError("song_length, max_length and multiple must be positive")
    if policy == "whole" or song_length <= max_length:
        return Window(0, song_length, song_length)
    if max_length < multiple:
        raise ValueError(f"max_length is shorter than one crop multiple ({max_length} < {multiple})")
    length = min(max(multiple, (max_length // multiple) * multiple), song_length)
    if policy == "head":
        start = 0
    elif policy == "tail":
        start = song_length - length
    else:
        start = int(rng.integers(0, song_length - length + 1))
    return Window(start, length, song_length)
