"""Steps getting slower: a warning for a run whose steps cost far more than they did at their fastest.

After Fizgig (issue #422): a 16 GB Windows card went from 3.7 to 15 seconds a step while the driver spilled into
system memory, and nothing in the log said so. Pure Python (no torch).

Each optimizer step is fed as (seconds, latent_elements). The cost of a step is seconds / latent_elements, so
pictures of different sizes compare fairly. The median of the last 10 costs is compared with the lowest such median
seen so far ("fastest"). Level 1 is reported at 1.6x, level 2 at 3x; each level once.

reset() forgets the window, the fastest AND the levels already said: a new resolution stage is a new baseline, and
its own slowdown is worth a warning of its own."""
from __future__ import annotations

import os
import statistics
from collections import deque

WINDOW = 10
LEVEL_RATIOS = {1: 1.6, 2: 3.0}
SKIP_STEPS = 5  # warm-up: the first steps of a run (or a resume) are not its speed


def counts_step(compute_done: int, compiled_now: bool) -> bool:
    """Whether a finished step is a fair timing: not one of the first SKIP_STEPS of this run, not one that compiled.
    compute_done is the number of steps this run has trained so far, this one included."""
    return compute_done > SKIP_STEPS and not compiled_now


class SlowWatch:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.costs: deque[float] = deque(maxlen=WINDOW)
        self.seconds: deque[float] = deque(maxlen=WINDOW)
        self.fastest: float | None = None
        self.said: set[int] = set()
        self.ratio = 1.0

    @property
    def seconds_now(self) -> float:
        """Seconds a step now (the median of the last steps)."""
        return statistics.median(self.seconds) if self.seconds else 0.0

    def feed(self, seconds: float, latent_elements: int) -> int | None:
        """One optimizer step. Returns 1 or 2 the first time that level is reached, else None."""
        if not seconds or seconds <= 0 or not latent_elements or latent_elements <= 0:
            return None
        self.costs.append(seconds / latent_elements)
        self.seconds.append(seconds)
        if len(self.costs) < WINDOW:
            return None
        median = statistics.median(self.costs)
        if self.fastest is None or median < self.fastest:
            self.fastest = median
        self.ratio = median / self.fastest if self.fastest else 1.0
        new = None
        for level in sorted(LEVEL_RATIOS):
            if self.ratio >= LEVEL_RATIOS[level] and level not in self.said:
                self.said.add(level)
                new = level
        return new


def message(seconds_now: float, ratio: float, windows: bool | None = None) -> str:
    """The warning text. windows=None reads os.name."""
    if windows is None:
        windows = os.name == "nt"
    head = f"Steps are getting slower: {seconds_now:.1f} s a step now, about {ratio:.1f}x slower than at their fastest. "
    if windows:
        cause = ("This usually means the run no longer fits in the card's memory and Windows is spilling into system "
                 "memory, which is many times slower; see 'Windows with an NVIDIA card: training suddenly several "
                 "times slower' in the README. ")
    else:
        cause = "This usually means the card is short of memory, or held back by heat or another program. "
    return head + cause + "To fix it, lower the resolution or rank, turn EMA off, or swap more blocks (block_swap)."
