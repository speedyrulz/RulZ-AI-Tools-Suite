"""The training clock: how many seconds of training a run had done by each step, so the WebUI can draw its charts by
time instead of by step (the Steps / Time switch, 4.10.0).

A clock is a small JSON object kept in status.json, the resume state, the history record and the Fleet's run record:

    {"v": 1, "rows": [[step, train_s, wall_s], ...], "every": 1, "partial": false, "shared": false}

Row k is the time after step k. train_s is the sum of the optimizer steps' own durations (the trainer's step_times:
probes, samples, region sweeps, saves, setup and pauses left out); wall_s is the wall time inside the training loop,
carried over a resume. The rows kept are the first, every step that is a multiple of `every`, and the latest step (the
tail); when there are more than MAX_ROWS, `every` doubles, so a clock stays small however long the run.

partial: the run was resumed from a state saved before clocks existed, so the steps before its first row have no
time; it is not drawn by time (it would look instant). shared: a parallel race, whose lanes all tick with the shared
lockstep step's wall time.

Pure Python (no torch): the WebUI and the Fleet read it too. Nothing here is ever estimated: a step outside the rows
has no time.
"""
from __future__ import annotations

import math

VERSION = 1
MAX_ROWS = 500


class Clock:
    """A run's (or a race configuration's) clock, ticked once per optimizer step."""

    def __init__(self, start_step: int = 0, partial: bool = False, shared: bool = False):
        self.rows: list[list] = [[int(start_step), 0.0, 0.0]]
        self.every = 1
        self.partial = bool(partial)
        self.shared = bool(shared)
        self.train = 0.0  # train_s so far
        self.wall_offset = 0.0  # wall_s carried from before this loop session (a resume)

    def begin_session(self) -> None:
        """Call when a training loop (re)starts: the loop's own wall time counts on from the last row's."""
        self.wall_offset = float(self.rows[-1][2])

    def tick(self, step: int, step_seconds: float, loop_wall_seconds: float) -> None:
        """One optimizer step done: `step` its number, `step_seconds` its own duration, `loop_wall_seconds` the wall
        time since this loop session started. A step not after the last row's is ignored."""
        step = int(step)
        if step <= self.rows[-1][0]:
            return
        if isinstance(step_seconds, (int, float)) and math.isfinite(step_seconds) and step_seconds > 0:
            self.train += float(step_seconds)
        wall = max(float(self.rows[-1][2]), self.wall_offset + max(0.0, float(loop_wall_seconds or 0.0)))
        if len(self.rows) > 1 and not self._kept(self.rows[-1][0]):
            self.rows.pop()  # the previous tail, off the grid
        self.rows.append([step, round(self.train, 3), round(wall, 1)])
        while len(self.rows) > MAX_ROWS:
            self.every *= 2
            first, tail = self.rows[0], self.rows[-1]
            self.rows = [first] + [r for r in self.rows[1:-1] if r[0] % self.every == 0] + [tail]

    def _kept(self, step: int) -> bool:
        return step == self.rows[0][0] or step % self.every == 0

    def to_dict(self) -> dict:
        return {"v": VERSION, "rows": [list(r) for r in self.rows], "every": self.every, "partial": self.partial,
                "shared": self.shared}

    @classmethod
    def from_dict(cls, d) -> "Clock | None":
        """A clock read back (a resume state); None when `d` is not a clock."""
        rows = _rows(d)
        if rows is None:
            return None
        c = cls(rows[0][0], partial=bool(d.get("partial")), shared=bool(d.get("shared")))
        c.rows = [list(r) for r in rows]
        every = d.get("every")
        c.every = int(every) if isinstance(every, int) and every >= 1 else 1
        c.train = float(rows[-1][1])
        c.wall_offset = float(rows[-1][2])
        return c


def _rows(d) -> list | None:
    """The rows of a clock dict, checked: [[int step, number, number], ...] with steps rising; None otherwise."""
    if not isinstance(d, dict):
        return None
    rows = d.get("rows")
    if not isinstance(rows, list) or not rows:
        return None
    out, last = [], None
    for r in rows:
        if not (isinstance(r, (list, tuple)) and len(r) >= 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in r[:3])):
            return None
        if r[0] != int(r[0]):  # a step is a whole number
            return None
        step = int(r[0])
        if last is not None and step <= last:
            return None
        last = step
        out.append([step, float(r[1]), float(r[2])])
    return out


def usable(clock) -> bool:
    """Whether a run can be drawn by time: a clock with at least two rows that is not partial."""
    rows = _rows(clock)
    return rows is not None and len(rows) >= 2 and not clock.get("partial")


def seconds_at(step, clock, kind: str = "train") -> float | None:
    """Seconds of training (kind "train") or wall time ("wall") by `step`; None without a usable clock or outside
    its rows (never extrapolated)."""
    rows = _rows(clock) if usable(clock) else None
    return None if rows is None else _at(step, rows, 2 if kind == "wall" else 1)


def _at(step, rows: list, col: int) -> float | None:
    try:
        s = float(step)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(s) or s < rows[0][0] or s > rows[-1][0]:
        return None
    lo, hi = 0, len(rows) - 1
    while hi - lo > 1:  # rows[lo][0] <= s <= rows[hi][0]
        mid = (lo + hi) // 2
        if rows[mid][0] <= s:
            lo = mid
        else:
            hi = mid
    a, b = rows[lo], rows[hi]
    if s == a[0] or b[0] == a[0]:
        return a[col]
    if s == b[0]:
        return b[col]
    return a[col] + (b[col] - a[col]) * (s - a[0]) / (b[0] - a[0])


def remap(points, clock, kind: str = "train") -> list:
    """[[step, y, ...], ...] as [[seconds, y, step], ...] (the step kept for the tooltip); the points with no time
    are left out, and all of them without a usable clock."""
    rows = _rows(clock) if usable(clock) else None
    if rows is None:
        return []
    col = 2 if kind == "wall" else 1
    out = []
    for p in points or []:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        t = _at(p[0], rows, col)
        if t is not None:
            out.append([round(t, 3), p[1], p[0]])
    return out
