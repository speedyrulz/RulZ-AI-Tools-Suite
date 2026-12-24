"""The data report: what each source gave, what was refused and why, what was cut, and how long the samples are.

    rep = SourceReport(path, file, kind, detected)   # one per configured source, filled by build_dataset
    report = assemble([rep, ...], settings=..., held_out=..., max_tokens=16384)   # plain JSON-serialisable dict

Per source: rows read; refused by reason; kept (rows that became samples); samples (= kept for chat kinds, the windows
for text); cut at a turn, middle dropped, dropped for length; train / held out; assistant turns (total, trained, not
prefix-stable, cut off); trained tokens; length statistics of the kept samples; and a histogram of every rendered
row's whole length (before any cut) with bucket edges up to and past the limit, so the Data page can draw the limit
line. `first_task_row` is there only when `kind: auto` saw no task id in a file's first rows but a later row has one:
with kind `re` the search (data.detect: all) found it, with kind `chat` (data.detect: head) the file's task ids are not
used. Invariants the tests check: read == kept + sum(refused); samples == train + held_out; for kept conversations,
turns total == trained + not prefix-stable + cut off.

`long_sessions: parts` adds `parts` to every conversation source and to the total (no other report has it): sessions
that got later parts, the later parts trained, their trained turns, tokens and trained tokens, held-out sessions whose
later parts are not used, and later parts left out as exact repeats. A row is still one `kept` and one `cut`, while
`samples`, the tokens and the sample lengths take in the later parts. Its "cut off" turns are those in no training
sample: too long for any part, in a repeat, in a held-out session after its cut, or an earlier answer of a chat-export
row (which has a row of its own when it was rated).

`duplicates` (rows.Ledger) counts what stands in the data more than once, over all sources. A sample repeats an earlier
one when it has the same tokens and labels; one whose row brings a task id the earlier ones lack is not counted.
- rule: data.duplicates, "keep" (they are used as well) or "drop" (they were left out);
- samples: how many samples repeat an earlier one, which is how many "drop" leaves out (the same under either rule; a
  later part of a long session is never counted, repeated ones are left out anyway), and trained_tokens in them;
- copies: rows that are exact copies of an earlier row (same messages and tools, or the same document text), of
  rows_copied different rows, across_sources of them in another source than the first one;
- same: samples that repeat one although their rows differ, mostly long chats cut to the same start. A text window
  counts by itself, so samples == copies + same when there is no text source;
- versions: rows with the id of an earlier row and another content (a session that went on). Never left out;
- split_chats: chats and sessions with rows both in training and held out, which data.held_out.stable prevents. When
  there are any without it, all_linked says that every row belongs to one chat or shares text, so it would hold out none;
- examples: up to 20 [[source, at], [source, at]] each of copies, same and versions, the earlier row first; source is a
  position in `sources`, at a line number (an element of a JSON array) or a document's name.
Under "drop" a row that gives no sample any more is refused (REFUSE_COPY, REFUSE_SAME). A long conversation whose later
parts are used although its first repeats another's is kept: one `kept`, one `cut`, no sample for its first part, whose
turns count as cut off. `held_out` has `by_chat` when data.held_out.stable made the split.
"""
from __future__ import annotations

import statistics
from collections import Counter

from .cutting import CUT_AT_TURN, LENGTH_REASONS, MIDDLE_DROPPED

COUNTS = ("read", "kept", "samples", "cut", "middle_dropped", "dropped", "train", "held_out")
TURNS = ("total", "trained", "not_prefix_stable", "cut_off")
TOKENS = ("total", "trained", "train_trained", "held_out_trained")
PARTS = ("sessions", "samples", "turns", "tokens", "trained_tokens", "held_out_sessions", "repeats")


def histogram_edges(limit: int) -> list[int]:
    """Upper bucket edges: up to seven powers of two below the limit (from 64), the limit itself, then 1.5x, 2x, 3x
    and 4x the limit; one open bucket follows the last edge."""
    limit = int(limit)
    powers = [1 << k for k in range(6, 40) if (1 << k) < limit][-7:]
    return powers + [limit] + [int(limit * f) for f in (1.5, 2, 3, 4)]


def histogram(lengths: list[int], limit: int) -> dict:
    """Counts of lengths per bucket (from, to]; the last bucket's "to" is None (open)."""
    edges = histogram_edges(limit)
    counts = [0] * (len(edges) + 1)
    for n in lengths:
        counts[next((j for j, e in enumerate(edges) if n <= e), len(edges))] += 1
    lows = [0] + edges
    highs = edges + [None]
    return {"limit": int(limit), "over_limit": sum(1 for n in lengths if n > limit),
            "buckets": [{"from": lo, "to": hi, "count": c} for lo, hi, c in zip(lows, highs, counts)]}


def length_stats(lengths: list[int]) -> dict:
    """min / median / p90 / max of the kept samples' lengths (all 0 when there are none)."""
    s = sorted(lengths)
    if not s:
        return {"min": 0, "median": 0, "p90": 0, "max": 0}
    return {"min": s[0], "median": int(statistics.median(s)), "p90": s[min(len(s) - 1, int(0.9 * len(s)))],
            "max": s[-1]}


class SourceReport:
    """Counts of one source, filled while the dataset is built."""

    def __init__(self, path: str, file: str, kind: str, detected: bool):
        self.path, self.file, self.kind, self.detected = path, file, kind, detected
        self.counts = Counter({k: 0 for k in COUNTS})
        self.refused: Counter = Counter()
        self.turns = Counter({k: 0 for k in TURNS})
        self.tokens = Counter({k: 0 for k in TOKENS})
        self.full_lengths: list[int] = []      # every rendered row (or text document), before any cut
        self.sample_lengths: list[int] = []    # every kept sample (or window)
        self.extra: dict = {}
        self.first_task_row: int | None = None  # the first task id is past the rows that decide the format
        self.parts: Counter | None = None       # PARTS, only with long_sessions: parts

    def refuse(self, reason: str, full_length: int | None = None) -> None:
        """A row (or document) that gives no sample; its whole length still goes into the histogram when known."""
        self.refused[reason] += 1
        if reason in LENGTH_REASONS:
            self.counts["dropped"] += 1
        if full_length is not None:
            self.full_lengths.append(int(full_length))

    def keep_conversation(self, enc) -> None:
        """A conversation that became one sample (a cutting.Encoded)."""
        self.counts["kept"] += 1
        self.counts["samples"] += 1
        if enc.cut == CUT_AT_TURN:
            self.counts["cut"] += 1
        elif enc.cut == MIDDLE_DROPPED:
            self.counts["middle_dropped"] += 1
        self.turns["total"] += enc.turns_total
        self.turns["trained"] += enc.turns_trained
        self.turns["not_prefix_stable"] += enc.turns_unstable
        self.turns["cut_off"] += enc.turns_cut_off
        self.full_lengths.append(enc.full_length)
        self.sample_lengths.append(len(enc.input_ids))
        self.tokens["total"] += len(enc.input_ids)
        self.tokens["trained"] += enc.n_trained

    def keep_rest(self, turns: int, full_length: int) -> None:
        """A long conversation of which only later parts are used (keep_part follows): its first part repeats another
        row's and is left out, so its turns count as cut off until a part takes them."""
        self.counts["kept"] += 1
        self.counts["cut"] += 1
        self.turns["total"] += turns
        self.turns["cut_off"] += turns
        self.full_lengths.append(full_length)

    def keep_document(self, n_tokens: int, windows: list[tuple[int, int]]) -> None:
        """A text document of `n_tokens` that became windows, given as (length, n_trained) each."""
        self.counts["kept"] += 1
        self.counts["samples"] += len(windows)
        self.full_lengths.append(int(n_tokens))
        for length, trained in windows:
            self.sample_lengths.append(length)
            self.tokens["total"] += length
            self.tokens["trained"] += trained

    def keep_part(self, length: int, n_trained: int, trained: int, unstable: int) -> None:
        """A later part of a training session: `trained` and `unstable` of its turns were cut off until now."""
        self.counts["samples"] += 1
        self.sample_lengths.append(length)
        self.tokens["total"] += length
        self.tokens["trained"] += n_trained
        self.parts.update(samples=1, turns=trained, tokens=length, trained_tokens=n_trained)
        self.take_turns(trained, unstable)
        self.split(False, n_trained)

    def take_turns(self, trained: int, unstable: int) -> None:
        """Turns counted as cut off that a later part took after all."""
        self.turns["trained"] += trained
        self.turns["not_prefix_stable"] += unstable
        self.turns["cut_off"] -= trained + unstable

    def split(self, held_out: bool, n_trained: int) -> None:
        """One of this source's samples went to the train or the held-out set."""
        self.counts["held_out" if held_out else "train"] += 1
        self.tokens["held_out_trained" if held_out else "train_trained"] += n_trained

    def to_dict(self, max_tokens: int) -> dict:
        out = {"path": self.path, "file": self.file, "kind": self.kind, "detected": self.detected,
               **{k: int(self.counts[k]) for k in COUNTS},
               "refused": dict(sorted(self.refused.items())),
               "turns": {k: int(self.turns[k]) for k in TURNS},
               "tokens": {k: int(self.tokens[k]) for k in TOKENS},
               "lengths": length_stats(self.sample_lengths),
               "histogram": histogram(self.full_lengths, max_tokens)}
        if self.first_task_row is not None:
            out["first_task_row"] = int(self.first_task_row)
        if self.parts is not None:
            out["parts"] = {k: int(self.parts[k]) for k in PARTS}
        if self.extra:
            out[self.kind] = dict(self.extra)
        return out


def assemble(sources: list[SourceReport], *, settings: dict, held_out: dict, max_tokens: int) -> dict:
    """The whole report: settings, one entry per source, totals over all sources and the held-out split's info."""
    refused: Counter = Counter()
    counts, turns, tokens = Counter(), Counter(), Counter()
    full, kept = [], []
    for s in sources:
        refused.update(s.refused)
        counts.update(s.counts)
        turns.update(s.turns)
        tokens.update(s.tokens)
        full += s.full_lengths
        kept += s.sample_lengths
    total = {**{k: int(counts[k]) for k in COUNTS}, "refused": dict(sorted(refused.items())),
             "turns": {k: int(turns[k]) for k in TURNS}, "tokens": {k: int(tokens[k]) for k in TOKENS},
             "lengths": length_stats(kept), "histogram": histogram(full, max_tokens)}
    parts = [s.parts for s in sources if s.parts is not None]
    if parts:
        total["parts"] = {k: int(sum(p[k] for p in parts)) for k in PARTS}
    return {"settings": dict(settings), "sources": [s.to_dict(max_tokens) for s in sources], "total": total,
            "held_out": dict(held_out)}
