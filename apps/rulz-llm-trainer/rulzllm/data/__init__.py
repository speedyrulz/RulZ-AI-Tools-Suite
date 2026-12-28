"""The data layer (M1 contract section 4.1): sources in, tokenized and labelled samples out.

    build = build_dataset(cfg.data, tokenizer, max_tokens=cfg.data.max_tokens)
    build.train, build.held_out          # list[Sample]
    build.report                         # JSON-serialisable counts (report.py)
    build.fingerprint                    # resume refuses a checkpoint whose fingerprint differs
    steps = step_plan(build.train, tokens_per_step=16384, seed=1234, epoch=0)

The parts: formats.py reads and detects the sources, template.py is the chat-template rule (which tokens are
trained), cutting.py fits long conversations (pool.py: those of a large source in worker processes) and windows plain
text, heldout.py splits by a stable hash grouped by task (and plain-text windows by document, so a document is wholly
train or held out), batching.py plans the steps, report.py counts, cache.py keeps finished builds. This module ties
them together and owns the two public types.

Sample ids are sha256 of (source name, row or window index, content hash), 16 hex characters. The source name is the
file's name (or <folder>/<path inside it> for a text folder), not the absolute path, so the held-out pick of a dataset
copied to a rental is the same as here. Two sources can share a file name (every LLM Suite export is `train.jsonl`):
a second row with an id already seen is the same row at the same line of a same-named file and is refused as a
duplicate, so ids stay unique. Of a text document only the windows already seen are left out (a longer version of the
same file keeps its new text); it is refused when that is all of them.

`long_sessions: parts` makes further samples of a long conversation. The first part is `cut`'s sample with its id and
alone decides the held-out split, so both settings hold out the same samples. Later parts follow their part one into
the training set, right behind it; those of a held-out conversation are not used. Part k's id is that of the row with
"part k" added to the content hash. A later part with the tokens and labels of one already added is left out: the same
conversation can be in several files, or in several rows that each end at a later answer. LLM Suite's chat export has
such rows and says so: each of them gets later parts for its own reply only (cutting.later_parts, `last_reply`).

rows.py tells a row by what it says, wherever it stands: the report counts samples that repeat an earlier one word for
word (`duplicates`), and `data.duplicates: drop` leaves them out. That happens before the split, so it never moves the
last copy to the other side of it, and it is a sample that is left out, not its row: the later parts and windows of a
repeated beginning stay when they stand nowhere else. `data.held_out.stable` groups the split by chat and content
(heldout.by_chat). At their defaults neither setting changes a sample, its order, its side or the fingerprint.

A run that continues from an earlier one (config `start`, rulzllm.starting) builds with a `history` (history.py): what
the earlier runs trained stays in training, what they held out stays held out, and only what they never saw is split
anew. `only_new` leaves out what was trained already. Everything that builds a run's data has to pass on the same two.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import sys
from array import array
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from typing import Callable

from ..config import without_defaults
from . import cutting, formats, heldout, report, rows
from .batching import step_plan
from .formats import DataError
from .template import Pieces

__all__ = ["Sample", "DatasetBuild", "DataError", "build_dataset", "step_plan", "fingerprint", "held_out_key",
           "sample_id"]

log = logging.getLogger("rulzllm")

KIND_OF_FORMAT = {"re": "re", "writing": "writing", "chat": "chat", "sharegpt": "chat", "alpaca": "chat",
                  "text": "text"}
REFUSE_DUPLICATE = "duplicate sample id (same row at the same line of a same-named file)"
REFUSE_COPY = "exact copy of another row"  # data.duplicates: drop, as the next one
REFUSE_SAME = "gives the same sample as another row"
FINGERPRINT_VERSION = "rulzllm-data-1"


@dataclass(frozen=True)
class Sample:
    sample_id: str            # stable: sha256 of source name + line/window index + content hash, 16 hex
    source: str               # path of the source file
    kind: str                 # re | chat | writing | text
    task_id: str | None       # RE `meta.task` when present (held-out grouping: a task is wholly train or held out)
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]   # same length; -100 where not trained
    n_trained: int            # count of labels != -100 after the shift (labels[1:]); the step-wide N uses this
    cut: str | None           # None | "cut_at_turn" | "middle_dropped" | "later_part"


@dataclass
class DatasetBuild:
    train: list[Sample]
    held_out: list[Sample]
    report: dict
    fingerprint: str
    rows: dict | None = None  # rows.Ledger.rows: every row and its side, for data_rows.json
    history: object | None = None  # history.History of a run that continues from an earlier one


def sample_id(source_name: str, index: int, content: str) -> str:
    """16 hex characters of sha256(source name, index, content hash)."""
    return hashlib.sha256(f"{source_name}\x00{index}\x00{content}".encode("utf-8")).hexdigest()[:16]


def _data_config(cfg_data):
    """A rulzllm.config.DataConfig from a DataConfig or a plain `data:` mapping (checked like a config file)."""
    from .. import config

    if isinstance(cfg_data, config.DataConfig):
        return cfg_data
    if isinstance(cfg_data, dict):
        return config.from_dict({"output_dir": "-", "model": {"path": "-"}, "data": cfg_data}).data
    raise TypeError(f"cfg_data must be a DataConfig or a mapping, not {type(cfg_data).__name__}")


class SharedInts:
    """Token sequences as tuples whose equal numbers are one int object. A tuple holds 8 bytes per token, but every int
    above 256 made anew is another 32: a dataset of tens of millions of tokens repeats a vocabulary of about 150,000, so
    with one object per number it takes a quarter of the RAM. The tuples compare, hash and convert as before."""

    def __init__(self):
        self._one: dict[int, int] = {}

    def __call__(self, values) -> tuple[int, ...]:
        values = values if isinstance(values, (list, tuple)) else list(values)
        return tuple(map(self._one.setdefault, values, values))


def _int_bytes(values) -> bytes:
    arr = array("i", values)  # 4 bytes on every platform this runs on
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _config_without_paths(cfg_data) -> dict:
    """The data config as a dict with each source reduced to its kind. Where the files sit does not change a token
    (sample ids use file names, and the samples' ids, tokens and labels are hashed anyway), so the same data copied to
    a rental keeps its fingerprint; rulzllm.config.training_hash leaves the paths out the same way. The settings that
    came later are only in it when they are not at their default, so data built before them keeps its fingerprint."""
    data = dict(dataclasses.asdict(cfg_data) if dataclasses.is_dataclass(cfg_data) else cfg_data)
    data["sources"] = [{"kind": s.get("kind", "auto") if isinstance(s, dict) else "auto"}
                       for s in data.get("sources") or []]
    return without_defaults(data)


def fingerprint(train: list[Sample], held_out: list[Sample], cfg_data, chat_template, *, max_tokens: int) -> str:
    """sha256 over the data config (source paths left out), the limit, the chat template text and, per split in
    order, every sample's id, input_ids and labels. Resume refuses a changed fingerprint, so a template or tokenizer
    change can never resume silently onto different tokens, while the same files in another folder (a rental) still
    resume. `chat_template` may be None (a tokenizer without one) or a dict of templates."""
    data = _config_without_paths(cfg_data)
    h = hashlib.sha256()
    h.update(FINGERPRINT_VERSION.encode("utf-8") + b"\x00")
    h.update(json.dumps(data, sort_keys=True, default=str).encode("utf-8") + b"\x00")
    h.update(json.dumps({"max_tokens": int(max_tokens)}).encode("utf-8") + b"\x00")
    h.update(json.dumps(chat_template, sort_keys=True, default=str).encode("utf-8") + b"\x00")
    for name, samples in (("train", train), ("held_out", held_out)):
        h.update(f"{name}:{len(samples)}\x00".encode("utf-8"))
        for s in samples:
            h.update(s.sample_id.encode("utf-8") + b"\x00")
            h.update(_int_bytes(s.input_ids) + b"\x01")
            h.update(_int_bytes(s.labels) + b"\x02")
    return h.hexdigest()


def _held_out_hash(items) -> str:
    """sha256 over (sample id, input_ids bytes, labels bytes) of the held-out samples in order (_int_bytes' form)."""
    h = hashlib.sha256(b"rulzllm-held-out-1\x00")
    for sid, ids, labels in items:
        h.update(sid.encode("utf-8") + b"\x00" + len(ids).to_bytes(8, "little"))
        h.update(ids)
        h.update(labels)
    return h.hexdigest()


def held_out_key(held_out: list[Sample]) -> str | None:
    """A sha256 of the held-out set (ids, tokens and labels, in order), None when nothing is held out. Two runs of one
    base model with the same key measured their held-out loss on the same tokens, so the losses can be compared.
    cache.held_out_key gives the same key from a run's data cache."""
    if not held_out:
        return None
    return _held_out_hash((s.sample_id, _int_bytes(s.input_ids), _int_bytes(s.labels)) for s in held_out)


def build_dataset(cfg_data, tokenizer, *, max_tokens: int, cache_dir=None, cache_write: bool = True, shared_dir=None,
                  history=None, only_new: bool = False) -> DatasetBuild:
    """Read every source of `cfg_data` (a DataConfig or a `data:` mapping), render and label the conversations with
    the tokenizer's chat template, fit them into `max_tokens` (`long_sessions`), window plain text, split train /
    held out and report. Bad rows are refused and counted, never fatal; a source that cannot be read raises
    DataError. With `cache_dir` the result is loaded from / stored in that folder (rulzllm.data.cache; `cache_write`
    False only reads) and the report says `cache`: hit | shared | miss | off. `shared_dir`: the folder all runs share
    (cache.shared_folder), looked into second and always written. `history` and `only_new`: a run that continues from
    an earlier one (module docstring)."""
    start = {} if history is None else {"history": history, "only_new": only_new}
    if cache_dir is not None or shared_dir is not None:
        from . import cache

        build = cache.cached_build(_build, cfg_data, tokenizer, max_tokens=max_tokens, cache_dir=cache_dir,
                                   write=cache_write, shared_dir=shared_dir, **start)
    else:
        build = _build(cfg_data, tokenizer, max_tokens=max_tokens, **start)
    build.history = history
    return build


def _build(cfg_data, tokenizer, *, max_tokens: int, collector=None, history=None,
           only_new: bool = False) -> DatasetBuild:
    """build_dataset without the cache. `collector` (rulzllm.datainspect.Collector) is told what became of every row:
    source(src) as each source starts, then keep_conversation / keep_window per sample and refuse per refused row or
    document; keep_part per later part of a long session, once the split is known (with keep_conversation's `left_out`
    before, when only the later parts of a row are used), and leave_out per sample that a `history` leaves out. It only
    watches: samples, report and fingerprint are the same with and without it."""
    cfg = _data_config(cfg_data)
    max_tokens = int(max_tokens)
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2")
    window = min(int(cfg.text_window), max_tokens)
    overlap = int(cfg.text_overlap)

    made: list[_Row] = []
    seen: set[str] = set()
    ledger = rows.Ledger(cfg.duplicates)
    ints = SharedInts()
    reports: list[report.SourceReport] = []
    later: dict[str, _Later] = {}  # long_sessions: parts, what follows a part one (by its sample id)
    for src_cfg in cfg.sources:
        src = formats.read_source(src_cfg.path, src_cfg.kind, cfg.detect)
        rep = report.SourceReport(str(src.path), str(src.file), src.kind, src.detected)
        reports.append(rep)
        rep.counts["read"] = src.read
        ledger.source(src)
        if cfg.long_sessions == "parts" and src.kind != "text":
            rep.parts = Counter()
        rep.extra = src.extra
        rep.first_task_row = src.first_task_row
        if collector is not None:
            collector.source(src)
            for where, reason in src.refused_rows:
                collector.refuse(where, reason)
        for reason, n in src.refused.items():
            for _ in range(n):
                rep.refuse(reason)
        kind = KIND_OF_FORMAT[src.kind]
        if src.kind == "text":
            if overlap >= window or window < 2:  # only a text source windows (the chat kinds ignore both)
                raise DataError(f"data.text_overlap ({overlap}) must be below the text window ({window}: "
                                f"text_window capped at max_tokens)")
            made += _text_samples(src, tokenizer, rep, seen, ledger, window=window, overlap=overlap, ints=ints,
                                  collector=collector, history=history)
        else:
            made += _conversation_samples(src, kind, tokenizer, rep, seen, ledger, max_tokens=max_tokens,
                                          long_sessions=cfg.long_sessions, ints=ints, later=later,
                                          collector=collector, history=history)

    # Only part ones are split, as with `cut`; the id of a later part stands for its session, and that of a sample
    # left out for the kept one it repeats.
    samples = [s for row in made if row.repeats is None for s in row.samples]
    documents = [row.document for row in made if row.repeats is None for _ in row.samples]
    keys = [(s.sample_id, s.task_id, doc) for s, doc in zip(samples, documents)]
    stands_for = {p.sample.sample_id: sid for sid, more in later.items() for p in more.parts}
    kept_as = ledger.stand_ins(documents)
    ids = [kept_as.get(x, x) for x in (stands_for.get(str(x), str(x)) for x in cfg.held_out.ids or [])]
    gone: dict[str, str] = {}  # what a history leaves out: sample id -> why
    if history is not None:
        from . import history as hist

        toks = {x.sample_id: hist.tokens_key(x.input_ids)
                for x in [*samples, *(p.sample for more in later.values() for p in more.parts)]}
        found = hist.split(keys, ledger.entries, ledger.row_of, toks,
                           {sid: [p.sample.sample_id for p in more.parts] for sid, more in later.items()}, history,
                           every=int(cfg.held_out.every), ids=ids, only_new=only_new,
                           names=None if cfg.held_out.stable else
                           [heldout.group_key(g, *k[1:]) for g, k in zip(heldout.first_ids(samples, documents), keys)])
        held, gone, info = found.held, found.gone, found.info
        counts = info["start"]
        counts.update(dict.fromkeys(("trained_before", "held_out_before", "new_train", "new_held_out", "mixed",
                                     "samples_left_out"), 0))
    elif cfg.held_out.stable:
        held, info = heldout.by_chat(keys, ledger.entries, {s.sample_id: s.input_ids for s in samples},
                                     every=int(cfg.held_out.every), ids=ids)
        if "copies_held_out" in info:
            log.info("Data: %d more sample(s) are held out because their chat or document shares text with a held-out "
                     "one", info["copies_held_out"])
    else:
        held, info = heldout.split(keys, every=int(cfg.held_out.every), ids=ids,
                                   same=heldout.first_ids(samples, documents))
        moved = heldout.copies(samples, held, documents)
        if moved:  # (in the report only when there are any)
            held |= moved
            info["groups_held_out"] += len({samples[i].input_ids for i in moved})
            info["copies_held_out"] = len(moved)
            log.warning("Data: %d training sample(s) are copies of held-out ones and were held out too, so the "
                        "held-out loss measures unseen text", len(moved))
    held_ids = {samples[i].sample_id for i in held}
    train, held_out = [], []
    added: set[tuple] = set()  # (input_ids, labels) of the later parts in `train`
    gone_rows: dict[str, str] = {}  # of the rows not used for that: sample id -> rows.LEFT_OUT or TRAINED_BEFORE
    for row in made:
        first, rep = row.samples[0].sample_id, row.rep
        more = later.get(first)
        is_held = (row.repeats or first) in held_ids
        use = [] if row.repeats is not None else row.samples
        if history is not None:
            of_row = use + [p.sample for p in more.parts] if more is not None else use
            known = (history.look("content", row.entry.content) is not None
                     or all(history.look("tokens", toks[s.sample_id]) for s in (use if is_held else of_row)))
            for s in use:
                if s.sample_id in gone and collector is not None:
                    collector.leave_out(s)
            use = [s for s in use if s.sample_id not in gone]
            if more is not None:
                more.parts = [p for p in more.parts if p.sample.sample_id not in gone]
        if use:
            row.keep(use)
            for s in use:
                to_held = s.sample_id in held_ids
                (held_out if to_held else train).append(s)
                rep.split(to_held, s.n_trained)
        elif is_held or more is None or all((p.sample.input_ids, p.sample.labels) in added for p in more.parts):
            if row.repeats is not None:
                row.refuse(row.why)
            else:
                row.refuse(gone[first])
                gone_rows.update(dict.fromkeys((s.sample_id for s in row.samples), rows.LEFT_OUT if
                                               gone[first] == hist.OUT_MIXED else rows.TRAINED_BEFORE))
                counts["mixed" if gone[first] == hist.OUT_MIXED else "trained_before"] += 1
            continue  # nothing of the row is used
        else:
            row.keep_rest()
        if history is not None:
            counts[("held_out_before" if known else "new_held_out") if is_held else
                   "trained_before" if known else "new_train"] += 1
            counts["samples_left_out"] += sum(s.sample_id in gone for s in of_row)
        if more is not None:
            _add_later(more, row.samples[0], is_held, rep, train, added, collector)

    settings = {"max_tokens": max_tokens, "long_sessions": cfg.long_sessions, "text_window": window,
                "text_overlap": overlap, "held_out_every": int(cfg.held_out.every)}
    rep_dict = report.assemble(reports, settings=settings, held_out=info, max_tokens=max_tokens)
    twice = rep_dict["duplicates"] = ledger.report(held_ids, gone_rows)
    if twice["split_chats"] and not cfg.held_out.stable:  # whether data.held_out.stable could hold anything out
        _, unit = heldout.linked_groups(ledger.entries, {s.sample_id: s.input_ids for s in samples})
        twice["all_linked"] = len(set(unit.values())) == 1
    fp = fingerprint(train, held_out, cfg, getattr(tokenizer, "chat_template", None), max_tokens=max_tokens)
    return DatasetBuild(train=train, held_out=held_out, report=rep_dict, fingerprint=fp,
                        rows=ledger.rows(held_ids, gone_rows))


@dataclass
class _Row:
    """A conversation or a text document in build order, waiting for the split."""
    samples: list[Sample]     # a conversation's one (`parts`: its first), a document's windows
    rep: report.SourceReport
    entry: rows.Entry
    keep: Callable[[list[Sample]], None]  # tell the report that the row is used, with these of its samples
    refuse: Callable[[str], None]         # ... that nothing of it is used, and why
    keep_rest: Callable[[], None] | None = None  # ... that only later parts of a long conversation are
    document: str | None = None  # a document's name (the held-out group of its windows)
    # A long conversation whose first part is left out as a repeat (data.duplicates: drop); its later parts may still be
    # of use. The sample it repeats, whose side it shares, and why the row is refused when they are not
    repeats: str | None = None
    why: str = ""


@dataclass
class _Part:
    """A later part, waiting for the split."""
    sample: Sample
    number: int               # 2, 3, ...
    turns_trained: int
    turns_unstable: int
    note: tuple | None        # the collector's (datainspect.Collector.note)


@dataclass
class _Later:
    """What cutting.later_parts made of a conversation."""
    parts: list[_Part]
    turns_unstable: int       # turns taken that are in no part


def _add_later(more: _Later, first: Sample, is_held: bool, rep: report.SourceReport, train: list[Sample],
               added: set[tuple], collector) -> None:
    """Append the later parts of `first` to `train`, unless it is held out: then they are only counted."""
    if is_held:
        rep.parts["held_out_sessions"] += bool(more.parts)
        return
    before = len(train)
    for p in more.parts:
        s = p.sample
        if (s.input_ids, s.labels) in added:
            rep.parts["repeats"] += 1
            continue
        added.add((s.input_ids, s.labels))
        train.append(s)
        rep.keep_part(len(s.input_ids), s.n_trained, p.turns_trained, p.turns_unstable)
        if collector is not None:
            collector.keep_part(s, first.sample_id, p.number, p.note)
    rep.parts["sessions"] += len(train) > before
    rep.take_turns(0, more.turns_unstable)


AHEAD_ROWS = 256  # conversations tokenized in one call, as long as their messages stay within AHEAD_CHARS
AHEAD_CHARS = 2_000_000
WORKER_ROWS, WORKER_CHARS = 64, 400_000  # the same for a group that goes to a worker process (pool.py)


def _groups(src_rows: list, most_rows: int, most_chars: int):
    """The rows in lists of up to `most_rows`, as long as their messages stay within `most_chars` (one row at least)."""
    start = 0
    while start < len(src_rows):
        end, chars = start, 0
        while end < len(src_rows) and end - start < most_rows and (end == start or chars < most_chars):
            # everything in a message: in an agent session most of the text can be in the tool calls
            chars += sum(len(v if isinstance(v, str) else str(v)) for m in src_rows[end].messages for v in m.values())
            end += 1
        yield src_rows[start:end]
        start = end


def _looking_ahead(src_rows: list, pieces: Pieces):
    """The rows, one by one; the text of each group of them is tokenized together before its first (Pieces)."""
    for group in _groups(src_rows, AHEAD_ROWS, AHEAD_CHARS):
        if len(group) > 1:
            pieces.look_ahead([(row.messages, row.tools) for row in group])
        yield from group
    pieces.look_ahead([])


def _rows_encoded(src: formats.SourceRead, tokenizer, pieces: Pieces, **settings):
    """(row, what a worker process made of it: pool.encode) of every row, in order. The second is None when this process
    is to do it: a small source, or workers that failed."""
    from . import pool

    done, n = 0, pool.workers(src)
    if n:
        log.info("Data: %d worker processes prepare %s", n, src.name)
        groups = _groups(src.rows, WORKER_ROWS, WORKER_CHARS)
        try:
            with closing(pool.encode(groups, tokenizer, n, **settings)) as answers:
                for answer in answers:
                    yield src.rows[done], answer
                    done += 1
        except pool.PoolError as e:
            log.warning("Data: the worker processes failed (%s); this process prepares the other %d rows of %s", e,
                        len(src.rows) - done, src.name)
    for row in _looking_ahead(src.rows[done:], pieces):
        yield row, None


def _conversation_samples(src: formats.SourceRead, kind: str, tokenizer, rep: report.SourceReport, seen: set[str],
                          ledger: rows.Ledger, *, max_tokens: int, long_sessions: str, ints: SharedInts,
                          later: dict[str, _Later], collector=None, history=None) -> list[_Row]:
    """The first sample of every kept row. With `parts` the samples after it go into `later`."""
    def refuse(index: int, reason: str, full_length: int | None = None, *, source: int = ledger.here) -> None:
        rep.refuse(reason, full_length)
        if collector is not None:  # (told its source: a row whose first part is left out is refused after the split)
            collector.refuse(index, reason, full_length, source)

    out = []
    pieces = Pieces(tokenizer)
    for row, answer in _rows_encoded(src, tokenizer, pieces, max_tokens=max_tokens, long_sessions=long_sessions,
                                     messages=collector is not None):
        sid = sample_id(src.name, row.index, row.content_hash)
        if sid in seen:
            refuse(row.index, REFUSE_DUPLICATE)
            continue
        enc = answer[0] if answer is not None else cutting.encode_conversation(
            tokenizer, row.messages, row.tools, max_tokens=max_tokens, long_sessions=long_sessions, pieces=pieces)
        if isinstance(enc, cutting.Refusal):
            refuse(row.index, enc.reason, enc.full_length)
            continue
        seen.add(sid)
        has_parts = long_sessions == "parts" and enc.cut is not None
        s = Sample(sample_id=sid, source=str(src.file), kind=kind, task_id=row.task_id, input_ids=ints(enc.input_ids),
                   labels=ints(enc.labels), n_trained=enc.n_trained, cut=enc.cut)
        repeats = ledger.repeats(s)
        entry = rows.Entry(ledger.here, row.index, *rows.content_keys(row.messages, row.tools),
                           *rows.ids_of(row.meta), row.task_id)
        if history is not None and history.look("content", entry.content) is None:
            entry.earlier = history.earlier(rows.shorter_conversations(row.messages, row.tools))
        copy = ledger.note(entry, [s], [repeats])
        why = REFUSE_COPY if copy else REFUSE_SAME
        dropped = repeats is not None and ledger.drop
        if dropped and not has_parts:
            refuse(row.index, why, enc.full_length)
            continue
        light = dataclasses.replace(enc, input_ids=s.input_ids, labels=s.labels, messages=[], spans=[])
        out.append(_Row([s], rep, entry, lambda _, enc=light, rep=rep: rep.keep_conversation(enc),
                        partial(refuse, row.index, full_length=enc.full_length),
                        partial(rep.keep_rest, enc.turns_total, enc.full_length),
                        repeats=repeats if dropped else None, why=why))
        if collector is not None:
            collector.keep_conversation(s, row.index, enc, left_out=dropped)
        if has_parts:
            encs, unstable = answer[1] if answer is not None else cutting.later_parts(
                tokenizer, row.messages, row.tools, enc, max_tokens=max_tokens,
                last_reply=formats.is_chat_export(row.meta), pieces=pieces)
            later[sid] = _Later([_Part(
                Sample(sample_id=sample_id(src.name, row.index, f"{row.content_hash}\x00part {k}"),
                       source=str(src.file), kind=kind, task_id=row.task_id, input_ids=ints(e.input_ids),
                       labels=ints(e.labels), n_trained=e.n_trained, cut=e.cut),
                k, e.turns_trained, e.turns_unstable, None if collector is None else collector.note(e))
                for k, e in enumerate(encs, 2)], unstable)
    return out


def _text_samples(src: formats.SourceRead, tokenizer, rep: report.SourceReport, seen: set[str], ledger: rows.Ledger,
                  *, window: int, overlap: int, ints: SharedInts, collector=None, history=None) -> list[_Row]:
    """The windows of every kept document; the document's name is the held-out group of all of them."""
    def refuse(doc, reason: str, full_length: int, *, source: int = ledger.here) -> None:
        rep.refuse(reason, full_length)
        if collector is not None:
            collector.refuse(doc.name, reason, full_length, source)

    out = []
    for doc in src.docs:
        ids = cutting.document_ids(tokenizer, doc.text)
        wins = cutting.text_windows(ids, window=window, overlap=overlap)
        if not wins:
            refuse(doc, cutting.REFUSE_TOO_SHORT, len(ids))
            continue
        made = []
        for w, (_, chunk, labels) in enumerate(wins):
            sid = sample_id(doc.name, w, hashlib.sha256(_int_bytes(chunk)).hexdigest())
            n_trained = sum(1 for x in labels[1:] if x != cutting.IGNORE)
            made.append(Sample(sample_id=sid, source=str(doc.path), kind="text", task_id=None,
                               input_ids=ints(chunk), labels=ints(labels), n_trained=n_trained, cut=None))
        new = [(w, s) for w, s in enumerate(made, 1) if s.sample_id not in seen]
        made = [s for _, s in new]
        if not made:
            refuse(doc, REFUSE_DUPLICATE, len(ids))
            continue
        seen.update(s.sample_id for s in made)
        repeats = [ledger.repeats(s) for s in made]
        entry = rows.Entry(ledger.here, doc.name, rows.text_key(doc.text))
        if history is not None and history.look("content", entry.content) is None:
            entry.earlier = history.earlier(rows.shorter_texts(doc.text))
        copy = ledger.note(entry, made, repeats)
        if ledger.drop:  # as with a longer version above: the windows that say something new stay
            new = [x for x, of in zip(new, repeats) if of is None]
            made = [s for _, s in new]
            if not made:
                refuse(doc, REFUSE_COPY if copy else REFUSE_SAME, len(ids))
                continue
        if collector is not None:
            for w, s in new:
                collector.keep_window(s, doc.name, w)
        out.append(_Row(made, rep, entry, lambda use, n=len(ids): rep.keep_document(
            n, [(len(s.input_ids), s.n_trained) for s in use]),
            lambda reason, doc=doc, n=len(ids): refuse(doc, reason, n), document=doc.name))
    return out
