"""What earlier runs trained and held out, for a run that continues from one of them (config `start`, rulzllm.starting).

    h, texts = of_run(job, fingerprint, cfg.data, name="run-a", step=150)   # one run; HistoryUnknown
    h.merge(older)                                                          # with everything before it
    found = split(keys, entries, row_of, tokens, parts, h, every=8)         # the held-out split of the run after it

A History is a set of keys per side (trained, held_out) and kind: `content`, `asked`, `id`, `session` and `task` of its
rows (rows.py), `document` (a text document's name), and `tokens`, the hash of a sample's input_ids (tokens_key). It
is a union over all generations: a row only a grandparent trained is in no list of the parent. Hashes, ids and names
only, never text.

The rules of a continued run's split (split):
- A text an earlier run trained is never held out, one an earlier run held out is never trained.
- A row stood where its own content or tokens stood; of a document every window counts. A text no run has seen takes
  the side of a shorter version of itself, of its id and of its chat (an id or a chat on both sides says nothing).
- Groups are named and linked as without a history (heldout.py), and a group goes to one side as a whole: the one its
  rows, its task, its document name and, with data.held_out.stable, its chat stood on. A group that stood on both is
  left out. Only a group no run has seen is picked by its hash, 1 in `every`.
- `only_new` (start.data: new) also leaves out every sample that was trained already, and all of a row whose content
  was, whatever its length limit then.

These rules decide the data of every continued run: changing them makes those runs refuse to resume
(tests/test_history.py pins fingerprints).

No torch here: the WebUI may read a history.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from . import rows

FORMAT = "rulzllm-history"
VERSION = 1
KINDS = ("content", "asked", "id", "session", "task", "document", "tokens")
TRAINED, HELD_OUT = SIDES = ("trained", "held_out")
ALL, NEW = "all", "new"  # start.data, as rulzllm.config has them
OUT_MIXED = "an earlier run had its group both in training and held out"
OUT_TRAINED = "already trained by an earlier run"
OUT_HELD = "a later part an earlier run held out"  # (its row stays: never a reason in the report)


class HistoryUnknown(ValueError):
    """What an earlier run trained and held out cannot be worked out; the message says why."""


def tokens_key(input_ids) -> str:
    """The `tokens` key of a sample: 32 hex digits over its input_ids as int32 (little-endian)."""
    from . import _int_bytes

    raw = input_ids.astype("<i4").tobytes() if hasattr(input_ids, "astype") else _int_bytes(input_ids)
    return hashlib.sha256(raw).hexdigest()[:32]


@dataclass
class History:
    sides: dict[str, dict[str, set]] = field(default_factory=lambda: {s: {k: set() for k in KINDS} for s in SIDES})
    runs: list[dict] = field(default_factory=list)  # oldest first: {name, step, how, rows, tokens, no_task}
    unknown: bool = False                           # what one of the runs trained is not known: this is a part of it

    def add(self, side: str, **keys) -> None:
        for kind, value in keys.items():
            if value is not None:
                self.sides[side][kind].add(value)

    def merge(self, older: "History") -> "History":
        """This history with that of the runs before it."""
        for side in SIDES:
            for kind in KINDS:
                self.sides[side][kind] |= older.sides[side][kind]
        self.runs = older.runs + self.runs
        self.unknown = self.unknown or older.unknown
        return self

    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": VERSION, "unknown": self.unknown, "runs": self.runs,
                **{s: {k: sorted(self.sides[s][k]) for k in KINDS} for s in SIDES}}

    @classmethod
    def from_dict(cls, d) -> "History":
        """The inverse of to_dict; ValueError, KeyError or TypeError for anything else."""
        if not isinstance(d, dict) or d.get("format") != FORMAT or d.get("version") != VERSION:
            raise ValueError("not a history of this version")
        return cls({s: {k: set(d[s][k]) for k in KINDS} for s in SIDES}, list(d["runs"]), bool(d["unknown"]))

    @property
    def digest(self) -> str:
        """A sha256 of what the split depends on (not the names of the runs)."""
        d = self.to_dict()
        del d["runs"]
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode("ascii")).hexdigest()

    # ---- looking up
    def look(self, kind: str, value) -> str | None:
        """The side a text (`content` or `tokens`) stood on; trained when it stood on both: the model has seen it."""
        return next((s for s in SIDES if value in self.sides[s][kind]), None)

    def where(self, kind: str, value) -> set[str]:
        """The sides a name (an id, chat, task or document) stood on."""
        return set() if value is None else {s for s in SIDES if value in self.sides[s][kind]}

    def earlier(self, versions: Iterable[str]) -> str | None:
        """The side of the last of `versions` (rows.shorter_conversations or shorter_texts) an earlier run had."""
        side = None
        for content in versions:
            side = self.look("content", content) or side
        return side

    def side(self, e: rows.Entry, tokens: list[str]) -> set[str]:
        """The sides one row stood on, by itself (module docstring); `tokens`: of its sample or its windows. Both when
        its content and its tokens, or a shorter version and its id, stood on different sides."""
        own = {self.look("content", e.content), *(self.look("tokens", t) for t in tokens)} - {None}
        if own:
            return own
        named = next((s for s in (self.where("id", e.id), self.where("session", e.session)) if len(s) == 1), set())
        return ({e.earlier} - {None}) | named


# ------------------------------------------------------------------------------------------------ the split
@dataclass
class Split:
    held: set[int]          # indices of the held-out samples
    gone: dict[str, str]    # sample id (later parts too) -> why it is left out
    info: dict              # for the report, as heldout.split's


def split(keys: list[tuple], entries: list[rows.Entry], row_of: Callable[[str], rows.Entry], tokens: dict[str, str],
          parts: dict[str, list[str]], history: History, *, every: int, ids=(), names: list[str] | None = None,
          only_new: bool = False) -> Split:
    """The split of a run with a history. `keys`: (sample id, task id, document) per sample; `entries`, `row_of`:
    rows.Ledger's; `parts`: a conversation's sample id -> those of its later parts; `tokens`: tokens_key of them all;
    `names`: the group of every sample, None for the groups of data.held_out.stable."""
    from . import heldout

    if names is None:
        groups, unit = heldout.linked_groups(entries, tokens)
    else:
        name = {k[0]: g for k, g in zip(keys, names)}
        groups = [name[e.sample_id] for e in entries]
        unit = heldout.link(groups, ((e.content, *(tokens[s] for s in e.samples)) for e in entries))
    unit_of = {id(e): unit[g] for e, g in zip(entries, groups)}
    sides: dict[str, set[str]] = {}
    for e in entries:
        s = sides.setdefault(unit_of[id(e)], set())
        s |= history.side(e, [tokens[x] for x in e.samples]) | history.where("task", e.task)
        if isinstance(e.at, str):
            s |= history.where("document", e.at)
        elif names is None:
            s |= history.where("session", e.session)

    gone: dict[str, str] = {}
    trains = False  # whether a group that was trained before has something left to train
    kept = {k[0] for k in keys}
    for sid in dict.fromkeys([*(k[0] for k in keys), *parts]):
        e = row_of(sid)
        side = sides[unit_of[id(e)]]
        whole = only_new and history.look("content", e.content) == TRAINED
        for x in ([sid] if sid in kept else []) + parts.get(sid, []):
            was = history.look("tokens", tokens[x])
            if len(side) == 2:
                gone[x] = OUT_MIXED
            elif only_new and (whole or was == TRAINED):
                gone[x] = OUT_TRAINED
            elif was == HELD_OUT and x != sid:
                gone[x] = OUT_HELD
            elif side == {TRAINED}:
                trains = True

    new = {u for u, s in sides.items() if not s}
    holds = {u for u, s in sides.items() if s == {HELD_OUT}}
    mine = [unit_of[id(row_of(k[0]))] for k in keys]
    wanted, matched, named, refused = {str(x) for x in ids or ()}, set(), set(), set()
    for key, u in zip(keys, mine):
        hit = wanted.intersection(k for k in key if k is not None)
        matched |= hit
        if hit and u in new:
            named.add(u)
        elif sides[u] == {TRAINED}:
            refused |= hit
    # auto_pick's two guards, where the earlier runs' groups do not see to it: something is held out, something trains
    every = int(every)
    picked = {u for u in new if every > 0 and heldout.key_hash(u) % every == 0}
    if every > 0 and new and not picked and not holds:
        picked = {min(new, key=heldout.key_hash)}
    if not trains and picked - named and picked | named == new:
        picked.remove(max(picked - named, key=heldout.key_hash))
    out = holds | picked | named
    held = {i for i, u in enumerate(mine) if u in out}
    info = {"every": every, "groups": len(unit), "groups_held_out": sum(1 for u in unit.values() if u in out),
            "groups_auto": len(picked), "ids": sorted(wanted), "ids_unmatched": sorted(wanted - matched),
            "tasks": sorted({keys[i][1] for i in held if keys[i][1]}),
            "documents": sorted({keys[i][2] for i in held if keys[i][2] and not keys[i][1]}),
            **({"by_chat": True} if names is None else {}),
            "start": {"data": NEW if only_new else ALL, "unknown": history.unknown, "ids_trained": sorted(refused),
                      "mixed_groups": sum(1 for s in sides.values() if len(s) == 2)}}
    return Split(held, gone, info)


# ------------------------------------------------------------------------------------------------ reading a run
def of_run(job, fingerprint: str, cfg_data, *, name: str, step: int,
           tokenizer: Callable | None = None) -> tuple[History, str | None]:
    """What the run in the folder `job` trained and held out, and a sha256 over the texts it held out (None when its
    data cache is gone, or it held out nothing). `fingerprint`: the data its checkpoint was trained on; `cfg_data`: its
    data settings.

    The rows come from its data_rows.json, else from its data cache (`how`: rows). A run made before 0.14.0 has no such
    list: then every sample its data cache names has to be found again in its source files (`how`: sources), where a
    text document needs the model's tokenizer (`tokenizer()` returns it). HistoryUnknown when a sample is not found,
    or nothing is there. The tokens are an addition from the data cache: without it, different texts that were cut to
    the same tokens go unseen (`tokens`: False). `no_task`: how many of the trained rows name no task (Task scores)."""
    from . import cache

    doc = rows.read(job)
    found = next(cache.entries(Path(job) / cache.CACHE_DIR, fingerprint), None)
    how, listed = "rows", None
    if doc is not None and doc["fingerprint"] == fingerprint:
        listed = doc["rows"]
    elif found is not None:
        listed = (found[1].get("rows") or {}).get("rows")
        if listed is None:
            how, listed = "sources", _from_sources(cfg_data, found[1]["samples"], tokenizer)
    if listed is None:
        raise HistoryUnknown(f"it has no list of its data ({rows.FILE}), and its data cache is gone")
    h, texts = History(), None
    side_of = {rows.TRAIN: TRAINED, rows.TRAINED_BEFORE: TRAINED, rows.HELD_OUT: HELD_OUT}
    for _source, at, content, asked, rid, session, task, where in listed:
        if where in side_of:
            h.add(side_of[where], content=content, asked=asked, id=rid, session=session, task=task,
                  document=at if isinstance(at, str) else None)
    tokens = cache.map_tokens(*found, tokens_key) if found is not None else None
    if tokens is not None:
        for sample, key in zip(found[1]["samples"], tokens):
            h.add(side_of[sample[6]], tokens=key)
        held = sorted(key for sample, key in zip(found[1]["samples"], tokens) if sample[6] == rows.HELD_OUT)
        texts = texts_key(held)
    h.runs = [{"name": name, "step": int(step), "how": how, "rows": len(listed), "tokens": tokens is not None,
               "no_task": sum(1 for r in listed if side_of.get(r[7]) == TRAINED and r[6] is None)}]
    return h, texts


def texts_key(tokens: Iterable[str]) -> str | None:
    """A sha256 over the tokens_keys of a held-out set, whatever their order; None for an empty one."""
    tokens = sorted(tokens)
    return hashlib.sha256("\n".join(tokens).encode("ascii")).hexdigest() if tokens else None


def _from_sources(cfg_data, samples: list[list], tokenizer: Callable | None) -> list[list]:
    """Rows as data_rows.json has them, read again from a run's source files, for the `samples` of its data cache.
    HistoryUnknown unless every one of them is found: a sample's id says the file, the line and the content."""
    from . import _int_bytes, cutting, formats, sample_id

    left = {s[0]: s for s in samples}
    has_parts = any(s[5] == cutting.LATER_PART for s in samples)
    out: list[list] = []

    def take(source: int, at, of_row: list[str], content: str, asked=None, rid=None, session=None) -> None:
        got = [left.pop(sid) for sid in of_row if sid in left]
        if got:
            out.append([source, at, content, asked, rid, session, got[0][3], got[0][6]])

    for n, s in enumerate(cfg_data.sources):
        try:
            src = formats.read_source(s.path, s.kind, cfg_data.detect)
        except (formats.DataError, OSError):
            continue
        for r in src.rows:
            of_row = [sample_id(src.name, r.index, r.content_hash)]
            if has_parts:  # (a continued run can have left out the first)
                of_row += [sample_id(src.name, r.index, f"{r.content_hash}\x00part {k}")
                           for k in range(2, 2 + sum(m.get("role") == "assistant" for m in r.messages))]
            take(n, r.index, of_row, *rows.content_keys(r.messages, r.tools), *rows.ids_of(r.meta))
        if not src.docs or tokenizer is None:
            continue
        tok, window = tokenizer(), min(int(cfg_data.text_window), int(cfg_data.max_tokens))
        for d in src.docs:
            wins = cutting.text_windows(cutting.document_ids(tok, d.text), window=window,
                                        overlap=int(cfg_data.text_overlap))
            take(n, d.name, [sample_id(d.name, w, hashlib.sha256(_int_bytes(ids)).hexdigest())
                             for w, (_, ids, _) in enumerate(wins)], rows.text_key(d.text))
    if left:
        raise HistoryUnknown(f"it was made before 0.14.0, so it has no list of its data, and {len(left)} of its "
                             f"{len(samples)} samples are not in its data files any more")
    return out
