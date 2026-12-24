"""What a data row is, wherever it stands: the same conversation in another file, line or export has the same `content`.

    content, asked = content_keys(messages, tools)     # of a Row as formats.py read it
    ledger = Ledger("keep")                            # the build notes every row it kept or left out as a repeat
    write(job, build)                                  # <job>/data_rows.json, for the trainer
    doc = read(job)                                    # None when it is missing, damaged or of another version

- `content` covers the messages and the tools as the trainer reads them, and nothing else: no meta (renaming a chat or
  rating a reply changes none of the trained text), no file name, no line. A document's covers its text.
- `asked` is the same without the last answer, so rows that answer one request alike or not share it. Its digits are
  the first ones of the key evals/preference.py finds a pair's request by.
- `id` and `session` are the ids LLM Suite's exports write (ids_of). They never decide that a row is left out: ids
  can collide or mean nothing in files from elsewhere.

data_rows.json is a record of what a run trained and held out, one line per row that was kept or left out as a repeat of
a kept one; refused rows are in neither set and not listed. Its `split` is train or held_out; a run that continues from
an earlier one (start.run, history.py) also lists the rows it left out for that: trained_before, or left_out when their
group had been both trained and held out. It holds hashes, ids, task ids, file names and document names, never text,
titles or folders. Nothing needs it for a resume, but a run that continues from this one reads it. The keys are
compared between runs: if formats.py ever reads a conversation differently, raise VERSION (tests/test_data_rows.py
pins one key of each kind).

No torch here: the WebUI may read the file.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

FORMAT = "rulzllm-data-rows"
VERSION = 1
FILE = "data_rows.json"
COLUMNS = ("source", "at", "content", "asked", "id", "session", "task", "split")
KEEP, DROP = "keep", "drop"  # data.duplicates, as rulzllm.config has them
TRAIN, HELD_OUT, LEFT_OUT, TRAINED_BEFORE = "train", "held_out", "left_out", "trained_before"  # `split`
EXAMPLES = 20  # of each kind in the report


# ------------------------------------------------------------------------------------------------ keys
def _bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8", "surrogatepass") + b"\x00"


def add(h, obj):
    """The sha256 `h` with one more JSON value in it (a NUL ends it: JSON text never holds one). A lone surrogate, which
    a tool call's arguments can hide until they are parsed, is hashed as it is; the tokenizer refuses such a row."""
    h.update(_bytes(obj))
    return h


def key(h, last) -> str:
    """The key of what `h` holds (left as it is) and one last value."""
    return add(h.copy(), last).hexdigest()


def content_keys(messages: list[dict], tools) -> tuple[str, str | None]:
    """(content, asked) of a conversation; `asked` is None when it does not end with an answer."""
    h, asked = hashlib.sha256(), None
    for i, m in enumerate(messages, 1):
        if i == len(messages) and m.get("role") == "assistant":
            asked = key(h, tools or None)[:32]
        add(h, m)
    return key(h, tools or None)[:32], asked


def text_key(text: str) -> str:
    """`content` of a document; never that of a conversation, whose hash begins with a JSON object."""
    return hashlib.sha256(b"text\x00" + text.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def shorter_conversations(messages: list[dict], tools):
    """`content` of the conversation as it was after each message before the last, the shortest first: a session that
    went on had one of these."""
    h, end = hashlib.sha256(), _bytes(tools or None)
    for m in messages[:-1]:
        add(h, m)
        then = h.copy()
        then.update(end)
        yield then.hexdigest()[:32]


def shorter_texts(text: str):
    """`content` of a document as it was when it ended before or after any of its spaces and line ends."""
    h, at = hashlib.sha256(b"text\x00"), 0
    for space in re.finditer(r"\s", text):
        for end in space.span():
            if at < end < len(text):
                h.update(text[at:end].encode("utf-8", "surrogatepass"))
                at = end
                yield h.hexdigest()[:32]


def ids_of(meta: dict) -> tuple[str | None, str | None]:
    """(id, session) of a row by the meta of LLM Suite's exports: Reverse Engineering writes `conversation`; Chat `chat`
    and `id` (one row per reply); Writing `id` and `action`; a dataset run `id` and `run`. (None, None) for any other
    row: an `id` alone can be anything. A chat that is in both the first two exports has one session."""
    def text(k):
        v = meta.get(k)
        return v if isinstance(v, str) and v else None

    if text("conversation"):
        return text("conversation"), text("conversation")
    if text("chat"):
        return text("id"), text("chat")
    if text("id") and (text("action") or text("run")):
        return text("id"), text("id")
    return None, None


# ------------------------------------------------------------------------------------------------ the build's rows
@dataclass
class Entry:
    """A row the build kept, or left out because its sample stands for it already."""
    source: int                 # position in cfg.sources
    at: int | str               # line (formats.Row.index), or the name of a text document
    content: str
    asked: str | None = None
    id: str | None = None
    session: str | None = None
    task: str | None = None
    samples: tuple[str, ...] = ()  # its sample (a document: its windows); for one left out, the kept one it repeats
    sample_id: str = ""         # the first of them that is its own, else the first: its side of the split is the row's
    earlier: str | None = None  # start.run: the side a shorter version of it stood on (history.History.earlier)


class Ledger:
    """The rows of a build in order, and which of them repeat an earlier one. It decides nothing by itself: the build
    leaves out what `repeats` names when `drop` is on.

    A sample repeats an earlier one that has the same tokens and labels, unless its row brings a task id the earlier
    ones do not have: Task scores and the split need that one. Tokens decide, not `content`, so nothing is ever left
    out that is not trained or measured word for word elsewhere: equal content can render differently (the order of a
    tool call's arguments), and different content the same (two long chats cut to the same start)."""

    def __init__(self, rule: str = KEEP):
        self.drop = rule == DROP
        self.names: list[str] = []
        self.entries: list[Entry] = []
        self._kept: dict[tuple, dict[str | None, str]] = {}  # what a sample is -> {task: id of the first one}
        self._first: dict[str, Entry] = {}                   # content -> the first row that has it
        self._ids: dict[str, dict[str, Entry]] = {}          # id -> {content: the first row}
        self._copied: set[str] = set()
        self._counts = dict.fromkeys(("copies", "across_sources", "same", "samples", "trained_tokens", "versions"), 0)
        self._examples: dict[str, list] = {"copies": [], "same": [], "versions": []}
        self._of: dict[str, Entry] = {}                      # sample id -> its row
        self._left_out: dict[str, str] = {}                  # sample id -> the kept one it repeats

    def source(self, src) -> None:
        self.names.append(src.name)

    @property
    def here(self) -> int:
        return len(self.names) - 1

    def repeats(self, s) -> str | None:
        """The id of the kept sample that `s` repeats; None when there is none, and `s` counts as kept from now on."""
        same = self._kept.setdefault((s.kind == "text", s.input_ids, s.labels), {})
        first = same.get(s.task_id) or (next(iter(same.values()), None) if s.task_id is None else None)
        if first is None:
            same[s.task_id] = s.sample_id
        return first

    def note(self, e: Entry, samples: list, repeats: list[str | None]) -> bool:
        """Take down a row that became `samples`, with what `repeats` said of each. Returns whether the row is an exact
        copy: its content was there before and every sample repeats one."""
        again = [(s, of) for s, of in zip(samples, repeats) if of is not None]
        if self.drop:
            self._left_out.update((s.sample_id, of) for s, of in again)
        e.samples = tuple(self._left_out.get(s.sample_id, s.sample_id) for s in samples)
        e.sample_id = next((s.sample_id for s in samples if s.sample_id not in self._left_out), e.samples[0])
        self.entries.append(e)
        for s in samples:
            self._of.setdefault(s.sample_id, e)
        first = self._first.setdefault(e.content, e)
        copy = first is not e and len(again) == len(samples)
        if again:
            n = self._counts
            n["samples"] += len(again)
            n["trained_tokens"] += sum(s.n_trained for s, _ in again)
            if copy:
                n["copies"] += 1
                n["across_sources"] += first.source != e.source
                self._copied.add(e.content)
            else:
                n["same"] += len(again)
            self._example("copies" if copy else "same", first if copy else self._of[again[0][1]], e)
        if e.id is not None:
            seen = self._ids.setdefault(e.id, {})
            if seen and e.content not in seen:
                self._counts["versions"] += 1
                self._example("versions", next(iter(seen.values())), e)
            seen.setdefault(e.content, e)
        return copy

    def row_of(self, sample_id: str) -> Entry:
        """The row a sample was made of, also when the sample was left out as a repeat."""
        return self._of[sample_id]

    def stand_ins(self, documents) -> dict[str, str]:
        """{id of a sample or name of a document that was left out: id of a kept sample that stands for it}, for the
        ids `held_out.ids` names. `documents`: the names of those that are kept."""
        out, kept = dict(self._left_out), set(documents)
        for e in self.entries:
            if isinstance(e.at, str) and e.at not in kept:
                out.setdefault(e.at, e.sample_id)
        return out

    def _example(self, what: str, a: Entry, b: Entry) -> None:
        if len(self._examples[what]) < EXAMPLES:
            self._examples[what].append([[a.source, a.at], [b.source, b.at]])

    def report(self, held: set[str], gone=()) -> dict:
        """The data report's `duplicates` block (report.py); `held`: the ids of the held-out samples, `gone`: those of
        the rows a continued run left out."""
        sides: dict[str, set[bool]] = {}
        for e in self.entries:
            if e.session and e.sample_id not in gone:
                sides.setdefault(e.session, set()).add(e.sample_id in held)
        return {"rule": DROP if self.drop else KEEP, **self._counts, "rows_copied": len(self._copied),
                "split_chats": sum(1 for s in sides.values() if len(s) == 2), "examples": self._examples}

    def rows(self, held: set[str], gone: dict[str, str] | None = None) -> dict:
        """What data_rows.json says of the data: the sources' names and one list per row, in the order of COLUMNS.
        `gone`: Entry.sample_id -> the `split` of a row that a continued run left out."""
        gone = gone or {}
        return {"sources": self.names,
                "rows": [[e.source, e.at, e.content, e.asked, e.id, e.session, e.task,
                          HELD_OUT if e.sample_id in held else gone.get(e.sample_id, TRAIN)] for e in self.entries]}


# ------------------------------------------------------------------------------------------------ the file
def write(job, build) -> Path:
    """Write <job>/data_rows.json for a DatasetBuild; one that says the same is left as it is. Raises OSError."""
    from .cache import _replace, _tmp

    path = Path(job) / FILE
    doc = {"format": FORMAT, "version": VERSION, "fingerprint": build.fingerprint,
           "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "columns": list(COLUMNS),
           **build.rows}
    old = read(job)
    if old is not None and {**old, "created": doc["created"]} == doc:
        return path
    tmp = _tmp(path)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        _replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def read(job) -> dict | None:
    """The row file of a job dir: {fingerprint, created, columns, sources, rows}; None when there is no usable one.
    Whoever uses it compares `fingerprint` with the run's: the file may be left from an earlier run in the folder."""
    try:
        doc = json.loads((Path(job) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    ok = (isinstance(doc, dict) and doc.get("format") == FORMAT and doc.get("version") == VERSION
          and doc.get("columns") == list(COLUMNS) and isinstance(doc.get("fingerprint"), str)
          and isinstance(doc.get("sources"), list) and isinstance(doc.get("rows"), list)
          and all(isinstance(r, list) and len(r) == len(COLUMNS) for r in doc["rows"]))
    return doc if ok else None
