"""What training sees, sample by sample: the data build written out as text for the Data page.

    inspect(cfg, tokenizer, out_dir)              # build and write (python -m rulzllm.prepare CONFIG --inspect DIR)
    index = load_index(out_dir)                   # None when there is no usable inspection
    segments = read_sample(out_dir, index, 0)     # [[trained 0 or 1, text], ...] of index["samples"][0]

The samples come from the trainer's own build (rulzllm.data._build), watched by a Collector, so what is shown is what is
trained. Only writing needs a tokenizer. Reading imports neither torch nor transformers: the WebUI does it.

Files in `out_dir`:

    samples-<random>.bin   MAGIC, then per sample its segments as zlib-compressed UTF-8 JSON
    index.json             everything else, written last; names its samples file, and where each sample is in it

Each inspection has a samples file of its own, so the one before stays whole until the new index takes its place; then
the old samples file and what killed runs left are deleted, and only files this module wrote. The files hold the user's
private text and nothing is written outside `out_dir`.
"""
from __future__ import annotations

import json
import re
import uuid
import zlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from .data import cache, cutting

FORMAT = "rulzllm-inspection"
VERSION = 1
INDEX = "index.json"
MAGIC = b"RZLLM-SAMPLES-1\n"
HEAD = b'{"format": "' + FORMAT.encode() + b'"'  # how an index of ours begins
_SAMPLES_NAME = re.compile(r"samples-[0-9a-f]{12}\.bin")
_INDEX_TMP = re.compile(re.escape(INDEX) + r"\.\d+-[0-9a-f]{8}\.tmp")

# The line LLM Suite puts in the place of an older tool result's middle (compactToolResult in its src/shared/tools.ts;
# its wording has not changed since the feature was added).
SHORTENED = re.compile(r"^\[… [\d,]+ characters of this older tool result omitted to save context; "
                       r"call the tool again if you need them …\]\r?$", re.M)


class InspectError(ValueError):
    """An inspection that cannot be read or written; the message is shown to the user."""


# ------------------------------------------------------------------------------------------------ watching the build
@dataclass
class Kept:
    """Where a sample comes from and what the final tokens do not tell."""
    source: int                 # index in cfg.sources
    line: int | None            # the row's index in its file (formats.Row.index); None for a text document
    document: str | None = None
    window: int | None = None   # 1-based, of a text document
    full_length: int | None = None   # a conversation's tokens before any cut
    part: int | None = None     # 2, 3, ... of a later part (long_sessions: parts)
    left_out: bool = False      # not used itself, only its later parts can be: a first part that repeats another
    #                             row's (duplicates: drop), or a sample an earlier run settled (leave_out)
    turns: int = 0              # trained assistant turns
    shortened_turns: int = 0    # those whose tool results just before were shortened (shortened_turns())
    shortened_tokens: int = 0   # the trained tokens of these


def shortened_turns(messages: list[dict], spans, labels) -> tuple[int, int]:
    """(trained assistant turns that answer a shortened tool result, their trained tokens) of a labelled conversation:
    `spans` as template.Labelled has them. Only the tool messages directly before a turn count, so neither the words in
    a user's or the model's own message nor an earlier, untrained turn's results do. The model that wrote the turn had
    usually seen the whole result."""
    turns = tokens = 0
    for i, start, end in spans:
        j = i - 1
        while j >= 0 and messages[j].get("role") == "tool":
            content = messages[j].get("content")
            if isinstance(content, str) and SHORTENED.search(content):
                turns += 1
                tokens += sum(1 for x in labels[start:end] if x != cutting.IGNORE)
                break
            j -= 1
    return turns, tokens


class Collector:
    """Takes down what a build did with every row (the `collector` of rulzllm.data._build)."""

    def __init__(self):
        self.sources: list[dict] = []
        self.kept: dict[str, Kept] = {}  # by sample id, in build order
        self.refused: list[dict] = []
        self.parts: dict[str, list[str]] = {}  # part one's id -> its later parts', in order

    def source(self, src) -> None:
        unit = "document" if src.kind == "text" else "row" if _is_array(src.file) else "line"
        self.sources.append({"path": str(src.path), "file": str(src.file), "kind": src.kind, "detected": src.detected,
                             "unit": unit, "first_task_row": src.first_task_row})

    def keep_conversation(self, sample, line: int, enc, *, left_out: bool = False) -> None:
        turns, shortened, tokens = self.note(enc)
        self.kept[sample.sample_id] = Kept(len(self.sources) - 1, line, full_length=enc.full_length, turns=turns,
                                           left_out=left_out, shortened_turns=shortened, shortened_tokens=tokens)

    def note(self, enc) -> tuple[int, int, int]:
        """What keep_part needs of a later part, taken while its messages are still there."""
        return enc.turns_trained, *shortened_turns(enc.messages, enc.spans, enc.labels)

    def keep_part(self, sample, first_id: str, number: int, note: tuple[int, int, int]) -> None:
        """Part `number` of the conversation whose part one is `first_id`. Told after the split, and only of a part
        that is trained."""
        one, (turns, shortened, tokens) = self.kept[first_id], note
        self.kept[sample.sample_id] = Kept(one.source, one.line, full_length=one.full_length, part=number, turns=turns,
                                           shortened_turns=shortened, shortened_tokens=tokens)
        self.parts.setdefault(first_id, []).append(sample.sample_id)

    def in_order(self):
        """(sample id, Kept) in build order, the later parts of a conversation right after its first."""
        for sid, k in self.kept.items():
            if k.part is None:
                if not k.left_out:
                    yield sid, k
                yield from ((x, self.kept[x]) for x in self.parts.get(sid, ()))

    def keep_window(self, sample, document: str, window: int) -> None:
        self.kept[sample.sample_id] = Kept(len(self.sources) - 1, None, document, window)

    def leave_out(self, sample) -> None:
        """A sample told before that a continued run does not use, because of what an earlier run did with it. When
        nothing of its row is used, refuse follows."""
        self.kept[sample.sample_id].left_out = True

    def refuse(self, where: int | str, reason: str, length: int | None = None, source: int | None = None) -> None:
        line, document = (None, where) if isinstance(where, str) else (int(where), None)
        source = len(self.sources) - 1 if source is None else source
        self.refused.append({"source": source, "line": line, "document": document, "reason": reason,
                             "length": length})


def _is_array(file) -> bool:
    """Whether a row's number counts the elements of one JSON array, not lines (formats.iter_json_rows)."""
    with open(file, encoding="utf-8-sig", errors="replace") as f:
        return next((s for s in map(str.lstrip, f) if s), "").startswith("[")


def collect(cfg, tokenizer, *, start=None, shared_dir=None):
    """(DatasetBuild, Collector) of a RunConfig: the build training makes, never from a cache; with `shared_dir` it is
    stored there for the next run on this data. `start` and `shared_dir` as in prepare.build_data."""
    from . import starting
    from .data import _build

    seen = Collector()
    return cache.cached_build(partial(_build, collector=seen), cfg.data, tokenizer,
                              max_tokens=int(cfg.data.max_tokens), cache_dir=None, shared_dir=shared_dir, read=False,
                              **starting.data_args(cfg, start or starting.of(cfg, cfg.output_dir))), seen


# ------------------------------------------------------------------------------------------------ writing
def segments(tokenizer, input_ids, labels) -> list[list]:
    """[[trained 0 or 1, text], ...]: runs of trained and of untrained tokens, decoded. A run is decoded as a whole, so
    a character split over two of its tokens is whole; one split over two runs shows as replacement characters. Some
    decoders drop the space a text begins with, so a run is decoded together with the token before it."""
    def decode(ids) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    out, start, n = [], 0, len(input_ids)
    while start < n:
        trained = labels[start] != cutting.IGNORE
        end = start + 1
        while end < n and (labels[end] != cutting.IGNORE) == trained:
            end += 1
        text = None
        if start:
            before, both = decode(input_ids[start - 1:start]), decode(input_ids[start - 1:end])
            if both.startswith(before):
                text = both[len(before):]
        out.append([int(trained), decode(input_ids[start:end]) if text is None else text])
        start = end
    return out


def inspect(cfg, tokenizer, out_dir) -> dict:
    """Build the data of a RunConfig and write it to `out_dir`; returns the index. Raises what the build raises, and
    InspectError / OSError when it cannot be written (an inspection that was there stays)."""
    from .prepare import full_report

    build, seen = collect(cfg, tokenizer)
    return write(out_dir, build, seen, full_report(build, cfg), tokenizer)


def write(out_dir, build, seen: Collector, report: dict, tokenizer) -> dict:
    """Write a collected build (collect) and its report; returns the index."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / INDEX
    if index_path.exists() and not _written_here(index_path, HEAD):
        raise InspectError(f"{index_path} is another program's file. Choose another folder.")
    _sweep(out, _samples_file(index_path))
    samples = {s.sample_id: (split, s) for split, group in (("train", build.train), ("held_out", build.held_out))
               for s in group}
    data = out / f"samples-{uuid.uuid4().hex[:12]}.bin"
    tmp = cache._tmp(index_path)  # noqa: SLF001
    entries, totals = [], dict.fromkeys(("turns", "trained_turns", "tokens", "trained_tokens"), 0)
    try:
        with open(data, "xb") as f:
            at = f.write(MAGIC)
            for sid, k in seen.in_order():  # one sample's text at a time
                split, s = samples[sid]
                blob = zlib.compress(json.dumps(segments(tokenizer, s.input_ids, s.labels), ensure_ascii=False,
                                                separators=(",", ":")).encode("utf-8"))
                f.write(blob)
                entries.append({"id": sid, "source": k.source, "line": k.line, "document": k.document,
                                "window": k.window, "part": k.part, "kind": s.kind, "task": s.task_id, "split": split,
                                "tokens": len(s.input_ids), "trained": s.n_trained, "cut": s.cut,
                                "full_length": k.full_length, "shortened": k.shortened_turns, "offset": at,
                                "length": len(blob)})
                at += len(blob)
                totals["turns"] += k.shortened_turns
                totals["trained_turns"] += k.turns
                totals["tokens"] += k.shortened_tokens
                totals["trained_tokens"] += s.n_trained
        share = totals["tokens"] / totals["trained_tokens"] if totals["trained_tokens"] else 0.0
        index = {"format": FORMAT, "version": VERSION, "fingerprint": build.fingerprint, "samples_file": data.name,
                 "samples_size": at, "sources": seen.sources, "shortened": {**totals, "share": share},
                 "report": report, "samples": entries,
                 "refused": sorted(seen.refused, key=lambda r: (r["source"], r["line"] or 0))}
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(index, f, ensure_ascii=False)
        cache._replace(tmp, index_path)  # noqa: SLF001
    except BaseException:
        for p in (tmp, data):
            try:
                p.unlink(missing_ok=True)
            except OSError:  # (the next inspection deletes it)
                pass
        raise
    _sweep(out, data.name)
    return index


def _written_here(path: Path, head: bytes) -> bool:
    """Whether a file with one of our names is ours: it begins as we begin it, or holds nothing (a killed write)."""
    with open(path, "rb") as f:
        start = f.read(len(head))
    return head.startswith(start) if len(start) < len(head) else start == head


def _samples_file(index_path: Path) -> str | None:
    """The samples file the index there names (whatever its version); None without a readable index. An index that is
    there but cannot be opened now raises OSError: its samples must not be taken for leftovers."""
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return index["samples_file"]
    except (FileNotFoundError, ValueError, KeyError, TypeError, RecursionError):
        return None


def _sweep(out: Path, current: str | None) -> None:
    """Delete our files other than the `current` samples: an older inspection's and what killed runs left."""
    for p in list(out.iterdir()):
        head = MAGIC if _SAMPLES_NAME.fullmatch(p.name) else HEAD if _INDEX_TMP.fullmatch(p.name) else None
        try:
            if head is not None and p.name != current and p.is_file() and _written_here(p, head):
                p.unlink()
        except OSError:  # open in another program (Windows): the next inspection tries again
            pass


# ------------------------------------------------------------------------------------------------ reading
def load_index(out_dir) -> dict | None:
    """The index of the inspection in `out_dir` (its fields: the index in write()); None when there is none or it is
    not whole. Raises InspectError for one written by a newer version of the app."""
    out = Path(out_dir)
    try:
        index = json.loads((out / INDEX).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(index, dict) or index.get("format") != FORMAT:
        return None
    version = index.get("version")
    if not isinstance(version, int):
        return None
    if version > VERSION:
        raise InspectError("These samples were saved by a newer version of RulZ LLM Trainer. Check the data again to "
                           "view them.")
    name = index.get("samples_file")
    if not (isinstance(name, str) and _SAMPLES_NAME.fullmatch(name)
            and all(isinstance(index.get(k), t) for k, t in (("samples", list), ("refused", list), ("sources", list),
                                                             ("report", dict), ("shortened", dict)))):
        return None
    try:
        whole = (out / name).stat().st_size == index.get("samples_size")
    except OSError:
        return None
    return index if whole else None


def read_sample(out_dir, index: dict, i: int) -> list[list]:
    """[[trained 0 or 1, text], ...] of index["samples"][i] (`index` from load_index). Raises InspectError when it
    cannot be read, for example because the data was checked again meanwhile."""
    try:
        entry = index["samples"][i]
        with open(Path(out_dir) / index["samples_file"], "rb") as f:
            f.seek(int(entry["offset"]))
            blob = f.read(int(entry["length"]))
        found = json.loads(zlib.decompress(blob))
        return [[int(trained), str(text)] for trained, text in found]
    except (OSError, ValueError, TypeError, KeyError, IndexError, zlib.error):
        raise InspectError("This sample cannot be read. Check the data again.") from None


__all__ = ["Collector", "InspectError", "SHORTENED", "collect", "inspect", "load_index", "read_sample", "segments",
           "shortened_turns", "write"]
