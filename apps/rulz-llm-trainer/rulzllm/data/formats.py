"""Data sources: find out what a file or folder holds and read its rows as chat conversations (or text documents).

    kind, file = resolve(path, "auto")      # re | chat | sharegpt | alpaca | writing | text
    src = read_source(path, "auto")         # SourceRead: rows (conversations) or docs (text), refusals by reason

Formats (M1 contract section 4.1, plan section 5.7):
- `re`: LLM Suite's Reverse Engineering export / the RE kit's `train.jsonl`, rows `{"messages", "tools", "meta"}` in
  OpenAI chat form (assistant `reasoning_content`, `tool_calls` whose `function.arguments` is a JSON string or object,
  tool messages with `tool_call_id`). `meta.task` is the task id the held-out split groups by.
- `writing`: LLM Suite's Writing export folder (or its `train.jsonl`), rows `{messages, meta}`. `pairs.jsonl` and
  `manifest.json` beside it are counted, not trained (DPO is M6).
- `chat`: OpenAI `{"messages": [...]}` with optional `tools`; `sharegpt`: `{"conversations": [{"from", "value"}]}`;
  `alpaca`: `{instruction, input, output}`. `chat` set as the kind takes all three, row by row. A `.json` file holding
  one JSON array of rows works too. A message's content may be a string or a list of text parts (joined into one
  string); a row with any other part (an image, audio) is refused.
- `text`: a `.txt` / `.md` file, or a folder of them (sorted by relative path, hidden files and folders skipped).

`kind: auto` decides from the first rows: ShareGPT and Alpaca by their keys; `messages` rows are `re` when `meta.task`
is set, `writing` when the folder is a Writing export (a `pairs.jsonl` beside the file, a manifest listing one, or
`meta.action` in the rows), else `chat`. The RE export folder has a `manifest.json` of its own, so a manifest alone
does not make a folder a Writing export.

`detect` (data.detect) is how far `auto` looks for a task id. "head": the first DETECT_ROWS rows only, the rule of every
run made before the setting existed. "all": a file those rows make `chat` or `writing` is searched to its end and is `re`
when any row has a task id, so an RE export merged behind other chats keeps its ids. Its rows are still read as `chat`
reads them, so nothing but the kind and the task ids changes.

Rows are never trusted: a line that is not JSON, a row without the format's keys or a tool call whose arguments are
not a JSON object is refused with its reason and counted; nothing here raises for one bad row. A missing source or a
format that cannot be told raises DataError, because a run on the wrong data must not start.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("rulzllm")

KINDS = ("re", "chat", "sharegpt", "alpaca", "writing", "text")
SEARCHED = ("chat", "writing")  # formats whose rows may hide an RE export further down (data.detect: all)
TEXT_SUFFIXES = (".txt", ".md")
JSON_SUFFIXES = (".jsonl", ".json")
DETECT_ROWS = 50  # rows looked at by `kind: auto`

REFUSE_JSON = "not valid JSON"
REFUSE_NOT_OBJECT = "not a JSON object"
REFUSE_NO_MESSAGES = "no messages list"
REFUSE_BAD_MESSAGE = "a message is not an object with a role"
REFUSE_BAD_TOOLS = "tools is not a list"
REFUSE_PARTS = "a message has content that is not text (an image, audio or another part)"
REFUSE_NOT_TEXT = "a message's content is not text (a number or an object)"
REFUSE_EMPTY_ANSWER = "the answer is empty or missing"
REFUSE_NAME = "the file name is not UTF-8"
REFUSE_SURROGATE = "text with a broken character (half of an emoji: a lone surrogate)"
REFUSE_BAD_ARGS = "a tool call's arguments are not a JSON object"  # the RE kit's wording
REFUSE_SHAREGPT = "not a ShareGPT row (conversations of {from, value})"
REFUSE_SHAREGPT_ROLE = "unknown ShareGPT role"
REFUSE_ALPACA = "not an Alpaca row (instruction and output strings)"
REFUSE_NOT_UTF8 = "not UTF-8 text"
REFUSE_EMPTY = "empty document"

SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                  "model": "assistant", "chatgpt": "assistant", "system": "system", "tool": "tool"}


class DataError(ValueError):
    """A data source the trainer cannot use at all (missing, unreadable, format not recognisable)."""


@dataclass
class Row:
    """One conversation row of a JSONL / JSON source, normalised to OpenAI chat messages."""
    index: int                 # 1-based line number in a .jsonl file, 1-based element number in a .json array
    messages: list[dict]       # tool-call arguments already parsed into objects
    tools: list | None
    meta: dict
    task_id: str | None        # RE `meta.task`
    content_hash: str          # sha256 of the row's canonical JSON (key order and whitespace do not matter)


@dataclass
class TextDoc:
    """One plain-text document."""
    index: int                 # position in the source's sorted file list
    name: str                  # stable name: the file name, or <folder name>/<path inside the folder>
    path: Path
    text: str                  # CRLF normalised to LF, so the tokens do not depend on how the file was checked out


@dataclass
class SourceRead:
    """What one configured source holds: conversation rows or text documents, and the rows refused while reading."""
    path: Path                 # the path as configured
    file: Path                 # the file read (train.jsonl inside a folder), or the folder of a text source
    name: str                  # stable source name for sample ids (file name, not the machine's absolute path)
    kind: str                  # re | chat | sharegpt | alpaca | writing | text
    detected: bool             # True when `kind: auto` decided it
    read: int = 0              # rows (or documents) read, refused ones included
    rows: list[Row] = field(default_factory=list)
    docs: list[TextDoc] = field(default_factory=list)
    refused: Counter = field(default_factory=Counter)
    extra: dict = field(default_factory=dict)   # writing: pairs / manifest counts
    refused_rows: list[tuple[int | str, str]] = field(default_factory=list)  # (Row.index or TextDoc.name, reason)
    first_task_row: int | None = None  # the row with the first task id, when the first DETECT_ROWS rows had none

    def refuse(self, where: int | str, reason: str) -> None:
        self.refused[reason] += 1
        self.refused_rows.append((where, reason))


def _loads(text: str):
    """json.loads, with ValueError for nesting too deep to read as well: a model caught in a loop writes thousands of
    "[", and Python's RecursionError is no ValueError, so one such row would end the build."""
    try:
        return json.loads(text)
    except RecursionError:
        raise ValueError("nested too deeply") from None


# ----------------------------------------------------------------------------------------------- detection


def resolve(path: str | Path, kind: str = "auto", detect: str = "head") -> tuple[str, Path]:
    """(kind, file to read) for a configured source. A folder means its `train.jsonl` (RE kit data folder, Writing
    export), else its text files. Raises DataError when the source is missing or its format cannot be told."""
    return _resolve(path, kind, detect)[:2]


def _resolve(path: str | Path, kind: str, detect: str) -> tuple[str, Path, int | None]:
    """resolve(), and the row of the first task id when only `detect: all` found it (see _detect)."""
    p = Path(path)
    if kind != "auto" and kind not in KINDS:
        raise DataError(f"{p}: unknown data kind {kind!r} (one of auto, {', '.join(KINDS)})")
    if not p.exists():
        raise DataError(f"data source not found: {p}")
    if kind == "text":
        if p.is_dir() and not text_files(p):
            raise DataError(f"{p}: no .txt or .md files in this folder")
        return "text", p, None
    if p.is_dir():
        train = p / "train.jsonl"
        if train.is_file():
            file = train
        elif kind == "auto" and text_files(p):
            return "text", p, None
        else:
            raise DataError(f"{p}: this folder has no train.jsonl" + (" and no .txt or .md files" if kind == "auto"
                                                                       else ""))
    else:
        file = p
        if kind == "auto" and p.suffix.lower() in TEXT_SUFFIXES:
            return "text", p, None
    if kind != "auto":
        return kind, file, None
    if file.suffix.lower() not in JSON_SUFFIXES:
        raise DataError(f"{file}: cannot tell the format of a {file.suffix or 'extension-less'} file; "
                        f"set the source's kind")
    found, task_row = _detect(file, detect)
    return found, file, task_row


def _detect(file: Path, detect: str) -> tuple[str, int | None]:
    """(the format of a JSONL / JSON file under a data.detect rule, the row of its first task id when the first rows
    said SEARCHED and the search of the whole file made it `re`)."""
    kind = detect_rows(file)
    row = first_task_row(file) if detect == "all" and kind in SEARCHED else None
    return ("re", row) if row is not None else (kind, None)


def has_task(obj) -> bool:
    """Whether a row has a task id (a non-empty `meta.task`)."""
    meta = obj.get("meta") if isinstance(obj, dict) else None
    return isinstance(meta, dict) and meta.get("task") not in (None, "")


def is_chat_export(meta: dict) -> bool:
    """Whether a row's `meta` is that of LLM Suite's chat export (src/main/chat/export.ts there): `chat` is the chat's
    id, and there is no task id. The export has one row per rated reply: the chat up to that reply, which is the only
    one that still has its reasoning. No other export of LLM Suite writes `meta.chat`."""
    chat = meta.get("chat")
    return isinstance(chat, str) and bool(chat) and meta.get("task") in (None, "")


def first_task_row(file: Path) -> int | None:
    """The index (as iter_json_rows counts) of the first row with a task id, None when no row has one. Reads up to that
    row, line by line. A line is parsed only when it can hold the key: spelled out, or with a letter of it written as a
    JSON escape (\\u0074ask; JSON has no other escape for a letter). Lines that are not JSON are skipped."""
    first = True
    try:
        with open(file, encoding="utf-8-sig") as f:  # (the lines _json_lines numbers)
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                if first and line.startswith("["):  # maybe one JSON array: only the whole text can tell
                    break
                first = False
                if "task" not in line and "\\u00" not in line:
                    continue
                try:
                    if has_task(_loads(line)):
                        return i
                except ValueError:
                    continue
            else:
                return None
    except UnicodeDecodeError:
        raise DataError(f"{file}: {REFUSE_NOT_UTF8}") from None
    return next((i for i, obj, _ in iter_json_rows(file) if has_task(obj)), None)


def detect_rows(file: Path) -> str:
    """The format of a JSONL / JSON file from its first rows (see the module docstring for the rules)."""
    rows = _head_rows(file)
    if rows is None:  # one JSON array (or a JSONL file that begins with "["): the whole file decides
        rows = []
        for _, obj, _ in iter_json_rows(file):
            if isinstance(obj, dict):
                rows.append(obj)
                if len(rows) >= DETECT_ROWS:
                    break
    if not rows:
        raise DataError(f"{file}: no JSON object rows to detect the format from")
    if any(isinstance(r.get("conversations"), list) for r in rows):
        return "sharegpt"
    if any(isinstance(r.get("instruction"), str) and isinstance(r.get("output"), str) for r in rows):
        return "alpaca"
    if any(isinstance(r.get("messages"), list) for r in rows):
        metas = [r.get("meta") for r in rows if isinstance(r.get("meta"), dict)]
        if any(m.get("task") not in (None, "") for m in metas):
            return "re"
        if is_writing_folder(file.parent) or any("action" in m for m in metas):
            return "writing"
        return "chat"
    keys = sorted({k for r in rows[:5] for k in r})[:12]
    raise DataError(f"{file}: unknown row format (keys {', '.join(keys)}); expected messages, conversations or "
                    f"instruction/output rows, or set the source's kind")


def _head_rows(file: Path) -> list[dict] | None:
    """The first DETECT_ROWS object rows of a JSONL file, reading only as much of it as that takes (the same rows
    iter_json_rows gives: lines split on "\\n" only, a BOM dropped, lines that are not JSON skipped). None when the
    first character is "[": that file may be one JSON array, which only the whole text can tell."""
    rows: list[dict] = []
    first = True
    try:
        # newline=None: the same newline translation as Path.read_text in iter_json_rows (a bare "\r" ends a line
        # there too); U+2028 / U+2029 / U+0085 never split a line in either
        with open(file, encoding="utf-8-sig", newline=None) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if first:
                    if line.startswith("["):
                        return None
                    first = False
                try:
                    obj = _loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
                    if len(rows) >= DETECT_ROWS:
                        break
    except UnicodeDecodeError:
        raise DataError(f"{file}: {REFUSE_NOT_UTF8}") from None
    return rows


def is_writing_folder(folder: Path) -> bool:
    """True for an LLM Suite Writing export folder: `pairs.jsonl` beside `train.jsonl`, or a manifest listing it."""
    if (folder / "pairs.jsonl").is_file():
        return True
    manifest = _read_manifest(folder)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    return isinstance(files, dict) and "pairs.jsonl" in files


def _read_manifest(folder: Path) -> dict | None:
    path = folder / "manifest.json"
    if not path.is_file():
        return None
    try:
        data = _loads(path.read_text(encoding="utf-8-sig") or "null")
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def text_files(folder: Path) -> list[Path]:
    """The .txt / .md files under `folder`, sorted by their path inside it; hidden files and folders are skipped."""
    found = []
    for p in folder.rglob("*"):
        rel = p.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            found.append((rel.as_posix(), p))
    return [p for _, p in sorted(found)]


# ----------------------------------------------------------------------------------------------- reading


def iter_json_rows(file: Path):
    """(index, object or None, refusal reason or None) per row. A file whose first character is "[" is one JSON
    array (index = element number); anything else is JSONL (index = line number, blank lines skipped). Lines are
    split on "\\n" only: JSON strings may hold U+2028, U+2029 or U+0085 raw (JSON.stringify and json.dumps write
    them so), and str.splitlines() would cut such a row in two. JSONL is read line by line, never held whole (an export
    of long sessions is hundreds of MB, and one emoji makes Python store the whole text at 4 bytes a character)."""
    try:
        with open(file, encoding="utf-8-sig") as f:  # (the newline translation of Path.read_text)
            first = next((s for s in map(str.lstrip, f) if s), "")
        if not first.startswith("["):
            with open(file, encoding="utf-8-sig") as f:
                yield from _json_lines(f)
            return
        del first
        text = file.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise DataError(f"{file}: {REFUSE_NOT_UTF8}") from None
    try:
        items = _loads(text)
    except ValueError:
        # not one array: a JSONL file whose first row is itself an array (or a broken array). By lines when any
        # line parses; else the one refusal of the whole file, as before
        rows = list(_json_lines(text.split("\n")))
        if any(err is None for _, _, err in rows):
            yield from rows
        else:
            yield 1, None, REFUSE_JSON
        return
    del text
    if not isinstance(items, list):
        yield 1, None, REFUSE_NOT_OBJECT
        return
    for i, obj in enumerate(items, 1):
        yield i, obj, None


def _json_lines(lines):
    for i, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            yield i, _loads(line), None
        except ValueError:
            yield i, None, REFUSE_JSON


def content_hash(obj) -> str:
    """sha256 of an object's canonical JSON: the same row hashes the same whatever its key order or spacing.
    Raises UnicodeEncodeError for text with a lone surrogate (JSON can hold "\\ud83d"; no tokenizer takes it)."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def hash_problem(obj) -> str | None:
    """The refusal reason of a row content_hash cannot hash, or None."""
    try:
        content_hash(obj)
    except UnicodeEncodeError:
        return REFUSE_SURROGATE
    except RecursionError:  # just under the parser's limit
        return REFUSE_JSON
    return None


def read_source(path: str | Path, kind: str = "auto", detect: str = "head") -> SourceRead:
    """Read one configured source. Rows that cannot be used are counted in `refused` by reason and listed in
    `refused_rows`; the rest come back as Rows (chat kinds) or TextDocs (text)."""
    resolved, file, task_row = _resolve(path, kind, detect)
    p = Path(path)
    if resolved != "text" and not _utf8(file.name):
        raise DataError(f"{ascii(str(file))}: {REFUSE_NAME}; rename the file")
    if resolved == "text":
        return _read_text(p, file, detected=kind == "auto")
    src = SourceRead(path=p, file=file, name=file.name, kind=resolved, detected=kind == "auto",
                     first_task_row=task_row)
    # `re` found by the search alone is a mixed file: each row by its own keys, as when it was taken for chat
    convert = any_chat_row if task_row is not None else {
        "sharegpt": sharegpt_row, "alpaca": alpaca_row, "chat": any_chat_row}.get(resolved, chat_row)
    missed = src.detected and resolved in SEARCHED  # under "head" these rows' task ids are lost: the report says so
    for index, obj, err in iter_json_rows(file):
        src.read += 1
        if err:
            src.refuse(index, err)
            continue
        if not isinstance(obj, dict):
            src.refuse(index, REFUSE_NOT_OBJECT)
            continue
        if missed and src.first_task_row is None and has_task(obj):
            src.first_task_row = index
        out = convert(obj)
        if isinstance(out, str):
            src.refuse(index, out)
            continue
        messages, tools, meta = out
        fixed = REFUSE_EMPTY_ANSWER if empty_answer(messages) else fix_tool_calls(messages)
        if isinstance(fixed, str):
            src.refuse(index, fixed)
            continue
        try:
            row_hash = content_hash(obj)
        except (UnicodeEncodeError, RecursionError):
            src.refuse(index, hash_problem(obj))
            continue
        task = meta.get("task") if resolved == "re" else None
        src.rows.append(Row(index=index, messages=fixed, tools=tools, meta=meta,
                            task_id=None if task in (None, "") else str(task), content_hash=row_hash))
    if resolved == "writing":
        src.extra = writing_extras(file.parent)
    return src


def _utf8(name: str) -> bool:
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _read_text(path: Path, target: Path, *, detected: bool) -> SourceRead:
    files = text_files(target) if target.is_dir() else [target]
    src = SourceRead(path=path, file=target, name=target.name, kind="text", detected=detected)
    for i, f in enumerate(files):
        src.read += 1
        name = f"{target.name}/{f.relative_to(target).as_posix()}" if target.is_dir() else f.name
        if not _utf8(name):  # Linux, a folder unpacked from an old archive
            src.refuse(name.encode("utf-8", "backslashreplace").decode("utf-8"), REFUSE_NAME)
            continue
        try:
            text = f.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError:
            src.refuse(name, REFUSE_NOT_UTF8)
            continue
        text = text.replace("\r\n", "\n")
        if not text.strip():
            src.refuse(name, REFUSE_EMPTY)
            continue
        src.docs.append(TextDoc(index=i, name=name, path=f, text=text))
    return src


# ----------------------------------------------------------------------------------------------- row formats


def _check_messages(messages) -> list[dict] | str:
    if not isinstance(messages, list) or not messages:
        return REFUSE_NO_MESSAGES
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            return REFUSE_BAD_MESSAGE
    return messages


def _tools(row: dict) -> list | None | str:
    tools = row.get("tools")
    if isinstance(tools, str):  # some ShareGPT variants keep the tool list as a JSON string
        try:
            tools = _loads(tools) if tools.strip() else None
        except ValueError:
            return REFUSE_BAD_TOOLS
    if tools in (None, [], ""):
        return None
    return tools if isinstance(tools, list) else REFUSE_BAD_TOOLS


def plain_messages(messages: list[dict]) -> list[dict] | str:
    """Messages in the one form every chat template renders, or the refusal reason. Content given as a list of text
    parts is joined into one string, because Qwen3's template renders anything but a string as nothing (the row would
    train an empty answer); a list with any other part is refused, and so is content that is a number or an
    object. A `developer` message that opens a conversation
    without a system message becomes the system message: it is the newer OpenAI name for it, which most templates drop
    or refuse. The input is not modified; probes and preference pairs go through here too."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            if any(not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str)
                   for p in content):
                return REFUSE_PARTS
            m = {**m, "content": "".join(p["text"] for p in content)}
        elif not isinstance(content, (str, type(None))) and not (m.get("role") == "tool" and isinstance(content, dict)):
            return REFUSE_NOT_TEXT  # (a tool's answer as an object: some templates render it)
        out.append(m)
    if out and out[0].get("role") == "developer" and not any(m.get("role") == "system" for m in out):
        out[0] = {**out[0], "role": "system"}
    return out


def empty_answer(messages: list[dict]) -> bool:
    """Whether the last assistant message of a conversation is blank (no text, tool call or reasoning): training on it
    teaches the model to answer nothing (and with Qwen3's template it is all a plain chat trains). A blank earlier turn
    is kept."""
    last = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    return last is not None and not (
        str(last.get("content") or "").strip() or last.get("tool_calls") or last.get("reasoning_content")
        or last.get("reasoning") or last.get("thinking"))


def any_chat_row(row: dict) -> tuple[list[dict], list | None, dict] | str:
    """A row of kind `chat`: OpenAI messages, else ShareGPT or Alpaca by the row's own keys (each row decides, so a
    merged file works)."""
    if not isinstance(row.get("messages"), list):
        if isinstance(row.get("conversations"), list):
            return sharegpt_row(row)
        if isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):
            return alpaca_row(row)
    return chat_row(row)


def chat_row(row: dict) -> tuple[list[dict], list | None, dict] | str:
    """(messages, tools, meta) of an OpenAI chat row (re, writing, chat), or the refusal reason."""
    messages = _check_messages(row.get("messages"))
    if isinstance(messages, str):
        return messages
    messages = plain_messages(messages)
    if isinstance(messages, str):
        return messages
    tools = _tools(row)
    if isinstance(tools, str):
        return tools
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return messages, tools, meta


def sharegpt_row(row: dict) -> tuple[list[dict], list | None, dict] | str:
    """ShareGPT `{"conversations": [{"from", "value"}]}` (optional top-level `system`, `tools`) as OpenAI messages:
    human -> user, gpt -> assistant, system -> system."""
    conv = row.get("conversations")
    if not isinstance(conv, list) or not conv:
        return REFUSE_SHAREGPT
    messages = []
    if isinstance(row.get("system"), str) and row["system"].strip():
        messages.append({"role": "system", "content": row["system"]})
    for turn in conv:
        if not isinstance(turn, dict) or not isinstance(turn.get("value"), str):
            return REFUSE_SHAREGPT
        role = SHAREGPT_ROLES.get(str(turn.get("from", "")).lower())
        if role is None:
            return REFUSE_SHAREGPT_ROLE
        messages.append({"role": role, "content": turn["value"]})
    tools = _tools(row)
    if isinstance(tools, str):
        return tools
    return messages, tools, row.get("meta") if isinstance(row.get("meta"), dict) else {}


def alpaca_row(row: dict) -> tuple[list[dict], list | None, dict] | str:
    """Alpaca `{instruction, input, output}` (optional `system`) as system? + user + assistant messages; a non-empty
    `input` follows the instruction after a blank line."""
    instruction, inp, output = row.get("instruction"), row.get("input", ""), row.get("output")
    if not isinstance(instruction, str) or not isinstance(output, str) or not isinstance(inp, (str, type(None))):
        return REFUSE_ALPACA
    user = instruction if not (inp or "").strip() else f"{instruction}\n\n{inp}"
    messages = []
    if isinstance(row.get("system"), str) and row["system"].strip():
        messages.append({"role": "system", "content": row["system"]})
    messages += [{"role": "user", "content": user}, {"role": "assistant", "content": output}]
    return messages, None, row.get("meta") if isinstance(row.get("meta"), dict) else {}


def fix_tool_calls(messages: list[dict]) -> list[dict] | str:
    """Messages as llama-server hands them to the chat template: tool-call arguments that are JSON strings (the API
    form the exports keep) parsed into objects, because Qwen-family templates iterate them and fail on a string.
    An empty string becomes {} (the RE kit's rule); arguments that are missing, not JSON, or JSON but not an object
    refuse the row. The input is not modified."""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        if not calls:
            out.append(m)
            continue
        if not isinstance(calls, list):
            return REFUSE_BAD_ARGS
        fixed = []
        for c in calls:
            if not isinstance(c, dict):
                return REFUSE_BAD_ARGS
            nested = isinstance(c.get("function"), dict)
            fn = c["function"] if nested else c
            args = _parse_args(fn.get("arguments"))
            if args is None:
                return REFUSE_BAD_ARGS
            # a JSON string of its own: "\\ud83d" in it is plain ASCII until it is parsed
            if isinstance(fn.get("arguments"), str) and "\\ud" in fn["arguments"].lower() and hash_problem(args):
                return REFUSE_SURROGATE
            fn = {**fn, "arguments": args}
            fixed.append({**c, "function": fn} if nested else fn)
        out.append({**m, "tool_calls": fixed})
    return out


def _parse_args(args) -> dict | None:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        if not args.strip():
            return {}
        try:
            parsed = _loads(args)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def writing_extras(folder: Path) -> dict:
    """Counts of a Writing export's `pairs.jsonl` (rows with prompt, chosen and rejected; others counted as invalid)
    and the main fields of its `manifest.json`. Pairs are read for the report only; DPO training is M6."""
    out: dict = {}
    pairs = folder / "pairs.jsonl"
    if pairs.is_file():
        good = bad = 0
        try:
            for _, obj, err in iter_json_rows(pairs):
                if not err and isinstance(obj, dict) and all(k in obj for k in ("prompt", "chosen", "rejected")):
                    good += 1
                else:
                    bad += 1
        except DataError as e:  # report-only: the pairs are left out, the build goes on
            log.warning("%s: left out of the report (%s)", pairs, e)
        else:
            out["pairs"] = good
            out["pairs_invalid"] = bad
    manifest = _read_manifest(folder)
    if manifest is not None:
        out["manifest"] = {k: manifest[k] for k in ("format", "project", "created", "files", "dropped")
                           if k in manifest}
    return out
