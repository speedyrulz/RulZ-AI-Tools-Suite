"""Fitting samples into `max_tokens`: long conversations (`data.long_sessions`) and plain-text windows.

    enc = encode_conversation(tokenizer, messages, tools, max_tokens=16384, long_sessions="cut")
    windows = text_windows(document_ids(tokenizer, text), window=4096, overlap=256)

Long conversations (plan section 3: at 16k most RE sessions are longer than the limit):
- `cut` (default): the sample ends at the last assistant turn whose end still fits. That prefix is rendered on its own
  (the template may render its last turn differently than inside the whole session) and labelled again under the
  template rule; the turns after it are not trained. Refused when not even the first assistant turn fits.
- `drop`: a sample over the limit is refused (the RE kit's behaviour: every trained session ends with its answer).
- `middle`: keep the head (system, tools and everything before the first assistant message), drop whole middle turns,
  keep the latest turns that fit (the most that fit, found by trying the counts from the most down, since the render
  length need not grow with the turns kept; a very long session starts at `_top_count`). Lossy: it trains on contexts
  the model never sees at inference, so it is off by default. A turn is an assistant message with its
  tool results; a later user message starts the turn it is answered in, so a kept answer always keeps its question. A
  template that needs strict user/assistant alternation refuses head-user + window-user; then (only then) the two user
  messages are merged into one (`_alternating`).
- `parts`: the sample of `cut` (encode_conversation gives exactly that one), then further samples that train the turns
  after the cut (`later_parts`). Every assistant turn is trained in one part at most. A row of LLM Suite's chat export
  (formats.is_chat_export) gets further samples for its last reply only: the others have rows of their own.
Each of them renders what it keeps with the chat template and applies the prefix rule (template.py) to that render.

Plain text: windows of `window` tokens; each window after the first repeats the previous window's last `overlap`
tokens (at least one) as context only (label -100), so every token but a document's first is trained exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .template import (IGNORE, SKIP_TEMPLATE_ERROR, Labelled, Pieces, Renderer, TemplateError, answer_start,
                       label_turns, refusal_reason)

CUT_AT_TURN = "cut_at_turn"
MIDDLE_DROPPED = "middle_dropped"
LATER_PART = "later_part"  # `parts`: every part after the first
LONG_SESSIONS = ("cut", "drop", "middle", "parts")

REFUSE_LONG = "longer than max_tokens"
REFUSE_LONG_FIRST_TURN = "longer than max_tokens (not even the first assistant turn fits)"
REFUSE_LONG_MIDDLE = "longer than max_tokens (even with the middle turns dropped)"
LENGTH_REASONS = (REFUSE_LONG, REFUSE_LONG_FIRST_TURN, REFUSE_LONG_MIDDLE)
REFUSE_TOO_SHORT = "too short to train (under two tokens)"


@dataclass
class Encoded:
    """A conversation (or a cut of it) ready to train."""
    input_ids: list[int]
    labels: list[int]
    n_trained: int
    cut: str | None           # None | "cut_at_turn" | "middle_dropped" | "later_part"
    full_length: int          # tokens of the whole conversation before any cut
    turns_total: int          # assistant messages in the whole conversation (a later part: the turns it took)
    turns_trained: int
    turns_unstable: int       # kept but not prefix-stable, so untrained
    turns_cut_off: int        # removed by the cut (or dropped from the middle)
    messages: list[dict] = field(default_factory=list)  # the conversation that was rendered (`middle`: what it kept)
    spans: list[tuple[int, int, int]] = field(default_factory=list)  # (index in messages, start, end) per trained turn


@dataclass
class Refusal:
    """A conversation that is not trained, with the reason; full_length is known when the template rendered it."""
    reason: str
    full_length: int | None = None


def encode_conversation(tokenizer, messages: list[dict], tools: list | None, *, max_tokens: int,
                        long_sessions: str = "cut", pieces: Pieces | None = None) -> Encoded | Refusal:
    """Render, fit and label one conversation (see the module docstring for the long-session modes; `parts` gives part
    one, later_parts the others). `pieces`: template.Pieces of this tokenizer, for a caller with many conversations
    (emptied here)."""
    if long_sessions not in LONG_SESSIONS:
        raise ValueError(f"long_sessions must be one of {', '.join(LONG_SESSIONS)}, not {long_sessions!r}")
    if pieces is None:
        pieces = Pieces(tokenizer)
    pieces.forget()
    r = Renderer(tokenizer, messages, tools, cache_limit=2 * max_tokens, pieces=pieces)
    try:
        full = r.render(len(messages))
    except TemplateError as e:
        return Refusal(f"{SKIP_TEMPLATE_ERROR}: {str(e)[:120]}")
    total = len(r.assistant_indices())
    if len(full) <= max_tokens:
        return _finish(full, label_turns(r, full, limit=max_tokens), None, len(full), total, 0, messages)
    if long_sessions == "drop":
        return Refusal(REFUSE_LONG, len(full))
    if long_sessions in ("cut", "parts"):
        return _cut(r, full, total, max_tokens)
    return _middle(tokenizer, messages, tools, full, total, max_tokens, pieces)


def _finish(ids, lab: Labelled, cut: str | None, full_length: int, total: int,
            cut_off: int, messages: list[dict]) -> Encoded | Refusal:
    if lab.n_trained == 0:
        return Refusal(refusal_reason(lab), full_length)
    if lab.ids is not None:
        ids = lab.ids
    return Encoded(input_ids=list(ids), labels=lab.labels, n_trained=lab.n_trained, cut=cut, full_length=full_length,
                   turns_total=total, turns_trained=lab.turns_trained, turns_unstable=lab.turns_unstable,
                   turns_cut_off=cut_off, messages=messages, spans=lab.spans)


CUT_LOOKAHEAD = 3  # assistant turns measured past the limit before `cut` stops looking for one that fits again


def _cut(r: Renderer, full, total: int, max_tokens: int) -> Encoded | Refusal:
    """End at the last assistant turn whose own render fits (_last_fitting)."""
    last = _last_fitting(r, r.assistant_indices(), max_tokens)
    if last is None:
        return Refusal(REFUSE_LONG_FIRST_TURN, len(full))
    ids = r.render(last + 1)
    kept_turns = len(r.assistant_indices(last + 1))
    return _finish(ids, label_turns(r, ids, last + 1, limit=max_tokens), CUT_AT_TURN, len(full), total,
                   total - kept_turns, r.messages)


def _last_fitting(r: Renderer, turns: list[int], max_tokens: int) -> int | None:
    """The last of `turns` (assistant messages, in order) whose own render (messages up to and including it) fits.

    The turns' ends are measured in order and the scan stops once CUT_LOOKAHEAD turns in a row have overflowed (none
    shorter than the render before it) AND the overshoot is larger than the largest growth one turn has added so far
    in this conversation. Why that is safe: a render after an overflow can only fit again if the template renders a
    longer conversation shorter (Qwen3 drops earlier turns' reasoning once a new user message follows). A shrink
    shows as a render shorter than the one before; it restarts the look-ahead, so a template that keeps shrinking
    keeps being followed. Past the stop, a later turn could fit only through a shrink bigger than any turn of this
    conversation added and after several turns without one. If that ever happens, the cut ends at an earlier turn:
    a shorter sample, still rendered and labelled under the template rule, never a wrong one. Without the stop, a
    100k-token session at a 16k limit would render every long prefix up to its end (quadratic in turns x length)."""
    last = None
    prev_len = None
    longest_step = 0
    over = 0  # turns measured since the last one that fit or shrank, all over the limit
    for i in turns:
        try:
            n = len(r.render(i + 1))
        except TemplateError:
            continue
        shrank = prev_len is not None and n < prev_len
        if prev_len is not None:
            longest_step = max(longest_step, n - prev_len)
        prev_len = n
        if n <= max_tokens:
            last, over = i, 0
            continue
        over = 0 if shrank else over + 1
        if over >= CUT_LOOKAHEAD and n - max_tokens > longest_step:
            break
    return last


def turn_units(messages: list[dict]) -> tuple[int, list[list[int]]]:
    """(head length, units) for `middle` and `parts`: the head is every message before the first assistant message; a
    unit is a run of message indices that is kept or dropped whole. A user or system message starts a unit, an
    assistant message starts one unless it answers the user/system message just before it, and tool results join the
    unit of the assistant message that called them."""
    head = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
    units: list[list[int]] = []
    for i in range(head, len(messages)):
        role = messages[i].get("role")
        prev = messages[i - 1].get("role") if i > head else None
        if not units or role in ("user", "system") or (role == "assistant" and prev not in ("user", "system")):
            units.append([i])
        else:
            units[-1].append(i)
    return head, units


def _alternating(msgs: list[dict], head: int) -> list[dict] | None:
    """The head's last user message and the user message after it (the window's first, or the question `parts` puts
    before the window), made one user turn; None when the messages are not in that shape. Used only after the template
    refused the plain version (Gemma-style templates need strict user/assistant alternation), so a template that takes
    two user turns in a row sees the sample unchanged. The two texts are joined by a blank line, so no content is lost.
    Message parts (a list) are not concatenated: then the head's user message is dropped and the other one stays (the
    system message is kept). A `middle` window never starts at an assistant turn here: that turn answered a different
    question."""
    if head < 1 or head >= len(msgs) or msgs[head - 1].get("role") != "user" or msgs[head].get("role") != "user":
        return None
    a, b = msgs[head - 1], msgs[head]
    if isinstance(a.get("content"), str) and isinstance(b.get("content"), str):
        return msgs[:head - 1] + [{**a, "content": a["content"] + "\n\n" + b["content"]}] + msgs[head + 1:]
    return msgs[:head - 1] + msgs[head:]


MANY_UNITS = 32  # `middle` tries every count of a session with up to this many units


def _top_count(length, n_units: int, max_tokens: int) -> int:
    """The number of units from which `middle` starts trying downwards. `length(k)` is the render length of the head
    and the last k units, None when the template refuses them.

    All but one, as long as that is few renders. A session of 500 units of which 70 fit would render 430 prompts that
    are too long, so there a bisection finds a count that fits while one more does not. The counts after it are then
    measured up to where _last_fitting would stop, for a template that renders a longer conversation shorter. Whatever
    says that the length does not grow with the count (a measured count shorter than a smaller one, a refused
    count, none that fits) falls back to trying them all. What can be missed is what `cut` can miss: a higher count
    that fits only through a shrink that no measured count showed; the sample then has fewer turns and is still
    rendered and labelled under the template rule."""
    most = n_units - 1  # all units is the whole conversation, which does not fit
    if n_units <= MANY_UNITS:
        return most
    lengths: dict[int, int | None] = {}

    def measure(k: int) -> int | None:
        if k not in lengths:
            lengths[k] = length(k)
        return lengths[k]

    fits, over = 0, n_units
    k = most  # first: a session just over the limit is done with one render
    while over - fits > 1:
        n = measure(k)
        if n is None:
            return most
        if n <= max_tokens:
            fits = k
        else:
            over = k
        k = (fits + over) // 2
    if not fits:
        return most
    longest_step = 0
    for k in range(fits + 1, n_units):
        n, before = measure(k), measure(k - 1)
        if n is None or n < before:
            return most
        longest_step = max(longest_step, n - before)
        if k - fits >= CUT_LOOKAHEAD and n - max_tokens > longest_step:
            break
    measured = [lengths[k] for k in sorted(lengths)]
    return fits if measured == sorted(measured) else most


def _middle(tokenizer, messages: list[dict], tools: list | None, full, total: int,
            max_tokens: int, pieces: Pieces) -> Encoded | Refusal:
    """Keep the head and the most trailing units that fit and still give a trainable turn.

    The counts are tried from the most units (all but the first; see _top_count for very long sessions) down to one,
    and the first that fits wins. No plain bisection: a template may render a longer conversation shorter (one that
    drops earlier reasoning once later messages follow, or keeps the last turn's reasoning only in short chats), so the
    render length need not grow with the number of units kept, and a bisection could drop more turns than needed or
    refuse a sample that fits. A count whose render fits but has no prefix-stable turn is skipped for the next smaller
    one."""
    head, units = turn_units(messages)
    if not units:
        return Refusal(REFUSE_LONG, len(full))
    refusal = Refusal(REFUSE_LONG_MIDDLE, len(full))

    def kept(k: int) -> tuple[Renderer, list[dict], list[int]] | None:
        """(renderer, messages, ids) of the head and the last k units, None when the template refuses them."""
        msgs = [messages[i] for i in list(range(head)) + [i for u in units[len(units) - k:] for i in u]]
        r = Renderer(tokenizer, msgs, tools, cache_limit=2 * max_tokens, pieces=pieces)
        try:
            return r, msgs, r.render(len(msgs))
        except TemplateError:
            msgs = _alternating(msgs, head)
        if msgs is None:
            return None
        r = Renderer(tokenizer, msgs, tools, cache_limit=2 * max_tokens, pieces=pieces)
        try:
            return r, msgs, r.render(len(msgs))
        except TemplateError:
            return None

    def length(k: int) -> int | None:
        found = kept(k)
        return None if found is None else len(found[2])

    for k in range(_top_count(length, len(units), max_tokens), 0, -1):
        found = kept(k)
        if found is None or len(found[2]) > max_tokens:
            continue
        r, msgs, ids = found
        kept_turns = len(r.assistant_indices())
        enc = _finish(ids, label_turns(r, ids, limit=max_tokens), MIDDLE_DROPPED, len(full), total,
                      total - kept_turns, msgs)
        if isinstance(enc, Encoded):
            return enc
        if kept_turns:  # a count with no assistant turn left says nothing about why the long one did not fit
            refusal = enc
    return refusal


CONTEXT_SHARE = 4  # a later part fills at most 1/CONTEXT_SHARE of its free room with more earlier turns


def later_parts(tokenizer, messages: list[dict], tools: list | None, part_one: Encoded, *, max_tokens: int,
                last_reply: bool = False, pieces: Pieces | None = None) -> tuple[list[Encoded], int]:
    """`parts`: the samples after `part_one` (encode_conversation's, cut at a turn) and how many turns were taken but
    are in no sample because their template left nothing to train.

    The turns after the cut are taken in order, each once. A part is the head (every message before the first assistant
    message), the question being answered when the window does not start with one (the last user message before it),
    earlier turns as context (untrained) and new turns:
    - Context: always the unit just before the first new turn, which holds the tool result that turn answers (not when
      a user message of its own starts the turn), then more earlier units while they add at most a quarter of the room
      that is left.
    - End: the last new turn that fits, or the last one before a user message that makes the template hide the reasoning
      of new turns already in the part (they could not be trained then); the next part goes on from there.
    A new turn that does not fit even with only the unit before it is left out and stays cut off. Nothing marks what
    was left out between the question and the window: neither `middle` nor LLM Suite's own trimming does.

    `last_reply` (a chat-export row, whose last reply is the one it is there for): of the turns after the cut, only
    those since the last question are taken: the last answer and the tool calls that led to it. They are the ones that
    still have their reasoning, and the calls have no row of their own. All turns before that question stay cut off.

    These rules decide the data of every run made with `parts`: changing any of them makes those runs refuse to
    resume (tests/test_data_parts.py pins a fingerprint)."""
    if pieces is None:
        pieces = Pieces(tokenizer)
    head, units = turn_units(messages)
    turns = [u for u, unit in enumerate(units) if any(messages[i].get("role") == "assistant" for i in unit)]

    def open_part(u: int, s: int):
        return _open_part(tokenizer, messages, tools, head, units, u, s, max_tokens, pieces)

    out: list[Encoded] = []
    unstable = 0
    t = part_one.turns_total - part_one.turns_cut_off  # a unit holds at most one assistant message
    if last_reply and t < len(turns):
        start = len(turns) - 1
        while start > t and all(messages[i].get("role") != "user" for i in units[turns[start]]):
            start -= 1
        t = start
    while t < len(turns):
        u = turns[t]
        least = u if messages[units[u][0]].get("role") == "user" else u - 1
        best = open_part(u, least)
        if best is None or best[2] > max_tokens:
            t += 1
            continue
        n = best[2]
        room = (max_tokens - n) // CONTEXT_SHARE
        for s in range(least - 1, -1, -1):
            wider = open_part(u, s)
            if wider is None or wider[2] - n > room:
                break
            best = wider
        r, first, _ = best
        new = [i for i in r.assistant_indices() if i >= first]
        last = _part_end(r, new, max_tokens)
        ids = r.render(last + 1)
        lab = label_turns(r, ids, last + 1, limit=max_tokens, first=first)
        t += new.index(last) + 1
        if lab.n_trained:
            out.append(_finish(ids, lab, LATER_PART, part_one.full_length, lab.turns_trained + lab.turns_unstable, 0,
                               r.messages))
        else:
            unstable += lab.turns_unstable
    return out, unstable


def _open_part(tokenizer, messages: list[dict], tools: list | None, head: int, units: list[list[int]], u: int, s: int,
               max_tokens: int, pieces: Pieces) -> tuple[Renderer, int, int] | None:
    """(renderer, index of the first new turn in its messages, tokens up to that turn's end) of the head, the question
    and everything from unit `s` on, where the first new turn is unit `u`'s; None when the template refuses it."""
    start = units[s][0]
    ask = []
    if messages[start].get("role") != "user":
        ask = [i for i in range(head, start) if messages[i].get("role") == "user"][-1:]
    keep = [*range(head), *ask, *range(start, len(messages))]
    msgs = [messages[i] for i in keep]
    first = keep.index(next(i for i in units[u] if messages[i].get("role") == "assistant"))
    r = Renderer(tokenizer, msgs, tools, cache_limit=2 * max_tokens, pieces=pieces)
    try:
        return r, first, len(r.render(first + 1))
    except TemplateError:
        merged = _alternating(msgs, head)
    if merged is None:
        return None
    first -= len(msgs) - len(merged)
    r = Renderer(tokenizer, merged, tools, cache_limit=2 * max_tokens, pieces=pieces)
    try:
        return r, first, len(r.render(first + 1))
    except TemplateError:
        return None


def _part_end(r: Renderer, turns: list[int], max_tokens: int) -> int:
    """The one of `turns` (a part's new turns, the first of which fits) to end at: the part goes on, turn by turn, while
    the next one fits and leaves everything before it as it was. A turn that would hide the reasoning of the ones
    before it (they could not be trained then) starts the next part, so none is given up for another."""
    last, before = turns[0], r.render(turns[0] + 1)
    for i in turns[1:]:
        try:
            b = r.render(i + 1)
        except TemplateError:
            continue
        if len(b) > max_tokens or b[:len(before)] != before:
            break
        last, before = i, b
    return last


# ----------------------------------------------------------------------------------------------- plain text


def document_ids(tokenizer, text: str) -> list[int]:
    """A document's token ids: the tokenizer's own special-token rule (a BOS for Gemma or Llama, nothing for Qwen),
    then EOS at the document's end unless the tokenizer already put one there."""
    ids = [int(x) for x in tokenizer(text, add_special_tokens=True)["input_ids"]]
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and (not ids or ids[-1] != eos):
        ids.append(int(eos))
    return ids


def text_windows(ids: list[int], *, window: int, overlap: int) -> list[tuple[int, list[int], list[int]]]:
    """(start, input_ids, labels) per window. Window k > 0 starts `window - overlap` tokens after window k-1 and its
    first `overlap` tokens (at least one, so with overlap 0 the first new token still has its predecessor as context)
    are context only. The first window's first token is never trained: nothing predicts it."""
    ctx = max(1, int(overlap))
    if window <= ctx:
        raise ValueError(f"text window ({window}) must be longer than the overlap ({ctx})")
    if len(ids) < 2:
        return []
    out = []
    start = 0
    while True:
        end = min(start + window, len(ids))
        chunk = list(ids[start:end])
        labels = list(chunk)
        for p in range(min(1 if start == 0 else ctx, len(labels))):
            labels[p] = IGNORE
        out.append((start, chunk, labels))
        if end >= len(ids):
            return out
        start += window - ctx
