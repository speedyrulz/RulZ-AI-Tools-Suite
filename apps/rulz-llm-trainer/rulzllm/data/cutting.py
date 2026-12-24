"""Fitting samples into `max_tokens`: long conversations (`data.long_sessions`) and plain-text windows.

    enc = encode_conversation(tokenizer, messages, tools, max_tokens=16384, long_sessions="cut")
    windows = text_windows(document_ids(tokenizer, text), window=4096, overlap=256)

Long conversations (plan section 3: at 16k most RE sessions are longer than the limit):
- `cut` (default): the sample ends at the last assistant turn whose end still fits. That prefix is rendered on its own
  (the template may render its last turn differently than inside the whole session) and labelled again under the
  template rule; the turns after it are not trained. Refused when not even the first assistant turn fits.
- `drop`: a sample over the limit is refused (the RE kit's behaviour: every trained session ends with its answer).
- `middle`: keep the head (system, tools and everything before the first assistant message), drop whole middle turns,
  keep the latest turns that fit (the most that fit, found by trying every count from the most down, since the render
  length need not grow with the turns kept). Lossy: it trains on contexts the model never sees at inference, so it is
  off by default. A turn is an assistant message with its tool results; a later user message starts the turn it is
  answered in, so a kept answer always keeps its question. A template that needs strict user/assistant alternation
  refuses head-user + window-user; then (only then) the two user messages are merged into one (`_alternating`).
Each of them renders what it keeps with the chat template and applies the prefix rule (template.py) to that render.

Plain text: windows of `window` tokens; each window after the first repeats the previous window's last `overlap`
tokens (at least one) as context only (label -100), so every token but a document's first is trained exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .template import (IGNORE, SKIP_TEMPLATE_ERROR, Labelled, Pieces, Renderer, TemplateError, label_turns,
                       refusal_reason)

CUT_AT_TURN = "cut_at_turn"
MIDDLE_DROPPED = "middle_dropped"
LONG_SESSIONS = ("cut", "drop", "middle")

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
    cut: str | None           # None | "cut_at_turn" | "middle_dropped"
    full_length: int          # tokens of the whole conversation before any cut
    turns_total: int          # assistant messages in the whole conversation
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
    """Render, fit and label one conversation (see the module docstring for the three long-session modes). `pieces`:
    template.Pieces of this tokenizer, for a caller with many conversations (emptied here)."""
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
    if long_sessions == "cut":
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
    """End at the last assistant turn whose own render (messages up to and including it) fits.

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
    for i in r.assistant_indices():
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
    if last is None:
        return Refusal(REFUSE_LONG_FIRST_TURN, len(full))
    ids = r.render(last + 1)
    kept_turns = len(r.assistant_indices(last + 1))
    return _finish(ids, label_turns(r, ids, last + 1, limit=max_tokens), CUT_AT_TURN, len(full), total,
                   total - kept_turns, r.messages)


def turn_units(messages: list[dict]) -> tuple[int, list[list[int]]]:
    """(head length, units) for `middle`: the head is every message before the first assistant message; a unit is a
    run of message indices that is kept or dropped whole. A user or system message starts a unit, an assistant
    message starts one unless it answers the user/system message just before it, and tool results join the unit of
    the assistant message that called them."""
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
    """The head's last user message and a window that starts with a user message, made one user turn; None when the
    messages are not in that shape. Used only after the template refused the plain version (Gemma-style templates
    need strict user/assistant alternation), so a template that takes two user turns in a row sees the sample
    unchanged. The two texts are joined by a blank line, so no content is lost. Message parts (a list) are not
    concatenated: then the head's user message is dropped and the window's first one stays (the system message is
    kept). The window never starts at an assistant turn here: that turn answered a different question."""
    if head < 1 or head >= len(msgs) or msgs[head - 1].get("role") != "user" or msgs[head].get("role") != "user":
        return None
    a, b = msgs[head - 1], msgs[head]
    if isinstance(a.get("content"), str) and isinstance(b.get("content"), str):
        return msgs[:head - 1] + [{**a, "content": a["content"] + "\n\n" + b["content"]}] + msgs[head + 1:]
    return msgs[:head - 1] + msgs[head:]


def _middle(tokenizer, messages: list[dict], tools: list | None, full, total: int,
            max_tokens: int, pieces: Pieces) -> Encoded | Refusal:
    """Keep the head and the most trailing units that fit and still give a trainable turn.

    The counts are tried from the most units (all but the first) down to one, and the first that fits wins. No
    bisection: a template may render a longer conversation shorter (one that drops earlier reasoning once later
    messages follow, or keeps the last turn's reasoning only in short chats), so the render length need not grow with
    the number of units kept, and a bisection could drop more turns than needed or refuse a sample that fits. A count
    whose render fits but has no prefix-stable turn is skipped for the next smaller one."""
    head, units = turn_units(messages)
    if not units:
        return Refusal(REFUSE_LONG, len(full))
    refusal = Refusal(REFUSE_LONG_MIDDLE, len(full))
    for k in range(len(units) - 1, 0, -1):  # all units is the whole conversation, which does not fit
        msgs = [messages[i] for i in list(range(head)) + [i for u in units[len(units) - k:] for i in u]]
        r = Renderer(tokenizer, msgs, tools, cache_limit=2 * max_tokens, pieces=pieces)
        try:
            ids = r.render(len(msgs))
        except TemplateError:
            fixed = _alternating(msgs, head)
            if fixed is None:
                continue
            msgs = fixed
            r = Renderer(tokenizer, msgs, tools, cache_limit=2 * max_tokens, pieces=pieces)
            try:
                ids = r.render(len(msgs))
            except TemplateError:
                continue
        if len(ids) > max_tokens:
            continue
        kept_turns = len(r.assistant_indices())
        enc = _finish(ids, label_turns(r, ids, limit=max_tokens), MIDDLE_DROPPED, len(full), total,
                      total - kept_turns, msgs)
        if isinstance(enc, Encoded):
            return enc
        if kept_turns:  # a count with no assistant turn left says nothing about why the long one did not fit
            refusal = enc
    return refusal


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
