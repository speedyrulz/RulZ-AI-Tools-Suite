"""Fitting samples into `max_tokens`: long conversations (`data.long_sessions`) and plain-text windows.

    enc = encode_conversation(tokenizer, messages, tools, max_tokens=16384, long_sessions="cut")
    windows = text_windows(document_ids(tokenizer, text), window=4096, overlap=256)

Long conversations (plan section 3: at 16k most RE sessions are longer than the limit):
- `cut` (default): the sample ends at the last assistant turn whose end still fits. That prefix is rendered on its own
  (the template may render its last turn differently than inside the whole session) and labelled again under the
  template rule; the turns after it are not trained. Refused when not even the first assistant turn fits.
- `drop`: a sample over the limit is refused (the RE kit's behaviour: every trained session ends with its answer).
- `middle`: keep the head (system, tools and everything before the first assistant message), drop whole middle turns,
  keep the latest turns that fit. Lossy: it trains on contexts the model never sees at inference, so it is off by
  default. A turn is an assistant message with its tool results; a later user message starts the turn it is answered
  in, so a kept answer always keeps its question.
Each of them renders what it keeps with the chat template and applies the prefix rule (template.py) to that render.

Plain text: windows of `window` tokens; each window after the first repeats the previous window's last `overlap`
tokens (at least one) as context only (label -100), so every token but a document's first is trained exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass

from .template import (IGNORE, SKIP_TEMPLATE_ERROR, Labelled, Renderer, TemplateError, label_turns, refusal_reason,
                       render_ids)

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


@dataclass
class Refusal:
    """A conversation that is not trained, with the reason; full_length is known when the template rendered it."""
    reason: str
    full_length: int | None = None


def encode_conversation(tokenizer, messages: list[dict], tools: list | None, *, max_tokens: int,
                        long_sessions: str = "cut") -> Encoded | Refusal:
    """Render, fit and label one conversation (see the module docstring for the three long-session modes)."""
    if long_sessions not in LONG_SESSIONS:
        raise ValueError(f"long_sessions must be one of {', '.join(LONG_SESSIONS)}, not {long_sessions!r}")
    r = Renderer(tokenizer, messages, tools)
    try:
        full = r.render(len(messages))
    except TemplateError as e:
        return Refusal(f"{SKIP_TEMPLATE_ERROR}: {str(e)[:120]}")
    total = len(r.assistant_indices())
    if len(full) <= max_tokens:
        return _finish(full, label_turns(r, full), None, len(full), total, 0)
    if long_sessions == "drop":
        return Refusal(REFUSE_LONG, len(full))
    if long_sessions == "cut":
        return _cut(r, full, total, max_tokens)
    return _middle(tokenizer, messages, tools, full, total, max_tokens)


def _finish(ids: list[int], lab: Labelled, cut: str | None, full_length: int, total: int,
            cut_off: int) -> Encoded | Refusal:
    if lab.n_trained == 0:
        return Refusal(refusal_reason(lab), full_length)
    return Encoded(input_ids=ids, labels=lab.labels, n_trained=lab.n_trained, cut=cut, full_length=full_length,
                   turns_total=total, turns_trained=lab.turns_trained, turns_unstable=lab.turns_unstable,
                   turns_cut_off=cut_off)


def _cut(r: Renderer, full: list[int], total: int, max_tokens: int) -> Encoded | Refusal:
    """End at the last assistant turn whose own render (messages up to and including it) fits. Every turn's end is
    measured, not only until the first one that overflows: a template that drops earlier reasoning once a later user
    message follows can make a longer prefix render shorter."""
    last = None
    for i in r.assistant_indices():
        try:
            if len(r.render(i + 1)) <= max_tokens:
                last = i
        except TemplateError:
            continue
    if last is None:
        return Refusal(REFUSE_LONG_FIRST_TURN, len(full))
    ids = r.render(last + 1)
    kept_turns = len(r.assistant_indices(last + 1))
    return _finish(ids, label_turns(r, ids, last + 1), CUT_AT_TURN, len(full), total, total - kept_turns)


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


def _middle(tokenizer, messages: list[dict], tools: list | None, full: list[int], total: int,
            max_tokens: int) -> Encoded | Refusal:
    """Keep the head and the most trailing units whose render fits. The count is found by bisection; every count it
    settles on was rendered and fits, so the result is within the limit even where the render length does not grow
    strictly with the number of turns kept."""
    head, units = turn_units(messages)
    if not units:
        return Refusal(REFUSE_LONG, len(full))
    renders: dict[int, list[int] | None] = {}

    def kept(k: int) -> list[dict]:
        idx = list(range(head)) + [i for u in units[len(units) - k:] for i in u]
        return [messages[i] for i in idx]

    def fits(k: int) -> bool:
        if k not in renders:
            try:
                renders[k] = render_ids(tokenizer, kept(k), tools)
            except TemplateError:
                renders[k] = None
        ids = renders[k]
        return ids is not None and len(ids) <= max_tokens

    lo, hi = 0, len(units) - 1  # all units is the whole conversation, which does not fit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    if lo == 0 or not fits(lo):
        return Refusal(REFUSE_LONG_MIDDLE, len(full))
    msgs = kept(lo)
    r = Renderer(tokenizer, msgs, tools)
    ids = r.render(len(msgs))
    kept_turns = len(r.assistant_indices())
    return _finish(ids, label_turns(r, ids), MIDDLE_DROPPED, len(full), total, total - kept_turns)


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
