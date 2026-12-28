"""The chat-template rule: which tokens of a conversation are trained (the RE kit's `kit/train.py` rule).

    r = Renderer(tokenizer, messages, tools)
    full = r.render(len(messages))                 # the whole conversation's token ids
    lab = label_turns(r, full)                     # labels: assistant spans only, -100 elsewhere

The whole conversation is rendered with the model's own chat template (`apply_chat_template(..., tools=...,
tokenize=True, return_dict=True)`). For every assistant message, the template is rendered up to it with the
generation prompt (a) and through it without (b); both must be exact token prefixes of the whole render, and the span
between them (the message: reasoning, tool calls, answer, through its end token) is trained. A turn that fails this is
left untrained and counted: Qwen3's template, for one, drops earlier turns' reasoning once a later user message
follows, so those turns render differently inside the whole conversation than they would at inference. Training them
would teach tokens the model never sees in that position.

Some templates end the generation prompt with tokens a message without reasoning does not start with, so (a) is no
prefix of it although the answer is the same (answer_start): Qwen3.6 opens "<think>\n", which its thinking-off prompt
closes the way the message does; Gemma 4 adds an empty thought block that it never renders in a message.

A Renderer caches its renders by prefix length, so the long-session code (cutting.py) can re-label a cut prefix
without rendering anything twice. The renders of one conversation repeat each other's text, so they are tokenized in
Pieces: a piece of text that an earlier render had is not tokenized again.
"""
from __future__ import annotations

import json
import re
import unicodedata
from array import array
from dataclasses import dataclass, field

IGNORE = -100

SKIP_TEMPLATE = "template not prefix-stable"   # the RE kit's reasons, word for word
SKIP_NO_ASSISTANT = "no assistant tokens"
SKIP_TEMPLATE_ERROR = "chat template refused it"

EMPTY_THOUGHT = "<|channel>thought\n<channel|>"   # what Gemma 4's generation prompt ends with when thinking is off


class TemplateError(Exception):
    """The chat template (jinja) refused to render a conversation."""


# the tokenizer parts known to work on each stretch of text between two added tokens by itself (Pieces)
_NORMALIZERS = {"NFC", "NFD", "NFKC", "NFKD", "Replace", "Prepend", "Lowercase", "Strip", "StripAccents", "Nmt",
                "Precompiled", "ByteLevel"}
_PRE_TOKENIZERS = {"ByteLevel", "Split", "Metaspace", "Digits", "Punctuation", "Whitespace", "WhitespaceSplit",
                   "BertPreTokenizer", "UnicodeScripts"}
_POST_PROCESSORS = {"ByteLevel", "TemplateProcessing"}


def _part_types(part, inner: str) -> set[str]:
    """The type names of a tokenizers normalizer / pre-tokenizer / post-processor, a Sequence's members included."""
    if part is None:
        return set()
    found, todo = set(), [json.loads(part.__getstate__())]
    while todo:
        d = todo.pop()
        if d["type"] == "Sequence":
            todo += d[inner]
        else:
            found.add(d["type"])
    return found


def cut_tokens(tokenizer) -> tuple[str, ...]:
    """The added tokens of the chat template (<|im_start|> and the like) before which a rendered text can be cut so
    that the pieces, tokenized one by one, give exactly the whole text's tokens; () when that is not certain.

    A fast tokenizer first takes the added tokens out of the raw text (leftmost match), then normalizes and splits
    what is between them, each stretch by itself. So a cut where an added token starts changes nothing, provided that
    no other added token can lie across the cut or look over it (lstrip; single_word and rstrip, which a token that
    starts with punctuation or a symbol does not change) and that every part of the
    tokenizer is one that works stretch by stretch (the lists above, BPE without dropout, no special-token rule of a
    tokenizer class of its own)."""
    from transformers import PreTrainedTokenizerFast as Fast
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase as Base

    try:
        cls, template = type(tokenizer), tokenizer.chat_template
        if (not tokenizer.is_fast or not isinstance(template, str)
                or cls.apply_chat_template is not Base.apply_chat_template or cls.__call__ is not Base.__call__
                or cls._encode_plus is not Fast._encode_plus or tokenizer.split_special_tokens
                or getattr(tokenizer, "sanitize_control_tokens", False)):
            return ()
        backend = tokenizer.backend_tokenizer
        if (type(backend.model).__name__ != "BPE" or backend.model.dropout
                or not _part_types(backend.normalizer, "normalizers") <= _NORMALIZERS
                or not _part_types(backend.pre_tokenizer, "pretokenizers") <= _PRE_TOKENIZERS
                or not _part_types(backend.post_processor, "processors") <= _POST_PROCESSORS):
            return ()
        added = list(backend.get_added_tokens_decoder().values())
    except Exception:  # noqa: BLE001  (a tokenizer without these parts: the whole text is tokenized each time)
        return ()
    cuts = []
    for t in added:
        s = t.content
        if (not s or s not in template or t.normalized or t.lstrip or t.single_word
                or unicodedata.category(s[0])[0] not in "PS" or unicodedata.category(s[0]) == "Pc"):
            continue
        for other in added:
            o = other.content
            if (o.find(s, 1) >= 0 or any(s.startswith(o[k:]) for k in range(1, len(o)))  # it can lie across the cut
                    or (o != s and o.startswith(s) and (other.lstrip or other.single_word))):
                break
        else:
            cuts.append(s)
    return tuple(cuts)


class Pieces:
    """Tokenizes rendered text in the pieces between cut_tokens, each distinct piece once until forget() (or until they
    are KEEP times the longest text: a template whose tokens do not separate the turns makes ever longer pieces)."""

    KEEP = 4

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.cuts = cut_tokens(tokenizer)
        self._cut = re.compile("|".join(map(re.escape, self.cuts)))
        self._ids: dict[str, array] = {}
        self._kept = self._longest = 0  # tokens
        self._ahead: dict[str, array] = {}
        self._texts: dict[int, tuple[list[dict], list | None, str]] = {}  # by id(messages)

    def look_ahead(self, conversations: list[tuple[list[dict], list | None]]) -> None:
        """Tokenize the text of the (messages, tools) that come next in one call, which takes much less time than a
        call for each, and keep that text (whole_text). forget() keeps both until the next look_ahead. One that
        the template refuses is left out: its own render says why. Does nothing where the text cannot be cut."""
        self._ahead, self._texts = {}, {}
        if not self.cuts:
            return
        new: dict[str, None] = {}
        for messages, tools in conversations:
            try:
                text = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                                          add_generation_prompt=False)
            except Exception:  # noqa: BLE001  (as in render_ids)
                continue
            self._texts[id(messages)] = (messages, tools, text)
            new.update(dict.fromkeys(self._split(text)))
        if new:
            self._ahead = {p: array("i", ids) for p, ids in
                           zip(new, self.tokenizer(list(new), add_special_tokens=False)["input_ids"])}

    def whole_text(self, messages: list[dict], tools: list | None) -> str | None:
        """The render of these very messages when look_ahead has just made it (handed out once), else None."""
        kept = self._texts.pop(id(messages), None)
        return kept[2] if kept is not None and kept[0] is messages and kept[1] is tools else None

    def forget(self) -> None:
        self._ids.clear()
        self._kept = self._longest = 0

    def _split(self, text: str) -> list[str]:
        """`text` cut before each of the cut tokens (one pass finds them all: none lies across another, cut_tokens)."""
        if not self.cuts:
            return [text]
        at = [0, *(m.start() for m in self._cut.finditer(text)), len(text)]
        return [text[a:b] for a, b in zip(at, at[1:]) if b > a]

    def prefix_ids(self, text: str, full: array) -> array | None:
        """ids(text) when `full` starts with them, else None. The pieces that are known already often show that it does
        not, and the others are then not tokenized."""
        parts = self._split(text)
        at = 0
        for p in parts:
            known = self._ids.get(p, self._ahead.get(p))
            if known is None:
                break
            if full[at:at + len(known)] != known:
                return None
            at += len(known)
        ids = self.ids(text, parts)
        return ids if full[:len(ids)] == ids else None

    def ids(self, text: str, parts: list[str] | None = None) -> array:
        """The token ids of `text` (`parts`: its pieces, when the caller has them)."""
        if parts is None:
            parts = self._split(text)
        new = []
        for p in dict.fromkeys(parts):
            if p in self._ids:
                continue
            if p in self._ahead:
                self._ids[p] = self._ahead[p]
                self._kept += len(self._ids[p])
            else:
                new.append(p)
        if new:
            for p, ids in zip(new, self.tokenizer(new, add_special_tokens=False)["input_ids"]):
                self._ids[p] = array("i", ids)
                self._kept += len(ids)
                if self._ahead and len(p) < 64:  # the generation prompt: the next conversations have it too
                    self._ahead[p] = self._ids[p]
        out = array("i")
        for p in parts:
            out += self._ids[p]
        self._longest = max(self._longest, len(out))
        if self._kept > self.KEEP * self._longest:
            self._ids.clear()
            self._kept = 0
        return out


def render_ids(tokenizer, messages: list[dict], tools: list | None, *, add_generation_prompt: bool = False,
               pieces: Pieces | None = None, start_of: array | None = None, **template_kw) -> list[int] | array | None:
    """Token ids of `messages` rendered with the tokenizer's chat template (`template_kw`: variables for the template).
    transformers 5 returns a dict from `apply_chat_template(tokenize=True)`, so the ids are taken from
    `return_dict=True`'s "input_ids". With `pieces` (of this tokenizer) the same ids as an array, tokenizing only what
    it has not seen yet, and with `start_of` as well None unless that starts with them (Pieces.prefix_ids)."""
    try:
        if pieces is not None and pieces.cuts:
            text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                                 add_generation_prompt=add_generation_prompt, **template_kw)
            return pieces.ids(text) if start_of is None else pieces.prefix_ids(text, start_of)
        out = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=True,
                                            add_generation_prompt=add_generation_prompt, **template_kw)
    except Exception as e:  # jinja TemplateError, or a template that raises on this conversation
        raise TemplateError(str(e)) from e
    ids = out["input_ids"]
    if ids and isinstance(ids[0], list):  # a batch of one
        ids = ids[0]
    return [int(x) for x in ids]


def as_ids(ids) -> array:
    """Token ids as a compact array('i') (4 bytes a token instead of a list's object per token)."""
    return ids if isinstance(ids, array) and ids.typecode == "i" else array("i", ids)


class Renderer:
    """Renders prefixes `messages[:n]` of one conversation as array('i') token ids, each (n, generation prompt) once.

    Renders up to `cache_limit` tokens are kept for reuse (the labelling renders every assistant turn's prefix twice
    and the long-session code re-labels a cut prefix); longer ones are returned but not kept, so a 100k-token,
    200-turn session does not hold every long prefix in memory. None keeps everything. `pieces` can be shared by the
    Renderers of related conversations (the same one cut differently, one prompt with two answers)."""

    def __init__(self, tokenizer, messages: list[dict], tools: list | None, *, cache_limit: int | None = None,
                 pieces: Pieces | None = None):
        self.tokenizer = tokenizer
        self.messages = messages
        self.tools = tools
        self.cache_limit = cache_limit
        self.pieces = pieces if pieces is not None else Pieces(tokenizer)
        self._cache: dict[tuple, array] = {}
        self._empty_thought: array | None = None

    def render(self, n: int, generation_prompt: bool = False, **template_kw) -> array:
        """Token ids of the first `n` messages (raises TemplateError when the template refuses them)."""
        key = (n, generation_prompt, *sorted(template_kw.items()))
        ids = self._cache.get(key)
        if ids is None:
            text = (self.pieces.whole_text(self.messages, self.tools)
                    if n == len(self.messages) and not generation_prompt and not template_kw else None)
            ids = self.pieces.ids(text) if text is not None else as_ids(render_ids(
                self.tokenizer, self.messages[:n], self.tools, add_generation_prompt=generation_prompt,
                pieces=self.pieces, **template_kw))
            if self.cache_limit is None or len(ids) <= self.cache_limit:
                self._cache[key] = ids
        return ids

    def prefix(self, n: int, full: array) -> array | None:
        """render(n) when `full` starts with it, else None: found without tokenizing all of a render that is not kept
        yet and starts differently."""
        if self.pieces.cuts and (n, False) not in self._cache and n < len(self.messages):
            return render_ids(self.tokenizer, self.messages[:n], self.tools, pieces=self.pieces, start_of=full)
        ids = self.render(n)
        return ids if full[:len(ids)] == ids else None

    def empty_thought(self) -> array:
        """Token ids of Gemma 4's empty thought block (ordinary text to any other tokenizer)."""
        if self._empty_thought is None:
            self._empty_thought = as_ids(self.tokenizer(EMPTY_THOUGHT, add_special_tokens=False)["input_ids"])
        return self._empty_thought

    def assistant_indices(self, upto: int | None = None) -> list[int]:
        """Indices of the assistant messages before `upto` (all when None)."""
        end = len(self.messages) if upto is None else upto
        return [i for i, m in enumerate(self.messages[:end]) if m.get("role") == "assistant"]


def answer_start(renderer: Renderer, i: int, b: array) -> tuple[int, array] | None:
    """(start, block): the tokens b[start:] of `b` (the render through assistant message `i`) are what the model writes
    after the generation prompt, None when no generation prompt fits `b`. `block` is what the prompt has just before
    them and `b` does not (Gemma 4's empty thought block), else empty. Raises TemplateError. The other prompts are only
    tried when the plain one is no prefix of `b`."""
    none = array("i")
    a = renderer.render(i, True)
    if len(a) < len(b) and b[:len(a)] == a:
        return len(a), none
    block = renderer.empty_thought()
    head = len(a) - len(block)
    if head > 0 and a[head:] == block and b[:head] == a[:head]:
        if b[head:head + 1] != block[:1]:  # no reasoning: the message has no thought block at all
            return (head, block) if len(b) > head else None
        opened = len(a) - 1  # reasoning: the message opens the same block and writes into it before closing it
        return (opened, none) if len(b) > opened and b[:opened] == a[:opened] else None
    # Qwen3.6: "<think>\n" against the message's "<think>\n\n</think>\n\n" ("\n\n" is one token). Its thinking-off
    # prompt is that text exactly, so the empty think block stays untrained
    a = renderer.render(i, True, enable_thinking=False)
    return (len(a), none) if len(a) < len(b) and b[:len(a)] == a else None


@dataclass
class Labelled:
    """Labels of one rendered conversation and how its assistant turns fared."""
    labels: list[int]
    n_trained: int        # labels[1:] != -100: the shifted labels the loss uses
    turns_trained: int
    turns_unstable: int   # not prefix-stable (or a prefix the template refused): left untrained
    ids: list[int] | None = None   # the tokens the labels are for when they are not `full` itself (label_turns)
    spans: list[tuple[int, int, int]] = field(default_factory=list)  # (message index, start, end) per trained turn


def label_turns(renderer: Renderer, full, upto: int | None = None, *, limit: int | None = None,
                first: int = 0) -> Labelled:
    """Labels for `full` (the render of messages[:upto], or of all messages): every assistant message before `upto`
    whose prefix renders (with and without the generation prompt) are exact token prefixes of `full` is trained from
    the end of the generation prompt (answer_start) through its end token; any other turn stays -100 and counts as
    unstable. The first label is always -100 (nothing predicts the first token). Assistant messages before `first` are
    context only: untrained and not counted.

    Gemma 4's prompt has an empty thought block the rendered message lacks. When `full` ends with such an answer the
    block is put in front of it (untrained), so the answer is trained after exactly the prompt it gets at inference;
    `ids` then holds those tokens. Not when that would pass `limit` tokens, and not for an earlier turn: later turns
    see it without the block at inference too."""
    full = as_ids(full)  # the prefix checks compare arrays with arrays (an array never equals a list)
    labels = [IGNORE] * len(full)
    ids = None
    spans = []
    trained = unstable = 0
    for i in renderer.assistant_indices(upto):
        if i < first:
            continue
        try:
            b = renderer.prefix(i + 1, full)
            found = answer_start(renderer, i, b) if b is not None else None
        except TemplateError:
            found = None
        if found is None:
            unstable += 1
            continue
        start, block = found
        labels[start:len(b)] = full[start:len(b)]
        trained += 1
        spans.append((i, start, len(b)))
        if len(block) and len(b) == len(full) and (limit is None or len(full) + len(block) <= limit):
            ids = list(full[:start] + block + full[start:])
            labels[start:start] = [IGNORE] * len(block)
            spans[-1] = (i, start + len(block), len(b) + len(block))
    if labels:
        labels[0] = IGNORE
    n_trained = sum(1 for x in labels[1:] if x != IGNORE)
    return Labelled(labels=labels, n_trained=n_trained, turns_trained=trained, turns_unstable=unstable,
                    ids=ids, spans=spans)


def refusal_reason(lab: Labelled) -> str:
    """Why a conversation with nothing to train is refused: the RE kit's split between a template that renders every
    turn differently later and a conversation without assistant tokens."""
    return SKIP_TEMPLATE if lab.turns_unstable else SKIP_NO_ASSISTANT
