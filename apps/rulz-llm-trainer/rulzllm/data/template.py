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

A Renderer caches its renders by prefix length, so the long-session code (cutting.py) can re-label a cut prefix
without rendering anything twice.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass

IGNORE = -100

SKIP_TEMPLATE = "template not prefix-stable"   # the RE kit's reasons, word for word
SKIP_NO_ASSISTANT = "no assistant tokens"
SKIP_TEMPLATE_ERROR = "chat template refused it"


class TemplateError(Exception):
    """The chat template (jinja) refused to render a conversation."""


def render_ids(tokenizer, messages: list[dict], tools: list | None, *, add_generation_prompt: bool = False) -> list[int]:
    """Token ids of `messages` rendered with the tokenizer's chat template. transformers 5 returns a dict from
    `apply_chat_template(tokenize=True)`, so the ids are taken from `return_dict=True`'s "input_ids"."""
    try:
        out = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=True,
                                            add_generation_prompt=add_generation_prompt)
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
    200-turn session does not hold every long prefix in memory. None keeps everything."""

    def __init__(self, tokenizer, messages: list[dict], tools: list | None, *, cache_limit: int | None = None):
        self.tokenizer = tokenizer
        self.messages = messages
        self.tools = tools
        self.cache_limit = cache_limit
        self._cache: dict[tuple[int, bool], array] = {}

    def render(self, n: int, generation_prompt: bool = False) -> array:
        """Token ids of the first `n` messages (raises TemplateError when the template refuses them)."""
        key = (n, generation_prompt)
        ids = self._cache.get(key)
        if ids is None:
            ids = as_ids(render_ids(self.tokenizer, self.messages[:n], self.tools,
                                    add_generation_prompt=generation_prompt))
            if self.cache_limit is None or len(ids) <= self.cache_limit:
                self._cache[key] = ids
        return ids

    def assistant_indices(self, upto: int | None = None) -> list[int]:
        """Indices of the assistant messages before `upto` (all when None)."""
        end = len(self.messages) if upto is None else upto
        return [i for i, m in enumerate(self.messages[:end]) if m.get("role") == "assistant"]


@dataclass
class Labelled:
    """Labels of one rendered conversation and how its assistant turns fared."""
    labels: list[int]
    n_trained: int        # labels[1:] != -100: the shifted labels the loss uses
    turns_trained: int
    turns_unstable: int   # not prefix-stable (or a prefix the template refused): left untrained


def label_turns(renderer: Renderer, full, upto: int | None = None) -> Labelled:
    """Labels for `full` (the render of messages[:upto], or of all messages): every assistant message before `upto`
    whose prefix renders (with and without the generation prompt) are exact token prefixes of `full` is trained from
    the end of the generation prompt through its end token; any other turn stays -100 and counts as unstable. The
    first label is always -100 (nothing predicts the first token)."""
    full = as_ids(full)  # the prefix checks compare arrays with arrays (an array never equals a list)
    labels = [IGNORE] * len(full)
    trained = unstable = 0
    for i in renderer.assistant_indices(upto):
        try:
            a = renderer.render(i, True)
            b = renderer.render(i + 1, False)
        except TemplateError:
            unstable += 1
            continue
        if len(b) <= len(a) or len(b) > len(full) or b[:len(a)] != a or full[:len(b)] != b:
            unstable += 1
            continue
        labels[len(a):len(b)] = full[len(a):len(b)]
        trained += 1
    if labels:
        labels[0] = IGNORE
    n_trained = sum(1 for x in labels[1:] if x != IGNORE)
    return Labelled(labels=labels, n_trained=n_trained, turns_trained=trained, turns_unstable=unstable)


def refusal_reason(lab: Labelled) -> str:
    """Why a conversation with nothing to train is refused: the RE kit's split between a template that renders every
    turn differently later and a conversation without assistant tokens."""
    return SKIP_TEMPLATE if lab.turns_unstable else SKIP_NO_ASSISTANT
