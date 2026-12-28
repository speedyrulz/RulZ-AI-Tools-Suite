"""rulzllm.data.template cuts a rendered text in one pass, and does not tokenize the render of an earlier turn whose
known pieces already show that the whole conversation does not start with it."""
from __future__ import annotations

import random
import re
from array import array

import pytest
from conftest import _train_tokenizer, make_re_sample

WORDS = ["xor", "key", "der Schl\u00fcssel", "\u9375", "\U0001f511", " ", "\n\n", "<|im_start|>", "<|im_end|>",
         "<think>", "</think>", "<|im_start", "|>", "<tool_call>", "a\u0301"]


def _text(r, n=12):
    return "".join(r.choice(WORDS) for _ in range(r.randint(0, n)))


def _chat(r, turns):
    msgs = [{"role": "system", "content": "Be brief."}] if r.random() < 0.5 else []
    for i in range(turns):
        msgs += [{"role": "user", "content": f"Q{i} {_text(r)}"}, {"role": "assistant", "content": f"A{i} {_text(r)}"}]
        if r.random() < 0.3:
            msgs[-1]["reasoning_content"] = f"R{i} {_text(r)}"
    return msgs


def test_an_earlier_turn_that_renders_differently_is_not_tokenized(tiny_tokenizer, monkeypatch):
    """Qwen3's template puts an empty think block before the last answer only, so the render through an earlier answer
    has one that the whole conversation lacks."""
    from rulzllm.data import cutting, template

    chats = [[{"role": "user", "content": f"Question {i} {k}?"} if k % 2 == 0 else
              {"role": "assistant", "content": f"Answer {i} {k}."} for k in range(8)] for i in range(5)]
    pieces = template.Pieces(tiny_tokenizer)
    pieces.look_ahead([(c, None) for c in chats])
    cutting.encode_conversation(tiny_tokenizer, chats[0], None, max_tokens=4096, pieces=pieces)  # (its prompt is new)
    calls = []
    real = type(tiny_tokenizer)._encode_plus

    def counting(self, text, *a, **kw):
        calls.append(text)
        return real(self, text, *a, **kw)

    monkeypatch.setattr(type(tiny_tokenizer), "_encode_plus", counting)
    found = [cutting.encode_conversation(tiny_tokenizer, c, None, max_tokens=4096, pieces=pieces) for c in chats[1:]]
    assert [(e.turns_trained, e.turns_unstable) for e in found] == [(1, 3)] * 4
    assert calls == []


def test_a_text_is_searched_once_however_many_tokens_can_cut_it(tiny_tokenizer):
    from rulzllm.data.template import Pieces

    class Text(str):
        def split(self, *a):
            raise AssertionError("one search per token")

    pieces = Pieces(tiny_tokenizer)
    assert len(pieces.cuts) > 1
    assert pieces._split(Text("a<|im_start|>b<|im_end|>")) == ["a", "<|im_start|>b", "<|im_end|>"]


def _split_one_by_one(cuts, text):
    parts = [text]
    for cut in cuts:
        split = []
        for p in parts:
            head, *rest = p.split(cut)
            split += [head] * bool(head) + [cut + x for x in rest]
        parts = split
    return parts


def test_the_pieces_are_those_of_splitting_at_one_token_after_the_other(tiny_tokenizer):
    from tokenizers import AddedToken

    from rulzllm.data.template import Pieces

    tok = _train_tokenizer()  # one cut token that starts with another
    tok.backend_tokenizer.add_special_tokens([AddedToken("<|im_start|>user", normalized=False)])
    r = random.Random(2)
    for t in (tiny_tokenizer, tok):
        pieces = Pieces(t)
        for text in ["", "<|im_start|>", "<|im_start|>user", "no token", "<|im_start|><|im_start|>user<|im_end|>",
                     *(_text(r, 30) for _ in range(300))]:
            assert pieces._split(text) == _split_one_by_one(pieces.cuts, text), repr(text)
            assert "".join(pieces._split(text)) == text


@pytest.mark.parametrize("ahead", [False, True])
def test_prefix_is_the_render_when_the_conversation_starts_with_it(tiny_tokenizer, ahead):
    from rulzllm.data.template import Pieces, Renderer, TemplateError, as_ids, render_ids

    r = random.Random(4)
    rows = [(_chat(r, r.randint(1, 5)), None) for _ in range(40)]
    rows += [([], None), ([{"role": "assistant", "content": "alone"}], None)]
    rows += [(x["messages"], x["tools"]) for x in (make_re_sample(turns=3), make_re_sample(turns=1, reasoning=False))]
    pieces = Pieces(tiny_tokenizer)
    if ahead:
        pieces.look_ahead(rows)
    same = other = 0
    for msgs, tools in rows:
        pieces.forget()
        renderer = Renderer(tiny_tokenizer, msgs, tools, pieces=pieces)
        try:
            full = renderer.render(len(msgs))
        except TemplateError:
            with pytest.raises(TemplateError):
                render_ids(tiny_tokenizer, msgs, tools)
            continue
        for n in range(1, len(msgs) + 1):
            want = as_ids(render_ids(tiny_tokenizer, msgs[:n], tools))
            got = renderer.prefix(n, full)
            assert got == (want if full[:len(want)] == want else None)
            same, other = same + (got is not None), other + (got is None)
        assert renderer.prefix(len(msgs), array("i")) is None or not full
    assert same > 40 and other > 40


def test_a_refused_prefix_is_an_error_as_before(tiny_tokenizer):
    from rulzllm.data.template import Pieces, Renderer, TemplateError, label_turns

    tok = _train_tokenizer()
    tok.chat_template = re.sub(r"^", "{%- if messages|length == 2 %}{{ raise_exception('no') }}{%- endif %}",
                               tok.chat_template, count=1)
    msgs = _chat(random.Random(1), 2)[-4:]
    renderer = Renderer(tok, msgs, None, pieces=Pieces(tok))
    full = renderer.render(4)
    with pytest.raises(TemplateError):
        renderer.prefix(2, full)
    lab = label_turns(renderer, full)
    assert (lab.turns_trained, lab.turns_unstable) == (1, 1)
