"""rulzllm.data.cutting: long sessions (cut / drop / middle) and plain-text windows."""
import pytest

from conftest import make_re_sample
from test_data_template import IGNORE, decoded_spans


def _long_re(turns=4, filler=3):
    from rulzllm.data import formats

    s = make_re_sample(turns=turns, filler=filler)
    return formats.fix_tool_calls(s["messages"]), s["tools"]


def _turn_text(i, filler=3):
    return (f"<think>\n{f'Step {i}: look at the function at 0x40{i}000. ' * filler}\n</think>\n\n<tool_call>\n"
            f'{{"name": "rea__decompile", "arguments": {{"address": "0x40{i}000"}}}}\n</tool_call><|im_end|>\n')


FINAL = "<think>\nAll checks combine into the key.\n</think>\n\nThe key is ALICE-5A13.<|im_end|>\n"


def test_cut_at_last_fitting_turn(tiny_tokenizer):
    from rulzllm.data import cutting, template

    msgs, tools = _long_re()
    r = template.Renderer(tiny_tokenizer, msgs, tools)
    asst = r.assistant_indices()
    ends = [len(r.render(i + 1)) for i in asst]
    full = len(r.render(len(msgs)))
    limit = (ends[1] + ends[2]) // 2  # turns 0 and 1 fit, turn 2 does not
    assert limit < full
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=limit, long_sessions="cut")
    assert enc.cut == cutting.CUT_AT_TURN and enc.full_length == full
    assert enc.input_ids == list(r.render(asst[1] + 1)) and len(enc.input_ids) <= limit
    assert (enc.turns_total, enc.turns_trained, enc.turns_unstable, enc.turns_cut_off) == (5, 2, 0, 3)
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == [_turn_text(0), _turn_text(1)]

    r2 = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=ends[0] - 1, long_sessions="cut")
    assert isinstance(r2, cutting.Refusal) and r2.reason == cutting.REFUSE_LONG_FIRST_TURN and r2.full_length == full


def test_cut_stops_measuring_past_the_limit(tiny_tokenizer, monkeypatch):
    """A long session cut early does not render every later prefix: the result equals the exhaustive scan's (last
    turn whose end fits), with far fewer renders."""
    from rulzllm.data import cutting, template

    msgs, tools = _long_re(turns=30, filler=2)
    r = template.Renderer(tiny_tokenizer, msgs, tools)
    asst = r.assistant_indices()
    ends = [len(r.render(i + 1)) for i in asst]
    limit = (ends[4] + ends[5]) // 2
    expected_last = max(i for i, e in zip(asst, ends) if e <= limit)
    assert expected_last == asst[4]
    calls = []
    real = template.render_ids

    def counting(tok, m, t, **kw):
        calls.append(len(m))
        return real(tok, m, t, **kw)

    monkeypatch.setattr(template, "render_ids", counting)
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=limit, long_sessions="cut")
    assert enc.input_ids == list(r.render(expected_last + 1)) and enc.turns_cut_off == len(asst) - 5
    # full render + ends up to a few turns past the limit + the generation-prompt prefixes of the 5 kept turns
    assert len(calls) <= 1 + (5 + cutting.CUT_LOOKAHEAD + 2) + 5 < len(asst)


def test_cut_follows_a_shrinking_render_within_the_look_ahead(tiny_tokenizer):
    """Qwen3 drops earlier reasoning once a new user message follows, so a later prefix can render shorter: two turns
    overflow (A0's long reasoning is still shown), then a user message hides it and A2 fits. The cut ends at A2."""
    from rulzllm.data import cutting, template

    long_r = "the river ran past the mill " * 30
    msgs = [{"role": "user", "content": "Find the key."},
            {"role": "assistant", "content": "Looking.", "reasoning_content": long_r},
            {"role": "tool", "content": "int main() { return 0; }"},
            {"role": "assistant", "content": "Still looking.", "reasoning_content": "Next."},
            {"role": "user", "content": "Any luck?"},
            {"role": "assistant", "content": "Yes: ALICE.", "reasoning_content": "Found it."},
            {"role": "user", "content": "Explain."},
            {"role": "assistant", "content": "Because " + "the miller counted sacks " * 40}]
    r = template.Renderer(tiny_tokenizer, msgs, None)
    ends = {i: len(r.render(i + 1)) for i in r.assistant_indices()}
    limit = ends[5]
    assert ends[1] > limit and ends[3] > limit and ends[7] > limit  # A0 and A1 overflow, A2 fits, A3 overflows
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, None, max_tokens=limit, long_sessions="cut")
    assert isinstance(enc, cutting.Encoded) and enc.cut == cutting.CUT_AT_TURN
    assert enc.input_ids == list(r.render(6))
    assert (enc.turns_total, enc.turns_trained, enc.turns_unstable, enc.turns_cut_off) == (4, 1, 2, 1)
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == [
        "<think>\nFound it.\n</think>\n\nYes: ALICE.<|im_end|>\n"]


def test_renderer_cache_is_bounded(tiny_tokenizer):
    from array import array

    from rulzllm.data import template

    msgs, tools = _long_re(turns=4, filler=3)
    limit = len(template.render_ids(tiny_tokenizer, msgs[:3], tools)) + 1
    r = template.Renderer(tiny_tokenizer, msgs, tools, cache_limit=limit)
    short = r.render(3)
    long_ids = r.render(len(msgs))
    assert isinstance(short, array) and short.typecode == "i" and len(short) <= limit < len(long_ids)
    assert (3, False) in r._cache and (len(msgs), False) not in r._cache
    assert r.render(len(msgs)) == long_ids  # rendered again, same ids


def test_drop_refuses_long_sessions(tiny_tokenizer):
    from rulzllm.data import cutting

    msgs, tools = _long_re()
    whole = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=100_000, long_sessions="drop")
    n = len(whole.input_ids)
    assert whole.cut is None and whole.turns_trained == 5
    r = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=n - 1, long_sessions="drop")
    assert isinstance(r, cutting.Refusal) and r.reason == cutting.REFUSE_LONG and r.full_length == n
    same = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=n, long_sessions="drop")
    assert same.input_ids == whole.input_ids and same.labels == whole.labels


def test_middle_keeps_head_and_latest_turns(tiny_tokenizer):
    from rulzllm.data import cutting, template

    msgs, tools = _long_re()
    head, units = cutting.turn_units(msgs)
    assert head == 2 and units == [[2, 3], [4, 5], [6, 7], [8, 9], [10]]

    def kept(k):
        return msgs[:head] + [msgs[i] for u in units[len(units) - k:] for i in u]

    lens = {k: len(template.render_ids(tiny_tokenizer, kept(k), tools)) for k in range(1, 5)}
    limit = (lens[2] + lens[3]) // 2
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=limit, long_sessions="middle")
    assert enc.cut == cutting.MIDDLE_DROPPED
    assert enc.input_ids == template.render_ids(tiny_tokenizer, kept(2), tools) and len(enc.input_ids) <= limit
    assert (enc.turns_total, enc.turns_trained, enc.turns_unstable, enc.turns_cut_off) == (5, 2, 0, 3)
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == [_turn_text(3), FINAL]
    text = tiny_tokenizer.decode(enc.input_ids)
    assert "# Tools" in text and "find the license key" in text and "0x400000" not in text

    r = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=lens[1] - 1, long_sessions="middle")
    assert isinstance(r, cutting.Refusal) and r.reason == cutting.REFUSE_LONG_MIDDLE


# Shows the last assistant turn's reasoning only in short chats (5 messages or fewer): keeping MORE turns can render
# SHORTER, so the render length is not monotonic in the number of turns kept.
SHORT_CHAT_REASONING_TEMPLATE = (
    r"{%- for m in messages %}{{- '<|im_start|>' + m.role + '\n' }}"
    r"{%- if m.role == 'assistant' and loop.last and messages|length <= 5 and m.reasoning_content %}"
    r"{{- '<think>' + m.reasoning_content + '</think>' }}{%- endif %}"
    r"{{- m.content + '<|im_end|>\n' }}{%- endfor %}"
    r"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}")


def test_middle_does_not_assume_monotonic_lengths(tiny_tokenizer):
    """With 1 or 2 trailing units kept the final turn shows its long reasoning and does not fit; with 3 it renders
    without and fits. A bisection over the count (2 too long, then 1 too long) would refuse the sample; the scan
    keeps 3 units, and every kept turn is prefix-stable."""
    import copy

    from rulzllm.data import cutting, template

    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = SHORT_CHAT_REASONING_TEMPLATE
    words = "the river ran past the mill "
    msgs = [{"role": "system", "content": "You are a reverse engineer."},
            {"role": "user", "content": "Find the key."},
            {"role": "assistant", "content": "Look at main."}, {"role": "tool", "content": words * 40},
            {"role": "assistant", "content": "Look at check."}, {"role": "tool", "content": "xor 0x5A"},
            {"role": "assistant", "content": "Look at the table."}, {"role": "tool", "content": "13 37"},
            {"role": "assistant", "content": "The key is ALICE-5A13.", "reasoning_content": words * 40}]
    head, units = cutting.turn_units(msgs)
    assert head == 2 and len(units) == 4

    def kept(k):
        return msgs[:head] + [msgs[i] for u in units[len(units) - k:] for i in u]

    lens = {k: len(template.render_ids(tok, kept(k), None)) for k in range(1, 5)}
    limit = lens[3]
    assert lens[1] > limit and lens[2] > limit and lens[4] > limit  # not monotonic: 1 and 2 are longer than 3
    enc = cutting.encode_conversation(tok, msgs, None, max_tokens=limit, long_sessions="middle")
    assert isinstance(enc, cutting.Encoded) and enc.cut == cutting.MIDDLE_DROPPED
    assert enc.input_ids == template.render_ids(tok, kept(3), None)
    assert (enc.turns_total, enc.turns_trained, enc.turns_unstable, enc.turns_cut_off) == (4, 3, 0, 1)
    assert decoded_spans(tok, enc.input_ids, enc.labels) == [
        "Look at check.<|im_end|>\n", "Look at the table.<|im_end|>\n", "The key is ALICE-5A13.<|im_end|>\n"]
    r = cutting.encode_conversation(tok, msgs, None, max_tokens=limit - 1, long_sessions="middle")
    assert isinstance(r, cutting.Refusal) and r.reason == cutting.REFUSE_LONG_MIDDLE


def test_turn_units_keep_questions_with_answers():
    from rulzllm.data import cutting

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "content": "r"}, {"role": "assistant", "content": "a2"}]
    assert cutting.turn_units(msgs) == (2, [[2], [3, 4, 5], [6]])


def test_unknown_long_sessions_mode(tiny_tokenizer):
    from rulzllm.data import cutting

    with pytest.raises(ValueError, match="long_sessions"):
        cutting.encode_conversation(tiny_tokenizer, [{"role": "user", "content": "x"}], None, max_tokens=10,
                                    long_sessions="squash")


@pytest.mark.parametrize("overlap", [0, 1, 4, 15])
def test_text_windows_train_each_token_once(overlap):
    from rulzllm.data import cutting

    ids = list(range(1000, 1103))  # 103 tokens
    wins = cutting.text_windows(ids, window=16, overlap=overlap)
    trained = []
    for start, chunk, labels in wins:
        assert chunk == ids[start:start + len(chunk)] and len(chunk) <= 16
        assert labels[0] == IGNORE
        assert sum(1 for x in labels[1:] if x != IGNORE) >= 1
        trained += [start + p for p, x in enumerate(labels) if x != IGNORE]
        ctx = 1 if start == 0 else max(1, overlap)
        assert all(x == IGNORE for x in labels[:ctx]) and labels[ctx:] == chunk[ctx:]
    assert sorted(trained) == list(range(1, len(ids)))  # every token but the first, exactly once
    assert wins[-1][1][-1] == ids[-1]


def test_text_windows_edges():
    from rulzllm.data import cutting

    assert cutting.text_windows([5], window=8, overlap=2) == []
    assert cutting.text_windows([5, 6], window=8, overlap=2) == [(0, [5, 6], [IGNORE, 6])]
    with pytest.raises(ValueError):
        cutting.text_windows(list(range(10)), window=4, overlap=4)


def test_document_ids_end_with_eos(tiny_tokenizer):
    from rulzllm.data import cutting

    eos = tiny_tokenizer.eos_token_id
    ids = cutting.document_ids(tiny_tokenizer, "The river ran past the mill.")
    assert ids[-1] == eos and ids[:-1] == tiny_tokenizer("The river ran past the mill.", add_special_tokens=False)[
        "input_ids"]
    ended = cutting.document_ids(tiny_tokenizer, "The mill.<|im_end|>")
    assert ended[-1] == eos and ended[-2] != eos


@pytest.mark.parametrize("template_of", ["the model's", "short chats"])
def test_middle_does_not_render_every_count_of_a_very_long_session(tiny_tokenizer, monkeypatch, template_of):
    """The same sample as trying every count from the most down, with far fewer renders of the whole prompt."""
    import copy

    from rulzllm.data import cutting, template

    tok = copy.deepcopy(tiny_tokenizer)
    if template_of == "short chats":  # one that renders a longer conversation shorter
        tok.chat_template = SHORT_CHAT_REASONING_TEMPLATE
    msgs = [{"role": "system", "content": "You are a reverse engineer."}, {"role": "user", "content": "Find the key."}]
    for i in range(200):
        msgs += [{"role": "assistant", "content": f"Look at 0x40{i}.", "reasoning_content": "step " * (i % 7)},
                 {"role": "tool", "content": "xor 0x5A " * (1 + i % 5)}]
    msgs.append({"role": "assistant", "content": "The key is ALICE-5A13.", "reasoning_content": "the mill " * 40})
    real, seen = template.render_ids, []

    def counting(tok, messages, *a, **kw):
        seen.append(len(messages))
        return real(tok, messages, *a, **kw)

    monkeypatch.setattr(template, "render_ids", counting)
    for limit in (400, 900):
        seen.clear()
        new = cutting.encode_conversation(tok, msgs, None, max_tokens=limit, long_sessions="middle")
        long_ones = sum(n > 100 for n in seen)
        with monkeypatch.context() as m:
            m.setattr(cutting, "_top_count", lambda length, n_units, max_tokens: n_units - 1)
            seen.clear()
            every = cutting.encode_conversation(tok, msgs, None, max_tokens=limit, long_sessions="middle")
        assert isinstance(new, cutting.Encoded) and new == every and len(new.input_ids) <= limit
        assert long_ones <= 6 < 100 < sum(n > 100 for n in seen)


def test_middle_tries_every_count_when_a_longer_window_was_shorter():
    """_top_count on made-up lengths: only a length that grows with the count may skip the counts at the top."""
    from rulzllm.data.cutting import _top_count

    def top(length, limit=1000, n=300):
        return _top_count(length, n, limit)

    assert top(lambda k: 10 * k) == 100
    assert top(lambda k: 10 * k, n=20) == 19  # few counts: the loop tries them all
    assert top(lambda k: 10 * k if k < 298 else 5) == 299  # the first measured one fits
    assert top(lambda k: 10 * k if k < 200 else 4 * k) == 299  # 299 is shorter than smaller counts were
    assert top(lambda k: 10 * k - (100 if k > 102 else 0)) == 299  # a shrink soon after the limit
    assert top(lambda k: None if k == 149 else 10 * k) == 299  # a count the template refuses
    assert top(lambda k: 5000 + k) == 299  # none fits
