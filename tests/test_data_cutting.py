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
    assert enc.input_ids == r.render(asst[1] + 1) and len(enc.input_ids) <= limit
    assert (enc.turns_total, enc.turns_trained, enc.turns_unstable, enc.turns_cut_off) == (5, 2, 0, 3)
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == [_turn_text(0), _turn_text(1)]

    r2 = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=ends[0] - 1, long_sessions="cut")
    assert isinstance(r2, cutting.Refusal) and r2.reason == cutting.REFUSE_LONG_FIRST_TURN and r2.full_length == full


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
