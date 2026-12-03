"""rulzllm.data.template + cutting (fit case): labels cover exactly the assistant spans, unstable turns are counted."""
import copy

from conftest import make_re_sample

IGNORE = -100


def spans(ids, labels):
    """Contiguous labelled runs as (start, end)."""
    out, start = [], None
    for i, x in enumerate(list(labels) + [IGNORE]):
        if x != IGNORE and start is None:
            start = i
        elif x == IGNORE and start is not None:
            out.append((start, i))
            start = None
    return out


def decoded_spans(tok, ids, labels):
    for s, e in spans(ids, labels):
        assert list(labels[s:e]) == list(ids[s:e])
    return [tok.decode(list(ids[s:e]), skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for s, e in spans(ids, labels)]


def _fixed(sample):
    from rulzllm.data import formats

    return formats.fix_tool_calls(sample["messages"]), sample["tools"]


def test_re_labels_are_the_assistant_spans(tiny_tokenizer):
    """Reasoning (<think>), the <tool_call> block and the end token of every assistant turn are trained; system,
    tools, user and tool responses are not."""
    from rulzllm.data import cutting

    msgs, tools = _fixed(make_re_sample(turns=2))
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=100_000)
    assert enc.cut is None and enc.turns_total == 3 and enc.turns_trained == 3 and enc.turns_unstable == 0
    expected = [
        f'<think>\nStep {i}: look at the function at 0x40{i}000. \n</think>\n\n<tool_call>\n'
        f'{{"name": "rea__decompile", "arguments": {{"address": "0x40{i}000"}}}}\n</tool_call><|im_end|>\n'
        for i in range(2)] + ["<think>\nAll checks combine into the key.\n</think>\n\nThe key is ALICE-5A13.<|im_end|>\n"]
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == expected
    whole = tiny_tokenizer.apply_chat_template(msgs, tools=tools, tokenize=True, return_dict=True)["input_ids"]
    assert enc.input_ids == list(whole)
    assert enc.labels[0] == IGNORE
    assert enc.n_trained == sum(1 for x in enc.labels[1:] if x != IGNORE)
    masked = tiny_tokenizer.decode([t for t, lab in zip(enc.input_ids, enc.labels) if lab == IGNORE])
    assert "<tool_response>" in masked and "find the license key" in masked and "rea__decompile" in masked


def test_qwen3_rerender_counts_untrained_turns(tiny_tokenizer):
    """Qwen3's template drops an earlier turn's reasoning once a later user message follows: that turn is not
    prefix-stable, stays untrained and is counted; the last turn is trained."""
    from rulzllm.data import cutting

    msgs = [{"role": "user", "content": "What is 0x5A?"},
            {"role": "assistant", "content": "It is 90.", "reasoning_content": "Hex to decimal."},
            {"role": "user", "content": "And 0x13?"},
            {"role": "assistant", "content": "It is 19.", "reasoning_content": "Again hex."}]
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, None, max_tokens=100_000)
    assert (enc.turns_total, enc.turns_trained, enc.turns_unstable) == (2, 1, 1)
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == [
        "<think>\nAgain hex.\n</think>\n\nIt is 19.<|im_end|>\n"]


def test_no_trainable_turn_is_refused(tiny_tokenizer):
    from rulzllm.data import cutting, template

    only_unstable = [{"role": "user", "content": "Hi"},
                     {"role": "assistant", "content": "Hello.", "reasoning_content": "Greet."},
                     {"role": "user", "content": "Bye"}]
    r = cutting.encode_conversation(tiny_tokenizer, only_unstable, None, max_tokens=100_000)
    assert isinstance(r, cutting.Refusal) and r.reason == template.SKIP_TEMPLATE
    no_assistant = [{"role": "user", "content": "Hi"}]
    r = cutting.encode_conversation(tiny_tokenizer, no_assistant, None, max_tokens=100_000)
    assert isinstance(r, cutting.Refusal) and r.reason == template.SKIP_NO_ASSISTANT


def test_template_error_is_refused(tiny_tokenizer):
    from rulzllm.data import cutting, template

    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = "{{ raise_exception('roles must alternate') }}"
    r = cutting.encode_conversation(tok, [{"role": "user", "content": "x"}], None, max_tokens=1000)
    assert isinstance(r, cutting.Refusal) and r.reason.startswith(template.SKIP_TEMPLATE_ERROR)
    assert "roles must alternate" in r.reason


def test_turns_without_reasoning(tiny_tokenizer):
    """Without reasoning, Qwen3 renders a non-final turn plainly inside the session but with an empty <think> block as
    the last turn of its own prefix: those turns are not prefix-stable; the final answer is trained."""
    from rulzllm.data import cutting

    msgs, tools = _fixed(make_re_sample(turns=2, reasoning=False))
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, tools, max_tokens=100_000)
    assert (enc.turns_trained, enc.turns_unstable) == (1, 2)
    assert decoded_spans(tiny_tokenizer, enc.input_ids, enc.labels) == [
        "<think>\n\n</think>\n\nThe key is ALICE-5A13.<|im_end|>\n"]
