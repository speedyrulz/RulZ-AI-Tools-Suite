"""`middle` mode with chat templates that need strict user/assistant alternation (Gemma-style).

The head (system + first user message) is kept in front of the window. When the window starts with a user turn the
sample would be system, user, user, assistant...; a strict template refuses it. The fix merges the two user messages,
and only when the template refused the plain version."""
import copy

import pytest

from test_data_template import decoded_spans

# Gemma-like: the system message is folded into the first user turn and the roles must alternate user, assistant, ...
STRICT_TEMPLATE = (
    r"{%- if messages[0].role == 'system' %}{%- set sys = messages[0].content %}{%- set msgs = messages[1:] %}"
    r"{%- else %}{%- set sys = '' %}{%- set msgs = messages %}{%- endif %}"
    r"{%- for m in msgs %}"
    r"{%- if (m.role == 'user') != (loop.index0 % 2 == 0) %}"
    r"{{- raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{%- endif %}"
    r"{{- '<|im_start|>' + ('model' if m.role == 'assistant' else 'user') + '\n' }}"
    r"{%- if loop.first and sys %}{{- sys + '\n\n' }}{%- endif %}"
    r"{%- if m.content is string %}{{- m.content }}{%- else %}{{- m.content[0].text }}{%- endif %}"
    r"{{- '<|im_end|>\n' }}{%- endfor %}"
    r"{%- if add_generation_prompt %}{{- '<|im_start|>model\n' }}{%- endif %}")


@pytest.fixture()
def strict_tokenizer(tiny_tokenizer):
    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = STRICT_TEMPLATE
    return tok


WORDS = "the river ran past the mill and the old bridge "


def _chat(turns=6, *, task="Find the key."):
    msgs = [{"role": "system", "content": "You are a reverse engineer."}, {"role": "user", "content": task}]
    for i in range(turns):
        msgs.append({"role": "assistant", "content": f"Answer {i}. " + WORDS * 3})
        if i < turns - 1:
            msgs.append({"role": "user", "content": f"Question {i + 1}? " + WORDS * 3})
    return msgs


def _limit_for(tok, msgs, k):
    """A limit that fits the head plus the last `k` units (users merged), but not one more unit."""
    from rulzllm.data import cutting, template

    head, units = cutting.turn_units(msgs)
    sizes = []
    for kk in (k, k + 1):
        sel = msgs[:head] + [msgs[i] for u in units[len(units) - kk:] for i in u]
        if sel[head]["role"] == "user":
            if isinstance(sel[head]["content"], str):
                sel = sel[:head - 1] + [{"role": "user", "content": sel[head - 1]["content"] + "\n\n"
                                         + sel[head]["content"]}] + sel[head + 1:]
            else:
                sel = sel[:head - 1] + sel[head:]
        sizes.append(len(template.render_ids(tok, sel, None)))
    return sizes[0] + (sizes[1] - sizes[0]) // 2


def test_strict_template_refuses_the_plain_window(strict_tokenizer):
    """The premise: the template itself raises on system, user, user, assistant."""
    from rulzllm.data import template

    msgs = _chat()
    with pytest.raises(template.TemplateError):
        template.render_ids(strict_tokenizer, msgs[:2] + msgs[3:5], None)


def test_middle_merges_the_users_when_the_template_needs_alternation(strict_tokenizer):
    from rulzllm.data import cutting, template

    msgs = _chat()
    head, units = cutting.turn_units(msgs)
    assert head == 2 and units[1][0] == 3 and msgs[3]["role"] == "user"
    limit = _limit_for(strict_tokenizer, msgs, 2)
    enc = cutting.encode_conversation(strict_tokenizer, msgs, None, max_tokens=limit, long_sessions="middle")
    assert isinstance(enc, cutting.Encoded), enc
    assert enc.cut == cutting.MIDDLE_DROPPED and len(enc.input_ids) <= limit
    kept = [i for u in units[len(units) - 2:] for i in u]
    first = kept[0]
    assert msgs[first]["role"] == "user"
    merged = [msgs[0], {"role": "user", "content": msgs[1]["content"] + "\n\n" + msgs[first]["content"]}] + [
        msgs[i] for i in kept[1:]]
    assert enc.input_ids == template.render_ids(strict_tokenizer, merged, None)
    text = strict_tokenizer.decode(enc.input_ids)
    assert "Find the key." in text and "You are a reverse engineer." in text
    # labels stay exact: only the kept assistant turns are trained
    assert decoded_spans(strict_tokenizer, enc.input_ids, enc.labels) == [
        m["content"] + "<|im_end|>\n" for m in merged if m["role"] == "assistant"]
    assert (enc.turns_trained, enc.turns_unstable) == (len(kept) // 2, 0)


def test_non_string_content_drops_the_head_user_instead(strict_tokenizer):
    """Message parts (a list) are not concatenated: the head's user message is dropped, the system message stays."""
    from rulzllm.data import cutting, template

    msgs = _chat()
    for m in msgs:
        if m["role"] == "user" and m["content"] != "Find the key.":
            m["content"] = [{"type": "text", "text": m["content"]}]
    head, units = cutting.turn_units(msgs)
    limit = _limit_for(strict_tokenizer, msgs, 2)
    enc = cutting.encode_conversation(strict_tokenizer, msgs, None, max_tokens=limit, long_sessions="middle")
    assert isinstance(enc, cutting.Encoded), enc
    kept = [i for u in units[len(units) - 2:] for i in u]
    expected = [msgs[0]] + [msgs[i] for i in kept]
    assert enc.input_ids == template.render_ids(strict_tokenizer, expected, None)
    assert "Find the key." not in strict_tokenizer.decode(enc.input_ids)


def test_lenient_template_samples_stay_as_they_are(tiny_tokenizer):
    """Qwen3's template takes two user turns in a row: the sample is system, user, user, ... exactly as before."""
    from rulzllm.data import cutting, template

    msgs = _chat()
    head, units = cutting.turn_units(msgs)
    limit = _limit_for(tiny_tokenizer, msgs, 2)
    enc = cutting.encode_conversation(tiny_tokenizer, msgs, None, max_tokens=limit, long_sessions="middle")
    assert isinstance(enc, cutting.Encoded), enc
    kept = [i for u in units[len(units) - 2:] for i in u]
    plain = msgs[:head] + [msgs[i] for i in kept]
    assert [m["role"] for m in plain[:4]] == ["system", "user", "user", "assistant"]
    assert enc.input_ids == template.render_ids(tiny_tokenizer, plain, None)
    assert "Find the key." in tiny_tokenizer.decode(enc.input_ids)


def test_refusal_counts_before_and_after(strict_tokenizer):
    """Six long conversations: every one of them was refused by the strict template before the fix."""
    from rulzllm.data import cutting

    refused = trained = 0
    for n in range(4, 10):
        msgs = _chat(turns=n, task=f"Find the key number {n}.")
        limit = _limit_for(strict_tokenizer, msgs, 2)
        enc = cutting.encode_conversation(strict_tokenizer, msgs, None, max_tokens=limit, long_sessions="middle")
        if isinstance(enc, cutting.Refusal):
            refused += 1
        else:
            trained += 1
    print(f"refused {refused}, trained {trained}")
    assert (refused, trained) == (0, 6)
