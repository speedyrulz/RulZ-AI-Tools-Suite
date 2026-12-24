"""`data.long_sessions: parts`: a long session as several samples. The first is `cut`'s and alone decides what is held
out, so both settings measure the same held-out loss; every turn is trained in one part at most.

PINNED_PARTS is the data of runs users have: a change of the cutting rule that breaks it would make those runs refuse
to resume, so the rule stays as it is."""
from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter

import pytest

from conftest import FIXTURES, TOOLS, make_re_sample, write_jsonl
from rulzllm.data import build_dataset, cutting, held_out_key, step_plan, template
from rulzllm.data.cutting import LATER_PART
from test_cutting_alternation import STRICT_TEMPLATE
from test_data_template import decoded_spans

IGNORE = -100
SYSTEM, TASK = "You are a reverse engineer.", "Find the key."
WORDS = "the river ran past the mill and the old bridge "
PINNED_PARTS = {
    "qwen3": "02a0af6a6163fa5b0be1fc5d40c6fba2332da371cbea33144538f1660616bdea",
    "alternating": "31a2d6dae7882d1a2bb3a3b6b64432109d16b5ea9ac717473d9a57a3c56df4fe",
}


# ------------------------------------------------------------------------------------------------ sessions
def turn(k, *, reason=True, size=3, result=3):
    """Assistant turn `k` with a tool call, and its result. T<k>. and R<k>. name them."""
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{k}", "type": "function", "function": {"name": "calc__calc", "arguments": {"expr": f"T{k}."}}}]}
    if reason:
        call["reasoning_content"] = f"Think {k}: " + WORDS * size
    return [call, {"role": "tool", "tool_call_id": f"c{k}", "content": f"R{k}. " + WORDS * result}]


def session(n, *, follow=(), reason=True, sizes=None, results=None, size=3, result=3, system=SYSTEM):
    """`n` tool turns and a last answer; after turn k in `follow` the model answers (A<k>.) and the user asks Q<k>."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": TASK}]
    for k in range(n):
        msgs += turn(k, reason=reason, size=(sizes or {}).get(k, size), result=(results or {}).get(k, result))
        if k in follow:
            msgs += [{"role": "assistant", "content": f"A{k}. So far.",
                      **({"reasoning_content": "Sum up."} if reason else {})},
                     {"role": "user", "content": f"Q{k}? Go on."}]
    return msgs + [{"role": "assistant", "content": "A999. The key is X.",
                    **({"reasoning_content": "Done."} if reason else {})}]


def random_session(seed):
    r = random.Random(seed)
    n = r.randrange(12, 40)
    results = {k: r.choice([1, 2, 6, 40]) for k in range(n)}
    return session(n, results=results, system=f"{SYSTEM} {seed}", reason=seed % 4 != 3,
                   follow={k for k in range(n) if seed % 3 and r.random() < 0.15 * (seed % 3)},
                   sizes={k: r.randrange(1, 9) for k in range(n)})


def chat(n, name="chat", words=4):
    msgs = [{"role": "system", "content": "Be brief."}]
    for k in range(n):
        msgs += [{"role": "user", "content": f"Q{k}? {name} " + WORDS * words},
                 {"role": "assistant", "content": f"A{k}. {name} " + WORDS * words}]
    return msgs


def tokens(tok, msgs, tools=TOOLS):
    return len(template.render_ids(tok, msgs, tools))


def split(tok, msgs, limit, tools=TOOLS, pieces=None):
    """(part one, later parts, turns taken that are in no part)."""
    pieces = pieces or template.Pieces(tok)
    one = cutting.encode_conversation(tok, msgs, tools, max_tokens=limit, long_sessions="parts", pieces=pieces)
    assert isinstance(one, cutting.Encoded), one
    later, unstable = cutting.later_parts(tok, msgs, tools, one, max_tokens=limit, pieces=pieces)
    for e in later:
        assert e.cut == LATER_PART and len(e.input_ids) == len(e.labels) <= limit and e.n_trained > 0
        assert e.labels[0] == IGNORE and e.full_length == one.full_length and e.turns_cut_off == 0
        assert e.turns_total == e.turns_trained + e.turns_unstable and len(e.spans) == e.turns_trained
    return one, later, unstable


NAMED = re.compile(r"\b([TA]\d+)\.")


def trained(tok, *parts):
    """The names of the trained turns, part by part."""
    out = []
    for e in parts:
        assert sum(end - start for _, start, end in e.spans) == sum(x != IGNORE for x in e.labels)
        out.append([NAMED.search(tok.decode(e.input_ids[start:end])).group(1) for _, start, end in e.spans])
    return out


def names(msgs):
    return [NAMED.search(json.dumps(m)).group(1) for m in msgs if m["role"] == "assistant"]


def first_new(e):
    """The index in e.messages of the part's first trained turn."""
    return e.spans[0][0]


@pytest.fixture(scope="module")
def strict(tiny_tokenizer):
    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = STRICT_TEMPLATE
    return tok


# ------------------------------------------------------------------------------------------------ cutting
def test_part_one_is_the_sample_of_cut(tiny_tokenizer):
    shortened = 0
    for seed in range(6):
        msgs = random_session(seed)
        for limit in (900, 1500, 100_000):
            a, b = (cutting.encode_conversation(tiny_tokenizer, msgs, TOOLS, max_tokens=limit, long_sessions=mode)
                    for mode in ("cut", "parts"))
            assert a == b
            shortened += getattr(a, "cut", None) == cutting.CUT_AT_TURN
    assert shortened >= 6


def test_every_turn_is_trained_once(tiny_tokenizer):
    msgs = session(30)
    one, later, unstable = split(tiny_tokenizer, msgs, 1200)
    assert len(later) > 3 and unstable == 0
    assert [x for part in trained(tiny_tokenizer, one, *later) for x in part] == names(msgs)
    # what is trained is the same text as in the whole session
    full = template.Renderer(tiny_tokenizer, msgs, TOOLS)
    ids = full.render(len(msgs))
    whole = decoded_spans(tiny_tokenizer, ids, template.label_turns(full, ids).labels)
    assert [x for e in (one, *later) for x in decoded_spans(tiny_tokenizer, e.input_ids, e.labels)] == whole


def test_the_turns_add_up(tiny_tokenizer):
    seen = Counter()
    for seed in range(12):
        msgs = random_session(seed)
        for limit in (900, 1600):
            one = cutting.encode_conversation(tiny_tokenizer, msgs, TOOLS, max_tokens=limit, long_sessions="parts")
            if isinstance(one, cutting.Refusal):
                continue
            one, later, unstable = split(tiny_tokenizer, msgs, limit)
            got = [x for part in trained(tiny_tokenizer, one, *later) for x in part]
            assert len(got) == len(set(got)) and [x for x in names(msgs) if x in set(got)] == got  # once, in order
            taken = sum(e.turns_trained + e.turns_unstable for e in (one, *later)) + unstable
            skipped = one.turns_total - taken
            assert skipped >= 0
            seen.update(parts=len(later), skipped=skipped, unstable=unstable + sum(e.turns_unstable for e in later))
    assert seen["parts"] > 60 and seen["skipped"] and not seen["unstable"]


def test_context_is_untrained_and_holds_the_answered_result(tiny_tokenizer):
    msgs = session(30)
    _, later, _ = split(tiny_tokenizer, msgs, 1200)
    for e in later:
        i = first_new(e)
        assert e.messages[:2] == msgs[:2]
        before, new = e.messages[i - 1], e.messages[i]
        at = msgs.index(new)
        assert before == msgs[at - 1] and before["role"] == "tool"
        assert e.messages[2:i] == msgs[at - (i - 2):at] and i > 3  # one stretch, up to the first new turn
        head = tiny_tokenizer.decode(e.input_ids[:e.spans[0][1]])
        assert before["content"] in head and set(e.labels[:e.spans[0][1]]) == {IGNORE}


@pytest.mark.parametrize("system", [SYSTEM, SYSTEM + " " + WORDS * 35], ids=["small-head", "big-head"])
def test_extra_context_fills_a_quarter_of_the_room(tiny_tokenizer, system):
    msgs = session(40, size=1, result=1, system=system)
    head_tokens = tokens(tiny_tokenizer, msgs[:2])
    found = []
    for limit in (1300, 1400, 1500):
        assert (head_tokens > limit / 2) == (system != SYSTEM)
        found += [(limit, e) for e in split(tiny_tokenizer, msgs, limit)[1]]
    assert len(found) > 10
    for limit, e in found:
        i, at = first_new(e), msgs.index(e.messages[first_new(e)])

        def size(turns):  # tokens up to the first new turn with this many earlier turns (two messages each)
            return tokens(tiny_tokenizer, msgs[:2] + msgs[at - 2 * turns:at + 1])
        least = size(1)
        room = (limit - least) // 4
        have = (i - 2) // 2
        assert size(have) - least <= room < size(have + 1) - least
        assert have > 1 or system != SYSTEM


def test_the_question_being_answered_is_there_once(tiny_tokenizer):
    msgs = session(40, follow={10, 12})
    _, later, _ = split(tiny_tokenizer, msgs, 1200)
    assert "Q" not in str([m for m in later[0].messages[:first_new(later[0])] if m["role"] == "user"])
    question = next(i for i, m in enumerate(msgs) if m["content"] == "Q12? Go on.")
    added = 0
    for e in later:
        read = e.messages[2:first_new(e)]  # between the head and the first new turn
        if msgs.index(e.messages[first_new(e)]) < question:
            assert msgs[question] not in read
            continue
        assert read.count(msgs[question]) == 1
        if read[0] == msgs[question] and read[1] != msgs[question + 1]:
            added += 1
            assert [m for m in read if m["role"] == "user"] == [msgs[question]]  # not the one before it, Q10
    assert added > 1  # put before a window that starts later


def test_no_question_is_added_to_a_window_that_starts_with_one(strict):
    _, later, _ = split(strict, chat(30), 700, None)
    for e in later:
        # the head's user message, then the window's own: one of each, no other question between them
        q = re.findall(r"Q(\d+)\?", e.messages[1]["content"])
        assert len(q) == 2 and q[0] == "0" and e.messages[2]["content"].startswith(f"A{q[1]}.")


def test_a_part_ends_before_a_question_that_would_hide_its_turns(tiny_tokenizer):
    """Qwen3's template hides the reasoning before the last user message, so a part that goes past a new question
    could not train the turns before it: it ends at the answer before the question."""
    msgs = session(16, follow={9})
    question = next(m for m in msgs if m["content"] == "Q9? Go on.")
    found = 0
    for limit in range(700, 1500, 50):
        one, later, unstable = split(tiny_tokenizer, msgs, limit)
        parts = trained(tiny_tokenizer, *later)
        for e, part, after in zip(later, parts, parts[1:]):
            if "A9" not in part or len(part) < 3:
                continue
            assert part[-1] == "A9" and after[0] == "T10"
            r = template.Renderer(tiny_tokenizer, e.messages, TOOLS)  # (all of the session that follows)
            if len(r.render(e.messages.index(question) + 2)) <= limit:  # the next answer would have fitted
                found = limit
                assert unstable == 0 and [x for p in trained(tiny_tokenizer, one, *later) for x in p] == names(msgs)
    assert found


def test_no_turn_is_given_up_for_a_later_one(tiny_tokenizer):
    """With a question every few turns a part could train only the last of the stretches that fit in it. Each stretch
    gets a part instead."""
    for every, limit in ((3, 900), (5, 1500), (8, 3000)):
        msgs = session(60, follow=set(range(every - 1, 60, every)))
        one, later, unstable = split(tiny_tokenizer, msgs, limit)
        got = [x for p in trained(tiny_tokenizer, *later) for x in p]
        assert got == names(msgs)[one.turns_total - one.turns_cut_off:] and len(got) > 40
        assert unstable == sum(e.turns_unstable for e in later) == 0


def test_a_template_that_hides_nothing_goes_on_past_a_question(strict):
    """Then a question is no reason to end a part."""
    _, later, unstable = split(strict, chat(30), 700, None)
    assert unstable == 0 and any(len(p) > 1 for p in trained(strict, *later))


def test_a_turn_that_fits_no_part_is_left_out_and_the_rest_goes_on(tiny_tokenizer):
    huge = session(24, sizes={14: 200})
    one, later, unstable = split(tiny_tokenizer, huge, 1200)
    got = [x for p in trained(tiny_tokenizer, one, *later) for x in p]
    assert set(names(huge)) - set(got) == {"T14", "T15"}  # T15 needs T14 as its context
    assert got[-1] == "A999" and unstable == 0
    assert one.turns_total - sum(e.turns_total for e in later) - one.turns_trained == 2

    result = session(24, results={14: 200})  # a tool result too long to answer
    one, later, _ = split(tiny_tokenizer, result, 1200)
    got = [x for p in trained(tiny_tokenizer, one, *later) for x in p]
    assert set(names(result)) - set(got) == {"T15"} and got[-1] == "A999"
    assert not any("R14." in str(m["content"]) for e in later for m in e.messages[:e.spans[-1][0]])


def test_a_refused_first_part_refuses_the_session(tmp_path, tiny_tokenizer):
    msgs = session(20, sizes={0: 200})
    a, b = (cutting.encode_conversation(tiny_tokenizer, msgs, TOOLS, max_tokens=1200, long_sessions=mode)
            for mode in ("cut", "parts"))
    assert a == b == cutting.Refusal(cutting.REFUSE_LONG_FIRST_TURN, tokens(tiny_tokenizer, msgs))
    path = write_jsonl(tmp_path / "t.jsonl", [{"messages": msgs, "tools": TOOLS, "meta": {"task": "a"}}])
    got = build(tiny_tokenizer, [path], 1200, every=0)
    assert not got.train and got.report["total"]["refused"] == {cutting.REFUSE_LONG_FIRST_TURN: 1}
    assert not any(got.report["total"]["parts"].values())


def test_a_template_that_needs_alternating_turns(strict):
    msgs = chat(40)
    one, later, unstable = split(strict, msgs, 700, None)
    assert len(later) > 3 and unstable == 0
    assert [x for p in trained(strict, one, *later) for x in p] == names(msgs)
    for e in later:
        assert [m["role"] for m in e.messages[:3]] == ["system", "user", "assistant"]
        assert msgs[1]["content"] + "\n\nQ" in e.messages[1]["content"]
    listed = copy.deepcopy(msgs)
    for m in listed:
        m["content"] = [{"type": "text", "text": m["content"]}] if m["role"] == "user" else m["content"]
    one, later, _ = split(strict, listed, 700, None)
    assert [x for p in trained(strict, one, *later) for x in p] == names(msgs)
    assert all(e.messages[0] == msgs[0] and "Q0?" not in str(e.messages[1]) for e in later)  # the head's was dropped


def test_label_turns_from_the_first_new_turn(tiny_tokenizer):
    msgs = session(4)
    r = template.Renderer(tiny_tokenizer, msgs, TOOLS)
    full = r.render(len(msgs))
    every, some = template.label_turns(r, full), template.label_turns(r, full, first=6)
    assert every.turns_trained == 5 and every == template.label_turns(r, full, first=0)
    assert some.turns_trained == 3 and some.turns_unstable == 0 and some.spans == every.spans[2:]
    start = some.spans[0][1]
    assert set(some.labels[:start]) == {IGNORE} and some.labels[start:] == every.labels[start:]
    assert some.n_trained == sum(x != IGNORE for x in some.labels)


def test_pieces_change_nothing(tiny_tokenizer):
    whole = template.Pieces(tiny_tokenizer)
    assert whole.cuts
    whole.cuts = ()
    for seed in (1, 2):
        msgs = random_session(seed)
        assert split(tiny_tokenizer, msgs, 1500) == split(tiny_tokenizer, msgs, 1500, pieces=whole)


def test_the_work_grows_with_the_session_not_with_its_square(tiny_tokenizer, monkeypatch):
    real, done = template.render_ids, Counter()

    def counted(*a, **k):
        ids = real(*a, **k)
        done.update(renders=1, tokens=len(ids))
        return ids

    def work(n):
        msgs = session(n)
        one = cutting.encode_conversation(tiny_tokenizer, msgs, TOOLS, max_tokens=1200)
        done.clear()
        later, _ = cutting.later_parts(tiny_tokenizer, msgs, TOOLS, one, max_tokens=1200)
        return dict(done), len(later)

    monkeypatch.setattr(template, "render_ids", counted)
    (a, few), (b, many) = work(40), work(80)
    assert few > 5 and many > 2 * few - 2
    assert b["renders"] < 2.5 * a["renders"] and b["tokens"] < 2.5 * a["tokens"]


def test_the_settings_know_the_same_modes():
    from rulzllm import config

    assert config.LONG_SESSIONS == cutting.LONG_SESSIONS and config.DataConfig().long_sessions == "cut"


# ------------------------------------------------------------------------------------------------ chat exports
def exported(chats=3, replies=12, *, words=4, thinks=3, tools=()):
    """LLM Suite's chat export (src/main/chat/export.ts): a row per rated reply with the whole chat before it. Only the
    row's own reply has its reasoning. Before the replies in `tools` the model called a tool; of the row's own turn
    that call has its reasoning too."""
    rows = []
    for c in range(chats):
        before = [{"role": "system", "content": "Be brief."}]
        for k in range(replies):
            before.append({"role": "user", "content": f"Q{k}? chat{c} " + WORDS * words})
            call = turn(k, size=1) if k in tools else []
            answer = {"role": "assistant", "content": f"A{k}. chat{c} " + WORDS * words}
            rows.append({"messages": [*before, *call, {**answer, "reasoning_content": f"Why {k}: " + WORDS * thinks}],
                         "tools": [], "meta": {"id": f"c{c}:m{k}", "chat": f"c{c}", "rules": ["ratedUp"]}})
            before += [{x: v for x, v in m.items() if x != "reasoning_content"} for m in (*call, answer)]
    return rows


def last_part(tok, msgs, limit, tools=None):
    """(part one, the one later part or None, turns taken that are in no part) of a chat-export row."""
    one = cutting.encode_conversation(tok, msgs, tools, max_tokens=limit, long_sessions="parts")
    assert isinstance(one, cutting.Encoded), one
    later, unstable = cutting.later_parts(tok, msgs, tools, one, max_tokens=limit, last_reply=True)
    assert len(later) <= 1 and all(len(e.input_ids) <= limit and e.cut == LATER_PART for e in later)
    return one, later[0] if later else None, unstable


def test_a_chat_export_row_trains_only_its_own_answer_after_the_cut(tiny_tokenizer):
    for limit in (500, 700, 900):
        msgs = exported(1, 20)[-1]["messages"]
        one, part, unstable = last_part(tiny_tokenizer, msgs, limit)
        assert one == split(tiny_tokenizer, msgs, limit, None)[0] and one.turns_cut_off > 5 and unstable == 0
        assert trained(tiny_tokenizer, part) == [["A19"]] and part.turns_total == part.turns_trained == 1
        assert decoded_spans(tiny_tokenizer, part.input_ids, part.labels)[0].startswith("<think>\nWhy 19")
        # the head, then whole turns up to the answer: as many as the quarter rule gives any later part
        i = first_new(part)
        assert part.messages[:2] == msgs[:2] and part.messages[2:] == msgs[-(i - 1):]

        def size(turns):  # tokens with this many question and answer pairs, the last one included
            return tokens(tiny_tokenizer, msgs[:2] + msgs[-2 * turns:], None)
        have = (i - 1) // 2
        assert size(have) - size(1) <= (limit - size(1)) // 4 < size(have + 1) - size(1)


def test_a_chat_export_row_without_a_later_part(tiny_tokenizer):
    """Its own answer is in part one already, or it fits in no part: then no other answer takes its place."""
    msgs = exported(1, 8)[-1]["messages"]
    after = msgs + [{"role": "user", "content": "Thanks. " + WORDS * 30}] * 3  # only what follows the answer is cut
    one, part, unstable = last_part(tiny_tokenizer, after, tokens(tiny_tokenizer, msgs, None))
    assert one.cut == cutting.CUT_AT_TURN and one.turns_cut_off == 0 and part is None and unstable == 0
    assert trained(tiny_tokenizer, one) == [["A7"]]

    long = [*msgs[:-1], {**msgs[-1], "reasoning_content": WORDS * 200}]
    one, part, unstable = last_part(tiny_tokenizer, long, 500)
    assert part is None and unstable == 0 and one.turns_cut_off > 1  # (they all stay cut off)
    assert split(tiny_tokenizer, long, 500, None)[1]  # (another row of this shape has later parts)


def test_a_chat_export_row_with_messages_after_its_answer(tiny_tokenizer):
    msgs = exported(1, 16)[-1]["messages"]
    _, plain, _ = last_part(tiny_tokenizer, msgs, 600)
    for after in ([{"role": "user", "content": "Thanks."}],
                  [{"role": "user", "content": "And?"}, {"role": "system", "content": "Stop."},
                   {"role": "user", "content": WORDS * 200}]):
        _, part, _ = last_part(tiny_tokenizer, msgs + after, 600)
        assert (part.input_ids, part.labels) == (plain.input_ids, plain.labels)


def test_a_chat_export_row_whose_answer_the_template_cannot_train(tiny_tokenizer):
    """It counts as a turn that was looked at, and no other answer is trained in its place."""
    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ 'note' if 'HIDDEN' in m.content else m.role }}\n"
                         "{{ m.content }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    msgs = chat(20)
    assert trained(tok, last_part(tok, msgs, 500)[1]) == [["A19"]]
    msgs[-1] = {"role": "assistant", "content": "A19. HIDDEN"}
    one, part, unstable = last_part(tok, msgs, 500)
    assert part is None and unstable == 1 and one.turns_cut_off > 5


def test_a_chat_export_row_that_calls_tools(tiny_tokenizer):
    """The calls that led to the answer have no row of their own, so they are trained with it, each once. Calls of an
    earlier reply are not."""
    msgs = exported(1, 12, tools={3, 11})[-1]["messages"]
    head = msgs[:2]
    assert [m["role"] for m in msgs[-4:]] == ["user", "assistant", "tool", "assistant"]
    _, part, _ = last_part(tiny_tokenizer, msgs, 700)
    assert trained(tiny_tokenizer, part) == [["T11", "A11"]] and part.messages[-4:] == msgs[-4:]

    many = [*msgs[:-1], *(m for k in range(40, 52) for m in turn(k)), msgs[-1]]  # a dozen calls for one question
    reply = ["T11", *(f"T{k}" for k in range(40, 52)), "A11"]
    for row, want in ((many, reply), (many[:-1], reply[:-1])):  # (the second is cut short at a call)
        one = cutting.encode_conversation(tiny_tokenizer, row, None, max_tokens=700, long_sessions="parts")
        later, unstable = cutting.later_parts(tiny_tokenizer, row, None, one, max_tokens=700, last_reply=True)
        assert len(later) > 1 and unstable == 0 and one.turns_cut_off > len(want)
        assert [a for part in later for run in trained(tiny_tokenizer, part) for a in run] == want
        for part in later[1:]:  # each goes on from the question, with the call before its first new turn
            i = first_new(part)
            assert part.messages[:3] == [*head, msgs[-4]] and part.messages[i - 1]["role"] == "tool"

    # part one ends within the last reply: the rest of that reply follows, nothing twice
    short = [*head, *many[-(len(many) - many.index(msgs[-4])):]]
    one = cutting.encode_conversation(tiny_tokenizer, short, None, max_tokens=600, long_sessions="parts")
    later, _ = cutting.later_parts(tiny_tokenizer, short, None, one, max_tokens=600, last_reply=True)
    got = [a for part in (one, *later) for run in trained(tiny_tokenizer, part) for a in run]
    assert got[-len(reply):] == reply and len(got) == len(set(got)) and one.turns_cut_off


def test_a_chat_export_row_with_an_alternating_template(strict):
    msgs = chat(30)
    one, part, unstable = last_part(strict, msgs, 700)
    assert trained(strict, part) == [["A29"]] and unstable == 0
    assert part.messages[1]["content"].startswith(msgs[1]["content"] + "\n\nQ")


# ------------------------------------------------------------------------------------------------ builds
def data_config(paths, limit, mode="parts", every=4, ids=(), **data):
    return {"sources": [{"path": str(p)} for p in paths], "max_tokens": limit, "long_sessions": mode,
            "held_out": {"every": every, "ids": list(ids)}, **data}


def build(tok, paths, limit, mode="parts", cache_dir=None, **kw):
    return build_dataset(data_config(paths, limit, mode, **kw), tok, max_tokens=limit, cache_dir=cache_dir)


def growing(chats=4, turns=(8, 12, 16)):
    """A row per answer, each with the whole chat before it, and no task id. Nothing says they are a chat export."""
    return [{"messages": chat(turns[-1], f"chat{c}")[:1 + 2 * n], "meta": {"id": f"{c}:{n}"}}
            for c in range(chats) for n in turns]


@pytest.fixture
def files(tmp_path):
    sessions = [{"messages": random_session(i), "tools": TOOLS, "meta": {"task": f"t{i:02d}"}} for i in range(16)]
    return [write_jsonl(tmp_path / "train.jsonl", sessions), write_jsonl(tmp_path / "chats.jsonl", growing())]


def first_parts(samples):
    return [s for s in samples if s.cut != LATER_PART]


def check_counts(report):
    for src in [*report["sources"], report["total"]]:
        turns = src["turns"]
        assert turns["total"] == turns["trained"] + turns["not_prefix_stable"] + turns["cut_off"]
        assert turns["cut_off"] >= 0 and src["samples"] == src["train"] + src["held_out"]
        assert src["read"] == src["kept"] + sum(src["refused"].values())
        assert src["tokens"]["trained"] == src["tokens"]["train_trained"] + src["tokens"]["held_out_trained"]


@pytest.mark.parametrize("limit", [700, 1000, 1800])
def test_the_same_samples_are_held_out_as_with_cut(files, tiny_tokenizer, limit):
    cut, parts = (build(tiny_tokenizer, files, limit, mode) for mode in ("cut", "parts"))
    assert cut.held_out and cut.held_out == parts.held_out
    assert held_out_key(cut.held_out) == held_out_key(parts.held_out)
    assert cut.report["held_out"] == parts.report["held_out"]
    assert first_parts(parts.train) == cut.train and len(parts.train) > len(cut.train)
    assert cut.fingerprint != parts.fingerprint
    # later parts come right after their part one, and share its task and source
    for a, b in zip(parts.train, parts.train[1:]):
        if b.cut == LATER_PART:
            assert a.cut in (cutting.CUT_AT_TURN, LATER_PART) and (a.task_id, a.source) == (b.task_id, b.source)
    for s in parts.train:
        assert len(s.input_ids) <= limit and s.n_trained == sum(x != IGNORE for x in s.labels[1:]) > 0

    # the report: a row is counted once, its later parts under `parts`
    check_counts(cut.report)
    check_counts(parts.report)
    a, b, p = cut.report["total"], parts.report["total"], parts.report["total"]["parts"]
    assert all(a[k] == b[k] for k in ("read", "kept", "cut", "dropped", "held_out", "refused", "histogram"))
    more = [s for s in parts.train if s.cut == LATER_PART]
    assert p["samples"] == len(more) == b["train"] - a["train"]
    assert p["trained_tokens"] == sum(s.n_trained for s in more)
    assert p["tokens"] == sum(len(s.input_ids) for s in more) == b["tokens"]["total"] - a["tokens"]["total"]
    assert p["turns"] == b["turns"]["trained"] - a["turns"]["trained"] and 0 < p["sessions"] <= a["cut"]
    assert all(p[k] == sum(s["parts"][k] for s in parts.report["sources"]) for k in p)


def test_only_a_parts_run_reports_parts(tmp_path, files, tiny_tokenizer):
    for mode in ("cut", "drop", "middle"):
        report = build(tiny_tokenizer, files, 1000, mode).report
        assert not any("parts" in x for x in [report["total"], *report["sources"]])
    text = tmp_path / "book.txt"
    text.write_text(WORDS * 200, encoding="utf-8")
    alone, mixed = build(tiny_tokenizer, [text], 300), build(tiny_tokenizer, [text, *files], 1000)
    assert "parts" not in alone.report["total"] and "parts" not in mixed.report["sources"][0]
    assert alone.train == build(tiny_tokenizer, [text], 300, "cut").train
    assert mixed.report["sources"][1]["parts"]["samples"] and mixed.report["total"]["parts"]["samples"]


def test_a_held_out_session_has_no_later_part_in_training(tmp_path, tiny_tokenizer):
    """Also one that is held out only because a held-out session of a task has the same text."""
    twin = session(20)
    rows = [{"messages": twin, "tools": TOOLS, "meta": {"task": "a"}}, {"messages": twin, "tools": TOOLS}]
    rows += [{"messages": session(20, system=f"{SYSTEM} {i}"), "tools": TOOLS, "meta": {"task": f"b{i}"}}
             for i in range(3)]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    got = build(tiny_tokenizer, [path], 1200, every=0, ids=["a"])
    assert len(got.held_out) == 2 and got.report["held_out"]["copies_held_out"] == 1
    p = got.report["total"]["parts"]
    assert p["held_out_sessions"] == 2 and p["sessions"] == 3
    assert {s.task_id for s in got.train} == {"b0", "b1", "b2"}
    check_counts(got.report)


def test_ids_are_unique_and_follow_the_row(tmp_path, files, tiny_tokenizer):
    got = build(tiny_tokenizer, files, 1000)
    every = [s.sample_id for s in got.train + got.held_out]
    assert len(set(every)) == len(every)
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    moved = [folder / p.name for p in files]
    for a, b in zip(files, moved):
        b.write_bytes(a.read_bytes())
    again = build(tiny_tokenizer, moved, 1000)
    assert [s.sample_id for s in again.train] == [s.sample_id for s in got.train]
    assert again.fingerprint == got.fingerprint

    whole = {s.sample_id: s.task_id for s in build(tiny_tokenizer, files, 1000, every=0).train}
    rows = [json.loads(line) for line in moved[0].read_text(encoding="utf-8").splitlines()]
    rows[5]["messages"][-1]["content"] = "A999. The key is Y."
    write_jsonl(moved[0], rows)
    changed = {s.sample_id: s.task_id for s in build(tiny_tokenizer, moved, 1000, every=0).train}
    gone, new = whole.keys() - changed.keys(), changed.keys() - whole.keys()
    assert len(gone) > 1 and {whole[x] for x in gone} == {changed[x] for x in new} == {"t05"}
    assert sum(t == "t05" for t in whole.values()) == len(gone)


def test_the_id_of_a_later_part_holds_out_its_session(files, tiny_tokenizer):
    every = build(tiny_tokenizer, files, 1000, every=0)
    for task in (True, False):
        k = next(i for i, s in enumerate(every.train) if s.cut == LATER_PART and bool(s.task_id) == task)
        later, one = every.train[k], next(s for s in every.train[k::-1] if s.cut != LATER_PART)
        got = build(tiny_tokenizer, files, 1000, every=0, ids=[later.sample_id])
        assert one.sample_id in {s.sample_id for s in got.held_out}
        assert later.sample_id not in {s.sample_id for s in got.train}
        info = got.report["held_out"]
        assert info["ids"] == [one.sample_id] and info["ids_unmatched"] == [] and info["groups_held_out"] == 1
        with_cut = build(tiny_tokenizer, files, 1000, "cut", every=0, ids=[later.sample_id])
        assert with_cut.report["held_out"]["ids_unmatched"] == [later.sample_id]


def test_equal_later_parts_are_trained_once(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "chats.jsonl", growing())
    got = build(tiny_tokenizer, [path], 500, every=0)
    more = [(s.input_ids, s.labels) for s in got.train if s.cut == LATER_PART]
    assert more and len(set(more)) == len(more)
    parts = got.report["total"]["parts"]
    assert parts["repeats"] and parts["samples"] == len(more)
    check_counts(got.report)
    assert build(tiny_tokenizer, [path], 500, every=0).train == got.train
    # a file under a second name repeats every later part, but part one trains twice, as with cut
    twice = build(tiny_tokenizer, [path, write_jsonl(tmp_path / "again.jsonl", growing())], 500, every=0)
    assert twice.report["sources"][1]["parts"]["samples"] == 0
    assert twice.report["sources"][1]["parts"]["repeats"] == parts["samples"] + parts["repeats"]
    assert len(twice.train) == len(got.train) + len(first_parts(got.train))


def test_a_chat_export_adds_one_part_per_row(tmp_path, tiny_tokenizer):
    """Every reply has a row of its own, with its reasoning. So the later part of a row trains that row's reply and not
    the earlier ones, which have lost their reasoning there: no later part trains an answer without it. (A first part
    can end at such an answer, exactly as with cut.)"""
    folder = tmp_path / "export"
    folder.mkdir()
    write_jsonl(folder / "train.jsonl", exported(4, 14, tools={9}))
    write_jsonl(folder / "pairs.jsonl", [])  # (the export has one, so its rows are read as Writing rows)
    cut, parts = (build(tiny_tokenizer, [folder], 600, mode, every=5) for mode in ("cut", "parts"))
    assert {s.kind for s in parts.train} == {"writing"}
    assert first_parts(parts.train) == cut.train and held_out_key(parts.held_out) == held_out_key(cut.held_out)

    def answers(samples):
        """({answers trained with their reasoning}, {those trained without}), as (chat, reply)."""
        found = (set(), set())
        for s in samples:
            for text in decoded_spans(tiny_tokenizer, s.input_ids, s.labels):
                for k, c in re.findall(r"A(\d+)\. chat(\d+)", text):
                    found["Why" not in text].add((c, k))
        return found
    more = [s for s in parts.train if s.cut == LATER_PART]
    own, bare = answers(more)
    assert len(own) == len(more) > 20 and not bare
    assert answers(parts.train)[1] == answers(cut.train)[1]

    total, p = parts.report["total"], parts.report["total"]["parts"]
    check_counts(parts.report)
    assert p["samples"] == p["sessions"] == len(more) and p["repeats"] == 0
    calls = sum(len(re.findall(r"<tool_call>", t)) for s in more for t in decoded_spans(tiny_tokenizer, s.input_ids,
                                                                                      s.labels))
    assert calls and p["turns"] == len(more) + calls
    assert len(more) + p["held_out_sessions"] == total["cut"]  # every shortened row
    assert total["turns"]["cut_off"] == cut.report["total"]["turns"]["cut_off"] - p["turns"]


@pytest.mark.parametrize("meta, one", [({"chat": "c0"}, True), ({"chat": "c0", "task": ""}, True),
                                       ({"chat": "c0", "task": "t"}, False), ({"chat": ""}, False),
                                       ({"chat": None}, False), ({"conversation": "c0"}, False), (None, False)])
def test_the_rows_that_say_they_are_of_a_chat_export(tmp_path, tiny_tokenizer, meta, one):
    row = {"messages": exported(1, 14)[-1]["messages"], **({} if meta is None else {"meta": meta})}
    path = write_jsonl(tmp_path / "train.jsonl", [row])
    kinds = {}
    for kind in ("auto", "chat"):  # what the file is read as does not matter, only the row
        got = build_dataset({**data_config([path], 500, every=0), "sources": [{"path": str(path), "kind": kind}]},
                            tiny_tokenizer, max_tokens=500)
        kinds[kind] = [s.input_ids for s in got.train]
        assert (got.report["total"]["parts"]["samples"] == 1) == one and len(got.train) > 1
    assert kinds["auto"] == kinds["chat"]


def test_the_steps_without_the_later_parts_are_those_of_cut(files, tiny_tokenizer):
    from rulzllm import config, prepare

    cfg = {m: config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": data_config(files, 1000, m),
                                "train": {"tokens_per_step": 2500, "seed": 11}}) for m in ("cut", "parts")}
    cut, parts = (build(tiny_tokenizer, files, 1000, m) for m in ("cut", "parts"))
    shape = prepare.full_report(parts, cfg["parts"])["step_shape"]
    plain = prepare.full_report(cut, cfg["cut"])["step_shape"]
    assert set(shape) - set(plain) == {"steps_without_parts", "tokens", "tokens_without_parts"}
    assert shape["steps_without_parts"] == plain["steps"] == len(step_plan(cut.train, tokens_per_step=2500, seed=11,
                                                                           epoch=0))
    assert shape["steps"] == len(step_plan(parts.train, tokens_per_step=2500, seed=11, epoch=0)) > plain["steps"]
    assert shape["tokens"] == sum(len(s.input_ids) for s in parts.train)
    assert shape["tokens_without_parts"] == sum(len(s.input_ids) for s in cut.train)
    short = prepare.summary(parts, cfg["parts"])
    assert short["totals"]["parts"] == parts.report["total"]["parts"] and short["step_shape"] == shape
    assert "parts" not in prepare.summary(cut)["totals"]


def test_the_cache_gives_the_parts_back(tmp_path, files, tiny_tokenizer):
    from rulzllm.data import cache

    folder = tmp_path / "data_cache"
    a, b = (build(tiny_tokenizer, files, 1000, cache_dir=folder) for _ in range(2))
    assert (a.report["cache"], b.report["cache"]) == ("miss", "hit")
    assert b.train == a.train and b.held_out == a.held_out and b.fingerprint == a.fingerprint
    assert b.report["total"] == a.report["total"] and any(s.cut == LATER_PART for s in b.train)
    cut = build(tiny_tokenizer, files, 1000, "cut")
    assert cache.held_out_key(folder, a.fingerprint) == held_out_key(a.held_out) == held_out_key(cut.held_out)


@pytest.mark.parametrize("case", PINNED_PARTS)
def test_the_cutting_rule_stays_as_it_was_released(tmp_path, case):
    """Runs made with `parts` resume only while their data comes out the same. Never update these pins."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(FIXTURES / "run_0_9_6" / "model")
    chats = write_jsonl(tmp_path / "chats.jsonl", growing())
    replies = exported(5, 14, tools={8, 9})  # LLM Suite's chat export: later parts for a row's own reply
    replies[-1]["messages"] += [{"role": "user", "content": "Thanks."}]
    export = write_jsonl(tmp_path / "export.jsonl", replies)
    if case == "alternating":  # the user messages around the gap are merged
        tok.chat_template = STRICT_TEMPLATE
        replies = [r for r in replies if not any(m["role"] == "tool" for m in r["messages"])]  # (it refuses tools)
        got = build(tok, [chats, write_jsonl(export, replies)], 700)
    else:
        rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + 5 * (i % 5), filler=1 + i % 3) for i in range(12)]
        rows += [{"messages": session(24, follow={5, 6, 14}, sizes={10: 90, 18: 9}, results={3: 20}, system=system),
                  "tools": TOOLS, "meta": {"task": f"s1-asked-{i:03d}"}}
                 for i, system in enumerate((SYSTEM, SYSTEM + " " + WORDS * 9))]
        got = build(tok, [write_jsonl(tmp_path / "train.jsonl", rows), chats, export], 900)
        texts = [tok.decode(s.input_ids) for s in got.train if s.cut == LATER_PART and s.task_id == "s1-asked-000"]
        assert any("Q14? Go on." in t and "T14." not in t for t in texts)  # the question put before the window
        texts = [tok.decode(s.input_ids) for s in got.train if s.cut == LATER_PART and s.source == str(export)]
        assert any("R9." in t and "Why 9" in t for t in texts)  # a reply after a tool call of its own turn
        turns = got.report["total"]["turns"]
        assert turns["cut_off"] and turns["not_prefix_stable"]
    parts, one_each = got.report["total"]["parts"], got.report["sources"][-1]["parts"]
    assert one_each["samples"] == one_each["sessions"] > 3 and one_each["held_out_sessions"]
    assert parts["samples"] > 5 and parts["repeats"] and parts["held_out_sessions"] and got.held_out
    assert got.fingerprint == PINNED_PARTS[case]


# ------------------------------------------------------------------------------------------------ what uses the data
def test_the_inspector_lists_a_sessions_parts_together(tmp_path, files, tiny_tokenizer):
    from rulzllm import config, datainspect
    from rulzllm.webui import inspect_view

    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": data_config(files, 1000)})
    plain = build(tiny_tokenizer, files, 1000)
    index = datainspect.inspect(cfg, tiny_tokenizer, tmp_path / "out")
    assert index == datainspect.load_index(tmp_path / "out")
    assert index["fingerprint"] == plain.fingerprint and index["report"]["total"] == plain.report["total"]
    entries = index["samples"]
    assert sorted(e["id"] for e in entries) == sorted(s.sample_id for s in plain.train + plain.held_out)
    assert index["shortened"]["trained_turns"] == plain.report["total"]["turns"]["trained"]
    lines = [(e["source"], e["line"], e["part"] or 1) for e in entries]
    assert lines == sorted(lines) and all(e["part"] is None or e["cut"] == LATER_PART for e in entries)
    for a, b in zip(entries, entries[1:]):
        if b["part"]:
            assert b["part"] == (a["part"] or 1) + 1 or a["source"] == 1  # (a repeat leaves a gap in the numbers)
            assert (a["source"], a["line"], a["full_length"], a["split"]) == (b["source"], b["line"], b["full_length"],
                                                                              "train")
    k = next(i for i, e in enumerate(entries) if e["part"] == 3)
    sample = next(s for s in plain.train if s.sample_id == entries[k]["id"])
    assert "".join(t for _, t in datainspect.read_sample(tmp_path / "out", index, k)) == \
        tiny_tokenizer.decode(sample.input_ids)

    # as the page words it
    labels = inspect_view.source_labels(index)
    assert inspect_view.place(index, labels, entries[k]) == ("train.jsonl", f"{entries[k]['line']}, part 3")
    held = [e for e in entries if inspect_view.later_parts_unused(index, e)]
    assert held and all(e["split"] == "held_out" and e["cut"] == cutting.CUT_AT_TURN for e in held)
    rows = [(r["source"], r["line"]) for r in inspect_view.refused_and_cut(index)]
    assert len(rows) == len(set(rows)) == plain.report["total"]["cut"] + sum(plain.report["total"]["refused"].values())
    found = {f: inspect_view.filter_samples(entries, cut=f) for f in ("cut", "whole", "part")}
    assert sorted(i for f in found.values() for i in f) == list(range(len(entries)))
    assert [entries[i]["cut"] for i in found["part"]] == [LATER_PART] * plain.report["total"]["parts"]["samples"]
    assert {entries[i]["cut"] for i in found["whole"]} <= {None}

    # an inspection from before parts has no `part`
    old = {**index, "samples": [{x: v for x, v in e.items() if x != "part"} for e in entries]}
    assert inspect_view.place(old, labels, old["samples"][k])[1] == str(entries[k]["line"])


def test_pairs_of_turns_trained_in_a_later_part_are_not_scored(tmp_path, tiny_model_dir, tiny_tokenizer):
    from rulzllm import config, prepare
    from rulzllm.evals import preference as pref

    path = write_jsonl(tmp_path / "chats.jsonl", [{"messages": chat(16, f"chat{c}")} for c in range(8)])
    cfg = config.from_dict({"output_dir": str(tmp_path / "job"), "model": {"path": str(tiny_model_dir)},
                            "data": data_config([path], 500)})
    got = prepare.build_data(cfg, tiny_tokenizer)
    held = {c for c in range(8) if any(f"chat{c} " in tiny_tokenizer.decode(s.input_ids) for s in got.held_out)}
    assert 0 < len(held) < 8
    names_of = Counter()
    for s in got.train:
        text = "".join(decoded_spans(tiny_tokenizer, s.input_ids, s.labels))
        names_of.update((c, k, s.cut) for k, c in re.findall(r"A(\d+)\. chat(\d+)", text))
    pairs = []
    for c in range(8):
        msgs = chat(16, f"chat{c}")
        at = 2 + 2 * 12  # answer 12, far past the cut
        assert c in held or names_of[str(c), "12", LATER_PART] == 1 and not names_of[str(c), "12", "cut_at_turn"]
        pairs.append(pref.Pair(id=f"p{c}", prompt=msgs[:at], chosen=msgs[at]["content"], rejected="No.", tools=None,
                               file="pairs.jsonl"))
    kept, counts = pref.split_by_training(pairs, cfg, got)
    assert {p.id for p in kept} == {f"p{c}" for c in held}
    assert counts["trained"] == 8 - len(held) and counts["held_out"] == len(held)


def test_sessions_without_a_task_id_count_once(tmp_path, files, tiny_tokenizer):
    from rulzllm import taskstats

    found = {}
    for mode in ("cut", "parts"):
        job = tmp_path / mode
        job.mkdir()
        raw = data_config(files, 1000, mode)
        (job / "config.yaml").write_text(json.dumps({"name": mode, "data": raw}), encoding="utf-8")
        got = build(tiny_tokenizer, files, 1000, mode, cache_dir=job / "data_cache")
        (job / "status.json").write_text(json.dumps({"data": {"fingerprint": got.fingerprint}}), encoding="utf-8")
        found[mode] = taskstats.training_tasks(job)
    assert found["parts"] == found["cut"] and found["cut"].untagged and found["cut"].held_out


def test_a_parts_run_resumes_exactly_and_starts_at_the_held_out_loss_of_cut(tmp_path, tiny_model_dir, caplog):
    from rulzllm import checkpoint as ckptio
    from rulzllm import config, train
    from test_train_support import assert_same_tensors, lora_tensors, make_cfg, status, stop_at, write_cfg

    data = write_jsonl(tmp_path / "train.jsonl", [
        {"messages": session(9, system=f"{SYSTEM} {i}"), "tools": TOOLS, "meta": {"task": f"t{i}"}} for i in range(6)])

    def cfg_of(name, mode="parts"):
        return make_cfg(tmp_path / name, tiny_model_dir, data, data={"max_tokens": 700, "long_sessions": mode},
                        train={"epochs": 1, "tokens_per_step": 1500, "eval_every": 2, "save_every": 4})

    whole = train.run(cfg_of("whole"))
    total = whole["total_steps"]
    st = status(tmp_path / "whole")
    parts = st["data"]["totals"]["parts"]
    assert parts["samples"] > 4 and total > 3
    assert f"{parts['samples']} of the train samples are later parts of {parts['sessions']} long sessions" in \
        (tmp_path / "whole" / "train.log").read_text(encoding="utf-8")

    cfg = cfg_of("split")
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    with pytest.raises(train.ResumeRefused):
        train.run(cfg_of("split", "cut"), resume=True)
    second = train.run(cfg, resume=True)
    assert second["state"] == "done" and second["resumed_from"] == 2 and second["step"] == total
    assert second["losses"] == whole["losses"] and second["held_out"] == whole["held_out"]
    assert_same_tensors(*(lora_tensors(ckptio.step_dir(tmp_path / n, total)) for n in ("split", "whole")))

    cut = train.run(cfg_of("cut", "cut"))
    assert cut["held_out"][0] == whole["held_out"][0] and cut["held_out"][0][0] == 0
    a, b = status(tmp_path / "cut")["data"], st["data"]
    assert a["held_out_key"] == b["held_out_key"] and a["fingerprint"] != b["fingerprint"]
    assert config.training_hash(cfg_of("cut", "cut")) != config.training_hash(cfg)

    ans = train.check(write_cfg(tmp_path / "run.yaml", cfg_of("check")))
    assert ans["ok"] and ans["steps"] == total and ans["data"]["totals"]["parts"] == parts
