"""Regression tests of the second audit's data findings (0, 9, 10, 12-17): formats, the template rule, the held-out
split, preference pairs and the length benchmark. CPU only; the templates that end their generation prompt with a
think block (Gemma 4, Qwen3.6) are small copies of the real ones' shape."""
from __future__ import annotations

import copy
import io
import json
import sys
from types import SimpleNamespace

import pytest

from conftest import make_re_sample, write_jsonl
from rulzllm.data import build_dataset, formats
from rulzllm.data.template import render_ids
from rulzllm.evals import preference, probes

U = {"role": "user", "content": "Say hi"}

GEMMA_LIKE = r"""{%- set ns = namespace(user=-1, open=false) -%}
{%- for m in messages %}{% if m.role == 'user' %}{% set ns.user = loop.index0 %}{% endif %}{% endfor -%}
{%- for m in messages -%}
{%- if m.role == 'tool' -%}{{- '<|tool_response>' + m.content + '<tool_response|>' -}}{%- set ns.open = true -%}
{%- else -%}
{%- if not ns.open -%}{{- '<|turn>' + ('model' if m.role == 'assistant' else m.role) + '\n' -}}{%- endif -%}
{%- set ns.open = false -%}
{%- if m.reasoning_content and loop.index0 > ns.user -%}
{{- '<|channel>thought\n' + m.reasoning_content + '\n<channel|>' -}}{%- endif -%}
{{- (m.content or '') | trim -}}
{%- if m.tool_calls -%}{{- '<|tool_call>' + m.tool_calls[0].function.name -}}{%- set ns.open = true -%}
{%- else -%}{{- '<turn|>\n' -}}{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt and not ns.open -%}
{{- '<|turn>model\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\n<channel|>' -}}{%- endif -%}
{%- endif -%}"""

QWEN36_LIKE = r"""{%- set ns = namespace(user=-1) -%}
{%- for m in messages %}{% if m.role == 'user' %}{% set ns.user = loop.index0 %}{% endif %}{% endfor -%}
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' -}}
{%- if m.role == 'assistant' and loop.index0 > ns.user -%}
{{- '<think>\n' + (m.reasoning_content or '') + '\n</think>\n\n' -}}{%- endif -%}
{{- m.content + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' + ('<think>\n\n</think>\n\n' if enable_thinking is false else '<think>\n') -}}
{%- endif -%}"""


def _a(text, **kw):
    return {"role": "assistant", "content": text, **kw}


@pytest.fixture
def gemma_like(tiny_tokenizer):
    tok = copy.deepcopy(tiny_tokenizer)
    tok.add_special_tokens({"additional_special_tokens": [
        "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<|tool_response>", "<tool_response|>"]})
    tok.chat_template = GEMMA_LIKE
    return tok


@pytest.fixture
def qwen36_like(tiny_tokenizer):
    tok = copy.deepcopy(tiny_tokenizer)
    tok.add_tokens(["\n\n"])  # one token in the real tokenizer: "<think>\n" is then no prefix of "<think>\n\n"
    tok.chat_template = QWEN36_LIKE
    return tok


@pytest.fixture
def every_turn(tiny_tokenizer):
    """A template that renders a turn the same whatever follows it (as Granite 4.1's): every turn is trained."""
    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = ("{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}"
                         "{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}")
    return tok


def _build(tok, path, kind="auto", *, every=0, max_tokens=512, ids=(), **kw):
    return build_dataset({"sources": [{"path": str(path), "kind": kind}],
                          "held_out": {"every": every, "ids": list(ids)}, **kw}, tok, max_tokens=max_tokens)


def _chat(tmp_path, *convs, name="chat.jsonl"):
    return write_jsonl(tmp_path / name, [{"messages": c} for c in convs])


def _trained(tok, labels):
    return tok.decode([x for x in labels if x != -100])


def _raw(path, rows):
    """Rows as json.dumps writes them by default: a lone surrogate as an ASCII escape."""
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------ 0
def test_0_a_row_with_a_lone_surrogate_is_refused_alone(tmp_path, tiny_tokenizer):
    good = {"messages": [U, _a("Hello")]}
    path = _raw(tmp_path / "chat.jsonl", [good, {"messages": [U, _a("cut \ud83d")]}, good])
    build = _build(tiny_tokenizer, path)
    assert build.report["total"]["refused"] == {formats.REFUSE_SURROGATE: 1} and len(build.train) == 2
    # the broken row still counts as a line: the ids of the rows after it are those of their own lines
    assert [r.index for r in formats.read_source(path).rows] == [1, 3]
    whole = _raw(tmp_path / "emoji.jsonl", [{"messages": [U, _a("whole \U0001f600")]}])
    assert len(_build(tiny_tokenizer, whole).train) == 1


@pytest.mark.parametrize("meta", [None, {"id": "r1"}])
def test_0_a_pair_with_a_lone_surrogate_is_refused_alone(tmp_path, meta):
    bad = {"prompt": "hi", "chosen": "a\ud83d", "rejected": "b", **({"meta": meta} if meta else {})}
    path = _raw(tmp_path / "pairs.jsonl", [bad, {"prompt": "hi", "chosen": "a", "rejected": "b"}])
    pairs, refused = preference.read_pairs(path)
    assert len(pairs) == 1 and refused == {formats.REFUSE_SURROGATE: 1}


def test_0_a_probe_id_with_a_lone_surrogate_is_refused(tmp_path, tiny_tokenizer):
    path = _raw(tmp_path / "probes.jsonl", [{"id": "x\ud83d", "prompt": "hi"}, {"id": "ok", "prompt": "hi"}])
    plist, info = probes.load_probes(path, tiny_tokenizer, max_tokens=512, default_new=4)
    assert [p.id for p in plist] == ["ok"] and info["refused"] == {formats.REFUSE_SURROGATE: 1}
    probes.write_prompts(tmp_path / "job", plist)


# ------------------------------------------------------------------------------------------------ 9
def test_9_gemma_like_answers_are_trained_after_the_inference_prompt(tmp_path, gemma_like):
    tok = gemma_like
    convs = [[U, _a("Hi there.")], [U, _a("One."), U, _a("Two.")], [U, _a("Hi.", reasoning_content="easy")],
             [U, _a("K")]]
    build = _build(tok, _chat(tmp_path, *convs))
    assert build.report["total"]["refused"] == {} and len(build.train) == 4
    assert [_trained(tok, s.labels) for s in build.train] == [
        "Hi there.<turn|>\n", "One.<turn|>\nTwo.<turn|>\n", "easy\n<channel|>Hi.<turn|>\n", "K<turn|>\n"]
    for i in (0, 1, 3):  # the last answer follows exactly the prompt the model gets at inference
        s, prompt = build.train[i], render_ids(tok, convs[i][:-1], None, add_generation_prompt=True)
        assert list(s.input_ids[:len(prompt)]) == prompt and s.labels[len(prompt) - 1] == -100
        assert s.labels[len(prompt):] == s.input_ids[len(prompt):] and s.labels[len(prompt)] != -100
    for s in build.train:
        assert len(s.labels) == len(s.input_ids) and all(y in (-100, x) for x, y in zip(s.input_ids, s.labels))
        assert s.n_trained == sum(y != -100 for y in s.labels[1:])


def test_9_the_empty_thought_block_never_passes_the_limit(tmp_path, gemma_like):
    conv = [U, _a("Hi there.")]
    n = len(render_ids(gemma_like, conv, None))
    s, = _build(gemma_like, _chat(tmp_path, conv), max_tokens=n, text_window=2, text_overlap=0).train
    assert len(s.input_ids) == n and _trained(gemma_like, s.labels) == "Hi there.<turn|>\n"


def test_9_every_turn_of_a_tool_session_is_trained(tmp_path, gemma_like):
    """The turn after the tool result fits the plain prompt; the tool call right after the user message does not."""
    msgs = [U, _a("", tool_calls=[{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]),
            {"role": "tool", "tool_call_id": "1", "content": "ok"}, _a("Done.")]
    build = _build(gemma_like, _chat(tmp_path, msgs))
    s, = build.train
    assert list(s.input_ids) == render_ids(gemma_like, formats.fix_tool_calls(msgs), None)
    got = _trained(gemma_like, s.labels)
    assert got.endswith("Done.<turn|>\n") and got != "Done.<turn|>\n"
    assert build.report["total"]["turns"]["not_prefix_stable"] == 0


def test_9_qwen36_like_rows_without_reasoning_are_trained(tmp_path, qwen36_like):
    tok = qwen36_like
    convs = [[U, _a("Hi there.")], [U, _a("One."), U, _a("Two.")], [U, _a("Hi.", reasoning_content="easy")]]
    build = _build(tok, _chat(tmp_path, *convs))
    assert build.report["total"]["refused"] == {}
    # the empty think block is the prompt's (thinking off), so it is not trained; reasoning is
    assert [_trained(tok, s.labels) for s in build.train] == [
        "Hi there.<|im_end|>\n", "Two.<|im_end|>\n", "easy\n</think>\n\nHi.<|im_end|>\n"]
    for conv, s in zip(convs, build.train):
        assert list(s.input_ids) == render_ids(tok, conv, None)


def test_9_pairs_are_encoded_after_the_inference_prompt(gemma_like, qwen36_like):
    pair = preference.Pair("p", [U], "Hi there.", "No.", None, "x")
    for tok, end, kw in ((gemma_like, "<turn|>\n", {}), (qwen36_like, "<|im_end|>\n", {"enable_thinking": False})):
        (e,), refused = preference.encode_pairs(tok, [pair], max_tokens=512)
        prompt = render_ids(tok, [U], None, add_generation_prompt=True, **kw)
        assert not refused
        for ids, labels, text in ((e.chosen_ids, e.chosen_labels, "Hi there."),
                                  (e.rejected_ids, e.rejected_labels, "No.")):
            assert ids[:len(prompt)] == prompt and labels == [-100] * len(prompt) + ids[len(prompt):]
            assert tok.decode(ids[len(prompt):]) == text + end


# ------------------------------------------------------------------------------------------------ 10
def _parts(*texts):
    return [{"type": "text", "text": t} for t in texts]


def test_10_text_parts_train_as_the_same_text(tmp_path, tiny_tokenizer):
    parts = [{"role": "system", "content": _parts("Be brief.")}, {"role": "user", "content": _parts("Say ", "hi")},
             _a(_parts("Hi there."))]
    plain = [{"role": "system", "content": "Be brief."}, U, _a("Hi there.")]
    image = [{"role": "user", "content": [*_parts("Look"), {"type": "image_url", "image_url": {"url": "x"}}]}, _a("A")]
    build = _build(tiny_tokenizer, _chat(tmp_path, parts, plain, image))
    one, two = build.train
    assert one.input_ids == two.input_ids and one.labels == two.labels
    assert "Hi there." in _trained(tiny_tokenizer, one.labels)
    assert build.report["total"]["refused"] == {formats.REFUSE_PARTS: 1}
    # the sample id stays the hash of the row as written
    row = formats.read_source(tmp_path / "chat.jsonl").rows[0]
    assert row.content_hash == formats.content_hash({"messages": parts})


def test_10_a_leading_developer_message_is_the_system_message(tmp_path, tiny_tokenizer):
    dev = {"role": "developer", "content": "Be a pirate."}
    system = {**dev, "role": "system"}
    one, two = _build(tiny_tokenizer, _chat(tmp_path, [dev, U, _a("Arr.")], [system, U, _a("Arr.")])).train
    assert one.input_ids == two.input_ids and "Be a pirate." in tiny_tokenizer.decode(one.input_ids)
    assert formats.plain_messages([system, dev, U]) == [system, dev, U]  # two system messages would be refused
    assert formats.plain_messages([U, dev]) == [U, dev]


def test_10_probes_and_pairs_take_the_same_forms(tmp_path, tiny_tokenizer):
    asked = [{"role": "developer", "content": _parts("Be a pirate.")}, {"role": "user", "content": _parts("Say hi")}]
    want = [{"role": "system", "content": "Be a pirate."}, U]
    path = write_jsonl(tmp_path / "probes.jsonl", [{"id": "a", "messages": asked}])
    (p,), _ = probes.load_probes(path, tiny_tokenizer, max_tokens=512, default_new=4)
    assert p.messages == want and p.ids == render_ids(tiny_tokenizer, want, None, add_generation_prompt=True)
    # a pair in one form is matched with the training row in the other
    data = _chat(tmp_path, [*want, _a("Arr.")])
    (pair,), _ = preference.read_pairs(write_jsonl(tmp_path / "pairs.jsonl", [
        {"prompt": asked, "chosen": "Arr.", "rejected": "No."}]))
    assert pair.prompt == want
    assert _split([pair], data, tiny_tokenizer)["trained"] == 1


# ------------------------------------------------------------------------------------------------ 12
def test_12_kind_chat_takes_sharegpt_and_alpaca_rows(tmp_path, tiny_tokenizer):
    rows = [{"conversations": [{"from": "human", "value": "Say hi"}, {"from": "gpt", "value": "Hi there."}]},
            {"instruction": "Say hi", "input": "", "output": "Hi there."}, {"messages": [U, _a("Hi there.")]},
            {"text": "x"}]
    build = _build(tiny_tokenizer, write_jsonl(tmp_path / "mixed.jsonl", rows), "chat")
    assert len(build.train) == 3 and len({s.input_ids for s in build.train}) == 1
    assert {s.kind for s in build.train} == {"chat"}
    assert build.report["total"]["refused"] == {formats.REFUSE_NO_MESSAGES: 1}
    # the other kinds stay strict
    assert _build_refusals(tmp_path / "mixed.jsonl", "writing") == 3


def _build_refusals(path, kind):
    return formats.read_source(path, kind).refused[formats.REFUSE_NO_MESSAGES]


# ------------------------------------------------------------------------------------------------ 13
def test_13_copies_of_a_held_out_row_are_held_out_too(tmp_path, tiny_tokenizer):
    convs = [[{"role": "user", "content": f"q{i % 20}"}, _a(f"a{i % 20}")] for i in range(60)]
    build = _build(tiny_tokenizer, _chat(tmp_path, *convs), every=8)
    train, held = ({s.input_ids for s in x} for x in (build.train, build.held_out))
    assert train and held and not train & held
    t, info = build.report["total"], build.report["held_out"]
    assert (t["train"], t["held_out"]) == (len(build.train), len(build.held_out))
    assert len(build.train) + len(build.held_out) == 60
    assert info["groups"] == 20 and info["groups_held_out"] == len(held)
    assert len(train) > 12  # about 1 in 8 of the 20 texts is held out, not every text one of whose copies is picked
    # one held out by id takes its copies along
    first = _build(tiny_tokenizer, tmp_path / "chat.jsonl").train[0]
    byid = _build(tiny_tokenizer, tmp_path / "chat.jsonl", ids=[first.sample_id])
    assert len(byid.held_out) == 3 and {s.input_ids for s in byid.held_out} == {first.input_ids}


def test_13_tasks_stay_whole_and_the_training_set_is_never_emptied(tmp_path, tiny_tokenizer):
    same = _build(tiny_tokenizer, _chat(tmp_path, *[[U, _a("Hi")]] * 6), every=8)
    assert len(same.train) == 6 and not same.held_out  # one text cannot be split
    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=1) for i in range(6)]
    for r in rows:
        r["messages"][1]["content"] = "Find the key."  # the same session under six tasks
    held = _build(tiny_tokenizer, write_jsonl(tmp_path / "re.jsonl", rows), every=0, ids=["s1-keygen-001"],
                  max_tokens=2048)
    assert [s.task_id for s in held.held_out] == ["s1-keygen-001"] and len(held.train) == 5


# ------------------------------------------------------------------------------------------------ 14
def _split(pairs, data, tok):
    build = _build(tok, data)
    cfg = SimpleNamespace(data=SimpleNamespace(sources=[SimpleNamespace(path=str(data), kind="auto")]))
    return preference.split_by_training(pairs, cfg, build)[1]


def test_14_a_pair_about_an_earlier_trained_answer_is_left_out(tmp_path, every_turn, tiny_tokenizer):
    more = {"role": "user", "content": "more"}
    data = _chat(tmp_path, [U, _a("Ahoy"), more, _a("Aye")])
    pairs = [preference.Pair("a", [U], "Ahoy", "No", None, "p"),
             preference.Pair("b", [U, _a("Ahoy"), more], "Aye", "No", None, "p"),
             preference.Pair("c", [more], "Aye", "No", None, "p")]
    assert _split(pairs, data, every_turn) == {"trained": 2, "held_out": 0, "unmatched": 1}
    # Qwen3 trains only the last answer of a plain chat: the first pair's answer was never trained, so it is scored
    assert _split(pairs, data, tiny_tokenizer) == {"trained": 1, "held_out": 0, "unmatched": 2}


# ------------------------------------------------------------------------------------------------ 15, 16
def test_15_bench_checks_the_data_before_it_measures(tmp_path, tiny_model_dir, monkeypatch, capsys):
    from rulzllm import bench_lengths as B
    from rulzllm import train as T
    from test_train_support import make_cfg, write_cfg

    bad = write_jsonl(tmp_path / "bad.jsonl", [{"messages": []}])
    path = write_cfg(tmp_path / "run.yaml", make_cfg(tmp_path / "job", tiny_model_dir, bad))
    loaded = []
    monkeypatch.setattr(T.Trainer, "load_model", lambda self: loaded.append(1) or pytest.fail("the model was loaded"))
    assert B.main([str(path), "--lengths", "16,32", "--steps", "1", "--data"]) == 1
    assert not loaded and "no training samples" in capsys.readouterr().err


def test_16_bench_prints_a_path_the_code_page_cannot_hold(tmp_path, monkeypatch):
    from rulzllm import bench_lengths as B

    res = {"name": "run", "model": "D:/\u043c\u043e\u0434\u0435\u043b\u0438/x", "card": None, "device": "cpu",
           "base_format": "bf16", "steps": 1, "warmup": 1, "points": [], "fit": None, "data": None,
           "recommendation": "none", "warnings": []}
    monkeypatch.setattr(B.rcfg, "load", lambda p: None)
    monkeypatch.setattr(B, "bench", lambda *a, **k: res)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))  # redirected, Western Windows
    assert B.main([str(tmp_path / "run.yaml")]) == 0
    sys.stdout.flush()
    text = raw.getvalue().decode("cp1252")
    assert json.loads(text.splitlines()[0]) == res and "run: D:/\\u043c" in text


# ------------------------------------------------------------------------------------------------ 17
def test_17_a_longer_version_of_a_same_named_file_keeps_its_new_text(tmp_path, tiny_tokenizer):
    old = "The river ran past the mill. " * 60
    for v, text in (("v1", old), ("v2", old + "NEW CHAPTER. " * 60), ("v3", old)):
        (tmp_path / v).mkdir()
        (tmp_path / v / "novel.txt").write_text(text, encoding="utf-8")
    build = build_dataset({"sources": [{"path": str(tmp_path / v / "novel.txt")} for v in ("v1", "v2", "v3")],
                           "text_window": 128, "text_overlap": 8, "held_out": {"every": 0}}, tiny_tokenizer,
                          max_tokens=512)
    assert any("NEW CHAPTER." in tiny_tokenizer.decode(s.input_ids) for s in build.train)
    assert len({s.sample_id for s in build.train}) == len(build.train)
    one, two, three = build.report["sources"]
    assert one["kept"] == two["kept"] == 1 and two["refused"] == {}
    assert three["kept"] == 0 and sum(three["refused"].values()) == 1  # nothing new in it: a duplicate as before
    t = build.report["total"]
    assert t["samples"] == t["train"] + t["held_out"] == len(build.train)
