"""rulzllm.data.rows: what a data row is, wherever it stands, and the run's record of its rows (data_rows.json).

PINNED are keys in the files runs have written: later versions compare them with their own. If a change of formats.py
breaks one, raise rows.VERSION instead of updating the pin."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import APP, TOOLS, make_re_sample, write_jsonl
from rulzllm.data import formats, rows

CHAT = [{"role": "user", "content": "What is it?"}, {"role": "assistant", "content": "A key. \u00e9"}]
PINNED = {
    "chat": ("400b7a88a4432b16a4e19b93afb25239", "db5b3f9f92bf5c3692b2fbe6bd132b1d"),
    "tools": ("bf3c0fbf1f480aa41d66e83c673bf056", "0fd6dc376edd162ccecf9cb36bb36711"),
    "text": "c41a7a36ea71f1090b29675f9598e757",
}


def read(tmp_path, *lines, kind="auto"):
    return formats.read_source(write_jsonl(tmp_path / "rows.jsonl", list(lines)), kind).rows


def content(row):
    return rows.content_keys(row.messages, row.tools)


def test_the_keys_stay_as_they_were_released(tmp_path):
    chat, tools = read(tmp_path, {"messages": CHAT}, make_re_sample(turns=2))
    assert content(chat) == PINNED["chat"] and content(tools) == PINNED["tools"]
    assert rows.text_key("The river.\nThe mill.\n") == PINNED["text"]


def test_one_conversation_has_one_key_however_it_is_written(tmp_path):
    chat = [{"messages": CHAT}, {"messages": CHAT, "tools": []}, {"messages": CHAT, "tools": None, "meta": {"id": "x"}},
            {"messages": [{"content": [{"type": "text", "text": m["content"]}], "role": m["role"]} for m in CHAT]},
            {"conversations": [{"from": who, "value": m["content"]} for who, m in zip(("human", "gpt"), CHAT)]},
            {"instruction": CHAT[0]["content"], "input": "", "output": CHAT[1]["content"]}]
    assert {content(r) for r in read(tmp_path, *chat, kind="chat")} == {PINNED["chat"]}
    # a tool call's arguments as the API writes them, and as an object
    row = make_re_sample(turns=2)
    text = json.loads(json.dumps(row))
    for m in text["messages"]:
        for c in m.get("tool_calls", ()):
            c["function"]["arguments"] = json.dumps(c["function"]["arguments"])
    assert len({content(r) for r in read(tmp_path, row, text)}) == 1


def test_meta_says_nothing_and_everything_else_does(tmp_path):
    row = make_re_sample(turns=2)
    same = [row, {**row, "meta": {}}, {**row, "meta": {**row["meta"], "title": "new", "rating": "up", "outcome": "x"}}]
    other = [{**row, "tools": TOOLS[:1]}, {**row, "tools": TOOLS[::-1]}, {**row, "tools": None},
             {**row, "messages": row["messages"][:-1]},
             {**row, "messages": [*row["messages"][:-1], {**row["messages"][-1], "reasoning_content": "Hm."}]}]
    keys = [content(r)[0] for r in read(tmp_path, *same, *other)]
    assert len(set(keys[:3])) == 1 and len(set(keys)) == 1 + len(other)
    assert rows.text_key(CHAT[0]["content"]) not in keys


def test_asked_is_the_request_a_pair_is_found_by(tmp_path):
    from rulzllm.evals import preference as pref

    no = {"role": "assistant", "content": "No."}
    a, b, open_end = read(tmp_path, *({"messages": m} for m in (CHAT, [CHAT[0], no], [*CHAT, CHAT[0]])))
    assert content(a)[1] == content(b)[1] and content(a)[0] != content(b)[0]
    assert content(a)[1] == rows.key(pref._prompt_hash(CHAT[:1]), None)[:32]
    assert content(open_end)[1] is None and rows.content_keys(CHAT[:1], None)[1] is None


def test_a_surrogate_hidden_in_arguments_has_a_key():
    call = {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {"x": "\ud83d"}}}]}
    assert len(rows.content_keys([CHAT[0], call], None)[0]) == 32


@pytest.mark.parametrize("meta, want", [
    ({"conversation": "c1", "task": "t", "id": "x"}, ("c1", "c1")),
    ({"id": "c1:m2", "chat": "c1", "title": "t"}, ("c1:m2", "c1")),
    ({"chat": "c1"}, (None, "c1")),
    ({"id": "r1", "action": "continue"}, ("r1", "r1")),
    ({"id": "i1", "run": "d1", "verdict": "keep"}, ("i1", "i1")),
    ({"id": "x_0"}, (None, None)), ({"id": 7, "run": "d"}, (None, None)), ({"conversation": 3}, (None, None)),
    ({"conversation": "", "chat": ""}, (None, None)), ({}, (None, None))])
def test_only_the_ids_llm_suite_writes_count(meta, want):
    assert rows.ids_of(meta) == want


# ------------------------------------------------------------------------------------------------ the file
def a_build(fingerprint="f1", at=1):
    return SimpleNamespace(fingerprint=fingerprint, rows={
        "sources": ["a.jsonl", "docs"], "rows": [[0, at, "c" * 32, "a" * 32, "c1:m1", "c1", None, "train"],
                                                 [1, "docs/\u00e9.txt", "d" * 32, None, None, None, None, "held_out"]]})


def test_the_file_is_written_once_and_read_back(tmp_path):
    path = rows.write(tmp_path, a_build())
    assert path == tmp_path / rows.FILE and [p.name for p in tmp_path.iterdir()] == [rows.FILE]
    doc = rows.read(tmp_path)
    assert doc["fingerprint"] == "f1" and doc["columns"] == list(rows.COLUMNS) and doc["created"].endswith("+00:00")
    assert {k: doc[k] for k in ("sources", "rows")} == a_build().rows
    path.write_text(path.read_text(encoding="utf-8").replace(doc["created"], "earlier"), encoding="utf-8")
    rows.write(tmp_path, a_build())
    assert rows.read(tmp_path)["created"] == "earlier"  # it says the same: left as it is
    for other in (a_build("f2"), a_build("f2", at=2)):
        rows.write(tmp_path, other)
        assert rows.read(tmp_path)["rows"] == other.rows["rows"] and rows.read(tmp_path)["fingerprint"] == "f2"


@pytest.mark.parametrize("change", [
    lambda d: "", lambda d: "{", lambda d: "[" * 100000, lambda d: "[]", lambda d: {**d, "version": 2},
    lambda d: {**d, "format": "x"}, lambda d: {**d, "columns": d["columns"][:-1]}, lambda d: {**d, "rows": None},
    lambda d: {**d, "rows": [[1, 2]]}, lambda d: {**d, "fingerprint": None}, lambda d: {**d, "sources": 1}])
def test_a_file_that_is_not_whole_is_no_file(tmp_path, change):
    assert rows.read(tmp_path) is None
    path = rows.write(tmp_path, a_build())
    doc = change(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    assert rows.read(tmp_path) is None
    rows.write(tmp_path, a_build())
    assert rows.read(tmp_path)["rows"] == a_build().rows["rows"]


def test_the_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    from rulzllm.data import cache

    rows.write(tmp_path, a_build())
    before = (tmp_path / rows.FILE).read_bytes()

    def locked(a, b):
        raise PermissionError("in use")
    monkeypatch.setattr(cache, "_replace", locked)
    with pytest.raises(PermissionError):
        rows.write(tmp_path, a_build("f2"))
    assert [p.name for p in tmp_path.iterdir()] == [rows.FILE] and (tmp_path / rows.FILE).read_bytes() == before


def test_reading_and_writing_needs_no_torch(tmp_path):
    code = ("import sys; from types import SimpleNamespace as N; from rulzllm.data import rows; "
            "rows.write(sys.argv[1], N(fingerprint='f', rows={'sources': [], 'rows': []})); "
            "assert rows.read(sys.argv[1]); bad = {'torch', 'transformers'} & set(sys.modules); assert not bad, bad")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=APP, check=True)
