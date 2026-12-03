"""rulzllm.data.formats: detecting and reading every source kind, refusing bad rows."""
import json

import pytest

from conftest import make_re_sample, write_jsonl


def _chat_row(i=0):
    return {"messages": [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"Answer {i}."}]}


def test_detect_each_kind(tmp_path):
    from rulzllm.data import formats

    re_file = write_jsonl(tmp_path / "re.jsonl", [make_re_sample("s1-keygen-000")])
    chat = write_jsonl(tmp_path / "chat.jsonl", [_chat_row(0), _chat_row(1)])
    share = write_jsonl(tmp_path / "share.jsonl", [{"conversations": [{"from": "human", "value": "hi"},
                                                                       {"from": "gpt", "value": "hello"}]}])
    alpaca = write_jsonl(tmp_path / "alpaca.jsonl", [{"instruction": "Add.", "input": "1 2", "output": "3"}])
    alpaca_json = tmp_path / "alpaca.json"
    alpaca_json.write_text(json.dumps([{"instruction": "Add.", "input": "", "output": "3"}]), encoding="utf-8")
    txt = tmp_path / "doc.txt"
    txt.write_text("Some prose.", encoding="utf-8")

    assert formats.resolve(re_file) == ("re", re_file)
    assert formats.resolve(chat) == ("chat", chat)
    assert formats.resolve(share) == ("sharegpt", share)
    assert formats.resolve(alpaca) == ("alpaca", alpaca)
    assert formats.resolve(alpaca_json) == ("alpaca", alpaca_json)
    assert formats.resolve(txt) == ("text", txt)
    # an explicit kind is taken as given
    assert formats.resolve(re_file, "chat") == ("chat", re_file)


def test_detect_folders(tmp_path):
    """A Writing export folder (pairs.jsonl / manifest listing it) is `writing`; the RE export folder has a manifest
    of its own and stays `re`; a folder of text files is `text`."""
    from rulzllm.data import formats

    writing = tmp_path / "novel-export"
    writing.mkdir()
    write_jsonl(writing / "train.jsonl", [{**_chat_row(), "meta": {"id": "r1", "action": "continue"}}])
    (writing / "manifest.json").write_text(json.dumps({"format": 1, "files": {"train.jsonl": 1, "pairs.jsonl": 0}}),
                                           encoding="utf-8")
    assert formats.resolve(writing) == ("writing", writing / "train.jsonl")
    assert formats.resolve(writing / "train.jsonl")[0] == "writing"

    re_dir = tmp_path / "llm-rea-training"
    re_dir.mkdir()
    write_jsonl(re_dir / "train.jsonl", [make_re_sample()])
    (re_dir / "manifest.json").write_text(json.dumps({"format": "OpenAI chat", "samples": 1}), encoding="utf-8")
    assert formats.resolve(re_dir) == ("re", re_dir / "train.jsonl")

    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "b.md").write_text("B", encoding="utf-8")
    (docs / "sub" / "a.txt").write_text("A", encoding="utf-8")
    (docs / ".hidden.txt").write_text("H", encoding="utf-8")
    (docs / "notes.json").write_text("{}", encoding="utf-8")
    assert formats.resolve(docs) == ("text", docs)
    src = formats.read_source(docs)
    assert [d.name for d in src.docs] == ["docs/b.md", "docs/sub/a.txt"]


def test_detect_errors(tmp_path):
    from rulzllm.data import formats

    with pytest.raises(formats.DataError, match="not found"):
        formats.resolve(tmp_path / "missing.jsonl")
    odd = write_jsonl(tmp_path / "odd.jsonl", [{"foo": 1}])
    with pytest.raises(formats.DataError, match="unknown row format"):
        formats.resolve(odd)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(formats.DataError, match="no train.jsonl"):
        formats.resolve(empty)


def test_read_re_rows_and_refusals(tmp_path):
    from rulzllm.data import formats

    good = make_re_sample("s1-keygen-001")
    good["messages"][2]["tool_calls"][0]["function"]["arguments"] = '{"address": "0x400000"}'  # API string form
    bad = make_re_sample("s1-keygen-002", bad_args=True)
    listy = make_re_sample("s1-keygen-003")
    listy["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
    missing = make_re_sample("s1-keygen-004")
    del missing["messages"][2]["tool_calls"][0]["function"]["arguments"]
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join([json.dumps(good), "{not json", "", json.dumps([1]), json.dumps({"messages": []}),
                               json.dumps(bad), json.dumps(listy), json.dumps(missing)]) + "\n", encoding="utf-8")
    src = formats.read_source(path)
    assert src.kind == "re" and src.detected
    assert src.read == 7  # the blank line is not a row
    assert [r.index for r in src.rows] == [1]
    row = src.rows[0]
    assert row.task_id == "s1-keygen-001"
    assert row.messages[2]["tool_calls"][0]["function"]["arguments"] == {"address": "0x400000"}
    assert good["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"address": "0x400000"}'  # not mutated
    assert src.refused == {formats.REFUSE_JSON: 1, formats.REFUSE_NOT_OBJECT: 1, formats.REFUSE_NO_MESSAGES: 1,
                           formats.REFUSE_BAD_ARGS: 3}


def test_rows_with_unicode_line_separators_stay_whole(tmp_path):
    """U+2028, U+2029 and U+0085 inside a JSON string are written raw by json.dumps(ensure_ascii=False) and
    JSON.stringify; they must not split the row."""
    from rulzllm.data import formats

    odd = {"messages": [{"role": "user", "content": "a\u2028b\u2029c\x85d"}, {"role": "assistant", "content": "ok"}]}
    path = write_jsonl(tmp_path / "chat.jsonl", [_chat_row(0), odd, _chat_row(2)])
    assert "\u2028" in path.read_text(encoding="utf-8")
    src = formats.read_source(path)
    assert src.read == 3 and not src.refused
    assert [r.index for r in src.rows] == [1, 2, 3]
    assert src.rows[1].messages[0]["content"] == "a\u2028b\u2029c\x85d"


def test_sharegpt_and_alpaca_rows():
    from rulzllm.data import formats

    msgs, tools, _ = formats.sharegpt_row({"system": "Be brief.", "conversations": [
        {"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]})
    assert msgs == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"}] and tools is None
    assert formats.sharegpt_row({"conversations": [{"from": "robot", "value": "x"}]}) == formats.REFUSE_SHAREGPT_ROLE
    msgs, _, _ = formats.alpaca_row({"instruction": "Add.", "input": "1 2", "output": "3"})
    assert msgs == [{"role": "user", "content": "Add.\n\n1 2"}, {"role": "assistant", "content": "3"}]
    msgs, _, _ = formats.alpaca_row({"instruction": "Say hi.", "output": "hi"})
    assert msgs[0] == {"role": "user", "content": "Say hi."}
    assert formats.alpaca_row({"instruction": "x"}) == formats.REFUSE_ALPACA


def test_writing_extras(tmp_path):
    from rulzllm.data import formats

    folder = tmp_path / "export"
    folder.mkdir()
    write_jsonl(folder / "train.jsonl", [{**_chat_row(), "meta": {"id": "r1", "action": "continue"}}])
    write_jsonl(folder / "pairs.jsonl", [{"prompt": [{"role": "user", "content": "x"}], "chosen": "a", "rejected": "b",
                                          "meta": {"id": "r1", "source": "alts"}}, {"prompt": []}])
    (folder / "manifest.json").write_text(json.dumps({"format": 1, "project": "Novel", "files": {"pairs.jsonl": 2}}),
                                          encoding="utf-8")
    src = formats.read_source(folder)
    assert src.kind == "writing" and len(src.rows) == 1 and src.rows[0].task_id is None
    assert src.extra["pairs"] == 1 and src.extra["pairs_invalid"] == 1
    assert src.extra["manifest"]["project"] == "Novel"


def test_text_documents(tmp_path):
    from rulzllm.data import formats

    (tmp_path / "a.txt").write_bytes(b"line one\r\nline two\r\n")
    (tmp_path / "b.txt").write_bytes(b"   \n")
    (tmp_path / "c.md").write_bytes(b"\xff\xfe bad")
    src = formats.read_source(tmp_path, "text")
    assert [d.name for d in src.docs] == [f"{tmp_path.name}/a.txt"]
    assert src.docs[0].text == "line one\nline two\n"
    assert src.read == 3 and src.refused == {formats.REFUSE_EMPTY: 1, formats.REFUSE_NOT_UTF8: 1}
