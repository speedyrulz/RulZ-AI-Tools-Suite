"""rulzllm.datainspect: what the Data page shows is what training gets. Every figure and text is compared with the build
itself; the files are replaced whole and read back without torch. CPU, the tiny tokenizer (Qwen3's template)."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from conftest import APP, make_re_sample, write_jsonl

MARK = "[… {} characters of this older tool result omitted to save context; call the tool again if you need them …]"
IGNORE = -100


def chat(i=0, answer="Answer {} \U0001f600 é."):
    return {"messages": [{"role": "user", "content": f"Question {i}?"},
                         {"role": "assistant", "content": answer.format(i)}]}


def config_of(sources, max_tokens=900, **data):
    from rulzllm import config

    return config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {
        "sources": sources, "max_tokens": max_tokens, "held_out": {"every": 3}, "text_window": 60, "text_overlap": 8,
        **data}})


@pytest.fixture
def sources(tmp_path):
    """One source of each kind, with refused rows at known places."""
    re_rows = [json.dumps(make_re_sample(f"s1-keygen-{i:03d}", turns=1 + i % 6, filler=1 + i % 4)) for i in range(12)]
    re_rows[4:4] = ["", "{not json", json.dumps({"messages": []})]  # lines 5 (blank), 6 and 7
    re_rows.append(json.dumps(make_re_sample("s1-bad", bad_args=True)))  # line 16
    re_file = tmp_path / "train.jsonl"
    re_file.write_text("\n".join(re_rows) + "\n", encoding="utf-8")
    long = {"messages": [{"role": "user", "content": "word " * 1800}, {"role": "assistant", "content": "ok"}]}
    chat_file = tmp_path / "chat.json"
    chat_file.write_text(json.dumps([chat(0), 5, chat(1), long, chat(2)]), encoding="utf-8")
    writing = tmp_path / "novel"
    writing.mkdir()
    write_jsonl(writing / "train.jsonl", [{**chat(10 + i), "meta": {"id": f"r{i}", "action": "continue"}}
                                          for i in range(4)])
    (writing / "pairs.jsonl").write_text("", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(3):
        (docs / f"doc{i}.txt").write_bytes((f"Document {i}: the river \U0001f600 ran past the mill. " * 12).encode())
    (docs / "empty.md").write_text("  \n", encoding="utf-8")
    (docs / "latin.txt").write_bytes(b"caf\xe9")
    return [{"path": str(p)} for p in (re_file, chat_file, writing, docs)]


def check_agrees(index, out, build, tokenizer):
    """Every sample of the build is in the index with its own figures and text."""
    from rulzllm import datainspect

    built = {s.sample_id: (split, s) for split, part in (("train", build.train), ("held_out", build.held_out))
             for s in part}
    assert [e["id"] for e in index["samples"]] and {e["id"] for e in index["samples"]} == set(built)
    assert len(index["samples"]) == len(built)
    for i, e in enumerate(index["samples"]):
        split, s = built[e["id"]]
        assert (e["split"], e["kind"], e["task"], e["cut"]) == (split, s.kind, s.task_id, s.cut)
        assert index["sources"][e["source"]]["file"] == s.source or s.source.startswith(
            index["sources"][e["source"]]["file"])
        assert e["tokens"] == len(s.input_ids) and e["trained"] == s.n_trained == sum(x != IGNORE for x in s.labels)
        found = datainspect.read_sample(out, index, i)
        assert all(a[0] != b[0] for a, b in zip(found, found[1:])) and {t for t, _ in found} <= {0, 1}
        runs, at = [], 0
        for k in range(1, len(s.labels) + 1):
            if k == len(s.labels) or (s.labels[k] == IGNORE) != (s.labels[at] == IGNORE):
                runs.append([int(s.labels[at] != IGNORE), tokenizer.decode(list(s.input_ids[at:k]))])
                at = k
        assert [t for t, _ in found] == [t for t, _ in runs]
        if s.kind != "text":  # (a text window may start inside a character)
            assert found == runs and "".join(t for _, t in found) == tokenizer.decode(list(s.input_ids))


@pytest.mark.parametrize("long_sessions", ["cut", "middle", "drop"])
def test_it_agrees_with_the_build(tmp_path, tiny_tokenizer, sources, long_sessions):
    from rulzllm import datainspect
    from rulzllm.data import build_dataset

    cfg = config_of(sources, long_sessions=long_sessions)
    build = build_dataset(cfg.data, tiny_tokenizer, max_tokens=900)
    out = tmp_path / "out"
    returned = datainspect.inspect(cfg, tiny_tokenizer, out)
    index = datainspect.load_index(out)
    assert index == json.loads(json.dumps(returned)) and index["fingerprint"] == build.fingerprint
    assert {**index["report"], "step_shape": None, "fingerprint": None} == \
        {**json.loads(json.dumps(build.report)), "step_shape": None, "fingerprint": None}
    check_agrees(index, out, build, tiny_tokenizer)
    assert [s["kind"] for s in index["sources"]] == ["re", "chat", "writing", "text"]
    assert [s["unit"] for s in index["sources"]] == ["line", "row", "line", "document"]
    cuts = [e for e in index["samples"] if e["cut"]]
    assert bool(cuts) == (long_sessions != "drop") and all(e["full_length"] > 900 >= e["tokens"] for e in cuts)
    assert any("\U0001f600" in t for i, e in enumerate(index["samples"]) if e["kind"] == "chat"
               for trained, t in datainspect.read_sample(out, index, i) if trained)
    # each source's rows are all there, once: kept ones with their line, refused ones with line and reason
    for n, rep in enumerate(build.report["sources"]):
        refused = [r for r in index["refused"] if r["source"] == n]
        counts = {}
        for r in refused:
            counts[r["reason"]] = counts.get(r["reason"], 0) + 1
        assert counts == rep["refused"]
        assert len([e for e in index["samples"] if e["source"] == n]) == rep["samples"]


def test_refused_rows_name_their_line(tmp_path, tiny_tokenizer, sources):
    from rulzllm import datainspect
    from rulzllm.data import cutting, formats

    index = datainspect.inspect(config_of(sources), tiny_tokenizer, tmp_path / "out")
    rows = [(r["source"], r["line"], r["document"], r["reason"], r["length"] is not None) for r in index["refused"]]
    assert rows[:5] == [(0, 6, None, formats.REFUSE_JSON, False), (0, 7, None, formats.REFUSE_NO_MESSAGES, False),
                        (0, 16, None, formats.REFUSE_BAD_ARGS, False), (1, 2, None, formats.REFUSE_NOT_OBJECT, False),
                        (1, 4, None, cutting.REFUSE_LONG_FIRST_TURN, True)]
    assert sorted(rows[5:]) == [(3, None, "docs/empty.md", formats.REFUSE_EMPTY, False),
                                (3, None, "docs/latin.txt", formats.REFUSE_NOT_UTF8, False)]
    lines = [(e["line"], e["task"]) for e in index["samples"] if e["source"] == 0]
    assert lines == [(i + 1 if i < 4 else i + 4, f"s1-keygen-{i:03d}") for i in range(12)]
    windows = [(e["document"], e["window"], e["line"]) for e in index["samples"] if e["document"] == "docs/doc1.txt"]
    assert windows == [("docs/doc1.txt", w, None) for w in range(1, len(windows) + 1)] and len(windows) > 2


def test_a_repeated_row_is_refused_at_its_own_line(tmp_path, tiny_tokenizer):
    from rulzllm import datainspect
    from rulzllm.data import REFUSE_DUPLICATE

    (tmp_path / "b").mkdir()
    a = write_jsonl(tmp_path / "a.jsonl", [chat(i) for i in range(3)])
    b = write_jsonl(tmp_path / "b" / "a.jsonl", [chat(7), chat(1), chat(8)])
    index = datainspect.inspect(config_of([{"path": str(a)}, {"path": str(b)}]), tiny_tokenizer, tmp_path / "out")
    assert [(r["source"], r["line"], r["reason"]) for r in index["refused"]] == [(1, 2, REFUSE_DUPLICATE)]
    assert [(e["source"], e["line"]) for e in index["samples"]] == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 3)]


def test_a_space_the_decoder_drops_is_kept():
    """Llama-style decoders strip the space a text begins with; a run must not lose it."""
    from rulzllm.datainspect import segments

    class Tok:
        def decode(self, ids, **kw):
            return "".join({1: "Hi", 2: " there", 3: " you"}[i] for i in ids).removeprefix(" ")

    assert segments(Tok(), (1, 2, 3), (IGNORE, 2, 3)) == [[0, "Hi"], [1, " there you"]]
    assert segments(Tok(), (2, 3, 1), (IGNORE, IGNORE, 1)) == [[0, "there you"], [1, "Hi"]]


# ------------------------------------------------------------------------------------------------ shortened results
def session(*items):
    """A conversation from ("u" | "a" | "t", text): an assistant message before a tool message calls the tool."""
    msgs = []
    for k, (role, text) in enumerate(items):
        if role == "a" and k + 1 < len(items) and items[k + 1][0] == "t":
            call = {"name": "calc__calc", "arguments": {"expr": str(k)}}
            msgs.append({"role": "assistant", "content": text, "reasoning_content": f"Step {k}.",
                         "tool_calls": [{"id": f"c{k}", "type": "function", "function": call}]})
        else:
            msgs.append({"role": {"u": "user", "a": "assistant", "t": "tool"}[role], "content": text})
            if role == "a":
                msgs[-1]["reasoning_content"] = f"Think {k}."
    return {"messages": msgs, "meta": {"task": "t"}}


SHORT = "first line\n" + MARK.format("1,234") + "\nlast line"
CASES = {
    "counted": ([("u", "go"), ("a", ""), ("t", SHORT), ("a", "done")], 1, 2),
    "each_turn": ([("u", "go"), ("a", ""), ("t", SHORT), ("a", ""), ("t", SHORT), ("a", "done")], 2, 3),
    "one_of_two_results": ([("u", "go"), ("a", ""), ("t", SHORT), ("t", "full"), ("a", "done")], 1, 2),
    "a_later_turn_is_not": ([("u", "go"), ("a", ""), ("t", SHORT), ("a", ""), ("t", "full"), ("a", "done")], 1, 3),
    "a_users_words": ([("u", SHORT), ("a", ""), ("t", "full"), ("a", "done")], 0, 2),
    "a_user_after_the_result": ([("u", "go"), ("a", ""), ("t", "full"), ("u", SHORT), ("a", "done")], 0, 1),
    "its_own_words": ([("u", "go"), ("a", ""), ("t", "full"), ("a", SHORT)], 0, 2),
    "inside_a_line": ([("u", "go"), ("a", ""), ("t", "see " + MARK.format("9") + " here"), ("a", "done")], 0, 2),
    # Qwen3 renders the turns before the last user message without their reasoning: they are not trained
    "an_untrained_turn": ([("u", "go"), ("a", ""), ("t", SHORT), ("a", "done"), ("u", "more"), ("a", "yes")], 0, 1),
}


@pytest.mark.parametrize("case", CASES)
def test_answers_to_shortened_results(tmp_path, tiny_tokenizer, case):
    from rulzllm import datainspect

    items, marked, turns = CASES[case]
    path = write_jsonl(tmp_path / "train.jsonl", [session(*items), session(("u", "x"), ("a", "y"))])
    index = datainspect.inspect(config_of([{"path": str(path)}], held_out={"every": 0}), tiny_tokenizer, tmp_path / "o")
    s = index["shortened"]
    assert s["turns"] == marked == index["samples"][0]["shortened"] and index["samples"][1]["shortened"] == 0
    assert s["trained_turns"] == turns + 1 == index["report"]["total"]["turns"]["trained"]
    assert s["trained_tokens"] == index["report"]["total"]["tokens"]["trained"]
    assert (s["tokens"] > 0) == (marked > 0) and s["share"] == s["tokens"] / s["trained_tokens"]
    if case == "counted":  # exactly the last turn's tokens
        texts = datainspect.read_sample(tmp_path / "o", index, 0)
        assert texts[-1][0] == 1 and texts[-1][1].endswith("done<|im_end|>\n")
        assert s["tokens"] == len(tiny_tokenizer(texts[-1][1], add_special_tokens=False)["input_ids"])


def test_a_turn_the_cut_removed_is_not_counted(tmp_path, tiny_tokenizer):
    from rulzllm import datainspect

    row = session(("u", "go"), ("a", ""), ("t", SHORT), ("a", ""), ("t", "word " * 400), ("a", ""), ("t", SHORT),
                  ("a", "done"))
    path = write_jsonl(tmp_path / "train.jsonl", [row, session(("u", "x"), ("a", "y"))])
    cfg = {"sources": [{"path": str(path)}], "held_out": {"every": 0}}
    whole = datainspect.inspect(config_of(max_tokens=2000, **cfg), tiny_tokenizer, tmp_path / "a")
    cut = datainspect.inspect(config_of(max_tokens=400, **cfg), tiny_tokenizer, tmp_path / "b")
    middle = datainspect.inspect(config_of(max_tokens=400, long_sessions="middle", **cfg), tiny_tokenizer,
                                 tmp_path / "c")
    assert [x["samples"][0]["cut"] for x in (whole, cut, middle)] == [None, "cut_at_turn", "middle_dropped"]
    assert [x["shortened"]["turns"] for x in (whole, cut, middle)] == [2, 1, 1]
    # in `middle` it is the last answer that is left, and its tokens are found where they moved to
    text = datainspect.read_sample(tmp_path / "c", middle, 0)[-1][1]
    assert text.endswith("done<|im_end|>\n")
    assert middle["shortened"]["tokens"] == len(tiny_tokenizer(text, add_special_tokens=False)["input_ids"])


def test_the_marker_is_the_one_llm_suite_writes():
    from rulzllm.datainspect import SHORTENED

    source = APP.parent / "rulz-llm-suite" / "src" / "shared" / "tools.ts"
    if not source.is_file():
        pytest.skip("LLM Suite's source is not beside this app")
    line = next(x for x in source.read_text(encoding="utf-8").splitlines() if "of this older tool result omitted" in x)
    text = line.split("`")[1].replace("${omitted.toLocaleString('en-US')}", "12,345").replace("\\n", "\n")
    assert "${head}" in text and SHORTENED.search(text)


# ------------------------------------------------------------------------------------------------ files
def test_a_new_inspection_replaces_the_old_one_when_it_is_complete(tmp_path, tiny_tokenizer, sources, monkeypatch):
    from rulzllm import datainspect

    out = tmp_path / "out"
    out.mkdir()
    keep = {"notes.txt": b"mine", "samples-0123456789ab.bin": b"not from us", "samples.bin": b"x",
            "index.json.12-0123abcd.tmp": b"{}"}
    for name, data in keep.items():
        (out / name).write_bytes(data)
    for name, data in (("samples-aaaaaaaaaaaa.bin", datainspect.MAGIC + b"half"), ("samples-bbbbbbbbbbbb.bin", b""),
                       ("index.json.99-0123abcd.tmp", b'{"format": "rulzllm-insp')):
        (out / name).write_bytes(data)  # left by killed runs
    cfg = config_of(sources[1:2])
    first = datainspect.inspect(cfg, tiny_tokenizer, out)
    ours = {"index.json", first["samples_file"]}
    assert {p.name for p in out.iterdir()} == ours | set(keep)

    real, calls = datainspect.segments, []

    def fails(*a):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("No space left on device")
        return real(*a)

    with monkeypatch.context() as m:
        m.setattr(datainspect, "segments", fails)
        with pytest.raises(OSError):
            datainspect.inspect(config_of(sources), tiny_tokenizer, out)
    assert {p.name for p in out.iterdir()} == ours | set(keep) and datainspect.load_index(out) == first
    assert datainspect.read_sample(out, first, 0)

    second = datainspect.inspect(config_of(sources), tiny_tokenizer, out)
    assert {p.name for p in out.iterdir()} == {"index.json", second["samples_file"]} | set(keep)
    assert all((out / name).read_bytes() == data for name, data in keep.items())
    with pytest.raises(datainspect.InspectError, match="Check the data again"):
        datainspect.read_sample(out, first, 0)  # a page that still holds the old index


def test_another_programs_index_is_left_alone(tmp_path, tiny_tokenizer, sources):
    from rulzllm import datainspect

    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "index.json").write_text('{"name": "my site"}', encoding="utf-8")
    with pytest.raises(datainspect.InspectError, match="Choose another folder"):
        datainspect.inspect(config_of(sources[1:2]), tiny_tokenizer, tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["index.json"]


def test_reading_what_is_not_whole(tmp_path, tiny_tokenizer, sources):
    from rulzllm import datainspect

    out = tmp_path / "out"
    assert datainspect.load_index(out) is None
    index = datainspect.inspect(config_of(sources[1:2]), tiny_tokenizer, out)
    path, data = out / "index.json", out / index["samples_file"]
    text, blob = path.read_text(encoding="utf-8"), data.read_bytes()
    for broken in ("", text[:len(text) // 2], "[]", "{}", json.dumps({**index, "samples": None}),
                   json.dumps({**index, "samples_file": "../x"}), json.dumps({**index, "version": None})):
        path.write_text(broken, encoding="utf-8")
        assert datainspect.load_index(out) is None
    path.write_text(json.dumps({**index, "version": 2}), encoding="utf-8")
    with pytest.raises(datainspect.InspectError, match="newer version"):
        datainspect.load_index(out)
    path.write_text(text, encoding="utf-8")
    data.write_bytes(blob[:-1])
    assert datainspect.load_index(out) is None
    data.write_bytes(datainspect.MAGIC + bytes(len(blob) - len(datainspect.MAGIC)))
    index = datainspect.load_index(out)
    for i in (0, 999):
        with pytest.raises(datainspect.InspectError):
            datainspect.read_sample(out, index, i)
    data.unlink()
    assert datainspect.load_index(out) is None
    path.write_text(text[:len(text) // 2], encoding="utf-8")  # a torn index of ours does not block the next one
    datainspect.inspect(config_of(sources[1:2]), tiny_tokenizer, out)
    assert datainspect.load_index(out)


def test_prepare_inspects_in_one_build(tmp_path, tiny_model_dir, sources, capsys, monkeypatch):
    """--inspect prints exactly the report of a plain check, from one build, and a folder it cannot use costs only the
    inspection."""
    from rulzllm import data, datainspect, prepare
    from test_train_support import make_cfg, write_cfg

    cfg = write_cfg(tmp_path / "c.yaml", make_cfg(tmp_path / "job", tiny_model_dir, sources[0]["path"]))
    assert prepare.main([str(cfg), "--out", str(tmp_path / "a.json")]) == 0
    plain = capsys.readouterr().out
    real, builds = data._build, []
    monkeypatch.setattr(data, "_build", lambda *a, **k: builds.append(1) or real(*a, **k))
    out = tmp_path / "look"
    assert prepare.main([str(cfg), "--out", str(tmp_path / "b.json"), "--inspect", str(out)]) == 0
    assert capsys.readouterr().out == plain and builds == [1]
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert datainspect.load_index(out)["report"] == json.loads(plain)
    assert prepare.main([str(cfg), "--inspect", str(cfg)]) == 0  # a file, not a folder
    got = capsys.readouterr()
    assert got.out == plain and "could not be saved" in got.err


# ------------------------------------------------------------------------------------------------ held_out_key
def test_held_out_key_from_the_build_and_from_its_cache(tmp_path, tiny_tokenizer, sources):
    from rulzllm import prepare
    from rulzllm.data import build_dataset, cache, held_out_key

    folder = tmp_path / "data_cache"

    def build(**data):
        return build_dataset(config_of(sources, **data).data, tiny_tokenizer, max_tokens=900, cache_dir=folder)

    a, b, none = build(), build(held_out={"every": 2}), build(held_out={"every": 0})
    key = held_out_key(a.held_out)
    assert len(key) == 64 and prepare.summary(a)["held_out_key"] == key != held_out_key(b.held_out)
    assert len(b.held_out) > 1
    assert len({held_out_key(x) for x in (b.held_out, b.held_out[::-1], b.held_out[:-1])}) == 3
    assert cache.held_out_key(folder, a.fingerprint) == key
    assert cache.held_out_key(folder, b.fingerprint) == held_out_key(b.held_out)
    assert held_out_key([]) is None and prepare.summary(none)["held_out_key"] is None
    assert cache.held_out_key(folder, none.fingerprint) is None
    assert cache.held_out_key(folder, "another") is None and cache.held_out_key(tmp_path / "gone", "x") is None
    # the training side does not matter: other settings, the same held-out set
    more = write_jsonl(tmp_path / "more.jsonl", [chat(i) for i in range(90, 93)])
    ids = [s.sample_id for s in a.train if s.kind == "chat"][:1]
    pick = {"held_out": {"every": 0, "ids": ids}}
    c = build_dataset(config_of(sources, **pick).data, tiny_tokenizer, max_tokens=900)
    d = build_dataset(config_of([*sources, {"path": str(more)}], **pick).data, tiny_tokenizer, max_tokens=900)
    assert c.fingerprint != d.fingerprint and held_out_key(c.held_out) == held_out_key(d.held_out) is not None
    entry = folder / f"{a.report['cache_key']}.safetensors"
    entry.write_bytes(entry.read_bytes()[:-4])
    assert cache.held_out_key(folder, a.fingerprint) is None
    entry.unlink()
    assert cache.held_out_key(folder, a.fingerprint) is None


def test_reading_needs_neither_torch_nor_transformers(tmp_path, tiny_tokenizer, sources):
    from rulzllm import datainspect
    from rulzllm.data import build_dataset, held_out_key

    cfg = config_of(sources)
    datainspect.inspect(cfg, tiny_tokenizer, tmp_path / "out")
    build = build_dataset(cfg.data, tiny_tokenizer, max_tokens=900, cache_dir=tmp_path / "cache")
    code = f"""
import sys
from rulzllm import datainspect
from rulzllm.data import cache
index = datainspect.load_index({str(tmp_path / "out")!r})
assert datainspect.read_sample({str(tmp_path / "out")!r}, index, 0)
assert cache.held_out_key({str(tmp_path / "cache")!r}, index["fingerprint"]) == {held_out_key(build.held_out)!r}
assert not {{"torch", "transformers", "tokenizers"}} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], cwd=APP, check=True)
