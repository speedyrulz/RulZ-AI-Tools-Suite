"""rulzllm.data.build_dataset: samples, split, report and fingerprint over several sources."""
import copy
import dataclasses
import json
import shutil

import pytest

from conftest import make_re_sample, write_jsonl

IGNORE = -100


def _cfg(sources, **over):
    return {"sources": sources, **over}


def _check_sample(s):
    assert len(s.input_ids) == len(s.labels) and s.labels[0] == IGNORE
    assert s.n_trained == sum(1 for x in s.labels[1:] if x != IGNORE) > 0
    assert len(s.sample_id) == 16 and int(s.sample_id, 16) >= 0


def test_build_re_cut_report_adds_up(tmp_path, tiny_tokenizer):
    from rulzllm.data import build_dataset

    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3, filler=1 + i % 4) for i in range(16)]
    rows += [make_re_sample("s1-keygen-000", turns=2)]                    # second session of task 000
    rows += [make_re_sample("s1-bad-000", bad_args=True)]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    with open(path, "a", encoding="utf-8") as f:
        f.write("{oops\n")
    build = build_dataset(_cfg([{"path": str(path)}], long_sessions="cut", held_out={"every": 4}), tiny_tokenizer,
                          max_tokens=1100)
    rep = build.report
    json.dumps(rep)  # JSON-serialisable
    src = rep["sources"][0]
    assert src["kind"] == "re" and src["detected"]
    assert src["read"] == 19 and src["read"] == src["kept"] + sum(src["refused"].values())
    assert src["samples"] == src["kept"] == src["train"] + src["held_out"] == len(build.train) + len(build.held_out)
    assert src["refused"]["a tool call's arguments are not a JSON object"] == 1
    assert src["refused"]["not valid JSON"] == 1
    assert src["cut"] >= 1 and src["dropped"] == sum(v for k, v in src["refused"].items() if "max_tokens" in k)
    t = src["turns"]
    assert t["total"] == t["trained"] + t["not_prefix_stable"] + t["cut_off"] and t["cut_off"] > 0
    assert src["tokens"]["trained"] == sum(s.n_trained for s in build.train + build.held_out)
    assert src["tokens"]["train_trained"] == sum(s.n_trained for s in build.train)
    hist = src["histogram"]
    assert hist["limit"] == 1100 and sum(b["count"] for b in hist["buckets"]) == src["kept"] + src["dropped"]
    assert hist["over_limit"] >= src["cut"] and hist["buckets"][-1]["to"] is None
    assert any(b["to"] == 1100 for b in hist["buckets"])
    assert rep["total"]["read"] == 19 and rep["total"]["refused"] == src["refused"]
    for s in build.train + build.held_out:
        _check_sample(s)
        assert len(s.input_ids) <= 1100 and s.kind == "re" and s.task_id.startswith("s1-")
        assert s.cut in (None, "cut_at_turn")
    # a task is wholly train or held out
    sides = {}
    for s in build.train:
        sides.setdefault(s.task_id, set()).add("train")
    for s in build.held_out:
        sides.setdefault(s.task_id, set()).add("held")
    assert all(len(v) == 1 for v in sides.values()) and build.held_out
    assert rep["held_out"]["tasks"] == sorted({s.task_id for s in build.held_out})


def test_build_is_deterministic_and_machine_independent(tmp_path, tiny_tokenizer):
    """Ids and the split depend on the file name and contents, not on the folder the data sits in."""
    from rulzllm.data import build_dataset

    a = tmp_path / "here"
    b = tmp_path / "rental" / "data"
    a.mkdir()
    b.mkdir(parents=True)
    rows = [{"messages": [{"role": "user", "content": f"Question {i}?"},
                          {"role": "assistant", "content": f"Answer {i}."}]} for i in range(40)]
    write_jsonl(a / "chat.jsonl", rows)
    shutil.copy(a / "chat.jsonl", b / "chat.jsonl")
    one = build_dataset(_cfg([{"path": str(a / "chat.jsonl")}]), tiny_tokenizer, max_tokens=4096)
    two = build_dataset(_cfg([{"path": str(a / "chat.jsonl")}]), tiny_tokenizer, max_tokens=4096)
    moved = build_dataset(_cfg([{"path": str(b / "chat.jsonl")}]), tiny_tokenizer, max_tokens=4096)
    assert one.fingerprint == two.fingerprint and one.train == two.train
    assert [s.sample_id for s in one.train] == [s.sample_id for s in moved.train]
    assert [s.sample_id for s in one.held_out] == [s.sample_id for s in moved.held_out] and one.held_out
    # the same file in another folder (a rental) keeps the fingerprint, so a resume there is allowed
    assert moved.fingerprint == one.fingerprint
    # changed content does not
    write_jsonl(b / "chat.jsonl", rows[:-1] + [{"messages": [{"role": "user", "content": "Question 39?"},
                                                              {"role": "assistant", "content": "Another answer."}]}])
    edited = build_dataset(_cfg([{"path": str(b / "chat.jsonl")}]), tiny_tokenizer, max_tokens=4096)
    assert edited.fingerprint != one.fingerprint
    # and the data settings still count (only the paths are left out)
    other = build_dataset(_cfg([{"path": str(a / "chat.jsonl")}], text_window=2048), tiny_tokenizer, max_tokens=4096)
    assert other.fingerprint != one.fingerprint


def test_fingerprint_follows_template_and_labels(tmp_path, tiny_tokenizer):
    from rulzllm.data import build_dataset, fingerprint

    path = write_jsonl(tmp_path / "train.jsonl", [make_re_sample(f"s1-keygen-{i:03d}") for i in range(6)])
    cfg = _cfg([{"path": str(path)}])
    base = build_dataset(cfg, tiny_tokenizer, max_tokens=4096)
    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = tiny_tokenizer.chat_template + "{#- same tokens, other template text #}"
    other = build_dataset(cfg, tok, max_tokens=4096)
    assert [s.input_ids for s in other.train] == [s.input_ids for s in base.train]
    assert other.fingerprint != base.fingerprint

    from rulzllm.config import DataConfig, SourceConfig

    data = DataConfig(sources=[SourceConfig(path=str(path))])
    fp = fingerprint(base.train, base.held_out, data, tiny_tokenizer.chat_template, max_tokens=4096)
    assert fp == base.fingerprint
    s = base.train[0]
    labels = list(s.labels)
    j = next(i for i, x in enumerate(labels) if x != IGNORE)
    labels[j] = IGNORE
    changed = [dataclasses.replace(s, labels=tuple(labels))] + base.train[1:]
    assert fingerprint(changed, base.held_out, data, tiny_tokenizer.chat_template, max_tokens=4096) != fp
    swapped = base.train + base.held_out[:0]
    assert fingerprint(swapped[:-1], [swapped[-1]] + base.held_out, data, tiny_tokenizer.chat_template,
                       max_tokens=4096) != fp  # the split itself counts
    assert fingerprint(base.train, base.held_out, data, None, max_tokens=4096) != fp
    assert fingerprint(base.train, base.held_out, data, {"default": "x"}, max_tokens=4096) != fp


def test_text_writing_and_duplicates(tmp_path, tiny_tokenizer):
    """A text folder becomes windows that train each token once; a Writing export counts its pairs; listing the same
    file twice refuses the second copy's rows as duplicates; every count adds up per source and in the total."""
    from rulzllm.data import build_dataset

    docs = tmp_path / "docs"
    docs.mkdir()
    prose = " ".join(["the river ran past the mill and the miller counted sacks of grain"] * 30)
    (docs / "a.txt").write_text(prose, encoding="utf-8")
    (docs / "b.md").write_text("Short note.", encoding="utf-8")
    (docs / "empty.txt").write_text("\n", encoding="utf-8")
    export = tmp_path / "novel"
    export.mkdir()
    write_jsonl(export / "train.jsonl", [{"messages": [{"role": "user", "content": f"Continue {i}."},
                                                       {"role": "assistant", "content": f"The mill {i}."}],
                                          "meta": {"id": f"r{i}", "action": "continue"}} for i in range(3)])
    write_jsonl(export / "pairs.jsonl", [{"prompt": [], "chosen": "a", "rejected": "b", "meta": {}}] * 2)
    share = write_jsonl(tmp_path / "share.jsonl", [{"conversations": [{"from": "human", "value": "hi"},
                                                                      {"from": "gpt", "value": "hello"}]}])
    cfg = _cfg([{"path": str(docs)}, {"path": str(export)}, {"path": str(share)}, {"path": str(share)}],
               text_window=64, text_overlap=8, held_out={"every": 0})
    build = build_dataset(cfg, tiny_tokenizer, max_tokens=4096)
    rep = build.report
    text, writing, sg, dup = rep["sources"]
    assert text["kind"] == "text" and text["read"] == 3 and text["kept"] == 2
    assert text["refused"] == {"empty document": 1} and text["samples"] > 2
    assert writing["kind"] == "writing" and writing["kept"] == 3 and writing["writing"]["pairs"] == 2
    assert sg["kind"] == "sharegpt" and sg["kept"] == 1
    assert dup["kept"] == 0 and sum(dup["refused"].values()) == 1 and "duplicate" in next(iter(dup["refused"]))
    for s in rep["sources"]:
        assert s["read"] == s["kept"] + sum(s["refused"].values())
        assert s["samples"] == s["train"] + s["held_out"]
    assert rep["total"]["samples"] == len(build.train) == sum(s["samples"] for s in rep["sources"])
    assert not build.held_out
    kinds = [s.kind for s in build.train]
    assert set(kinds) == {"text", "writing", "chat"}
    ids = [s.sample_id for s in build.train]
    assert len(ids) == len(set(ids))

    windows = [s for s in build.train if s.source.endswith("a.txt")]
    doc = tiny_tokenizer(prose, add_special_tokens=False)["input_ids"] + [tiny_tokenizer.eos_token_id]
    covered = []
    pos = 0
    for w in windows:
        _check_sample(w)
        assert len(w.input_ids) <= 64
        start = pos if not covered else pos - 8
        assert list(w.input_ids) == doc[start:start + len(w.input_ids)]
        covered += [start + p for p, x in enumerate(w.labels) if x != IGNORE]
        pos = start + len(w.input_ids)
    assert sorted(covered) == list(range(1, len(doc)))


def test_text_documents_are_wholly_train_or_held_out(tmp_path, tiny_tokenizer):
    """Adjacent windows of one document share their overlap, so a document's windows all land on one side; explicit
    ids take a window id (its whole document) or a document name as the report lists it."""
    from rulzllm.data import build_dataset

    docs = tmp_path / "docs"
    docs.mkdir()
    for d in range(16):
        (docs / f"d{d:02d}.txt").write_text(f"Document {d}. " + "the river ran past the mill " * 25,
                                            encoding="utf-8")
    cfg = _cfg([{"path": str(docs)}], text_window=64, text_overlap=8, held_out={"every": 3})
    build = build_dataset(cfg, tiny_tokenizer, max_tokens=4096)
    side = {}
    for s in build.train:
        side.setdefault(s.source, set()).add("train")
    for s in build.held_out:
        side.setdefault(s.source, set()).add("held")
    assert len(side) == 16 and all(len(v) == 1 for v in side.values())
    assert all(sum(1 for s in build.train + build.held_out if s.source == src) >= 3 for src in side)
    held_names = sorted({f"docs/{s.source.replace(chr(92), '/').rsplit('/', 1)[-1]}" for s in build.held_out})
    info = build.report["held_out"]
    assert build.train and build.held_out and info["documents"] == held_names and info["groups"] == 16
    src = build.report["sources"][0]
    assert src["held_out"] == len(build.held_out) and src["train"] == len(build.train)

    train_names = sorted({f"docs/{s.source.replace(chr(92), '/').rsplit('/', 1)[-1]}" for s in build.train})
    window_of_first = next(s.sample_id for s in build.train if s.source.endswith(train_names[0].split("/")[-1]))
    picked = build_dataset({**cfg, "held_out": {"every": 0, "ids": [window_of_first, train_names[-1]]}},
                           tiny_tokenizer, max_tokens=4096)
    assert sorted({f"docs/{s.source.replace(chr(92), '/').rsplit('/', 1)[-1]}" for s in picked.held_out}) == [
        train_names[0], train_names[-1]]
    assert picked.report["held_out"]["documents"] == [train_names[0], train_names[-1]]
    assert picked.report["held_out"]["ids_unmatched"] == []


def test_middle_mode_and_text_window_capped(tmp_path, tiny_tokenizer):
    from rulzllm.data import DataError, build_dataset

    path = write_jsonl(tmp_path / "train.jsonl", [make_re_sample("s1-keygen-001", turns=5, filler=3)])
    build = build_dataset(_cfg([{"path": str(path)}], long_sessions="middle", held_out={"every": 0}), tiny_tokenizer,
                          max_tokens=900)
    (s,) = build.train
    assert s.cut == "middle_dropped" and len(s.input_ids) <= 900
    assert build.report["sources"][0]["middle_dropped"] == 1
    # the text window is capped at max_tokens, so an overlap above the cap is refused when a text source is built
    # (a chat-only source has no text window: audit B13)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("The river ran past the mill. " * 20, encoding="utf-8")
    with pytest.raises(DataError, match="text_overlap"):
        build_dataset(_cfg([{"path": str(path)}, {"path": str(tmp_path / "docs")}], text_window=4096,
                           text_overlap=600), tiny_tokenizer, max_tokens=512)
