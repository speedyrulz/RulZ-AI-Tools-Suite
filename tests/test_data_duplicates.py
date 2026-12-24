"""data.duplicates: samples that repeat an earlier one word for word. "keep" (the default, the rule of every version
before 0.14.0) only counts them; "drop" leaves out exactly those it counts, and nothing that stands nowhere else."""
from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from conftest import FIXTURES, TOOLS, make_re_sample, write_jsonl
from rulzllm import config, datainspect
from rulzllm.data import REFUSE_COPY, REFUSE_SAME, _build, build_dataset, report, rows
from rulzllm.data.cutting import LATER_PART
from test_data_parts import WORDS, check_counts, exported, first_parts, session, turn

# The data of runs people have: never update these pins (test_the_fingerprints_stay_as_they_were_released).
PINNED = {
    "drop": "8fe32fa347145ac979f88442e4c4eb6f569961207593466eabfc82c10b268d1d",
    "drop-parts": "dcfc051489a74ae78ab8da4101d0afc5e3b2e0c1db3abeec2c9da537855974d6",
}


def build(tok, paths, limit=600, rule="keep", mode="cut", every=0, ids=(), stable=False, collector=None, **data):
    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {
        "sources": [{"path": str(p)} for p in paths], "detect": "all", "max_tokens": limit, "text_window": 64,
        "text_overlap": 8, "long_sessions": mode, "duplicates": rule,
        "held_out": {"every": every, "ids": list(ids), "stable": stable}, **data}})
    return _build(cfg.data, tok, max_tokens=limit, collector=collector)


def talk(q, a, **meta):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "tools": [],
            **({"meta": meta} if meta else {})}


def counts(got):
    d = got.report["duplicates"]
    return {k: d[k] for k in ("copies", "same", "samples")}


def texts(samples):
    return {(s.input_ids, s.labels) for s in samples}


def sides(got):
    return [r[7] for r in got.rows["rows"]]


def mixed_sources(folder, seed):
    """Chat exports, sessions and documents that repeat each other in every way an export can."""
    r = random.Random(seed)
    chats = exported(r.randrange(2, 5), r.randrange(2, 9), tools={1} if seed % 2 else ())
    branch = [{**x, "meta": {**x["meta"], "chat": "c0b", "id": f"c0b:{i}"}} for i, x in enumerate(chats[:2])]
    work = [{**make_re_sample(f"s1-k-{i % 3}", turns=1 + 3 * i, filler=1 + i % 2)} for i in range(6)]
    for i, row in enumerate(work):
        row["meta"] = {"task": row["meta"]["task"], "conversation": f"s{i}"}
    again = [{**work[2], "meta": {"conversation": "s2"}}, {**work[3], "meta": {"conversation": "s3", "task": "new"}},
             {"messages": chats[-1]["messages"], "meta": {"conversation": "c-re"}},
             {"messages": work[4]["messages"], "tools": work[4]["tools"], "meta": {"chat": "s4", "id": "s4:m"}}]
    everything = [*chats, *branch, *work, *again]
    r.shuffle(everything)
    third = len(everything) // 3
    paths = [write_jsonl(folder / "one.jsonl", everything[:2 * third])]
    r.shuffle(everything)
    paths.append(write_jsonl(folder / "two.jsonl", [{**x, "meta": {**x.get("meta", {}), "title": "renamed"}}
                                                    for x in everything]))
    docs = folder / "docs"
    docs.mkdir()
    text = WORDS * 20
    for name, body in (("a", text), ("b", text), ("c", text + "More of it. " * 30), ("d", "Other. " * 9)):
        (docs / f"{name}.txt").write_text(body, encoding="utf-8")
    paths.append(docs)
    r.shuffle(paths)
    return paths


@pytest.mark.parametrize("mode", ["cut", "middle", "parts"])
@pytest.mark.parametrize("seed", range(5))
def test_drop_leaves_out_exactly_what_keep_counts(tmp_path, tiny_tokenizer, seed, mode):
    paths = mixed_sources(tmp_path, seed)
    for limit in (500, 1100):
        for every in (0, 3):
            keep, drop = (build(tiny_tokenizer, paths, limit, rule, mode, every) for rule in ("keep", "drop"))
            a, b = dict(keep.report["duplicates"]), dict(drop.report["duplicates"])
            assert (a.pop("rule"), b.pop("rule")) == ("keep", "drop")
            del a["split_chats"], b["split_chats"]  # (a chat's rows can be on other sides without its copies)
            assert a == b and a["copies"] and a["samples"] > a["copies"] >= a["rows_copied"] > 0
            left, all_ = first_parts(drop.train + drop.held_out), first_parts(keep.train + keep.held_out)
            assert len(all_) - len(left) == a["samples"]
            assert a["trained_tokens"] == sum(s.n_trained for s in all_) - sum(s.n_trained for s in left)
            assert texts(left) == texts(all_)  # every text is still there, trained or held out
            assert texts(keep.train) <= texts(drop.train + drop.held_out)
            assert {(r[2], r[6]) for r in keep.rows["rows"]} == {(r[2], r[6]) for r in drop.rows["rows"]}
            # the report's counts still add up, and the rows are all there
            check_counts(drop.report)
            total = drop.report["total"]
            refused = total["refused"].get(REFUSE_COPY, 0), total["refused"].get(REFUSE_SAME, 0)
            assert len(keep.rows["rows"]) == len(drop.rows["rows"]) == total["kept"] + sum(refused)
            assert refused[0] == a["copies"] if mode != "parts" else refused[0] <= a["copies"]
            assert keep.report["total"]["histogram"] == total["histogram"]
            if not every:  # (nothing held out: the order of what stays is that of keep)
                kept = {s.sample_id for s in drop.train}
                assert [s for s in keep.train if s.sample_id in kept] == drop.train


def test_what_an_exact_copy_is(tmp_path, tiny_tokenizer):
    base = make_re_sample("t1", turns=2)
    flipped = json.loads(json.dumps(base))
    flipped["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"b": 1, "address": "0x400000"}
    base["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"address": "0x400000", "b": 1}
    cases = [({**base, "meta": {**base["meta"], "outcome": "fail", "title": "x"}}, 1),  # other meta
             ({**base, "meta": {}}, 1),                                                  # the copy has no task id
             ({**base, "meta": {**base["meta"], "task": "t2"}}, 0),                      # a new task id: wanted
             ({**base, "tools": TOOLS[:1]}, 0),                                          # the prompt differs
             (flipped, 0)]                                    # the same content, but it renders in another order
    for i, (row, n) in enumerate(cases):
        path = write_jsonl(tmp_path / f"{i}.jsonl", [base, row])
        for rule in ("keep", "drop"):
            got = build(tiny_tokenizer, [path], 4000, rule)
            assert counts(got) == {"copies": n, "same": 0, "samples": n}, i
            assert len(got.train) == 2 - (n if rule == "drop" else 0)
            assert got.report["total"]["refused"] == ({REFUSE_COPY: 1} if n and rule == "drop" else {})
    (one, _), (two, _) = (rows.content_keys(r["messages"], r["tools"]) for r in (base, flipped))
    assert one == two
    # a task id that comes after the row without one: both stay, so the task is known
    got = build(tiny_tokenizer, [write_jsonl(tmp_path / "x.jsonl", [{**base, "meta": {}}, base, base])], 4000, "drop")
    assert [s.task_id for s in got.train] == [None, "t1"] and counts(got)["copies"] == 1


def test_the_report_names_the_rows(tmp_path, tiny_tokenizer):
    first, second = talk("q1", "a1", chat="A", id="A:1"), talk("q2", "a2", chat="A", id="A:2")
    one = write_jsonl(tmp_path / "one.jsonl", [first, second, talk("q1", "a1", chat="B", id="B:1")])
    two = write_jsonl(tmp_path / "two.jsonl", [first, talk("q2", "a2 b", chat="A", id="A:2")])
    want = {"copies": 2, "across_sources": 1, "same": 0, "samples": 2, "versions": 1, "rows_copied": 1,
            "split_chats": 0, "examples": {"copies": [[[0, 1], [0, 3]], [[0, 1], [1, 1]]], "same": [],
                                           "versions": [[[0, 2], [1, 2]]]}}
    for rule in ("keep", "drop"):
        got = build(tiny_tokenizer, [one, two], rule=rule).report["duplicates"]
        assert got.pop("trained_tokens") > 0 and got == {"rule": rule, **want}
    many = build(tiny_tokenizer, [write_jsonl(tmp_path / "many.jsonl", [talk("q", "a")] * 60)]).report["duplicates"]
    assert many["copies"] == 59 and len(many["examples"]["copies"]) == rows.EXAMPLES


def test_a_copy_of_a_refused_row_is_judged_by_itself(tmp_path, tiny_tokenizer):
    long, fits = session(12), talk("q", "a")
    path = write_jsonl(tmp_path / "a.jsonl", [{"messages": long}, {"messages": long}, fits, fits])
    for rule in ("keep", "drop"):
        got = build(tiny_tokenizer, [path], 300, rule, "drop")
        assert counts(got)["copies"] == 1 and got.report["total"]["refused"]["longer than max_tokens"] == 2
        assert len(got.rows["rows"]) == 2


def test_the_same_file_under_two_names_and_twice_under_one(tmp_path, tiny_tokenizer):
    """The third file's rows have the second's sample ids: refused as before, with the switch on as well."""
    data = [talk(f"q{i}", f"a{i}") for i in range(4)]
    paths = [write_jsonl(tmp_path / "a.jsonl", data)]
    for folder in ("x", "y"):
        (tmp_path / folder).mkdir()
        paths.append(write_jsonl(tmp_path / folder / "b.jsonl", data))
    for rule in ("keep", "drop"):
        got = build(tiny_tokenizer, paths, rule=rule)
        assert counts(got)["copies"] == 4 == got.report["duplicates"]["across_sources"]
        assert got.report["sources"][2]["refused"] == {"duplicate sample id (same row at the same line of a same-named "
                                                       "file)": 4}
        assert len(got.train) == (8 if rule == "keep" else 4)


def test_long_chats_cut_to_the_same_start_count_as_the_same_sample(tmp_path, tiny_tokenizer):
    """LLM Suite's chat export has a row per reply with the whole chat before it: every long one is cut alike."""
    path = write_jsonl(tmp_path / "chats.jsonl", exported(3, 16))
    keep, drop = (build(tiny_tokenizer, [path], 600, rule) for rule in ("keep", "drop"))
    d = keep.report["duplicates"]
    assert d["copies"] == d["versions"] == 0 and d["same"] == d["samples"] > 24
    assert len(keep.train) == 48 and len(drop.train) == 48 - d["same"] == len(texts(keep.train))
    assert drop.report["total"]["refused"] == {REFUSE_SAME: d["same"]}
    (a, x), (b, y) = d["examples"]["same"][0]
    assert a == b == 0 and x < y and len(d["examples"]["same"]) == rows.EXAMPLES


def test_a_left_out_first_part_keeps_the_parts_that_stand_nowhere_else(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "chats.jsonl", exported(3, 16))
    for every in (0, 4):
        keep, drop = (build(tiny_tokenizer, [path], 600, rule, "parts", every, stable=True)
                      for rule in ("keep", "drop"))
        later = [[s for s in x.train if s.cut == LATER_PART] for x in (keep, drop)]
        assert later[0] == later[1] and len(later[1]) > 15
        assert len(keep.train) + len(keep.held_out) - len(drop.train) - len(drop.held_out) == \
            keep.report["duplicates"]["same"]
        check_counts(drop.report)
        a, b = keep.report["total"], drop.report["total"]
        assert a["parts"]["samples"] == b["parts"]["samples"] == b["parts"]["sessions"] == len(later[1])
        # a row that lost its first part to another is still kept and cut; one with nothing left is refused
        first = [s for s in drop.train + drop.held_out if s.cut == "cut_at_turn"]
        assert b["cut"] == len(first) + sum(1 for s in later[1] if s.sample_id not in after(first, drop.train))
        assert b["kept"] + b["refused"].get(REFUSE_SAME, 0) == a["kept"] and bool(every) == bool(b["refused"])


def after(first, train):
    """Ids of the samples that directly follow one of `first`."""
    ids = {s.sample_id for s in first}
    return {b.sample_id for a, b in zip(train, train[1:]) if a.sample_id in ids}


def test_a_copy_whose_later_turns_the_first_row_does_not_train_keeps_them(tmp_path, tiny_tokenizer):
    """A chat-export row trains its own reply after the cut. The Reverse Engineering export of the same chat trains
    every turn, so taking the chat's row for the whole session would lose the turns between."""
    msgs = session(20)
    chat = {"messages": msgs, "tools": TOOLS, "meta": {"chat": "c1", "id": "c1:m9"}}
    work = {"messages": msgs, "tools": TOOLS, "meta": {"conversation": "c1"}}
    other = [talk(f"q{i}", "a", chat=f"o{i}", id=f"o{i}:1") for i in range(3)]
    alone = build(tiny_tokenizer, [write_jsonl(tmp_path / "w.jsonl", [work])], 700, mode="parts")
    for order in ([chat, work], [work, chat], [work, work, chat]):
        path = write_jsonl(tmp_path / "a.jsonl", [*order, *other])
        keep, drop = (build(tiny_tokenizer, [path], 700, rule, "parts") for rule in ("keep", "drop"))
        assert texts(alone.train) <= texts(drop.train) == texts(keep.train)
        assert len(first_parts(drop.train)) == 4 and counts(drop) == counts(keep)
        assert counts(drop)["copies"] == len(order) - 1
        check_counts(drop.report)


def test_text_that_stands_in_two_documents(tmp_path, tiny_tokenizer):
    docs = tmp_path / "docs"
    docs.mkdir()
    r = random.Random(1)
    text = " ".join(r.choice(WORDS.split()) for _ in range(300))
    (docs / "a.txt").write_text(text, encoding="utf-8")
    (docs / "b.txt").write_text(text, encoding="utf-8")
    (docs / "c.txt").write_text(text + " And then the end of it came.", encoding="utf-8")
    keep, drop = (build(tiny_tokenizer, [docs], rule=rule) for rule in ("keep", "drop"))
    d = keep.report["duplicates"]
    assert d["copies"] == 1 and d["samples"] == len(keep.train) - len(drop.train)
    assert texts(keep.train) == texts(drop.train)
    assert d["same"] == d["samples"] - keep.report["sources"][0]["samples"] // 3 > 1
    assert drop.report["total"]["refused"] == {REFUSE_COPY: 1} and drop.report["total"]["kept"] == 2
    assert [r[1] for r in drop.rows["rows"]] == ["docs/a.txt", "docs/b.txt", "docs/c.txt"]
    # the end of c is c's own: held out by c's name; b is a's text, so its name stands for a
    c = build(tiny_tokenizer, [docs], rule="drop", ids=["docs/c.txt"])
    assert sides(c) == ["train", "train", "held_out"] and texts(c.held_out) | texts(c.train) == texts(keep.train)
    b = build(tiny_tokenizer, [docs], rule="drop", ids=["docs/b.txt"])
    assert sides(b) == ["held_out", "held_out", "train"] and b.report["held_out"]["ids_unmatched"] == []


def test_the_id_of_a_left_out_sample_holds_out_the_one_that_stands_for_it(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "chats.jsonl", exported(2, 14))
    keep = build(tiny_tokenizer, [path], 600, "keep", "parts")
    drop = build(tiny_tokenizer, [path], 600, "drop", "parts")
    left = [s for s in first_parts(keep.train) if s.sample_id not in {x.sample_id for x in drop.train}]
    later = next(s for s in drop.train if s.cut == LATER_PART and s.sample_id not in after(first_parts(drop.train),
                                                                                         drop.train))
    for sid, tokens in ((left[-1].sample_id, left[-1].input_ids), (later.sample_id, None)):
        got = build(tiny_tokenizer, [path], 600, "drop", "parts", ids=[sid])
        assert got.report["held_out"]["ids_unmatched"] == [] and len(got.held_out) == 1
        assert tokens in (None, got.held_out[0].input_ids) and sid not in {s.sample_id for s in got.train}


def test_copies_do_not_leave_training_empty(tmp_path, tiny_tokenizer):
    row = make_re_sample("t1", turns=1)
    path = write_jsonl(tmp_path / "a.jsonl", [row, {**row, "meta": {}}, {**row, "meta": {}}])
    for stable in (False, True):
        for every in (1, 2, 8):
            got = build(tiny_tokenizer, [path], 4000, "drop", every=every, stable=stable)
            assert len(got.train) == 1 and not got.held_out


@pytest.mark.parametrize("mode", ["cut", "parts"])
def test_the_inspector_lists_what_was_left_out(tmp_path, tiny_tokenizer, mode):
    paths = [write_jsonl(tmp_path / "chats.jsonl", exported(3, 14)), *mixed_sources(tmp_path, 1)]
    seen = datainspect.Collector()
    got = build(tiny_tokenizer, paths, 600, "drop", mode, 4, collector=seen)
    assert got.fingerprint == build(tiny_tokenizer, paths, 600, "drop", mode, 4).fingerprint
    index = datainspect.write(tmp_path / "out", got, seen, got.report, tiny_tokenizer)
    assert index == datainspect.load_index(tmp_path / "out")
    entries = index["samples"]
    assert sorted(e["id"] for e in entries) == sorted(s.sample_id for s in got.train + got.held_out)
    places = [(e["source"], e["line"] or 0) for e in entries if e["line"]]
    assert places == sorted(places)
    for i, src in enumerate(got.report["sources"]):
        assert Counter(r["reason"] for r in index["refused"] if r["source"] == i) == src["refused"]
    assert index["shortened"]["trained_turns"] == got.report["total"]["turns"]["trained"]
    lonely = [b for a, b in zip(entries, entries[1:]) if b["part"] == 2 and a["line"] != b["line"]]
    assert bool(lonely) == (mode == "parts") and all(e["full_length"] > 600 for e in lonely)


def test_a_cache_hit_gives_the_same_rows_and_report(tmp_path, tiny_tokenizer):
    from rulzllm.data import cache

    paths = mixed_sources(tmp_path, 2)
    for extra in ({}, {"duplicates": "drop", "held_out": {"every": 3, "stable": True}}):
        raw = {"sources": [{"path": str(p)} for p in paths], "max_tokens": 700, "text_window": 64, "text_overlap": 8,
               "long_sessions": "parts", **extra}
        a, b = (build_dataset(raw, tiny_tokenizer, max_tokens=700, cache_dir=tmp_path / "cache") for _ in range(2))
        assert (a.report["cache"], b.report["cache"]) == ("miss", "hit") and a.fingerprint == b.fingerprint
        assert a.rows == b.rows and a.rows["rows"] and a.report["duplicates"] == b.report["duplicates"]
    # an entry without the rows is built again
    path = tmp_path / "cache" / f"{b.report['cache_key']}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["payload"]["rows"]
    doc["sha256"] = cache._sha256_json(doc["payload"])
    path.write_text(json.dumps(doc), encoding="utf-8")
    c = build_dataset(raw, tiny_tokenizer, max_tokens=700, cache_dir=tmp_path / "cache")
    assert c.report["cache"] == "miss" and c.rows == a.rows


@pytest.fixture(scope="module")
def fixed_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(FIXTURES / "run_0_9_6" / "model")


def fixed_sources(folder):
    """The data of the pins, here and in test_data_stable_split: chats with a copied and continued branch, sessions
    with and without a task id, two that begin alike, some in the chat export too, and documents that share text."""
    chats = exported(6, 12, tools={9})
    branch = [{**x, "meta": {**x["meta"], "chat": "c2b", "id": f"c2b:{i}"}} for i, x in enumerate(chats[24:27])]
    more = [*branch[-1]["messages"], *talk("And now?", "Later.")["messages"]]
    branch.append({"messages": more, "tools": [], "meta": {"chat": "c2b", "id": "c2b:new"}})
    long = [{"messages": session(14, follow={5}, system=f"System {i}."), "tools": TOOLS,
             "meta": {"conversation": f"L{i}"}} for i in range(3)]
    long.append({**long[1], "messages": [*long[1]["messages"][:-1], {"role": "assistant", "content": "Another end."}],
                 "meta": {"conversation": "L1c"}})  # cut to the start of L1
    in_chat = {"messages": long[0]["messages"], "tools": TOOLS, "meta": {"chat": "L0", "id": "L0:m"}}
    work = [{**make_re_sample(f"s1-keygen-{i:03d}", turns=1 + i)} for i in range(8)]
    for i, row in enumerate(work):
        row["meta"] = {"conversation": f"s{i}", "task": row["meta"]["task"]}
    practice = [talk(f"About practice {i}?", f"Yes, {i}.", chat=f"s{i}", id=f"s{i}:m") for i in range(8)]
    docs = folder / "docs"
    docs.mkdir()
    for i in range(6):
        body = " ".join(f"Line {k} of document {i % 5}." for k in range(30))
        (docs / f"d{i}.txt").write_bytes((body + (" It goes on for a while." * 20 if i == 5 else "")).encode())
    return [write_jsonl(folder / "chats.jsonl", [in_chat, *chats, *branch, *practice]),
            write_jsonl(folder / "sessions.jsonl", [*work, *long, *work[:2], {**work[3], "meta": {}}]), docs]


@pytest.mark.parametrize("case", PINNED)
def test_the_fingerprints_stay_as_they_were_released(tmp_path, fixed_tokenizer, case):
    """A run made with the switch resumes only while the same samples are left out. Never update these pins."""
    got = build(fixed_tokenizer, fixed_sources(tmp_path), 700, "drop", "parts" if case == "drop-parts" else "cut", 4)
    d = got.report["duplicates"]
    assert d["copies"] > 4 and d["same"] > 20 and got.held_out
    if case == "drop-parts":
        assert d["copies"] > got.report["total"]["refused"][REFUSE_COPY]  # a copy whose later parts stay
    assert got.fingerprint == PINNED[case]


# ------------------------------------------------------------------------------------------------ config and pairs
def cfg_of(**data):
    return config.from_dict({"output_dir": "x", "model": {"path": "m"},
                             "data": {"sources": [{"path": "a.jsonl"}], **data}})


def test_the_defaults_cannot_be_seen():
    from rulzllm import train
    from rulzllm.data import _config_without_paths

    plain = cfg_of()
    for data in ({"duplicates": "keep"}, {"duplicates": None}, {"held_out": {"stable": False}},
                 {"held_out": {"stable": None}}, {"duplicates": "keep", "held_out": {"every": 8, "stable": False}}):
        cfg = cfg_of(**data)
        assert cfg == plain and config.training_hash(cfg) == config.training_hash(plain)
        d = config.to_dict(cfg)["data"]
        assert "duplicates" not in d and d["held_out"] == {"every": 8, "ids": []}
        assert _config_without_paths(cfg.data) == _config_without_paths({k: v for k, v in d.items()})
        assert train.config_changes(config.to_dict(plain), cfg) == []
    raw = {"sources": [], "duplicates": "keep", "held_out": {"every": 3, "stable": False}}
    before = json.dumps(raw)
    assert config.without_defaults(raw) == {"sources": [], "held_out": {"every": 3}} and json.dumps(raw) == before
    assert _config_without_paths(raw)["held_out"] == {"every": 3} and json.dumps(raw) == before


def test_a_switch_is_another_training_and_the_refusal_names_it():
    from rulzllm import train

    plain, drop, stable = cfg_of(), cfg_of(duplicates="drop"), cfg_of(held_out={"stable": True})
    assert len({config.training_hash(c) for c in (plain, drop, stable)}) == 3
    assert config.to_dict(drop)["data"]["duplicates"] == "drop"
    assert config.to_dict(stable)["data"]["held_out"] == {"every": 8, "ids": [], "stable": True}
    for cfg, line in ((drop, 'data.duplicates: "keep" -> "drop"'), (stable, "data.held_out.stable: false -> true")):
        assert config.from_dict(config.to_dict(cfg)) == cfg
        assert train.config_changes(config.to_dict(plain), cfg) == [line]
        assert not config.same_training("x", config.to_dict(plain), cfg)
    for bad, words in (({"duplicates": "remove"}, "data.duplicates must be one of keep, drop"),
                       ({"held_out": {"stable": "maybe"}}, "data.held_out.stable must be true or false"),
                       ({"held_out": {"stable": 1}}, "data.held_out.stable must be true or false")):
        with pytest.raises(config.ConfigError, match=words):
            cfg_of(**bad)
    assert cfg_of(held_out={"stable": "yes"}) == stable  # (quoted, as for every switch)
    assert config.DUPLICATE_RULES == (rows.KEEP, rows.DROP)


def test_the_pair_of_a_left_out_row_is_not_scored(tmp_path, tiny_tokenizer):
    """Its text is trained through the row that stands for it. Also when that one has other earlier reasoning, so the
    pair's prompt is not that row's."""
    from rulzllm.evals import preference as pref

    def two(why):
        return [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "reasoning_content": why},
                {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    data = [{"messages": two("one"), "meta": {"id": "x"}}, {"messages": two("other"), "meta": {"id": "y"}},
            {"messages": two("other"), "meta": {"id": "z"}}, talk("q9", "a9", id="w")]
    path = write_jsonl(tmp_path / "train.jsonl", data)
    pairs = [pref.Pair("y", [], "", "", None, "f"), pref.Pair("z", [], "", "", None, "f"),
             pref.Pair("p", two("other")[:3], "a2", "no", None, "f"), pref.Pair("w", [], "", "", None, "f"),
             pref.Pair("n", [{"role": "user", "content": "new"}], "a", "b", None, "f")]
    for ids, want in (((), {"trained": 4, "held_out": 0, "unmatched": 1}),
                      (("first",), {"trained": 1, "held_out": 3, "unmatched": 1})):
        found = []
        for rule in ("keep", "drop"):
            every = build(tiny_tokenizer, [path], 4000, rule)
            assert counts(every) == {"copies": 1, "same": 1, "samples": 2}
            cfg = cfg_of(sources=[{"path": str(path)}], max_tokens=4000, duplicates=rule)
            got = build(tiny_tokenizer, [path], 4000, rule, ids=[every.train[0].sample_id] if ids else ())
            found.append(pref.split_by_training(pairs, cfg, got)[1])
        assert found == [want, want]


def test_the_short_report_and_check_carry_the_counts(tmp_path, tiny_model_dir):
    from rulzllm import train
    from test_train_support import make_cfg, write_cfg

    path = write_jsonl(tmp_path / "chats.jsonl", exported(4, 8))
    for rule in ("keep", "drop"):
        cfg = make_cfg(tmp_path / "job", tiny_model_dir, path, data={"max_tokens": 600, "duplicates": rule,
                                                                     "held_out": {"every": 3, "stable": True}})
        ans = train.check(write_cfg(tmp_path / "run.yaml", cfg))
        d = ans["data"]["duplicates"]
        assert ans["ok"] and d["rule"] == rule and d["same"] > 3 and "examples" not in d
        assert set(d) == {"rule", "copies", "rows_copied", "across_sources", "same", "samples", "trained_tokens",
                          "versions", "split_chats"}
        assert ans["data"]["held_out_split"]["by_chat"] is True and not (tmp_path / "job").exists()
    assert report.assemble([], settings={}, held_out={}, max_tokens=300).get("duplicates") is None
