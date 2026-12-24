"""The held-out split of a run that continues from earlier ones (rulzllm.data.history): what one of them trained is
never held out, and what one held out is never trained, however the exports have grown since."""
from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from conftest import make_re_sample, write_jsonl
from rulzllm import config, datainspect
from rulzllm.data import DatasetBuild, _build, build_dataset, cache, cutting, history, rows
from rulzllm.data.cutting import LATER_PART
from rulzllm.data.history import OUT_MIXED, OUT_TRAINED, History, HistoryUnknown, of_run, tokens_key
from test_data_duplicates import fixed_sources, fixed_tokenizer, talk  # noqa: F401
from test_data_parts import check_counts

# The data of runs people have: the rules of a continued run's split are frozen. Never update these pins.
PINNED = {
    "all": "7f8880cdd87f9c4669e69f003ddeca77afac7ad30149ac4461bf322c141b1f91",
    "new": "3052564388aebfb0ed80f9af10fed791d28e2eeb52b970612898d98d1c26b2ec",
    "stable-all": "f4d12b79e5bd51cb147fa6a5124332adfd7652fa2bcb43dfdcb64f0a223c0665",
    "stable-new": "8835e990769b5c47c38fc86a3c94288a71d101f9db869444f7ac671340b09dc7",
}


def config_of(paths, limit=600, rule="keep", mode="cut", every=0, ids=(), stable=False):
    return config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {
        "sources": [{"path": str(p)} for p in paths], "detect": "all", "max_tokens": limit, "text_window": 64,
        "text_overlap": 8, "long_sessions": mode, "duplicates": rule,
        "held_out": {"every": every, "ids": list(ids), "stable": stable}}})


def child(tok, paths, h, limit=600, new=False, cache_dir=None, **kw) -> DatasetBuild:
    cfg = config_of(paths, limit, **kw)
    return build_dataset(cfg.data, tok, max_tokens=limit, cache_dir=cache_dir, history=h, only_new=new)


def note(got: DatasetBuild, name="run-a", step=10) -> History:
    """The history a run with this data leaves, without its folder."""
    h = History(runs=[{"name": name, "step": step, "how": "rows", "rows": len(got.rows["rows"]), "tokens": True}])
    for r in got.rows["rows"]:
        side = {"train": "trained", "trained_before": "trained", "held_out": "held_out"}.get(r[7])
        if side:
            h.add(side, content=r[2], asked=r[3], id=r[4], session=r[5], task=r[6],
                  document=r[1] if isinstance(r[1], str) else None)
    for side, samples in (("trained", got.train), ("held_out", got.held_out)):
        for s in samples:
            h.add(side, tokens=tokens_key(s.input_ids))
    return h


def sides(got):
    return {(r[0], r[1]): r[7] for r in got.rows["rows"]}


# ------------------------------------------------------------------------------------------------ three generations
def grow(r, world, gen):
    """The next export: sessions that go on, branches of them, new ones, tasks, documents renamed and made longer."""
    for c in world["talks"]:
        for _ in range(r.choice((0, 0, 1, 3)) if gen else r.randint(1, 4)):
            say(r, c)
    for i in range(r.randint(3, 7)):
        name = f"g{gen}-{i}"
        c = {"name": name, "messages": [], "tools": [], "ids": r.random() < 0.5, "chat": r.random() < 0.5,
             "task": r.choice((None, None, f"s1-k-{r.randrange(6)}"))}
        if world["talks"] and r.random() < 0.3:  # a branch: the start of another one under a name of its own
            of = r.choice(world["talks"])
            c.update(messages=of["messages"][:2 * r.randint(1, len(of["messages"]) // 2)], tools=of["tools"])
        for _ in range(r.randint(1, 5)):
            say(r, c)
        world["talks"].append(c)
    docs = world["docs"]
    for name in list(docs):
        text = docs[name]
        if gen and r.random() < 0.4:
            text += "".join(f" More {gen} of {name} {k}." for k in range(r.randint(1, 60)))
        if gen and r.random() < 0.4:
            del docs[name]
            name = f"r{gen}-{name}"
        docs[name] = text
    for i in range(r.randint(1, 3)):
        docs[f"d{gen}-{i}.txt"] = "".join(f"Line {k} of {gen} {i if r.random() < .8 else 'x'}. " for k in
                                         range(r.randint(3, 40)))


def say(r, c):
    k = len(c["messages"]) // 2
    c["messages"] = [*c["messages"], {"role": "user", "content": f"Q{k} {c['name']} " + "why " * r.choice((1, 9, 40))},
                     {"role": "assistant", "content": f"A{k} {c['name']} " + "so " * r.choice((1, 9, 40))}]


def export(r, world, folder):
    folder.mkdir()
    out = []
    for c in world["talks"]:
        n = len(c["messages"])
        for end in range(2, n + 1, 2) if c["chat"] else (n,):  # a chat's rows, or a session as one row
            meta = {"task": c["task"]} if c["task"] else {}
            if c["ids"]:
                meta.update({"chat": c["name"], "id": f"{c['name']}:{end}"} if c["chat"] else
                            {"conversation": c["name"]})
            out.append({"messages": c["messages"][:end], "tools": c["tools"], "meta": meta})
    out += [json.loads(json.dumps(x)) for x in r.sample(out, len(out) // 8)]
    r.shuffle(out)
    half = r.randint(1, len(out))
    paths = [write_jsonl(folder / f"{r.randrange(99)}{n}.jsonl", x) for n, x in enumerate((out[:half], out[half:]))
             if x]
    (folder / "docs").mkdir()
    for name, text in world["docs"].items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    r.shuffle(paths := [*paths, folder / "docs"])
    return paths


def older_cache(job):
    """The data cache as 0.13.0 wrote it: without the rows."""
    for path in (job / cache.CACHE_DIR).glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        del doc["payload"]["rows"]
        doc["sha256"] = cache._sha256_json(doc["payload"])
        path.write_text(json.dumps(doc), encoding="utf-8")


def texts_of(paths, build, tok, limit, mode):
    """Per row of the build: (its side, its text, its earlier texts, the tokens it is trained as), read from the
    files."""
    files = [[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else
             {f.name: f.read_text(encoding="utf-8") for f in p.iterdir()} for p in paths]
    for source, at, *_, side in build.rows["rows"]:
        if isinstance(at, str):
            text = files[source][at.replace("\\", "/").rsplit("/", 1)[-1]]
            ids = cutting.document_ids(tok, text)
            yield side, text, None, {tuple(w[1]) for w in cutting.text_windows(ids, window=64, overlap=8)}
        else:
            row = files[source][at - 1]
            msgs = [json.dumps(m, sort_keys=True) for m in row["messages"]]
            enc = cutting.encode_conversation(tok, row["messages"], row["tools"], max_tokens=limit, long_sessions=mode)
            yield side, tuple(msgs), [tuple(msgs[:k]) for k in range(1, len(msgs))], {tuple(enc.input_ids)}


def generations(folder, seed, tok, n=3) -> Counter:
    """`n` runs, each from the one before, on exports that grow. Checked against a record of what every run trained and
    held out that is kept here from the files alone."""
    r = random.Random(seed)
    world, h, seen = {"talks": [], "docs": {}}, None, Counter()
    was = {side: {"tokens": set(), "text": set()} for side in ("train", "held_out")}
    for gen in range(n):
        grow(r, world, gen)
        paths = export(r, world, folder / f"export{gen}")
        limit, new = r.choice((300, 400, 700, 1500)), gen > 0 and r.random() < 0.4
        kw = {"mode": r.choice(("cut", "parts", "parts", "middle")), "rule": r.choice(("keep", "drop")),
              "stable": r.random() < 0.5, "every": r.choice((0, 2, 3, 6)) if gen else 3}
        job = folder / f"job{gen}"
        got = child(tok, paths, h, limit, new, cache_dir=job / cache.CACHE_DIR, **kw)
        again = child(tok, paths, h, limit, new, cache_dir=job / cache.CACHE_DIR, **kw)
        assert (got.report["cache"], again.report["cache"]) == ("miss", "hit")
        assert (got.fingerprint, got.train, got.held_out, got.rows) == (again.fingerprint, again.train, again.held_out,
                                                                        again.rows)
        where, watch = (seed, gen, new, kw), datainspect.Collector()  # (the Data page sees what is trained)
        start = {} if h is None else {"history": h, "only_new": new}
        seen_too = _build(config_of(paths, limit, **kw).data, tok, max_tokens=limit, collector=watch, **start)
        assert seen_too.fingerprint == got.fingerprint
        assert [sid for sid, _ in watch.in_order() if sid in {s.sample_id for s in got.train}] == \
            [s.sample_id for s in got.train], where
        assert len(list(watch.in_order())) == len(got.train) + len(got.held_out), where
        assert Counter(x["reason"] for x in watch.refused) == Counter(got.report["total"]["refused"]), where
        check_counts(got.report)
        total = got.report["total"]
        assert total["samples"] == len(got.train) + len(got.held_out)
        refused = {k: total["refused"].get(k, 0) for k in (OUT_MIXED, OUT_TRAINED)}
        if gen:
            c = got.report["held_out"]["start"]
            assert c["mixed"] == refused[OUT_MIXED] and (new or not refused[OUT_TRAINED])
            assert sum(c[k] for k in ("trained_before", "held_out_before", "new_train", "new_held_out", "mixed")) == \
                total["kept"] + sum(refused.values()), where
            seen.update({k: v for k, v in c.items() if type(v) is int})
            seen["new_rule"] += new

        trained, held = was["train"], was["held_out"]
        train, out = ({s.input_ids for s in x} for x in (got.train, got.held_out))
        assert not out & trained["tokens"], where
        assert not train & (held["tokens"] - trained["tokens"]), where
        assert not gen or not train & out, where  # (without a history a window can stand on both sides)
        if new:
            assert not train & trained["tokens"], where
        texts = list(texts_of(paths, got, tok, limit, kw["mode"]))
        for side, text, earlier, own in texts:
            known = [t for t in earlier or () if t in trained["text"] or t in held["text"]]
            if isinstance(text, str):  # a document that was made longer
                known = [t for t in (*trained["text"], *held["text"]) if isinstance(t, str) and text.startswith(t)]
            if text in trained["text"]:
                assert side != "held_out", where
                # (with drop, a row that repeats another one has that one's side)
                assert not (new and side == "train") or kw["rule"] == "drop", where
            elif text in held["text"]:
                assert side not in ("train", "trained_before"), where
            elif known and side != "left_out" and not own & (trained["tokens"] | held["tokens"]):
                seen["went_on"] += 1
                last = max(known, key=len)
                then = trained if last in trained["text"] else held
                assert (side != "held_out") == (then is trained), where
        for side, text, *_ in texts:  # (a row left out because its start was trained counts as trained, as in the run
            if side != "left_out":  # that did train it)
                was["held_out" if side == "held_out" else "train"]["text"].add(text)
        trained["tokens"] |= train
        held["tokens"] |= out

        # what the run leaves behind, by each of the three ways to read it
        rows.write(job, got)
        cfg = config_of(paths, limit, **kw).data
        by_rows, texts_key = of_run(job, got.fingerprint, cfg, name=f"g{gen}", step=1)
        assert by_rows.digest == note(got).digest and by_rows.runs[0]["how"] == "rows"
        assert (texts_key is None) == (not got.held_out)
        (job / rows.FILE).unlink()
        assert of_run(job, got.fingerprint, cfg, name="x", step=1)[0].digest == by_rows.digest
        if kw["rule"] == "keep":  # (no run before 0.14.0 had another rule)
            older_cache(job)
            found = of_run(job, got.fingerprint, cfg, name="x", step=1, tokenizer=lambda: tok)[0]
            assert found.runs[0]["how"] == "sources"
            lost = {r[2] for r in got.rows["rows"] if r[7] == "trained_before"}  # (a left-out row is in the older ones)
            for kind in history.KINDS:
                for side in history.SIDES:
                    assert found.sides[side][kind] == by_rows.sides[side][kind] or lost and side == "trained", where
            seen["from_sources"] += 1
        h = by_rows.merge(h) if h is not None else by_rows
        assert History.from_dict(json.loads(json.dumps(h.to_dict()))).digest == h.digest
        assert [x["name"][-1] for x in h.runs][-1] in (str(gen), "x") and len(h.runs) == gen + 1
        seen["rows"] += len(texts)
    return seen


@pytest.mark.parametrize("seed", range(6))
def test_nothing_changes_sides_over_three_generations(tmp_path, tiny_tokenizer, seed):
    seen = generations(tmp_path, seed, tiny_tokenizer)
    assert seen["trained_before"] and seen["went_on"]


# ------------------------------------------------------------------------------------------------ the rules one by one
def one_side(got, side):
    """A history in which everything of `got` stood on one side."""
    h, whole = History(), note(got)
    for kind in history.KINDS:
        h.sides[side][kind] = whole.sides["trained"][kind] | whole.sides["held_out"][kind]
    return h


def long_talk(n, name, **meta):
    msgs = [m for k in range(n) for m in talk(f"{name} q{k} " + "why " * 9, f"{name} a{k} " + "so " * 9)["messages"]]
    return {"messages": msgs, "tools": [], **({"meta": meta} if meta else {})}


@pytest.mark.parametrize("was", ["trained", "held_out"])
@pytest.mark.parametrize("stable", [False, True])
def test_a_grown_text_keeps_the_side_of_its_shorter_version(tmp_path, tiny_tokenizer, was, stable):
    """Conversations without an id that went on, and documents that were renamed and made longer."""
    words = [" ".join(f"w{i}x{k}" for k in range(60)) for i in range(12)]
    for name, more in (("old", 0), ("new", 1)):
        folder = tmp_path / name
        folder.mkdir()
        write_jsonl(tmp_path / f"{name}.jsonl", [long_talk(3 + 2 * more, f"s{i}") for i in range(12)])
        for i, text in enumerate(words):
            (folder / f"n{i:02d}-v{more}.txt").write_text(text + f" and then{i} some more." * 9 * more,
                                                         encoding="utf-8")
    first = child(tiny_tokenizer, [tmp_path / "old.jsonl", tmp_path / "old"], None, 2000)
    paths = [tmp_path / "new.jsonl", tmp_path / "new"]
    got = child(tiny_tokenizer, paths, one_side(first, was), 2000, every=3, stable=stable)
    want = "train" if was == "trained" else "held_out"
    assert set(sides(got).values()) == {want} and len(sides(got)) == 24
    plain = child(tiny_tokenizer, paths, None, 2000, every=3, stable=stable)
    assert set(sides(plain).values()) == {"train", "held_out"}
    n = got.report["held_out"]["start"]
    assert (n["new_train"], n["new_held_out"]) == ((24, 0) if want == "train" else (0, 24))  # (a longer text is new)


def test_what_decides_the_side_of_a_row(tmp_path, tiny_tokenizer):
    """Its own text, then a shorter version of it, then its id, then its chat; an id seen on both sides says nothing."""
    rows_ = [long_talk(3, "own", chat="c1", id="c1:1"), long_talk(3, "short", chat="c2", id="c2:1"),
             long_talk(3, "id", chat="c3", id="c3:1"), long_talk(3, "chat", chat="c4", id="c4:9"),
             long_talk(3, "both", chat="c5", id="c5:1"), long_talk(3, "none")]
    path = write_jsonl(tmp_path / "a.jsonl", rows_)
    keys = [rows.content_keys(r["messages"], [])[0] for r in rows_]
    shorter = [list(rows.shorter_conversations(r["messages"], [])) for r in rows_]
    assert [len(x) for x in shorter] == [5] * 6 and shorter[1][3] == rows.content_keys(rows_[1]["messages"][:4], [])[0]
    h = History()
    h.add("held_out", content=keys[0])
    h.add("trained", id="c1:1", session="c1")
    h.add("trained", content=shorter[1][1])
    h.add("held_out", content=shorter[1][3])  # the longest known version decides
    h.add("held_out", id="c3:1", session="c3")
    h.add("held_out", session="c4")
    for side in history.SIDES:
        h.add(side, id="c5:1", session="c5")
    h.add("trained", session="c3")
    got = child(tiny_tokenizer, [path], h, 2000)
    assert list(sides(got).values()) == ["held_out"] * 4 + ["train"] * 2
    # a text on both sides was trained; a longer text whose id says otherwise is on both, so it is left out
    h.add("trained", content=keys[0])
    h.add("trained", id="c2:1")
    got = child(tiny_tokenizer, [path], h, 2000)
    assert list(sides(got).values()) == ["train", "left_out", "held_out", "held_out", "train", "train"]
    assert got.report["total"]["refused"] == {OUT_MIXED: 1} and got.report["held_out"]["start"]["mixed_groups"] == 1


def test_a_group_goes_to_one_side_or_none(tmp_path, tiny_tokenizer):
    work = [make_re_sample(f"s1-k-{i}", turns=1 + k) for i in range(3) for k in range(3)]
    for i, row in enumerate(work):
        row["meta"] = {"task": row["meta"]["task"], "conversation": f"s{i}"}
    path = write_jsonl(tmp_path / "a.jsonl", work)
    h = History()
    h.add("trained", task="s1-k-0")
    h.add("held_out", task="s1-k-1")
    h.add("held_out", content=rows.content_keys(work[6]["messages"], work[6]["tools"])[0])
    h.add("trained", content=rows.content_keys(work[7]["messages"], work[7]["tools"])[0])
    got = child(tiny_tokenizer, [path], h, 4000, every=0)
    assert list(sides(got).values()) == ["train"] * 3 + ["held_out"] * 3 + ["left_out"] * 3
    info = got.report["held_out"]
    assert info["tasks"] == ["s1-k-1"] and (info["groups"], info["groups_held_out"], info["groups_auto"]) == (3, 1, 0)
    # held-out ids name new groups only: what was trained stays in training and is reported
    got = child(tiny_tokenizer, [path], h, 4000, ids=["s1-k-0", "nothing"])
    assert list(sides(got).values())[:3] == ["train"] * 3
    info = got.report["held_out"]
    assert info["start"]["ids_trained"] == ["s1-k-0"] and info["ids_unmatched"] == ["nothing"]
    got = child(tiny_tokenizer, [path], History(), 4000, ids=["s1-k-0"])
    assert list(sides(got).values()) == ["held_out"] * 3 + ["train"] * 6


@pytest.mark.parametrize("stable", [False, True])
def test_without_anything_known_the_split_is_the_normal_one(tmp_path, tiny_tokenizer, stable):
    r = random.Random(4)
    lines = [long_talk(1 + k, f"c{i}", chat=f"c{i}", id=f"c{i}:{k}") for i in range(20) for k in range(r.randint(1, 3))]
    path = write_jsonl(tmp_path / "a.jsonl", lines)
    for every in (0, 1, 3, 500):
        a = child(tiny_tokenizer, [path], None, 2000, every=every, stable=stable)
        b = child(tiny_tokenizer, [path], History(), 2000, every=every, stable=stable)
        assert (a.train, a.held_out, a.fingerprint, a.rows) == (b.train, b.held_out, b.fingerprint, b.rows)
        assert bool(a.held_out) == bool(every) and a.train
        # every new row can be held out when trained ones are left to train; none has to be when held-out ones are there
        more = write_jsonl(tmp_path / "b.jsonl", [*lines, long_talk(2, "new", chat="n", id="n:1")])
        c = child(tiny_tokenizer, [more], one_side(a, "trained"), 2000, every=every, stable=stable)
        assert len(c.held_out) == bool(every) and len(c.train) == len(lines) + 1 - len(c.held_out)
        if every == 500:
            c = child(tiny_tokenizer, [more], one_side(a, "held_out"), 2000, every=every, stable=stable)
            assert len(c.train) == 1 and len(c.held_out) == len(lines)


def test_only_new_rows_leaves_out_every_trained_sample(tmp_path, tiny_tokenizer):
    old = write_jsonl(tmp_path / "old.jsonl", [long_talk(12, f"s{i}") for i in range(8)])
    grown = [long_talk(16 if i < 6 else 12, f"s{i}") for i in range(8)] + [long_talk(12, "new")]
    new = write_jsonl(tmp_path / "new.jsonl", grown)
    first = child(tiny_tokenizer, [old], None, 300, mode="parts", every=4)
    assert sum(s.cut == LATER_PART for s in first.train) > 6
    h = note(first)
    every, only = (child(tiny_tokenizer, [new], h, 300, new=x, mode="parts", every=4) for x in (False, True))
    then = {s.input_ids for s in first.train}
    assert only.held_out == every.held_out and then & {s.input_ids for s in every.train}
    assert only.train == [s for s in every.train if s.input_ids not in then]
    trained = [i for i, r in enumerate(first.rows["rows"]) if r[7] == "train"]
    side = list(sides(only).values())
    for i in trained:
        assert side[i] == ("train" if i < 6 else "trained_before")  # only its new later parts
    n = only.report["held_out"]["start"]
    gone = sum(i >= 6 for i in trained)
    assert only.report["total"]["refused"] == ({OUT_TRAINED: gone} if gone else {})
    assert n["trained_before"] == gone and n["samples_left_out"] > 0 and n["data"] == "new"
    check_counts(only.report)
    # the same rows again: nothing is new; a row whose text was trained is not new under another limit either
    for limit in (300, 700):
        none = child(tiny_tokenizer, [old], h, limit, new=True, mode="parts", every=4)
        assert not none.train and set(sides(none).values()) == {"trained_before", "held_out"}


def test_a_later_part_that_was_held_out_is_not_trained(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "a.jsonl", [long_talk(12, "a"), long_talk(2, "b")])
    plain = child(tiny_tokenizer, [path], None, 300, mode="parts")
    later = [s for s in plain.train if s.cut == LATER_PART]
    h = History()
    h.add("held_out", tokens=tokens_key(later[0].input_ids))
    got = child(tiny_tokenizer, [path], h, 300, mode="parts")
    assert len(later) > 1 and got.train == [s for s in plain.train if s != later[0]]
    assert got.report["held_out"]["start"]["samples_left_out"] == 1


def test_the_fingerprints_of_continued_runs_stay_as_they_were_released(tmp_path, fixed_tokenizer):  # noqa: F811
    paths = fixed_sources(tmp_path)
    plain = child(fixed_tokenizer, paths, None, 500, every=3)
    h = History()  # a third of the rows each: trained, held out, never seen
    for i, r in enumerate(plain.rows["rows"]):
        if i % 3 < 2:
            h.add(history.SIDES[i % 3], content=r[2], id=r[4], session=r[5])
    got = {}
    for stable in (False, True):
        for new in (False, True):
            build = child(fixed_tokenizer, paths, h, 500, new=new, every=3, stable=stable, mode="parts")
            assert build.train and build.held_out
            got[("stable-" if stable else "") + ("new" if new else "all")] = build.fingerprint
    assert got == PINNED


# ------------------------------------------------------------------------------------------------ reading a run
def test_a_run_without_a_list_of_its_data_is_known_whole_or_not_at_all(tmp_path, tiny_tokenizer):
    rows_ = [long_talk(3, f"s{i}") for i in range(8)]
    path = write_jsonl(tmp_path / "a.jsonl", rows_)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Some words to read. " * 30, encoding="utf-8")
    job = tmp_path / "job"
    got = child(tiny_tokenizer, [path, docs], None, 2000, every=4, cache_dir=job / cache.CACHE_DIR)
    cfg = config_of([path, docs], 2000, every=4).data

    def read(tok=lambda: tiny_tokenizer):
        return of_run(job, got.fingerprint, cfg, name="a", step=1, tokenizer=tok)[0]

    want = read().sides
    assert read(None).sides == want  # (the rows are in the data cache)
    older_cache(job)
    no_task = sum(r[7] == "train" and r[6] is None for r in got.rows["rows"])
    assert read().sides == want and no_task and read().runs == [
        {"name": "a", "step": 1, "how": "sources", "rows": 9, "tokens": True, "no_task": no_task}]
    with pytest.raises(HistoryUnknown, match="samples are not in its data files any more"):
        read(None)  # the document cannot be found without the tokenizer
    # a line moved, a row went on, the file is gone: not all of it is found, so it is not known
    for change in ([rows_[1], rows_[0], *rows_[2:]], [*rows_[:7], long_talk(4, "s7")], None):
        path.unlink() if change is None else write_jsonl(path, change)
        with pytest.raises(HistoryUnknown):
            read()
    # with the list the sources are not needed, and without its data cache only the tokens are missing
    rows.write(job, got)
    assert read(None).sides == want
    for x in (job / cache.CACHE_DIR).iterdir():
        x.unlink()
    left = read(None)
    assert left.runs[0]["tokens"] is False and left.sides["trained"]["content"] == want["trained"]["content"]
    assert not left.sides["trained"]["tokens"] and left.digest != History(want).digest
    (job / rows.FILE).unlink()
    with pytest.raises(HistoryUnknown, match="no list of its data"):
        read()


def test_the_history_is_part_of_the_cache_key(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "a.jsonl", [long_talk(2, f"s{i}") for i in range(4)])
    h = History(runs=[{"name": "a"}])
    h.add("trained", content="x")
    other = History(runs=[{"name": "b"}])
    other.add("trained", content="x")
    assert h.digest == other.digest  # (a renamed run is the same history)
    keys = set()
    for start in ((None, False), (History(), False), (h, False), (h, True), (other, True)):
        got = child(tiny_tokenizer, [path], start[0], 2000, start[1], cache_dir=tmp_path / "cache")
        keys.add(got.report["cache_key"])
        assert got.history is start[0]
    assert len(keys) == 4 and got.report["cache"] == "hit"
    for bad in (None, {}, {**h.to_dict(), "version": 2}, {**h.to_dict(), "trained": 1}):
        with pytest.raises((ValueError, KeyError, TypeError)):
            History.from_dict(bad)
