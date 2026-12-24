"""data.held_out.stable: the held-out split by chat, session, document and content instead of by line, so a chat is on
one side and stays there when a newer export has more chats in another order."""
from __future__ import annotations

import random

import pytest

from conftest import make_re_sample, write_jsonl
from rulzllm.data import DatasetBuild, heldout
from rulzllm.data.cutting import LATER_PART
from test_data_duplicates import build, fixed_sources, fixed_tokenizer, mixed_sources, talk  # noqa: F401
from test_data_parts import WORDS, check_counts, exported

# The data of runs people have: the naming and linking of the groups are frozen. Never update these pins.
PINNED = {
    "stable": "3d4f514999657743bc49429d072e98bed94527bed935687970d968fb64953ba0",
    "stable-drop": "a94775ed0688d9e792d3e0f6b211f2ca7a6b129f049e2e474db0f0c6e8945d12",
    "stable-drop-parts": "38fea88e8b4b099cfffbddc578237c95f9cc05bb39c99328df13b2eb5e78f9cd",
}


def side_of(got: DatasetBuild) -> dict[str, set]:
    """{content: the sides it stands on}."""
    out: dict[str, set] = {}
    for r in got.rows["rows"]:
        out.setdefault(r[2], set()).add(r[7])
    return out


def held(got):
    return {c for c, s in side_of(got).items() if "held_out" in s}


def chats(seed, n, prefix="c"):
    r = random.Random(seed)
    return [[talk_row(f"{prefix}{seed}-{i}", k) for k in range(r.randint(1, 6))] for i in range(n)]


def talk_row(chat, k):
    messages = [m for j in range(k + 1) for m in talk(f"{chat} q{j}", f"answer {j} of {chat}")["messages"]]
    return {"messages": messages, "tools": [], "meta": {"id": f"{chat}:m{k}", "chat": chat}}


@pytest.mark.parametrize("mode", ["cut", "parts"])
@pytest.mark.parametrize("seed", range(5))
def test_a_session_and_a_text_are_on_one_side(tmp_path, tiny_tokenizer, seed, mode):
    paths = mixed_sources(tmp_path, seed)
    paths.append(write_jsonl(tmp_path / "more.jsonl", [x for c in chats(seed, 9) for x in c]))
    for limit in (500, 1100):
        found = {}
        for rule, where in (("keep", paths), ("drop", paths), ("reversed", paths[::-1])):
            got = found[rule] = build(tiny_tokenizer, where, limit, "drop" if rule == "drop" else "keep", mode, 3,
                                      stable=True)
            assert got.train and got.held_out and all(len(s) == 1 for s in side_of(got).values())
            assert got.report["duplicates"]["split_chats"] == 0
            unseen = {s.input_ids for s in got.held_out}
            assert not any(s.input_ids in unseen for s in got.train)
            info = got.report["held_out"]
            assert info["by_chat"] is True and 0 < info["groups_auto"] <= info["groups_held_out"] < info["groups"]
            check_counts(got.report)
        assert held(found["keep"]) == held(found["drop"]) == held(found["reversed"])


def test_a_newer_export_moves_nothing(tmp_path, tiny_tokenizer):
    moved = {True: 0, False: 0}
    for seed in range(4):
        old = chats(seed, 40)
        new = old + chats(seed, 9, "n")
        lines = [x for c in new for x in c]
        random.Random(seed).shuffle(lines)
        (tmp_path / str(seed)).mkdir()
        for stable in (True, False):
            a = build(tiny_tokenizer, [write_jsonl(tmp_path / "train.jsonl", [x for c in old for x in c])], 2000,
                      every=8, stable=stable)
            b = build(tiny_tokenizer, [write_jsonl(tmp_path / str(seed) / "export.jsonl", lines)], 2000, every=8,
                      stable=stable)
            then, now = side_of(a), side_of(b)
            assert then.keys() < now.keys() and held(a)
            moved[stable] += sum(now[c] != s for c, s in then.items())
    assert moved[True] == 0 < moved[False]


def test_the_split_of_before_is_the_default_and_the_report_says_what_it_does(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "chats.jsonl", [x for c in chats(1, 20) for x in c])
    line = build(tiny_tokenizer, [path], 2000, every=4)
    assert line.report["duplicates"]["split_chats"] > 2 and "by_chat" not in line.report["held_out"]
    assert build(tiny_tokenizer, [path], 2000, every=4, stable=True).report["duplicates"]["split_chats"] == 0


def test_a_task_is_found_through_the_session(tmp_path, tiny_tokenizer):
    """The Reverse Engineering export of a practice session has the task id, the chat export of it does not."""
    work = [make_re_sample(f"s1-k-{i}", turns=1) for i in range(5)]
    for i, row in enumerate(work):
        row["meta"] = {"conversation": f"s{i}", "task": f"s1-k-{i % 4}"}
    chat = [talk(f"About {i}?", f"Yes, {i}.", chat=f"s{i}", id=f"s{i}:m") for i in range(5)]
    path = write_jsonl(tmp_path / "a.jsonl", [*chat, *work])
    got = build(tiny_tokenizer, [path], 4000, ids=["s1-k-0"], stable=True)
    assert [r[0:2] + r[5:] for r in got.rows["rows"] if r[7] == "held_out"] == \
        [[0, i, s, t, "held_out"] for i, s, t in ((1, "s0", None), (5, "s4", None), (6, "s0", "s1-k-0"),
                                                  (10, "s4", "s1-k-0"))]
    info = got.report["held_out"]
    assert info["tasks"] == ["s1-k-0"] and info["groups"] == 4 and info["groups_held_out"] == 1
    assert info["ids_unmatched"] == [] and "copies_held_out" not in info
    # one session under two tasks (two PCs can give an API session the same id): on one side
    other = {**work[4], "messages": work[4]["messages"][:2] + work[4]["messages"][-1:]}
    path = write_jsonl(tmp_path / "b.jsonl", [*work[:4], {**other, "meta": {"conversation": "s1", "task": "z"}}])
    got = build(tiny_tokenizer, [path], 4000, ids=["z"], stable=True)
    assert [r[1] for r in got.rows["rows"] if r[7] == "held_out"] == [2, 5]
    # tasks and documents keep the names they have without the switch, so the hash picks the same ones
    entry = [SimpleEntry(at=1, content="x", task="t"), SimpleEntry(at="docs/a.txt", content="y")]
    assert heldout.chat_groups(entry) == [heldout.group_key("s", "t"), heldout.group_key("s", None, "docs/a.txt")]


class SimpleEntry:
    def __init__(self, at, content, task=None, session=None):
        self.at, self.content, self.task, self.session = at, content, task, session


def test_an_id_holds_out_its_whole_chat_and_what_repeats_it(tmp_path, tiny_tokenizer):
    branch = [{**x, "meta": {"chat": "b", "id": f"b:{i}"}} for i, x in enumerate(chats(3, 1)[0][:1])]
    rows = [x for c in chats(3, 4) for x in c] + branch + [talk("other", "end", chat="b", id="b:9")]
    path = write_jsonl(tmp_path / "a.jsonl", rows)
    every = build(tiny_tokenizer, [path], 2000)
    first = [r[1] for r in every.rows["rows"] if r[5] == "c3-0"]
    for sample in (every.train[first[-1] - 1], every.train[-1]):  # of the chat; of the branch that repeats its start
        got = build(tiny_tokenizer, [path], 2000, ids=[sample.sample_id], stable=True)
        assert {r[5] for r in got.rows["rows"] if r[7] == "held_out"} == {"c3-0", "b"}
        info = got.report["held_out"]
        assert (info["groups_held_out"], info["groups_auto"]) == (2, 0)
        assert 0 < info["copies_held_out"] < len(got.held_out)


def test_later_parts_follow_their_chat(tmp_path, tiny_tokenizer):
    path = write_jsonl(tmp_path / "chats.jsonl", exported(5, 14))
    cut, parts = (build(tiny_tokenizer, [path], 600, mode=mode, every=3, stable=True) for mode in ("cut", "parts"))
    assert parts.held_out == cut.held_out and parts.report["held_out"] == cut.report["held_out"]
    assert [s for s in parts.train if s.cut != LATER_PART] == cut.train and len(parts.train) > len(cut.train)
    out = {r[1] for r in parts.rows["rows"] if r[7] == "held_out"}
    assert {(line - 1) // 14 for line in out} and len(out) % 14 == 0


@pytest.mark.parametrize("rule", ["keep", "drop"])
def test_something_always_stays_for_training(tmp_path, tiny_tokenizer, rule):
    def got(name, rows, **kw):
        return build(tiny_tokenizer, [write_jsonl(tmp_path / f"{name}.jsonl", rows)], 2000, rule, stable=True, **kw)

    one_chat = got("one", chats(5, 1)[0] + chats(5, 1)[0], every=2)
    assert one_chat.train and not one_chat.held_out and one_chat.report["held_out"]["groups"] == 1
    # two sets of linked chats: one of them stays whole
    a, b = ([talk(x, "yes", chat=f"{x}{i}", id="1") for i in range(5)] for x in "ab")
    for every in (1, 2, 3):
        two = got("two", a + b, every=every)
        assert {s for v in side_of(two).values() for s in v} == {"train", "held_out"}
        assert all(len(v) == 1 for v in side_of(two).values())
    # what is all linked is not split: a chat and its duplicate or its branch, or rows that are all alike
    twin, branch = chats(5, 3)[-1], chats(6, 1)[0]
    twin = twin + [{**x, "meta": {"chat": "twin", "id": f"twin:{i}"}} for i, x in enumerate(twin)]
    branch = branch + [{**branch[0], "meta": {"chat": "b", "id": "b:0"}}, talk("other", "end", chat="b", id="b:1")]
    for name, rows in (("alike", a), ("twin", twin), ("branch", branch)):
        for every in (0, 1, 2, 8):
            linked = got(name, rows, every=every)
            assert linked.train and not linked.held_out and linked.report["held_out"]["groups_auto"] == 0
    # ids can still split it: what they name is held out, and no other sample with the same tokens is trained
    whole = got("branch", branch, every=0)
    part = got("branch", branch, every=0, ids=[(whole.train[-1]).sample_id])
    assert part.train and {r[5] for r in part.rows["rows"] if r[7] == "held_out"} >= {"b"}
    assert not {s.input_ids for s in part.held_out} & {s.input_ids for s in part.train}


def test_linked_chats_are_one_unit_of_the_pick(tmp_path, tiny_tokenizer):
    """Forty chats that open with the same row are held out 1 time in 8, not nearly always."""
    out = 0
    for seed in range(24):
        same = [{**talk("hello", "hi"), "meta": {"chat": f"h{seed}-{i}", "id": f"h{seed}-{i}:0"}} for i in range(40)]
        path = write_jsonl(tmp_path / f"{seed}.jsonl", same + [x for c in chats(seed, 30) for x in c])
        got = build(tiny_tokenizer, [path], 2000, every=8, stable=True)
        sides = {r[7] for r in got.rows["rows"] if str(r[5]).startswith("h")}
        assert len(sides) == 1 and got.held_out
        out += sides == {"held_out"}
    assert out <= 8


def test_the_report_says_when_nothing_could_be_kept_apart(tmp_path, tiny_tokenizer):
    one = [talk_row("solo", k) for k in range(30)]
    for rows, linked in ((one, True), (one + chats(1, 1)[0], False)):
        path = write_jsonl(tmp_path / f"{linked}.jsonl", rows)
        found = build(tiny_tokenizer, [path], 4000, every=8).report["duplicates"]
        assert found["split_chats"] and found["all_linked"] is linked
        assert "all_linked" not in build(tiny_tokenizer, [path], 4000, every=8, stable=True).report["duplicates"]


def test_documents_that_share_text_stay_together(tmp_path, tiny_tokenizer):
    docs = tmp_path / "docs"
    docs.mkdir()
    r = random.Random(4)
    for i in range(12):
        body = " ".join(r.choice(WORDS.split()) for _ in range(120))
        (docs / f"{i:02d}-v1.txt").write_text(body, encoding="utf-8")
        (docs / f"{i:02d}-v2.txt").write_text(body + f" Then came part two of {i}. " * 9, encoding="utf-8")
    got = build(tiny_tokenizer, [docs], every=4, stable=True)
    names = {r[7]: {x[1][5:7] for x in got.rows["rows"] if x[7] == r[7]} for r in got.rows["rows"]}
    assert names["held_out"] and not names["held_out"] & names["train"]
    unseen = {s.input_ids for s in got.held_out}
    assert not any(s.input_ids in unseen for s in got.train)


@pytest.mark.parametrize("case", PINNED)
def test_the_groups_stay_as_they_were_released(tmp_path, fixed_tokenizer, case):  # noqa: F811
    """Runs made with the switch resume only while the split comes out the same."""
    got = build(fixed_tokenizer, fixed_sources(tmp_path), 700, "drop" if "drop" in case else "keep",
                "parts" if "parts" in case else "cut", 2, stable=True)
    info, side = got.report["held_out"], {r[5] or r[1]: r[7] for r in got.rows["rows"]}
    # each kind of link holds out a group that the hash alone does not: the same rows, the same sample, a shared window
    for a, b in (("chat:c2", "chat:c2b"), ("chat:L1c", "chat:L1"), ("doc:docs/d5.txt", "doc:docs/d0.txt")):
        assert heldout.key_hash(a) % 2 == 0 != heldout.key_hash(b) % 2
        assert side[a.split(":")[1]] == side[b.split(":")[1]] == "held_out"
    assert info["copies_held_out"] and info["groups_auto"] < info["groups_held_out"] and "train" in side.values()
    assert info["tasks"] and side["s1"] == "held_out"  # (its chat row has no task id: found through the session)
    assert {r[7] for r in got.rows["rows"] if r[5] == "s1"} == {"held_out"}
    assert got.fingerprint == PINNED[case]
