"""Blind-compare votes: the file, the tally (blind only, latest per comparison) and the scorer agreement."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import votes as V  # noqa: E402

A = V.probe_item("run-a", 1000)
B = V.probe_item("run-b", 2000)
C = V.test_item("t1", "lora1", 0.8)


def rec(root, a, b, winner, blind=True, prompt="face", seed=0, scores=None):
    return V.record(a, b, prompt, seed, winner, blind, scores, root=root)


def test_items_and_key_are_stable():
    assert V.item_key({"step": 1, "run": "x", "kind": "probe"}) == V.item_key(V.probe_item("x", 1))
    assert V.test_item("t", "c", 1)["strength"] == 1.0
    assert V.item_key(A) != V.item_key(B)


def test_record_load_round_trip(tmp_path):
    assert V.load(tmp_path) == []
    v = rec(tmp_path, A, B, "a", scores={"a": {"face": 70, "body": None}, "b": {"face": 60, "combined": 50.5}})
    assert (tmp_path / "_votes.json").is_file()
    got = V.load(tmp_path)
    assert got == [v] and got[0]["winner"] == "a" and got[0]["blind"] is True and got[0]["time"] > 0
    assert got[0]["scores"] == {"a": {"face": 70.0}, "b": {"face": 60.0, "combined": 50.5}}
    rec(tmp_path, B, C, "tie", blind=False)
    assert len(V.load(tmp_path)) == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_record_refuses_a_bad_winner(tmp_path):
    try:
        rec(tmp_path, A, B, "x")
    except ValueError:
        pass
    else:
        raise AssertionError("a bad winner was accepted")
    assert V.load(tmp_path) == []


def test_a_broken_file_reads_as_empty(tmp_path):
    (tmp_path / "_votes.json").write_text("{not json", encoding="utf-8")
    assert V.load(tmp_path) == []
    (tmp_path / "_votes.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert V.load(tmp_path) == []
    rec(tmp_path, A, B, "b")  # a broken file is replaced by the next vote
    assert len(V.load(tmp_path)) == 1


def test_clear(tmp_path):
    rec(tmp_path, A, B, "a")
    assert V.clear(tmp_path) == 1
    assert V.load(tmp_path) == []


def test_tally_counts_blind_votes_only(tmp_path):
    rec(tmp_path, A, B, "a", blind=False)
    assert V.tally(V.load(tmp_path)) == {}
    rec(tmp_path, A, B, "a", seed=1)
    t = V.tally(V.load(tmp_path))
    ka, kb = V.item_key(A), V.item_key(B)
    assert (t[ka]["wins"], t[ka]["losses"], t[ka]["ties"]) == (1, 0, 0)
    assert (t[kb]["wins"], t[kb]["losses"], t[kb]["ties"]) == (0, 1, 0)
    assert t[ka]["item"] == A


def test_tally_keeps_the_latest_vote_per_comparison_whichever_side(tmp_path):
    rec(tmp_path, A, B, "a")  # A wins ...
    rec(tmp_path, B, A, "a")  # ... then, with the sides swapped, B wins the same comparison: replaces it
    t = V.tally(V.load(tmp_path))
    assert t[V.item_key(B)]["wins"] == 1 and t[V.item_key(A)]["wins"] == 0 and t[V.item_key(A)]["losses"] == 1
    rec(tmp_path, A, B, "a", seed=7)  # another seed is another comparison
    rec(tmp_path, A, B, "a", prompt="body")  # so is another probe
    t = V.tally(V.load(tmp_path))
    assert t[V.item_key(A)]["wins"] == 2 and t[V.item_key(B)]["wins"] == 1


def test_a_tie_counts_for_both_sides(tmp_path):
    rec(tmp_path, A, B, "tie")
    t = V.tally(V.load(tmp_path))
    for it in (A, B):
        r = t[V.item_key(it)]
        assert (r["wins"], r["losses"], r["ties"]) == (0, 0, 1)


def test_tally_skips_malformed_votes():
    good = {"a": A, "b": B, "probe": "face", "seed": 0, "winner": "a", "blind": True}
    bad = [{"a": A, "probe": "face", "winner": "a", "blind": True}, {"winner": "a", "blind": True},
           {**good, "winner": "zzz"}, {**good, "blind": "yes"}]
    t = V.tally(bad + [good])
    assert t[V.item_key(A)]["wins"] == 1


def _vote(winner, sa, sb, blind=True):
    return {"a": A, "b": B, "probe": "face", "seed": 0, "winner": winner, "blind": blind,
            "scores": {"a": sa, "b": sb}}


def _vote_seed(seed, winner, sa, sb, blind=True):
    return {**_vote(winner, sa, sb, blind), "seed": seed}


def test_agreement_agree_and_disagree():
    vs = [_vote_seed(0, "a", {"face": 70, "combined": 60}, {"face": 50, "combined": 65}),  # face agrees, combined not
          _vote_seed(1, "b", {"face": 70, "combined": 60}, {"face": 80, "combined": 55})]  # face agrees, combined not
    ag = V.agreement(vs)
    assert ag["face"] == {"n": 2, "agree": 2, "share": 1.0}
    assert ag["combined"] == {"n": 2, "agree": 0, "share": 0.0}
    assert ag["body"] == {"n": 0, "agree": 0, "share": None}


def test_agreement_skips_ties_scorer_ties_missing_scores_and_unblind():
    vs = [_vote_seed(0, "tie", {"face": 70}, {"face": 50}),  # your tie: not compared
          _vote_seed(1, "a", {"face": 60}, {"face": 60}),  # the scorer tied: not counted
          _vote_seed(2, "a", {"face": 60}, {}),  # one side has no face score
          _vote_seed(3, "a", {"face": 60, "body": 1}, {"face": 40}),  # body missing on one side, face counts
          _vote_seed(4, "a", {"face": 90}, {"face": 10}, blind=False),  # not blind
          {"a": A, "b": B, "probe": "face", "seed": 5, "winner": "a", "blind": True}]  # no scores at all
    ag = V.agreement(vs)
    assert ag["face"] == {"n": 1, "agree": 1, "share": 1.0}
    assert ag["body"]["n"] == 0


def test_agreement_uses_the_latest_vote_only():
    vs = [_vote("a", {"gold": 1}, {"gold": 2}), _vote("b", {"gold": 1}, {"gold": 2})]
    assert V.agreement(vs)["gold"] == {"n": 1, "agree": 1, "share": 1.0}
