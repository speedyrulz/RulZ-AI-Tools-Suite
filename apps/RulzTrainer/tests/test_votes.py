"""Blind-compare votes: the file, the tally (blind only, latest per comparison) and the scorer agreement."""
import json
import re
import sys
from pathlib import Path

import pytest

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


# ---- Both bad ("bad")

def test_both_bad_is_a_loss_for_both_and_counts_in_bad(tmp_path):
    assert "bad" in V.WINNERS
    rec(tmp_path, A, B, "bad")
    t = V.tally(V.load(tmp_path))
    for it in (A, B):
        r = t[V.item_key(it)]
        assert (r["wins"], r["losses"], r["ties"], r["bad"]) == (0, 1, 0, 1)
    rec(tmp_path, A, B, "a", seed=1)
    t = V.tally(V.load(tmp_path))
    assert (t[V.item_key(A)]["wins"], t[V.item_key(A)]["losses"], t[V.item_key(A)]["bad"]) == (1, 1, 1)
    assert (t[V.item_key(B)]["wins"], t[V.item_key(B)]["losses"], t[V.item_key(B)]["bad"]) == (0, 2, 1)


def test_every_row_has_a_bad_count_of_zero_by_default(tmp_path):
    rec(tmp_path, A, B, "a")
    rec(tmp_path, A, B, "tie", seed=1)
    for r in V.tally(V.load(tmp_path)).values():
        assert r["bad"] == 0


def test_a_later_both_bad_replaces_an_earlier_vote_and_the_other_way_round(tmp_path):
    rec(tmp_path, A, B, "a")
    rec(tmp_path, B, A, "bad")  # sides swapped: the same comparison
    t = V.tally(V.load(tmp_path))
    assert (t[V.item_key(A)]["wins"], t[V.item_key(A)]["losses"], t[V.item_key(A)]["bad"]) == (0, 1, 1)
    rec(tmp_path, A, B, "b")
    t = V.tally(V.load(tmp_path))
    assert (t[V.item_key(B)]["wins"], t[V.item_key(B)]["bad"]) == (1, 0)
    assert len(V.latest_blind(V.load(tmp_path))) == 1


def test_agreement_skips_both_bad_like_a_tie():
    vs = [_vote_seed(0, "bad", {"face": 70}, {"face": 50}), _vote_seed(1, "a", {"face": 70}, {"face": 50})]
    assert V.agreement(vs)["face"] == {"n": 1, "agree": 1, "share": 1.0}


def test_an_unblind_both_bad_is_not_counted():
    vs = [_vote("bad", {"face": 1}, {"face": 2}, blind=False)]
    assert V.tally(vs) == {} and V.latest_blind(vs) == []


# ---- the file is never replaced when it cannot be read

def test_only_a_missing_file_is_empty(tmp_path):
    assert V.load_strict(tmp_path) == []
    assert V.load_strict(tmp_path / "nowhere") == []
    assert V.moved_aside(tmp_path) is None


def test_an_old_file_is_read_unchanged(tmp_path):
    old = [{"a": A, "b": B, "probe": "face", "seed": 0, "winner": "a", "blind": True, "time": 1.0}]
    (tmp_path / "_votes.json").write_text(json.dumps(old), encoding="utf-8")
    assert V.load_strict(tmp_path) == old and V.load(tmp_path) == old


def test_an_unreadable_file_is_moved_aside_by_record_and_the_new_vote_starts_a_new_file(tmp_path):
    (tmp_path / "_votes.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(V.VotesUnreadable) as e:
        V.load_strict(tmp_path)
    assert e.value.corrupt is True and V.load(tmp_path) == []  # (the lenient load stays lenient)
    assert (tmp_path / "_votes.json").read_text(encoding="utf-8") == "{not json"  # reading changes nothing
    vote, kept = V.record_ex(A, B, "face", 0, "bad", True, root=tmp_path)
    assert kept is not None and kept.parent == tmp_path
    assert re.fullmatch(r"_votes\.unreadable-\d{8}-\d{6}(-\d+)?\.json", kept.name)
    assert kept.read_text(encoding="utf-8") == "{not json"  # the damaged file is kept as it was
    assert V.load_strict(tmp_path) == [vote]
    assert V.moved_aside(tmp_path) == kept.name
    assert not list(tmp_path.glob("*.tmp"))


def test_a_file_that_is_not_a_list_is_moved_aside_by_clear_and_a_second_one_gets_its_own_name(tmp_path):
    (tmp_path / "_votes.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    n, kept = V.clear_ex(tmp_path)
    assert n == 0 and kept is not None and json.loads(kept.read_text(encoding="utf-8")) == {"a": 1}
    assert V.load_strict(tmp_path) == []
    (tmp_path / "_votes.json").write_text("[1,", encoding="utf-8")
    _, kept2 = V.record_ex(A, B, "face", 0, "a", True, root=tmp_path)
    assert kept2 is not None and kept2 != kept and kept2.is_file() and kept.is_file()


def test_the_plain_record_and_clear_still_work_on_an_unreadable_file(tmp_path):
    (tmp_path / "_votes.json").write_text("garbage", encoding="utf-8")
    assert V.record(A, B, "face", 0, "a", True, root=tmp_path)["winner"] == "a"
    assert len(V.load(tmp_path)) == 1 and len(list(tmp_path.glob("_votes.unreadable-*.json"))) == 1
    (tmp_path / "_votes.json").write_text("garbage", encoding="utf-8")
    assert V.clear(tmp_path) == 0


def test_a_moved_aside_file_is_not_a_run_record(tmp_path):
    from rulztrainer import history

    (tmp_path / "_votes.json").write_text("{", encoding="utf-8")
    V.record(A, B, "face", 0, "a", True, root=tmp_path)
    assert history.list_runs(tmp_path) == []


def test_a_locked_file_is_read_again_and_never_moved(tmp_path, monkeypatch):
    path = tmp_path / "_votes.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    monkeypatch.setattr(V.time, "sleep", lambda s: None)
    real = Path.read_text
    calls = {"n": 0}

    def flaky(self, *a, **k):
        if self.name == "_votes.json":
            calls["n"] += 1
            if calls["n"] <= 2:
                raise PermissionError("held by another reader")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", flaky)
    assert V.load_strict(tmp_path) == [] and calls["n"] == 3  # two refusals, then the read
    calls["n"] = -100  # (always refused from here on)

    def locked(self, *a, **k):
        if self.name == "_votes.json":
            raise PermissionError("held by another reader")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(V.VotesUnreadable) as e:
        V.load_strict(tmp_path)
    assert e.value.corrupt is False
    assert V.load(tmp_path) == []  # the lenient one stays lenient
    with pytest.raises(V.VotesUnreadable):  # a locked file is neither moved nor replaced
        V.record(A, B, "face", 0, "a", True, root=tmp_path)
    with pytest.raises(V.VotesUnreadable):
        V.clear(tmp_path)
    monkeypatch.setattr(Path, "read_text", real)
    assert path.read_text(encoding="utf-8") == "[]" and not list(tmp_path.glob("_votes.unreadable-*"))


def test_writes_refuse_when_the_lock_was_not_really_taken_and_the_queue_lock_still_goes_on(tmp_path, monkeypatch):
    from rulztrainer import train_queue

    path = tmp_path / "_votes.json"
    path.write_text(json.dumps([]), encoding="utf-8")

    def no_lock(f):
        raise OSError("cannot lock")

    monkeypatch.setattr(train_queue, "_lock_file", no_lock)
    with pytest.raises(V.VotesBusy) as e:
        V.record_ex(A, B, "face", 0, "a", True, root=tmp_path)
    assert str(e.value) == "Your votes file is busy; nothing was saved." and e.value.corrupt is False
    with pytest.raises(V.VotesBusy):
        V.clear_ex(tmp_path)
    assert path.read_text(encoding="utf-8") == "[]" and not list(tmp_path.glob("_votes.unreadable-*"))
    # a corrupt file is not moved aside either while the lock is missing
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(V.VotesBusy):
        V.record_ex(A, B, "face", 0, "a", True, root=tmp_path)
    assert path.read_text(encoding="utf-8") == "{broken" and not list(tmp_path.glob("_votes.unreadable-*"))
    # the lock was released by the refusal: a strict lock that fails does not stay held
    lock = V._lock(tmp_path)
    assert lock.depth == 0
    # the queue's own lock (the default) still goes on without the OS lock, as before
    q = train_queue.QueueLock(tmp_path / "q.lock")
    with q:
        assert q.file is None and q.depth == 1
    assert q.depth == 0
