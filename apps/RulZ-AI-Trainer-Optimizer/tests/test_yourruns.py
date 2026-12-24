import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rulz_optimizer import advisor, export, marks, yourruns
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.trainer_keys import DEFAULTS
from rulz_optimizer.yourruns import (COPYABLE, YOUR_RUN, apply_recipe, evidence, recipe, setting_line, subject_of)


def run(rid, combined=None, *, arch="krea2", trigger="elena", datasets=("nvrss_elena",), state="finished",
        race=False, started=1000.0, votes=(), face_model="buffalo_l", body_score="appearance", config=None,
        job=None, job_dir=None, alias=None):
    cfg = {"optimizer": "adamw", "learning_rate": 1e-4, "lora_rank": 16, "lora_alpha": 16.0, "network_type": "lora",
           "trigger_word": trigger, "face_model": face_model, "body_score": body_score}
    if config is not None:
        cfg = config
    entry = {"id": rid, "job": job or rid, "job_dir": job_dir or f"C:/out/{rid}", "arch": arch, "state": state,
             "started": started, "step": 1000, "total": 1000, "race": race, "config": cfg, "trigger": trigger,
             "datasets": list(datasets),
             "best": None if combined is None else {"face": combined, "body": combined, "combined": combined,
                                                    "step": 500},
             "votes": [{"opponent": o, "result": r} for o, r in votes]}
    if alias:
        entry["alias"] = alias
    return entry


def hist(*runs):
    return {"ok": True, "history_dir": "x", "votes": True, "runs": list(runs)}


def ids(ev):
    return [r.id for r in ev.runs]


# ---- subject

def test_subject_of():
    assert subject_of("Elena", ["x"]) == "elena"
    assert subject_of("  ", ["Nvrss_Elena", "b"]) == "nvrss_elena"
    assert subject_of(None, []) == ""


def test_subject_normalised_the_same_on_both_sides():
    assert subject_of("Elena Smith", []) == subject_of("elenasmith", []) == subject_of("elena smith", []) == "elenasmith"
    assert subject_of("O'Brien", []) == subject_of("obrien", []) == "obrien"
    assert subject_of("Nvrss_Elena", []) == "nvrss_elena"  # the underscore stays
    assert subject_of("!!", ["--", "My Photos"]) == "myphotos"  # empty after cleaning: the next candidate
    assert subject_of("", ["???"]) == ""
    # a run whose trigger keeps the space matches the recommendation's cleaned trigger, and the other way round
    ev = evidence(hist(run("a", 70, trigger="Elena Smith"), run("b", 60, trigger="", datasets=("elena smith",))), {},
                  "krea2", "elenasmith")
    assert ids(ev) == ["a", "b"] and ev.other_subject == 0
    assert ids(evidence(hist(run("a", 70, trigger="o'brien")), {}, "krea2", "O'Brien")) == ["a"]


# ---- grouping

def test_group_by_model_subject_and_filters():
    h = hist(run("a", 70), run("b", 80, trigger="maria"), run("c", 90, arch="zimage"), run("d", 95, state="running"),
             run("e", 99, race=True), run("f"),  # f: nothing to go on
             run("g", 60, trigger="", datasets=("Elena",)))
    ev = evidence(h, {}, "krea2", "ELENA")
    assert ev.subject == "elena" and ids(ev) == ["a", "g", "f"]  # f has nothing to rank by: listed, last
    assert ev.other_subject == 1  # b; the zimage, running and race runs are not counted
    assert ev.best.id == "a"


def test_no_subject_known_compares_nothing():
    ev = evidence(hist(run("a", 70)), {}, "krea2", "")
    assert ev.runs == [] and ev.best is None and ev.other_subject == 1


def test_bad_history_answer():
    for h in (None, {}, {"ok": False, "message": "x"}, {"runs": [None, 3, {"id": ""}]}):
        ev = evidence(h, {}, "krea2", "elena")
        assert ev.runs == [] and ev.best is None and ev.reason == ""


# ---- ranking: mark > votes inside the group (n >= 2) > score

def test_mark_beats_votes_and_score():
    h = hist(run("a", 90, votes=[("b", "won"), ("c", "won")]), run("b", 50), run("c", 40))
    ev = evidence(h, {"b": {"mark": "ok"}, "c": "good"}, "krea2", "elena")
    assert ids(ev) == ["c", "b", "a"] and ev.best.id == "c" and ev.reason == "marked Good"


def test_votes_beat_score_only_with_two_comparisons():
    one_vote = hist(run("a", 60, votes=[("b", "won")]), run("b", 80, votes=[("a", "lost")]))
    assert evidence(one_vote, {}, "krea2", "elena").best.id == "b"  # one comparison: the score decides
    two = hist(run("a", 60, votes=[("b", "won"), ("b", "tie")]), run("b", 80, votes=[("a", "lost"), ("a", "tie")]))
    ev = evidence(two, {}, "krea2", "elena")
    assert ev.best.id == "a" and ev.best.wins == 1 and ev.best.ties == 1
    assert ev.reason == "won 1 of 2 blind comparisons (1 tied)"


def test_votes_only_against_the_same_group():
    h = hist(run("a", 60, votes=[("x", "won"), ("y", "won"), ("z", "won")]), run("b", 80),
             run("x", 70, trigger="maria"), run("y", 70, trigger="maria"))
    ev = evidence(h, {}, "krea2", "elena")
    a = next(r for r in ev.runs if r.id == "a")
    assert a.comparisons == 0 and ev.best.id == "b"


def test_both_bad_counts_as_a_loss():
    h = hist(run("a", 90, votes=[("b", "bad"), ("b", "bad")]), run("b", 50, votes=[("a", "bad"), ("a", "bad")]),
             run("c", 40))
    ev = evidence(h, {}, "krea2", "elena")
    assert next(r for r in ev.runs if r.id == "a").losses == 2
    assert ev.best.id == "c"  # a and b lost every comparison they had: below the unvoted run


def test_score_decides_and_reason_counts_the_scored_runs():
    ev = evidence(hist(run("a", 70.4), run("b", 78.2), run("c", 75)), {}, "krea2", "elena")
    assert ids(ev) == ["b", "c", "a"]
    assert ev.reason == "highest combined likeness (78) among 3 runs of this subject"
    assert evidence(hist(run("a", 70)), {}, "krea2", "elena").reason == "combined likeness 70"


def test_votes_named_only_when_they_lifted_the_run():
    # a 1-1 run ranks with the unvoted ones (neutral share), so its score decided: the reason says so
    h = hist(run("a", 80, votes=[("b", "won"), ("c", "lost")]), run("b", 60, votes=[("a", "lost")]),
             run("c", 50, votes=[("a", "won")]))
    ev = evidence(h, {}, "krea2", "elena")
    assert ev.best.id == "a" and ev.best.comparisons == 2
    assert ev.reason == "highest combined likeness (80) among 3 runs of this subject"
    # a run that lost both its comparisons can still be best by score; the reason does not cite the losses
    h = hist(run("a", 80, votes=[("b", "lost"), ("b", "lost")]), run("b", None, votes=[("a", "won")] * 2))
    ev = evidence(h, {}, "krea2", "elena")
    assert ev.best.id == "b" and ev.reason == "won 2 of 2 blind comparisons"
    ev = evidence(h, {"b": "bad"}, "krea2", "elena")
    assert ev.best.id == "a" and ev.reason == "combined likeness 80"
    # an even 1-1 with nothing else to go on
    h = hist(run("a", None, votes=[("b", "won"), ("b", "lost")]), run("b", None, votes=[("a", "lost"), ("a", "won")]))
    assert evidence(h, {}, "krea2", "elena").reason == "won 1 of 2 blind comparisons"


def test_face_only_and_face_body_runs_not_compared():
    face_only = run("f", 90)
    face_only["best"]["body"] = None
    h = hist(face_only, run("a", 60), run("b", 70))
    ev = evidence(h, {}, "krea2", "elena")
    assert ev.best.id == "b" and "scored the same way" in ev.reason
    # a marked run without a best point picks the sub-group most of its scored runs are in
    h = hist(face_only, run("a", 60), run("b", 70), run("m", None))
    ev = evidence(h, {"m": "ok"}, "krea2", "elena")
    assert [r.id for r in ev.runs][:3] == ["m", "b", "a"]


def test_unknown_subject_not_counted_as_other():
    h = hist(run("a", 70), run("n", 50, trigger="", datasets=()), run("m", 40, trigger="maria"))
    ev = evidence(h, {}, "krea2", "elena")
    assert ids(ev) == ["a"] and ev.other_subject == 1


def test_bad_never_best():
    ev = evidence(hist(run("a", 90), run("b", 10)), {"a": "bad", "b": "bad"}, "krea2", "elena")
    assert ev.best is None and ev.reason == "" and ids(ev) == ["a", "b"]
    ev = evidence(hist(run("a", 90), run("b", 10)), {"a": "bad"}, "krea2", "elena")
    assert ev.best.id == "b"


def test_two_good_marks_split_by_score():
    ev = evidence(hist(run("a", 70), run("b", 80), run("c", 95)), {"a": "good", "b": "good"}, "krea2", "elena")
    assert ev.best.id == "b"
    assert ev.reason == "marked Good, highest combined likeness (80) among 2 runs marked Good"


# ---- scoring sub-groups: never compared by score

def test_scoring_subgroups_not_compared():
    # the largest sub-group (two antelopev2 runs) is the one ranked by score; the higher buffalo run is not compared
    h = hist(run("a", 95), run("b", 60, face_model="antelopev2"), run("c", 70, face_model="antelopev2"))
    ev = evidence(h, {}, "krea2", "elena")
    assert ev.best.id == "c"
    assert ev.reason == "highest combined likeness (70) among 2 runs of this subject scored the same way"
    assert "95" not in ev.reason


def test_scoring_subgroup_of_the_marked_run():
    h = hist(run("a", 95), run("b", 60, face_model="antelopev2"), run("c", 70, face_model="antelopev2"),
             run("d", 50))
    ev = evidence(h, {"d": "ok"}, "krea2", "elena")
    assert ev.best.id == "d"
    second = [r.id for r in ev.runs][1]
    assert second == "a"  # ranked by score inside d's sub-group (buffalo); b and c come after, unscored


def test_missing_scoring_keys_mean_the_defaults():
    h = hist(run("a", 70, config={"lora_rank": 8}), run("b", 80))
    ev = evidence(h, {}, "krea2", "elena")
    assert ev.runs[0].scoring == ev.runs[1].scoring and ev.best.id == "b"


def test_bad_runs_do_not_choose_the_scoring_group():
    # (a) one unmarked buffalo_l run against two Bad antelopev2 runs: the Bad ones are not the largest group
    h = hist(run("a", 80), run("b", 50, face_model="antelopev2"), run("c", 40, face_model="antelopev2"))
    ev = evidence(h, {"b": "bad", "c": "bad"}, "krea2", "elena")
    assert ev.best is not None and ev.best.id == "a" and ev.reason == "combined likeness 80"


def test_one_vote_and_an_unscored_run_do_not_choose_the_scoring_group():
    # (b) a newer unscored antelopev2 run with one comparison must not take the group from the scored run
    h = hist(run("a", 80, votes=[("c", "won")], started=100.0),
             run("c", None, face_model="antelopev2", votes=[("a", "lost")], started=200.0))
    ev = evidence(h, {}, "krea2", "elena")
    assert ev.best is not None and ev.best.id == "a"


def test_a_losing_good_run_does_not_take_the_group_from_winning_good_runs():
    # (c) three Good runs: x lost all its 3 comparisons and is scored with antelopev2; y and z won 2 of 2, scored
    # with buffalo_l. The ranking puts y and z first, so their group is the one compared by score.
    h = hist(run("x", 95, face_model="antelopev2", votes=[("y", "lost"), ("z", "lost"), ("y", "lost")], started=300.0),
             run("y", 60, votes=[("x", "won"), ("x", "won")], started=100.0),
             run("z", 70, votes=[("x", "won"), ("x", "won")], started=200.0))
    ev = evidence(h, {"x": "good", "y": "good", "z": "good"}, "krea2", "elena")
    assert ev.best.id == "z" and ids(ev)[:2] == ["z", "y"]
    assert "highest combined likeness (70)" in ev.reason and "95" not in ev.reason


def test_a_marked_run_whose_group_has_no_score_passes_to_the_next():
    # the Good run has no score and its face model has no scored run: the OK run's group is used instead
    h = hist(run("g", None, face_model="antelopev2"), run("o", 60), run("p", 70))
    ev = evidence(h, {"g": "good", "o": "ok"}, "krea2", "elena")
    assert ev.best.id == "g" and ids(ev)[:2] == ["g", "o"]
    assert next(r for r in ev.runs if r.id == "p").scoring == next(r for r in ev.runs if r.id == "o").scoring


# ---- marks by id, alias and folder

def test_folder_mark_tied_to_its_run(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    old = run("old", 90, job_dir=str(folder), started=100.0)
    new = run("new", 50, job_dir=str(folder), started=200.0)
    key = marks.folder_key(folder)
    ev = evidence(hist(old, new), {key: {"mark": "good", "started": 100.0}}, "krea2", "elena")
    assert {r.id: r.mark for r in ev.runs} == {"old": "good", "new": None}
    # without a time and two runs in the folder it is unknown which run was marked: neither gets it
    ev = evidence(hist(old, new), {key: {"mark": "good", "started": None}}, "krea2", "elena")
    assert {r.id: r.mark for r in ev.runs} == {"old": None, "new": None}


def test_folder_mark_with_config_time_stays_on_its_run(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    key = marks.folder_key(folder)
    t0 = 1_700_000_000.0
    # the mark was given when the folder held the first run (config.yaml saved 3 s before its record's start)
    first = run("first", 60, job_dir=str(folder), started=t0 + 3)
    rerun = run("rerun", 90, job_dir=str(folder), started=t0 + 86_400)  # the job name run again a day later
    other = run("other", 70, job_dir=str(tmp_path / "x"), started=t0)
    ev = evidence(hist(first, rerun, other), {key: {"mark": "bad", "started": t0}}, "krea2", "elena")
    assert {r.id: r.mark for r in ev.runs} == {"first": "bad", "rerun": None, "other": None}
    assert ev.best.id == "rerun"
    # the closest record within the window wins
    near = run("near", 50, job_dir=str(folder), started=t0 + 60)
    ev = evidence(hist(first, near), {key: {"mark": "good", "started": t0 + 50}}, "krea2", "elena")
    assert {r.id: r.mark for r in ev.runs} == {"first": None, "near": "good"}
    # an imported record's start IS its config.yaml time
    imported = run("j-20261201-imported", 50, job_dir=str(folder), started=t0)
    ev = evidence(hist(imported), {key: {"mark": "ok", "started": t0}}, "krea2", "elena")
    assert ev.runs[0].mark == "ok"


def test_folder_mark_with_no_record_near_is_unmarked(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    key = marks.folder_key(folder)
    t0 = 1_700_000_000.0
    lone = run("lone", 60, job_dir=str(folder), started=t0 + yourruns.FOLDER_MARK_WINDOW + 1)
    ev = evidence(hist(lone), {key: {"mark": "good", "started": t0}}, "krea2", "elena")
    assert ev.runs[0].mark is None
    at_edge = run("edge", 60, job_dir=str(folder), started=t0 + yourruns.FOLDER_MARK_WINDOW)
    assert evidence(hist(at_edge), {key: {"mark": "good", "started": t0}}, "krea2", "elena").runs[0].mark == "good"
    no_time = run("nt", 60, job_dir=str(folder), started=None)
    assert evidence(hist(no_time), {key: {"mark": "good", "started": t0}}, "krea2", "elena").runs[0].mark is None


def test_legacy_folder_mark_only_with_one_record(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    key = marks.folder_key(folder)
    legacy = {key: {"mark": "good", "started": None}}
    assert evidence(hist(run("only", 60, job_dir=str(folder))), legacy, "krea2", "elena").runs[0].mark == "good"
    # a record of another model in the same folder still counts: two runs, so nobody gets it
    h = hist(run("only", 60, job_dir=str(folder)), run("z", 60, arch="zimage", job_dir=str(folder), started=5.0))
    assert evidence(h, legacy, "krea2", "elena").runs[0].mark is None


def test_per_run_folder_marks(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    t0 = 1_700_000_000.0
    first = run("first", 60, job_dir=str(folder), started=t0 + 3)
    rerun = run("rerun", 90, job_dir=str(folder), started=t0 + 86_400 + 2)
    k1 = marks.folder_run_key(folder, t0 + 0.75)
    k2 = marks.folder_run_key(folder, t0 + 86_400)
    ev = evidence(hist(first, rerun), {k1: {"mark": "bad", "started": t0}, k2: {"mark": "good", "started": t0 + 86_400}},
                  "krea2", "elena")
    assert {r.id: r.mark for r in ev.runs} == {"first": "bad", "rerun": "good"}
    # a per-run mark wins over the older per-folder one; the older one still counts for the record it belongs to
    legacy = {marks.folder_key(folder): {"mark": "ok", "started": t0}, k2: {"mark": "good", "started": t0 + 86_400}}
    assert {r.id: r.mark for r in evidence(hist(first, rerun), legacy, "krea2", "elena").runs} == \
        {"first": "ok", "rerun": "good"}
    # a per-run key whose time is near no record marks nobody
    far = {marks.folder_run_key(folder, t0 + 40_000): {"mark": "good", "started": t0 + 40_000}}
    assert all(r.mark is None for r in evidence(hist(first, rerun), far, "krea2", "elena").runs)
    # the record closest to the key's time owns it
    near = run("near", 50, job_dir=str(folder), started=t0 + 60)
    ev = evidence(hist(first, near), {marks.folder_run_key(folder, t0 + 50): {"mark": "good", "started": t0 + 50}},
                  "krea2", "elena")
    assert {r.id: r.mark for r in ev.runs} == {"first": None, "near": "good"}


def test_legacy_mark_of_a_folder_named_like_a_run_key_marks_no_other_folder(tmp_path):
    # an older per-folder mark of "job@1700000000" is not a per-run mark of "job" at that time
    t0 = 1_700_000_000
    plain, odd = tmp_path / "job", tmp_path / f"job@{t0}"
    plain.mkdir()
    odd.mkdir()
    rec = run("plain", 70, job_dir=str(plain), started=float(t0 + 5))
    for value in ({"mark": "bad"}, {"mark": "bad", "started": None}, {"mark": "bad", "started": t0 + 3000.0}):
        ev = evidence(hist(rec), {marks.folder_key(odd): value}, "krea2", "elena")
        assert ev.runs[0].mark is None


def test_unranked_runs_listed_last_and_counted_never_best():
    # an older trainer: no scores (no rescore), no votes, no marks
    h = hist(run("a", None, started=100.0), run("b", None, started=300.0), run("c", None, started=200.0),
             run("m", None, trigger="maria"), run("n", None, trigger="nina"))
    ev = evidence(h, {}, "krea2", "elena")
    assert ids(ev) == ["b", "c", "a"]  # newest first
    assert ev.best is None and ev.reason == "" and ev.other_subject == 2
    assert setting_line(ev, "lora_rank", 16) == "Your runs on this model: 3 runs; none stands out yet."
    # ranked after every run with something to go on, a Bad one included; the scored run is best
    h = hist(run("u", None, started=900.0), run("s", 40, started=100.0), run("x", 90, started=50.0),
             run("v", None, started=10.0, votes=[("u", "lost")]))
    ev = evidence(h, {"x": "bad"}, "krea2", "elena")
    assert ids(ev) == ["s", "v", "x", "u"] and ev.best.id == "s"
    assert ev.reason == "combined likeness 40"
    # with a mark the marked run is best; the unranked one stays last
    ev = evidence(hist(run("u", None, started=900.0), run("k", None, started=1.0)), {"k": "ok"}, "krea2", "elena")
    assert ids(ev) == ["k", "u"] and ev.best.id == "k" and ev.reason == "marked OK"


def test_mark_by_vast_alias():
    ev = evidence(hist(run("vast-k", 50, alias="elena-1"), run("b", 90)), {"elena-1": "good"}, "krea2", "elena")
    assert ev.best.id == "vast-k"


# ---- setting_line

def test_setting_line_texts():
    ev = evidence(hist(run("a", 78), run("b", 60), run("c", 50)), {"a": "good"}, "krea2", "elena")
    assert setting_line(ev, "lora_rank", 32) == "Your runs on this model: 3 runs; best (Good, combined 78) used 16."
    assert setting_line(ev, "lora_rank", 16.0) == \
        "Your runs on this model: 3 runs; best (Good, combined 78) used the same value."
    assert setting_line(ev, "learning_rate", "1e-4").endswith("used the same value.")
    assert setting_line(ev, "learning_rate", 2e-4).endswith("used 0.0001.")
    assert setting_line(ev, "dora", False) is None  # no run has it


def test_setting_line_without_best_and_one_run():
    ev = evidence(hist(run("a", 78)), {"a": "bad"}, "krea2", "elena")
    assert setting_line(ev, "lora_rank", 16) == "Your runs on this model: 1 run; none stands out yet."
    ev = evidence(hist(run("a", None, votes=[("b", "won"), ("b", "won")]), run("b", None, votes=[("a", "lost")] * 2)),
                  {}, "krea2", "elena")
    assert setting_line(ev, "lora_rank", 8) == "Your runs on this model: 2 runs; best (won 2 of 2) used 16."


def test_same_value_rules():
    assert yourruns.same_value(16, 16.0) and yourruns.same_value(True, 1) and yourruns.same_value("AdamW", "adamw")
    assert not yourruns.same_value(True, False) and not yourruns.same_value(None, 0)
    assert yourruns.fmt_value(True) == "on" and yourruns.fmt_value(1e-05) == "1e-05"


def test_no_cross_subject_scores_in_lines():
    h = hist(run("a", 70), run("m", 99, trigger="maria"))
    ev = evidence(h, {}, "krea2", "elena")
    text = setting_line(ev, "lora_rank", 8) + ev.reason
    assert "99" not in text and "maria" not in text


# ---- recipe and apply_recipe

def test_recipe_keys():
    # the whole coupled set: the run's values, every other COPYABLE key (a None one too) at the trainer default
    cfg = {"optimizer": "adamw", "learning_rate": "2e-4", "lora_rank": 8, "lora_alpha": None, "network_type": "lora",
           "trigger_word": "elena", "face_model": "buffalo_l", "steps": 3000}
    ev = evidence(hist(run("a", 70, config=cfg)), {}, "krea2", "elena")
    values = recipe(ev)
    assert set(values) == set(COPYABLE) and "steps" not in values and "trigger_word" not in values
    assert {k: values[k] for k in ("optimizer", "learning_rate", "lora_rank", "network_type")} == \
        {"optimizer": "adamw", "learning_rate": 2e-4, "lora_rank": 8, "network_type": "lora"}
    assert values["lora_alpha"] == DEFAULTS["lora_alpha"] and values["lora_ema"] == DEFAULTS["lora_ema"]
    assert yourruns.recipe_defaults(ev) == set(COPYABLE) - {"optimizer", "learning_rate", "lora_rank", "network_type"}
    assert recipe(evidence(hist(), {}, "krea2", "elena")) == {}
    broken = dict(cfg, lora_rank="many")
    assert recipe(evidence(hist(run("a", 70, config=broken)), {}, "krea2", "elena")) == {}  # all or nothing


def test_recipe_of_a_run_without_its_whole_config_is_empty():
    # a record without config_all: only face_model / body_score, no training setting: no all-defaults recipe
    ev = evidence(hist(run("a", 70, config={"face_model": "buffalo_l", "body_score": "appearance"})), {"a": "good"},
                  "krea2", "elena")
    assert ev.best is not None and recipe(ev) == {} and yourruns.recipe_defaults(ev) == set()


def test_lora_ema_is_copied_with_the_optimizer():
    # prodigyplus refuses an EMA and gradient clipping: a run trained with it had both at 0, and both travel along
    assert "lora_ema" in COPYABLE and "max_grad_norm" in COPYABLE
    cfg = {"optimizer": "prodigyplus", "learning_rate": 1.0, "lora_rank": 16, "lora_alpha": 16.0,
           "network_type": "lora", "lora_ema": 0.0, "max_grad_norm": 0.0, "trigger_word": "elena"}
    ev = evidence(hist(run("a", 70, config=cfg)), {}, "krea2", "elena")
    values = recipe(ev)
    assert values["optimizer"] == "prodigyplus" and values["lora_ema"] == 0.0 and values["max_grad_norm"] == 0.0
    assert not {"lora_ema", "max_grad_norm"} & yourruns.recipe_defaults(ev)


def test_recipe_leaves_none_of_the_recommendations_coupled_values(rec):
    # the recommendation turns on an EMA, DoRA and LoRA+ with its own alpha; the run had none of them recorded
    for key, value in (("lora_ema", 0.98), ("dora", True), ("lora_plus_ratio", 16.0), ("lora_alpha", 64.0)):
        rec.choices[key] = yourruns.Choice(key, value, "why", "GUESS", [], "knowledge")
    cfg = {"optimizer": "prodigyplus", "learning_rate": 1.0, "lora_rank": 8, "network_type": "lora",
           "trigger_word": "elena"}
    ev = evidence(hist(run("a", 70, config=cfg)), {}, "krea2", "elena")
    new = apply_recipe(rec, recipe(ev), ev.best)
    got = {k: new.choices[k].value for k in ("lora_ema", "dora", "lora_plus_ratio", "lora_alpha", "lora_rank")}
    assert got == {"lora_ema": DEFAULTS["lora_ema"], "dora": False, "lora_plus_ratio": DEFAULTS["lora_plus_ratio"],
                   "lora_alpha": DEFAULTS["lora_alpha"], "lora_rank": 8}
    assert all(new.choices[k].origin == YOUR_RUN for k in COPYABLE)


def test_an_infinite_value_is_unusable_not_an_overflow(rec):
    ev = evidence(hist(run("a", 78)), {}, "krea2", "elena")
    for bad in ({"lora_rank": float("inf")}, {"warmup_steps": float("-inf")}, {"learning_rate": float("nan")},
                {"lora_rank": "inf"}):
        with pytest.raises(ValueError, match="cannot be used"):
            apply_recipe(rec, bad, ev.best)
    cfg = {"optimizer": "adamw", "lora_rank": float("inf"), "trigger_word": "elena"}
    assert recipe(evidence(hist(run("a", 70, config=cfg)), {}, "krea2", "elena")) == {}


@pytest.fixture
def rec(knowledge):
    return recommend(knowledge, "krea2", None, Goals(trigger="elena"))


def test_apply_recipe_makes_a_new_recommendation(rec):
    original = copy.deepcopy(rec)
    ev = evidence(hist(run("a", 78, job="elena_v3")), {"a": "good"}, "krea2", "elena")
    values = dict(recipe(ev), warmup_steps=10, made_up_key=1)
    new = apply_recipe(rec, values, ev.best)
    assert new is not rec and new.choices is not rec.choices
    assert rec == original  # the original is untouched
    for key in ("optimizer", "learning_rate", "lora_rank", "lora_alpha", "network_type", "warmup_steps"):
        c = new.choices[key]
        assert c.origin == YOUR_RUN and c.confidence is None and c.sources == []
        assert c.why == "From your run elena_v3 (marked Good)." and c.run_job == "elena_v3"
    assert new.choices["optimizer"].value == "adamw" and new.choices["lora_alpha"].value == 16.0
    assert "made_up_key" not in new.choices
    assert new.steps == rec.steps
    for key in ("steps", "save_every", "sample_every", "probe_every", "trigger_word", "model_arch"):
        if key in rec.choices:
            assert new.choices[key] is rec.choices[key]
    assert new.config()["lora_rank"] == 16  # exports


def test_apply_recipe_adds_keys_recommend_dropped(rec):
    rec.choices.pop("learning_rate")  # as recommend() does under automagic
    ev = evidence(hist(run("a", 78)), {}, "krea2", "elena")
    new = apply_recipe(rec, recipe(ev), ev.best)
    assert new.choices["learning_rate"].value == 1e-4 and "learning_rate" not in rec.choices


def test_apply_recipe_refuses_unusable_values(rec):
    ev = evidence(hist(run("a", 78)), {}, "krea2", "elena")
    with pytest.raises(ValueError):
        apply_recipe(rec, {"lora_rank": "many", "optimizer": "adamw"}, ev.best)


def test_apply_recipe_guess_warning(rec):
    ev = evidence(hist(run("a", 78)), {}, "krea2", "elena")
    new = apply_recipe(rec, recipe(ev), ev.best)
    still_guess = any(c.confidence == "GUESS" for c in new.choices.values())
    assert (yourruns.GUESS_WARNING in new.warnings) == still_guess
    assert yourruns.GUESS_WARNING in rec.warnings


def test_export_and_advisor_with_your_run_choices(rec, tmp_path):
    ev = evidence(hist(run("a", 78, job="elena|v3")), {"a": "good"}, "krea2", "elena")
    new = apply_recipe(rec, recipe(ev), ev.best)
    cfg = export.build_config(new, "job")
    assert cfg["lora_rank"] == 16
    export.write(cfg, tmp_path / "x.yaml", "header")
    text = advisor.build_context(None, "krea2", rec=new)
    assert "| lora_rank | 16 | your run <trigger>/v3 |" in text
    assert "| None |" not in text


def test_arch_map():
    h = hist(run("a", 1), run("vast-b", 1, arch="zimage", alias="b-1"), run("c", 1, arch="auto"))
    assert yourruns.arch_map(h) == {"a": "krea2", "vast-b": "zimage", "b-1": "zimage"}
