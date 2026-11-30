"""Experiments: the numbers the section shows (webui.experiment_report) with run_score replaced by fixed scores, so
no likeness files are read; compare, verdict and pool are the real runstats ones."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import runstats  # noqa: E402

SCORES = {"a1": 60.0, "a2": 62.0, "a3": 64.0, "b1": 70.0, "b2": 72.0, "b3": 74.0, "old": 61.0}


def rec(rid, started, arm, exp="e1", tagged=True, lr=1e-4, seed=1, all_cfg=True):
    cfg = {"seed": seed, "learning_rate": lr, "job_name": rid, **({"experiment": exp, "experiment_arm": arm} if tagged else {})}
    r = {"id": rid, "job": rid, "started": started, "label": rid, "identity": {}, "probes": {}, "state": "finished"}
    r["config_all" if all_cfg else "config"] = cfg
    return r


@pytest.fixture
def fake_scores(monkeypatch):
    seen = []

    def run_score(record, job_dir=None, metric="combined", start="half", how="mean"):
        seen.append((record["id"], metric, start, how))
        v = SCORES.get(record["id"])
        return None if v is None else {"score": v, "n_probes": 3, "source": "likeness", "copy_over": 0,
                                       "kept_share": None}

    monkeypatch.setattr(runstats, "run_score", run_score)
    monkeypatch.setattr(webui, "history_job_dir", lambda rec, runs: None)
    return seen


def runs():
    return [rec("a1", 1, "A", seed=1), rec("a2", 2, "A", seed=2), rec("a3", 3, "A", seed=3),
            rec("b1", 4, "B", lr=2e-4, seed=1), rec("b2", 5, "B", lr=2e-4, seed=2), rec("b3", 6, "B", lr=2e-4, seed=3),
            rec("old", 0, "", exp="", tagged=False),  # untagged, the same settings as arm A
            rec("other", 7, "Z", exp="e2")]


def test_the_report_compares_each_arm_with_the_baseline(fake_scores):
    out = webui.experiment_report("e1", runs(), {"metric": "face", "start": 300, "how": "best", "baseline_arm": "A"})
    assert out["arms"] == ["A", "B"] and out["baseline"] == "A"
    assert ("a1", "face", 300, "best") in fake_scores
    assert len(out["verdicts"]) == 1 and "B" in out["verdicts"][0] and "A" in out["verdicts"][0]
    assert all("other" not in row["labels"] for row in out["rows"])  # another experiment's runs are not in the table


def test_an_unknown_baseline_falls_back_to_the_first_arm(fake_scores):
    out = webui.experiment_report("e1", runs(), {"baseline_arm": "gone"})
    assert out["baseline"] == "A"
    out = webui.experiment_report("e1", runs(), {"baseline_arm": "B"})
    assert out["baseline"] == "B" and len(out["verdicts"]) == 1


def test_the_pooled_line_counts_untagged_runs_with_the_same_settings(fake_scores):
    out = webui.experiment_report("e1", runs(), {"baseline_arm": "A"})
    assert "same settings as A in your history: 4" in out["pool"]  # a1, a2, a3 and the untagged "old"
    assert "mean 61.8" in out["pool"]


def test_no_config_all_means_no_pooled_line(fake_scores):
    records = [rec(f"a{i}", i, "A", all_cfg=False, seed=i) for i in (1, 2, 3)]
    out = webui.experiment_report("e1", records, {})
    assert out["pool"] == ""


def test_a_run_without_a_score_is_listed_and_an_unscored_arm_is_not_compared(fake_scores):
    records = [rec("a1", 1, "A"), rec("ghost", 2, "A"), rec("nope", 3, "B")]
    out = webui.experiment_report("e1", records, {"baseline_arm": "A"})
    a, b = out["rows"]
    assert a["runs"] == 1 and a["total"] == 2 and a["labels"] == ["a1", "ghost (no score)"]
    assert b["runs"] == 0 and b["mean"] is None
    assert out["verdicts"] == ["B against A: not enough scored runs to compare."]


def test_only_finished_runs_are_scored_and_step_zero_is_kept(fake_scores):
    rs = runs()
    rs[0]["state"] = "running"  # a1: still training, its score must not count yet
    webui.experiment_report("e1", rs, {"start": 0})
    ids = [s[0] for s in fake_scores]
    assert "a1" not in ids
    assert all(s[2] == 0 for s in fake_scores)  # "from step 0" stays 0, not "half"
