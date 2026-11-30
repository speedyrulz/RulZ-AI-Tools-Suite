"""Run statistics (rulztrainer.runstats): the t quantile, arm summaries, Welch and paired comparisons, runs needed, config
hashing and pooling, a run's score from likeness.jsonl or from a history record, and the verdict sentences."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import history  # noqa: E402
from rulztrainer import runstats as R  # noqa: E402


# ----------------------------------------------------------------------------------------------------- t quantile

def test_t_ppf_known_values():
    assert R.t_ppf(0.975, 4) == pytest.approx(2.776, abs=1e-3)
    assert R.t_ppf(0.975, 30) == pytest.approx(2.042, abs=1e-3)
    assert R.t_ppf(0.975, 1) == pytest.approx(12.706, abs=1e-3)
    assert R.t_ppf(0.5, 7) == 0.0
    assert R.t_ppf(0.025, 4) == pytest.approx(-2.776, abs=1e-3)


def test_t_ppf_rejects_bad_p():
    with pytest.raises(ValueError):
        R.t_ppf(1.0, 4)


def test_t_ppf_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for p in (0.6, 0.9, 0.95, 0.975, 0.995):
        for df in (1, 2.5, 4, 10, 30, 200):
            assert R.t_ppf(p, df) == pytest.approx(stats.t.ppf(p, df), rel=1e-6)


# ------------------------------------------------------------------------------------------------- arms, compare

def test_arm_summary():
    s = R.arm_summary([10, 12, 14])
    assert s["n"] == 3 and s["mean"] == 12 and s["sd"] == pytest.approx(2.0)
    half = 4.303 * 2.0 / math.sqrt(3)  # t(0.975, 2) = 4.303
    assert s["ci_low"] == pytest.approx(12 - half, abs=0.01)
    assert s["ci_high"] == pytest.approx(12 + half, abs=0.01)


def test_arm_summary_small_arms():
    one = R.arm_summary([7.0])
    assert one["n"] == 1 and one["mean"] == 7.0 and one["sd"] is None and one["ci_low"] is None
    none = R.arm_summary([])
    assert none["n"] == 0 and none["mean"] is None


def test_compare_welch_by_hand():
    a, b = [10, 12, 14], [14, 16, 18, 20]
    c = R.compare(a, b)
    # means 12 and 17; variances 4 and 6.667; se = sqrt(4/3 + 6.667/4) = sqrt(3)
    assert c["diff"] == pytest.approx(5.0)
    assert c["se"] == pytest.approx(math.sqrt(3))
    assert c["df"] == pytest.approx(9 / (1.3333333 ** 2 / 2 + 1.6666667 ** 2 / 3), rel=1e-6)  # Welch-Satterthwaite
    assert c["df"] == pytest.approx(4.959, abs=1e-3)
    assert c["pooled_sd"] == pytest.approx(math.sqrt((2 * 4 + 3 * 6.6666667) / 5))
    half = R.t_ppf(0.975, c["df"]) * math.sqrt(3)
    assert c["ci_low"] == pytest.approx(5 - half) and c["ci_high"] == pytest.approx(5 + half)
    assert c["ci_low"] > 0 and c["settled"] is True
    assert c["paired"] is None
    assert set(c["runs_needed"]) == {3, 5, 8}


def test_compare_matches_scipy_welch():
    stats = pytest.importorskip("scipy.stats")
    a, b = [10.0, 12.0, 14.0, 11.0], [14.0, 16.0, 18.0, 20.0, 13.0]
    c = R.compare(a, b)
    res = stats.ttest_ind(b, a, equal_var=False)
    ci = res.confidence_interval(0.95)
    assert c["ci_low"] == pytest.approx(ci.low, abs=1e-6) and c["ci_high"] == pytest.approx(ci.high, abs=1e-6)
    assert c["df"] == pytest.approx(res.df, abs=1e-6)


def test_compare_not_settled_when_interval_holds_zero():
    c = R.compare([10, 14, 12], [11, 17, 13])
    assert c["ci_low"] < 0 < c["ci_high"] and c["settled"] is False


def test_compare_with_a_single_run_arm():
    c = R.compare([10.0], [12, 13, 14])
    assert c["diff"] == pytest.approx(3.0)
    assert c["ci_low"] is None and c["ci_high"] is None and c["settled"] is False
    assert c["pooled_sd"] is None and c["runs_needed"] == {}
    empty = R.compare([], [1, 2])
    assert empty["diff"] is None and empty["settled"] is False


def test_compare_without_spread():
    c = R.compare([5, 5], [8, 8])
    assert c["diff"] == 3 and c["ci_low"] == 3 and c["settled"] is True


def test_compare_paired_by_training_seed():
    a, b = [10, 20, 30, 40], [12, 23, 31, 45]
    c = R.compare(a, b, [1, 2, 3, 4], [4, 3, 2, 1])  # the same seeds, other order: seed 1 -> 10 vs 45
    # seed 1: 45-10 = 35, seed 2: 31-20 = 11, seed 3: 23-30 = -7, seed 4: 12-40 = -28
    assert c["paired"]["n"] == 4 and c["paired"]["diff"] == pytest.approx(2.75)
    d = [35, 11, -7, -28]
    sd = math.sqrt(sum((x - 2.75) ** 2 for x in d) / 3)
    half = R.t_ppf(0.975, 3) * sd / 2
    assert c["paired"]["ci_low"] == pytest.approx(2.75 - half)
    assert c["paired"]["ci_high"] == pytest.approx(2.75 + half)


def test_compare_paired_uses_only_shared_seeds():
    c = R.compare([1, 2, 3], [2, 3, 5], [1, 2, 3], [1, 2, 9])
    assert c["paired"]["n"] == 2 and c["paired"]["diff"] == pytest.approx(1.0)
    assert R.compare([1, 2, 3], [2, 3, 5], [1, 2, 3], [1, 8, 9])["paired"] is None
    assert R.compare([1, 2, 3], [2, 3, 5])["paired"] is None


def test_runs_needed():
    assert R.runs_needed(2.7, 5) == 5  # 2 * (2.8016 * 2.7 / 5) ^ 2 = 4.58
    assert R.runs_needed(2.7, 3) == 13  # 12.71
    assert R.runs_needed(2.7, 8) == 2  # 1.79, but never below 2
    assert R.runs_needed(0.0, 4) == 2
    assert R.runs_needed(2.7, 5, confidence=0.9, power=0.9) == math.ceil(
        2 * ((1.6449 + 1.2816) * 2.7 / 5) ** 2)


# ------------------------------------------------------------------------------------------------ hash and pool

def test_config_hash_ignores_seed_and_name_but_not_settings():
    base = {"learning_rate": 1e-4, "steps": 2000, "seed": 1, "job_name": "a", "rank": 16}
    h = R.config_hash(base)
    assert h == R.config_hash({**base, "seed": 99, "job_name": "b", "experiment": "x", "experiment_arm": "B",
                               "output_dir": "/elsewhere", "save_every": 100, "run_report": True})
    assert h != R.config_hash({**base, "learning_rate": 2e-4})
    assert h != R.config_hash({**base, "rank": 32})
    assert len(h) == 40


def test_config_hash_normalises_numbers_and_key_order():
    a = {"learning_rate": 1e-4, "steps": 2000, "betas": [0.9, 0.999]}
    b = {"betas": (0.9, 0.999), "steps": 2000.0, "learning_rate": 0.0001}
    assert R.config_hash(a) == R.config_hash(b)
    assert R.config_hash({"flag": True}) != R.config_hash({"flag": 1})


def test_pool_matches_hash_and_skips_records_without_config_all():
    cfg = {"learning_rate": 1e-4, "seed": 1}
    recs = [{"id": "1", "config_all": cfg},
            {"id": "2", "config_all": {**cfg, "seed": 2, "job_name": "x"}},
            {"id": "3", "config_all": {**cfg, "learning_rate": 5e-5}},
            {"id": "4", "config": {"learning_rate": 1e-4}},
            {"id": "5", "config_all": {}}]
    got = R.pool(recs, R.config_hash(cfg))
    assert [r["id"] for r in got] == ["1", "2"]


# ------------------------------------------------------------------------------------------------------ run score

def write_likeness(path: Path, rows: list[dict]) -> Path:
    (path / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def probe(step, combined, **extra):
    return {"step": step, "combined": combined, "face_norm": combined + 1, "body_norm": combined - 1,
            "gold_norm": combined + 5, **extra}


def likeness_run(tmp_path):
    rows = [probe(0, 0.0), probe(0, 1.0),  # step 0 logged twice: the later row stays
            probe(100, 20.0, copy=0.4), probe(200, 40.0, copy=0.6), probe(300, 60.0, copy=0.7, copy_baseline=0.3),
            probe(400, 50.0, copy=0.65, prompt_check={"kept_share": 0.75})]
    record = {"total": 400, "config": {"copy_max": 0.5}, "config_all": {"steps": 400}}
    return record, write_likeness(tmp_path, rows)


def test_run_series_from_likeness_keeps_the_later_duplicate(tmp_path):
    record, job = likeness_run(tmp_path)
    pts, source = R.run_series(record, job)
    assert source == "likeness"
    assert pts[0] == (0, 1.0) and [s for s, _ in pts] == [0, 100, 200, 300, 400]
    assert R.run_series(record, job, "face")[0][1] == (100, 21.0)
    assert R.run_series(record, job, "body")[0][1] == (100, 19.0)
    assert R.run_series(record, job, "gold")[0][1] == (100, 25.0)


def test_run_score_half_mean_and_the_checks(tmp_path):
    record, job = likeness_run(tmp_path)
    r = R.run_score(record, job)  # steps >= 200: 40, 60, 50
    assert r["score"] == pytest.approx(50.0) and r["n_probes"] == 3 and r["source"] == "likeness"
    # limit = max(0.5, 0.3 + 0.1) = 0.5: copies 0.6, 0.7, 0.65 are all above it
    assert r["copy_over"] == 3
    assert r["kept_share"] == 0.75


def test_run_score_start_how(tmp_path):
    record, job = likeness_run(tmp_path)
    assert R.run_score(record, job, start=300)["score"] == pytest.approx(55.0)
    assert R.run_score(record, job, start=0, how="mean")["n_probes"] == 5
    assert R.run_score(record, job, how="best")["score"] == 60.0
    assert R.run_score(record, job, how="final")["score"] == 50.0
    assert R.run_score(record, job, start=300, how="final")["copy_over"] == 2
    assert R.run_score(record, job, start=999) is None


def test_copy_limit_follows_the_baseline(tmp_path):
    record, job = likeness_run(tmp_path)
    record["config"]["copy_max"] = 0.5
    rows = [probe(200, 40.0, copy=0.65, copy_baseline=0.6), probe(300, 50.0, copy=0.7, copy_baseline=0.6)]
    write_likeness(tmp_path, rows)
    assert R.copy_limit(0.5, 0.6) == pytest.approx(0.7)
    assert R.copy_limit(0.5, None) == 0.5
    assert R.run_score(record, job)["copy_over"] == 0  # 0.7 is not above 0.7


def test_run_score_skips_races_and_gold_without_likeness(tmp_path):
    record, job = likeness_run(tmp_path)
    race = {**record, "config": {"race": True}}
    assert R.run_series(race, job) == ([], "race")
    assert R.run_score(race, job) is None
    assert R.run_series({"total": 10}, tmp_path / "nowhere", "gold") == ([], "none")


def history_record(probes):
    cfg = {"job_name": "j", "steps": 400, "probe_ema": 0.5, "face_weight": 0.7, "body_weight": 0.3}
    status = {"step": 400, "total": 400, "probes": probes}
    return history.build_record(cfg, "arch", "run1", 0.0, status, "finished")


def raw_probe(step, face, body):
    scale = {"face": [20.0, 80.0], "body": [80.0, 90.0], "curve": {"face": 1.0, "body": 1.0},
             "span": {"face": 1.0, "body": 1.0}}
    return {"step": step, "face": face, "body": body, "scale": scale, "images": []}


def test_run_score_from_history_probe_raw_is_unsmoothed():
    rec = history_record([raw_probe(0, 20.0, 80.0), raw_probe(100, 50.0, 85.0), raw_probe(200, 80.0, 90.0),
                          raw_probe(300, 80.0, 90.0), raw_probe(400, 50.0, 85.0)])
    pts, source = R.run_series(rec)
    assert source == "history"
    # linear scale: face 20..80 and body 80..90 -> 0..100; combined = 0.7 face + 0.3 body, no smoothing
    assert dict(pts) == {0: 0.0, 100: 50.0, 200: 100.0, 300: 100.0, 400: 50.0}
    r = R.run_score(rec)  # from step 200: 100, 100, 50
    assert r["score"] == pytest.approx(83.3, abs=0.05) and r["source"] == "history"
    assert r["copy_over"] == 0 and r["kept_share"] is None
    assert R.run_series(rec, metric="face")[0][1] == (100, 50.0)


def test_history_without_probe_raw_falls_back_to_smoothed():
    rec = history_record([])
    rec["probes"] = {"combined": [[0, 0.0], [200, 30.0], [400, 40.0]], "face": [], "body": []}
    pts, source = R.run_series(rec)
    assert source == "history-smoothed" and pts == [(0, 0.0), (200, 30.0), (400, 40.0)]
    assert R.run_score(rec)["score"] == pytest.approx(35.0)
    assert R.run_series(rec, metric="gold") == ([], "none")
    assert R.run_score({"probes": {}, "total": 10}) is None


# ---------------------------------------------------------------------------------------------------- verdict

def test_verdict_not_settled():
    cmp = {"diff": 4.1, "ci_low": -1.2, "ci_high": 9.4, "settled": False, "pooled_sd": 2.7, "n_a": 2, "n_b": 2}
    # runs_needed(2.7, 4) = 8; two runs each already: 6 more
    assert R.verdict(cmp, "A", "B") == ("B is ahead of A by 4.1 points (95% interval -1.2 to 9.4): not settled. "
                                        "About 6 more runs per arm would give a good chance (80%) of settling a "
                                        "4-point gap, if the gap is real.")
    assert "already enough runs for a good chance (80%) of settling a 8-point gap" in R.verdict(cmp, "A", "B", gap=8)


def test_verdict_settled_and_reversed():
    cmp = {"diff": -4.0, "ci_low": -7.4, "ci_high": -0.6, "settled": True, "pooled_sd": 2.0, "n_a": 5, "n_b": 5}
    text = R.verdict(cmp, "Base", "Wide")
    assert text == "Base is ahead of Wide by 4.0 points (95% interval -7.4 to -0.6): settled, the interval excludes 0."


def test_verdict_not_enough_runs():
    assert R.verdict(R.compare([1.0], [2.0, 3.0]), "A", "B") == "Not enough runs: each arm needs at least 2."
    assert R.verdict(R.compare([], []), "A", "B") == "Not enough runs: each arm needs at least 2."


def test_verdict_enough_runs_already():
    cmp = R.compare([10, 14, 12, 11, 13, 12, 10, 14], [11, 15, 13, 12, 14, 13, 11, 15])
    text = R.verdict(cmp, "A", "B", gap=8)
    assert text.startswith("B is ahead of A by 1.0 points") and "not settled" in text
