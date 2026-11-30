"""Experiments: the two config tags, how history reads them, the per-experiment panel choices file, the tags Queue
again puts on its runs, and the per-arm table rows (no browser, no runstats)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import history  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def rec(rid, started, arm=None, exp="e1", label="", seed=1, all_cfg=True, job="alice"):
    cfg = {"seed": seed, **({"experiment": exp} if exp else {}), **({"experiment_arm": arm} if arm else {})}
    r = {"id": rid, "job": job, "started": started, "label": label, "identity": {}, "probes": {}}
    r["config_all" if all_cfg else "config"] = cfg
    return r


def test_the_keys_are_tags_with_defaults():
    cfg = TrainConfig()
    assert cfg.experiment == "" and cfg.experiment_arm == ""
    assert "experiment" in history.CONFIG_KEYS and "experiment_arm" in history.CONFIG_KEYS


def test_validate_strips_and_limits_the_tags():
    cfg = TrainConfig(experiment="  lr test  ", experiment_arm=" high ")
    cfg.validate()
    assert (cfg.experiment, cfg.experiment_arm) == ("lr test", "high")
    cfg = TrainConfig(experiment="x" * 81)
    with pytest.raises(ValueError, match="experiment"):
        cfg.validate()
    TrainConfig(experiment="x" * 80, experiment_arm="y" * 80).validate()


def test_experiment_of_reads_config_all_then_config():
    assert history.experiment_of({}) == ("", "")
    assert history.experiment_of({"config": {"seed": 1}}) == ("", "")
    assert history.experiment_of({"config": {"experiment": "a", "experiment_arm": "b"}}) == ("a", "b")
    both = {"config_all": {"experiment": "new", "experiment_arm": "n"}, "config": {"experiment": "old"}}
    assert history.experiment_of(both) == ("new", "n")
    assert history.experiment_of({"config_all": {"experiment": ""}, "config": {"experiment": "kept"}}) == ("kept", "")
    assert history.experiment_of({"config_all": {"experiment": None, "experiment_arm": None}}) == ("", "")


def test_experiment_choices_round_trip(tmp_path):
    assert history.load_experiments(tmp_path) == {}
    assert history.save_experiment("e1", {"metric": "face", "start": 300, "how": "best", "baseline_arm": "A",
                                          "junk": 1}, tmp_path)
    assert history.save_experiment("e2", {"metric": "body", "start": "half"}, tmp_path)
    got = history.load_experiments(tmp_path)
    assert got["e1"] == {"metric": "face", "start": 300, "how": "best", "baseline_arm": "A"}  # no unknown keys
    assert got["e2"] == {"metric": "body", "start": "half"}
    assert json.loads((tmp_path / "_experiments.json").read_text(encoding="utf-8"))["version"] == 1
    assert history.list_runs(tmp_path) == []  # the file is not a run
    assert history.signature(tmp_path) == ()  # nor does it count as a history change
    assert not history.save_experiment("  ", {"metric": "face"}, tmp_path)
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("text", ["{not json", "[]", '{"experiments": 5}', '{"experiments": {"a": 3, "b": {"how": "mean"}}}'])
def test_a_broken_choices_file_reads_as_empty(tmp_path, text):
    (tmp_path / "_experiments.json").write_text(text, encoding="utf-8")
    got = history.load_experiments(tmp_path)
    assert got in ({}, {"b": {"how": "mean"}})
    assert history.save_experiment("e", {"how": "final"}, tmp_path)  # and it can be written over
    assert history.load_experiments(tmp_path)["e"] == {"how": "final"}


def test_queue_again_tags_use_the_arm_or_the_label():
    assert webui.experiment_tags(rec("a", 1), "") == {}
    assert webui.experiment_tags(rec("a", 1), "   ") == {}
    own = rec("a", 1, arm="high lr", label="whatever")
    assert webui.experiment_tags(own, " lr test ") == {"experiment": "lr test", "experiment_arm": "high lr"}
    labelled = rec("b", 1, label="L" * 60, exp="")
    tags = webui.experiment_tags(labelled, "lr test")
    assert tags == {"experiment": "lr test", "experiment_arm": "L" * 40}
    assert webui.experiment_tags(rec("c", 1, exp="", label="alice try 2"), "x")["experiment_arm"] == "alice try 2"
    assert len(webui.experiment_tags(rec("d", 1), "n" * 200)["experiment"]) == 80


def test_two_ticked_runs_with_four_seeds_make_two_arms_of_four():
    runs = [rec("a", 1, exp="", label="alice lr 1e-4"), rec("b", 2, exp="", label="alice lr 2e-4")]
    queued = []
    for r in runs:
        tags = webui.experiment_tags(r, "lr")
        for job, config in webui.again_variants("alice", {"job_name": "alice", "seed": 42}, "1-4"):
            queued.append({**config, **tags})
    arms = {}
    for c in queued:
        arms.setdefault(c["experiment_arm"], []).append(c["seed"])
    assert arms == {"alice lr 1e-4": [1, 2, 3, 4], "alice lr 2e-4": [1, 2, 3, 4]}
    assert {c["experiment"] for c in queued} == {"lr"}


def fake_summary(values):
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None}
    mean = sum(values) / n
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "ci_low": None, "ci_high": None}
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
    return {"n": n, "mean": mean, "sd": sd, "ci_low": mean - 2 * sd, "ci_high": mean + 2 * sd}


def test_the_arm_table_rows():
    records = [rec("a1", 10, arm="A", label="A s1", seed=1), rec("a2", 11, arm="A", label="A s2", seed=2),
               rec("a3", 12, arm="A", label="A s3", seed=3), rec("b1", 20, arm="B", label="B s1", seed=1),
               rec("n1", 30, arm=None, label="loose", seed=9)]
    scores = {"a1": {"score": 60.0, "source": "likeness", "copy_over": 1, "kept_share": 0.8},
              "a2": {"score": 64.0, "source": "history", "copy_over": 0, "kept_share": 1.0},
              "a3": None,
              "b1": {"score": 70.0, "source": "likeness", "copy_over": 2, "kept_share": None}}
    rows = webui.experiment_rows(records, scores, fake_summary)
    assert [r["arm"] for r in rows] == ["A", "B", "(no arm)"]  # in the order the arms were first run
    a, b, loose = rows
    assert (a["runs"], a["total"], a["mean"]) == (2, 3, 62.0)
    assert a["values"] == [60.0, 64.0] and a["seeds"] == [1, 2]
    assert a["copy_over"] == 1 and a["kept"] == pytest.approx(0.9)
    assert a["source"] == "history + likeness"
    assert a["labels"] == ["A s1", "A s2", "A s3 (no score)"]
    assert a["points"] == [["A s1", 60.0], ["A s2", 64.0]]
    assert (b["runs"], b["mean"], b["sd"], b["kept"], b["copy_over"]) == (1, 70.0, None, None, 2)
    assert (loose["runs"], loose["total"], loose["mean"], loose["source"]) == (0, 1, None, "-")
    assert loose["labels"] == ["loose (no score)"]


def test_table_cells_and_chart_series():
    records = [rec("a1", 1, arm="A", label="A s1"), rec("a2", 2, arm="A", label="A s2"),
               rec("b1", 3, arm="B", label="B s1")]
    scores = {"a1": {"score": 60.0, "source": "likeness"}, "a2": {"score": 64.0, "source": "likeness"},
              "b1": {"score": 70.0, "source": "likeness", "kept_share": 0.5}}
    rows = webui.experiment_rows(records, scores, fake_summary)
    cells = webui.experiment_table_rows(rows)
    assert cells[0]["runs"] == "2" and cells[0]["mean"] == "62.0" and cells[0]["interval"].count(" to ") == 1
    assert cells[1]["sd"] == "-" and cells[1]["interval"] == "-" and cells[1]["kept"] == "50%"
    arms, series, legend = webui.experiment_chart_series(rows)
    assert arms == ["A", "B"] and legend == ["Runs", "Mean", "95% interval"]
    dots = next(s for s in series if s["name"] == "Runs")
    assert [d["value"] for d in dots["data"]] == [["A", 60.0], ["A", 64.0], ["B", 70.0]]
    assert len([s for s in series if s["name"] == "95% interval"]) == 1  # B has no interval with one run
    assert not any("#" in json.dumps(s["itemStyle"]) and s["itemStyle"]["color"] not in webui.CHART_COLORS
                   for s in series)  # only the chart palette


def test_experiment_start_choice():
    assert webui.experiment_start("half", 300) == "half"
    assert webui.experiment_start("step", 300) == 300
    assert webui.experiment_start("step", None) == 0
    assert webui.experiment_start("step", "x") == "half"


def test_unique_arm_keeps_one_arm_per_settings():
    import webui
    used = {}
    a = {"learning_rate": 1e-4, "seed": 1}
    b = {"learning_rate": 2e-4, "seed": 1}
    assert webui.unique_arm("base", a, used) == "base"
    assert webui.unique_arm("base", {**a, "seed": 2}, used) == "base"  # same settings, other seed: same arm
    assert webui.unique_arm("base", b, used) == "base (2)"  # other settings: a new arm
    assert webui.unique_arm("base", b, used) == "base (2)"


def test_compare_pairs_only_known_seeds():
    from rulztrainer import runstats
    cmp = runstats.compare([30.0, 31.0, 32.0], [33.0, 34.0, 35.0], [None, 1, 2], [None, 1, 2])
    assert cmp["paired"]["n"] == 2
