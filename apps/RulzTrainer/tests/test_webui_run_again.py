"""Previous Runs: Open in Train tab, Queue again and Compare settings, the parts that need no browser: the Seeds box,
the job name of each run and seed, the settings a record gives, and the rows of the compare table."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def test_the_seeds_box():
    assert webui.parse_again_seeds("") == ("same", [])
    assert webui.parse_again_seeds("   ") == ("same", [])
    assert webui.parse_again_seeds("+1") == ("step", [1])
    assert webui.parse_again_seeds("+ 3") == ("step", [3])
    assert webui.parse_again_seeds("1-4") == ("list", [1, 2, 3, 4])
    assert webui.parse_again_seeds("1, 3, 7") == ("list", [1, 3, 7])
    for bad in ("abc", "4-1", "1-500"):
        with pytest.raises(ValueError):
            webui.parse_again_seeds(bad)


def test_job_names_for_each_seed():
    cfg = {"job_name": "alice", "seed": 42, "steps": 100}
    assert webui.again_variants("alice", cfg, "") == [("alice", cfg)]
    assert [(n, c["seed"]) for n, c in webui.again_variants("alice", cfg, "+1")] == [("alice_s43", 43)]
    names = webui.again_variants("alice", cfg, "1, 3")
    assert [(n, c["job_name"], c["seed"]) for n, c in names] == [("alice_s1", "alice_s1", 1), ("alice_s3", "alice_s3", 3)]
    assert cfg["seed"] == 42 and cfg["job_name"] == "alice"  # the recorded config is not changed
    assert webui.again_variants("x", {"steps": 1}, "+2")[0][1]["seed"] == TrainConfig.seed + 2  # no seed recorded


def test_a_free_job_name_follows_the_queue_rule(tmp_path):
    out = tmp_path / "output"
    (out / "alice").mkdir(parents=True)
    (out / "alice" / "alice.safetensors").write_bytes(b"x")  # an earlier run's output
    assert webui.free_job_name("bob", set(), out) == "bob"
    assert webui.free_job_name("alice", set(), out) == "alice_001"
    assert webui.free_job_name("bob", {"bob"}, out) == "bob_001"
    assert webui.free_job_name("bob_s1", {"bob_s1", "bob_s1_001"}, out) == "bob_s1_002"
    assert webui.free_job_name("bob_001", {"bob_001"}, out) == "bob_002"  # (a numbered name counts on)


def test_config_from_dict_drops_unknown_keys_and_reads_text_numbers():
    cfg, unknown = webui.config_from_dict({"job_name": "j", "seed": 5, "learning_rate": "1e-4", "gone_option": 1})
    assert cfg.job_name == "j" and cfg.seed == 5 and cfg.learning_rate == 1e-4 and unknown == ["gone_option"]


def test_record_config_uses_config_all_then_the_subset(tmp_path):
    full = TrainConfig(job_name="r", seed=9).to_dict()
    rec = {"id": "r-1", "job": "r", "job_dir": str(tmp_path / "gone"), "config": {"job_name": "r", "seed": 9},
           "config_all": full}
    assert webui.record_config(rec, [rec]) == (full, [])
    old = {"id": "r-2", "job": "r", "job_dir": str(tmp_path / "gone"), "config": {"job_name": "r", "seed": 9}}
    data, missing = webui.record_config(old, [old])
    assert data == old["config"] and "model_path" in missing and "seed" not in missing


def test_record_config_reads_a_job_folder_that_still_holds_the_run(tmp_path):
    job = tmp_path / "r"
    job.mkdir()
    (job / "status.json").write_text(json.dumps({"run_id": "r-1"}), encoding="utf-8")
    (job / "config.yaml").write_text("job_name: r\nseed: 4\nmodel_path: m\n", encoding="utf-8")
    rec = {"id": "r-1", "job": "r", "job_dir": str(job), "config": {"job_name": "r"}}
    assert webui.record_config(rec, [rec]) == ({"job_name": "r", "seed": 4, "model_path": "m"}, [])
    other = {**rec, "id": "r-0"}  # the folder holds a later run, not this one
    assert webui.record_config(other, [other])[0] == {"job_name": "r"}


def test_the_compare_table_shows_only_what_differs():
    a = {"job_name": "one", "seed": 1, "learning_rate": 1e-4, "steps": 100, "sample_prompts": ["a", "b"]}
    b = {"job_name": "two", "seed": 2, "learning_rate": 0.0001, "steps": 200, "sample_prompts": ("a", "b")}
    columns, rows, partial = webui.compare_table([("Run one", a, []), ("Run two", b, [])])
    assert [c["label"] for c in columns] == ["Setting", "Run one", "Run two"]
    assert [r["setting"] for r in rows] == ["job_name", "seed", "steps"]  # job names first; equal numbers skipped
    assert rows[0]["head"] and rows[0]["c0"] == "one" and rows[0]["c1"] == "two"
    assert rows[1] == {"setting": "seed", "head": False, "c0": "1", "c1": "2"}
    assert not partial


def test_the_compare_table_leaves_out_what_a_run_did_not_record():
    full = {"job_name": "one", "seed": 1, "model_path": "m", "steps": 100}
    part = {"job_name": "two", "seed": 1, "steps": 100}
    _, rows, partial = webui.compare_table([("full", full, []), ("part", part, ["model_path"])])
    assert partial and [r["setting"] for r in rows] == ["job_name"]
    _, rows, _ = webui.compare_table([("a", full, []), ("b", {**full, "model_path": None}, [])])
    assert [r["setting"] for r in rows] == ["job_name", "model_path"] and rows[1]["c1"] == "-"
    _, rows, _ = webui.compare_table([("a", {"job_name": "x", "p": "y" * 300}, []), ("b", {"job_name": "z"}, [])])
    assert len(rows[1]["c0"]) == 160 and rows[1]["c0"].endswith("...")
