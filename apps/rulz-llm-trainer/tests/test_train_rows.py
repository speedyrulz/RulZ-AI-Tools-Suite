"""<job>/data_rows.json as the trainer writes it: at every start of a run, for old runs too, and never a reason to
stop one."""
from __future__ import annotations

import json
import shutil

import pytest

from conftest import make_re_sample, write_jsonl
from rulzllm import train
from rulzllm.data import rows
from test_data_parts import exported
from test_resume_096 import RUN
from test_train_support import make_cfg, status, stop_at, trainer_state, write_cfg


def test_a_run_of_0_9_6_gets_its_row_file(tmp_path):
    run, job = tmp_path / "run", tmp_path / "job"
    shutil.copytree(RUN, run)
    shutil.copytree(run / "checkpoints", job / "checkpoints")
    fingerprint = trainer_state(job / "checkpoints" / "step-2")["data_fingerprint"]
    train.run(make_cfg(job, run / "model", run / "train.jsonl", train={"max_steps": 4, "eval_every": 2}), resume=True,
              on_step=stop_at(3))
    doc = rows.read(job)
    assert doc["fingerprint"] == fingerprint and doc["sources"] == ["train.jsonl"]
    st = status(job)["data"]
    assert [sum(r[7] == s for r in doc["rows"]) for s in ("train", "held_out")] == [st["train"], st["held_out"]]
    path = job / rows.FILE
    path.write_text(path.read_text(encoding="utf-8").replace(doc["created"], "then"), encoding="utf-8")
    train.run(make_cfg(job, run / "model", run / "train.jsonl", train={"max_steps": 4, "eval_every": 2}), resume=True)
    assert rows.read(job)["created"] == "then"  # the same data: not written again


def test_the_file_and_the_log_of_a_run(tmp_path, tiny_model_dir):
    data = write_jsonl(tmp_path / "chats.jsonl", exported(5, 6, words=2))
    twice = write_jsonl(tmp_path / "again.jsonl", exported(5, 6, words=2))
    used = "they are used as well (data.duplicates: drop leaves them out)"
    for rule, words in (("keep", used), ("drop", "left out")):
        job = tmp_path / rule
        cfg = make_cfg(job, tiny_model_dir, data, data={
            "sources": [{"path": str(data)}, {"path": str(twice)}], "max_tokens": 500, "duplicates": rule,
            "held_out": {"every": 3, "stable": True}}, train={"max_steps": 2, "eval_every": 0, "save_every": 0})
        assert train.check(write_cfg(tmp_path / "run.yaml", cfg))["ok"] and not job.exists()
        assert train.fit_check(cfg)["ok"] and not (job / rows.FILE).exists()
        train.run(cfg)
        d, doc = status(job)["data"]["duplicates"], rows.read(job)
        assert d["rule"] == rule and d["copies"] == 30 and len(doc["rows"]) == 60
        assert doc["fingerprint"] == status(job)["data"]["fingerprint"]
        log = (job / "train.log").read_text(encoding="utf-8")
        assert (f"{d['samples']} of the samples repeat an earlier one word for word (30 rows are exact copies of "
                f"another row): {words}") in log
        assert str(tmp_path) not in json.dumps(doc) and "Q1?" not in json.dumps(doc)  # neither folders nor text


def test_the_log_says_why_one_chat_has_no_held_out_samples(tmp_path, tiny_model_dir):
    data = write_jsonl(tmp_path / "chat.jsonl", exported(1, 9, words=2))
    job = tmp_path / "job"
    train.run(make_cfg(job, tiny_model_dir, data, data={"max_tokens": 500, "held_out": {"every": 3, "stable": True}},
                       train={"max_steps": 1, "eval_every": 0, "save_every": 0}))
    assert "all rows belong to one chat or share text" in status(job)["held_out_note"]


def test_a_switched_run_resumes_and_another_rule_is_refused(tmp_path, tiny_model_dir):
    data = write_jsonl(tmp_path / "chats.jsonl", exported(5, 9))
    job = tmp_path / "job"

    def cfg(**over):
        return make_cfg(job, tiny_model_dir, data, data={"max_tokens": 600, "long_sessions": "parts", **over},
                        train={"max_steps": 4, "eval_every": 2, "save_every": 0})
    on = {"duplicates": "drop", "held_out": {"every": 4, "stable": True}}
    train.run(cfg(**on), on_step=stop_at(2))
    before = status(job)["data"]
    for over, name in (({**on, "duplicates": "keep"}, 'data.duplicates: "drop" -> "keep"'),
                       ({**on, "held_out": {"every": 4, "stable": False}}, "data.held_out.stable: true -> false")):
        with pytest.raises(train.ResumeRefused, match=name):
            train.run(cfg(**over), resume=True)
    res = train.run(cfg(**on), resume=True)
    assert res["state"] == "done" and res["resumed_from"] == 2 and status(job)["data"] == {**before, "cache": "hit"}


def test_a_file_that_cannot_be_written_does_not_stop_the_run(tmp_path, tiny_model_dir):
    data = write_jsonl(tmp_path / "train.jsonl", [make_re_sample(f"t-{i}-x", turns=1) for i in range(6)])
    job = tmp_path / "job"
    (job / rows.FILE).mkdir(parents=True)
    res = train.run(make_cfg(job, tiny_model_dir, data, train={"max_steps": 1, "eval_every": 0, "save_every": 0}))
    assert res["state"] == "done" and rows.read(job) is None
    assert f"Could not write {rows.FILE}" in (job / "train.log").read_text(encoding="utf-8")
