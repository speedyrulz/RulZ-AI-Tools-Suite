"""rulzllm.train and the data cache: a run stores the built dataset in <job>/data_cache, a resume loads it, a resume's
lookup writes nothing until its checks passed, --check only reads. CPU, the tiny Qwen3 model."""
from __future__ import annotations

import json
import shutil

import pytest

from rulzllm import train
from rulzllm.data.cache import shared_folder
from test_train_support import make_cfg, status, stop_at, write_cfg


def _files(job):
    return {p.relative_to(job).as_posix(): p.read_bytes() for p in sorted(job.rglob("*")) if p.is_file()}


def _no_building(monkeypatch):
    from rulzllm.data import cutting

    def refuse(*a, **k):
        raise AssertionError("a sample was built although the cache should have been used")

    monkeypatch.setattr(cutting, "encode_conversation", refuse)


def _stopped(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0})
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    return job, cfg


def test_a_run_writes_the_cache_and_a_resume_loads_it(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    job, cfg = _stopped(tmp_path, tiny_model_dir, re_jsonl)
    cache = job / train.DATA_CACHE
    entries = sorted(p.suffix for p in cache.iterdir())
    assert entries == [".json", ".safetensors"]
    assert status(job)["data"]["cache"] == "miss"
    with monkeypatch.context() as m:
        _no_building(m)
        res = train.run(cfg, resume=True)
    assert res["state"] == "done" and res["step"] == 4
    assert status(job)["data"]["cache"] == "hit"
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "(fingerprint " in log and "cache hit)" in log  # the Data line of the resumed run


def test_a_resume_without_its_cache_writes_it_once_the_checks_passed(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _stopped(tmp_path, tiny_model_dir, re_jsonl)
    shutil.rmtree(job / train.DATA_CACHE)
    shutil.rmtree(shared_folder())
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and status(job)["data"]["cache"] == "miss"
    assert sorted(p.suffix for p in (job / train.DATA_CACHE).iterdir()) == [".json", ".safetensors"]


def test_a_refused_resume_leaves_the_job_dir_and_its_cache_as_they_were(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _stopped(tmp_path, tiny_model_dir, re_jsonl)
    shutil.rmtree(job / train.DATA_CACHE)  # the lookup misses: it must not write before the data check
    rows = re_jsonl.read_text(encoding="utf-8").splitlines()
    re_jsonl.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")  # the data changed
    before = _files(job)
    with pytest.raises(train.ResumeRefused, match="the data changed"):
        train.run(cfg, resume=True)
    assert _files(job) == before and not (job / train.DATA_CACHE).exists()


def test_another_process_hits_the_cache(tmp_path, tiny_model_dir, re_jsonl):
    """The key is the same in a new process (a resume is one): `python -m rulzllm.train --check` reads the cache a
    run in this process wrote."""
    import os
    import subprocess
    import sys

    from conftest import APP

    job, cfg = _stopped(tmp_path, tiny_model_dir, re_jsonl)
    path = write_cfg(tmp_path / "run.yaml", cfg)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1", "PYTHONHASHSEED": "12345"}
    p = subprocess.run([sys.executable, "-m", "rulzllm.train", str(path), "--check"], cwd=str(APP),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads(p.stdout.strip().splitlines()[-1])["data"]["cache"] == "hit"


def test_check_reads_the_cache_and_writes_nothing(tmp_path, tiny_model_dir, re_jsonl, capsys, monkeypatch):
    job, cfg = _stopped(tmp_path, tiny_model_dir, re_jsonl)
    path = write_cfg(tmp_path / "run.yaml", cfg)
    before = _files(job)
    with monkeypatch.context() as m:
        _no_building(m)
        assert train.main([str(path), "--check"]) == 0
    ans = json.loads(capsys.readouterr().out.strip())
    assert ans["ok"] is True and ans["data"]["cache"] == "hit" and _files(job) == before
    other = tmp_path / "fresh-job"
    assert train.main([str(path), "--check", "--job-dir", str(other)]) == 0
    ans = json.loads(capsys.readouterr().out.strip())
    assert ans["data"]["cache"] == "shared" and not other.exists()  # the run's, from the folder all runs share
