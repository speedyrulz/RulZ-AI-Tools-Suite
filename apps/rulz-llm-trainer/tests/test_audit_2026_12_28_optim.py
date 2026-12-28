"""Optimization audit of 2026-12-28: the prepared data that all runs share (rulzllm.data.cache), the worker processes
of a large source (rulzllm.data.pool), and the helpers that exist once (rulzllm.system, rulzllm.keep). CPU, tiny model.
The page's part is in test_webui_audit_2026_12_28_optim.py."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import rulzllm.data as data
from conftest import APP, make_re_sample, write_jsonl
from rulzllm import prepare, train
from rulzllm.data import build_dataset, cache, cutting
from test_train_support import make_cfg, status, write_cfg


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """The folder all runs share, empty and of this test alone."""
    monkeypatch.setenv("RULZ_LLM_TRAINER_CACHE", str(tmp_path / "app cache"))
    return tmp_path / "app cache" / "prepared-data"


@pytest.fixture
def builds(monkeypatch):
    """One entry for every time a dataset is really built."""
    calls, build = [], data._build

    def counted(*a, **k):
        calls.append(1)
        return build(*a, **k)

    monkeypatch.setattr(data, "_build", counted)
    return calls


def same_build(a, b) -> bool:
    strip = ("cache", "cache_key")
    reports = [json.loads(json.dumps({k: v for k, v in x.report.items() if k not in strip})) for x in (a, b)]
    return (a.train, a.held_out, a.fingerprint, a.rows, reports[0]) == \
        (b.train, b.held_out, b.fingerprint, b.rows, reports[1])


# ------------------------------------------------------------------------------------------------ the shared data
def test_the_data_check_the_fit_checks_and_two_runs_prepare_the_data_once(tmp_path, tiny_model_dir, re_jsonl, builds,
                                                                          shared, capsys):
    def cfg(job, **over):
        return make_cfg(tmp_path / job, tiny_model_dir, re_jsonl, train={"max_steps": 1, "eval_every": 0, **over})

    config = write_cfg(tmp_path / "check.yaml", cfg("checks/data-1"))
    assert prepare.main([str(config), "--inspect", str(tmp_path / "inspection")]) == 0  # the Data page's check
    printed = json.loads(capsys.readouterr().out)
    fit = train.fit_check(cfg("checks/fit-1"))
    assert train.run(cfg("run-a"))["state"] == "done"
    train.fit_check(cfg("checks/fit-2"))
    assert train.run(cfg("run-b", lr=5e-5))["state"] == "done"
    assert len(builds) == 1

    assert fit["data_cache"] == "shared" and "cache" not in printed
    prints = {status(tmp_path / j)["data"]["fingerprint"] for j in ("run-a", "run-b")}
    assert prints == {printed["fingerprint"]}
    for job in ("run-a", "run-b"):  # each run has its own copy: the WebUI reads it, and a resume needs no other folder
        assert sorted(p.suffix for p in (tmp_path / job / train.DATA_CACHE).iterdir()) == [".json", ".safetensors"]
    assert not (tmp_path / "checks").exists()
    assert len(list(shared.iterdir())) == 2


def test_a_run_whose_own_copy_is_gone_takes_the_shared_one_and_keeps_it(tmp_path, tiny_model_dir, re_jsonl, builds,
                                                                        shared):
    from test_train_support import stop_at

    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0})
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    for p in (tmp_path / "job" / train.DATA_CACHE).iterdir():
        p.unlink()
    assert train.run(cfg, resume=True)["state"] == "done" and len(builds) == 1
    assert status(tmp_path / "job")["data"]["cache"] == "shared"
    assert len(list((tmp_path / "job" / train.DATA_CACHE).iterdir())) == 2


def build_shared(tok, path, shared, **kw):
    cfg = {"sources": [{"path": str(path), "kind": "re"}], "held_out": {"every": 4}, **kw}
    return build_dataset(cfg, tok, max_tokens=2048, shared_dir=shared)


def test_the_shared_copy_is_the_same_build(tiny_tokenizer, re_jsonl, shared, builds):
    plain = build_dataset({"sources": [{"path": str(re_jsonl), "kind": "re"}], "held_out": {"every": 4}},
                          tiny_tokenizer, max_tokens=2048)
    first, again = (build_shared(tiny_tokenizer, re_jsonl, shared) for _ in range(2))
    assert (first.report["cache"], again.report["cache"]) == ("miss", "shared") and len(builds) == 2
    assert same_build(plain, first) and same_build(first, again)


def test_a_damaged_shared_copy_is_replaced(tiny_tokenizer, re_jsonl, shared, builds):
    first = build_shared(tiny_tokenizer, re_jsonl, shared)
    [arrays] = shared.glob("*.safetensors")
    raw = arrays.read_bytes()
    arrays.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert build_shared(tiny_tokenizer, re_jsonl, shared).report["cache"] == "miss"
    again = build_shared(tiny_tokenizer, re_jsonl, shared)
    assert again.report["cache"] == "shared" and same_build(first, again) and len(builds) == 2


def test_data_that_changed_while_it_was_read_is_not_shared(tiny_tokenizer, re_jsonl, shared, monkeypatch):
    build, before = data._build, re_jsonl.read_bytes()

    def changing(*a, **k):
        re_jsonl.write_bytes(before + before.splitlines(keepends=True)[0])
        return build(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(data, "_build", changing)
        build_shared(tiny_tokenizer, re_jsonl, shared)
    assert not (shared.exists() and any(shared.iterdir()))
    re_jsonl.write_bytes(before)  # (as it was: a copy under the first key would now be taken for it)
    assert build_shared(tiny_tokenizer, re_jsonl, shared).report["total"]["read"] == 12


def test_data_too_large_for_the_shared_folder_is_not_written_there(tmp_path, tiny_tokenizer, re_jsonl, shared,
                                                                   monkeypatch):
    """It would be deleted at once, after gigabytes were written, at every check and run."""
    save, saved = cache.save, []

    def noted(folder, *a, **k):
        saved.append(folder)
        return save(folder, *a, **k)

    monkeypatch.setattr(cache, "save", noted)
    monkeypatch.setattr(cache, "SHARED_BYTES", 1000)
    cfg = {"sources": [{"path": str(re_jsonl), "kind": "re"}], "held_out": {"every": 4}}
    job = tmp_path / "job"
    build = build_dataset(cfg, tiny_tokenizer, max_tokens=2048, cache_dir=job, shared_dir=shared)
    assert sum(len(s.input_ids) for s in build.train) > 1000 and saved == [job]


def entry(folder, n: int, *, days: float = 0.0, size: int = 10):
    """A made-up entry of the shared folder, last used `days` ago."""
    key = f"{n:064x}"
    for suffix in ("safetensors", "json"):
        p = folder / f"{key}.{suffix}"
        p.write_bytes(b"x" * size)
        os.utime(p, (time.time() - days * 86400 - n,) * 2)
    return key


def test_the_shared_folder_stays_small_and_leaves_other_files_alone(shared, monkeypatch):
    shared.mkdir(parents=True)
    monkeypatch.setattr(cache, "SHARED_KEEP", 3)
    monkeypatch.setattr(cache, "SHARED_BYTES", 1000)
    others = [shared / n for n in ("notes.json", "model.safetensors", f"{1:063x}.json", f"{1:064x}.json.bak")]
    for p in others:
        p.write_text("mine", encoding="utf-8")
        os.utime(p, (1, 1))
    old_tmp, new_tmp = shared / f"{9:064x}.json.1-abc.tmp", shared / f"{9:064x}.json.2-abc.tmp"
    lone, new_lone = shared / f"{10:064x}.safetensors", shared / f"{11:064x}.safetensors"
    for p in (old_tmp, new_tmp, lone, new_lone):
        p.write_bytes(b"x")
    for p in (old_tmp, lone):
        os.utime(p, (time.time() - 2 * 86400,) * 2)
    a, b, c, d = (entry(shared, n) for n in (1, 2, 3, 4))
    assert cache.prune_shared(shared) == [d]  # used longest ago, of more than SHARED_KEEP
    assert not old_tmp.exists() and not lone.exists() and new_tmp.exists() and new_lone.exists()  # (being written)
    entry(shared, 2, size=490)
    assert cache.prune_shared(shared) == [c]  # 20 + 980 bytes are the most there may be
    entry(shared, 1, size=900)  # too large alone: it goes, not the others for it
    assert cache.prune_shared(shared) == [a] and (shared / f"{b}.json").exists()
    entry(shared, 2, days=cache.SHARED_DAYS + 1)
    assert cache.prune_shared(shared) == [b]
    assert all(p.exists() for p in others)
    assert sorted(shared.iterdir()) == sorted([*others, new_tmp, new_lone])
    assert cache.prune_shared(shared / "not there") == []


def test_what_is_used_stays_and_a_look_at_other_data_clears_up(tmp_path, tiny_tokenizer, re_jsonl, shared):
    other = write_jsonl(tmp_path / "other.jsonl", [make_re_sample(f"s1-x-{i:03d}") for i in range(4)])
    build_shared(tiny_tokenizer, re_jsonl, shared)
    build_shared(tiny_tokenizer, other, shared)
    old = time.time() - (cache.SHARED_DAYS + 1) * 86400
    for p in shared.iterdir():
        os.utime(p, (old, old))
    assert build_shared(tiny_tokenizer, re_jsonl, shared).report["cache"] == "shared"  # used now, so it is not old
    assert len(list(shared.iterdir())) == 2  # the other one is gone
    assert build_shared(tiny_tokenizer, re_jsonl, shared).report["cache"] == "shared"


def test_two_writers_of_the_same_data_leave_a_whole_entry(tiny_tokenizer, re_jsonl, shared, monkeypatch):
    """Their files get mixed (one's arrays, the other's JSON) and still fit."""
    build = build_dataset({"sources": [{"path": str(re_jsonl), "kind": "re"}], "held_out": {"every": 4}},
                          tiny_tokenizer, max_tokens=2048)
    key = cache.cache_key({"sources": [{"path": str(re_jsonl), "kind": "re"}], "held_out": {"every": 4}},
                          tiny_tokenizer, max_tokens=2048)
    replace, arrays = cache._replace, []

    def slow(tmp, path):  # the second writer comes in between the first one's two files
        if path.suffix == ".json" and not arrays:
            arrays.append(path.with_suffix(".safetensors").read_bytes())
            cache.save(shared, key, build, shared=True)
            arrays.append(path.with_suffix(".safetensors").read_bytes())
        replace(tmp, path)

    monkeypatch.setattr(cache, "_replace", slow)
    for _ in range(20):  # (metadata with more than one name was written in a random order)
        arrays.clear()
        assert cache.save(shared, key, build, shared=True)
        assert arrays[0] == arrays[1]
    assert build_shared(tiny_tokenizer, re_jsonl, shared).report["cache"] == "shared"


def test_two_processes_can_prepare_the_same_data_at_once(tmp_path, tiny_model_dir, re_jsonl, shared):
    cfg = write_cfg(tmp_path / "run.yaml", make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    both = [subprocess.Popen([sys.executable, "-m", "rulzllm.prepare", str(cfg)], cwd=str(APP), text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
            for _ in range(2)]
    said = [p.communicate(timeout=300) for p in both]
    assert [p.returncode for p in both] == [0, 0], said
    assert said[0][0] == said[1][0]
    assert sorted(p.suffix for p in shared.iterdir()) == [".json", ".safetensors"]
    assert train.check(cfg)["data"]["cache"] == "shared"


# ------------------------------------------------------------------------------------------------ worker processes
def mixed_rows() -> list[dict]:
    """Rows of every kind: short, cut, with later parts, refused, repeated, and a chat export's."""
    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + 5 * (i % 4), filler=1 + i % 3) for i in range(14)]
    rows.append({"messages": [{"role": "user", "content": "No answer to this."}]})  # nothing to train
    rows.append(rows[1])
    rows.append(make_re_sample("s1-keygen-900", turns=2, filler=40))  # not even the first turn fits
    export = make_re_sample("s1-keygen-901", turns=14)
    export["meta"] = {"chat": "c9"}  # (formats.is_chat_export)
    return [*rows, export]


@pytest.fixture
def pool(monkeypatch):
    """The workers, two of them for a source of any size, with a few rows at a time."""
    from rulzllm.data import pool

    monkeypatch.setattr(pool, "workers", lambda src: 2)
    monkeypatch.setattr(data, "WORKER_ROWS", 3)
    return pool


def not_here(monkeypatch):
    """This process must not encode a conversation itself."""
    for name in ("encode_conversation", "later_parts"):
        monkeypatch.setattr(cutting, name, lambda *a, **k: pytest.fail("encoded in the building process"))


@pytest.mark.parametrize("mode", cutting.LONG_SESSIONS)
def test_worker_processes_make_the_same_data(tmp_path, tiny_tokenizer, pool, monkeypatch, mode):
    from rulzllm.datainspect import Collector

    path = write_jsonl(tmp_path / "train.jsonl", mixed_rows())
    cfg = {"sources": [{"path": str(path), "kind": "auto"}], "long_sessions": mode, "held_out": {"every": 4}}
    with monkeypatch.context() as m:
        m.setattr(pool, "workers", lambda src: 0)
        alone, seen = build_dataset(cfg, tiny_tokenizer, max_tokens=1200), Collector()
        data._build(cfg, tiny_tokenizer, max_tokens=1200, collector=seen)
    assert alone.train and alone.held_out and alone.report["total"]["refused"]
    if mode == "parts":
        assert any(s.cut == cutting.LATER_PART for s in alone.train)
    not_here(monkeypatch)
    watched = Collector()
    assert same_build(alone, build_dataset(cfg, tiny_tokenizer, max_tokens=1200))
    assert same_build(alone, data._build(cfg, tiny_tokenizer, max_tokens=1200, collector=watched))
    assert (watched.kept, watched.refused, watched.parts) == (seen.kept, seen.refused, seen.parts)


@pytest.mark.parametrize("how", ["no python", "a tokenizer that stays here", "killed on the way"])
def test_without_the_workers_the_build_goes_on_by_itself(tmp_path, tiny_tokenizer, pool, monkeypatch, caplog, how):
    path = write_jsonl(tmp_path / "train.jsonl", [make_re_sample(f"s1-keygen-{i:03d}", turns=8) for i in range(30)])
    cfg = {"sources": [{"path": str(path), "kind": "re"}], "long_sessions": "parts"}
    with monkeypatch.context() as m:
        m.setattr(pool, "workers", lambda src: 0)
        alone = build_dataset(cfg, tiny_tokenizer, max_tokens=1200)
    started, taken = [], []
    if how == "no python":
        monkeypatch.setattr(pool.sys, "executable", str(tmp_path / "no such python"))
    elif how == "killed on the way":
        start, unpacked = pool._Workers._start, pool._unpacked

        def noted(self):
            started.append(start(self))
            return started[-1]

        def then_kill(enc):  # 30 groups of one row, 4 of them on their way at most: the others find no worker
            taken.append(enc)
            for p in started:
                p.kill()
            return unpacked(enc)

        monkeypatch.setattr(data, "WORKER_ROWS", 1)
        monkeypatch.setattr(pool._Workers, "_start", noted)
        monkeypatch.setattr(pool, "_unpacked", then_kill)
    else:
        monkeypatch.setattr(tiny_tokenizer, "of_this_process", lambda: 0, raising=False)  # cannot be pickled
    with caplog.at_level(logging.INFO, logger="rulzllm"):
        assert same_build(alone, build_dataset(cfg, tiny_tokenizer, max_tokens=1200))
    assert "the worker processes failed" in caplog.text
    assert bool(taken) == bool(started) == (how == "killed on the way")
    assert all(p.poll() is not None for p in started)


def test_small_data_and_small_computers_start_no_workers(tiny_tokenizer, re_jsonl, monkeypatch):
    from rulzllm.data import pool

    monkeypatch.setattr(pool._Workers, "__init__", lambda *a: pytest.fail("a worker was started"))
    assert build_shared(tiny_tokenizer, re_jsonl, None).train
    ram = SimpleNamespace(available=64 * 1024 ** 3)
    monkeypatch.setattr(pool.system, "psutil", SimpleNamespace(virtual_memory=lambda: ram))
    src = SimpleNamespace(file=re_jsonl)
    monkeypatch.setattr(pool.os, "cpu_count", lambda: 16)
    assert pool.workers(src) == 0
    monkeypatch.setattr(pool, "LEAST_BYTES", re_jsonl.stat().st_size)
    assert pool.workers(src) == pool.MOST_WORKERS
    ram.available = 3 * 1024 ** 3
    assert pool.workers(src) == 3
    ram.available = 1.5 * 1024 ** 3
    assert pool.workers(src) == 0
    ram.available = 64 * 1024 ** 3
    for cores, want in ((None, 0), (1, 0), (2, 0), (4, 3), (6, 5), (64, 6)):
        monkeypatch.setattr(pool.os, "cpu_count", lambda: cores)
        assert pool.workers(src) == want
    assert pool.workers(SimpleNamespace(file=re_jsonl.with_name("gone.jsonl"))) == 0


KILLED_PARENT = """
import json, sys, time
sys.path[:0] = {path!r}
from types import SimpleNamespace
from transformers import AutoTokenizer
from rulzllm.data import pool

made, start = [], pool._Workers._start
def noted(self):
    made.append(start(self))
    return made[-1]
pool._Workers._start = noted
rows = [SimpleNamespace(meta={{}}, **json.loads(line)) for line in {rows!r}]
work = pool.encode(([r] for r in rows * 200), AutoTokenizer.from_pretrained({model!r}), 2, max_tokens=1200,
                   long_sessions="parts", messages=False)
while len(made) < 2:
    next(work)
import psutil
print(json.dumps([[p.pid, psutil.Process(p.pid).create_time()] for p in made]), flush=True)
time.sleep(600)
"""


def test_the_workers_end_when_the_building_process_is_killed(tmp_path, tiny_model_dir):
    from rulzllm.system import process_alive

    rows = [json.dumps({k: v for k, v in make_re_sample(f"s1-keygen-{i:03d}", turns=8).items() if k != "meta"})
            for i in range(6)]
    code = KILLED_PARENT.format(path=[str(APP)], rows=rows, model=str(tiny_model_dir))
    script = tmp_path / "builder.py"
    script.write_text(code, encoding="utf-8")
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, cwd=str(APP), text=True)
    try:
        started = json.loads(parent.stdout.readline())
        assert len(started) == 2 and all(process_alive(*p) for p in started)
    finally:
        parent.kill()
        parent.communicate()
    end = time.monotonic() + 60
    while any(process_alive(*p) for p in started) and time.monotonic() < end:
        time.sleep(0.05)
    assert not any(process_alive(*p) for p in started)


# ------------------------------------------------------------------------------------------------ one of each helper
def test_the_helper_asks_no_windows_process_for_its_status(monkeypatch):
    """`status()` walks the whole process table on Windows, and there are no zombies to find."""
    import psutil

    from rulzllm import helper

    class Running:
        def __init__(self, pid):
            assert pid == 4242

        def create_time(self):
            return 100.0

        def is_running(self):
            return True

        def status(self):
            raise AssertionError("asked for the status")

    monkeypatch.setattr(psutil, "Process", Running)
    monkeypatch.setattr(sys, "platform", "win32")
    assert helper.process_alive(4242, 100.0) and not helper.process_alive(4242, 200.0)


def test_there_is_one_of_each_process_and_file_helper():
    from rulzllm import helper, system, taskstats
    from rulzllm.webui import jobs

    assert helper.process_alive is jobs.process_alive is system.process_alive
    assert helper.read_json is jobs.read_json is taskstats.read_json is system.read_json
    assert helper.create_time_of is jobs._create_time is system.create_time_of


@pytest.mark.parametrize("writer, tries, waits", [("status", 6, 0.05), ("taskscores", 6, 0.05), ("cache", 6, 0.05),
                                                  ("settings", 15, 0.02), ("votes", 15, 0.02), ("record", 15, 0.02)])
def test_a_file_in_use_is_tried_again_as_often_as_before(tmp_path, monkeypatch, writer, tries, waits):
    from rulzllm import keep, status, taskscores
    from rulzllm.webui import jobs, settings, votes

    out = tmp_path / "out.json"
    tmp = tmp_path / "out.tmp"
    tmp.write_text("{}", encoding="utf-8")
    said = status.StatusWriter(tmp_path, "run", 1)
    write = {"status": lambda: said.write(force=True),  # (logs it: a run does not end because of it)
             "taskscores": lambda: taskscores.write_json(out, {}),
             "cache": lambda: cache._replace(tmp, out),
             "settings": lambda: settings._replace_retrying(tmp, out),
             "votes": lambda: votes._atomic_write(out, []),
             "record": lambda: jobs._write_record_locked(out, tmp, {})}[writer]
    slept, asked = [], []

    def in_use(src, dst):
        asked.append(1)
        raise PermissionError(13, "in use")

    monkeypatch.setattr(keep, "os", SimpleNamespace(**{**vars(os), "replace": in_use}))
    monkeypatch.setattr(keep, "time", SimpleNamespace(sleep=slept.append))
    with contextlib.suppress(PermissionError):
        write()
    assert len(asked) == tries and slept == pytest.approx([waits * n for n in range(1, tries)])
