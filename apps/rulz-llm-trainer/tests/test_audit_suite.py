"""Audit fixes in `rulzllm.suite`, `rulzllm.taskscores` and `rulzllm.export.gguf` (B21-B24, P2). No LLM Suite, no model,
no GPU: a fake LLM Suite over HTTP (from test_suite_client) and temp files."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request
from pathlib import Path

import pytest

from rulzllm import suite, taskscores
from rulzllm.export import gguf as G
from rulzllm.suite import SuiteClient, SuiteError, SuiteNotRunning, SuiteTimeout

# the fake LLM Suite, its fixtures and helpers
from test_suite_client import (FakeSuite, closed_port, client_for, error_file, fake, job,  # noqa: F401
                               no_real_suite_settings, run_scores)

BATCH_GET = "/v1/re/batches/"


def flaky_polls(client: SuiteClient, pattern):
    """Makes GET /v1/re/batches/<id> raise what `pattern(n)` returns (None = let it through) for the n-th poll (from 1);
    returns the list of every poll's outcome."""
    real = client.request
    seen: list[str] = []
    state = {"n": 0}

    def request(method, path, body=None, **kw):
        if method == "GET" and path.startswith(BATCH_GET) and not path.endswith("/stop"):
            state["n"] += 1
            exc = pattern(state["n"])
            seen.append("fail" if exc else "ok")
            if exc:
                raise exc
        return real(method, path, body, **kw)

    client.request = request  # type: ignore[method-assign]
    return seen


def stops(fake_suite: FakeSuite) -> list:
    return [c for c in fake_suite.calls if c[0] == "POST" and c[1].endswith("/stop")]


# ---------- B21: one failed poll must not stop a healthy run ----------

TRANSIENT = [lambda: SuiteTimeout("LLM Suite did not answer in time."),
             lambda: SuiteNotRunning("nothing answers"),
             lambda: SuiteError("boom", 503)]


@pytest.mark.parametrize("make", TRANSIENT)
def test_b21_a_few_failed_polls_then_success_completes_without_a_stop(fake, job, make):
    cli = client_for(fake)
    flaky_polls(cli, lambda n: make() if n in (1, 2, 3) else None)
    doc = taskscores.run_taskscores(job, model="qwen3-8b", adapter="run-step3-lora-f32", set_id="fresh-1", poll=0.001,
                                    client=cli, log=lambda t: None)
    assert doc["status"] == "done"
    assert stops(fake) == []
    assert error_file(job)["status"] == "done"


def test_b21_the_failure_budget_resets_after_a_good_poll(fake, job):
    cli = client_for(fake)
    fake.polls = 3
    # 4 failures, one good poll, 4 failures, ... : never 5 in a row
    flaky_polls(cli, lambda n: SuiteTimeout("slow") if n % 5 != 0 else None)
    doc = taskscores.run_taskscores(job, model="qwen3-8b", adapter="run-step3-lora-f32", set_id="fresh-1", poll=0.001,
                                    client=cli, log=lambda t: None)
    assert doc["status"] == "done" and stops(fake) == []


def test_b21_budget_exhausted_sends_the_stop_and_the_file_says_failed(fake, job):
    cli = client_for(fake)
    seen = flaky_polls(cli, lambda n: SuiteTimeout("LLM Suite did not answer in time."))
    with pytest.raises(taskscores.TaskScoresError):
        taskscores.run_taskscores(job, model="qwen3-8b", adapter="run-step3-lora-f32", set_id="fresh-1", poll=0.001,
                                  client=cli, log=lambda t: None)
    assert len(seen) == 5
    assert len(stops(fake)) == 1 and fake.batches["run1"]["stopped"] == "now"
    saved = error_file(job)
    assert saved["status"] == "failed" and saved["active_batch_id"] is None


def test_b21_a_4xx_is_not_retried(fake, job):
    cli = client_for(fake)
    seen = flaky_polls(cli, lambda n: SuiteError("No such batch run.", 404))
    with pytest.raises(taskscores.TaskScoresError):
        taskscores.run_taskscores(job, model="qwen3-8b", adapter="run-step3-lora-f32", set_id="fresh-1", poll=0.001,
                                  client=cli, log=lambda t: None)
    assert seen == ["fail"]
    assert error_file(job)["status"] == "failed"


def test_b21_waits_grow_up_to_30_seconds_and_the_budget_is_five(fake):
    sleeps: list[float] = []
    cli = SuiteClient(fake.url, "", sleep=sleeps.append)
    bid = fake.make_batch({"label": "x", "setId": "s", "adapters": [], "options": {}})
    seen = flaky_polls(cli, lambda n: SuiteNotRunning("down"))
    with pytest.raises(SuiteNotRunning):
        cli.wait_batch(bid, poll=5.0)
    assert len(seen) == 5
    assert sleeps == [5.0, 10.0, 20.0, 30.0]


def test_b21_the_deadline_message_says_what_happens_next(fake, job):
    fake.polls = 10**9
    with pytest.raises(taskscores.TaskScoresError) as e:
        run_scores(fake, job, timeout=0.05)
    saved = error_file(job)
    assert "did not finish in time" in saved["error"]
    assert "goes on in LLM Suite" not in saved["error"] and "goes on in LLM Suite" not in str(e.value)
    assert "stop" in saved["error"].lower()
    assert fake.batches["run1"]["stopped"] == "now"


# ---------- B22: the progress file and a locked target ----------

def test_b22_a_single_permission_error_on_replace_is_retried(tmp_path, monkeypatch):
    real = os.replace
    calls = {"n": 0}

    def replace(a, b):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("locked by a reader")
        return real(a, b)

    monkeypatch.setattr(os, "replace", replace)
    target = tmp_path / "t" / "scores.json"
    taskscores.write_json(target, {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    assert calls["n"] == 2 and not list(target.parent.glob("*.part"))


def test_b22_a_progress_save_that_keeps_failing_does_not_stop_the_run(fake, job, monkeypatch):
    real = os.replace
    state = {"fail": False}

    def replace(a, b):
        if state["fail"]:
            raise PermissionError("locked by a reader")
        return real(a, b)

    def on_get(bid, n):
        state["fail"] = n == 1  # the first poll's progress save fails every time, later ones work

    fake.on_get_batch = on_get
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(taskscores.time, "sleep", lambda s: None, raising=False)
    doc = run_scores(fake, job)
    assert doc["status"] == "done"
    assert stops(fake) == []
    assert error_file(job)["status"] == "done"


def test_b22_the_final_save_still_raises_when_it_cannot_be_written(tmp_path, monkeypatch):
    def replace(a, b):
        raise PermissionError("locked")

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(taskscores.time, "sleep", lambda s: None, raising=False)
    with pytest.raises(PermissionError):
        taskscores.write_json(tmp_path / "scores.json", {"a": 1})


# ---------- B23: a BOM in LLM Suite's settings.json ----------

def test_b23_engine_path_survives_a_bom(tmp_path):
    folder = tmp_path / "RulZ LLM Suite"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps({"enginePath": "E:/engine"}), encoding="utf-8-sig")
    assert G.suite_engine_path(tmp_path) == Path("E:/engine")


# ---------- B24: local calls bypass the proxy variables ----------

def test_b24_a_local_call_ignores_a_dead_proxy(fake, monkeypatch):
    dead = f"http://127.0.0.1:{closed_port()}"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, dead)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, "_opener", None)  # urlopen builds its default opener once, from the env then
    cli = SuiteClient(fake.url, "")
    assert cli.health()["status"] == "ok"


# ---------- P2: base_fingerprint without re-reading the weights ----------

def reference_fingerprint(base_path) -> str:
    """base_fingerprint as it was before the speed change."""
    base_path = Path(base_path)
    h = hashlib.sha256()
    cfg = base_path / "config.json"
    h.update(cfg.read_bytes() if cfg.is_file() else b"")
    for name in G.TOKENIZER_FILE_NAMES:
        f = base_path / name
        if f.is_file():
            h.update(b"|" + name.encode("utf-8") + b"|")
            h.update(f.read_bytes())
    for p in G.weight_files(base_path):
        h.update(p.name.encode("utf-8"))
        with open(p, "rb") as f:
            while chunk := f.read(16 * 1024 * 1024):
                h.update(chunk)
    return h.hexdigest()[:16]


@pytest.fixture()
def base_dir(tmp_path):
    d = tmp_path / "base"
    d.mkdir()
    (d / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    (d / "model-00001-of-00002.safetensors").write_bytes(os.urandom(5000))
    (d / "model-00002-of-00002.safetensors").write_bytes(os.urandom(3000))
    return d


def count_weight_reads(monkeypatch) -> list[str]:
    reads: list[str] = []
    real_open = open

    def spy(path, *a, **kw):
        if str(path).endswith(".safetensors"):
            reads.append(str(path))
        return real_open(path, *a, **kw)

    monkeypatch.setattr(G, "open", spy, raising=False)
    return reads


def test_p2_same_fingerprint_as_before_and_the_second_call_skips_the_weights(base_dir, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    want = reference_fingerprint(base_dir)
    reads = count_weight_reads(monkeypatch)
    assert G.base_fingerprint(base_dir, cache_dir=cache) == want
    assert len(reads) == 2
    reads.clear()
    assert G.base_fingerprint(base_dir, cache_dir=cache) == want
    assert reads == []
    assert (cache).is_dir() and not any(base_dir.glob("*.json.part")) and sorted(p.name for p in base_dir.iterdir()) == [
        "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json"]


def test_p2_a_changed_weight_file_gives_a_new_fingerprint(base_dir, tmp_path):
    cache = tmp_path / "cache"
    w = base_dir / "model-00001-of-00002.safetensors"
    first = G.base_fingerprint(base_dir, cache_dir=cache)
    stat = w.stat()
    w.write_bytes(os.urandom(5000))  # same size, new content ...
    os.utime(w, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # ... and a new mtime
    second = G.base_fingerprint(base_dir, cache_dir=cache)
    assert second != first and second == reference_fingerprint(base_dir)


def test_p2_a_changed_tokenizer_file_gives_a_new_fingerprint(base_dir, tmp_path):
    cache = tmp_path / "cache"
    first = G.base_fingerprint(base_dir, cache_dir=cache)
    (base_dir / "tokenizer.json").write_text('{"x": 1}', encoding="utf-8")
    assert G.base_fingerprint(base_dir, cache_dir=cache) not in (first, "") and \
        G.base_fingerprint(base_dir, cache_dir=cache) == reference_fingerprint(base_dir)


def test_p2_a_corrupt_sidecar_is_ignored(base_dir, tmp_path):
    cache = tmp_path / "cache"
    want = G.base_fingerprint(base_dir, cache_dir=cache)
    sidecars = [p for p in cache.iterdir() if p.is_file()]
    assert sidecars
    for p in sidecars:
        p.write_bytes(b"\x00{not json")
    assert G.base_fingerprint(base_dir, cache_dir=cache) == want == reference_fingerprint(base_dir)
    for p in sidecars:
        p.write_text(json.dumps({"entries": {"k": 5}, "version": "x"}), encoding="utf-8")
    assert G.base_fingerprint(base_dir, cache_dir=cache) == want


def test_p2_a_lying_sidecar_for_other_files_is_not_used(base_dir, tmp_path):
    cache = tmp_path / "cache"
    G.base_fingerprint(base_dir, cache_dir=cache)
    other = tmp_path / "other"
    other.mkdir()
    (other / "model.safetensors").write_bytes(os.urandom(100))
    assert G.base_fingerprint(other, cache_dir=cache) == reference_fingerprint(other)


def test_p2_without_a_cache_dir_nothing_is_written(base_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    monkeypatch.delenv("RULZ_LLM_TRAINER_CACHE", raising=False)
    assert G.base_fingerprint(base_dir) == reference_fingerprint(base_dir)
    assert not (tmp_path / "la").exists()
