"""Regression tests of the core audit (B1, B2, B13-B20, B25): the trainer's STOP handling, the data layer and the
evaluation helpers. CPU only, the tiny Qwen3 from conftest."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pytest

from conftest import make_re_sample, write_jsonl
from rulzllm import checkpoint as ckptio
from rulzllm import train
from test_train_support import make_cfg, status, stop_at, write_cfg

APP = Path(__file__).resolve().parents[1]


def _chat_rows(n=6):
    return [{"messages": [{"role": "user", "content": f"Question {i}?"},
                          {"role": "assistant", "content": f"Answer {i}."}]} for i in range(n)]


# ------------------------------------------------------------------------------------------------ B1: STOP file
def _stopped_job(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0})
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    assert (job / "STOP").exists()
    return job, cfg


def test_b1_a_stop_pressed_after_the_process_started_is_kept(tmp_path, tiny_model_dir, re_jsonl):
    """A STOP whose mtime is newer than this process's start is the user's, pressed during the resume's checks: the
    run must honour it (stopped before training; the checkpoint of the earlier stop stands) and keep the file."""
    job, cfg = _stopped_job(tmp_path, tiny_model_dir, re_jsonl)
    later = time.time() + 3600  # "written after the trainer started"
    os.utime(job / "STOP", (later, later))
    res = train.run(cfg, resume=True)
    assert res["state"] == "stopped"  # (before training: the phase check; no step ran)
    assert len(status(job)["losses"]) <= 2 and not (job / "checkpoints" / "step-3").exists()
    assert (job / "STOP").exists()
    assert ckptio.list_steps(job) == [2]
    assert status(job)["state"] == "stopped"
    assert "STOP file" in (job / "train.log").read_text(encoding="utf-8")


def test_b1_an_old_stop_is_removed_and_the_resume_trains(tmp_path, tiny_model_dir, re_jsonl):
    """A STOP from before the process started (an earlier stop) is stale: removed, the resume trains to the end.
    Run as the CLI (a fresh process), the way the WebUI starts it."""
    import subprocess
    import sys

    job, cfg = _stopped_job(tmp_path, tiny_model_dir, re_jsonl)
    old = time.time() - 3600
    os.utime(job / "STOP", (old, old))
    path = write_cfg(tmp_path / "cfg.yaml", cfg)
    p = subprocess.run([sys.executable, "-B", "-m", "rulzllm.train", str(path), "--job-dir", str(job), "--resume"],
                        cwd=str(APP), capture_output=True, text=True, timeout=600,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert p.returncode == 0, p.stdout + p.stderr
    assert not (job / "STOP").exists()
    assert status(job)["state"] == "done" and status(job)["step"] == 4


def test_b1_a_stop_between_two_runs_of_one_process_is_still_removed(tmp_path, tiny_model_dir, re_jsonl):
    """In one process (tests, a notebook) the earlier stop's file is older than the second run's start."""
    job, cfg = _stopped_job(tmp_path, tiny_model_dir, re_jsonl)
    time.sleep(0.05)
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and not (job / "STOP").exists()


# ------------------------------------------------------------------------------------------------ B13
def test_b13_chat_only_data_with_a_small_max_tokens_builds(tmp_path, tiny_tokenizer):
    from rulzllm.data import DataError, build_dataset

    chat = write_jsonl(tmp_path / "chat.jsonl", _chat_rows())
    build = build_dataset({"sources": [{"path": str(chat)}]}, tiny_tokenizer, max_tokens=256)  # text_overlap 256
    assert len(build.train) + len(build.held_out) == 6
    # a text source still refuses it, with the same message
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("The river ran past the mill. " * 20, encoding="utf-8")
    with pytest.raises(DataError, match=r"data\.text_overlap \(256\) must be below the text window \(256"):
        build_dataset({"sources": [{"path": str(chat)}, {"path": str(tmp_path / "docs")}]}, tiny_tokenizer,
                      max_tokens=256)


# ------------------------------------------------------------------------------------------------ B14
def test_b14_a_jsonl_whose_first_row_starts_with_a_bracket_is_read_by_lines(tmp_path):
    from rulzllm.data import formats

    rows = _chat_rows(3)
    p = tmp_path / "mixed.jsonl"
    p.write_text('["a note"]\n' + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    src = formats.read_source(p, "chat")
    assert src.read == 4 and len(src.rows) == 3 and src.refused == {formats.REFUSE_NOT_OBJECT: 1}
    assert [r.index for r in src.rows] == [2, 3, 4]


def test_b14_a_json_array_and_a_broken_array_behave_as_before(tmp_path):
    from rulzllm.data import formats

    arr = tmp_path / "rows.json"
    arr.write_text(json.dumps(_chat_rows(3), indent=1), encoding="utf-8")
    src = formats.read_source(arr, "auto")
    assert src.kind == "chat" and len(src.rows) == 3 and [r.index for r in src.rows] == [1, 2, 3]
    broken = tmp_path / "broken.json"
    broken.write_text('[\n {"messages": [\n', encoding="utf-8")
    src = formats.read_source(broken, "chat")
    assert src.read == 1 and not src.rows and src.refused == {formats.REFUSE_JSON: 1}


# ------------------------------------------------------------------------------------------------ B15
def _latin1_file(tmp_path, name="bad.jsonl"):
    p = tmp_path / name
    p.write_bytes(b'{"messages": [{"role": "user", "content": "caf\xe9"}, {"role": "assistant", "content": "ok"}]}\n')
    return p


def test_b15_a_non_utf8_source_raises_a_data_error_naming_the_file(tmp_path, tiny_tokenizer):
    from rulzllm.data import DataError, build_dataset, formats

    p = _latin1_file(tmp_path)
    with pytest.raises(DataError, match=r"bad\.jsonl.*not UTF-8"):
        formats.read_source(p, "chat")
    with pytest.raises(DataError, match=r"bad\.jsonl.*not UTF-8"):
        build_dataset({"sources": [{"path": str(p)}]}, tiny_tokenizer, max_tokens=512)
    with pytest.raises(DataError, match=r"bad\.jsonl.*not UTF-8"):  # through the cache's key (kind auto)
        build_dataset({"sources": [{"path": str(p)}]}, tiny_tokenizer, max_tokens=512,
                      cache_dir=tmp_path / "cache")


def test_b15_a_non_utf8_pairs_sidecar_is_skipped_with_a_warning(tmp_path, caplog):
    from rulzllm.data import formats

    folder = tmp_path / "export"
    folder.mkdir()
    write_jsonl(folder / "train.jsonl", _chat_rows(3))
    (folder / "pairs.jsonl").write_bytes(b'{"prompt": "caf\xe9", "chosen": "a", "rejected": "b"}\n')
    with caplog.at_level(logging.WARNING, logger="rulzllm"):
        src = formats.read_source(folder, "writing")
    assert len(src.rows) == 3 and "pairs" not in src.extra
    assert any("pairs.jsonl" in r.getMessage() and "UTF-8" in r.getMessage() for r in caplog.records)
    (folder / "pairs.jsonl").write_text('{"prompt": "p", "chosen": "a", "rejected": "b"}\n', encoding="utf-8")
    (folder / "manifest.json").write_bytes(b'{"project": "caf\xe9"}')
    src = formats.read_source(folder, "writing")
    assert src.extra["pairs"] == 1 and "manifest" not in src.extra


# ------------------------------------------------------------------------------------------------ B16
def _built(tmp_path, tiny_tokenizer):
    from rulzllm.data import build_dataset

    chat = write_jsonl(tmp_path / "chat.jsonl", _chat_rows(8))
    return build_dataset({"sources": [{"path": str(chat)}]}, tiny_tokenizer, max_tokens=512)


def test_b16_prune_skips_a_file_that_vanished(tmp_path, tiny_tokenizer, monkeypatch):
    from rulzllm.data import cache

    build = _built(tmp_path, tiny_tokenizer)
    d = tmp_path / "cache"
    for k in ("a" * 8, "b" * 8):
        assert cache.save(d, k, build) is not None
    real = Path.glob

    def glob(self, pattern):
        yield from real(self, pattern)
        if pattern == "*.json":
            yield self / "ghost.json"  # listed, deleted before its stat

    monkeypatch.setattr(Path, "glob", glob)
    assert cache.prune(d, keep=3) == []


def test_b16_a_prune_failure_does_not_fail_save(tmp_path, tiny_tokenizer, monkeypatch):
    from rulzllm.data import cache

    build = _built(tmp_path, tiny_tokenizer)
    d = tmp_path / "cache"
    cache.save(d, "c" * 8, build)
    real = Path.glob

    def glob(self, pattern):
        if pattern == "*.safetensors":
            raise PermissionError("locked")
        yield from real(self, pattern)
        if pattern == "*.json":
            yield self / "ghost.json"

    monkeypatch.setattr(Path, "glob", glob)
    assert cache.save(d, "d" * 8, build) is not None  # the entry is written whatever prune does
    monkeypatch.undo()
    assert (d / ("d" * 8 + ".json")).is_file()


# ------------------------------------------------------------------------------------------------ B17
def test_b17_the_backend_serialisation_is_part_of_the_identity_next_to_the_files(tmp_path):
    from rulzllm.data import cache

    folder = tmp_path / "tok"
    folder.mkdir()
    (folder / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class Backend:
        def __init__(self, s):
            self.s = s

        def to_str(self):
            return self.s

    class Tok:
        all_special_tokens = ["<a>"]

        def __init__(self, s):
            self.name_or_path = str(folder)
            self.backend_tokenizer = Backend(s)

        def __len__(self):
            return 3

    a, b = cache.tokenizer_identity(Tok("vocab one")), cache.tokenizer_identity(Tok("vocab two"))
    assert a["files"] and a["backend"] is not None
    assert a != b  # a vocab file the file list does not name changes the key


# ------------------------------------------------------------------------------------------------ B18
def test_b18_a_later_count_without_an_assistant_turn_keeps_the_middle_refusal(tiny_tokenizer):
    from rulzllm.data import cutting

    big = "The river ran past the mill and the miller counted sacks of grain. " * 12
    msgs = [{"role": "user", "content": "Start."},
            {"role": "assistant", "content": "Ok."},
            {"role": "user", "content": "Next."},
            {"role": "assistant", "content": big},
            {"role": "user", "content": "Thanks."}]
    r = cutting.encode_conversation(tiny_tokenizer, msgs, None, max_tokens=120, long_sessions="middle")
    assert isinstance(r, cutting.Refusal) and r.reason == cutting.REFUSE_LONG_MIDDLE


# ------------------------------------------------------------------------------------------------ B19
def test_b19_alpaca_needs_string_instruction_and_output(tmp_path):
    from rulzllm.data import formats

    row = _chat_rows(1)[0]
    p = write_jsonl(tmp_path / "chat.jsonl", [{**row, "instruction": None, "output": None}])
    assert formats.detect_rows(p) == "chat"
    p = write_jsonl(tmp_path / "alp.jsonl", [{"instruction": "Say hi", "input": "", "output": "hi"}])
    assert formats.detect_rows(p) == "alpaca"
    p = write_jsonl(tmp_path / "both.jsonl", [{**row, "instruction": "Say hi", "output": "hi"}])
    assert formats.detect_rows(p) == "alpaca"  # both strings: the detection order is unchanged
    p = write_jsonl(tmp_path / "num.jsonl", [{"instruction": "Say hi", "output": 3}])
    with pytest.raises(formats.DataError):
        formats.detect_rows(p)


# fingerprints of builds made before this audit's data changes (tiny tokenizer, max_tokens 2048): they must not move
BASELINE_FINGERPRINTS = {
    "re": "5833aa299a9a66149526687b940523062eae2b44953cee566befee198f8ce03b",
    "chat": "e39457462b7714afda05556a27039856c81835572ad98bc4674c65df7d280c51",
    "sharegpt": "824a56697b261e78ccd40be54617f009b8d2d20e41b464ec4fb9793447a55f5a",
    "alpaca": "609fbc46314d5f2465e811ddfaf4e46b89ba55cb728c4ba5ee8eef5f848114e6",
    "text": "74b90970e8a7c65e53755c788644238783f27ace81ac33162cbf8e000d9efceb",
    "writing": "ca64f84faa39d3078a31932a5bf1014f8d28c7f87ac5f16e6d9c6daa89dcc4e8",
}


def _fixture_builds(tmp_path, tok):
    from rulzllm.data import build_dataset

    out = {}
    re = write_jsonl(tmp_path / "re.jsonl", [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3) for i in range(12)])
    out["re"] = build_dataset({"sources": [{"path": str(re)}]}, tok, max_tokens=2048)
    out["chat"] = build_dataset({"sources": [{"path": str(write_jsonl(tmp_path / "chat.jsonl", _chat_rows(20)))}]},
                                tok, max_tokens=2048)
    share = write_jsonl(tmp_path / "share.jsonl", [{"conversations": [{"from": "human", "value": f"Q{i}?"},
                                                                         {"from": "gpt", "value": f"A{i}."}]}
                                                      for i in range(10)])
    out["sharegpt"] = build_dataset({"sources": [{"path": str(share)}]}, tok, max_tokens=2048)
    alp = write_jsonl(tmp_path / "alp.jsonl", [{"instruction": f"Say {i}", "input": "", "output": f"{i}"}
                                                  for i in range(10)])
    out["alpaca"] = build_dataset({"sources": [{"path": str(alp)}]}, tok, max_tokens=2048)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("The river ran past the mill and the miller counted sacks of grain. " * 30,
                                encoding="utf-8")
    out["text"] = build_dataset({"sources": [{"path": str(docs)}], "text_window": 512, "text_overlap": 64}, tok,
                                max_tokens=2048)
    wr = tmp_path / "writing"
    wr.mkdir()
    write_jsonl(wr / "train.jsonl", _chat_rows(10))
    (wr / "pairs.jsonl").write_text(json.dumps({"prompt": "p", "chosen": "a", "rejected": "b"}) + "\n",
                                    encoding="utf-8")
    out["writing"] = build_dataset({"sources": [{"path": str(wr)}]}, tok, max_tokens=2048)
    return out


def test_b19_existing_builds_keep_their_fingerprints(tmp_path, tiny_tokenizer):
    got = {k: b.fingerprint for k, b in _fixture_builds(tmp_path, tiny_tokenizer).items()}
    assert got == BASELINE_FINGERPRINTS, json.dumps(got, indent=1)


# ------------------------------------------------------------------------------------------------ B20
def test_b20_training_index_does_not_read_a_text_source(tmp_path, tiny_tokenizer, monkeypatch):
    from types import SimpleNamespace

    from rulzllm.data import build_dataset, formats
    from rulzllm.evals import preference

    chat = write_jsonl(tmp_path / "chat.jsonl", _chat_rows(6))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("The river ran past the mill. " * 40, encoding="utf-8")
    data = {"sources": [{"path": str(chat)}, {"path": str(docs)}], "text_window": 128, "text_overlap": 16}
    build = build_dataset(data, tiny_tokenizer, max_tokens=512)
    cfg = SimpleNamespace(data=SimpleNamespace(sources=[SimpleNamespace(path=str(chat), kind="auto"),
                                                        SimpleNamespace(path=str(docs), kind="auto")]))
    read = []
    real = formats.read_source
    monkeypatch.setattr(formats, "read_source", lambda p, k="auto": read.append(str(p)) or real(p, k))
    by_id, by_text, by_prompt = preference.training_index(cfg, build)
    assert read == [str(chat)]
    assert len(by_prompt) == 6


# ------------------------------------------------------------------------------------------------ B25
def test_b25_two_moves_in_one_second_get_distinct_folders(tmp_path, monkeypatch):
    from rulzllm import evals

    monkeypatch.setattr(evals.time, "strftime", lambda fmt: "20260101-000000")
    folder = tmp_path / "preference"
    asides = []
    for i in range(3):
        folder.mkdir(exist_ok=True)
        (folder / evals.MANIFEST).write_text(json.dumps({"pairs_sha256": f"old{i}"}), encoding="utf-8")
        evals._fresh_folder(folder, {"pairs_sha256": f"new{i}"})
        assert json.loads((folder / evals.MANIFEST).read_text(encoding="utf-8")) == {"pairs_sha256": f"new{i}"}
        asides = sorted(p.name for p in tmp_path.iterdir() if "-before-" in p.name)
        assert len(asides) == i + 1
    assert len(set(asides)) == 3


def test_b25_an_unknown_data_fingerprint_is_not_a_mismatch(tmp_path):
    from rulzllm import evals

    folder = tmp_path / "preference"
    folder.mkdir()
    (folder / "step-0.json").write_text("{}", encoding="utf-8")
    (folder / evals.MANIFEST).write_text(json.dumps({"pairs_sha256": "x", "data_fingerprint": "abc"}),
                                         encoding="utf-8")
    assert evals._manifest_ok(folder, {"pairs_sha256": "x", "data_fingerprint": None})
    (folder / evals.MANIFEST).write_text(json.dumps({"pairs_sha256": "x", "data_fingerprint": None}),
                                         encoding="utf-8")
    assert evals._manifest_ok(folder, {"pairs_sha256": "x", "data_fingerprint": "abc"})
    assert not evals._manifest_ok(folder, {"pairs_sha256": "y", "data_fingerprint": None})  # another pairs file
    (folder / evals.MANIFEST).write_text(json.dumps({"pairs_sha256": "x", "data_fingerprint": "abc"}),
                                         encoding="utf-8")
    assert not evals._manifest_ok(folder, {"pairs_sha256": "x", "data_fingerprint": "def"})  # both known, differ
    evals._fresh_folder(folder, {"pairs_sha256": "x", "data_fingerprint": None})
    assert (folder / "step-0.json").is_file()  # nothing moved aside


# ------------------------------------------------------------------------------------------------ P4
def test_p4_detect_reads_the_head_and_sees_the_same_rows_as_the_full_reader(tmp_path):
    """formats._head_rows (what kind auto looks at) gives exactly the first DETECT_ROWS object rows of
    iter_json_rows, for files with a BOM, blank lines, CRLF, bad lines, non-objects and raw U+2028."""
    from rulzllm.data import formats

    lines = ['{"messages": [{"role": "user", "content": "a\u2028b"}, {"role": "assistant", "content": "c"}]}',
             "", "{oops", "[1, 2]", "3", '{"instruction": "i", "output": "o"}']
    lines += [json.dumps({"n": i}) for i in range(120)]
    for name, sep, bom in (("lf.jsonl", "\n", ""), ("crlf.jsonl", "\r\n", ""), ("bom.jsonl", "\n", "\ufeff"),
                           ("cr.jsonl", "\r", "")):  # bare CR: read_text translates it, so must the head reader
        p = tmp_path / name
        p.write_bytes((bom + sep.join(lines) + sep).encode("utf-8"))
        want = [o for _, o, _ in formats.iter_json_rows(p) if isinstance(o, dict)][:formats.DETECT_ROWS]
        assert formats._head_rows(p) == want and len(want) == formats.DETECT_ROWS
    short = tmp_path / "short.jsonl"
    short.write_text(lines[0] + "\n", encoding="utf-8")
    assert formats._head_rows(short) == [json.loads(lines[0])]
    arr = tmp_path / "arr.json"
    arr.write_text("\n  [" + ",".join(json.dumps({"n": i}) for i in range(3)) + "]", encoding="utf-8")
    assert formats._head_rows(arr) is None  # a JSON array: the whole text decides

