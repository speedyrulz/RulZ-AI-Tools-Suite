"""`python -m rulzllm.prepare` (the Data page's check) leaves PyTorch unloaded: transformers loads it for a tokenizer
too, which took longer than the check of a small file. The report and the saved samples are the same without it."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import make_re_sample, write_jsonl

APP = Path(__file__).resolve().parents[1]
AS_MODULE = ("import runpy, sys\nsys.argv = ['prepare', *sys.argv[1:]]\n"
             "try:\n    runpy.run_module('rulzllm.prepare', run_name='__main__')\nfinally:\n"
             "    print('loaded:', [m for m in sys.modules if m.split('.')[0] == 'torch' and sys.modules[m]],"
             " file=sys.stderr)\n")


@pytest.fixture
def config(tmp_path, tiny_model_dir):
    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=1 + i % 3) for i in range(5)]
    rows += [{"messages": [{"role": "user", "content": "\u9375?"},
                           {"role": "assistant", "content": "\U0001f511 Schl\u00fcssel"}]}]
    write_jsonl(tmp_path / "data.jsonl", rows)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "one.txt").write_text("The river ran past the mill. " * 30, encoding="utf-8")
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({
        "output_dir": str(tmp_path / "run"), "model": {"path": str(tiny_model_dir)},
        "data": {"sources": [{"path": str(tmp_path / "data.jsonl"), "kind": "auto"},
                             {"path": str(tmp_path / "docs"), "kind": "text"}],
                 "max_tokens": 512, "held_out": {"every": 3, "ids": []}}}), encoding="utf-8")
    return path


def _run(*args, code=AS_MODULE):
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=APP, capture_output=True, text=True,
                          encoding="utf-8", timeout=180, env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def _samples(folder: Path) -> tuple[dict, bytes]:
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    return {k: v for k, v in index.items() if k != "samples_file"}, (folder / index["samples_file"]).read_bytes()


def test_the_check_runs_without_pytorch_and_says_the_same(config, tmp_path, capsys):
    from rulzllm import prepare

    done = _run(config, "--out", tmp_path / "a" / "report.json", "--inspect", tmp_path / "seen_a")
    assert done.returncode == 0, done.stderr
    assert done.stderr == "loaded: []\n"  # and not transformers' note that PyTorch is missing

    torch = sys.modules.get("torch")
    assert prepare.main([str(config), "--out", str(tmp_path / "b.json"), "--inspect", str(tmp_path / "seen_b")]) == 0
    assert sys.modules.get("torch") is torch  # only the command does it, not a caller of main
    assert json.loads(done.stdout) == json.loads(capsys.readouterr().out)
    assert (tmp_path / "a" / "report.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert _samples(tmp_path / "seen_a") == _samples(tmp_path / "seen_b")
    assert not list(tmp_path.rglob("*.tmp"))


def test_the_check_of_a_run_that_continues_an_earlier_one(tmp_path, tiny_model_dir, re_jsonl):
    """It reads the earlier run's checkpoint, data cache and row list as well."""
    from rulzllm import prepare, train
    from test_train_support import make_cfg, write_cfg

    steps = {"max_steps": 2, "eval_every": 2, "save_every": 2}
    train.run(make_cfg(tmp_path / "run-a", tiny_model_dir, re_jsonl, train=steps))
    rows = [json.loads(x) for x in re_jsonl.read_text(encoding="utf-8").splitlines()]
    rows += [make_re_sample(f"s2-keygen-{i:03d}", turns=2) for i in range(4)]
    more = write_jsonl(tmp_path / "more.jsonl", rows)
    path = write_cfg(tmp_path / "b.yaml", make_cfg(tmp_path / "run-b", tiny_model_dir, more, train=steps, start={
        "run": str(tmp_path / "run-a"), "step": 2, "data": "new", "unchecked": False}))
    done = _run(path, "--out", tmp_path / "a.json")
    assert (done.returncode, done.stderr) == (0, "loaded: []\n")
    assert prepare.main([str(path), "--out", str(tmp_path / "b.json")]) == 0
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert json.loads(done.stdout)["held_out"]["start"]["new_train"] > 0


def test_a_model_folder_without_a_tokenizer_is_still_named(config, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["model"]["path"] = str(empty)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    done = _run(config)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert done.stderr.startswith("prepare failed: ") and "PyTorch" not in done.stderr


def test_only_the_note_about_pytorch_is_left_out(monkeypatch):
    from rulzllm import prepare

    log = logging.getLogger("transformers")
    monkeypatch.setattr(log, "filters", [])
    monkeypatch.setitem(sys.modules, "torch", sys.modules.get("torch"))
    prepare._without_torch()

    def shown(text):
        return bool(log.filter(logging.LogRecord("transformers", logging.WARNING, __file__, 1, text, (), None)))

    assert not shown("PyTorch was not found. Models won't be available and only tokenizers can be used.")
    assert shown("Another warning, 100%") and shown("")


def test_a_report_that_cannot_be_written_leaves_nothing_behind(config, tmp_path, monkeypatch, capsys):
    from rulzllm import prepare

    (tmp_path / "taken").mkdir()  # a folder has the name
    assert prepare.main([str(config), "--out", str(tmp_path / "taken")]) == 1
    said = capsys.readouterr()
    assert json.loads(said.out)["fingerprint"] and "prepare: could not write" in said.err
    assert not list(tmp_path.glob("*.tmp"))
