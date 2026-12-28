"""`python -m rulzllm.prepare` (the Data page's check) leaves PyTorch unloaded: transformers loads it for a tokenizer
too, which took longer than the check of a small file. The report and the saved samples are the same without it."""
from __future__ import annotations

import json
import logging
import os
import shutil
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


def _run(*args, code=AS_MODULE, **kw):
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=APP, capture_output=True, text=True,
                          encoding="utf-8", timeout=180, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **kw)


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


@pytest.mark.skipif(sys.platform == "win32", reason="transformers asks no question there: it refuses such a tokenizer")
@pytest.mark.parametrize("needs", ["import torch\nassert torch.tensor([1])\n", "import not_installed_anywhere\n"])
def test_a_tokenizer_whose_own_code_needs_pytorch_still_gets_it(config, tmp_path, monkeypatch, needs):
    """Such code runs when the user says yes to transformers' question in a terminal."""
    monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "modules"))
    want = json.loads(_run(config).stdout)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    own = tmp_path / "own"
    shutil.copytree(cfg["model"]["path"], own)
    (own / "tokenization_own.py").write_text(
        needs + "from transformers import PreTrainedTokenizerFast\n\n\n"
        "class OwnTokenizer(PreTrainedTokenizerFast):\n    pass\n", encoding="utf-8")
    settings = json.loads((own / "tokenizer_config.json").read_text(encoding="utf-8"))
    settings.update(tokenizer_class="OwnTokenizer", auto_map={"AutoTokenizer": ["tokenization_own.OwnTokenizer"] * 2})
    (own / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    (own / "config.json").write_text('{"model_type": "own"}', encoding="utf-8")
    cfg["model"]["path"] = str(own)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    user, terminal = os.openpty()
    try:
        os.write(user, b"y\ny\n")  # (it asks again when it runs again)
        done = _run(config, "--out", tmp_path / "report.json", stdin=terminal)
    finally:
        os.close(user)
        os.close(terminal)
    if "torch" in needs:
        assert done.returncode == 0, done.stderr
        assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == want
    else:  # what PyTorch does not mend is said as before
        assert done.returncode == 1 and not (tmp_path / "report.json").exists()
        assert "not_installed_anywhere" in done.stderr and "torch halted" not in done.stderr


def test_a_check_that_lacks_a_module_without_pytorch_runs_again_with_it(config):
    """The same on every system: the first run ends as such a tokenizer ends it."""
    code = ("from rulzllm import prepare\n\n\ndef main():\n    import torch\n\n\n"
            "prepare.main = main\nraise SystemExit(prepare._command())\n")
    done = _run(config, code=code)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == json.loads(_run(config).stdout)
    done = _run(config.with_name("missing.yaml"), code=code)
    assert (done.returncode, done.stdout) == (1, "") and done.stderr.startswith("prepare failed: ")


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


def test_what_killed_checks_left_beside_the_report_is_deleted(config, tmp_path):
    from rulzllm import prepare

    old = [tmp_path / n for n in ("report.json.123-0123abcd.tmp", "report.json.tmp")]
    kept = [tmp_path / n for n in ("report.json.9-ffffffff.tmp", "report.json.bak.tmp", "other.json.123-0123abcd.tmp",
                                   "report.json.123-0123abcd")]
    for p in old + kept:
        p.write_text("{", encoding="utf-8")
        os.utime(p, (1, 1))
    os.utime(kept[0])  # another check is writing this one now
    assert prepare.main([str(config), "--out", str(tmp_path / "report.json")]) == 0
    assert not any(p.exists() for p in old) and all(p.exists() for p in kept)
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["fingerprint"]
