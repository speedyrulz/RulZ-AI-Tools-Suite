"""`python -m rulzllm.export`: the job folder, the --peft-dir input, checkpoint lookup, exit codes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rulzllm.export import ExportError
from rulzllm.export import __main__ as cli
from test_export_support import (build_real_tok_base, have_converters, have_perplexity, make_peft_adapter,
                                 real_tokenizer_dir, write_fake_llama)

APP = Path(__file__).resolve().parents[1]


def make_job(tmp_path: Path, base: Path, llama: Path | None, **export) -> Path:
    job = tmp_path / "job"
    job.mkdir()
    cfg = {"name": "demo", "output_dir": str(job), "model": {"path": str(base)},
           "data": {"sources": [{"path": "x.jsonl"}]},
           "export": {"llama_cpp_dir": str(llama) if llama else None, **export}}
    (job / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return job


def test_export_job_with_peft_dir_writes_peft_and_gguf(tiny_model_dir, tmp_path):
    ll = write_fake_llama(tmp_path / "ll")
    job = make_job(tmp_path, tiny_model_dir, ll, gguf=False, logits_check=False)
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    res = cli.export_job(job, 30, peft_dir=peft, do_gguf=True, do_check=False, log=lambda *_: None)
    out = job / "export"
    assert res["step"] == 30 and res["logits_check"] is None
    assert (out / "peft" / "adapter_model.safetensors").is_file() and (out / "peft" / "adapter_config.json").is_file()
    assert Path(res["gguf"]) == out / "demo-step30-lora-f32.gguf" and Path(res["gguf"]).read_bytes() == b"GGUF-stub"
    # a second export keeps the first (no overwrite, also for the copied PEFT folder)
    res2 = cli.export_job(job, 30, peft_dir=peft, do_gguf=True, do_check=False, log=lambda *_: None)
    assert Path(res2["gguf"]).name == "demo-step30-lora-f32-2.gguf" and Path(res["gguf"]).is_file()
    assert Path(res2["peft_dir"]) != Path(res["peft_dir"])


def test_config_decides_when_no_flag_given(tiny_model_dir, tmp_path):
    ll = write_fake_llama(tmp_path / "ll")
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    job = make_job(tmp_path, tiny_model_dir, ll, gguf=False, logits_check=False)
    res = cli.export_job(job, None, peft_dir=peft, log=lambda *_: None)
    assert res["gguf"] is None and Path(res["peft_dir"]).is_dir()


def test_main_exit_codes_and_flags(tiny_model_dir, tmp_path, capsys):
    ll = write_fake_llama(tmp_path / "ll")
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    job = make_job(tmp_path, tiny_model_dir, ll)
    out = tmp_path / "elsewhere"
    assert cli.main([str(job), "--peft-dir", str(peft), "--gguf", "--out", str(out)]) == 0
    assert list(out.glob("*.gguf")) and not (job / "export").exists()
    # a job folder without config.yaml is a plain error, not a traceback
    assert cli.main([str(tmp_path / "nojob"), "--gguf"]) == 1
    assert "config.yaml" in capsys.readouterr().err


def test_latest_step_and_checkpoint_boundary(tiny_model_dir, tmp_path, capsys):
    job = make_job(tmp_path, tiny_model_dir, write_fake_llama(tmp_path / "ll"))
    with pytest.raises(ExportError, match="no complete checkpoints"):
        cli._latest_step(job)
    for n in (25, 50, 9):
        (job / "checkpoints" / f"step-{n}").mkdir(parents=True)
        (job / "checkpoints" / f"step-{n}" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (job / "checkpoints" / "step-60").mkdir()  # unfinished (no trainer_state.json): skipped for the next older
    (job / "checkpoints" / "step-final").mkdir()
    assert cli._latest_step(job) == 50
    with pytest.raises(ExportError, match="does not exist"):
        cli._lora_from_checkpoint(job, 7, None)
    # reading the trainer's checkpoint is agent D's job: a clear message, exit code 1
    assert cli.main([str(job), "--gguf"]) == 1
    assert "peft" in capsys.readouterr().err.lower()


def test_cli_runs_as_a_module(tiny_model_dir, tmp_path):
    ll = write_fake_llama(tmp_path / "ll")
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    job = make_job(tmp_path, tiny_model_dir, ll)
    p = subprocess.run([sys.executable, "-m", "rulzllm.export", str(job), "--peft-dir", str(peft), "--gguf"],
                       cwd=str(APP), capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert list((job / "exports").glob("adapter-*/*.gguf")) and not (job / "export").exists()


def test_cli_with_check_writes_logits_check_json(tmp_path_factory):
    tok = real_tokenizer_dir()
    if tok is None or not have_converters() or not have_perplexity():
        pytest.skip("needs llama.cpp's converters and llama-perplexity, and the real Qwen3 tokenizer files")
    root = tmp_path_factory.mktemp("cli_check")
    base = build_real_tok_base(root / "base", tok)
    peft = make_peft_adapter(base, root / "peft")
    job = make_job(root, base, None)
    import os
    os.environ["RULZ_LLM_TRAINER_CACHE"] = str(root / "cache")
    try:
        code = cli.main([str(job), "--peft-dir", str(peft), "--check"])
    finally:
        del os.environ["RULZ_LLM_TRAINER_CACHE"]
    assert code == 0
    data = json.loads((job / "export" / "logits_check.json").read_text(encoding="utf-8"))
    assert data["passed"] is True and len(list((job / "export").glob("*.gguf"))) == 1
    per_step = json.loads((job / "export" / "logits_check-adapter.json").read_text(encoding="utf-8"))
    assert per_step == data
