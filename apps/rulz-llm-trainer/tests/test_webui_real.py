"""The WebUI's job manager against the REAL trainer and data check (CPU, tiny random Qwen3 model, no GPU, no network):
the commands it builds are accepted, the files it writes do not collide with the trainer's own (config.yaml, train.log),
and the real status.json and report.json feed the pages' helpers."""
import json
import os
import time
from pathlib import Path

import pytest
import yaml

from rulzllm import config as rcfg
from rulzllm.webui import jobs, runconfig
from rulzllm.webui.data_page import report_numbers
from rulzllm.webui.monitor_page import (can_resume, error_messages, last_held_out, memory_lines, progress_fraction,
                                        progress_text)

APP = Path(__file__).resolve().parents[1]


def wait_for(fn, seconds=240.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.2)
    return False


def tiny_form(out, model_dir, data):
    form = runconfig.form_defaults(str(out))
    form.update(name="real", model_path=str(model_dir), base_format="bf16", sources=[{"path": str(data), "kind": "auto"}],
                max_tokens=1024, held_out_every=4, rank=4, alpha=8, epochs=200, tokens_per_step=2000, lr=1e-3,
                warmup_steps=4, eval_every=0, save_every=2, keep_checkpoints=3, seed=7, tile_mlp=0, loss="chunked",
                ce_chunk=64, vram_limit_gb=None, export_gguf=False, logits_check=False)
    return form


@pytest.fixture
def real_env(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")


def test_real_data_check_and_the_real_report_feeds_the_page(tmp_path, tiny_model_dir, re_jsonl, real_env):
    form = tiny_form(tmp_path / "out", tiny_model_dir, re_jsonl)
    work = jobs.check_dir(tmp_path / "out", "data")
    text, problem = runconfig.check_config_text(form, work)
    assert problem is None
    prep = jobs.DataCheckJob(folder=tmp_path, cwd=APP)  # the real command: python -m rulzllm.prepare
    prep.start(work, text)
    assert wait_for(lambda: not prep.is_running())
    report = prep.result()
    assert report is not None, jobs.tail_lines(work / "prepare.log")
    n = report_numbers(report)
    assert n["read"] == 12 and n["kept"] + n["refused_total"] == n["read"] and n["train"] + n["held_out"] == n["kept"]
    assert n["turns_trained"] > 0 and n["tokens_trained"] > 0 and n["limit"] == 1024 and len(n["fingerprint"]) == 64
    from rulzllm.webui.data_page import histogram_options
    from rulzllm.webui.theme import PALETTE

    opts = histogram_options(report, PALETTE["dark"])
    assert opts["series"][0]["data"] and "markLine" in opts["series"][0]  # the max_tokens line is drawn


def test_real_trainer_start_stop_resume_and_a_refused_resume(tmp_path, tiny_model_dir, re_jsonl, real_env):
    form = tiny_form(tmp_path / "out", tiny_model_dir, re_jsonl)
    job_dir = tmp_path / "out" / "real"
    res = runconfig.build(form, job_dir)
    assert res.ok, res.problem
    m = jobs.JobManager(folder=tmp_path, cwd=APP)  # the real command: python -m rulzllm.train config.yaml --job-dir
    m.start(job_dir, runconfig.to_yaml(res.raw))
    try:
        assert wait_for(lambda: (jobs.read_status(job_dir) or {}).get("step", 0) >= 3 and m.is_running()), \
            jobs.tail_lines(job_dir / "console.log")
        # the trainer copies the config onto the WebUI's config.yaml and keeps its own train.log: nothing collides
        cfg = rcfg.load(job_dir / "config.yaml")
        assert cfg.name == "real" and cfg.output_dir == str(job_dir) and cfg.lora.rank == 4
        assert m.request_stop()
        assert wait_for(lambda: not m.is_running()), jobs.tail_lines(job_dir / "console.log")
        status = jobs.read_status(job_dir)
        assert status["state"] == "stopped" and status["step"] >= 3 and jobs.list_checkpoints(job_dir)
        stopped_at = status["step"]
        assert (job_dir / "train.log").is_file() and (job_dir / "console.log").is_file()
        own = (job_dir / "train.log").read_text(encoding="utf-8")
        assert own.count(f"step {stopped_at}/") == 1, "train.log must hold each step line once (one writer)"
        assert all(line[:2].isdigit() or not line.strip() or line.startswith(" ") for line in own.splitlines()[:5])
        assert wait_for(lambda: m.last_exit() is not None) and m.last_exit()["exit_code"] == 0
        # what the pages show for this real status
        assert jobs.display_state(status, False) == "stopped"
        assert can_resume("stopped", False, job_dir)
        assert progress_text(status).startswith(f"Step {stopped_at} of ") and 0 < progress_fraction(status) <= 1
        assert memory_lines(status) == [] or all(isinstance(v, str) for _k, v in memory_lines(status))  # CPU: no figures
        assert error_messages(status, m.last_exit(), jobs.tail_lines(job_dir / "console.log")) == []
        assert last_held_out(status) is None or last_held_out(status)[0] >= 0
        # resume through the same manager: the real --resume continues from the checkpoint
        m.resume(job_dir)
        assert wait_for(lambda: (jobs.read_status(job_dir) or {}).get("resumed_from") is not None
                        and (jobs.read_status(job_dir) or {}).get("step", 0) > stopped_at and m.is_running()), \
            jobs.tail_lines(job_dir / "console.log")
        assert m.request_stop()
        assert wait_for(lambda: not m.is_running())
        assert jobs.read_status(job_dir)["state"] == "stopped"
        # change a training setting in the run's config: the real resume refuses, and the page can say why
        raw = yaml.safe_load((job_dir / "config.yaml").read_text(encoding="utf-8"))
        raw["train"]["lr"] = 2e-3
        (job_dir / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        m.resume(job_dir)
        assert wait_for(lambda: not m.is_running())
        assert wait_for(lambda: m.last_exit() is not None)
        last = m.last_exit()
        assert last["exit_code"] == 1 and last["mode"] == "resume"
        msgs = error_messages(jobs.read_status(job_dir), last, jobs.tail_lines(job_dir / "console.log"))
        assert msgs and "The resume ended with exit code 1" in msgs[0], msgs
        assert "training settings changed (train.lr" in msgs[0] and "Run stopped at step" not in msgs[0], msgs
    finally:
        jobs.request_stop(job_dir)
        wait_for(lambda: not m.is_running(), 60)


def test_real_fitplan_runs_through_its_job_and_shows_on_the_page(tmp_path, tiny_model_dir, re_jsonl, real_env):
    form = tiny_form(tmp_path / "out", tiny_model_dir, re_jsonl)
    work = jobs.check_dir(tmp_path / "out", "plan")
    text, problem = runconfig.check_config_text(form, work)
    assert problem is None
    plan_job = jobs.FitPlanJob(folder=tmp_path, cwd=APP)  # the real command: python -m rulzllm.fitplan cfg --out plan.json
    plan_job.start(work, text)
    assert wait_for(lambda: not plan_job.is_running())
    plan = plan_job.result()
    assert plan is not None, jobs.tail_lines(work / "fitplan.log")
    assert (work / "plan.json").is_file()
    from rulzllm.webui.train_page import plan_summary

    s = plan_summary(plan, "bf16")
    assert s["fits"] in (True, False) and s["rows"] and any(label == "bf16" for label, _ in s["rows"]), plan
    assert s["caption"] == "An estimate; Check fit on the GPU measures it."
    assert s["suggestion"] is None or s["suggestion"].startswith("Suggestion: ")


def test_real_fit_check_command_is_accepted_by_the_trainer(tmp_path, tiny_model_dir, re_jsonl, real_env):
    """Only that the command line parses and answers without a traceback (the GPU check itself is not run here)."""
    form = tiny_form(tmp_path / "out", tiny_model_dir, re_jsonl)
    import subprocess
    import sys

    work = jobs.check_dir(tmp_path / "out", "fit")
    text, problem = runconfig.check_config_text(form, work)
    assert problem is None
    work.mkdir(parents=True)
    (work / "config.yaml").write_text(text, encoding="utf-8")
    env = {**os.environ, "PYTHONUTF8": "1"}
    for cmd in (jobs.fit_check_command(work / "config.yaml", work / "fit.json"),):
        p = subprocess.run(cmd, cwd=str(APP), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=240)
        assert "unrecognized arguments" not in p.stderr and "No module named" not in p.stderr, (cmd, p.stderr[-800:])
    fit = jobs.read_json(work / "fit.json")
    if fit is not None:  # agent T's --fit-check on the CPU: whatever it wrote must show on the page
        from rulzllm.webui.train_page import fit_summary

        assert fit_summary(fit)["allocated"] is not None
    _ = json
