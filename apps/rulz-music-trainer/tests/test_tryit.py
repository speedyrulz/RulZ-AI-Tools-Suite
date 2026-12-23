"""Try it (rulzmusic.tryit and the Try it page): requests, the render job with a fake stage, workflows at a strength,
and the page in NiceGUI's user simulation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from torch import nn

from rulzmusic import tryit
from rulzmusic.webui import tryit_page


def make_run(root: Path, steps=(5, 10), ema_at=None, name="r1") -> Path:
    run = root / name
    run.mkdir(parents=True)
    ds = root / "ds"
    ds.mkdir(exist_ok=True)
    sf.write(str(ds / "a.wav"), np.zeros((800, 2), dtype="float32"), 8000)
    (ds / "a.caption.txt").write_text("warm pad", encoding="utf-8")
    (ds / "a.lyrics.txt").write_text("[Verse]\nla", encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({
        "family": "acestep15", "dataset": str(ds), "output_dir": str(run), "name": name,
        "model": {"variant": "base", "dit_dir": str(root / "not-here")},
        "samples": {"seconds": 12, "seed": 9}}), encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": "done", "exports": {"lora": f"{name}.safetensors"}}),
                                     encoding="utf-8")
    for step in steps:
        ck = run / "checkpoints" / f"checkpoint-{step:06d}"
        ck.mkdir(parents=True)
        save_file({"net.weight": torch.full((2, 2), float(step))}, str(ck / "trainable.safetensors"))
        if step == ema_at:
            save_file({"net.weight": torch.full((2, 2), 100.0)}, str(ck / "ema.safetensors"))
        (ck / "state.json").write_text("{}", encoding="utf-8")
    (run / "checkpoints" / "checkpoint-000099").mkdir()  # incomplete: no state.json
    return run


class FakeStage:
    def __init__(self):
        self.strength = 1.0
        self.calls = []

    def set_strength(self, value):
        self.strength = value

    def render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        weight = float(nets["net"].weight.detach().mean())
        for p in prompts:
            self.calls.append((p["name"], self.strength, weight, seed, seconds))
            path = folder / f"{p['name']}.wav"
            sf.write(str(path), np.full((800, 2), 0.1 * self.strength, dtype="float32"), 8000)
            yield {"path": str(path), "seconds": 0.1}


def fake_build(stage):
    def build(cfg, model):
        assert "dit_dir" not in model and model["device"] == "cpu"  # a folder that is not here is left out
        net = nn.Linear(2, 2, bias=False)
        return stage, {"net": net}
    return build


def write_request(job: Path, **req) -> None:
    job.mkdir(parents=True)
    (job / tryit.REQUEST_FILE).write_text(json.dumps(req), encoding="utf-8")


def test_check_request():
    ok = tryit.check_request({"run": "r", "prompts": [{"caption": "x"}, {"name": "a b!", "caption": "y"}]})
    assert ok["strengths"] == [1.0] and ok["base"] is True and ok["seconds"] == 30.0
    assert [p["name"] for p in ok["prompts"]] == ["prompt1", "ab"]
    for bad in ({"prompts": [{"caption": "x"}]}, {"run": "r", "prompts": []}, {"run": "r", "prompts": [{"caption": ""}]},
                {"run": "r", "prompts": [{"caption": "x"}], "strengths": [0]},
                {"run": "r", "prompts": [{"caption": "x"}], "strengths": [3]},
                {"run": "r", "prompts": [{"caption": "x"}], "strengths": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]},
                {"run": "r", "prompts": [{"caption": "x"}], "step": 0},
                {"run": "r", "prompts": [{"caption": "x"}], "seconds": 0}):
        with pytest.raises(ValueError):
            tryit.check_request(bad)


def test_render_job_sweeps_strengths_with_one_seed(tmp_path):
    run = make_run(tmp_path, ema_at=10)
    assert tryit.checkpoints(run) == [5, 10]
    job = tmp_path / "job"
    write_request(job, run=str(run), prompts=[{"name": "a", "caption": "x"}, {"name": "b", "caption": "y"}],
                  strengths=[0.5, 1.0], base=True, seconds=4, seed=3, device="cpu")
    stage = FakeStage()
    out = tryit.render_job(job, build=fake_build(stage))
    assert out["state"] == "done" and out["done"] == out["total"] == 6
    assert out["step"] == 10 and out["ema"] is True  # the latest checkpoint, its weight average
    assert [(c[0], c[1]) for c in stage.calls] == [("a", 0.0), ("b", 0.0), ("a", 0.5), ("b", 0.5), ("a", 1.0), ("b", 1.0)]
    assert {c[2] for c in stage.calls} == {100.0} and {c[3] for c in stage.calls} == {3}
    assert stage.strength == 1.0
    assert {r["path"] for r in out["renders"]} == {f"{lab}/{n}.wav" for lab in ("base", "s0.5", "s1") for n in "ab"}
    assert all((job / r["path"]).is_file() for r in out["renders"])
    assert json.loads((job / "status.json").read_text())["state"] == "done"


def test_render_job_step_stop_and_errors(tmp_path):
    run = make_run(tmp_path)
    job = tmp_path / "job"
    write_request(job, run=str(run), step=5, prompts=[{"caption": "x"}], strengths=[1], base=False, device="cpu")
    (job / tryit.STOP_FILE).write_text("stop")
    stage = FakeStage()
    out = tryit.render_job(job, build=fake_build(stage))
    assert out["state"] == "stopped" and stage.calls == []
    job2 = tmp_path / "job2"
    write_request(job2, run=str(run), step=7, prompts=[{"caption": "x"}], device="cpu")
    out = tryit.render_job(job2, build=fake_build(FakeStage()))
    assert out["state"] == "failed" and "checkpoint 7" in out["error"]
    job3 = tmp_path / "job3"
    write_request(job3, run=str(tmp_path / "nothing"), prompts=[{"caption": "x"}], device="cpu")
    assert tryit.render_job(job3, build=fake_build(FakeStage()))["state"] == "failed"
    assert tryit.main([str(job3)]) == 1


def test_page_helpers(tmp_path):
    out = tmp_path / "out"
    run = make_run(out)
    (out / "no-checkpoints").mkdir()
    (out / "no-checkpoints" / "status.json").write_text("{}", encoding="utf-8")
    assert tryit_page.try_runs(out) == [{"name": "r1", "path": str(run), "steps": [5, 10]}]


def test_parse_strengths_defaults_and_workflow(tmp_path):
    assert tryit_page.parse_strengths("0.5, 0.75; 1, 1") == [0.5, 0.75, 1.0]
    for bad in ("", "x", "0", "2.5", "0.1,0.2,0.3,0.4,0.5,0.6,0.7"):
        with pytest.raises(ValueError):
            tryit_page.parse_strengths(bad)
    run = make_run(tmp_path)
    d = tryit_page.run_defaults(run)
    assert d["seconds"] == 12 and d["seed"] == 9 and d["caption"] == "warm pad" and d["lyrics"] == "[Verse]\nla"
    with pytest.raises(FileNotFoundError):
        tryit_page.workflow_at(run, 0.75)  # no exported LoRA yet
    (run / "r1.safetensors").write_bytes(b"x")
    path = tryit_page.workflow_at(run, 0.75)
    assert path.name == "r1.s0.75.workflow.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    lora = next(n for n in graph["nodes"] if n["type"] == "LoraLoaderModelOnly")
    assert lora["widgets_values"] == ["r1.safetensors", 0.75]
    job = run / "tryit" / "20261217-000000"
    job.mkdir(parents=True)
    (job / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    assert [j["name"] for j in tryit_page.past_jobs(run)] == ["20261217-000000"]


# ---- the page ------------------------------------------------------------------------------------------------------

pytest.importorskip("nicegui.testing.user_simulation")
from test_audit_webui import anyio_backend, env, simulate, wait_until  # noqa: E402,F401


@pytest.mark.anyio
async def test_the_page_starts_a_job_and_shows_its_renders(env):
    from rulzmusic.webui import jobs

    out = env["state"].output_root()
    run = make_run(out)
    fake = Path(env["tmp"]) / "fake_tryit.py"
    fake.write_text(
        "import json, sys, pathlib, shutil\n"
        "job = pathlib.Path(sys.argv[1])\n"
        "req = json.loads((job / 'request.json').read_text())\n"
        "(job / 's1').mkdir()\n"
        "import numpy as np, soundfile as sf\n"
        "sf.write(str(job / 's1' / 'prompt1.wav'), np.zeros((800, 2), dtype='float32'), 8000)\n"
        "st = {'state': 'done', 'done': 1, 'total': 1, 'step': req['step'], 'renders': "
        "[{'name': 'prompt1', 'strength': 1.0, 'label': 's1', 'path': 's1/prompt1.wav'}]}\n"
        "(job / 'status.json').write_text(json.dumps(st))\n", encoding="utf-8")
    env["state"].tryit = jobs.TryJob(folder=env["state"].output_root().parent, cwd=Path(env["tmp"]),
                                     command=lambda jd: [sys.executable, str(fake), str(jd)])
    env["state"].link_jobs()
    async with simulate() as user:
        await user.open("/tryit")
        await user.should_see("Try it")
        await user.should_see("2 checkpoints", retries=100)
        next(iter(user.find(marker="tryit-strengths").elements)).set_value("1")
        base = [e for e in user.find(kind=__import__("nicegui").ui.switch).elements]
        for b in base:
            b.set_value(False)
        user.find(marker="tryit-render").click()
        await user.should_see("Strength 1", retries=150)
        await user.should_see("ComfyUI workflow at 1", retries=50)
    jobs_made = list((run / "tryit").iterdir())
    assert len(jobs_made) == 1
    req = json.loads((jobs_made[0] / "request.json").read_text(encoding="utf-8"))
    assert req["step"] == 10 and req["strengths"] == [1.0] and req["prompts"][0]["caption"] == "warm pad"
