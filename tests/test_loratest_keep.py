"""A LoRA test run again with keep (`loratest run --keep-done`, docs/lora-test-contract.md section 3; a workflow's
Resume) renders only the pictures an earlier run did not finish, and `without_once` renders strength 0 for the first
contestant only. The runner and scorer are test_loratest.py's fakes: no model, no GPU."""
import json

from rulztrainer import loratest as T
from test_loratest import FakeRunner, FakeScorer, hooks, lora_file, make_spec, make_test, results_of, status_of

TABLE = {(c, s): v for c in ("c1", "c2") for s, v in (("0.00", 30.0), ("0.80", 50.0), ("1.00", 60.0), ("1.20", 55.0))}


def test_keep_renders_only_what_is_missing(tmp_path):
    d = make_test(tmp_path, make_spec(tmp_path))

    def stop_after_five(r, jobs, strength):
        if len(r.rendered) == 4:
            (d / "STOP").write_text("", encoding="utf-8")

    first = FakeRunner(on_render=stop_after_five)
    assert T.run(d, tmp_path, hooks(first, FakeScorer(TABLE)), keep=True) == 0
    assert status_of(d)["state"] == "stopped"
    assert len(json.loads((d / T.DONE_CELLS).read_text(encoding="utf-8"))["cells"]) == 5
    (d / "STOP").unlink()
    second = FakeRunner()
    assert T.run(d, tmp_path, hooks(second, FakeScorer(TABLE)), keep=True) == 0
    done = first.rendered + second.rendered  # (file, strength, seed, prompt)
    assert len(second.rendered) == 24 - 5 and len(done) == len(set(done)) == 24  # each picture once
    res = results_of(d)
    assert res["complete"] is True and len(res["cells"]) == 24 and all(c["combined"] is not None for c in res["cells"])
    assert status_of(d)["state"] == "done" and status_of(d)["done"] == 24


def test_everything_kept_loads_no_model(tmp_path):
    d = make_test(tmp_path, make_spec(tmp_path))
    assert T.run(d, tmp_path, hooks(FakeRunner(), FakeScorer(TABLE)), keep=True) == 0
    made = []
    h = hooks(FakeRunner(), FakeScorer(TABLE))
    h.make_runner = lambda *a: made.append(a)
    assert T.run(d, tmp_path, h, keep=True) == 0
    assert made == [] and results_of(d)["complete"] is True and len(results_of(d)["cells"]) == 24


def test_a_changed_file_or_a_lost_picture_is_rendered_again(tmp_path):
    d = make_test(tmp_path, make_spec(tmp_path))
    assert T.run(d, tmp_path, hooks(FakeRunner(), FakeScorer(TABLE)), keep=True) == 0
    next(iter((d / "images" / "c1").glob("*.png"))).unlink()
    lora_file(tmp_path / "output" / "elena" / "elena.safetensors", seed=9)  # c2's file is another one now
    (d / T.DONE_CELLS).unlink()  # (results.json alone counts as well)
    again = FakeRunner()
    assert T.run(d, tmp_path, hooks(again, FakeScorer(TABLE)), keep=True) == 0
    assert len([r for r in again.rendered if r[0] == "elena.safetensors"]) == 12 and len(again.rendered) == 13


def test_without_keep_every_picture_is_rendered(tmp_path):
    d = make_test(tmp_path, make_spec(tmp_path))
    assert T.run(d, tmp_path, hooks(FakeRunner(), FakeScorer(TABLE))) == 0
    again = FakeRunner()
    assert T.run(d, tmp_path, hooks(again, FakeScorer(TABLE))) == 0
    assert len(again.rendered) == 24 and not (d / T.DONE_CELLS).exists()


def test_without_once_renders_strength_zero_for_the_first_contestant_only(tmp_path):
    d = make_test(tmp_path, make_spec(tmp_path, strengths=[0, 0.8, 1.0], without_once=True))
    runner = FakeRunner()
    assert T.run(d, tmp_path, hooks(runner, FakeScorer(TABLE))) == 0
    zero = [r for r in runner.rendered if r[1] == 0]
    assert len(zero) == 4 and {r[0] for r in zero} == {"elena_best.safetensors"}
    assert len(runner.rendered) == 4 + 2 * 2 * 4 and status_of(d)["total"] == 20
    plan = T.validate(make_spec(tmp_path, strengths=[0, 0.8], without_once=True), tmp_path)
    assert plan.total == 4 + 2 * 4


def test_the_spec_a_workflow_writes_is_valid_and_runs(tmp_path):
    """rulztrainer/jobs_test.py's spec (absolute paths, references as face and body references, strength 0 once, a
    config saved by TrainConfig.save) passes the real validate and runs to the end."""
    import hashlib
    import shutil
    from types import SimpleNamespace

    from rulztrainer import jobs_test
    from rulztrainer import rulz_job as rj
    from rulztrainer.config import TrainConfig

    step = tmp_path / "steps" / "6-train"
    step.mkdir(parents=True)
    lora_file(step / "mira_v1_000002.safetensors", seed=1)
    lora_file(step / "mira_v1.safetensors", seed=2)
    TrainConfig(job_name="mira_v1", trigger_word="mira_v1", lora_rank=4, sample_width=64, sample_height=48,
                sample_steps=5).save(step / "config.yaml")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    items = [{"id": sid, "state": "done", "file": f, "sha256": sha(step / f), "from": None}
             for sid, f in (("step-000002", "mira_v1_000002.safetensors"), ("final", "mira_v1.safetensors"))]
    result = {"contract": 1, "kind": "train", "version": "1.0.0", "items": items,
              "summary": {"best": None, "config": {"file": "config.yaml", "sha256": sha(step / "config.yaml")}}}
    assert rj.result_ok(result)
    (step / "result.json").write_text(json.dumps(result), encoding="utf-8")
    refs = tmp_path / "refs"
    refs.mkdir()
    shutil.copy(step / "config.yaml", refs / "not-a-picture.yaml")
    from PIL import Image

    Image.new("RGB", (8, 8)).save(refs / "face.png")
    settings = {"prompts": {"name": "x", "value": {"prompts": [{"text": "a photo of {trigger}", "kind": "face"}],
                                                   "seeds": [1, 2]}},
                "strengths": [0.5, 1], "references": [str(refs)], "trigger": "mira_v1"}
    request = {"workflow": "2026-12-20-mira_v1", "settings": settings,
               "input": {"folder": str(step), "leaveOut": [], "captions": {}}}
    job = SimpleNamespace(source=rj.Source(request), settings=settings, request=request)
    spec = jobs_test.Test(job).spec("t20261220-101010-abcd")
    assert spec["scoring"]["face_refs"] == [str(refs / "face.png")] and spec["prompts"] == ["a photo of mira_v1"]
    d = make_test(tmp_path, spec)
    plan = T.validate(spec, tmp_path, folder_name=spec["test_id"])
    assert plan.total == (3 + 2) * 2
    table = {(c, s): v for c in ("c1", "c2") for s, v in (("0.00", 30.0), ("0.50", 50.0), ("1.00", 60.0))}
    runner = FakeRunner()
    assert T.run(d, tmp_path, hooks(runner, FakeScorer(table)), keep=True) == 0
    res = results_of(d)
    assert res["complete"] and len(res["cells"]) == 10 and res["winner"]["strength"] == 1.0
