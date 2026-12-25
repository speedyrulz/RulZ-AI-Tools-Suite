"""The Trainer's `dataset-check` and `lora-test` steps (rulztrainer/jobs_data.py, jobs_test.py; docs/workflow-steps.md in
the suite repository, "Check" and "Test"), and `options` and `check` of all three kinds. The command runs as a real
program; the dataset check's detectors are fakes and the LoRA test is a pretend one (tests/trainer_jobs). The scenarios
run side by side when the module's tests start."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "trainer_jobs"))
import kit  # noqa: E402
from kit import rj  # noqa: E402

pytestmark = pytest.mark.skipif(not kit.WIN, reason="the job command runs on Windows only")
SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


def caption_input(h):
    """0001 to 0005 and a .gif; 0003 has no face, 0004 no caption, 0007 was left out by the step before."""
    pics = {f"000{k}": (f"000{k}.png", kit.picture(40 + k, "noface" if k == 3 else "")) for k in range(1, 6)}
    pics["0006"] = ("0006.gif", b"GIF89a not a picture the Trainer reads")
    caps = {"0001": "mira_v1, a portrait", "0002": "mira_v1, smiling", "0003": "mira_v1, from behind", "0004": None,
            "0005": "mira_v1 at the beach", "0006": "mira_v1 animated"}
    return h.caption_step(pics, caps, left_out=["0007"])


def check_request(h, source=None, fewest=3, flagged=10, **kw):
    return h.request("dataset-check", source or caption_input(h),
                     {"fewest": fewest, "flaggedPercent": flagged, "trigger": "mira_v1"}, **kw)


# ---- dataset-check


@scenario
def check_to_the_end(h):
    req = check_request(h, leave=["0005"], captions={"0002": "a woman smiling"})
    code, events, err = h.run("run", "dataset-check", req)
    assert code == 0, (code, events, err)
    r = h.result()
    items = {i["id"]: i for i in r["items"]}
    assert items["0005"]["state"] == "left-out" and items["0005"]["reason"] == "left out by you"
    assert items["0007"]["reason"] == "No face was found."
    assert items["0006"]["state"] == "left-out" and "type" in items["0006"]["reason"]
    assert items["0002"]["caption"]["problems"] == ["The trigger word is missing."]  # the correction, checked again
    assert (h.out / "0002.txt").read_text(encoding="utf-8") == "a woman smiling"
    assert items["0004"]["caption"]["problems"] == ["It has no caption."]
    assert items["0001"]["caption"]["problems"] == []
    assert r["summary"]["verdict"] == "look"  # 2 of 4 captions have problems, more than 10 %
    reasons = " ".join(r["summary"]["reasons"])
    assert "2 of 4 captions" in reasons and "no face" in reasons.lower()
    assert "pose model" in reasons and "Error" not in reasons  # an unavailable part, without its exception
    assert any(e["event"] == "note" and e["level"] == "warning" and "pose model" in e["message"] for e in events)
    assert not (h.out / ".rulz_cache").exists()


@scenario
def check_too_few(h):
    code, events, err = h.run("run", "dataset-check", check_request(h, fewest=10, flagged=100))
    assert code == 0, (code, events, err)
    assert h.result()["summary"]["verdict"] == "stop"


@scenario
def check_stop_and_resume(h):
    req = check_request(h)
    code, events, err = h.run("run", "dataset-check", req, test={"stop_after": 2, "counter": str(h.counter)})
    assert code == 3, (code, events, err)
    assert not (h.out / "result.json").exists()
    (h.out / "STOP").unlink()
    code, events, err = h.run("run", "dataset-check", req, test={"counter": str(h.counter)})
    assert code == 0, (code, events, err)
    placed = h.counter.read_text(encoding="utf-8").split()
    assert sorted(placed) == sorted(set(placed)), placed  # a finished picture was not written again
    assert sorted(placed) == ["0001.png", "0001.txt", "0002.png", "0002.txt", "0003.png", "0003.txt", "0004.png",
                              "0004.txt", "0005.png", "0005.txt"]


@scenario
def check_with_stdin_closed(h):
    p, n = h.start("run", "dataset-check", check_request(h))
    p.stdin.close()
    code, events, err = h.end(p, n)
    assert code in (0, 3), (code, events, err)  # (it may have finished first: a short job)
    assert not any(e["event"] == "error" for e in events), events


@scenario
def check_verb(h):
    for source in ("later", caption_input(h)):
        code, events, err = h.run("check", "dataset-check", check_request(h, source=source))
        assert code == 0 and events[0]["event"] == "check" and events[0]["problems"] == [], (events, err)
        assert events[0]["needs"]["vramMb"] == 0


# ---- lora-test


def lora_request(h, refs=True, strengths=(0.5, 1), prompts=None, source=None):
    folder = h.root / "refs"
    if refs and not folder.exists():
        folder.mkdir()
        (folder / "face.png").write_bytes(kit.picture(32))
    value = prompts or {"prompts": [{"text": "a photo of {trigger}", "kind": "face"}], "seeds": [1, 2]}
    return h.request("lora-test", source or h.train_step(),
                     {"prompts": {"name": "Character", "value": value}, "strengths": list(strengths),
                      "references": [str(folder)] if refs else [], "trigger": "mira_v1"})


@scenario
def lora_test_to_the_end(h):
    code, events, err = h.run("run", "lora-test", lora_request(h))
    assert code == 0, (code, events, err)
    r = h.result()
    ids = [i["id"] for i in r["items"]]
    # strength 0 once (the base model alone), then each save at each strength
    assert sorted(ids) == sorted([f"step-000002-s{s}-p0-{seed}" for s in ("000", "050", "100") for seed in (1, 2)]
                                 + [f"final-s{s}-p0-{seed}" for s in ("050", "100") for seed in (1, 2)]), ids
    assert all(i["prompt"] == "a photo of mira_v1" for i in r["items"])
    assert r["summary"]["best"] == {"save": "final", "strength": 1.0, "score": 65.0}
    last = [e for e in events if e["event"] == "progress"][-1]  # a finished step shows its last line: all copied
    assert (last["text"], last["done"], last["total"]) == ("Copying the test pictures", 10, 10), last
    spec = json.loads(next((h.app / "output" / "_tests").glob("*/spec.json")).read_text(encoding="utf-8"))
    assert spec["strengths"] == [0.0, 0.5, 1.0] and spec["without_once"] is True and spec["devices"] == ["cuda:0"]
    assert Path(spec["contestants"][0]["lora"]).is_absolute()


@scenario
def lora_test_without_references(h):
    code, events, err = h.run("run", "lora-test", lora_request(h, refs=False))
    assert code == 0, (code, events, err)
    assert h.result()["summary"]["best"] is None
    assert any(e["event"] == "note" and "reference photos" in e["message"] for e in events)


@scenario
def lora_test_passes_the_scores(h):
    """Each picture of a scored test reaches result.json with its Face, Body and Combined score."""
    code, events, err = h.run("run", "lora-test", lora_request(h))
    assert code == 0, (code, events, err)
    items = h.result()["items"]
    assert items and all(isinstance(i.get(k), float) for i in items for k in ("face", "body", "combined")), items
    for i in items:
        assert i["face"] == 40 + 10 * i["strength"] and i["body"] == 60 + 10 * i["strength"], i


@scenario
def lora_test_without_scores_has_none(h):
    """A test with no reference photos has no scores: its pictures carry no face, body or combined field."""
    code, events, err = h.run("run", "lora-test", lora_request(h, refs=False))
    assert code == 0, (code, events, err)
    items = h.result()["items"]
    assert items and not any(k in i for i in items for k in ("face", "body", "combined")), items


@scenario
def lora_test_stop_and_resume(h):
    req = lora_request(h)
    p, n = h.start("run", "lora-test", req, env={"RTJ_FAKE_STEP": "0.4"})
    kit.until(lambda: h.log.exists() and len(h.log.read_text(encoding="utf-8").splitlines()) >= 2, 90)
    (h.out / "STOP").touch()
    code, events, err = h.end(p, n)
    assert code == 3, (code, events, err)
    (h.out / "STOP").unlink()
    code, events, err = h.run("run", "lora-test", req)
    assert code == 0, (code, events, err)
    renders = h.log.read_text(encoding="utf-8").splitlines()
    assert len(renders) == len(set(renders)) == 10, renders  # no picture rendered twice
    assert len(list((h.app / "output" / "_tests").iterdir())) == 1  # the same test went on


@scenario
def lora_test_ended_by_force_then_resume(h):
    """The command is ended by force while the test renders: the test ends with it (nothing is left running), and
    Resume renders only what is missing."""
    req = lora_request(h)
    p, n = h.start("run", "lora-test", req, env={"RTJ_FAKE_STEP": "0.4"})
    kit.until(lambda: h.log.exists() and len(h.log.read_text(encoding="utf-8").splitlines()) >= 2, 90)
    p.kill()
    p.wait()
    kit.until(lambda: not rj.find_programs("rulztrainer.loratest", str(h.app.resolve())), 10, "the test ended with it")
    code, events, err = h.run("run", "lora-test", req)
    assert code == 0, (code, events, err)
    renders = h.log.read_text(encoding="utf-8").splitlines()
    assert len(renders) == len(set(renders)) == 10, renders


@scenario
def lora_test_waits_for_a_training(h):
    own = kit.sleeper()
    import psutil

    (h.app / ".webui_job.json").write_text(json.dumps({"pid": own.pid, "create_time": psutil.Process(own.pid).create_time(),
                                                       "job_dir": str(h.app / "output" / "own")}), encoding="utf-8")
    p, n = h.start("run", "lora-test", lora_request(h))
    kit.until(lambda: h.seen(n, "note", level="waiting"), 90, "it waits")
    time.sleep(0.5)
    assert not (h.app / "output" / "_tests").exists()
    own.kill()
    own.wait()
    code, events, err = h.end(p, n)
    assert code == 0, (code, events, err)


@scenario
def lora_test_refusals(h):
    src = h.train_step()
    for n, value in enumerate((["a portrait"], {"prompts": [{"text": "x", "kind": "hand"}], "seeds": [1]},
                               {"prompts": [{"text": "x", "kind": "face"}], "seeds": [1, 1]},
                               {"prompts": [{"text": "{trigger}" * 300, "kind": "face"}], "seeds": [1]})):
        code, events, err = h.run("run", "lora-test", lora_request(h, prompts=value, source=src), out=h.root / f"o{n}")
        assert code == 2 and events[-1]["code"] == "bad-request", (value, events, err)
    code, events, err = h.run("run", "lora-test", lora_request(h, strengths=(0.004, 1), source=src), out=h.root / "o9")
    assert code == 2 and "is 0" in events[-1]["message"], events
    code, events, err = h.run("check", "lora-test", h.request("lora-test", src, {
        "prompts": {"name": "x", "value": {"prompts": [{"text": "x", "kind": "face"}], "seeds": [1]}},
        "strengths": [1], "references": [str(h.root / "nowhere")], "trigger": "mira_v1"}))
    assert code == 0 and [p["code"] for p in events[0]["problems"]] == ["missing"], events


# ---- options and check


@scenario
def options_of_earlier_runs(h):
    run = h.app / "output" / "elena_v3"
    run.mkdir()
    (run / "config.yaml").write_text(
        "job_name: elena_v3\ntrigger_word: elena\nsteps: 3000\ndevice: cuda:1\ntext_encoder_device: cuda:1\n"
        "datasets:\n- path: D:/data/elena\nsample_prompts:\n- a photo of elena, smiling\n- elenas dog\n", encoding="utf-8")
    two = h.app / "output" / "pair"
    two.mkdir()
    (two / "config.yaml").write_text("job_name: pair\nmulti_gpu: data_parallel\ndevices: cuda:0,cuda:1\n", encoding="utf-8")
    t = time.monotonic()
    code, events, err = h.run("options", "train")
    took = time.monotonic() - t
    assert code == 0, (events, err)
    found = {o["name"]: o["value"] for o in events[0]["lists"]["config"]}
    assert found["elena_v3"] == {"steps": 3000, "text_encoder_device": "cuda:0",
                                 "sample_prompts": ["a photo of {trigger}, smiling", "elenas dog"]}, found
    assert "pair (needs a second card)" in found
    code, events, err = h.run("options", "lora-test")
    assert code == 0 and {"text": "a photo of {trigger}, smiling", "kind": "both"} in events[0]["lists"]["prompts"][0]["value"]["prompts"]
    assert took < 60


@scenario
def check_of_train(h):
    src = h.check_step()
    code, events, err = h.run("check", "train", h.train_request(source=src))
    assert code == 0 and events[0]["problems"] == [] and events[0]["needs"]["diskMb"] >= 2048, (events, err)
    code, events, err = h.run("check", "train", h.train_request(value={"race": True}, source=src))
    assert [p["code"] for p in events[0]["problems"]] == ["bad-request"], events
    code, events, err = h.run("check", "train", h.train_request(source=src), test={"refuse": "steps: must be at least 1"})
    assert events[0]["problems"] == [{"code": "bad-request", "message": "The training settings were refused: steps: must be at least 1"}], events
    code, events, err = h.run("check", "train", h.request("train", "later", {"config": {"name": "a", "value": {"steps": 6}},
                                                                            "name": "mira_v1", "trigger": "mira_v1"}))
    assert code == 0 and events[0]["problems"] == [], events


# ---- the tests


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return kit.run_all(SCENARIOS, tmp_path_factory.mktemp("check"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_step(ran, name):
    if ran[name] is not None:
        raise ran[name]
