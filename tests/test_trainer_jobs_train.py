"""The Trainer's `train` step (rulztrainer/jobs_train.py; docs/workflow-steps.md in the suite repository, "Train"): the
command runs as a real program and starts a pretend training (tests/trainer_jobs/fake_app) as it would start the real
one. What must never happen: two trainings on one card, a training that runs on with nobody knowing, a training of the
user's own that is ended or waited past. The scenarios run side by side (each in its own folder) when the module's
tests start; each test then reports its own."""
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
SLOW = {"RTJ_FAKE_STEP": "0.3"}  # a training of about 2 s


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


def one_training(h, ended=True):
    """Exactly one pretend training ran, and none beside another."""
    starts = h.starts()
    assert "OVERLAP" not in starts, starts
    assert len([x for x in starts if x.startswith("start")]) == 1, starts
    if ended:
        assert not h.trainings()


def run_dir(h, name="mira_v1") -> Path:
    return h.app / "output" / name


def done_ok(h, code, events, err):
    assert code == 0, (code, events, err)
    r = h.result()
    assert h.job()["state"] == "ended"
    return r


# ---- a run to the end


@scenario
def plain_run(h):
    code, events, err = h.run("run", "train", h.train_request())
    r = done_ok(h, code, events, err)
    assert [i["id"] for i in r["items"]] == ["step-000002", "step-000004", "step-000006", "final"]
    assert all(i["from"] is None for i in r["items"])
    assert r["summary"]["best"] is None and r["summary"]["config"]["file"] == "config.yaml"
    last = [e for e in events if e["event"] == "progress"][-1]  # a finished step shows its last line: all copied
    assert (last["text"], last["done"], last["total"]) == ("Copying the saves", 4, 4), last
    one_training(h)
    folder = run_dir(h)
    assert not (folder / "rulz-flow.key").exists()  # finished: from now on an earlier run of the user's own
    webui = json.loads((h.app / ".webui_job.json").read_text(encoding="utf-8"))
    assert Path(webui["job_dir"]) == folder.resolve() and webui["pid"] == h.job()["programs"][0]["pid"]
    import yaml

    cfg = yaml.safe_load((h.out / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["trigger_word"] == "mira_v1" and cfg["device"] == "cuda:0" and cfg["job_name"] == "mira_v1"
    assert cfg["datasets"] == [{"path": str(h.out / "dataset")}] or cfg["datasets"][0]["path"] == str(h.out / "dataset")
    assert sorted(p.name for p in (h.out / "dataset").iterdir())[:2] == ["0001.png", "0001.txt"]
    assert h.job()["key"] and len(h.job()["programs"]) >= 1


# ---- the start, ended by force at each of its six steps, then Resume


def killed_at(point):
    def fn(h):
        req = h.train_request()
        env = {"RTJ_FAKE_STEP": "1.0"} if point in ("spawn", "record") else {}  # (still running when Resume looks)
        code, events, err = h.run("run", "train", req, test={"kill_at": point}, env=env)
        assert code == 9, (code, events, err)
        if point in ("spawn", "record"):
            assert h.trainings() or h.starts(), "the training was started before the end by force"
        code, events, err = h.run("run", "train", req, env=env)
        done_ok(h, code, events, err)
        one_training(h)
        assert [i["id"] for i in h.result()["items"]][-1] == "final"
        if point in ("spawn", "record") and h.seen(h.n - 1, "progress", text="The training is going on"):
            # a training found running again is named for the WebUI again (when Resume came before its end)
            webui = json.loads((h.app / ".webui_job.json").read_text(encoding="utf-8"))
            assert Path(webui["job_dir"]) == run_dir(h).resolve()
            assert any(p["pid"] == webui["pid"] for p in h.job()["programs"])
    fn.__name__ = f"killed_at_{point}"
    return scenario(fn)


for _point in ("first_checks", "wait", "lock", "ask", "spawn", "record"):
    killed_at(_point)


@scenario
def killed_after_start_then_stop(h):
    """The command ended by force after the start; the next one is started with STOP there: it ends the training,
    with everything of it, and nothing is left."""
    req = h.train_request()
    code, _, _ = h.run("run", "train", req, test={"kill_at": "spawn"}, env={"RTJ_FAKE_STEP": "5"})
    assert code == 9
    kit.until(lambda: h.trainings(), 90, "the training runs")
    (h.out / "STOP").touch()
    code, events, err = h.run("run", "train", req, env={"RTJ_FAKE_STEP": "5"}, test={"first_step_wait": 1.0,
                                                                                       "save_wait": 1.0})
    assert code == 3, (code, events, err)
    assert not h.trainings()
    assert h.job()["state"] == "ended"


# ---- the user's own work


@scenario
def waits_for_the_users_run(h):
    own = kit.sleeper()
    import psutil

    (h.app / ".webui_job.json").write_text(json.dumps({"pid": own.pid, "create_time": psutil.Process(own.pid).create_time(),
                                                       "job_dir": str(h.app / "output" / "own")}), encoding="utf-8")
    p, n = h.start("run", "train", h.train_request())
    kit.until(lambda: h.seen(n, "note", level="waiting", message="training run"), 90, "it waits for the user's run")
    time.sleep(1.0)
    assert not h.starts() and p.poll() is None
    own.kill()
    own.wait()
    code, events, err = h.end(p, n)
    done_ok(h, code, events, err)
    one_training(h)


@scenario
def waits_for_a_lora_test(h):
    test = h.app / "output" / "_tests" / "t20261220-101010-abcd"
    test.mkdir(parents=True)
    own = kit.sleeper()
    import psutil

    (test / "status.json").write_text(json.dumps({"state": "rendering", "pid": own.pid,
                                                  "pid_created": psutil.Process(own.pid).create_time()}), encoding="utf-8")
    p, n = h.start("run", "train", h.train_request())
    kit.until(lambda: h.seen(n, "note", level="waiting", message="LoRA test"), 90, "it waits for the test")
    own.kill()
    own.wait()
    done_ok(h, *h.end(p, n))


def queue(h, paused=False):
    data = {"waiting": [{"id": "q1", "job": "queued_run", "label": "", "added": time.time(), "config": {}}],
            "paused": paused, "recent": []}
    (h.app / "output" / "_queue.json").write_text(json.dumps(data), encoding="utf-8")


@scenario
def queue_without_a_webui(h):
    """Runs wait in the queue and no WebUI is open: nothing starts for QUIET seconds, then the step goes."""
    queue(h)
    t = time.monotonic()
    p, n = h.start("run", "train", h.train_request(), test={"quiet": 2.0})
    done_ok(h, *h.end(p, n))
    assert h.seen(n, "note", level="waiting", message="queue")
    assert time.monotonic() - t >= 2.0
    one_training(h)


@scenario
def queue_paused(h):
    queue(h, paused=True)
    p, n = h.start("run", "train", h.train_request(), test={"quiet": 30.0})
    done_ok(h, *h.end(p, n))
    assert not h.seen(n, "note", level="waiting")


@scenario
def queue_with_an_open_webui(h):
    """An open WebUI starts the queued run: the step waits for that run as well, and starts only after it."""
    queue(h)
    p, n = h.start("run", "train", h.train_request(), test={"quiet": 3.0})
    kit.until(lambda: h.seen(n, "note", level="waiting", message="queue"), 90, "it waits for the queue")
    sys.path.insert(0, str(kit.APP))
    from rulztrainer.train_queue import QueueLock

    import psutil

    with QueueLock(h.app / "output" / "_queue.lock", strict=True):  # what the WebUI's queue does
        own = kit.sleeper()
        (h.app / ".webui_job.json").write_text(json.dumps({"pid": own.pid, "create_time": psutil.Process(own.pid).create_time(),
                                                           "job_dir": str(h.app / "output" / "queued_run")}), encoding="utf-8")
        (h.app / "output" / "_queue.json").write_text(json.dumps({"waiting": [], "paused": False, "recent": [
            {"id": "q1", "job": "queued_run"}]}), encoding="utf-8")
    time.sleep(4.0)  # longer than QUIET: the queue is empty now, the run started from it goes
    assert not h.starts() and p.poll() is None
    own.kill()
    own.wait()
    done_ok(h, *h.end(p, n))
    one_training(h)


@scenario
def a_name_that_is_taken(h):
    taken = h.app / "output" / "mira_v1"
    taken.mkdir()
    (taken / "mira_v1.safetensors").write_bytes(b"an earlier run of the user's own")
    done_ok(h, *h.run("run", "train", h.train_request()))
    assert (taken / "mira_v1.safetensors").read_bytes() == b"an earlier run of the user's own"
    assert (h.app / "output" / "mira_v1_001" / "mira_v1_001.safetensors").is_file()
    assert [i["file"] for i in h.result()["items"]][-1] == "mira_v1_001.safetensors"


def open_job(h, folder: Path, program: dict | None, state="started"):
    """job.json of an earlier start of this step that went on without the command."""
    h.out.mkdir(exist_ok=True)
    data = {"contract": 1, "key": "rulz-flow-0123456789abcdef", "state": state,
            "programs": [program] if program else [], "rentals": [], "app": {"folder": str(folder.resolve()), "resume": ""}}
    assert rj.job_ok(data)
    (h.out / "job.json").write_text(json.dumps(data), encoding="utf-8")


def state_at(folder: Path, step: int):
    s = folder / f"state_{step:06d}"
    s.mkdir(parents=True)
    (s / "train_state.pt").write_bytes(b"x")
    (s / "lora.safetensors").write_bytes(b"x")


@scenario
def program_id_used_by_another_program(h):
    """job.json names a program id that another program has now: it is not taken for the training, and not ended."""
    other = kit.sleeper()
    folder = run_dir(h)
    state_at(folder, 2)
    open_job(h, folder, {"pid": other.pid, "startedAt": rj.program(other.pid).started_at - 60_000, "exe": "python.exe"})
    code, events, err = h.run("run", "train", h.train_request())
    done_ok(h, code, events, err)
    assert other.poll() is None, "another program was ended"
    other.kill()
    assert h.starts()[0].endswith("state_000002"), h.starts()
    assert h.seen(h.n - 1, "note", message="goes on from step 2")


@scenario
def the_pc_was_off_with_states(h):
    gone = kit.sleeper(0)
    gone.wait()
    folder = run_dir(h)
    state_at(folder, 2)
    state_at(folder, 4)
    for odd in ("state_000004_copy", "state_old"):  # (not states: the trainer names them state_<digits>)
        (folder / odd).mkdir()
        (folder / odd / "train_state.pt").write_bytes(b"x")
        (folder / odd / "lora.safetensors").write_bytes(b"x")
    (folder / "status.json").write_text(json.dumps({"stage": "training", "step": 5, "total": 6}), encoding="utf-8")
    open_job(h, folder, {"pid": gone.pid, "startedAt": 1_700_000_000_000, "exe": "python.exe"})
    done_ok(h, *h.run("run", "train", h.train_request()))
    assert h.starts()[0].endswith("state_000004"), h.starts()
    one_training(h)
    assert h.job()["key"] != "rulz-flow-0123456789abcdef"


@scenario
def the_pc_was_off_without_states(h):
    folder = run_dir(h)
    folder.mkdir(parents=True)
    (folder / "console.log").write_text("loading\n", encoding="utf-8")
    open_job(h, folder, {"pid": 4_000_000, "startedAt": 1_700_000_000_000, "exe": "python.exe"})
    code, events, err = h.run("run", "train", h.train_request())
    done_ok(h, code, events, err)
    assert h.starts()[0].endswith(" -"), h.starts()
    assert h.seen(h.n - 1, "note", message="from the beginning")


@scenario
def cut_short_by_its_own_stop(h):
    """The command died while it ended the training after a Stop; the training saved and finished at step 3 of 6.
    Resume does not take that as the result: it goes on from the newest state."""
    folder = run_dir(h)
    state_at(folder, 2)
    (folder / "status.json").write_text(json.dumps({"stage": "finished", "done": True, "step": 3, "total": 6}),
                                        encoding="utf-8")
    (folder / "mira_v1.safetensors").write_bytes(b"cut short")
    (folder / "train.log").write_text("Stop requested at step 3\n", encoding="utf-8")
    open_job(h, folder, {"pid": 4_000_000, "startedAt": 1_700_000_000_000, "exe": "python.exe"})
    (h.out / ".work").mkdir()
    (h.out / ".work" / "stopped.json").write_text(json.dumps({"key": "rulz-flow-0123456789abcdef", "step": 2}),
                                                  encoding="utf-8")
    code, events, err = h.run("run", "train", h.train_request())
    done_ok(h, code, events, err)
    assert h.starts()[0].endswith("state_000002"), h.starts()
    one_training(h)
    assert (h.out / "mira_v1.safetensors").read_bytes() != b"cut short"


@scenario
def ended_by_itself_after_a_stop(h):
    """A Stop was asked at step 2, and the training ended by itself at step 3 of 6 (early stopping), not for the STOP:
    it has finished, and Resume takes its saves; nothing is trained again."""
    folder = run_dir(h)
    state_at(folder, 2)
    (folder / "status.json").write_text(json.dumps({"stage": "finished", "done": True, "step": 3, "total": 6}),
                                        encoding="utf-8")
    (folder / "mira_v1_000002.safetensors").write_bytes(b"step 2")
    (folder / "mira_v1.safetensors").write_bytes(b"ended by itself")
    (folder / "config.yaml").write_text("job_name: mira_v1\n", encoding="utf-8")
    (folder / "train.log").write_text("Held-out pictures: no better subject score for 3 sweeps, stopping at step 3\n",
                                      encoding="utf-8")
    (folder / "rulz-flow.key").write_text("rulz-flow-0123456789abcdef", encoding="utf-8")
    open_job(h, folder, {"pid": 4_000_000, "startedAt": 1_700_000_000_000, "exe": "python.exe"})
    (h.out / ".work").mkdir()
    (h.out / ".work" / "stopped.json").write_text(json.dumps({"key": "rulz-flow-0123456789abcdef", "step": 2}),
                                                  encoding="utf-8")
    code, events, err = h.run("run", "train", h.train_request())
    r = done_ok(h, code, events, err)
    assert not h.starts(), h.starts()
    assert (h.out / "mira_v1.safetensors").read_bytes() == b"ended by itself"
    assert [i["id"] for i in r["items"]] == ["step-000002", "final"], r
    assert h.seen(h.n - 1, "note", message="ended by itself at step 3 of 6")
    assert not (folder / "rulz-flow.key").exists()


@scenario
def asked_and_never_started(h):
    """job.json is `asked` and the folder shows no start: it is started with the same key."""
    folder = run_dir(h)
    folder.mkdir(parents=True)
    open_job(h, folder, None, state="asked")
    done_ok(h, *h.run("run", "train", h.train_request()))
    assert h.job()["key"] == "rulz-flow-0123456789abcdef"
    one_training(h)


# ---- Stop


def started(h):
    return kit.until(lambda: (h.job() or {}).get("state") == "started", 90, "the training started")


@scenario
def stop_while_loading(h):
    p, n = h.start("run", "train", h.train_request(), env={"RTJ_FAKE_LOAD": "60"}, test={"first_step_wait": 1.5})
    started(h)
    (h.out / "STOP").touch()
    code, events, err = h.end(p, n)
    assert code == 3, (code, events, err)
    assert not h.trainings() and h.job()["state"] == "ended"
    assert not (run_dir(h) / "rulz-flow.key").exists(), "ended by force: the user's own OOM recovery works again"


@scenario
def stop_when_the_marker_cannot_be_written(h):
    """The stop marker cannot be written: STOP is written all the same, and the training ends."""
    p, n = h.start("run", "train", h.train_request(value={"steps": 400, "save_every": 2}), env=SLOW)
    status = run_dir(h) / "status.json"
    kit.until(lambda: (json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}).get("step", 0) >= 1, 90)
    (h.out / ".work" / "stopped.json").mkdir(parents=True)
    (h.out / "STOP").touch()
    code, events, err = h.end(p, n)
    assert code == 3, (code, events, err)
    assert not h.trainings() and h.job()["state"] == "ended"
    assert "the stop marker could not be written" in err, err
    assert "Stop requested" in (run_dir(h) / "train.log").read_text(encoding="utf-8")


@scenario
def stop_while_training_then_resume(h):
    req = h.train_request()
    # (4 steps are left when STOP is written: 12 s to see it, or a busy PC lets the training end by itself first)
    p, n = h.start("run", "train", req, env={"RTJ_FAKE_STEP": "3"})
    kit.until(lambda: (json.loads((run_dir(h) / "status.json").read_text(encoding="utf-8")) if (run_dir(h) / "status.json").exists() else {}).get("step", 0) >= 2, 90)
    (h.out / "STOP").touch()
    code, events, err = h.end(p, n)
    assert code == 3, (code, events, err)
    assert not h.trainings() and h.job()["state"] == "ended"
    assert not (run_dir(h) / "rulz-flow.key").exists()
    marker = json.loads((h.out / ".work" / "stopped.json").read_text(encoding="utf-8"))
    assert marker["key"] == h.job()["key"] and isinstance(marker["step"], int) and marker["step"] >= 2, marker
    so_far = h.out / "saved-so-far"  # what it saved is there to use, but is no result
    assert list(so_far.glob("*.safetensors")) and not list(h.out.glob("*.safetensors")) and not list(so_far.glob("*.part"))
    (h.out / "STOP").unlink()
    code, events, err = h.run("run", "train", req)
    done_ok(h, code, events, err)
    assert not so_far.exists()
    starts = [x for x in h.starts() if x.startswith("start")]
    assert len(starts) == 2 and starts[0].endswith(" -") and "state_0000" in starts[1] and "OVERLAP" not in h.starts()
    assert not h.seen(h.n - 1, "note", message="stopped in the Trainer")


@scenario
def stop_ignored(h):
    p, n = h.start("run", "train", h.train_request(value={"steps": 400, "save_every": 2}),
                   env={"RTJ_FAKE_IGNORE_STOP": "1", "RTJ_FAKE_STEP": "0.2"}, test={"save_wait": 2.0})
    kit.until(lambda: (run_dir(h) / "state_000002").exists(), 90)
    (h.out / "STOP").touch()
    code, events, err = h.end(p, n)
    assert code == 3, (code, events, err)
    assert not h.trainings() and h.job()["state"] == "ended"
    assert not (run_dir(h) / "rulz-flow.key").exists()


@scenario
def stopped_by_the_user_in_the_trainer(h):
    code, events, err = h.run("run", "train", h.train_request(), env={"RTJ_FAKE_USER_STOP_AT": "3"})
    r = done_ok(h, code, events, err)
    assert [i["id"] for i in r["items"]] == ["step-000002", "step-000003", "final"]
    assert any(e["event"] == "note" and e["level"] == "warning" and "stopped in the Trainer" in e["message"] for e in events)


@scenario
def the_training_fails(h):
    code, events, err = h.run("run", "train", h.train_request(), env={"RTJ_FAKE_FAIL": "CUDA out of memory."})
    assert code == 2 and events[-1]["code"] == "failed" and "CUDA out of memory" in events[-1]["message"], events
    assert h.job()["state"] == "ended"
    assert not (run_dir(h) / "rulz-flow.key").exists(), "failed: the user's own OOM recovery works again"


@scenario
def stdin_closed_lets_it_go_on(h):
    req = h.train_request()
    p, n = h.start("run", "train", req, env=SLOW)
    started(h)
    p.stdin.close()
    code, events, err = h.end(p, n, timeout=20)
    assert code == 3, (code, events, err)
    assert h.trainings() or h.starts()[-1].startswith("end"), "the training goes on"
    assert h.job()["state"] == "started"
    assert (run_dir(h) / "rulz-flow.key").exists(), "a workflow still runs it"
    done_ok(h, *h.run("run", "train", req))  # Resume follows it
    one_training(h)


@scenario
def refused_settings(h):
    src = h.check_step()
    for n, value in enumerate(({"steps": 6, "job_name": "x"}, {"no_such_setting": 1}, {"race": True},
                               {"multi_gpu": "data_parallel"}, {"finetune": True})):
        c, events, err = h.run("run", "train", h.train_request(value=value, source=src), out=h.root / f"out{n}")
        assert c == 2 and events[-1]["code"] == "bad-request", (value, events, err)
    assert not h.starts()


# ---- the tests


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    if not kit.breaks_away():
        pytest.skip("a job object above these tests forbids breaking away")
    return kit.run_all(SCENARIOS, tmp_path_factory.mktemp("train"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_train(ran, name):
    if ran[name] is not None:
        raise ran[name]
