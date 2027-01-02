"""Classic Start and Add to queue (webui._start_training / start_training, webui.queue_run): their refusals, in their
order and with their texts, what Start keeps and removes in a job folder, and what the queue stores. Written on the code
before release 2 of phase 3, server stage 3b split the checks from the start and the add (rule 1: characterised before
the move, unchanged after it). tmp_path only: Popen is faked, no run starts."""
import os
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.train_queue import TrainQueue  # noqa: E402

import webui  # noqa: E402


class FakeProc:
    pid = 999999

    def __init__(self, alive=True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 0


@pytest.fixture
def ui(tmp_path, monkeypatch):
    """webui with its job file and queue in tmp_path, nothing running, Popen faked; `calls` records the order in which
    the job-state checks are asked."""
    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / "job.json")
    monkeypatch.setattr(webui, "QUEUE", TrainQueue(tmp_path / "queue.json"))
    monkeypatch.setattr(webui, "_proc", None)
    monkeypatch.setattr(webui, "_adopted", None)
    monkeypatch.setattr(webui, "_job_dir", None)
    state = {"running": False, "live_test": None, "hf": None, "calls": [], "started": []}

    def reattach():
        state["calls"].append("reattach")
        return state["running"]

    def running():
        state["calls"].append("running")
        return state["running"]

    def live_test(*a, **k):
        state["calls"].append("live_test")
        return state["live_test"]

    def hf(cfg, verb="Not started"):
        state["calls"].append("hf")
        return f"{verb}: {state['hf']}" if state["hf"] else None

    def popen(args, **kw):
        state["started"].append(args)
        return FakeProc()

    monkeypatch.setattr(webui, "reattach_job", reattach)
    monkeypatch.setattr(webui, "_running", running)
    monkeypatch.setattr(webui, "lt_live_test", live_test)
    monkeypatch.setattr(webui, "hf_run_block", hf)
    monkeypatch.setattr(webui.subprocess, "Popen", popen)
    monkeypatch.setattr(webui, "_record_job", lambda pid, job_dir: None)
    data = tmp_path / "data"
    data.mkdir()
    state["tmp"], state["data"] = tmp_path, data
    return state


def config(st, name="run", **kw) -> TrainConfig:
    return TrainConfig(**{"job_name": name, "output_dir": str(st["tmp"] / "output"), "dataset_dir": str(st["data"]),
                          **kw})


def a_state(job: Path, step: int = 250) -> Path:
    d = job / f"state_{step:06d}"
    d.mkdir(parents=True)
    (d / "lora.safetensors").write_bytes(b"x")
    (d / "train_state.pt").write_bytes(b"x")
    return d


def saved_lora(job: Path) -> Path:
    job.mkdir(parents=True, exist_ok=True)
    (job / f"{job.name}_000250.safetensors").write_bytes(b"x")
    return job


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def plain(text: str, st) -> str:
    """The text with the test's folder as <tmp> and / between folders (a repr doubles each backslash)."""
    for tmp in (str(st["tmp"]).replace(os.sep, os.sep * 2), str(st["tmp"])):
        text = text.replace(tmp, "<tmp>")
    return text.replace(os.sep * 2, "/").replace(os.sep, "/")


# ---------------------------------------------------------------- Start: every refusal, in its order


def all_faults(st) -> tuple[dict, list]:
    """A config that every one of classic Start's checks refuses, and the fixes that take them away one by one, in the
    order Start checks them."""
    tmp = st["tmp"]
    other_job = tmp / "output" / "elsewhere"
    other_job.mkdir(parents=True)
    kw = dict(resume_state=str(tmp / "no_state"), dataset_dir=str(tmp / "no_data"), reg_dir=str(tmp / "no_reg"),
              merge_loras=[{"path": str(tmp / "no_merge.safetensors"), "strength": 1.0}],
              sample_model_path="krea/Krea-2-Turbo", model_source="files",
              transformer_file=str(tmp / "no_model.safetensors"),
              transformer_link="https://civitai.com/models/1?modelVersionId=2",
              turbo_lora=str(tmp / "no_turbo.safetensors"))
    saved_lora(tmp / "output" / "run")
    fixes = [("state paths", lambda: kw.pop("resume_state")),
             ("running", lambda: st.update(running=False)),
             ("LoRA test", lambda: st.update(live_test=None)),
             ("HF", lambda: st.update(hf=None)),
             ("merge", lambda: kw.pop("merge_loras")),
             ("dataset", lambda: kw.update(dataset_dir=str(st["data"]))),
             ("reg", lambda: kw.pop("reg_dir")),
             ("foreign", lambda: kw.pop("sample_model_path")),
             ("link", lambda: kw.pop("transformer_link")),
             ("model file", lambda: kw.pop("transformer_file")),
             ("turbo", lambda: kw.pop("turbo_lora"))]
    st.update(running=True, live_test="t1", hf="hf zip not here")
    return kw, fixes


START_TEXTS = [
    "Resume folder <tmp>/no_state is not a saved training state (needs train_state.pt and lora.safetensors).",
    "A training job is already running.",
    "Not started: LoRA test t1 is running and uses the GPUs. Wait for it or stop it first.",
    "Not started: hf zip not here",
    "Not started: Merge LoRA 1 (no_merge.safetensors): file not found: <tmp>/no_merge.safetensors",
    "Dataset folder not found: <tmp>/no_data",
    "Regularisation folder not found: <tmp>/no_reg",
    "Not started: this run trains moss_image, but these settings name another model's files: sample_model_path: "
    "krea/Krea-2-Turbo (a krea2 file). Clear them (or set auto).",
    "Not started: Set either the diffusion model file (transformer_file) or its link (transformer_link), not both: "
    "clear one of them.",
    "transformer_file not found: '<tmp>/no_model.safetensors'",
    "Not started: turbo_lora: <tmp>/no_turbo.safetensors not found. Pick the file again, or set Turbo LoRA to auto or "
    "none.",
]  # (the job name, whose folder holds an earlier run, was the last refusal until 4.140.0: the run is numbered now)


def test_start_refuses_in_its_order_with_its_texts_and_writes_nothing(ui):
    st = ui
    kw, fixes = all_faults(st)
    before = tree(st["tmp"] / "output")
    seen = []
    for what, fix in fixes:
        st["calls"].clear()
        seen.append(plain(webui.start_training(config(st, **{"name": "run", **kw})), st))
        if what == "state paths":
            assert st["calls"] == []  # (the resume state first: no job state was asked yet)
        fix()
    assert seen == START_TEXTS
    assert st["started"] == [] and tree(st["tmp"] / "output") == before  # (nothing written or removed)
    earlier = tree(st["tmp"] / "output" / "run")
    cfg = config(st, **{"name": "run", **kw})
    msg = webui.start_training(cfg)
    # the folder of 'run' holds an earlier run: the run takes the next free name, and the earlier run stays as it is
    assert plain(msg, st) == ("Started job 'run_001' (pid 999999). Config saved to <tmp>/output/run_001/config.yaml It "
                              "is named 'run_001' because 'run' already has an earlier run's files.")
    assert len(st["started"]) == 1 and cfg.job_name == "run_001" and webui._job_dir == st["tmp"] / "output" / "run_001"
    assert tree(st["tmp"] / "output" / "run") == earlier
    assert st["calls"][:3] == ["reattach", "running", "live_test"]


def test_the_start_message_names_the_job_the_pid_and_the_config(ui):
    st = ui
    cfg = config(st)
    msg = webui.start_training(cfg)
    assert msg == f"Started job 'run' (pid 999999). Config saved to {cfg.job_dir() / 'config.yaml'}"
    assert webui._job_dir == cfg.job_dir() and isinstance(webui._proc, FakeProc)
    assert st["started"][0][-2:] == ["--config", str(cfg.job_dir() / "config.yaml")]


# ---------------------------------------------------------------- Start: what it keeps and removes ([A7])


def leftovers(job: Path) -> None:
    job.mkdir(parents=True, exist_ok=True)
    for name, text in (("config.yaml", "old: config\n"), ("train.log", "old log"), ("console.log", "old console"),
                       ("status.json", '{"step": 3}'), ("STOP", ""), ("RACE_DROP", "c1\n"), ("RACE_PICK", "c2\n"),
                       ("SAVE_NOW", ""), ("SAMPLE_NOW", ""),
                       ("per_image_loss.jsonl", "{}\n"), ("oom_recovery.json", "[]"), ("notes.txt", "mine")):
        (job / name).write_text(text, encoding="utf-8")


def test_a_fresh_start_in_a_folder_of_leftovers(ui):
    """The stale control and status files go, the config is replaced, the logs start empty, the rest stays."""
    st = ui
    cfg = config(st)
    leftovers(cfg.job_dir())
    assert webui.start_training(cfg).startswith("Started")
    got = tree(cfg.job_dir())
    assert sorted(got) == ["config.yaml", "console.log", "notes.txt", "per_image_loss.jsonl", "train.log"]
    assert got["config.yaml"] == cfg.to_yaml().encode("utf-8") or yaml.safe_load(got["config.yaml"]) == cfg.to_dict()
    assert got["train.log"] == b"" and got["console.log"] == b"" and got["notes.txt"] == b"mine"


def test_save_now_and_sample_now_leave_their_file_or_say_why_not(ui, monkeypatch):
    """The Monitor's buttons: the file the trainer takes after its step, only for a run that says it can."""
    from rulztrainer import livereq

    job = saved_lora(ui["tmp"] / "output" / "live")
    monkeypatch.setattr(webui, "_job_dir", job)
    status = {"requests": {"save": "", "sample": livereq.NO_PROMPTS}}
    monkeypatch.setattr(webui, "read_status", lambda: status)
    assert webui.ask_training("save") == "No job running." and not (job / "SAVE_NOW").exists()
    ui["running"] = True
    assert webui.ask_training("save") == livereq.ASKED["save"] and (job / "SAVE_NOW").is_file()
    assert webui.ask_training("sample") == f"Sample now: {livereq.NO_PROMPTS}" and not (job / "SAMPLE_NOW").exists()
    status["finetune"] = {"window": 1}
    assert webui.ask_training("save") == livereq.ASKED_FINETUNE
    (job / "SAVE_NOW").unlink()
    status["requests"] = None  # (still loading, or past its last step)
    assert webui.ask_training("save") == f"Save now: {livereq.NOT_NOW}"
    status["requests"] = {"save": "", "sample": ""}
    (job / "STOP").touch()
    assert webui.ask_training("sample") == f"Sample now: {livereq.STOPPING}"
    assert not list(job.glob("*_NOW"))


def test_carrying_on_from_its_own_state_keeps_the_earlier_logs_as_segments(ui):
    st = ui
    job = config(st).job_dir()
    leftovers(job)
    state = a_state(job)
    (job / "train_segment1.log").write_text("first", encoding="utf-8")
    cfg = config(st, resume_state=str(state))
    assert webui.start_training(cfg).startswith("Started")
    got = tree(job)
    assert got["train_segment1.log"] == b"first" and got["train_segment2.log"] == b"old log"
    assert got["console_segment1.log"] == b"old console" and got["status_segment1.json"] == b'{"step": 3}'
    assert "status.json" not in got and "STOP" not in got and "RACE_DROP" not in got and "RACE_PICK" not in got
    assert "SAVE_NOW" not in got and "SAMPLE_NOW" not in got
    assert got["train.log"] == b"" and "oom_recovery.json" not in got  # (a start you make: no recovery tries)


def test_a_log_that_cannot_be_kept_stops_the_start_before_the_config_is_saved(ui, monkeypatch):
    st = ui
    job = config(st).job_dir()
    leftovers(job)
    before = tree(job)["config.yaml"]
    state = a_state(job)
    monkeypatch.setattr(webui, "keep_earlier_logs", lambda d: "train.log could not be kept (locked)")
    cfg = config(st, resume_state=str(state))
    assert webui.start_training(cfg) == "Not started: train.log could not be kept (locked)"
    got = tree(job)
    assert st["started"] == [] and got["status.json"] == b'{"step": 3}' and got["STOP"] == b""
    assert got["config.yaml"] == before  # (the settings of the run that was not started are not kept)


def test_a_taken_name_and_a_running_job_touch_nothing(ui):
    st = ui
    job = config(st).job_dir()
    leftovers(job)
    saved_lora(job)
    before = tree(job)
    st["running"] = True
    assert webui.start_training(config(st)) == "A training job is already running."  # (no folder for run_001 either)
    assert webui.start_training(config(st, name="other")) == "A training job is already running."
    assert tree(job) == before and st["started"] == []
    assert sorted(p.name for p in (st["tmp"] / "output").iterdir()) == ["run"]
    st["running"] = False
    assert webui.start_training(config(st)).startswith("Started job 'run_001'")  # (numbered since 4.140.0)
    assert tree(job) == before and len(st["started"]) == 1


def test_a_name_waiting_in_the_queue_does_not_stop_a_start(ui):
    """Classic Start does not refuse a job name a waiting run uses. Since 4.140.0 it does not start into that run's
    folder either (it did): the waiting run keeps the name, the start takes the next free one."""
    st = ui
    webui.QUEUE.add(config(st).to_dict(), label="x")
    msg = webui.start_training(config(st))
    assert msg.startswith("Started job 'run_001' ") and msg.endswith(
        "It is named 'run_001' because 'run' is already running or queued.")
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run"]


def test_out_of_memory_recovery_keeps_its_ledger_and_its_name(ui):
    st = ui
    job = config(st).job_dir()
    leftovers(job)
    saved_lora(job)
    msg = webui._start_training(config(st), recovery_note="[oom recovery] try 1\n")
    assert msg.startswith("Started job 'run'")
    got = tree(job)
    assert got["oom_recovery.json"] == b"[]"  # (recovery's own start keeps its tries)
    assert got["train.log"] == ("[oom recovery] try 1" + os.linesep).encode()  # (written as text)
    assert got["console.log"] == b"" and "train_segment1.log" not in got


# ---------------------------------------------------------------- Add to queue


QUEUE_TEXTS = [
    "Resume folder <tmp>/no_state is not a saved training state (needs train_state.pt and lora.safetensors).",
    "Not queued: hf zip not here",
    "Not queued: Merge LoRA 1 (no_merge.safetensors): file not found: <tmp>/no_merge.safetensors",
]  # (then the job name, in use or with an earlier run's files, until 4.140.0: the run is numbered now)


def test_queue_refuses_in_its_order_with_its_texts_and_adds_nothing(ui):
    st = ui
    tmp = st["tmp"]
    kw = dict(resume_state=str(tmp / "no_state"),
              merge_loras=[{"path": str(tmp / "no_merge.safetensors"), "strength": 1.0}],
              dataset_dir=str(tmp / "no_data"), transformer_file=str(tmp / "no_model.safetensors"),
              model_source="files")
    st.update(hf="hf zip not here")
    webui.QUEUE.add(config(st, name="run_001").to_dict(), label="waiting")  # (a waiting name: the new name skips it)
    st["running"] = True
    webui._job_dir = tmp / "output" / "run"  # the running job's folder: its name is taken
    seen = []
    fixes = [lambda: kw.pop("resume_state"), lambda: st.update(hf=None), lambda: kw.pop("merge_loras")]
    for fix in fixes:
        st["calls"].clear()
        one = config(st, **kw)
        ok, text = webui.queue_run(one)
        assert not ok and one.job_name == "run"  # (a refused run keeps the name it came with)
        seen.append(plain(text, st))
        fix()
    assert seen == QUEUE_TEXTS, seen
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001"]
    # the name the running job uses: queued under the next free one (refused until 4.140.0)
    ok, text = webui.queue_run(config(st, **kw))
    assert ok and text == ("Queued 'run_002' (#2): it starts when the runs before it are done. It is named 'run_002' "
                           "because 'run' is already running or queued.")
    # a name whose folder holds an earlier run's files: the same
    st.update(running=False)
    saved_lora(tmp / "output" / "run")
    earlier = tree(tmp / "output" / "run")
    ok, text = webui.queue_run(config(st, **kw))
    assert ok and text == ("Queued 'run_003': nothing is running, so it starts in a moment. It is named 'run_003' "
                           "because 'run' already has an earlier run's files.")
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001", "run_002", "run_003"]
    assert tree(tmp / "output" / "run") == earlier
    # the dataset, the model file: not checked now (they may come before the run starts)
    ok, text = webui.queue_run(config(st, name="free", **kw))
    assert ok and text == "Queued 'free': nothing is running, so it starts in a moment."
    entry = webui.QUEUE.snapshot()["waiting"][-1]
    cfg = config(st, name="free", **kw)
    assert entry["config"] == cfg.to_dict() and entry["label"] == cfg.arch_name() and entry["job"] == "free"
    numbered = webui.QUEUE.snapshot()["waiting"][-2]
    assert numbered["config"]["job_name"] == "run_003" and numbered["job"] == "run_003"


def test_queue_while_a_job_runs_names_its_place(ui):
    st = ui
    st["running"] = True
    webui._job_dir = st["tmp"] / "output" / "busy"
    ok, text = webui.queue_run(config(st, name="a"))
    assert ok and text == "Queued 'a' (#1): it starts when the runs before it are done."
    ok, text = webui.queue_run(config(st, name="b"))
    assert ok and text == "Queued 'b' (#2): it starts when the runs before it are done."
    ok, text = webui.queue_run(config(st, name="A" if os.name == "nt" else "a"))
    # a name in use (told apart as folders are: A is a on Windows) is numbered, not refused (since 4.140.0)
    first = "A" if os.name == "nt" else "a"
    assert ok and text == (f"Queued '{first}_001' (#3): it starts when the runs before it are done. It is named "
                           f"'{first}_001' because '{first}' is already running or queued.")
    assert st["calls"][:1] == ["reattach"]


def test_the_queue_checks_a_resume_state_now(ui):
    """Add to queue checks that the training state is complete now (check_state_paths, must exist)."""
    st = ui
    state = a_state(st["tmp"] / "output" / "earlier")
    (state / "train_state.pt").unlink()
    ok, text = webui.queue_run(config(st, resume_state=str(state)))
    assert not ok and text.startswith("Resume folder ") and "is not a saved training state" in text
