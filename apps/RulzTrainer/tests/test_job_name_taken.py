"""One name, one run (rulztrainer.runplan, webui.queue_run / _start_training): a new run is refused a job folder that
holds an earlier run's output and told the next free name; carrying that run on is not a new run. tmp_path only: no
run is started (the job's process is faked)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import runplan  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def leftovers(job: Path) -> Path:
    """What a run that never saved anything leaves: its config and logs."""
    job.mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "train.log", "console.log", "status.json", "per_image_loss.jsonl"):
        (job / name).write_text("x", encoding="utf-8")
    return job


def saved_lora(job: Path) -> Path:
    leftovers(job)
    (job / f"{job.name}_000250.safetensors").write_bytes(b"x")
    return job


def a_state(job: Path, step: int = 250) -> Path:
    leftovers(job)
    d = job / f"state_{step:06d}"
    d.mkdir()
    (d / "lora.safetensors").write_bytes(b"x")
    (d / "train_state.pt").write_bytes(b"x")  # written last: what makes a saved state complete
    return d


# ---- what holds output


def test_an_empty_or_leftovers_only_folder_is_free(tmp_path):
    assert not runplan.holds_output(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    assert not runplan.holds_output(tmp_path / "empty")
    assert not runplan.holds_output(leftovers(tmp_path / "logs"))
    probes = leftovers(tmp_path / "strangers") / "probes"
    probes.mkdir()
    (probes / "body_strangers.npz").write_bytes(b"x")  # set up at the start, no picture yet
    assert not runplan.holds_output(tmp_path / "strangers")


def test_a_saved_lora_a_state_or_pictures_take_the_folder(tmp_path):
    assert runplan.holds_output(saved_lora(tmp_path / "lora"))
    a_state(tmp_path / "state")
    assert runplan.holds_output(tmp_path / "state")
    samples = leftovers(tmp_path / "samples") / "samples" / "step_000100"
    samples.mkdir(parents=True)
    (samples / "0.png").write_bytes(b"x")
    assert runplan.holds_output(tmp_path / "samples")
    probes = leftovers(tmp_path / "probed") / "probes"
    probes.mkdir()
    (probes / "step000250_face_0.png").write_bytes(b"x")
    assert runplan.holds_output(tmp_path / "probed")


def test_a_run_stopped_before_its_first_step_leaves_the_name_free(tmp_path):
    """Start, see a wrong setting, stop: the run has its step-0 sample and probe (both made before training by
    default) and the probe's record, and nothing a later run would mix with."""
    job = leftovers(tmp_path / "early")
    for folder, name in (("samples", "step000000_0.png"), ("probes", "step000000_face_0.png"),
                         ("probes", "c1_step000000_body_0.png")):
        (job / folder).mkdir(exist_ok=True)
        (job / folder / name).write_bytes(b"x")
    (job / "likeness.jsonl").write_text("{}\n", encoding="utf-8")
    assert not runplan.holds_output(job)
    (job / "samples" / "step000100_0.png").write_bytes(b"x")  # it trained on: a sample after step 0
    assert runplan.holds_output(job)


def test_a_file_inside_the_state_folder_names_that_state(tmp_path):
    """resume_state may be a file of the state (Trainer.load_state takes its folder)."""
    out = tmp_path / "output"
    own = a_state(out / "run")
    assert runplan.job_name_taken("run", out, str(own / "lora.safetensors")) is None
    assert runplan.job_name_taken("other", out, str(own / "lora.safetensors")) is None  # (a free name)
    a_state(out / "third")
    assert runplan.job_name_taken("third", out, str(own / "lora.safetensors")) == "third_001"


def test_names_are_told_apart_as_their_folders_are(tmp_path, monkeypatch):
    """On Windows `Portrait` and `portrait` are one folder, so one of them running or queued takes both."""
    monkeypatch.setattr(runplan.os.path, "normcase", str.lower)
    assert runplan.name_in("portrait", {"Portrait"}) and not runplan.name_in("portrait", {"landscape"})
    assert runplan.next_free_name("run", {"RUN_001"}, tmp_path) == "run_002"
    monkeypatch.setattr(runplan.os.path, "normcase", lambda s: s)
    assert not runplan.name_in("portrait", {"Portrait"})


def test_carrying_on_from_its_own_state_is_allowed_another_jobs_is_not(tmp_path):
    out = tmp_path / "output"
    own = a_state(out / "run")
    other = a_state(out / "other")
    assert runplan.job_name_taken("run", out, str(own)) is None
    assert runplan.job_name_taken("run", out, str(other)) == "run_001"
    assert runplan.job_name_taken("run", out, "") == "run_001"
    assert runplan.job_name_taken("fresh", out, str(other)) is None  # a new name may start from any state


def test_the_free_name_skips_busy_names_and_taken_folders(tmp_path):
    out = tmp_path / "output"
    saved_lora(out / "run")
    a_state(out / "run_001")
    leftovers(out / "run_003")  # saved nothing: free
    # a name without a number takes _001, _002 ... (since 4.140.0; _2, _3 before)
    assert runplan.next_free_name("run", set(), out) == "run_002"
    assert runplan.next_free_name("run", {"run_002"}, out) == "run_003"
    assert runplan.next_free_name("run", {"run_002", "run_003"}, out) == "run_004"
    assert runplan.next_free_name("fresh", set(), out) == "fresh_001"
    # a name that ends in _N counts on from N, with as many digits as it has
    assert runplan.next_free_name("run_2", set(), out) == "run_3"
    assert runplan.next_free_name("run_001", set(), out) == "run_002"
    assert runplan.next_free_name("run_007", set(), out) == "run_008"
    assert runplan.next_free_name("run_999", set(), out) == "run_1000"
    assert runplan.next_free_name("v2_lora", set(), out) == "v2_lora_001"
    # an earlier release's run_2 does not stop the count: the new names are their own row
    a_state(out / "old_2")
    saved_lora(out / "old")
    assert runplan.next_free_name("old", set(), out) == "old_001"


def test_a_taken_name_is_settled_on_the_next_free_one(tmp_path):
    """4.140.0: a new run whose name is taken is not refused, it takes the next free name (settle_job_name)."""
    out = tmp_path / "output"

    def cfg(name="run", **kw):
        return TrainConfig(job_name=name, output_dir=str(out), **kw)

    one = cfg()
    assert runplan.settle_job_name(one) is None and one.job_name == "run"  # (a free name stays)
    leftovers(out / "run")
    assert runplan.settle_job_name(one) is None and one.job_name == "run"  # (a folder that saved nothing is free)
    own = a_state(out / "run")
    assert runplan.settle_job_name(one) == ("run", runplan.HAS_FILES) and one.job_name == "run_001"
    assert runplan.settle_job_name(one) is None and one.job_name == "run_001"  # (settled: a second look changes nothing)
    # the names in use are skipped; a name in use is taken although its folder is empty
    two = cfg()
    assert runplan.settle_job_name(two, {"run_001"}) == ("run", runplan.HAS_FILES) and two.job_name == "run_002"
    three = cfg("new")
    assert runplan.settle_job_name(three, {"new"}, {"new"}) == ("new", runplan.IN_USE) and three.job_name == "new_001"
    assert runplan.settle_job_name(cfg("new"), {"new"}) is None  # (busy alone only steers the new name)
    # a run that carries the earlier run on from one of its own states is that run: it keeps the name
    carry = cfg(resume_state=str(own))
    assert runplan.settle_job_name(carry) is None and carry.job_name == "run"
    assert runplan.settle_job_name(carry, {"run"}, {"run"}) is None and carry.job_name == "run"
    # from another job's state it is a new run: the next free name
    other = a_state(out / "other")
    away = cfg(resume_state=str(other))
    assert runplan.settle_job_name(away) == ("run", runplan.HAS_FILES) and away.job_name == "run_001"


def test_the_note_names_both_names_and_the_reason():
    before = runplan.renamed_note("run", "run_001", runplan.HAS_FILES)
    assert before == ("This run will be named 'run_001': 'run' already has an earlier run's files, and a new run never "
                      "writes into an earlier run's folder. Give it another job name if you want one of your own.")
    assert runplan.renamed_note("run", "run_001", runplan.IN_USE, done=True) == (
        "It is named 'run_001' because 'run' is already running or queued.")


# ---- the WebUI


@pytest.fixture
def ui(tmp_path, monkeypatch):
    """webui with its job file and queue in tmp_path, nothing running, and Popen faked (no run starts)."""
    import webui
    from rulztrainer.train_queue import TrainQueue

    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / "job.json")
    monkeypatch.setattr(webui, "QUEUE", TrainQueue(tmp_path / "queue.json"))
    monkeypatch.setattr(webui, "_proc", None)
    monkeypatch.setattr(webui, "_adopted", None)
    monkeypatch.setattr(webui, "_job_dir", None)
    started = []

    class FakeProc:
        pid = 999999

        def poll(self):
            return None

    def fake_popen(args, **kw):
        started.append(args)
        return FakeProc()

    monkeypatch.setattr(webui.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(webui, "_record_job", lambda pid, job_dir: None)
    data = tmp_path / "data"
    data.mkdir()

    def cfg(name="run", **kw):
        return TrainConfig(job_name=name, output_dir=str(tmp_path / "output"), dataset_dir=str(data), **kw)

    return webui, cfg, started


def snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*")}


def test_queue_and_start_number_a_taken_name_and_leave_the_earlier_run_alone(ui):
    """4.140.0 (refused until then): the run goes under the next free name, the earlier run's folder is not touched."""
    webui, cfg, started = ui
    job = saved_lora(cfg().job_dir())
    before = snapshot(job)
    one = cfg()
    ok, msg = webui.queue_run(one)
    assert ok and msg.endswith("It is named 'run_001' because 'run' already has an earlier run's files."), msg
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001"] and one.job_name == "run_001"
    assert webui.QUEUE.snapshot()["waiting"][0]["config"]["job_name"] == "run_001"
    two = cfg()
    msg = webui.start_training(two)  # (run_001 waits in the queue: the start skips that name)
    assert msg.startswith("Started job 'run_002' (pid 999999).") and msg.endswith(
        "It is named 'run_002' because 'run' already has an earlier run's files."), msg
    assert len(started) == 1 and snapshot(job) == before and webui._job_dir == cfg("run_002").job_dir()
    assert (cfg("run_002").job_dir() / "config.yaml").is_file() and two.job_name == "run_002"
    assert "job_name: run_002" in (cfg("run_002").job_dir() / "config.yaml").read_text(encoding="utf-8")


def test_the_queues_own_start_keeps_the_name_the_run_was_queued_with(ui):
    """A waiting run is looked for under the name it was queued with (the queue's lines, a vast.ai Fleet's look at an
    instance), so the queue's own start never renames: a folder that filled since the add (by a hand, by a start
    outside this WebUI) refuses it with the free name, as before 4.140.0."""
    webui, cfg, started = ui
    job = saved_lora(cfg().job_dir())
    before = snapshot(job)
    ok, msg = webui._start_queued(cfg().to_dict())
    assert not ok and msg.startswith("Not started: Job name 'run' already has") and "'run_001' is free" in msg
    assert started == [] and snapshot(job) == before and not cfg("run_001").job_dir().exists()


def test_a_start_under_a_name_that_waits_in_the_queue_is_numbered(ui):
    """The waiting run keeps its name and its folder; the run started by hand takes the next free name (until 4.140.0
    it started under the same name, and the waiting run was then refused at its turn for the filled folder)."""
    webui, cfg, started = ui
    ok, _ = webui.queue_run(cfg())
    assert ok
    msg = webui.start_training(cfg())
    assert msg.startswith("Started job 'run_001'") and msg.endswith(
        "It is named 'run_001' because 'run' is already running or queued."), msg
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run"] and len(started) == 1
    assert not cfg().job_dir().exists() and webui._job_dir == cfg("run_001").job_dir()  # (its folder is still free)


def test_a_refused_start_gives_the_name_back(ui):
    """The settings a refused Start was made from keep their job name (nothing ran under the new one)."""
    webui, cfg, started = ui
    saved_lora(cfg().job_dir())
    one = cfg()
    one.dataset_dir = str(cfg().job_dir().parent / "no_data")
    msg = webui.start_training(one)
    assert msg.startswith("Dataset folder not found") and started == [] and one.job_name == "run"
    assert not cfg("run_001").job_dir().exists()


def test_the_wizards_review_names_a_taken_job_name(ui):
    webui, cfg, _ = ui
    data = {"images": 3, "captioned": 3}
    assert not any("is free" in text for _, text in webui.review_issues(cfg(), None, data, 1))
    saved_lora(cfg().job_dir())
    found = webui.review_issues(cfg(), None, data, 1)
    assert not any("run_001" in text for kind, text in found if kind == "error")  # (an error until 4.140.0)
    assert [text for kind, text in found if kind == "warning" and "run_001" in text] == [
        "This run will be named 'run_001': 'run' already has an earlier run's files, and a new run never writes into "
        "an earlier run's folder. Give it another job name if you want one of your own."]


def test_a_free_name_and_a_leftovers_folder_start(ui):
    webui, cfg, started = ui
    leftovers(cfg("run").job_dir())
    assert webui.start_training(cfg("run")).startswith("Started")
    assert len(started) == 1


def test_a_free_name_is_queued(ui):
    webui, cfg, _ = ui
    saved_lora(cfg("run").job_dir())
    ok, msg = webui.queue_run(cfg("run_001"))
    assert ok and [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001"]
    assert "It is named" not in msg  # (the name was free: nothing to say)
    # a waiting name is busy: the next free name skips it
    ok, msg = webui.queue_run(cfg("run"))
    assert ok and [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001", "run_002"]
    # a name that only waits in the queue (no folder yet) is taken too
    ok, msg = webui.queue_run(cfg("run_002"))
    assert ok and msg.endswith("It is named 'run_003' because 'run_002' is already running or queued.")
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001", "run_002", "run_003"]


def test_resume_from_its_own_state_starts(ui):
    webui, cfg, started = ui
    state = a_state(cfg().job_dir())
    assert webui.start_training(cfg(resume_state=str(state))).startswith("Started")
    assert len(started) == 1


def test_resume_from_another_jobs_state_takes_the_next_free_name(ui):
    """Another job's state under a taken name is a new run: the next free name (refused until 4.140.0), never the
    taken folder."""
    webui, cfg, started = ui
    other = a_state(cfg("other").job_dir())
    job = saved_lora(cfg("run").job_dir())
    before = snapshot(job)
    msg = webui.start_training(cfg("run", resume_state=str(other)))
    assert msg.startswith("Started job 'run_001'") and len(started) == 1 and snapshot(job) == before
    assert webui._job_dir == cfg("run_001").job_dir()


def test_out_of_memory_recoverys_restart_carries_on(ui):
    webui, cfg, started = ui
    saved_lora(cfg().job_dir())  # a restart with nothing to resume from, in its own folder
    assert webui._start_training(cfg(), recovery_note="[oom recovery] try 1 of 3\n").startswith("Started")
    assert len(started) == 1
