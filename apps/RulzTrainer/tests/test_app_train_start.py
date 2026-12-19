"""The Train page's stage 3b (docs/new-ui-contract.md, "The summary" and "Start and Add to queue"; phase 3, release 2):
webui.blocking (what stops Start and Add to queue), GET /draft/summary, POST /draft/start and POST /draft/queue, and
the locks that keep two clicks at once from both passing a check. The classic Start's and Add to queue's own texts are
pinned in test_start_queue_checks.py (on the code before the split, unchanged after); the trainer's first checks in
test_first_checks.py. tmp_path only, CPU only: Popen is faked, no run starts.

The same two-at-once test for POST /runs/queue-again (one entry, one refusal with the classic text) is in
test_app_run_actions.py (stage 3c)."""
import contextlib
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer.app import trainroutes  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.train_queue import TrainQueue  # noqa: E402
from test_app_train_routes import Train  # noqa: E402

LINK = "https://civitai.com/models/1?modelVersionId=2"
VIDEO_FRAMES = "train_frames 17: not available for MOSS-Image"


class FakeProc:
    pid = 999999

    def poll(self):
        return None


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """webui with its job file and queue in tmp_path, nothing running, no LoRA test, Popen faked (`started` lists
    each start; `gate`, when set, is called inside Popen and inside QUEUE.add before the add)."""
    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / "job.json")
    monkeypatch.setattr(webui, "QUEUE", TrainQueue(tmp_path / "queue.json"))
    monkeypatch.setattr(webui, "_proc", None)
    monkeypatch.setattr(webui, "_adopted", None)
    monkeypatch.setattr(webui, "_job_dir", None)
    monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: None)
    monkeypatch.setattr(webui, "_record_job", lambda pid, job_dir: None)
    st = {"started": [], "gate": None, "tmp": tmp_path}

    def popen(args, **kw):
        if st["gate"] is not None:
            st["gate"]()
        st["started"].append(args)
        return FakeProc()

    monkeypatch.setattr(webui.subprocess, "Popen", popen)
    add, writes = webui.QUEUE.add, threading.Lock()  # (the test's own lock: only the file write, never the check)

    def gated_add(*a, **k):
        if st["gate"] is not None:
            st["gate"]()
        with writes:
            return add(*a, **k)

    monkeypatch.setattr(webui.QUEUE, "add", gated_add)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(b"x")
    st["data"] = data
    return st


def cfg_of(st, name="run", **kw) -> TrainConfig:
    return TrainConfig(**{"job_name": name, "output_dir": str(st["tmp"] / "output"), "dataset_dir": str(st["data"]),
                          **kw})


def unlocked(monkeypatch):
    """The locks the click paths take, as no locks at all: what the concurrency tests must fail on."""
    monkeypatch.setattr(webui.JOB, "start_lock", contextlib.nullcontext())
    monkeypatch.setattr(webui.QUEUE, "lock", contextlib.nullcontext())
    # the model cleanup lock (rulztrainer.modelstore) is held around every start and queue add too
    monkeypatch.setattr(webui.modelstore, "start_guard", lambda **kw: contextlib.nullcontext())


def meet(n: int, seconds: float = 1.5):
    """A gate where n threads wait for each other (at most `seconds`: a thread kept out by a lock lets the one inside
    go on alone)."""
    barrier = threading.Barrier(n)

    def gate():
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(seconds)

    return gate


def at_once(*calls):
    out = [None] * len(calls)

    def run(i, fn):
        out[i] = fn()

    threads = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return out


# ---------------------------------------------------------------- blocking


def test_blocking_lists_the_classic_texts_in_order(machine):
    st = machine
    tmp = st["tmp"]
    cfg = cfg_of(st, dataset_dir=str(tmp / "no_data"), resume_state=str(tmp / "no_state"),
                 merge_loras=[{"path": str(tmp / "no_merge.safetensors"), "strength": 1.0}])
    found = webui.blocking(cfg)
    assert [t.split(":")[0] for t in found["start"]] == [f"Resume folder {tmp / 'no_state'} is not a saved training "
                                                         "state (needs train_state.pt and lora.safetensors).".split(":")[0],
                                                         "Not started", "Dataset folder not found"]
    assert found["start"][1].startswith("Not started: Merge LoRA 1 (no_merge.safetensors): file not found")
    assert found["queue"][0] == found["start"][0]
    assert found["queue"][1].startswith("Not queued: Merge LoRA 1 (no_merge.safetensors): file not found")
    assert len(found["queue"]) == 2  # (the dataset is not checked for the queue)
    assert webui.blocking(cfg_of(st)) == {"start": [], "queue": [], "warnings": []}


def test_a_running_job_stops_start_not_the_queue(machine):
    st = machine
    webui.JOB.proc = FakeProc()
    webui.JOB.job_dir = st["tmp"] / "output" / "busy"
    found = webui.blocking(cfg_of(st))
    assert found["start"] == ["A training job is already running."] and found["queue"] == []
    # the running job's name: Add to queue numbers the run (it refused it until 4.140.0), and the summary says so
    found = webui.blocking(cfg_of(st, name="busy"))
    assert found["queue"] == [] and found["start"] == ["A training job is already running."]
    assert found["warnings"] == [
        "This run will be named 'busy_001': 'busy' is already running or queued, and a new run never writes into an "
        "earlier run's folder. Give it another job name if you want one of your own."]


def test_a_job_name_with_an_earlier_runs_files_blocks_nothing(machine):
    """4.140.0: Start and Add to queue give the run the next free name; the summary says which, as a warning."""
    st = machine
    job = st["tmp"] / "output" / "run"
    job.mkdir(parents=True)
    (job / "run_000250.safetensors").write_bytes(b"x")
    found = webui.blocking(cfg_of(st))
    assert found["start"] == [] and found["queue"] == []
    assert found["warnings"] == [
        "This run will be named 'run_001': 'run' already has an earlier run's files, and a new run never writes into "
        "an earlier run's folder. Give it another job name if you want one of your own."]
    cfg = cfg_of(st)
    webui.blocking(cfg)
    assert cfg.job_name == "run"  # (the summary only looks: the settings keep their name)


def test_carrying_on_beside_itself_is_still_refused_by_the_queue(machine):
    """A run that carries an earlier run on from that run's own state IS that run: it keeps its name, so it cannot
    wait in the queue while that name runs."""
    st = machine
    job = st["tmp"] / "output" / "busy"
    state = job / "busy_state_000250"
    state.mkdir(parents=True)
    for name in ("train_state.pt", "lora.safetensors"):
        (state / name).write_bytes(b"x")
    webui.JOB.proc = FakeProc()
    webui.JOB.job_dir = job
    found = webui.blocking(cfg_of(st, name="busy", resume_state=str(state)))
    assert found["queue"] == ["Job name 'busy' is already running or queued; give this run another job name so it "
                              "doesn't overwrite that one's folder ('busy_001' is free)."]
    assert not any("will be named" in t for t in found["warnings"])


def test_a_race_row_that_changes_a_shared_setting_blocks_both(machine):
    st = machine
    rows = [{"name": "a", "learning_rate": 1e-4}, {"name": "b", "batch_size": 2}]
    found = webui.blocking(cfg_of(st, race=True, probe_every=50, race_configs=rows))
    try:
        webui.validated_config(cfg_of(st, race=True, probe_every=50, race_configs=rows))
        raise AssertionError("race.validate took it")
    except ValueError as e:
        text = f"A setting is invalid: {e}"
    assert found["start"][0] == text and found["queue"][0] == text
    assert found["start"].count(text) == 1  # (validate() says it again: listed once)


def test_a_merge_row_out_of_range_blocks_both_with_the_classic_text(machine):
    st = machine
    lora = st["tmp"] / "a.safetensors"
    lora.write_bytes(b"x")
    cfg = cfg_of(st, merge_loras=[{"path": str(lora), "strength": float("inf")}])
    want = [t for lv, t in webui.merge_loras_issues(cfg) if lv == "error"][0]
    found = webui.blocking(cfg)
    assert f"Not started: {want}" in found["start"] and f"Not queued: {want}" in found["queue"]


def test_q1_a_named_video_family_passes(machine):
    """[A1] (a): a Wan 2.2 TI2V-5B run from an own-named single file with 17 frames, the type named: the trainer's
    first checks pass, so nothing blocks."""
    st = machine
    model = st["tmp"] / "my_model.safetensors"
    model.write_bytes(b"x")
    cfg = cfg_of(st, model_source="files", transformer_file=str(model), train_frames=17, model_arch="wan22_5b")
    found = webui.blocking(cfg)
    assert not any(VIDEO_FRAMES in t for t in found["start"] + found["queue"] + found["warnings"]), found


def test_q1_an_own_named_file_on_auto_is_refused_as_the_trainer_refuses_it(machine):
    """[A1]: the same file with the type on auto: the trainer reads MOSS-Image from the names and refuses the frames;
    Start and Add to queue are refused with that text. With the file missing, Start says the file first."""
    st = machine
    model = st["tmp"] / "my_model.safetensors"
    model.write_bytes(b"x")
    cfg = cfg_of(st, model_source="files", transformer_file=str(model), train_frames=17)
    found = webui.blocking(cfg)
    assert found["start"][-1].startswith(VIDEO_FRAMES) and found["queue"][-1].startswith(VIDEO_FRAMES)
    model.unlink()
    found = webui.blocking(cfg)
    assert found["start"][0] == f"transformer_file not found: {str(model)!r}"
    assert found["queue"][-1].startswith(VIDEO_FRAMES)


BATCH_0 = ("batch_size and gradient_accumulation must be 1 or more (gradient_accumulation 0 would train no image and "
           "save the LoRA untrained)")


def test_with_a_link_a_refusal_no_family_takes_blocks(machine):
    """[F3] The link carve-out is narrow: batch_size 0 is refused by every family the linked file could be, so it
    blocks Start and Add to queue with a link as without one."""
    st = machine
    for kw in ({"transformer_link": LINK}, {"transformer_link": LINK, "model_path": "Wan-AI/Wan2.2-TI2V-5B"}, {}):
        found = webui.blocking(cfg_of(st, model_source="files", batch_size=0, **kw))
        assert found["start"] == found["queue"] == [BATCH_0] and found["warnings"] == [], (kw, found)


def test_with_a_link_on_auto_a_refusal_some_family_takes_is_a_warning(machine):
    """[F3] An own-named linked file with 17 frames, the type on auto: the names read MOSS-Image, which refuses the
    frames, but Wan 2.2 TI2V-5B (a family the file could be) takes them: the trainer reads the downloaded file
    first, so the refusal is a warning that says when the settings are checked again."""
    st = machine
    found = webui.blocking(cfg_of(st, model_source="files", transformer_link=LINK, train_frames=17))
    assert found["start"] == [] and found["queue"] == []
    assert len(found["warnings"]) == 1 and found["warnings"][0].startswith(VIDEO_FRAMES)
    assert found["warnings"][0].endswith(". " + webui.LINK_LATER)


def test_with_a_link_and_the_type_named_the_refusal_blocks(machine):
    """[F3] The type named with a link: the downloaded file cannot change the family, so the trainer's refusal blocks
    as without a link."""
    st = machine
    found = webui.blocking(cfg_of(st, model_source="files", transformer_link=LINK, train_frames=17,
                                  model_arch="moss_image"))
    assert found["start"][-1].startswith(VIDEO_FRAMES) and found["queue"][-1].startswith(VIDEO_FRAMES)
    assert found["warnings"] == []


def test_the_link_families_come_from_the_code():
    """[F3, G5] Every family read from a single file (Arch.supports_single_files) but Wan 2.2 A14B's two experts:
    worked out here from the arch table, and pinned by name so a family dropped or added shows up."""
    from rulztrainer.archs import ARCH_NAMES, arch_by_name

    fams = webui.link_families()
    two_experts = {"wan22_14b", "wan22_14b_i2v"}
    assert set(fams) == {n for n in ARCH_NAMES if arch_by_name(n).supports_single_files} - two_experts
    assert len(fams) == len(set(fams))
    assert set(fams) == {"moss_image", "fibo2", "krea2", "qwen_image21", "flux3_klein", "flux2_klein",
                         "flux2_klein4b", "ideogram4", "ideogram46", "minimax_h3", "p_h3_image", "minimax_h3_image",
                         "pan2", "sdxl", "zimage", "anima", "ostris_mgit", "wan22_5b", "ltx2", "ltx25"}


def test_a_link_problem_blocks_start_and_the_queue(machine):
    st = machine
    model = st["tmp"] / "m.safetensors"
    model.write_bytes(b"x")
    found = webui.blocking(cfg_of(st, model_source="files", transformer_link=LINK, transformer_file=str(model)))
    problem = "Set either the diffusion model file (transformer_file) or its link (transformer_link), not both: " \
              "clear one of them."
    assert f"Not started: {problem}" in found["start"] and found["queue"] == [f"Not queued: {problem}"]
    assert not any(problem in w for w in found["warnings"])


def test_a_race_rows_own_link_counts_only_with_the_race_on(machine):
    """[F3] A race row's own transformer_link: refused by the race's checks when the race is on; with the race off the
    rows are not trained, so the link is not used and makes nothing a warning."""
    st = machine
    rows = [{"name": "a", "transformer_link": LINK}, {"name": "b"}]
    on = webui.blocking(cfg_of(st, race=True, probe_every=50, race_configs=rows))
    assert on["start"][0].startswith("A setting is invalid: ") and on["queue"][0] == on["start"][0]
    off_cfg = cfg_of(st, race=False, race_configs=rows, train_frames=17)
    assert not webui.config_has_link(off_cfg)
    off = webui.blocking(off_cfg)
    assert off["start"][-1].startswith(VIDEO_FRAMES) and off["queue"][-1].startswith(VIDEO_FRAMES)
    assert off["warnings"] == []


def test_blocking_runs_every_check_and_a_broken_one_is_a_refusal(machine, monkeypatch):
    """[F4] A check that raises is itself a refusal (its type and text), and the checks after it still run."""
    st = machine

    def broken(*a, **k):
        raise RuntimeError("zip list unreadable")

    monkeypatch.setattr(webui, "hf_run_block", broken)
    found = webui.blocking(cfg_of(st, dataset_dir=str(st["tmp"] / "no_data")))
    assert found["start"][:2] == ["RuntimeError: zip list unreadable",
                                  f"Dataset folder not found: {st['tmp'] / 'no_data'}"]
    assert found["queue"] == ["RuntimeError: zip list unreadable"]


def test_blocking_changes_nothing(machine, monkeypatch):
    st = machine
    monkeypatch.setattr(webui, "reattach_job", lambda: (_ for _ in ()).throw(AssertionError("reattached")))
    cfg = cfg_of(st, race=True, probe_every=50, race_configs=[{"name": "a"}, {"name": "b", "lora_rank": 8}])
    before = cfg.to_dict()
    webui.blocking(cfg)
    webui.train_summary(cfg, 1)
    assert cfg.to_dict() == before and st["started"] == [] and webui.QUEUE.snapshot()["waiting"] == []
    assert not (st["tmp"] / "output").exists()


# ---------------------------------------------------------------- the routes


@pytest.fixture
def train(tmp_path, monkeypatch, machine):
    monkeypatch.chdir(tmp_path)
    t = Train(tmp_path / "srv")
    h = t.ui.hooks
    h.blocking = lambda cfg: webui.blocking(cfg)
    h.train_summary = lambda cfg, n, memo=None: webui.train_summary(cfg, n, memo)
    h.start_run = lambda cfg: webui.when_valid(webui.start_training_result, cfg)
    h.queue_add = lambda cfg: webui.when_valid(webui.queue_add_result, cfg)
    h.emptied_notice = webui.emptied_notice
    t.change({"job_name": "run", "output_dir": str(tmp_path / "output"), "datasets": [{"path": str(machine["data"])}]})
    return t


def test_start_answers_the_run_and_writes_its_config(train, machine):
    r = train.post("/draft/start")
    assert r.status_code == 200, r.text
    out = r.json()
    job = machine["tmp"] / "output" / "run"
    assert out["started"] is True and out["message"].startswith("Started job 'run' (pid 999999). Config saved to ")
    assert out["run"] == train.ui.resolver.local_id(job) and out["notices"] == []
    assert (job / "config.yaml").is_file() and len(machine["started"]) == 1


def test_start_refused_and_stale(train, machine):
    webui.JOB.proc = FakeProc()
    webui.JOB.job_dir = machine["tmp"] / "output" / "busy"
    r = train.post("/draft/start")
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert r.json()["message"] == "A training job is already running."
    r = train.post("/draft/start", stale=True)
    assert r.status_code == 409 and r.json()["error"] == "rev"
    assert train.post("/draft/start", token=False).status_code in (401, 403)


def test_queue_answers_the_entry(train, machine):
    r = train.post("/draft/queue")
    assert r.status_code == 200, r.text
    entry = webui.QUEUE.snapshot()["waiting"][0]
    assert r.json() == {"queued": True, "entry": f"queue:{entry['id']}", "notices": [],
                        "message": "Queued 'run': nothing is running, so it starts in a moment."}
    # the same settings again: queued under the next free name (refused until 4.140.0), and the draft keeps its name
    r = train.post("/draft/queue")
    assert r.status_code == 200, r.text
    second = webui.QUEUE.snapshot()["waiting"][1]
    assert r.json() == {"queued": True, "entry": f"queue:{second['id']}", "notices": [], "message": (
        "Queued 'run_001': nothing is running, so it starts in a moment. It is named 'run_001' because 'run' is "
        "already running or queued.")}
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run", "run_001"]
    assert second["config"]["job_name"] == "run_001" and train.ui.draft().config().job_name == "run"


def test_an_emptied_box_is_named(train):
    train.change({"lora_rank": None})
    r = train.post("/draft/queue")
    assert r.status_code == 200, r.text
    assert r.json()["notices"] == [{"level": "warning", "message": "Empty boxes use their defaults: lora_rank = 16"}]


def test_summary_shape_and_changes(train, machine):
    train.change({"lora_rank": 32})
    r = train.client.get("/api/v1/draft/summary")
    assert r.status_code == 200, r.text
    s = r.json()
    d = train.ui.draft()
    assert (s["id"], s["rev"]) == (d.id, d.rev)
    assert set(s) == {"id", "rev", "rows", "notes", "issues", "changes", "start", "queue", "later"}
    assert [x["label"] for x in s["rows"]][:3] == ["Job", "Dataset", "Trigger word"]
    assert {"key": "lora_rank", "label": "Rank", "value": 32, "app": 16} in s["changes"] or any(
        c["key"] == "lora_rank" and c["value"] == 32 and c["app"] == 16 for c in s["changes"])
    assert s["start"] == {"can": True, "why": ""} and s["queue"] == {"can": True, "why": ""}
    assert s["notes"]["steps"].startswith("About ") and s["notes"]["race"] == "" and s["notes"]["noise"] == ""
    assert s["later"] == ("Some checks run when you press Start: whether a run started elsewhere is still going.")
    levels = [i["level"] for i in s["issues"]]
    assert levels == sorted(levels, key=("error", "warning", "info").index)


def test_summary_says_what_blocks(train, machine):
    train.change({"datasets": [{"path": str(machine["tmp"] / "gone")}]})
    s = train.client.get("/api/v1/draft/summary").json()
    text = f"Dataset folder not found: {machine['tmp'] / 'gone'}"
    assert s["start"] == {"can": False, "why": text} and s["queue"]["can"] is True
    assert {"level": "error", "message": text, "blocks": ["start"]} in s["issues"]


def test_summary_mentions_the_links_download(train):
    train.change({"model_source": "Single safetensors files (ComfyUI)"})
    train.change({"transformer_link": LINK})
    s = train.client.get("/api/v1/draft/summary").json()
    assert s["later"] == ("Some checks run when you press Start: whether a run started elsewhere is still going, and "
                          "the linked model's download.")


def test_the_summary_cache_reads_again_when_a_file_changes(tmp_path):
    memo = trainroutes.DiskMemo()
    f = tmp_path / "f.bin"
    f.write_bytes(b"1")
    calls = []

    def compute():
        calls.append(1)
        return [len(calls)]

    assert memo("x", "k", [f], compute) == [1] and memo("x", "k", [f], compute) == [1]
    f.write_bytes(b"22")
    assert memo("x", "k", [f], compute) == [2] and memo("x", "other", [f], compute) == [3]
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    assert memo("x", "k", [f], compute) == [4]


def test_the_summary_never_picks_up_a_job(train, monkeypatch):
    monkeypatch.setattr(webui, "reattach_job", lambda: (_ for _ in ()).throw(AssertionError("reattached")))
    assert train.client.get("/api/v1/draft/summary").status_code == 200


# ---------------------------------------------------------------- the summary's cache and counts [F1, F2]


def bump(path: Path, text: str):
    """Write text and move the change time on a second (a write within the clock's step keeps the old time)."""
    path.write_text(text, encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def test_the_summary_sees_a_picture_added_in_a_subfolder(machine):
    """[F1] The dataset reads are keyed by every file's size and change time: a picture added in a subfolder (the
    dataset folder's own entry unchanged) gives new counts and a new epochs note."""
    st = machine
    memo = trainroutes.DiskMemo()
    sub = st["data"] / "10_sub"
    sub.mkdir()
    cfg = cfg_of(st)
    first = webui.train_summary(cfg, 1, memo)
    before = (st["data"].stat().st_mtime_ns, st["data"].stat().st_size)
    (sub / "b.png").write_bytes(b"x")
    assert (st["data"].stat().st_mtime_ns, st["data"].stat().st_size) == before
    second = webui.train_summary(cfg, 1, memo)
    assert second["notes"]["steps"] != first["notes"]["steps"]
    assert second == webui.train_summary(cfg, 1, None)


def test_the_summary_sees_a_caption_edited_in_place(machine):
    """[F1] A caption edited in place to the same size: the start warnings are read again (the trigger word is now in
    it twice)."""
    st = machine
    memo = trainroutes.DiskMemo()
    cap = st["data"] / "a.txt"
    cap.write_text("a cat", encoding="utf-8")
    cfg = cfg_of(st, trigger_word="zxq")
    doubled = "1 of 1 captions already hold the trigger word"
    first = webui.train_summary(cfg, 1, memo)
    assert not any(doubled in i["message"] for i in first["issues"])
    bump(cap, "zxq c")
    second = webui.train_summary(cfg, 1, memo)
    assert any(doubled in i["message"] for i in second["issues"]), second["issues"]


def test_the_merge_checks_are_keyed_by_the_whole_config(machine):
    """[F1] The Merge LoRAs answer is kept per config YAML: a setting it reads that no hand-picked list named
    (transformer_link) gives another key."""
    st = machine
    keys = []

    def memo(name, key, paths, compute):
        if name == "merge":
            keys.append(key)
        return compute()

    webui.train_summary(cfg_of(st, model_source="files"), 1, memo)
    webui.train_summary(cfg_of(st, model_source="files", transformer_link=LINK), 1, memo)
    assert len(keys) == 2 and keys[0] != keys[1]


def edit_dataset(st) -> Path:
    """The dataset with a control folder of its own name (not the default) holding two control pictures."""
    ctl = st["data"] / "ctl"
    ctl.mkdir()
    for n in ("a.png", "c.png"):
        (ctl / n).write_bytes(b"x")
    return ctl


def test_the_summary_counts_as_the_classic_page_with_a_control_folder(machine):
    """[F2] An edit dataset with a non-default control folder inside it: the control pictures are not training
    pictures; the summary's counts (the epochs note, the datasets read) equal the classic Train page's
    (dataset_counts with picker.control_dirs())."""
    st = machine
    edit_dataset(st)
    p = str(st["data"])
    cfg = cfg_of(st, dataset_dir="", datasets=[{"path": p, "control_dir": "ctl"}])
    classic = webui.dataset_counts([p], {p: "ctl"})
    assert classic[p][0] == 1
    s = webui.train_summary(cfg, 1, trainroutes.DiskMemo())
    entries = [(classic[p][0], 1, 0)]
    want = webui.steps_readout(cfg.steps, cfg.batch_size, cfg.gradient_accumulation, 1, entries,
                               crops=(cfg.crop_augment or "none") != "none")
    assert s["notes"]["steps"] == want
    assert webui.datasets_summary([p], {p: "ctl"})["images"] == 1
    seen = {}

    def memo(name, key, paths, compute):
        seen[name] = compute()
        return seen[name]

    webui.train_summary(cfg, 1, memo)
    assert seen["datasets"]["images"] == 1 and seen["datasets"]["counts"] == {p: 1}  # (not the 2 control pictures)
    assert seen["counts"] == classic


def test_the_summary_reads_again_when_the_control_folder_changes(machine):
    """[F1] A picture added in the control folder, then the control folder setting changed: each gives the answer a
    fresh read gives."""
    st = machine
    ctl = edit_dataset(st)
    p = str(st["data"])
    memo = trainroutes.DiskMemo()
    cfg = cfg_of(st, dataset_dir="", datasets=[{"path": p, "control_dir": "ctl"}])
    first = webui.train_summary(cfg, 1, memo)
    (ctl / "d.png").write_bytes(b"x")
    assert webui.train_summary(cfg, 1, memo) == webui.train_summary(cfg, 1, None)
    other = st["data"] / "ctl2"
    other.mkdir()
    (other / "a.png").write_bytes(b"x")
    moved = cfg_of(st, dataset_dir="", datasets=[{"path": p, "control_dir": "ctl2"}])
    second = webui.train_summary(moved, 1, memo)
    assert second == webui.train_summary(moved, 1, None) and second["notes"]["steps"] != first["notes"]["steps"]


# ---------------------------------------------------------------- what breaks, as an answer [F4]


def test_a_start_that_raises_is_refused_with_its_text(train, machine, monkeypatch):
    """[F4] Popen (or the folder, the save) raising OSError: 409 refused "Not started: <the text>"; a ValueError
    from the start itself is not "A setting is invalid"."""
    def no_popen(*a, **k):
        raise OSError("[WinError 2] The system cannot find the file specified")

    monkeypatch.setattr(webui.subprocess, "Popen", no_popen)
    r = train.post("/draft/start")
    assert r.status_code == 409 and r.json()["error"] == "refused", r.text
    assert r.json()["message"] == "Not started: [WinError 2] The system cannot find the file specified"
    assert webui.JOB.proc is None

    def bad(cfg, recovery_note=None):
        raise ValueError("job folder taken")

    monkeypatch.setattr(webui, "_start_run", bad)
    r = train.post("/draft/start")
    assert r.status_code == 409 and r.json()["message"] == "Not started: job folder taken"


def test_a_queue_add_that_raises_is_refused_with_its_text(train, machine, monkeypatch):
    def no_write(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(webui.QUEUE, "add", no_write)
    r = train.post("/draft/queue")
    assert r.status_code == 409 and r.json()["error"] == "refused", r.text
    assert r.json()["message"] == "Not queued: disk full" and webui.QUEUE.snapshot()["waiting"] == []

    def bad(cfg):
        raise ValueError("queue entry unreadable")

    monkeypatch.setattr(webui, "queue_add_result", bad)
    r = train.post("/draft/queue")
    assert r.status_code == 409 and r.json()["message"] == "Not queued: queue entry unreadable"


def test_a_failure_after_the_process_started_still_says_started(train, machine, monkeypatch):
    """[F4] Recording the job fails after Popen: the run is going, so the answer is "started" with a notice; a run id
    that cannot be worked out is null with a notice."""
    def no_record(pid, job_dir):
        raise OSError("job.json locked")

    monkeypatch.setattr(webui, "_record_job", no_record)
    r = train.post("/draft/start")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["started"] is True and out["message"] == "Started job 'run' (pid 999999)."
    assert out["notices"] == [{"level": "warning",
                               "message": "The run started, but recording it failed: OSError: job.json locked"}]
    assert out["run"] == train.ui.resolver.local_id(machine["tmp"] / "output" / "run")
    webui.JOB.proc = None

    monkeypatch.setattr(webui, "_record_job", lambda pid, job_dir: None)
    monkeypatch.setattr(train.ui.resolver, "local_id", lambda path: (_ for _ in ()).throw(KeyError("no root")))
    train.change({"job_name": "run2"})
    r = train.post("/draft/start")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["started"] is True and out["run"] is None
    assert out["notices"] == [{"level": "warning",
                               "message": "The run started, but its id could not be worked out: KeyError: 'no root'"}]


def test_the_summary_never_answers_500(train, machine, monkeypatch):
    """[F4] A check that raises is an issue in the answer (blocking where it would have blocked), never a 500; a
    summary that cannot be worked out at all blocks with what went wrong."""
    def broken(*a, **k):
        raise RuntimeError("zip list unreadable")

    monkeypatch.setattr(webui, "hf_run_block", broken)
    monkeypatch.setattr(webui, "start_warnings", broken)
    r = train.client.get("/api/v1/draft/summary")
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["start"] == {"can": False, "why": "RuntimeError: zip list unreadable"} and s["queue"]["can"] is False
    assert {"level": "error", "message": "The start warnings could not be worked out: RuntimeError: zip list "
                                         "unreadable", "blocks": []} in s["issues"]
    train.ui.hooks.train_summary = lambda cfg, n, memo=None: broken()
    r = train.client.get("/api/v1/draft/summary")
    assert r.status_code == 200, r.text
    text = "The summary could not be worked out: RuntimeError: zip list unreadable"
    assert r.json()["start"] == {"can": False, "why": text} and r.json()["issues"][0]["message"] == text


def test_a_merge_check_that_raises_blocks_both_in_the_summary(machine, monkeypatch):
    """[G1] Merge LoRAs' check raising: the summary does not read it as passed; Start and Add to queue are blocked
    with its text."""
    st = machine

    def broken(*a, **k):
        raise RuntimeError("merge file unreadable")

    monkeypatch.setattr(webui, "merge_loras_issues", broken)
    s = webui.train_summary(cfg_of(st), 1, trainroutes.DiskMemo())
    assert s["start"] == {"can": False, "why": "Not started: RuntimeError: merge file unreadable"}
    assert s["queue"] == {"can": False, "why": "Not queued: RuntimeError: merge file unreadable"}


def test_the_summary_route_answers_when_the_draft_state_breaks(train, monkeypatch):
    """[G2] Reading the draft's state raising (the form, what is shown): a blocking issue, never a 500."""
    d = train.ui.draft()

    def broken():
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(d, "summary_state", broken)
    r = train.client.get("/api/v1/draft/summary")
    assert r.status_code == 200, r.text
    s = r.json()
    text = "The summary could not be worked out: RuntimeError: snapshot failed"
    assert (s["id"], s["rev"]) == (d.id, d.rev) and s["changes"] == []
    assert s["start"] == {"can": False, "why": text} and s["queue"] == {"can": False, "why": text}


class _ClosingFails:
    """A file whose close raises (after closing): the console.log boundary of _start_run."""

    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self.f.__enter__()

    def __exit__(self, *exc):
        self.f.__exit__(*exc)
        raise OSError("console.log close failed")


def test_a_start_whose_console_close_raises_says_started(train, machine, monkeypatch):
    """[G3] Popen returned, then closing console.log raises: the process is known at once, so the answer is started
    with a notice (not "Not started" with the child running unrecorded)."""
    import builtins

    def opener(file, *a, **k):
        f = builtins.open(file, *a, **k)
        return _ClosingFails(f) if Path(str(file)).name == "console.log" else f

    monkeypatch.setattr(webui, "open", opener, raising=False)
    r = train.post("/draft/start")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["started"] is True and len(machine["started"]) == 1
    assert out["notices"] == [{"level": "warning",
                               "message": "The run started, but recording it failed: OSError: console.log close "
                                          "failed"}]
    assert webui.JOB.proc is not None and webui.JOB.job_dir == machine["tmp"] / "output" / "run"


def test_a_queue_add_that_wrote_then_broke_says_queued(train, machine, monkeypatch):
    """[G4] The entry is written, then reading the queue back raises: answer queued with the entry's id and a
    notice, not "Not queued"."""
    def broken():
        raise OSError("queue.json locked")

    real_add = webui.QUEUE.add

    def add_then_break(*a, **k):
        entry = real_add(*a, **k)
        monkeypatch.setattr(webui.QUEUE, "snapshot", broken)
        return entry

    monkeypatch.setattr(webui.QUEUE, "add", add_then_break)
    r = train.post("/draft/queue")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["queued"] is True and out["message"] == "Queued 'run'."
    assert out["notices"] == [{"level": "warning", "message": "The run was queued, but reading the queue afterwards "
                                                              "failed: OSError: queue.json locked"}]
    entry = TrainQueue(machine["tmp"] / "queue.json").snapshot()["waiting"][0]
    assert out["entry"] == f"queue:{entry['id']}"


# ---------------------------------------------------------------- two clicks at once [A3]


def two_starts(train, machine):
    machine["gate"] = meet(2)
    return at_once(lambda: train.post("/draft/start"), lambda: train.post("/draft/start"))


def two_queues(train, machine):
    machine["gate"] = meet(2)
    return at_once(lambda: train.post("/draft/queue"), lambda: train.post("/draft/queue"))


def start_then_queue(train, machine):
    """A Start and an Add to queue of one job name at once: the Start first into the locks (the queue waits for
    it)."""
    machine["gate"] = meet(2)
    out = [None, None]

    def start():
        out[0] = train.post("/draft/start")

    t = threading.Thread(target=start)
    t.start()
    time.sleep(0.3)  # (the Start is inside the start lock, waiting at the gate)
    out[1] = train.post("/draft/queue")
    t.join(30)
    return out


def test_two_starts_at_once_one_starts(train, machine):
    a, b = two_starts(train, machine)
    assert sorted([a.status_code, b.status_code]) == [200, 409]
    refused = a if a.status_code == 409 else b
    assert refused.json() == {"error": "refused", "message": "A training job is already running."} or (
        refused.json()["error"] == "refused" and refused.json()["message"] == "A training job is already running.")
    assert len(machine["started"]) == 1


def test_two_queues_at_once_never_share_a_name(train, machine):
    """Both are queued since 4.140.0 (the later one was refused until then): the later one under the next free
    name, which the add works out under the locks."""
    a, b = two_queues(train, machine)
    assert (a.status_code, b.status_code) == (200, 200), (a.text, b.text)
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run", "run_001"]
    assert sum("It is named 'run_001' because 'run' is already running or queued." in r.json()["message"]
               for r in (a, b)) == 1


def test_a_start_and_a_queue_at_once_start_first(train, machine):
    a, b = start_then_queue(train, machine)
    # (the queued one was refused until 4.140.0; it waits under the next free name now, never in the started folder)
    assert (a.status_code, b.status_code) == (200, 200), (a.text, b.text)
    assert b.json()["message"].endswith("It is named 'run_001' because 'run' is already running or queued.")
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run_001"] and len(machine["started"]) == 1


def test_a_queue_then_a_start_both_go(train, machine):
    """The other order, as the classic page has it (test_start_queue_checks: a name waiting in the queue does not stop
    a Start): the run is queued, then started. Since 4.140.0 the started one takes the next free name (it started
    into the waiting run's folder until then, and that run was refused at its turn)."""
    assert train.post("/draft/queue").status_code == 200
    r = train.post("/draft/start")
    assert r.status_code == 200, r.text
    assert r.json()["message"].endswith("It is named 'run_001' because 'run' is already running or queued.")
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run"] and len(machine["started"]) == 1


# ---------------------------------------------------------------- a draft holding rows the run start refuses


def test_a_draft_race_row_that_changes_a_shared_setting_is_refused_at_both(train, machine):
    train.change({"probe_every": 50, "face_refs": str(machine["data"] / "a.png"), "race": True,
                  "race_configs": [{"name": "a"}, {"name": "b", "batch_size": 2}]})
    for route in ("/draft/start", "/draft/queue"):
        r = train.post(route)
        assert r.status_code == 409 and r.json()["error"] == "refused", r.text
        assert r.json()["message"].startswith("A setting is invalid: race configuration 'b' changes settings a race "
                                              "shares: batch_size (a configuration may change: ")
    assert machine["started"] == [] and webui.QUEUE.snapshot()["waiting"] == []


def test_a_draft_merge_row_is_refused_at_both_with_the_classic_text(train, machine):
    lora = machine["tmp"] / "loras" / "gone.safetensors"
    train.change({"merge_loras": [{"path": str(lora), "strength": 0.8, "expert": "both"}]})
    r = train.post("/draft/start")
    assert r.status_code == 409 and r.json()["message"] == f"Not started: Merge LoRA 1 (gone.safetensors): file not " \
                                                           f"found: {lora}"
    r = train.post("/draft/queue")
    assert r.status_code == 409 and r.json()["message"] == f"Not queued: Merge LoRA 1 (gone.safetensors): file not " \
                                                           f"found: {lora}"


def test_q1_at_the_routes(train, machine):
    """[A1] through the routes. The type named (wan22_5b) with 17 frames from an own-named single file: both go. On
    auto the draft never holds that state: its form, as the classic page's, reads MOSS-Image from the names and takes
    the frames back to 1 when the config is put in (so the run goes as a still run; webui.blocking's own test pins the
    refusal for a config that reaches it with the frames)."""
    model = machine["tmp"] / "my_model.safetensors"
    model.write_bytes(b"x")
    d = train.ui.draft()

    def load(**kw):  # (a config put into the draft, as draft/load puts it there)
        cfg = TrainConfig(**{**d.config().to_dict(), "model_source": "files", "transformer_file": str(model),
                             "train_frames": 17, **kw})
        status, _ = d.replace_checked(d.id, d.rev, config=cfg, source="file", name="q1.yaml", what="Loaded q1.yaml")
        assert status == 200

    load()
    assert (d.config().model_arch, d.config().train_frames) == ("auto", 1)
    load(model_arch="wan22_5b")
    assert (d.config().model_arch, d.config().train_frames) == ("wan22_5b", 17)
    assert train.post("/draft/queue").status_code == 200 and train.post("/draft/start").status_code == 200


# the three two-at-once tests without the locks: they would fail (both clicks pass)
def test_without_the_lock_two_starts_both_start(train, machine, monkeypatch):
    unlocked(monkeypatch)
    a, b = two_starts(train, machine)
    assert (a.status_code, b.status_code) == (200, 200) and len(machine["started"]) == 2


def test_without_the_lock_two_queues_both_add(train, machine, monkeypatch):
    unlocked(monkeypatch)
    a, b = two_queues(train, machine)
    assert (a.status_code, b.status_code) == (200, 200)
    assert [e["job"] for e in webui.QUEUE.snapshot()["waiting"]] == ["run", "run"]  # (one name twice: what the lock is for)


def test_without_the_lock_a_start_and_a_queue_both_go(train, machine, monkeypatch):
    unlocked(monkeypatch)
    a, b = start_then_queue(train, machine)
    assert (a.status_code, b.status_code) == (200, 200) and len(webui.QUEUE.snapshot()["waiting"]) == 1
