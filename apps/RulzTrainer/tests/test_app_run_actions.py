"""The new UI's actions on an old run (docs/new-ui-contract.md, "From an old run"; phase 3 release 2, stage 3c): the
`actions` of the run rows and of GET /runs/{id}, POST /runs/{id}/to-draft (Run again, Continue) and POST
/runs/queue-again, over the classic logic (webui.run_again_config, continue_here_config, queue_again_here, which the
classic buttons call too: their texts are pinned in test_run_actions.py). The draft's Undo after Run again and
Continue gives what the classic Undo (Form.load_with_undo's roll-back) gives. tmp_path only, CPU only: Popen is faked,
no run starts."""
import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer.app import security  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_app_train_routes import BASE, HERE, Train  # noqa: E402
from test_app_train_start import at_once, machine, meet, unlocked  # noqa: E402,F401

NO_FAMILY = "me/my-finetune"  # a Custom path whose name tells no family (the loaded model type stays in force)


class Fleet:
    """rulz_fleet.Fleet's calls the list and the routes make: run_path and load_run, over a folder of records."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def run_path(self, key):
        return self.folder / f"{key}.json"

    def load_run(self, key):
        p = self.run_path(key)
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def save(self, rec):
        self.run_path(rec["key"]).write_text(json.dumps(rec), encoding="utf-8")


@pytest.fixture
def world(tmp_path, monkeypatch, machine):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(webui, "VAST_INSTANCE", None)
    t = Train(tmp_path / "srv")
    h = t.ui.hooks
    h.run_again = lambda rec, runs: webui.run_again_config(rec, runs)
    h.continue_config = lambda rec: webui.continue_here_config(rec)
    h.queue_again = lambda *a, **k: webui.queue_again_here(*a, **k)
    h.pulled_state_complete = lambda rec: webui._pulled_state_complete(rec)
    h.history_label = webui.history_label
    h.queue = lambda: webui.QUEUE  # (machine's queue in tmp_path)
    fleet = Fleet(tmp_path / "fleet")
    h.fleet = lambda: fleet
    t.ui.resolver.fleet = lambda: fleet
    t.ui.resolver.history_job_dir = webui.history_job_dir
    t.fleet, t.out, t.hist = fleet, tmp_path / "output", tmp_path / "srv" / "history"
    t.hist.mkdir(parents=True, exist_ok=True)
    return t


def full(t, job="alice", **kw) -> dict:
    return TrainConfig(**{"job_name": job, "output_dir": str(t.out), "seed": 42, **kw}).to_dict()


def save_record(t, rid="alice-1", job="alice", label="Alice", config_all=None, config=None, **kw) -> dict:
    rec = {"id": rid, "job": job, "label": label, "job_dir": str(t.tmp / "gone" / rid), "started": 1000.0,
           "updated": 1000.0, "state": "finished", "identity": {}, "probes": {},
           "config": config if config is not None else {"job_name": job}}
    if config_all is not False:
        rec["config_all"] = config_all if config_all is not None else full(t, job)
    rec.update(kw)
    (t.hist / f"{rid}.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def vast_run(t, rid="vast-7-alice-1", key="7-alice-1", complete=True, **cfg) -> tuple[dict, dict]:
    state = t.tmp / "pulls" / key / "state_000020"
    state.mkdir(parents=True, exist_ok=True)
    (state / "train_state.pt").write_bytes(b"s")
    if complete:
        (state / "lora.safetensors").write_bytes(b"l")
    fleet_rec = {"key": key, "job": "alice", "instance": 7, "state": "done", "config": full(t, **cfg),
                 "states_pulled": [{"path": str(state), "step": 20}]}
    t.fleet.save(fleet_rec)
    rec = save_record(t, rid, config_all=full(t, **cfg), source={"kind": "vast", "key": key, "instance": 7})
    return rec, fleet_rec


def earlier_output(t, job="alice"):
    d = t.out / job
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job}.safetensors").write_bytes(b"x")


def to_draft(t, run_id, mode, **kw):
    return t.post(f"/runs/{run_id}/to-draft", mode=mode, **kw)


def queue_again(t, ids, seeds="", experiment="", token=True):
    headers = {security.TOKEN_HEADER: t.token} if token else {}
    return t.client.post("/api/v1/runs/queue-again", json={"ids": ids, "seeds": seeds, "experiment": experiment},
                         headers=headers)


def rows(t) -> dict:
    return {r["id"]: r for r in t.client.get("/api/v1/runs").json()["runs"]}


def waiting():
    return [(e["job"], e["config"].get("seed"), e["config"].get("experiment"), e["config"].get("experiment_arm"))
            for e in webui.QUEUE.snapshot()["waiting"]]


NONE = {"again": False, "continue": False, "queue_again": False}


def later(path: Path, seconds: int = 10):
    """Move a file's or folder's change time on explicitly, so a stamp check never depends on the clock's resolution."""
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 10**9))


def hold_over(world):
    """The list's HOLD_SECONDS over for every kept Continue answer (the stamps are looked at again)."""
    world.ui.lister._pulled = {k: (0.0, *v[1:]) for k, v in world.ui.lister._pulled.items()}


# ---------------------------------------------------------------- actions


def test_actions_per_run_kind(world):
    save_record(world)
    save_record(world, "part-1", "part", "Part", config_all=False, config={"job_name": "part", "seed": 1})
    save_record(world, "bare-1", "bare", "Bare", config_all=False, config={})
    vast_run(world)
    vast_run(world, "vast-8-bob-1", "8-bob-1", complete=False)
    got = {k: r["actions"] for k, r in rows(world).items()}
    assert got == {"history:alice-1": {"again": True, "continue": False, "queue_again": True},
                   "history:part-1": {"again": True, "continue": False, "queue_again": False},
                   "history:bare-1": NONE,
                   "history:vast-7-alice-1": {"again": True, "continue": True, "queue_again": True},
                   "history:vast-8-bob-1": {"again": True, "continue": False, "queue_again": True}}
    for rid, want in got.items():
        assert world.client.get(f"/api/v1/runs/{rid}").json()["actions"] == want
    assert world.client.get("/api/v1/runs/fleet:7-alice-1").json()["actions"] == {**NONE, "continue": True}
    assert world.client.get("/api/v1/runs/fleet:8-bob-1").json()["actions"] == NONE
    entry = webui.QUEUE.add(full(world, "waiting"), label="x")
    assert world.client.get(f"/api/v1/runs/queue:{entry['id']}").json()["actions"] == NONE


def test_a_partial_record_whose_job_folder_holds_its_config_can_be_queued_again(world):
    job = world.tmp / "jobs" / "part"
    job.mkdir(parents=True)
    (job / "status.json").write_text(json.dumps({"run_id": "part-1"}), encoding="utf-8")
    (job / "config.yaml").write_text("job_name: part\nseed: 4\n", encoding="utf-8")
    save_record(world, "part-1", "part", "Part", config_all=False, config={"job_name": "part"}, job_dir=str(job))
    assert rows(world)["history:part-1"]["actions"] == {"again": True, "continue": False, "queue_again": True}


def test_a_local_job_folder_without_a_record_offers_nothing(world):
    job = world.out / "loose"
    job.mkdir(parents=True)
    (job / "status.json").write_text(json.dumps({"step": 3, "total": 10, "done": True}), encoding="utf-8")
    (job / "config.yaml").write_text("job_name: loose\n", encoding="utf-8")
    world.ui.resolver.runs_folders = lambda: [world.out]
    [row] = [r for r in rows(world).values() if r["kind"] == "local"]
    assert row["actions"] == NONE
    assert world.client.get(f"/api/v1/runs/{row['id']}").json()["actions"] == NONE
    r = to_draft(world, row["id"], "again")
    assert r.status_code == 409 and r.json() == {"error": "state", "message": "This run has no settings on record."}


def test_no_continue_on_an_instance(world):
    vast_run(world)
    world.ui.hooks.instance = lambda: {"id": 7}
    world.ui.lister._pulled = {}
    assert rows(world)["history:vast-7-alice-1"]["actions"]["continue"] is False
    r = to_draft(world, "history:vast-7-alice-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "state"


def test_the_list_sees_a_state_downloaded_later(world):
    rec, fleet_rec = vast_run(world, complete=False)
    assert rows(world)["history:vast-7-alice-1"]["actions"]["continue"] is False
    Path(fleet_rec["states_pulled"][0]["path"], "lora.safetensors").write_bytes(b"l")
    fleet_rec["states_pulled"][0]["step"] = 21  # (a download writes the record again)
    world.fleet.save(fleet_rec)
    later(world.fleet.run_path(fleet_rec["key"]))  # (the record file's stamp changes, whatever the clock's resolution)
    hold_over(world)
    assert rows(world)["history:vast-7-alice-1"]["actions"]["continue"] is True


def test_the_list_sees_a_state_file_deleted_later(world):
    rec, fleet_rec = vast_run(world)
    assert rows(world)["history:vast-7-alice-1"]["actions"]["continue"] is True
    folder = Path(fleet_rec["states_pulled"][0]["path"])
    (folder / "lora.safetensors").unlink()  # (by hand: the fleet record file is not written again)
    later(folder)
    hold_over(world)
    assert rows(world)["history:vast-7-alice-1"]["actions"]["continue"] is False
    assert world.client.get("/api/v1/runs/history:vast-7-alice-1").json()["actions"]["continue"] is False


# ---------------------------------------------------------------- to-draft: Run again


def test_run_again_puts_the_settings_in_under_a_free_name(world):
    earlier_output(world)
    save_record(world, config_all={**full(world), "gone_option": 1})
    d = world.ui.draft()
    before = d.config().to_dict()
    r = to_draft(world, "history:alice-1", "again")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["message"] == "Opened Alice in the Train tab as 'alice_001'."
    assert out["warnings"] == [{"level": "warning",
                                "message": "Ignored settings this version no longer has: gone_option."}]
    assert out["draft"]["base"] == {"source": "run", "name": "Alice"}
    assert out["draft"]["undo"]["what"] == "Run again: Alice"
    cfg = d.config()
    assert (cfg.job_name, cfg.seed, cfg.output_dir) == ("alice_001", 42, str(world.out))
    u = world.post("/draft/undo")
    assert u.status_code == 200 and d.config().to_dict() == before


def test_run_again_of_a_partial_record_says_what_was_not_recorded(world):
    save_record(world, "part-1", "part", "Part", config_all=False, config={"job_name": "part", "seed": 3})
    r = to_draft(world, "history:part-1", "again")
    assert r.status_code == 200, r.text
    [w] = r.json()["warnings"]
    n = len(webui.train_config_keys()) - 2
    assert w["message"] == (f"This run did not record {n} settings (the model and dataset paths among them); they "
                            "were left at their defaults, so check them before you start.")


def test_run_again_refusals(world):
    save_record(world, "bare-1", "bare", "Bare", config_all=False, config={})
    save_record(world, "v-1", "a/b", "Vast", config_all=full(world, "a/b"), source={"kind": "vast", "key": "k"})
    save_record(world)
    rev = world.ui.draft().rev
    r = to_draft(world, "history:bare-1", "again")
    assert r.status_code == 409 and r.json() == {"error": "state", "message": "This run has no settings on record."}
    r = to_draft(world, "history:v-1", "again")
    assert r.status_code == 409 and r.json() == {
        "error": "refused", "message": "Could not open the settings: 'a/b' is not a job name a run can use (no "
                                       "folders, drives or network paths): rename it on the Train tab"}
    assert to_draft(world, "history:nope", "again").status_code == 404
    assert to_draft(world, "nonsense", "again").status_code == 404
    r = to_draft(world, "history:alice-1", "both")
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    assert to_draft(world, "history:alice-1", "again", stale=True).json()["error"] == "rev"
    assert to_draft(world, "history:alice-1", "again", token=False).status_code in (401, 403)
    entry = webui.QUEUE.add(full(world, "waiting"), label="x")
    r = to_draft(world, f"queue:{entry['id']}", "again")
    assert r.status_code == 409 and r.json()["error"] == "state"
    assert world.ui.draft().rev == rev


def test_settings_the_draft_cannot_take_leave_it_as_it_was(world):
    save_record(world, config_all=full(world, lora_rank="abc"))
    d = world.ui.draft()
    before, rev = d.config().to_dict(), d.rev
    r = to_draft(world, "history:alice-1", "again")
    assert r.status_code == 400 and r.json()["error"] == "config", r.text
    assert r.json()["message"].startswith("Could not open the settings: ")
    assert d.rev == rev and d.config().to_dict() == before


# ---------------------------------------------------------------- to-draft: Continue


@pytest.mark.parametrize("run_id", ["history:vast-7-alice-1", "fleet:7-alice-1"])
def test_continue_takes_the_downloaded_state_and_keeps_the_name(world, run_id):
    earlier_output(world)
    _, fleet_rec = vast_run(world)
    r = to_draft(world, run_id, "continue")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["message"] == ("Filled the Train tab with alice from the downloaded training state. Model and dataset "
                              "paths are this PC's; check them. Training has not started.")
    assert out["warnings"] == [] and out["draft"]["base"] == {"source": "run", "name": "alice"}
    assert out["draft"]["undo"]["what"] == "Continue: alice"
    cfg = world.ui.draft().config()
    assert cfg.job_name == "alice" and cfg.resume_state == fleet_rec["states_pulled"][-1]["path"]


def test_continue_refusals(world):
    save_record(world)
    vast_run(world, "vast-8-bob-1", "8-bob-1", complete=False)
    vast_run(world, "vast-9-far-1", "9-far-1", sample_lora="//host/s/x.safetensors")
    r = to_draft(world, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json() == {"error": "state",
                                                 "message": "This run has no training state downloaded here."}
    r = to_draft(world, "history:vast-8-bob-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "state"
    assert r.json()["message"] == ("The downloaded training state is gone or incomplete: "
                                   f"{world.tmp / 'pulls' / '8-bob-1' / 'state_000020'}")
    r = to_draft(world, "history:vast-9-far-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert r.json()["message"].startswith("Could not open the settings: they name a network path (sample_lora "
                                          "(//host/s/x.safetensors))")
    world.fleet.run_path("7-gone").write_text(json.dumps({"key": "7-gone", "job": "g"}), encoding="utf-8")
    r = to_draft(world, "fleet:7-gone", "continue")
    assert r.status_code == 409 and r.json()["message"] == "The downloaded training state is gone or incomplete: "


# ---------------------------------------------------------------- the draft's Undo is the classic Undo


def loaded_form(**fields):
    f = webui.headless_form()
    f.from_config(TrainConfig(**fields))
    f.rules.settle()
    return f


BEFORE = {"model_path": NO_FAMILY, "model_arch": "ltx25", "hull_clip": 3.0, "job_name": "before"}
DEVICE_KEYS = ("device", "devices", "text_encoder_device")


def plain(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in DEVICE_KEYS}


@pytest.mark.parametrize("mode", ["again", "continue"])
def test_the_drafts_undo_gives_what_the_classic_undo_gives(world, mode):
    """The same run opened on the classic form (Form.load_with_undo, then its roll-back) and into the draft
    (Draft.replace, then POST /draft/undo), each over the same loaded config with its own model type: both come back
    to the values, the model type and the loaded settings from before."""
    other = {"model_path": NO_FAMILY, "model_arch": "krea2", "hull_clip": 9.0}
    if mode == "again":
        save_record(world, config_all=full(world, **other))
        plan = webui.run_again_config(webui.history.list_runs(world.hist)[0], [])
        run_id = "history:alice-1"
    else:
        rec, fleet_rec = vast_run(world, **other)
        plan = webui.continue_here_config(fleet_rec)
        run_id = "fleet:7-alice-1"
    # the classic form
    f = loaded_form(**BEFORE)
    was, base = f.to_config().to_dict(), f.__dict__.get("_base")
    put_back = f.load_with_undo(plan["config"])
    f.rules.settle()
    assert (f.to_config().model_arch, f.to_config().hull_clip) == ("krea2", 9.0)
    put_back()
    f.rules.settle()
    classic = f.to_config().to_dict()
    assert classic == was and f.effective_family() == "ltx25"
    assert f.__dict__.get("_base").to_dict() == base.to_dict()
    # the draft
    d = world.ui.draft()
    status, _ = d.replace_checked(d.id, d.rev, config=TrainConfig(**BEFORE), source="file", name="before.yaml",
                                  what="Loaded before.yaml")
    assert status == 200
    draft_was = d.config().to_dict()
    r = to_draft(world, run_id, mode)
    assert r.status_code == 200, r.text
    assert (d.config().model_arch, d.config().hull_clip) == ("krea2", 9.0)
    u = world.post("/draft/undo")
    assert u.status_code == 200, u.text
    assert d.config().to_dict() == draft_was
    assert u.json()["draft"]["base"] == {"source": "file", "name": "before.yaml"}
    assert plain(d.config().to_dict()) == plain(classic)


# ---------------------------------------------------------------- queue-again


def test_queue_again_with_seeds_and_an_experiment(world):
    save_record(world)
    save_record(world, "bob-1", "bob", "Bob", config_all=full(world, "bob", learning_rate=2e-4))
    r = queue_again(world, ["history:alice-1", "history:bob-1"], "1-2", " exp ")
    assert r.status_code == 200, r.text
    assert r.json() == {"queued": 4, "refused": [], "message": "Queued 4 runs in the queue."}
    assert waiting() == [("alice_s1", 1, "exp", "Alice"), ("alice_s2", 2, "exp", "Alice"),
                         ("bob_s1", 1, "exp", "Bob"), ("bob_s2", 2, "exp", "Bob")]


def test_queue_again_refusals_by_id(world):
    save_record(world)
    save_record(world, "part-1", "part", "Part", config_all=False, config={"job_name": "part"})
    r = queue_again(world, ["history:nope", "history:part-1", "history:alice-1", "history:alice-1"])
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["queued"] == 1 and waiting() == [("alice", 42, "", "")]
    assert out["refused"] == [
        {"id": "history:nope", "message": "history:nope: No such run."},
        {"id": "history:part-1", "message": "Part: only some of its settings were recorded, so it cannot be run "
                                            "again as it was."}]
    assert out["message"] == ("Queued 1 run in the queue. 2 not queued: history:nope: No such run. Part: only some "
                              "of its settings were recorded, so it cannot be run again as it was.")


def test_queue_again_bad_bodies(world):
    save_record(world)
    r = queue_again(world, ["history:alice-1"], "abc")
    assert r.status_code == 400 and r.json() == {
        "error": "bad_request", "message": "'abc' is not a seed list: use 1-4, 1, 3, 7 or +1, or leave it empty."}
    r = queue_again(world, ["history:alice-1"], "4-1")
    assert r.status_code == 400 and r.json() == {
        "error": "bad_request", "message": "'4-1' is not a seed range (low-high, at most 64 seeds)"}
    assert queue_again(world, []).json() == {"error": "bad_request", "message": "Tick the runs to queue again."}
    assert queue_again(world, "history:alice-1").status_code == 400
    assert queue_again(world, ["history:alice-1"], token=False).status_code in (401, 403)
    assert waiting() == []


def test_an_error_after_a_run_was_queued_is_not_a_bad_request(world, monkeypatch):
    save_record(world)
    save_record(world, "bob-1", "bob", "Bob", config_all=full(world, "bob"))
    own = webui.record_config

    def record_config(rec, runs):
        if rec.get("id") == "bob-1":
            raise ValueError("unreadable record")
        return own(rec, runs)

    monkeypatch.setattr(webui, "record_config", record_config)
    client = TestClient(world.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    r = client.post("/api/v1/runs/queue-again", json={"ids": ["history:alice-1", "history:bob-1"]},
                    headers={security.TOKEN_HEADER: world.token})
    assert r.status_code == 500 and "bad_request" not in r.text
    assert waiting() == [("alice", 42, "", "")]
    with pytest.raises(ValueError, match="unreadable record"):  # (the hook's own error, as raised)
        queue_again(world, ["history:bob-1"])


def two_queue_agains(world, machine):  # noqa: F811
    save_record(world)
    machine["gate"] = meet(2)
    return at_once(lambda: queue_again(world, ["history:alice-1"]), lambda: queue_again(world, ["history:alice-1"]))


def test_two_queue_agains_at_once_never_share_a_name(world, machine):  # noqa: F811
    """Both are queued since 4.140.0 (the later one was refused until then), the later one under the next free name:
    the add's own look at the names, under the locks, is what keeps two runs out of one folder."""
    a, b = two_queue_agains(world, machine)
    assert (a.status_code, b.status_code) == (200, 200)
    assert [a.json()["queued"], b.json()["queued"]] == [1, 1] and a.json()["refused"] == b.json()["refused"] == []
    assert waiting() == [("alice", 42, "", ""), ("alice_001", 42, "", "")]


def test_without_the_lock_two_queue_agains_both_add(world, machine, monkeypatch):  # noqa: F811
    unlocked(monkeypatch)
    a, b = two_queue_agains(world, machine)
    assert [a.json()["queued"], b.json()["queued"]] == [1, 1]
    assert waiting() == [("alice", 42, "", ""), ("alice", 42, "", "")]  # (one name twice: what the lock is for)


def test_none_of_the_new_routes_is_local_only():
    assert not any("to-draft" in p or p.endswith("/runs/queue-again") for _, p in security.LOCAL_ONLY_ROUTES)
    # (the Fleet's plan and commit, release 4.105.0, may upload files of this PC: those two are, test_parity_runs.py)
