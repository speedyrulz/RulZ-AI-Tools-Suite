"""Continue for a run trained on this PC (docs/new-ui-contract.md, "From an old run"): the Runs list and a run's page offer
Continue when the run's job folder holds a complete saved training state, and POST /runs/{id}/to-draft mode "continue"
fills the draft with the run's recorded settings, resume_state its newest complete state folder, job name and output
folder kept, as one Undo. Fake job folders in tmp_path (no model, no GPU, no run starts); the Runs list's cache is
stepped by hand."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer.app import runlist  # noqa: E402
from rulztrainer.app import seeds as S  # noqa: E402
from test_app_run_actions import (  # noqa: E402,F401
    NONE, full, later, machine, rows, save_record, to_draft, vast_run, world,
)


@pytest.fixture
def lworld(world):  # noqa: F811
    h = world.ui.hooks
    h.continue_local = lambda rec, folder: webui.continue_local_config(rec, folder)
    h.local_continue = lambda rec, folder: webui.local_continue(rec, folder)
    h.busy_job_names = lambda: webui.busy_job_names()
    return world


def state(folder: Path, step: int, complete: bool = True, native: bool = False, lora: bool = True) -> Path:
    d = folder / f"state_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    if lora:
        (d / "lora.safetensors").write_bytes(b"l")
    if native:
        (d / "adapter_native.safetensors").write_bytes(b"n")
    if complete:
        (d / "train_state.pt").write_bytes(b"s")  # (written last: what makes a folder complete)
    return d


def local_run(t, rid="alice-1", job="alice", states=(20,), **cfg) -> tuple[dict, Path]:
    folder = t.out / job
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps({"run_id": rid, "done": True, "step": 20}), encoding="utf-8")
    for n in states:
        state(folder, n, native=cfg.get("network_type") in webui.LOCAL_NATIVE_TYPES)
    rec = save_record(t, rid, job, config_all=full(t, job, **cfg), job_dir=str(folder))
    return rec, folder


def hold_over_local(t):
    """The list's HOLD_SECONDS over for every kept local Continue answer (the stamps are looked at again)."""
    t.ui.lister._local = {k: (0.0, *v[1:]) for k, v in t.ui.lister._local.items()}


def can(t, rid="history:alice-1") -> bool:
    return rows(t)[rid]["actions"]["continue"]


# ---------------------------------------------------------------- which state

def test_the_newest_complete_state_is_taken_over_a_newer_incomplete_one(lworld):
    rec, folder = local_run(lworld, states=(10, 20))
    state(folder, 30, complete=False)  # (a save that never finished: train_state.pt is written last)
    state(folder, 40, lora=False, complete=False)
    assert webui.newest_local_state(folder, {}) == folder / "state_000020"
    assert webui.local_states(folder, {}) == (folder / "state_000020", folder / "state_000040")
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 200, r.text
    cfg = lworld.ui.draft().config()
    assert cfg.resume_state == str(folder / "state_000020")
    assert "step 20" in r.json()["message"]


@pytest.mark.parametrize("kind", ["psoft", "delora", "hra"])
def test_a_native_adapter_needs_its_native_file(tmp_path, kind):
    job = tmp_path / "job"
    state(job, 10, native=True)
    state(job, 20)  # (no adapter_native.safetensors: it could not resume this kind)
    assert webui.newest_local_state(job, {"network_type": kind}) == job / "state_000010"
    assert webui.newest_local_state(job, {"network_type": "lora"}) == job / "state_000020"
    assert webui.newest_local_state(job, {}) == job / "state_000020"


def test_no_states_no_continue(lworld):
    local_run(lworld, states=())
    assert can(lworld) is False
    assert webui.newest_local_state(lworld.out / "alice", {}) is None
    assert webui.newest_local_state(lworld.out / "nothing-here", {}) is None
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "state"
    assert r.json()["message"] == f"The saved training state is gone or incomplete in {lworld.out / 'alice'}"
    assert lworld.client.get("/api/v1/runs/history:alice-1").json()["actions"]["continue"] is False


def test_only_incomplete_states_no_continue(lworld):
    rec, folder = local_run(lworld, states=())
    state(folder, 20, complete=False)
    assert can(lworld) is False


# ---------------------------------------------------------------- who is offered

def test_a_run_that_is_running_or_waiting_gets_no_continue(lworld):
    local_run(lworld)
    assert can(lworld) is True
    entry = webui.QUEUE.add(full(lworld, "alice"), label="x")  # (waiting in the queue under its job name)
    lworld.ui.lister._local = {}
    assert can(lworld) is False
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "state" and "running or waiting" in r.json()["message"]
    assert entry["id"]
    assert lworld.ui.lister.actions({"id": "alice-1", "job": "alice", "config_all": full(lworld)},
                                    lworld.out / "alice", live=True)["continue"] is False


def test_the_job_name_in_use_is_compared_as_folders_are(lworld):
    local_run(lworld)
    lworld.ui.hooks.busy_job_names = lambda: {os.path.normcase("ALICE")}  # ("alice" on Windows, "ALICE" elsewhere)
    assert can(lworld) is (os.path.normcase("ALICE") != "alice")


def test_a_network_output_folder_gets_no_continue_and_no_look_at_the_disk(lworld, monkeypatch):
    rec, folder = local_run(lworld)
    far = full(lworld, "alice", output_dir="\\\\host\\share\\out")
    save_record(lworld, "alice-1", "alice", config_all=far, job_dir=str(folder))
    lister = lworld.ui.lister

    def never(*a, **k):
        raise AssertionError("looked at the disk")

    monkeypatch.setattr(webui, "local_states", never)
    monkeypatch.setattr(lister, "_folder_stamp", never)
    assert can(lworld) is False
    lister._local = {}
    assert can(lworld) is False
    assert webui.local_continue(webui.history.list_runs(lworld.hist)[0], folder) == (None, None, False)
    monkeypatch.undo()
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "refused" and "network path" in r.json()["message"]


def test_a_record_with_only_some_settings_is_refused(lworld):
    folder = lworld.out / "part"
    folder.mkdir(parents=True)
    (folder / "status.json").write_text(json.dumps({"run_id": "part-1"}), encoding="utf-8")
    state(folder, 20)
    save_record(lworld, "part-1", "part", "Part", config_all=False, config={"job_name": "part", "seed": 1},
                job_dir=str(folder))
    assert can(lworld, "history:part-1") is False
    r = to_draft(lworld, "history:part-1", "continue")
    assert r.status_code == 409 and r.json() == {"error": "state", "message": "This run has no settings on record."}
    (folder / "config.yaml").write_text("job_name: part\noutput_dir: " + json.dumps(str(lworld.out)) + "\n",
                                        encoding="utf-8")  # (the folder's own whole settings count)
    lworld.ui.lister._local = {}
    assert can(lworld, "history:part-1") is True


def test_a_folder_that_is_not_the_recorded_output_and_job_name_is_refused(lworld):
    rec, folder = local_run(lworld)
    moved = full(lworld, "alice", output_dir=str(lworld.tmp / "elsewhere"))
    save_record(lworld, "alice-1", "alice", config_all=moved, job_dir=str(folder))
    assert can(lworld) is False
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert "not in its recorded output folder and job name" in r.json()["message"]
    renamed = full(lworld, "alice_other")  # (a job name that is not the folder's)
    save_record(lworld, "alice-1", "alice", config_all=renamed, job_dir=str(folder))
    lworld.ui.lister._local = {}
    assert can(lworld) is False


@pytest.mark.parametrize("kind", ["finetune", "race"])
def test_fine_tunes_and_races_keep_no_states_and_get_no_continue(lworld, kind):
    local_run(lworld, **{kind: True})  # (even a state folder put there by hand)
    assert can(lworld) is False
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json()["error"] == "refused" and "keeps no training states" in r.json()["message"]


def test_a_vast_run_and_a_queue_entry_are_not_offered_a_local_continue(lworld):
    vast_run(lworld, complete=False)
    assert can(lworld, "history:vast-7-alice-1") is False
    entry = webui.QUEUE.add(full(lworld, "waiting"), label="x")
    assert lworld.client.get(f"/api/v1/runs/queue:{entry['id']}").json()["actions"] == NONE
    r = to_draft(lworld, f"queue:{entry['id']}", "continue")
    assert r.status_code == 409 and r.json()["error"] == "state"


def test_a_run_on_an_instance_is_offered_too(lworld):
    local_run(lworld)
    lworld.ui.hooks.instance = lambda: {"id": 7}  # (the instance's own runs are its own folders)
    assert can(lworld) is True
    assert to_draft(lworld, "history:alice-1", "continue").status_code == 200


# ---------------------------------------------------------------- the route

def test_continue_fills_the_draft_keeps_the_name_and_one_undo_restores_it(lworld):
    rec, folder = local_run(lworld, states=(10, 20), seed=7)
    d = lworld.ui.draft()
    before = d.config().to_dict()
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["message"] == ("Filled the Train tab with alice, carrying on from its saved training state at step 20. "
                              "Training has not started.")
    assert out["draft"]["base"] == {"source": "run", "name": "alice"}
    assert out["draft"]["undo"]["what"] == "Continue: alice"
    [note] = [w["message"] for w in out["warnings"]]
    assert note == (f"Training carries on in {folder}: the final LoRA, and the checkpoints and training states of the "
                    "steps it reaches again, are replaced; the earlier logs are kept as segment files.")
    cfg = d.config()
    assert (cfg.job_name, cfg.seed, cfg.output_dir) == ("alice", 7, str(lworld.out))
    assert cfg.resume_state == str(folder / "state_000020")
    from rulztrainer.runplan import carries_on

    assert carries_on(cfg.job_dir(), cfg.resume_state)  # (Start takes the name: it carries its own run on)
    assert webui.job_name_refusal(cfg) is None
    u = lworld.post("/draft/undo")
    assert u.status_code == 200 and d.config().to_dict() == before


def test_a_run_that_reached_its_steps_says_so(lworld):
    local_run(lworld, states=(20,), steps=20)
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 200, r.text
    assert r.json()["warnings"][-1]["message"] == ("The run already reached its 20 steps: raise Steps on Train to train "
                                                   "further.")
    local_run(lworld, rid="bob-1", job="bob", states=(20,), steps=100)
    r = to_draft(lworld, "history:bob-1", "continue")
    assert r.status_code == 200 and all("already reached" not in w["message"] for w in r.json()["warnings"])


def test_settings_this_version_no_longer_has_are_named(lworld):
    local_run(lworld)
    save_record(lworld, "alice-1", "alice", config_all={**full(lworld), "gone_option": 1},
                job_dir=str(lworld.out / "alice"))
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 200, r.text
    assert r.json()["warnings"][-1]["message"] == "Ignored settings this version no longer has: gone_option."


def test_continue_from_several_seeds_leaves_run_as_at_one_run(lworld):
    local_run(lworld)
    d = lworld.ui.draft()
    d._run_as = {"mode": "seeds", "seeds": "1-3"}  # (as the page's Run as box leaves it)
    rev = d.rev
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 200, r.text
    assert d.rev > rev and d._run_as == dict(S.ONE)
    assert r.json()["draft"]["run_as"] == dict(S.ONE) and r.json()["draft"]["run_as"]["mode"] == "one"
    u = lworld.post("/draft/undo")
    assert u.status_code == 200 and u.json()["draft"]["run_as"] == {"mode": "seeds", "seeds": "1-3"}


def test_continue_refusals_of_the_route(lworld):
    r = to_draft(lworld, "history:nope", "continue")
    assert r.status_code == 404
    save_record(lworld)  # (its job folder is gone)
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 409 and r.json() == {"error": "state",
                                                 "message": "This run has no training state downloaded here."}
    local_run(lworld, rid="bob-1", job="bob")
    assert to_draft(lworld, "history:bob-1", "continue", stale=True).json()["error"] == "rev"
    assert to_draft(lworld, "history:bob-1", "continue", token=False).status_code in (401, 403)


def test_the_real_hooks_have_continue_local():
    hooks = webui.new_ui_hooks()
    assert callable(hooks.continue_local) and callable(hooks.local_continue)


# ---------------------------------------------------------------- the list's cache

def test_the_list_notices_a_state_that_completes(lworld):
    rec, folder = local_run(lworld, states=())
    half = state(folder, 20, complete=False)
    assert can(lworld) is False
    (half / "train_state.pt").write_bytes(b"s")  # (the save finished)
    later(half)
    assert can(lworld) is False  # (within HOLD_SECONDS the answer is kept)
    hold_over_local(lworld)
    assert can(lworld) is True


def test_the_list_notices_a_newer_state_folder_and_a_deleted_one(lworld):
    rec, folder = local_run(lworld, states=(10,))
    assert can(lworld) is True
    shutil_target = folder / "state_000010"
    for f in shutil_target.iterdir():
        f.unlink()
    later(shutil_target)
    later(folder)
    hold_over_local(lworld)
    assert can(lworld) is False
    state(folder, 30)
    later(folder)
    hold_over_local(lworld)
    assert can(lworld) is True


def test_the_list_backstop_reads_again_after_state_seconds(lworld, monkeypatch):
    rec, folder = local_run(lworld, states=(10,))
    assert can(lworld) is True
    for f in (folder / "state_000010").iterdir():
        f.unlink()  # (no stamp moved: only the backstop sees it)
    stamp = runlist.time.monotonic()
    monkeypatch.setattr(runlist.time, "monotonic", lambda: stamp + runlist.STATE_SECONDS + 1)
    assert can(lworld) is False  # (read again, whatever the stamps said)


def test_a_run_that_cannot_continue_is_not_looked_at_again_until_the_backstop(lworld, monkeypatch):
    rec, folder = local_run(lworld, states=(10,))
    save_record(lworld, "alice-1", "alice", config_all=full(lworld, "alice", finetune=True), job_dir=str(folder))
    assert can(lworld) is False
    calls = []
    lister = lworld.ui.lister
    monkeypatch.setattr(lister, "_folder_stamp", lambda p: calls.append(p) or None)
    hold_over_local(lworld)
    assert can(lworld) is False and calls == []


# ---------------------------------------------------------------- review fixes

def test_a_relative_output_folder_is_from_root_not_from_the_process_folder(lworld, monkeypatch):
    root = lworld.tmp / "root"
    folder = root / "rel_out" / "alice"
    folder.mkdir(parents=True)
    (folder / "status.json").write_text(json.dumps({"run_id": "alice-1", "done": True}), encoding="utf-8")
    state(folder, 20)
    save_record(lworld, "alice-1", "alice", config_all=full(lworld, "alice", output_dir="rel_out"),
                job_dir=str(folder))
    elsewhere = lworld.tmp / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(webui, "ROOT", root)
    lworld.ui.hooks.app_root = root
    monkeypatch.chdir(elsewhere)
    assert can(lworld) is True
    r = to_draft(lworld, "history:alice-1", "continue")
    assert r.status_code == 200, r.text
    cfg = lworld.ui.draft().config()
    assert cfg.output_dir == "rel_out" and cfg.resume_state == str(folder / "state_000020")
    assert Path(cfg.resume_state).is_absolute()
    assert webui.newest_local_state(Path("rel_out") / "alice", {}) == folder / "state_000020"


def test_a_state_that_is_a_link_out_of_the_job_folder_is_passed_over(tmp_path):
    job = tmp_path / "job"
    state(job, 10)
    outside = state(tmp_path / "elsewhere", 20)
    try:
        (job / "state_000020").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        import subprocess

        made = os.name == "nt" and subprocess.run(["cmd", "/c", "mklink", "/J", str(job / "state_000020"),
                                                   str(outside)], capture_output=True).returncode == 0
        if not made:  # (a junction needs no rights on Windows)
            pytest.skip("symbolic links need extra rights here")
    assert webui.newest_local_state(job, {}) == job / "state_000010"
    assert webui.local_states(job, {})[1] == job / "state_000010"


def test_state_names_take_ascii_digits_only_and_equal_steps_pick_the_trainers_name(tmp_path):
    job = tmp_path / "job"
    state(job, 10)
    (job / "state_\u0662\u0660").mkdir(parents=True)  # (Arabic-Indic digits: str.isdigit() takes them)
    assert webui._state_step(job / "state_\u0662\u0660") is None
    assert webui.local_states(job, {})[1] == job / "state_000010"
    for name in ("state_20", "state_000020", "state_0020"):
        d = job / name
        d.mkdir()
        (d / "lora.safetensors").write_bytes(b"l")
        (d / "train_state.pt").write_bytes(b"s")
    assert webui.newest_local_state(job, {}) == job / "state_000020"
    assert webui.local_states(job, {})[1] == job / "state_000020"
    (job / "state_000020" / "train_state.pt").unlink()
    assert webui.newest_local_state(job, {}) == job / "state_20"  # (else by name: the same each time)
    assert webui.newest_local_state(job, {}) == job / "state_20"


def test_the_cache_evicts_the_oldest_half_not_everything(lworld):
    rec, folder = local_run(lworld)
    assert can(lworld) is True
    lister = lworld.ui.lister
    lister._local = {("x", str(i)): (float(i), False, False, 0.0, None, None, None, None) for i in range(1001)}
    kept = {k: v for k, v in lister._local.items()}
    assert lister._can_continue_local(rec, folder) is True
    assert 400 < len(lister._local) < 600
    assert ("x", "1000") in lister._local and ("x", "0") not in lister._local
    assert set(lister._local) - {(rec["id"], str(folder))} <= set(kept)