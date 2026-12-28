"""Whether a run trained here can be continued (webui.local_continue), asked of every run of the Runs list: only its
state folders are looked up, the newest first, and the answer is the one it always gave. Look-ups are counted, nothing
is timed."""
import dataclasses
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui
from rulztrainer import runplan


def _state(job, name, whole=True):
    (job / name).mkdir(parents=True)
    (job / name / "lora.safetensors").write_bytes(b"x")
    if whole:
        (job / name / "train_state.pt").write_bytes(b"x")


def as_before(job, cfg):
    """local_states as it was written before: every folder resolved, then sorted, then picked."""
    try:
        found = [(step, p) for p in job.iterdir() if p.is_dir() and runplan.carries_on(job, str(p))
                 for step in [webui._state_step(p)] if step is not None]
    except OSError:
        return None, None
    found.sort(key=lambda item: (item[0], len(item[1].name) == 12, item[1].name), reverse=True)
    kind = str((cfg or {}).get("network_type") or "")
    newest = next((p for _, p in found if webui.local_state_complete(p, kind)), None)
    return newest, (found[0][1] if found else None)


@pytest.fixture
def resolved(monkeypatch):
    real, seen = Path.resolve, []
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: seen.append(self) or real(self, *a, **k))
    return seen


def test_only_the_newest_state_is_looked_up(tmp_path, resolved):
    job = tmp_path / "alice"
    for name in ("samples", "probes", "maps", "checkpoints"):
        (job / name).mkdir(parents=True)
    for step in range(100, 1100, 100):
        _state(job, f"state_{step:06d}")
    cfg = {**dataclasses.asdict(webui.TrainConfig()), "job_name": "alice", "output_dir": str(tmp_path)}
    resolved.clear()
    assert webui.local_states(job, cfg) == (job / "state_001000",) * 2
    assert {p.name for p in resolved} == {"state_001000", "alice"} and len(resolved) == 2
    resolved.clear()
    assert webui.local_continue({"config_all": cfg}, job) == (job / "state_001000", job / "state_001000", True)
    assert len(resolved) == 3 and not {p.name for p in resolved} & {"samples", "probes", "maps", "checkpoints"}


@pytest.mark.parametrize("states", [
    [], ["state_000010"], ["state_20", "state_000020"], ["state_9", "state_000010", "state_100"],
    ["state_000010", "-state_000020"], ["-state_000010", "-state_000020"], ["-state_30", "state_000030", "-state_000040"],
    ["state_", "state_x", "xstate_000010", "state_000010_old", "state_000005"], ["state_0"]])
@pytest.mark.parametrize("kind", ["lora", "psoft"])
def test_the_states_are_the_same_ones(tmp_path, states, kind):
    job = tmp_path / "job"
    (job / "samples").mkdir(parents=True)
    for name in states:  # ("-": one whose save never finished)
        _state(job, name.lstrip("-"), whole=not name.startswith("-"))
        if kind == "psoft" and "9" not in name:
            (job / name.lstrip("-") / "adapter_native.safetensors").write_bytes(b"x")
    (job / "state_999999").write_bytes(b"a file, not a folder")
    assert webui.local_states(job, {"network_type": kind}) == as_before(job, {"network_type": kind})
    assert webui.local_states(tmp_path / "none", {}) == as_before(tmp_path / "none", {}) == (None, None)


@pytest.mark.skipif(os.name == "nt", reason="making a link needs rights on Windows")
def test_a_state_that_is_a_link_out_of_the_folder_is_passed_over(tmp_path):
    job, other = tmp_path / "job", tmp_path / "other"
    _state(job, "state_000010")
    _state(other, "state_000020")
    (job / "state_000020").symlink_to(other / "state_000020", target_is_directory=True)
    assert webui.local_states(job, {}) == as_before(job, {}) == (job / "state_000010",) * 2
    linked = tmp_path / "linked"  # (the job folder itself may be reached through one)
    linked.symlink_to(job, target_is_directory=True)
    assert webui.local_states(linked, {}) == as_before(linked, {}) == (linked / "state_000010",) * 2


def test_the_folder_is_still_compared_with_the_recorded_one(tmp_path):
    job = tmp_path / "out" / "alice"
    job.mkdir(parents=True)
    cfg = {"job_name": "alice", "output_dir": str(tmp_path / "out"), "steps": 5}
    assert webui.local_continue_problem(cfg, job) is None
    assert webui.local_continue_problem(cfg, tmp_path / "out" / "x" / ".." / "alice") is None
    assert "not in its recorded output folder" in webui.local_continue_problem(cfg, tmp_path / "out" / "bob")
    assert webui.local_continue_problem({**cfg, "job_name": "a\0b"}, job)  # (no such folder: refused, never raised)


def test_the_setting_names_are_a_new_list_each_time():
    names = webui.train_config_keys()
    assert names == [f.name for f in dataclasses.fields(webui.TrainConfig)]
    names.clear()
    assert webui.train_config_keys()
