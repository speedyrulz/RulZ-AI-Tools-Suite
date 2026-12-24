"""The status file: schema, atomic writes, throttling, loss thinning, average and ETA, the STOP file."""
from __future__ import annotations

import json
import os

import pytest

from fakes import FakeFlowStage  # noqa: F401  (sets up sys.path)
from rulzmusic import status as status_mod
from rulzmusic.status import StatusWriter, rel_path, stop_requested

KEYS = {"version", "job", "run_id", "state", "step", "steps", "loss", "avg_loss", "lr", "losses", "encode", "samples",
        "checkpoints", "exports", "started", "updated", "eta_seconds", "peak_vram_gb", "error"}


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def make(tmp_path, steps=100, clock=None, vram=lambda: None):
    clock = clock or Clock()
    return StatusWriter(tmp_path / "job", "my-style", steps, clock=clock, vram=vram), clock


def read(writer) -> dict:
    return json.loads(writer.path.read_text(encoding="utf-8"))


def test_initial_file_has_the_contract_schema(tmp_path):
    w, _ = make(tmp_path, steps=50)
    data = read(w)
    assert set(data) == KEYS
    assert data["version"] == 1 and data["job"] == "my-style" and data["state"] == "starting"
    assert data["step"] == 0 and data["steps"] == 50
    assert data["losses"] == [] and data["samples"] == [] and data["checkpoints"] == []
    assert data["encode"] == {"done": 0, "total": 0} and data["exports"] == {}
    assert data["error"] is None and data["eta_seconds"] is None and data["peak_vram_gb"] is None
    assert data["started"] == data["updated"] == 1000.0


def test_write_is_atomic_and_leaves_no_temporary_file(tmp_path):
    w, clock = make(tmp_path)
    for i in range(5):
        clock.now += 2
        w.update(force=True, loss=float(i))
        assert read(w)["loss"] == float(i)
    assert sorted(p.name for p in w.path.parent.iterdir()) == ["status.json"]


def test_a_failed_replace_keeps_the_old_file_and_does_not_raise(tmp_path, monkeypatch):
    w, clock = make(tmp_path)
    w.set_state("training")
    before = w.path.read_bytes()
    monkeypatch.setattr(status_mod.time, "sleep", lambda s: None)

    def locked(src, dst):
        raise PermissionError("locked by a reader")

    monkeypatch.setattr(status_mod.os, "replace", locked)
    clock.now += 5
    w.update(force=True, loss=1.0)  # must not raise: a status that cannot be written never stops the training
    assert w.path.read_bytes() == before
    assert not list(w.path.parent.glob("*.tmp"))
    monkeypatch.undo()
    clock.now += 5
    w.update(force=True, loss=2.0)
    assert read(w)["loss"] == 2.0


def test_the_temporary_name_is_the_writers_own(tmp_path, monkeypatch):
    w, clock = make(tmp_path)
    seen = []
    real = os.replace
    monkeypatch.setattr(status_mod.os, "replace", lambda a, b: (seen.append(os.path.basename(a)), real(a, b))[1])
    clock.now += 5
    w.update(force=True)
    assert seen == [f"status.json.{os.getpid()}.tmp"]


def test_step_writes_are_throttled_to_one_a_second(tmp_path):
    w, clock = make(tmp_path)
    w.set_state("training")
    for step in range(1, 11):
        clock.now += 0.05
        w.step(step, 1.0 / step, 1e-4)
    assert read(w)["step"] == 0  # all ten inside one second of the state change: nothing written yet
    assert w.data["step"] == 10
    clock.now += 1.0
    w.step(11, 0.1, 1e-4)
    assert read(w)["step"] == 11
    clock.now += 0.2
    w.step(12, 0.1, 1e-4)
    assert read(w)["step"] == 11
    w.finish("done")  # the end always writes
    final = read(w)
    assert final["step"] == 12 and final["losses"][-1][0] == 12 and final["state"] == "done"


def test_every_state_change_writes_at_once(tmp_path):
    w, clock = make(tmp_path)
    for state in ("downloading", "encoding", "training", "sampling", "training", "exporting"):
        w.set_state(state)  # no time passes between these calls
        assert read(w)["state"] == state
    with pytest.raises(ValueError):
        w.set_state("sleeping")
    with pytest.raises(ValueError):
        w.finish("training")


def test_finish_states_and_error(tmp_path):
    w, _ = make(tmp_path)
    w.finish("failed", "boom")
    data = read(w)
    assert data["state"] == "failed" and data["error"] == "boom" and data["eta_seconds"] is None
    w2, _ = make(tmp_path / "other")
    w2.finish("done")
    assert read(w2)["eta_seconds"] == 0 and read(w2)["error"] is None
    w3, _ = make(tmp_path / "third")
    w3.finish("stopped")
    assert read(w3)["state"] == "stopped"


def test_losses_thin_but_keep_the_first_and_last_step(tmp_path):
    w, clock = make(tmp_path, steps=9000)
    w.set_state("training")
    for step in range(1, 5001):
        clock.now += 0.001
        w.step(step, float(step), 1e-4)
        assert len(w._losses_out()) < 2000
    w.write(force=True)
    losses = read(w)["losses"]
    steps = [s for s, _ in losses]
    assert len(losses) < 2000
    assert steps[0] == 1 and steps[-1] == 5000
    assert steps == sorted(set(steps))
    assert all(loss == s for s, loss in losses)
    gaps = {b - a for a, b in zip(steps, steps[1:-1])}
    assert max(gaps) <= 4  # thinned to at most every 4th step by step 5000


def test_every_step_is_kept_until_the_list_is_long(tmp_path):
    w, clock = make(tmp_path)
    w.set_state("training")
    for step in range(1, 301):
        clock.now += 1.1
        w.step(step, 0.5, 1e-4)
    assert [s for s, _ in read(w)["losses"]] == list(range(1, 301))


def test_average_loss_is_the_mean_of_the_last_twenty(tmp_path):
    w, clock = make(tmp_path)
    w.set_state("training")
    for step in range(1, 31):
        clock.now += 1.1
        w.step(step, float(step), 1e-4)
    data = read(w)
    assert data["loss"] == 30.0 and data["lr"] == 1e-4
    assert data["avg_loss"] == pytest.approx(sum(range(11, 31)) / 20)


def test_eta_needs_two_steps_and_uses_the_last_twenty_step_times(tmp_path):
    w, clock = make(tmp_path, steps=100)
    w.set_state("training")
    clock.now += 2
    w.step(1, 1.0, 1e-4)
    assert read(w)["eta_seconds"] is None
    clock.now += 2
    w.step(2, 1.0, 1e-4)
    assert read(w)["eta_seconds"] == 2 * 98
    for step in range(3, 43):  # then steps get faster: 1 s each; the window forgets the slow ones
        clock.now += 1
        w.step(step, 1.0, 1e-4)
    clock.now += 1
    w.step(43, 1.0, 1e-4)
    assert read(w)["eta_seconds"] == 1 * (100 - 43)


def test_a_sample_pause_does_not_count_into_the_eta(tmp_path):
    w, clock = make(tmp_path, steps=100)
    w.set_state("training")
    for step in (1, 2, 3):
        clock.now += 2
        w.step(step, 1.0, 1e-4)
    w.set_state("sampling")
    clock.now += 600  # a long render
    w.set_state("training")
    clock.now += 2
    w.step(4, 1.0, 1e-4)  # the first step after the pause has no interval of its own
    clock.now += 2
    w.step(5, 1.0, 1e-4)
    assert read(w)["eta_seconds"] == 2 * 95


def test_timing_is_the_median_step_per_micro_batch_and_ignores_pauses_and_saves(tmp_path):
    w, clock = make(tmp_path, steps=100)
    w.micro_batches = 4
    w.set_state("training")
    assert "timing" not in read(w) and "gpu" not in read(w)  # optional: nothing until something was measured
    for step in range(1, 21):
        clock.now += 2
        w.step(step, 1.0, 1e-4)
    assert "timing" not in read(w)  # 19 step times say too little
    w.set_state("sampling")
    clock.now += 600  # a long render
    w.set_state("training")
    for step in range(21, 41):
        clock.now += 30 if step == 30 else 2  # a checkpoint save inside one step
        w.step(step, 1.0, 1e-4)
    w.finish("done")
    assert read(w)["timing"] == {"micro_batch": 0.5}


def test_steps_too_short_for_the_clock_leave_no_time(tmp_path):
    w, clock = make(tmp_path)
    w.set_state("training")
    for step in range(1, 41):
        clock.now += 0.015625 if step % 4 == 0 else 0  # most steps end within one tick
        w.step(step, 1.0, 1e-4)
    w.finish("done")
    assert "timing" not in read(w)


def test_steps_are_timed_with_perf_counter_not_with_the_coarse_wall_clock(tmp_path, monkeypatch):
    ticks = Clock(5.0)
    monkeypatch.setattr(status_mod.time, "perf_counter", ticks)
    w = StatusWriter(tmp_path / "job", "my-style", 100)
    w.set_state("training")
    for step in range(1, 31):
        ticks.now += 0.25
        w.step(step, 1.0, 1e-4)
    w.finish("done")
    assert read(w)["timing"] == {"micro_batch": 0.25}


def test_render_and_encode_times_are_kept_per_unit(tmp_path):
    w, _ = make(tmp_path)
    for seconds in (900.0, 300.0, 300.0):  # the first set loads the scoring models
        w.timed("render_unit", seconds, 2 * 30.0 * 50)
    w.timed("render_unit", 5.0, 0)  # nothing was rendered: no number, no error
    w.timed("encode_song", 4.0)
    w.timed("encode_song", 2.0)
    w.write(force=True)
    assert read(w)["timing"] == {"render_unit": 0.1, "encode_song": 3.0}


def test_encode_progress_throttles_but_writes_the_end(tmp_path):
    w, clock = make(tmp_path)
    w.set_state("encoding")
    for done in range(1, 4):
        clock.now += 0.1
        w.encode_progress(done, 10)
    assert read(w)["encode"] == {"done": 0, "total": 0}
    w.encode_progress(10, 10)
    assert read(w)["encode"] == {"done": 10, "total": 10}


def test_samples_checkpoints_and_exports_use_relative_forward_slash_paths(tmp_path):
    w, _ = make(tmp_path)
    job = w.job_dir
    w.add_checkpoint(job / "checkpoints" / "checkpoint-000250")
    w.add_checkpoint(job / "checkpoints" / "checkpoint-000250")  # not listed twice
    w.add_sample({"step": 0, "name": "in_style", "path": rel_path(job, job / "samples" / "step-000000" / "a.wav"),
                  "seconds": 30.0})
    data = read(w)
    assert data["checkpoints"] == ["checkpoints/checkpoint-000250"]
    assert data["samples"][0]["path"] == "samples/step-000000/a.wav"
    outside = tmp_path / "elsewhere" / "x.safetensors"
    assert rel_path(job, outside) == outside.as_posix()


def test_peak_vram_comes_from_the_provided_reader(tmp_path):
    w, clock = make(tmp_path, vram=lambda: 5.9)
    clock.now += 2
    w.update(force=True)
    assert read(w)["peak_vram_gb"] == 5.9


def test_stop_requested_follows_the_stop_file(tmp_path):
    assert not stop_requested(tmp_path)
    (tmp_path / "STOP").write_bytes(b"")
    assert stop_requested(tmp_path) and stop_requested(str(tmp_path))
