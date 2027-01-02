"""Checkpoints of a parallel race that cannot be written: they cost their file, not the race, and the race ends when a
configuration's fail three times in a row. The real lanes, steps and saves on the CPU, with a disk that is full for
chosen files."""
import json
from types import SimpleNamespace

import pytest
from safetensors import SafetensorError

from rulztrainer import atomic
from rulztrainer import race as R
from rulztrainer import trainer as T
from test_race_parallel import _lane_setup, stubbed  # noqa: F401


def _race(tmp_path, monkeypatch, fails, **cfg):
    """A trainer with three configurations over two stand-in GPUs, saving every 2 steps, on a disk that is full for
    the files whose name fails() picks."""
    fake, variants, _ = _lane_setup()
    tr = T.Trainer.__new__(T.Trainer)
    for name in ("replicas", "race_base", "dp"):
        setattr(tr, name, getattr(fake, name))
    fake.race_base.job_name = "job"
    tr.cfg, tr.job_dir, tr.stop_file = fake.race_base, tmp_path, tmp_path / "STOP"
    tr.arch, tr.status, tr.save_fails = T.get_arch(tr.cfg), T.Status(tmp_path / "status.json"), 0
    for name in ("controller", "ema", "loss_watch", "batcher", "batch_iter", "curriculum_w", "all_items", "id_loss",
                 "pair", "crash_save"):
        setattr(tr, name, None)
    tr.ts_logit_shift, tr.race_parallel = 0.0, True
    schedule = R.RaceSchedule([v.name for v in variants], 0)
    tr.race = SimpleNamespace(variants=variants, wrappers=tr.replicas[0][1], estimate={"total": 100},
                              active=variants[0], schedule=schedule, base_cfg=tr.cfg, running=True)
    tr._rp_init()
    for v in variants:
        v.cfg.job_name, v.cfg.save_every, v.cfg.steps = "job", 2, 20
        for key, value in cfg.items():
            setattr(v.cfg, key, value)
    real = atomic.save_file

    def save_file(tensors, filename, metadata=None):
        if fails(str(filename)):
            raise SafetensorError("Error while serializing: I/O error: No space left on device (os error 28)")
        return real(tensors, filename, metadata=metadata)

    monkeypatch.setattr(atomic, "save_file", save_file)
    return tr, variants


def _train(tr, variants, target):
    lanes = tr._rp_plan(variants)
    tr._rp_place(lanes)
    return tr._rp_train_lanes(lanes, target)


def _files(tmp_path):
    return sorted(p.name for p in tmp_path.glob("*.safetensors"))


def test_a_step_no_lane_could_save_at_does_not_end_the_race(stubbed, tmp_path, monkeypatch, caplog):  # noqa: F811
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: "_000002" in name)
    assert _train(tr, [a, b], 6) == "done"
    assert a.state["step"] == b.state["step"] == 6
    assert _files(tmp_path) == [f"job_{n}_00000{s}.safetensors" for n in "ab" for s in (4, 6)]
    assert len(tr.status.data["saved"]) == 4 and "Saving at step 2 failed" in caplog.text
    assert "side_job_error" not in tr.status.data  # (both configurations' next saves worked)
    assert "the checkpoint of a at step 2" in caplog.text and "the checkpoint of b at step 2" in caplog.text


def test_failures_of_different_lanes_are_not_added_up(stubbed, tmp_path, monkeypatch):  # noqa: F811
    """Two failures in a row for each lane, then a written file: a new count from there."""
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: "_000006" not in name)
    assert _train(tr, [a, b], 10) == "done"
    assert _files(tmp_path) == ["job_a_000006.safetensors", "job_b_000006.safetensors"]


def test_a_disk_that_stays_full_ends_the_race_at_the_third_save_step(stubbed, tmp_path, monkeypatch):  # noqa: F811
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: True)
    with pytest.raises(SafetensorError):
        _train(tr, [a, b], 20)
    assert T.SAVE_FAIL_LIMIT == 3 and a.state["step"] == 6


def test_the_count_goes_on_over_a_configurations_turns(stubbed, tmp_path, monkeypatch):  # noqa: F811
    tr, (a, b, c) = _race(tmp_path, monkeypatch, lambda name: "_c_" not in name)
    _train(tr, [a, b], 4)
    for v in (a, b):
        tr._rp_park(v)
    _train(tr, [c], 4)  # its own files are written: that says nothing about a's and b's
    with pytest.raises(SafetensorError):
        _train(tr, [a, b], 8)
    assert a.state["step"] == 6


def test_what_reads_the_checkpoints_later_manages_without_a_lost_one(stubbed, tmp_path, monkeypatch):  # noqa: F811
    """keep_checkpoints, a dropped configuration's file, the report and the winner's own files."""
    tr, (a, b, c) = _race(tmp_path, monkeypatch, lambda name: "job_a_000004" in name, keep_checkpoints=1)
    _train(tr, [a, b], 4)
    assert _files(tmp_path) == ["job_a_000002.safetensors", "job_b_000004.safetensors"]
    for v in (b, c):
        tr.race.schedule.drop(v.idx)
        tr._race_drop(v)
    tr._race_report()
    assert json.loads((tmp_path / "race.json").read_text(encoding="utf-8"))
    tr.race.running, a.cfg.steps = False, 8  # decided: a trains on with the run's own file names
    tr._rp_winner(a, tr.replicas[0][0])
    assert tr.status.data["stage"] == "finished" and a.state["step"] == 8
    left = _files(tmp_path)
    assert "job.safetensors" in left and "job_b_dropped.safetensors" in left
    assert all(tmp_path.joinpath(p.replace("\\", "/").rpartition("/")[2]).is_file() for p in tr.status.data["saved"])


def test_a_failed_final_save_still_fails_the_race(stubbed, tmp_path, monkeypatch):  # noqa: F811
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: "job_a.safetensors" in name)
    lanes = tr._rp_plan([a, b])
    tr._rp_place(lanes)
    tr._rp_step(lanes)
    with pytest.raises(SafetensorError):
        tr._rp_stop_save(lanes)


def test_after_an_error_a_lane_that_cannot_be_saved_does_not_cost_the_others(stubbed, tmp_path, monkeypatch):  # noqa: F811
    """Only a's files fail: the third one ends the race, and b's weights of that step are kept all the same."""
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: "job_a" in name)
    tr.crash_save = tr._rp_crash_save
    with pytest.raises(SafetensorError):
        _train(tr, [a, b], 20)
    tr._save_after_crash()
    assert b.state["step"] == 6 and "job_b_000006.safetensors" in _files(tmp_path)


def test_after_an_error_a_lane_dropped_by_hand_does_not_cost_the_others(stubbed, tmp_path, monkeypatch, caplog):  # noqa: F811
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: False)
    tr.crash_save = tr._rp_crash_save
    lanes = tr._rp_plan([a, b])
    tr._rp_place(lanes)
    tr._rp_step(lanes)
    (tmp_path / "RACE_DROP").write_text("a", encoding="utf-8")
    assert tr._rp_manual_drops(lanes) and [v for v, _ in lanes] == [b]
    tr._save_after_crash()
    assert _files(tmp_path) == ["job_a_dropped.safetensors", "job_b_000001.safetensors"]
    assert "Could not save" not in caplog.text


def test_a_report_that_cannot_be_written_does_not_end_the_race(stubbed, tmp_path, monkeypatch):  # noqa: F811
    tr, (a, b, _) = _race(tmp_path, monkeypatch, lambda name: False)
    lanes = tr._rp_plan([a, b])
    tr._rp_place(lanes)

    def full(*args, **kw):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(R, "write_report", full)
        (tmp_path / "RACE_DROP").write_text("a", encoding="utf-8")
        assert tr._rp_manual_drops(lanes)
    assert tr._rp_train_lanes(lanes, 2) == "done" and b.state["step"] == 2
    tr._rp_report()  # the next round's
    assert json.loads((tmp_path / "race.json").read_text(encoding="utf-8"))
