"""rulzllm.keep (the best held-out loss, early stop's rule, pins), its config keys, and which checkpoints the pruning
deletes. Checkpoint folders here are only names and a trainer_state.json; the runs are in test_keep_train.py."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import keep

NAN = float("nan")
RAW = {"output_dir": "o", "model": {"path": "m"}, "data": {"sources": ["a.jsonl"]}}


def ckpt(job: Path, step: int, **state) -> Path:
    path = ckptio.step_dir(job, step)
    path.mkdir(parents=True)
    for name in ckptio.FILES:
        (path / name).write_text("x", encoding="utf-8")
    text = json.dumps({"format": ckptio.FORMAT, "step": step, **state})
    (path / ckptio.STATE_FILE).write_text(text, encoding="utf-8")
    return path


def folders(job: Path) -> list[int]:
    return ckptio.list_steps(job, complete_only=False)


def write_pins(job: Path, text: str) -> None:
    (job / keep.PINS_FILE).write_text(text, encoding="utf-8")


# ------------------------------------------------------------------------------------------------ the history
@pytest.mark.parametrize("held,steps,want", [
    ([], None, None),
    (None, None, None),
    ([[0, 1.0]], None, None),  # the base model is not a checkpoint
    ([[0, 1.0], [5, 3.0], [10, 2.0], [15, 2.5]], None, (10, 2.0)),
    ([[5, 2.0], [10, 2.0]], None, (5, 2.0)),  # a tie: the earliest
    ([[10, 2.0], [5, 2.0]], None, (5, 2.0)),  # ... whatever the rows' order
    ([[5, NAN], [10, 2.0], [15, float("-inf")]], None, (10, 2.0)),
    ([[5, NAN]], None, None),
    ([[5, 1.0], [10, 2.0], [5, 3.0]], None, (10, 2.0)),  # measured twice: the last row counts
    ([[5, 1.0], [10, 2.0], [15, 3.0]], [10, 15], (10, 2.0)),
    ([[5, 1.0]], [10], None),
    ([[5, 1.0]], [], None),
    ([None, [5], ["5", 1.0], [True, 0.1], [5, None], [5.5, 0.1], [5, "0.1"], [-5, 0.1], [NAN, 1], [5, True],
      [10, 10 ** 400], [10 ** 400, 1], [10, 2]], None, (10, 2.0)),
])
def test_best_of(held, steps, want):
    assert keep.best_of(held, steps) == want


def test_base_loss_and_beats_base():
    held = [[0, 2.0], [5, 1.5], [10, 2.0], [15, NAN]]
    assert keep.base_loss(held) == 2.0 and keep.base_loss(held[1:]) is None and keep.base_loss([[0, NAN]]) is None
    assert keep.beats_base(held, 5) is True and keep.beats_base(held, 10) is False  # equal is not better
    assert keep.beats_base(held, 15) is False and keep.beats_base(held, 20) is None
    assert keep.beats_base(held[1:], 5) is None


def test_what_step_0_is():
    for status in (None, "damaged", {}, {"start": None}, {"start": {}}, {"start": {"run": ""}}):
        assert keep.zero_name(status) == "the base model"
    assert keep.zero_name({"start": {"run": "run-a", "step": 150}}) == "the adapter of run-a, step 150"


def test_since_best_and_early_stop_due():
    held = [[0, 1.0], [5, 3.0], [10, 2.0], [15, 2.0], [20, NAN]]
    assert keep.since_best(held) == 2  # the tie and the one that is no number are no improvement
    assert keep.early_stop_due(held, 2) and not keep.early_stop_due(held, 3)
    assert not keep.early_stop_due(held, 0) and not keep.early_stop_due([], 1)
    assert keep.since_best([[0, 1.0]]) == 0 and not keep.early_stop_due([[0, 1.0]], 1)
    assert keep.since_best([[0, 1.0], [5, 9.0]]) == 0  # worse than the base, but the first one is the best so far
    assert keep.since_best([[0, 1.0], [5, NAN], [10, NAN]]) == 2
    assert keep.since_best([[5, 1.0], [10, 2.0], [10, 3.0]]) == 1  # one step is one measurement


# ------------------------------------------------------------------------------------------------ pins
def test_pins_round_trip(tmp_path):
    assert keep.read_pins(tmp_path) == set() and keep.read_pins(tmp_path / "nowhere") == set()
    ckpt(tmp_path, 5), ckpt(tmp_path, 10)
    assert keep.set_pin(tmp_path, 10, True) == {10} and keep.set_pin(tmp_path, 5, True) == {5, 10}
    assert json.loads((tmp_path / "pins.json").read_text(encoding="utf-8")) == {"format": 1, "steps": [5, 10]}
    assert keep.set_pin(tmp_path, 5, True) == {5, 10} == keep.read_pins(tmp_path)
    assert keep.set_pin(tmp_path, 10, False) == {5} == keep.set_pin(tmp_path, 99, False)
    assert keep.read_pins(tmp_path) == {5}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoints", "pins.json"]  # no temporary file stays


@pytest.mark.parametrize("text", ["", "{", "[]", "{}", '{"format": 2, "steps": []}', '{"format": 1, "steps": 5}',
                                  '{"format": 1, "steps": ["5"]}', '{"format": 1, "steps": [true]}',
                                  '{"format": 1, "steps": [-1]}', "\x00\x00"])
def test_unreadable_pins_are_an_error_and_never_replaced(tmp_path, monkeypatch, text):
    monkeypatch.setattr(keep, "WAIT_SECONDS", 0)
    ckpt(tmp_path, 5)
    write_pins(tmp_path, text)
    with pytest.raises(keep.PinsUnreadable, match="cannot be read"):
        keep.read_pins(tmp_path)
    for on in (True, False):
        with pytest.raises(keep.PinsUnreadable):
            keep.set_pin(tmp_path, 5, on)
    assert (tmp_path / "pins.json").read_text(encoding="utf-8") == text


def test_pins_locked_for_a_moment_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(keep, "WAIT_SECONDS", 0)
    write_pins(tmp_path, '{"format": 1, "steps": [5]}')
    real, left = Path.read_bytes, [keep.TRIES - 1]

    def locked(self):
        if self.name == "pins.json" and left[0]:
            left[0] -= 1
            raise PermissionError(13, "locked")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", locked)
    assert keep.read_pins(tmp_path) == {5} and left == [0]
    left[0] = keep.TRIES
    with pytest.raises(keep.PinsUnreadable):
        keep.read_pins(tmp_path)


def test_a_checkpoint_that_is_not_complete_cannot_be_pinned(tmp_path):
    with pytest.raises(keep.PinError, match="step-5 cannot be pinned"):
        keep.set_pin(tmp_path, 5, True)
    (ckpt(tmp_path, 5) / "optimizer.pt").unlink()
    with pytest.raises(keep.PinError, match="step-5 cannot be pinned"):
        keep.set_pin(tmp_path, 5, True)
    assert not (tmp_path / "pins.json").exists()


def test_a_pin_that_cannot_be_saved_says_so(tmp_path, monkeypatch):
    ckpt(tmp_path, 5)

    def refuse(src, dst):
        raise PermissionError(13, "locked")

    monkeypatch.setattr(keep, "WAIT_SECONDS", 0)
    monkeypatch.setattr(keep.os, "replace", refuse)
    with pytest.raises(keep.PinError, match="could not be saved"):
        keep.set_pin(tmp_path, 5, True)
    assert keep.read_pins(tmp_path) == set() and [p.name for p in tmp_path.iterdir()] == ["checkpoints"]


def test_the_file_list_is_the_trainers_and_no_torch_is_needed():
    assert keep.CHECKPOINT_FILES == ckptio.FILES
    code = "import sys, rulzllm.keep; print('torch' in sys.modules, 'safetensors' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.split() == ["False", "False"], out.stderr


# ------------------------------------------------------------------------------------------------ config
def _cfg(train=None, export=None):
    return rcfg.from_dict({**RAW, "train": train or {}, "export": export or {}})


def test_config_keys():
    cfg = _cfg()
    assert (cfg.train.keep_best, cfg.train.early_stop, cfg.export.best) == (False, 0, False)
    assert not rcfg.keeps_best(cfg)
    assert rcfg.keeps_best(_cfg({"keep_best": True})) and rcfg.keeps_best(_cfg(None, {"best": True}))
    blank = _cfg({"keep_best": None, "early_stop": None}, {"best": None})
    assert (blank.train.keep_best, blank.train.early_stop, blank.export.best) == (False, 0, False)
    assert _cfg({"early_stop": "3"}).train.early_stop == 3
    _cfg({"early_stop": 0, "eval_every": 0, "keep_best": True})
    quoted = _cfg({"keep_best": "yes"}, {"best": "false"})  # read as switches, as everywhere in the config
    assert (quoted.train.keep_best, quoted.export.best) == (True, False)


@pytest.mark.parametrize("train,export,match", [
    ({"keep_best": 1}, None, "keep_best must be true or false"),
    ({"keep_best": "maybe"}, None, "keep_best must be true or false"),
    (None, {"best": "maybe"}, "export.best must be true or false"),
    ({"early_stop": -1}, None, "early_stop must be 0"), ({"early_stop": True}, None, "early_stop must be 0"),
    ({"early_stop": 1.5}, None, "early_stop must be a whole number"), ({"early_stop": "x"}, None, "early_stop must be a whole"),
    ({"early_stop": 2, "eval_every": 0}, None, "set train.eval_every above 0")])
def test_config_refusals(train, export, match):
    with pytest.raises(rcfg.ConfigError, match=match):
        _cfg(train, export)


def test_the_new_keys_are_outside_training_hash():
    plain = _cfg()
    on = _cfg({"keep_best": True, "early_stop": 4}, {"best": True})
    assert rcfg.training_hash(plain) == rcfg.training_hash(on)
    old = rcfg.to_dict(plain)  # a config saved before these keys existed
    del old["train"]["keep_best"], old["train"]["early_stop"], old["export"]["best"]
    assert rcfg.same_training(rcfg.training_hash(plain), old, on)


def test_held_out_warning():
    assert rcfg.held_out_warning(_cfg({"early_stop": 2}), 3) is None and rcfg.held_out_warning(_cfg(), 0) is None
    text = rcfg.held_out_warning(_cfg({"early_stop": 2}, {"best": True}), 0)
    assert "train.early_stop and export.best can do nothing" in text and "keep_best" not in text


# ------------------------------------------------------------------------------------------------ pruning
HELD = [[0, 9.0], [10, 5.0], [20, 3.0], [30, 4.0], [40, 6.0]]


@pytest.mark.parametrize("extras,pins,held,n,left", [
    ((), (), None, 2, [30, 40]),  # as it always was
    ((), (), None, 9, [10, 20, 30, 40]),
    ((), (), None, 1, [40]),
    ((), (10,), None, 2, [10, 30, 40]),  # a pin outside the newest n
    ((), (40,), None, 2, [30, 40]),  # a pinned one among them still counts
    ((), (10, 99), None, 1, [10, 40]),  # a pin without a checkpoint does nothing
    ((), (), HELD, 1, [20, 40]),  # the best
    ((), (), HELD, 3, [20, 30, 40]),  # ... is one of the newest anyway
    ((), (10,), HELD, 1, [10, 20, 40]),
    ((), (), [[0, 1.0], [15, 0.1]], 1, [40]),  # the best was never saved, nothing on disk was measured
    ((), (), [[10, 5.0], [15, 0.1], [20, 5.0]], 1, [10, 40]),  # the best of those on disk, the earliest of two
    ((20,), (), HELD, 2, [20, 30, 40]),  # an extra one takes no place
    ((10,), (), HELD, 2, [20, 30, 40]),  # an extra one that is not the best any more
    ((10, 20), (10,), HELD, 1, [10, 20, 40]),
    ((30,), (), None, 3, [10, 20, 40]),  # keep_best switched off: extra ones go, the three ordinary ones stay
    ((40,), (), HELD, 1, [20, 30, 40]),  # the newest is extra: it stays, and the newest ordinary one too
    ((20, 40), (), None, 1, [30, 40]),
])
def test_pruning_table(tmp_path, extras, pins, held, n, left):
    for s in (10, 20, 30, 40):
        ckpt(tmp_path, s, **({"extra": True} if s in extras else {}))
    if pins:
        write_pins(tmp_path, json.dumps({"format": 1, "steps": list(pins)}))
    removed = ckptio.prune(tmp_path, n, held_out=held)
    assert folders(tmp_path) == left == ckptio.list_steps(tmp_path)
    assert [p.name for p in removed] == [f"step-{s}" for s in (10, 20, 30, 40) if s not in left]


def test_incomplete_folders_go_as_before_unless_pinned(tmp_path):
    for s in (10, 20, 30, 40, 50):
        ckpt(tmp_path, s)
    for s in (10, 20, 50):
        (ckptio.step_dir(tmp_path, s) / "rng.pt").unlink()
    write_pins(tmp_path, '{"format": 1, "steps": [20]}')
    ckptio.prune(tmp_path, 3)
    assert folders(tmp_path) == [20, 30, 40, 50]  # 50 is newer than the newest complete one


def test_unreadable_pins_delete_nothing_and_are_logged_once_each_time(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(keep, "WAIT_SECONDS", 0)
    for s in (10, 20, 30):
        ckpt(tmp_path, s, extra=s == 20)
    (ckptio.step_dir(tmp_path, 10) / "rng.pt").unlink()
    write_pins(tmp_path, "{")
    for n in (1, 2):
        assert ckptio.prune(tmp_path, 1, held_out=HELD) == [] and folders(tmp_path) == [10, 20, 30]
        assert sum("No old checkpoint is deleted" in r.message for r in caplog.records) == n


def test_pins_that_become_unreadable_half_way_stop_the_deleting(tmp_path, monkeypatch):
    monkeypatch.setattr(keep, "WAIT_SECONDS", 0)
    for s in (10, 20, 30):
        ckpt(tmp_path, s)
    real = keep.replace

    def spoil(src, dst):
        real(src, dst)
        if Path(dst).name == ckptio.DELETING:
            write_pins(tmp_path, "{")

    monkeypatch.setattr(keep, "replace", spoil)
    assert ckptio.prune(tmp_path, 1) == [] and ckptio.list_steps(tmp_path) == [10, 20, 30]


def test_a_state_file_that_cannot_be_opened_keeps_its_checkpoint(tmp_path, monkeypatch):
    for s in (10, 20, 30, 40):
        ckpt(tmp_path, s)
    real = ckptio.read_state

    def locked(path):
        if Path(path).name == "step-10":
            with ckptio._reading(path, ckptio.STATE_FILE):
                raise PermissionError(13, "locked")
        return real(path)

    monkeypatch.setattr(ckptio, "read_state", locked)
    ckptio.prune(tmp_path, 2)
    assert folders(tmp_path) == [10, 30, 40]  # it takes no place either: 30 is not pushed out
    monkeypatch.undo()
    ckptio.step_dir(tmp_path, 10).joinpath(ckptio.STATE_FILE).write_bytes(b"\0" * 20)  # damaged: as before
    ckptio.prune(tmp_path, 2)
    assert folders(tmp_path) == [30, 40]


def test_a_folder_in_use_stays_whole_and_goes_the_next_time(tmp_path, monkeypatch, caplog):
    for s in (10, 20):
        ckpt(tmp_path, s)

    def refuse(src, dst):
        raise PermissionError(13, "locked")

    monkeypatch.setattr(keep, "replace", refuse)
    assert ckptio.prune(tmp_path, 1) == [] and ckptio.list_steps(tmp_path) == [10, 20]
    assert "not deleted this time" in caplog.text
    monkeypatch.undo()
    ckptio.prune(tmp_path, 1)
    assert folders(tmp_path) == [20]


def test_an_error_while_pruning_is_only_logged(tmp_path, monkeypatch, caplog):
    ckpt(tmp_path, 10), ckpt(tmp_path, 20)

    def boom(*a, **k):
        raise RuntimeError("no such luck")

    monkeypatch.setattr(ckptio.shutil, "rmtree", boom)
    assert ckptio.prune(tmp_path, 1) == [] and "no such luck" in caplog.text
    assert ckptio.list_steps(tmp_path) == [20]  # step-10 was made incomplete first: nobody takes it for a checkpoint


# ------------------------------------------------------------------------------------------------ pin races
def test_a_pin_set_just_before_the_deletion_saves_the_checkpoint(tmp_path, monkeypatch):
    """The trainer has looked at the pins, then the user pins, then the trainer begins to delete."""
    ckpt(tmp_path, 10), ckpt(tmp_path, 20)
    real, done = keep.replace, []

    def pin_first(src, dst):
        if Path(dst).name == ckptio.DELETING and not done:
            done.append(1)
            assert keep.set_pin(tmp_path, 10, True) == {10}
        real(src, dst)

    monkeypatch.setattr(keep, "replace", pin_first)
    assert ckptio.prune(tmp_path, 1) == []
    assert ckptio.list_steps(tmp_path) == [10, 20] and keep.read_pins(tmp_path) == {10}
    assert not (ckptio.step_dir(tmp_path, 10) / ckptio.DELETING).exists()


def test_a_pin_set_after_the_deletion_began_is_refused_and_undone(tmp_path, monkeypatch):
    ckpt(tmp_path, 10), ckpt(tmp_path, 20)
    real, done = keep.is_complete, []

    def complete(job, step):  # set_pin has looked once and is about to write; now the trainer deletes the folder
        answer = real(job, step)
        if not done:
            done.append(1)
            assert ckptio.prune(tmp_path, 1)
        return answer

    monkeypatch.setattr(keep, "is_complete", complete)
    with pytest.raises(keep.PinError, match="not there any more"):
        keep.set_pin(tmp_path, 10, True)
    assert folders(tmp_path) == [20] and keep.read_pins(tmp_path) == set()


def test_a_pinned_checkpoint_whose_deletion_was_cut_short_is_made_whole(tmp_path):
    path = ckpt(tmp_path, 10)
    ckpt(tmp_path, 20)
    keep.set_pin(tmp_path, 10, True)
    (path / ckptio.STATE_FILE).rename(path / ckptio.DELETING)
    ckptio.prune(tmp_path, 1)
    assert ckptio.list_steps(tmp_path) == [10, 20]


def test_pins_and_pruning_at_the_same_time(tmp_path):
    """Threads: whenever set_pin returned, the checkpoint is there and pinned; whenever it refused, there is no pin."""
    for i in range(60):
        job = tmp_path / f"j{i}"
        ckpt(job, 10), ckpt(job, 20)
        start, result = threading.Barrier(2), []

        def pin():
            start.wait()
            try:
                keep.set_pin(job, 10, True)
                result.append(True)
            except keep.PinError:
                result.append(False)

        t = threading.Thread(target=pin)
        t.start()
        start.wait()
        ckptio.prune(job, 1)
        t.join()
        if result == [True]:
            assert ckptio.list_steps(job) == [10, 20] and keep.read_pins(job) == {10}
        else:
            assert keep.read_pins(job) == set()
