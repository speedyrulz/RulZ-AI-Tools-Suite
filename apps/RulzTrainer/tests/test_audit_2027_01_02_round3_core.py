"""Third round of the audit of 2027-01-02: linked shards, the captions' word on a joined trigger, the sweeps' and the
region watch's files after a resume from an older step, and the older silence file of MiniMax H3."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from test_audit_2027_01_02_leftovers import RULES, STEER, _trained  # noqa: E402
from test_regionsweep import Toy, _probes  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from rulztrainer import isolation  # noqa: E402
from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer import regionwatch as RW  # noqa: E402
from rulztrainer.moss import loading as moss_loading  # noqa: E402

# ---------------------------------------------------------------- shard names


def _linked(tmp_path):
    """A model folder as the Hugging Face cache keeps it: every file is a link to ../../blobs."""
    (tmp_path / "blobs").mkdir()
    folder = tmp_path / "snapshots" / "abc" / "transformer"
    folder.mkdir(parents=True)
    save_file({"x.weight": torch.ones(2, 2)}, str(tmp_path / "blobs" / "b1"))
    try:
        os.symlink(tmp_path / "blobs" / "b1", folder / "m-00001-of-00001.safetensors")
    except OSError:
        pytest.skip("no links on this system")
    (folder / "m.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x.weight": "m-00001-of-00001.safetensors"}}), encoding="utf-8")
    return folder


def test_a_folder_of_linked_shards_loads(tmp_path):
    from rulztrainer.h3 import loading as HL
    from rulztrainer.ideogram4 import loading as IL

    folder = _linked(tmp_path)
    assert list(moss_loading._read_sharded(folder, "m")) == ["x.weight"]
    reader, _ = HL._shard_reader(folder, "m", torch.bfloat16, lambda d: d)
    assert [k for k, _ in reader(lambda k: True)] == ["x.weight"]
    assert [p.name for p in IL._component_files(folder, "m")] == ["m-00001-of-00001.safetensors"]


@pytest.mark.parametrize("name", [
    "../x.safetensors", "..\\x.safetensors", "sub/../../x.safetensors", "sub\\..\\..\\x.safetensors", "/etc/x",
    "\\x.safetensors", "\\\\host\\share\\x", "C:\\x.safetensors", "C:/x.safetensors", "C:x.safetensors"])
def test_a_shard_name_that_leaves_the_folder_is_refused_on_every_system(tmp_path, name):
    with pytest.raises(ValueError, match="outside this folder"):
        moss_loading.shard_path(tmp_path, name)


def test_a_way_back_through_a_linked_folder_never_reads_a_file_elsewhere(tmp_path):
    """Linux follows the link first, so "sub/.." is elsewhere and refused. Windows takes "sub/.." away as text: the name
    is a file of this folder."""
    folder, other = tmp_path / "model", tmp_path / "other" / "deep"
    folder.mkdir()
    other.mkdir(parents=True)
    try:
        os.symlink(other, folder / "sub", target_is_directory=True)
    except OSError:
        pytest.skip("no links on this system")
    (folder / "x.safetensors").write_text("own")
    (other.parent / "x.safetensors").write_text("elsewhere")
    if os.name == "nt":
        assert moss_loading.shard_path(folder, "sub/../x.safetensors").read_text() == "own"
        return
    with pytest.raises(ValueError, match="outside this folder"):
        moss_loading.shard_path(folder, "sub/../x.safetensors")


# ---------------------------------------------------------------- what the captions say of a joined trigger


@pytest.mark.parametrize("odd", ["gweltman, a coffee and a dog beside him", "gweltman, a selfie with a woman",
                                 "gweltman, a woman in red"])
def test_one_odd_caption_does_not_change_the_trained_word(odd):
    for plain in (["gweltman sitting at a table"] * 29, ["gweltman at a cafe"] * 3):
        assert isolation.resolve_subject("d", "gweltman", plain + [odd]).fused == "gweltman"


def test_a_class_word_that_is_not_the_subject_is_no_evidence():
    for caption in ("gweltman, a coffee and a dog beside him", "gweltman, a selfie with a woman"):
        assert isolation.resolve_subject("d", "gweltman", [caption] * 5).fused == "gweltman"


def test_many_captions_that_name_another_class_still_change_it():
    plain, said = ["emmaroman at a cafe"] * 15, ["emmaroman, a young woman in a red dress"] * 15
    assert isolation.resolve_subject("d", "emmaroman", plain + said).fused == "emmaromanwoman"
    assert isolation.resolve_subject("d", "emmaroman", said + ["emmaroman, a man"] * 2).fused == "emmaromanwoman"


# ---------------------------------------------------------------- a resume from an older step


def _sweeper(tmp_path, **kw):
    return RS.RegionSweep(tmp_path, _probes(1, 1), every=50, patience=2, **kw)


def _steps(path):
    return [json.loads(line)["step"] for line in path.read_text(encoding="utf-8").splitlines()]


def _flat(sweep, *steps):
    """Sweeps that never get better after the second one."""
    for step in steps:
        model = Toy()
        with torch.no_grad():
            model.gain[:, 4:6] = 0.1 if step else 0.0
        row = sweep.run(step, step / 50, model, "cpu")
    return row


@pytest.mark.parametrize("resume_step,since", [(125, 0), (120, 0), (110, 1)])
def test_a_patience_begun_again_before_the_resumed_step_stays_so(tmp_path, resume_step, since):
    sweep = _sweeper(tmp_path, stages=True)
    _flat(sweep, 0, 50, 100)
    sweep.count_after = 120
    sweep.restart_patience()
    _flat(sweep, 150, 200)
    again = _sweeper(tmp_path, stages=True, resume=True, resume_step=resume_step)
    assert (again.since_best, again.stage_since) == (since, since)
    assert _flat(again, 150)["stop"] is bool(since)
    if not since:  # the switch is still known after the next resume
        assert _sweeper(tmp_path, resume=True, resume_step=125).since_best == 0


def test_the_trainer_tells_the_sweep_when_the_last_timestep_type_began(tmp_path):
    import test_lookahead_stages as LS

    sweep = _sweeper(tmp_path)
    _flat(sweep, 0, 50, 100)
    tr = LS._trainer(LS._chain(keel_lookahead_holdout=True), "holdout", sweep, None)
    for step in (110, 120):  # (its two switches)
        tr.la_now = step
        tr._ts_switch(LS.FakeOpt([]))
    _flat(sweep, 150, 200)
    assert _sweeper(tmp_path, resume=True, resume_step=125).since_best == 0


def test_the_sweep_file_forgets_the_thrown_away_stretch(tmp_path):
    from rulztrainer import runreport

    _flat(_sweeper(tmp_path), 0, 50, 100, 150, 200)
    log = tmp_path / RS.LOG_FILE
    again = _sweeper(tmp_path, resume=True, resume_step=125)
    assert _steps(log) == [0, 50, 100, 150, 200]  # (nothing is swept yet: another state can still be resumed)
    _flat(again, 160)
    assert _steps(log) == [0, 50, 100, 160]
    _flat(again, 210)
    assert _steps(log) == [0, 50, 100, 160, 210]
    assert [r["step"] for r in runreport.load(tmp_path).sweeps] == [50, 100, 160, 210]


def test_the_sweep_file_starts_again_when_every_sweep_is_later(tmp_path):
    _flat(_sweeper(tmp_path), 100, 150)
    _flat(_sweeper(tmp_path, resume=True, resume_step=60), 60)
    assert _steps(tmp_path / RS.LOG_FILE) == [60]


def test_the_watch_file_forgets_the_thrown_away_stretch(tmp_path):
    _watch_, items, then = _trained(tmp_path)
    log, steps = tmp_path / RW.LOG_FILE, sorted(then)
    assert _steps(log) == steps
    again = RW.RegionWatch(items, tmp_path, resume=True, steer={**STEER, **RULES}, resume_step=steps[2])
    assert _steps(log) == steps
    again.end_epoch(steps[2] + 1)
    assert _steps(log) == steps[:3] + [steps[2] + 1]


# ---------------------------------------------------------------- MiniMax H3's older silence file


def test_a_sampling_model_uses_the_older_long_silence(tmp_path, monkeypatch):
    import test_h3 as T
    from rulztrainer.h3 import loading as HL

    model, _ = T.pair(4)
    monkeypatch.setattr(HL.hsf, "load_transformer_file", lambda *a: model)
    path = tmp_path / "m.safetensors"
    path.write_bytes(b"")
    name = HL.SILENCE_FILE.replace(".safetensors", "_{}.safetensors")
    save_file({"silence": torch.zeros(4, 32)}, str(tmp_path / HL.SILENCE_FILE))
    old, new = torch.randn(2, 600, 32), torch.randn(2, HL.LONG_SILENCE_FRAMES, 32)
    save_file({"silence": old.reshape(-1, 32)}, str(tmp_path / name.format(600)))
    HL.load_any_transformer(str(path), "cpu", models_dir=str(tmp_path))
    assert torch.equal(model._clip_silence(600), old.reshape(-1, 32))
    assert torch.equal(model._clip_silence(603), torch.zeros(1206, 32))  # (too short for the longest clip)
    save_file({"silence": new.reshape(-1, 32)}, str(tmp_path / name.format(HL.LONG_SILENCE_FRAMES)))
    HL.load_any_transformer(str(path), "cpu", models_dir=str(tmp_path))
    assert torch.equal(model.audio_silence_long, new)
