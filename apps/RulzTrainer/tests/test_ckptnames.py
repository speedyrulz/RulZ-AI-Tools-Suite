from pathlib import Path

from rulztrainer import ckptnames as C
from rulztrainer.trainer import prune_checkpoints


def touch(folder: Path, *names):
    for n in names:
        (folder / n).write_bytes(b"x")


def stamped(path: Path, pair_id: str, step: str):
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(path), metadata={C.PAIR_ID_KEY: pair_id, C.PAIR_STEP_KEY: step})


def test_parse_single_and_expert_files():
    c = C.parse("job_000200.safetensors", "job")
    assert (c.kind, c.step, c.expert, c.stem) == ("step", 200, None, "job_000200")
    c = C.parse("job_000200_high_noise.safetensors", "job")
    assert (c.kind, c.step, c.expert, c.stem) == ("step", 200, "high", "job_000200")
    c = C.parse("job_000200_r32_low_noise.safetensors", "job")
    assert (c.kind, c.step, c.rank, c.expert) == ("step", 200, 32, "low")
    assert C.parse("job_low_noise.safetensors", "job").kind == "final"
    assert C.parse("job.safetensors", "job").kind == "final"
    for kind in ("best", "best_face", "best_body", "holdout_best"):
        c = C.parse(f"job_{kind}_high_noise.safetensors", "job")
        assert (c.kind, c.expert) == (kind, "high")
        assert C.parse(f"job_{kind}.safetensors").kind == kind
    assert C.parse("other_000100.safetensors", "job") is None
    assert C.parse("job_racer_000100.safetensors", "job").kind == "other"
    assert C.parse("job.txt", "job") is None
    assert C.parse("x_000100_high_noise.safetensors").step == 100


def test_files_group_and_complete(tmp_path):
    base = tmp_path / "job_best.safetensors"
    assert C.checkpoint_files(base) == [base]
    assert [p.name for p in C.checkpoint_files(base, ("high", "low"))] == ["job_best_high_noise.safetensors",
                                                                          "job_best_low_noise.safetensors"]
    assert C.existing(base) == [] and C.first_existing(base) is None
    stamped(tmp_path / "job_best_low_noise.safetensors", "a", "40")
    assert [p.name for p in C.existing(base)] == ["job_best_low_noise.safetensors"]
    assert not C.complete(base) and C.complete(base, ("low",)) and not C.complete(base, ("high", "low"))
    stamped(tmp_path / "job_best_high_noise.safetensors", "b", "50")  # another save's file beside it
    assert not C.complete(base) and "different saves" in C.pair_problem(C.existing(base))
    assert C.checkpoint_metadata(base, ("high", "low")) is None
    stamped(tmp_path / "job_best_high_noise.safetensors", "a", "40")
    assert C.complete(base) and C.complete(base, ("high", "low"))
    assert C.first_existing(base).name == "job_best_high_noise.safetensors"
    assert C.checkpoint_metadata(base, ("high", "low"))["rz_pair_step"] == "40"
    touch(tmp_path, "job_best_high_noise.safetensors")  # unreadable
    assert not C.complete(base)
    groups = C.group(sorted(tmp_path.iterdir()))
    assert list(groups) == [str(tmp_path / "job_best")]
    assert set(groups[str(tmp_path / "job_best")]) == {"high", "low"}
    assert C.is_named("x/job_best_low_noise.safetensors", "job_best.safetensors")
    assert C.is_named("job_best.safetensors", "job_best.safetensors")
    assert not C.is_named("job_best_face.safetensors", "job_best.safetensors")


def test_prune_treats_an_expert_pair_as_one_checkpoint(tmp_path):
    names = [f"job_{s:06d}{e}.safetensors" for s in (100, 200, 300) for e in ("_high_noise", "_low_noise")]
    touch(tmp_path, *names, "job_best_high_noise.safetensors", "job_high_noise.safetensors")
    gone = prune_checkpoints(tmp_path, "job", keep=2)
    assert sorted(p.name for p in gone) == ["job_000100_high_noise.safetensors", "job_000100_low_noise.safetensors"]
    left = sorted(p.name for p in tmp_path.iterdir())
    assert "job_000200_low_noise.safetensors" in left and "job_best_high_noise.safetensors" in left
    assert C.step_checkpoints(tmp_path, "job").keys() == {200, 300}


def test_prune_single_files_unchanged(tmp_path):
    touch(tmp_path, "job_000100.safetensors", "job_000100_r32.safetensors", "job_000200.safetensors",
          "job_000300.safetensors", "job.safetensors", "job_best.safetensors")
    gone = prune_checkpoints(tmp_path, "job", keep=2)
    assert sorted(p.name for p in gone) == ["job_000100.safetensors", "job_000100_r32.safetensors"]
    gone = prune_checkpoints(tmp_path, "job", keep=1, up_to=200)
    assert [p.name for p in gone] == []  # (only 200 counts up to step 200: one checkpoint, kept)
