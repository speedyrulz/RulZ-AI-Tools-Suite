"""Keep newest N for a finished run (rulztrainer/trim.py)."""
from __future__ import annotations

from rulztrainer.trim import TRIM_PREFIX, trim_checkpoints


def make_job(root, steps=(100, 200, 300, 400, 500), name="job"):
    d = root / name
    d.mkdir()
    for s in steps:
        (d / f"{name}_{s:06d}.safetensors").write_bytes(b"x" * 10)
    for extra in (f"{name}.safetensors", f"{name}_best.safetensors", f"{name}_best_face.safetensors",
                  f"{name}_best_body.safetensors", f"{name}_holdout_best.safetensors", f"{name}_winner.yaml",
                  "status.json", f"{name}_finetune.safetensors"):
        (d / extra).write_bytes(b"y" * 3)
    (d / "state_000300").mkdir()
    (d / "state_000300" / f"{name}_000100.safetensors").write_bytes(b"z")  # inside a state folder: never touched
    return d


def names(d):
    return sorted(p.name for p in d.iterdir() if p.is_file())


def test_dry_run_moves_nothing_and_picks_the_newest_n(tmp_path):
    d = make_job(tmp_path)
    before = names(d)
    plan = trim_checkpoints(d, 2)  # dry_run is the default
    assert names(d) == before and not plan.moved and not list(d.glob(TRIM_PREFIX + "*"))
    assert [p.name for p in plan.move] == [f"job_{s:06d}.safetensors" for s in (100, 200, 300)]
    assert plan.kept_steps == {"job": [400, 500]} and plan.count == 3 and plan.bytes == 30
    assert plan.target is not None and plan.target.name.startswith(TRIM_PREFIX)


def test_trim_moves_old_steps_and_keeps_final_best_and_state(tmp_path):
    d = make_job(tmp_path)
    plan = trim_checkpoints(d, 2, dry_run=False)
    assert plan.moved and plan.count == 3
    left = names(d)
    for kept in ("job.safetensors", "job_best.safetensors", "job_best_face.safetensors", "job_best_body.safetensors",
                 "job_holdout_best.safetensors", "job_winner.yaml", "status.json", "job_finetune.safetensors",
                 "job_000400.safetensors", "job_000500.safetensors"):
        assert kept in left
    assert not any(n in left for n in ("job_000100.safetensors", "job_000200.safetensors", "job_000300.safetensors"))
    assert (d / "state_000300" / "job_000100.safetensors").exists()
    assert sorted(p.name for p in plan.target.iterdir()) == [f"job_{s:06d}.safetensors" for s in (100, 200, 300)]


def test_extra_ranks_and_expert_pairs_go_together_and_sets_count_separately(tmp_path):
    d = make_job(tmp_path, steps=(100, 200, 300))
    for s in (100, 200, 300):
        (d / f"job_{s:06d}_r128.safetensors").write_bytes(b"r")
    for s in (100, 200):
        (d / f"job_lora16_{s:06d}_high_noise.safetensors").write_bytes(b"h")
        (d / f"job_lora16_{s:06d}_low_noise.safetensors").write_bytes(b"l")
    plan = trim_checkpoints(d, 1, dry_run=False)
    assert sorted(p.name for p in plan.move) == sorted([
        "job_000100.safetensors", "job_000100_r128.safetensors", "job_000200.safetensors", "job_000200_r128.safetensors",
        "job_lora16_000100_high_noise.safetensors", "job_lora16_000100_low_noise.safetensors"])
    assert "job_lora16_000200_high_noise.safetensors" in names(d) and "job_000300_r128.safetensors" in names(d)


def test_refuses_a_running_or_queued_job_and_bad_numbers(tmp_path):
    d = make_job(tmp_path)
    before = names(d)
    for busy in ({"job"}, ["JOB"] if __import__("os").name == "nt" else ["job"]):
        plan = trim_checkpoints(d, 2, busy=busy, dry_run=False)
        assert plan.refused and "running" in plan.refused and not plan.move
    assert trim_checkpoints(d, 0, dry_run=False).refused
    assert trim_checkpoints(tmp_path / "nope", 2, dry_run=False).refused
    assert names(d) == before and not list(d.glob(TRIM_PREFIX + "*"))
    assert not trim_checkpoints(d, 2, busy={"another_job"}).refused  # other names do not block


def test_nothing_to_move_when_there_are_n_or_fewer(tmp_path):
    d = make_job(tmp_path, steps=(100, 200))
    plan = trim_checkpoints(d, 2, dry_run=False)
    assert not plan.move and plan.target is None and not list(d.glob(TRIM_PREFIX + "*"))
    assert "Nothing to move" in plan.summary()


def test_a_second_trim_works_and_leaves_the_first_trimmed_folder_alone(tmp_path):
    d = make_job(tmp_path)
    first = trim_checkpoints(d, 4, dry_run=False, now=1_700_000_000)
    assert [p.name for p in first.move] == ["job_000100.safetensors"]
    second = trim_checkpoints(d, 2, dry_run=False, now=1_700_000_000)  # the same second: another folder
    assert [p.name for p in second.move] == ["job_000200.safetensors", "job_000300.safetensors"]
    assert second.target != first.target and first.target.is_dir() and second.target.is_dir()
    assert sorted(p.name for p in first.target.iterdir()) == ["job_000100.safetensors"]  # untouched by the second
    assert [n for n in names(d) if n.startswith("job_0")] == ["job_000400.safetensors", "job_000500.safetensors"]


def test_a_job_named_like_a_step_keeps_its_final_file(tmp_path):
    d = make_job(tmp_path, steps=(100, 200, 300), name="portrait_000001")
    plan = trim_checkpoints(d, 1)
    moved = [p.name for p in plan.move]
    assert "portrait_000001.safetensors" not in moved
    assert moved == ["portrait_000001_000100.safetensors", "portrait_000001_000200.safetensors"]
