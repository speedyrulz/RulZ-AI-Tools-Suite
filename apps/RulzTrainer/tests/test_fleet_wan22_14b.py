"""Wan 2.2 A14B saves its LoRAs as <stem>_high_noise.safetensors + <stem>_low_noise.safetensors. Fleet, the remote
puller and the destroy gate never name a LoRA file: the agent lists a run's files (rulz_agent.py `files`), the puller
copies what the listing names, and the check before a destroy compares the whole tree listing with what is here. These
tests pin that: a pair is listed and pulled whole by every kind, a run with a pair is finished and pulled like any run,
one half missing here keeps the destroy waiting, and a one-file (legacy) run is as before. No ssh, no GPU."""
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_remote as remote  # noqa: E402
import rulz_send as send_module  # noqa: E402

from rulztrainer import ckptnames  # noqa: E402
from test_vast_fleet import Machine, World, make_job  # noqa: E402

PAIR = ("{job}_best_high_noise.safetensors", "{job}_best_low_noise.safetensors",
        "{job}_000010_high_noise.safetensors", "{job}_000010_low_noise.safetensors",
        "{job}_high_noise.safetensors", "{job}_low_noise.safetensors")


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "webui_running", lambda: True)
    (tmp_path / "output").mkdir()
    (tmp_path / "datasets" / "set").mkdir(parents=True)
    return tmp_path


def save(job_dir: Path, names, job: str, size=5) -> None:
    for name in names:
        (job_dir / name.format(job=job)).write_bytes(b"x" * size)


def agent_listing(*argv) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert agent.main(list(argv)) == 0
    return json.loads(out.getvalue())


def names_of(listing) -> list[str]:
    return sorted(Path(f["path"]).name for f in listing["files"])


# ---------------------------------------------------------------- what the agent lists, kind by kind


def test_every_kind_lists_both_files_of_an_expert_pair(install):
    d = make_job("a14", done=True)
    save(d, PAIR, "a14")
    best = names_of(agent_listing("files", "a14", "--what", "best"))
    assert best == ["a14_best_high_noise.safetensors", "a14_best_low_noise.safetensors"]
    every = [n for n in names_of(agent_listing("files", "a14", "--what", "loras")) if n.endswith(".safetensors")]
    assert every == sorted(n.format(job="a14") for n in PAIR)
    tree = names_of(agent_listing("files", "a14", "--what", "tree"))
    assert all(n.format(job="a14") in tree for n in PAIR)  # (what the destroy gate compares)
    one_step = names_of(agent_listing("files", "a14", "--what", "loras", "--step", "10"))
    assert one_step == ["a14_000010_high_noise.safetensors", "a14_000010_low_noise.safetensors"]


def test_a_one_expert_run_lists_its_own_file_and_a_legacy_run_is_unchanged(install):
    low = make_job("lowonly", done=True)
    save(low, ["{job}_best_low_noise.safetensors", "{job}_low_noise.safetensors"], "lowonly")
    assert names_of(agent_listing("files", "lowonly", "--what", "best")) == ["lowonly_best_low_noise.safetensors"]
    old = make_job("legacy", done=True)
    save(old, ["{job}.safetensors", "{job}_best.safetensors", "{job}_best_face.safetensors", "{job}_000010.safetensors"],
         "legacy")
    assert names_of(agent_listing("files", "legacy", "--what", "best")) == ["legacy_best.safetensors"]
    assert names_of(agent_listing("files", "legacy", "--what", "loras")) == sorted(
        ["legacy.safetensors", "legacy_best.safetensors", "legacy_best_face.safetensors", "legacy_000010.safetensors"])


# ---------------------------------------------------------------- the destroy gate and the puller


def tree(job: str, names, size=5) -> dict:
    return {"base": "/out", "files": [{"path": f"{job}/{n.format(job=job)}", "size": size, "mtime": 1} for n in names]}


def test_the_destroy_gate_waits_for_the_missing_half_of_a_pair(tmp_path):
    listing = tree("a14", PAIR)
    (tmp_path / "a14").mkdir()
    # nothing here: every file is missing
    assert len(send_module.tree_missing(listing, tmp_path)) == 6
    # one half of each checkpoint here, the other not: the gate still holds
    for n in PAIR[::2]:
        (tmp_path / "a14" / n.format(job="a14")).write_bytes(b"x" * 5)
    assert sorted(send_module.tree_missing(listing, tmp_path)) == sorted(f"a14/{n.format(job='a14')}" for n in PAIR[1::2])
    # a half of the wrong size (cut off in the copy) is missing too
    (tmp_path / "a14" / PAIR[1].format(job="a14")).write_bytes(b"xx")
    assert f"a14/{PAIR[1].format(job='a14')}" in send_module.tree_missing(listing, tmp_path)
    for n in PAIR:
        (tmp_path / "a14" / n.format(job="a14")).write_bytes(b"x" * 5)
    assert send_module.tree_missing(listing, tmp_path) == []  # both halves of every checkpoint: the gate opens


def test_the_puller_fetches_the_half_that_is_not_here_and_a_legacy_file_as_before(tmp_path):
    listing = tree("a14", PAIR[:2])
    (tmp_path / "a14").mkdir()
    (tmp_path / "a14" / PAIR[0].format(job="a14")).write_bytes(b"x" * 5)
    import os

    os.utime(tmp_path / "a14" / PAIR[0].format(job="a14"), (1, 1))
    todo = remote.pull_plan(listing["files"], tmp_path)
    assert [Path(f["path"]).name for f in todo] == ["a14_best_low_noise.safetensors"]
    legacy = tree("old", ["{job}.safetensors", "{job}_best.safetensors"])
    assert [Path(f["path"]).name for f in remote.pull_plan(legacy["files"], tmp_path)] == \
        ["old.safetensors", "old_best.safetensors"]


# ---------------------------------------------------------------- a Fleet run with a pair


class PairMachine(Machine):
    """An instance whose agent answers `files` with the real agent's listing of a job folder that holds the files."""

    def __init__(self, iid, job_dir_of):
        super().__init__(iid)
        self.job_dir_of = job_dir_of

    def answer(self, args, config):
        if args[0] == "files":
            self.calls.append(tuple(args))
            kinds = [args[i + 1] for i, a in enumerate(args) if a == "--what"]
            d = self.job_dir_of(args[1])
            wanted = set(kinds)
            files = []
            for p in sorted(d.glob("*.safetensors")):
                stem = ckptnames.split_expert(p.stem)[0]
                if wanted & {"loras", "all", "tree"} or ("best" in wanted and stem.endswith("_best")):
                    files.append({"path": f"{d.name}/{p.name}", "size": p.stat().st_size, "mtime": 1})
            return 0, {"base": str(d.parent), "files": files}, b""
        return super().answer(args, config)


def test_a_run_that_saved_a_pair_finishes_and_both_files_are_pulled(tmp_path):
    out = tmp_path / "instance" / "a14"
    out.mkdir(parents=True)
    save(out, PAIR, "a14")
    world = World(tmp_path, 1)
    world.machines["1"] = PairMachine(1, lambda name: out)
    world.fleet.set_download({"best": "end", "loras": "end"})
    machine = world.machines["1"]
    machine.run("a14")
    world.tick()
    machine.finish()
    world.tick()
    rec = world.fleet.find_run("a14")
    assert rec["state"] == "done" and rec["pulled_final"] and not rec["final_pull"]
    pulled = sorted({Path(n).name for _, files in world.fetched for n in files})
    assert pulled == sorted(n.format(job="a14") for n in PAIR)  # both halves of every checkpoint, once each
    assert {"best", "loras"} <= set(rec["downloaded"])


def test_a_legacy_run_finishes_and_is_pulled_as_before(tmp_path):
    out = tmp_path / "instance" / "old"
    out.mkdir(parents=True)
    save(out, ["{job}.safetensors", "{job}_best.safetensors"], "old")
    world = World(tmp_path, 1)
    world.machines["1"] = PairMachine(1, lambda name: out)
    world.fleet.set_download({"best": "end", "loras": "end"})
    machine = world.machines["1"]
    machine.run("old")
    world.tick()
    machine.finish()
    world.tick()
    rec = world.fleet.find_run("old")
    assert rec["state"] == "done" and rec["pulled_final"]
    assert sorted({Path(n).name for _, files in world.fetched for n in files}) == ["old.safetensors", "old_best.safetensors"]
