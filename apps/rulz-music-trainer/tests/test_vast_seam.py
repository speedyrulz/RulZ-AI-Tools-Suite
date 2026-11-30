"""The seam between the two halves of vast.ai sending (contract amendment 10): the REAL instance-side program
(scripts/vast/rulz_agent.py), piped the way rulz_remote pipes it over ssh (`python - <command>`, the program on stdin,
cwd = the install folder), is looked at by the REAL Fleet (snapshot), asked for a send's `check` dry run, and told to
`start`. Only ssh is replaced, by a local stand-in with the same `agent(...)` call, and the trainer is a stub package
in the temporary install (`rulzmusic/train.py`: answers `--check`, ends at once otherwise). No instance, no GPU.

The one change to the piped program: `venv_python()` returns the interpreter running this test instead of
`venv/bin/python`, which cannot exist on Windows."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import music_identity  # noqa: E402,F401
import rulz_fleet  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_fleet import Fleet  # noqa: E402

VENV_LINE = b'return Path("venv") / "bin" / "python"'

STUB_TRAIN = '''"""Stand-in for rulzmusic.train: --check answers with the one JSON line, a run ends at once."""
import json
import sys
from pathlib import Path

import yaml

path = Path(sys.argv[1])
cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
if "--check" in sys.argv:
    job = Path(cfg["output_dir"]).name
    print(json.dumps({"ok": True, "job": job, "family": cfg["family"], "name": job, "steps": 10,
                      "dataset": cfg["dataset"], "output_dir": cfg["output_dir"], "files": 1, "arch": "stub"}))
else:
    out = Path(sys.argv[sys.argv.index("--job-dir") + 1])
    (out / "status.json").write_text(json.dumps({"version": 1, "job": out.name, "state": "done", "step": 10,
                                                 "steps": 10, "started": 1.0, "updated": 2.0}), encoding="utf-8")
'''


class LocalRemote:
    """What rulz_remote.Remote does over ssh, on this computer: `python - <command>` with the program on stdin, in
    the install folder (cwd), the config written into the program's slot as Remote.agent does."""

    def __init__(self, root: Path):
        self.root = root
        self.conn = {"id": 1, "host": "h", "port": 1}
        self.calls: list[tuple] = []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args)
        program = remote.agent_program(config)
        assert program.count(VENV_LINE) == 1
        program = program.replace(VENV_LINE, b"return Path(os.environ['SEAM_PYTHON'])")
        env = dict(os.environ, PYTHONUTF8="1", SEAM_PYTHON=sys.executable)
        env.pop("PYTHONPATH", None)  # the stub trainer in the install folder is the only rulzmusic
        return subprocess.run([sys.executable, "-", *args], input=program, capture_output=True, cwd=str(self.root),
                              env=env, timeout=60)

    def run(self, shell, data=None, in_folder=True, retry=True, timeout=None):
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    def agent_json(self, *args):
        done = self.agent(*args)
        if done.returncode != 0:
            raise SystemExit(done.stderr.decode("utf-8", "replace") or "failed")
        return json.loads(done.stdout)


@pytest.fixture
def seam(tmp_path):
    root = tmp_path / "install"
    (root / "output").mkdir(parents=True)
    (root / "rulzmusic").mkdir()
    (root / "rulzmusic" / "__init__.py").write_text('__version__ = "0.8.0"\n', encoding="utf-8")
    (root / "rulzmusic" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    (root / "scripts" / "vast").mkdir(parents=True)  # the piped agent finds music_identity here, as on an instance
    (root / "scripts" / "vast" / "music_identity.py").write_bytes((REPO / "scripts" / "vast" / "music_identity.py")
                                                                  .read_bytes())
    (root / "datasets" / "ds").mkdir(parents=True)
    (root / "datasets" / "ds" / "a.wav").write_bytes(b"w")
    rem = LocalRemote(root)
    listed = [{"id": 1, "actual_status": "running", "gpu_name": "RTX 5090", "dph_total": 0.9,
               "extra_env": [["RULZMUSIC_REPO", "x"]], "image_uuid": "vastai/pytorch"}]
    fleet = Fleet(home=tmp_path / "fleet", connect=lambda inst: rem, list_instances=lambda: listed,
                  fetch=lambda *a, **k: None, send=lambda *a, **k: None)
    fleet.discover()
    return SimpleNamespace(root=root, remote=rem, fleet=fleet, folder=tmp_path / "local_run")


def make_entry(seam, job="seamrun", entry_id="e-seam-1"):
    config = {"family": "acestep15", "dataset": "datasets/ds", "output_dir": f"output/{job}", "name": job,
              "model": {"variant": "base"}, "train": {"steps": 10}}
    return seam.fleet.plan(job, config, instance=1, push=[], entry_id=entry_id, send=entry_id,
                           folder=str(seam.folder))[0]


def test_the_real_agent_the_real_fleet_check_start_refusal_and_found_there(seam):
    # 1. the Fleet's look: the real agent's snapshot parses, in the shape the Fleet reads
    snap = seam.fleet.poll({"id": 1})
    assert snap["ok"] is True and snap["instance"] == 1 and snap["jobs"] == []
    assert snap["job_running"] is False

    # 2. a send's `check` step: the dry run says ok, and starts nothing
    entry = make_entry(seam)
    plans = rulz_fleet.check_entries(seam.fleet, [entry])
    assert plans and plans[0]["ok"] is True and plans[0]["arch"] == "stub" and plans[0]["steps"] == 10
    assert not (seam.root / "output" / "seamrun").exists()

    # 3. the start: remote_entry.json with the entry id, written before the trainer runs
    done = seam.remote.agent(*seam.fleet.start_args(entry), config=rulz_fleet.config_bytes(entry["config"]))
    if sys.platform == "win32" and done.returncode != 0 and b"Could not start the trainer" in done.stderr:
        pytest.skip(f"the agent cannot detach the trainer here: {done.stderr.decode(errors='replace')[-200:]}")
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    reply = json.loads(done.stdout)
    assert reply["state"] == "running" and reply["id"] == "e-seam-1"
    marker = json.loads((seam.root / "output" / "seamrun" / "remote_entry.json").read_text(encoding="utf-8"))
    assert marker["entry"] == "e-seam-1"

    # 4. the same entry again: refused, nothing second is started
    again = seam.remote.agent(*seam.fleet.start_args(entry), config=rulz_fleet.config_bytes(entry["config"]))
    assert again.returncode == 1 and b"already has a run" in again.stderr

    # 5. the Fleet finds the entry in the next look (the trainer may already have ended: "done" is as good)
    snap = seam.fleet.poll({"id": 1})
    lines = [j for j in snap["jobs"] if j.get("entry") == "e-seam-1"]
    assert lines and lines[0]["job"] == "seamrun"
    assert Fleet.found_there(snap, "seamrun", entry="e-seam-1") in ("running", "done")
    assert Fleet.found_there(snap, "seamrun", entry="another-entry") == ""
