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


# ---------------------------------------------------------------- 0.9.0: a whole race over the same seam (amendment 7)

STUB_RACE = '''"""Stand-in for rulzmusic.race: --make writes race.json and the run folders for the given names; the runner marks
the runs done one by one but keeps the race going until a STOP file is in the race folder (then: stopped)."""
import json
import sys
import time
from pathlib import Path

if sys.argv[1:2] == ["--make"]:
    req = json.loads(sys.stdin.read())
    root, name = Path(req["output_root"]), req["name"]
    runs = req.get("runs") or [f"{name}-{req['setting']}-{v}" for v in req["values"]]
    if req.get("dry_run"):
        print(json.dumps({"race": name, "runs": runs}))
        sys.exit(0)
    race = root / name
    race.mkdir(parents=True, exist_ok=True)
    rows = []
    for run, value in zip(runs, req["values"]):
        (root / run).mkdir(parents=True, exist_ok=True)
        (root / run / "config.yaml").write_text("name: " + run + "\\n", encoding="utf-8")
        rows.append({"name": run, "value": value, "job_dir": str(root / run), "state": "pending",
                     "pid": None, "create_time": None})
    (race / "race.json").write_text(json.dumps({"version": 1, "name": name, "setting": req["setting"],
                                                "values": req["values"], "runs": rows, "state": "pending"}),
                                    encoding="utf-8")
    print(json.dumps({"race": name, "runs": runs}))
    sys.exit(0)

race = Path(sys.argv[1])
data = json.loads((race / "race.json").read_text(encoding="utf-8"))
data["state"] = "running"
for row in data["runs"]:
    run = Path(row["job_dir"])
    (run / "status.json").write_text(json.dumps({"version": 1, "job": run.name, "state": "done", "step": 10,
                                                 "steps": 10, "started": 1.0, "updated": 2.0}), encoding="utf-8")
    row["state"] = "done"
data["runs"][-1]["state"] = "running"  # the last run "trains" until STOP
(race / "race.json").write_text(json.dumps(data), encoding="utf-8")
deadline = time.time() + 40
while time.time() < deadline and not (race / "STOP").exists():
    time.sleep(0.2)
data["runs"][-1]["state"] = "stopped" if (race / "STOP").exists() else "done"
data["state"] = "stopped" if (race / "STOP").exists() else "done"
(race / "race.json").write_text(json.dumps(data), encoding="utf-8")
'''


def test_the_real_agent_the_real_fleet_a_whole_race_check_start_snapshot_and_stop(seam, tmp_path):
    (seam.root / "rulzmusic" / "race.py").write_text(STUB_RACE, encoding="utf-8")
    out = tmp_path / "pc_output"
    base = {"family": "acestep15", "dataset": "datasets/ds", "output_dir": "output/seamrace", "name": "seamrace",
            "model": {"variant": "base", "rank": 8}, "train": {"steps": 10}, "probes": {"held_out": []}}
    spec = {"name": "seamrace", "setting": "rank", "values": [8, 16],
            "runs": [{"name": "seamrace-rank-8", "config": dict(base, name="seamrace-rank-8")},
                     {"name": "seamrace-rank-16", "config": dict(base, name="seamrace-rank-16")}]}
    entries = seam.fleet.plan("seamrace", base, instance=1, push=[], race=spec, output_root=out)
    assert len(entries) == 1 and entries[0]["kind"] == "race"
    entry = entries[0]
    assert entry["race"]["runs"] == ["seamrace-rank-8", "seamrace-rank-16"]

    # 1. the check: the real agent's `start --race --dry-run` with the request in the SENT_CONFIG slot
    plans = rulz_fleet.check_entries(seam.fleet, [entry])
    assert plans and plans[0].get("ok") is not False, plans
    assert not (seam.root / "output" / "seamrace").exists()  # a dry run writes nothing

    # 2. the start: the request travels in the slot (never stdin), names checked, remote_entry.json first
    payload = seam.fleet.start_input(entry, entry["config"])
    done = seam.remote.agent(*seam.fleet.start_args(entry), config=payload)
    if sys.platform == "win32" and done.returncode != 0 and b"Could not start" in done.stderr:
        pytest.skip(f"the agent cannot detach the runner here: {done.stderr.decode(errors='replace')[-200:]}")
    assert done.returncode == 0, (done.stdout + done.stderr).decode(errors="replace")
    reply = json.loads(done.stdout)
    assert reply["race"] == "seamrace" and reply["runs"] == ["seamrace-rank-8", "seamrace-rank-16"]
    marker = json.loads((seam.root / "output" / "seamrace" / "remote_entry.json").read_text(encoding="utf-8"))
    assert marker["entry"] == entry["id"]

    # 3. the same entry again is refused (never two runners)
    again = seam.remote.agent(*seam.fleet.start_args(entry), config=payload)
    assert again.returncode == 1

    # 4. other names than the reserved ones: refused before anything is written
    wrong = json.loads(payload)
    wrong["race"]["name"], wrong["runs"] = "otherrace", ["otherrace-x", "otherrace-y"]
    bad = seam.remote.agent("start", "--entry", "e-other", "--race", config=json.dumps(wrong).encode())
    assert bad.returncode == 1 and not (seam.root / "output" / "otherrace").exists()

    # 5. the Fleet's look: the snapshot's races, in the shape the Fleet reads
    snap = None
    for _ in range(50):
        snap = seam.fleet.poll({"id": 1})
        races = {r["name"]: r for r in snap.get("races") or []}
        if races.get("seamrace", {}).get("runs") and races["seamrace"]["runs"][-1]["state"] == "running":
            break
        import time
        time.sleep(0.2)
    race = {r["name"]: r for r in snap["races"]}["seamrace"]
    assert [r["name"] for r in race["runs"]] == ["seamrace-rank-8", "seamrace-rank-16"]
    assert race.get("entry") == entry["id"]

    # 6. stop the whole race the way the Fleet does: `stop --race NAME` writes STOP, the runner ends
    stopped = seam.remote.agent("stop", "--race", "seamrace")
    assert stopped.returncode == 0, stopped.stderr.decode(errors="replace")
    assert json.loads(stopped.stdout) == {"stopped": "seamrace"}
    assert (seam.root / "output" / "seamrace" / "STOP").exists()
    for _ in range(50):
        data = json.loads((seam.root / "output" / "seamrace" / "race.json").read_text(encoding="utf-8"))
        if data["state"] == "stopped":
            break
        import time
        time.sleep(0.2)
    assert data["state"] == "stopped"
    # a second stop of an ended race is refused (the Fleet reads that as "already ended", not an error)
    assert seam.remote.agent("stop", "--race", "seamrace").returncode == 1
