"""rulztrainer/rulz_job.py, the shared part of the apps' job commands (docs/job-contract.md, docs/workflow-steps.md in the
suite repository): the contract's own cases (tests/fixtures/job-contract.json at the suite's root), and the command as a
real program with a pretend step. No GPU, no network; every program a test starts is ended by its own id."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulztrainer import rulz_job as rj

WIN = sys.platform == "win32"
APP = Path(__file__).resolve().parents[1]
NO_WINDOW = 0x08000000 if WIN else 0


def _fixture() -> dict:
    for parent in Path(__file__).resolve().parents:
        found = parent / "tests" / "fixtures" / "job-contract.json"
        if found.is_file():
            return json.loads(found.read_text(encoding="utf-8"))
    return {}  # a source install of this app alone has no suite repository around it


FIXTURE = _fixture()
for _key in ("requests", "lines", "results", "jobs", "items"):
    FIXTURE.setdefault(_key, [])


# ---- the contract's cases ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", FIXTURE["requests"], ids=lambda c: c["why"])
def test_request(case):
    assert rj.request_ok(case["verb"], case["request"]) is case["ok"]


@pytest.mark.parametrize("case", FIXTURE["lines"], ids=lambda c: c["why"])
def test_line(case):
    assert (rj.line_ok(case["line"]) is not None) is case["ok"]


@pytest.mark.parametrize("case", FIXTURE["results"], ids=lambda c: c["why"])
def test_result(case):
    assert rj.result_ok(case["result"]) is case["ok"]


@pytest.mark.parametrize("case", FIXTURE["jobs"], ids=lambda c: c["why"])
def test_job(case):
    assert rj.job_ok(case["job"], case.get("request")) is case["ok"]


@pytest.mark.parametrize("case", FIXTURE["items"], ids=lambda c: c["why"])
def test_items(case):
    found = rj.finished_items(case["kind"], case["work"], case["lines"])
    assert (None if found is None else [i["id"] for i in found]) == case["finished"]
    if "files" in case:
        assert {i["id"]: i.get("file") for i in found} == case["files"]


def test_the_fixture_is_there_inside_the_suite():
    if not FIXTURE["requests"]:
        pytest.skip("tests/fixtures/job-contract.json is in the suite repository only")
    assert len(FIXTURE["requests"]) > 50


def test_json_is_read_as_javascript_reads_it():
    assert rj.loads('{"a": 1.0, "b": 1e2, "a": 2}') == {"a": 2, "b": 100}
    assert type(rj.loads("1.0")) is int
    for bad in ("NaN", "[Infinity]", "-Infinity", "[" * 100000):
        with pytest.raises(ValueError):
            rj.loads(bad)
    assert rj.loads("1" * 5000) == float("inf")  # (Python would refuse so many digits; JavaScript takes it)


def test_names_inside_the_folder():
    for name in ("0001.png", "crops/0001-2.png", "dataset/a b.txt"):
        assert rj._result_name(name), name
    for name in ("items.jsonl", "Job.JSON", "STOP", "result.json", ".work/x", "x.png.part", "../x", "a\\b", "C:/x",
                 "x:y", "con.png", ""):
        assert not rj._result_name(name), name


def test_texts_are_one_plain_line():
    assert rj._clean("  two\nlines\tand\x85more  ") == "two lines and more"
    emoji = chr(0x1F600)
    assert rj._units(rj._clean(emoji * 3000)) <= 2000
    assert rj._clean(chr(0xFEFF) + " ") == "No details."


def test_a_line_with_half_a_character_is_still_valid_utf8():
    line = rj._dump({"text": "a" + chr(0xD800)})
    assert "\\ud800" in line
    line.encode("utf-8")


# ---- the command as a real program ------------------------------------------------------------------------------

PRETEND = r'''
import json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["PRETEND_APP"])
from rulztrainer import rulz_job as rj

HERE = Path(os.environ["PRETEND_HOME"])
plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8")) if (HERE / "plan.json").exists() else {}
rj.LOCK_SECONDS = plan.get("lock", 60)


ME = f"{time.time_ns()}-{os.getpid()}"


def tell(name, value):
    # A file of its own for each command: Windows appends in two steps (find the end, write), so commands that run at
    # the same time and share a file write over each other's lines.
    with open(HERE / f"{name}.{ME}", "ab", buffering=0) as f:
        f.write((json.dumps(value) + "\n").encode())


tell("pids.jsonl", rj.program(os.getpid()).entry)


def die():
    os.kill(os.getpid(), 9)


if plan.get("die_writing"):
    real = rj._write_file

    def write(target, data):
        if target.name == plan["die_writing"]:
            if target.name != "result.json":
                target.with_name(target.name + ".part").write_bytes(b"half")
                die()
            real(target, data)
            die()
        return real(target, data)
    rj._write_file = write

SLEEPER = "import sys, time; time.sleep(float(sys.argv[1]))"


def helpers(job):
    if plan.get("print"):
        print("a library prints this")
        sys.__stdout__.write("and this\n")
        sys.__stdout__.flush()
        os.write(1, b"@rulz-job {\"event\":\"done\"}\n")
        subprocess.run([sys.executable, "-c", "print('lost in its own hidden console')"], creationflags=0x08000000)
        subprocess.run([sys.executable, "-c", "print('a child prints this')"], stdout=1, stderr=2, creationflags=0x08000000)
        rj.spawn([sys.executable, "-c", "print('@rulz-job {}')"]).wait()
    if plan.get("child"):
        code = ("import subprocess, sys, time; g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
                "creationflags=0x08000000); print(g.pid, flush=True); time.sleep(60)")
        c = rj.spawn([sys.executable, "-c", code], stdout=subprocess.PIPE)
        grand = int(c.stdout.readline())
        tell("family.jsonl", [rj.program(c.pid).entry, rj.program(grand).entry])
    if plan.get("detached"):
        try:
            p = rj.spawn_detached([sys.executable, "-c", SLEEPER, "60"])
        except rj.JobError as e:
            tell("refused.jsonl", e.message)
            raise
        tell("detached.jsonl", p.entry)


class Prepare(rj.Step):
    kind = "prepare"

    def needs_card(self, request):
        return request["settings"]["cropAround"] != ""

    def options(self):
        return plan.get("options", {"prompt": [{"name": "Short", "value": {"system": "Describe it."}}]})

    def check(self, request, source):
        tell("checked.jsonl", None if source is None else [i.id for i in source.items])
        return rj.Check([tuple(p) for p in plan.get("problems", [])], vram_mb=100, disk_mb=5)

    def run(self, job):
        tell("env.jsonl", {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "RULZ_BACKGROUND")})
        helpers(job)
        items = job.source.items
        for n, item in enumerate(items):
            job.check_stop()
            if plan.get("crash") == n:
                raise RuntimeError("secret at C:\\Users\\someone\\key hf_abcdef")
            if plan.get("error") == n:
                raise rj.JobError("missing", "The model is not there.")
            if plan.get("exit") == n:
                sys.exit(0)
            if item.id in job.finished:
                continue
            job.progress("Working", n, len(items))
            time.sleep(plan.get("slow", 0))
            if item.id == plan.get("skip"):
                continue
            if item.id in plan.get("leave", []):
                job.leave_out(item.id, "No person was found in it.", item)
            else:
                job.place(f"{item.id}.png", job.source.read(item) + b"!")
                job.done(item.id, f"{item.id}.png", item)
            tell("made.jsonl", item.id)
            if item.id == plan.get("half_line"):
                with open(job.out / "items.jsonl", "ab") as f:
                    f.write(b'{"id": "0003", "sta')
                die()
            if item.id == plan.get("die_after"):
                die()
        if plan.get("wait_end"):
            while True:
                job.wait(0.1)
        return {}


def rent(job):
    # A pretend rental: nothing is rented, only told.
    tell("env.jsonl", {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES",)})
    if job.long.rentals and job.long.rentals[-1].get("held"):
        return
    key = job.long.ask()
    now = int(time.time() * 1000)
    job.rental(key, label="rulz-trainer-1a2b3c4d", state="asked", instance=None, gpu="RTX 4090", pricePerHour=0.71,
               diskPerDay=None, mostTraffic=0.5, startedAt=now, timerEndsAt=None)
    job.rental(key, state="starting", instance=123456)
    job.long.started()
    job.rental(key, state="running", diskPerDay=0.5, timerEndsAt=now + 30600000)
    if plan["rent"] == "hold":
        job.rental(key, held=True)
    elif plan["rent"] == "delete":
        job.rental(key, state="deleted")
    job.long.ended()
    if plan.get("wait_held"):
        while True:
            job.wait(0.1)


class Train(rj.Step):
    kind = "train"

    def needs_card(self, request):
        return plan.get("card", False)

    def can_rent(self, request):
        return "rent" in plan

    def run(self, job):
        if "rent" in plan:
            rent(job)
            job.place("final.safetensors", b"lora")
            job.done("final", "final.safetensors")
            return {"best": "final"}
        if not job.long.open:
            job.long.ask(folder="run-1")
            p = rj.spawn_detached([sys.executable, "-c", SLEEPER, "120"])
            tell("detached.jsonl", p.entry)
            job.long.started(p)
        while job.long.running() and not (HERE / "trained").exists():
            job.progress("Training")
            job.wait(0.1)
        if not job.long.running() and not (HERE / "trained").exists():
            raise rj.JobError("job-lost", "The training run is gone.", retry=True)
        for p in job.long.programs:
            rj.end_program(p)
        job.long.ended()
        job.place("final.safetensors", b"lora")
        job.done("final", "final.safetensors")
        return {"best": "final"}

    def end(self, job):
        tell("ended.jsonl", job.long.key)
        for p in job.long.programs:
            rj.end_program(p)
        job.long.ended()


class RentalEnd(rj.Step):
    kind = "rental-end"

    def run(self, job):
        rentals = []
        for r in job.settings["rentals"]:
            with open(os.path.join(r["steps"][0], "job.json"), encoding="utf-8") as f:
                was = next(x for x in json.load(f)["rentals"] if x["key"] == r["key"])
            if not job.long.open:
                job.long.ask()
            job.rental(**{**was, "held": False})
            job.rental(r["key"], state="deleted")
            rentals.append({"key": r["key"], "state": "deleted", "missing": []})
        job.long.ended()
        return {"rentals": rentals}


rj.main([Prepare, Train, RentalEnd], "1.2.3")
'''

needs_windows = pytest.mark.skipif(not WIN, reason="the job command runs on Windows only")

PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
from rulztrainer import rulz_job as rj
rj._tie()
try:
    p = rj.spawn_detached([sys.executable, "-c", "import time; time.sleep(30)"])
except rj.JobError:
    sys.exit(5)
rj.end_program(p)
"""


def _breaks_away() -> bool:
    """Whether a program may break away here: a job object above these tests (some CI services) may forbid it."""
    if not WIN:
        return False
    run = subprocess.run([sys.executable, "-c", PROBE, str(APP)], capture_output=True, timeout=60, creationflags=NO_WINDOW)
    assert run.returncode in (0, 5), run.stderr.decode(errors="replace")
    return run.returncode == 0


BREAKS_AWAY = _breaks_away()
needs_breakaway = pytest.mark.skipif(not BREAKS_AWAY, reason="a job object above these tests forbids breaking away")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Home:
    """A folder with the pretend app, the result of a step before (0001 to 0004, 0004 left out there) and --out."""

    def __init__(self, root: Path):
        self.root = root
        (root / "pretend.py").write_text(PRETEND, encoding="utf-8")
        self.input = root / "in"
        self.input.mkdir()
        items = []
        for n in range(1, 4):
            data = f"picture {n}".encode()
            (self.input / f"000{n}.png").write_bytes(data)
            items.append({"id": f"000{n}", "state": "done", "file": f"000{n}.png", "sha256": _sha(data), "from": None})
        items.append({"id": "0004", "state": "left-out", "from": None, "reason": "Too small."})
        (self.input / "result.json").write_text(json.dumps({"contract": 1, "kind": "crawl", "version": "1.0.0",
                                                            "items": items, "summary": {}}), encoding="utf-8")
        self.out = root / "out"
        self.started: list[subprocess.Popen] = []

    def plan(self, **plan):
        (self.root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    def request(self, kind="prepare", leave=(), crop="", name="request.json", where=None, **settings):
        base = {"rental-end": {},
                "prepare": {"cropAround": crop, "notFound": "leave-out", "cleanUp": "light"},
                "train": {"config": {"name": "a", "value": {"steps": 10}}, "name": "mira", "trigger": "mira"}}[kind]
        request = {"contract": 1, "kind": kind, "workflow": "test-1", "where": where or {"place": "this-pc", "gpu": None},
                   "input": None if kind == "rental-end" else {"folder": str(self.input), "leaveOut": list(leave), "captions": {}},
                   "settings": {**base, **settings}}
        (self.root / name).write_text(json.dumps(request), encoding="utf-8")
        return self.root / name

    def start(self, verb="run", kind="prepare", request=None, *extra, n=0, args=None):
        request = request or self.request(kind)
        args = args if args is not None else (
            [verb, "--kind", kind, "--request", str(request)] + (["--out", str(self.out), "--watch-stdin"] if verb == "run" else []))
        env = {**os.environ, "PRETEND_APP": str(APP), "PRETEND_HOME": str(self.root), "PYTHONUTF8": "1"}
        env.pop("CUDA_VISIBLE_DEVICES", None)
        p = subprocess.Popen([sys.executable, str(self.root / "pretend.py"), *args, *extra], cwd=self.root, env=env,
                             stdin=subprocess.PIPE, stdout=open(self.root / f"stdout{n}.txt", "wb"),
                             stderr=open(self.root / f"stderr{n}.txt", "wb"), creationflags=NO_WINDOW)
        self.started.append(p)
        return p

    def end(self, p, n=0, timeout=60):
        code = p.wait(timeout)
        raw = (self.root / f"stdout{n}.txt").read_bytes()
        lines = [x for x in raw.split(b"\n") if x.strip()]
        events = [rj.line_ok(x.rstrip(b"\r")) for x in lines]
        assert None not in events, raw  # nothing but the command's own lines
        return code, events, (self.root / f"stderr{n}.txt").read_text(encoding="utf-8", errors="replace")

    def run(self, n=0, **kw):
        return self.end(self.start(n=n, **kw), n)

    def told(self, name, skip_broken=False) -> list:
        """What the commands told under this name, in the order they started. skip_broken is for the cleanup only: a
        command ended in the middle of a write leaves an empty or half line."""
        values = []
        for path in sorted(self.root.glob(f"{name}.*")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    values.append(json.loads(line))
                except ValueError:
                    if not skip_broken:
                        raise
        return values

    def until(self, what, seconds=20.0):
        end = time.monotonic() + seconds
        while not what():
            assert time.monotonic() < end, "waited too long"
            time.sleep(0.05)

    def result(self):
        return json.loads((self.out / "result.json").read_text(encoding="utf-8"))

    def cleanup(self):
        for p in self.started:
            if p.poll() is None:
                p.kill()
        if WIN:
            for name in ("detached.jsonl", "family.jsonl"):
                for entry in self.told(name, skip_broken=True):
                    for e in entry if isinstance(entry, list) else [entry]:
                        rj.end_program(e)
            for entry in self.told("pids.jsonl", skip_broken=True):
                rj.end_program(entry)


@pytest.fixture
def home(tmp_path):
    h = Home(tmp_path)
    yield h
    h.cleanup()


def gone(entry) -> bool:
    now = rj.program(entry["pid"])
    return now is None or not now.same(rj.Program(entry["pid"], entry["startedAt"], entry["exe"]))


def all_gone(entries, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while not all(gone(e) for e in entries):
        if time.monotonic() > end:
            return False
        time.sleep(0.05)
    return True


def job_state(home):
    try:
        return json.loads((home.out / "job.json").read_text(encoding="utf-8"))["state"]
    except (OSError, ValueError):
        return None


def test_cleanup_passes_over_broken_lines_and_ends_the_rest(tmp_path, monkeypatch):
    a, b, c, d = ({"pid": n, "startedAt": "1", "exe": "python"} for n in range(1, 5))
    half = json.dumps(d)[:20]
    (tmp_path / "pids.jsonl.1-1").write_text(f"\n{json.dumps(a)}\n{half}", encoding="utf-8")
    (tmp_path / "pids.jsonl.2-2").write_text(f"{json.dumps(b)}\n", encoding="utf-8")
    (tmp_path / "family.jsonl.1-1").write_text(f"{json.dumps([c, d])}\n[{half}", encoding="utf-8")
    (tmp_path / "detached.jsonl.1-1").write_text("", encoding="utf-8")
    h = Home(tmp_path)
    ended = []
    monkeypatch.setattr(sys.modules[__name__], "WIN", True)
    monkeypatch.setattr(rj, "end_program", ended.append)
    h.cleanup()
    assert ended == [c, d, a, b]
    for name in ("pids.jsonl", "family.jsonl"):  # a test that reads them still fails on such a line
        with pytest.raises(ValueError):
            h.told(name)


@needs_windows
def test_to_the_end(home):
    home.plan()
    code, events, _ = home.run(request=home.request(leave=["0002"]))
    assert code == 0 and events[-1] == {"event": "done"}
    r = home.result()
    assert rj.result_ok(r) and r["version"] == "1.2.3"
    assert [(i["id"], i["state"], i.get("reason")) for i in r["items"]] == [
        ("0001", "done", None), ("0002", "left-out", "left out by you"), ("0003", "done", None), ("0004", "left-out", "Too small.")]
    for i in r["items"]:
        if i["state"] == "done":
            assert _sha((home.out / i["file"]).read_bytes()) == i["sha256"]
    assert [e["id"] for e in events if e["event"] == "item"] == ["0001", "0003"]
    assert home.told("env.jsonl") == [{"CUDA_VISIBLE_DEVICES": "-1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "RULZ_BACKGROUND": "1"}]
    assert not (home.out / ".work").exists() and not list(home.out.rglob("*.part"))


@needs_windows
def test_check_options_and_bad_requests(home):
    home.plan(options={"config": [{"name": f"c{n}", "value": "x" * 3000} for n in range(60)] + [{"name": "huge", "value": "y" * 70000}],
                       "empty": []})
    request = home.request()
    later = json.loads(request.read_text(encoding="utf-8"))
    (home.root / "later.json").write_text(json.dumps({**later, "input": "later"}), encoding="utf-8")
    card = {**later, "where": {"place": "this-pc", "gpu": "GPU-00000000-0000-0000-0000-000000000000"},
            "settings": {**later["settings"], "cropAround": "person"}}
    (home.root / "card.json").write_text(json.dumps(card), encoding="utf-8")
    (home.root / "nocard.json").write_text(json.dumps({**card, "where": {"place": "this-pc", "gpu": None}}), encoding="utf-8")
    (home.root / "broken.json").write_text("{", encoding="utf-8")
    runs = {
        "later": home.start("check", request=home.root / "later.json", n=1),
        "real": home.start("check", request=request, n=2),
        "card": home.start("check", request=home.root / "card.json", n=3),
        "nocard": home.start("check", request=home.root / "nocard.json", n=4),
        "options": home.start(args=["options", "--kind", "prepare"], n=5),
        "no request": home.start(args=["check", "--kind", "prepare"], n=6),
        "unknown kind": home.start(args=["options", "--kind", "caption"], n=7),
        "broken": home.start("check", request=home.root / "broken.json", n=8),
        "no verb": home.start(args=["--kind", "prepare"], n=9),
        "nocard run": home.start("run", request=home.root / "nocard.json", n=10),
        "card run": home.start("run", request=home.root / "card.json", n=11),
    }
    ends = {k: home.end(p, n) for n, (k, p) in enumerate(runs.items(), 1)}
    assert len(home.told("pids.jsonl")) == len(runs)  # none lost, though they ran at the same time
    for k in ("later", "real", "card", "nocard", "options"):
        assert ends[k][0] == 0 and ends[k][1][-1] == {"event": "done"}, k
    assert sorted(map(json.dumps, home.told("checked.jsonl"))) == sorted(["null"] + [json.dumps(["0001", "0002", "0003"])] * 3)
    check = ends["real"][1][0]
    assert check["problems"] == [] and check["needs"] == {"vramMb": 100, "diskMb": 5} and check["version"] == "1.2.3"
    assert [p["code"] for p in ends["card"][1][0]["problems"]] == ["missing"]
    assert [p["code"] for p in ends["nocard"][1][0]["problems"]] == ["bad-request"]
    options = [e for e in ends["options"][1] if e["event"] == "options"]
    assert len(options) >= 3 and all(len(json.dumps(e)) < 64 * 1024 for e in options)
    assert sum(len(e["lists"].get("config", [])) for e in options) == 60
    assert {"empty": []} in [e["lists"] for e in options]
    assert [e["level"] for e in ends["options"][1] if e["event"] == "note"] == ["warning"]
    for k in ("no request", "unknown kind", "broken", "no verb", "nocard run"):
        code, events, _ = ends[k]
        assert code == 2 and events[-1]["event"] == "error" and events[-1]["code"] == "bad-request", k
    assert ends["card run"][0] == 0  # (a card that is not there is for check to say)


@needs_windows
def test_stopped_in_the_middle_and_resumed(home):
    home.plan(slow=1.5)
    p = home.start()
    home.until(lambda: len(home.told("made.jsonl")) >= 1)
    (home.out / "STOP").write_bytes(b"")
    code, events, _ = home.end(p)
    assert code == 3 and events[-1]["event"] != "error"
    made = home.told("made.jsonl")
    assert 1 <= len(made) < 3
    (home.out / "STOP").unlink()
    home.plan()
    code, _, _ = home.run(n=1)
    assert code == 0
    assert sorted(home.told("made.jsonl")) == ["0001", "0002", "0003"]  # nothing finished was made again
    # STOP already there: starts nothing, writes nothing
    (home.out / "STOP").write_bytes(b"")
    before = (home.out / "items.jsonl").read_bytes()
    code, events, _ = home.run(n=2)
    assert code == 3 and events == [] and (home.out / "items.jsonl").read_bytes() == before


@needs_windows
def test_resumed_after_a_picture_was_left_out(home):
    home.plan(slow=1.5, leave=["0001"])
    p = home.start()
    home.until(lambda: len(home.told("made.jsonl")) >= 1)
    (home.out / "STOP").write_bytes(b"")
    code, _, _ = home.end(p)
    assert code == 3
    (home.out / "STOP").unlink()
    home.plan(leave=["0001"])
    code, events, _ = home.run(n=1)
    assert code == 0, events
    made = home.told("made.jsonl")
    assert sorted(made) == ["0001", "0002", "0003"]  # the left-out one is not done again


@needs_windows
def test_stop_at_the_start_writes_no_items(home):
    home.out.mkdir()
    (home.out / "STOP").write_bytes(b"")
    code, events, _ = home.run()
    assert code == 3 and not (home.out / "items.jsonl").exists() and home.told("made.jsonl") == []


@needs_windows
def test_input_closed(home):
    home.plan(slow=1.5)
    p = home.start()
    home.until(lambda: len(home.told("made.jsonl")) >= 1)
    t = time.monotonic()
    p.stdin.close()
    code, _, _ = home.end(p)
    assert code == 3 and time.monotonic() - t < 3


@needs_windows
@pytest.mark.parametrize("plan", [{"die_after": "0002"}, {"half_line": "0002"}, {"die_writing": "0002.png"},
                                  {"die_writing": "result.json"}, {"die_writing": "items.jsonl"}],
                         ids=lambda p: "-".join(map(str, p.items())))
def test_ended_by_force_and_resumed(home, plan):
    home.plan(child=True, **plan)
    code, events, _ = home.run(request=home.request(leave=["0003"]))
    assert code not in (0, 2, 3)
    for family in home.told("family.jsonl"):
        assert all_gone(family)  # its helper and the helper's child went with it
    home.plan()
    code, events, _ = home.run(n=1, request=home.request(leave=["0003"]))
    assert code == 0, events
    made = home.told("made.jsonl")
    assert sorted(made) == sorted(set(made)) and set(made) == {"0001", "0002"}
    lines = (home.out / "items.jsonl").read_bytes().decode().split("\n")
    assert lines[-1] == "" and rj.finished_items("prepare", json.loads(lines[0])["work"], lines[:-1]) is not None


@needs_windows
@needs_breakaway
@pytest.mark.parametrize("who", ["command", "starter"])
def test_ended_from_outside(home, who):
    home.plan(child=True, detached=True, slow=0.3)
    p = home.start()
    home.until(lambda: home.told("family.jsonl") and home.told("made.jsonl"))
    pid = home.told("pids.jsonl")[0]["pid"] if who == "command" else p.pid
    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, creationflags=NO_WINDOW)
    p.wait(20)
    assert all_gone(home.told("family.jsonl")[0])
    assert all_gone(home.told("pids.jsonl"))  # (the command itself)
    assert not any(gone(e) for e in home.told("detached.jsonl"))  # what broke away lives on
    home.plan()
    assert home.run(n=1)[0] == 0
    assert sorted(home.told("made.jsonl")) == ["0001", "0002", "0003"]


@needs_windows
@needs_breakaway
@pytest.mark.parametrize("plan", [{}, {"error": 1}, {"crash": 1}, {"exit": 1}], ids=["done", "error", "crash", "sys.exit"])
def test_helpers_end_with_the_command_and_what_broke_away_lives_on(home, plan):
    home.plan(child=True, detached=True, print=True, **plan)
    code, events, err = home.run()
    assert not home.told("refused.jsonl")
    assert all_gone(home.told("family.jsonl")[0])
    assert not any(gone(e) for e in home.told("detached.jsonl"))
    # (stdout holds only the command's lines, see Home.end; a helper from spawn() writes into the log)
    assert "a library prints this" in err and '@rulz-job {"event":"done"}' in err and "@rulz-job {}" in err
    assert "a child prints this" in err  # (a child given fd 1 writes into the log, not among the lines)
    if not plan:
        assert code == 0 and events[-1] == {"event": "done"}
        return
    assert code == 2 and events[-1]["event"] == "error"
    message = events[-1]["message"]
    if "error" in plan:
        assert events[-1]["code"] == "missing" and message == "The model is not there."
    else:
        assert events[-1]["code"] == "failed" and "secret" not in message and "\\" not in message and "hf_" not in message
    if "crash" in plan:
        assert "RuntimeError" in err and "Traceback" in err


@needs_windows
def test_a_second_command_in_the_same_folder(home):
    home.plan(slow=2.0, lock=1)
    first = home.start()
    home.until(lambda: (home.out / "items.jsonl").exists())
    code, events, _ = home.end(home.start(n=1), 1)
    assert code == 2 and events[-1]["code"] == "busy" and events[-1]["retry"] is True
    assert home.end(first)[0] == 0
    assert sorted(home.told("made.jsonl")) == ["0001", "0002", "0003"]


@needs_windows
def test_changed_input_and_changed_settings(home):
    home.plan(die_after="0001")
    home.run()
    home.plan()
    code, events, _ = home.run(n=1, request=home.request(cleanUp="strong"))
    assert code == 2 and events[-1]["code"] == "bad-request"
    (home.input / "0002.png").write_bytes(b"another picture")
    code, events, _ = home.run(n=2)
    assert code == 2 and events[-1]["code"] == "failed" and "0002.png" in events[-1]["message"]
    assert home.told("made.jsonl") == ["0001"]


@needs_windows
def test_every_picture_is_accounted_for(home):
    home.plan(skip="0002")
    code, events, _ = home.run()
    assert code == 2 and "1 of the pictures" in events[-1]["message"]
    shutil.rmtree(home.out)
    home.plan(leave=["0001", "0002", "0003"])
    code, events, _ = home.run(n=1)
    assert code == 2 and events[-1]["code"] == "nothing-left"
    shutil.rmtree(home.out)
    code, events, _ = home.run(n=2, request=home.request(leave=["0001", "0002", "0003"], name="none.json"))
    assert code == 2 and events[-1]["code"] == "nothing-left"


@needs_windows
@needs_breakaway
def test_a_long_job_let_go_then_stopped(home):
    home.plan()
    p = home.start(kind="train")
    home.until(lambda: home.told("detached.jsonl") and job_state(home) == "started")
    p.stdin.close()
    code, _, _ = home.end(p)
    assert code == 3
    job = json.loads((home.out / "job.json").read_text(encoding="utf-8"))
    assert job["state"] == "started" and rj.job_ok(job) and job["app"] == {"folder": "run-1"}
    training = home.told("detached.jsonl")[0]
    assert job["programs"] == [training] and not gone(training)
    # Resume follows it, and does not start a second one
    p = home.start(kind="train", n=1)
    home.until(lambda: (home.root / "stdout1.txt").read_bytes().count(b"Training") >= 3)
    assert p.poll() is None and len(home.told("detached.jsonl")) == 1
    (home.out / "STOP").write_bytes(b"")
    code, events, _ = home.end(p, 1)
    assert code == 3 and home.told("ended.jsonl") == [job["key"]] and all_gone([training])
    assert json.loads((home.out / "job.json").read_text(encoding="utf-8"))["state"] == "ended"
    # a new start after that: a new key, and to the end
    (home.out / "STOP").unlink()
    (home.root / "trained").write_bytes(b"")
    code, events, _ = home.run(kind="train", n=2)
    assert code == 0 and home.result()["summary"] == {"best": "final"}
    job2 = json.loads((home.out / "job.json").read_text(encoding="utf-8"))
    assert job2["state"] == "ended" and job2["key"] != job["key"]
    assert all_gone(home.told("detached.jsonl"))


@needs_windows
@needs_breakaway
def test_a_long_job_stopped_when_stop_is_there_at_the_start(home):
    p = home.start(kind="train")
    home.until(lambda: home.told("detached.jsonl") and job_state(home) == "started")
    p.stdin.close()
    assert home.end(p)[0] == 3
    (home.out / "STOP").write_bytes(b"")
    code, _, _ = home.run(kind="train", n=1)
    assert code == 3 and all_gone(home.told("detached.jsonl"))
    assert json.loads((home.out / "job.json").read_text(encoding="utf-8"))["state"] == "ended"


# ---- rentals: pretend ones, nothing here knows vast.ai ----------------------------------------------------------------


def vast(then="hold") -> dict:
    return {"place": "vast", "rental": {"gpus": ["RTX 4090"], "pricePerHour": 0.8, "hours": 8, "diskGb": 100, "mostTraffic": 0.5,
                                        "lookHours": 6, "mostCost": 8, "then": then}}


ASKED = {"label": "rulz-trainer-1a2b3c4d", "state": "asked", "instance": None, "gpu": "RTX 4090", "pricePerHour": 0.71,
         "diskPerDay": None, "mostTraffic": 0.5, "startedAt": 1797780000000, "timerEndsAt": None}
RUNS = {"state": "running", "instance": 123456, "timerEndsAt": 1797810600000}


def long_job(out: Path, then="hold") -> rj.Long:
    out.mkdir(exist_ok=True)
    return rj.Long(out, {"kind": "train", "where": vast(then)})


@needs_windows
def test_a_rented_machine_is_refused_unless_the_step_opts_in(home):
    request = home.request("train", where=vast())
    for n, verb in enumerate(("check", "run")):
        code, events, _ = home.run(n=n, verb=verb, kind="train", request=request)
        assert code == 2 and [e["event"] for e in events] == ["error"]
        assert events[0]["code"] == "bad-request" and events[0]["message"] == "This step cannot be done on a rented machine yet."
    assert not home.out.exists()
    home.plan(rent="hold", card=True)  # (a card of this PC is not asked for)
    code, events, _ = home.run(n=2, verb="check", kind="train", request=request)
    assert code == 0 and events[0]["problems"] == []


@needs_windows
def test_a_held_machine_then_its_end(home):
    home.plan(rent="hold", card=True)
    code, events, _ = home.run(kind="train", request=home.request("train", where=vast()))
    assert code == 0 and events[-1] == {"event": "done"}
    told = [e for e in events if e["event"] == "rental"]
    assert [(e["state"], e.get("held")) for e in told] == [("asked", None), ("starting", None), ("running", None), ("running", True)]
    assert told[0]["diskPerDay"] is None and told[-1]["diskPerDay"] == 0.5
    assert home.told("env.jsonl") == [{"CUDA_VISIBLE_DEVICES": "-1"}]
    job = json.loads((home.out / "job.json").read_text(encoding="utf-8"))
    assert job["state"] == "ended" and job["rentals"] == [{k: v for k, v in told[-1].items() if k != "event"}]
    assert rj.job_ok(job, {"kind": "train", "where": vast()}) and not rj.job_ok(job)
    # the runner ends it with a command of its own
    end = home.request("rental-end", name="end.json", rentals=[{"key": job["key"], "steps": [str(home.out)]}], then="delete")
    ends = home.root / "ends"
    code, events, _ = home.end(home.start(args=["run", "--kind", "rental-end", "--request", str(end), "--out", str(ends)], n=1), 1)
    assert code == 0, events
    assert [(e["state"], e.get("held")) for e in events if e["event"] == "rental"] == [("running", None), ("deleted", None)]
    result = json.loads((ends / "result.json").read_text(encoding="utf-8"))
    assert result["items"] == [] and result["summary"] == {"rentals": [{"key": job["key"], "state": "deleted", "missing": []}]}
    code, events, _ = home.run(n=2, verb="check", kind="rental-end", request=end)
    assert code == 0 and events[0]["problems"] == []


@needs_windows
@pytest.mark.parametrize("then, rent", [("hold", "leave"), ("delete", "hold"), ("delete", "leave")])
def test_not_done_while_a_machine_runs_that_nobody_holds(home, then, rent):
    home.plan(rent=rent)
    code, events, _ = home.run(kind="train", request=home.request("train", where=vast(then)))
    assert code == 2 and events[-1]["code"] == "failed" and not (home.out / "result.json").exists()
    assert job_state(home) == "started"  # still open, so the runner knows of the machine


@needs_windows
def test_a_stop_after_the_job_leaves_a_held_machine_to_the_runner(home):
    home.plan(rent="hold", wait_held=True)
    request = home.request("train", where=vast())
    p = home.start(kind="train", request=request)
    home.until(lambda: job_state(home) == "ended")
    (home.out / "STOP").write_bytes(b"")
    assert home.end(p)[0] == 3
    assert home.run(n=1, kind="train", request=request)[0] == 3  # (STOP is there at the start)
    job = json.loads((home.out / "job.json").read_text(encoding="utf-8"))
    assert job["state"] == "ended" and [r["held"] for r in job["rentals"]] == [True] and home.told("ended.jsonl") == []


def test_a_rental_is_saved_before_it_is_printed(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    job = rj.Job({"kind": "train", "settings": {}, "where": vast(), "input": None}, out, None)
    seen = []

    def say(event, **fields):
        saved = json.loads((out / "job.json").read_text(encoding="utf-8"))["rentals"][-1]
        assert rj.line_ok(rj.PREFIX + rj._dump({"event": event, **fields})) and saved == fields
        seen.append(fields["state"])
        return True
    monkeypatch.setattr(rj, "_say", say)
    with pytest.raises(RuntimeError):
        job.rental("rulz-flow-9f3a51c27be04d18", **ASKED)  # before ask()
    key = job.long.ask()
    assert job.rental(key, **ASKED) == {"key": key, **ASKED}
    job.rental(key, **RUNS)
    assert seen == ["asked", "running"]
    before = (out / "job.json").read_bytes()
    for bad in ({"pricePerhour": 1}, {"timerEndsAt": None}, {"startedAt": None}, {"instance": 5}, {"instance": None}, {"label": "rulz-trainer-00000000"},
                {"diskPerDay": -1}, {"held": 1}, {"state": "gone"}):
        with pytest.raises(ValueError):
            job.rental(key, **bad)

    def full(*a):
        raise OSError(28, "no space")
    monkeypatch.setattr(rj, "_write_file", full)
    with pytest.raises(OSError):
        job.rental(key, state="stopped")
    assert seen == ["asked", "running"] and (out / "job.json").read_bytes() == before
    assert job.long.rentals[0]["state"] == "running"  # what is in memory is what is on the disk


def test_a_held_rental_needs_the_approval(tmp_path):
    long = long_job(tmp_path / "a", "delete")
    key = long.ask()
    long.rental(key, **{**ASKED, **RUNS})
    with pytest.raises(ValueError):
        long.rental(key, held=True)
    with pytest.raises(ValueError):
        long.ended()
    assert long.open
    long = long_job(tmp_path / "b")
    key = long.ask()
    long.rental(key, **{**ASKED, **RUNS}, held=True)
    assert "held" not in long.rental(key, held=False)
    assert long.rental(key, held=True)["held"] is True
    assert "held" not in long.rental(key, state="stopped")  # a machine that stopped is not held any more
    long.rental(key, state="running", held=True)
    long.ended()
    assert not long.open
    with pytest.raises(RuntimeError):
        long.ask()  # its machine still runs: not a second one beside it
    assert long_job(tmp_path / "b").state == "ended"
    with pytest.raises(rj.JobError):
        rj.Long(tmp_path / "b")  # without the request nothing says that it may be held


def test_a_new_job_of_the_step_keeps_the_rentals_of_the_old_one(tmp_path):
    long = long_job(tmp_path / "out")
    first = long.ask(folder="run-1")
    long.rental(first, **{**ASKED, **RUNS})
    long.rental(first, state="stopped")
    long.ended()
    second = long.ask()
    assert second != first and [(r["key"], r["state"]) for r in long.rentals] == [(first, "stopped")]
    long.rental(second, **{**ASKED, "label": "rulz-trainer-5e6f7a8b"})
    long.rental(first, state="deleted")
    assert [(r["key"], r["state"]) for r in long_job(tmp_path / "out").rentals] == [(first, "deleted"), (second, "asked")]


def test_only_the_machine_of_the_job_itself_is_held(tmp_path):
    long = long_job(tmp_path / "out")
    first = long.ask()
    long.rental(first, **{**ASKED, **RUNS})
    long.rental(first, state="stopped")
    long.ended()
    second = long.ask()
    long.rental(first, state="running")  # started again, to fetch its files
    with pytest.raises(ValueError):
        long.rental(first, held=True)  # (the test would look for `second`)
    assert "held" not in long_job(tmp_path / "out").rentals[0]
    long.rental(first, state="stopped")
    long.rental(second, **{**ASKED, **RUNS, "label": "rulz-trainer-5e6f7a8b", "instance": 123457}, held=True)
    long.ended()
    assert [r["key"] for r in long_job(tmp_path / "out").rentals if r.get("held")] == [second]


def test_no_new_job_without_room_for_its_rental(tmp_path):
    long = long_job(tmp_path / "out")
    for n in range(rj.RENTALS_MAX):
        key = long.ask()
        long.rental(key, **{**ASKED, **RUNS, "label": f"rulz-trainer-{n:08x}", "instance": n + 1})
        long.rental(key, state="deleted")
        long.ended()
    before = (tmp_path / "out" / "job.json").read_bytes()
    with pytest.raises(rj.JobError) as e:
        long.ask()
    assert e.value.code == "failed" and "20 machines" in e.value.message
    assert (tmp_path / "out" / "job.json").read_bytes() == before and not long.open and len(long.rentals) == 20


@needs_windows
def test_threads_may_report(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    job = rj.Job({"kind": "crawl", "settings": {}, "where": {"gpu": None}, "input": None}, out, None)
    job._open()
    seen = []
    monkeypatch.setattr(rj, "_say", lambda event, **f: seen.append(event) or True)  # (no private stdout here)

    def work(n):
        for k in range(25):
            name = f"{n:02d}{k:02d}.png"
            job.place(name, name.encode())
            job.done(name[:4], name)
            job.progress("Working", k, 25)
    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    lines = (out / "items.jsonl").read_text(encoding="utf-8").splitlines()
    work_key = json.loads(lines[0])["work"]
    assert len(rj.finished_items("crawl", work_key, lines)) == 200
    assert seen.count("item") == 200


def test_program_identity():
    if not WIN:
        with pytest.raises(rj.JobError):
            rj.program(os.getpid())
        return
    me = rj.program(os.getpid())
    assert me is not None and me.same(rj.Program(me.pid, me.started_at + 900, me.exe.upper()))
    assert not me.same(rj.Program(me.pid, me.started_at + 1500, me.exe))
    assert 0 < time.time() * 1000 - me.started_at < 24 * 3600 * 1000
    assert rj.end_program({"pid": me.pid, "startedAt": me.started_at + 5000, "exe": me.exe})  # not this one: nothing ended
    assert rj.end_program(me) is False  # never itself
    assert 0 < rj.free_port() < 65536
