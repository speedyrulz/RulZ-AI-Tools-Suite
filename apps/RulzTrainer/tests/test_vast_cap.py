"""The hour limit of a workflow's machine (scripts/vast/rulz_boot.py, docs/vast-send-contract.md section 15): the real
program on a temp folder with a fake /proc, a fake clock and a fake vast.ai. Nothing here opens a connection."""
import ast
import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
import types
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(REPO / "tests"))

import rulz_boot as boot  # noqa: E402
import rulz_market  # noqa: E402
import test_vast_boot_timer as bt  # noqa: E402
from test_vast_boot_timer import HOUR, LOOK, T0  # noqa: E402

CAP = 150  # minutes: two hours and the reserve


class Vast:
    """vast.ai as the machine's program sees it. `get` and `put`: "ok", or the HTTP code it answers."""

    def __init__(self, box):
        self.box, self.get, self.put, self.asked, self.on_get = box, "ok", "ok", [], lambda: None

    def __call__(self, request, timeout=None):
        method = request.get_method()
        assert request.full_url == "https://console.vast.ai/api/v0/instances/77/"
        assert request.get_header("Authorization") == "Bearer " + bt.KEY
        self.asked.append((method, self.box.t))
        if method == "GET":
            self.on_get()
        else:
            assert json.loads(request.data) == {"state": "stopped"}
        code = self.get if method == "GET" else self.put
        if code != "ok":
            raise urllib.error.HTTPError(request.full_url, code, "no", {}, io.BytesIO(b""))
        return io.BytesIO(json.dumps({"success": True} if method == "PUT" else {"instances": {"id": 77}}).encode())

    @property
    def stops(self):
        return [t for m, t in self.asked if m == "PUT"]

LOST = 120  # seconds a new start adds for what the last one may not have counted


class CapBox(bt.Box):
    """bt.Box with the program a workflow's rent carries, its real stop() included."""

    def __init__(self, tmp, cap=CAP, get="ok", **kw):
        self.cap, self.vast, self.key = cap, Vast(self), True
        self.vast.get = get
        super().__init__(tmp, **kw)

    def start_program(self):
        module = types.ModuleType("rulz_boot_program")
        module.__file__ = "boot.py"
        exec(compile(boot.small_source(boot.cap_program()), "<boot.py>", "exec"), module.__dict__)  # noqa: S102
        module.time = types.SimpleNamespace(time=lambda: self.t, monotonic=self.monotonic)
        module.urlopen = self.vast
        self.module = module
        self.patch(module)
        self.env.write_text(f'CONTAINER_ID="77"\nCONTAINER_API_KEY="{bt.KEY}"\n' if self.key else "A=1\n")
        self.timer = module.Cap(str(self.folder), str(self.minutes), str(self.cap), str(self.root), str(self.proc),
                                str(self.env))
        self.process("python3", f"{boot.FOLDER}/boot.py", str(self.minutes), str(self.cap), pid=bt.os.getpid())
        if self.disk_full:
            self.fill_disk()
        self.timer.tick()

    host_up = T0 / 2
    patch = staticmethod(lambda module: None)  # (a test changes the program's world before it runs)

    def monotonic(self):
        return self.t - self.set_by - self.host_up

    def restart(self, off_for=0.0, new_host=False):
        """vast.ai stops the container and starts it again (on a host that was started later: a lower clock)."""
        self.clock.t += off_for
        if new_host:
            self.host_up = self.t - self.set_by - 100
        self.start_container()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("a test tried to reach the network")
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr(rulz_market, "_urlopen", refuse)
    for name in ("CONTAINER_ID", "CONTAINER_API_KEY", "VAST_CONTAINERLABEL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def box(tmp_path):
    return CapBox(tmp_path)


# ---------------------------------------------------------------- the start command


def test_a_machine_without_a_limit_gets_the_command_it_always_got():
    """The packed program is pinned: any change of it changes what every rent made by hand sends."""
    plain = boot.timer_command(60)
    assert plain == boot.timer_command(60, None)
    assert hashlib.sha256(boot.small_source().encode()).hexdigest() == \
        "ef55108a04ef20d5ffec1fc0bcbf104a167cbf81d29c02ec3f6045cd24db5749"
    unpacked = gzip.decompress(base64.b64decode(boot.packed_source())).decode()
    assert "Cap" not in unpacked and unpacked == boot.small_source()
    assert boot.start_command(60, "x") == boot.start_command(60, "x", cap=None)


def test_the_command_with_a_limit_fits_and_differs_only_in_the_program_and_its_argument():
    whole = boot.start_command(1440, rulz_market.BUILTIN_ONSTART, cap=boot.cap_minutes(168))
    assert len(whole.encode()) <= 3850 < boot.ONSTART_LIMIT and whole.endswith("\n" + rulz_market.BUILTIN_ONSTART)
    packed = boot.packed_source(True)
    assert "'" not in packed and packed in whole and "boot.py 1440 10110;" in whole
    source = gzip.decompress(base64.b64decode(packed)).decode()
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(boot.small_source(boot.cap_program())))
    ast.parse(boot.cap_program(), feature_version=(3, 7))
    assert boot.own_problem("x" * 1200) == "" and "too long" in boot.own_problem("x" * 1200, cap=60)


def test_the_two_programs_differ_only_by_the_limit():
    plain, capped = (ast.parse(x) for x in (boot.BOOT_PROGRAM, boot.cap_program()))
    pick = lambda tree: {n.name: ast.dump(n) for n in tree.body if hasattr(n, "name")}  # noqa: E731
    a, b = pick(plain), pick(capped)
    assert set(b) - set(a) == {"Cap", "number"}
    assert {n for n in a if a[n] != b[n]} == {"Timer", "main"}  # (Timer.stop takes a method; main makes a Cap)


def test_the_packed_program_runs_as_a_program(tmp_path):
    (tmp_path / "boot.py").write_text(boot.small_source(boot.cap_program()), encoding="utf-8")
    code = ("import runpy, sys, time\n"
            "sys.argv = ['boot.py', '60', '150']\n"
            "def end(s): raise SystemExit(7)\n"
            "time.sleep = end\n"
            f"runpy.run_path({str(tmp_path / 'boot.py')!r}, run_name='__main__')\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    assert done.returncode == 7, done.stderr
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["cap"] == 150 and state["ran"] == 0 and state["proof"] == boot.PROOF_NEVER


@pytest.mark.parametrize("hours, minutes", [(1, 90), (8, 510), (0.5, 60), (0.01, 31), (1 / 3, 50)])
def test_the_limit_is_the_approved_hours_and_the_time_to_fetch(hours, minutes):
    assert boot.cap_minutes(hours) == minutes


# ---------------------------------------------------------------- what counts, and that nothing outranks it


def ends(box, limit=CAP * 60):
    """Runs on to the first stop; the running seconds it came at."""
    start = box.t
    while not box.vast.stops:
        assert box.t - start <= limit + 2 * LOOK, "the machine did not stop itself"
        box.clock.t += LOOK
        box.timer.tick()
    return box.vast.stops[0] - start


def test_it_stops_at_the_limit_although_this_pc_is_in_contact_all_the_time(box):
    for _ in range(CAP * 60 // 300 - 1):
        box.run(300)
        box.contact()
    assert box.vast.stops == []
    box.run(330)
    assert len(box.vast.stops) == 1 and 0 <= box.vast.stops[0] - T0 - CAP * 60 <= LOOK
    assert box.state["phase"] == "stopping" and box.state["asked"] == box.vast.stops[0]


@pytest.mark.parametrize("what", ["off", "standby", "run", "test"])
def test_no_reason_to_stay_up_outranks_it(box, what):
    if what == "off":
        box.touch("off")
    else:
        {"standby": box.arm, "run": box.start_run, "test": box.start_test}[what]()
    box.run(CAP * 60 - 60)
    assert box.vast.stops == [] and box.state["phase"] == {"off": "off", "standby": "standby"}.get(what, "waiting")
    box.run(90)
    assert len(box.vast.stops) == 1 and box.state["phase"] == "stopping"


def test_a_machine_that_nobody_reaches_still_stops_after_its_wait(box):
    box.run(HOUR + 2 * LOOK)
    assert len(box.vast.stops) == 1 and box.vast.stops[0] - T0 < HOUR + 2 * LOOK


@pytest.mark.parametrize("by", [5 * 24 * HOUR, -5 * 24 * HOUR], ids=["forward", "back"])
def test_a_clock_that_is_set_neither_shortens_nor_extends_it(box, by):
    box.arm()
    box.run(HOUR)
    ran = box.state["ran"]
    box.set_clock(by)
    box.timer.tick()
    assert box.state["ran"] == ran and box.vast.stops == []
    assert abs(ends(box) - (CAP * 60 - HOUR)) <= LOOK


@pytest.mark.parametrize("new_host", [False, True])
def test_a_restart_goes_on_counting_and_the_time_it_was_stopped_does_not_count(box, new_host):
    box.arm()
    box.run(HOUR)
    box.restart(off_for=9 * HOUR, new_host=new_host)
    box.arm()
    assert box.state["ran"] == HOUR + LOST and box.vast.stops == []
    assert abs(ends(box) - (CAP * 60 - HOUR - LOST)) <= LOOK


def test_restarts_never_stretch_the_limit(box):
    """What ran after the last count is lost with the container: a request that hung for its 30 s, twice, and the
    sleep. A restart may only make the limit earlier."""
    box.arm()
    real = 0
    while not box.vast.stops and real < 3 * CAP * 60:
        box.run(300)
        box.clock.t += 75
        real += 375
        box.restart(off_for=60)
        box.arm()
    assert CAP * 60 / 2 < real <= CAP * 60


def test_the_time_the_program_was_down_in_a_running_machine_counts(box):
    box.arm()
    box.run(HOUR)
    box.clock.t += 600  # it crashed; the loop starts it again
    box.start_program()
    assert box.state["ran"] == HOUR + 600


def test_a_machine_started_again_after_its_limit_runs_half_an_hour(box):
    box.arm()
    ends(box)
    before = len(box.vast.stops)
    box.restart(off_for=HOUR)
    box.run(60 * boot.CAP_WINDOW - LOOK)
    assert len(box.vast.stops) == before
    box.run(2 * LOOK, every=LOOK)
    assert len(box.vast.stops) == before + 1  # (more about this: test_vast_window.py)


def test_a_refused_stop_is_asked_again_every_minute_and_an_accepted_one_after_ten(box):
    box.arm()
    box.vast.put = 401
    ends(box)
    box.run(300, every=LOOK)
    assert len(box.vast.stops) == 6 and box.state["last"] == "Stop failed: 401"
    box.vast.put = "ok"
    box.run(60)
    count = len(box.vast.stops)
    box.run(590, every=LOOK)
    assert len(box.vast.stops) == count
    box.run(30, every=LOOK)
    assert len(box.vast.stops) == count + 1


# ---------------------------------------------------------------- the file with the count


def test_it_is_written_at_every_look(box):
    for n in range(1, 5):
        box.run(LOOK)
        assert json.loads((box.folder / "ran").read_text())["ran"] == n * LOOK


@pytest.mark.parametrize("text", ["", "{", "[]", '{"ran": "1"}', '{"ran": -5}', '{"ran": NaN}'])
def test_a_count_that_cannot_be_read_never_gives_new_hours(box, text):
    box.arm()
    box.run(HOUR)
    (box.folder / "ran").write_text(text)
    box.start_program()
    assert box.state["ran"] == HOUR + LOST  # the second copy, in state.json (and nobody knows how old it is)
    (box.folder / "ran").write_text(text)
    (box.folder / "state.json").write_text("")
    box.start_program()
    assert boot.cap_reached(boot.timer_state(dict(box.state, alive=True))) and box.vast.stops == []
    assert ends(box, 60 * boot.CAP_WINDOW) <= 60 * boot.CAP_WINDOW + LOOK  # (half an hour, and nothing more)


def test_a_damaged_time_beside_a_good_count_does_not_end_the_program(box):
    (box.folder / "ran").write_text(json.dumps({"ran": 100, "mono": "x", "key": box.timer.key}))
    box.start_program()
    assert box.state["ran"] == 100 + LOST


def test_a_full_disk_keeps_the_count_in_the_old_place_and_the_limit_holds(box):
    box.arm()
    box.run(HOUR)

    def only_in_place(path, mode="r", **kw):
        if mode == "w":
            raise OSError(28, "No space left on device")
        return open(path, mode, **kw)
    box.module.open = only_in_place
    box.run(HOUR)
    assert json.loads((box.folder / "ran").read_text())["ran"] == 2 * HOUR
    box.module.open = lambda path, mode="r", **kw: (_ for _ in ()).throw(OSError(28, "full")) if mode != "r" \
        else open(path, mode, **kw)
    assert abs(ends(box) - (CAP * 60 - 2 * HOUR)) <= LOOK  # nothing can be written: the program still knows


def nothing(path, mode="r", **kw):
    if mode != "r":
        raise OSError(28, "No space left on device")
    return open(path, mode, **kw)


def in_place(path, mode="r", **kw):
    return nothing(path, mode, **kw) if mode == "w" else open(path, mode, **kw)


def test_on_a_full_disk_this_pc_still_reads_how_much_is_left(box):
    box.arm()
    box.run(HOUR)
    box.module.open = in_place
    box.run(CAP * 60 - HOUR - LOOK)
    assert box.state["ran"] >= CAP * 60 - 2 * LOOK and boot.cap_ends_at(dict(box.state), box.t) <= box.t + 2 * LOOK
    ends(box)
    said = json.loads((box.folder / "state.json").read_text())
    assert said["phase"] == "stopping" and boot.cap_reached(boot.timer_state(dict(said, alive=True)))
    for last in ("Stop failed: " + "x" * 60, ""):  # (a shorter answer leaves no rest of the one before)
        box.timer.save("stopping", last=last)
        assert json.loads((box.folder / "state.json").read_text())["last"] == last


def test_a_count_that_can_not_be_saved_ends_it_after_half_an_hour(box):
    """After a restart the machine would not know of that time."""
    box.arm()
    box.run(HOUR)
    box.module.open = nothing
    assert 60 * 30 - LOOK <= ends(box) <= 60 * 30 + 2 * LOOK


def test_a_count_that_can_not_be_saved_for_a_moment_ends_nothing(box):
    box.arm()
    box.run(HOUR)
    box.module.open = nothing
    box.run(10 * 60)
    box.module.open = open
    assert abs(ends(box) - (CAP * 60 - HOUR - 600)) <= LOOK


# ---------------------------------------------------------------- the proof, and the first contact


def test_the_proof_is_read_once_and_the_first_contact_is_fine(box):
    assert [m for m, _ in box.vast.asked] == ["GET"] and box.state["proof"] == boot.PROOF_OK
    box.run(300, every=LOOK)
    assert len(box.vast.asked) == 1
    said = box.contact()
    assert boot.cap_check(said, CAP) == ("ok", "")
    assert boot.cap_ends_at(said, box.t) == T0 + CAP * 60


def test_a_good_key_that_is_refused_now_and_then_is_tried_again(tmp_path):
    box = CapBox(tmp_path, get=401)
    verdict, why = boot.cap_check(box.contact(), CAP)
    assert verdict == "wait" and "401" in why
    box.vast.get = "ok"
    box.run(LOOK)
    assert boot.cap_check(box.contact(), CAP)[0] == "ok"


def test_a_machine_without_a_key_is_refused_for_good(box):
    box.key = False
    box.restart()
    verdict, why = boot.cap_check(box.contact(), CAP)
    assert verdict == "bad" and "no vast.ai key of its own" in why


def test_the_other_reasons_the_first_contact_refuses(box):
    good = box.contact()
    assert boot.cap_check(None, CAP)[0] == "wait"  # ssh answered before the start command ran
    assert boot.cap_check(dict(good, alive=False), CAP)[0] == "wait"
    assert boot.cap_check(good, CAP + 1)[0] == "bad"
    assert boot.cap_check(dict(good, ran=CAP * 60), CAP)[0] == "bad"
    assert boot.cap_check(dict(good, ran=None), CAP)[0] == "wait"
    assert boot.cap_check({"alive": True, "phase": "waiting", "off": False, "minutes": 60, "stop_failed": False},
                          CAP) == ("bad", "The machine runs a start-up timer without an hour limit.")


def test_a_state_without_a_limit_reads_as_it_did():
    assert boot.timer_state({"alive": True, "phase": "waiting", "minutes": 60}) == {
        "alive": True, "phase": "waiting", "off": False, "minutes": 60, "stop_failed": False}
