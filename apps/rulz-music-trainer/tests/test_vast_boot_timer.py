"""The boot timer of a rented machine (scripts/vast/rulz_boot.py; RulZ AI Trainer's docs/vast-send-contract.md, section
14): the program on a temp folder with a fake /proc, a fake clock and a fake stop; the start command run by a real sh;
the agent's side. Nothing here reaches vast.ai, sleeps for long or stops anything real.

Ported from RulZ AI Trainer 4.153.0 tests/test_vast_boot_timer.py. MT: every job record of this app, a whole race, an
instance RulZ AI Trainer rented, and the marks by which the two apps know their instances."""
import ast
import base64
import gzip
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import types
import urllib.error
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import music_identity as mi  # noqa: E402
import rulz_agent as agent  # noqa: E402
import rulz_boot as boot  # noqa: E402
import rulz_market  # noqa: E402
import rulz_remote  # noqa: E402

T0 = 1_000_000.0
LOOK = 15
HOUR = 3600
KEY = "INSTANCE-KEY-0123456789"


def program() -> types.ModuleType:
    """The program as the machine unpacks it."""
    module = types.ModuleType("rulz_boot_program")
    module.__file__ = "boot.py"
    exec(compile(boot.small_source(), "<boot.py>", "exec"), module.__dict__)  # noqa: S102  (our own constant)
    return module


class Box:
    """A machine: its folders, its processes, its clock and the program on it. `asked` is every stop it sent (the time);
    `answers` what vast.ai says to them ("" accepted, else the reason; the last one stays)."""

    def __init__(self, tmp, minutes=60, clock=None):
        self.folder, self.root, self.proc = tmp / "boot", tmp / "trainer", tmp / "proc"
        self.env = tmp / "environment"
        self.rt_folder = tmp / "rt-boot"  # MT: RulZ AI Trainer's timer, only there when a test makes it
        for d in (self.folder, self.root, self.proc):
            d.mkdir(parents=True)
        self.minutes, self.clock = minutes, clock or types.SimpleNamespace(t=T0)
        self.disk_full = False
        self.set_by = 0.0  # how much the wall clock was set forward since
        self.asked, self.answers, self.on_stop = [], [""], lambda: None
        self.starts, self.next_pid, self.timer = 0, 100, None
        self.start_container()

    # -- the machine

    @property
    def t(self):
        return self.clock.t

    def process(self, *cmdline, pid=None):
        if pid is None:
            self.next_pid += 1
            pid = self.next_pid
        (self.proc / str(pid)).mkdir(exist_ok=True)
        (self.proc / str(pid) / "cmdline").write_bytes("\0".join(cmdline).encode() + b"\0")
        return pid

    def kill(self, pid):
        shutil.rmtree(self.proc / str(pid), ignore_errors=True)

    def start_container(self):
        """A start of the container: every process is gone, the first one is new, the start command runs."""
        for d in list(self.proc.iterdir()):
            shutil.rmtree(d)
        self.starts += 1
        (self.proc / "1").mkdir()
        fields = ["S"] + ["0"] * 18 + [str(1000 * self.starts)] + ["0"] * 10
        (self.proc / "1" / "stat").write_text("1 (init (x) y) " + " ".join(fields) + "\n")
        (self.proc / "1" / "environ").write_bytes(b"A=1\0")
        (self.proc / "sys" / "kernel" / "random").mkdir(parents=True)
        (self.proc / "sys" / "kernel" / "random" / "boot_id").write_text("host-1\n")
        self.start_program()

    def start_program(self):
        """The loop starts the program (again), which looks at once."""
        module = program()
        module.time = types.SimpleNamespace(time=lambda: self.t, monotonic=lambda: self.t - self.set_by - T0 / 2)
        self.module = module
        self.timer = module.Timer(str(self.folder), str(self.minutes), str(self.root), str(self.proc), str(self.env))
        self.timer.stop = self.stop
        self.process("python3", f"{boot.FOLDER}/boot.py", str(self.minutes), pid=os.getpid())  # what state.json names
        if self.disk_full:
            self.fill_disk()
        self.timer.tick()

    def stop(self):
        self.asked.append(self.t)
        self.on_stop()
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def run(self, seconds, every=300):
        """Time goes by: looks every 15 seconds in the last ten minutes of it, before that `every` so many seconds (the
        real program always looks every 15; the tests are to be fast)."""
        end = self.t + seconds
        while self.t + LOOK <= end:
            self.clock.t += every if end - self.t > 600 else LOOK
            self.timer.tick()
        self.clock.t = end

    def fill_disk(self):
        """Nothing can be written there any more (reading still works)."""
        def no_open(path, mode="r", **kw):
            if mode != "r":
                raise OSError(28, "No space left on device")
            return open(path, mode, **kw)
        self.disk_full = True
        self.module.open = no_open

    def look(self):
        self.timer.tick()
        return self.state["phase"]

    @property
    def state(self):
        return json.loads((self.folder / "state.json").read_text())

    def set_clock(self, by):
        self.clock.t += by
        self.set_by += by

    # -- files there

    def put(self, path, data, at=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        os.utime(path, (at or self.t, at or self.t))
        return path

    def touch(self, name):
        self.put(self.folder / name, "")

    def start_run(self):
        pid = self.process("/workspace/RulzMusicTrainer/venv/bin/python", "-m", "rulzmusic.train")
        self.put(self.root / ".webui_job.json", {"pid": pid, "job_dir": "output/a"})
        return pid

    def start_test(self, state="running"):  # MT: a LoRA test of RulZ AI Trainer beside this app
        pid = self.process("python", "test.py")
        self.put(self.root.parent / "RulzTrainer" / "output" / "_tests" / "t1" / "status.json", {"pid": pid, "state": state})
        return pid

    def arm(self, **more):
        pid = self.process("python", "/workspace/RulzMusicTrainer/output/_watchdog/watch.py", "--root", "x")
        self.put(self.root / "output" / "_watchdog" / "state.json", dict({"armed": True, "fired": False, "pid": pid},
                                                                         **more))
        return pid

    # -- this PC, over ssh

    def pc(self, line):
        """What one of the two shell lines does there (test_the_shell_lines_do_what_the_tests_machine_does holds it
        to the real ones); any other line prints nothing."""
        done = False
        if boot.RT_CONTACT in line and self.rt_folder.is_dir():  # MT: RulZ AI Trainer's timer is told too
            self.put(self.rt_folder / "contact", "")
        if line == boot.CONTACT_LINE:
            if not self.folder.is_dir():
                return b""
            self.touch("contact")
            (self.folder / "off").unlink(missing_ok=True)
            done = True
        elif line == boot.OFF_LINE:
            self.folder.mkdir(exist_ok=True)
            self.touch("off")
            done = True
        else:
            return b""
        state = cmdline = ""
        try:
            state = (self.folder / "state.json").read_text()
            cmdline = (self.proc / str(json.loads(state)["pid"]) / "cmdline").read_text()
        except (OSError, ValueError):
            pass
        return f"Welcome to vast.ai\nRULZ_BOOT {int(boot.MARK in cmdline)} {int(done)} {state}\n".encode()

    def contact(self):
        return boot.parse_answer(self.pc(boot.CONTACT_LINE))

    @contextmanager
    def agent_here(self):
        """rulz_agent.py running on this machine (its boot timer part). It touches with the real clock: the files get
        the machine's time afterwards."""
        was = agent.BOOT_DIR, agent.PROC, agent.RT_BOOT_DIR
        agent.BOOT_DIR, agent.PROC, agent.RT_BOOT_DIR = self.folder, self.proc, self.rt_folder
        try:
            yield agent
        finally:
            agent.BOOT_DIR, agent.PROC, agent.RT_BOOT_DIR = was
            for path in (self.folder / "contact", self.folder / "off", self.rt_folder / "contact"):
                if path.exists() and path.stat().st_mtime > self.t + 10 ** 7:
                    os.utime(path, (self.t, self.t))


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


# ---------------------------------------------------------------- packing


def tree_of(source):
    tree = ast.parse(source)
    if ast.get_docstring(tree):
        tree.body = tree.body[1:]
    return ast.dump(tree)


def test_the_start_command_is_small_enough_and_leaves_room_for_a_templates_own():
    whole = boot.start_command(1440, rulz_market.BUILTIN_ONSTART)
    assert len(whole.encode()) <= 4000
    assert whole.endswith("\n" + rulz_market.BUILTIN_ONSTART) and boot.MARK in whole
    assert boot.ONSTART_LIMIT == 4048
    assert boot.own_problem("x" * 1000) == "" and len(boot.start_command(1440, "x" * 1000).encode()) <= 4048
    room = 4048 - len(boot.timer_command(1440).encode()) - 1
    assert boot.own_problem("x" * room) == "" and "too long" in boot.own_problem("x" * (room + 1))
    assert len(boot.start_command(1440, "x" * room).encode()) == 4048


def test_what_is_packed_is_the_program_and_packs_the_same_every_time(monkeypatch):
    unpacked = gzip.decompress(base64.b64decode(boot.packed_source())).decode()
    assert unpacked == boot.small_source()
    assert tree_of(unpacked) == tree_of(boot.BOOT_PROGRAM)  # only comments and spaces went
    first = boot.packed_source()
    monkeypatch.setattr(boot, "BOOT_PROGRAM", boot.BOOT_PROGRAM.replace("\n", "\r\n"))  # a Windows checkout
    boot.packed_source.cache_clear()
    again = boot.packed_source()
    boot.packed_source.cache_clear()
    assert again == first
    assert "'" not in first and not set(boot.timer_command(60)) & {"\n", "\r"}


def test_the_constants_the_agent_repeats_are_the_same():
    assert agent.BOOT_DIR.as_posix() == boot.FOLDER and agent.BOOT_MARK == boot.MARK and boot.MARK in boot.FOLDER
    assert agent.RT_BOOT_DIR.as_posix() == boot.RT_FOLDER
    assert (boot.FOLDER, boot.MARK, boot.RT_FOLDER) == (mi.BOOT_FOLDER, mi.BOOT_MARK, mi.RT_BOOT_FOLDER)
    assert rulz_remote.REMOTE_DIR == "/workspace/RulzMusicTrainer" and f'root="{rulz_remote.REMOTE_DIR}"' in boot.BOOT_PROGRAM
    assert f'"{boot.STOP_FAILED}: ' in boot.BOOT_PROGRAM


def test_the_program_runs_on_an_older_python_than_ours():
    ast.parse(boot.BOOT_PROGRAM, feature_version=(3, 7))


# ---------------------------------------------------------------- nobody connects


def test_a_pc_that_never_connects_gets_exactly_one_accepted_stop_at_the_wait_and_not_earlier(box):
    box.run(HOUR - 2 * LOOK)
    assert box.asked == [] and box.state["phase"] == "waiting" and box.state["minutes"] == 60
    box.run(4 * LOOK)
    assert len(box.asked) == 1 and HOUR <= box.asked[0] - T0 <= HOUR + 2 * LOOK
    st = box.state
    assert set(st) == {"v", "pid", "minutes", "phase", "since", "last", "asked"}
    assert st["phase"] == "stopping" and st["asked"] == box.asked[0] and st["last"] == ""
    box.run(500)
    assert len(box.asked) == 1


def test_an_accepted_stop_that_did_not_happen_is_asked_again_after_ten_minutes(box):
    box.run(HOUR + 25 * 60, every=LOOK)
    gaps = [b - a for a, b in zip(box.asked, box.asked[1:])]
    assert len(box.asked) == 3 and all(600 <= g <= 600 + LOOK for g in gaps)
    box.contact()
    box.run(50 * 60)
    assert len(box.asked) == 3 and box.state["phase"] == "waiting"  # somebody is in contact


def test_a_contact_just_before_the_end_gives_a_full_new_wait(box):
    box.run(HOUR - LOOK)
    assert box.contact()["phase"] == "waiting"
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR


@pytest.mark.parametrize("line", [boot.CONTACT_LINE, boot.OFF_LINE], ids=["contact", "off"])
def test_the_race_the_pc_writes_between_stopping_and_the_second_look_nothing_is_stopped(box, line):
    box.run(HOUR - LOOK)
    write, answers = box.module.write, []

    def writes(path, data):
        write(path, data)
        if data.get("phase") == "stopping" and not answers:
            box.clock.t += 1  # (the second look is later than the first)
            answers.append(boot.parse_answer(box.pc(line)))
    box.module.write = writes
    box.run(2 * LOOK)
    assert answers[0]["phase"] == "stopping"  # the PC saw it, and the program saw the PC
    assert box.asked == []
    box.run(LOOK)
    assert box.state["phase"] == ("waiting" if line == boot.CONTACT_LINE else "off")


def test_the_race_the_other_way_the_pc_that_comes_after_the_second_look_reads_stopping(box):
    box.run(HOUR - LOOK)
    seen = []
    box.on_stop = lambda: seen.append(box.contact())
    box.run(2 * LOOK)
    assert len(box.asked) == 1 and seen[0]["phase"] == "stopping"


def test_a_second_look_that_fails_stops_nothing(box):
    box.run(HOUR - LOOK)
    real = box.module.mtime

    def broken(path):
        if path.endswith("contact"):
            raise PermissionError(KEY)
        return real(path)
    box.module.mtime = broken
    box.run(10 * LOOK)
    assert box.asked == [] and box.state["last"] == "Look failed: PermissionError"
    box.module.mtime = real
    box.run(LOOK)
    assert len(box.asked) == 1  # nobody had connected: the next good look goes on


def test_only_a_missing_file_is_not_there(box):
    assert box.module.mtime(str(box.folder / "contact")) == 0

    def denied(path):
        raise PermissionError()
    box.module.os = types.SimpleNamespace(stat=denied)
    with pytest.raises(PermissionError):
        box.module.mtime("x")


# ---------------------------------------------------------------- crashes and restarts


def test_a_crash_of_the_program_goes_on_with_the_same_wait(box):
    for _ in range(5):
        box.run(11 * 60)
        box.start_program()
    assert box.asked == []
    box.run(5 * 60 + LOOK)
    assert len(box.asked) == 1 and box.asked[0] - T0 <= HOUR + 2 * LOOK
    box.start_program()  # a crash after an accepted stop does not ask again at once
    box.run(300)
    assert len(box.asked) == 1


def test_a_new_start_of_the_container_is_a_new_wait(box):
    box.run(HOUR - 60)
    box.clock.t += 5 * HOUR  # stopped for hours
    box.start_container()
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] >= at + HOUR


def test_a_host_that_rebooted_is_a_new_start_even_with_the_same_start_time(box):
    box.run(HOUR - 60)
    (box.proc / "sys" / "kernel" / "random" / "boot_id").write_text("host-2\n")
    box.start_program()
    box.run(HOUR - LOOK)
    assert box.asked == []


def test_without_proc_the_program_still_waits_and_stops(box):
    shutil.rmtree(box.proc / "1")
    shutil.rmtree(box.proc / "sys")
    box.start_program()
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1


def test_takeover_by_the_watchdog_and_a_restart_after_it(box):
    box.run(10 * 60)
    box.arm()
    box.run(5 * HOUR)
    assert box.state["phase"] == "standby" and box.asked == []
    box.start_container()  # supervisor starts the watchdog again, which writes its new pid
    box.run(60)
    assert box.state["phase"] == "waiting"
    box.arm()
    box.run(5 * HOUR)
    assert box.state["phase"] == "standby" and box.asked == []


def test_a_machine_started_again_after_its_watchdog_fired_stops_when_nobody_connects(box):
    box.arm()
    box.run(HOUR)
    box.start_container()
    box.arm(fired=True, spent=True)
    at = box.t
    box.run(HOUR + 2 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] >= at + HOUR


# ---------------------------------------------------------------- who guards


@pytest.mark.parametrize("more", [{"fired": True}, {"armed": False}])
def test_a_watchdog_that_fired_or_was_disarmed_does_not_guard(box, more):
    box.arm(**more)
    assert box.look() == "waiting"
    box.run(HOUR + LOOK)
    assert len(box.asked) == 1


def test_a_dead_watchdog_does_not_guard_and_the_wait_begins_when_it_died(box):
    pid = box.arm()
    box.run(3 * HOUR)
    box.kill(pid)
    at = box.t
    box.run(HOUR - LOOK)
    assert box.state["phase"] == "waiting" and box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK
    box.process("python", "other.py", pid=pid)  # its pid given to something else
    assert box.look() == "stopping"


def test_off_stops_nothing_and_taken_away_again_it_is_a_full_wait(box):
    box.touch("off")
    box.run(30 * HOUR)
    assert box.asked == [] and box.state["phase"] == "off"
    (box.folder / "off").unlink()
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == [] and box.state["phase"] == "waiting"
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK


def test_off_wins_over_the_watchdog_and_survives_a_restart(box):
    box.arm()
    box.touch("off")
    assert box.look() == "off"
    box.start_container()
    box.run(3 * HOUR)
    assert box.state["phase"] == "off" and box.asked == []


# ---------------------------------------------------------------- in use without the PC


@pytest.mark.parametrize("what", ["start_run", "start_test"])
def test_a_run_or_a_lora_test_keeps_the_machine_and_the_wait_begins_at_its_end(box, what):
    pid = getattr(box, what)()
    box.run(10 * HOUR)
    assert box.asked == []
    box.kill(pid)
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK


@pytest.mark.parametrize("installed", [True, False], ids=["beside this one", "alone"])
@pytest.mark.parametrize("name", [".webui_job.json", ".webui_race_job.json", ".webui_prep_job.json",
                                  ".webui_encode_job.json", ".webui_tryit_job.json"])
def test_a_job_of_another_rulz_trainer_on_the_machine_keeps_it_too(box, name, installed):
    """RulZ AI Trainer may be installed beside this trainer, or on a machine where this one's install never came."""
    if installed:
        box.root.mkdir(parents=True, exist_ok=True)
    other = box.root.parent / "RulzTrainer"
    pid = box.process("/venv/main/bin/python", "train.py")
    box.put(other / name, {"pid": pid, "job_dir": "output/a"})
    box.put(other / ".webui_settings.json", {"pid": box.process("python", "webui.py")})  # no job
    box.run(10 * HOUR)
    assert box.asked == []
    box.kill(pid)
    box.run(HOUR + 2 * LOOK)
    assert len(box.asked) == 1


def test_a_finished_test_whose_process_lives_is_no_use(box):
    box.start_test(state="done")
    box.run(HOUR + LOOK)
    assert len(box.asked) == 1


def test_a_stale_pid_from_before_the_restart_is_no_use_whatever_has_it_now(box):
    pid = box.start_run()
    box.run(HOUR)
    box.start_container()
    box.process("python", "-m", "jupyter", pid=pid)
    box.run(HOUR + 2 * LOOK)
    assert len(box.asked) == 1
    box.put(box.root / ".webui_job.json", {"pid": pid})  # (the same pid in a file of this start counts)
    assert box.look() == "waiting"


@pytest.mark.parametrize("text", ["", "{", "[1, 2]", "null", '{"pid": null}', '{"pid": "x\\u0000y"}', "\x00\xff"])
def test_unreadable_json_is_not_in_use_and_hides_no_other_file(box, text):
    for path in (".webui_job.json", "output/_tests/a/status.json", "output/_watchdog/state.json"):
        box.put(box.root / path, text)
    assert box.look() == "waiting" and box.state["last"] == ""
    box.put(box.root / "output" / "_tests" / "b" / "status.json",
            {"pid": box.process("python", "t.py"), "state": "running"})
    box.run(3 * HOUR)
    assert box.asked == []


def test_one_unreadable_look_at_a_run_does_not_stop_it(box):
    pid = box.start_run()
    box.run(5 * HOUR)
    box.put(box.root / ".webui_job.json", "{")
    box.run(2 * LOOK)
    assert box.asked == []
    box.put(box.root / ".webui_job.json", {"pid": pid})
    box.run(5 * HOUR)
    assert box.asked == []


# ---------------------------------------------------------------- a stop that does not work


def test_refused_stops_are_asked_again_every_minute_for_ever_and_never_called_a_success(box):
    box.answers = ["Stop failed: 401"]
    box.run(3 * HOUR, every=LOOK)
    gaps = [b - a for a, b in zip(box.asked, box.asked[1:])]
    assert len(box.asked) > 100 and all(60 <= g <= 60 + LOOK for g in gaps)
    assert box.state["phase"] == "stopping" and box.state["asked"] == 0 and box.state["last"] == "Stop failed: 401"
    answer = box.contact()
    assert answer["stop_failed"] is True
    box.look()
    assert box.contact()["stop_failed"] is True and box.state["phase"] == "waiting"  # still known at the next contact


def test_a_network_that_was_down_and_is_back(box):
    box.answers = ["Stop failed: URLError"] * 5 + [""]
    box.run(HOUR + 9 * 60)
    assert len(box.asked) == 6 and box.state["last"] == "" and box.state["asked"] == box.asked[-1]


def http(module, outcome):
    """vast.ai for the program's own stop request: `outcome` a body, or an exception."""
    sent = []

    def urlopen(request, timeout=None):
        sent.append((request, timeout))
        if isinstance(outcome, BaseException):
            raise outcome
        return io.BytesIO(outcome)
    module.urlopen = urlopen
    return sent


@pytest.fixture
def stopper(box, monkeypatch):
    for name in ("CONTAINER_ID", "CONTAINER_API_KEY", "VAST_CONTAINERLABEL"):
        monkeypatch.delenv(name, raising=False)
    del box.timer.stop  # the program's own
    return box


def test_the_stop_request_is_the_watchdogs_with_the_key_in_a_header_only(stopper):
    stopper.put(stopper.env, f"# x\nexport CONTAINER_ID='77'\nCONTAINER_API_KEY=\"{KEY}\"\n")
    sent = http(stopper.module, b'{"success": true}')
    assert stopper.timer.stop() == ""
    request, timeout = sent[0]
    assert request.get_method() == "PUT" and request.full_url == "https://console.vast.ai/api/v0/instances/77/"
    assert json.loads(request.data) == {"state": "stopped"} and timeout == 30
    assert request.get_header("Authorization") == "Bearer " + KEY and KEY not in request.full_url


def test_id_and_key_from_the_first_process_and_the_label(stopper):
    (stopper.proc / "1" / "environ").write_bytes(f"VAST_CONTAINERLABEL=C.88\0CONTAINER_API_KEY={KEY}\0".encode())
    sent = http(stopper.module, b'{"success": true}')
    assert stopper.timer.stop() == "" and sent[0][0].full_url.endswith("/instances/88/")


@pytest.mark.parametrize("outcome, why", [
    (urllib.error.HTTPError(f"https://x/{KEY}", 401, f"no {KEY}", {}, None), "401"),
    (urllib.error.URLError(f"no route with {KEY}"), "URLError"), (TimeoutError(KEY), "TimeoutError"),
    (b'{"success": false, "msg": "' + KEY.encode() + b'"}', "refused"), (b"<html>", "JSONDecodeError"),
    (b"[]", "TypeError"), (b"{}", "KeyError")], ids=lambda x: x if isinstance(x, str) else "")
def test_a_stop_that_is_not_clearly_accepted_is_none_and_says_why_without_the_key(stopper, outcome, why):
    stopper.put(stopper.env, f"CONTAINER_ID=77\nCONTAINER_API_KEY={KEY}\n")
    http(stopper.module, outcome)
    stopper.run(HOUR + LOOK)
    st = stopper.state
    assert st["phase"] == "stopping" and not st["asked"] and st["last"] == f"Stop failed: {why}"
    assert KEY not in json.dumps(st) and "http" not in json.dumps(st)


@pytest.mark.parametrize("env", ["", f"CONTAINER_API_KEY={KEY}\n", "CONTAINER_ID=77\n",
                                 f"CONTAINER_ID=x\nCONTAINER_API_KEY={KEY}"], ids=["none", "no id", "no key", "bad id"])
def test_without_a_key_or_an_id_nothing_is_sent_and_it_keeps_asking(stopper, env):
    stopper.put(stopper.env, env)
    sent = http(stopper.module, b'{"success": true}')
    stopper.run(HOUR + 10 * 60)
    assert sent == [] and stopper.state["last"].startswith("Stop failed: no CONTAINER_ID")
    stopper.put(stopper.env, f"CONTAINER_ID=77\nCONTAINER_API_KEY={KEY}\n")
    stopper.run(90)
    assert len(sent) == 1 and stopper.state["asked"]


# ---------------------------------------------------------------- clock and disk


@pytest.mark.parametrize("by", [-30 * HOUR, -2 * HOUR, 2 * HOUR, 300 * HOUR])
def test_a_clock_that_is_set_stops_nothing_early_and_does_not_hold_the_stop_for_ever(box, by):
    box.run(20 * 60)
    box.contact()
    box.run(60)
    box.set_clock(by)
    box.look()
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK


def test_a_clock_set_back_while_the_program_was_down(box):
    box.run(20 * 60)
    box.contact()
    box.set_clock(-30 * HOUR)
    box.start_program()
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK


@pytest.mark.parametrize("by", [-30 * HOUR, 30 * HOUR])
def test_a_run_that_is_going_when_the_clock_is_set_is_still_seen(box, by):
    box.run(60)
    box.start_run()
    box.run(HOUR)
    box.set_clock(by)
    box.run(10 * HOUR)
    assert box.asked == []


def test_a_full_disk_never_stops_a_machine_in_use_and_never_ends_the_program(box):
    box.run(60)
    pid = box.start_run()
    box.fill_disk()
    box.run(10 * HOUR)
    assert box.asked == []
    box.kill(pid)
    box.run(HOUR - LOOK)
    assert box.asked == []  # `used` could not be touched: the process has its own copy
    box.run(3 * LOOK)
    assert len(box.asked) == 1  # nobody in contact: it stops, although "stopping" could not be written
    assert box.state["phase"] == "waiting"
    box.run(9 * 60)
    assert len(box.asked) == 1


def test_a_disk_that_is_full_from_the_start_of_the_container(box):
    box.run(HOUR)
    asked = len(box.asked)
    box.clock.t += HOUR
    box.fill_disk()
    box.start_container()
    box.run(HOUR - LOOK)
    assert len(box.asked) == asked
    box.touch("contact")  # (a touch can work on a full disk)
    box.run(HOUR - LOOK)
    assert len(box.asked) == asked
    box.run(3 * LOOK)
    assert len(box.asked) == asked + 1


def test_a_write_that_fails_half_way_leaves_the_old_file_whole(box):
    path = box.folder / "state.json"
    box.look()
    before = path.read_text()

    def half(data, f):
        f.write('{"v": 1, "ph')
        raise OSError(28, "No space left on device")
    box.module.json = types.SimpleNamespace(loads=json.loads, dump=half)
    box.run(HOUR + LOOK)
    assert path.read_text() == before and len(box.asked) == 1


def test_a_look_that_fails_is_noted_and_the_loop_goes_on(box):
    real = box.timer.busy
    box.timer.busy = lambda: 1 / 0
    box.run(2 * HOUR)
    assert box.asked == [] and box.state["last"] == "Look failed: ZeroDivisionError"
    box.timer.busy = real
    box.run(2 * LOOK)
    assert len(box.asked) == 1


# ---------------------------------------------------------------- the program itself


def lock_that(monkeypatch, error):
    def flock(f, how):
        assert how == 6  # LOCK_EX | LOCK_NB
        raise error
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(flock=flock))


def test_a_second_copy_ends_at_once(box, monkeypatch):
    module = program()
    module.__file__ = str(box.folder / "boot.py")
    lock_that(monkeypatch, BlockingIOError())
    module.Timer = None  # (a copy that went on would fail here)
    assert module.main() == 0


def test_a_lock_that_cannot_be_had_does_not_keep_the_program_from_running(box, monkeypatch):
    class Ran(BaseException):
        pass

    def ran(*args):
        raise Ran(*args)
    module = program()
    module.__file__ = str(box.folder / "boot.py")
    lock_that(monkeypatch, OSError(95, "not supported"))
    monkeypatch.setattr(sys, "argv", ["boot.py", "45"])
    module.Timer = ran
    with pytest.raises(Ran) as e:
        module.main()
    assert e.value.args == (str(box.folder), "45")


def test_the_program_runs_for_real_and_a_second_one_ends(box):
    """As the start command starts it: `python boot.py MINUTES` (the test's folders as further arguments). No key there
    and a wait of a day: it can stop nothing."""
    for name in ("state.json", "boot"):  # (of the fake clock)
        (box.folder / name).unlink()
    (box.folder / "boot.py").write_text(boot.small_source(), encoding="utf-8", newline="\n")
    command = [sys.executable, str(box.folder / "boot.py"), "1440", str(box.root), str(box.proc), str(box.env)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CONTAINER", "VAST"))}
    quiet = {"env": env, "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    first = subprocess.Popen(command, **quiet)
    try:
        end = time.time() + 15
        while time.time() < end and not (box.folder / "state.json").exists():
            time.sleep(0.05)
        assert box.state["phase"] == "waiting" and box.state["minutes"] == 1440
        assert first.poll() is None
        if sys.platform != "win32":
            assert subprocess.run(command, timeout=15, **quiet).returncode == 0
            assert first.poll() is None
    finally:
        first.kill()
        first.wait()


# ---------------------------------------------------------------- the start command in a real shell


def find_shells():
    if sys.platform != "win32":
        return [p for p in (shutil.which("sh"), shutil.which("bash")) if p]
    git = shutil.which("git")  # (never System32's bash.exe: that is WSL)
    for parent in Path(git).resolve().parents if git else ():
        if (parent / "bin" / "bash.exe").is_file():
            return [str(parent / "bin" / "bash.exe")]
    return []


SHELLS = find_shells()
needs_shell = pytest.mark.skipif(not SHELLS, reason="no sh or bash on this computer")


class Start:
    """A start command as a file on a machine whose folder is in a temp folder and whose python3 is a stand-in: it
    notes its arguments, waits for `release`, and ends with 0 (so the loop ends)."""

    def __init__(self, tmp, shell):
        self.tmp, self.shell, self.folder = tmp, shell, tmp / "root" / "boot"
        (tmp / "bin").mkdir()
        t = tmp.as_posix()
        self.python(f'echo "$@" > "{t}/args"\nn=0\nwhile [ ! -f "{t}/release" ] && [ $n -lt 200 ]; do sleep 0.05; '
                    f'n=$((n+1)); done\necho x > "{t}/ended"\n')

    def python(self, text):
        path = self.tmp / "bin" / "python3"
        path.write_text("#!/bin/sh\n" + text + "exit 0\n", encoding="utf-8", newline="\n")
        path.chmod(0o755)

    def run(self, command, *flags, folder=None, change=lambda text: text):
        script = self.tmp / "onstart.sh"
        script.write_bytes(change(command.replace(boot.FOLDER, (folder or self.folder).as_posix())).encode("utf-8"))
        env = dict(os.environ, PATH=str(self.tmp / "bin") + os.pathsep + os.environ["PATH"])
        try:  # a background process that held the output, or a script that waited for it, would not end in time
            return subprocess.run([self.shell, *flags, script.as_posix()], capture_output=True, text=True, timeout=8,
                                  env=env, cwd=str(self.tmp), stdin=subprocess.DEVNULL)
        finally:
            self.early = (self.tmp / "ended").exists()
            (self.tmp / "release").write_text("")

    def started(self):
        end = time.time() + 8
        while time.time() < end and not (self.tmp / "ended").exists():
            time.sleep(0.02)
        assert (self.tmp / "ended").exists(), "the program was not started"
        return (self.tmp / "args").read_text().split()


@pytest.fixture(params=SHELLS or [None], ids=lambda p: Path(p).stem if p else "none")
def start(request, tmp_path):
    if request.param is None:
        pytest.skip("no sh or bash on this computer")
    return Start(tmp_path, request.param)


@pytest.mark.parametrize("own", ["echo mine; wait; exit 7", "#!/bin/bash\necho mine\nexit 7\n",
                                 "set -eu\necho mine\nexec sh -c 'exit 7'"], ids=["wait", "shebang", "set-e"])
def test_the_templates_own_command_runs_at_once_after_ours_and_its_exit_code_is_kept(start, own):
    done = start.run(boot.start_command(45, own))
    assert not start.early  # ours was still going: nothing waited for it
    assert done.returncode == 7 and done.stdout == "mine\n" and done.stderr == ""
    assert start.started() == [start.folder.as_posix() + "/boot.py", "45"]
    assert (start.folder / "boot.py").read_bytes().decode() == boot.small_source()
    compile((start.folder / "boot.py").read_text(), "boot.py", "exec")
    assert not (start.folder / "new").exists()


def test_a_folder_that_cannot_be_made_and_errexit_do_not_keep_the_templates_command_from_running(start):
    (start.tmp / "file").write_text("")
    done = start.run(boot.start_command(45, "#!/bin/bash -eu\necho mine"), "-eu", folder=start.tmp / "file" / "boot")
    assert done.returncode == 0 and done.stdout == "mine\n" and done.stderr == ""


def test_a_broken_unpack_keeps_the_program_that_is_there(start):
    start.folder.mkdir(parents=True)
    (start.folder / "boot.py").write_text("old")
    done = start.run(boot.start_command(45), change=lambda t: t.replace("base64 -d", "head -c 100"))
    assert done.returncode == 0
    start.started()
    assert (start.folder / "boot.py").read_text() == "old"


def test_without_any_python_the_rest_still_runs(start):
    def none(text):  # (and the loop, which would go on looking for one, ends)
        return text.replace("command -v python3", "command -v no-such-python").replace("/venv/main/", "/no/venv/") \
            .replace("sleep 15", "exit")
    done = start.run(boot.start_command(45, "echo mine"), change=none)
    assert done.returncode == 0 and done.stdout == "mine\n" and done.stderr == ""


def test_a_program_that_crashes_is_started_again_and_one_that_ends_well_is_not(start):
    t = start.tmp.as_posix()
    start.python(f'echo x >> "{t}/runs"\n[ $(wc -l < "{t}/runs") -ge 3 ] || exit 1\necho a > "{t}/args"\n'
                 f'echo x > "{t}/ended"\n')
    start.run(boot.start_command(45), change=lambda text: text.replace("sleep 15", "sleep 0.05"))
    start.started()
    time.sleep(0.4)
    assert len((start.tmp / "runs").read_text().splitlines()) == 3


@needs_shell
@pytest.mark.parametrize("line", [boot.CONTACT_LINE, boot.OFF_LINE], ids=["contact", "off"])
@pytest.mark.parametrize("there", ["nothing", "folder", "running", "dead", "is off"])
def test_the_shell_lines_do_what_the_tests_machine_does(box, line, there):
    if there == "is off":
        box.touch("off")
    if there in ("running", "dead", "is off"):
        box.look()
    if there == "dead":
        box.kill(os.getpid())
    if there == "nothing":
        shutil.rmtree(box.folder)
    if there == "folder":  # the program is not up yet
        (box.folder / "state.json").unlink()
    real = line.replace(boot.RT_FOLDER, box.rt_folder.as_posix()).replace(boot.FOLDER, box.folder.as_posix()).replace("/proc/", box.proc.as_posix() + "/")
    done = subprocess.run([SHELLS[0], "-c", real], capture_output=True, timeout=15, stdin=subprocess.DEVNULL)
    assert done.returncode == 0 and done.stderr == b""
    answer = boot.parse_answer(done.stdout)
    if there == "nothing" and line == boot.CONTACT_LINE:
        assert answer is None and not box.folder.exists()  # it makes no folder
        assert boot.parse_answer(box.pc(line)) is None
        return
    files = sorted(p.name for p in box.folder.iterdir() if p.name in ("contact", "off"))
    assert files == (["contact"] if line == boot.CONTACT_LINE else ["off"]) and answer["done"] is True
    assert answer["alive"] is (there in ("running", "is off"))
    assert answer == boot.parse_answer(box.pc(line))


# ---------------------------------------------------------------- shebangs and templates it does not fit


@pytest.mark.parametrize("first", ["#!/bin/bash", "#!/bin/sh", "#!/usr/bin/env bash", "#!/bin/bash -e", "#! /bin/sh -eu",
                                   "#!/usr/bin/env -S bash -e", "#!/usr/local/bin/bash", "#!/bin/bash\r"])
def test_a_shell_shebang_stays_first_and_the_rest_is_kept_byte_for_byte(first):
    rest = "echo 'a  b'\r\n\texport X=\"" + chr(233) + "$1\" \\\n  && y\n\n"
    whole = boot.start_command(60, first + "\n" + rest)
    head, ours, tail = whole.split("\n", 2)
    assert head == first and ours == boot.timer_command(60) and tail == rest
    assert boot.start_command(60, first).startswith(first + "\n(")  # only a shebang


def test_no_start_command_is_ours_alone_and_text_without_a_shebang_follows_ours():
    assert boot.start_command(60, "") == boot.start_command(60, None) == boot.timer_command(60)
    assert boot.start_command(60, " x\n") == boot.timer_command(60) + "\n x\n"
    assert boot.own_problem(None) == boot.own_problem("", "ssh_direc ssh_proxy") == boot.own_problem(5) == ""


@pytest.mark.parametrize("first", ["#!/usr/bin/python3", "#!/usr/bin/env python3", "#!/bin/zsh", "#!/usr/bin/fish",
                                   "#!/usr/bin/env -S python3 -u bash", "#!", "#!/bin/bashful"])
def test_another_shebang_is_a_problem_and_its_text_is_not_in_the_sentence(first):
    problem = boot.own_problem(first + "\nSECRET=abc")
    assert "not a shell script" in problem and "SECRET" not in problem and first not in problem
    with pytest.raises(ValueError) as e:
        boot.start_command(60, first + "\nSECRET=abc")
    assert "SECRET" not in str(e.value)


def test_a_template_without_a_start_command_at_all_is_a_problem():
    assert "does not use a start command" in boot.own_problem("", "args")
    assert boot.own_problem("", "jupyter_direc ssh_direc ssh_proxy") == ""


# ---------------------------------------------------------------- what this PC reads


def test_an_answer_is_found_between_other_lines_and_nothing_is_no_timer():
    state = {"v": 1, "pid": 5, "minutes": 60, "phase": "waiting", "since": 1.0, "last": "", "asked": 0}
    got = boot.parse_answer(f"Welcome\r\nRULZ_BOOT 1 1 {json.dumps(state)}\r\nbye".encode())
    assert got == {"alive": True, "phase": "waiting", "off": False, "minutes": 60, "stop_failed": False, "done": True}
    assert boot.parse_answer(b"") is None and boot.parse_answer(None) is None and boot.parse_answer(b"RULZ_BOOT x") is None
    for text in (b"RULZ_BOOT 0 1 ", b"RULZ_BOOT 1 1 {", b"RULZ_BOOT 1 1 [1]", b"RULZ_BOOT 1 1"):
        assert boot.parse_answer(text)["phase"] == ""


def test_a_phase_counts_only_while_the_program_lives():
    raw = {"phase": "standby", "last": "Stop failed: 401", "minutes": 45}
    assert boot.timer_state(raw)["phase"] == "" and not boot.timer_state(raw)["stop_failed"]
    assert boot.timer_state(dict(raw, alive=True)) == {"alive": True, "phase": "standby", "off": False, "minutes": 45,
                                                       "stop_failed": True}
    assert boot.timer_state(dict(raw, alive=True, phase="other"))["phase"] == ""


@pytest.mark.parametrize("why, ever", [("no CONTAINER_ID or CONTAINER_API_KEY", True), ("refused", True), ("401", True),
                                       ("403", True), ("404", True), ("429", False), ("408", False), ("500", False),
                                       ("503", False), ("URLError", False), ("TimeoutError", False)])
def test_a_stop_that_failed_for_a_reason_that_passes_counts_only_while_it_is_tried(why, ever):
    raw = {"alive": True, "last": f"Stop failed: {why}", "minutes": 45}
    assert boot.timer_state(dict(raw, phase="stopping"))["stop_failed"] is True
    for phase in ("waiting", "standby", "off"):
        assert boot.timer_state(dict(raw, phase=phase))["stop_failed"] is ever


def test_no_state_is_no_timer():
    assert boot.timer_state(None) is None


# ---------------------------------------------------------------- the agent on the machine


def test_the_agents_look_is_a_contact_and_carries_the_state(box):
    box.run(HOUR - LOOK)
    with box.agent_here() as a:
        state = a.boot_timer_contact()
    assert state["phase"] == "waiting" and state["alive"] is True and state["off"] is False
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.touch("off")
    with box.agent_here() as a:
        assert a.boot_timer_contact()["off"] is True
    assert (box.folder / "off").exists()  # a look takes no `off` away


def test_without_the_folder_the_agent_says_none_and_makes_none(box):
    shutil.rmtree(box.folder)
    with box.agent_here() as a:
        assert a.boot_timer_contact() is None
        a.boot_timer_off(True)
        a.boot_timer_off(False)
    assert not box.folder.exists()


def test_a_boot_timer_folder_that_makes_trouble_never_fails_the_look(box, monkeypatch):
    with box.agent_here() as a:
        (box.folder / "state.json").write_text("[1]")
        assert a.boot_timer_contact() == {"alive": False, "off": False}
        monkeypatch.setattr(a, "read_json", lambda *x: 1 / 0)
        assert a.boot_timer_contact() is None


def test_a_look_an_arm_and_a_disarm_of_the_agent(box, monkeypatch, capsys):
    (box.root / "output").mkdir()
    monkeypatch.chdir(box.root)
    monkeypatch.setattr(agent, "supervisorctl", lambda: None)
    monkeypatch.setattr(agent, "start_watch_process", lambda root: None)
    monkeypatch.setattr(agent, "WATCH_START_WAIT", 0.0)
    can = [(False, "no key")]
    monkeypatch.setattr(agent, "key_check", lambda: can[0])
    with box.agent_here() as a:
        assert a.main(["watchdog", "disarm"]) == 0
        assert (box.folder / "off").exists()
        a.main(["watchdog", "arm", "--idle-minutes", "60"])
        assert (box.folder / "off").exists()  # an arm that did not succeed changes nothing
        can[0] = (True, "")
        a.main(["watchdog", "arm", "--idle-minutes", "60"])
        assert not (box.folder / "off").exists() and (box.folder / "contact").exists()
        capsys.readouterr()
        a.main(["snapshot"])
        assert json.loads(capsys.readouterr().out)["boot_timer"]["phase"] == "waiting"
        a.BOOT_DIR = box.folder / "none"
        a.main(["snapshot"])
        assert json.loads(capsys.readouterr().out)["boot_timer"] is None


# ---------------------------------------------------------------- MT: this app's own jobs


# as rulzmusic/webui/jobs.py and the agent write them: no `state`, a pid, the folder, when it started
JOBS = [(".webui_job.json", "rulzmusic.train"), (".webui_race_job.json", "rulzmusic.race"),
        (".webui_prep_job.json", "rulzmusic.prepare"), (".webui_encode_job.json", "rulzmusic.train"),
        (".webui_tryit_job.json", "rulzmusic.tryit")]


@pytest.mark.parametrize("name, module", JOBS, ids=[m + n for n, m in JOBS])
def test_every_job_of_this_app_keeps_the_machine_while_the_pc_is_away(box, name, module):
    pid = box.process("/workspace/RulzMusicTrainer/venv/bin/python", "-m", module, "x")
    box.put(box.root / name, {"pid": pid, "job_dir": "/workspace/RulzMusicTrainer/output/x", "started": box.t,
                              "create_time": box.t})
    box.run(40 * HOUR, every=600)
    assert box.asked == []
    box.kill(pid)
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK


def test_the_job_records_are_the_ones_the_app_writes():
    jobs = pytest.importorskip("rulzmusic.webui.jobs")
    names = {v for k, v in vars(jobs).items() if k == "JOB_FILE" or k.endswith("_RECORD_FILE")}
    assert names == {n for n, _ in JOBS}
    assert {n for _, n in agent.embedded_watch().RECORDS} < names  # what busy() reads; Try it is not in it


class Race:
    """A whole race on the box: its runner, its folder (race.json as rulzmusic/race.py keeps it) and its runs."""

    def __init__(self, box, relative=False):
        self.box, self.folder = box, box.root / "output" / "race"
        self.runs = [{"name": f"race-{n}", "value": n, "job_dir": str(box.root / "output" / f"race-{n}"),
                      "state": "pending", "pid": None, "create_time": None} for n in (1, 2)]
        self.state = "pending"
        self.save()
        self.runner = box.process("/workspace/RulzMusicTrainer/venv/bin/python", "-m", "rulzmusic.race", "output/race")
        box.put(box.root / ".webui_race_job.json", {"pid": self.runner, "started": box.t, "create_time": box.t,
                                                    "job_dir": "output/race" if relative else str(self.folder)})

    def save(self):
        self.box.put(self.folder / "race.json", {"name": "race", "runs": self.runs, "state": self.state})

    def start(self, n):
        pid = self.box.process("/workspace/RulzMusicTrainer/venv/bin/python", "-m", "rulzmusic.train")
        self.state = "running"
        self.runs[n].update(state="running", pid=pid, create_time=self.box.t)
        self.save()
        return pid

    def end(self, n, state="done"):
        self.box.kill(self.runs[n]["pid"])
        self.runs[n].update(state=state, pid=None, create_time=None)
        self.save()


def test_a_race_keeps_the_machine_through_its_runs_and_between_them(box):
    race = Race(box)
    box.run(2 * HOUR)  # (the runner makes the first run ready)
    race.start(0)
    box.run(10 * HOUR)
    race.end(0)
    box.run(2 * HOUR)  # between two runs only the runner lives
    race.start(1)
    box.run(10 * HOUR)
    assert box.asked == []
    race.end(1)
    box.kill(race.runner)
    at = box.t
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1 and box.asked[0] - at >= HOUR - LOOK


@pytest.mark.parametrize("relative", [False, True], ids=["full path", "relative path"])
def test_the_run_of_a_race_whose_runner_died_keeps_the_machine(box, relative):
    """A paid run goes on when its runner is killed: the agent's busy() names it, and so does the timer."""
    race = Race(box, relative)
    pid = race.start(0)
    box.run(60)
    box.kill(race.runner)
    box.run(10 * HOUR)
    assert box.asked == []
    box.kill(pid)  # over, with nobody left to say so in race.json
    box.run(HOUR - LOOK)
    assert box.asked == []
    box.run(3 * LOOK)
    assert len(box.asked) == 1


def test_a_race_from_before_the_restart_is_no_use_whatever_has_its_pids_now(box):
    race = Race(box)
    pid = race.start(0)
    box.run(HOUR)
    box.start_container()
    for old in (pid, race.runner):
        box.process("python", "-m", "jupyter", pid=old)
    box.run(HOUR + 2 * LOOK)
    assert len(box.asked) == 1


def test_a_run_of_a_race_that_is_over_is_no_use_though_its_pid_lives(box):
    race = Race(box)
    race.start(0)
    box.kill(race.runner)
    race.runs[0]["state"] = "stopped"
    race.save()
    box.run(HOUR + 2 * LOOK)
    assert len(box.asked) == 1


@pytest.mark.parametrize("text", ["", "{", "[1]", '{"runs": 5}', '{"runs": {"a": 1}}', '{"runs": null}',
                                  '{"runs": [null, 5, "x", {}, {"state": "running"}, {"pid": [1], "state": []}]}'])
@pytest.mark.parametrize("job_dir", ["there", None, 7, "a\0b"])
def test_a_race_file_that_is_broken_is_not_in_use_and_fails_no_look(box, text, job_dir):
    """A look that fails stops nothing: a broken file must not leave the machine billing for ever."""
    race = Race(box)
    box.kill(race.runner)
    box.put(race.folder / "race.json", text)
    box.put(box.root / ".webui_race_job.json", {"pid": race.runner,
                                                "job_dir": str(race.folder) if job_dir == "there" else job_dir})
    box.run(HOUR + 2 * LOOK)
    assert len(box.asked) == 1 and box.state["last"] == ""


def test_what_the_agent_calls_a_busy_race_the_timer_does_too(box, monkeypatch):
    """The same files through the agent's own definition (its process checks answer from the box's /proc)."""
    watch = agent.embedded_watch()
    monkeypatch.setattr(watch, "pid_alive", lambda pid, *a, **k: (box.proc / str(pid) / "cmdline").exists())

    def both():
        return watch.busy(box.root, box.root.parent / "no-rt")["busy"], bool(box.timer.busy())
    assert both() == (False, False)
    race = Race(box)
    assert both() == (True, True)
    pid = race.start(0)
    box.kill(race.runner)
    assert both() == (True, True)
    box.kill(pid)
    assert both() == (False, False)


# ---------------------------------------------------------------- MT: an instance RulZ AI Trainer rented


RT_APP = REPO.parent / "RulzTrainer"


def rt_boot():
    """RulZ AI Trainer's own rulz_boot.py, as a module of another name (nothing of it goes on sys.path)."""
    path = RT_APP / "scripts" / "vast" / "rulz_boot.py"
    if not path.is_file():
        pytest.skip("RulZ AI Trainer's source tree is not present (the app on its own)")
    spec = importlib.util.spec_from_file_location("rt_rulz_boot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_two_apps_timers_share_no_name():
    rt = rt_boot()
    assert boot.RT_FOLDER == rt.FOLDER and boot.FOLDER != rt.FOLDER
    assert boot.MARK not in rt.start_command(60, "x") and rt.MARK not in boot.start_command(60, "x")
    assert boot.MARK not in rt.FOLDER and rt.MARK not in boot.FOLDER
    assert rt.FOLDER not in boot.OFF_LINE and boot.FOLDER not in rt.CONTACT_LINE + rt.OFF_LINE
    assert rt.FOLDER not in boot.CONTACT_LINE.replace(boot.RT_CONTACT, "")


class Shared:
    """An instance RulZ AI Trainer rented: its timer (the real program) runs there, this app's does not."""

    def __init__(self, tmp, clock=None):
        rt = rt_boot()
        self.box = Box(tmp / "shared", clock=clock)
        for p in list(self.box.folder.iterdir()):
            p.unlink()
        self.box.rt_folder, self.box.folder = self.box.folder, tmp / "shared" / "music-boot"
        module = types.ModuleType("rt_program")
        exec(compile(rt.small_source(), "<rt boot.py>", "exec"), module.__dict__)  # noqa: S102
        module.time = types.SimpleNamespace(time=lambda: self.box.t, monotonic=lambda: self.box.t - T0 / 2)
        self.timer = module.Timer(str(self.box.rt_folder), "60", str(self.box.root.parent / "RulzTrainer"),
                                  str(self.box.proc), str(self.box.env))
        self.timer.stop = self.box.stop
        self.timer.tick()

    def run(self, seconds):
        end = self.box.t + seconds
        while self.box.t < end:
            self.box.clock.t = min(end, self.box.t + 60)
            self.timer.tick()


def test_a_look_of_this_app_is_a_contact_for_the_other_apps_timer_and_touches_nothing_else(tmp_path):
    there = Shared(tmp_path)
    box = there.box
    (box.rt_folder / "off").write_text("theirs")
    before = {p.name: p.read_bytes() for p in box.rt_folder.iterdir()}
    with box.agent_here() as a:
        assert a.boot_timer_contact() is None  # this app has no timer there
        a.boot_timer_off(True)
        a.boot_timer_off(False)
    for line in (boot.CONTACT_LINE, boot.RT_CONTACT_LINE):
        box.pc(line)
    box.pc(boot.OFF_LINE)
    after = {p.name: p.read_bytes() for p in box.rt_folder.iterdir()}
    assert after.pop("contact") == b"" and after == before


@pytest.mark.parametrize("how", ["agent", "line"])
def test_hours_of_this_apps_work_on_the_other_apps_instance_are_not_stopped(tmp_path, how):
    """A long upload or install: RulZ AI Trainer is closed, nothing runs there yet, and this app looks in."""
    there = Shared(tmp_path)
    for _ in range(12):
        there.run(50 * MINUTES)
        if how == "line":
            there.box.pc(boot.RT_CONTACT_LINE)
        else:
            with there.box.agent_here() as a:
                a.boot_timer_contact()
    assert there.box.asked == []
    there.run(HOUR + 60)
    assert len(there.box.asked) == 1  # nobody any more: it is guarded again


MINUTES = 60


def test_a_run_of_this_app_on_the_other_apps_instance_is_not_stopped(tmp_path):
    there = Shared(tmp_path)
    there.box.start_run()
    there.run(20 * HOUR)
    assert there.box.asked == []


@needs_shell
@pytest.mark.parametrize("line", [boot.CONTACT_LINE, boot.RT_CONTACT_LINE], ids=["contact", "rt contact"])
@pytest.mark.parametrize("there", [True, False], ids=["its timer", "no timer"])
def test_the_real_shell_line_touches_the_other_apps_contact_only(box, line, there):
    if there:
        box.rt_folder.mkdir()
        (box.rt_folder / "off").write_text("theirs")
    real = line.replace(boot.RT_FOLDER, box.rt_folder.as_posix()).replace(boot.FOLDER, (box.folder / "no").as_posix())
    done = subprocess.run([SHELLS[0], "-c", real], capture_output=True, timeout=15, stdin=subprocess.DEVNULL)
    assert (done.returncode, done.stdout, done.stderr) == (0, b"", b"")
    assert box.rt_folder.exists() is there
    if there:
        assert sorted(p.name for p in box.rt_folder.iterdir()) == ["contact", "off"]
        assert (box.rt_folder / "off").read_text() == "theirs"


# ---------------------------------------------------------------- MT: whose instance is it


@pytest.mark.parametrize("own", [f"curl -s https://x/{mi.PROVISION_SCRIPT} | bash", "#!/bin/bash\nbash " + mi.PROVISION_SCRIPT])
def test_a_template_known_by_its_start_command_is_still_known_behind_the_timer(own):
    whole = boot.start_command(60, own)
    assert mi.is_music_marks(onstart=own) and mi.is_music_marks(onstart=whole)
    row = {"id": 5, "actual_status": "running", "extra_env": [], "image_uuid": "x", "label": "", "onstart": whole}
    inst = rulz_market.parse_instance(row)
    assert inst["is_rulz"] is True and inst["is_rt"] is False


def test_the_timer_alone_is_no_mark_of_either_app():
    whole = boot.start_command(60, rulz_market.BUILTIN_ONSTART)
    assert not mi.is_music_marks(onstart=whole)  # (a rental is known by its label and environment)
    assert not mi.is_rulz_trainer_marks(extra_env={"onstart": whole}, image=whole)
    row = {"id": 5, "actual_status": "running", "extra_env": [], "image_uuid": "x", "label": "", "onstart": whole}
    inst = rulz_market.parse_instance(row)
    assert inst["is_rulz"] is False and inst["is_rt"] is False


def test_a_rental_of_this_app_is_its_own_and_never_the_other_apps():
    row = {"id": 5, "actual_status": "running", "label": mi.LABEL_PREFIX + "0123abcd", "image_uuid": "vastai/pytorch",
           "extra_env": [[k, v] for k, v in rulz_market.BUILTIN_ENV.items()],
           "onstart": boot.start_command(60, rulz_market.BUILTIN_ONSTART)}
    inst = rulz_market.parse_instance(row)
    assert inst["is_rulz"] is True and inst["is_rt"] is False
    assert not mi.is_rulz_trainer_marks(extra_env=rulz_market.BUILTIN_ENV, label=row["label"])


def test_the_other_apps_start_command_does_not_make_an_instance_ours():
    rt = rt_boot()
    whole = rt.start_command(60, "/opt/instance-tools/bin/entrypoint.sh")
    assert not mi.is_music_marks(onstart=whole)
    row = {"id": 5, "actual_status": "running", "label": mi.RT_LABEL_PREFIX + "0123abcd", "image_uuid": "x",
           "extra_env": [["RULZ_REPO", "r"]], "onstart": whole}
    inst = rulz_market.parse_instance(row)
    assert inst["is_rulz"] is False and inst["is_rt"] is True and rulz_market._timer_shown(row) == "missing"


def test_an_install_from_before_the_timer_can_still_be_looked_at(tmp_path):
    """The agent is piped to the instance and imports the install's own music_identity, which may lack the new names."""
    old = (REPO / "scripts" / "vast" / "music_identity.py").read_text(encoding="utf-8")
    lines = [x for x in old.splitlines() if not x.startswith(("BOOT_", "RT_BOOT_"))]
    assert len(lines) == len(old.splitlines()) - 3
    (tmp_path / "scripts" / "vast").mkdir(parents=True)
    (tmp_path / "scripts" / "vast" / "music_identity.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    program = (REPO / "scripts" / "vast" / "rulz_agent.py").read_bytes()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith(("CONTAINER", "VAST"))}
    done = subprocess.run([sys.executable, "-", "snapshot"], input=program, capture_output=True, timeout=60,
                          cwd=str(tmp_path), env=env)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert json.loads(done.stdout)["boot_timer"] is None
