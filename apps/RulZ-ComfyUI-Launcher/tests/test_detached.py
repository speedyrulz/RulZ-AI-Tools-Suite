"""2.0.0: servers that keep running when the launcher closes (detached.py, detachedrun.py).

No wsl.exe is started: the short wsl calls, the detached Popen, the helper, the Windows process lookup and
Instance.start (the old kind of server) are all fakes, and the window tests replace the status poller and
the RAM monitor. Ports are in 18990-18999, never a real ComfyUI's. The bash scripts that decide "still the
same process" run in Git Bash against a fake /proc.
"""
from __future__ import annotations

import base64
import json
import re

import pytest
from PySide6.QtCore import QCoreApplication, QObject, Signal
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher import detached as det
from rulz_comfy_launcher import detachedrun as run
from rulz_comfy_launcher import wsl
from rulz_comfy_launcher.command import EXIT_NOT_OURS, build_detached_signal_script, build_signal_script
from rulz_comfy_launcher.detachedrun import DetachedRecords
from rulz_comfy_launcher.instance import Instance, InstanceManager, State
from rulz_comfy_launcher.model import ConfigStore, Profile
from rulz_comfy_launcher.options import Catalog
from rulz_comfy_launcher.wslmem import MemInfo

BOOT = "0b3c6a52-1111-4222-8333-944455556666"
OTHER_BOOT = "9f9f9f9f-1111-4222-8333-944455556666"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# -- fakes -----------------------------------------------------------------------
class FakeCommand(QObject):
    finished = Signal(int, str, str)

    def __init__(self, kind, script="", distro="", user="", parent=None):
        super().__init__(parent)
        self.kind, self.script, self.distro, self.user = kind, script, distro, user
        self.no_answer = False

    def answer(self, code=0, out="", err="", no_answer=False):
        self.no_answer = no_answer
        self.finished.emit(code, out, err)


class FakeHelper(QObject):
    text = Signal(str)
    report = Signal(str)
    finished = Signal()
    made: list["FakeHelper"] = []

    def __init__(self, script, distro, user, job=None, parent=None):
        super().__init__(parent)
        self.script, self.distro, self.user, self.job = script, distro, user, job
        self.started = False
        self.stopped = False
        FakeHelper.made.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def token(self) -> str:
        return re.search(r"printf 'rcl-end %s\\n' ([0-9a-f]+)", self.script).group(1)

    def end(self, marker=True):
        if marker:
            self.report.emit(f"rcl-end {self.token()}")
        self.finished.emit()


class FakePopen:
    def __init__(self, args, flags):
        self.args, self.flags = args, flags
        self.pid = 4242
        self.code = None
        self.terminated = 0

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated += 1


class FakeHandle(FakePopen):
    def __init__(self):
        super().__init__([], 0)
        self.closed = False

    def close(self):
        self.closed = True


class Rig:
    def __init__(self, monkeypatch, tmp_path):
        self.commands: list[FakeCommand] = []
        self.spawned: list[FakePopen] = []
        self.spawn_error: OSError | None = None
        self.handle: FakeHandle | None = None
        self.opened: list[tuple] = []
        self.record_at_spawn = None
        FakeHelper.made = []
        rig = self

        def run_bash(script, distro="", user="", timeout_ms=20000, parent=None):
            cmd = FakeCommand("bash", script, distro, user, parent)
            rig.commands.append(cmd)
            return cmd

        def list_running(parent=None):
            cmd = FakeCommand("running", parent=parent)
            rig.commands.append(cmd)
            return cmd

        def spawn(args, flags):
            rig.record_at_spawn = json.loads(rig.records.path.read_text(encoding="utf-8"))
            if rig.spawn_error is not None and flags & det._CREATE_BREAKAWAY_FROM_JOB:
                raise rig.spawn_error
            popen = FakePopen(args, flags)
            rig.spawned.append(popen)
            return popen

        def open_process(pid, created):
            rig.opened.append((pid, created))
            return rig.handle

        monkeypatch.setattr(wsl, "run_bash", run_bash)
        monkeypatch.setattr(wsl, "list_running", list_running)
        monkeypatch.setattr(det, "spawn", spawn)
        monkeypatch.setattr(det, "open_windows_process", open_process)
        monkeypatch.setattr(det, "Helper", FakeHelper)
        self.plain_started: list[str] = []

        def fake_plain_start(inst, profile, catalog, stop_timeout=10):
            # The old kind of server must never start a real wsl.exe here.
            if inst.active:
                return False
            inst.profile = profile.snapshot()
            inst.catalog = catalog
            rig.plain_started.append(profile.id)
            inst._set_state(State.STARTING)
            return True

        monkeypatch.setattr(Instance, "start", fake_plain_start)
        self.records = DetachedRecords(tmp_path / "config.detached.json")
        self.mgr = InstanceManager()
        self.mgr.set_detached_records(self.records)
        self.mgr.set_log_lines(777)
        self.logs: list[tuple[str, str]] = []
        self.crashed, self.scheduled, self.gone, self.reattach_gone = [], [], [], []
        self.mgr.output.connect(lambda i, t: self.logs.append((i, t)))
        self.mgr.crashed.connect(lambda i, c: self.crashed.append((i, c)))
        self.mgr.restart_scheduled.connect(lambda i, n, m: self.scheduled.append(i))
        self.mgr.detached_gone.connect(self.gone.append)
        self.mgr.reattach_gone.connect(self.reattach_gone.append)
        self.cat = Catalog()

    def bash(self, needle: str) -> list[FakeCommand]:
        return [c for c in self.commands if c.kind == "bash" and needle in c.script]

    def log(self, pid: str) -> str:
        return "".join(t for i, t in self.logs if i == pid)

    def profile(self, name="A", restart=False) -> Profile:
        p = Profile(name=name, distro="Ubuntu-24.04", keep_running=True, port=18991,
                    comfy_dir="/tmp/rcl-test-not-there")
        p.restart_on_crash = restart
        return p

    def start_running(self, p: Profile):
        """Start a detached server through the write step, the spawn and the helper's pid report."""
        assert self.mgr.start(p, self.cat)
        write = self.bash("base64 -d")[-1]
        write.answer(0, f"RCL_DIR=/home/u/.cache/rulz-comfy-launcher/{p.id}\nRCL_DISTRO=Ubuntu-24.04\n")
        helper = FakeHelper.made[-1]
        helper.report.emit(f"rcl-pid 321 98765 {BOOT}")
        helper.text.emit("[launcher] pid=321 start=98765\nTo see the GUI go to: http://127.0.0.1:18991\n")
        inst = self.mgr.instance(p.id)
        assert inst.state == State.RUNNING
        return inst, helper


@pytest.fixture
def rig(qapp, monkeypatch, tmp_path):
    return Rig(monkeypatch, tmp_path)


def entry(profile: Profile, pid=321, start="98765", boot=BOOT, run_dir=None, win_pid=4242, win_created=1234):
    return {
        "id": profile.id, "name": profile.name, "distro": profile.distro, "user": profile.user,
        "distro_name": profile.distro or "Ubuntu-24.04",
        "run_dir": run_dir if run_dir is not None else f"/home/u/.cache/rulz-comfy-launcher/{profile.id}",
        "started_at": 1700000000.0, "profile": profile.to_dict(), "signature": "sig", "stop_timeout": 10,
        "linux_pid": pid, "linux_start": start, "boot_id": boot if pid else "", "win_pid": win_pid,
        "win_created": win_created,
    }


def spin(times=5):
    for _ in range(times):
        QCoreApplication.processEvents()


# -- scripts ---------------------------------------------------------------------
def test_run_script_logs_from_the_first_line_and_writes_the_pid_file_before_the_pid_line(catalog):
    p = Profile(name="A", keep_running=True)
    text = run.build_run_script(p, catalog)
    lines = text.splitlines()
    assert lines[1] == f'RCL_DIR="$HOME"/.cache/rulz-comfy-launcher/{p.id}'
    assert lines[3] == 'exec >>"$RCL_DIR/comfyui.log" 2>&1 </dev/null'
    pid_file = text.index('"$RCL_DIR/pid.tmp") && mv -f -- "$RCL_DIR/pid.tmp" "$RCL_DIR/pid"')
    assert pid_file < text.index('rcl_say "pid=$$ start=') < text.index("exec \"$RCL_PY\" -u main.py")
    # The private mode is only for the launcher's own files, never for what ComfyUI writes.
    assert "(umask 077; printf" in text and "\numask 077" not in text


def test_write_script_makes_a_private_folder_and_files_and_carries_the_script_safely(catalog):
    p = Profile(name="A")
    script = run.build_run_script(p, catalog) + "RCL_PY_EOF_7f3a\n'quotes' \"and\" $(nothing)\n"
    text = run.build_write_script(p.id, script)
    assert text.startswith("umask 077\n")
    assert 'chmod 700 -- "$RCL_D"' in text and "chmod 600 -- run.sh.tmp" in text
    assert "chmod 600 -- comfyui.log" in text
    assert "rm -f -- pid pid.tmp run.sh.tmp" in text
    assert "mv -f -- comfyui.log comfyui.log.1" in text
    chunks = re.findall(r"^printf '%s' '([A-Za-z0-9+/=]*)'$", text, re.M)
    assert base64.b64decode("".join(chunks)).decode("utf-8") == script
    assert "<<" not in text   # no here-doc marker the content could end early


def test_run_folder_name_never_takes_an_unsafe_id():
    assert run.run_folder_name("abc123def456") == "abc123def456"
    odd = run.run_folder_name("../../x y")
    assert re.fullmatch(r"id-[0-9a-f]{16}", odd)


def test_signal_script_for_detached_checks_the_boot_id_first():
    text = build_detached_signal_script(321, "98765", BOOT, "INT")
    first, rest = text.split("\n", 1)
    assert first == f'[ "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)" = "{BOOT}" ] || exit {EXIT_NOT_OURS}'
    assert rest == build_signal_script(321, "98765", "INT")
    with pytest.raises(ValueError):
        build_detached_signal_script(321, "98765", "x; rm -rf /", "INT")


def test_parse_running_distros():
    assert run.parse_running_distros(0, "Ubuntu-24.04\r\nDebian\r\n") == {"ubuntu-24.04", "debian"}
    # Nothing running, whatever shape wsl.exe gives it: a sentence, an error code, no output.
    assert run.parse_running_distros(-1, "There are no running distributions.") == set()
    assert run.parse_running_distros(1, "") == set()
    assert run.parse_running_distros(-1, "") == set()
    # Only a wsl.exe that never ran or did not end in time is "unknown".
    assert run.parse_running_distros(-1, "", no_answer=True) is None


# -- the check script, run in Git Bash against a fake /proc -----------------------
def _stat_line(pid: int, start: str) -> str:
    fields = ["S"] + ["0"] * 18 + [start, "0", "0"]   # field 3 .. ; field 22 is the start time
    return f"{pid} (python3) " + " ".join(fields) + "\n"


def _run_check(bash, tmp_path, entries, procs: dict[int, str], boot=BOOT):
    proc = tmp_path / "proc"
    for pid, start in procs.items():
        (proc / str(pid)).mkdir(parents=True, exist_ok=True)
        (proc / str(pid) / "stat").write_bytes(_stat_line(pid, start).encode("ascii"))
    (tmp_path / "boot_id").write_bytes((boot + "\n").encode("ascii"))
    script = run.build_check_script(entries)
    script = script.replace("/proc/sys/kernel/random/boot_id", tmp_path.as_posix() + "/boot_id")
    script = script.replace("/proc/", proc.as_posix() + "/")
    result = bash([], script)
    assert result.returncode == 0, result.stderr
    return run.parse_check_output(result.stdout.decode("utf-8"))


def test_check_alive_recycled_pid_and_other_boot(bash, tmp_path):
    entries = [(0, 321, "98765", BOOT, "/x"),      # the same process
               (1, 322, "11111", BOOT, "/x"),      # the pid was given to another process (start differs)
               (2, 323, "55555", OTHER_BOOT, "/x"),   # saved before WSL restarted
               (3, 324, "77777", BOOT, "/x")]      # no such process
    got = _run_check(bash, tmp_path, entries, {321: "98765", 322: "22222", 323: "55555"})
    assert got == {0: ("alive", 321, "98765", BOOT), 1: ("gone",), 2: ("gone",), 3: ("gone",)}


def _msys(path) -> str:
    """A Windows folder as Git Bash spells it (/c/...): the check script takes only absolute Linux paths."""
    text = path.as_posix()
    return "/" + text[0].lower() + text[2:] if len(text) > 1 and text[1] == ":" else text


def test_check_completes_a_provisional_record_from_the_pid_file(bash, tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "pid").write_bytes(f"321 98765 {BOOT}\n".encode("ascii"))   # LF, as inside WSL
    empty = tmp_path / "empty"
    empty.mkdir()
    entries = [(0, 0, "", "", _msys(folder)), (1, 0, "", "", _msys(empty)), (2, 0, "", "", "")]
    got = _run_check(bash, tmp_path, entries, {321: "98765"})
    assert got == {0: ("alive", 321, "98765", BOOT), 1: ("gone",), 2: ("gone",)}


def test_check_output_without_its_last_line_counts_as_no_answer():
    assert run.parse_check_output(f"alive 0 321 98765 {BOOT}\n") is None


# -- the record file -------------------------------------------------------------
def test_malformed_record_file_is_set_aside_and_reported(tmp_path):
    path = tmp_path / "config.detached.json"
    path.write_text("{not json", encoding="utf-8")
    records = DetachedRecords(path)
    records.load()
    assert records.servers == {}
    assert "could not be read" in records.load_error and "unreadable" in records.load_error
    kept = list(tmp_path.glob("config.detached.unreadable-*.json"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{not json"
    assert not path.exists()


def test_bad_entries_set_the_file_aside_and_keep_the_good_ones(tmp_path):
    good = Profile(name="Good", distro="Ubuntu-24.04")
    path = tmp_path / "config.detached.json"
    data = {"version": 1, "servers": {good.id: entry(good), "bad": {"id": "bad", "run_dir": "relative"}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    records = DetachedRecords(path)
    records.load()
    assert list(records.servers) == [good.id]
    assert "1 entry could not be read" in records.load_error
    assert len(list(tmp_path.glob("config.detached.unreadable-*.json"))) == 1
    assert list(json.loads(path.read_text(encoding="utf-8"))["servers"]) == [good.id]


def test_two_config_files_keep_separate_records(tmp_path):
    first = run.records_path(tmp_path / "config.json")
    second = run.records_path(tmp_path / "other" / "work.json")
    assert first.name == "config.detached.json" and second.name == "work.detached.json"
    a, b = DetachedRecords(first), DetachedRecords(second)
    pa, pb = Profile(name="A"), Profile(name="B")
    a.put(pa.id, entry(pa))
    b.put(pb.id, entry(pb))
    a2, b2 = DetachedRecords(first), DetachedRecords(second)
    a2.load()
    b2.load()
    assert list(a2.servers) == [pa.id] and list(b2.servers) == [pb.id]


# -- starting, ending and stopping -----------------------------------------------
def test_start_writes_the_record_before_the_spawn_and_spawns_detached(rig):
    p = rig.profile()
    inst, helper = rig.start_running(p)
    assert type(inst).__name__ == "DetachedInstance"
    # The provisional record was on disk before wsl.exe was started.
    provisional = rig.record_at_spawn["servers"][p.id]
    assert provisional["linux_pid"] == 0 and provisional["run_dir"].endswith(p.id)
    popen = rig.spawned[0]
    assert popen.args[-3:] == ["--exec", "bash", f"/home/u/.cache/rulz-comfy-launcher/{p.id}/run.sh"]
    assert popen.args[1:3] == ["-d", "Ubuntu-24.04"]
    assert popen.flags & det._CREATE_BREAKAWAY_FROM_JOB and popen.flags & det._CREATE_NO_WINDOW
    assert popen.flags & det._CREATE_NEW_PROCESS_GROUP
    # The helper follows the log from its first line and is tied to the launcher's job.
    assert "tail -n +1 -F" in helper.script and helper.started
    saved = rig.records.servers[p.id]
    assert (saved["linux_pid"], saved["linux_start"], saved["boot_id"], saved["win_pid"]) == \
        (321, "98765", BOOT, 4242)
    assert "To see the GUI go to" in rig.log(p.id)


def test_breakaway_refused_starts_inside_the_job_with_a_note(rig):
    rig.spawn_error = OSError(13, "Access is denied")
    rig.spawn_error.winerror = 5
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    assert len(rig.spawned) == 1 and not rig.spawned[0].flags & det._CREATE_BREAKAWAY_FROM_JOB
    assert "could not be started outside the job" in rig.log(p.id)


def test_stop_signals_with_the_boot_id_check_and_ends_on_the_end_marker(rig):
    p = rig.profile()
    inst, helper = rig.start_running(p)
    rig.mgr.stop(p.id)
    assert inst.state == State.STOPPING
    signal = rig.bash("kill -s INT")[-1]
    assert signal.script.startswith(f'[ "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)" = "{BOOT}" ]')
    rig.spawned[0].code = 0
    helper.end(marker=True)
    assert inst.state == State.STOPPED and p.id not in rig.records.servers
    assert not rig.records.path.exists()
    assert "Stopped." in rig.log(p.id)


def test_failed_write_step_fails_the_start_and_drops_the_record(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(1, "", "mkdir: cannot create directory")
    assert rig.mgr.state(p.id) == State.FAILED and rig.spawned == []
    assert p.id not in rig.records.servers
    assert "could not be prepared" in rig.log(p.id) and rig.crashed == []


def test_helper_ending_without_its_end_marker_is_not_an_end(rig):
    p = rig.profile(restart=True)
    inst, helper = rig.start_running(p)
    helper.end(marker=False)
    assert inst.state == State.RUNNING and rig.crashed == [] and rig.scheduled == []
    check = rig.bash("rcl_check")[-1]
    # WSL does not answer: everything stays, asked again later.
    check.answer(-1, "", "")
    assert inst.state == State.RUNNING and p.id in rig.records.servers
    assert inst._retry_timer.isActive()
    inst._retry_timer.stop()
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    assert inst.state == State.RUNNING and FakeHelper.made[-1] is not helper
    assert "tail -n 0 -F" in FakeHelper.made[-1].script
    assert rig.crashed == [] and rig.scheduled == []


def test_end_marker_with_unknown_exit_code_never_restarts(rig):
    p = rig.profile(restart=True)
    rig.records.put(p.id, entry(p))
    rig.handle = None        # the earlier launcher's wsl.exe cannot be opened: no exit code
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    inst = rig.mgr.instance(p.id)
    assert inst.state == State.RUNNING
    FakeHelper.made[-1].end(marker=True)
    assert inst.state == State.FAILED and inst.exit_code is None
    assert rig.crashed == [] and rig.scheduled == [] and rig.gone == [p.id]
    assert "exit code is not known" in rig.log(p.id)


def test_end_with_a_real_exit_code_counts_as_a_crash(rig):
    p = rig.profile(restart=True)
    inst, helper = rig.start_running(p)
    rig.spawned[0].code = 137
    helper.end(marker=True)
    assert rig.crashed == [(p.id, 137)] and rig.scheduled == [p.id]
    rig.mgr._queue_timer.stop()


def test_a_server_without_the_option_uses_the_old_instance_and_stops_on_exit(rig):
    plain = Profile(name="Plain", port=18993, comfy_dir="/tmp/rcl-test-not-there")
    detached = rig.profile("Kept")
    rig.mgr.start(plain, rig.cat)
    assert type(rig.mgr.instance(plain.id)) is Instance and rig.plain_started == [plain.id]
    assert FakeHelper.made == [] and rig.commands == [] and rig.spawned == []
    inst, _helper = rig.start_running(detached)
    stopped = []
    rig.mgr.instance(plain.id).stop = lambda: stopped.append("plain")
    rig.mgr.stop_all(include_detached=False)
    assert stopped == ["plain"] and inst.state == State.RUNNING
    assert rig.bash("kill -s") == []
    assert rig.mgr.detached_ids() == [detached.id]


def test_launcher_exit_leaves_the_server_and_its_record(rig):
    p = rig.profile()
    inst, helper = rig.start_running(p)
    rig.mgr.release_detached()
    assert helper.stopped and rig.bash("kill -s") == []
    assert p.id in rig.records.servers
    # A late event after the release changes nothing.
    helper.finished.emit()
    assert p.id in rig.records.servers and rig.bash("rcl_check") == []


def test_stop_all_includes_detached_servers(rig):
    p = rig.profile()
    inst, _helper = rig.start_running(p)
    rig.mgr.stop_all()
    assert inst.state == State.STOPPING and rig.bash("kill -s INT")


# -- re-attach -------------------------------------------------------------------
def test_reattach_after_a_launcher_restart(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.handle = FakeHandle()
    ids = rig.mgr.reattach(lambda prof: rig.cat)
    inst = rig.mgr.instance(p.id)
    # Busy at once, with its saved settings, before anything has been asked.
    assert ids == [p.id] and inst.checking and rig.mgr.is_busy(p.id)
    assert [x.id for x in rig.mgr.active_profiles()] == [p.id]
    assert rig.commands == []
    spin()
    assert rig.commands[0].kind == "running"
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    check = rig.bash("rcl_check")[-1]
    assert check.distro == "Ubuntu-24.04"
    check.answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    assert inst.state == State.RUNNING and not inst.checking and inst.linux_pid == 321
    assert rig.opened == [(4242, 1234)]
    assert "tail -n 777 -F" in FakeHelper.made[-1].script   # only the last log lines
    assert "kept running while the launcher was closed" in rig.log(p.id)
    # Stop works again, and the reopened wsl.exe gives the exit code.
    rig.mgr.stop(p.id)
    assert rig.bash("kill -s INT")
    rig.handle.code = 0
    FakeHelper.made[-1].end(marker=True)
    assert inst.state == State.STOPPED and p.id not in rig.records.servers


def test_reattach_drops_a_dead_server_with_a_log_line(rig):
    p = rig.profile("Gone one")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, "gone 0\nrcl-check-done\n")
    assert rig.mgr.state(p.id) == State.STOPPED and p.id not in rig.records.servers
    assert "'Gone one' was not running any more when the launcher started." in rig.log(p.id)
    assert rig.reattach_gone == [["Gone one"]] and rig.crashed == []


def test_reattach_with_the_distro_not_running_drops_without_starting_wsl(rig):
    p = rig.profile("Sleeping")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Debian\n")
    assert rig.bash("") == []   # no wsl.exe -d Ubuntu-24.04 (that would start it)
    assert rig.mgr.state(p.id) == State.STOPPED and p.id not in rig.records.servers
    assert rig.reattach_gone == [["Sleeping"]]


def test_reattach_keeps_checking_while_wsl_does_not_answer(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(-1, "", "", no_answer=True)
    inst = rig.mgr.instance(p.id)
    assert inst.checking and rig.mgr.is_busy(p.id) and p.id in rig.records.servers


@pytest.mark.parametrize("code, out", [(-1, ""), (1, ""), (-1, "There are no running distributions.")])
def test_reattach_with_nothing_running_drops_in_every_answer_shape(rig, code, out):
    p = rig.profile("Asleep")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(code, out, "")
    assert rig.bash("") == [] and p.id not in rig.records.servers
    assert rig.mgr.state(p.id) == State.STOPPED and rig.reattach_gone == [["Asleep"]]


def test_default_distro_server_is_checked_in_the_distro_it_was_started_in(rig):
    p = Profile(name="Default", keep_running=True, port=18992)   # "default distro"
    record = entry(p)
    record["distro_name"] = "Ubuntu-24.04"
    rig.records.put(p.id, record)
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    check = rig.bash("rcl_check")[-1]
    assert check.distro == "Ubuntu-24.04"
    check.answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    assert FakeHelper.made[-1].distro == "Ubuntu-24.04"
    rig.mgr.stop(p.id)
    assert rig.bash("kill -s INT")[-1].distro == "Ubuntu-24.04"


def test_record_with_a_broken_start_time_is_set_aside_not_a_crash(tmp_path):
    p = Profile(name="A")
    bad = entry(p)
    bad["started_at"] = 1e300
    path = tmp_path / "config.detached.json"
    path.write_text(json.dumps({"version": 1, "servers": {p.id: bad}}), encoding="utf-8")
    records = DetachedRecords(path)
    records.load()
    assert records.servers == {} and "could not be read" in records.load_error


def test_provisional_record_completed_from_the_pid_file(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p, pid=0, start="", boot="", win_pid=0, win_created=0))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    check = rig.bash("rcl_check")[-1]
    assert "rcl_check 0 0 '' ''" in check.script
    check.answer(0, f"alive 0 555 44444 {BOOT}\nrcl-check-done\n")
    saved = rig.records.servers[p.id]
    assert (saved["linux_pid"], saved["linux_start"], saved["boot_id"]) == (555, "44444", BOOT)
    assert rig.mgr.state(p.id) == State.RUNNING


def test_provisional_record_with_no_pid_is_dropped(rig):
    p = rig.profile("Never started")
    rig.records.put(p.id, entry(p, pid=0, start="", boot="", run_dir=""))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, "gone 0\nrcl-check-done\n")
    assert p.id not in rig.records.servers and rig.reattach_gone == [["Never started"]]


def test_stop_while_checking_waits_for_the_check(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    rig.mgr.stop(p.id)
    assert rig.mgr.state(p.id) == State.STOPPING and rig.bash("kill -s") == []
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    assert rig.bash("kill -s INT") and rig.mgr.state(p.id) == State.STOPPING


# -- the window ------------------------------------------------------------------
class FakePoller(QObject):
    status = Signal(str, object)
    responding = Signal(str, bool)
    round_failed = Signal(str)

    def __init__(self, interval_ms=5000, timeout_ms=3000, fail_limit=3, parent=None):
        super().__init__(parent)
        self.urls: dict[str, str] = {}

    def watch(self, profile_id, url):
        self.urls[profile_id] = url

    def unwatch(self, profile_id):
        self.urls.pop(profile_id, None)

    def unwatched_all(self):
        self.urls.clear()

    def set_interval(self, interval_ms):
        pass

    def poll_now(self):
        pass


class FakeRamMonitor(QObject):
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds=5, parent=None):
        super().__init__(parent)
        self.running = False
        self.last = None
        self.last_age = None

    def start(self, distro="", user=""):
        self.running = True

    def stop(self):
        self.running = False


def _window(tmp_path, monkeypatch, profiles, records=None):
    import ui_support
    from rulz_comfy_launcher.ui import main_window
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "StatusPoller", FakePoller)
    monkeypatch.setattr(main_window.wslmem, "read_once",
                        lambda *a, **k: MemInfo(64 * 1024 * 1024, 40 * 1024 * 1024))
    if records:
        path = tmp_path / "config.detached.json"
        path.write_text(json.dumps({"version": 1, "servers": records}), encoding="utf-8")
    return ui_support.make_window(tmp_path, monkeypatch, profiles=profiles)


@pytest.fixture
def fakes(rig):
    return rig


def test_window_reattaches_before_any_command_is_served(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        # Right after the window is made (app.py opens the local socket only then): busy, with its settings.
        assert window.manager.is_busy(p.id)
        assert [x.port for x in window.manager.active_profiles()] == [18994]
        status = {e["id"]: e for e in window.control_status()}
        assert status[p.id]["state"] == "starting"
        assert window._display_state(p)[0] == "Checking"
        result = window.start_unattended([p], "rcl")
        assert result.already == [p.id] and result.started == []
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
        assert window._display_state(p)[0] == "Running (detached)"
    finally:
        window.manager.release_detached()
        ui_support.close_window(window)


def test_window_reports_a_malformed_record_file(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    (tmp_path / "config.detached.json").write_text("[1, 2", encoding="utf-8")
    notices = []
    monkeypatch.setattr("rulz_comfy_launcher.ui.main_window.MainWindow._tray_notice",
                        lambda self, text: notices.append(text))
    window = _window(tmp_path, monkeypatch, [Profile(name="A", port=18995)])
    try:
        assert notices and "could not be read" in notices[0]
        assert list(tmp_path.glob("config.detached.unreadable-*.json"))
        assert fakes.commands == []
    finally:
        ui_support.close_window(window)


def test_window_without_records_starts_no_wsl(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    window = _window(tmp_path, monkeypatch, [Profile(name="A", port=18995)])
    try:
        spin()
        assert fakes.commands == [] and not (tmp_path / "config.detached.json").exists()
    finally:
        ui_support.close_window(window)


def test_exit_keeping_detached_servers_leaves_them_and_their_records(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    from rulz_comfy_launcher.ui import main_window
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18996)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
        monkeypatch.setattr(main_window.QApplication, "quit", staticmethod(lambda: None))
        window._begin_quit(keep_detached=True)
        assert window._closing_for_real            # nothing to wait for: the exit went through
        assert fakes.bash("kill -s") == []
        assert p.id in json.loads((tmp_path / "config.detached.json").read_text(encoding="utf-8"))["servers"]
    finally:
        ui_support.close_window(window)


def test_session_end_stops_detached_servers_too(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18996)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
        window.SESSION_STOP_WAIT_MS = 20
        window.SESSION_KILL_WAIT_MS = 20
        monkeypatch.setattr(window, "_save_now", lambda: True)
        window._on_commit_data(QObject())
        assert fakes.bash("kill -s INT") and fakes.bash("kill -s KILL")
    finally:
        window.manager.release_detached()
        ui_support.close_window(window)


def test_keep_running_is_saved_and_changes_the_signature_only_when_on(tmp_path, catalog):
    from rulz_comfy_launcher.command import launch_signature
    store = ConfigStore(tmp_path / "config.json")
    store.load()
    store.profiles[0].keep_running = True
    store.save()
    again = ConfigStore(tmp_path / "config.json")
    again.load()
    assert again.profiles[0].keep_running is True
    off = Profile(name="A")
    on = off.snapshot()
    on.keep_running = True
    assert launch_signature(off, catalog) != launch_signature(on, catalog)
    assert Profile.from_dict({"keep_running": "yes"}).keep_running is False
