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
from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher import detached as det
from rulz_comfy_launcher import detachedrun as run
from rulz_comfy_launcher import wsl
from rulz_comfy_launcher.command import (EXIT_NO_PIDFILE, EXIT_NOT_OURS, build_detached_signal_script,
                                         build_signal_script)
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
    ended = Signal()

    def __init__(self, kind, script="", distro="", user="", parent=None):
        super().__init__(parent)
        self.kind, self.script, self.distro, self.user = kind, script, distro, user
        self.no_answer = False
        self.process_running = False   # True: "finished" came, the process has not ended yet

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
        self.disposed = False
        self.consumed = 0
        self.text.connect(lambda text: setattr(self, "consumed", self.consumed + len(text.encode("utf-8"))))
        FakeHelper.made.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def dispose(self):
        self.stopped = True
        self.disposed = True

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

        # wsl -l -q answers by itself (from the event loop) unless a test says otherwise.
        self.registered = (0, "Ubuntu-24.04\nDebian\n", False)
        self.registered_auto = True

        def list_registered(parent=None):
            cmd = FakeCommand("registered", parent=parent)
            rig.commands.append(cmd)
            if rig.registered_auto:
                code, out, no_answer = rig.registered
                QTimer.singleShot(0, cmd, lambda: cmd.answer(code, out, "", no_answer=no_answer))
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
        monkeypatch.setattr(wsl, "list_registered", list_registered)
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
def test_run_script_logs_from_the_first_line_and_writes_the_pid_file_first(catalog):
    p = Profile(name="A", keep_running=True, pre_commands="echo hello")
    text = run.build_run_script(p, catalog, "0123abcdef")
    lines = text.splitlines()
    assert lines[1] == f'RCL_DIR="$HOME"/.cache/rulz-comfy-launcher/0123abcdef-{p.id}'
    assert lines[3] == 'exec >>"$RCL_DIR/comfyui.log" 2>&1 </dev/null'
    # C1: the pid file comes before every start check and the configuration's own commands.
    pid_file = text.index('&& mv -f -- "$RCL_DIR/pid.tmp" "$RCL_DIR/pid"; }')
    assert pid_file < text.index("rcl_main() {") < text.index("echo hello")
    assert text.index("is already in use") < text.index("echo hello")
    assert f"exit {EXIT_NO_PIDFILE}; }}" in text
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
    assert run.run_folder_name("abc", "0a1b2c3d4e") == "0a1b2c3d4e-abc"
    with pytest.raises(ValueError):
        run.run_folder_name("abc", "../x")


def test_run_folder_is_keyed_by_the_config_file_too(tmp_path, catalog):
    # C5: two config files with the same profile id (a copied config) never share a run folder.
    first, second = run.config_scope(tmp_path / "config.json"), run.config_scope(tmp_path / "b" / "config.json")
    assert re.fullmatch(r"[0-9a-f]{10}", first) and first != second
    assert run.config_scope(str(tmp_path / "config.json")) == first
    p = Profile(name="A")
    a = run.build_write_script(p.id, run.build_run_script(p, catalog, first), first)
    b = run.build_write_script(p.id, run.build_run_script(p, catalog, second), second)
    assert f"rulz-comfy-launcher/{first}-{p.id}" in a and f"rulz-comfy-launcher/{second}-{p.id}" in b


def test_signal_script_for_detached_checks_the_boot_id_first():
    text = build_detached_signal_script(321, "98765", BOOT, "INT")
    first, rest = text.split("\n", 1)
    assert first == f'[ "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)" = "{BOOT}" ] || exit {EXIT_NOT_OURS}'
    assert rest == build_signal_script(321, "98765", "INT")
    with pytest.raises(ValueError):
        build_detached_signal_script(321, "98765", "x; rm -rf /", "INT")


def test_parse_running_distros():
    assert run.parse_running_distros(0, "Ubuntu-24.04\r\nDebian\r\n") == {"ubuntu-24.04", "debian"}
    assert run.parse_running_distros(0, "") == set()   # a clean exit and no names: none runs
    # C6: an error code, a crash, no answer or a sentence is "not known", never "nothing runs".
    assert run.parse_running_distros(-1, "There are no running distributions.") is None
    assert run.parse_running_distros(0, "There are no running distributions.") is None
    assert run.parse_running_distros(1, "") is None
    assert run.parse_running_distros(-1, "") is None
    assert run.parse_running_distros(-1, "", no_answer=True) is None
    assert run.parse_running_distros(0, "Ubuntu-24.04\n", no_answer=True) is None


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
    # Checked a moment later (A6: not at once, so a failing reader cannot loop).
    assert rig.bash("rcl_check") == [] and inst._retry_timer.isActive()
    assert "checking in 1 s whether it still runs" in rig.log(p.id)
    inst._retry_timer.stop()
    inst._check_identity()
    check = rig.bash("rcl_check")[-1]
    # WSL does not answer: everything stays, asked again later.
    check.answer(-1, "", "")
    assert inst.state == State.RUNNING and p.id in rig.records.servers
    assert inst._retry_timer.isActive()
    inst._retry_timer.stop()
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    assert inst.state == State.RUNNING and FakeHelper.made[-1] is not helper
    # The new reader goes on where the last one stopped: nothing twice, nothing skipped.
    assert f"tail -c +{helper.consumed + 1} -F" in FakeHelper.made[-1].script and helper.consumed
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


@pytest.mark.parametrize("raw, code, crash", [(0xFFFFFFFF, -1, False), (0xC0000005, -1073741819, True)])
def test_an_unsigned_windows_exit_code_is_read_signed(rig, raw, code, crash):
    """subprocess gives wsl.exe's own failure (-1) as 4294967295: not a crash, as for every other server."""
    p = rig.profile(restart=True)
    inst, helper = rig.start_running(p)
    rig.spawned[0].code = raw
    helper.end(marker=True)
    assert inst.exit_code == code
    assert rig.crashed == ([(p.id, code)] if crash else []) and rig.scheduled == ([p.id] if crash else [])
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
    assert "tail -n 777 " in FakeHelper.made[-1].script   # only the last log lines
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


def test_reattach_with_nothing_running_drops_without_starting_wsl(rig):
    p = rig.profile("Asleep")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "")   # a clean exit and no names
    assert rig.bash("") == [] and p.id not in rig.records.servers
    assert rig.mgr.state(p.id) == State.STOPPED and rig.reattach_gone == [["Asleep"]]


@pytest.mark.parametrize("code, out, no_answer", [(-1, "", False), (1, "", False),
                                                  (-1, "There are no running distributions.", False),
                                                  (0, "Il n'y a aucune distribution en cours.", False),
                                                  (-1, "", True)])
def test_reattach_with_an_unknown_running_list_checks_anyway(rig, code, out, no_answer):
    # C6: wsl -l --running failed, crashed or said something else: not "nothing runs". The server is
    # checked anyway and dropped only on a definite "gone".
    p = rig.profile("Maybe")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(code, out, "", no_answer=no_answer)
    check = rig.bash("rcl_check")[-1]
    assert check.distro == "Ubuntu-24.04" and p.id in rig.records.servers and rig.reattach_gone == []
    check.answer(0, f"alive 0 321 98765 {BOOT}\nrcl-check-done\n")
    assert rig.mgr.state(p.id) == State.RUNNING and p.id in rig.records.servers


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


def test_provisional_record_without_a_run_folder_is_dropped_without_asking_wsl(rig):
    # A7: the run folder is saved before every start (C4), so a record without it was never started.
    p = Profile(name="Never started", keep_running=True, port=18991)   # default distro, no name saved
    record = entry(p, pid=0, start="", boot="", run_dir="")
    record["distro_name"] = ""
    rig.records.put(p.id, record)
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Debian\n")   # another distro runs: no check in the default one
    assert rig.bash("") == []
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
    jobs = Signal(str, object)

    def __init__(self, interval_ms=5000, timeout_ms=3000, fail_limit=3, parent=None):
        super().__init__(parent)
        self.urls: dict[str, str] = {}

    def watch(self, profile_id, url):
        self.urls[profile_id] = url

    def read_jobs(self, profile_id):
        return False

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


# -- D2: fixes from the reviews of 2.0.0 -----------------------------------------
ALIVE = f"alive 0 321 98765 {BOOT}\nrcl-check-done\n"
GONE = "gone 0\nrcl-check-done\n"


def _deferred(times=20):
    """Let deleteLater happen (processEvents alone does not run deferred deletes)."""
    from PySide6.QtCore import QEvent
    for _ in range(times):
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _wait_until(cond, seconds=15.0):
    import time
    end = time.monotonic() + seconds
    while not cond() and time.monotonic() < end:
        _deferred(2)
        time.sleep(0.02)
    return cond()


def _run_sh(bash, tmp_path, catalog, with_boot_id: bool):
    """run.sh in Git Bash, with $HOME, its /proc/$$/stat and the boot id file pointed at test files."""
    p = Profile(name="A", keep_running=True, comfy_dir="/rcl-test-no-such-folder", port=18991,
                pre_commands="echo PRE-COMMAND-RAN")
    script = run.build_run_script(p, catalog, "0123abcdef")
    home = tmp_path / "home"
    folder = home / ".cache" / "rulz-comfy-launcher" / f"0123abcdef-{p.id}"
    folder.mkdir(parents=True)
    stat = tmp_path / "stat"
    stat.write_bytes(_stat_line(1, "98765").encode("ascii"))
    boot = tmp_path / "boot_id"
    if with_boot_id:
        boot.write_bytes((BOOT + "\n").encode("ascii"))
    script = script.replace('"$HOME"', '"' + _msys(home) + '"')
    script = script.replace("/proc/$$/stat", _msys(stat))
    script = script.replace("/proc/sys/kernel/random/boot_id", _msys(boot))
    path = tmp_path / "run.sh"
    path.write_bytes(script.encode("utf-8"))
    return bash([_msys(path)], ""), folder


def test_c1_run_script_writes_the_pid_file_before_the_first_start_check(bash, tmp_path, catalog):
    result, folder = _run_sh(bash, tmp_path, catalog, with_boot_id=True)
    assert result.returncode == 91, result.stderr   # the folder check failed, after the pid file
    words = (folder / "pid").read_bytes().decode("ascii").split()
    assert len(words) == 3 and words[0].isdigit() and words[1:] == ["98765", BOOT]
    assert not (folder / "pid.tmp").exists()
    assert "ERROR: the ComfyUI folder was not found" in (folder / "comfyui.log").read_text(encoding="utf-8")


def test_c3_pid_file_failure_ends_with_its_own_code_and_never_starts_comfyui(bash, tmp_path, catalog):
    result, folder = _run_sh(bash, tmp_path, catalog, with_boot_id=False)
    assert result.returncode == EXIT_NO_PIDFILE, result.stderr
    log = (folder / "comfyui.log").read_text(encoding="utf-8")
    assert run.PIDFILE_ERROR in log
    assert "folder was not found" not in log and "PRE-COMMAND-RAN" not in log
    assert not (folder / "pid").exists()


def test_c3_exit_97_is_a_start_check_only_for_detached_servers():
    from rulz_comfy_launcher.instance import is_crash
    assert is_crash(EXIT_NO_PIDFILE)                       # a plain server: as before 2.0.0
    assert not is_crash(EXIT_NO_PIDFILE, detached=True)
    assert is_crash(98, detached=True) and not is_crash(93, detached=True)


def test_c3_pid_file_failure_fails_the_start_without_a_restart(rig):
    p = rig.profile(restart=True)
    assert rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    helper = FakeHelper.made[-1]
    helper.text.emit(f"[launcher] {run.PIDFILE_ERROR}\n")
    rig.spawned[0].code = EXIT_NO_PIDFILE
    inst = rig.mgr.instance(p.id)
    inst._poll_windows()
    # C2: the end of wsl.exe alone ends nothing; the process is looked up first (through its pid file).
    assert inst.state == State.STARTING and inst._end_timer.isActive()
    inst._end_timer.stop()
    inst._on_end_timer()
    check = rig.bash("rcl_check")[-1]
    assert "rcl_check 0 0 '' '' /home/u/r" in check.script
    check.answer(0, GONE)
    assert inst.state == State.FAILED and inst.exit_code == EXIT_NO_PIDFILE
    assert rig.crashed == [] and rig.scheduled == [] and p.id not in rig.records.servers
    assert run.PIDFILE_ERROR in rig.log(p.id)


def test_c1_start_check_failure_after_the_pid_file_is_a_failed_start(rig):
    p = rig.profile(restart=True)
    assert rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    helper = FakeHelper.made[-1]
    helper.report.emit(f"rcl-pid 321 98765 {BOOT}")   # the pid file is there from the first line on
    assert rig.records.servers[p.id]["linux_pid"] == 321
    helper.text.emit("[launcher] ERROR: port 18991 is already in use.\n")
    rig.spawned[0].code = 93
    helper.end(marker=True)
    inst = rig.mgr.instance(p.id)
    assert inst.state == State.FAILED and inst.exit_code == 93
    assert p.id not in rig.records.servers and rig.crashed == [] and rig.scheduled == []


def test_c2_wsl_exe_ending_is_checked_first_and_a_live_server_keeps_running(rig):
    p = rig.profile(restart=True)
    inst, helper = rig.start_running(p)
    rig.spawned[0].code = 1
    inst._poll_windows()
    assert inst.state == State.RUNNING and inst._end_timer.isActive()
    inst._end_timer.stop()
    inst._on_end_timer()
    rig.bash("rcl_check")[-1].answer(0, ALIVE)
    assert inst.state == State.RUNNING and p.id in rig.records.servers and rig.crashed == []
    # Hours later the server ends: the old wsl.exe's code is not its exit code (no crash restart on it).
    helper.end(marker=True)
    assert inst.state == State.FAILED and inst.exit_code is None
    assert rig.crashed == [] and rig.scheduled == [] and rig.gone == [p.id]


def test_c2_wsl_exe_ending_and_a_gone_check_keep_the_exit_code(rig):
    p = rig.profile(restart=True)
    inst, _helper = rig.start_running(p)
    rig.spawned[0].code = 137
    inst._poll_windows()
    inst._end_timer.stop()
    inst._on_end_timer()
    rig.bash("rcl_check")[-1].answer(0, GONE)
    assert inst.state == State.FAILED and inst.exit_code == 137
    assert rig.crashed == [(p.id, 137)] and rig.scheduled == [p.id]
    rig.mgr._queue_timer.stop()


def test_c4_run_folder_not_saved_means_no_spawn(rig, monkeypatch):
    p = rig.profile()
    assert rig.mgr.start(p, rig.cat)

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(rig.records, "update", broken)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    assert rig.spawned == [] and rig.mgr.state(p.id) == State.FAILED
    assert "could not be saved (disk full), so the server was not started" in rig.log(p.id)


def test_c4_provisional_record_not_saved_means_no_start(rig, monkeypatch):
    p = rig.profile()

    def broken(*_a, **_k):
        raise OSError("read-only folder")

    monkeypatch.setattr(rig.records, "put", broken)
    rig.mgr.start(p, rig.cat)
    assert rig.commands == [] and rig.spawned == [] and rig.mgr.state(p.id) == State.FAILED
    assert "could not be saved (read-only folder), so the server was not started" in rig.log(p.id)


def test_default_distro_without_a_name_from_wsl_is_not_started(rig):
    p = Profile(name="Default", keep_running=True, port=18992)
    assert rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=\n")
    assert rig.spawned == [] and rig.mgr.state(p.id) == State.FAILED and p.id not in rig.records.servers
    assert "WSL_DISTRO_NAME is empty" in rig.log(p.id)


def test_c5_start_uses_the_config_scope_in_the_run_folder(rig):
    rig.records.scope = "0a1b2c3d4e"
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    write = rig.bash("base64 -d")[-1]
    assert f'RCL_D="$HOME"/.cache/rulz-comfy-launcher/0a1b2c3d4e-{p.id}' in write.script


def test_c6_command_crash_counts_as_no_answer(qapp):
    from PySide6.QtCore import QProcess
    cmd = wsl.Command("C:/rcl-test-no-such-program.exe", [], None, 5000)
    got = []
    cmd.finished.connect(lambda code, out, err: got.append((code, cmd.no_answer)))
    cmd._on_finished(3, QProcess.ExitStatus.CrashExit)
    assert got == [(-1, True)]
    _deferred()


def test_a1_checking_servers_start_no_wsl_reader_or_log_file(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994, log_to_file=True)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        spin()
        assert window.manager.is_busy(p.id)
        assert not window.ram_monitor.running and p.id not in window._writers
        assert not (tmp_path / "logs").exists()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, ALIVE)
        assert window.ram_monitor.running and p.id in window._writers
    finally:
        window.manager.release_detached()
        ui_support.close_window(window)


def test_a1_a_server_found_gone_never_started_a_reader(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994, log_to_file=True)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, GONE)
        assert not window.ram_monitor.running and not window._writers
        assert not (tmp_path / "logs").exists()
    finally:
        ui_support.close_window(window)


def test_a2_command_killed_after_its_timeout_is_deleted_only_once_ended(qapp):
    import sys
    cmd = wsl.Command(sys.executable, ["-c", "import time; time.sleep(30)"], None, 400)
    order, got = [], []
    cmd.finished.connect(lambda code, out, err: got.append((code, cmd.no_answer)))
    cmd._proc.finished.connect(lambda *_: order.append("ended"))
    cmd.destroyed.connect(lambda *_: order.append("deleted"))
    assert _wait_until(lambda: "deleted" in order)
    assert got == [(-1, True)] and order == ["ended", "deleted"]


def test_a2_delete_when_idle_waits_for_running_calls(qapp):
    import sys
    from rulz_comfy_launcher.instance import delete_when_idle
    parent = QObject()
    cmd = wsl.Command(sys.executable, ["-c", "import time; time.sleep(30)"], None, 400, parent)
    order = []
    cmd._proc.finished.connect(lambda *_: order.append("ended"))
    parent.destroyed.connect(lambda *_: order.append("parent deleted"))
    delete_when_idle(parent)
    _deferred(3)
    assert order == []   # still running: not deleted with its QProcess
    assert _wait_until(lambda: "parent deleted" in order)
    assert order == ["ended", "parent deleted"]


def test_a2_a_dropped_instance_is_disconnected_and_its_helper_disposed(rig):
    p = rig.profile()
    inst, helper = rig.start_running(p)
    rig.spawned[0].code = 0
    helper.end(marker=True)
    assert inst.state == State.STOPPED
    changes = []
    rig.mgr.state_changed.connect(changes.append)
    plain = p.snapshot()
    plain.keep_running = False
    rig.mgr.start(plain, rig.cat)   # the option was switched off: the other kind of instance
    assert type(rig.mgr.instance(p.id)) is Instance
    changes.clear()
    before = len(rig.logs)
    inst.state_changed.emit(p.id)
    inst.output.emit(p.id, "late text")
    inst.gone.emit(p.id)
    assert changes == [] and len(rig.logs) == before and rig.gone == []


def test_a2_a_replaced_helper_is_disposed(rig):
    p = rig.profile()
    inst, helper = rig.start_running(p)
    inst._start_helper(0)
    assert helper.disposed and FakeHelper.made[-1] is not helper


def test_a3_pid_only_from_the_pid_file_report_and_ready_waits_for_it(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    helper = FakeHelper.made[-1]
    inst = rig.mgr.instance(p.id)
    # A configuration command prints a line like the launcher's pid line; ComfyUI's ready line (stdout)
    # comes before the helper's report (stderr).
    helper.text.emit("[launcher] pid=999 start=1\nTo see the GUI go to: http://127.0.0.1:18991\n")
    assert inst.linux_pid == 0 and inst.state == State.STARTING
    helper.report.emit(f"rcl-pid 321 98765 {BOOT}")
    assert (inst.linux_pid, inst.boot_id) == (321, BOOT) and inst.state == State.RUNNING
    rig.mgr.stop(p.id)
    signal = rig.bash("kill -s INT")[-1]
    assert "321" in signal.script and "999" not in signal.script


def test_a4_exit_keeping_detached_lets_them_go_at_once(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18996, restart_on_crash=True)
    plain = Profile(name="Plain", port=18995, comfy_dir="/tmp/rcl-test-not-there")
    window = _window(tmp_path, monkeypatch, [p, plain], {p.id: entry(p)})
    try:
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, ALIVE)
        inst = window.manager.instance(p.id)
        window.manager.start(plain, window.catalog_for(plain))   # a fake start: it stays "starting"
        window._begin_quit(keep_detached=True)
        # Still waiting for the plain one; the detached one is let go already.
        assert not window._closing_for_real and inst.released
        assert p.id not in window.status_poller.urls and not window.idle.tracked(p.id)
        window.manager.stop(p.id)   # e.g. an idle stop now: nothing happens
        assert fakes.bash("kill -s") == [] and inst.state == State.RUNNING
        assert window._unattended_refusal(p) == "the launcher is closing."
        assert p.id in json.loads((tmp_path / "config.detached.json").read_text(encoding="utf-8"))["servers"]
    finally:
        ui_support.close_window(window)


def test_a5_stop_that_finds_the_process_still_there_kills_again_and_rechecks(rig):
    p = rig.profile()
    inst, _helper = rig.start_running(p)
    rig.mgr.stop(p.id)
    for _ in range(4):
        inst._stop_timer.stop()
        inst._advance_stop()
    kills = len(rig.bash("kill -s KILL"))
    rig.bash("rcl_check")[-1].answer(0, ALIVE)
    assert inst.state == State.STOPPING and len(rig.bash("kill -s KILL")) == kills + 1
    assert inst._retry_timer.isActive() and "sending SIGKILL again" in rig.log(p.id)
    first = inst._retry_timer.interval()
    inst._retry_timer.stop()
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, ALIVE)
    assert inst._retry_timer.interval() == 2 * first and inst.state == State.STOPPING
    # Force stop stays possible, and once the process has gone the stop ends.
    terminated = rig.spawned[0].terminated
    rig.mgr.force_stop(p.id)
    assert rig.spawned[0].terminated == terminated + 1
    inst._retry_timer.stop()
    inst._stop_timer.stop()
    inst._advance_stop()
    rig.bash("rcl_check")[-1].answer(0, GONE)
    assert inst.state == State.STOPPED and p.id not in rig.records.servers


def test_a6_a_failing_log_reader_is_restarted_with_backoff_then_given_up(rig):
    p = rig.profile()
    inst, _helper = rig.start_running(p)
    delays = []
    for _ in range(det.HELPER_MAX_FAILS):
        current = FakeHelper.made[-1]
        current.end(marker=False)
        assert current.disposed
        delays.append(inst._retry_timer.interval())
        inst._retry_timer.stop()
        inst._check_identity()
        rig.bash("rcl_check")[-1].answer(0, ALIVE)
    assert delays == [1000, 2000, 4000, 8000, 16000]
    made = len(FakeHelper.made)
    FakeHelper.made[-1].end(marker=False)
    assert inst._retry_timer.interval() == det.HELPER_POLL_MS and "could not be followed" in rig.log(p.id)
    inst._retry_timer.stop()
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, ALIVE)
    assert len(FakeHelper.made) == made and inst._retry_timer.interval() == det.HELPER_POLL_MS
    assert inst.state == State.RUNNING and rig.crashed == []


def test_a7_a_check_that_does_not_answer_starts_again_with_the_running_list(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(-1, "", "")
    checker = rig.mgr._reattach_checker
    assert checker._timer.isActive() and rig.mgr.instance(p.id).checking
    checker._timer.stop()
    checker._ask_running()
    spin()
    running = [c for c in rig.commands if c.kind == "running"]
    assert len(running) == 2
    running[-1].answer(0, "Debian\n")   # its distro stopped meanwhile: not started again by a check
    assert len(rig.bash("rcl_check")) == 1 and p.id not in rig.records.servers


def test_provisional_record_whose_wsl_exe_still_runs_waits_for_its_pid_file(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p, pid=0, start="", boot=""))
    rig.handle = FakeHandle()   # the earlier launcher's wsl.exe still runs: WSL may still be starting
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, GONE)
    inst = rig.mgr.instance(p.id)
    assert inst.checking and p.id in rig.records.servers and rig.reattach_gone == []
    assert rig.handle.closed
    checker = rig.mgr._reattach_checker
    assert checker._timer.isActive()
    checker._timer.stop()
    checker._ask_running()
    [c for c in rig.commands if c.kind == "running"][-1].answer(0, "Ubuntu-24.04\n")
    rig.handle = FakeHandle()
    rig.handle.code = 1          # it has ended now: the same answer is final
    rig.bash("rcl_check")[-1].answer(0, GONE)
    assert p.id not in rig.records.servers and rig.reattach_gone == [[p.name]]


def test_provisional_record_without_a_saved_wsl_exe_waits_a_little(rig):
    import time
    p = rig.profile()
    record = entry(p, pid=0, start="", boot="", win_pid=0, win_created=0)
    record["started_at"] = time.time()   # the launcher died right after the spawn
    rig.records.put(p.id, record)
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, GONE)
    inst = rig.mgr.instance(p.id)
    assert inst.checking and p.id in rig.records.servers
    inst.started_at -= det.PROVISIONAL_GRACE_S + 1
    assert inst.check_result(("gone",)) and p.id not in rig.records.servers


def test_live_server_without_pid_is_not_ended_while_its_wsl_exe_runs(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    inst = rig.mgr.instance(p.id)
    first = FakeHelper.made[-1]
    first.end(marker=False)
    inst._retry_timer.stop()
    inst._check_identity()
    rig.bash("rcl_check")[-1].answer(0, GONE)   # no pid file yet
    assert inst.state == State.STARTING and p.id in rig.records.servers
    assert FakeHelper.made[-1] is not first and FakeHelper.made[-1].started


def test_a8_force_stop_while_the_run_folder_is_prepared(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    write = rig.bash("base64 -d")[-1]
    rig.mgr.force_stop(p.id)
    # E1: busy until the write step has ended (it still works on the run folder).
    assert rig.mgr.state(p.id) == State.STOPPING and rig.mgr.is_busy(p.id)
    write.answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    assert rig.mgr.state(p.id) == State.STOPPED and p.id not in rig.records.servers
    assert not rig.records.path.exists()
    assert rig.spawned == [] and rig.bash("rcl_check") == []
    assert "WSL did not answer" not in rig.log(p.id) and "Stopped before it was started." in rig.log(p.id)


def test_a8_exit_while_the_run_folder_is_prepared_leaves_no_record(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    assert p.id in rig.records.servers
    rig.mgr.release_detached()
    assert p.id not in rig.records.servers and not rig.records.path.exists()


def test_a9_reattached_server_selected_at_start_shows_its_log(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18994)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        assert window._current is not None and window._current.id == p.id
        assert window.log_stack.currentWidget() is window._logs[p.id]
    finally:
        window.manager.release_detached()
        ui_support.close_window(window)


class FakeTray:
    def __init__(self):
        self.tip = ""

    def setToolTip(self, text):
        self.tip = text

    def hide(self):
        pass

    def showMessage(self, *args):
        pass


def test_a10_server_of_a_deleted_configuration_is_listed_and_stoppable(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    deleted = Profile(name="Deleted one", distro="Ubuntu-24.04", keep_running=True, port=18993)
    other = Profile(name="A", port=18995)
    notices = []
    monkeypatch.setattr("rulz_comfy_launcher.ui.main_window.MainWindow._tray_notice",
                        lambda self, text: notices.append(text))
    window = _window(tmp_path, monkeypatch, [other], {deleted.id: entry(deleted)})
    try:
        window._tray = FakeTray()
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, ALIVE)
        status = {e["id"]: e for e in window.control_status()}
        assert status[deleted.id]["name"] == "Deleted one (configuration deleted)"
        assert status[deleted.id]["state"] == "running" and status[deleted.id]["port"] == 18993
        assert [n for n in notices if "configuration was deleted" in n and "Stop all" in n]
        window._refresh_tray_tip()
        assert "Deleted one (detached, configuration deleted)" in window._tray.tip
        # Not stopped by itself; Stop all (and rcl --stop-all) stops it.
        assert fakes.bash("kill -s") == []
        window.stop_all_by_command()
        assert fakes.bash("kill -s INT")
    finally:
        window._tray = None
        window.manager.release_detached()
        ui_support.close_window(window)


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="Windows only")
def test_a11_process_handle_gives_exit_code_259_and_closes():
    import subprocess
    import sys
    from rulz_comfy_launcher import winproc
    popen = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(259)"])
    try:
        popen.wait(30)   # Popen still holds its handle, so the number is not given to another process
        created = winproc.popen_creation_time(popen)
        assert winproc.ProcessHandle.open(popen.pid, created + 1) is None
        handle = winproc.ProcessHandle.open(popen.pid, created)
        assert handle is not None
        with handle:
            assert handle.poll() == 259   # ended with 259: not "still running"
        assert handle._handle is None
    finally:
        popen.wait(30)


def test_g4_force_stop_while_checking_kills_at_once_with_the_identity_checks(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    rig.mgr.force_stop(p.id)
    kill = rig.bash("kill -s KILL")
    assert len(kill) == 1
    assert kill[0].script.startswith(f'[ "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)" = "{BOOT}" ]')
    spin()
    [c for c in rig.commands if c.kind == "running"][0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, GONE)
    assert rig.mgr.state(p.id) == State.STOPPED and p.id not in rig.records.servers
    assert "Stopped." in rig.log(p.id)


def test_g4_stop_asked_while_checking_is_carried_out_and_the_window_told(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    rig.mgr.stop(p.id)
    changes = []
    rig.mgr.state_changed.connect(changes.append)
    spin()
    rig.commands[0].answer(0, "Ubuntu-24.04\n")
    rig.bash("rcl_check")[-1].answer(0, ALIVE)
    inst = rig.mgr.instance(p.id)
    assert not inst.checking and inst.state == State.STOPPING and p.id in changes
    assert rig.bash("kill -s INT")


def test_g4_stop_pending_when_the_launcher_closes_keeps_the_record_and_says_so(rig):
    p = rig.profile()
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    rig.mgr.stop(p.id)
    rig.mgr.release_detached()
    assert p.id in rig.records.servers
    assert "closed before the stop was carried out" in rig.log(p.id)


def test_g4_exit_keeping_detached_still_waits_for_one_being_stopped(qapp, tmp_path, monkeypatch, fakes):
    import ui_support
    from rulz_comfy_launcher.ui import main_window
    p = Profile(name="Kept", distro="Ubuntu-24.04", keep_running=True, port=18996)
    window = _window(tmp_path, monkeypatch, [p], {p.id: entry(p)})
    try:
        monkeypatch.setattr(main_window.QApplication, "quit", staticmethod(lambda: None))
        spin()
        fakes.commands[0].answer(0, "Ubuntu-24.04\n")
        fakes.bash("rcl_check")[-1].answer(0, ALIVE)
        inst = window.manager.instance(p.id)
        window.manager.stop(p.id)
        window._begin_quit(keep_detached=True)
        assert not window._closing_for_real and not inst.released
        window._force_stop_for_quit()
        assert fakes.bash("kill -s KILL")
        FakeHelper.made[-1].end(marker=True)
        assert inst.state == State.STOPPED and window._closing_for_real
        assert not (tmp_path / "config.detached.json").exists()
    finally:
        ui_support.close_window(window)


def test_a5_a_check_during_the_ctrl_c_grace_time_does_not_kill_early(rig):
    p = rig.profile()
    inst, _helper = rig.start_running(p)
    rig.mgr.stop(p.id)
    assert rig.bash("kill -s INT") and inst._stop_timer.isActive()
    inst._check_identity()   # e.g. from the wsl.exe-exit timer or the slow poll
    rig.bash("rcl_check")[-1].answer(0, ALIVE)
    assert rig.bash("kill -s KILL") == [] and inst.state == State.STOPPING and inst._stop_timer.isActive()


def test_a6_a_server_still_starting_without_a_reader_is_checked_at_the_slow_pace(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    rig.bash("base64 -d")[-1].answer(0, "RCL_DIR=/home/u/r\nRCL_DISTRO=Ubuntu-24.04\n")
    inst = rig.mgr.instance(p.id)
    for _ in range(det.HELPER_MAX_FAILS):
        FakeHelper.made[-1].end(marker=False)
        inst._retry_timer.stop()
        inst._check_identity()
        rig.bash("rcl_check")[-1].answer(0, GONE)   # no pid file yet, wsl.exe still runs
    made = len(FakeHelper.made)
    FakeHelper.made[-1].end(marker=False)   # one failure too many: the log is not followed any more
    assert inst._retry_timer.interval() == det.HELPER_POLL_MS
    for _ in range(2):
        inst._retry_timer.stop()
        inst._check_identity()
        rig.bash("rcl_check")[-1].answer(0, GONE)
        assert inst._retry_timer.isActive() and inst._retry_timer.interval() == det.HELPER_POLL_MS
    assert len(FakeHelper.made) == made and inst.state == State.STARTING and p.id in rig.records.servers


# -- D3: findings from the review of the D2 fixes ------------------------------------
def test_e1_stop_during_the_write_step_stays_busy_until_its_process_has_ended(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    write = rig.bash("base64 -d")[-1]
    rig.mgr.stop(p.id)
    assert rig.mgr.state(p.id) == State.STOPPING and p.id in rig.records.servers
    # It timed out: "finished" came, but the killed write script has not ended yet.
    write.process_running = True
    write.answer(-1, "", "", no_answer=True)
    assert rig.mgr.state(p.id) == State.STOPPING and rig.mgr.is_busy(p.id)
    assert rig.mgr.start(p, rig.cat) is False   # a new start cannot race the old write script
    assert len(rig.bash("base64 -d")) == 1
    write.process_running = False
    write.ended.emit()
    assert rig.mgr.state(p.id) == State.STOPPED and p.id not in rig.records.servers
    assert rig.spawned == [] and "Stopped before it was started." in rig.log(p.id)
    assert rig.mgr.start(p, rig.cat) is True   # now it may start again


def test_e1_a_timed_out_write_step_fails_the_start_only_once_its_process_has_ended(rig):
    p = rig.profile()
    rig.mgr.start(p, rig.cat)
    write = rig.bash("base64 -d")[-1]
    write.process_running = True
    write.answer(-1, "", "", no_answer=True)
    assert rig.mgr.state(p.id) == State.STARTING and rig.spawned == []
    write.process_running = False
    write.ended.emit()
    assert rig.mgr.state(p.id) == State.FAILED and p.id not in rig.records.servers and rig.spawned == []


def _sleeper_args():
    import sys
    return sys.executable, ["-c", "import time; time.sleep(60)"]


def test_e2_a_command_whose_process_will_not_end_is_killed_again_and_never_deleted(qapp, monkeypatch):
    from PySide6.QtCore import QProcess
    monkeypatch.setattr(wsl.Command, "KILL_WAIT_MS", 100)
    program, args = _sleeper_args()
    cmd = wsl.Command(program, args, None, 300)
    kills, order = [], []
    cmd._proc.kill = lambda: kills.append(1)       # the kill "does not work"
    cmd.destroyed.connect(lambda *_: order.append("deleted"))
    cmd._proc.finished.connect(lambda *_: order.append("ended"))
    assert _wait_until(lambda: cmd.done)
    assert _wait_until(lambda: len(kills) >= 4)   # the timeout's kill, then again every KILL_WAIT_MS
    assert order == [] and cmd.process_running
    QProcess.kill(cmd._proc)                       # now it really ends
    assert _wait_until(lambda: "deleted" in order)
    assert order == ["ended", "deleted"]


def _helper_running_python(parent=None):
    """A real Helper whose QProcess runs python (never wsl.exe): started by hand instead of start()."""
    helper = det.Helper("", "", "", None, parent)
    program, args = _sleeper_args()
    helper._proc.start(program, args)
    assert helper._proc.waitForStarted(10000)
    return helper


def test_e2_a_disposed_helper_is_deleted_only_once_its_process_has_ended(qapp, monkeypatch):
    from PySide6.QtCore import QProcess
    monkeypatch.setattr(det, "HELPER_KILL_WAIT_MS", 100)
    helper = _helper_running_python()
    kills, order = [], []
    helper._proc.kill = lambda: kills.append(1)
    helper.destroyed.connect(lambda *_: order.append("deleted"))
    helper._proc.finished.connect(lambda *_: order.append("ended"))
    helper.dispose()
    assert _wait_until(lambda: len(kills) >= 3)
    assert order == [] and helper.process_running
    QProcess.kill(helper._proc)
    assert _wait_until(lambda: "deleted" in order)
    assert order == ["ended", "deleted"]


def test_e2_delete_when_idle_waits_for_a_disposed_helper_and_a_timed_out_call(qapp, monkeypatch):
    from PySide6.QtCore import QProcess
    from rulz_comfy_launcher.instance import delete_when_idle
    monkeypatch.setattr(wsl.Command, "KILL_WAIT_MS", 100)
    monkeypatch.setattr(det, "HELPER_KILL_WAIT_MS", 100)
    parent = QObject()
    order = []
    parent.destroyed.connect(lambda *_: order.append("parent deleted"))
    helper = _helper_running_python(parent)
    helper._proc.kill = lambda: None
    helper.dispose()
    program, args = _sleeper_args()
    cmd = wsl.Command(program, args, None, 300, parent)
    cmd._proc.kill = lambda: None
    assert _wait_until(lambda: cmd.done)          # timed out: finished, but its process still runs
    delete_when_idle(parent)
    _deferred(5)
    assert order == []
    helper.destroyed.connect(lambda *_: order.append("helper deleted"))
    QProcess.kill(helper._proc)
    assert _wait_until(lambda: "helper deleted" in order)   # a disposed helper goes once its process has
    _deferred(5)
    assert order == ["helper deleted"]            # the call's process still runs
    QProcess.kill(cmd._proc)
    assert _wait_until(lambda: "parent deleted" in order)


def test_e3_running_list_is_trusted_only_with_registered_names():
    assert run.trusted_running({"debian"}, {"debian", "ubuntu-24.04"}) == {"debian"}
    assert run.trusted_running(set(), {"debian"}) == set()
    assert run.trusted_running({"keine"}, {"debian"}) is None   # a one-word message, not a distro
    assert run.trusted_running({"debian"}, None) is None
    assert run.trusted_running(None, {"debian"}) is None


def test_e3_a_running_list_with_an_unknown_name_means_check_anyway(rig):
    p = rig.profile("Maybe")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    assert [c.kind for c in rig.commands] == ["running", "registered"]
    rig.commands[0].answer(0, "Keine\n")   # not a registered distro: the list is not trusted
    check = rig.bash("rcl_check")[-1]
    assert check.distro == "Ubuntu-24.04" and p.id in rig.records.servers and rig.reattach_gone == []


def test_e3_registered_list_failing_means_check_anyway(rig):
    rig.registered = (-1, "", True)
    p = rig.profile("Maybe")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Debian\n")   # would mean "its distro is down", but cannot be trusted now
    assert rig.bash("rcl_check") and p.id in rig.records.servers and rig.reattach_gone == []


def test_e3_waits_for_both_lists(rig):
    rig.registered_auto = False
    p = rig.profile("Sleeping")
    rig.records.put(p.id, entry(p))
    rig.mgr.reattach(lambda prof: rig.cat)
    spin()
    rig.commands[0].answer(0, "Debian\n")
    assert rig.mgr.instance(p.id).checking and p.id in rig.records.servers
    rig.commands[1].answer(0, "Ubuntu-24.04\nDebian\n")
    assert rig.bash("") == [] and p.id not in rig.records.servers and rig.reattach_gone == [["Sleeping"]]
