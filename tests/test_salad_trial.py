"""scripts/salad_trial.py with a fake SaladCloud, ssh and clock: nothing here can reach the network or spend."""
import base64
import calendar
import email.utils
import hashlib
import http.client as http_client
import io
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))
import rulz_remote as rr  # noqa: E402
import rulz_salad as rs  # noqa: E402
import salad_trial as st  # noqa: E402

GPU = {"id": "g-1", "name": "RTX 3090 (24 GB)", "gpu_class_type": "community",
       "prices": [{"priority": "high", "price": "0.25"}]}
KEY = "secret-key"
HOST_KEY = base64.b64encode(b"a host key").decode()
SHA, MD5 = hashlib.sha256(b"a host key"), hashlib.md5(b"a host key").hexdigest()
HOST_PRINT = "SHA256:" + base64.b64encode(SHA.digest()).decode().rstrip("=")


class Cloud:
    """The API, ssh and the clock in one. `fail` maps "METHOD ending" to errors given before the call works."""

    def __init__(self, fail=None, lost_create=False, change=None, stop_works=True, interrupt=False):
        self.t, self.group, self.running, self.calls = 0.0, None, False, []
        self.fail, self.lost_create, self.change = fail or {}, lost_create, change or {}
        self.stop_works, self.interrupt, self.node, self.disk = stop_works, interrupt, 0, set()
        self.boot, self.deaf = 0, False  # deaf: the container never sees the exit file

    def sleep(self, s):
        self.t += s

    def open(self, request, timeout):
        method, path = request.get_method(), request.full_url.split("/api/public")[1]
        self.calls.append(f"{method} {path.rsplit('/', 1)[-1]}")
        for key, errors in self.fail.items():
            if self.calls[-1] == key and errors:
                raise errors.pop(0)
        body = json.loads(request.data) if request.data else None
        if path.endswith("/gpu-classes"):
            out = {"items": [GPU]}
        elif method == "GET" and path.endswith("/containers"):
            out = {"items": []}
        elif method == "POST" and path.endswith("/containers"):
            spec_texts(body)
            self.group = {**body, "priority": body["container"]["priority"], **self.change}
            if self.lost_create:
                raise TimeoutError
            out = {}
        elif self.group is None:
            raise http(404)
        elif path.endswith("/instances"):
            out = {"instances": [self.row()] if self.running else []}
        elif path.endswith("/start"):
            self.running, self.node, self.disk, out = True, self.node + 1, set(), {}
            self.boot += 1
        elif path.endswith("/stop"):
            self.running, out = self.running and not self.stop_works, {}
        elif path.endswith("/restart"):
            out = {}
        else:
            out = {**self.group, "current_state": {"status": "running" if self.running else "stopped"}}
        return io.BytesIO(json.dumps(out).encode())

    def after_exit(self):
        pass

    def row(self):
        return {"id": f"i{self.node}", "machine_id": f"m{self.node}", "state": "running", "ssh_ip": "203.0.113.9",
                "ssh_port": 2222, "ssh_host_key_fingerprint": HOST_PRINT}

    def run(self, command, stdin, stdout, stderr, timeout):
        done = self.answer(command, stdin.read())
        stdout.write(done.stdout)
        stderr.write(done.stderr)
        return done

    def answer(self, command, input):
        nested, line = any("ProxyCommand" in c for c in command), command[-1]
        out, err, code = b"", b"", 0
        if command[0] == "ssh-keyscan":
            return subprocess.CompletedProcess(command, 0, f"# note\n[1.2.3.4]:2222 ssh-ed25519 {HOST_KEY}\n".encode(), b"")
        if self.interrupt and "sha256sum" in line:
            raise KeyboardInterrupt
        if not nested and any(w in line for w in ("&&", ";", ">", "if [")):  # Salad's ssh starts no shell
            return subprocess.CompletedProcess(command, 0, line[5:].encode() if line.startswith("echo ") else b"", b"")
        if "rulz-ready" in line and line.startswith("cat"):
            out = st.READY.encode()
        elif "exit 7" in line:
            out, err, code = b"out\n", b"err\n", 7
        elif "sha256sum" in line:
            self.sent, out = input, hashlib.sha256(input).hexdigest().encode()
        elif line == "cat":
            out = input
        elif "rulz-speed" in line:
            out = self.sent
        elif "python3" in line:
            out = b'noise\nRULZ-JSON {"ok": 1}\n'
        elif line.startswith("echo x"):
            self.disk.add("m")
        elif "RM-DONE" in line:
            out = b"RM-DONE"
        elif line == "cat /tmp/rulz-id":
            out = f"{self.boot:08x}-0000-0000-0000-000000000000\n".encode() if self.running else b""
        elif "MARK-YES" in line:
            out = b"MARK-YES" if self.disk else b"MARK-NO"
        elif line == "touch /tmp/rulz-exit" and self.running and not self.deaf:
            self.running = False
            self.after_exit()
        if not nested:
            out, err, code = out + err, b"", 1  # Salad's ssh
        return subprocess.CompletedProcess(command, code, out, err)


def spec_texts(body):
    """The API's rules for a command part and an environment value (salad-cloud.yaml): ^.*$ and 1 to 1000 characters."""
    texts = body["container"].get("command", []) + list(body["container"].get("environment_variables", {}).values())
    if any("\n" in v or not 1 <= len(v) <= 1000 for v in texts):
        raise http(400, b'{"title": "One or more validation errors occurred.", "errors": {"command": ["bad"]}}')


def http(code, body=b"{}"):
    return urllib.error.HTTPError("u", code, "m", {}, io.BytesIO(body))


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "HOME", tmp_path / "state")
    return tmp_path


def trial(cloud, stop_test=True):
    args = st.parser().parse_args(["run", "--gpu", "RTX 3090"])
    api = st.Api(KEY, "org", "proj", opener=cloud.open, sleep=cloud.sleep)
    t = st.Trial(api, "rulz-trial-00000000", Path("key"), args.max_minutes, now=lambda: cloud.t, sleep=cloud.sleep,
                 run=cloud.run, say=lambda *_: None)
    return t.go(st.group_body(t.name, GPU, args, "ssh-ed25519 AAAA"), stop_test)


def test_whole_trial_answers_the_questions_and_stops():
    cloud = Cloud()
    report = trial(cloud)
    got = report["results"]
    assert report["ended"] == "complete" and report["stopped"] and not cloud.running
    assert got["salad_ssh"]["exit_code_kept"] is False and got["nested_ssh"]["exit_code_kept"] is True
    assert got["salad_ssh"]["answer"] == "out; echo err >&2; exit 7"
    assert got["nested_ssh"]["round_trip_unchanged"] and got["container_exit"]["verdict"].startswith("not started again")
    assert got["stop_and_start"] == {"disk_kept": False, "same_instance": False, "same_machine": False}
    assert got["restart"]["disk_kept"] is True
    assert KEY not in json.dumps(report) and "203.0.113.9" not in json.dumps(report)
    assert st.load_state()["stopped"] is True


def test_a_lost_create_answer_is_looked_up_and_never_sent_again():
    cloud = Cloud(lost_create=True)
    assert trial(cloud, False)["ended"] == "complete"
    assert cloud.calls.count("POST containers") == 1


@pytest.mark.parametrize("change", [{"replicas": 3}, {"priority": "low"}, {"autostart_policy": True}])
def test_a_group_that_differs_is_never_started(change):
    cloud = Cloud(change=change)
    report = trial(cloud)
    assert "not what was asked for" in report["ended"] and "POST start" not in cloud.calls and report["stopped"]


def test_ctrl_c_and_an_unclear_start_still_stop():
    cloud = Cloud(interrupt=True)
    assert trial(cloud)["stopped"] and not cloud.running
    cloud = Cloud(fail={"POST start": [TimeoutError()]})
    assert trial(cloud)["stopped"] and "POST stop" in cloud.calls


def test_a_stop_that_fails_is_tried_again_and_one_that_never_works_is_said():
    cloud = Cloud(fail={"POST stop": [http(500), http(429)]})
    assert trial(cloud, False)["stopped"] and not cloud.running
    cloud = Cloud(stop_works=False, interrupt=True)
    assert trial(cloud)["stopped"] is False
    assert st.load_state()["stopped"] is False


def test_time_limit_ends_the_trial():
    cloud = Cloud()
    cloud.row = lambda: {"id": "i", "machine_id": "m", "state": "downloading"}
    report = trial(cloud)
    assert "Time ran out" in report["ended"] and report["stopped"] and cloud.t < 105 * 60


def run_cli(monkeypatch, tmp_path, extra, answer="yes"):
    key = tmp_path / "id_ed25519"
    key.write_text("x")
    Path(f"{key}.pub").write_text("ssh-ed25519 AAAA me@home\n")
    cloud = Cloud()
    monkeypatch.setattr(st, "key_works", lambda *_: None)
    args = st.parser().parse_args(["--key", str(key), "run", "--gpu", "3090", *extra])
    return cloud, lambda: st.cmd_run(st.Api(KEY, "o", "p", opener=cloud.open), args, ask=lambda _: answer)


@pytest.mark.parametrize("extra, answer", [([], "yes"), (["--spend"], "no"), (["--spend"], "")])
def test_nothing_is_created_without_spend_and_a_typed_yes(monkeypatch, tmp_path, extra, answer):
    cloud, go = run_cli(monkeypatch, tmp_path, extra, answer)
    assert go() == 0 and cloud.calls == ["GET containers", "GET gpu-classes"]


def test_refused_over_the_limit_or_with_a_group_left(monkeypatch, tmp_path):
    cloud, go = run_cli(monkeypatch, tmp_path, ["--spend", "--max-dollars", "0.01"])
    with pytest.raises(st.TrialError, match="max-dollars"):
        go()
    st.save_state("rulz-trial-00000000", False, "o/p")
    with pytest.raises(st.TrialError, match="Run `stop` first"):
        go()
    assert not any(c.startswith("POST") for c in cloud.calls)


def test_prices_gpus_and_errors():
    assert st.price_of(GPU, "high") == Decimal("0.25")
    for bad in ("", "0", "NaN", "free"):
        with pytest.raises(st.TrialError):
            st.price_of({"name": "x", "prices": [{"priority": "high", "price": bad}]}, "high")
    with pytest.raises(st.TrialError, match="Several"):
        st.pick_gpu([GPU, {**GPU, "id": "2", "name": "RTX 3090 Ti"}], "3090")
    cloud = Cloud(fail={"GET gpu-classes": [http(400, json.dumps({"detail": f"bad {KEY}"}).encode())]})
    with pytest.raises(st.ApiError) as e:
        st.Api(KEY, "o", "p", opener=cloud.open).gpu_classes()
    assert KEY not in str(e.value)


def test_a_refused_create_says_why_and_is_not_stopped_or_feared():
    refusal = http(400, b'{"title": "invalid", "errors": {"container.command[2]": ["must match"]}}')
    cloud = Cloud(fail={"POST containers": [refusal]})
    report = trial(cloud)
    assert "container.command[2]" in report["ended"] and report["stopped"] is True
    assert not any(c in cloud.calls for c in ("POST stop", "POST start")) and st.load_state()["stopped"] is True


def test_the_start_command_is_one_valid_line():
    assert "\n" not in st.BOOT and len(st.BOOT) <= st.TEXT_LIMIT


@pytest.mark.parametrize("name", ["My Project", "Default", "a", "x_y", "-ab"])
def test_a_display_name_is_refused_before_any_request(monkeypatch, name):
    for key, value in (("SALAD_API_KEY", KEY), ("SALAD_ORGANIZATION", "org"), ("SALAD_PROJECT", name)):
        monkeypatch.setenv(key, value)
    with pytest.raises(st.TrialError, match="SALAD_PROJECT"):
        st.make_api()


def test_a_project_that_cannot_be_read_creates_nothing(monkeypatch, tmp_path):
    cloud, go = run_cli(monkeypatch, tmp_path, ["--spend"])
    cloud.fail = {"GET containers": [http(404)]}
    with pytest.raises(st.ApiError, match="Portal's address"):
        go()
    assert cloud.calls == ["GET containers"]


def test_stop_and_delete_refuse_another_project():
    st.save_state("rulz-trial-00000000", False, "org/first")
    api = st.Api(KEY, "org", "second", opener=Cloud().open)
    with pytest.raises(st.TrialError, match="org/first"):
        st.cmd_stop(api, None)
    st.save_state("rulz-trial-00000000", True, "org/first")
    with pytest.raises(st.TrialError, match="org/first"):
        st.cmd_delete(api, None)


def test_a_state_file_of_the_first_version_still_stops():
    st.HOME.mkdir(parents=True)
    st.state_file().write_text('{"name": "rulz-trial-00000000", "stopped": false}')
    assert st.cmd_stop(st.Api(KEY, "org", "proj", opener=Cloud().open), None) == 0
    assert st.load_state()["stopped"] is True


def exit_verdict(after_exit):
    cloud = Cloud()
    cloud.after_exit = lambda: after_exit(cloud)
    return trial(cloud, False)["results"]["container_exit"]


def test_an_exit_is_read_right():
    def moves(cloud):
        cloud.running, cloud.boot = True, cloud.boot + 1
        cloud.row = lambda: {"id": "other", "machine_id": "m", "state": "downloading"}
    assert "starts it again" in exit_verdict(moves)["verdict"]

    def in_place(cloud):  # with a new disk and port too: the ssh address is read again
        cloud.running, cloud.boot, row = True, cloud.boot + 1, cloud.row()
        cloud.row = lambda: {**row, "ssh_port": 3333}
    assert "restarted it in place" in exit_verdict(in_place)["verdict"]


def test_an_exit_that_never_happened_is_no_verdict():
    cloud = Cloud()
    cloud.deaf = True
    got = trial(cloud, False)["results"]["container_exit"]
    assert got["verdict"].startswith("unclear: the container never ended")


def test_lost_connections_and_an_exit_that_never_happened_are_no_verdict():
    cloud = Cloud()
    cloud.deaf, answer, reads = True, cloud.answer, []

    def flaky(command, data):
        if command[-1] == "cat /tmp/rulz-id":
            reads.append(1)
            if 2 <= len(reads) <= 6:  # long enough to pass for an exit
                return subprocess.CompletedProcess(command, 255, b"", b"")
        return answer(command, data)
    cloud.answer = flaky
    assert trial(cloud, False)["results"]["container_exit"]["verdict"].startswith("unclear: the container never ended")


def test_an_instance_still_listed_after_the_exit_is_unclear():
    def lingers(cloud):
        cloud.running, answer = True, cloud.answer
        cloud.answer = lambda c, i: (subprocess.CompletedProcess(c, 255, b"", b"Connection refused")
                                     if "rulz-id" in c[-1] else answer(c, i))
    got = exit_verdict(lingers)
    assert got["verdict"].startswith("unclear: the container is gone") and got["ssh_said"] == "Connection refused"


@pytest.mark.parametrize("lost", ["touch /tmp/rulz-exit", "cat", "cat /tmp/rulz-id"])
def test_one_lost_connection_does_not_cost_the_exit_test(lost):
    cloud = Cloud()
    answer, dropped = cloud.answer, []

    def once(command, data):
        nested = any("ProxyCommand" in c for c in command)
        if command[-1] == lost and (nested or "rulz-id" in lost) and not dropped:
            dropped.append(1)
            return subprocess.CompletedProcess(command, 255, b"", b"")
        return answer(command, data)
    cloud.answer = once
    assert trial(cloud, False)["results"]["container_exit"]["verdict"].startswith("not started again") and dropped


def test_a_short_look_after_the_exit_is_no_verdict():
    def offline(cloud):
        opened, end = cloud.open, cloud.t + 60

        def open_(request, timeout):
            if end < cloud.t < end + 1200 and request.get_method() == "GET":
                raise http(500)
            return opened(request, timeout)
        cloud.open = open_
    cloud = Cloud()
    cloud.after_exit = lambda: offline(cloud)
    args = st.parser().parse_args(["run", "--gpu", "RTX 3090"])
    api = st.Api(KEY, "org", "proj", opener=lambda r, timeout: cloud.open(r, timeout), sleep=cloud.sleep)
    t = st.Trial(api, "rulz-trial-00000000", Path("key"), 90, now=lambda: cloud.t, sleep=cloud.sleep, run=cloud.run,
                 say=lambda *_: None)
    report = t.go(st.group_body(t.name, GPU, args, "ssh-ed25519 AAAA"), False)
    assert "watched for only" in report["results"]["container_exit"]["verdict"] and report["stopped"]


def test_a_gap_in_the_watch_is_no_verdict():
    cloud = Cloud()
    opened, ended = cloud.open, []
    cloud.after_exit = lambda: ended.append(cloud.t)

    def open_(request, timeout):
        if ended and ended[0] + 100 < cloud.t < ended[0] + 500:
            raise http(500)
        return opened(request, timeout)
    cloud.open = open_
    assert "with a gap of" in trial(cloud, False)["results"]["container_exit"]["verdict"]


def test_a_machine_that_never_gets_ready_is_swapped():
    cloud = Cloud()
    row = cloud.row
    cloud.row = lambda: {**row(), "state": "downloading"} if cloud.node == 1 else row()
    assert trial(cloud, False)["results"]["container_exit"]["verdict"].startswith("not started again")


def test_a_new_port_during_the_setup_is_followed():
    cloud = Cloud()
    answer, row = cloud.answer, cloud.row
    cloud.row = lambda: {**row(), "ssh_port": 2222 if cloud.t < 20 else 3333}
    cloud.answer = lambda c, i: (answer(c, i) if "3333" in " ".join(c) else subprocess.CompletedProcess(c, 255, b"", b""))
    assert trial(cloud, False)["results"]["container_exit"]["verdict"].startswith("not started again")
    assert cloud.t < 1800


@pytest.mark.parametrize("bad, said", [(1, b""), (2, b"RULZ-NO-SSHD")])
def test_another_machine_is_tried_at_every_start(bad, said):
    cloud = Cloud()
    answer = cloud.answer
    cloud.answer = lambda c, i: (subprocess.CompletedProcess(c, 0, said, b"")
                                 if cloud.node == bad and "rulz-ready" in c[-1] else answer(c, i))
    report = trial(cloud)
    assert report["ended"] == "complete" and report["results"]["stop_and_start"]["disk_kept"] is False


def test_a_long_outage_at_the_end_still_ends_in_a_stop():
    cloud = Cloud()
    opened, down = cloud.open, []

    def open_(request, timeout):
        if request.full_url.endswith("/stop") and not down:
            down.append(cloud.t + 3000)
        if down and cloud.t < down[0]:
            raise urllib.error.URLError("offline")
        return opened(request, timeout)
    cloud.open = open_
    assert trial(cloud, False)["stopped"] and not cloud.running


def test_the_bill_with_and_without_an_exit_that_ends_it():
    report = trial(Cloud(), False)
    exit_ = report["results"]["container_exit"]
    assert exit_["watched_s"] >= st.EXIT_WATCH - 60 and exit_["shown_running_s"] <= 60
    assert report["running_s"] < 600  # nothing is counted after the exit
    text = st.bill({"running_s": 1800, "results": {"container_exit": {**exit_, "watched_s": 900, "shown_running_s": 0}}},
                   Decimal("0.2"))
    assert "$0.100" in text and "$0.150" in text


def test_the_disk_tests_do_not_measure_the_exit_and_need_a_start():
    cloud = Cloud()
    opened, starts = cloud.open, []

    def open_(request, timeout):
        if request.full_url.endswith("/start"):
            starts.append(1)
            if len(starts) == 2:
                raise http(400)
        return opened(request, timeout)
    cloud.open = open_
    report = trial(cloud)
    assert report["ended"] == "complete" and report["results"]["start_after_exit"].startswith("FAILED")
    assert "restart" not in report["results"] and "stop_and_start" not in report["results"]


@pytest.mark.parametrize("error", [http_client.IncompleteRead(b"x"), http_client.BadStatusLine("x"), RuntimeError("bug")])
def test_a_broken_answer_to_the_stop_does_not_leave_it_running(error):
    cloud = Cloud(fail={"POST stop": [error]})
    assert trial(cloud, False)["stopped"] and not cloud.running


def test_a_start_that_shows_late_is_not_taken_for_stopped():
    cloud = Cloud()
    opened, due = cloud.open, []

    def open_(request, timeout):
        if due and cloud.t >= due[0]:
            due.clear()
            cloud.running = True
        if request.full_url.endswith("/start"):
            due.append(cloud.t + 25)
            raise TimeoutError
        if request.full_url.endswith("/stop") and not cloud.running:
            raise http(400)
        return opened(request, timeout)
    cloud.open = open_
    assert trial(cloud)["stopped"] and not cloud.running and not due


def test_a_node_without_sshd_and_a_refused_key_say_so():
    for out, err, text in ((b"RULZ-NO-SSHD\nE: mirror", b"", "E: mirror"), (b"", b"Permission denied (publickey)", "SSH Keys")):
        cloud = Cloud()
        cloud.answer = lambda c, i, out=out, err=err: subprocess.CompletedProcess(c, 255, out, err)
        report = trial(cloud)
        assert text in report["ended"] and report["stopped"]


def test_a_key_with_a_passphrase_is_refused_before_billing():
    def run(own, agent):
        return lambda c, **_: subprocess.CompletedProcess(c, 0 if (own if c[0] == "ssh-keygen" else agent) else 1,
                                                          b"ssh-ed25519 AAAA", b"")
    st.key_works(Path("k"), "ssh-ed25519 AAAA", run(True, False))
    st.key_works(Path("k"), "ssh-ed25519 AAAA", run(False, True))
    with pytest.raises(st.TrialError, match="passphrase"):
        st.key_works(Path("k"), "ssh-ed25519 AAAA", run(False, False))
    with pytest.raises(st.TrialError, match="not a pair"):
        st.key_works(Path("k"), "ssh-ed25519 BBBB", run(True, False))


def test_an_exit_nobody_saw_is_no_verdict(monkeypatch):
    look = st.Trial.look
    for answer in (None, ("deploying", [])):
        cloud = Cloud()

        def looked(self, cloud=cloud, answer=answer):
            if cloud.running or not self.started or self.report["results"].get("container_exit"):
                return look(self)
            if answer is None:
                raise st.ApiError("offline")
            return answer
        monkeypatch.setattr(st.Trial, "look", looked)
        got = trial(cloud, False)["results"]["container_exit"]
        assert got.startswith("FAILED") if answer is None else got["verdict"].startswith("unclear")


def test_a_restart_that_cannot_be_set_up_is_no_result():
    cloud = Cloud()
    answer = cloud.answer
    cloud.answer = lambda c, i: (subprocess.CompletedProcess(c, 124, b"", b"") if "RM-DONE" in c[-1] else answer(c, i))
    assert trial(cloud)["results"]["restart"].startswith("FAILED")


@pytest.mark.parametrize("said", [HOST_PRINT, HOST_PRINT + "=", HOST_PRINT[7:], f"256 {HOST_PRINT} host (ED25519)",
                                  SHA.hexdigest(), SHA.hexdigest().upper(), f"ssh-ed25519 {HOST_KEY}", "MD5:" + MD5,
                                  ":".join(MD5[i:i + 2] for i in range(0, 32, 2))])
def test_every_usual_fingerprint_form_matches(said):
    cloud = Cloud()
    row = cloud.row
    cloud.row = lambda: {**row(), "ssh_host_key_fingerprint": said}
    assert trial(cloud, False)["results"]["host_key"].startswith("matches")


def test_another_fingerprint_is_shown_and_the_trial_goes_on():
    cloud = Cloud()
    row = cloud.row
    other = "SHA256:" + HOST_PRINT[7:].swapcase()  # (base64: the case counts)
    cloud.row = lambda: {**row(), "ssh_host_key_fingerprint": other}
    report = trial(cloud, False)
    assert report["ended"] == "complete" and report["results"]["host_key"].startswith("DOES NOT MATCH")
    assert other in report["results"]["host_key"] and HOST_PRINT in report["results"]["host_key"]


def test_a_disk_check_without_an_answer_is_a_failed_test_not_the_end():
    cloud = Cloud()
    answer = cloud.answer
    cloud.answer = lambda c, i: (subprocess.CompletedProcess(c, 0, b"huh", b"") if "MARK-YES" in c[-1] else answer(c, i))
    report = trial(cloud)
    assert report["ended"] == "complete" and "huh" in report["results"]["restart"]
    assert report["results"]["stop_and_start"].startswith("FAILED") and report["stopped"]


def test_a_machine_without_sshd_is_left_for_another_within_the_time_limit():
    cloud = Cloud()
    answer, asked = cloud.answer, []

    def first_is_bad(c, i):
        if c[-1].startswith("cat /tmp/rulz-ready"):
            asked.append(1)
            if len(asked) == 1:
                return subprocess.CompletedProcess(c, 0, b"RULZ-NO-SSHD\nE: 400", b"")
        return answer(c, i)
    cloud.answer = first_is_bad
    report = trial(cloud, False)
    assert report["ended"] == "complete" and report["stopped"] and cloud.calls.count("POST start") == 2
    cloud = Cloud()
    cloud.answer = lambda c, i: subprocess.CompletedProcess(c, 0, b"RULZ-NO-SSHD\nE: 400", b"")
    report = trial(cloud)
    assert "E: 400" in report["ended"] and report["stopped"] and cloud.calls.count("POST start") == 3


class Answer(io.BytesIO):
    headers: dict = {}


class Timed(Cloud):
    """A SaladCloud with schedules. `spelling`: the fields it knows; others are ignored without an error. `pc`: how far
    this PC's clock is off. `plan` holds the planned ends that count."""

    def __init__(self, spelling="-", works=True, late=20, pc=0, date=True, **kw):
        super().__init__(**kw)
        self.spelling, self.works, self.late, self.pc, self.date = spelling, works, late, pc, date
        self.plan, self.plans, self.status = [], [], None
        self.t = 1_800_000_000.0

    def tick(self):
        if self.works and self.group and any(p + self.late <= self.t < p + self.late + 60 for p in self.plan):
            self.group["replicas"], self.running = 0, False

    def sleep(self, s):
        while s > 0:
            self.t += min(s, 10)
            s -= 10
            self.tick()

    def open(self, request, timeout):
        if request.get_method() == "PATCH":
            self.calls.append("PATCH")
            assert request.get_header("Content-type") == "application/merge-patch+json"
            body, x = json.loads(request.data), self.spelling
            known = {f"scheduled{x}scaling{x}enabled", f"scaling{x}actions"}
            self.group.update({k: v for k, v in body.items() if k in known})
            if known <= set(body):
                self.plan = [self.when(a["schedule"]) for a in body[f"scaling{x}actions"]]
                self.plans.append(self.plan)
            reply = Answer(b"{}")
        else:
            reply = Answer(super().open(request, timeout).read())
        reply.headers = {"Date": email.utils.formatdate(self.t, usegmt=True)} if self.date else {}
        return reply

    def when(self, schedule):
        m, h, d, mo = map(int, schedule.split()[:4])
        return calendar.timegm((time.gmtime(self.t).tm_year, mo, d, h, m, 0))


def timed(cloud):
    args = st.parser().parse_args(["schedule", "--gpu", "RTX 3090"])
    api = st.Api(KEY, "org", "proj", opener=lambda r, timeout: cloud.open(r, timeout), sleep=cloud.sleep)
    t = st.Trial(api, "rulz-trial-00000000", Path("key"), args.max_minutes, now=lambda: cloud.t, sleep=cloud.sleep,
                 run=cloud.run, say=lambda *_: None, wall=lambda: cloud.t + cloud.pc)
    return t.go(st.schedule_body(t.name, GPU, args), steps=t.schedule_steps)


@pytest.mark.parametrize("spelling, pc", [("-", 0), ("_", 0), ("-", -10800), ("-", 500)])
def test_a_timed_stop_that_works(spelling, pc):
    cloud = Timed(spelling, pc=pc)
    report = timed(cloud)
    got = report["results"]["timed_stop"]
    assert got["verdict"].startswith("YES") and "BUT" not in got["verdict"] and 10 <= got["ended_after_s"] <= 40
    assert report["ended"] == "complete" and report["stopped"] and report["running_s"] < 1300
    safety, one, two = cloud.plans[0], cloud.plans[-2], cloud.plans[-1]
    assert safety[0] in one and safety[0] in two and min(two) - min(one) == st.MOVED_BY and safety[0] > max(min(two), 0)


def test_the_schedule_is_read_in_any_usual_form():
    cloud = Timed()
    opened = cloud.open

    def open_(request, timeout):
        reply = opened(request, timeout)
        got = json.loads(reply.read())
        for a in got.get("scaling-actions") or []:
            a["schedule"] = "  ".join(p.zfill(2) if p.isdigit() else p for p in a["schedule"].split())
        new = Answer(json.dumps(got).encode())
        new.headers = reply.headers
        return new
    cloud.open = open_
    assert timed(cloud)["results"]["timed_stop"]["verdict"].startswith("YES")


@pytest.mark.parametrize("kw, said", [({"spelling": "?"}, "did not take the schedule"), ({"date": False}, "no usable time")])
def test_without_a_schedule_or_a_clock_nothing_bills(kw, said):
    cloud = Timed(**kw)
    report = timed(cloud)
    assert said in report["ended"] and "POST start" not in cloud.calls and report["stopped"]


def test_a_timed_stop_that_never_comes_is_stopped_by_the_script():
    cloud = Timed(works=False)
    report = timed(cloud)
    assert report["results"]["timed_stop"]["verdict"].startswith("NO: still running") and not cloud.running


def test_the_safety_end_works_while_the_pc_is_offline():
    cloud = Timed()
    opened, tick = cloud.open, cloud.tick

    def missed():  # the moved end is missed; only the safety end is left
        cloud.plan = cloud.plan[-1:] if len(cloud.plans) >= 3 else cloud.plan
        tick()

    def open_(request, timeout):
        if len(cloud.plans) >= 3 and min(cloud.plans[2]) - 60 < cloud.t < cloud.plans[0][0] + 600:
            raise urllib.error.URLError("offline")
        return opened(request, timeout)
    cloud.open, cloud.tick = open_, missed
    report = timed(cloud)
    assert "could not be read" in report["results"]["timed_stop"]["verdict"] and report["stopped"]
    assert cloud.group["replicas"] == 0


def test_a_group_at_0_that_never_says_stopped_is_stopped():
    cloud = Timed()
    opened = cloud.open

    def open_(request, timeout):
        reply = opened(request, timeout)
        if b"current_state" not in reply.getvalue() or cloud.group["replicas"]:
            return reply
        new = Answer(json.dumps({**json.loads(reply.getvalue()), "current_state": {"status": "running"}}).encode())
        new.headers = reply.headers
        return new
    cloud.open = open_
    start = cloud.t
    report = timed(cloud)
    assert report["results"]["timed_stop"]["verdict"].startswith("YES") and report["stopped"] and cloud.t - start < 7200


FIRST, SECOND = 1000.0, 1480.0


def record(off=SECOND + 20, left=None, end=None, skip=(), back=None, update=None, tail=None, blip=None):
    """Samples every 10 seconds: replicas 0 from `off`, no machine from `left`, no answers within `skip`."""
    left, end = off if left is None else left, end or min(off, SECOND + 900) + 600
    out = []
    for at in range(600, int(end) + 1, 10):
        if skip and skip[0] < at < skip[1]:
            continue
        rows = [{"id": "a", "state": "running", "update_time": 2 if update and at > update else 1}]
        if at >= left:
            rows = [{**rows[0], "state": tail}] if tail else []
        if back and at >= back:
            rows = [{"id": "b", "state": "creating", "update_time": 3}]
        out.append({"at": float(at), "off": at >= off or at == blip, "group": "running", "replicas": 0 if at >= off else 1, "rows": rows})
    return st.judge(out, FIRST, SECOND, 600.0, float(end))


@pytest.mark.parametrize("kw, verdict", [
    ({}, "YES"),
    ({"off": SECOND - 40}, "YES"),  # the scheduler's clock is a little ahead
    ({"update": 700}, "YES: SaladCloud ended it by itself at the moved time, and no machine came back (check the Portal's "
                      "usage too), BUT"),
    ({"off": FIRST + 20}, "NO: it ended before the moved time"),
    ({"off": FIRST + 20, "left": SECOND + 10}, "NO: it ended before the moved time"),  # set to 0 early, slow to go
    ({"off": FIRST + 540 + 300}, "unclear: it ended, but so late"),
    ({"off": 800.0}, "unclear: it ended before either"),
    ({"off": 9999.0, "end": SECOND + 900}, "NO: still running"),
    ({"off": 9999.0, "left": SECOND, "end": SECOND + 900}, "unclear: no machine is running"),
    ({"off": SECOND + 200, "left": SECOND + 20}, "unclear: the machine had left"),
    ({"left": 9999.0}, "NO: the group was set to 0, but"),
    ({"back": SECOND + 200}, "NO: it was ended, but a machine came back"),
    ({"blip": 1010}, "unclear: it was shown as ended once"),
    ({"left": SECOND + 500}, "unclear: it ended, but was not watched long enough"),
    ({"skip": (590, SECOND + 15)}, "unclear: SaladCloud could not be read"),
    ({"tail": "stopping"}, "unclear: a machine is still shown as stopping"),
    ({"skip": (SECOND, SECOND + 900)}, "unclear: SaladCloud could not be read"),
    ({"off": 9999.0, "end": SECOND + 900, "skip": (SECOND, 9999)}, "unclear: SaladCloud could not be read"),
])
def test_the_record_is_judged_right(kw, verdict):
    assert record(**kw)["verdict"].startswith(verdict)


def test_the_planned_minute_over_midnight_and_new_year():
    assert st.cron(calendar.timegm((2026, 12, 31, 23, 59, 59)) + 1) == "0 0 1 1 *"


# ---------------------------------------------------------------- the trainer's own image (`app`)

MADE = {f"{st.APP_JOB}/lora.safetensors": b"weights" * 99, f"{st.APP_JOB}/run.yaml": b"steps: 20\n"}


class AppCloud(Timed):
    """The machine with the trainer's image on it. `polls`: what the run's state is read as, one after the other."""

    def __init__(self, polls=None, problems=(), refuse="", damaged=False, hangs="", **kw):
        super().__init__(**kw)
        self.hangs = hangs
        self.polls = polls or [("queued", 0), None, ("running", 7), ("done", st.APP_STEPS)]
        self.problems, self.refuse, self.damaged, self.marks, self.done = list(problems), refuse, damaged, {}, []

    def connect(self, wanted, key, api=None):
        self.sleep(5)
        if not self.running:
            raise rs.SaladError("no machine")
        return {"id": wanted, "host": "203.0.113.9", "port": 2222, "disk": f"d{self.node}", "problems": self.problems,
                "checked": True}

    def hang(self, what):
        """tar over an ssh that stays up and says nothing."""
        if self.hangs == what:
            self.t += 24 * 3600
            threading.Event().wait(20)

    def remote(self, instance, key, folder, conn=None, remember=True):
        assert instance == "salad:rulz-trial-00000000" and conn["disk"] == f"d{self.node}" and remember is False
        return self

    # what rulz_remote.Remote answers
    def agent_json(self, *args):
        self.done.append(args[0])
        return {"status": {"webui_running": True, "trainer": {"version": "1.2.3"}, "gpus": [], "disk_free_gb": 99,
                           "no_gpu": "nvidia-smi showed no GPU", "dataset_marks": self.marks},
                "snapshot": {}, "files": {"base": "/w/out put", "files": [{"path": n, "size": len(d)} for n, d in MADE.items()]}}[args[0]]

    def agent(self, *args, config=None, retry=True, timeout=None):
        self.done.append(args[0])
        code, out, err = 0, b"", b""
        if args[0] == "start":
            assert retry is False and json.loads(config)["steps"] == st.APP_STEPS  # (a start is never sent twice)
            code, err = (1, self.refuse.encode()) if self.refuse else (0, b"")
        elif args[0] == "poll":
            now = self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
            if now is None:
                raise rr.Unreachable("the connection was lost")
            if now == "moved":
                raise rr.Moved(rr.MOVED)
            state = "queued" if now[0] == "paused" else now[0]
            out = json.dumps({"state": state, "paused": now[0] == "paused", "step": now[1], "total": st.APP_STEPS,
                              "error": None}).encode()
        elif args[0] == "log":
            out = b"line one\nthe last line\n"
        return subprocess.CompletedProcess(args, code, out, err)

    def run(self, command, *a, timeout=None):
        if a:
            return super().run(command, *a, timeout)
        assert command.startswith("cd '/w/out put' && sha256sum -- ")
        lines = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in MADE.items()]
        return subprocess.CompletedProcess([], 0, "\n".join(lines).encode() + b"\n", b"")

    def send(self, remote, items, target, **kw):
        self.hang("upload")
        folder, name = items[0]
        assert target == "datasets" and len(list(folder.glob("*.png"))) == len(list(folder.glob("*.txt"))) == 4
        self.marks = kw["marks"]

    def fetch(self, remote, base, files, dest):
        self.hang("download")
        for n in files:
            (dest / n).parent.mkdir(parents=True, exist_ok=True)
            (dest / n).write_bytes(MADE[n][: -1 if self.damaged else None])
        return []


def on_app(monkeypatch, cloud):
    monkeypatch.setattr(rs, "find_connection", cloud.connect)
    monkeypatch.setattr(rr, "Remote", cloud.remote)
    monkeypatch.setattr(rr, "send", cloud.send)
    monkeypatch.setattr(rr, "fetch", cloud.fetch)
    args = st.parser().parse_args(["app", "--gpu", "RTX 3090"])
    api = st.Api(KEY, "org", "proj", opener=lambda r, timeout: cloud.open(r, timeout), sleep=cloud.sleep)
    t = st.Trial(api, "rulz-trial-00000000", Path("key"), args.max_minutes, now=lambda: cloud.t, sleep=cloud.sleep,
                 run=cloud.run, say=lambda *_: None, wall=lambda: cloud.t)
    return t.go(st.app_body(t.name, GPU, args, "ssh-ed25519 AAAA"), steps=t.app_steps)


def test_the_apps_image_from_start_to_a_compared_download(monkeypatch):
    cloud = AppCloud()
    begun = cloud.t
    report = on_app(monkeypatch, cloud)
    got = report["results"]
    assert report["ended"] == "complete" and report["stopped"] and not cloud.running
    assert got["app"]["version"] == "1.2.3" and got["upload"] == "works"
    assert got["app"]["gpus"] == [] and got["app"]["no_gpu"] == "nvidia-smi showed no GPU"  # (an empty list says why)
    assert got["training"]["state"] == "done" and got["training"]["log_ends"] == ["the last line"]
    assert got["download"]["all_the_same"] and got["download"]["lora"] and got["download"]["files"] == 2
    assert KEY not in json.dumps(report) and "203.0.113.9" not in json.dumps(report)
    # SaladCloud's own stop is set before anything bills, and comes just after the time limit
    assert cloud.calls.index("PATCH") < cloud.calls.index("POST start")
    assert 90 * 60 <= cloud.plans[0][0] - begun <= 93 * 60
    # and the same once more on the running group, which is the case the trial of 2026-12-26 proved
    assert "PATCH" in cloud.calls[cloud.calls.index("POST start"):] and cloud.plans[1] == [cloud.plans[0][0] + 60]
    for name, data in MADE.items():  # the machine's own copy is gone with the stop
        assert (st.HOME / "rulz-trial-00000000" / name).read_bytes() == data


def test_the_group_runs_the_image_of_this_version_with_its_own_command():
    args = st.parser().parse_args(["app", "--gpu", "RTX 3090"])
    body = st.app_body("n", GPU, args, "ssh-ed25519 AAAA")
    assert args.image == f"{st.APP_IMAGE}:{st.app_version()}" == body["container"]["image"]
    assert "command" not in body["container"] and body["container"]["environment_variables"] == {"RULZ_PUBKEY": "ssh-ed25519 AAAA"}
    with pytest.raises(SystemExit):  # too short for the download of the image, the models and the training
        st.parser().parse_args(["app", "--gpu", "RTX 3090", "--max-minutes", "45"])
    assert body["autostart_policy"] is False and body["replicas"] == 1 and args.priority == "high" and not args.spend


def test_without_saladclouds_own_stop_the_app_test_never_starts(monkeypatch):
    cloud = AppCloud(spelling="?")
    report = on_app(monkeypatch, cloud)
    assert "did not take the schedule" in report["ended"] and "POST start" not in cloud.calls and report["stopped"]


@pytest.mark.parametrize("kw, failed, said", [
    ({"refuse": "no such dataset"}, "training", "no such dataset"), ({"polls": [("error", 3)]}, "training", "did not finish"),
    ({"polls": [("done", 3)]}, "training", "did not finish"), ({"polls": [None]}, "training", "could not be read any more"),
    ({"polls": [("running", 3), "moved", ("running", 0)]}, "training", "another machine"),
    ({"polls": [("queued", 0), ("paused", 0)]}, "training", "queue is paused"),
    ({"damaged": True}, "download", "not whole")])
def test_what_fails_in_the_app_is_a_result_and_the_machine_is_stopped(monkeypatch, kw, failed, said):
    cloud = AppCloud(**kw)
    report = on_app(monkeypatch, cloud)
    assert said in json.dumps(report["results"][failed]) and report["stopped"] and not cloud.running
    assert cloud.done.count("start") == 1


def test_a_run_that_never_ends_is_stopped_at_the_time_limit(monkeypatch):
    cloud = AppCloud(polls=[("running", 1)])
    begun = cloud.t
    report = on_app(monkeypatch, cloud)
    assert "time limit" in report["ended"] and report["stopped"] and cloud.t - begun < 100 * 60


@pytest.mark.parametrize("what", ["upload", "download"])
def test_a_transfer_that_hangs_ends_at_the_time_limit(monkeypatch, what):
    cloud, begun = AppCloud(hangs=what), time.monotonic()
    report = on_app(monkeypatch, cloud)
    assert "time limit" in report["ended"] and report["stopped"] and not cloud.running and time.monotonic() - begun < 15


def test_no_machine_is_started_after_the_time_limit(monkeypatch):
    """A bad machine shows just before the limit, and its stop goes past it: SaladCloud's own stop may be over by then."""
    cloud = AppCloud(problems=["no GPU"])
    opened, connect, started = cloud.open, cloud.connect, []

    def open_(request, timeout):
        if request.full_url.endswith("/start"):
            started.append(cloud.t)
        return opened(request, timeout)

    def late(*args, **kw):
        cloud.t = started[0] + 90 * 60 - 100  # (a start now could be taken when SaladCloud's own stop is over)
        return connect(*args, **kw)
    cloud.open, cloud.connect = open_, late
    report = on_app(monkeypatch, cloud)
    assert "time limit" in report["ended"] and cloud.calls.count("POST start") == 1 and report["stopped"]


def test_no_machine_is_started_when_the_schedule_took_too_long(monkeypatch):
    """SaladCloud takes hours to answer: its own stop, in the plan now, is over. It would come back only after a year."""
    cloud = AppCloud()
    opened = cloud.open

    def open_(request, timeout):
        reply = opened(request, timeout)
        if request.get_method() == "PATCH":
            cloud.t += 2 * 3600
        return reply
    cloud.open = open_
    report = on_app(monkeypatch, cloud)
    assert "no machine is started" in report["ended"] and "POST start" not in cloud.calls and report["stopped"]


@pytest.mark.parametrize("lost", [True, False])
def test_the_second_stop_must_hold_on_the_running_group(monkeypatch, lost):
    cloud = AppCloud()
    opened = cloud.open

    def open_(request, timeout):
        if cloud.running:
            cloud.spelling = "?"  # (from now on it takes no schedule; what it still shows is the old one, or none)
            if lost:
                cloud.group = {k: v for k, v in cloud.group.items() if "scal" not in k}
        return opened(request, timeout)
    cloud.open = open_
    report = on_app(monkeypatch, cloud)
    assert "did not take the schedule" in report["ended"] and report["stopped"] and "start" not in cloud.done


def test_a_machines_address_is_in_no_report(monkeypatch):
    cloud = AppCloud()

    def refused(wanted, key, api=None):
        cloud.sleep(5)
        raise rs.SaladError("ssh: connect to host 203.0.113.9 port 2222: Connection refused")
    cloud.connect = refused
    report = on_app(monkeypatch, cloud)
    assert "Connection refused" in json.dumps(report) and "203.0.113.9" not in json.dumps(report) and report["stopped"]


def test_a_refused_key_ends_it_on_the_first_machine(monkeypatch):
    cloud = AppCloud()

    def refused(wanted, key, api=None):
        cloud.sleep(3)
        raise rs.Refused("SaladCloud refused your ssh key.")
    cloud.connect = refused
    report = on_app(monkeypatch, cloud)
    assert "refused your ssh key" in report["ended"] and cloud.calls.count("POST start") == 1 and report["stopped"]
    assert report["running_s"] < 120


def test_a_price_that_rose_starts_nothing(monkeypatch, tmp_path, capsys):
    cloud, _ = run_cli(monkeypatch, tmp_path, [])
    args = st.parser().parse_args(["--key", str(tmp_path / "id_ed25519"), "run", "--gpu", "3090", "--spend"])

    def yes(_):
        monkeypatch.setitem(GPU, "prices", [{"priority": "high", "price": "0.26"}])
        return "yes"
    monkeypatch.setattr(st.time, "sleep", cloud.sleep)
    assert st.cmd_run(st.Api(KEY, "o", "p", opener=cloud.open, sleep=cloud.sleep), args, ask=yes) == 1
    assert "$0.26 per hour now, not $0.25" in capsys.readouterr().out and "POST start" not in cloud.calls
    assert st.load_state()["stopped"] is True


def test_the_report_keeps_the_kernels_version():
    cloud = Cloud()
    answer = cloud.answer

    def kernel(command, data):
        done = answer(command, data)
        done.stdout = done.stdout.replace(b'{"ok": 1}', b'{"kernel": "5.15.167.4-microsoft-standard-WSL2", "at": "10.1.2.3"}')
        return done
    cloud.answer = kernel
    text = json.dumps(trial(cloud, False))
    assert "5.15.167.4-microsoft" in text and "10.1.2.3" not in text


def test_the_key_is_sent_to_no_other_address():
    handlers = [h for h in st.Api(KEY, "o", "p").open.__self__.handlers
                if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert len(handlers) == 1 and handlers[0].redirect_request(None, None, 302, "", {}, "https://elsewhere") is None


def test_a_machine_that_does_not_fit_is_left_for_another(monkeypatch):
    cloud = AppCloud(problems=["PyTorch cannot use the GPU"])
    report = on_app(monkeypatch, cloud)
    assert "PyTorch cannot use the GPU" in report["ended"] and cloud.calls.count("POST start") == 3 and report["stopped"]


def test_the_made_up_picture_is_a_png():
    Image = pytest.importorskip("PIL.Image")
    with Image.open(io.BytesIO(st.picture(120, 64))) as image:
        assert image.size == (64, 64) and image.convert("RGB").getpixel((63, 0)) == (31, 0, 120)


def test_app_creates_nothing_without_spend(monkeypatch, tmp_path, capsys):
    cloud, _ = run_cli(monkeypatch, tmp_path, [])
    args = st.parser().parse_args(["--key", str(tmp_path / "id_ed25519"), "app", "--gpu", "3090"])
    assert st.cmd_run(st.Api(KEY, "o", "p", opener=cloud.open), args) == 0
    said = capsys.readouterr().out
    assert cloud.calls == ["GET containers", "GET gpu-classes"] and st.APP_IMAGE in said and "keep this PC on" in said
