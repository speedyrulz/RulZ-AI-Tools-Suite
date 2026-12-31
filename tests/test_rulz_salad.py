"""scripts/vast/rulz_salad.py and the SaladCloud side of rulz_remote.py, with a fake SaladCloud and a fake ssh: nothing
here can reach the network, and nothing can start, stop or pay for anything."""
import base64
import hashlib
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_remote as remote  # noqa: E402
import rulz_salad as salad  # noqa: E402
from rulz_ids import SALAD, VAST  # noqa: E402

KEY = "secret-api-key"
GROUP = "salad:my-group"
HOST_KEY = base64.b64encode(b"a host key").decode()
SHA = hashlib.sha256(b"a host key")
PRINT = "SHA256:" + base64.b64encode(SHA.digest()).decode().rstrip("=")
BOOT = {"boot": "b", "state": "ready", "ssh": "ok", "problems": []}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(salad, "HOME", tmp_path / "with space")
    monkeypatch.setattr(remote, "STATE", tmp_path / "vast")
    monkeypatch.setattr(remote, "CONNECTION", tmp_path / "vast" / "connection.json")
    monkeypatch.setattr(remote, "PULLS", tmp_path / "vast" / "runs")
    for name in ("RULZ_SALAD_KEY", "RULZ_VAST_KEY", "RULZ_VAST_INSTANCE"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


class Cloud:
    """The API's answers and what ssh says. `calls` holds every request, `sshs` every ssh."""

    def __init__(self, **row):
        self.row = {"id": "i-1", "machine_id": "m-1", "state": "running", "ssh_ip": "203.0.113.9", "ssh_port": 2222,
                    "ssh_host_key_fingerprint": PRINT, **row}
        self.rows, self.group = [self.row], {
            "priority": "high", "current_state": {"status": "running"},
            "container": {"resources": {"gpu_classes": ["g-1"]}}}
        self.classes = [{"id": "g-1", "name": "RTX 3090 (24 GB)", "prices": [{"priority": "high", "price": "0.20"},
                                                                             {"priority": "low", "price": "0.05"}]}]
        self.boot, self.inner, self.offered = json.dumps(BOOT).encode(), b"rulz-ok\n", HOST_KEY
        self.disk = "ZGlzayAx"  # the machine's own host key, made at the first boot on its disk
        self.outer_error, self.inner_error = b"", b""
        self.calls, self.sshs, self.fail = [], [], []

    def open(self, request, timeout):
        self.calls.append((request.get_method(), request.full_url, dict(request.header_items())))
        if self.fail:
            raise self.fail.pop(0)
        url = request.full_url
        return io.BytesIO(json.dumps({"instances": self.rows} if url.endswith("/instances") else
                                     {"items": self.classes} if url.endswith("/gpu-classes") else self.group).encode())

    def move(self):
        """SaladCloud starts the group on another machine."""
        self.row.update(id="i-2", machine_id="m-2")
        self.disk = "ZGlzayAy"

    def ssh(self, command, data=None, timeout=None):
        self.sshs.append(command)
        known = next(a for a in command if a.startswith("UserKnownHostsFile=")).split("=", 1)[1].strip('"')
        if command[-1] != f"cat {salad.BOOT_FILE}":
            shown = Path(known).read_text(encoding="utf-8").split()[2] if Path(known).is_file() else None
            if "StrictHostKeyChecking=accept-new" in command and shown is None:
                Path(known).write_text(f"my-group ssh-ed25519 {self.disk}\n", encoding="utf-8")
            elif shown != self.disk:
                return subprocess.CompletedProcess(command, 255, b"", b"Host key verification failed.\n")
        if command[-1] == f"cat {salad.BOOT_FILE}":
            if self.offered:
                Path(known).write_text(f"[203.0.113.9]:2222 ssh-ed25519 {self.offered}\n", encoding="utf-8")
            return subprocess.CompletedProcess(command, 1, self.boot, self.outer_error)  # (its status is always 1)
        return subprocess.CompletedProcess(command, 0, self.inner, self.inner_error)

    def api(self):
        return salad.Api(KEY, "org", "proj", opener=self.open, sleep=lambda s: None)

    def connect(self):
        return salad.find_connection(GROUP, "C:/keys/id", api=self.api(), run=self.ssh)


# ---------------------------------------------------------------- ids


def test_a_salad_id_is_a_text_that_vast_refuses_and_the_other_way_round():
    assert SALAD.parse(GROUP) == GROUP and SALAD.name(GROUP) == "my-group"
    assert SALAD.path(GROUP) == "salad-my-group" and sorted(["salad:b2", "salad:a1"], key=SALAD.sort)[0] == "salad:a1"
    with pytest.raises(ValueError):
        VAST.parse(GROUP)


@pytest.mark.parametrize("bad", [7, "7", None, "salad:", "salad:My-Group", "salad:-ab", "salad:a/../b", "salad:a b",
                                 "salad:" + "a" * 64, "my-group", " salad:my-group"])
def test_what_is_no_group_name_is_no_salad_id(bad):
    with pytest.raises(ValueError):
        SALAD.parse(bad)


def test_the_instance_option_takes_both_kinds(capsys):
    read = remote.global_options().parse_args
    assert read(["--instance", "7"]).instance == 7 and read(["--instance", GROUP]).instance == GROUP
    for bad in ("x", "salad:X"):
        with pytest.raises(SystemExit):
            read(["--instance", bad])


# ---------------------------------------------------------------- the API


def test_it_only_reads_and_the_key_is_in_a_header_only():
    cloud = Cloud()
    cloud.connect()
    assert {m for m, _, _ in cloud.calls} == {"GET"}
    assert all(KEY not in url and KEY in headers.values() for _, url, headers in cloud.calls)
    source = Path(salad.__file__).read_text(encoding="utf-8")
    assert not any(word in source for word in ('"POST"', '"PUT"', '"PATCH"', '"DELETE"', "method="))


def http(code):
    return urllib.error.HTTPError("u", code, "m", {}, io.BytesIO(KEY.encode()))


@pytest.mark.parametrize("fail, said, asked", [
    ([http(404)], "does not know this group", 1), ([http(401)], "refused the API key", 1), ([http(403)], "refused", 1),
    ([http(400)], "HTTP 400", 1), ([http(500), http(429), TimeoutError()], "no usable answer", 3)])
def test_a_failed_read_says_why_without_the_key(fail, said, asked):
    cloud = Cloud()
    cloud.fail = fail
    with pytest.raises(salad.SaladError, match=said) as e:
        cloud.connect()
    assert KEY not in str(e.value) and len(cloud.calls) == asked and not cloud.sshs


def test_one_bad_answer_is_asked_again():
    cloud = Cloud()
    cloud.fail = [http(502)]
    assert cloud.connect()["host"] == "203.0.113.9"


def test_missing_variables_are_named():
    with pytest.raises(salad.SaladError, match="SALAD_ORGANIZATION, SALAD_PROJECT"):
        salad.make_api({"SALAD_API_KEY": KEY})


def test_the_account_is_read_from_the_files_that_settings_saves(tmp_path):
    env = {"RULZ_SALAD_HOME": "no matter"}
    with pytest.raises(salad.SaladError, match="SALAD_API_KEY, SALAD_ORGANIZATION, SALAD_PROJECT"):
        salad.settings(env, tmp_path)
    salad.save_account("org", "proj", tmp_path)
    with pytest.raises(salad.SaladError, match="missing: SALAD_API_KEY[^,]*$"):
        salad.settings(env, tmp_path)
    salad.key_file(tmp_path).write_text("from-file\n")
    assert salad.settings(env, tmp_path) == ["from-file", "org", "proj"]
    assert salad.settings({**env, "SALAD_PROJECT": " other "}, tmp_path) == ["from-file", "org", "other"]
    assert not [f for f in tmp_path.iterdir() if f.name not in ("account.json", "api_key")]


@pytest.mark.parametrize("text", ["", "[]", "{", '{"organization": 5, "project": null}'])
def test_a_broken_account_file_is_no_account(tmp_path, text):
    salad.account_file(tmp_path).write_text(text)
    with pytest.raises(salad.SaladError, match="SALAD_ORGANIZATION, SALAD_PROJECT"):
        salad.settings({}, tmp_path)


@pytest.mark.parametrize("name", ["", "Org", "o", "a/b", "a" * 64, "-ab", "a b", "..", "org\n"])
def test_a_name_that_saladcloud_cannot_have_is_not_saved(tmp_path, name):
    for pair in ((name, "proj"), ("org", name)):
        with pytest.raises(salad.SaladError, match="address in the Portal"):
            salad.save_account(*pair, tmp_path)
    assert not salad.account_file(tmp_path).exists()


def test_the_price_is_the_highest_that_may_be_paid_or_unknown():
    cloud = Cloud()
    more = [*cloud.classes, {"id": "g-2", "name": "RTX 4090", "prices": [{"priority": "high", "price": "$0.35"}]}]
    cloud.group["container"]["resources"]["gpu_classes"] = ["g-1", "g-2"]
    assert salad.price_of(cloud.group, more) == ("RTX 3090 (24 GB) or RTX 4090", 0.35)
    assert salad.price_of(cloud.group, cloud.classes)[1] is None  # one of the two is not known: never the lower one
    assert salad.price_of({}, more) == ("", None)


# ---------------------------------------------------------------- the machine and who answers there


def test_a_checked_connection_and_its_ssh_command():
    cloud = Cloud()
    conn = cloud.connect()
    assert conn == {"id": GROUP, "route": "salad", "host": "203.0.113.9", "port": 2222, "allocation": "i-1",
                    "disk": conn["disk"], "gpu": "RTX 3090 (24 GB)", "dollars_per_hour": 0.2, "problems": [], "checked": True}
    command = remote.ssh_command(conn, "C:/keys/id")
    proxy = next(a for a in command if a.startswith("ProxyCommand="))
    assert command[-1] == "root@my-group" and "BatchMode=yes" in command and command.count("C:/keys/id") == 1
    assert '"root@203.0.113.9" "/usr/sbin/sshd -i"' in proxy and '"C:/keys/id"' in proxy
    assert '"StrictHostKeyChecking=yes"' in proxy  # only the key that SaladCloud named
    assert '"UserKnownHostsFile=\\"' in proxy  # (this folder has a space in its name)
    assert "BatchMode=yes" not in remote.ssh_command(conn, None, batch=False)
    outer, inner = salad.known_file(conn, "outer"), salad.known_file(conn, "inner")
    assert HOST_KEY in outer.read_text(encoding="utf-8") and cloud.disk in inner.read_text(encoding="utf-8")
    assert {*outer.parent.iterdir()} == {outer, inner}
    assert "HostKeyAlgorithms=ssh-ed25519" in command  # another kind of key would read as another disk
    assert "StrictHostKeyChecking=yes" in command and salad.known_option(inner) in command  # no other disk either


@pytest.mark.parametrize("form", [PRINT, PRINT + "=", SHA.hexdigest().upper(), "256 " + PRINT + " root (ED25519)",
                                  "MD5:" + hashlib.md5(b"a host key").hexdigest()])
def test_every_usual_form_of_the_fingerprint_is_understood(form):
    assert Cloud(ssh_host_key_fingerprint=form).connect()["port"] == 2222


def test_another_host_key_ends_it_before_the_second_ssh():
    cloud = Cloud()
    cloud.offered = base64.b64encode(b"somebody else").decode()
    with pytest.raises(salad.SaladError, match="not the one SaladCloud names"):
        cloud.connect()
    assert len(cloud.sshs) == 1 and not list((salad.HOME / "known_hosts").iterdir())


@pytest.mark.parametrize("change, said", [
    ({"ssh_host_key_fingerprint": None}, "no host key fingerprint"), ({"ssh_ip": None}, "no ssh address"),
    ({"state": "downloading"}, "downloading"), ({"ssh_ip": "-oProxyCommand=x"}, "cannot use"),
    ({"ssh_port": "22 -x"}, "cannot use")])
def test_a_machine_that_cannot_be_reached_yet_says_why(change, said):
    cloud = Cloud(**change)
    with pytest.raises(salad.SaladError, match=said):
        cloud.connect()
    assert not cloud.sshs


def test_a_group_must_have_one_machine():
    cloud = Cloud()
    cloud.rows = []
    with pytest.raises(salad.SaladError, match="no machine"):
        cloud.connect()
    cloud.rows = [cloud.row, dict(cloud.row, id="i-2")]
    with pytest.raises(salad.SaladError, match="one replica"):
        cloud.connect()


@pytest.mark.parametrize("change, said", [
    ({"boot": b"", "outer_error": b"root@x: Permission denied (publickey)."}, "Portal under SSH Keys"),
    ({"boot": b"", "outer_error": b"Permission denied", "offered": ""}, "Portal under SSH Keys"),
    ({"boot": b"cat: can't open", }, "rulz-trainer-salad"), ({"boot": b'{"other": 1}'}, "rulz-trainer-salad"),
    ({"offered": ""}, "did not reach"),
    ({"boot": json.dumps({**BOOT, "ssh": "RULZ_PUBKEY is not set"}).encode()}, "RULZ_PUBKEY is not set"),
    ({"inner": b"", "inner_error": b"Permission denied (publickey)."}, "RULZ_PUBKEY in the group"),
    ({"inner": b"", "inner_error": b"kex_exchange_identification"}, "kex_exchange")])
def test_what_stands_in_the_way_is_said(change, said):
    cloud = Cloud()
    vars(cloud).update(change)
    with pytest.raises(salad.SaladError, match=said):
        cloud.connect()


@pytest.mark.parametrize("change", [{"boot": b"", "outer_error": b"Permission denied (publickey)."},
                                    {"inner": b"", "inner_error": b"Permission denied (publickey)."}, {"fail": [http(401)]}])
def test_a_refused_key_is_told_from_a_machine_that_is_not_ready(change):
    cloud = Cloud()
    vars(cloud).update(change)
    with pytest.raises(salad.Refused):
        cloud.connect()
    cloud = Cloud(state="downloading")
    with pytest.raises(salad.SaladError) as e:
        cloud.connect()
    assert not isinstance(e.value, salad.Refused)


def test_an_ssh_that_hangs_or_is_missing_says_so():
    cloud = Cloud()
    for error, said in ((subprocess.TimeoutExpired("ssh", 1), "did not answer"), (FileNotFoundError(), "OpenSSH")):
        def ssh(*a, error=error, **k):
            raise error
        cloud.ssh = ssh
        with pytest.raises(salad.SaladError, match=said):
            cloud.connect()


def test_the_problems_of_a_machine_come_along():
    cloud = Cloud()
    cloud.boot = b"noise\r\n" + json.dumps({**BOOT, "state": "starting", "problems": ["no GPU"]}).encode() + b"\r\n"
    conn = cloud.connect()
    assert conn["problems"] == ["no GPU"] and conn["checked"] is False


# ---------------------------------------------------------------- rulz_remote.py


@pytest.fixture
def cloud(monkeypatch):
    made = Cloud()
    monkeypatch.setattr(salad, "make_api", made.api)
    monkeypatch.setattr(salad.find_connection, "__defaults__", (None, made.ssh))
    return made


def test_the_connection_is_kept_apart_from_vasts_and_read_again(cloud):
    first = remote.Remote(GROUP, None, "/w").conn
    asked = len(cloud.calls)
    assert remote.Remote(GROUP, None, "/w").conn == first and len(cloud.calls) == asked
    assert not remote.CONNECTION.exists() and remote.saved_connection(None) is None and remote.saved_connection(7) is None
    salad.known_file(first, "outer").unlink()  # without the checked host key the saved route is worth nothing
    assert remote.saved_connection(GROUP) is None
    assert remote.Remote(GROUP, None, "/w").conn == first and remote.saved_connection(GROUP) == first
    salad.known_file(first, "inner").unlink()
    assert remote.saved_connection(GROUP) is None


def test_a_salad_error_is_an_unreachable_instance(cloud, capsys):
    cloud.rows = []
    assert remote.main(["--instance", GROUP, "status"]) == 3
    assert "[unreachable] Group my-group is running (no machine)" in capsys.readouterr().err
    assert remote.main(["--instance", GROUP, "connect", "--attach-key"]) == 3


def dropped_once(monkeypatch):
    """The first command loses its connection, the others answer."""
    ran = []

    def run(command, data=None, timeout=None):
        ran.append(command)
        return subprocess.CompletedProcess(command, 255 if len(ran) == 1 else 0, b"fine", b"")
    monkeypatch.setattr(salad, "run_with_files", run)
    return ran


def test_a_dropped_connection_to_the_same_machine_is_tried_again(cloud, monkeypatch):
    machine = remote.Remote(GROUP, None, "/w")
    cloud.row["ssh_port"] = 3333
    ran = dropped_once(monkeypatch)
    assert machine.run("ls").stdout == b"fine" and '"3333"' in " ".join(ran[1])


def test_a_replaced_machine_is_never_taken_for_the_old_one(cloud, monkeypatch):
    """Its disk is empty: a command meant for the old one would find no run, or write into nothing."""
    machine = remote.Remote(GROUP, None, "/w")
    cloud.move()
    ran = dropped_once(monkeypatch)
    with pytest.raises(remote.Unreachable, match="another machine, with an empty disk"):
        machine.run("ls")
    assert len(ran) == 1
    assert remote.Remote(GROUP, None, "/w").conn["allocation"] == "i-2"  # the next call uses the new one


def test_a_new_disk_under_the_same_instance_is_a_move_too_for_everybody(cloud, monkeypatch):
    """Two programs know the old disk. Neither may reach the new one as if it were the old."""
    monkeypatch.setattr(salad, "run_with_files", cloud.ssh)
    one, two = remote.Remote(GROUP, None, "/w"), remote.Remote(GROUP, None, "/w")
    assert one.run("ls").returncode == 0
    cloud.disk = "ZGlzayAy"
    for machine in (one, two, one):  # whoever goes on after it is refused again
        with pytest.raises(remote.Moved, match="empty disk"):
            machine.run("ls")
        assert machine.run("start", retry=False).returncode == 255
    assert remote.Remote(GROUP, None, "/w").run("ls").returncode == 0  # the next call uses the new one


def test_waiting_for_a_run_ends_when_its_machine_is_gone(cloud, monkeypatch, capsys):
    remote.Remote(GROUP, None, "/w")
    cloud.move()
    dropped_once(monkeypatch)
    monkeypatch.setattr(remote.time, "sleep", lambda s: pytest.fail("it waited on"))
    assert remote.main(["--instance", GROUP, "wait", "job"]) == 3
    said = capsys.readouterr().err
    assert "another machine, with an empty disk" in said and "bills until you stop it in the Portal" in said


def test_connect_says_that_the_machine_is_another_one(cloud, monkeypatch, capsys):
    monkeypatch.setattr(remote.Remote, "agent_json", lambda self, *a: {})
    there = [0, 1, 0]
    monkeypatch.setattr(remote.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, there.pop(0), b"", b""))
    connect = ["--instance", GROUP, "connect"]
    assert remote.main(connect) == 0 and "[moved]" not in capsys.readouterr().err
    cloud.move()
    assert remote.main(connect) == 3 and "[moved]" in capsys.readouterr().err  # also when the trainer is not there yet
    assert remote.main(connect) == 0 and "[moved]" not in capsys.readouterr().err


def test_the_key_goes_to_no_other_address():
    handlers = [h for h in salad.Api(KEY, "o", "p").open.__self__.handlers
                if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert len(handlers) == 1 and handlers[0].redirect_request(None, None, 302, "", {}, "https://elsewhere") is None


def test_a_timeout_is_a_failed_command(cloud, monkeypatch):
    machine = remote.Remote(GROUP, None, "/w")

    def hangs(command, data=None, timeout=None):
        raise subprocess.TimeoutExpired(command, timeout)
    monkeypatch.setattr(salad, "run_with_files", hangs)
    assert machine.run("ls", timeout=5).returncode == remote.TIMED_OUT


def test_run_with_files_gives_both_outputs_and_the_status():
    program = "import sys; d = sys.stdin.buffer.read(); sys.stdout.buffer.write(d); sys.stderr.write('e'); sys.exit(7)"
    data = bytes(range(256)) * 999
    done = salad.run_with_files([sys.executable, "-c", program], data, 60)
    assert (done.returncode, done.stdout, done.stderr) == (7, data, b"e")
    assert salad.run_with_files([sys.executable, "-c", program]).stdout == b""


def test_a_pull_lands_in_a_folder_of_that_machine(cloud, monkeypatch):
    monkeypatch.setattr(remote, "fleet_move_in_progress", lambda: pytest.fail("the vast.ai downloads folder was asked"))
    machine = remote.Remote(GROUP, None, "/w")
    machine.agent_json = lambda *a: {"base": "/w/output", "files": []}
    args = SimpleNamespace(remote=machine, name="job", tests=None, what=None, step=None, dest=None, show=5)
    seen = []
    monkeypatch.setattr(remote, "pull_and_report", lambda args, listing, dest: seen.append(dest) or 0)
    assert remote.cmd_pull(args) == 0 and seen[0].parent == salad.HOME / "runs" / "my-group"
    machine.conn = dict(machine.conn, disk="another")  # the same job name there must not replace the old one's files
    assert remote.cmd_pull(args) == 0 and seen[1].parent == seen[0].parent and seen[1] != seen[0]


# ---------------------------------------------------------------- the machine's GPUs


@pytest.mark.parametrize("said, code, rows", [
    ("NVIDIA GeForce RTX 3090, 512, 24576, 7, 41\n", 0,
     [{"name": "NVIDIA GeForce RTX 3090", "memory_used_mb": 512, "memory_total_mb": 24576, "utilization": 7,
       "temperature": 41}]),
    # one reading that the driver does not give hid the GPU, and every GPU after it
    ("RTX 3090, 512, 24576, [N/A], [Not Supported]\nRTX 3060, 1, 12288, 0, 30\n", 0,
     [{"name": "RTX 3090", "memory_used_mb": 512, "memory_total_mb": 24576},
      {"name": "RTX 3060", "memory_used_mb": 1, "memory_total_mb": 12288, "utilization": 0, "temperature": 30}]),
    ("RTX 3090, [N/A], [N/A], [N/A], [N/A]\n", 0, [{"name": "RTX 3090"}]),
    ("RTX 3090, 512, 24576, 7, 41\n", 14, [{"name": "RTX 3090", "memory_used_mb": 512, "memory_total_mb": 24576,
                                           "utilization": 7, "temperature": 41}]),  # (14: a warning about the card)
])
def test_a_gpu_is_listed_with_the_readings_it_gives(monkeypatch, said, code, rows):
    monkeypatch.setattr(agent.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=code, stdout=said, stderr=""))
    assert agent.gpu_rows() == (rows, "")


@pytest.mark.parametrize("said, code, why", [
    ("No devices were found\n", 6, "nvidia-smi showed no GPU (exit 6): No devices were found"),
    ("NVIDIA-SMI has failed because it couldn't talk to the driver, so, as said, it, stopped.\n", 9, "(exit 9): NVIDIA-SMI"),
    ("", 0, "nvidia-smi showed no GPU (exit 0): it said nothing"),
    (FileNotFoundError(2, "No such file or directory"), 0, "could not be read: FileNotFoundError"),
    (subprocess.TimeoutExpired("nvidia-smi", 20), 0, "could not be read: TimeoutExpired"),
])
def test_an_empty_gpu_list_says_why(monkeypatch, tmp_path, said, code, why):
    def run(*args, **kwargs):
        if isinstance(said, Exception):
            raise said
        return SimpleNamespace(returncode=code, stdout=said, stderr="")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.subprocess, "run", run)
    status = agent.machine_status()
    assert status["gpus"] == [] and why in status["no_gpu"]


def test_a_machine_with_a_gpu_has_no_reason(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "gpu_rows", lambda: ([{"name": "RTX 3090"}], ""))
    status = agent.machine_status()
    assert status["gpus"] == [{"name": "RTX 3090"}] and "no_gpu" not in status
