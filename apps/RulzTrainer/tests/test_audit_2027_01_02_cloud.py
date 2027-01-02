"""Findings of 2027-01-02 in the cloud scripts: a rental's watchdog on a full disk (rentals-1), the length of a staged
send's command (rentals-2), a destroy without proof (rentals-3) and a damaged google_drive.json (silent-14)."""
import errno
import io
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "vast"))
import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
import rulz_files as rf  # noqa: E402
import rulz_market as mk  # noqa: E402
import rulz_remote as rr  # noqa: E402

from test_vast_market import inst_row, rent_it, world  # noqa: E402,F401  (world is a fixture)

watch = agent.embedded_watch()
T0, MIN, BOOT = 1_000_000.0, 60.0, 900_000.0


# ---------------------------------------------------------------- rentals-1: the watchdog on a disk that is full


class Ended(BaseException):
    """Ends the watchdog's endless loop in a test."""


@pytest.fixture
def rental(tmp_path, monkeypatch):
    """A rental whose disk can be full (.full), with a clock, its own state file and the stops it asked for."""
    d = tmp_path / "RulzTrainer" / "output" / "_watchdog"
    d.mkdir(parents=True)
    r = SimpleNamespace(root=tmp_path / "RulzTrainer", path=d / "state.json", now=T0, full=False, stops=[], ok=True,
                        busy=False, unlockable=False)
    real_write, real_open = watch.write_json, open

    def write(path, data):
        if r.full:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_write(path, data)

    def opening(path, *a, **k):
        if r.unlockable and Path(path).name == "lock":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(path, *a, **k)

    def stop():
        r.stops.append(r.now)
        return r.ok, "said"

    def observe(root):
        return {"running": r.busy, "waiting": 0, "paused": False, "tests": False, "arriving": False, "alive": None,
                "booted": BOOT, "others": False}

    def run(minutes, each=lambda: None):
        """The program's own main() for so many minutes of looks."""
        end = r.now + minutes * MIN

        def sleep(seconds):
            r.now += seconds
            each()
            if r.now > end:
                raise Ended
        getattr(watch, "UNSAVED", {}).clear()  # (a new process)
        monkeypatch.setattr(watch, "time", SimpleNamespace(time=lambda: r.now, sleep=sleep))
        with pytest.raises(Ended):
            watch.main(["--root", str(r.root), "--supervised"])

    monkeypatch.setattr(watch, "write_json", write)
    monkeypatch.setattr(watch, "open", opening, raising=False)
    monkeypatch.setattr(watch, "observe", observe)
    real_step = watch.step
    monkeypatch.setattr(watch, "step", lambda root, now, obs: real_step(root, now, obs, stop))
    monkeypatch.chdir(tmp_path)
    r.run = run
    r.agent_writes = lambda **kw: real_write(r.path, {**json.loads(r.path.read_text(encoding="utf-8")), **kw})
    real_write(r.path, {"armed": True, "minutes": 10, "armed_at": 1.0, "seen_running": True})
    return r


@pytest.mark.parametrize("unlockable", [False, True])
def test_a_full_disk_does_not_keep_the_watchdog_from_stopping_the_machine(rental, unlockable):
    rental.full, rental.unlockable = True, unlockable  # from the very first write on, as after a restart by supervisor
    rental.run(15)
    assert rental.stops == [T0 + 10 * MIN]  # once: vast.ai took it


def test_a_disk_that_fills_up_during_the_idle_time_does_not_start_it_over(rental):
    def each():
        rental.full = rental.now >= T0 + 5 * MIN
    rental.run(15, each)
    assert rental.stops == [T0 + 10 * MIN]


def test_on_a_full_disk_a_refused_stop_is_asked_again_every_five_minutes_and_an_accepted_one_every_ten(rental):
    rental.full, rental.ok = True, False
    rental.run(17)
    assert rental.stops == [T0 + 10 * MIN, T0 + 15 * MIN]

    def each():
        rental.ok = True
    rental.stops.clear()
    rental.now = T0
    rental.run(21, each)
    assert rental.stops == [T0 + 10 * MIN, T0 + 20 * MIN]


def test_on_a_full_disk_a_run_still_resets_the_idle_time(rental):
    rental.full = True

    def each():
        rental.busy = T0 + 8 * MIN <= rental.now < T0 + 9 * MIN
    rental.run(18, each)
    assert rental.stops == []


def test_a_disarm_or_a_new_arm_wins_over_what_a_full_disk_left_in_memory(rental):
    rental.full = True

    def disarm():
        if rental.now == T0 + 9 * MIN:
            rental.agent_writes(armed=False, idle_since=None)
    rental.run(15, disarm)
    assert rental.stops == []

    rental.now = T0
    rental.agent_writes(armed=True)

    def arm_again():
        if rental.now == T0 + 12 * MIN:  # two minutes after the stop
            rental.full = False
            rental.agent_writes(armed_at=2.0, fired=False, fired_at=None, idle_since=None, seen_running=False)
    rental.run(20, arm_again)
    assert rental.stops == [T0 + 10 * MIN]
    st = json.loads(rental.path.read_text(encoding="utf-8"))
    assert st["fired"] is False and st["idle_since"] == T0 + 12 * MIN


def test_what_a_full_disk_left_in_memory_is_written_once_there_is_room(rental):
    rental.full = True

    def each():
        rental.full = rental.now < T0 + 12 * MIN
    rental.run(13, each)
    st = json.loads(rental.path.read_text(encoding="utf-8"))
    assert st["fired"] is True and st["fired_at"] == T0 + 10 * MIN and st["last"] == "said" and st["pid"]


# ---------------------------------------------------------------- rentals-2: the command of a staged send

NAMES = [f"diffusion_pytorch_model-{i:05d}-of-00025.json" for i in range(25)]
BASH = shutil.which("bash") if sys.platform != "win32" else None  # (Windows: what is called bash may be WSL's)


class HereRemote:
    """A "rental" in a folder of this PC: the commands are kept, and run in bash."""

    def __init__(self, root):
        self.root, self.commands = root, []

    def command(self, shell, in_folder=True):
        self.commands.append(shell)
        return [BASH, "-c", f"cd {shlex.quote(str(self.root))} && {{ {shell}; }}"]


def sent_folder(tmp_path, names):
    folder = tmp_path / "here" / "Qwen-Image"
    (folder / "transformer").mkdir(parents=True)
    for n in names:
        (folder / "transformer" / n).write_text(f"this is {n}", encoding="utf-8")
    return folder, rf.target_for(folder, home=tmp_path / "home")


def answers(monkeypatch, plan):
    """The instance's answers to one pass that gets everything through."""
    left = [{"done": False, "missing": [f["rel"] for f in plan["files"]]}, {"done": True, "missing": []},
            {"state": "done"}]
    monkeypatch.setattr(rf._Retry, "ask", lambda self, *a, **k: (0, left.pop(0)))


@pytest.mark.parametrize("names", [NAMES, [f"{i:02d} it's {'ä' * 60}.json" for i in range(25)]])
def test_every_command_of_a_folder_of_small_files_is_short_enough_for_git_s_ssh(tmp_path, monkeypatch, names):
    folder, plan = sent_folder(tmp_path, names)
    answers(monkeypatch, plan)
    commands, arrived = [], []

    class Popen:
        def __init__(self, cmd, stdin=None):
            commands.append(cmd[-1])
            self.stdin, self.returncode = io.BytesIO(), 0
            self.stdin.close = lambda: arrived.append(self.stdin.getvalue())

        def wait(self):
            return 0

    monkeypatch.setattr(rr.subprocess, "Popen", Popen)
    rf.upload_tree(SimpleNamespace(command=lambda shell: ["ssh", shell]), folder, home=tmp_path / "home", target=plan)
    assert commands and max(len(c.encode("utf-8")) for c in commands) < 7500
    sent = b"".join(arrived)
    assert all(f"this is {n}".encode() in sent for n in names)


@pytest.mark.skipif(not BASH, reason="the shell command of an instance needs bash")
def test_a_staged_send_of_many_files_puts_each_in_place_and_leaves_nothing_behind(tmp_path, monkeypatch):
    there = tmp_path / "there"
    there.mkdir()
    names = NAMES[:-1] + ["it's $HOME `x` \"q\" *.json", "-rf"]
    folder, plan = sent_folder(tmp_path, names)
    answers(monkeypatch, plan)
    old = there / plan["dest"] / "transformer"
    old.mkdir(parents=True)
    (old / names[3]).write_text("an older one", encoding="utf-8")
    rf.upload_tree(HereRemote(there), folder, home=tmp_path / "home", target=plan)
    got = there / plan["dest"] / "transformer"
    assert {p.name: p.read_text(encoding="utf-8") for p in got.iterdir() if p.is_file()} == {
        n: f"this is {n}" for n in names}
    assert list((got / ".rulz_incoming").iterdir()) == []


@pytest.mark.skipif(not BASH, reason="the shell command of an instance needs bash")
def test_a_staged_send_that_cannot_put_one_item_in_place_fails_and_keeps_the_old_one(tmp_path):
    there = tmp_path / "there"
    (there / "datasets").mkdir(parents=True)
    items = []
    for n in ("a", "b", "c"):
        (tmp_path / n).write_text(f"new {n}", encoding="utf-8")
        (there / "datasets" / n).write_text(f"old {n}", encoding="utf-8")
        items.append((tmp_path / n, n))
    remote = HereRemote(there)
    command = remote.command
    # mv of the new b fails, as on a full disk
    remote.command = lambda shell: command(
        'mv() { case "$1" in */.old-*) ;; */b) case "$2" in datasets/b) return 1;; esac;; esac; command mv "$@"; }; '
        + shell)
    with pytest.raises(SystemExit):
        rr.send(remote, items, "datasets", staged=True)
    assert [(there / "datasets" / n).read_text(encoding="utf-8") for n in "abc"] == ["new a", "old b", "old c"]
    assert list((there / "datasets" / ".rulz_incoming").iterdir()) == []


# ---------------------------------------------------------------- rentals-3: a destroy without proof


def blind(world, listed=True, lists=True):
    """An ordinary rental whose DELETE gets no answer and whose own page then has no row."""
    world.vast.instances = {555: inst_row(555)}
    world.vast.instances[555]["label"] = rent_it(world)["label"]
    orig, state = world.api.call, SimpleNamespace(deleted=0, puts=[])

    def call(method, path, *a, **k):
        if method == "DELETE":
            state.deleted += 1
            if not listed:
                world.vast.instances.clear()
            raise mk.MarketError("vast.ai did not answer.", "network", False)
        if method == "PUT":
            state.puts.append(path)
        if method == "GET" and path.startswith("/api/v0/instances/555/") and state.deleted:
            return mk.Reply(200, {"instances": None}, True)
        if method == "GET" and path.startswith("/api/v1/instances/") and not lists:
            raise mk.MarketError("vast.ai did not answer.", "network", False)
        return orig(method, path, *a, **k)
    world.api.call = call
    return state


def test_a_destroy_without_an_answer_is_not_done_while_the_list_has_the_machine(world):  # noqa: F811
    state = blind(world)
    with pytest.raises(mk.MarketError) as e:
        world.destroy(555, require_rental=True)
    assert e.value.definite is False and world.rentals()[0]["destroyed"] is None
    assert world.stop_state(555)["stopped"] is False
    assert world.stop(555)["ok"] and state.puts == ["/api/v0/instances/555/"]
    with pytest.raises(mk.MarketError):  # and it can be asked again
        world.destroy(555, require_rental=True)
    assert state.deleted == 2


def test_a_destroy_without_an_answer_is_not_done_when_the_list_cannot_be_read(world):  # noqa: F811
    blind(world, listed=False, lists=False)
    with pytest.raises(mk.MarketError):
        world.destroy(555)
    assert world.rentals()[0]["destroyed"] is None
    assert world.stop_state(555) == {"stopped": False, "status": "unknown", "known": False}


def test_a_destroy_without_an_answer_is_done_when_the_list_has_it_no_more(world):  # noqa: F811
    blind(world, listed=False)
    assert world.destroy(555, require_rental=True) == {"id": 555, "ok": True}
    assert world.rentals()[0]["destroyed"]
    assert world.stop_state(555)["status"] == "gone"


# ---------------------------------------------------------------- silent-14: a damaged google_drive.json


@pytest.mark.parametrize("text", ['{"client_id": "a", "refresh_token": "1//sec', "[1]", ""])
def test_a_damaged_google_drive_file_is_an_error_and_is_never_written_over(tmp_path, text):
    path = tmp_path / "google_drive.json"
    path.write_text(text, encoding="utf-8")
    drive = rd.Drive(path, sleep=lambda s: None)
    client = "123-abc.apps.googleusercontent.com", "a-client-secret"
    for call in (drive.status, drive.disconnect, drive.sign_in, drive.token, lambda: drive.set_client(*client)):
        with pytest.raises(rd.DriveError) as e:
            call()
        assert e.value.kind == "local" and "damaged" in e.value.message and "google_drive.json" in e.value.message
        assert "1//sec" not in e.value.message
    assert path.read_text(encoding="utf-8") == text
    path.unlink()  # what the message says to do
    drive.set_client(*client)
    assert drive.status() == {"state": "off", "client": True, "folder_url": ""}
