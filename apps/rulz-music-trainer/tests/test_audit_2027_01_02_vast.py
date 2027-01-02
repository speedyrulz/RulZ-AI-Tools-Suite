"""Ported from RulZ AI Trainer's tests/test_audit_2027_01_02_cloud.py: a rental's watchdog on a full disk, the length of
a staged send's command, and a stop or destroy without proof.

# MT: what changed from RT's tests: the folder's name, no Google Drive tests (this app has none), and the disarm on a
full disk. No instance, no vast.ai: every answer is a fake."""
import contextlib
import errno
import io
import json
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "vast"))
import rulz_agent as agent  # noqa: E402
import rulz_files as rf  # noqa: E402
import rulz_market as mk  # noqa: E402
import rulz_remote as rr  # noqa: E402

from test_vast_market import inst_row, rent_it, world  # noqa: E402,F401  (world is a fixture)

watch = agent.embedded_watch()
T0, MIN, BOOT = 1_000_000.0, 60.0, 900_000.0


# ---------------------------------------------------------------- the watchdog on a disk that is full


class Ended(BaseException):
    """Ends the watchdog's endless loop in a test."""


@pytest.fixture
def rental(tmp_path, monkeypatch):
    """A rental whose disk can be full (.full), with a clock, its own state file and the stops it asked for."""
    d = tmp_path / "RulzMusicTrainer" / "output" / "_watchdog"
    d.mkdir(parents=True)
    r = SimpleNamespace(root=tmp_path / "RulzMusicTrainer", path=d / "state.json", now=T0, full=False, stops=[], ok=True,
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
                "booted": BOOT}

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


@pytest.mark.parametrize("supervised", [True, False])
def test_a_disarm_on_a_full_disk_still_ends_the_watchdog_and_then_says_it_could_not_be_saved(
        tmp_path, monkeypatch, supervised):
    monkeypatch.chdir(tmp_path)
    conf = tmp_path / "watch.conf"
    conf.write_text("[program:x]", encoding="utf-8")
    agent.write_json(agent.WATCH_STATE, {"armed": True, "minutes": 10, "pid": 4242, "created": 1.0})
    calls, ended = [], []
    monkeypatch.setattr(agent, "WATCH_CONF", conf)
    monkeypatch.setattr(agent, "supervisorctl", lambda: ["supervisorctl"] if supervised else None)
    monkeypatch.setattr(agent, "ctl_run", lambda ctl, *words: calls.append(words) or True)
    monkeypatch.setattr(agent, "live_process", lambda pid, created=None: SimpleNamespace(
        terminate=lambda: ended.append((pid, created))))

    def full(path, data):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(agent, "write_json", full)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = agent.main(["watchdog", "disarm"])
    assert ended == [(4242, 1.0)]
    assert calls == ([("stop", agent.WATCH_PROGRAM_NAME), ("reread",), ("update",)] if supervised else [])
    assert conf.exists() is not supervised
    assert code == 1 and not out.getvalue() and "No space left on device" in err.getvalue()  # the PC asks again


def test_an_arm_that_a_full_disk_does_not_take_gives_the_machine_back_to_the_boot_timer(tmp_path, monkeypatch):
    """After "keep running" the boot timer is off; when the watchdog then cannot be armed, nothing else would guard."""
    monkeypatch.chdir(tmp_path)
    boot = tmp_path / "boot"
    boot.mkdir()
    (boot / "off").touch()
    monkeypatch.setattr(agent, "BOOT_DIR", boot)
    monkeypatch.setattr(agent, "key_check", lambda: (True, ""))

    def full(**fields):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(agent, "update_watch_state", full)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = agent.main(["watchdog", "arm", "--idle-minutes", "10"])
    assert not (boot / "off").exists()
    assert code == 1 and not out.getvalue() and "No space left on device" in err.getvalue()


# ---------------------------------------------------------------- the command of a staged send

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


# ---------------------------------------------------------------- a stop or destroy without proof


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


def test_a_machine_whose_own_page_has_no_row_can_still_be_stopped(world):  # noqa: F811
    """The page is blind from the start, so the first look of stop() meets it too."""
    state = blind(world)
    state.deleted = 1
    assert world.stop_state(555)["stopped"] is False
    assert world.watch_stop(555, every=60, limit=120)["stopped"] is False
    assert world.stop(555)["ok"] and state.puts == ["/api/v0/instances/555/"]
