"""scripts/vast/rulz_remote.py: finding the instance, the ssh calls, the copy paths. No ssh and no GPU.
Ported from RulZ AI Trainer 4.12.2 tests/test_vast_remote.py (MT: the agent's tests are in test_vast_agent.py; MT
recognises only its own instances; a dataset's .rulz_stems travels; paths from the instance are checked)."""
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

# MT: never the user's real ~/.rulz_music_vast (the state folder is read when the modules are imported)
os.environ.setdefault("RULZMUSIC_VAST_HOME", tempfile.mkdtemp(prefix="rulz_music_vast_tests_"))

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import music_identity  # noqa: E402
import rulz_remote as remote  # noqa: E402


# ---------------------------------------------------------------- finding the instance

# the fields of `vastai show instances --raw` this tool reads, from a real instance
LIVE = {"id": 11, "actual_status": "running", "gpu_name": "RTX 5090", "dph_total": 0.8,
        "image_uuid": "vastai/pytorch:cuda-12.8.1-auto", "public_ipaddr": "199.0.0.1\n",
        "ssh_host": "ssh8.vast.ai", "ssh_port": 28486,
        "extra_env": [["-p 22:22", "1"], ["RULZMUSIC_REPO", "https://example/x.git"]],  # MT: MT's template env
        "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "35529"}, {"HostIp": "::", "HostPort": "35529"}]}}


def plain(i=12, status="running"):
    return {"id": i, "actual_status": status, "gpu_name": "RTX 3090", "extra_env": [], "image_uuid": "vastai/base"}


def test_the_running_music_trainer_instance_is_picked_over_others():
    assert remote.pick_instance([plain(), LIVE])["id"] == 11


def music(i=21, **kw):
    return dict(plain(i), label="rulz-music-ab12cd34", **kw)


def rt(i=31):
    """MT: a RulZ AI Trainer instance (its template's RULZ_ env, its image)."""
    return dict(plain(i), extra_env=[["RULZ_REPO", "x"], ["PROVISIONING_SCRIPT", "x/rulz/provision.sh"]],
                image_uuid="me/rulztrainer:latest")


def test_a_music_trainer_instance_is_recognised_by_label_env_name_or_script():  # MT: is_music
    assert remote.is_music(music())
    assert remote.is_music(dict(plain(22), extra_env=[["RULZMUSIC_BRANCH", "x"]]))
    assert remote.is_music(dict(plain(23), extra_env={"RULZMUSIC_REPO": "x"}))
    assert remote.is_music(dict(plain(24), onstart="bash provision_music.sh"))
    assert not remote.is_music(plain()) and not remote.is_music(rt())


def test_no_fallback_to_an_instance_that_is_not_ours():  # MT: never RT's, never an unrecognised one
    with pytest.raises(remote.Unreachable, match="No running RulZ Music Trainer instance"):
        remote.pick_instance([plain()])
    with pytest.raises(remote.Unreachable, match="No running RulZ Music Trainer instance"):
        remote.pick_instance([rt(), plain(14, "stopped")])
    assert remote.pick_instance([rt(), plain(), music()])["id"] == 21


def test_several_candidates_ask_for_an_id_and_none_says_what_there_is():
    with pytest.raises(remote.Unreachable, match="--instance: 11 .*, 15"):
        remote.pick_instance([LIVE, dict(LIVE, id=15)])
    with pytest.raises(remote.Unreachable, match="14: stopped"):
        remote.pick_instance([plain(14, "stopped")])
    with pytest.raises(remote.Unreachable, match="none rented"):
        remote.pick_instance([])


def test_a_named_instance_must_exist_and_run():
    assert remote.pick_instance([LIVE, plain()], 12)["id"] == 12
    with pytest.raises(remote.Unreachable, match="No instance 99"):
        remote.pick_instance([LIVE], 99)
    with pytest.raises(remote.Unreachable, match="'stopped'"):
        remote.pick_instance([plain(14, "stopped")], 14)


def test_the_direct_route_comes_first():
    """vast's proxy was down on a real instance whose direct port worked."""
    assert remote.routes(LIVE) == [{"route": "direct", "host": "199.0.0.1", "port": 35529},
                                   {"route": "proxy", "host": "ssh8.vast.ai", "port": 28486}]
    assert [r["route"] for r in remote.routes(dict(LIVE, ports={}))] == ["proxy"]


def test_each_rental_has_its_own_known_hosts(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "STATE", tmp_path)
    cmd = " ".join(remote.ssh_command({"id": 11, "host": "h", "port": 1}))
    assert "known_hosts_11" in cmd and "StrictHostKeyChecking=accept-new" in cmd and "BatchMode=yes" in cmd
    assert cmd.endswith("root@h")


def test_a_dropped_route_is_looked_up_again_once(monkeypatch):
    calls, returns = [], [255, 0]

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=returns.pop(0), stdout=b"", stderr=b"")

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    monkeypatch.setattr(remote, "saved_connection", lambda wanted: {"id": 1, "host": "old", "port": 1})
    monkeypatch.setattr(remote, "find_connection", lambda *a: {"id": 1, "host": "new", "port": 2})
    assert remote.Remote(None, None, "/w").run("ls").returncode == 0
    assert "root@old" in calls[0] and "root@new" in calls[1]


def test_a_remote_commands_own_failure_is_not_a_dropped_route(monkeypatch):
    monkeypatch.setattr(remote.subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=7, stdout=b"", stderr=b""))
    monkeypatch.setattr(remote, "saved_connection", lambda wanted: {"id": 1, "host": "h", "port": 1})
    monkeypatch.setattr(remote, "find_connection", lambda *a: pytest.fail("looked up again"))
    assert remote.Remote(None, None, "/w").run("false").returncode == 7


def test_the_saved_route_is_only_for_its_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "CONNECTION", tmp_path / "c.json")
    (tmp_path / "c.json").write_text(json.dumps({"id": 1, "host": "h", "port": 2}), encoding="utf-8")
    assert remote.saved_connection(None)["id"] == 1 and remote.saved_connection(1)["id"] == 1
    assert remote.saved_connection(2) is None


# ---------------------------------------------------------------- the local side's commands


def test_agent_commands_reach_the_agent_with_global_options_taken_out(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, instance, key, folder):
            seen.update(instance=instance, folder=folder)

        def agent(self, *args, config=None, retry=True):
            seen.update(args=args, retry=retry)
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(remote, "Remote", Fake)
    assert remote.main(["--instance", "5", "--dir", "/w", "log", "job", "-n", "3", "--grep", "x y"]) == 0
    assert seen == {"instance": 5, "folder": "/w", "args": ("log", "job", "-n", "3", "--grep", "x y"), "retry": True}
    remote.main(["update", "--check"])
    assert seen["retry"] is True
    remote.main(["update", "--discard"])  # a reconnect must not start a second update
    assert seen["args"] == ("update", "--discard") and seen["retry"] is False


def test_a_local_config_is_taken_out_of_the_arguments(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_bytes(b"steps: 5\n")
    args, config = remote.agent_args(["start", "--job", "a", "--config", str(path), "--set", "x=1"])
    assert args == ["start", "--job", "a", "--set", "x=1"] and config == b"steps: 5\n"
    assert remote.agent_args(["start", "--job", "a", "--from", "b"]) == (["start", "--job", "a", "--from", "b"], None)


def test_a_config_of_any_size_stays_off_the_ssh_command_line(monkeypatch):
    """Git for Windows' ssh cut the remote command at about 8190 characters, with exit status 0 and no error."""
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw["input"]))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    monkeypatch.setattr(remote, "saved_connection", lambda wanted: {"id": 1, "host": "h", "port": 1})
    config = b"steps: 5\n" * 20000
    remote.Remote(None, None, "/w").agent("start", "--job", "a", config=config)
    (cmd, stdin), = calls
    assert sum(len(word) for word in cmd) < 1000 and base64.b64encode(config) in stdin


def test_pull_skips_what_is_here_at_its_size(tmp_path):
    (tmp_path / "j").mkdir()
    (tmp_path / "j" / "same.png").write_bytes(b"12345")
    (tmp_path / "j" / "train.log").write_bytes(b"12")
    files = [{"path": "j/same.png", "size": 5}, {"path": "j/train.log", "size": 9}, {"path": "j/new.png", "size": 1}]
    assert [f["path"] for f in remote.pull_plan(files, tmp_path)] == ["j/train.log", "j/new.png"]


def test_pull_fetches_a_file_of_the_same_size_made_again(tmp_path):
    """An --overwrite run of the same name writes LoRAs of the same size: the time tells them apart."""
    (tmp_path / "j").mkdir()
    lora = tmp_path / "j" / "a.safetensors"
    lora.write_bytes(b"12345")
    os.utime(lora, (1_000_000, 1_000_000))
    same = {"path": "j/a.safetensors", "size": 5, "mtime": 1_000_001}
    redone = {"path": "j/a.safetensors", "size": 5, "mtime": 2_000_000}
    assert remote.pull_plan([same], tmp_path) == []
    assert remote.pull_plan([redone], tmp_path) == [redone]


def test_a_dataset_digest_follows_what_send_sends(tmp_path):
    d = tmp_path / "set"
    (d / ".rulz_cache").mkdir(parents=True)
    (d / "a.png").write_bytes(b"x")
    (d / "a.txt").write_text("a photo", encoding="utf-8")
    first = remote.dataset_digest(d)
    (d / ".rulz_cache" / "latents.pt").write_bytes(b"cache")  # hidden: never sent, so no change
    (d / ".DS_Store").write_bytes(b"x")
    assert remote.dataset_digest(d) == first
    (d / "a.txt").write_text("a fixed caption", encoding="utf-8")
    assert remote.dataset_digest(d) != first


def music_set(root: Path) -> Path:
    """MT: a prepared dataset: songs, stems, and the folders that stay on this PC."""
    d = root / "set"
    (d / "sub").mkdir(parents=True)
    (d / "a.mp3").write_bytes(b"song")
    (d / "sub" / "b.flac").write_bytes(b"song2")
    stems = d / ".rulz_stems"
    (stems / "sub").mkdir(parents=True)
    (stems / "a.mp3.vocals.flac").write_bytes(b"v")
    (stems / "a.mp3.instrumental.flac").write_bytes(b"i")
    (stems / "a.mp3.stems.json").write_text("{}", encoding="utf-8")
    (stems / "sub" / "b.flac.stems.json").write_text("{}", encoding="utf-8")
    (stems / "notes.txt").write_text("x", encoding="utf-8")  # not a stem: stays
    for hidden in (".rulz_cache", ".rulz_prep"):
        (d / hidden).mkdir()
        (d / hidden / "x.pt").write_bytes(b"cache")
    (d / ".rulz_dataset.json").write_text("{}", encoding="utf-8")
    (d / "sub" / ".rulz_stems").mkdir()  # only the dataset's own .rulz_stems travels
    (d / "sub" / ".rulz_stems" / "c.flac").write_bytes(b"x")
    return d


def test_rulz_stems_travels_and_the_cache_does_not(tmp_path):  # MT
    d = music_set(tmp_path)
    target = PipeRemote(tmp_path / "archive.tar")
    remote.send(target, [(d, "set")], "datasets", hidden=False)
    with tarfile.open(tmp_path / "archive.tar") as tar:
        names = {n for n in tar.getnames() if not tar.getmember(n).isdir()}
    assert names == {"set/a.mp3", "set/sub/b.flac", "set/.rulz_stems/a.mp3.vocals.flac",
                     "set/.rulz_stems/a.mp3.instrumental.flac", "set/.rulz_stems/a.mp3.stems.json",
                     "set/.rulz_stems/sub/b.flac.stems.json"}


def test_the_digest_counts_the_stems_and_not_the_cache(tmp_path):  # MT
    d = music_set(tmp_path)
    first = remote.dataset_digest(d)
    (d / ".rulz_cache" / "y.pt").write_bytes(b"more cache")
    (d / ".rulz_stems" / "notes.txt").write_text("changed", encoding="utf-8")
    (d / ".rulz_dataset.json").write_text('{"changed": 1}', encoding="utf-8")
    assert remote.dataset_digest(d) == first
    (d / ".rulz_stems" / "a.mp3.stems.json").write_text('{"new": 1}', encoding="utf-8")
    assert remote.dataset_digest(d) != first


def test_the_stems_rule_matches_music_plans_inventory(tmp_path):  # MT: one set, or every send pushes again
    import music_plan

    d = music_set(tmp_path)
    files, size, stems = music_plan._inventory(d)
    sent = []
    for folder, dirs, names in os.walk(d):
        rel = Path(folder).relative_to(d).parts
        dirs[:] = [x for x in dirs if remote.travels([*rel, x], True)]
        sent += [Path(folder) / n for n in names if remote.travels([*rel, n])]
    assert files == len(sent) == 6 and size == sum(p.stat().st_size for p in sent) and stems == 4


@pytest.mark.parametrize("bad", ["/etc/passwd", "C:/Windows/x", "C:x", "\\\\server\\share\\x", "//server/share/x",
                                 "job/../other/x", "..\\x", "job/a\nb", ""])
def test_a_path_from_the_instance_that_could_leave_its_folder_is_refused(bad):  # MT: safe_relative's rules
    assert not remote.safe_relative(bad) or "\n" in bad
    assert remote.listing_problem([{"path": bad, "size": 1}], "job")


def test_a_listing_naming_another_run_folder_is_refused():  # MT
    assert remote.listing_problem([{"path": "job/a.log", "size": 1}], "job") == ""
    assert remote.listing_problem([{"path": "other/status.json", "size": 1}], "job")
    assert remote.listing_problem([{"path": "job", "size": 1, "mtime": 1}], None) == ""
    assert remote.listing_problem("nope", None) and remote.listing_problem([{"path": "a", "size": "1"}], None)


def test_safe_relative_is_the_webuis(tmp_path):  # MT: the copy keeps the WebUI's rule
    from rulzmusic.webui import jobs

    for text in ("a/b.txt", "/a", "C:/a", "\\\\s\\x", "//s/x", "a/../b", "..", "", "samples/x.flac", "C:a"):
        assert remote.safe_relative(text) == jobs.safe_relative(text), text


class PipeRemote:
    """A Remote whose command reads the archive into a file here, standing in for ssh and tar."""

    def __init__(self, out: Path, fail: bool = False):
        self.out, self.fail, self.shells = out, fail, []

    def command(self, shell, in_folder=True):
        self.shells.append(shell)
        code = (f"import sys; open({str(self.out)!r}, 'wb').write(sys.stdin.buffer.read()); "
                f"sys.exit({1 if self.fail else 0})")
        return [sys.executable, "-c", code]


def test_a_file_that_cannot_be_read_stops_a_send_instead_of_passing(tmp_path, monkeypatch):
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "a.png").write_bytes(b"x")
    target = PipeRemote(tmp_path / "archive.tar")

    def unreadable(self, name, *a, **k):
        raise PermissionError(13, "Permission denied", name)

    monkeypatch.setattr(tarfile.TarFile, "add", unreadable)
    with pytest.raises(SystemExit, match="Could not read"):
        remote.send(target, [(tmp_path / "set", "set")], "datasets", hidden=False)


def test_a_staged_send_moves_the_dataset_in_whole_with_its_mark(tmp_path):
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "a.png").write_bytes(b"x")
    target = PipeRemote(tmp_path / "archive.tar")
    remote.send(target, [(tmp_path / "set", "set_ab12")], "datasets", hidden=False, staged=True,
                marks={"set_ab12": "digest1"})
    shell, = target.shells
    assert "tar -xf - -C datasets/.rulz_incoming/" in shell and "S=datasets/.rulz_incoming/" in shell
    assert shell.index("tar -xf") < shell.index('mv "$S/$N" "$T/$N"') and shell.endswith("exit $rc")
    with tarfile.open(tmp_path / "archive.tar") as tar:
        names = tar.getnames()
        assert tar.extractfile(f"set_ab12/{remote.UPLOAD_MARK}").read() == b"digest1"
    assert "set_ab12/a.png" in names and names[-1] == f"set_ab12/{remote.UPLOAD_MARK}"


def test_a_failed_send_still_says_so(tmp_path):
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "a.png").write_bytes(b"x")
    with pytest.raises(SystemExit, match="incomplete"):
        remote.send(PipeRemote(tmp_path / "archive.tar", fail=True), [(tmp_path / "set", "set")], "datasets")


def test_a_hung_vastai_call_gives_up(monkeypatch):
    monkeypatch.setattr(remote.shutil, "which", lambda name: "vastai")

    def hang(*a, **k):
        assert k["timeout"] == remote.VASTAI_TIMEOUT
        raise subprocess.TimeoutExpired(a[0], k["timeout"])

    monkeypatch.setattr(remote.subprocess, "run", hang)
    with pytest.raises(remote.Unreachable, match="did not answer"):
        remote.vastai("show", "instances")


def test_vastai_runs_with_stdin_closed(monkeypatch):
    """The CLI reads an open stdin to its end first: under the render helper (stdin an open pipe) it hung 120 s."""
    monkeypatch.setattr(remote.shutil, "which", lambda name: "vastai")
    seen = {}

    def run(cmd, **k):
        seen.update(k)
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")

    monkeypatch.setattr(remote.subprocess, "run", run)
    remote.vastai("show", "instances", "--raw")
    assert seen["stdin"] is subprocess.DEVNULL


def tar_stream(name: str, data: bytes) -> io.BytesIO:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    out.seek(0)
    return out


def test_a_pulled_archive_lands_in_its_folder_and_cannot_leave_it(tmp_path):
    remote.extract(tar_stream("job/train.log", b"hello"), tmp_path / "d")
    assert (tmp_path / "d" / "job" / "train.log").read_bytes() == b"hello"
    with pytest.raises(tarfile.TarError):
        remote.extract(tar_stream("../escaped.txt", b"x"), tmp_path / "d")
    assert not (tmp_path / "escaped.txt").exists()


def test_a_member_that_was_not_asked_for_is_never_written(tmp_path):  # MT
    with pytest.raises(tarfile.TarError, match="not asked for"):
        remote.extract(tar_stream("other/status.json", b"x"), tmp_path / "d", allowed={"job/train.log"})
    assert not (tmp_path / "d" / "other").exists()
    remote.extract(tar_stream("job/train.log", b"x"), tmp_path / "d", allowed={"job/train.log"})
    assert (tmp_path / "d" / "job" / "train.log").read_bytes() == b"x"


def test_fetch_refuses_an_unsafe_name_before_ssh(tmp_path, monkeypatch):  # MT
    monkeypatch.setattr(remote.subprocess, "Popen", lambda *a, **k: pytest.fail("ssh started"))
    with pytest.raises(SystemExit, match="outside the run folder"):
        remote.fetch(object(), "/base", ["job/a.log", "\\\\evil\\share\\x"], tmp_path)


def test_extract_reports_stream_bytes_and_unpacked_files(tmp_path):
    stream = tar_stream("job/train.log", b"hello")
    size = len(stream.getvalue())
    updates = []
    remote.extract(stream, tmp_path, progress=lambda b, f: updates.append((b, f)))
    assert sum(b for b, _ in updates) == size
    assert sum(f for _, f in updates) == 1
    assert (tmp_path / "job/train.log").read_bytes() == b"hello"


def test_files_sent_from_windows_keep_scripts_runnable():
    def mode(name, type_=tarfile.REGTYPE):
        info = tarfile.TarInfo(name)
        info.type, info.uid, info.mode = type_, 1000, 0o666
        return remote.tar_info_for_instance(info)

    assert mode("scripts/vast/provision_music.sh").mode == 0o755 and mode("app.py").mode == 0o644  # MT: MT's names
    assert mode("scripts", tarfile.DIRTYPE).mode == 0o755 and mode("app.py").uid == 0


def test_code_files_take_edits_and_new_files_but_not_ignored_ones(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=tmp_path, check=True,
                       capture_output=True)

    (tmp_path / "rulzmusic").mkdir()  # MT: MT's package
    (tmp_path / "rulzmusic" / "a.py").write_text("1")
    (tmp_path / "requirements.txt").write_text("1")
    (tmp_path / "README.md").write_text("1")
    (tmp_path / ".gitignore").write_text("*.pyc\n")
    git("init")
    git("add", ".")
    git("commit", "-m", "x")
    (tmp_path / "rulzmusic" / "new.py").write_text("1")
    (tmp_path / "rulzmusic" / "a.pyc").write_text("1")
    assert remote.code_files(tmp_path) == ["requirements.txt", "rulzmusic/a.py", "rulzmusic/new.py"]


class FakeWaitRemote:
    """poll answers in turn; a None answer is a dropped connection."""

    def __init__(self, answers):
        self.answers = list(answers)

    def agent(self, *args):
        answer = self.answers.pop(0)
        if answer is None:
            return SimpleNamespace(returncode=255, stdout=b"", stderr=b"")
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(returncode=0, stdout=json.dumps(answer).encode(), stderr=b"")


def wait_args(answers, **kw):
    base = dict(name="j", step=None, every=0, timeout=0, max_down=600)
    return SimpleNamespace(remote=FakeWaitRemote(answers), **{**base, **kw})


RUNNING = {"job": "j", "state": "running", "step": 5, "total": 10}


def test_wait_rides_out_a_dropped_connection(capsys):
    args = wait_args([RUNNING, None, remote.Unreachable("gone"), {"job": "j", "state": "done"}])
    assert remote.cmd_wait(args) == 0


def test_wait_reports_a_failed_or_killed_run(capsys):
    assert remote.cmd_wait(wait_args([RUNNING, {"job": "j", "state": "error", "error": "boom"}])) == 1
    assert "boom" in capsys.readouterr().err
    assert remote.cmd_wait(wait_args([{"job": "j", "state": "ended"}])) == 1


def test_wait_can_stop_at_a_step_and_gives_up_in_time(capsys):
    assert remote.cmd_wait(wait_args([RUNNING, dict(RUNNING, step=7)], step=7)) == 0
    assert remote.cmd_wait(wait_args([None, None], max_down=-1)) == 3
    assert remote.cmd_wait(wait_args([RUNNING] * 3, timeout=-1)) == 2


# MT: the agent's own tests (RT lines 389-772) are part C's tests/test_vast_agent.py


def test_the_local_side_needs_only_the_standard_library():
    tree = (REPO / "scripts" / "vast" / "rulz_remote.py").read_text(encoding="utf-8")
    imports = {line.split()[1].split(".")[0] for line in tree.splitlines()
               if line.lstrip().startswith(("import ", "from "))}
    # MT: plus the standard-library modules beside it (music_identity, the _storage copy)
    assert imports <= set(sys.stdlib_module_names) | {"__future__", "music_identity", "_storage", "rulz_market"}, imports


def test_mt_names_come_from_music_identity():  # MT
    assert remote.REMOTE_DIR == music_identity.REMOTE_DIR and remote.STATE.name != ".rulz_vast"
    assert music_identity.STATE_ENV == "RULZMUSIC_VAST_HOME" and remote.STATE != Path.home() / ".rulz_vast"
    assert not any(c.startswith("test-") for c in remote.AGENT_COMMANDS | remote.SHORT_COMMANDS)
    assert remote.ENV_INSTANCE.startswith(music_identity.ENV_PREFIX)


def test_fetch_closes_and_ends_the_process_when_the_stream_breaks(tmp_path, monkeypatch):
    import io
    import tarfile

    class Proc:
        returncode = None

        def __init__(self, *a, **kw):
            self.stdin, self.stdout, self.killed = io.BytesIO(), io.BytesIO(b"not a tar stream at all" * 50), False
            self.stdin.close = lambda: None
            Proc.last = self

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if not self.killed and timeout is not None:
                raise remote.subprocess.TimeoutExpired("ssh", timeout)
            return self.returncode

        def kill(self):
            self.killed, self.returncode = True, -9

    monkeypatch.setattr(remote.subprocess, "Popen", Proc)
    target = type("T", (), {"command": lambda self, *a, **kw: ["ssh"]})()
    with pytest.raises(tarfile.TarError):
        remote.fetch(target, "/base", ["job/a.log"], tmp_path)
    assert Proc.last.stdout.closed and Proc.last.killed
