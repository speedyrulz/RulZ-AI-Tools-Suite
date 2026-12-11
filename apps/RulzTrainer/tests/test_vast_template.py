"""What a vast.ai instance runs to bring the WebUI up: the port the WebUI listens on behind the Instance Portal
(rulztrainer/listenport.py), scripts/vast/provision.sh, install.sh's uv shortcut and the supervisor wrapper
(scripts/vast/rulztrainer.sh). From an audit of slow and failed starts (2026-12).

No vast.ai image, no network and no GPU: the scripts run here as copies whose fixed image paths (/venv/main,
/opt/supervisor-scripts, /etc/supervisor) point into a temp folder, against a small repository made for the test,
with stand-ins for supervisorctl, uv and python. The script tests need bash and git and are skipped on Windows."""
import os
import shutil
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rulztrainer import listenport  # noqa: E402

VAST = REPO / "scripts" / "vast"
BRANCH = "app/rulz-trainer"
scripts = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash") or not shutil.which("git"),
                             reason="runs the shell scripts: needs bash and git, not Windows")


# ---------------------------------------------------------------- the port the WebUI listens on

def listener(port: int = 0) -> socket.socket:
    """A program listening on 127.0.0.1, bound the way uvicorn binds the WebUI."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform != "win32":
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen(8)
    return s


def plain_bind_works(port: int) -> bool:
    """The check as it was before 4.69.2: a bind without SO_REUSEADDR."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def test_a_port_another_program_listens_on_is_busy_and_free_again_once_it_closed():
    with listener() as s:
        port = s.getsockname()[1]
        assert not listenport.port_is_free("127.0.0.1", port)
    assert listenport.port_is_free("127.0.0.1", port)


@pytest.mark.skipif(sys.platform != "linux", reason="what a closed connection leaves behind, as Linux keeps it")
def test_a_webui_that_just_ended_with_a_browser_connected_leaves_its_port_free():
    """The bug: `supervisorctl restart rulztrainer` (an update, a sync) while the portal or a browser tab was
    connected. The kernel keeps the closed connection for a minute, the old check called the port busy, and the WebUI
    came back on the next port, which the portal does not serve."""
    server = listener()
    port = server.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    conn, _ = server.accept()
    conn.close()  # the WebUI ends first: its side of the connection is the one the kernel keeps
    server.close()
    time.sleep(0.1)
    client.close()
    time.sleep(0.1)
    assert not plain_bind_works(port), "nothing was left of the connection: this test shows nothing here"
    assert listenport.port_is_free("127.0.0.1", port)
    assert listenport.free_port("127.0.0.1", port) == port
    assert listenport.free_port("127.0.0.1", port, strict=True, sleep=lambda s: pytest.fail("it waited")) == port
    listener(port).close()  # and the server can bind it


def busy_ports(monkeypatch, busy):
    """port_is_free answers from `busy` (a set, or a function of the call count); returns the ports asked about."""
    asked: list[int] = []

    def fake(host, port):
        asked.append(port)
        return not (busy(len(asked)) if callable(busy) else port in busy)

    monkeypatch.setattr(listenport, "port_is_free", fake)
    return asked


def test_without_strict_port_the_next_free_port_is_taken(monkeypatch, capsys):
    busy_ports(monkeypatch, {7870, 7871})
    assert listenport.free_port("127.0.0.1", 7870) == 7872
    assert "Port 7870 is busy, trying 7871..." in capsys.readouterr().out
    busy_ports(monkeypatch, set(range(7870, 7880)))
    with pytest.raises(SystemExit, match="No free port in range 7870-7879"):
        listenport.free_port("127.0.0.1", 7870)


def test_strict_port_waits_for_its_port_and_never_asks_for_another(monkeypatch, capsys):
    asked = busy_ports(monkeypatch, lambda call: call <= 3)  # busy for the first three checks
    slept: list[float] = []
    assert listenport.free_port("127.0.0.1", 17870, strict=True, sleep=slept.append) == 17870
    assert slept == [1.0, 1.0, 1.0] and set(asked) == {17870}
    assert capsys.readouterr().out.count("Port 17870 is busy, waiting for it") == 1


def test_strict_port_ends_with_an_error_when_the_port_stays_busy(monkeypatch):
    asked = busy_ports(monkeypatch, lambda call: True)
    slept: list[float] = []
    with pytest.raises(SystemExit, match="Port 17870 is still busy after 30 s"):
        listenport.free_port("127.0.0.1", 17870, strict=True, sleep=slept.append)
    assert sum(slept) == listenport.STRICT_WAIT == 30.0 and set(asked) == {17870}


def test_strict_port_takes_the_port_as_soon_as_the_program_on_it_is_gone():
    held = listener()
    port = held.getsockname()[1]
    assert listenport.free_port("127.0.0.1", port, strict=True, sleep=lambda s: held.close()) == port


def test_the_webui_has_the_option_the_supervisor_wrapper_looks_for():
    """rulztrainer.sh passes --strict-port only to a webui.py in which it finds the option, spelled like this."""
    text = (REPO / "webui.py").read_text(encoding="utf-8")
    assert 'ap.add_argument("--strict-port", action="store_true"' in text
    assert "_free_port(a.host, a.port, strict=a.strict_port)" in text
    assert """grep -q -- '"--strict-port"' webui.py""" in (VAST / "rulztrainer.sh").read_text(encoding="utf-8")


# ---------------------------------------------------------------- running the scripts

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_TERMINAL_PROMPT": "0"}


def git(folder: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, env={**os.environ, **GIT_ENV})
    assert r.returncode == 0, f"git {' '.join(args)}: {r.stderr}"
    return r.stdout.strip()


def program(path: Path, body: str) -> Path:
    """An executable bash script, for a stand-in command."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + body, encoding="utf-8", newline="\n")
    path.chmod(0o755)
    return path


def image_copy(script: Path, to: Path, paths: dict[str, Path]) -> Path:
    """A copy of one of the scripts with the image's fixed paths pointing into the test's folder. Every path has to
    be found in the script: a script that stopped using one would otherwise be tested against nothing."""
    text = script.read_text(encoding="utf-8")
    for fixed, here in paths.items():
        assert fixed in text, f"{script.name} no longer mentions {fixed}"
        text = text.replace(fixed, str(here))
    to.write_text(text, encoding="utf-8", newline="\n")
    return to


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


# ---------------------------------------------------------------- provision.sh

class Instance:
    """A stand-in for a new vast.ai instance: the folders provision.sh writes to and the repository it fetches."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.workspace = tmp / "workspace"
        self.dir = self.workspace / "RulzTrainer"
        self.supervisor_scripts = tmp / "opt" / "supervisor-scripts"
        self.supervisor_conf = tmp / "etc" / "supervisor" / "conf.d"
        self.portal = tmp / "etc" / "portal.yaml"
        self.log = tmp / "calls.log"
        self.gitconfig = tmp / "gitconfig"
        for folder in (self.workspace, self.supervisor_scripts, self.supervisor_conf, tmp / "venv" / "bin"):
            folder.mkdir(parents=True)
        (tmp / "venv" / "bin" / "activate").write_text("", encoding="utf-8")
        self.portal.write_text("applications:\n  RulzTrainer:\n    external_port: 7870\n", encoding="utf-8")
        program(tmp / "bin" / "supervisorctl", 'echo "supervisorctl $*" >> "$RULZ_TEST_LOG"\n')
        self.script = image_copy(VAST / "provision.sh", tmp / "provision.sh", {
            "/venv/main/bin/activate": tmp / "venv" / "bin" / "activate",
            "/opt/supervisor-scripts": self.supervisor_scripts,
            "/etc/supervisor/conf.d": self.supervisor_conf,
            "/etc/portal.yaml": self.portal})
        # the repository: the trainer's branch, and another branch that no instance needs
        self.origin = tmp / "origin"
        self.origin.mkdir()
        git(self.origin, "init", "--quiet", "--initial-branch", BRANCH)
        program(self.origin / "install.sh", 'echo "install.sh $*" >> "$RULZ_TEST_LOG"\n'
                                            'echo "installing (stand-in)"\nexit "${RULZ_TEST_INSTALL_EXIT:-0}"\n')
        for name in ("rulztrainer.sh", "rulztrainer.conf"):
            (self.origin / "scripts" / "vast").mkdir(parents=True, exist_ok=True)
            shutil.copy(VAST / name, self.origin / "scripts" / "vast" / name)
        program(self.origin / "scripts" / "vast" / "download_models.sh", 'echo "bucket ${RULZ_MODEL_BUCKET}"\n')
        self.commit("first")
        git(self.origin, "checkout", "--quiet", "-b", "another-app")
        (self.origin / "another_app.bin").write_bytes(os.urandom(4096))
        self.other = self.commit("another app")
        git(self.origin, "checkout", "--quiet", BRANCH)

    def commit(self, message: str, **files: str) -> str:
        for name, text in files.items():
            (self.origin / name).write_text(text, encoding="utf-8", newline="\n")
        git(self.origin, "add", "-A")
        git(self.origin, "commit", "--quiet", "-m", message)
        return git(self.origin, "rev-parse", "HEAD")

    def provision(self, repo: Path | None = None, **env: str) -> subprocess.CompletedProcess:
        full = {**os.environ, **GIT_ENV, "WORKSPACE": str(self.workspace), "RULZ_TEST_LOG": str(self.log),
                "RULZ_REPO": (repo or self.origin).as_uri(), "HOME": str(self.tmp),
                "GIT_CONFIG_GLOBAL": str(self.gitconfig),  # root's ~/.gitconfig on the instance
                "PATH": f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", **env}
        for name in ("RULZ_BRANCH", "RULZ_MODEL_BUCKET"):
            if name not in env:
                full.pop(name, None)
        return subprocess.run(["bash", str(self.script)], capture_output=True, text=True, env=full, timeout=120)

    def head(self) -> str:
        return git(self.dir, "rev-parse", "HEAD")

    def registered(self) -> bool:
        return (self.supervisor_conf / "rulztrainer.conf").exists()


@pytest.fixture
def instance(tmp_path):
    return Instance(tmp_path)


def assert_installed(instance: Instance, r: subprocess.CompletedProcess, commit: str | None = None) -> None:
    assert r.returncode == 0, r.stdout + r.stderr
    assert git(instance.dir, "rev-parse", "--abbrev-ref", "HEAD") == BRANCH
    assert instance.head() == (commit or git(instance.origin, "rev-parse", BRANCH))
    assert (instance.dir / "install.sh").is_file() and (instance.dir / "scripts" / "vast" / "rulztrainer.sh").is_file()
    assert all((instance.dir / name).is_dir() for name in ("datasets", "models", "output"))
    assert instance.registered()


@scripts
def test_a_new_instance_gets_the_code_the_requirements_and_the_service(instance):
    r = instance.provision()
    assert_installed(instance, r)
    assert git(instance.dir, "status", "--porcelain", "--untracked-files=no") == ""
    assert lines(instance.log) == ["install.sh system", "supervisorctl reread", "supervisorctl update"]
    wrapper = instance.supervisor_scripts / "rulztrainer.sh"
    assert stat.S_IMODE(wrapper.stat().st_mode) == 0o755
    assert stat.S_IMODE((instance.supervisor_conf / "rulztrainer.conf").stat().st_mode) == 0o644
    assert wrapper.read_bytes() == (VAST / "rulztrainer.sh").read_bytes()
    # the log says how long each step took, and nothing warns
    assert "(code: " in r.stdout and "(requirements: " in r.stdout and "ready after " in r.stdout
    assert "[WARN]" not in r.stdout


def missing_commit(folder: Path, commit: str) -> bool:
    return subprocess.run(["git", "-C", str(folder), "cat-file", "-e", commit], capture_output=True).returncode != 0


def fetched_branches(folder: Path) -> list[str]:
    """The branches of origin this checkout holds (git 2.48 and later also note which one is origin's HEAD)."""
    refs = git(folder, "for-each-ref", "--format=%(refname)", "refs/remotes").splitlines()
    return [ref.removeprefix("refs/remotes/origin/") for ref in refs if ref != "refs/remotes/origin/HEAD"]


@scripts
def test_only_the_trainers_branch_is_downloaded(instance):
    """The suite's repository holds every app and a few hundred branches: 168 MB against the trainer's 14 MB."""
    assert_installed(instance, instance.provision())
    assert fetched_branches(instance.dir) == [BRANCH]
    assert missing_commit(instance.dir, instance.other), "the other branch's commit was downloaded"
    assert git(instance.dir, "tag") == ""
    # and a later update of the instance (rulz_agent.py fetches the branch by name) still finds it
    new = instance.commit("update", **{"VERSION": "2\n"})
    git(instance.dir, "fetch", "--quiet", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    assert git(instance.dir, "rev-parse", f"origin/{BRANCH}") == new
    git(instance.dir, "fetch", "--quiet", "origin")  # a plain fetch too: the remote was added for this branch alone
    assert fetched_branches(instance.dir) == [BRANCH]
    assert missing_commit(instance.dir, instance.other)


@scripts
def test_a_folder_that_already_holds_files_does_not_stop_the_install(instance):
    """A dataset uploaded before the install got this far, or what an earlier try left: `git clone` refused such a
    folder on each of the image's three tries, and the WebUI was never installed."""
    (instance.dir / "datasets" / "mine").mkdir(parents=True)
    (instance.dir / "datasets" / "mine" / "1.txt").write_text("a caption", encoding="utf-8")
    (instance.dir / "install.sh").write_text("exit 9  # half a file from an earlier try\n", encoding="utf-8")
    assert_installed(instance, instance.provision())
    assert (instance.dir / "datasets" / "mine" / "1.txt").read_text(encoding="utf-8") == "a caption"
    assert (instance.dir / "install.sh").read_bytes() == (instance.origin / "install.sh").read_bytes()


@scripts
def test_git_is_told_once_that_the_folder_is_the_trainers_own(instance):
    """As the image does for the repositories it finds when it boots: without it git refuses a folder that another
    user owns, here and in every later update."""
    for _ in range(2):
        assert_installed(instance, instance.provision())
        assert git(instance.tmp, "config", "--file", str(instance.gitconfig), "--get-all", "safe.directory") \
            == str(instance.dir)


@scripts
@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() != 0, reason="only root can hand a folder to another user")
def test_a_folder_another_user_owns_does_not_stop_the_install(instance):
    """A folder that came with a volume. `git clone` filled it; made in place, git refused it as not its user's."""
    instance.dir.mkdir()
    os.chown(instance.dir, 65534, 65534)
    r = instance.provision()
    os.chown(instance.dir, 0, 0)  # so that this test's own git may look at it
    assert_installed(instance, r)


@scripts
def test_a_download_that_was_cut_off_is_finished_by_the_next_try(instance):
    instance.dir.mkdir()
    git(instance.dir, "init", "--quiet")  # as far as the first try got: a repository without a commit
    git(instance.dir, "remote", "add", "origin", "https://example.invalid/gone.git")
    assert_installed(instance, instance.provision())


@scripts
def test_a_failed_install_is_reported_and_the_next_try_completes_it(instance):
    """The image runs a failing provisioning script again: it has to fail loudly, and work the second time."""
    r = instance.provision(RULZ_TEST_INSTALL_EXIT="1")
    assert r.returncode != 0
    assert not instance.registered() and "supervisorctl update" not in lines(instance.log)
    assert "ready after" not in r.stdout
    assert_installed(instance, instance.provision())
    assert lines(instance.log)[-3:] == ["install.sh system", "supervisorctl reread", "supervisorctl update"]


@scripts
def test_a_restarted_instance_is_updated_and_running_it_again_changes_nothing(instance):
    assert_installed(instance, instance.provision())
    assert_installed(instance, instance.provision())
    new = instance.commit("update", **{"VERSION": "2\n"})
    r = instance.provision()
    assert_installed(instance, r, new)
    assert "[WARN]" not in r.stdout


@scripts
def test_files_changed_on_the_instance_are_kept_and_the_install_still_completes(instance):
    assert_installed(instance, instance.provision())
    before = instance.head()
    instance.commit("update", **{"VERSION": "2\n"})
    (instance.dir / "VERSION").write_text("mine\n", encoding="utf-8")
    r = instance.provision()
    assert_installed(instance, r, before)
    assert "[WARN] could not update the existing checkout; keeping it" in r.stdout
    assert (instance.dir / "VERSION").read_text(encoding="utf-8") == "mine\n"


@scripts
def test_a_checkout_of_the_old_repository_moves_to_the_trainers_branch(instance, tmp_path):
    """Before the suite, the trainer had a repository of its own with a `main`; the branch continues that history."""
    old = tmp_path / "old-repository"
    git(tmp_path, "clone", "--quiet", "--branch", BRANCH, instance.origin.as_uri(), str(old))
    git(old, "branch", "--quiet", "-m", "main")
    instance.workspace.mkdir(exist_ok=True)
    git(tmp_path, "clone", "--quiet", old.as_uri(), str(instance.dir))
    assert git(instance.dir, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    new = instance.commit("the suite's first version", **{"VERSION": "2\n"})
    assert_installed(instance, instance.provision(), new)
    assert git(instance.dir, "remote", "get-url", "origin") == instance.origin.as_uri()


@scripts
def test_a_template_without_the_portal_entry_is_told_so(instance):
    instance.portal.write_text("applications:\n  Jupyter:\n    external_port: 8080\n", encoding="utf-8")
    r = instance.provision()
    assert_installed(instance, r)
    assert "[WARN] 'RulzTrainer' is not in" in r.stdout and "localhost:7870:17870:/:RulzTrainer" in r.stdout


@scripts
def test_a_model_bucket_is_downloaded_in_the_background(instance):
    r = instance.provision(RULZ_MODEL_BUCKET="someone/a-bucket")
    assert_installed(instance, r)
    log = instance.dir / "models" / "bucket_download.log"
    deadline = time.time() + 10
    while time.time() < deadline and "someone/a-bucket" not in "".join(lines(log)):
        time.sleep(0.05)
    assert lines(log) == ["bucket someone/a-bucket"]


# ---------------------------------------------------------------- install.sh: uv first, pip next, then the core

REQUIREMENTS = "# a comment\nnumpy\n\ninsightface\nonnxruntime-gpu\nmediapipe>=0.10\npillow\n"
# stand-ins: each writes what it was asked to install, and fails as the test says (FULL: a file with insightface;
# CK: a package named on the command line rather than a file, i.e. comfy-kitchen)
INSTALLER = ('req="${@: -1}"\nif [ -f "$req" ]; then kind=core; grep -q insightface "$req" && kind=full; else kind=ck; fi\n'
             'echo "%s $kind $*" >> "$RULZ_TEST_LOG"\n'
             'if [ "$kind" != ck ]; then cp "$req" "$RULZ_TEST_LOG.$kind"; echo "$req" > "$RULZ_TEST_LOG.$kind.path"; fi\n'
             'var="%s_${kind}_EXIT"; exit "${!var:-0}"\n')


class Installer:
    def __init__(self, tmp: Path, uv: bool = True):
        self.app = tmp / "app"
        self.app.mkdir()
        self.log = tmp / "calls.log"
        shutil.copy(REPO / "install.sh", self.app / "install.sh")
        (self.app / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8", newline="\n")
        self.bin = tmp / "bin"
        self.python = program(self.bin / "python3", 'case "$1" in\n  --version) echo "Python 3.12.0";;\n'
                              '  -c) echo "torch (stand-in)";;\n'
                              '  scripts/fix_onnxruntime.py) shift; echo "fix $*" >> "$RULZ_TEST_LOG"; '
                              'exit "${FIX_EXIT:-0}";;\n'
                              '  -m) shift\n' + INSTALLER % ("pip", "PIP") + ";;\nesac\n")
        if uv:
            program(self.bin / "uv", INSTALLER % ("uv", "UV"))

    def run(self, **env: str) -> subprocess.CompletedProcess:
        full = {**os.environ, "RULZ_TEST_LOG": str(self.log), "TMPDIR": str(self.app.parent),
                "PATH": f"{self.bin}{os.pathsep}/usr/bin{os.pathsep}/bin", **env}
        if "RULZ_NO_UV" not in env:
            full.pop("RULZ_NO_UV", None)
        # the comfy-kitchen step has its own tests (comfy_kitchen=True); the others check the requirements alone
        if env.pop("comfy_kitchen", None):
            full.pop("comfy_kitchen", None)
            full.pop("RULZ_NO_COMFY_KITCHEN", None)
        elif "RULZ_NO_COMFY_KITCHEN" not in env:
            full["RULZ_NO_COMFY_KITCHEN"] = "1"
        return subprocess.run(["bash", str(self.app / "install.sh"), "system"], capture_output=True, text=True,
                              env=full, timeout=60)

    def calls(self) -> list[str]:
        """Who was asked to install which file, in order: 'uv full', 'pip core', ...; 'fix --uv' / 'fix': the
        onnxruntime check (scripts/fix_onnxruntime.py) with uv or without."""
        return [" ".join(line.split()[:2]) for line in lines(self.log)]


@scripts
def test_uv_installs_the_requirements_into_the_python_that_is_active(tmp_path):
    installer = Installer(tmp_path)
    r = installer.run()
    assert r.returncode == 0 and "Install complete." in r.stdout and "[WARN]" not in r.stdout, r.stdout + r.stderr
    assert lines(installer.log) == [f"uv full pip install --python {installer.python} -r requirements.txt",
                                    f"fix --uv {installer.bin / 'uv'}"]


@scripts
def test_onnxruntime_is_checked_after_every_install_and_a_failure_only_warns(tmp_path):
    """insightface 1.0+ brings the CPU onnxruntime back on every install: the GPU build is put back alone each time
    (by the Python that was installed into). A check that fails leaves the install standing, with a warning."""
    installer = Installer(tmp_path)
    r = installer.run(FIX_EXIT="1")
    assert r.returncode == 0 and "Install complete." in r.stdout, r.stdout + r.stderr
    assert installer.calls() == ["uv full", "fix --uv"]
    assert "Checking onnxruntime ..." in r.stdout
    assert "[WARN] onnxruntime is not set up right: face scoring may be off or run on the CPU" in r.stdout


@scripts
def test_pip_installs_what_uv_could_not_before_any_package_is_given_up(tmp_path):
    """A full install that fails once (a download cut off, something uv cannot build) is tried with pip: the face and
    body packages are only left out when both failed."""
    installer = Installer(tmp_path)
    r = installer.run(UV_full_EXIT="1")
    assert r.returncode == 0 and "Install complete." in r.stdout, r.stdout + r.stderr
    assert installer.calls() == ["uv full", "pip full", "fix --uv"]
    assert lines(installer.log)[1] == "pip full pip install -r requirements.txt"
    assert "[WARN] uv could not install requirements.txt; trying pip" in r.stdout
    assert "[WARN] Full install failed" not in r.stdout


@scripts
def test_the_core_requirements_are_installed_when_the_full_install_fails_both_ways(tmp_path):
    installer = Installer(tmp_path)
    r = installer.run(UV_full_EXIT="1", PIP_full_EXIT="1")
    assert r.returncode == 0 and "Install complete." in r.stdout, r.stdout + r.stderr
    assert installer.calls() == ["uv full", "pip full", "uv core", "fix --uv"]  # (a GPU build left from before)
    assert "[WARN] Full install failed" in r.stdout
    assert lines(Path(f"{installer.log}.core")) == ["numpy", "pillow"]
    core_file = Path(lines(Path(f"{installer.log}.core.path"))[0])
    assert core_file.parent == tmp_path and not core_file.exists()  # its temp file is gone again


@scripts
def test_an_install_that_cannot_be_done_at_all_ends_with_an_error(tmp_path):
    installer = Installer(tmp_path)
    r = installer.run(UV_full_EXIT="1", PIP_full_EXIT="1", UV_core_EXIT="1", PIP_core_EXIT="1")
    assert r.returncode != 0 and "Install complete." not in r.stdout
    assert installer.calls() == ["uv full", "pip full", "uv core", "pip core"]


@scripts
def test_pip_alone_installs_where_uv_is_switched_off_or_missing(tmp_path):
    (tmp_path / "a").mkdir()
    switched_off = Installer(tmp_path / "a")
    r = switched_off.run(RULZ_NO_UV="1")
    assert r.returncode == 0 and switched_off.calls() == ["pip full", "fix"], r.stdout + r.stderr
    if shutil.which("uv", path=f"/usr/bin{os.pathsep}/bin"):
        return  # a real uv beside the system's tools: the second half cannot be shown on this computer
    (tmp_path / "b").mkdir()
    missing = Installer(tmp_path / "b", uv=False)
    r = missing.run()
    assert r.returncode == 0 and missing.calls() == ["pip full", "fix"], r.stdout + r.stderr
    assert "[WARN]" not in r.stdout


CK_SPEC = "comfy-kitchen>=0.2.42,<0.3"


@scripts
def test_comfy_kitchen_is_installed_after_the_requirements_into_the_same_python(tmp_path):
    """sample_int8_attention's kernel: rentals had no install that put it in, so the setting always fell back."""
    installer = Installer(tmp_path)
    r = installer.run(comfy_kitchen="1")
    assert r.returncode == 0 and "Install complete." in r.stdout and "[WARN]" not in r.stdout, r.stdout + r.stderr
    assert installer.calls() == ["uv full", "fix --uv", "uv ck"]
    assert lines(installer.log)[2] == f"uv ck pip install --python {installer.python} {CK_SPEC}"


@scripts
def test_comfy_kitchen_goes_to_pip_when_uv_fails_and_a_failure_of_both_only_warns(tmp_path):
    (tmp_path / "a").mkdir()
    once = Installer(tmp_path / "a")
    r = once.run(comfy_kitchen="1", UV_ck_EXIT="1")
    assert r.returncode == 0 and "[WARN]" not in r.stdout, r.stdout + r.stderr
    assert once.calls() == ["uv full", "fix --uv", "uv ck", "pip ck"]
    assert lines(once.log)[3] == f"pip ck pip install {CK_SPEC}"
    (tmp_path / "b").mkdir()
    both = Installer(tmp_path / "b")
    r = both.run(comfy_kitchen="1", UV_ck_EXIT="1", PIP_ck_EXIT="1")
    assert r.returncode == 0 and "Install complete." in r.stdout, r.stdout + r.stderr
    assert both.calls() == ["uv full", "fix --uv", "uv ck", "pip ck"]
    assert "[WARN] comfy-kitchen could not be installed: sample_int8_attention will use normal attention." in r.stdout


@scripts
def test_comfy_kitchen_uses_pip_alone_without_uv_and_can_be_switched_off(tmp_path):
    (tmp_path / "a").mkdir()
    no_uv = Installer(tmp_path / "a")
    r = no_uv.run(comfy_kitchen="1", RULZ_NO_UV="1")
    assert r.returncode == 0 and no_uv.calls() == ["pip full", "fix", "pip ck"], r.stdout + r.stderr
    (tmp_path / "b").mkdir()
    off = Installer(tmp_path / "b")
    r = off.run(RULZ_NO_COMFY_KITCHEN="1")
    assert r.returncode == 0 and off.calls() == ["uv full", "fix --uv"], r.stdout + r.stderr
    assert "comfy-kitchen" not in r.stdout


# ---------------------------------------------------------------- rulztrainer.sh, the supervisor wrapper

class Service:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.log = tmp / "calls.log"
        utils = tmp / "opt" / "supervisor-scripts" / "utils"
        utils.mkdir(parents=True)
        for name in ("logging.sh", "environment.sh", "exit_portal.sh"):
            (utils / name).write_text("", encoding="utf-8")
        program(tmp / "venv" / "bin" / "python", 'echo "$# args: $*" >> "$RULZ_TEST_LOG"\n'
                                                 'echo "in $PWD" >> "$RULZ_TEST_LOG"\n'
                                                 'echo "inductor $TORCHINDUCTOR_CACHE_DIR" >> "$RULZ_TEST_LOG"\n')
        (tmp / "venv" / "bin" / "activate").write_text(f'PATH="{tmp / "venv" / "bin"}:$PATH"\n', encoding="utf-8")
        self.script = image_copy(VAST / "rulztrainer.sh", tmp / "rulztrainer.sh", {
            "/opt/supervisor-scripts/utils": utils, "/venv/main/bin/activate": tmp / "venv" / "bin" / "activate"})
        self.app = tmp / "workspace" / "RulzTrainer"

    def webui(self, text: str) -> None:
        self.app.mkdir(parents=True, exist_ok=True)
        (self.app / "webui.py").write_text(text, encoding="utf-8")

    def start(self, **env: str) -> subprocess.CompletedProcess:
        full = {**os.environ, "WORKSPACE": str(self.tmp / "workspace"), "RULZ_TEST_LOG": str(self.log), **env}
        for name in ("RULZ_PORT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            if name not in env:
                full.pop(name, None)
        self.log.unlink(missing_ok=True)
        return subprocess.run(["bash", str(self.script)], capture_output=True, text=True, env=full, timeout=60)


@scripts
def test_the_service_starts_the_webui_on_the_portals_port_and_nowhere_else(tmp_path):
    service = Service(tmp_path)
    service.webui((REPO / "webui.py").read_text(encoding="utf-8"))  # this version's own webui.py
    r = service.start()
    assert r.returncode == 0, r.stdout + r.stderr
    assert lines(service.log) == ["6 args: webui.py --host 127.0.0.1 --port 17870 --strict-port",
                                  f"in {service.app}",
                                  f"inductor {tmp_path / 'workspace' / '.cache' / 'torchinductor'}"]
    service.start(RULZ_PORT="18000")
    assert lines(service.log)[0] == "6 args: webui.py --host 127.0.0.1 --port 18000 --strict-port"


@scripts
def test_the_service_still_starts_a_checkout_from_before_the_option_existed(tmp_path):
    """An update copies the new wrapper before the WebUI restarts, and a failed update leaves the old code: a
    webui.py that does not know --strict-port would end at once with a usage error."""
    service = Service(tmp_path)
    service.webui('ap.add_argument("--port", type=int, default=7860)\n')
    r = service.start()
    assert r.returncode == 0, r.stdout + r.stderr
    assert lines(service.log)[0] == "5 args: webui.py --host 127.0.0.1 --port 17870"


@scripts
def test_the_service_says_when_the_install_is_missing(tmp_path):
    service = Service(tmp_path)
    r = service.start()
    assert r.returncode == 1 and "[ERROR]" in r.stdout and "RulzTrainer is missing" in r.stdout
    assert not service.log.exists()  # no python was started in some other folder


# ---------------------------------------------------------------- create_template.sh

TEMPLATE_VARIABLES = ("NAME", "IMAGE", "DISK", "REPO", "BRANCH", "MODEL_BUCKET", "PROVISION_URL", "SEARCH", "PRINT")


def template_arguments(tmp: Path, **env: str) -> list[str]:
    """What create_template.sh hands to the vast.ai CLI, one argument per entry (a stand-in vastai writes them down)."""
    program(tmp / "bin" / "vastai", 'printf "%s\\n" "$@" > "$RULZ_TEST_LOG"\n')
    log = tmp / "vastai.arguments"
    full = {**os.environ, "RULZ_TEST_LOG": str(log), "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", **env}
    for name in TEMPLATE_VARIABLES:
        if name not in env:
            full.pop(name, None)
    r = subprocess.run(["bash", str(VAST / "create_template.sh")], capture_output=True, text=True, env=full, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return lines(log)


def after(arguments: list[str], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


@scripts
def test_the_template_gets_its_image_and_its_tag_in_separate_fields(tmp_path):
    """Given to the CLI as one (`--image vastai/pytorch:cuda-12.8.1-auto`), the template held the tag twice: in the
    image and in the tag field. RulZ AI Trainer reads the two fields as vast.ai's web editor writes them."""
    arguments = template_arguments(tmp_path)
    assert arguments[:4] == ["create", "template", "--name", "RulzTrainer"]
    assert after(arguments, "--image") == "vastai/pytorch" and after(arguments, "--image_tag") == "cuda-12.8.1-auto"
    env = after(arguments, "--env")
    assert ("-e PROVISIONING_SCRIPT=https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/app/rulz-trainer/"
            "scripts/vast/provision.sh ") in env
    assert "-p 7870:7870 " in env and "localhost:7870:17870:/:RulzTrainer|" in env and "RULZ_MODEL_BUCKET" not in env
    assert after(arguments, "--disk_space") == "120" and "disk_space>=120" in after(arguments, "--search_params")
    assert after(arguments, "--onstart-cmd") == "/opt/instance-tools/bin/entrypoint.sh"


@scripts
def test_an_image_without_a_tag_and_a_registry_with_a_port_are_left_whole(tmp_path):
    arguments = template_arguments(tmp_path, IMAGE="me/trainer")
    assert after(arguments, "--image") == "me/trainer" and "--image_tag" not in arguments
    arguments = template_arguments(tmp_path, IMAGE="localhost:5000/me/trainer")
    assert after(arguments, "--image") == "localhost:5000/me/trainer" and "--image_tag" not in arguments
    arguments = template_arguments(tmp_path, IMAGE="localhost:5000/me/trainer:v2", NAME="Mine", DISK="200",
                                   MODEL_BUCKET="someone/a-bucket")
    assert after(arguments, "--image") == "localhost:5000/me/trainer" and after(arguments, "--image_tag") == "v2"
    assert after(arguments, "--name") == "Mine" and after(arguments, "--disk_space") == "200"
    assert "disk_space>=200" in after(arguments, "--search_params")
    assert after(arguments, "--env").endswith(" -e RULZ_MODEL_BUCKET=someone/a-bucket")


@scripts
def test_print_only_shows_the_command_and_needs_no_cli(tmp_path):
    r = subprocess.run(["bash", str(VAST / "create_template.sh")], capture_output=True, text=True, timeout=60,
                       env={**{k: v for k, v in os.environ.items() if k not in TEMPLATE_VARIABLES},
                            "PRINT": "1", "PATH": f"/usr/bin{os.pathsep}/bin"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("vastai create template --name RulzTrainer --image vastai/pytorch "
                               "--image_tag cuda-12.8.1-auto --env ")


@scripts
@pytest.mark.parametrize("script", [REPO / "install.sh", *sorted(VAST.glob("*.sh"))], ids=lambda p: p.name)
def test_the_scripts_parse_and_have_unix_line_endings(script):
    assert b"\r" not in script.read_bytes()
    r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
