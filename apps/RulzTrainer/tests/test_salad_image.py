"""The image for SaladCloud: what goes into it (Dockerfile.salad and its ignore list) and its first process
(scripts/salad/boot.py). The image itself is built and used by scripts/salad/smoke_test.py in its own workflow."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "salad"))

import boot  # noqa: E402

PUBKEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIB me@home"
DOCKERFILE = (REPO / "Dockerfile.salad").read_text(encoding="utf-8")


def patterns(name):
    lines = (REPO / name).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def test_only_what_the_repository_has_goes_into_the_public_image():
    """Settings, keys, runs or models that lie in this folder on somebody's PC are in no list of what may go in."""
    ours = patterns("Dockerfile.salad.dockerignore")
    allowed = [p for p in ours if p.startswith("!")]
    assert ours[0] == "*" and ours[1:len(allowed)] == allowed[:-1] and allowed[-1] == "!configs/example.yaml"
    assert ours.index("configs/*") < ours.index("!configs/example.yaml")
    inside = ours[len(allowed):]  # what stays out of the folders that go in
    assert {f"**/{p}" for p in patterns(".dockerignore") if "*" in p and p[0] == "*"} <= set(inside)
    assert {"**/__pycache__/", "**/.env*", "**/*.pem", "**/*.key", "**/id_*", "**/credentials*", "web/src/"} <= set(inside)
    done = subprocess.run(["git", "ls-files", "."], cwd=REPO, capture_output=True, text=True)
    if done.returncode != 0 or not done.stdout:
        pytest.skip("no git checkout")
    top = {line.split("/")[0] for line in done.stdout.splitlines()}
    left_out = {".claude", ".dockerignore", "Dockerfile", "Dockerfile.salad", "Dockerfile.salad.dockerignore", "tests"}
    assert {p.strip("!/") for p in allowed[:-1]} == top - left_out


def test_no_host_keys_in_the_image_and_no_second_torch():
    """Everybody can download the image, so a host key in it would be nobody's. uv would not see the base's torch."""
    apt = next(step for step in DOCKERFILE.split("\nRUN ") if "openssh-server" in step)
    assert "/etc/ssh/ssh_host_*" in apt  # (in the same layer: a later one would only hide them)
    assert DOCKERFILE.index("rm -f /usr/local/bin/uv") < DOCKERFILE.index("install.sh system")
    assert "--system-site-packages" in DOCKERFILE and "\nEXPOSE" not in DOCKERFILE


def test_the_packages_layer_does_not_depend_on_the_code():
    assert DOCKERFILE.index("install.sh system") < DOCKERFILE.index("COPY . ")


def test_an_ssh_session_finds_the_same_programs():
    conf = (REPO / "scripts" / "salad" / "sshd.conf").read_text(encoding="utf-8")
    assert re.search(r"^SetEnv PATH=(\S+)$", conf, re.M).group(1) == re.search(r"^    PATH=(\S+)$", DOCKERFILE, re.M).group(1)
    assert "PasswordAuthentication no" in conf and "Port " not in conf


# ---------------------------------------------------------------- the first process


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A machine in a temporary folder; `said` maps a program to (exit status, output, errors)."""
    said = {"ssh-keygen": (0, "", ""), "nvidia-smi": (0, "NVIDIA GeForce RTX 3090, 591.59, 24576\n", ""),
            boot.PYTHON: (0, '["2.11.0+cu128", "NVIDIA GeForce RTX 3090"]\n', "")}

    def run(command, timeout):
        code, out, err = said[command[0]]
        if command[0] == "ssh-keygen" and code == 0:
            boot.HOST_KEYS.mkdir(exist_ok=True)
            (boot.HOST_KEYS / "ssh_host_ed25519_key").touch()
        return subprocess.CompletedProcess(command, code, out, err)
    for name in ("RUN", "ROOT_SSH", "HOST_KEYS"):
        monkeypatch.setattr(boot, name, tmp_path / name)
    monkeypatch.setattr(boot, "run", run)
    real = boot.Path.mkdir
    monkeypatch.setattr(boot.Path, "mkdir", lambda self, *a, **k: None if self == Path("/run/sshd") else real(self, *a, **k))
    return said


def test_the_owners_key_is_the_only_one(machine):
    assert boot.prepare_ssh(f"  {PUBKEY}\n") == "ok"
    assert (boot.ROOT_SSH / "authorized_keys").read_text(encoding="utf-8") == PUBKEY + "\n"
    other = "ssh-rsa BBBB"
    assert boot.prepare_ssh(other) == "ok"  # (a restart with another key: the old one is out)
    assert (boot.ROOT_SSH / "authorized_keys").read_text(encoding="utf-8") == other + "\n"


@pytest.mark.parametrize("key, said", [("", "not set"), (PUBKEY + "\n" + PUBKEY, "not one"), ("ecdsa-sha2-nistp256 AA", "not one"),
                                       ('command="x" ' + PUBKEY, "not one"), ("-----BEGIN OPENSSH PRIVATE KEY-----", "not one")])
def test_what_is_not_one_public_key_lets_nobody_in(machine, key, said):
    answer = boot.prepare_ssh(key)
    assert said in answer and "RULZ_PUBKEY" in answer and not boot.ROOT_SSH.exists()
    assert "PRIVATE" not in answer  # (a private key put there by mistake is not repeated)


def test_without_host_keys_ssh_is_not_ready(machine):
    machine["ssh-keygen"] = (1, "", "no space left")
    assert "host keys" in boot.prepare_ssh(PUBKEY)


def test_a_good_machine_has_no_problems(machine):
    found = boot.check()
    assert found["problems"] == [] and found["gpus"][0] == {"name": "NVIDIA GeForce RTX 3090", "driver": "591.59",
                                                            "memory_mb": 24576}


def test_an_old_driver_no_gpu_and_no_cuda_are_problems(machine):
    machine["nvidia-smi"] = (0, "RTX 3090, 551.61, 24576\n", "")
    assert "570 or newer" in boot.check()["problems"][0]
    machine["nvidia-smi"], machine[boot.PYTHON] = (127, "", "no such file"), (1, "", "Traceback\nRuntimeError: no driver\n")
    assert boot.check()["problems"] == ["nvidia-smi shows no GPU", "PyTorch cannot use the GPU: RuntimeError: no driver"]


def test_a_boot_replaces_the_last_ones_report_and_becomes_supervisor(machine, monkeypatch):
    seen, started = [], []

    class Ended(Exception):
        pass

    def execv(path, args):
        seen.append(json.loads((boot.RUN / "boot.json").read_text(encoding="ascii")))
        raise Ended
    monkeypatch.setattr(boot.os, "execv", execv)
    monkeypatch.setattr(boot.subprocess, "Popen", lambda command, **k: started.append(command))
    monkeypatch.setenv("RULZ_PUBKEY", PUBKEY)
    for _ in range(2):
        with pytest.raises(Ended):
            boot.main([])
        assert boot.main(["check"]) == 0
        ready = json.loads((boot.RUN / "boot.json").read_text(encoding="ascii"))
        assert ready["state"] == "ready" and ready["boot"] == seen[-1]["boot"] and ready["problems"] == []
    assert [s["state"] for s in seen] == ["starting", "starting"] and seen[0]["boot"] != seen[1]["boot"]
    assert seen[0]["ssh"] == "ok" and re.fullmatch(r"\d+\.\d+\.\d+", seen[0]["version"]) and started[0][-1] == "check"
    text = (boot.RUN / "boot.json").read_text(encoding="ascii")
    assert text.count("\n") == 1 and "AAAAC3" not in text


def test_a_check_that_breaks_still_answers(machine, monkeypatch):
    boot.write({"boot": "x", "ssh": "ok"})
    monkeypatch.setattr(boot, "check", lambda: 1 / 0)
    boot.main(["check"])
    found = json.loads((boot.RUN / "boot.json").read_text(encoding="ascii"))
    assert found["state"] == "ready" and "ZeroDivisionError" in found["problems"][0]


def test_a_program_that_is_missing_or_hangs_is_a_failed_one():
    assert boot.run(["rulz-no-such-program"], 5).returncode == 127
    assert boot.run([sys.executable, "-c", "import time; time.sleep(30)"], 0.5).returncode == 124
