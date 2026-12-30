"""The first process of the SaladCloud image (Dockerfile.salad): prepares ssh, starts the check of this machine beside it,
and becomes supervisor, which runs the WebUI. Standard library only: it runs in the system's Python.

The PC reads boot.json through SaladCloud's own ssh (`cat /run/rulz/boot.json`), which starts no shell and may change line
ends, so it is one line of ASCII:

    {"boot": "<another one at every boot>", "state": "starting" | "ready", "ssh": "ok" | "<what is wrong>",
     "version": ..., "problems": [...], "gpus": [...], "cuda": ..., "disk_free_gb": ..., "ram_gb": ..., "shm_gb": ...}

ssh works from "starting" on. "ready" means that the check is over, not that this machine is good: `problems` says why it is
not. It asks for no other machine by itself: every try bills, the limit on tries cannot live on a disk that goes with
the machine, and SaladCloud warns against containers that reject machine after machine. The PC decides."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
RUN = Path("/run/rulz")
ROOT_SSH = Path("/root/.ssh")
HOST_KEYS = Path("/etc/ssh")
SUPERVISOR = ["/usr/bin/supervisord", "-n", "-c", "/etc/supervisor/supervisord.conf"]
PYTHON = "/venv/main/bin/python"
MIN_DRIVER = 570  # the oldest that runs CUDA 12.8
KEY = re.compile(r"ssh-(ed25519|rsa) [A-Za-z0-9+/]+={0,3}( [^\r\n]*)?")
CUDA_TEST = ("import json, torch\nx = torch.ones(64, 64, device='cuda')\nassert float((x @ x).sum()) == 64 ** 3\n"
             "print(json.dumps([torch.__version__, torch.cuda.get_device_name(0)]))\n")


def write(report: dict) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    part = RUN / "boot.part"
    part.write_text(json.dumps(report) + "\n", encoding="ascii")
    os.replace(part, RUN / "boot.json")


def run(command: list[str], timeout: float) -> subprocess.CompletedProcess:
    """The command's result; a failed one when it cannot run or hangs."""
    try:
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, 124, "", f"no answer in {timeout:g} s")
    except OSError as e:
        return subprocess.CompletedProcess(command, 127, "", f"{type(e).__name__}: {e.strerror}")


def prepare_ssh(pubkey: str) -> str:
    """The owner's key and this machine's own host keys (never in the public image). "ok", or what is wrong."""
    Path("/run/sshd").mkdir(parents=True, exist_ok=True)
    made = run(["ssh-keygen", "-A"], 60)  # (makes only those that are missing: a restart keeps them)
    if made.returncode != 0 or not any(HOST_KEYS.glob("ssh_host_*_key")):
        return "the ssh host keys could not be made"
    pubkey = pubkey.strip()
    if not pubkey:
        return "RULZ_PUBKEY is not set: put your public ssh key in the group's environment variables"
    if not KEY.fullmatch(pubkey):
        return "RULZ_PUBKEY is not one Ed25519 or RSA public key (the text of the .pub file, on one line)"
    ROOT_SSH.mkdir(mode=0o700, parents=True, exist_ok=True)
    ROOT_SSH.chmod(0o700)
    keys = ROOT_SSH / "authorized_keys"
    keys.write_text(pubkey + "\n", encoding="utf-8")
    keys.chmod(0o600)
    return "ok"


def version() -> str:
    try:
        text = (APP / "rulztrainer" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return ""
    found = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    return found.group(1) if found else ""


def memory_gb() -> float | None:
    """The machine's memory, or the container's own limit when that is lower."""
    sizes = []
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemTotal:"):
                sizes.append(int(line.split()[1]) * 1024)
        sizes.append(int(Path("/sys/fs/cgroup/memory.max").read_text(encoding="ascii")))
    except (OSError, ValueError, IndexError):  # ("max": no limit)
        pass
    return round(min(sizes) / 1024 ** 3, 1) if sizes else None


def check() -> dict:
    """What this machine is, and in `problems` why the trainer cannot run on it."""
    problems, gpus = [], []
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"], 60)
    for row in smi.stdout.splitlines() if smi.returncode == 0 else []:
        cells = [c.strip() for c in row.split(",")]
        if len(cells) == 3:
            gpus.append({"name": cells[0], "driver": cells[1],
                         "memory_mb": int(cells[2]) if cells[2].isdigit() else None})
    if not gpus:
        problems.append("nvidia-smi shows no GPU")
    for gpu in gpus[:1]:
        major = gpu["driver"].split(".")[0]
        if major.isdigit() and int(major) < MIN_DRIVER:
            problems.append(f"the NVIDIA driver is {gpu['driver']}; CUDA 12.8 needs {MIN_DRIVER} or newer")
    cuda = run([PYTHON, "-c", CUDA_TEST], 300)
    if cuda.returncode != 0:
        said = (cuda.stderr.strip().splitlines() or ["no reason given"])[-1]
        problems.append(f"PyTorch cannot use the GPU: {said[:200]}")

    def size(path: str, what: str) -> float | None:
        try:
            return round(getattr(shutil.disk_usage(path), what) / 1024 ** 3, 1)
        except OSError:
            return None
    return {"problems": problems, "gpus": gpus, "cuda": cuda.stdout.strip()[:200] if cuda.returncode == 0 else None,
            "disk_free_gb": size("/", "free"), "ram_gb": memory_gb(), "shm_gb": size("/dev/shm", "total")}


def main(argv: list[str]) -> int:
    if argv[:1] == ["check"]:
        report = json.loads((RUN / "boot.json").read_text(encoding="ascii"))
        try:
            found = check()
        except Exception as e:  # noqa: BLE001  (the PC waits for an answer)
            found = {"problems": [f"the check of this machine failed: {type(e).__name__}"]}
        write({**report, **found, "state": "ready"})
        return 0
    report = {"boot": str(uuid.uuid4()), "state": "starting", "ssh": "not ready", "version": version(), "problems": []}
    write(report)  # first: the last boot's must not be read as this one's
    try:
        report["ssh"] = prepare_ssh(os.environ.get("RULZ_PUBKEY", ""))
    except OSError as e:
        report["ssh"] = f"ssh could not be prepared: {type(e).__name__}"
    write(report)
    print(f"RulZ AI Trainer {report['version']}: ssh {report['ssh']}", flush=True)
    subprocess.Popen([sys.executable, __file__, "check"], stdin=subprocess.DEVNULL)  # (supervisor reaps it)
    os.execv(SUPERVISOR[0], SUPERVISOR)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
