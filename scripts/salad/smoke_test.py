"""Runs the SaladCloud image here, in Docker, and uses it the way the PC does: the same agent, uploads and downloads, over
the image's own sshd. No SaladCloud, no GPU, no cost.

    python scripts/salad/smoke_test.py IMAGE

`docker exec` stands in for SaladCloud's ssh as the pipe. What this cannot show: SaladCloud's ssh itself, the GPU, and a
training step (scripts/salad_trial.py app, paid). Needs docker and the OpenSSH client; standard library only."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP / "scripts" / "vast"))

import rulz_remote as remote  # noqa: E402
import rulz_salad as salad  # noqa: E402

GROUP = "salad:smoke-test"
# (torch from the base image, seen through the venv; the packages install.sh leaves out when one of them fails)
PACKAGES = """
import torch, torchvision, bitsandbytes, cv2, diffusers, insightface, mediapipe, nicegui, onnxruntime, transformers
assert torch.__version__.endswith("+cu128"), torch.__version__
assert torch.__file__.startswith("/usr/local/"), "a second torch was installed: " + torch.__file__
assert "CUDAExecutionProvider" in onnxruntime.get_available_providers(), onnxruntime.get_available_providers()
print("torch", torch.__version__, "torchvision", torchvision.__version__)
"""


def docker(*args: str, timeout: float = 300) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        raise SystemExit(f"docker {args[0]} failed: {(done.stderr or done.stdout).strip()[-800:]}")
    return done.stdout


def wait(what: str, test, seconds: float):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        found = test()
        if found:
            return found
        time.sleep(1)
    raise SystemExit(f"FAILED: {what} (after {seconds:g} s)")


def ok(what: str, good=True) -> None:
    if not good:
        raise SystemExit(f"FAILED: {what}")
    print(f"ok   {what}", flush=True)


def checks(name: str, folder: Path) -> None:
    def boot() -> dict | None:
        done = subprocess.run(["docker", "exec", name, "cat", salad.BOOT_FILE], capture_output=True)
        try:
            return json.loads(done.stdout)
        except ValueError:
            return None

    first = wait("boot.json", boot, 30)
    version = (APP / "pyproject.toml").read_text(encoding="utf-8").split('\nversion = "')[1].split('"')[0]
    ok(f"boots as version {version}", first["version"] == version)
    ready = wait("the machine's check of itself", lambda: (b := boot()) and b["state"] == "ready" and b, 120)
    ok("ssh is ready", ready["ssh"] == "ok")
    ok("a machine without a GPU says so", any("GPU" in p for p in ready["problems"]))

    key = folder / "key"
    # the way in: rulz_salad's own command, with docker exec where SaladCloud's ssh is
    salad.HOME = folder / "home"
    salad.outer_command = lambda *a, **k: ["docker", "exec", "-i", name, *salad.SSHD.split()]
    conn = {"id": GROUP, "route": salad.ROUTE, "host": "-", "port": 1, "allocation": name}
    learned = folder / "learned"  # (what find_connection does at the first contact)
    subprocess.run([*salad.ssh_command(conn, str(key), first=learned), "true"], check=True)
    conn["disk"] = salad.disk_name(learned)
    salad.known_file(conn, "inner").parent.mkdir(parents=True)
    learned.replace(salad.known_file(conn, "inner"))
    machine = remote.Remote(GROUP, str(key), remote.REMOTE_DIR, conn=conn, remember=False)

    done = machine.run("echo out; echo err >&2; exit 7")
    ok("exit status and error output arrive", (done.returncode, done.stdout, done.stderr) == (7, b"out\n", b"err\n"))
    data = bytes(range(256)) * 8192
    ok("bytes come back unchanged", machine.run("cat", data).stdout == data)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(folder / "other")], check=True)
    ok("another key is refused", not remote.reachable(conn, str(folder / "other")))
    done = machine.run("/venv/main/bin/python -", PACKAGES.encode())
    ok("packages: " + (done.stdout or done.stderr[-600:]).decode("utf-8", "replace").strip(), done.returncode == 0)

    def status() -> dict | None:
        found = machine.agent_json("status")
        return found if found["webui_running"] else None
    found = wait("the WebUI is running", status, 90)
    ok("status", found["trainer"]["version"] == version and found["gpus"] == [])
    ok("snapshot", isinstance(machine.agent_json("snapshot"), dict))
    listens = machine.run("cat /proc/net/tcp /proc/net/tcp6").stdout.decode()
    rows = [line.split() for line in listens.splitlines()]
    out = [r[1] for r in rows if len(r) > 3 and r[3] == "0A" and not r[1].startswith("0100007F:")]
    ok(f"nothing listens outside localhost {out or ''}", not out)

    made = folder / "smoke"
    made.mkdir()
    # a real picture without needing Pillow here: a 1x1 PNG
    (made / "a.png").write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154789c63f8cfc000000301010018dd8db0"
        "0000000049454e44ae426082"))
    (made / "a.txt").write_text("a test picture", encoding="utf-8")
    remote.send(machine, [(made, "smoke")], "datasets", hidden=False, staged=True, marks={"smoke": "m1"})
    ok("upload", machine.agent_json("status")["dataset_marks"] == {"smoke": "m1"})

    config = json.dumps({"dataset_dir": "datasets/smoke", "steps": 1}).encode()
    done = machine.agent("start", "--job", "smoke_run", config=config, retry=False)
    said = (done.stdout + done.stderr).decode("utf-8", "replace")
    ok("start: the WebUI's queue took the run", '"id"' in said or print(said))
    log = wait("the run wrote its log", lambda: machine.agent("log", "smoke_run", "--console").stdout.strip(), 120)
    ok(f"log ({len(log)} bytes)")

    output = machine.run("ls output/smoke_run").stdout.split()
    listing = machine.agent_json("files", "smoke_run", "--what", "all")
    ok(f"the run has files {[f['path'] for f in listing['files']][:4]}", bool(listing["files"]) and bool(output))
    ok("their names are safe", not remote.listing_problem(listing["files"], under="smoke_run"))
    names = [f["path"] for f in listing["files"]]
    ok("download", not remote.fetch(machine, listing["base"], names, folder / "runs"))
    sums = machine.run("cd output && sha256sum -- " + " ".join(f"'{n}'" for n in names)).stdout.decode().splitlines()
    here = {n: hashlib.sha256((folder / "runs" / n).read_bytes()).hexdigest() for n in names}
    ok("the downloaded files are the same", {line[66:]: line[:64] for line in sums} == here)

    before = boot()["boot"]
    docker("restart", "-t", "5", name)
    ok("a restart boots again", wait("the restarted container", lambda: (b := boot()) and b["boot"] != before and b, 60))
    ok("and is reached with the same host key", b"rulz-ok" in machine.run("echo rulz-ok").stdout)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    image, name = argv[0], f"rulz-smoke-{uuid.uuid4().hex[:8]}"
    keys = docker("run", "--rm", image, "sh", "-c", "ls /etc/ssh /root/.ssh 2>/dev/null; ls -A datasets models output")
    ok("no keys, models or datasets in the image", not any(w in keys for w in ("ssh_host_", "authorized_keys", ".safet",
                                                                               ".png", ".yaml")))
    with tempfile.TemporaryDirectory(prefix="rulz-smoke-") as made:
        folder = Path(made)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(folder / "key")], check=True)
        pubkey = (folder / "key.pub").read_text(encoding="utf-8").strip()
        docker("run", "-d", "--name", name, "--shm-size", "1g", "-e", f"RULZ_PUBKEY={pubkey}",
               "-e", "HF_HUB_OFFLINE=1", image)  # (the run must fail at its first step, not download a model)
        try:
            checks(name, folder)
        except BaseException:
            print(f"--- the container's last lines\n{docker('logs', '--tail', '60', name)}", file=sys.stderr)
            raise
        finally:
            subprocess.run(["docker", "rm", "-f", "-v", name], capture_output=True)
    print("The image works here.")
    return 0


if __name__ == "__main__":
    os.environ.pop("RULZ_SALAD_KEY", None)
    sys.exit(main(sys.argv[1:]))
