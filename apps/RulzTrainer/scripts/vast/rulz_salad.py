"""The way to a RulzTrainer on SaladCloud (docs/saladcloud-plan.md, phase 2): finds the machine under a container group
that was started by hand, checks who answers there, and builds the ssh command that rulz_remote.py uses.

    python scripts/vast/rulz_remote.py --instance salad:<group name> connect

It only reads: nothing here creates, starts, changes, stops or deletes a group. A running group bills until it is stopped
(its container's end does not stop it).

Needs SALAD_API_KEY, SALAD_ORGANIZATION and SALAD_PROJECT (the last two as in the Portal's address) in the environment, or what
the app's Settings saved in ~/.rulz_salad instead, the public key saved in the Portal under SSH Keys, and the same key as
RULZ_PUBKEY in the group's environment variables.

SaladCloud's own ssh is no normal ssh: a command's exit status is always 1, its errors come in its output, and bytes may
change on the way. It does pass a second ssh through unchanged (the trial of 2026-12-26), so it is only the pipe here:

    ssh -o ProxyCommand="ssh -p PORT root@HOST /usr/sbin/sshd -i" root@<group>

Standard library only. rulz_remote.py imports this file when it needs it; this file never imports rulz_remote (which may be
running as __main__, and would then be there twice)."""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

from rulz_ids import SALAD

BASE = "https://api.salad.com/api/public"
HOME = Path(os.environ.get("RULZ_SALAD_HOME") or Path.home() / ".rulz_salad")
ROUTE = "salad"
BOOT_FILE = "/run/rulz/boot.json"  # written by the image (scripts/salad/boot.py)
SSHD = "/usr/sbin/sshd -i"  # SaladCloud's ssh splits it at the spaces; there is no shell
VARIABLES = ("SALAD_API_KEY", "SALAD_ORGANIZATION", "SALAD_PROJECT")
TIMEOUT = 45  # seconds for one ssh of the look


class SaladError(Exception):
    """No machine, or no safe way in. The message is safe to show: never the API key."""


class Refused(SaladError):
    """A key was refused: waiting does not help, and another machine would refuse it too."""


class Unknown(SaladError):
    """SaladCloud answered that it does not have this (HTTP 404)."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would send the API key along to wherever a redirect points."""

    def redirect_request(self, *args, **kwargs):
        return None


# ---------------------------------------------------------------- the API, reads only


class Api:
    """SaladCloud's REST API. Every call here is a GET, and is tried again when no usable answer came."""

    def __init__(self, key: str, organization: str, project: str, opener=None, sleep=time.sleep):
        self.key, self.sleep = key, sleep
        self.open = opener or urllib.request.build_opener(_NoRedirect).open
        self.org = f"/organizations/{urllib.parse.quote(organization, safe='')}"
        self.groups = f"{self.org}/projects/{urllib.parse.quote(project, safe='')}/containers"

    def get(self, path: str):
        for attempt in range(3):
            request = urllib.request.Request(BASE + path, headers={
                "Salad-Api-Key": self.key, "Accept": "application/json", "User-Agent": "rulz-ai-trainer"})
            try:
                with self.open(request, timeout=30) as reply:
                    data = json.loads(reply.read())
                if not isinstance(data, dict):
                    raise ValueError
                return data
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise Unknown("SaladCloud does not know this group (HTTP 404). Check its name, "
                                     "SALAD_ORGANIZATION and SALAD_PROJECT.") from None
                if e.code in (401, 403):
                    raise Refused(f"SaladCloud refused the API key (HTTP {e.code}).") from None
                said = f"SaladCloud answered HTTP {e.code}"
                if e.code != 429 and e.code < 500:
                    raise SaladError(said + ".") from None
            except (OSError, ValueError, http.client.HTTPException) as e:
                said = f"SaladCloud gave no usable answer ({type(e).__name__})"
            if attempt < 2:
                self.sleep(2 ** attempt)
        raise SaladError(said + ".")

    def group(self, name: str) -> dict:
        return self.get(f"{self.groups}/{name}")

    def instances(self, name: str) -> list[dict]:
        rows = self.get(f"{self.groups}/{name}/instances").get("instances")
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    def gpu_classes(self) -> list[dict]:
        rows = self.get(f"{self.org}/gpu-classes").get("items")
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def account_file(home=None) -> Path:
    """The organization and the project, as the app's Settings save them."""
    return Path(home or HOME) / "account.json"


def key_file(home=None) -> Path:
    """The API key alone, for its owner only (rulztrainer/app/keystores.py writes it)."""
    return Path(home or HOME) / "api_key"


def saved_account(home=None) -> dict:
    try:
        saved = json.loads(account_file(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    saved = dict_of(saved)
    return {k: saved[k] if isinstance(saved.get(k), str) else "" for k in ("organization", "project")}


def save_account(organization: str, project: str, home=None) -> None:
    for name in (organization, project):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", name):
            raise SaladError("The organization and the project are the two names in the address in the Portal: "
                             "portal.salad.com/organizations/<organization>/projects/<project>.")
    path = account_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.name}.{os.getpid()}.new")
    new.write_text(json.dumps({"organization": organization, "project": project}), encoding="utf-8")
    os.replace(new, path)


def known(env=None, home=None) -> dict:
    """{variable: (its value or "", whether the environment gives it)}: each from the environment, else as saved on this PC."""
    env, saved = os.environ if env is None else env, saved_account(home)
    try:
        key = key_file(home).read_text(encoding="utf-8", errors="replace")
    except OSError:
        key = ""
    given = {n: str(env.get(n) or "").strip() for n in VARIABLES}
    return {n: (given[n] or s.strip(), bool(given[n])) for n, s in zip(VARIABLES, (key, saved["organization"], saved["project"]))}


def settings(env=None, home=None) -> list[str]:
    """The API key, the organization and the project."""
    found = {n: value for n, (value, _) in known(env, home).items()}
    missing = [n for n, value in found.items() if not value]
    if missing:
        raise SaladError(f"SaladCloud is not set up on this PC. These are missing: {', '.join(missing)}.")
    return list(found.values())


def make_api(env=None) -> Api:
    return Api(*settings(env))


def mark(place) -> str:
    """Tells an (organization, project) from others without its names: two projects may have a group of the same name."""
    return hashlib.sha256("/".join(place).encode()).hexdigest()[:8]


def dict_of(value) -> dict:
    return value if isinstance(value, dict) else {}


def price_of(group: dict, classes: list[dict]) -> tuple[str, float | None]:
    """(GPU names, dollars per hour) of a group: the highest price when it allows several GPU classes."""
    container = dict_of(group.get("container"))
    wanted = dict_of(container.get("resources")).get("gpu_classes") or []
    priority = group.get("priority") or container.get("priority")
    names, prices = [], []
    for gpu in classes:
        if gpu.get("id") not in wanted:
            continue
        names.append(str(gpu.get("name")))
        for row in gpu.get("prices") or []:
            if dict_of(row).get("priority") == priority:
                try:
                    prices.append(Decimal(str(row.get("price")).strip().lstrip("$")))
                except InvalidOperation:
                    pass
    good = [p for p in prices if p.is_finite() and p > 0]
    return " or ".join(names), float(max(good)) if good and len(good) == len(wanted) else None


# ---------------------------------------------------------------- who answers there


def key_prints(known: str) -> list[set[str]]:
    """For each key in a known_hosts text, every usual way to write its fingerprint, as plain_print gives it."""
    found = []
    for line in known.splitlines():
        parts = line.split()
        if len(parts) < 3 or line.startswith("#"):
            continue
        try:
            blob = base64.b64decode(parts[2], validate=True)
        except ValueError:
            continue
        sha, md5 = hashlib.sha256(blob), hashlib.md5(blob, usedforsecurity=False)
        found.append({plain_print(t) for t in (base64.b64encode(sha.digest()).decode(), sha.hexdigest(),
                                               md5.hexdigest(), parts[2])})
    return found


def plain_print(text: str) -> str:
    """A fingerprint without its label, padding and colons. (The API does not say which form it gives.) Only hex ignores
    upper and lower case."""
    words = [w for w in text.split() if not w.isdigit() and not w.startswith(("ssh-", "ecdsa-", "("))]
    text = re.sub(r"^(SHA256|MD5):", "", words[0] if words else "", flags=re.I).rstrip("=")
    bare = text.replace(":", "")
    return bare.lower() if re.fullmatch(r"[0-9a-fA-F]{32}|[0-9a-fA-F]{64}", bare) else text


def short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def known_file(conn: dict, which: str) -> Path:
    """The host key of SaladCloud's ssh to this instance ("outer"), or of the machine's own sshd ("inner")."""
    of = short(conn["allocation"]) if which == "outer" else conn["disk"]
    return HOME / "known_hosts" / f"{SALAD.name(conn['id'])}_{of}_{which}"


def disk_name(known: Path) -> str:
    """Which disk this is, from the host key that ssh saw there: the image makes it at the first boot on a disk, so a
    restart keeps it, and another machine or a new disk has another one. "" without a key."""
    try:
        lines = known.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    keys = sorted(parts[2] for parts in map(str.split, lines) if len(parts) >= 3 and not parts[0].startswith("#"))
    return short(" ".join(keys)) if keys else ""


def known_option(path: Path) -> str:
    text = path.as_posix()  # (ssh reads an unquoted space as two files)
    return f'UserKnownHostsFile="{text}"' if " " in text else f"UserKnownHostsFile={text}"


# ---------------------------------------------------------------- ssh


def _ssh() -> str:
    return shutil.which("ssh") or "ssh"


def _key(key: str | None) -> list[str]:
    key = key or os.environ.get("RULZ_SALAD_KEY")
    return ["-i", Path(key).as_posix()] if key else []


def outer_command(conn: dict, key: str | None, command: str, known: Path, checking: str) -> list[str]:
    """SaladCloud's own ssh, for one program without a shell."""
    return [_ssh(), "-p", str(conn["port"]), *_key(key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "LogLevel=ERROR", "-o", f"StrictHostKeyChecking={checking}", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4", "-o", known_option(known), f"root@{conn['host']}", command]


def ssh_command(conn: dict, key: str | None = None, batch: bool = True, first: Path | None = None) -> list[str]:
    """A real sshd (-i: one connection on stdin and stdout) with SaladCloud's ssh as the pipe. The outer host key is the one
    find_connection compared with the API's; the inner one was learned through that connection (into `first`). So a
    command can never end up on another disk than the one it was meant for."""
    inner = [a.replace('"', '\\"') for a in outer_command(conn, key, SSHD, known_file(conn, "outer"), "yes")]
    proxy = " ".join(f'"{a}"' for a in inner).replace("%", "%%")
    cmd = [_ssh(), *_key(key), "-o", "HostKeyAlgorithms=ssh-ed25519",  # (one kind of key, always: it names the disk)
           "-o", "ConnectTimeout=30", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30",
           "-o", "ServerAliveCountMax=4", "-o", f"StrictHostKeyChecking={'accept-new' if first else 'yes'}",
           "-o", known_option(first or known_file(conn, "inner")), "-o", f"ProxyCommand={proxy}"]
    return cmd + (["-o", "BatchMode=yes"] if batch else []) + [f"root@{SALAD.name(conn['id'])}"]


def run_with_files(command: list[str], data: bytes | None = None, timeout: float | None = None):
    """subprocess.run with files where it has pipes. After a timeout only the outer ssh is ended; on Windows the one in
    its ProxyCommand may live on and hold a pipe open, and subprocess would wait for that without a limit."""
    with tempfile.TemporaryFile() as given, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        given.write(data or b"")
        given.seek(0)
        code = subprocess.run(command, stdin=given, stdout=out, stderr=err, timeout=timeout).returncode
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(command, code, out.read(), err.read())


def look(command: list[str], run) -> tuple[bytes, bytes]:
    try:
        done = run(command, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        raise SaladError("The machine did not answer over ssh in time: it may still be starting.") from None
    except OSError as e:
        raise SaladError(f"ssh could not be started ({type(e).__name__}). Is the OpenSSH client installed?") from None
    return done.stdout, done.stderr


def read_boot(out: bytes, err: bytes) -> dict:
    """The image's boot.json from an answer of SaladCloud's ssh (its exit status and its two outputs mean nothing)."""
    if b"Permission denied" in out + err:
        raise Refused("SaladCloud refused your ssh key. Save its public part in the Portal under SSH Keys (Ed25519 or "
                      "RSA, one per user), or name the right key with --key.")
    found = re.search(rb"\{.*\}", out, re.S)
    try:
        boot = json.loads(found.group()) if found else None
    except ValueError:
        boot = None
    if not isinstance(boot, dict) or "ssh" not in boot:
        raise SaladError("The machine runs, but RulZ AI Trainer's image does not answer on it yet: it may still be starting. "
                         "If this stays, check that the group uses the image rulz-trainer-salad.")
    return boot


def running_row(group: dict, rows: list[dict], name: str) -> dict:
    """The one running instance with an ssh address."""
    status = str(dict_of(group.get("current_state")).get("status"))
    running = [r for r in rows if r.get("state") == "running"]
    if not running:
        states = ", ".join(str(r.get("state")) for r in rows) or "no machine"
        raise SaladError(f"Group {name} is {status} ({states}). Start it in the Portal, or wait until its machine runs.")
    if len(running) > 1:
        raise SaladError(f"Group {name} has {len(running)} machines. Set it to one replica: a run lives on one machine.")
    row = running[0]
    host, port = str(row.get("ssh_ip") or ""), row.get("ssh_port")
    if not host or not port or not row.get("id"):
        raise SaladError(f"Group {name} runs, but SaladCloud gives no ssh address for it yet.")
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", host) or host.startswith("-") or not str(port).isdigit():
        raise SaladError(f"SaladCloud gave an ssh address for {name} that this tool cannot use.")
    return row


def find_connection(wanted: str, key: str | None, api: Api | None = None, run=run_with_files) -> dict:
    """The connection to the machine under the group `wanted` (salad:<name>), checked from end to end."""
    try:
        name = SALAD.name(wanted)
    except ValueError as e:
        raise SaladError(str(e)) from None
    api = api or make_api()
    group = api.group(name)
    row = running_row(group, api.instances(name), name)
    conn = {"id": wanted, "route": ROUTE, "host": str(row["ssh_ip"]), "port": int(row["ssh_port"]),
            "allocation": str(row["id"])}
    want = plain_print(str(row.get("ssh_host_key_fingerprint") or ""))
    if not want:
        raise SaladError(f"SaladCloud gives no host key fingerprint for {name} yet, so nobody can tell who answers there. "
                         "Try again in a minute.")
    # First contact with a file of its own: ssh notes the key it saw, and only the key the API names is kept. Nothing
    # secret is sent before that (a public key login gives nothing away).
    kept = known_file(conn, "outer")
    kept.parent.mkdir(parents=True, exist_ok=True)
    first = kept.with_name(f"{kept.name}.{os.getpid()}.new")
    try:
        first.unlink(missing_ok=True)
        out, err = look(outer_command(conn, key, f"cat {BOOT_FILE}", first, "accept-new"), run)
        seen = key_prints(first.read_text(encoding="utf-8", errors="replace") if first.is_file() else "")
        if not seen:
            read_boot(out, err)  # (a refused key says so)
            raise SaladError("ssh did not reach the machine: it may still be starting.")
        if not all(want in prints for prints in seen):
            raise SaladError(f"The host key of {name} is not the one SaladCloud names. Somebody else may be answering: "
                             "nothing was sent. If this stays, restart the machine in the Portal and tell SaladCloud.")
        os.replace(first, kept)
    finally:
        first.unlink(missing_ok=True)
    boot = read_boot(out, err)
    if boot["ssh"] != "ok":
        raise SaladError(f"The machine is up, but its ssh is not: {str(boot['ssh'])[:300]}.")
    try:
        out, err = look(ssh_command(conn, key, first=first) + ["echo rulz-ok"], run)
        conn["disk"] = disk_name(first)
        if b"rulz-ok" not in out or not conn["disk"]:
            denied = b"Permission denied" in err
            why = "it refused the key. RULZ_PUBKEY in the group must be the public part of the key you use" \
                if denied else (err.decode("utf-8", "replace").strip()[-200:] or "no answer")
            raise (Refused if denied else SaladError)(f"The machine's own ssh did not let this PC in: {why}.")
        os.replace(first, known_file(conn, "inner"))
    finally:
        first.unlink(missing_ok=True)
    try:
        conn["gpu"], conn["dollars_per_hour"] = price_of(group, api.gpu_classes())
    except SaladError:  # (only shown)
        conn["gpu"], conn["dollars_per_hour"] = "", None
    problems = boot.get("problems")
    conn["problems"] = [str(p)[:300] for p in problems] if isinstance(problems, list) else []
    conn["checked"] = boot.get("state") == "ready"  # False: the machine is still looking at itself
    return conn


# ---------------------------------------------------------------- what is kept here


def connection_file(wanted: str) -> Path:
    return HOME / f"connection_{SALAD.name(wanted)}.json"


def saved_connection(wanted: str) -> dict | None:
    """The last connection to this group. Never in rulz_remote's own connection.json: an older version reads that."""
    try:
        conn = json.loads(connection_file(wanted).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    good = isinstance(conn, dict) and conn.get("id") == wanted and conn.get("route") == ROUTE \
        and all(conn.get(k) for k in ("host", "port", "allocation", "disk"))
    return conn if good and all(known_file(conn, which).is_file() for which in ("outer", "inner")) else None


def save_connection(conn: dict) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    path = connection_file(conn["id"])
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(conn, indent=1), encoding="utf-8")
    os.replace(part, path)


def runs_folder(conn: dict) -> Path:
    """Where `pull` puts the runs of this disk. After a move the same job name is another run: it must not overwrite what
    came from the old one, which exists nowhere else."""
    return HOME / "runs" / SALAD.name(conn["id"]) / conn["disk"]
