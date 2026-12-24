# Copied from rulztrainer 4.12.2 apps/RulzTrainer/scripts/vast/rulz_remote.py
# Adapted for RulZ Music Trainer: names from music_identity, MT recognition only, .rulz_stems travel, no LoRA tests
#!/usr/bin/env python3
"""Reach a RulZ Music Trainer on a vast.ai instance from this computer: read its runs and logs, fetch their files,
start and stop runs. For a person at a terminal and for an AI assistant with a shell alike.
(MT: the examples below are RT's; the probes command, LoRA tests and --what probes/maps/loras/best are RT's only.)

    python scripts/vast/rulz_remote.py connect              # find the running instance, test ssh, remember it
    python scripts/vast/rulz_remote.py status               # GPU, disk, the running job, the queue
    python scripts/vast/rulz_remote.py jobs                 # every run on the instance
    python scripts/vast/rulz_remote.py log my_lora -n 200   # also: --console, --grep REGEX
    python scripts/vast/rulz_remote.py probes my_lora       # the likeness probes as a table of scores
    python scripts/vast/rulz_remote.py pull my_lora --what logs --what probes
    python scripts/vast/rulz_remote.py start --job test1 --from my_lora --set steps=300 --dry-run
    python scripts/vast/rulz_remote.py wait test1           # blocks until the run ends
    python scripts/vast/rulz_remote.py ssh -- nvidia-smi    # any command in the install folder
    python scripts/vast/rulz_remote.py update --check       # the newest RulzTrainer; update installs it, restarts the WebUI

Needs: ssh on PATH, and the vastai CLI with an API key to find the instance (`vastai set api-key <key>`). Your account's
ssh key reaches every instance rented after it was added; connect --attach-key adds it to one rented before. The
standard library is enough here: the instance's side is rulz_agent.py, sent over ssh on every call, so nothing is
installed there and the instance's checkout may be of any age.

Reads change nothing on the instance. start queues a run in the WebUI's queue, so it shows on the Monitor, and stop
is the WebUI's Stop; update replaces the install's code with the newest release's and restarts the WebUI. This tool
never rents, stops or destroys an instance.

Exit status: 0 fine, 1 refused or the run failed, 2 wait timed out, 3 the instance can't be reached."""
from __future__ import annotations

import argparse
import base64
import errno
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
if str(HERE) not in sys.path:  # MT: music_identity sits beside this file
    sys.path.insert(0, str(HERE))
import music_identity  # noqa: E402  # MT: every MT name (state folder, install folder, labels, recognition)

STATE = music_identity.state_home()  # MT: ~/.rulz_music_vast (RULZMUSIC_VAST_HOME), never RT's ~/.rulz_vast
CONNECTION = STATE / "connection.json"
PULLS = STATE / "runs"  # outside the checkout: pulled runs outlive a branch or a worktree


def pulls_root() -> Path:
    """Where downloads go now: the folder chosen on the WebUI's Fleet page (settings.pulls_dir in the fleet's
    state.json), else PULLS. Read at each call, so the CLI and a running daemon follow a change."""
    try:
        chosen = json.loads((STATE / "fleet" / "state.json").read_text(encoding="utf-8"))["settings"]["pulls_dir"]
    except (OSError, ValueError, KeyError, TypeError):
        chosen = None
    return Path(chosen) if isinstance(chosen, str) and chosen else PULLS

REMOTE_DIR = music_identity.REMOTE_DIR  # MT: /workspace/RulzMusicTrainer
PYTHON = '"$(test -x /venv/main/bin/python && echo /venv/main/bin/python || echo python3)"'
AGENT_COMMANDS = {"status", "jobs", "job", "log", "probes", "config", "start", "stop", "queue", "snapshot",
                  "record", "update", "webui", "file-state", "file-done", "file-fetch",
                  "fetch-state", "watchdog"}  # rulz_agent.py's  # MT: removed test-status, test-stop (LoRA tests)
CONFIG_SLOT = b'SENT_CONFIG = ""'  # the line of rulz_agent.py that takes a local config
SSH_FAILED = 255  # ssh's own exit status: it could not connect, or the connection dropped
TIMED_OUT = 124  # the exit status Remote.run reports for a call that got no answer in its timeout (as timeout(1))
SHORT_CALL_TIMEOUT = 120  # seconds for a snapshot, status or stop: ssh alive but hung must not wait for ever
SHORT_COMMANDS = {"status", "jobs", "job", "log", "probes", "config", "stop", "queue", "snapshot", "record", "webui",
                  "files", "poll", "file-state", "file-fetch", "fetch-state",
                  "watchdog"}  # agent commands that only read or touch a file (file-done hashes: no limit)  # MT: no test-*
SYNC_PATHS = ("rulzmusic", "scripts", "requirements.txt")  # what a run needs of the code  # MT: MT's package
VASTAI_TIMEOUT = 120  # seconds for one vastai CLI call: a hung API request must not hold up every look after it
UPLOAD_MARK = ".rulz_upload"  # in a dataset sent by rulz_fleet.py: dataset_digest() of what was sent
# MT: a dataset's stems folder travels (its *.flac and *.stems.json only); every other hidden file or folder stays here
STEMS_DIR = ".rulz_stems"  # rulzmusic.prep.stems.STEMS_DIR (music_plan.STEMS_DIR)
PREP_DIR = ".rulz_prep"  # rulzmusic.prep.store.STORE_DIR: only the lyric timings in it travel (section crops read them)
TIMING_SUFFIX = ".timing.json"  # rulzmusic.prep.timing.SUFFIX
ENV_INSTANCE = "RULZMUSIC_VAST_INSTANCE"  # MT: RT's RULZ_VAST_INSTANCE / RULZ_VAST_DIR would aim at RT's instance
ENV_DIR = "RULZMUSIC_VAST_DIR"
ENV_KEY = music_identity.VAST_KEY_ENV  # MT: RULZMUSIC_VAST_KEY, the same variable rulz_market reads


def stems_file(name: str) -> bool:
    """MT: a file inside a dataset's .rulz_stems that travels with it (music_plan._travels_in_stems)."""
    return name.endswith(".flac") or name.endswith(".stems.json")


def travels(rel_parts, is_dir: bool = False) -> bool:
    """MT: whether a path below a sent dataset (its parts, the dataset's own name left out) goes with it: nothing hidden,
    except the dataset's own .rulz_stems folder (directly inside it), its subfolders, and the stems in them (*.flac,
    *.stems.json), and the lyric timings (*.timing.json) directly in its .rulz_prep. The same set as music_plan._inventory counts, and one rule for send(hidden=False) and
    dataset_digest, so a digest never differs from what was sent. .rulz_cache, the rest of .rulz_prep and .rulz_dataset.json
    stay."""
    parts = [p for p in rel_parts if p not in ("", ".")]
    if not parts:
        return True
    if parts[0] == STEMS_DIR:
        return is_dir or (len(parts) >= 2 and stems_file(parts[-1]))
    if parts[0] == PREP_DIR:
        return len(parts) == 1 if is_dir else len(parts) == 2 and parts[1].endswith(TIMING_SUFFIX)
    return not any(p.startswith(".") for p in parts)


def safe_relative(rel) -> bool:
    """MT: copied from rulzmusic/webui/jobs.py safe_relative (not imported: the scripts stay standard library only).
    True when `rel` (a path the instance named) is a plain relative path that stays inside its folder, judged from the
    text alone: no drive, no root, no UNC share and no `..`. Run before any file system call: on Windows even an
    exists() on a UNC path contacts that server."""
    text = str(rel)
    if not text or text.startswith(("\\\\", "//")):
        return False
    pure = PureWindowsPath(text)
    if pure.drive or pure.root or PurePosixPath(text.replace("\\", "/")).is_absolute() or ".." in pure.parts:
        return False
    return all(windows_safe_part(p) for p in pure.parts)  # MT: 0.9.0 review (alternate data streams, devices)


# MT: 0.9.0 review, the same rule as rulzmusic/webui/jobs.py windows_safe_part: a colon in a part is a Windows
# alternate data stream (run/status.json:x writes a hidden stream of status.json), a device name opens a device
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
                   *(f"LPT{i}" for i in range(1, 10)), "COM\u00b9", "COM\u00b2", "COM\u00b3", "LPT\u00b9", "LPT\u00b2",
                   "LPT\u00b3"}


def windows_safe_part(part: str) -> bool:
    """MT: a path part Windows treats as a plain name: no colon, no control character, not a device name (any
    extension, any case), not ending in a dot or a space."""
    if not part or part == ".":
        return part == "."
    if ":" in part or any(ord(c) < 32 for c in part) or part[-1] in ". ":
        return False
    return part.split(".", 1)[0].strip().upper() not in WINDOWS_DEVICES


def listing_problem(files, under: str | None = None) -> str:
    """MT: why a `files` listing from the instance can't be used ("" when it can): a path that is not a plain relative
    one (safe_relative, no line break), or with `under`, one whose first part is not that job folder (a listing that
    names another run's folder would write into that local run). Checked before anything here is touched."""
    if not isinstance(files, list):
        return "the instance sent a file list this tool could not read"
    for entry in files:
        name = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(name, str) or "\n" in name or "\r" in name or "\0" in name or not safe_relative(name):
            return f"the instance named a file outside the run folder: {str(name)[:120]!r}"
        if under is not None and PurePosixPath(name.replace("\\", "/")).parts[:1] != (under,):
            return f"the instance named a file outside the run folder: {name[:120]!r}"
        if not isinstance(entry.get("size"), int) or isinstance(entry.get("size"), bool):
            return f"the instance sent a file list this tool could not read ({name[:120]!r})"
    return ""


class Unreachable(Exception):
    """No instance, or no way in."""


# ---------------------------------------------------------------- finding the instance


def vastai(*args: str) -> str:
    exe = shutil.which("vastai")
    if exe is None:
        raise Unreachable("The vastai CLI is not installed: pip install vastai && vastai set api-key <your key>")
    try:
        # stdin closed: the CLI reads an open stdin to its end before it does anything, so under a parent whose
        # stdin is a pipe that stays open (the render helper's) every call hung until the timeout
        done = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=VASTAI_TIMEOUT, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise Unreachable(f"vastai {args[0]} did not answer in {VASTAI_TIMEOUT} s") from e
    if done.returncode != 0:
        raise Unreachable(f"vastai {args[0]} failed: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout


def _rest_instances() -> list[dict] | None:
    """The account's instances through vast.ai's REST list (every page), in the CLI's shape, when an API key is
    there; None when there is no key or the list could not be read, so that the CLI is tried. rulz_market is
    imported here, not at the top: it must stay free of any import of this module's callers."""
    here = str(HERE)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import rulz_market
        if not rulz_market.api_key():
            return None
        return rulz_market.remote_instances()
    except Exception:  # noqa: BLE001  (no key, no network, an unreadable page: the CLI is the way back)
        return None


def list_instances() -> list[dict]:
    """Every instance of the account: the REST list when an API key is there, else `vastai show instances`."""
    listed = _rest_instances()
    if listed is not None:
        return listed
    try:
        data = json.loads(vastai("show", "instances", "--raw"))
    except ValueError:
        raise Unreachable("vastai sent an instance list this tool could not read.") from None
    rows = data.get("instances") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise Unreachable("vastai sent an instance list this tool could not read.")
    return rows


def is_music(inst: dict) -> bool:
    """MT: an instance set up for RulZ Music Trainer (music_identity.is_music_marks: our label, a RULZMUSIC_ env name,
    or provision_music.sh in its onstart / image). Replaces RT's is_rulztrainer, whose marks are never ours."""
    return music_identity.is_music_marks(inst.get("extra_env"), str(inst.get("image_uuid") or ""),
                                         str(inst.get("label") or ""), str(inst.get("onstart") or ""))


# MT: removed is_rulztrainer and RT's is_music_trainer exclusion: MT recognises its own instances only (is_music)


def pick_instance(instances: list[dict], wanted: int | None = None) -> dict:
    """The instance to use: the one named, else the only running RulZ Music Trainer instance (MT: never an instance
    this app does not recognise, not even as the only one running)."""
    if wanted is not None:
        for inst in instances:
            if inst.get("id") == wanted:
                if inst.get("actual_status") != "running":
                    raise Unreachable(f"Instance {wanted} is {inst.get('actual_status')!r}, not running.")
                return inst
        raise Unreachable(f"No instance {wanted} on this account.")
    running = [i for i in instances if i.get("actual_status") == "running"]
    if not running:
        states = ", ".join(f"{i.get('id')}: {i.get('actual_status')}" for i in instances) or "none rented"
        raise Unreachable(f"No running instance ({states}).")
    pool = [i for i in running if is_music(i)]  # MT: no fallback to an instance that is not ours
    if not pool:
        states = ", ".join(f"{i.get('id')}: {i.get('actual_status')}" for i in instances)
        raise Unreachable(f"No running {music_identity.APP} instance ({states}): name one with --instance.")
    if len(pool) > 1:
        listing = ", ".join(f"{i.get('id')} ({i.get('gpu_name')})" for i in pool)
        raise Unreachable(f"Several instances are running, pick one with --instance: {listing}")
    return pool[0]


def routes(inst: dict) -> list[dict]:
    """The ways in, best first: the instance's direct port, then vast's ssh proxy (which is not always up)."""
    found = []
    ports = (inst.get("ports") or {}).get("22/tcp") or []
    if inst.get("public_ipaddr") and ports:
        found.append({"route": "direct", "host": inst["public_ipaddr"].strip(), "port": int(ports[0]["HostPort"])})
    if inst.get("ssh_host") and inst.get("ssh_port"):
        found.append({"route": "proxy", "host": inst["ssh_host"], "port": int(inst["ssh_port"])})
    return found


# ---------------------------------------------------------------- ssh


def ssh_command(conn: dict, key: str | None = None, batch: bool = True) -> list[str]:
    """ssh with this tool's options. Each rental gets its own known-hosts file: vast hands the same host and port to
    new rentals with new host keys, and that must not read as an attack on the next one (or be ignored on this one)."""
    STATE.mkdir(parents=True, exist_ok=True)
    known = (STATE / f"known_hosts_{conn['id']}").as_posix()
    cmd = ["ssh", "-p", str(conn["port"]), "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
           "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR", "-o", "StrictHostKeyChecking=accept-new",
           "-o", f"UserKnownHostsFile={known}"]
    if batch:
        cmd += ["-o", "BatchMode=yes"]
    if key or os.environ.get(ENV_KEY):  # MT: RULZMUSIC_VAST_KEY
        cmd += ["-i", key or os.environ[ENV_KEY]]
    return cmd + [f"root@{conn['host']}"]


def reachable(conn: dict, key: str | None) -> bool:
    try:
        done = subprocess.run(ssh_command(conn, key) + ["echo rulz-ok"], capture_output=True, text=True, timeout=30,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0 and "rulz-ok" in done.stdout


def find_connection(wanted: int | None, key: str | None, remember: bool = True) -> dict:
    """Ask vast for the instance, try its routes, remember the one that works (remember=False only returns it:
    rulz_fleet.py keeps a route per instance of its own)."""
    inst = pick_instance(list_instances(), wanted)
    tried = routes(inst)
    if not tried:
        raise Unreachable(f"Instance {inst['id']} reports no ssh address yet: it may still be starting.")
    for route in tried:
        conn = {"id": inst["id"], "gpu": inst.get("gpu_name"), "dollars_per_hour": inst.get("dph_total"), **route}
        if reachable(conn, key):
            if remember:
                STATE.mkdir(parents=True, exist_ok=True)
                CONNECTION.write_text(json.dumps(conn, indent=1), encoding="utf-8")
            return conn
    raise Unreachable(f"Instance {inst['id']} refused ssh on {', '.join(r['route'] for r in tried)}. If it was rented "
                      "before your ssh key was added, run connect --attach-key; a new instance needs a minute first.")


def saved_connection(wanted: int | None) -> dict | None:
    try:
        conn = json.loads(CONNECTION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return conn if wanted in (None, conn.get("id")) else None


def agent_program(config: bytes | None = None) -> bytes:
    """rulz_agent.py as it is piped to the instance, a local config written into it. A config can't go on the command
    line: Git for Windows' ssh cuts a command at about 8190 characters, with no error and exit status 0."""
    source = (HERE / "rulz_agent.py").read_bytes()
    if config is None:
        return source
    return source.replace(CONFIG_SLOT, b'SENT_CONFIG = "' + base64.b64encode(config) + b'"', 1)


class Remote:
    """One instance over ssh. The route is remembered between calls, so a call costs one ssh connection and no vast
    API request; when the instance has gone or moved, the first failure looks it up again."""

    def __init__(self, instance: int | None, key: str | None, folder: str, conn: dict | None = None,
                 remember: bool = True):
        self.instance, self.key, self.folder, self.remember = instance, key, folder, remember
        self.conn = conn or (saved_connection(instance) if remember else None) \
            or find_connection(instance, key, remember)

    def command(self, shell: str, in_folder: bool = True) -> list[str]:
        return ssh_command(self.conn, self.key) + [f"cd {shlex.quote(self.folder)} && {shell}" if in_folder else shell]

    def run(self, shell: str, data: bytes | None = None, in_folder: bool = True,
            retry: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
        """The command over ssh. When ssh fails, the route is looked up again and the command runs once more, unless
        retry=False: a connection that dropped part way may have left the command running there (an update).
        timeout (seconds) is for short calls: an ssh that is alive but hung would otherwise wait for ever. When it
        runs out, the result is a failed one (exit 124, a message on stderr) that callers treat like any failure."""
        def once() -> subprocess.CompletedProcess:
            try:
                return subprocess.run(self.command(shell, in_folder), input=data, capture_output=True,
                                      stdin=subprocess.DEVNULL if data is None else None, timeout=timeout)
            except subprocess.TimeoutExpired:
                return subprocess.CompletedProcess(self.command(shell, in_folder), TIMED_OUT, b"",
                                                   f"ssh gave no answer within {timeout:g} s".encode())

        done = once()
        if done.returncode == SSH_FAILED and retry:
            self.conn = find_connection(self.instance, self.key, self.remember)
            done = once()
        return done

    def agent(self, *args: str, config: bytes | None = None, retry: bool = True,
              timeout: float | None | str = "auto") -> subprocess.CompletedProcess:
        """rulz_agent.py on the instance: piped in, so it is always this one. timeout="auto": the short reads and
        stop get SHORT_CALL_TIMEOUT; start and update (which may run a while) and unknown commands get none."""
        if timeout == "auto":
            timeout = SHORT_CALL_TIMEOUT if args and args[0] in SHORT_COMMANDS else None
        return self.run(f"{PYTHON} - {shlex.join(args)}", agent_program(config), retry=retry, timeout=timeout)

    def agent_json(self, *args: str):
        done = self.agent(*args)
        if done.returncode != 0:
            raise SystemExit(done.stderr.decode("utf-8", "replace").strip() or f"{args[0]} failed")
        return json.loads(done.stdout)


def forward(done: subprocess.CompletedProcess) -> int:
    """Print a remote command's output as it is (bytes: the console's encoding must not get in the way)."""
    sys.stdout.buffer.write(done.stdout)
    sys.stdout.flush()
    sys.stderr.buffer.write(done.stderr)
    sys.stderr.flush()
    return done.returncode


# ---------------------------------------------------------------- commands


def cmd_connect(args) -> int:
    """Find the instance and test it; --wait waits for one that is still starting or installing the trainer."""
    deadline = time.time() + args.wait
    if args.attach_key:
        return attach_key(args)
    while True:
        try:
            conn = find_connection(args.instance, args.key)
            mark = f"{args.dir}/{music_identity.PROVISIONED_MARK}"  # MT: provision_music.sh writes it last
            installed = subprocess.run(ssh_command(conn, args.key) + [f"test -f {shlex.quote(mark)}"],
                                       capture_output=True, stdin=subprocess.DEVNULL).returncode == 0
            if installed:
                break
            problem = (f"Instance {conn['id']} is up but {args.dir} has no {music_identity.APP} yet (first boot "
                       "takes several minutes).")  # MT
        except Unreachable as e:
            problem = str(e)
        if time.time() >= deadline:
            print(problem, file=sys.stderr)
            return 3
        print(f"[waiting] {problem}", file=sys.stderr, flush=True)
        time.sleep(20)
    print(json.dumps({"connected": {k: conn.get(k) for k in ("id", "gpu", "dollars_per_hour", "route", "host", "port")},
                      "trainer": Remote(args.instance, args.key, args.dir).agent_json("status")}, indent=1))
    return 0


def local_public_key(key: str | None) -> str:
    candidates = [Path(key + ".pub")] if key else [Path.home() / ".ssh" / n
                                                   for n in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub")]
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    raise Unreachable("No public ssh key found: name one with --key, or make one with ssh-keygen.")


def attach_key(args) -> int:
    inst = pick_instance(list_instances(), args.instance)
    print(vastai("attach", "ssh", str(inst["id"]), local_public_key(args.key)).strip())
    print("Attached. It reaches the instance within a few seconds: run connect again.")
    return 0


def pull_plan(files: list[dict], dest: Path) -> list[dict]:
    """The listed files that are not here yet at their size and time: a log that grew comes again, a probe image does
    not, and neither does a LoRA of the same size unless the run was made again (an --overwrite run of the same name
    writes files of the same size). tar keeps a file's time, so a fetched copy has the instance's; 2 s of slack for a
    FAT drive. A listing without "mtime" (an older agent) leaves the size alone to decide."""
    def here(entry: dict) -> bool:
        path = dest / entry["path"]
        if not path.is_file():
            return False
        st = path.stat()
        if st.st_size != entry["size"]:
            return False
        return entry.get("mtime") is None or abs(st.st_mtime - entry["mtime"]) <= 2

    return [f for f in files if not here(f)]


def member_allowed(name: str, allowed) -> bool:
    """MT: a tar member from the instance is one of the files asked for, or a folder above one of them, and its name
    is a plain relative path (safe_relative): checked before tar touches the file system."""
    if allowed is None:
        return True
    name = name.rstrip("/")
    if not name or not safe_relative(name) or "\n" in name or "\r" in name:
        return False
    return name in allowed or any(a.startswith(name + "/") for a in allowed)


PROMOTE_TRIES = 20  # MT: os.replace tries (50 ms apart) when the target file is open (Windows PermissionError)
PARTIAL_PREFIX = ".rulz_partial-"
PARTIAL_NAME = re.compile(r"\.rulz_partial-(\d+)-[0-9a-f]{8}")  # MT: only folders extract itself names are cleaned
PARTIAL_STALE = 24 * 3600  # MT: a staging folder of a live pid older than this is a leftover too


def clean_stale_partials(dest: Path) -> None:
    """MT: remove .rulz_partial-<pid>-<random> folders a crashed earlier pull left in dest: those whose pid is not
    alive, or older than a day. A staging folder of a live pull (fresh, live pid) stays."""
    import _storage as storage  # MT: the copy of RT's storage beside this file (standard library only)

    try:  # MT (from RT 4.113.1): a folder not named exactly as extract names its own is never removed
        found = [(p, PARTIAL_NAME.fullmatch(p.name)) for p in dest.iterdir()]
        found = [(p, int(m.group(1))) for p, m in found if m and p.is_dir() and not p.is_symlink()]
    except OSError:
        return
    for path, pid in found:
        try:
            old = time.time() - path.stat().st_mtime > PARTIAL_STALE
        except OSError:
            continue
        if old or not storage.pid_alive(pid):
            shutil.rmtree(path, ignore_errors=True)


def promote(staged: Path, target: Path) -> None:
    """MT: put a completely written file in its place (os.replace: the old file is never half-written). Retried
    briefly when the target is open; if that fails, the staged file is left where it is and the error names it."""
    for attempt in range(PROMOTE_TRIES):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            return
        except PermissionError as e:
            if attempt == PROMOTE_TRIES - 1:
                raise PromoteFailed(f"could not replace {target} (is it open in another program?): the downloaded "
                                    f"copy is kept at {staged}") from e
            time.sleep(0.05)
        except OSError as e:  # MT (from RT 4.113.1): any other failure keeps the staged copy too
            raise PromoteFailed(f"could not put {target} in place ({e}): the downloaded copy is kept at {staged}") from e


def lands_inside(real_dest: str, real_target: str) -> bool:
    """MT: whether a resolved path is inside the resolved destination; another drive (a junction from C: to D:, where
    commonpath raises ValueError) is outside."""
    try:
        return os.path.commonpath([real_dest, real_target]) == real_dest
    except ValueError:
        return False


class PromoteFailed(OSError):
    """MT: a finished download could not be put in place; the staged copy is kept."""


def extract(stream, dest: Path, *, progress=None, allowed=None) -> list[str]:
    """Unpack a tar stream from the instance. The data filter refuses paths that would land outside dest. MT: with
    `allowed` (the file names asked for), any other member stops the copy before it is written. Each file is written
    into a dot-named staging folder inside dest and moved over its place (os.replace) as soon as it is completely
    written, so a stream cut mid-member never truncates a good local file, and a dropped pull keeps what finished.
    Returns the names of the files written."""
    dest.mkdir(parents=True, exist_ok=True)
    clean_stale_partials(dest)

    class CountingReader:
        def read(self, size):
            data = stream.read(size)
            progress(len(data), 0)
            return data

    written: list[str] = []
    stage = dest / f"{PARTIAL_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage.mkdir()
    keep = False
    try:
        with tarfile.open(fileobj=CountingReader() if progress else stream, mode="r|") as tar:
            for member in tar:
                if not member_allowed(member.name, allowed):  # MT: before tar writes anything of it
                    raise tarfile.TarError(f"the instance sent a file that was not asked for: {member.name[:120]!r}")
                # MT: 0.9.0 review, only plain files and folders: a link member (even one that stays inside dest, which
                # the data filter allows) would point a listed name at another file and redirect a later write
                if not (member.isfile() or member.isdir()):
                    raise tarfile.TarError(f"the instance sent a link or a special file: {member.name[:120]!r}")
                tar.extract(member, stage, filter="data")
                name = member.name.rstrip("/")
                # MT: the data filter checked the path against the staging folder; check the real place too, so a
                # folder link inside dest cannot carry the file outside it (the old direct extract refused that)
                if not lands_inside(os.path.realpath(dest), os.path.realpath(dest / name)):
                    raise tarfile.TarError(f"{member.name[:120]!r} would land outside {dest} through a link")
                if member.isdir():
                    (dest / name).mkdir(parents=True, exist_ok=True)
                    continue
                try:
                    promote(stage / name, dest / name)
                except PromoteFailed:
                    keep = True  # the staged copy is the only complete one
                    raise
                written.append(name)
                if progress:
                    progress(0, 1)
    finally:
        if not keep:
            shutil.rmtree(stage, ignore_errors=True)
    return written


def fetch(remote: Remote, base: str, files: list[str], dest: Path, *, progress=None) -> list[str]:
    """Copy the files here. MT: returns the requested names that did not arrive (a file that rotated away on the
    instance between the listing and now, an old checkpoint): the caller does not count them as fetched."""
    problem = listing_problem([{"path": f, "size": 0} for f in files])  # MT: every name checked before anything runs
    if problem:
        raise SystemExit(problem)
    proc = subprocess.Popen(remote.command(f"tar -cf - -C {shlex.quote(base)} -T -", in_folder=False),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def feed():  # from a thread: a long list would fill the pipe while tar waits for us to take its output
        proc.stdin.write(("\n".join(files) + "\n").encode("utf-8"))
        proc.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    try:
        written = extract(proc.stdout, dest, progress=progress, allowed=set(files))  # MT: only the files asked for
    finally:  # also when the stream broke (a dropped ssh): no process or pipe is left behind
        try:
            proc.stdout.close()
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode > 1:  # 1: a file changed while it was read, which a log of a running job does
        raise SystemExit(f"tar on the instance ended with {proc.returncode}: the copy may be incomplete")
    got = set(written)
    return [f for f in files if f not in got]  # MT: asked for but not in the tar


def fleet_move_in_progress() -> dict | None:
    """The journal of a move of the fleet's downloads folder when a live process is doing it, else None."""
    try:
        move = json.loads((STATE / "fleet" / "state.json").read_text(encoding="utf-8"))["settings"]["move"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(move, dict):
        return None
    import _storage as storage  # MT: the copy of RT's storage beside this file (standard library only)

    return move if storage.pid_alive(move.get("pid")) else None


def cmd_pull(args) -> int:
    """Copy a job's files here. Files already here at the same size are skipped, so this can repeat during a run."""
    if not args.dest and fleet_move_in_progress():
        raise SystemExit("The downloads folder is being moved. Try again when that is done, or pass --dest.")
    root = pulls_root()
    if not args.dest and root != PULLS and not root.is_dir():
        raise SystemExit(f"The downloads folder {root} was not found (is the drive connected?). Connect "
                         "it, or pass --dest.")
    dest = Path(args.dest) if args.dest else root / str(args.remote.conn["id"])
    # MT: removed the LoRA tests' --tests download
    extra = [a for what in args.what or [] for a in ("--what", what)]
    if args.step is not None:
        extra += ["--step", str(args.step)]
    listing = args.remote.agent_json("files", *([args.name] if args.name else []), *extra)
    problem = listing_problem(listing.get("files") if isinstance(listing, dict) else None,
                              args.name)  # MT: before pull_plan looks at any path here
    if problem:
        raise SystemExit(problem)
    todo = pull_plan(listing["files"], dest)
    size = sum(f["size"] for f in todo)
    if todo:
        missing = set(fetch(args.remote, listing["base"], [f["path"] for f in todo], dest) or [])
        todo_got = [f for f in todo if f["path"] not in missing]
        size = sum(f["size"] for f in todo_got)
    else:
        todo_got = []
    print(json.dumps({"folder": str(dest), "fetched": len(todo_got), "mb": round(size / 1e6, 1),
                      "already_here": len(listing["files"]) - len(todo),
                      "files": [f["path"] for f in todo_got][:args.show],
                      **({"not_on_instance": sorted(missing)[:args.show]} if todo and missing else {})}, indent=1))
    return 0


def tar_info_for_instance(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Owner and mode for Linux: on Windows a file has neither, and scripts must stay runnable."""
    info.uid, info.gid, info.uname, info.gname = 0, 0, "root", "root"
    runnable = info.isdir() or info.name.endswith(".sh")
    info.mode = 0o755 if runnable else 0o644
    return info


def without_hidden(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """tar_info_for_instance, leaving out anything below the sent item whose name starts with "." (a hidden folder
    is skipped whole): a dataset's .rulz_cache of latents and text features, which can be gigabytes, and a NAS's
    .thumbnails. The instance encodes its own cache. MT: except the dataset's .rulz_stems with its stems (travels)."""
    if not travels(info.name.split("/")[1:], info.isdir()):  # MT: the stems rule
        return None
    return tar_info_for_instance(info)


def dataset_digest(path: Path) -> str:
    """What a dataset folder holds, as send(hidden=False) sends it: each file below it by path, size and time (hidden
    files and folders left out, as send leaves them out). rulz_fleet.py keeps it with the copy it sends, so a folder
    changed here since (captions fixed, pictures added) is not taken for the copy already on an instance."""
    root = Path(path)
    rows = []
    if root.is_file():
        st = root.stat()
        rows.append(f"{root.name}\t{st.st_size}\t{int(st.st_mtime)}")
    for folder, dirs, names in os.walk(root):
        rel = Path(folder).relative_to(root).parts  # MT: the stems rule (travels), as send leaves things out
        dirs[:] = sorted(d for d in dirs if travels([*rel, d], True))
        for name in sorted(names):
            if not travels([*rel, name]):
                continue
            file = Path(folder) / name
            try:
                st = file.stat()
            except OSError:
                continue
            rows.append(f"{file.relative_to(root).as_posix()}\t{st.st_size}\t{int(st.st_mtime)}")
    return hashlib.sha1("\n".join(rows).encode("utf-8")).hexdigest()[:16]


def _pipe_gone(e: OSError) -> bool:
    """A write into ssh that failed because ssh (or the far end) went away, not because a file here could not be read:
    Windows reports a pipe with no reader as EINVAL, POSIX as EPIPE."""
    return isinstance(e, (BrokenPipeError, ConnectionResetError)) or (
        getattr(e, "filename", None) is None and e.errno in (errno.EPIPE, errno.EINVAL))


class CountingWriter:
    """A file object that tells progress(bytes, 0) of what goes through it (tarfile writes into it). The calls are
    gathered: at most one per `every` seconds (the bytes in between added up), and finish() makes the last one, so a
    caller that writes a file or the screen on each call is not asked 0.7 million times a second."""

    def __init__(self, stream, progress, every: float = 2.0, clock=time.monotonic):
        self.stream, self.progress, self.every, self.clock = stream, progress, every, clock
        self.pending, self.last = 0, clock()

    def write(self, data):
        self.stream.write(data)
        self.pending += len(data)
        if self.clock() - self.last >= self.every:
            self.finish()
        return len(data)

    def finish(self):
        if self.pending:
            count, self.pending = self.pending, 0
            self.progress(count, 0)
        self.last = self.clock()

    def flush(self):
        self.stream.flush()

    def close(self):
        self.finish()
        self.stream.close()


class LinksAsFiles(tarfile.TarFile):
    """Sends what a link points at (a linked song, a Hugging Face cache snapshot): the link itself would point nowhere
    on the instance. A linked folder below an item is left out, as the count of its files leaves it out (it may also
    lead back to its own parent), and so is a hidden link that points nowhere."""
    tops: frozenset[str] = frozenset()

    def gettarinfo(self, name=None, arcname=None, fileobj=None):
        if name is not None and os.fspath(name) not in self.tops and os.path.islink(name):
            if os.path.isdir(name) or (os.path.basename(name).startswith(".") and not os.path.exists(name)):
                return None
        return super().gettarinfo(name, arcname, fileobj)


def send(remote: Remote, items: list[tuple[Path, str]], target: str, hidden: bool = True, *, staged: bool = False,
         marks: dict[str, str] | None = None, progress=None) -> None:
    """Stream local paths, each with its name in the archive, into a folder on the instance; hidden=False leaves
    out hidden files and folders below each item. staged=True unpacks into a hidden folder beside them first and
    moves each item into place only once all of it is there, so a dropped connection leaves no half copy under the
    item's name for the next look to take as sent (stage folders left by a dropped copy go after 6 hours); marks
    puts a small UPLOAD_MARK file holding the given text into each named item. progress(bytes, files) is called as
    extract's is: with the bytes just written into the stream (tar headers and padding included, so the sum is a little
    over the files' sizes) and, after each item, (0, 1).

    A file here that can't be read (moved, locked, shrunk while it was read) stops the copy with SystemExit: it used
    to be taken for the far end going away, which left ssh waiting for the rest of the archive."""
    quoted = shlex.quote(target)
    if staged:
        incoming = f"{target}/.rulz_incoming"
        stage = f"{incoming}/{uuid.uuid4().hex[:12]}"
        # The old copy is moved aside, not deleted first: a drop between the delete and the move would lose the
        # remote copy. The aside folder sits in the stage folder, so it is cleaned up with it if the drop comes later.
        # When the new copy cannot be moved in, the old one goes back (the stage folder is removed after this).
        moves = " && ".join(f"{{ [ ! -e {shlex.quote(f'{target}/{name}')} ] && [ ! -L {shlex.quote(f'{target}/{name}')} ] || "
                            f"mv {shlex.quote(f'{target}/{name}')} {shlex.quote(f'{stage}/.old-{i}')}; }} && "
                            f"{{ mv {shlex.quote(f'{stage}/{name}')} {shlex.quote(f'{target}/{name}')} || "
                            f"{{ [ ! -e {shlex.quote(f'{stage}/.old-{i}')} ] || "
                            f"mv {shlex.quote(f'{stage}/.old-{i}')} {shlex.quote(f'{target}/{name}')}; false; }}; }} && "
                            f"rm -rf {shlex.quote(f'{stage}/.old-{i}')}"
                            for i, (_, name) in enumerate(items)) or "true"
        shell = (f"{{ find {shlex.quote(incoming)} -mindepth 1 -maxdepth 1 -mmin +360 -exec rm -rf {{}} + "
                 f"2>/dev/null || true; }} && mkdir -p {shlex.quote(stage)} && "
                 f"{{ tar -xf - -C {shlex.quote(stage)} && {moves}; }}; rc=$?; rm -rf {shlex.quote(stage)}; exit $rc")
    else:
        shell = f"mkdir -p {quoted} && tar -xf - -C {quoted}"
    proc = subprocess.Popen(remote.command(shell), stdin=subprocess.PIPE)
    keep = tar_info_for_instance if hidden else without_hidden
    counter = CountingWriter(proc.stdin, progress) if progress else None
    try:
        with LinksAsFiles.open(fileobj=counter or proc.stdin, mode="w|", dereference=True) as tar:
            tar.tops = frozenset(os.fspath(path) for path, _ in items)
            for path, name in items:
                tar.add(path, arcname=name, filter=keep)
                if progress:
                    progress(0, 1)
                mark = (marks or {}).get(name)
                if mark is not None:
                    data = mark.encode("utf-8")
                    info = tar_info_for_instance(tarfile.TarInfo(f"{name}/{UPLOAD_MARK}"))
                    info.size, info.mtime = len(data), int(time.time())
                    tar.addfile(info, io.BytesIO(data))
    except OSError as e:
        if not _pipe_gone(e):  # a file here, not the far end: stop rather than send part of it
            proc.kill()
            proc.wait()
            raise SystemExit(f"Could not read {getattr(e, 'filename', None) or 'a file'} here: {e}") from e
    finally:
        if counter is not None:
            counter.finish()
        try:
            proc.stdin.close()
        except OSError:
            pass
    if proc.wait() != 0:
        raise SystemExit(f"tar on the instance ended with {proc.returncode}: the copy may be incomplete")


# MT: removed cmd_test_start (LoRA tests)


def song_lists_in(folder: Path) -> bool:
    """MT 0.29.0: whether a dataset folder's .rulz_dataset.json names excluded or trimmed songs. A file that cannot be
    read counts when it speaks of them: the trainer refuses it too."""
    try:
        text = (folder / ".rulz_dataset.json").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    try:
        data = json.loads(text)
    except ValueError:
        return '"exclude"' in text or '"trim"' in text
    return isinstance(data, dict) and bool(data.get("exclude") or data.get("trim"))


def cmd_push(args) -> int:
    """Copy a local file or folder to a folder on the instance, relative to the install: a dataset, say. Hidden files
    and folders inside it (its .rulz_cache) stay here unless --with-cache."""
    source = Path(args.source)
    if not source.exists():
        print(f"{source} does not exist", file=sys.stderr)
        return 1
    send(args.remote, [(source, source.resolve().name)], args.target, hidden=args.with_cache)
    print(f"{source} -> {args.target}/{source.resolve().name}")
    if not args.with_cache and song_lists_in(source):  # MT 0.29.0
        print("Note: this folder's excluded and trimmed songs are saved in .rulz_dataset.json, which stays here. start "
              "--config sends a config as it is: write exclude and trim into it, or queue the run with rulz_fleet.py "
              "queue add --push, which does that.", file=sys.stderr)
    return 0


def code_files(app: Path = APP) -> list[str]:
    """The code a run needs, as git sees it here: uncommitted edits and new files included, ignored ones not."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *SYNC_PATHS],
                         cwd=app, capture_output=True, check=True).stdout
    return sorted(n for n in out.decode("utf-8").split("\0") if n and (app / n).is_file())


def cmd_sync(args) -> int:
    """Copy this checkout's code to the instance, to test a change before it is released. It overwrites the
    instance's files (files removed here stay there) and leaves its git checkout showing them as changed."""
    if args.remote.agent_json("status").get("job_running") and not args.force:
        print("A job is running: it would import a mix of old and new modules. Wait for it, or use --force.",
              file=sys.stderr)
        return 1
    files = code_files()
    send(args.remote, [(APP / n, n) for n in files], args.dir)
    print(f"Copied {len(files)} files to {args.dir}")
    if args.restart_webui:  # a running job is detached from the WebUI and survives this
        return forward(args.remote.run(f"supervisorctl restart {shlex.quote(music_identity.SERVICE)}",
                                       in_folder=False))  # MT: MT's supervisor program
    print("The next run uses this code. The WebUI itself keeps its old code until --restart-webui.")
    return 0


def cmd_wait(args) -> int:
    """Block until a job ends, printing its progress. Exit 0 when it finished, 1 when it failed, 2 at --timeout, 3 when
    the instance stays out of reach for --max-down seconds. Survives dropped connections."""
    deadline = time.time() + args.timeout if args.timeout else None
    down_since, last = None, None
    while True:
        try:
            done = args.remote.agent("poll", *([args.name] if args.name else []))
        except Unreachable:
            done = None
        if done is None or done.returncode in (SSH_FAILED, TIMED_OUT):  # (a hung poll counts as down too)
            down_since = down_since or time.time()
            if time.time() - down_since > args.max_down:
                print(f"[unreachable] for {args.max_down} s", file=sys.stderr)
                return 3
        elif done.returncode != 0:
            return forward(done)
        else:
            down_since = None
            st = json.loads(done.stdout)
            line = f"{st['state']} step {st.get('step')}/{st.get('total')} {st.get('stage') or ''}".rstrip()
            if line != last:
                print(f"{time.strftime('%H:%M:%S')} {st['job']}: {line} loss {st.get('avg_loss')} eta {st.get('eta')}",
                      flush=True)
                last = line
            if st["state"] == "done":
                return 0
            if st["state"] in ("error", "ended"):
                print(json.dumps(st, indent=1), file=sys.stderr)
                return 1
            if args.step and (st.get("step") or 0) >= args.step:
                return 0
        if deadline is not None and time.time() > deadline:
            print("[timeout]", file=sys.stderr)
            return 2
        time.sleep(args.every)


def cmd_ssh(args) -> int:
    """A command in the install folder, or a terminal when none is given."""
    words = args.words[1:] if args.words[:1] == ["--"] else args.words
    if words:
        return forward(args.remote.run(" ".join(words)))
    return subprocess.call(ssh_command(args.remote.conn, args.key, batch=False))


def agent_args(argv: list[str]) -> tuple[list[str], bytes | None]:
    """A command's arguments for the agent, and the contents of a local config for start (see agent_program)."""
    out, config, items = [], None, iter(argv)
    for item in items:
        if item == "--config":
            name = next(items, None)
            if name is None:
                raise SystemExit("--config needs a file")
            try:
                config = Path(name).read_bytes()
            except OSError as e:
                raise SystemExit(f"Could not read the config {name}: {e.strerror or e}") from e
        else:
            out.append(item)
    return out, config


def global_options() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--instance", type=int, default=int(os.environ.get(ENV_INSTANCE) or 0) or None,
                    help=f"instance id; default: the running {music_identity.APP} instance")  # MT
    ap.add_argument("--key", help=f"ssh private key; default: ssh's own choice, or {ENV_KEY}")
    ap.add_argument("--dir", default=os.environ.get(ENV_DIR) or REMOTE_DIR, help="the install on the instance")
    return ap


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(parents=[global_options()], description=__doc__.split("\n\n")[0],
                                 epilog=f"Run on the instance: {', '.join(sorted(AGENT_COMMANDS))}. "
                                        "<command> --help there lists their options.")
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name, func, description=None):
        p = sub.add_parser(name, help=(description or func.__doc__ or "").split("\n")[0])
        p.set_defaults(func=func)
        return p

    p = command("connect", cmd_connect)
    p.add_argument("--wait", type=int, default=0, metavar="SECONDS", help="keep trying this long")
    p.add_argument("--attach-key", action="store_true", help="add your ssh key to the instance (rented before it)")
    p = command("pull", cmd_pull)
    p.add_argument("name", nargs="?", help="job name; default: the running or last job")
    p.add_argument("--what", action="append", choices=("logs", "samples", "exports", "checkpoints", "delta", "all"),
                   help="repeatable; default logs")  # MT: MT's kinds; removed --tests (LoRA tests)
    p.add_argument("--step", type=int, help="only this step's files")
    p.add_argument("--dest", help="default: ~/.rulz_music_vast/runs/<instance>")
    p.add_argument("--show", type=int, default=20, help="how many fetched file names to list")
    p = command("push", cmd_push)  # MT: removed test-start
    p.add_argument("source")
    p.add_argument("target", help="folder on the instance, relative to the install: datasets, say")
    p.add_argument("--with-cache", action="store_true",
                   help="also send hidden files and folders, the dataset's .rulz_cache among them")
    p = command("sync", cmd_sync)
    p.add_argument("--force", action="store_true", help="even while a job runs")
    p.add_argument("--restart-webui", action="store_true", help="restart the WebUI on the new code")
    p = command("wait", cmd_wait)
    p.add_argument("name", nargs="?", help="job name; default: the running or last job")
    p.add_argument("--step", type=int, help="end when the job reaches this step instead")
    p.add_argument("--every", type=int, default=30, help="seconds between looks")
    p.add_argument("--timeout", type=int, default=0, help="give up after this many seconds")
    p.add_argument("--max-down", type=int, default=600, help="seconds the instance may stay out of reach")
    p = command("ssh", cmd_ssh)
    p.add_argument("words", nargs=argparse.REMAINDER, help="-- then the command")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    opts, rest = global_options().parse_known_args(argv)
    try:
        if rest and rest[0] in AGENT_COMMANDS:
            words, config = agent_args(rest)
            # never run twice by a reconnect: an update, a start, and a stop (a Stop that was delivered but whose
            # answer was lost would otherwise hit the next job of the queue; a Kill that worked would be refused)
            once = words[0] in ("start", "stop") or (words[0] == "update" and "--check" not in words)  # MT: no test-stop
            return forward(Remote(opts.instance, opts.key, opts.dir).agent(*words, config=config, retry=not once))
        args = parser().parse_args(argv)
        if args.func is not cmd_connect:
            args.remote = Remote(args.instance, args.key, args.dir)
        return args.func(args)
    except Unreachable as e:
        print(f"[unreachable] {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
